// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <baremetal/timing.h>
#include <baremetal/zk.h>

// Hidden CPU helpers and slice entry points defined in src/cpu_zk.c.
__attribute__((visibility("hidden"))) void
bm_cpu_zk_fr_mul_slice(const bm_zk_fe256 *a, const bm_zk_fe256 *b,
                       bm_zk_fe256 *out, uint64_t start, uint64_t end,
                       uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_zk_fr_inv_slice(const bm_zk_fe256 *in, bm_zk_fe256 *out, uint64_t start,
                       uint64_t end, uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_zk_ntt_get_tables(uint32_t n, bm_zk_ntt_dir dir,
                         const bm_zk_fe256 **lo_out, const bm_zk_fe256 **hi_out,
                         bm_zk_fe256 *n_inv_mont_out);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_zk_fr_ntt_slice(const bm_zk_fe256 *in, bm_zk_fe256 *out,
                       uint64_t start_poly, uint64_t end_poly, uint32_t n,
                       bm_zk_ntt_dir dir, uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_zk_fr_ntt_fourstep_pass1_slice(const bm_zk_fe256 *in, bm_zk_fe256 *tmp,
                                      uint32_t n, bm_zk_ntt_dir dir,
                                      uint32_t j2_start, uint32_t j2_end,
                                      uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_zk_fr_ntt_fourstep_pass2_slice(const bm_zk_fe256 *tmp, bm_zk_fe256 *out,
                                      uint32_t n, bm_zk_ntt_dir dir,
                                      uint32_t k1_start, uint32_t k1_end,
                                      uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_zk_bn254_msm_slice(const bm_zk_fe256 *scalars,
                          const bm_zk_g1_affine *points, uint64_t start,
                          uint64_t end, bm_zk_g1_affine *out, uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_zk_poseidon2_get_constants(
    bm_zk_fe256 ext_mont[BM_ZK_POSEIDON2_EXT_STEPS][BM_ZK_POSEIDON2_WIDTH],
    bm_zk_fe256 int_mont[BM_ZK_POSEIDON2_INT_STEPS]);
__attribute__((visibility("hidden"))) void
bm_cpu_zk_poseidon2_batch_slice(const bm_zk_fe256 *left,
                                const bm_zk_fe256 *right, bm_zk_fe256 *out,
                                uint64_t start, uint64_t end, uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_zk_poseidon2_merkle_subtrees_slice(
    const bm_zk_fe256 *leaves, uint64_t total_leaves, uint64_t sub_sz,
    uint64_t start_sub, uint64_t end_sub, bm_zk_fe256 *sub_roots,
    bm_zk_fe256 *nodes_out, uint32_t threads);
__attribute__((visibility("hidden"))) void
bm_cpu_zk_poseidon2_merkle_reduce_top(bm_zk_fe256 *nodes, uint64_t level_n,
                                      bm_zk_fe256 *root_out, int is_heap_nodes,
                                      uint32_t threads);

#define ZK_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define ZK_HETERO_RATE_WEIGHT 0.5
#define ZK_HETERO_SNAP_RATIO 1.35
#define ZK_HETERO_OH_CAP_NS 2000000ull
#define ZK_HETERO_HYSTERESIS 0.015
#define ZK_HETERO_MIN_FRAC 0.05
#define ZK_HETERO_MAX_FRAC 0.96
#define ZK_HETERO_CAL_CALLS 4u
#define ZK_MSM_RADIX_TILE 2048u
#define ZK_MSM_SUM_CHUNK 32u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_buf_range(id<MTLBuffer> buf, id<MTLDevice> dev,
                                  size_t off, size_t need, size_t align)
{
    if (buf == nil || buf.device != dev || (off % align) != 0u) {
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

static inline int bufs_bad_partial(id<MTLBuffer> a, size_t a_off, size_t a_len,
                                   id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == b && a_off == b_off) {
        return 0;
    }
    return bufs_overlap(a, a_off, a_len, b, b_off, b_len);
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int is_pow2_u64(uint64_t x)
{
    return x != 0ull && (x & (x - 1ull)) == 0ull;
}

static inline uint32_t log2_u32(uint32_t x)
{
    uint32_t k = 0u;
    while ((1u << k) < x) {
        k++;
    }
    return k;
}

static inline int pso_supports_tg(id<MTLComputePipelineState> pso,
                                  uint32_t want)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= want;
}

static inline uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)floor(s * 1e9 + 0.5) : 0ull;
}

static inline uint64_t host_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline uint64_t hash_u64(uint64_t h, uint64_t v)
{
    return (h * 1315423911ull) ^ v;
}

static inline uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline uint64_t cacheline_step_u64(uint64_t row_bytes)
{
    const uint64_t r = row_bytes & 127ull;
    if (r == 0ull) {
        return 1ull;
    }
    return 128ull / gcd_u64(r, 128ull);
}

static inline uint64_t hetero_aligned_split_u64(uint64_t total, uint64_t align,
                                                double frac)
{
    if (frac <= 0.0) {
        return 0ull;
    }
    if (align == 0ull) {
        align = 1ull;
    }
    if (total < 2ull * align) {
        return 0ull;
    }
    const uint64_t max_gpu = ((total - align) / align) * align;
    if (max_gpu < align) {
        return 0ull;
    }
    double raw = floor((double)total * frac + 0.5);
    if (raw < (double)align) {
        raw = (double)align;
    }
    uint64_t g = (uint64_t)raw;
    g = ((g + align / 2ull) / align) * align;
    if (g < align) {
        g = align;
    }
    if (g > max_gpu) {
        g = max_gpu;
    }
    return g;
}

// ---------------------------------------------------------------------------
// Metal Shader Library 1: BN254 Fr CIOS Montgomery, Batch Inv, & Cyclic NTT
// ---------------------------------------------------------------------------

static NSString *zk_field_ntt_metal_source(void)
{
    return @""
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct fe32 {\n"
        "    uint w[8];\n"
        "};\n"
        "\n"
        "constant uint FR_MOD[8] = {\n"
        "    0xf0000001u, 0x43e1f593u, 0x79b97091u, 0x2833e848u,\n"
        "    0x8181585du, 0xb85045b6u, 0xe131a029u, 0x30644e72u\n"
        "};\n"
        "constant uint FR_INV32 = 0xefffffffu;\n"
        "constant uint FR_R[8] = {\n"
        "    0x4ffffffbu, 0xac96341cu, 0x9f60cd29u, 0x36fc7695u,\n"
        "    0x7879462eu, 0x666ea36fu, 0x9a07df2fu, 0x0e0a77c1u\n"
        "};\n"
        "constant uint FR_R_MINUS_2[8] = {\n"
        "    0xefffffffu, 0x43e1f593u, 0x79b97091u, 0x2833e848u,\n"
        "    0x8181585du, 0xb85045b6u, 0xe131a029u, 0x30644e72u\n"
        "};\n"
        "\n"
        "static inline uint mac_cc(uint a, uint b, uint x, uint y, thread uint &hi_out) {\n"
        "    ulong p = (ulong)a * (ulong)b + (ulong)x + (ulong)y;\n"
        "    hi_out = (uint)(p >> 32);\n"
        "    return (uint)p;\n"
        "}\n"
        "\n"
        "static inline fe32 fe_zero() {\n"
        "    fe32 z;\n"
        "    for (int i = 0; i < 8; i++) z.w[i] = 0u;\n"
        "    return z;\n"
        "}\n"
        "\n"
        "static inline fe32 fr_one_mont() {\n"
        "    fe32 r;\n"
        "    for (int i = 0; i < 8; i++) r.w[i] = FR_R[i];\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline bool fe_is_zero(fe32 a) {\n"
        "    uint o = (a.w[0] | a.w[1] | a.w[2] | a.w[3] |\n"
        "              a.w[4] | a.w[5] | a.w[6] | a.w[7]);\n"
        "    return o == 0u;\n"
        "}\n"
        "\n"
        "static inline fe32 load_fe_u4(device const uint *base, ulong elem_idx) {\n"
        "    device const uint4 *p = (device const uint4 *)(base + elem_idx * 8ul);\n"
        "    uint4 v0 = p[0];\n"
        "    uint4 v1 = p[1];\n"
        "    fe32 r;\n"
        "    r.w[0] = v0.x; r.w[1] = v0.y; r.w[2] = v0.z; r.w[3] = v0.w;\n"
        "    r.w[4] = v1.x; r.w[5] = v1.y; r.w[6] = v1.z; r.w[7] = v1.w;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline void store_fe_u4(device uint *base, ulong elem_idx, fe32 v) {\n"
        "    device uint4 *p = (device uint4 *)(base + elem_idx * 8ul);\n"
        "    p[0] = uint4(v.w[0], v.w[1], v.w[2], v.w[3]);\n"
        "    p[1] = uint4(v.w[4], v.w[5], v.w[6], v.w[7]);\n"
        "}\n"
        "\n"
        "static inline fe32 load_fe_u1(device const uint *base, ulong elem_idx) {\n"
        "    device const uint *p = base + elem_idx * 8ul;\n"
        "    fe32 r;\n"
        "    for (int i = 0; i < 8; i++) r.w[i] = p[i];\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline void store_fe_u1(device uint *base, ulong elem_idx, fe32 v) {\n"
        "    device uint *p = base + elem_idx * 8ul;\n"
        "    for (int i = 0; i < 8; i++) p[i] = v.w[i];\n"
        "}\n"
        "\n"
        "static inline fe32 fr_cond_sub(fe32 a) {\n"
        "    fe32 d;\n"
        "    ulong bw = 0ul;\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        ulong ai = (ulong)a.w[i];\n"
        "        ulong sub = (ulong)FR_MOD[i] + bw;\n"
        "        d.w[i] = (uint)(ai - sub);\n"
        "        bw = (ai < sub) ? 1ul : 0ul;\n"
        "    }\n"
        "    fe32 r;\n"
        "    for (int i = 0; i < 8; i++) r.w[i] = (bw != 0ul) ? a.w[i] : d.w[i];\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline fe32 fr_add(fe32 a, fe32 b) {\n"
        "    fe32 s;\n"
        "    ulong cy = 0ul;\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        ulong sum = (ulong)a.w[i] + (ulong)b.w[i] + cy;\n"
        "        s.w[i] = (uint)sum;\n"
        "        cy = sum >> 32;\n"
        "    }\n"
        "    return fr_cond_sub(s);\n"
        "}\n"
        "\n"
        "static inline fe32 fr_sub(fe32 a, fe32 b) {\n"
        "    fe32 d;\n"
        "    ulong bw = 0ul;\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        ulong ai = (ulong)a.w[i];\n"
        "        ulong sub = (ulong)b.w[i] + bw;\n"
        "        d.w[i] = (uint)(ai - sub);\n"
        "        bw = (ai < sub) ? 1ul : 0ul;\n"
        "    }\n"
        "    if (bw != 0ul) {\n"
        "        ulong cy = 0ul;\n"
        "        for (int i = 0; i < 8; i++) {\n"
        "            ulong sum = (ulong)d.w[i] + (ulong)FR_MOD[i] + cy;\n"
        "            d.w[i] = (uint)sum;\n"
        "            cy = sum >> 32;\n"
        "        }\n"
        "    }\n"
        "    return d;\n"
        "}\n"
        "\n"
        "// Spare-bit 8x32-bit CIOS Montgomery multiplication over BN254 Fr (r < 2^254).\n"
        "static inline fe32 fr_mul(fe32 a, fe32 b) {\n"
        "    uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;\n"
        "    uint t4 = 0u, t5 = 0u, t6 = 0u, t7 = 0u;\n"
        "    #pragma clang loop unroll(full)\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        uint ai = a.w[i];\n"
        "        uint c = 0u;\n"
        "        t0 = mac_cc(ai, b.w[0], t0, 0u, c);\n"
        "        t1 = mac_cc(ai, b.w[1], t1, c, c);\n"
        "        t2 = mac_cc(ai, b.w[2], t2, c, c);\n"
        "        t3 = mac_cc(ai, b.w[3], t3, c, c);\n"
        "        t4 = mac_cc(ai, b.w[4], t4, c, c);\n"
        "        t5 = mac_cc(ai, b.w[5], t5, c, c);\n"
        "        t6 = mac_cc(ai, b.w[6], t6, c, c);\n"
        "        t7 = mac_cc(ai, b.w[7], t7, c, c);\n"
        "        uint t8 = c;\n"
        "\n"
        "        uint q = t0 * FR_INV32;\n"
        "        (void)mac_cc(q, FR_MOD[0], t0, 0u, c);\n"
        "        t0 = mac_cc(q, FR_MOD[1], t1, c, c);\n"
        "        t1 = mac_cc(q, FR_MOD[2], t2, c, c);\n"
        "        t2 = mac_cc(q, FR_MOD[3], t3, c, c);\n"
        "        t3 = mac_cc(q, FR_MOD[4], t4, c, c);\n"
        "        t4 = mac_cc(q, FR_MOD[5], t5, c, c);\n"
        "        t5 = mac_cc(q, FR_MOD[6], t6, c, c);\n"
        "        t6 = mac_cc(q, FR_MOD[7], t7, c, c);\n"
        "        t7 = t8 + c;\n"
        "    }\n"
        "    fe32 res;\n"
        "    res.w[0] = t0; res.w[1] = t1; res.w[2] = t2; res.w[3] = t3;\n"
        "    res.w[4] = t4; res.w[5] = t5; res.w[6] = t6; res.w[7] = t7;\n"
        "    return fr_cond_sub(res);\n"
        "}\n"
        "\n"
        "static inline fe32 fr_inv_fermat(fe32 a) {\n"
        "    if (fe_is_zero(a)) return fe_zero();\n"
        "    fe32 acc = fr_one_mont();\n"
        "    bool started = false;\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (int wi = 7; wi >= 0; wi--) {\n"
        "        uint word = FR_R_MINUS_2[wi];\n"
        "        #pragma clang loop unroll(disable)\n"
        "        for (int bi = 31; bi >= 0; bi--) {\n"
        "            if (started) {\n"
        "                acc = fr_mul(acc, acc);\n"
        "                if (((word >> bi) & 1u) != 0u) {\n"
        "                    acc = fr_mul(acc, a);\n"
        "                }\n"
        "            } else if (((word >> bi) & 1u) != 0u) {\n"
        "                acc = a;\n"
        "                started = true;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
        "\n"
        "struct fr_mul_params {\n"
        "    ulong n;\n"
        "    uint aligned16;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "kernel void zk_fr_mul_kernel(\n"
        "    device const uint *a [[buffer(0)]],\n"
        "    device const uint *b [[buffer(1)]],\n"
        "    device uint *out [[buffer(2)]],\n"
        "    constant fr_mul_params &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if ((ulong)gid >= p.n) return;\n"
        "    fe32 va = (p.aligned16 != 0u) ? load_fe_u4(a, gid) : load_fe_u1(a, gid);\n"
        "    fe32 vb = (p.aligned16 != 0u) ? load_fe_u4(b, gid) : load_fe_u1(b, gid);\n"
        "    fe32 vc = fr_mul(va, vb);\n"
        "    if (p.aligned16 != 0u) store_fe_u4(out, gid, vc);\n"
        "    else store_fe_u1(out, gid, vc);\n"
        "}\n"
        "\n"
        "struct copy_params {\n"
        "    ulong n;\n"
        "    uint aligned16;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "kernel void zk_copy_fe_kernel(\n"
        "    device const uint *in_b [[buffer(0)]],\n"
        "    device uint *out_b [[buffer(1)]],\n"
        "    constant copy_params &p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if ((ulong)gid >= p.n) return;\n"
        "    fe32 v = (p.aligned16 != 0u) ? load_fe_u4(in_b, gid) : load_fe_u1(in_b, gid);\n"
        "    if (p.aligned16 != 0u) store_fe_u4(out_b, gid, v);\n"
        "    else store_fe_u1(out_b, gid, v);\n"
        "}\n"
        "\n"
        "struct fr_inv_params {\n"
        "    ulong n;\n"
        "    uint chunk;\n"
        "    uint m_threads;\n"
        "    uint aligned16;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "// Coalesced warp-strided index mapping:\n"
        "// Thread gid belongs to warp wg = gid >> 5, simd index ln = gid & 31.\n"
        "// Warp wg owns contiguous span [wg * 32 * chunk, (wg + 1) * 32 * chunk).\n"
        "// Step j accesses wg * 32 * chunk + j * 32 + ln -> 100% coalesced across warp!\n"
        "static inline ulong inv_elem_idx(uint gid, uint j, uint chunk) {\n"
        "    ulong wg = (ulong)(gid >> 5);\n"
        "    ulong ln = (ulong)(gid & 31u);\n"
        "    return wg * (ulong)(32u * chunk) + (ulong)j * 32ul + ln;\n"
        "}\n"
        "\n"
        "kernel void zk_fr_inv_chunk_fwd(\n"
        "    device const uint *in_b [[buffer(0)]],\n"
        "    device uint *pref_b [[buffer(1)]],\n"
        "    device uint *cprod_b [[buffer(2)]],\n"
        "    constant fr_inv_params &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.m_threads) return;\n"
        "    ulong first = inv_elem_idx(gid, 0u, p.chunk);\n"
        "    if (first >= p.n) {\n"
        "        store_fe_u4(cprod_b, gid, fr_one_mont());\n"
        "        return;\n"
        "    }\n"
        "    fe32 acc = fr_one_mont();\n"
        "    for (uint j = 0u; j < p.chunk; j++) {\n"
        "        ulong idx = first + (ulong)j * 32ul;\n"
        "        if (idx >= p.n) break;\n"
        "        store_fe_u4(pref_b, idx, acc);\n"
        "        fe32 v = (p.aligned16 != 0u) ? load_fe_u4(in_b, idx) : load_fe_u1(in_b, idx);\n"
        "        if (!fe_is_zero(v)) {\n"
        "            acc = fr_mul(acc, v);\n"
        "        }\n"
        "    }\n"
        "    store_fe_u4(cprod_b, gid, acc);\n"
        "}\n"
        "\n"
        "kernel void zk_fr_inv_chunk_bwd(\n"
        "    device const uint *in_b [[buffer(0)]],\n"
        "    device const uint *pref_b [[buffer(1)]],\n"
        "    device const uint *cprod_inv_b [[buffer(2)]],\n"
        "    device uint *out_b [[buffer(3)]],\n"
        "    constant fr_inv_params &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    ulong first = inv_elem_idx(gid, 0u, p.chunk);\n"
        "    if (first >= p.n) return;\n"
        "    uint count = 0u;\n"
        "    for (uint j = 0u; j < p.chunk; j++) {\n"
        "        if (first + (ulong)j * 32ul >= p.n) break;\n"
        "        count = j + 1u;\n"
        "    }\n"
        "    fe32 inv = load_fe_u4(cprod_inv_b, gid);\n"
        "    for (int j = (int)count - 1; j >= 0; j--) {\n"
        "        ulong idx = first + (ulong)j * 32ul;\n"
        "        fe32 v = (p.aligned16 != 0u) ? load_fe_u4(in_b, idx) : load_fe_u1(in_b, idx);\n"
        "        if (fe_is_zero(v)) {\n"
        "            fe32 z = fe_zero();\n"
        "            if (p.aligned16 != 0u) store_fe_u4(out_b, idx, z);\n"
        "            else store_fe_u1(out_b, idx, z);\n"
        "        } else {\n"
        "            fe32 pf = load_fe_u4(pref_b, idx);\n"
        "            fe32 r = fr_mul(inv, pf);\n"
        "            inv = fr_mul(inv, v);\n"
        "            if (p.aligned16 != 0u) store_fe_u4(out_b, idx, r);\n"
        "            else store_fe_u1(out_b, idx, r);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Single-pass chunked Montgomery batch inversion (used for small n or top level).\n"
        "kernel void zk_fr_inv_single_kernel(\n"
        "    device const uint *in_b [[buffer(0)]],\n"
        "    device uint *pref_b [[buffer(1)]],\n"
        "    device uint *out_b [[buffer(2)]],\n"
        "    constant fr_inv_params &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    ulong first = inv_elem_idx(gid, 0u, p.chunk);\n"
        "    if (first >= p.n) return;\n"
        "    fe32 acc = fr_one_mont();\n"
        "    uint count = 0u;\n"
        "    for (uint j = 0u; j < p.chunk; j++) {\n"
        "        ulong idx = first + (ulong)j * 32ul;\n"
        "        if (idx >= p.n) break;\n"
        "        store_fe_u4(pref_b, idx, acc);\n"
        "        fe32 v = (p.aligned16 != 0u) ? load_fe_u4(in_b, idx) : load_fe_u1(in_b, idx);\n"
        "        if (!fe_is_zero(v)) {\n"
        "            acc = fr_mul(acc, v);\n"
        "        }\n"
        "        count = j + 1u;\n"
        "    }\n"
        "    fe32 inv = fr_inv_fermat(acc);\n"
        "    for (int j = (int)count - 1; j >= 0; j--) {\n"
        "        ulong idx = first + (ulong)j * 32ul;\n"
        "        fe32 v = (p.aligned16 != 0u) ? load_fe_u4(in_b, idx) : load_fe_u1(in_b, idx);\n"
        "        if (fe_is_zero(v)) {\n"
        "            fe32 z = fe_zero();\n"
        "            if (p.aligned16 != 0u) store_fe_u4(out_b, idx, z);\n"
        "            else store_fe_u1(out_b, idx, z);\n"
        "        } else {\n"
        "            fe32 pf = load_fe_u4(pref_b, idx);\n"
        "            fe32 r = fr_mul(inv, pf);\n"
        "            inv = fr_mul(inv, v);\n"
        "            if (p.aligned16 != 0u) store_fe_u4(out_b, idx, r);\n"
        "            else store_fe_u1(out_b, idx, r);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Cyclic BN254 Fr NTT / INTT (TG-resident <= 1024 + Four-Step Bailey <= 2^20)\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "struct ntt_small_params {\n"
        "    uint n;\n"
        "    uint logn;\n"
        "    uint batch;\n"
        "    uint is_inv;\n"
        "    uint apply_scale;\n"
        "    uint apply_fs_tw;\n"
        "    uint row_offset;\n"
        "    uint aligned16;\n"
        "    uint n_inv_mont[8];\n"
        "};\n"
        "\n"
        "static inline uint bitrev_u(uint x, uint bits) {\n"
        "    uint r = 0u;\n"
        "    for (uint i = 0u; i < bits; i++) {\n"
        "        r = (r << 1) | (x & 1u);\n"
        "        x >>= 1;\n"
        "    }\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline uint swz_ntt(uint idx, uint mask) {\n"
        "    return idx ^ ((idx >> 5) & mask);\n"
        "}\n"
        "\n"
        "static inline void ntt_sm_write(threadgroup uint *sm, uint cap, uint swz_mask,\n"
        "                                uint idx, fe32 v) {\n"
        "    uint s = swz_ntt(idx, swz_mask);\n"
        "    for (uint k = 0u; k < 8u; k++) sm[k * cap + s] = v.w[k];\n"
        "}\n"
        "\n"
        "static inline fe32 ntt_sm_read(threadgroup const uint *sm, uint cap,\n"
        "                               uint swz_mask, uint idx) {\n"
        "    uint s = swz_ntt(idx, swz_mask);\n"
        "    fe32 v;\n"
        "    for (uint k = 0u; k < 8u; k++) v.w[k] = sm[k * cap + s];\n"
        "    return v;\n"
        "}\n"
        "\n"
        "static inline void ntt_tg_body(\n"
        "    device const uint *in_b,\n"
        "    device uint *out_b,\n"
        "    device const uint *tw_small,\n"
        "    device const uint *tw_fs_lo,\n"
        "    device const uint *tw_fs_hi,\n"
        "    constant ntt_small_params &p,\n"
        "    threadgroup uint *sm,\n"
        "    uint cap,\n"
        "    uint swz_mask,\n"
        "    uint lid,\n"
        "    uint tgsz,\n"
        "    uint tgid)\n"
        "{\n"
        "    if (tgid >= p.batch) return;\n"
        "    const uint n = p.n;\n"
        "    const ulong poly_base = (ulong)tgid * (ulong)n;\n"
        "\n"
        "    // Coalesced load into TG SRAM (bit-reversed on load for forward CT).\n"
        "    for (uint i = lid; i < n; i += tgsz) {\n"
        "        fe32 v = (p.aligned16 != 0u) ? load_fe_u4(in_b, poly_base + (ulong)i)\n"
        "                                     : load_fe_u1(in_b, poly_base + (ulong)i);\n"
        "        uint dst = (p.is_inv == 0u) ? bitrev_u(i, p.logn) : i;\n"
        "        ntt_sm_write(sm, cap, swz_mask, dst, v);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (p.is_inv == 0u) {\n"
        "        // Cooley-Tukey DIT forward NTT.\n"
        "        #pragma clang loop unroll(disable)\n"
        "        for (uint stage = 0u; stage < p.logn; stage++) {\n"
        "            const uint half_w = 1u << stage;\n"
        "            const uint m = half_w << 1;\n"
        "            const uint step = n >> (stage + 1u);\n"
        "            const uint n_bf = n >> 1;\n"
        "            #pragma clang loop unroll(disable)\n"
        "            for (uint bf = lid; bf < n_bf; bf += tgsz) {\n"
        "                const uint grp = bf >> stage;\n"
        "                const uint j = bf & (half_w - 1u);\n"
        "                const uint i0 = grp * m + j;\n"
        "                const uint i1 = i0 + half_w;\n"
        "                fe32 u = ntt_sm_read(sm, cap, swz_mask, i0);\n"
        "                fe32 v = ntt_sm_read(sm, cap, swz_mask, i1);\n"
        "                if (j != 0u) {\n"
        "                    fe32 w = load_fe_u4(tw_small, (ulong)(j * step));\n"
        "                    v = fr_mul(v, w);\n"
        "                }\n"
        "                ntt_sm_write(sm, cap, swz_mask, i0, fr_add(u, v));\n"
        "                ntt_sm_write(sm, cap, swz_mask, i1, fr_sub(u, v));\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    } else {\n"
        "        // Gentleman-Sande DIF inverse NTT.\n"
        "        #pragma clang loop unroll(disable)\n"
        "        for (int stage = (int)p.logn - 1; stage >= 0; stage--) {\n"
        "            const uint half_w = 1u << stage;\n"
        "            const uint m = half_w << 1;\n"
        "            const uint step = n >> (stage + 1u);\n"
        "            const uint n_bf = n >> 1;\n"
        "            #pragma clang loop unroll(disable)\n"
        "            for (uint bf = lid; bf < n_bf; bf += tgsz) {\n"
        "                const uint grp = bf >> stage;\n"
        "                const uint j = bf & (half_w - 1u);\n"
        "                const uint i0 = grp * m + j;\n"
        "                const uint i1 = i0 + half_w;\n"
        "                fe32 u = ntt_sm_read(sm, cap, swz_mask, i0);\n"
        "                fe32 v = ntt_sm_read(sm, cap, swz_mask, i1);\n"
        "                fe32 a = fr_add(u, v);\n"
        "                fe32 b = fr_sub(u, v);\n"
        "                if (j != 0u) {\n"
        "                    fe32 w = load_fe_u4(tw_small, (ulong)(j * step));\n"
        "                    b = fr_mul(b, w);\n"
        "                }\n"
        "                ntt_sm_write(sm, cap, swz_mask, i0, a);\n"
        "                ntt_sm_write(sm, cap, swz_mask, i1, b);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    fe32 scale;\n"
        "    for (int k = 0; k < 8; k++) scale.w[k] = p.n_inv_mont[k];\n"
        "    const uint j2 = p.row_offset + tgid;\n"
        "\n"
        "    // Coalesced global store (reads bitrev for inverse so output is natural).\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (uint i = lid; i < n; i += tgsz) {\n"
        "        uint src = (p.is_inv != 0u) ? bitrev_u(i, p.logn) : i;\n"
        "        fe32 v = ntt_sm_read(sm, cap, swz_mask, src);\n"
        "        if (p.apply_fs_tw != 0u && i != 0u && j2 != 0u) {\n"
        "            uint e = j2 * i;\n"
        "            fe32 wh = load_fe_u4(tw_fs_hi, (ulong)(e >> 10));\n"
        "            fe32 wl = load_fe_u4(tw_fs_lo, (ulong)(e & 1023u));\n"
        "            v = fr_mul(v, fr_mul(wh, wl));\n"
        "        }\n"
        "        if (p.apply_scale != 0u) {\n"
        "            v = fr_mul(v, scale);\n"
        "        }\n"
        "        if (p.aligned16 != 0u) store_fe_u4(out_b, poly_base + (ulong)i, v);\n"
        "        else store_fe_u1(out_b, poly_base + (ulong)i, v);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void zk_ntt_256_kernel(\n"
        "    device const uint *in_b [[buffer(0)]],\n"
        "    device uint *out_b [[buffer(1)]],\n"
        "    device const uint *tw_small [[buffer(2)]],\n"
        "    device const uint *tw_fs_lo [[buffer(3)]],\n"
        "    device const uint *tw_fs_hi [[buffer(4)]],\n"
        "    constant ntt_small_params &p [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint tgsz [[threads_per_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    threadgroup uint sm[8 * 256];\n"
        "    ntt_tg_body(in_b, out_b, tw_small, tw_fs_lo, tw_fs_hi, p, sm, 256u, 7u,\n"
        "                lid, tgsz, tgid);\n"
        "}\n"
        "\n"
        "kernel void zk_ntt_512_kernel(\n"
        "    device const uint *in_b [[buffer(0)]],\n"
        "    device uint *out_b [[buffer(1)]],\n"
        "    device const uint *tw_small [[buffer(2)]],\n"
        "    device const uint *tw_fs_lo [[buffer(3)]],\n"
        "    device const uint *tw_fs_hi [[buffer(4)]],\n"
        "    constant ntt_small_params &p [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint tgsz [[threads_per_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    threadgroup uint sm[8 * 512];\n"
        "    ntt_tg_body(in_b, out_b, tw_small, tw_fs_lo, tw_fs_hi, p, sm, 512u, 15u,\n"
        "                lid, tgsz, tgid);\n"
        "}\n"
        "\n"
        "kernel void zk_ntt_1024_kernel(\n"
        "    device const uint *in_b [[buffer(0)]],\n"
        "    device uint *out_b [[buffer(1)]],\n"
        "    device const uint *tw_small [[buffer(2)]],\n"
        "    device const uint *tw_fs_lo [[buffer(3)]],\n"
        "    device const uint *tw_fs_hi [[buffer(4)]],\n"
        "    constant ntt_small_params &p [[buffer(5)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint tgsz [[threads_per_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    threadgroup uint sm[8 * 1024];\n"
        "    ntt_tg_body(in_b, out_b, tw_small, tw_fs_lo, tw_fs_hi, p, sm, 1024u, 31u,\n"
        "                lid, tgsz, tgid);\n"
        "}\n"
        "\n"
        "// Tiled 8x8 transpose supporting full or rectangular column sub-slabs:\n"
        "// src has layout [src_rows][src_cols], reads rows [0, rows) & cols [0, cols),\n"
        "// writes dst[col * dst_stride + row] (or transposed back when dir == 1).\n"
        "struct tr_params {\n"
        "    uint rows;\n"
        "    uint cols;\n"
        "    uint src_stride;\n"
        "    uint dst_stride;\n"
        "    uint batch;\n"
        "    uint src_poly_stride;\n"
        "    uint dst_poly_stride;\n"
        "    uint aligned16;\n"
        "};\n"
        "\n"
        "kernel void zk_transpose_fe_kernel(\n"
        "    device const uint *src [[buffer(0)]],\n"
        "    device uint *dst [[buffer(1)]],\n"
        "    constant tr_params &p [[buffer(2)]],\n"
        "    uint3 tid [[thread_position_in_threadgroup]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    threadgroup uint tile[8][9][8];\n"
        "    const uint b = tgid.z;\n"
        "    if (b >= p.batch) return;\n"
        "    const ulong sbase = (ulong)b * (ulong)p.src_poly_stride;\n"
        "    const ulong dbase = (ulong)b * (ulong)p.dst_poly_stride;\n"
        "    const uint r0 = tgid.y * 8u + tid.y;\n"
        "    const uint c0 = tgid.x * 8u + tid.x;\n"
        "    if (r0 < p.rows && c0 < p.cols) {\n"
        "        ulong sidx = sbase + (ulong)r0 * (ulong)p.src_stride + (ulong)c0;\n"
        "        fe32 v = (p.aligned16 != 0u) ? load_fe_u4(src, sidx)\n"
        "                                     : load_fe_u1(src, sidx);\n"
        "        for (int k = 0; k < 8; k++) tile[tid.y][tid.x][k] = v.w[k];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint r1 = tgid.x * 8u + tid.y;\n"
        "    const uint c1 = tgid.y * 8u + tid.x;\n"
        "    if (r1 < p.cols && c1 < p.rows) {\n"
        "        fe32 v;\n"
        "        for (int k = 0; k < 8; k++) v.w[k] = tile[tid.x][tid.y][k];\n"
        "        ulong didx = dbase + (ulong)r1 * (ulong)p.dst_stride + (ulong)c1;\n"
        "        if (p.aligned16 != 0u) store_fe_u4(dst, didx, v);\n"
        "        else store_fe_u1(dst, didx, v);\n"
        "    }\n"
        "}\n"
        "";
}

// ---------------------------------------------------------------------------
// Metal Shader Library 2: BN254 Fq & Signed-Window Radix-Sorted Pippenger MSM
// ---------------------------------------------------------------------------

static NSString *zk_msm_metal_source(void)
{
    return @""
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct fe32 {\n"
        "    uint w[8];\n"
        "};\n"
        "\n"
        "struct g1_aff {\n"
        "    fe32 x;\n"
        "    fe32 y;\n"
        "};\n"
        "\n"
        "struct g1_xyzz {\n"
        "    fe32 x;\n"
        "    fe32 y;\n"
        "    fe32 zz;\n"
        "    fe32 zzz;\n"
        "};\n"
        "\n"
        "constant uint FQ_MOD[8] = {\n"
        "    0xd87cfd47u, 0x3c208c16u, 0x6871ca8du, 0x97816a91u,\n"
        "    0x8181585du, 0xb85045b6u, 0xe131a029u, 0x30644e72u\n"
        "};\n"
        "constant uint FQ_INV32 = 0xe4866389u;\n"
        "constant uint FQ_R[8] = {\n"
        "    0xc58f0d9du, 0xd35d438du, 0xf5c70b3du, 0x0a78eb28u,\n"
        "    0x7879462cu, 0x666ea36fu, 0x9a07df2fu, 0x0e0a77c1u\n"
        "};\n"
        "constant uint FQ_R2[8] = {\n"
        "    0x538afa89u, 0xf32cfc5bu, 0xd44501fbu, 0xb5e71911u,\n"
        "    0x0a417ff6u, 0x47ab1effu, 0xcab8351fu, 0x06d89f71u\n"
        "};\n"
        "constant uint FQ_P_MINUS_2[8] = {\n"
        "    0xd87cfd45u, 0x3c208c16u, 0x6871ca8du, 0x97816a91u,\n"
        "    0x8181585du, 0xb85045b6u, 0xe131a029u, 0x30644e72u\n"
        "};\n"
        "\n"
        "static inline uint mac_cc(uint a, uint b, uint x, uint y, thread uint &hi_out) {\n"
        "    ulong p = (ulong)a * (ulong)b + (ulong)x + (ulong)y;\n"
        "    hi_out = (uint)(p >> 32);\n"
        "    return (uint)p;\n"
        "}\n"
        "\n"
        "static inline fe32 fe_zero() {\n"
        "    fe32 z;\n"
        "    for (int i = 0; i < 8; i++) z.w[i] = 0u;\n"
        "    return z;\n"
        "}\n"
        "\n"
        "static inline fe32 fq_one_mont() {\n"
        "    fe32 r;\n"
        "    for (int i = 0; i < 8; i++) r.w[i] = FQ_R[i];\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline fe32 fq_r2() {\n"
        "    fe32 r;\n"
        "    for (int i = 0; i < 8; i++) r.w[i] = FQ_R2[i];\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline fe32 fe_one_std() {\n"
        "    fe32 r = fe_zero();\n"
        "    r.w[0] = 1u;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline bool fe_is_zero(fe32 a) {\n"
        "    return (a.w[0] | a.w[1] | a.w[2] | a.w[3] |\n"
        "            a.w[4] | a.w[5] | a.w[6] | a.w[7]) == 0u;\n"
        "}\n"
        "\n"
        "static inline fe32 load_fe_u1(device const uint *base, ulong elem_idx) {\n"
        "    device const uint *p = base + elem_idx * 8ul;\n"
        "    fe32 r;\n"
        "    for (int i = 0; i < 8; i++) r.w[i] = p[i];\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline void store_fe_u1(device uint *base, ulong elem_idx, fe32 v) {\n"
        "    device uint *p = base + elem_idx * 8ul;\n"
        "    for (int i = 0; i < 8; i++) p[i] = v.w[i];\n"
        "}\n"
        "\n"
        "static inline fe32 load_fe_u4(device const uint *base, ulong elem_idx) {\n"
        "    device const uint4 *p = (device const uint4 *)(base + elem_idx * 8ul);\n"
        "    uint4 v0 = p[0];\n"
        "    uint4 v1 = p[1];\n"
        "    fe32 r;\n"
        "    r.w[0] = v0.x; r.w[1] = v0.y; r.w[2] = v0.z; r.w[3] = v0.w;\n"
        "    r.w[4] = v1.x; r.w[5] = v1.y; r.w[6] = v1.z; r.w[7] = v1.w;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline void store_fe_u4(device uint *base, ulong elem_idx, fe32 v) {\n"
        "    device uint4 *p = (device uint4 *)(base + elem_idx * 8ul);\n"
        "    p[0] = uint4(v.w[0], v.w[1], v.w[2], v.w[3]);\n"
        "    p[1] = uint4(v.w[4], v.w[5], v.w[6], v.w[7]);\n"
        "}\n"
        "\n"
        "static inline fe32 fq_cond_sub(fe32 a) {\n"
        "    fe32 d;\n"
        "    ulong bw = 0ul;\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        ulong ai = (ulong)a.w[i];\n"
        "        ulong sub = (ulong)FQ_MOD[i] + bw;\n"
        "        d.w[i] = (uint)(ai - sub);\n"
        "        bw = (ai < sub) ? 1ul : 0ul;\n"
        "    }\n"
        "    fe32 r;\n"
        "    for (int i = 0; i < 8; i++) r.w[i] = (bw != 0ul) ? a.w[i] : d.w[i];\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline fe32 fq_add(fe32 a, fe32 b) {\n"
        "    fe32 s;\n"
        "    ulong cy = 0ul;\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        ulong sum = (ulong)a.w[i] + (ulong)b.w[i] + cy;\n"
        "        s.w[i] = (uint)sum;\n"
        "        cy = sum >> 32;\n"
        "    }\n"
        "    return fq_cond_sub(s);\n"
        "}\n"
        "\n"
        "static inline fe32 fq_sub(fe32 a, fe32 b) {\n"
        "    fe32 d;\n"
        "    ulong bw = 0ul;\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        ulong ai = (ulong)a.w[i];\n"
        "        ulong sub = (ulong)b.w[i] + bw;\n"
        "        d.w[i] = (uint)(ai - sub);\n"
        "        bw = (ai < sub) ? 1ul : 0ul;\n"
        "    }\n"
        "    if (bw != 0ul) {\n"
        "        ulong cy = 0ul;\n"
        "        for (int i = 0; i < 8; i++) {\n"
        "            ulong sum = (ulong)d.w[i] + (ulong)FQ_MOD[i] + cy;\n"
        "            d.w[i] = (uint)sum;\n"
        "            cy = sum >> 32;\n"
        "        }\n"
        "    }\n"
        "    return d;\n"
        "}\n"
        "\n"
        "static inline fe32 fq_neg(fe32 a) {\n"
        "    if (fe_is_zero(a)) return fe_zero();\n"
        "    fe32 m;\n"
        "    for (int i = 0; i < 8; i++) m.w[i] = FQ_MOD[i];\n"
        "    return fq_sub(m, a);\n"
        "}\n"
        "\n"
        "static inline fe32 fq_dbl(fe32 a) { return fq_add(a, a); }\n"
        "\n"
        "static inline fe32 fq_mul(fe32 a, fe32 b) {\n"
        "    uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;\n"
        "    uint t4 = 0u, t5 = 0u, t6 = 0u, t7 = 0u;\n"
        "    #pragma clang loop unroll(full)\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        uint ai = a.w[i];\n"
        "        uint c = 0u;\n"
        "        t0 = mac_cc(ai, b.w[0], t0, 0u, c);\n"
        "        t1 = mac_cc(ai, b.w[1], t1, c, c);\n"
        "        t2 = mac_cc(ai, b.w[2], t2, c, c);\n"
        "        t3 = mac_cc(ai, b.w[3], t3, c, c);\n"
        "        t4 = mac_cc(ai, b.w[4], t4, c, c);\n"
        "        t5 = mac_cc(ai, b.w[5], t5, c, c);\n"
        "        t6 = mac_cc(ai, b.w[6], t6, c, c);\n"
        "        t7 = mac_cc(ai, b.w[7], t7, c, c);\n"
        "        uint t8 = c;\n"
        "\n"
        "        uint q = t0 * FQ_INV32;\n"
        "        (void)mac_cc(q, FQ_MOD[0], t0, 0u, c);\n"
        "        t0 = mac_cc(q, FQ_MOD[1], t1, c, c);\n"
        "        t1 = mac_cc(q, FQ_MOD[2], t2, c, c);\n"
        "        t2 = mac_cc(q, FQ_MOD[3], t3, c, c);\n"
        "        t3 = mac_cc(q, FQ_MOD[4], t4, c, c);\n"
        "        t4 = mac_cc(q, FQ_MOD[5], t5, c, c);\n"
        "        t5 = mac_cc(q, FQ_MOD[6], t6, c, c);\n"
        "        t6 = mac_cc(q, FQ_MOD[7], t7, c, c);\n"
        "        t7 = t8 + c;\n"
        "    }\n"
        "    fe32 res;\n"
        "    res.w[0] = t0; res.w[1] = t1; res.w[2] = t2; res.w[3] = t3;\n"
        "    res.w[4] = t4; res.w[5] = t5; res.w[6] = t6; res.w[7] = t7;\n"
        "    return fq_cond_sub(res);\n"
        "}\n"
        "\n"
        "static inline fe32 fq_sqr(fe32 a) { return fq_mul(a, a); }\n"
        "\n"
        "static inline fe32 fq_inv_fermat(fe32 a) {\n"
        "    if (fe_is_zero(a)) return fe_zero();\n"
        "    fe32 acc = fq_one_mont();\n"
        "    bool started = false;\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (int wi = 7; wi >= 0; wi--) {\n"
        "        uint word = FQ_P_MINUS_2[wi];\n"
        "        #pragma clang loop unroll(disable)\n"
        "        for (int bi = 31; bi >= 0; bi--) {\n"
        "            if (started) {\n"
        "                acc = fq_mul(acc, acc);\n"
        "                if (((word >> bi) & 1u) != 0u) acc = fq_mul(acc, a);\n"
        "            } else if (((word >> bi) & 1u) != 0u) {\n"
        "                acc = a;\n"
        "                started = true;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
        "\n"
        "static inline g1_xyzz xyzz_inf() {\n"
        "    g1_xyzz o;\n"
        "    o.x = fe_zero(); o.y = fe_zero(); o.zz = fe_zero(); o.zzz = fe_zero();\n"
        "    return o;\n"
        "}\n"
        "\n"
        "static inline g1_xyzz load_xyzz(device const uint *buf, ulong idx) {\n"
        "    g1_xyzz p;\n"
        "    p.x = load_fe_u4(buf, idx * 4ul + 0ul);\n"
        "    p.y = load_fe_u4(buf, idx * 4ul + 1ul);\n"
        "    p.zz = load_fe_u4(buf, idx * 4ul + 2ul);\n"
        "    p.zzz = load_fe_u4(buf, idx * 4ul + 3ul);\n"
        "    return p;\n"
        "}\n"
        "\n"
        "static inline void store_xyzz(device uint *buf, ulong idx, g1_xyzz p) {\n"
        "    store_fe_u4(buf, idx * 4ul + 0ul, p.x);\n"
        "    store_fe_u4(buf, idx * 4ul + 1ul, p.y);\n"
        "    store_fe_u4(buf, idx * 4ul + 2ul, p.zz);\n"
        "    store_fe_u4(buf, idx * 4ul + 3ul, p.zzz);\n"
        "}\n"
        "\n"
        "static __attribute__((noinline)) void xyzz_dbl_into(thread const g1_xyzz &p, thread g1_xyzz &r) {\n"
        "    if (fe_is_zero(p.zz) || fe_is_zero(p.y)) { r = xyzz_inf(); return; }\n"
        "    fe32 u = fq_dbl(p.y);\n"
        "    fe32 v = fq_sqr(u);\n"
        "    fe32 w = fq_mul(u, v);\n"
        "    fe32 s = fq_mul(p.x, v);\n"
        "    fe32 xx = fq_sqr(p.x);\n"
        "    fe32 m = fq_add(fq_dbl(xx), xx);\n"
        "    fe32 x3 = fq_sub(fq_sqr(m), fq_dbl(s));\n"
        "    fe32 y3 = fq_sub(fq_mul(m, fq_sub(s, x3)), fq_mul(w, p.y));\n"
        "    r.x = x3; r.y = y3; r.zz = fq_mul(v, p.zz); r.zzz = fq_mul(w, p.zzz);\n"
        "}\n"
        "\n"
        "static inline g1_xyzz xyzz_dbl(g1_xyzz p) {\n"
        "    g1_xyzz r;\n"
        "    xyzz_dbl_into(p, r);\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline g1_xyzz xyzz_mdbl(g1_aff p) {\n"
        "    if ((fe_is_zero(p.x) && fe_is_zero(p.y)) || fe_is_zero(p.y)) return xyzz_inf();\n"
        "    fe32 u = fq_dbl(p.y);\n"
        "    fe32 v = fq_sqr(u);\n"
        "    fe32 w = fq_mul(u, v);\n"
        "    fe32 s = fq_mul(p.x, v);\n"
        "    fe32 xx = fq_sqr(p.x);\n"
        "    fe32 m = fq_add(fq_dbl(xx), xx);\n"
        "    fe32 x3 = fq_sub(fq_sqr(m), fq_dbl(s));\n"
        "    fe32 y3 = fq_sub(fq_mul(m, fq_sub(s, x3)), fq_mul(w, p.y));\n"
        "    g1_xyzz r;\n"
        "    r.x = x3; r.y = y3; r.zz = v; r.zzz = w;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline g1_xyzz xyzz_madd(g1_xyzz p1, g1_aff p2) {\n"
        "    if (fe_is_zero(p2.x) && fe_is_zero(p2.y)) return p1;\n"
        "    if (fe_is_zero(p1.zz)) {\n"
        "        g1_xyzz r;\n"
        "        r.x = p2.x; r.y = p2.y; r.zz = fq_one_mont(); r.zzz = fq_one_mont();\n"
        "        return r;\n"
        "    }\n"
        "    fe32 u2 = fq_mul(p2.x, p1.zz);\n"
        "    fe32 s2 = fq_mul(p2.y, p1.zzz);\n"
        "    fe32 dp = fq_sub(u2, p1.x);\n"
        "    fe32 dr = fq_sub(s2, p1.y);\n"
        "    if (fe_is_zero(dp)) {\n"
        "        if (fe_is_zero(dr)) return xyzz_mdbl(p2);\n"
        "        return xyzz_inf();\n"
        "    }\n"
        "    fe32 pp = fq_sqr(dp);\n"
        "    fe32 ppp = fq_mul(dp, pp);\n"
        "    fe32 q = fq_mul(p1.x, pp);\n"
        "    fe32 x3 = fq_sub(fq_sub(fq_sqr(dr), ppp), fq_dbl(q));\n"
        "    fe32 y3 = fq_sub(fq_mul(dr, fq_sub(q, x3)), fq_mul(p1.y, ppp));\n"
        "    g1_xyzz r;\n"
        "    r.x = x3; r.y = y3; r.zz = fq_mul(p1.zz, pp); r.zzz = fq_mul(p1.zzz, ppp);\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static __attribute__((noinline)) void xyzz_add_into(thread const g1_xyzz &p1, thread const g1_xyzz &p2, thread g1_xyzz &r) {\n"
        "    if (fe_is_zero(p1.zz)) { r = p2; return; }\n"
        "    if (fe_is_zero(p2.zz)) { r = p1; return; }\n"
        "    fe32 u1 = fq_mul(p1.x, p2.zz);\n"
        "    fe32 u2 = fq_mul(p2.x, p1.zz);\n"
        "    fe32 s1 = fq_mul(p1.y, p2.zzz);\n"
        "    fe32 s2 = fq_mul(p2.y, p1.zzz);\n"
        "    fe32 dp = fq_sub(u2, u1);\n"
        "    fe32 dr = fq_sub(s2, s1);\n"
        "    if (fe_is_zero(dp)) {\n"
        "        if (fe_is_zero(dr)) { xyzz_dbl_into(p1, r); return; }\n"
        "        r = xyzz_inf(); return;\n"
        "    }\n"
        "    fe32 pp = fq_sqr(dp);\n"
        "    fe32 ppp = fq_mul(dp, pp);\n"
        "    fe32 q = fq_mul(u1, pp);\n"
        "    fe32 x3 = fq_sub(fq_sub(fq_sqr(dr), ppp), fq_dbl(q));\n"
        "    fe32 y3 = fq_sub(fq_mul(dr, fq_sub(q, x3)), fq_mul(s1, ppp));\n"
        "    r.x = x3; r.y = y3;\n"
        "    r.zz = fq_mul(fq_mul(p1.zz, p2.zz), pp);\n"
        "    r.zzz = fq_mul(fq_mul(p1.zzz, p2.zzz), ppp);\n"
        "}\n"
        "\n"
        "static inline g1_xyzz xyzz_add(g1_xyzz p1, g1_xyzz p2) {\n"
        "    g1_xyzz r;\n"
        "    xyzz_add_into(p1, p2, r);\n"
        "    return r;\n"
        "}\n"
        "\n"
        "struct msm_prep_params {\n"
        "    uint n;\n"
        "    uint c_bits;\n"
        "    uint n_wins;\n"
        "    uint n_buckets;\n"
        "    uint aligned16;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "static inline uint extract_c_bits(fe32 s, uint bit_off, uint c_bits) {\n"
        "    if (bit_off >= 256u) return 0u;\n"
        "    uint wi = bit_off >> 5;\n"
        "    uint bi = bit_off & 31u;\n"
        "    uint v = s.w[wi] >> bi;\n"
        "    if (bi + c_bits > 32u && wi + 1u < 8u) {\n"
        "        v |= s.w[wi + 1u] << (32u - bi);\n"
        "    }\n"
        "    return v & ((1u << c_bits) - 1u);\n"
        "}\n"
        "\n"
        "kernel void zk_msm_prep_kernel(\n"
        "    device const uint *scalars [[buffer(0)]],\n"
        "    device const uint *points [[buffer(1)]],\n"
        "    device uint *pts_mont [[buffer(2)]],\n"
        "    device ushort *keys [[buffer(3)]],\n"
        "    device uint *vals [[buffer(4)]],\n"
        "    constant msm_prep_params &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid >= p.n) return;\n"
        "    fe32 px = (p.aligned16 != 0u) ? load_fe_u4(points, (ulong)gid * 2ul + 0ul)\n"
        "                                  : load_fe_u1(points, (ulong)gid * 2ul + 0ul);\n"
        "    fe32 py = (p.aligned16 != 0u) ? load_fe_u4(points, (ulong)gid * 2ul + 1ul)\n"
        "                                  : load_fe_u1(points, (ulong)gid * 2ul + 1ul);\n"
        "    bool is_inf = fe_is_zero(px) && fe_is_zero(py);\n"
        "    if (is_inf) {\n"
        "        store_fe_u4(pts_mont, (ulong)gid * 2ul + 0ul, fe_zero());\n"
        "        store_fe_u4(pts_mont, (ulong)gid * 2ul + 1ul, fe_zero());\n"
        "    } else {\n"
        "        fe32 r2 = fq_r2();\n"
        "        store_fe_u4(pts_mont, (ulong)gid * 2ul + 0ul, fq_mul(px, r2));\n"
        "        store_fe_u4(pts_mont, (ulong)gid * 2ul + 1ul, fq_mul(py, r2));\n"
        "    }\n"
        "    fe32 sc = (p.aligned16 != 0u) ? load_fe_u4(scalars, (ulong)gid)\n"
        "                                  : load_fe_u1(scalars, (ulong)gid);\n"
        "    const uint half_w = 1u << (p.c_bits - 1u);\n"
        "    const uint full = 1u << p.c_bits;\n"
        "    uint carry = 0u;\n"
        "    for (uint w = 0u; w < p.n_wins; w++) {\n"
        "        uint raw = extract_c_bits(sc, w * p.c_bits, p.c_bits);\n"
        "        int val = (int)(raw + carry);\n"
        "        if (val > (int)half_w) {\n"
        "            val -= (int)full;\n"
        "            carry = 1u;\n"
        "        } else {\n"
        "            carry = 0u;\n"
        "        }\n"
        "        ulong dst = (ulong)w * (ulong)p.n + (ulong)gid;\n"
        "        if (is_inf || val == 0) {\n"
        "            keys[dst] = (ushort)p.n_buckets;\n"
        "            vals[dst] = 0u;\n"
        "        } else {\n"
        "            uint neg = (val < 0) ? 1u : 0u;\n"
        "            uint b = (uint)(val < 0 ? -val : val) - 1u;\n"
        "            keys[dst] = (ushort)b;\n"
        "            vals[dst] = (gid << 1) | neg;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Acyclic 2-pass batched LSD radix sort on 16-bit bucket keys per window.\n"
        "struct msm_radix_params {\n"
        "    uint n;\n"
        "    uint n_tiles;\n"
        "    uint n_bins;\n"
        "    uint shift;\n"
        "    uint n_wins;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "kernel void zk_msm_radix_hist(\n"
        "    device const ushort *keys [[buffer(0)]],\n"
        "    device uint *tile_hist [[buffer(1)]],\n"
        "    constant msm_radix_params &p [[buffer(2)]],\n"
        "    uint2 lid2 [[thread_position_in_threadgroup]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    const uint lid = lid2.x;\n"
        "    threadgroup atomic_uint h[256];\n"
        "    if (lid < 256u) atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const uint tile = tgid.x;\n"
        "    const uint w = tgid.y;\n"
        "    const ulong wbase = (ulong)w * (ulong)p.n;\n"
        "    const uint lo = tile * 2048u;\n"
        "    const uint hi = min(lo + 2048u, p.n);\n"
        "    const uint mask = p.n_bins - 1u;\n"
        "    for (uint i = lo + lid; i < hi; i += 256u) {\n"
        "        uint d = ((uint)keys[wbase + (ulong)i] >> p.shift) & mask;\n"
        "        atomic_fetch_add_explicit(&h[d], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < p.n_bins) {\n"
        "        ulong out_idx = ((ulong)w * (ulong)p.n_tiles + (ulong)tile) *\n"
        "                            (ulong)p.n_bins +\n"
        "                        (ulong)lid;\n"
        "        tile_hist[out_idx] = atomic_load_explicit(&h[lid], memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Scans tile_hist across tiles for each (bin, w), writing per-tile exclusive\n"
        "// offsets back to tile_hist and total bin counts into bin_totals[w * n_bins + d].\n"
        "kernel void zk_msm_radix_scan_tiles(\n"
        "    device uint *tile_hist [[buffer(0)]],\n"
        "    device uint *bin_totals [[buffer(1)]],\n"
        "    constant msm_radix_params &p [[buffer(2)]],\n"
        "    uint2 lid2 [[thread_position_in_threadgroup]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    const uint lid = lid2.x;\n"
        "    threadgroup uint sm[256];\n"
        "    const uint d = tgid.x;\n"
        "    const uint w = tgid.y;\n"
        "    if (d >= p.n_bins || w >= p.n_wins) return;\n"
        "    const ulong wbase = (ulong)w * (ulong)p.n_tiles * (ulong)p.n_bins;\n"
        "    uint running = 0u;\n"
        "    for (uint base = 0u; base < p.n_tiles; base += 256u) {\n"
        "        uint t = base + lid;\n"
        "        uint val = (t < p.n_tiles)\n"
        "                       ? tile_hist[wbase + (ulong)t * (ulong)p.n_bins + (ulong)d]\n"
        "                       : 0u;\n"
        "        sm[lid] = val;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint off = 1u; off < 256u; off <<= 1) {\n"
        "            uint add = (lid >= off) ? sm[lid - off] : 0u;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sm[lid] += add;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (t < p.n_tiles) {\n"
        "            tile_hist[wbase + (ulong)t * (ulong)p.n_bins + (ulong)d] =\n"
        "                running + sm[lid] - val;\n"
        "        }\n"
        "        running += sm[255];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        bin_totals[(ulong)w * (ulong)p.n_bins + (ulong)d] = running;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Exclusive prefix sum of bin_totals[w * n_bins + 0..n_bins-1].\n"
        "kernel void zk_msm_radix_scan_bins(\n"
        "    device uint *bin_totals [[buffer(0)]],\n"
        "    constant msm_radix_params &p [[buffer(1)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    threadgroup uint sm[256];\n"
        "    const uint w = tgid;\n"
        "    if (w >= p.n_wins) return;\n"
        "    const ulong base = (ulong)w * (ulong)p.n_bins;\n"
        "    uint val = (lid < p.n_bins) ? bin_totals[base + (ulong)lid] : 0u;\n"
        "    sm[lid] = val;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint off = 1u; off < 256u; off <<= 1) {\n"
        "        uint add = (lid >= off) ? sm[lid - off] : 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sm[lid] += add;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid < p.n_bins) {\n"
        "        bin_totals[base + (ulong)lid] = sm[lid] - val;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Strictly stable zero-atomic simd_ballot scatter (256 threads, 8 waves/tile).\n"
        "kernel void zk_msm_radix_scatter(\n"
        "    device const ushort *keys_in [[buffer(0)]],\n"
        "    device const uint *vals_in [[buffer(1)]],\n"
        "    device ushort *keys_out [[buffer(2)]],\n"
        "    device uint *vals_out [[buffer(3)]],\n"
        "    device const uint *tile_hist [[buffer(4)]],\n"
        "    device const uint *bin_offs [[buffer(5)]],\n"
        "    constant msm_radix_params &p [[buffer(6)]],\n"
        "    uint2 lid2 [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_tid [[thread_index_in_simdgroup]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    const uint lid = lid2.x;\n"
        "    threadgroup uint sg_cnt[8][256];\n"
        "    threadgroup uint running[256];\n"
        "\n"
        "    const uint tile = tgid.x;\n"
        "    const uint w = tgid.y;\n"
        "    const ulong wbase = (ulong)w * (ulong)p.n;\n"
        "    const uint mask = p.n_bins - 1u;\n"
        "\n"
        "    if (lid < p.n_bins) {\n"
        "        ulong hidx = ((ulong)w * (ulong)p.n_tiles + (ulong)tile) *\n"
        "                         (ulong)p.n_bins +\n"
        "                     (ulong)lid;\n"
        "        running[lid] = bin_offs[(ulong)w * (ulong)p.n_bins + (ulong)lid] +\n"
        "                       tile_hist[hidx];\n"
        "    } else {\n"
        "        running[lid] = 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    const uint lo = tile * 2048u;\n"
        "    const uint hi = min(lo + 2048u, p.n);\n"
        "    const uint sg_mask = (1u << sg_tid) - 1u;\n"
        "\n"
        "    for (uint wave = 0u; wave < 2048u; wave += 256u) {\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            sg_cnt[s][lid] = 0u;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        const uint idx = lo + wave + lid;\n"
        "        const bool active = (idx < hi);\n"
        "        ushort kv = 0u;\n"
        "        uint vv = 0u;\n"
        "        uint d = 0u;\n"
        "        if (active) {\n"
        "            kv = keys_in[wbase + (ulong)idx];\n"
        "            vv = vals_in[wbase + (ulong)idx];\n"
        "            d = ((uint)kv >> p.shift) & mask;\n"
        "        }\n"
        "        uint act_mask = uint(simd_vote::vote_t(simd_ballot(active)));\n"
        "        uint eq = act_mask;\n"
        "        for (uint bit = 0u; bit < 8u; bit++) {\n"
        "            uint b = active ? ((d >> bit) & 1u) : 0u;\n"
        "            uint m = uint(simd_vote::vote_t(simd_ballot(b != 0u)));\n"
        "            eq &= (b != 0u) ? m : ~m;\n"
        "        }\n"
        "        uint intra_rank = popcount(eq & sg_mask);\n"
        "        if (active && sg_tid == ctz(eq)) {\n"
        "            sg_cnt[sg_id][d] = popcount(eq);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        uint base_off = running[lid];\n"
        "        uint sum = 0u;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            uint c = sg_cnt[s][lid];\n"
        "            sg_cnt[s][lid] = base_off + sum;\n"
        "            sum += c;\n"
        "        }\n"
        "        running[lid] = base_off + sum;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (active) {\n"
        "            uint pos = sg_cnt[sg_id][d] + intra_rank;\n"
        "            keys_out[wbase + (ulong)pos] = kv;\n"
        "            vals_out[wbase + (ulong)pos] = vv;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "struct msm_zero_params {\n"
        "    ulong total_buckets;\n"
        "};\n"
        "\n"
        "kernel void zk_msm_zero_buckets(\n"
        "    device uint *buckets [[buffer(0)]],\n"
        "    constant msm_zero_params &p [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if ((ulong)gid >= p.total_buckets) return;\n"
        "    store_xyzz(buckets, (ulong)gid, xyzz_inf());\n"
        "}\n"
        "\n"
        "// Skew-proof fixed-chunk (CHUNK=64) segmented bucket accumulation.\n"
        "// Every bucket that STARTS inside thread t's slice has a unique owner -> writes\n"
        "// directly into buckets[w * n_buckets + k] with zero race. A bucket continuing\n"
        "// across the slice's left boundary is emitted to carry_keys/carry_pts.\n"
        "struct msm_sum_params {\n"
        "    uint n;\n"
        "    uint n_chunks;\n"
        "    uint n_buckets;\n"
        "    uint n_wins;\n"
        "};\n"
        "\n"
        "kernel void zk_msm_bucket_chunk_sum(\n"
        "    device const ushort *keys [[buffer(0)]],\n"
        "    device const uint *vals [[buffer(1)]],\n"
        "    device const uint *pts_mont [[buffer(2)]],\n"
        "    device uint *buckets [[buffer(3)]],\n"
        "    device ushort *carry_keys [[buffer(4)]],\n"
        "    device uint *carry_pts [[buffer(5)]],\n"
        "    constant msm_sum_params &p [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]])\n"
        "{\n"
        "    const uint cidx = gid.x;\n"
        "    const uint w = gid.y;\n"
        "    if (cidx >= p.n_chunks || w >= p.n_wins) return;\n"
        "    const ulong wbase = (ulong)w * (ulong)p.n;\n"
        "    const ulong bbase = (ulong)w * (ulong)p.n_buckets;\n"
        "    const ulong cpos = (ulong)w * (ulong)p.n_chunks + (ulong)cidx;\n"
        "\n"
        "    const uint lo = cidx * 32u;\n"
        "    const uint hi = min(lo + 32u, p.n);\n"
        "    ushort first_key = keys[wbase + (ulong)lo];\n"
        "    if ((uint)first_key >= p.n_buckets) {\n"
        "        carry_keys[cpos] = 0xFFFFu;\n"
        "        return;\n"
        "    }\n"
        "    const bool left_cont = (lo > 0u && keys[wbase + (ulong)(lo - 1u)] == first_key);\n"
        "    ushort cur_key = first_key;\n"
        "    bool cur_is_carry = left_cont;\n"
        "    g1_xyzz acc = xyzz_inf();\n"
        "    bool wrote_carry = false;\n"
        "\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (uint i = lo; i < hi; i++) {\n"
        "        ushort k = keys[wbase + (ulong)i];\n"
        "        if ((uint)k >= p.n_buckets) break;\n"
        "        if (k != cur_key) {\n"
        "            if (cur_is_carry) {\n"
        "                carry_keys[cpos] = cur_key;\n"
        "                store_xyzz(carry_pts, cpos, acc);\n"
        "                wrote_carry = true;\n"
        "            } else {\n"
        "                store_xyzz(buckets, bbase + (ulong)cur_key, acc);\n"
        "            }\n"
        "            cur_key = k;\n"
        "            cur_is_carry = false;\n"
        "            acc = xyzz_inf();\n"
        "        }\n"
        "        uint vv = vals[wbase + (ulong)i];\n"
        "        uint pidx = vv >> 1;\n"
        "        g1_aff pt;\n"
        "        pt.x = load_fe_u4(pts_mont, (ulong)pidx * 2ul + 0ul);\n"
        "        pt.y = load_fe_u4(pts_mont, (ulong)pidx * 2ul + 1ul);\n"
        "        if ((vv & 1u) != 0u) pt.y = fq_neg(pt.y);\n"
        "        acc = xyzz_madd(acc, pt);\n"
        "    }\n"
        "    if (cur_is_carry) {\n"
        "        carry_keys[cpos] = cur_key;\n"
        "        store_xyzz(carry_pts, cpos, acc);\n"
        "        wrote_carry = true;\n"
        "    } else {\n"
        "        store_xyzz(buckets, bbase + (ulong)cur_key, acc);\n"
        "    }\n"
        "    if (!wrote_carry) {\n"
        "        carry_keys[cpos] = 0xFFFFu;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Recursive chunk-64 merge of sorted carry partials into buckets or next carry.\n"
        "struct msm_carry_params {\n"
        "    uint n_in;\n"
        "    uint n_out;\n"
        "    uint n_buckets;\n"
        "    uint n_wins;\n"
        "    uint final_pass;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "kernel void zk_msm_merge_carries(\n"
        "    device const ushort *in_keys [[buffer(0)]],\n"
        "    device const uint *in_pts [[buffer(1)]],\n"
        "    device ushort *out_keys [[buffer(2)]],\n"
        "    device uint *out_pts [[buffer(3)]],\n"
        "    device uint *buckets [[buffer(4)]],\n"
        "    constant msm_carry_params &p [[buffer(5)]],\n"
        "    uint2 gid [[thread_position_in_grid]])\n"
        "{\n"
        "    const uint cidx = gid.x;\n"
        "    const uint w = gid.y;\n"
        "    if (cidx >= p.n_out || w >= p.n_wins) return;\n"
        "    const ulong ibase = (ulong)w * (ulong)p.n_in;\n"
        "    const ulong bbase = (ulong)w * (ulong)p.n_buckets;\n"
        "\n"
        "    const uint lo = (p.final_pass != 0u) ? 0u : (cidx * 64u);\n"
        "    const uint hi = (p.final_pass != 0u) ? p.n_in : min(lo + 64u, p.n_in);\n"
        "\n"
        "    ushort cur_k = 0xFFFFu;\n"
        "    g1_xyzz acc = xyzz_inf();\n"
        "    if (p.final_pass != 0u) {\n"
        "        #pragma clang loop unroll(disable)\n"
        "        for (uint i = lo; i < hi; i++) {\n"
        "            ushort k = in_keys[ibase + (ulong)i];\n"
        "            if (k >= p.n_buckets) continue;\n"
        "            g1_xyzz pt = load_xyzz(in_pts, ibase + (ulong)i);\n"
        "            if (k == cur_k) {\n"
        "                acc = xyzz_add(acc, pt);\n"
        "            } else {\n"
        "                if (cur_k < p.n_buckets) {\n"
        "                    g1_xyzz b = load_xyzz(buckets, bbase + (ulong)cur_k);\n"
        "                    store_xyzz(buckets, bbase + (ulong)cur_k, xyzz_add(b, acc));\n"
        "                }\n"
        "                cur_k = k;\n"
        "                acc = pt;\n"
        "            }\n"
        "        }\n"
        "        if (cur_k < p.n_buckets) {\n"
        "            g1_xyzz b = load_xyzz(buckets, bbase + (ulong)cur_k);\n"
        "            store_xyzz(buckets, bbase + (ulong)cur_k, xyzz_add(b, acc));\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // Non-final pass: emit at most 2 boundary keys (first and last distinct key\n"
        "    // in [lo, hi)) at opos*2 and opos*2+1, flushing all strictly interior keys\n"
        "    // directly into buckets[w * n_buckets + k] with zero races!\n"
        "    const ulong o0 = ((ulong)w * (ulong)p.n_out + (ulong)cidx) * 2ul;\n"
        "    out_keys[o0] = 0xFFFFu;\n"
        "    out_keys[o0 + 1ul] = 0xFFFFu;\n"
        "\n"
        "    uint n_runs = 0u;\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (uint i = lo; i < hi; i++) {\n"
        "        ushort k = in_keys[ibase + (ulong)i];\n"
        "        if (k >= p.n_buckets) continue;\n"
        "        g1_xyzz pt = load_xyzz(in_pts, ibase + (ulong)i);\n"
        "        if (cur_k == 0xFFFFu) {\n"
        "            cur_k = k;\n"
        "            acc = pt;\n"
        "        } else if (k == cur_k) {\n"
        "            acc = xyzz_add(acc, pt);\n"
        "        } else {\n"
        "            if (n_runs == 0u) {\n"
        "                out_keys[o0] = cur_k;\n"
        "                store_xyzz(out_pts, o0, acc);\n"
        "            } else {\n"
        "                g1_xyzz b = load_xyzz(buckets, bbase + (ulong)cur_k);\n"
        "                store_xyzz(buckets, bbase + (ulong)cur_k, xyzz_add(b, acc));\n"
        "            }\n"
        "            n_runs++;\n"
        "            cur_k = k;\n"
        "            acc = pt;\n"
        "        }\n"
        "    }\n"
        "    if (cur_k < p.n_buckets) {\n"
        "        if (n_runs == 0u) {\n"
        "            out_keys[o0] = cur_k;\n"
        "            store_xyzz(out_pts, o0, acc);\n"
        "        } else {\n"
        "            out_keys[o0 + 1ul] = cur_k;\n"
        "            store_xyzz(out_pts, o0 + 1ul, acc);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Parallel running-sum reduction per window: G=64 threads split B buckets into\n"
        "// G slices of L=B/G buckets, compute (s_g, w_g), and reduce in threadgroup.\n"
        "struct msm_reduce_params {\n"
        "    uint n_buckets;\n"
        "    uint n_wins;\n"
        "    uint g_threads;\n"
        "    uint log_l;\n"
        "};\n"
        "\n"
        "kernel void zk_msm_bucket_reduce(\n"
        "    device const uint *buckets [[buffer(0)]],\n"
        "    device uint *win_sums [[buffer(1)]],\n"
        "    device uint *slice_scratch [[buffer(2)]],\n"
        "    constant msm_reduce_params &p [[buffer(3)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    const uint w = tgid;\n"
        "    if (w >= p.n_wins || lid >= p.g_threads) return;\n"
        "    const uint slice_len = p.n_buckets / p.g_threads;\n"
        "    const ulong bbase = (ulong)w * (ulong)p.n_buckets;\n"
        "    const uint lo = lid * slice_len;\n"
        "    const uint hi = lo + slice_len;\n"
        "\n"
        "    g1_xyzz run = xyzz_inf();\n"
        "    g1_xyzz wsum = xyzz_inf();\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (int b = (int)hi - 1; b >= (int)lo; b--) {\n"
        "        g1_xyzz bp = load_xyzz(buckets, bbase + (ulong)b);\n"
        "        if (!fe_is_zero(bp.zz)) {\n"
        "            run = xyzz_add(run, bp);\n"
        "        }\n"
        "        if (!fe_is_zero(run.zz)) {\n"
        "            wsum = xyzz_add(wsum, run);\n"
        "        }\n"
        "    }\n"
        "    // Parallel log2(G)-step binary tree reduction of (S, T, W) where:\n"
        "    //   S = sum s_j, T = sum j * s_j, W = sum w_j.\n"
        "    const ulong sbase = (ulong)w * (ulong)p.g_threads * 3ul;\n"
        "    store_xyzz(slice_scratch, sbase + (ulong)lid * 3ul + 0ul, run);\n"
        "    store_xyzz(slice_scratch, sbase + (ulong)lid * 3ul + 1ul, xyzz_inf());\n"
        "    store_xyzz(slice_scratch, sbase + (ulong)lid * 3ul + 2ul, wsum);\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (uint step = 0u; (1u << step) < p.g_threads; step++) {\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        const uint stride = 1u << step;\n"
        "        if ((lid & ((stride << 1) - 1u)) == 0u && lid + stride < p.g_threads) {\n"
        "            g1_xyzz sl = load_xyzz(slice_scratch, sbase + (ulong)lid * 3ul + 0ul);\n"
        "            g1_xyzz tl = load_xyzz(slice_scratch, sbase + (ulong)lid * 3ul + 1ul);\n"
        "            g1_xyzz wl = load_xyzz(slice_scratch, sbase + (ulong)lid * 3ul + 2ul);\n"
        "            g1_xyzz sr = load_xyzz(slice_scratch, sbase + (ulong)(lid + stride) * 3ul + 0ul);\n"
        "            g1_xyzz tr = load_xyzz(slice_scratch, sbase + (ulong)(lid + stride) * 3ul + 1ul);\n"
        "            g1_xyzz wr = load_xyzz(slice_scratch, sbase + (ulong)(lid + stride) * 3ul + 2ul);\n"
        "            g1_xyzz ksr = sr;\n"
        "            #pragma clang loop unroll(disable)\n"
        "            for (uint d = 0u; d < step; d++) ksr = xyzz_dbl(ksr);\n"
        "            store_xyzz(slice_scratch, sbase + (ulong)lid * 3ul + 0ul, xyzz_add(sl, sr));\n"
        "            store_xyzz(slice_scratch, sbase + (ulong)lid * 3ul + 1ul, xyzz_add(xyzz_add(tl, tr), ksr));\n"
        "            store_xyzz(slice_scratch, sbase + (ulong)lid * 3ul + 2ul, xyzz_add(wl, wr));\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (lid == 0u) {\n"
        "        g1_xyzz t_tot = load_xyzz(slice_scratch, sbase + 1ul);\n"
        "        g1_xyzz w_tot = load_xyzz(slice_scratch, sbase + 2ul);\n"
        "        #pragma clang loop unroll(disable)\n"
        "        for (uint k = 0u; k < p.log_l; k++) {\n"
        "            t_tot = xyzz_dbl(t_tot);\n"
        "        }\n"
        "        store_xyzz(win_sums, (ulong)w, xyzz_add(w_tot, t_tot));\n"
        "    }\n"
        "}\n"
        "\n"
        "struct msm_fold_params {\n"
        "    uint c_bits;\n"
        "    uint n_wins;\n"
        "    uint is_empty;\n"
        "    uint aligned16;\n"
        "};\n"
        "\n"
        "kernel void zk_msm_window_fold(\n"
        "    device const uint *win_sums [[buffer(0)]],\n"
        "    device uint *out_aff [[buffer(1)]],\n"
        "    constant msm_fold_params &p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid != 0u) return;\n"
        "    if (p.is_empty != 0u || p.n_wins == 0u) {\n"
        "        if (p.aligned16 != 0u) {\n"
        "            store_fe_u4(out_aff, 0ul, fe_zero());\n"
        "            store_fe_u4(out_aff, 1ul, fe_zero());\n"
        "        } else {\n"
        "            store_fe_u1(out_aff, 0ul, fe_zero());\n"
        "            store_fe_u1(out_aff, 1ul, fe_zero());\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    g1_xyzz total = load_xyzz(win_sums, (ulong)(p.n_wins - 1u));\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (int w = (int)p.n_wins - 2; w >= 0; w--) {\n"
        "        #pragma clang loop unroll(disable)\n"
        "        for (uint k = 0u; k < p.c_bits; k++) {\n"
        "            total = xyzz_dbl(total);\n"
        "        }\n"
        "        total = xyzz_add(total, load_xyzz(win_sums, (ulong)w));\n"
        "    }\n"
        "    fe32 ox = fe_zero();\n"
        "    fe32 oy = fe_zero();\n"
        "    if (!fe_is_zero(total.zz)) {\n"
        "        fe32 t = fq_inv_fermat(fq_mul(total.zz, total.zzz));\n"
        "        fe32 inv_zz = fq_mul(t, total.zzz);\n"
        "        fe32 inv_zzz = fq_mul(t, total.zz);\n"
        "        fe32 one = fe_one_std();\n"
        "        ox = fq_mul(fq_mul(total.x, inv_zz), one);\n"
        "        oy = fq_mul(fq_mul(total.y, inv_zzz), one);\n"
        "    }\n"
        "    if (p.aligned16 != 0u) {\n"
        "        store_fe_u4(out_aff, 0ul, ox);\n"
        "        store_fe_u4(out_aff, 1ul, oy);\n"
        "    } else {\n"
        "        store_fe_u1(out_aff, 0ul, ox);\n"
        "        store_fe_u1(out_aff, 1ul, oy);\n"
        "    }\n"
        "}\n"
        "";
}

// ---------------------------------------------------------------------------
// Metal Shader Library 3: BN254 Fr Poseidon2 (t = 3, d = 5) & Merkle Levels
// ---------------------------------------------------------------------------

static NSString *zk_poseidon2_metal_source(void)
{
    return @""
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct fe32 {\n"
        "    uint w[8];\n"
        "};\n"
        "\n"
        "constant uint FR_MOD[8] = {\n"
        "    0xf0000001u, 0x43e1f593u, 0x79b97091u, 0x2833e848u,\n"
        "    0x8181585du, 0xb85045b6u, 0xe131a029u, 0x30644e72u\n"
        "};\n"
        "constant uint FR_INV32 = 0xefffffffu;\n"
        "constant uint FR_R2[8] = {\n"
        "    0xae216da7u, 0x1bb8e645u, 0xe35c59e3u, 0x53fe3ab1u,\n"
        "    0x53bb8085u, 0x8c49833du, 0x7f4e44a5u, 0x0216d0b1u\n"
        "};\n"
        "\n"
        "static inline uint mac_cc(uint a, uint b, uint x, uint y, thread uint &hi_out) {\n"
        "    ulong p = (ulong)a * (ulong)b + (ulong)x + (ulong)y;\n"
        "    hi_out = (uint)(p >> 32);\n"
        "    return (uint)p;\n"
        "}\n"
        "\n"
        "static inline fe32 fe_zero() {\n"
        "    fe32 z;\n"
        "    for (int i = 0; i < 8; i++) z.w[i] = 0u;\n"
        "    return z;\n"
        "}\n"
        "\n"
        "static inline fe32 fe_one_std() {\n"
        "    fe32 r = fe_zero();\n"
        "    r.w[0] = 1u;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline fe32 fr_r2() {\n"
        "    fe32 r;\n"
        "    for (int i = 0; i < 8; i++) r.w[i] = FR_R2[i];\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline fe32 load_fe_u4(device const uint *base, ulong elem_idx) {\n"
        "    device const uint4 *p = (device const uint4 *)(base + elem_idx * 8ul);\n"
        "    uint4 v0 = p[0];\n"
        "    uint4 v1 = p[1];\n"
        "    fe32 r;\n"
        "    r.w[0] = v0.x; r.w[1] = v0.y; r.w[2] = v0.z; r.w[3] = v0.w;\n"
        "    r.w[4] = v1.x; r.w[5] = v1.y; r.w[6] = v1.z; r.w[7] = v1.w;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline void store_fe_u4(device uint *base, ulong elem_idx, fe32 v) {\n"
        "    device uint4 *p = (device uint4 *)(base + elem_idx * 8ul);\n"
        "    p[0] = uint4(v.w[0], v.w[1], v.w[2], v.w[3]);\n"
        "    p[1] = uint4(v.w[4], v.w[5], v.w[6], v.w[7]);\n"
        "}\n"
        "\n"
        "static inline fe32 load_fe_u1(device const uint *base, ulong elem_idx) {\n"
        "    device const uint *p = base + elem_idx * 8ul;\n"
        "    fe32 r;\n"
        "    for (int i = 0; i < 8; i++) r.w[i] = p[i];\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline void store_fe_u1(device uint *base, ulong elem_idx, fe32 v) {\n"
        "    device uint *p = base + elem_idx * 8ul;\n"
        "    for (int i = 0; i < 8; i++) p[i] = v.w[i];\n"
        "}\n"
        "\n"
        "static inline fe32 load_fe_const(constant uint *base, ulong elem_idx) {\n"
        "    constant uint4 *p = (constant uint4 *)(base + elem_idx * 8ul);\n"
        "    uint4 v0 = p[0];\n"
        "    uint4 v1 = p[1];\n"
        "    fe32 r;\n"
        "    r.w[0] = v0.x; r.w[1] = v0.y; r.w[2] = v0.z; r.w[3] = v0.w;\n"
        "    r.w[4] = v1.x; r.w[5] = v1.y; r.w[6] = v1.z; r.w[7] = v1.w;\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline fe32 fr_cond_sub(fe32 a) {\n"
        "    fe32 d;\n"
        "    ulong bw = 0ul;\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        ulong ai = (ulong)a.w[i];\n"
        "        ulong sub = (ulong)FR_MOD[i] + bw;\n"
        "        d.w[i] = (uint)(ai - sub);\n"
        "        bw = (ai < sub) ? 1ul : 0ul;\n"
        "    }\n"
        "    fe32 r;\n"
        "    for (int i = 0; i < 8; i++) r.w[i] = (bw != 0ul) ? a.w[i] : d.w[i];\n"
        "    return r;\n"
        "}\n"
        "\n"
        "static inline fe32 fr_add(fe32 a, fe32 b) {\n"
        "    fe32 s;\n"
        "    ulong cy = 0ul;\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        ulong sum = (ulong)a.w[i] + (ulong)b.w[i] + cy;\n"
        "        s.w[i] = (uint)sum;\n"
        "        cy = sum >> 32;\n"
        "    }\n"
        "    return fr_cond_sub(s);\n"
        "}\n"
        "\n"
        "static inline fe32 fr_mul(fe32 a, fe32 b) {\n"
        "    uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;\n"
        "    uint t4 = 0u, t5 = 0u, t6 = 0u, t7 = 0u;\n"
        "    #pragma clang loop unroll(full)\n"
        "    for (int i = 0; i < 8; i++) {\n"
        "        uint ai = a.w[i];\n"
        "        uint c = 0u;\n"
        "        t0 = mac_cc(ai, b.w[0], t0, 0u, c);\n"
        "        t1 = mac_cc(ai, b.w[1], t1, c, c);\n"
        "        t2 = mac_cc(ai, b.w[2], t2, c, c);\n"
        "        t3 = mac_cc(ai, b.w[3], t3, c, c);\n"
        "        t4 = mac_cc(ai, b.w[4], t4, c, c);\n"
        "        t5 = mac_cc(ai, b.w[5], t5, c, c);\n"
        "        t6 = mac_cc(ai, b.w[6], t6, c, c);\n"
        "        t7 = mac_cc(ai, b.w[7], t7, c, c);\n"
        "        uint t8 = c;\n"
        "\n"
        "        uint q = t0 * FR_INV32;\n"
        "        (void)mac_cc(q, FR_MOD[0], t0, 0u, c);\n"
        "        t0 = mac_cc(q, FR_MOD[1], t1, c, c);\n"
        "        t1 = mac_cc(q, FR_MOD[2], t2, c, c);\n"
        "        t2 = mac_cc(q, FR_MOD[3], t3, c, c);\n"
        "        t3 = mac_cc(q, FR_MOD[4], t4, c, c);\n"
        "        t4 = mac_cc(q, FR_MOD[5], t5, c, c);\n"
        "        t5 = mac_cc(q, FR_MOD[6], t6, c, c);\n"
        "        t6 = mac_cc(q, FR_MOD[7], t7, c, c);\n"
        "        t7 = t8 + c;\n"
        "    }\n"
        "    fe32 res;\n"
        "    res.w[0] = t0; res.w[1] = t1; res.w[2] = t2; res.w[3] = t3;\n"
        "    res.w[4] = t4; res.w[5] = t5; res.w[6] = t6; res.w[7] = t7;\n"
        "    return fr_cond_sub(res);\n"
        "}\n"
        "\n"
        "static inline fe32 fr_sbox5(fe32 x) {\n"
        "    fe32 x2 = fr_mul(x, x);\n"
        "    fe32 x4 = fr_mul(x2, x2);\n"
        "    return fr_mul(x4, x);\n"
        "}\n"
        "\n"
        "// p2_consts layout: [0..23] = 8 * 3 external constants (Mont),\n"
        "//                   [24..79] = 56 internal constants (Mont).\n"
        "static inline fe32 p2_hash2_mont(fe32 lm, fe32 rm, constant uint *consts) {\n"
        "    fe32 s0 = lm;\n"
        "    fe32 s1 = rm;\n"
        "    fe32 s2 = fe_zero();\n"
        "\n"
        "    // Initial external linear layer M_E = J_3 + I.\n"
        "    {\n"
        "        fe32 sum = fr_add(fr_add(s0, s1), s2);\n"
        "        s0 = fr_add(s0, sum);\n"
        "        s1 = fr_add(s1, sum);\n"
        "        s2 = fr_add(s2, sum);\n"
        "    }\n"
        "    // First 4 external steps.\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        fe32 c0 = load_fe_const(consts, (ulong)(k * 3u + 0u));\n"
        "        fe32 c1 = load_fe_const(consts, (ulong)(k * 3u + 1u));\n"
        "        fe32 c2 = load_fe_const(consts, (ulong)(k * 3u + 2u));\n"
        "        s0 = fr_sbox5(fr_add(s0, c0));\n"
        "        s1 = fr_sbox5(fr_add(s1, c1));\n"
        "        s2 = fr_sbox5(fr_add(s2, c2));\n"
        "        fe32 sum = fr_add(fr_add(s0, s1), s2);\n"
        "        s0 = fr_add(s0, sum);\n"
        "        s1 = fr_add(s1, sum);\n"
        "        s2 = fr_add(s2, sum);\n"
        "    }\n"
        "    // 56 internal steps (partial S-box on element 0, M_I = J_3 + diag(1,1,2)).\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (uint k = 0u; k < 56u; k++) {\n"
        "        fe32 ci = load_fe_const(consts, (ulong)(24u + k));\n"
        "        s0 = fr_sbox5(fr_add(s0, ci));\n"
        "        fe32 sum = fr_add(fr_add(s0, s1), s2);\n"
        "        s0 = fr_add(s0, sum);\n"
        "        s1 = fr_add(s1, sum);\n"
        "        s2 = fr_add(fr_add(s2, s2), sum);\n"
        "    }\n"
        "    // Final 4 external steps.\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (uint k = 4u; k < 8u; k++) {\n"
        "        fe32 c0 = load_fe_const(consts, (ulong)(k * 3u + 0u));\n"
        "        fe32 c1 = load_fe_const(consts, (ulong)(k * 3u + 1u));\n"
        "        fe32 c2 = load_fe_const(consts, (ulong)(k * 3u + 2u));\n"
        "        s0 = fr_sbox5(fr_add(s0, c0));\n"
        "        s1 = fr_sbox5(fr_add(s1, c1));\n"
        "        s2 = fr_sbox5(fr_add(s2, c2));\n"
        "        fe32 sum = fr_add(fr_add(s0, s1), s2);\n"
        "        s0 = fr_add(s0, sum);\n"
        "        s1 = fr_add(s1, sum);\n"
        "        s2 = fr_add(s2, sum);\n"
        "    }\n"
        "    return s0;\n"
        "}\n"
        "\n"
        "struct p2_batch_params {\n"
        "    ulong batch;\n"
        "    uint aligned16;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "kernel void zk_poseidon2_batch_kernel(\n"
        "    device const uint *left [[buffer(0)]],\n"
        "    device const uint *right [[buffer(1)]],\n"
        "    device uint *out [[buffer(2)]],\n"
        "    constant uint *consts [[buffer(3)]],\n"
        "    constant p2_batch_params &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if ((ulong)gid >= p.batch) return;\n"
        "    fe32 l = (p.aligned16 != 0u) ? load_fe_u4(left, gid) : load_fe_u1(left, gid);\n"
        "    fe32 r = (p.aligned16 != 0u) ? load_fe_u4(right, gid) : load_fe_u1(right, gid);\n"
        "    fe32 r2 = fr_r2();\n"
        "    fe32 hm = p2_hash2_mont(fr_mul(l, r2), fr_mul(r, r2), consts);\n"
        "    fe32 h = fr_mul(hm, fe_one_std());\n"
        "    if (p.aligned16 != 0u) store_fe_u4(out, gid, h);\n"
        "    else store_fe_u1(out, gid, h);\n"
        "}\n"
        "\n"
        "// Level-by-level Poseidon2 Merkle kernel:\n"
        "//   src_is_std: 1 on leaf level (converts to Mont), 0 on internal Mont ping/pong.\n"
        "//   dst_is_std: 1 when writing standard-form output (root or hetero sub_roots).\n"
        "//   write_heap: 1 to also store standard-form parent into heap_out[heap_off + gid].\n"
        "//   copy_leaves_heap: 1 on leaf level when write_heap==1 to copy pair leaves to\n"
        "//                     heap_out[leaf_heap_off + 2*gid .. +1].\n"
        "struct p2_merkle_lvl_params {\n"
        "    ulong parents;\n"
        "    ulong heap_dst_off;\n"
        "    ulong heap_leaf_off;\n"
        "    uint src_is_std;\n"
        "    uint dst_is_std;\n"
        "    uint write_heap;\n"
        "    uint copy_leaves_heap;\n"
        "    uint src_aligned16;\n"
        "    uint dst_aligned16;\n"
        "    uint heap_aligned16;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "kernel void zk_poseidon2_merkle_lvl_kernel(\n"
        "    device const uint *src [[buffer(0)]],\n"
        "    device uint *dst [[buffer(1)]],\n"
        "    device uint *heap_out [[buffer(2)]],\n"
        "    constant uint *consts [[buffer(3)]],\n"
        "    constant p2_merkle_lvl_params &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if ((ulong)gid >= p.parents) return;\n"
        "    ulong i0 = (ulong)gid * 2ul;\n"
        "    ulong i1 = i0 + 1ul;\n"
        "    fe32 l = (p.src_aligned16 != 0u) ? load_fe_u4(src, i0) : load_fe_u1(src, i0);\n"
        "    fe32 r = (p.src_aligned16 != 0u) ? load_fe_u4(src, i1) : load_fe_u1(src, i1);\n"
        "    if (p.copy_leaves_heap != 0u) {\n"
        "        if (p.heap_aligned16 != 0u) {\n"
        "            store_fe_u4(heap_out, p.heap_leaf_off + i0, l);\n"
        "            store_fe_u4(heap_out, p.heap_leaf_off + i1, r);\n"
        "        } else {\n"
        "            store_fe_u1(heap_out, p.heap_leaf_off + i0, l);\n"
        "            store_fe_u1(heap_out, p.heap_leaf_off + i1, r);\n"
        "        }\n"
        "    }\n"
        "    fe32 lm = l;\n"
        "    fe32 rm = r;\n"
        "    if (p.src_is_std != 0u) {\n"
        "        fe32 r2 = fr_r2();\n"
        "        lm = fr_mul(l, r2);\n"
        "        rm = fr_mul(r, r2);\n"
        "    }\n"
        "    fe32 hm = p2_hash2_mont(lm, rm, consts);\n"
        "    fe32 hs = (p.dst_is_std != 0u || p.write_heap != 0u)\n"
        "                  ? fr_mul(hm, fe_one_std())\n"
        "                  : hm;\n"
        "    fe32 dv = (p.dst_is_std != 0u) ? hs : hm;\n"
        "    if (p.dst_aligned16 != 0u) store_fe_u4(dst, (ulong)gid, dv);\n"
        "    else store_fe_u1(dst, (ulong)gid, dv);\n"
        "    if (p.write_heap != 0u) {\n"
        "        if (p.heap_aligned16 != 0u) store_fe_u4(heap_out, p.heap_dst_off + (ulong)gid, hs);\n"
        "        else store_fe_u1(heap_out, p.heap_dst_off + (ulong)gid, hs);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused 64-leaf subtree (6 Merkle levels) in 1 KiB TG SRAM (1 simdgroup = 32 threads).\n"
        "struct p2_merkle_sub64_params {\n"
        "    ulong n_sub;\n"
        "    ulong lvl_total_in;\n"
        "    uint src_is_std;\n"
        "    uint dst_is_std;\n"
        "    uint write_heap;\n"
        "    uint copy_leaves_heap;\n"
        "    uint src_aligned16;\n"
        "    uint dst_aligned16;\n"
        "    uint heap_aligned16;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "kernel void zk_poseidon2_merkle_sub64_kernel(\n"
        "    device const uint *src [[buffer(0)]],\n"
        "    device uint *dst [[buffer(1)]],\n"
        "    device uint *heap_out [[buffer(2)]],\n"
        "    constant uint *consts [[buffer(3)]],\n"
        "    constant p2_merkle_sub64_params &p [[buffer(4)]],\n"
        "    uint lid [[thread_position_in_threadgroup]],\n"
        "    uint tgid [[threadgroup_position_in_grid]])\n"
        "{\n"
        "    if ((ulong)tgid >= p.n_sub) return;\n"
        "    threadgroup uint sm[32 * 8];\n"
        "    const ulong sub = (ulong)tgid;\n"
        "    const ulong i0 = sub * 64ul + (ulong)lid * 2ul;\n"
        "    const ulong i1 = i0 + 1ul;\n"
        "    fe32 l = (p.src_aligned16 != 0u) ? load_fe_u4(src, i0) : load_fe_u1(src, i0);\n"
        "    fe32 r = (p.src_aligned16 != 0u) ? load_fe_u4(src, i1) : load_fe_u1(src, i1);\n"
        "    if (p.copy_leaves_heap != 0u) {\n"
        "        const ulong hleaf = (p.lvl_total_in - 1ul) + i0;\n"
        "        if (p.heap_aligned16 != 0u) {\n"
        "            store_fe_u4(heap_out, hleaf, l);\n"
        "            store_fe_u4(heap_out, hleaf + 1ul, r);\n"
        "        } else {\n"
        "            store_fe_u1(heap_out, hleaf, l);\n"
        "            store_fe_u1(heap_out, hleaf + 1ul, r);\n"
        "        }\n"
        "    }\n"
        "    fe32 lm = l;\n"
        "    fe32 rm = r;\n"
        "    if (p.src_is_std != 0u) {\n"
        "        fe32 r2 = fr_r2();\n"
        "        lm = fr_mul(l, r2);\n"
        "        rm = fr_mul(r, r2);\n"
        "    }\n"
        "    fe32 hm = p2_hash2_mont(lm, rm, consts);\n"
        "    for (uint w = 0u; w < 8u; w++) sm[lid * 8u + w] = hm.w[w];\n"
        "    if (p.write_heap != 0u) {\n"
        "        fe32 hs = fr_mul(hm, fe_one_std());\n"
        "        const ulong hdst = ((p.lvl_total_in >> 1) - 1ul) + sub * 32ul + (ulong)lid;\n"
        "        if (p.heap_aligned16 != 0u) store_fe_u4(heap_out, hdst, hs);\n"
        "        else store_fe_u1(heap_out, hdst, hs);\n"
        "    }\n"
        "    #pragma clang loop unroll(disable)\n"
        "    for (uint step = 1u; step < 6u; step++) {\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        const uint half_c = 32u >> step;\n"
        "        if (lid < half_c) {\n"
        "            fe32 a, b;\n"
        "            for (uint w = 0u; w < 8u; w++) {\n"
        "                a.w[w] = sm[(lid * 2u + 0u) * 8u + w];\n"
        "                b.w[w] = sm[(lid * 2u + 1u) * 8u + w];\n"
        "            }\n"
        "            hm = p2_hash2_mont(a, b, consts);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid < half_c) {\n"
        "            for (uint w = 0u; w < 8u; w++) sm[lid * 8u + w] = hm.w[w];\n"
        "            if (p.write_heap != 0u) {\n"
        "                fe32 hs = fr_mul(hm, fe_one_std());\n"
        "                const ulong hdst = ((p.lvl_total_in >> (step + 1u)) - 1ul) +\n"
        "                                   sub * (ulong)half_c + (ulong)lid;\n"
        "                if (p.heap_aligned16 != 0u) store_fe_u4(heap_out, hdst, hs);\n"
        "                else store_fe_u1(heap_out, hdst, hs);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        fe32 dv = (p.dst_is_std != 0u) ? fr_mul(hm, fe_one_std()) : hm;\n"
        "        if (p.dst_aligned16 != 0u) store_fe_u4(dst, sub, dv);\n"
        "        else store_fe_u1(dst, sub, dv);\n"
        "    }\n"
        "}\n"
        "";
}

// ---------------------------------------------------------------------------
// Per-Device Runtime Metal PSO Cache (MTLMathModeSafe, ARC Cleanup on Failure)
// ---------------------------------------------------------------------------

typedef struct zk_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib_field;
    id<MTLLibrary> lib_msm;
    id<MTLLibrary> lib_p2;
    id<MTLComputePipelineState> fr_mul;
    id<MTLComputePipelineState> copy_fe;
    id<MTLComputePipelineState> fr_inv_fwd;
    id<MTLComputePipelineState> fr_inv_bwd;
    id<MTLComputePipelineState> fr_inv_single;
    id<MTLComputePipelineState> ntt_256;
    id<MTLComputePipelineState> ntt_512;
    id<MTLComputePipelineState> ntt_1024;
    id<MTLComputePipelineState> transpose_fe;
    id<MTLComputePipelineState> msm_prep;
    id<MTLComputePipelineState> msm_radix_hist;
    id<MTLComputePipelineState> msm_radix_scan_tiles;
    id<MTLComputePipelineState> msm_radix_scan_bins;
    id<MTLComputePipelineState> msm_radix_scatter;
    id<MTLComputePipelineState> msm_zero_buckets;
    id<MTLComputePipelineState> msm_bucket_chunk_sum;
    id<MTLComputePipelineState> msm_merge_carries;
    id<MTLComputePipelineState> msm_bucket_reduce;
    id<MTLComputePipelineState> msm_window_fold;
    id<MTLComputePipelineState> p2_batch;
    id<MTLComputePipelineState> p2_merkle_lvl;
    id<MTLComputePipelineState> p2_merkle_sub64;
    id<MTLBuffer> p2_consts_buf;
    struct zk_gpu_cache *next;
} zk_gpu_cache;

static pthread_mutex_t g_zk_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static zk_gpu_cache *g_zk_cache_head = NULL;

static void clear_zk_cache(zk_gpu_cache *node)
{
    if (node == NULL) {
        return;
    }
    node->p2_consts_buf = nil;
    node->p2_merkle_sub64 = nil;
    node->p2_merkle_lvl = nil;
    node->p2_batch = nil;
    node->msm_window_fold = nil;
    node->msm_bucket_reduce = nil;
    node->msm_merge_carries = nil;
    node->msm_bucket_chunk_sum = nil;
    node->msm_zero_buckets = nil;
    node->msm_radix_scatter = nil;
    node->msm_radix_scan_bins = nil;
    node->msm_radix_scan_tiles = nil;
    node->msm_radix_hist = nil;
    node->msm_prep = nil;
    node->transpose_fe = nil;
    node->ntt_1024 = nil;
    node->ntt_512 = nil;
    node->ntt_256 = nil;
    node->fr_inv_single = nil;
    node->fr_inv_bwd = nil;
    node->fr_inv_fwd = nil;
    node->copy_fe = nil;
    node->fr_mul = nil;
    node->lib_p2 = nil;
    node->lib_msm = nil;
    node->lib_field = nil;
    node->dev = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        char buf[160];
        snprintf(buf, sizeof buf, "missing Metal function %s", name.UTF8String);
        set_msg(msg, msz, buf);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to build zk compute pipeline");
    }
    return pso;
}

static zk_gpu_cache *get_zk_gpu_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_zk_cache_lock);
    for (zk_gpu_cache *c = g_zk_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_zk_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_2;
    opts.mathMode = MTLMathModeSafe;

    NSError *err = nil;
    id<MTLLibrary> lib_field =
        [dev newLibraryWithSource:zk_field_ntt_metal_source()
                          options:opts
                            error:&err];
    if (lib_field == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile zk field/NTT Metal library");
        pthread_mutex_unlock(&g_zk_cache_lock);
        return NULL;
    }
    err = nil;
    id<MTLLibrary> lib_msm = [dev newLibraryWithSource:zk_msm_metal_source()
                                               options:opts
                                                 error:&err];
    if (lib_msm == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile zk MSM Metal library");
        pthread_mutex_unlock(&g_zk_cache_lock);
        return NULL;
    }
    err = nil;
    id<MTLLibrary> lib_p2 =
        [dev newLibraryWithSource:zk_poseidon2_metal_source()
                          options:opts
                            error:&err];
    if (lib_p2 == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile zk Poseidon2 Metal library");
        pthread_mutex_unlock(&g_zk_cache_lock);
        return NULL;
    }

    zk_gpu_cache *node = (zk_gpu_cache *)calloc(1u, sizeof(zk_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating zk GPU cache");
        pthread_mutex_unlock(&g_zk_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib_field = lib_field;
    node->lib_msm = lib_msm;
    node->lib_p2 = lib_p2;

    node->fr_mul = make_pso(dev, lib_field, @"zk_fr_mul_kernel", msg, msz);
    node->copy_fe = make_pso(dev, lib_field, @"zk_copy_fe_kernel", msg, msz);
    node->fr_inv_fwd =
        make_pso(dev, lib_field, @"zk_fr_inv_chunk_fwd", msg, msz);
    node->fr_inv_bwd =
        make_pso(dev, lib_field, @"zk_fr_inv_chunk_bwd", msg, msz);
    node->fr_inv_single =
        make_pso(dev, lib_field, @"zk_fr_inv_single_kernel", msg, msz);
    node->ntt_256 = make_pso(dev, lib_field, @"zk_ntt_256_kernel", msg, msz);
    node->ntt_512 = make_pso(dev, lib_field, @"zk_ntt_512_kernel", msg, msz);
    node->ntt_1024 = make_pso(dev, lib_field, @"zk_ntt_1024_kernel", msg, msz);
    node->transpose_fe =
        make_pso(dev, lib_field, @"zk_transpose_fe_kernel", msg, msz);

    node->msm_prep = make_pso(dev, lib_msm, @"zk_msm_prep_kernel", msg, msz);
    node->msm_radix_hist =
        make_pso(dev, lib_msm, @"zk_msm_radix_hist", msg, msz);
    node->msm_radix_scan_tiles =
        make_pso(dev, lib_msm, @"zk_msm_radix_scan_tiles", msg, msz);
    node->msm_radix_scan_bins =
        make_pso(dev, lib_msm, @"zk_msm_radix_scan_bins", msg, msz);
    node->msm_radix_scatter =
        make_pso(dev, lib_msm, @"zk_msm_radix_scatter", msg, msz);
    node->msm_zero_buckets =
        make_pso(dev, lib_msm, @"zk_msm_zero_buckets", msg, msz);
    node->msm_bucket_chunk_sum =
        make_pso(dev, lib_msm, @"zk_msm_bucket_chunk_sum", msg, msz);
    node->msm_merge_carries =
        make_pso(dev, lib_msm, @"zk_msm_merge_carries", msg, msz);
    node->msm_bucket_reduce =
        make_pso(dev, lib_msm, @"zk_msm_bucket_reduce", msg, msz);
    node->msm_window_fold =
        make_pso(dev, lib_msm, @"zk_msm_window_fold", msg, msz);

    node->p2_batch =
        make_pso(dev, lib_p2, @"zk_poseidon2_batch_kernel", msg, msz);
    node->p2_merkle_lvl =
        make_pso(dev, lib_p2, @"zk_poseidon2_merkle_lvl_kernel", msg, msz);
    node->p2_merkle_sub64 =
        make_pso(dev, lib_p2, @"zk_poseidon2_merkle_sub64_kernel", msg, msz);

    bm_zk_fe256 ext_m[BM_ZK_POSEIDON2_EXT_STEPS][BM_ZK_POSEIDON2_WIDTH];
    bm_zk_fe256 int_m[BM_ZK_POSEIDON2_INT_STEPS];
    bm_cpu_zk_poseidon2_get_constants(ext_m, int_m);
    bm_zk_fe256 packed_p2[80];
    for (uint32_t k = 0u; k < BM_ZK_POSEIDON2_EXT_STEPS; k++) {
        for (uint32_t j = 0u; j < BM_ZK_POSEIDON2_WIDTH; j++) {
            packed_p2[k * 3u + j] = ext_m[k][j];
        }
    }
    for (uint32_t k = 0u; k < BM_ZK_POSEIDON2_INT_STEPS; k++) {
        packed_p2[24u + k] = int_m[k];
    }
    node->p2_consts_buf =
        [dev newBufferWithBytes:packed_p2
                         length:sizeof packed_p2
                        options:MTLResourceStorageModeShared];

    const int ok =
        (node->fr_mul != nil && node->copy_fe != nil &&
         node->fr_inv_fwd != nil && node->fr_inv_bwd != nil &&
         node->fr_inv_single != nil && node->ntt_256 != nil &&
         node->ntt_512 != nil && node->ntt_1024 != nil &&
         node->transpose_fe != nil && node->msm_prep != nil &&
         node->msm_radix_hist != nil && node->msm_radix_scan_tiles != nil &&
         node->msm_radix_scan_bins != nil && node->msm_radix_scatter != nil &&
         node->msm_zero_buckets != nil && node->msm_bucket_chunk_sum != nil &&
         node->msm_merge_carries != nil && node->msm_bucket_reduce != nil &&
         node->msm_window_fold != nil && node->p2_batch != nil &&
         node->p2_merkle_lvl != nil && node->p2_merkle_sub64 != nil &&
         node->p2_consts_buf != nil);
    if (!ok) {
        clear_zk_cache(node);
        free(node);
        pthread_mutex_unlock(&g_zk_cache_lock);
        return NULL;
    }

    node->next = g_zk_cache_head;
    g_zk_cache_head = node;
    pthread_mutex_unlock(&g_zk_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    ZSC_PRIV_A = 0,
    ZSC_PRIV_B = 1,
    ZSC_PRIV_C = 2,
    ZSC_PRIV_D = 3,
    ZSC_PRIV_E = 4,
    ZSC_PRIV_F = 5,
    ZSC_PRIV_G = 6,
    ZSC_PRIV_H = 7,
    ZSC_PRIV_I = 8,
    ZSC_PRIV_J = 9,
    ZSC_PRIV_K = 10,
    ZSC_PRIV_L = 11,
    ZSC_PRIV_M = 12,
    ZSC_PRIV_N = 13,
    ZSC_PRIV_DUM = 14,
    ZSC_PRIV_COUNT = 15
};

enum {
    ZSC_SH_A = 0,
    ZSC_SH_SMALL = 1,
    ZSC_SH_COUNT = 2
};

@interface BmZkScratch : NSObject {
  @public
    id<MTLBuffer> _priv[ZSC_PRIV_COUNT];
    id<MTLBuffer> _sh[ZSC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmZkScratch
- (void)dealloc
{
    for (int i = 0; i < ZSC_PRIV_COUNT; i++) {
        _priv[i] = nil;
    }
    for (int i = 0; i < ZSC_SH_COUNT; i++) {
        _sh[i] = nil;
    }
}
@end

static int ensure_z_priv(BmZkScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_z_sh(BmZkScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmZkScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmZkScratch *> *_slots;
}
- (BmZkScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmZkScratch *)sc;
@end

@implementation BmZkScratchPool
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
- (BmZkScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmZkScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmZkScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmZkScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmZkScratch *)sc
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

// Per-context immutable cache of GPU BN254 NTT twiddle buffers (logn 0..20).
#define GPU_ZK_NTT_TW_SLOTS 21u
typedef struct gpu_zk_ntt_tw_entry {
    uint32_t n;
    bm_zk_fe256 n_inv_mont;
    id<MTLBuffer> fwd_lo;
    id<MTLBuffer> fwd_hi;
    id<MTLBuffer> inv_lo;
    id<MTLBuffer> inv_hi;
} gpu_zk_ntt_tw_entry;

// ---------------------------------------------------------------------------
// Engine Handle, Synchronization, & Shape-Key-Aware Adaptive Hetero State
// ---------------------------------------------------------------------------

enum {
    ZK_OP_FR_MUL = 0,
    ZK_OP_FR_INV = 1,
    ZK_OP_NTT_FWD = 2,
    ZK_OP_NTT_INV = 3,
    ZK_OP_MSM = 4,
    ZK_OP_P2_BATCH = 5,
    ZK_OP_P2_MERKLE = 6,
    ZK_OP_COUNT = 7
};

typedef struct zk_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t early_streak;
    uint32_t recal;
    uint32_t recal_done;
    uint32_t analytical_pending;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} zk_hetero_state;

struct bm_gpu_zk {
    bm_zk_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    zk_gpu_cache *cache;
    BmZkScratch *sync_scratch;
    BmZkScratchPool *encode_pool;
    gpu_zk_ntt_tw_entry ntt_tw[GPU_ZK_NTT_TW_SLOTS];
    pthread_mutex_t tw_lock;
    float user_split_frac;
    zk_hetero_state hetero[ZK_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_zk_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static zk_gpu_cache *lazy_cache_build(bm_gpu_zk *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    zk_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_zk_build_lock);
    if (c->cache == NULL) {
        zk_gpu_cache *built = get_zk_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    zk_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_zk_build_lock);
    return out;
}

static zk_gpu_cache *lazy_cache_get(const bm_gpu_zk *ctx_in)
{
    return lazy_cache_build((bm_gpu_zk *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_zk *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + ZK_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_zk *eng, id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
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

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * ZK_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = ZK_HETERO_RATE_WEIGHT * cur +
                (1.0 - ZK_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > ZK_HETERO_OH_CAP_NS) {
        return;
    }
    if (*slot <= 0.0 || (double)ns * ZK_HETERO_SNAP_RATIO < *slot) {
        *slot = (double)ns;
    } else {
        *slot = ZK_HETERO_RATE_WEIGHT * (double)ns +
                (1.0 - ZK_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_zk *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) {
        return 0;
    }
    zk_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < ZK_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_zk *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    zk_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->early_streak = 0u;
        tr->recal = 0u;
        tr->recal_done = 0u;
        tr->analytical_pending = 0u;
        tr->gpu_frac = init_frac;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_launch_ns = 0.0;
    }
    if (tr->analytical_pending != 0u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0 && total_work > 0.0) {
        tr->analytical_pending = 0u;
        const double denom = tr->gpu_rate + tr->cpu_rate;
        double f = (tr->gpu_rate / denom) *
                   (1.0 - (tr->cpu_rate * tr->gpu_launch_ns) / total_work);
        if (f <= 0.0) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < ZK_HETERO_MIN_FRAC) f = ZK_HETERO_MIN_FRAC;
        if (f > ZK_HETERO_MAX_FRAC) f = ZK_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > ZK_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_zk *eng, int op, uint64_t key, double gpu_work,
                          double cpu_work, uint64_t commit_uptime_ns,
                          id<MTLCommandBuffer> cb, uint64_t cpu_dur_ns,
                          uint64_t gpu_wall_ns, int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) {
        return;
    }
    zk_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        return;
    }
    const uint32_t prev_calls = tr->calls++;
    if (prev_calls == 0u) {
        return;
    }
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    const double total_work = gpu_work + cpu_work;
    if (used_wait_ts) {
        tr->recal = 0u;
        tr->early_streak = 0u;
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull) {
            const uint64_t gpu_exec_ns = ge - gs;
            update_rate(&tr->gpu_rate, gpu_work, gpu_exec_ns);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) {
                update_latency(&tr->gpu_launch_ns, launch_ns);
            }
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < ZK_HETERO_MAX_FRAC - 0.005) {
            if (tr->recal_done == 0u) {
                double nf = tr->gpu_frac + 0.04;
                if (nf > ZK_HETERO_MAX_FRAC) nf = ZK_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
            } else if (tr->early_streak >= 3u) {
                double nf = tr->gpu_frac + 0.008;
                if (nf > ZK_HETERO_MAX_FRAC) nf = ZK_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
                tr->early_streak = 0u;
            }
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        tr->recal_done = 1u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= ZK_HETERO_MIN_FRAC + 1e-6 && tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double step = -0.20 * (diff / scale);
            if (step < -0.08) step = -0.08;
            double nf = tr->gpu_frac + step;
            if (nf < ZK_HETERO_MIN_FRAC) nf = ZK_HETERO_MIN_FRAC;
            tr->gpu_frac = nf;
        }
    }
}

static inline bm_zk_mode resolve_mode(bm_zk_mode req, int any_priv,
                                      uint64_t work, uint64_t gpu_min,
                                      uint64_t hetero_min)
{
    if (req != BM_ZK_AUTO) {
        return req;
    }
    if (any_priv) {
        return BM_ZK_GPU;
    }
    if (work >= hetero_min) {
        return BM_ZK_HETERO;
    }
    if (work >= gpu_min) {
        return BM_ZK_GPU;
    }
    return BM_ZK_CPU;
}

static bm_status get_ntt_tw_bufs(bm_gpu_zk *eng, uint32_t n, bm_zk_ntt_dir dir,
                                 id<MTLBuffer> *lo_buf_out,
                                 id<MTLBuffer> *hi_buf_out,
                                 bm_zk_fe256 *n_inv_out)
{
    const uint32_t logn = log2_u32(n);
    pthread_mutex_lock(&eng->tw_lock);
    gpu_zk_ntt_tw_entry *e = &eng->ntt_tw[logn];
    if (e->n != n) {
        const bm_zk_fe256 *fl = NULL, *fh = NULL, *il = NULL, *ih = NULL;
        bm_zk_fe256 ninv;
        bm_status st =
            bm_cpu_zk_ntt_get_tables(n, BM_ZK_NTT_FORWARD, &fl, &fh, &ninv);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->tw_lock);
            return st;
        }
        st = bm_cpu_zk_ntt_get_tables(n, BM_ZK_NTT_INVERSE, &il, &ih, NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->tw_lock);
            return st;
        }
        const size_t lo_bytes = (size_t)(n <= 1024u ? n : 1024u) * 32u;
        const size_t hi_bytes = (n > 1024u) ? (1024u * 32u) : 0u;
        id<MTLBuffer> bfl =
            [eng->dev newBufferWithBytes:fl
                                  length:lo_bytes
                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bil =
            [eng->dev newBufferWithBytes:il
                                  length:lo_bytes
                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bfh =
            (hi_bytes > 0u)
                ? [eng->dev newBufferWithBytes:fh
                                        length:hi_bytes
                                       options:MTLResourceStorageModeShared]
                : nil;
        id<MTLBuffer> bih =
            (hi_bytes > 0u)
                ? [eng->dev newBufferWithBytes:ih
                                        length:hi_bytes
                                       options:MTLResourceStorageModeShared]
                : nil;
        if (bfl == nil || bil == nil ||
            (hi_bytes > 0u && (bfh == nil || bih == nil))) {
            pthread_mutex_unlock(&eng->tw_lock);
            return BM_ERR_MEMORY;
        }
        e->n = n;
        e->n_inv_mont = ninv;
        e->fwd_lo = bfl;
        e->fwd_hi = bfh;
        e->inv_lo = bil;
        e->inv_hi = bih;
    }
    if (lo_buf_out != NULL) {
        *lo_buf_out = (dir == BM_ZK_NTT_INVERSE) ? e->inv_lo : e->fwd_lo;
    }
    if (hi_buf_out != NULL) {
        *hi_buf_out = (dir == BM_ZK_NTT_INVERSE) ? e->inv_hi : e->fwd_hi;
    }
    if (n_inv_out != NULL) {
        *n_inv_out = e->n_inv_mont;
    }
    pthread_mutex_unlock(&eng->tw_lock);
    return BM_OK;
}

bm_status bm_gpu_zk_create(void *device, void *queue, bm_zk_mode mode,
                           bm_gpu_zk **out, char *message, size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    if (mode != BM_ZK_AUTO && mode != BM_ZK_GPU && mode != BM_ZK_CPU &&
        mode != BM_ZK_HETERO) {
        set_msg(message, message_size, "invalid bm_zk_mode");
        return BM_ERR_ARG;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev != nil && q != nil && q.device != dev) {
        set_msg(message, message_size, "queue device does not match device");
        return BM_ERR_ARG;
    }
    if (dev == nil && q != nil) {
        dev = q.device;
    }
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
            set_msg(message, message_size, "failed to create command queue");
            return BM_ERR_METAL;
        }
    }
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    BmZkScratch *sc = [[BmZkScratch alloc] init];
    BmZkScratchPool *pool = [[BmZkScratchPool alloc] init];
    if (ev == nil || sc == nil || pool == nil) {
        set_msg(message, message_size, "failed to allocate zk Metal sync");
        return BM_ERR_MEMORY;
    }
    bm_gpu_zk *eng = (bm_gpu_zk *)calloc(1u, sizeof(bm_gpu_zk));
    if (eng == NULL) {
        set_msg(message, message_size, "out of memory allocating zk ctx");
        return BM_ERR_MEMORY;
    }
    eng->mode = mode;
    eng->dev = dev;
    eng->queue = q;
    eng->event = ev;
    eng->sync_scratch = sc;
    eng->encode_pool = pool;
    pthread_mutex_init(&eng->tw_lock, NULL);
    pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_ZK_CPU && mode != BM_ZK_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_zk_free(eng);
        return BM_ERR_METAL;
    }
    *out = eng;
    return BM_OK;
}

void bm_gpu_zk_free(bm_gpu_zk *ctx)
{
    if (ctx == NULL) {
        return;
    }
    pthread_mutex_destroy(&ctx->lock);
    pthread_mutex_destroy(&ctx->tw_lock);
    for (uint32_t i = 0u; i < GPU_ZK_NTT_TW_SLOTS; i++) {
        ctx->ntt_tw[i].fwd_lo = nil;
        ctx->ntt_tw[i].fwd_hi = nil;
        ctx->ntt_tw[i].inv_lo = nil;
        ctx->ntt_tw[i].inv_hi = nil;
    }
    ctx->encode_pool = nil;
    ctx->sync_scratch = nil;
    ctx->event = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_zk_set_split(bm_gpu_zk *ctx, float gpu_frac)
{
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    if (isnan(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_RANGE;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = (gpu_frac <= 0.0f) ? 0.0f : gpu_frac;
    if (ctx->user_split_frac == 0.0f) {
        memset(ctx->hetero, 0, sizeof ctx->hetero);
    }
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Host Parameter Structs Matching Metal Shader Layouts
// ---------------------------------------------------------------------------

typedef struct gpu_fr_mul_p {
    uint64_t n;
    uint32_t aligned16;
    uint32_t pad;
} gpu_fr_mul_p;

typedef struct gpu_copy_p {
    uint64_t n;
    uint32_t aligned16;
    uint32_t pad;
} gpu_copy_p;

typedef struct gpu_fr_inv_p {
    uint64_t n;
    uint32_t chunk;
    uint32_t m_threads;
    uint32_t aligned16;
    uint32_t pad;
} gpu_fr_inv_p;

typedef struct gpu_ntt_small_p {
    uint32_t n;
    uint32_t logn;
    uint32_t batch;
    uint32_t is_inv;
    uint32_t apply_scale;
    uint32_t apply_fs_tw;
    uint32_t row_offset;
    uint32_t aligned16;
    uint32_t n_inv_mont[8];
} gpu_ntt_small_p;

typedef struct gpu_tr_p {
    uint32_t rows;
    uint32_t cols;
    uint32_t src_stride;
    uint32_t dst_stride;
    uint32_t batch;
    uint32_t src_poly_stride;
    uint32_t dst_poly_stride;
    uint32_t aligned16;
} gpu_tr_p;

typedef struct gpu_msm_prep_p {
    uint32_t n;
    uint32_t c_bits;
    uint32_t n_wins;
    uint32_t n_buckets;
    uint32_t aligned16;
    uint32_t pad;
} gpu_msm_prep_p;

typedef struct gpu_msm_radix_p {
    uint32_t n;
    uint32_t n_tiles;
    uint32_t n_bins;
    uint32_t shift;
    uint32_t n_wins;
    uint32_t pad;
} gpu_msm_radix_p;

typedef struct gpu_msm_zero_p {
    uint64_t total_buckets;
} gpu_msm_zero_p;

typedef struct gpu_msm_sum_p {
    uint32_t n;
    uint32_t n_chunks;
    uint32_t n_buckets;
    uint32_t n_wins;
} gpu_msm_sum_p;

typedef struct gpu_msm_carry_p {
    uint32_t n_in;
    uint32_t n_out;
    uint32_t n_buckets;
    uint32_t n_wins;
    uint32_t final_pass;
    uint32_t pad;
} gpu_msm_carry_p;

typedef struct gpu_msm_reduce_p {
    uint32_t n_buckets;
    uint32_t n_wins;
    uint32_t g_threads;
    uint32_t log_l;
} gpu_msm_reduce_p;

typedef struct gpu_msm_fold_p {
    uint32_t c_bits;
    uint32_t n_wins;
    uint32_t is_empty;
    uint32_t aligned16;
} gpu_msm_fold_p;

typedef struct gpu_p2_batch_p {
    uint64_t batch;
    uint32_t aligned16;
    uint32_t pad;
} gpu_p2_batch_p;

typedef struct gpu_p2_merkle_lvl_p {
    uint64_t parents;
    uint64_t heap_dst_off;
    uint64_t heap_leaf_off;
    uint32_t src_is_std;
    uint32_t dst_is_std;
    uint32_t write_heap;
    uint32_t copy_leaves_heap;
    uint32_t src_aligned16;
    uint32_t dst_aligned16;
    uint32_t heap_aligned16;
    uint32_t pad;
} gpu_p2_merkle_lvl_p;

typedef struct gpu_p2_merkle_sub64_p {
    uint64_t n_sub;
    uint64_t lvl_total_in;
    uint32_t src_is_std;
    uint32_t dst_is_std;
    uint32_t write_heap;
    uint32_t copy_leaves_heap;
    uint32_t src_aligned16;
    uint32_t dst_aligned16;
    uint32_t heap_aligned16;
    uint32_t pad;
} gpu_p2_merkle_sub64_p;

static inline void fe_to_u32_8(const bm_zk_fe256 *fe, uint32_t out[8])
{
    for (int i = 0; i < 4; i++) {
        out[2 * i + 0] = (uint32_t)(fe->limb[i] & 0xFFFFFFFFull);
        out[2 * i + 1] = (uint32_t)(fe->limb[i] >> 32);
    }
}

static inline uint32_t choose_gpu_msm_c(uint64_t n)
{
    if (n <= 1024ull) return 8u;
    if (n <= 8192ull) return 10u;
    if (n <= 32768ull) return 12u;
    if (n <= 131072ull) return 13u;
    if (n <= 524288ull) return 14u;
    return 15u;
}

static inline uint32_t next_pow2_gt(uint32_t v)
{
    uint32_t p = 1u;
    while (p <= v) {
        p <<= 1;
    }
    return p;
}

static void ntt_fs_dims_gpu(uint32_t n, uint32_t *n1_out, uint32_t *n2_out)
{
    const uint32_t logn = log2_u32(n);
    const uint32_t log1 = (logn + 1u) >> 1;
    const uint32_t log2 = logn - log1;
    *n1_out = 1u << log1;
    *n2_out = 1u << log2;
}

// ---------------------------------------------------------------------------
// Internal Zero-Wait GPU Encode Primitives (Pre-Allocated Scratch Upfront)
// ---------------------------------------------------------------------------

static bm_status encode_fr_mul_core(bm_gpu_zk *ctx, id<MTLCommandBuffer> cb,
                                    id<MTLBuffer> ab, size_t a_off,
                                    id<MTLBuffer> bb, size_t b_off,
                                    id<MTLBuffer> ob, size_t o_off, uint64_t n)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (n == 0ull) {
        return BM_OK;
    }
    const uint64_t ntg = (n + 127ull) >> 7;
    if (ntg > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->fr_mul;
    if (!pso_supports_tg(pso, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    gpu_fr_mul_p p;
    p.n = n;
    p.aligned16 =
        ((a_off & 15u) == 0u && (b_off & 15u) == 0u && (o_off & 15u) == 0u)
            ? 1u
            : 0u;
    p.pad = 0u;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:ab offset:a_off atIndex:0];
    [enc setBuffer:bb offset:b_off atIndex:1];
    [enc setBuffer:ob offset:o_off atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static inline uint64_t inv_warp_threads(uint64_t n, uint32_t chunk)
{
    const uint64_t span = 32ull * (uint64_t)chunk;
    return ((n + span - 1ull) / span) * 32ull;
}

static bm_status encode_fr_inv_core(bm_gpu_zk *ctx, id<MTLCommandBuffer> cb,
                                    BmZkScratch *sc, id<MTLBuffer> ib,
                                    size_t i_off, id<MTLBuffer> ob,
                                    size_t o_off, uint64_t n)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (n == 0ull) {
        return BM_OK;
    }
    if (!pso_supports_tg(lazy_cache_get(ctx)->fr_inv_fwd, 128u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->fr_inv_bwd, 128u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->fr_inv_single, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t al16 = ((i_off & 15u) == 0u && (o_off & 15u) == 0u) ? 1u : 0u;

    if (n <= 4096ull) {
        const uint32_t ch = (n <= 128ull) ? 4u : 32u;
        const uint64_t mt = inv_warp_threads(n, ch);
        const uint64_t ntg = (mt + 127ull) >> 7;
        if (mt > (uint64_t)UINT32_MAX || ntg > (uint64_t)UINT32_MAX) {
            return BM_ERR_RANGE;
        }
        if (!ensure_z_priv(sc, ctx->dev, ZSC_PRIV_A, (size_t)(n * 32ull))) {
            return BM_ERR_MEMORY;
        }
        gpu_fr_inv_p p = {n, ch, (uint32_t)mt, al16, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->fr_inv_single];
        [enc setBuffer:ib offset:i_off atIndex:0];
        [enc setBuffer:sc->_priv[ZSC_PRIV_A] offset:0 atIndex:1];
        [enc setBuffer:ob offset:o_off atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return BM_OK;
    }

    const uint32_t ch1 = 32u;
    const uint64_t m1 = inv_warp_threads(n, ch1);
    const uint64_t ntg1 = (m1 + 127ull) >> 7;
    if (m1 > (uint64_t)UINT32_MAX || ntg1 > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    const int two_lvl = (m1 > 4096ull) ? 1 : 0;
    const uint32_t ch2 = 32u;
    const uint64_t m2 = two_lvl ? inv_warp_threads(m1, ch2) : 0ull;
    const uint64_t ntg2 = two_lvl ? ((m2 + 127ull) >> 7) : 0ull;
    const uint32_t ch3 = 32u;
    const uint64_t m3 = two_lvl ? inv_warp_threads(m2, ch3) : inv_warp_threads(m1, ch2);
    const uint64_t ntg3 = (m3 + 127ull) >> 7;
    if (m2 > (uint64_t)UINT32_MAX || ntg2 > (uint64_t)UINT32_MAX ||
        m3 > (uint64_t)UINT32_MAX || ntg3 > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    // Pre-allocate ALL scratch buffers BEFORE opening the first encoder.
    if (!ensure_z_priv(sc, ctx->dev, ZSC_PRIV_A, (size_t)(n * 32ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_B, (size_t)(m1 * 32ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_C, (size_t)(m1 * 32ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_G, (size_t)(m1 * 32ull))) {
        return BM_ERR_MEMORY;
    }
    if (two_lvl) {
        if (!ensure_z_priv(sc, ctx->dev, ZSC_PRIV_D, (size_t)(m2 * 32ull)) ||
            !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_E, (size_t)(m2 * 32ull)) ||
            !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_F, (size_t)(m2 * 32ull))) {
            return BM_ERR_MEMORY;
        }
    }

    // Pass 1: level-1 prefix products + chunk products.
    {
        gpu_fr_inv_p p = {n, ch1, (uint32_t)m1, al16, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->fr_inv_fwd];
        [enc setBuffer:ib offset:i_off atIndex:0];
        [enc setBuffer:sc->_priv[ZSC_PRIV_A] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[ZSC_PRIV_B] offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    if (!two_lvl) {
        // Invert m1 chunk products directly into ZSC_PRIV_G.
        gpu_fr_inv_p p = {m1, ch2, (uint32_t)m3, 1u, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->fr_inv_single];
        [enc setBuffer:sc->_priv[ZSC_PRIV_B] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[ZSC_PRIV_C] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[ZSC_PRIV_G] offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg3, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    } else {
        // Level-2 chunk fwd on m1 -> m2, invert m2 -> ZSC_PRIV_F, unwind -> ZSC_PRIV_G.
        {
            gpu_fr_inv_p p = {m1, ch2, (uint32_t)m2, 1u, 0u};
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return BM_ERR_METAL;
            [enc setComputePipelineState:lazy_cache_get(ctx)->fr_inv_fwd];
            [enc setBuffer:sc->_priv[ZSC_PRIV_B] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[ZSC_PRIV_C] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[ZSC_PRIV_D] offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg2, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        {
            gpu_fr_inv_p p = {m2, ch3, (uint32_t)m3, 1u, 0u};
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return BM_ERR_METAL;
            [enc setComputePipelineState:lazy_cache_get(ctx)->fr_inv_single];
            [enc setBuffer:sc->_priv[ZSC_PRIV_D] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[ZSC_PRIV_E] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[ZSC_PRIV_F] offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof p atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg3, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        {
            gpu_fr_inv_p p = {m1, ch2, (uint32_t)m2, 1u, 0u};
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return BM_ERR_METAL;
            [enc setComputePipelineState:lazy_cache_get(ctx)->fr_inv_bwd];
            [enc setBuffer:sc->_priv[ZSC_PRIV_B] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[ZSC_PRIV_C] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[ZSC_PRIV_F] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[ZSC_PRIV_G] offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof p atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg2, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
    }

    // Final Pass: level-1 unwind into ob (exact in-place supported).
    {
        gpu_fr_inv_p p = {n, ch1, (uint32_t)m1, al16, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->fr_inv_bwd];
        [enc setBuffer:ib offset:i_off atIndex:0];
        [enc setBuffer:sc->_priv[ZSC_PRIV_A] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[ZSC_PRIV_G] offset:0 atIndex:2];
        [enc setBuffer:ob offset:o_off atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
    return BM_OK;
}

typedef struct fr_inv_host_plan {
    uint64_t n;
    uint32_t ch1;
    uint64_t m1;
    uint64_t ntg1;
    int two_lvl;
    uint32_t ch2;
    uint64_t m2;
    uint64_t ntg2;
    uint64_t m_top;
    uint32_t al16;
} fr_inv_host_plan;

static bm_status encode_fr_inv_fwd_top(bm_gpu_zk *ctx, id<MTLCommandBuffer> cb,
                                       BmZkScratch *sc, id<MTLBuffer> ib,
                                       size_t i_off, uint64_t n,
                                       fr_inv_host_plan *plan)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (!pso_supports_tg(lazy_cache_get(ctx)->fr_inv_fwd, 128u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->fr_inv_bwd, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t ch1 =
        (n <= 131072ull) ? 8u : ((n <= 524288ull) ? 16u : 32u);
    const uint64_t m1 = inv_warp_threads(n, ch1);
    const uint64_t ntg1 = (m1 + 127ull) >> 7;
    const int two_lvl = (m1 > 32768ull) ? 1 : 0;
    const uint32_t ch2 = (m1 <= 65536ull) ? 16u : 64u;
    const uint64_t m2 = two_lvl ? inv_warp_threads(m1, ch2) : 0ull;
    const uint64_t ntg2 = two_lvl ? ((m2 + 127ull) >> 7) : 0ull;
    const uint64_t m_top = two_lvl ? m2 : m1;
    if (m1 > (uint64_t)UINT32_MAX || ntg1 > (uint64_t)UINT32_MAX ||
        m2 > (uint64_t)UINT32_MAX || ntg2 > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (!ensure_z_priv(sc, ctx->dev, ZSC_PRIV_A, (size_t)(n * 32ull)) ||
        !ensure_z_sh(sc, ctx->dev, ZSC_SH_SMALL, (size_t)(m_top * 32ull))) {
        return BM_ERR_MEMORY;
    }
    if (two_lvl) {
        if (!ensure_z_priv(sc, ctx->dev, ZSC_PRIV_B, (size_t)(m1 * 32ull)) ||
            !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_C, (size_t)(m1 * 32ull)) ||
            !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_G, (size_t)(m1 * 32ull))) {
            return BM_ERR_MEMORY;
        }
    }
    plan->n = n;
    plan->ch1 = ch1;
    plan->m1 = m1;
    plan->ntg1 = ntg1;
    plan->two_lvl = two_lvl;
    plan->ch2 = ch2;
    plan->m2 = m2;
    plan->ntg2 = ntg2;
    plan->m_top = m_top;
    plan->al16 = ((i_off & 15u) == 0u) ? 1u : 0u;

    {
        gpu_fr_inv_p p = {n, ch1, (uint32_t)m1, plan->al16, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->fr_inv_fwd];
        [enc setBuffer:ib offset:i_off atIndex:0];
        [enc setBuffer:sc->_priv[ZSC_PRIV_A] offset:0 atIndex:1];
        [enc setBuffer:(two_lvl ? sc->_priv[ZSC_PRIV_B]
                                : sc->_sh[ZSC_SH_SMALL])
                offset:0
               atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
    if (two_lvl) {
        gpu_fr_inv_p p = {m1, ch2, (uint32_t)m2, 1u, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->fr_inv_fwd];
        [enc setBuffer:sc->_priv[ZSC_PRIV_B] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[ZSC_PRIV_C] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[ZSC_SH_SMALL] offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg2, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
    return BM_OK;
}

static bm_status encode_fr_inv_bwd_top(bm_gpu_zk *ctx, id<MTLCommandBuffer> cb,
                                       BmZkScratch *sc, id<MTLBuffer> ib,
                                       size_t i_off, id<MTLBuffer> ob,
                                       size_t o_off,
                                       const fr_inv_host_plan *plan)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (plan->two_lvl) {
        gpu_fr_inv_p p = {plan->m1, plan->ch2, (uint32_t)plan->m2, 1u, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->fr_inv_bwd];
        [enc setBuffer:sc->_priv[ZSC_PRIV_B] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[ZSC_PRIV_C] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[ZSC_SH_SMALL] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[ZSC_PRIV_G] offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)plan->ntg2, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
    {
        const uint32_t al16 =
            ((i_off & 15u) == 0u && (o_off & 15u) == 0u) ? 1u : 0u;
        gpu_fr_inv_p p = {plan->n, plan->ch1, (uint32_t)plan->m1, al16, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->fr_inv_bwd];
        [enc setBuffer:ib offset:i_off atIndex:0];
        [enc setBuffer:sc->_priv[ZSC_PRIV_A] offset:0 atIndex:1];
        [enc setBuffer:(plan->two_lvl ? sc->_priv[ZSC_PRIV_G]
                                      : sc->_sh[ZSC_SH_SMALL])
                offset:0
               atIndex:2];
        [enc setBuffer:ob offset:o_off atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)plan->ntg1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
    return BM_OK;
}

static bm_status encode_ntt_small_dispatch(
    bm_gpu_zk *ctx, id<MTLCommandBuffer> cb, id<MTLBuffer> ib, size_t i_off,
    id<MTLBuffer> ob, size_t o_off, uint32_t batch, uint32_t n,
    bm_zk_ntt_dir dir, int apply_scale, int apply_fs_tw, uint32_t row_offset,
    id<MTLBuffer> tw_small, id<MTLBuffer> tw_fs_lo, id<MTLBuffer> tw_fs_hi,
    const bm_zk_fe256 *scale_mont)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputePipelineState> pso = (n <= 256u)
                                          ? lazy_cache_get(ctx)->ntt_256
                                          : (n <= 512u ? lazy_cache_get(ctx)->ntt_512
                                                       : lazy_cache_get(ctx)->ntt_1024);
    const uint32_t tgsz = (n <= 2u) ? 1u : (n <= 512u ? (n >> 1) : 256u);
    if (!pso_supports_tg(pso, tgsz)) {
        return BM_ERR_UNSUPPORTED;
    }
    gpu_ntt_small_p p;
    memset(&p, 0, sizeof p);
    p.n = n;
    p.logn = log2_u32(n);
    p.batch = batch;
    p.is_inv = (dir == BM_ZK_NTT_INVERSE) ? 1u : 0u;
    p.apply_scale = apply_scale ? 1u : 0u;
    p.apply_fs_tw = apply_fs_tw ? 1u : 0u;
    p.row_offset = row_offset;
    p.aligned16 = ((i_off & 15u) == 0u && (o_off & 15u) == 0u) ? 1u : 0u;
    if (scale_mont != NULL) {
        fe_to_u32_8(scale_mont, p.n_inv_mont);
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    [enc setComputePipelineState:pso];
    [enc setBuffer:ib offset:i_off atIndex:0];
    [enc setBuffer:ob offset:o_off atIndex:1];
    [enc setBuffer:tw_small offset:0 atIndex:2];
    [enc setBuffer:(tw_fs_lo != nil ? tw_fs_lo : tw_small) offset:0 atIndex:3];
    [enc setBuffer:(tw_fs_hi != nil ? tw_fs_hi : tw_small) offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tgsz, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_transpose_dispatch(
    bm_gpu_zk *ctx, id<MTLCommandBuffer> cb, id<MTLBuffer> src, size_t s_off,
    id<MTLBuffer> dst, size_t d_off, uint32_t rows, uint32_t cols,
    uint32_t src_stride, uint32_t dst_stride, uint32_t batch,
    uint32_t src_poly_stride, uint32_t dst_poly_stride)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->transpose_fe;
    if (!pso_supports_tg(pso, 64u)) {
        return BM_ERR_UNSUPPORTED;
    }
    gpu_tr_p p = {rows,
                  cols,
                  src_stride,
                  dst_stride,
                  batch,
                  src_poly_stride,
                  dst_poly_stride,
                  ((s_off & 15u) == 0u && (d_off & 15u) == 0u) ? 1u : 0u};
    const NSUInteger gx = (cols + 7u) >> 3;
    const NSUInteger gy = (rows + 7u) >> 3;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    [enc setComputePipelineState:pso];
    [enc setBuffer:src offset:s_off atIndex:0];
    [enc setBuffer:dst offset:d_off atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, batch)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_fr_ntt_core(bm_gpu_zk *ctx, id<MTLCommandBuffer> cb,
                                    BmZkScratch *sc, id<MTLBuffer> ib,
                                    size_t i_off, id<MTLBuffer> ob,
                                    size_t o_off, uint64_t batch, uint32_t n,
                                    bm_zk_ntt_dir dir)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (batch == 0ull) {
        return BM_OK;
    }
    if (n == 1u) {
        if (ib == ob && i_off == o_off) return BM_OK;
        const uint64_t ntg = (batch + 127ull) >> 7;
        if (ntg > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
        if (!pso_supports_tg(lazy_cache_get(ctx)->copy_fe, 128u)) {
            return BM_ERR_UNSUPPORTED;
        }
        gpu_copy_p p = {batch,
                        ((i_off & 15u) == 0u && (o_off & 15u) == 0u) ? 1u : 0u,
                        0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->copy_fe];
        [enc setBuffer:ib offset:i_off atIndex:0];
        [enc setBuffer:ob offset:o_off atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        return BM_OK;
    }
    if (batch > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    if (n <= 1024u) {
        id<MTLBuffer> tw_lo = nil;
        bm_zk_fe256 ninv;
        bm_status st = get_ntt_tw_bufs(ctx, n, dir, &tw_lo, NULL, &ninv);
        if (st != BM_OK) return st;
        return encode_ntt_small_dispatch(
            ctx, cb, ib, i_off, ob, o_off, (uint32_t)batch, n, dir,
            (dir == BM_ZK_NTT_INVERSE) ? 1 : 0, 0, 0u, tw_lo, nil, nil, &ninv);
    }

    // Four-Step Bailey NTT (n in [2048, 1048576], n = n1 * n2 with n1, n2 <= 1024).
    uint32_t n1 = 0u, n2 = 0u;
    ntt_fs_dims_gpu(n, &n1, &n2);
    const uint64_t total_n2 = batch * (uint64_t)n2;
    const uint64_t total_n1 = batch * (uint64_t)n1;
    if (total_n2 > (uint64_t)UINT32_MAX || total_n1 > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    uint64_t total_bytes = 0ull;
    if (mul_u64_ovf(batch, (uint64_t)n * 32ull, &total_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLComputePipelineState> p1 =
        (n1 <= 256u) ? lazy_cache_get(ctx)->ntt_256
                     : (n1 <= 512u ? lazy_cache_get(ctx)->ntt_512 : lazy_cache_get(ctx)->ntt_1024);
    id<MTLComputePipelineState> p2 =
        (n2 <= 256u) ? lazy_cache_get(ctx)->ntt_256
                     : (n2 <= 512u ? lazy_cache_get(ctx)->ntt_512 : lazy_cache_get(ctx)->ntt_1024);
    const uint32_t tg1 = (n1 <= 512u) ? (n1 >> 1) : 256u;
    const uint32_t tg2 = (n2 <= 512u) ? (n2 >> 1) : 256u;
    if (!pso_supports_tg(lazy_cache_get(ctx)->transpose_fe, 64u) ||
        !pso_supports_tg(p1, tg1) || !pso_supports_tg(p2, tg2)) {
        return BM_ERR_UNSUPPORTED;
    }

    // Fetch all twiddles and allocate ALL scratch BEFORE opening any encoder!
    id<MTLBuffer> tw_n1 = nil, tw_n2 = nil, tw_fs_lo = nil, tw_fs_hi = nil;
    bm_zk_fe256 ninv;
    bm_status st = get_ntt_tw_bufs(ctx, n1, dir, &tw_n1, NULL, NULL);
    if (st != BM_OK) return st;
    st = get_ntt_tw_bufs(ctx, n2, dir, &tw_n2, NULL, NULL);
    if (st != BM_OK) return st;
    st = get_ntt_tw_bufs(ctx, n, dir, &tw_fs_lo, &tw_fs_hi, &ninv);
    if (st != BM_OK) return st;
    if (!ensure_z_priv(sc, ctx->dev, ZSC_PRIV_A, (size_t)total_bytes) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_B, (size_t)total_bytes)) {
        return BM_ERR_MEMORY;
    }

    // 1. Transpose in[b][n1][n2] -> tmpA[b][n2][n1].
    st = encode_transpose_dispatch(ctx, cb, ib, i_off, sc->_priv[ZSC_PRIV_A],
                                   0u, n1, n2, n2, n1, (uint32_t)batch, n, n);
    if (st != BM_OK) return st;

    // 2. For each poly b, run n2 contiguous n1-NTTs + fused twiddle w^(j2*k1).
    for (uint64_t b = 0ull; b < batch; b++) {
        const size_t boff = (size_t)(b * (uint64_t)n * 32ull);
        st = encode_ntt_small_dispatch(
            ctx, cb, sc->_priv[ZSC_PRIV_A], boff, sc->_priv[ZSC_PRIV_A], boff,
            n2, n1, dir, 0, 1, 0u, tw_n1, tw_fs_lo, tw_fs_hi, NULL);
        if (st != BM_OK) return st;
    }

    // 3. Transpose tmpA[b][n2][n1] -> tmpB[b][n1][n2].
    st = encode_transpose_dispatch(ctx, cb, sc->_priv[ZSC_PRIV_A], 0u,
                                   sc->_priv[ZSC_PRIV_B], 0u, n2, n1, n1, n2,
                                   (uint32_t)batch, n, n);
    if (st != BM_OK) return st;

    // 4. All batch * n1 contiguous n2-NTTs (+ 1/n scale if inverse).
    st = encode_ntt_small_dispatch(
        ctx, cb, sc->_priv[ZSC_PRIV_B], 0u, sc->_priv[ZSC_PRIV_B], 0u,
        (uint32_t)total_n1, n2, dir, (dir == BM_ZK_NTT_INVERSE) ? 1 : 0, 0, 0u,
        tw_n2, nil, nil, &ninv);
    if (st != BM_OK) return st;

    // 5. Transpose tmpB[b][n1][n2] -> out[b][n2][n1].
    return encode_transpose_dispatch(ctx, cb, sc->_priv[ZSC_PRIV_B], 0u, ob,
                                     o_off, n1, n2, n2, n1, (uint32_t)batch, n,
                                     n);
}

typedef struct host_xyzz {
    bm_zk_fe256 x, y, zz, zzz;
} host_xyzz;

static inline int host_fe_is_zero(const bm_zk_fe256 *a)
{
    return (a->limb[0] | a->limb[1] | a->limb[2] | a->limb[3]) == 0ull;
}

static void host_xyzz_dbl(const host_xyzz *p, host_xyzz *r)
{
    if (host_fe_is_zero(&p->zz) || host_fe_is_zero(&p->y)) {
        memset(r, 0, sizeof *r);
        return;
    }
    bm_zk_fe256 u, v, w, s, xx, m, mm, ss, x3, sx, msx, wy, y3, zz3, zzz3;
    bm_zk_fq_add(&p->y, &p->y, &u);
    bm_zk_fq_mul_mont(&u, &u, &v);
    bm_zk_fq_mul_mont(&u, &v, &w);
    bm_zk_fq_mul_mont(&p->x, &v, &s);
    bm_zk_fq_mul_mont(&p->x, &p->x, &xx);
    bm_zk_fq_add(&xx, &xx, &m);
    bm_zk_fq_add(&m, &xx, &m);
    bm_zk_fq_mul_mont(&m, &m, &mm);
    bm_zk_fq_add(&s, &s, &ss);
    bm_zk_fq_sub(&mm, &ss, &x3);
    bm_zk_fq_sub(&s, &x3, &sx);
    bm_zk_fq_mul_mont(&m, &sx, &msx);
    bm_zk_fq_mul_mont(&w, &p->y, &wy);
    bm_zk_fq_sub(&msx, &wy, &y3);
    bm_zk_fq_mul_mont(&v, &p->zz, &zz3);
    bm_zk_fq_mul_mont(&w, &p->zzz, &zzz3);
    r->x = x3;
    r->y = y3;
    r->zz = zz3;
    r->zzz = zzz3;
}

static void host_xyzz_add(const host_xyzz *p1, const host_xyzz *p2,
                          host_xyzz *r)
{
    if (host_fe_is_zero(&p1->zz)) {
        *r = *p2;
        return;
    }
    if (host_fe_is_zero(&p2->zz)) {
        *r = *p1;
        return;
    }
    bm_zk_fe256 u1, u2, s1, s2, dp, dr;
    bm_zk_fq_mul_mont(&p1->x, &p2->zz, &u1);
    bm_zk_fq_mul_mont(&p2->x, &p1->zz, &u2);
    bm_zk_fq_mul_mont(&p1->y, &p2->zzz, &s1);
    bm_zk_fq_mul_mont(&p2->y, &p1->zzz, &s2);
    bm_zk_fq_sub(&u2, &u1, &dp);
    bm_zk_fq_sub(&s2, &s1, &dr);
    if (host_fe_is_zero(&dp)) {
        if (host_fe_is_zero(&dr)) {
            host_xyzz_dbl(p1, r);
        } else {
            memset(r, 0, sizeof *r);
        }
        return;
    }
    bm_zk_fe256 pp, ppp, q, qq, dr2, t1, x3, qx, dqx, sp, y3, zz12, zz3, zzz12,
        zzz3;
    bm_zk_fq_mul_mont(&dp, &dp, &pp);
    bm_zk_fq_mul_mont(&dp, &pp, &ppp);
    bm_zk_fq_mul_mont(&u1, &pp, &q);
    bm_zk_fq_add(&q, &q, &qq);
    bm_zk_fq_mul_mont(&dr, &dr, &dr2);
    bm_zk_fq_sub(&dr2, &ppp, &t1);
    bm_zk_fq_sub(&t1, &qq, &x3);
    bm_zk_fq_sub(&q, &x3, &qx);
    bm_zk_fq_mul_mont(&dr, &qx, &dqx);
    bm_zk_fq_mul_mont(&s1, &ppp, &sp);
    bm_zk_fq_sub(&dqx, &sp, &y3);
    bm_zk_fq_mul_mont(&p1->zz, &p2->zz, &zz12);
    bm_zk_fq_mul_mont(&zz12, &pp, &zz3);
    bm_zk_fq_mul_mont(&p1->zzz, &p2->zzz, &zzz12);
    bm_zk_fq_mul_mont(&zzz12, &ppp, &zzz3);
    r->x = x3;
    r->y = y3;
    r->zz = zz3;
    r->zzz = zzz3;
}

static void host_fold_xyzz_wins_to_affine(const host_xyzz *wins,
                                          uint32_t n_wins, uint32_t c_bits,
                                          bm_zk_g1_affine *out)
{
    memset(out, 0, sizeof *out);
    if (n_wins == 0u) {
        return;
    }
    host_xyzz total = wins[n_wins - 1u];
    for (int w = (int)n_wins - 2; w >= 0; w--) {
        for (uint32_t k = 0u; k < c_bits; k++) {
            host_xyzz_dbl(&total, &total);
        }
        host_xyzz_add(&total, &wins[w], &total);
    }
    if (host_fe_is_zero(&total.zz)) {
        return;
    }
    bm_zk_fe256 prod, t, inv_zz, inv_zzz, xm, ym;
    bm_zk_fq_mul_mont(&total.zz, &total.zzz, &prod);
    bm_zk_fq_inv_mont(&prod, &t);
    bm_zk_fq_mul_mont(&t, &total.zzz, &inv_zz);
    bm_zk_fq_mul_mont(&t, &total.zz, &inv_zzz);
    bm_zk_fq_mul_mont(&total.x, &inv_zz, &xm);
    bm_zk_fq_mul_mont(&total.y, &inv_zzz, &ym);
    bm_zk_fq_from_mont(&xm, &out->x);
    bm_zk_fq_from_mont(&ym, &out->y);
}

static bm_status encode_bn254_msm_core(bm_gpu_zk *ctx, id<MTLCommandBuffer> cb,
                                       BmZkScratch *sc, id<MTLBuffer> sb,
                                       size_t s_off, id<MTLBuffer> pb,
                                       size_t p_off, uint64_t n,
                                       id<MTLBuffer> ob, size_t o_off,
                                       int host_fold, uint32_t *out_c_bits,
                                       uint32_t *out_n_wins)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (!host_fold && !pso_supports_tg(lazy_cache_get(ctx)->msm_window_fold, 1u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t o_al16 = ((o_off & 15u) == 0u) ? 1u : 0u;
    if (n == 0ull) {
        if (out_c_bits != NULL) *out_c_bits = 0u;
        if (out_n_wins != NULL) *out_n_wins = 0u;
        if (host_fold) {
            return BM_OK;
        }
        if (!ensure_z_priv(sc, ctx->dev, ZSC_PRIV_DUM, 128u)) {
            return BM_ERR_MEMORY;
        }
        gpu_msm_fold_p fp = {0u, 0u, 1u, o_al16};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->msm_window_fold];
        [enc setBuffer:sc->_priv[ZSC_PRIV_DUM] offset:0 atIndex:0];
        [enc setBuffer:ob offset:o_off atIndex:1];
        [enc setBytes:&fp length:sizeof fp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        return BM_OK;
    }
    if (n > 0x3FFFFFFFull) {
        return BM_ERR_RANGE;
    }
    const uint32_t c_bits = choose_gpu_msm_c(n);
    const uint32_t n_wins = (254u + c_bits) / c_bits;
    if (out_c_bits != NULL) *out_c_bits = c_bits;
    if (out_n_wins != NULL) *out_n_wins = n_wins;
    const uint32_t n_buckets = 1u << (c_bits - 1u);
    const uint32_t g_threads = (n_buckets >= 64u) ? 64u : n_buckets;
    const uint32_t slice_len = n_buckets / g_threads;
    const uint32_t log_l = log2_u32(slice_len);

    if (!pso_supports_tg(lazy_cache_get(ctx)->msm_prep, 128u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->msm_radix_hist, 256u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->msm_radix_scan_tiles, 256u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->msm_radix_scan_bins, 256u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->msm_radix_scatter, 256u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->msm_zero_buckets, 128u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->msm_bucket_chunk_sum, 128u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->msm_merge_carries, 64u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->msm_bucket_reduce, g_threads)) {
        return BM_ERR_UNSUPPORTED;
    }

    const uint32_t n32 = (uint32_t)n;
    const uint32_t n_tiles = (n32 + ZK_MSM_RADIX_TILE - 1u) / ZK_MSM_RADIX_TILE;
    const uint32_t n_chunks = (n32 + ZK_MSM_SUM_CHUNK - 1u) / ZK_MSM_SUM_CHUNK;
    const uint32_t hi_max = n_buckets >> 8;
    const int need_hi_pass = (hi_max > 0u) ? 1 : 0;
    const uint32_t hi_bins = need_hi_pass ? next_pow2_gt(hi_max) : 0u;
    if (hi_bins > 256u) {
        return BM_ERR_RANGE;
    }

    uint64_t total_wn = (uint64_t)n_wins * n;
    uint64_t total_bkt = (uint64_t)n_wins * (uint64_t)n_buckets;
    uint64_t total_ch = (uint64_t)n_wins * (uint64_t)n_chunks;
    uint64_t hist_elems = (uint64_t)n_wins * (uint64_t)n_tiles * 256ull;
    uint64_t carry_b_n = (n_chunks > 64u)
                             ? (uint64_t)n_wins *
                                   ((uint64_t)((n_chunks + 63u) >> 6) * 2ull)
                             : 1ull;

    // Pre-allocate ALL 14 private scratch buffers BEFORE opening any encoder!
    if (!ensure_z_priv(sc, ctx->dev, ZSC_PRIV_A, (size_t)(n * 64ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_B, (size_t)(total_wn * 2ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_C, (size_t)(total_wn * 4ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_D, (size_t)(total_wn * 2ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_E, (size_t)(total_wn * 4ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_F, (size_t)(hist_elems * 4ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_G,
                       (size_t)((uint64_t)n_wins * 256ull * 4ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_H, (size_t)(total_bkt * 128ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_I, (size_t)(total_ch * 2ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_J, (size_t)(total_ch * 128ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_K, (size_t)(carry_b_n * 2ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_L, (size_t)(carry_b_n * 128ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_M,
                       (size_t)((uint64_t)n_wins * g_threads * 3ull * 128ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_N,
                       (size_t)((uint64_t)n_wins * 128ull))) {
        return BM_ERR_MEMORY;
    }

    // 1. Convert affine points to Montgomery Fq and emit signed-window keys.
    {
        gpu_msm_prep_p pp = {
            n32, c_bits, n_wins, n_buckets,
            ((s_off & 15u) == 0u && (p_off & 15u) == 0u) ? 1u : 0u, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->msm_prep];
        [enc setBuffer:sb offset:s_off atIndex:0];
        [enc setBuffer:pb offset:p_off atIndex:1];
        [enc setBuffer:sc->_priv[ZSC_PRIV_A] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[ZSC_PRIV_B] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[ZSC_PRIV_C] offset:0 atIndex:4];
        [enc setBytes:&pp length:sizeof pp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((n32 + 127u) >> 7, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    // 2. Acyclic 1- or 2-pass batched LSD radix sort on 16-bit bucket keys.
    id<MTLBuffer> k_cur = sc->_priv[ZSC_PRIV_B];
    id<MTLBuffer> v_cur = sc->_priv[ZSC_PRIV_C];
    id<MTLBuffer> k_nxt = sc->_priv[ZSC_PRIV_D];
    id<MTLBuffer> v_nxt = sc->_priv[ZSC_PRIV_E];
    const int n_passes = need_hi_pass ? 2 : 1;
    for (int pass = 0; pass < n_passes; pass++) {
        const uint32_t shift = (pass == 0) ? 0u : 8u;
        const uint32_t nbins = (pass == 0) ? 256u : hi_bins;
        gpu_msm_radix_p rp = {n32, n_tiles, nbins, shift, n_wins, 0u};
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return BM_ERR_METAL;
            [enc setComputePipelineState:lazy_cache_get(ctx)->msm_radix_hist];
            [enc setBuffer:k_cur offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[ZSC_PRIV_F] offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof rp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_tiles, n_wins, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return BM_ERR_METAL;
            [enc setComputePipelineState:lazy_cache_get(ctx)->msm_radix_scan_tiles];
            [enc setBuffer:sc->_priv[ZSC_PRIV_F] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[ZSC_PRIV_G] offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof rp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(nbins, n_wins, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return BM_ERR_METAL;
            [enc setComputePipelineState:lazy_cache_get(ctx)->msm_radix_scan_bins];
            [enc setBuffer:sc->_priv[ZSC_PRIV_G] offset:0 atIndex:0];
            [enc setBytes:&rp length:sizeof rp atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(n_wins, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return BM_ERR_METAL;
            [enc setComputePipelineState:lazy_cache_get(ctx)->msm_radix_scatter];
            [enc setBuffer:k_cur offset:0 atIndex:0];
            [enc setBuffer:v_cur offset:0 atIndex:1];
            [enc setBuffer:k_nxt offset:0 atIndex:2];
            [enc setBuffer:v_nxt offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[ZSC_PRIV_F] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[ZSC_PRIV_G] offset:0 atIndex:5];
            [enc setBytes:&rp length:sizeof rp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_tiles, n_wins, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        id<MTLBuffer> tk = k_cur; k_cur = k_nxt; k_nxt = tk;
        id<MTLBuffer> tv = v_cur; v_cur = v_nxt; v_nxt = tv;
    }

    // 3. Zero buckets & run fixed-chunk segmented bucket accumulation.
    {
        gpu_msm_zero_p zp = {total_bkt};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->msm_zero_buckets];
        [enc setBuffer:sc->_priv[ZSC_PRIV_H] offset:0 atIndex:0];
        [enc setBytes:&zp length:sizeof zp atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((total_bkt + 127ull) >> 7), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }
    {
        gpu_msm_sum_p sp = {n32, n_chunks, n_buckets, n_wins};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->msm_bucket_chunk_sum];
        [enc setBuffer:k_cur offset:0 atIndex:0];
        [enc setBuffer:v_cur offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[ZSC_PRIV_A] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[ZSC_PRIV_H] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[ZSC_PRIV_I] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[ZSC_PRIV_J] offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof sp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((n_chunks + 127u) >> 7, n_wins, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
    }

    // 4. Recursive 32x-shrinking carry merge (handles even 100% identical keys!).
    if (n_chunks > 1u) {
        id<MTLBuffer> ck_in = sc->_priv[ZSC_PRIV_I];
        id<MTLBuffer> cp_in = sc->_priv[ZSC_PRIV_J];
        id<MTLBuffer> ck_out = sc->_priv[ZSC_PRIV_K];
        id<MTLBuffer> cp_out = sc->_priv[ZSC_PRIV_L];
        uint32_t cur_n = n_chunks;
        while (cur_n > 64u) {
            const uint32_t out_grps = (cur_n + 63u) >> 6;
            gpu_msm_carry_p cp = {cur_n, out_grps, n_buckets, n_wins, 0u, 0u};
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return BM_ERR_METAL;
            [enc setComputePipelineState:lazy_cache_get(ctx)->msm_merge_carries];
            [enc setBuffer:ck_in offset:0 atIndex:0];
            [enc setBuffer:cp_in offset:0 atIndex:1];
            [enc setBuffer:ck_out offset:0 atIndex:2];
            [enc setBuffer:cp_out offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[ZSC_PRIV_H] offset:0 atIndex:4];
            [enc setBytes:&cp length:sizeof cp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((out_grps + 63u) >> 6, n_wins, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            id<MTLBuffer> tk = ck_in; ck_in = ck_out; ck_out = tk;
            id<MTLBuffer> tp = cp_in; cp_in = cp_out; cp_out = tp;
            cur_n = out_grps * 2u;
        }
        gpu_msm_carry_p fp = {cur_n, 1u, n_buckets, n_wins, 1u, 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->msm_merge_carries];
        [enc setBuffer:ck_in offset:0 atIndex:0];
        [enc setBuffer:cp_in offset:0 atIndex:1];
        [enc setBuffer:ck_out offset:0 atIndex:2];
        [enc setBuffer:cp_out offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[ZSC_PRIV_H] offset:0 atIndex:4];
        [enc setBytes:&fp length:sizeof fp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, n_wins, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
    }

    // 5. Parallel binary-tree running-sum reduction per window.
    {
        gpu_msm_reduce_p rp = {n_buckets, n_wins, g_threads, log_l};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->msm_bucket_reduce];
        [enc setBuffer:sc->_priv[ZSC_PRIV_H] offset:0 atIndex:0];
        [enc setBuffer:(host_fold ? ob : sc->_priv[ZSC_PRIV_N])
                offset:(host_fold ? o_off : 0u)
               atIndex:1];
        [enc setBuffer:sc->_priv[ZSC_PRIV_M] offset:0 atIndex:2];
        [enc setBytes:&rp length:sizeof rp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_wins, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(g_threads, 1, 1)];
        [enc endEncoding];
    }

    // 6. Final Horner window fold + XYZZ -> canonical standard affine output
    //    (skipped on GPU when host_fold != 0 so ARM64 CPU folds <=32 wins in ~12 us).
    if (!host_fold) {
        gpu_msm_fold_p fp = {c_bits, n_wins, 0u, o_al16};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->msm_window_fold];
        [enc setBuffer:sc->_priv[ZSC_PRIV_N] offset:0 atIndex:0];
        [enc setBuffer:ob offset:o_off atIndex:1];
        [enc setBytes:&fp length:sizeof fp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
    }
    return BM_OK;
}

static bm_status encode_p2_batch_core(bm_gpu_zk *ctx, id<MTLCommandBuffer> cb,
                                      id<MTLBuffer> lb, size_t l_off,
                                      id<MTLBuffer> rb, size_t r_off,
                                      id<MTLBuffer> ob, size_t o_off,
                                      uint64_t batch)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (batch == 0ull) {
        return BM_OK;
    }
    const uint64_t ntg = (batch + 63ull) >> 6;
    if (ntg > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    id<MTLComputePipelineState> pso = lazy_cache_get(ctx)->p2_batch;
    if (!pso_supports_tg(pso, 64u)) {
        return BM_ERR_UNSUPPORTED;
    }
    gpu_p2_batch_p p = {
        batch,
        ((l_off & 15u) == 0u && (r_off & 15u) == 0u && (o_off & 15u) == 0u)
            ? 1u
            : 0u,
        0u};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    [enc setComputePipelineState:pso];
    [enc setBuffer:lb offset:l_off atIndex:0];
    [enc setBuffer:rb offset:r_off atIndex:1];
    [enc setBuffer:ob offset:o_off atIndex:2];
    [enc setBuffer:lazy_cache_get(ctx)->p2_consts_buf offset:0 atIndex:3];
    [enc setBytes:&p length:sizeof p atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc endEncoding];
    return BM_OK;
}

// Level-by-level Poseidon2 Merkle encoder.
// When stop_levels == 0: reduces all n_leaves down to 1 root into root_b.
// When stop_levels > 0 (HETERO): reduces g_leaves across stop_levels levels
// into sub_roots_b (and writes [0, parents) into heap_b at each level if != nil).
static bm_status encode_p2_merkle_core(
    bm_gpu_zk *ctx, id<MTLCommandBuffer> cb, BmZkScratch *sc,
    id<MTLBuffer> leaves_b, size_t leaves_off, uint64_t total_leaves,
    uint64_t g_leaves, uint32_t stop_levels, id<MTLBuffer> root_b,
    size_t root_off, id<MTLBuffer> heap_b, size_t heap_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (total_leaves == 1ull) {
        if (!pso_supports_tg(lazy_cache_get(ctx)->copy_fe, 1u)) {
            return BM_ERR_UNSUPPORTED;
        }
        {
            gpu_copy_p cp = {1ull,
                             ((leaves_off & 15u) == 0u && (root_off & 15u) == 0u)
                                 ? 1u
                                 : 0u,
                             0u};
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return BM_ERR_METAL;
            [enc setComputePipelineState:lazy_cache_get(ctx)->copy_fe];
            [enc setBuffer:leaves_b offset:leaves_off atIndex:0];
            [enc setBuffer:root_b offset:root_off atIndex:1];
            [enc setBytes:&cp length:sizeof cp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
        }
        if (heap_b != nil) {
            gpu_copy_p cp = {1ull,
                             ((leaves_off & 15u) == 0u && (heap_off & 15u) == 0u)
                                 ? 1u
                                 : 0u,
                             0u};
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return BM_ERR_METAL;
            [enc setComputePipelineState:lazy_cache_get(ctx)->copy_fe];
            [enc setBuffer:leaves_b offset:leaves_off atIndex:0];
            [enc setBuffer:heap_b offset:heap_off atIndex:1];
            [enc setBytes:&cp length:sizeof cp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
        }
        return BM_OK;
    }

    if (!pso_supports_tg(lazy_cache_get(ctx)->p2_merkle_lvl, 64u) ||
        !pso_supports_tg(lazy_cache_get(ctx)->p2_merkle_sub64, 32u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t p0 = g_leaves >> 1;
    if (((p0 + 63ull) >> 6) > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    // Pre-allocate ALL ping/pong + per-slot unused dummy BEFORE opening encoder!
    const uint64_t p1 = (p0 > 1ull) ? (p0 >> 1) : 1ull;
    if (!ensure_z_priv(sc, ctx->dev, ZSC_PRIV_A, (size_t)(p0 * 32ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_B, (size_t)(p1 * 32ull)) ||
        !ensure_z_priv(sc, ctx->dev, ZSC_PRIV_DUM, 64u)) {
        return BM_ERR_MEMORY;
    }

    uint32_t total_lvls = 0u;
    if (stop_levels > 0u) {
        total_lvls = stop_levels;
    } else {
        uint64_t tmp = g_leaves;
        while (tmp > 1ull) {
            total_lvls++;
            tmp >>= 1;
        }
    }

    uint64_t cur_parents = g_leaves >> 1;
    uint64_t lvl_total = total_leaves >> 1;
    id<MTLBuffer> cur_src = leaves_b;
    size_t cur_src_off = leaves_off;
    uint32_t lvl = 0u;
    uint32_t pass_idx = 0u;

    while (lvl < total_lvls) {
        const uint32_t rem = total_lvls - lvl;
        const int is_first = (lvl == 0u);
        if (rem == 6u && cur_parents == 32ull) {
            const uint64_t n_sub = cur_parents >> 5;
            const int is_last = (lvl + 6u == total_lvls);
            id<MTLBuffer> cur_dst =
                is_last ? root_b
                        : ((pass_idx & 1u) == 0u ? sc->_priv[ZSC_PRIV_A]
                                                 : sc->_priv[ZSC_PRIV_B]);
            const size_t cur_dst_off = is_last ? root_off : 0u;

            gpu_p2_merkle_sub64_p sp;
            memset(&sp, 0, sizeof sp);
            sp.n_sub = n_sub;
            sp.lvl_total_in = lvl_total << 1;
            sp.src_is_std = is_first ? 1u : 0u;
            sp.dst_is_std = is_last ? 1u : 0u;
            sp.write_heap = (heap_b != nil) ? 1u : 0u;
            sp.copy_leaves_heap = (heap_b != nil && is_first) ? 1u : 0u;
            sp.src_aligned16 = ((cur_src_off & 15u) == 0u) ? 1u : 0u;
            sp.dst_aligned16 = ((cur_dst_off & 15u) == 0u) ? 1u : 0u;
            sp.heap_aligned16 =
                (heap_b != nil && (heap_off & 15u) == 0u) ? 1u : 0u;

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) return BM_ERR_METAL;
            [enc setComputePipelineState:lazy_cache_get(ctx)->p2_merkle_sub64];
            [enc setBuffer:cur_src offset:cur_src_off atIndex:0];
            [enc setBuffer:cur_dst offset:cur_dst_off atIndex:1];
            [enc setBuffer:(heap_b != nil ? heap_b : sc->_priv[ZSC_PRIV_DUM])
                    offset:(heap_b != nil ? heap_off : 0u)
                   atIndex:2];
            [enc setBuffer:lazy_cache_get(ctx)->p2_consts_buf offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof sp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_sub, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];

            cur_src = cur_dst;
            cur_src_off = cur_dst_off;
            cur_parents >>= 6;
            lvl_total >>= 6;
            lvl += 6u;
            pass_idx++;
            continue;
        }

        const int is_last = (lvl + 1u == total_lvls);
        id<MTLBuffer> cur_dst =
            is_last ? root_b
                    : ((pass_idx & 1u) == 0u ? sc->_priv[ZSC_PRIV_A]
                                             : sc->_priv[ZSC_PRIV_B]);
        const size_t cur_dst_off = is_last ? root_off : 0u;

        gpu_p2_merkle_lvl_p mp;
        memset(&mp, 0, sizeof mp);
        mp.parents = cur_parents;
        mp.heap_dst_off = (heap_b != nil) ? (lvl_total - 1ull) : 0ull;
        mp.heap_leaf_off =
            (heap_b != nil && is_first) ? (total_leaves - 1ull) : 0ull;
        mp.src_is_std = is_first ? 1u : 0u;
        mp.dst_is_std = is_last ? 1u : 0u;
        mp.write_heap = (heap_b != nil) ? 1u : 0u;
        mp.copy_leaves_heap = (heap_b != nil && is_first) ? 1u : 0u;
        mp.src_aligned16 = ((cur_src_off & 15u) == 0u) ? 1u : 0u;
        mp.dst_aligned16 = ((cur_dst_off & 15u) == 0u) ? 1u : 0u;
        mp.heap_aligned16 =
            (heap_b != nil && (heap_off & 15u) == 0u) ? 1u : 0u;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:lazy_cache_get(ctx)->p2_merkle_lvl];
        [enc setBuffer:cur_src offset:cur_src_off atIndex:0];
        [enc setBuffer:cur_dst offset:cur_dst_off atIndex:1];
        [enc setBuffer:(heap_b != nil ? heap_b : sc->_priv[ZSC_PRIV_DUM])
                offset:(heap_b != nil ? heap_off : 0u)
               atIndex:2];
        [enc setBuffer:lazy_cache_get(ctx)->p2_consts_buf offset:0 atIndex:3];
        [enc setBytes:&mp length:sizeof mp atIndex:4];
        const uint64_t tgsz = (cur_parents < 64ull) ? cur_parents : 64ull;
        const uint64_t ntg = (cur_parents + tgsz - 1ull) / tgsz;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tgsz, 1, 1)];
        [enc endEncoding];

        cur_src = cur_dst;
        cur_src_off = cur_dst_off;
        cur_parents >>= 1;
        lvl_total >>= 1;
        lvl++;
        pass_idx++;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Zero-Wait _encode APIs (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_zk_fr_mul_encode(bm_gpu_zk *ctx, void *cb_ptr, void *a_buf,
                                  size_t a_off, void *b_buf, size_t b_off,
                                  void *out_buf, size_t out_off, uint64_t n)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (n == 0ull) {
        return BM_OK;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(n, 32ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (!check_buf_range(ab, ctx->dev, a_off, (size_t)bytes, 4u) ||
        !check_buf_range(bb, ctx->dev, b_off, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, out_off, (size_t)bytes, 4u) ||
        bufs_bad_partial(ab, a_off, (size_t)bytes, ob, out_off, (size_t)bytes) ||
        bufs_bad_partial(bb, b_off, (size_t)bytes, ob, out_off, (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    return encode_fr_mul_core(ctx, cb, ab, a_off, bb, b_off, ob, out_off, n);
}

bm_status bm_gpu_zk_fr_inv_batch_encode(bm_gpu_zk *ctx, void *cb_ptr,
                                        void *in_buf, size_t in_off,
                                        void *out_buf, size_t out_off,
                                        uint64_t n)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (n == 0ull) {
        return BM_OK;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(n, 32ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (!check_buf_range(ib, ctx->dev, in_off, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, out_off, (size_t)bytes, 4u) ||
        bufs_bad_partial(ib, in_off, (size_t)bytes, ob, out_off,
                         (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    BmZkScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    bm_status st = encode_fr_inv_core(ctx, cb, sc, ib, in_off, ob, out_off, n);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_zk_fr_ntt_encode(bm_gpu_zk *ctx, void *cb_ptr, void *in_buf,
                                  size_t in_off, void *out_buf, size_t out_off,
                                  uint64_t batch, uint32_t n, bm_zk_ntt_dir dir)
{
    if (ctx == NULL || cb_ptr == NULL ||
        (dir != BM_ZK_NTT_FORWARD && dir != BM_ZK_NTT_INVERSE)) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (n == 0u || !is_pow2_u64(n) || n > BM_ZK_NTT_MAX_N) {
        return BM_ERR_RANGE;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t elems = 0ull, bytes = 0ull;
    if (mul_u64_ovf(batch, (uint64_t)n, &elems) ||
        mul_u64_ovf(elems, 32ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (!check_buf_range(ib, ctx->dev, in_off, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, out_off, (size_t)bytes, 4u) ||
        bufs_bad_partial(ib, in_off, (size_t)bytes, ob, out_off,
                         (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    if (n <= 1024u) {
        return encode_fr_ntt_core(ctx, cb, nil, ib, in_off, ob, out_off, batch,
                                  n, dir);
    }
    BmZkScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    bm_status st =
        encode_fr_ntt_core(ctx, cb, sc, ib, in_off, ob, out_off, batch, n, dir);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_zk_bn254_msm_encode(bm_gpu_zk *ctx, void *cb_ptr,
                                     void *scalars_buf, size_t scalars_off,
                                     void *points_buf, size_t points_off,
                                     uint64_t n, void *out_buf, size_t out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)scalars_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)points_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (!check_buf_range(ob, ctx->dev, out_off, 64u, 4u)) {
        return BM_ERR_ARG;
    }
    if (n > 0ull) {
        uint64_t sbytes = 0ull, pbytes = 0ull;
        if (mul_u64_ovf(n, 32ull, &sbytes) || mul_u64_ovf(n, 64ull, &pbytes)) {
            return BM_ERR_RANGE;
        }
        if (!check_buf_range(sb, ctx->dev, scalars_off, (size_t)sbytes, 4u) ||
            !check_buf_range(pb, ctx->dev, points_off, (size_t)pbytes, 4u) ||
            bufs_overlap(sb, scalars_off, (size_t)sbytes, ob, out_off, 64u) ||
            bufs_overlap(pb, points_off, (size_t)pbytes, ob, out_off, 64u)) {
            return BM_ERR_ARG;
        }
    }
    BmZkScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    bm_status st = encode_bn254_msm_core(ctx, cb, sc, sb, scalars_off, pb,
                                         points_off, n, ob, out_off, 0, NULL,
                                         NULL);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_zk_poseidon2_batch_encode(bm_gpu_zk *ctx, void *cb_ptr,
                                           void *left_buf, size_t left_off,
                                           void *right_buf, size_t right_off,
                                           void *out_buf, size_t out_off,
                                           uint64_t batch)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(batch, 32ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> lb = (__bridge id<MTLBuffer>)left_buf;
    id<MTLBuffer> rb = (__bridge id<MTLBuffer>)right_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    if (!check_buf_range(lb, ctx->dev, left_off, (size_t)bytes, 4u) ||
        !check_buf_range(rb, ctx->dev, right_off, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, out_off, (size_t)bytes, 4u) ||
        bufs_bad_partial(lb, left_off, (size_t)bytes, ob, out_off,
                         (size_t)bytes) ||
        bufs_bad_partial(rb, right_off, (size_t)bytes, ob, out_off,
                         (size_t)bytes)) {
        return BM_ERR_ARG;
    }
    return encode_p2_batch_core(ctx, cb, lb, left_off, rb, right_off, ob,
                                out_off, batch);
}

bm_status bm_gpu_zk_poseidon2_merkle_encode(bm_gpu_zk *ctx, void *cb_ptr,
                                            void *leaves_buf, size_t leaves_off,
                                            uint64_t n_leaves,
                                            void *root_out_buf,
                                            size_t root_out_off,
                                            void *nodes_out_buf,
                                            size_t nodes_out_off)
{
    if (ctx == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb.device != ctx->dev) {
        return BM_ERR_ARG;
    }
    const uint64_t n_nodes = bm_zk_merkle_node_count(n_leaves);
    if (n_nodes == 0ull) {
        return BM_ERR_RANGE;
    }
    uint64_t in_bytes = 0ull, node_bytes = 0ull;
    if (mul_u64_ovf(n_leaves, 32ull, &in_bytes) ||
        mul_u64_ovf(n_nodes, 32ull, &node_bytes)) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> lb = (__bridge id<MTLBuffer>)leaves_buf;
    id<MTLBuffer> rb = (__bridge id<MTLBuffer>)root_out_buf;
    id<MTLBuffer> nb = (__bridge id<MTLBuffer>)nodes_out_buf;
    if (!check_buf_range(lb, ctx->dev, leaves_off, (size_t)in_bytes, 4u) ||
        !check_buf_range(rb, ctx->dev, root_out_off, 32u, 4u) ||
        bufs_overlap(lb, leaves_off, (size_t)in_bytes, rb, root_out_off, 32u)) {
        return BM_ERR_ARG;
    }
    if (nb != nil) {
        if (!check_buf_range(nb, ctx->dev, nodes_out_off, (size_t)node_bytes,
                             4u) ||
            bufs_overlap(lb, leaves_off, (size_t)in_bytes, nb, nodes_out_off,
                         (size_t)node_bytes) ||
            bufs_overlap(rb, root_out_off, 32u, nb, nodes_out_off,
                         (size_t)node_bytes)) {
            return BM_ERR_ARG;
        }
    }
    if (n_leaves == 1ull) {
        return encode_p2_merkle_core(ctx, cb, nil, lb, leaves_off, 1ull, 1ull,
                                     0u, rb, root_out_off, nb, nodes_out_off);
    }
    BmZkScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) {
        return BM_ERR_MEMORY;
    }
    bm_status st =
        encode_p2_merkle_core(ctx, cb, sc, lb, leaves_off, n_leaves, n_leaves,
                              0u, rb, root_out_off, nb, nodes_out_off);
    if (st == BM_OK) {
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

// ---------------------------------------------------------------------------
// Synchronous APIs: AUTO / GPU / CPU / Whole-Machine HETERO
// ---------------------------------------------------------------------------

bm_status bm_gpu_zk_fr_mul(bm_gpu_zk *ctx, void *a_buf, void *b_buf,
                           void *out_buf, uint64_t n,
                           const bm_zk_params *params, bm_zk_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    const int any_priv =
        is_private_buf(ab) || is_private_buf(bb) || is_private_buf(ob);
    if ((ctx->mode == BM_ZK_CPU || ctx->mode == BM_ZK_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    if (n == 0ull) {
        return BM_OK;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(n, 32ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(ab, ctx->dev, 0u, (size_t)bytes, 4u) ||
        !check_buf_range(bb, ctx->dev, 0u, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, 0u, (size_t)bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = bytes * 2ull;
        info->bytes_out = bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_zk_mode eff =
        resolve_mode(ctx->mode, any_priv, n, 16384ull, 65536ull);
    const uint64_t align = cacheline_step_u64(32ull); // 4 elements = 128 B
    if (eff == BM_ZK_CPU || (eff == BM_ZK_HETERO && n < 2ull * align)) {
        return bm_cpu_zk_fr_mul((const bm_zk_fe256 *)ab.contents,
                                (const bm_zk_fe256 *)bb.contents,
                                (bm_zk_fe256 *)ob.contents, n, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_ZK_HETERO) {
        const uint64_t key_h = hash_u64(0xF12001ull, n);
        const double frac =
            hetero_choose_frac(ctx, ZK_OP_FR_MUL, key_h, (double)n, 0.70);
        const uint64_t g_n = hetero_aligned_split_u64(n, align, frac);
        if (g_n == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_zk_fr_mul((const bm_zk_fe256 *)ab.contents,
                                    (const bm_zk_fe256 *)bb.contents,
                                    (bm_zk_fe256 *)ob.contents, n, params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, ZK_OP_FR_MUL, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_fr_mul_core(ctx, cb, ab, 0u, bb, 0u, ob, 0u, g_n);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_zk_fr_mul_slice((const bm_zk_fe256 *)ab.contents,
                               (const bm_zk_fe256 *)bb.contents,
                               (bm_zk_fe256 *)ob.contents, g_n, n, threads);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, ZK_OP_FR_MUL, key_h, (double)g_n, (double)(n - g_n),
                      t_commit, cb, c_dur, g_wall, cal_w || (info != NULL),
                      gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_fr_mul_core(ctx, cb, ab, 0u, bb, 0u, ob, 0u, n);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_zk_fr_inv_batch(bm_gpu_zk *ctx, void *in_buf, void *out_buf,
                                 uint64_t n, const bm_zk_params *params,
                                 bm_zk_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    const int any_priv = is_private_buf(ib) || is_private_buf(ob);
    if ((ctx->mode == BM_ZK_CPU || ctx->mode == BM_ZK_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    if (n == 0ull) {
        return BM_OK;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(n, 32ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(ib, ctx->dev, 0u, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, 0u, (size_t)bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = bytes;
        info->bytes_out = bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_zk_mode eff =
        resolve_mode(ctx->mode, any_priv, n, 8192ull, 32768ull);
    const uint64_t align = cacheline_step_u64(32ull); // 4 elements = 128 B
    if (eff == BM_ZK_CPU || (eff == BM_ZK_HETERO && n < 2ull * align)) {
        return bm_cpu_zk_fr_inv_batch((const bm_zk_fe256 *)ib.contents,
                                      (bm_zk_fe256 *)ob.contents, n, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_ZK_HETERO) {
        const uint64_t key_h = hash_u64(0xF12002ull, n);
        const double init_f =
            (n <= 98304ull) ? 0.25 : ((n <= 393216ull) ? 0.42 : 0.72);
        const double frac =
            hetero_choose_frac(ctx, ZK_OP_FR_INV, key_h, (double)n, init_f);
        const uint64_t g_n = hetero_aligned_split_u64(n, align, frac);
        if (g_n == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_zk_fr_inv_batch((const bm_zk_fe256 *)ib.contents,
                                          (bm_zk_fe256 *)ob.contents, n, params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, ZK_OP_FR_INV, key_h);
        const uint64_t cpu_mid = g_n + ((n - g_n) >> 1);
        fr_inv_host_plan plan;
        id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
        if (cb1 == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_fr_inv_fwd_top(ctx, cb1, ctx->sync_scratch, ib, 0u, g_n,
                                   &plan);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig1 = 0ull;
        if (cal_w || info != NULL) {
            [cb1 commit];
        } else {
            sig1 = ++ctx->signal;
            [cb1 encodeSignalEvent:ctx->event value:sig1];
            [cb1 commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_zk_fr_inv_slice((const bm_zk_fe256 *)ib.contents,
                               (bm_zk_fe256 *)ob.contents, g_n, cpu_mid,
                               threads);
        const uint64_t c_dur1 = bm_cpu_now_ns() - c0;
        if (cal_w || info != NULL) {
            [cb1 waitUntilCompleted];
            if (cb1.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
        } else {
            st = wait_event_spin(ctx, sig1);
            if (st == BM_OK && cb1.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        // Invert top <= 2048 chunk products in ~10 us on ARM64!
        bm_zk_fe256 *sh =
            (bm_zk_fe256 *)ctx->sync_scratch->_sh[ZSC_SH_SMALL].contents;
        bm_cpu_zk_fr_inv_slice(sh, sh, 0ull, plan.m_top, threads);

        id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
        if (cb2 == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_fr_inv_bwd_top(ctx, cb2, ctx->sync_scratch, ib, 0u, ob, 0u,
                                   &plan);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        uint64_t sig2 = 0ull;
        if (cal_w || info != NULL) {
            [cb2 commit];
        } else {
            sig2 = ++ctx->signal;
            [cb2 encodeSignalEvent:ctx->event value:sig2];
            [cb2 commit];
        }
        const uint64_t c1 = bm_cpu_now_ns();
        bm_cpu_zk_fr_inv_slice((const bm_zk_fe256 *)ib.contents,
                               (bm_zk_fe256 *)ob.contents, cpu_mid, n, threads);
        const uint64_t c_dur = c_dur1 + (bm_cpu_now_ns() - c1);
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb2 waitUntilCompleted];
            if (cb2.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            const uint64_t g1_ns =
                (cb1.GPUEndTime > cb1.GPUStartTime && cb1.GPUStartTime > 0.0)
                    ? host_sec_ns(cb1.GPUEndTime - cb1.GPUStartTime)
                    : 0ull;
            const uint64_t g2_ns =
                (cb2.GPUEndTime > cb2.GPUStartTime && cb2.GPUStartTime > 0.0)
                    ? host_sec_ns(cb2.GPUEndTime - cb2.GPUStartTime)
                    : 0ull;
            if (info != NULL) {
                info->gpu_ns = (double)(g1_ns + g2_ns);
            }
            if (ctx->user_split_frac <= 0.0f) {
                zk_hetero_state *tr = &ctx->hetero[ZK_OP_FR_INV];
                if (tr->key == key_h) {
                    const uint32_t prev = tr->calls++;
                    if (prev > 0u) {
                        update_rate(&tr->cpu_rate, (double)(n - g_n), c_dur);
                        tr->recal = 0u;
                        tr->early_streak = 0u;
                        if (g1_ns + g2_ns > 0ull) {
                            update_rate(&tr->gpu_rate, (double)g_n,
                                        g1_ns + g2_ns);
                            const uint64_t gs1 = host_sec_ns(cb1.GPUStartTime);
                            if (gs1 > t_commit) {
                                update_latency(&tr->gpu_launch_ns,
                                               (gs1 - t_commit) * 2ull);
                            }
                            tr->analytical_pending = 1u;
                        }
                    }
                }
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig2) ? 1 : 0;
            st = wait_event_spin(ctx, sig2);
            if (st == BM_OK && cb2.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t g_wall = bm_cpu_now_ns() - t0;
            hetero_record(ctx, ZK_OP_FR_INV, key_h, (double)g_n,
                          (double)(n - g_n), t_commit, cb2, c_dur, g_wall, 0,
                          gpu_early);
        }
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    // Pure GPU path (native MTLStorageModePrivate supported via shared m_top).
    fr_inv_host_plan plan;
    id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
    if (cb1 == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_fr_inv_fwd_top(ctx, cb1, ctx->sync_scratch, ib, 0u, n, &plan);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb1, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    if (st == BM_OK) {
        bm_zk_fe256 *sh =
            (bm_zk_fe256 *)ctx->sync_scratch->_sh[ZSC_SH_SMALL].contents;
        bm_cpu_zk_fr_inv_slice(sh, sh, 0ull, plan.m_top, threads);
        id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
        if (cb2 == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_fr_inv_bwd_top(ctx, cb2, ctx->sync_scratch, ib, 0u, ob, 0u,
                                   &plan);
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb2, 0,
                                        info != NULL ? &info->gpu_ns : NULL);
        }
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_zk_fr_ntt(bm_gpu_zk *ctx, void *in_buf, void *out_buf,
                           uint64_t batch, uint32_t n, bm_zk_ntt_dir dir,
                           const bm_zk_params *params, bm_zk_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL || (dir != BM_ZK_NTT_FORWARD && dir != BM_ZK_NTT_INVERSE)) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n == 0u || !is_pow2_u64(n) || n > BM_ZK_NTT_MAX_N) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)in_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    const int any_priv = is_private_buf(ib) || is_private_buf(ob);
    if ((ctx->mode == BM_ZK_CPU || ctx->mode == BM_ZK_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t elems = 0ull, bytes = 0ull;
    if (mul_u64_ovf(batch, (uint64_t)n, &elems) ||
        mul_u64_ovf(elems, 32ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(ib, ctx->dev, 0u, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, 0u, (size_t)bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = bytes;
        info->bytes_out = bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_zk_mode eff =
        resolve_mode(ctx->mode, any_priv, elems, 4096ull, 16384ull);
    const int op_id =
        (dir == BM_ZK_NTT_INVERSE) ? ZK_OP_NTT_INV : ZK_OP_NTT_FWD;

    if (eff == BM_ZK_CPU ||
        (eff == BM_ZK_HETERO && (n == 1u || (batch == 1ull && n < 2048u)))) {
        return bm_cpu_zk_fr_ntt((const bm_zk_fe256 *)ib.contents,
                                (bm_zk_fe256 *)ob.contents, batch, n, dir,
                                params);
    }

    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_ZK_HETERO && batch > 1ull) {
        const uint64_t poly_align = cacheline_step_u64((uint64_t)n * 32ull);
        if (batch < 2ull * poly_align) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_zk_fr_ntt((const bm_zk_fe256 *)ib.contents,
                                    (bm_zk_fe256 *)ob.contents, batch, n, dir,
                                    params);
        }
        const uint64_t key_h =
            hash_u64(hash_u64(0x770001ull, batch), (uint64_t)n);
        const double frac =
            hetero_choose_frac(ctx, op_id, key_h, (double)batch, 0.72);
        const uint64_t g_b = hetero_aligned_split_u64(batch, poly_align, frac);
        if (g_b == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_zk_fr_ntt((const bm_zk_fe256 *)ib.contents,
                                    (bm_zk_fe256 *)ob.contents, batch, n, dir,
                                    params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, op_id, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_fr_ntt_core(ctx, cb, ctx->sync_scratch, ib, 0u, ob, 0u, g_b,
                                n, dir);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_zk_fr_ntt_slice((const bm_zk_fe256 *)ib.contents,
                                               (bm_zk_fe256 *)ob.contents, g_b,
                                               batch, n, dir, threads);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        if (cst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return cst;
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, op_id, key_h, (double)g_b, (double)(batch - g_b),
                      t_commit, cb, c_dur, g_wall, cal_w || (info != NULL),
                      gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }

    if (eff == BM_ZK_HETERO && batch == 1ull && n >= 2048u) {
        // Two-CB Whole-Machine Four-Step Bailey NTT (both passes 100% 128B
        // cache-line disjoint across GPU + 10 P-cores!).
        uint32_t n1 = 0u, n2 = 0u;
        ntt_fs_dims_gpu(n, &n1, &n2);
        const uint64_t col_align = cacheline_step_u64(32ull); // 4 elements = 128 B
        const uint64_t key_h = hash_u64(0x770002ull, (uint64_t)n);
        const double frac =
            hetero_choose_frac(ctx, op_id, key_h, (double)(n1 + n2), 0.72);
        const uint32_t g_j2 = (uint32_t)hetero_aligned_split_u64(
            (uint64_t)n2, col_align, frac);
        const uint32_t g_k1 = (uint32_t)hetero_aligned_split_u64(
            (uint64_t)n1, col_align, frac);
        if (g_j2 == 0u || g_k1 == 0u) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_zk_fr_ntt((const bm_zk_fe256 *)ib.contents,
                                    (bm_zk_fe256 *)ob.contents, 1ull, n, dir,
                                    params);
        }
        id<MTLBuffer> tw_n1 = nil, tw_n2 = nil, tw_fs_lo = nil, tw_fs_hi = nil;
        bm_zk_fe256 ninv;
        st = get_ntt_tw_bufs(ctx, n1, dir, &tw_n1, NULL, NULL);
        if (st == BM_OK) st = get_ntt_tw_bufs(ctx, n2, dir, &tw_n2, NULL, NULL);
        if (st == BM_OK) st = get_ntt_tw_bufs(ctx, n, dir, &tw_fs_lo, &tw_fs_hi, &ninv);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        // ZSC_SH_A holds shared intermediate tmp[n2][n1]; ZSC_PRIV_B holds GPU's [g_k1][n2].
        if (!ensure_z_sh(ctx->sync_scratch, ctx->dev, ZSC_SH_A, (size_t)bytes) ||
            !ensure_z_priv(ctx->sync_scratch, ctx->dev, ZSC_PRIV_B,
                           (size_t)((uint64_t)g_k1 * (uint64_t)n2 * 32ull))) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLBuffer> sh_a = ctx->sync_scratch->_sh[ZSC_SH_A];
        id<MTLBuffer> priv_b = ctx->sync_scratch->_priv[ZSC_PRIV_B];
        const int cal_w = want_hetero_cal_wait(ctx, op_id, key_h);

        // Pass 1 (CB 1): GPU transposes cols [0, g_j2) -> sh_a[0..g_j2) + n1-NTT + twiddle;
        //                CPU runs cols [g_j2, n2) -> sh_a[g_j2..n2) concurrently!
        id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
        if (cb1 == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_transpose_dispatch(ctx, cb1, ib, 0u, sh_a, 0u, n1, g_j2, n2,
                                       n1, 1u, n, n);
        if (st == BM_OK) {
            st = encode_ntt_small_dispatch(ctx, cb1, sh_a, 0u, sh_a, 0u, g_j2,
                                           n1, dir, 0, 1, 0u, tw_n1, tw_fs_lo,
                                           tw_fs_hi, NULL);
        }
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig1 = 0ull;
        if (cal_w || info != NULL) {
            [cb1 commit];
        } else {
            sig1 = ++ctx->signal;
            [cb1 encodeSignalEvent:ctx->event value:sig1];
            [cb1 commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_zk_fr_ntt_fourstep_pass1_slice(
            (const bm_zk_fe256 *)ib.contents, (bm_zk_fe256 *)sh_a.contents, n,
            dir, g_j2, n2, threads);
        const uint64_t c1_dur = bm_cpu_now_ns() - c0;
        int gpu_early1 = 0;
        if (cal_w || info != NULL) {
            [cb1 waitUntilCompleted];
            if (cb1.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb1.GPUStartTime, ge = cb1.GPUEndTime;
                info->gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early1 = (ctx->event.signaledValue >= sig1) ? 1 : 0;
            st = wait_event_spin(ctx, sig1);
            if (st == BM_OK && cb1.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        if (cst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return cst;
        }
        const uint64_t g1_wall = bm_cpu_now_ns() - t0;

        // Pass 2 (CB 2): GPU transposes cols [0, g_k1) of sh_a -> priv_b + n2-NTT + scale
        //                + transposes priv_b -> ob[:, 0..g_k1);
        //                CPU runs cols [g_k1, n1) of sh_a -> ob[:, g_k1..n1) concurrently!
        id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
        if (cb2 == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_transpose_dispatch(ctx, cb2, sh_a, 0u, priv_b, 0u, n2, g_k1,
                                       n1, n2, 1u, n, n);
        if (st == BM_OK) {
            st = encode_ntt_small_dispatch(
                ctx, cb2, priv_b, 0u, priv_b, 0u, g_k1, n2, dir,
                (dir == BM_ZK_NTT_INVERSE) ? 1 : 0, 0, 0u, tw_n2, nil, nil,
                &ninv);
        }
        if (st == BM_OK) {
            st = encode_transpose_dispatch(ctx, cb2, priv_b, 0u, ob, 0u, g_k1,
                                           n2, n2, n1, 1u, n, n);
        }
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t2 = bm_cpu_now_ns();
        uint64_t sig2 = 0ull;
        if (cal_w || info != NULL) {
            [cb2 commit];
        } else {
            sig2 = ++ctx->signal;
            [cb2 encodeSignalEvent:ctx->event value:sig2];
            [cb2 commit];
        }
        const uint64_t c2_0 = bm_cpu_now_ns();
        cst = bm_cpu_zk_fr_ntt_fourstep_pass2_slice(
            (const bm_zk_fe256 *)sh_a.contents, (bm_zk_fe256 *)ob.contents, n,
            dir, g_k1, n1, threads);
        const uint64_t c2_dur = bm_cpu_now_ns() - c2_0;
        int gpu_early2 = 0;
        if (cal_w || info != NULL) {
            [cb2 waitUntilCompleted];
            if (cb2.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb2.GPUStartTime, ge = cb2.GPUEndTime;
                info->gpu_ns += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early2 = (ctx->event.signaledValue >= sig2) ? 1 : 0;
            st = wait_event_spin(ctx, sig2);
            if (st == BM_OK && cb2.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        if (cst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return cst;
        }
        const uint64_t g2_wall = bm_cpu_now_ns() - t2;
        if (cal_w || info != NULL) {
            const uint64_t g1_ns =
                (cb1.GPUEndTime > cb1.GPUStartTime && cb1.GPUStartTime > 0.0)
                    ? host_sec_ns(cb1.GPUEndTime - cb1.GPUStartTime)
                    : 0ull;
            const uint64_t g2_ns =
                (cb2.GPUEndTime > cb2.GPUStartTime && cb2.GPUStartTime > 0.0)
                    ? host_sec_ns(cb2.GPUEndTime - cb2.GPUStartTime)
                    : 0ull;
            if (ctx->user_split_frac <= 0.0f) {
                zk_hetero_state *tr = &ctx->hetero[op_id];
                if (tr->key == key_h) {
                    const uint32_t prev = tr->calls++;
                    if (prev > 0u) {
                        update_rate(&tr->cpu_rate,
                                    (double)((n2 - g_j2) + (n1 - g_k1)),
                                    c1_dur + c2_dur);
                        tr->recal = 0u;
                        tr->early_streak = 0u;
                        if (g1_ns + g2_ns > 0ull) {
                            update_rate(&tr->gpu_rate,
                                        (double)(g_j2 + g_k1), g1_ns + g2_ns);
                            const uint64_t gs1 = host_sec_ns(cb1.GPUStartTime);
                            if (gs1 > t_commit) {
                                update_latency(&tr->gpu_launch_ns,
                                               (gs1 - t_commit) * 2ull);
                            }
                            tr->analytical_pending = 1u;
                        }
                    }
                }
            }
        } else {
            hetero_record(ctx, op_id, key_h, (double)(g_j2 + g_k1),
                          (double)((n2 - g_j2) + (n1 - g_k1)), t_commit, cb2,
                          c1_dur + c2_dur, g1_wall + g2_wall, 0,
                          gpu_early1 && gpu_early2);
        }
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }

    // Pure GPU path.
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_fr_ntt_core(ctx, cb, ctx->sync_scratch, ib, 0u, ob, 0u, batch,
                            n, dir);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_zk_bn254_msm(bm_gpu_zk *ctx, void *scalars_buf,
                              void *points_buf, uint64_t n,
                              bm_zk_g1_affine *out, const bm_zk_params *params,
                              bm_zk_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)scalars_buf;
    id<MTLBuffer> pb = (__bridge id<MTLBuffer>)points_buf;
    const int any_priv = is_private_buf(sb) || is_private_buf(pb);
    if ((ctx->mode == BM_ZK_CPU || ctx->mode == BM_ZK_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    if (n == 0ull) {
        memset(out, 0, sizeof *out);
        return BM_OK;
    }
    uint64_t sbytes = 0ull, pbytes = 0ull;
    if (mul_u64_ovf(n, 32ull, &sbytes) || mul_u64_ovf(n, 64ull, &pbytes)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(sb, ctx->dev, 0u, (size_t)sbytes, 4u) ||
        !check_buf_range(pb, ctx->dev, 0u, (size_t)pbytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = sbytes + pbytes;
        info->bytes_out = 64ull;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_zk_mode eff =
        resolve_mode(ctx->mode, any_priv, n, 2048ull, 4096ull);
    const uint64_t align = cacheline_step_u64(32ull); // 4 elements = 128 B
    if (eff == BM_ZK_CPU || (eff == BM_ZK_HETERO && n < 2ull * align)) {
        return bm_cpu_zk_bn254_msm((const bm_zk_fe256 *)sb.contents,
                                   (const bm_zk_g1_affine *)pb.contents, n, out,
                                   params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (!ensure_z_sh(ctx->sync_scratch, ctx->dev, ZSC_SH_SMALL, 64u * 128u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    if (eff == BM_ZK_HETERO) {
        const uint64_t key_h = hash_u64(0xB25401ull, n);
        const double init_f =
            (n <= 32768ull) ? 0.32 : ((n <= 131072ull) ? 0.50 : 0.65);
        const double frac =
            hetero_choose_frac(ctx, ZK_OP_MSM, key_h, (double)n, init_f);
        const uint64_t g_n = hetero_aligned_split_u64(n, align, frac);
        if (g_n == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_zk_bn254_msm((const bm_zk_fe256 *)sb.contents,
                                       (const bm_zk_g1_affine *)pb.contents, n,
                                       out, params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, ZK_OP_MSM, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        uint32_t g_c = 0u, g_wins = 0u;
        st = encode_bn254_msm_core(ctx, cb, ctx->sync_scratch, sb, 0u, pb, 0u,
                                   g_n, ctx->sync_scratch->_sh[ZSC_SH_SMALL],
                                   0u, 1, &g_c, &g_wins);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        bm_zk_g1_affine r_cpu;
        const uint64_t c0 = bm_cpu_now_ns();
        bm_status cst = bm_cpu_zk_bn254_msm_slice(
            (const bm_zk_fe256 *)sb.contents,
            (const bm_zk_g1_affine *)pb.contents, g_n, n, &r_cpu, threads);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        if (cst != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return cst;
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        bm_zk_g1_affine r_gpu;
        host_fold_xyzz_wins_to_affine(
            (const host_xyzz *)ctx->sync_scratch->_sh[ZSC_SH_SMALL].contents,
            g_wins, g_c, &r_gpu);
        bm_zk_g1_add(&r_gpu, &r_cpu, out);
        hetero_record(ctx, ZK_OP_MSM, key_h, (double)g_n, (double)(n - g_n),
                      t_commit, cb, c_dur, g_wall, cal_w || (info != NULL),
                      gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }

    // Pure GPU path.
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    uint32_t g_c = 0u, g_wins = 0u;
    st = encode_bn254_msm_core(ctx, cb, ctx->sync_scratch, sb, 0u, pb, 0u, n,
                               ctx->sync_scratch->_sh[ZSC_SH_SMALL], 0u, 1,
                               &g_c, &g_wins);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    if (st == BM_OK) {
        host_fold_xyzz_wins_to_affine(
            (const host_xyzz *)ctx->sync_scratch->_sh[ZSC_SH_SMALL].contents,
            g_wins, g_c, out);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_zk_poseidon2_batch(bm_gpu_zk *ctx, void *left_buf,
                                    void *right_buf, void *out_buf,
                                    uint64_t batch, const bm_zk_params *params,
                                    bm_zk_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    id<MTLBuffer> lb = (__bridge id<MTLBuffer>)left_buf;
    id<MTLBuffer> rb = (__bridge id<MTLBuffer>)right_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    const int any_priv =
        is_private_buf(lb) || is_private_buf(rb) || is_private_buf(ob);
    if ((ctx->mode == BM_ZK_CPU || ctx->mode == BM_ZK_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    if (batch == 0ull) {
        return BM_OK;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(batch, 32ull, &bytes)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(lb, ctx->dev, 0u, (size_t)bytes, 4u) ||
        !check_buf_range(rb, ctx->dev, 0u, (size_t)bytes, 4u) ||
        !check_buf_range(ob, ctx->dev, 0u, (size_t)bytes, 4u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = bytes * 2ull;
        info->bytes_out = bytes;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_zk_mode eff =
        resolve_mode(ctx->mode, any_priv, batch, 512ull, 2048ull);
    const uint64_t align = cacheline_step_u64(32ull); // 4 elements = 128 B
    if (eff == BM_ZK_CPU || (eff == BM_ZK_HETERO && batch < 2ull * align)) {
        return bm_cpu_zk_poseidon2_batch((const bm_zk_fe256 *)lb.contents,
                                         (const bm_zk_fe256 *)rb.contents,
                                         (bm_zk_fe256 *)ob.contents, batch,
                                         params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_ZK_HETERO) {
        const uint64_t key_h = hash_u64(0x905E01ull, batch);
        const double frac =
            hetero_choose_frac(ctx, ZK_OP_P2_BATCH, key_h, (double)batch, 0.72);
        const uint64_t g_b = hetero_aligned_split_u64(batch, align, frac);
        if (g_b == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_zk_poseidon2_batch((const bm_zk_fe256 *)lb.contents,
                                             (const bm_zk_fe256 *)rb.contents,
                                             (bm_zk_fe256 *)ob.contents, batch,
                                             params);
        }
        const int cal_w = want_hetero_cal_wait(ctx, ZK_OP_P2_BATCH, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_p2_batch_core(ctx, cb, lb, 0u, rb, 0u, ob, 0u, g_b);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        const uint64_t c0 = bm_cpu_now_ns();
        bm_cpu_zk_poseidon2_batch_slice((const bm_zk_fe256 *)lb.contents,
                                        (const bm_zk_fe256 *)rb.contents,
                                        (bm_zk_fe256 *)ob.contents, g_b, batch,
                                        threads);
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        hetero_record(ctx, ZK_OP_P2_BATCH, key_h, (double)g_b,
                      (double)(batch - g_b), t_commit, cb, c_dur, g_wall,
                      cal_w || (info != NULL), gpu_early);
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_p2_batch_core(ctx, cb, lb, 0u, rb, 0u, ob, 0u, batch);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}

bm_status bm_gpu_zk_poseidon2_merkle(bm_gpu_zk *ctx, void *leaves_buf,
                                     uint64_t n_leaves, bm_zk_fe256 *root_out,
                                     void *nodes_out_buf,
                                     const bm_zk_params *params,
                                     bm_zk_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    if (ctx == NULL || root_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_zk_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    const uint64_t n_nodes = bm_zk_merkle_node_count(n_leaves);
    if (n_nodes == 0ull) {
        return BM_ERR_RANGE;
    }
    id<MTLBuffer> lb = (__bridge id<MTLBuffer>)leaves_buf;
    id<MTLBuffer> nb = (__bridge id<MTLBuffer>)nodes_out_buf;
    const int any_priv = is_private_buf(lb) || is_private_buf(nb);
    if ((ctx->mode == BM_ZK_CPU || ctx->mode == BM_ZK_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    uint64_t in_bytes = 0ull, node_bytes = 0ull;
    if (mul_u64_ovf(n_leaves, 32ull, &in_bytes) ||
        mul_u64_ovf(n_nodes, 32ull, &node_bytes)) {
        return BM_ERR_RANGE;
    }
    if (!check_buf_range(lb, ctx->dev, 0u, (size_t)in_bytes, 4u) ||
        (nb != nil &&
         !check_buf_range(nb, ctx->dev, 0u, (size_t)node_bytes, 4u)) ||
        (nb != nil && lb == nb)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->bytes_in = in_bytes;
        info->bytes_out = (nb != nil) ? node_bytes : 32ull;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const bm_zk_mode eff =
        resolve_mode(ctx->mode, any_priv, n_leaves, 1024ull, 4096ull);
    // For HETERO, split into 64-leaf subtrees aligned to 4 subtrees (128 B
    // cache-line disjoint in sub_roots). When nodes_out != NULL, reserve a
    // 4-subtree guard gap (gap_end = g_sub + 4) filled after GPU join so every
    // level of the 0-based heap stays strictly 128B cache-line disjoint!
    const uint64_t sub_sz = (n_leaves >= 16384ull) ? 256ull : 64ull;
    const uint32_t sub_lvls = (n_leaves >= 16384ull) ? 8u : 6u;
    const uint64_t min_hetero_leaves = (nb != nil) ? 1024ull : 512ull;
    if (eff == BM_ZK_CPU ||
        (eff == BM_ZK_HETERO && n_leaves < min_hetero_leaves)) {
        return bm_cpu_zk_poseidon2_merkle(
            (const bm_zk_fe256 *)lb.contents, n_leaves, root_out,
            nb != nil ? (bm_zk_fe256 *)nb.contents : NULL, params);
    }
    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_ZK_HETERO) {
        const uint64_t n_sub = n_leaves / sub_sz;
        const uint64_t sub_align = cacheline_step_u64(32ull); // 4
        const uint64_t key_h =
            hash_u64(0x905E02ull, (n_leaves << 1) | (nb != nil ? 1ull : 0ull));
        const double frac =
            hetero_choose_frac(ctx, ZK_OP_P2_MERKLE, key_h, (double)n_sub, 0.78);
        const uint64_t g_sub = hetero_aligned_split_u64(n_sub, sub_align, frac);
        if (g_sub == 0ull) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_zk_poseidon2_merkle(
                (const bm_zk_fe256 *)lb.contents, n_leaves, root_out,
                nb != nil ? (bm_zk_fe256 *)nb.contents : NULL, params);
        }
        const uint64_t gap_end =
            (nb != nil) ? ((g_sub + 4ull <= n_sub) ? (g_sub + 4ull) : n_sub)
                        : g_sub;
        if (!ensure_z_sh(ctx->sync_scratch, ctx->dev, ZSC_SH_A,
                         (size_t)(n_sub * 32ull))) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        const int cal_w = want_hetero_cal_wait(ctx, ZK_OP_P2_MERKLE, key_h);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_p2_merkle_core(
            ctx, cb, ctx->sync_scratch, lb, 0u, n_leaves, g_sub * sub_sz,
            sub_lvls, ctx->sync_scratch->_sh[ZSC_SH_A], 0u, nb, 0u);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const uint64_t t_commit = host_uptime_ns();
        const uint64_t t0 = bm_cpu_now_ns();
        uint64_t sig = 0ull;
        if (cal_w || info != NULL) {
            [cb commit];
        } else {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];
        }
        bm_zk_fe256 *sub_roots =
            (bm_zk_fe256 *)ctx->sync_scratch->_sh[ZSC_SH_A].contents;
        const uint64_t c0 = bm_cpu_now_ns();
        if (gap_end < n_sub) {
            bm_cpu_zk_poseidon2_merkle_subtrees_slice(
                (const bm_zk_fe256 *)lb.contents, n_leaves, sub_sz, gap_end,
                n_sub, nb == nil ? sub_roots : NULL,
                nb != nil ? (bm_zk_fe256 *)nb.contents : NULL, threads);
        }
        const uint64_t c_dur = bm_cpu_now_ns() - c0;
        int gpu_early = 0;
        if (cal_w || info != NULL) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_GPU;
            }
            if (info != NULL) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                info->gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            }
        } else {
            gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
            st = wait_event_spin(ctx, sig);
            if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                st = BM_ERR_GPU;
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
        }
        const uint64_t g_wall = bm_cpu_now_ns() - t0;
        if (nb != nil && gap_end > g_sub) {
            bm_cpu_zk_poseidon2_merkle_subtrees_slice(
                (const bm_zk_fe256 *)lb.contents, n_leaves, sub_sz, g_sub,
                gap_end, NULL, (bm_zk_fe256 *)nb.contents, threads);
        }
        if (nb != nil) {
            bm_cpu_zk_poseidon2_merkle_reduce_top((bm_zk_fe256 *)nb.contents,
                                                  n_sub, root_out, 1, threads);
        } else {
            bm_cpu_zk_poseidon2_merkle_reduce_top(sub_roots, n_sub, root_out, 0,
                                                  threads);
        }
        if (gap_end < n_sub) {
            hetero_record(ctx, ZK_OP_P2_MERKLE, key_h, (double)g_sub,
                          (double)(n_sub - gap_end), t_commit, cb, c_dur,
                          g_wall, cal_w || (info != NULL), gpu_early);
        }
        pthread_mutex_unlock(&ctx->lock);
        return BM_OK;
    }

    // Pure GPU path.
    if (!ensure_z_sh(ctx->sync_scratch, ctx->dev, ZSC_SH_SMALL, 64u)) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_MEMORY;
    }
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&ctx->lock);
        return BM_ERR_METAL;
    }
    st = encode_p2_merkle_core(ctx, cb, ctx->sync_scratch, lb, 0u, n_leaves,
                               n_leaves, 0u,
                               ctx->sync_scratch->_sh[ZSC_SH_SMALL], 0u, nb,
                               0u);
    if (st == BM_OK) {
        st = commit_and_wait_locked(ctx, cb, 0,
                                    info != NULL ? &info->gpu_ns : NULL);
    }
    if (st == BM_OK) {
        memcpy(root_out, ctx->sync_scratch->_sh[ZSC_SH_SMALL].contents, 32u);
    }
    pthread_mutex_unlock(&ctx->lock);
    return st;
}
