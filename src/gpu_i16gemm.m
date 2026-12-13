// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/i16gemm.h>

#define I16_META_SLOTS 64u
#define I16_META_STRIDE 256u
#define I16_SCAN_SINGLE_MAX 65536ull
#define I16_SCAN_MAX_TGS 160u

typedef struct i16_gpu_params {
    uint64_t count_a;
    uint64_t count_b;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t tiles_m;
    uint32_t tiles_n;
    uint32_t tg_a;
    uint32_t a_off_align16;
    uint32_t b_off_align16;
    uint32_t a_align16;
    uint32_t b_align16;
    uint32_t c_align16;
    uint32_t _pad;
} i16_gpu_params;

typedef struct i16_mode_pipelines {
    int built;
    id<MTLComputePipelineState> gemv_m1;
    id<MTLComputePipelineState> gemv_n1;
    id<MTLComputePipelineState> outer_k1;
    id<MTLComputePipelineState> fast_nc_16x32;
    id<MTLComputePipelineState> fast_ck_16x32;
    id<MTLComputePipelineState> kara_16x32;
    id<MTLComputePipelineState> fast_nc_32x32;
    id<MTLComputePipelineState> fast_ck_32x32;
    id<MTLComputePipelineState> kara_32x32;
    id<MTLComputePipelineState> fast_nc_64x64;
    id<MTLComputePipelineState> fast_ck_64x64;
    id<MTLComputePipelineState> kara_64x64;
} i16_mode_pipelines;

struct bm_gpu_i16gemm {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> meta_buf;
    _Atomic uint32_t meta_slot;
    pthread_mutex_t lock;
    int scan_built;
    id<MTLComputePipelineState> meta_init;
    id<MTLComputePipelineState> scan_single;
    id<MTLComputePipelineState> scan_multi;
    i16_mode_pipelines modes[2];
};

static const char i16_scan_metal_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct i16_params {\n"
    "    ulong count_a;\n"
    "    ulong count_b;\n"
    "    uint m;\n"
    "    uint n;\n"
    "    uint k;\n"
    "    uint tiles_m;\n"
    "    uint tiles_n;\n"
    "    uint tg_a;\n"
    "    uint a_off_align16;\n"
    "    uint b_off_align16;\n"
    "    uint a_align16;\n"
    "    uint b_align16;\n"
    "    uint c_align16;\n"
    "    uint _pad;\n"
    "};\n"
    "\n"
    "struct i16_meta {\n"
    "    atomic_uint max_a;\n"
    "    atomic_uint max_b;\n"
    "};\n"
    "\n"
    "static inline uint abs_s16(short v)\n"
    "{\n"
    "    int iv = int(v);\n"
    "    return uint(iv < 0 ? -iv : iv);\n"
    "}\n"
    "\n"
    "static inline uint max_abs_s4(short4 s0, short4 s1)\n"
    "{\n"
    "    int4 m = max(abs(int4(s0)), abs(int4(s1)));\n"
    "    int2 m2 = max(m.xy, m.zw);\n"
    "    return uint(max(m2.x, m2.y));\n"
    "}\n"
    "\n"
    "static inline uint scan_range(device const short *src, ulong cnt,\n"
    "                              bool align16, ulong gid, ulong gstride,\n"
    "                              bool do_tail, ushort tid)\n"
    "{\n"
    "    ulong vecs = cnt >> 3;\n"
    "    uint mx = 0u;\n"
    "    if (align16) {\n"
    "        device const uint4 *s4 = (device const uint4 *)src;\n"
    "        for (ulong i = gid; i < vecs; i += gstride) {\n"
    "            uint4 u = s4[i];\n"
    "            mx = max(mx, max_abs_s4(as_type<short4>(u.xy),\n"
    "                                    as_type<short4>(u.zw)));\n"
    "        }\n"
    "    } else {\n"
    "        for (ulong i = gid; i < vecs; i += gstride) {\n"
    "            device const short *q = src + (i << 3);\n"
    "            packed_short4 p0 = *(device const packed_short4 *)q;\n"
    "            packed_short4 p1 = *(device const packed_short4 *)(q + 4u);\n"
    "            mx = max(mx, max_abs_s4(short4(p0), short4(p1)));\n"
    "        }\n"
    "    }\n"
    "    if (do_tail) {\n"
    "        uint rem = uint(cnt & 7ull);\n"
    "        if (tid < rem) {\n"
    "            mx = max(mx, abs_s16(src[(vecs << 3) + tid]));\n"
    "        }\n"
    "    }\n"
    "    return mx;\n"
    "}\n"
    "\n"
    "kernel void i16_meta_init(device i16_meta *meta [[buffer(0)]])\n"
    "{\n"
    "    atomic_store_explicit(&meta->max_a, 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&meta->max_b, 0u, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void i16_scan_single(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device i16_meta *meta [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    threadgroup uint sa[8], sb[8];\n"
    "    uint ma = scan_range(a, p.count_a, p.a_off_align16 != 0u, ulong(tid),\n"
    "                         256ull, true, tid);\n"
    "    uint mb = scan_range(b, p.count_b, p.b_off_align16 != 0u, ulong(tid),\n"
    "                         256ull, true, tid);\n"
    "    ma = simd_max(ma);\n"
    "    mb = simd_max(mb);\n"
    "    if (ti == 0u) {\n"
    "        sa[sg] = ma;\n"
    "        sb[sg] = mb;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint ta = 0u, tb = 0u;\n"
    "        for (uint i = 0u; i < 8u; i++) {\n"
    "            ta = max(ta, sa[i]);\n"
    "            tb = max(tb, sb[i]);\n"
    "        }\n"
    "        atomic_store_explicit(&meta->max_a, ta, memory_order_relaxed);\n"
    "        atomic_store_explicit(&meta->max_b, tb, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void i16_scan_multi(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device i16_meta *meta [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint ntg [[threadgroups_per_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    threadgroup uint sbuf[8];\n"
    "    bool do_a = (tgid < p.tg_a);\n"
    "    device const short *src = do_a ? a : b;\n"
    "    ulong cnt = do_a ? p.count_a : p.count_b;\n"
    "    bool align16 = do_a ? (p.a_off_align16 != 0u) : (p.b_off_align16 != 0u);\n"
    "    uint local_tg = do_a ? tgid : (tgid - p.tg_a);\n"
    "    uint stride_tg = do_a ? p.tg_a : (ntg - p.tg_a);\n"
    "    uint mx = scan_range(src, cnt, align16, ulong(local_tg) * 256ull + tid,\n"
    "                         ulong(stride_tg) * 256ull, local_tg == 0u, tid);\n"
    "    mx = simd_max(mx);\n"
    "    if (ti == 0u) {\n"
    "        sbuf[sg] = mx;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint tot = 0u;\n"
    "        for (uint i = 0u; i < 8u; i++) {\n"
    "            tot = max(tot, sbuf[i]);\n"
    "        }\n"
    "        if (do_a) {\n"
    "            atomic_fetch_max_explicit(&meta->max_a, tot,\n"
    "                                      memory_order_relaxed);\n"
    "        } else {\n"
    "            atomic_fetch_max_explicit(&meta->max_b, tot,\n"
    "                                      memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char i16_gemm_metal_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct i16_params {\n"
    "    ulong count_a;\n"
    "    ulong count_b;\n"
    "    uint m;\n"
    "    uint n;\n"
    "    uint k;\n"
    "    uint tiles_m;\n"
    "    uint tiles_n;\n"
    "    uint tg_a;\n"
    "    uint a_off_align16;\n"
    "    uint b_off_align16;\n"
    "    uint a_align16;\n"
    "    uint b_align16;\n"
    "    uint c_align16;\n"
    "    uint _pad;\n"
    "};\n"
    "\n"
    "struct i16_meta_ro {\n"
    "    uint max_a;\n"
    "    uint max_b;\n"
    "};\n"
    "\n"
    "#if I16_OUT_I64\n"
    "typedef long out_t;\n"
    "typedef ulong acc_t;\n"
    "typedef ulong4 acc4_t;\n"
    "static inline ulong mul_exact(short a, short b) { return ulong(long(a) * long(b)); }\n"
    "#else\n"
    "typedef int out_t;\n"
    "typedef uint acc_t;\n"
    "typedef uint4 acc4_t;\n"
    "static inline uint mul_exact(short a, short b) { return uint(int(a) * int(b)); }\n"
    "#endif\n"
    "\n"
    "// Exact Strategy S mode selector:\n"
    "//   mode 0 = fast_nochunk (|A|,|B| <= 2048 and k * max_a * max_b <= 2^24)\n"
    "//   mode 1 = fast_chunk   (|A|,|B| <= 2048 and 16 * max_a * max_b <= 2^24)\n"
    "//   mode 2 = kara_full    (full [-32768, 32767] Karatsuba exact)\n"
    "static inline void select_mode(uint max_a, uint max_b, uint k,\n"
    "                               thread uint &mode_out, thread uint &ck_out)\n"
    "{\n"
    "    if (max_a == 0u || max_b == 0u) {\n"
    "        mode_out = 0u;\n"
    "        ck_out = k;\n"
    "        return;\n"
    "    }\n"
    "    ulong prod = ulong(max_a) * ulong(max_b);\n"
    "    if (max_a > 2048u || max_b > 2048u || prod * 16ull > 16777216ull) {\n"
    "        mode_out = 2u;\n"
    "        ck_out = 256u;\n"
    "        return;\n"
    "    }\n"
    "    uint ck = uint(16777216ull / (prod * 16ull)) * 16u;\n"
    "    if (k <= ck) {\n"
    "        mode_out = 0u;\n"
    "        ck_out = ck;\n"
    "        return;\n"
    "    }\n"
    "    mode_out = 1u;\n"
    "    ck_out = ck;\n"
    "}\n"
    "\n"
    "static inline uint4 load_u4_ptr(device const short *ptr, bool align16)\n"
    "{\n"
    "    if (align16) {\n"
    "        return *(device const uint4 *)ptr;\n"
    "    }\n"
    "    packed_short4 p0 = *(device const packed_short4 *)ptr;\n"
    "    packed_short4 p1 = *(device const packed_short4 *)(ptr + 4u);\n"
    "    return uint4(as_type<uint2>(short4(p0)), as_type<uint2>(short4(p1)));\n"
    "}\n"
    "\n"
    "static inline uint4 load_u4_safe(device const short *base, uint row,\n"
    "                                 uint rows, uint col, uint cols, uint ld)\n"
    "{\n"
    "    if (row >= rows || col >= cols) {\n"
    "        return uint4(0u);\n"
    "    }\n"
    "    device const short *ptr = base + ulong(row) * ulong(ld) + ulong(col);\n"
    "    if (col + 8u <= cols) {\n"
    "        packed_short4 p0 = *(device const packed_short4 *)ptr;\n"
    "        packed_short4 p1 = *(device const packed_short4 *)(ptr + 4u);\n"
    "        return uint4(as_type<uint2>(short4(p0)), as_type<uint2>(short4(p1)));\n"
    "    }\n"
    "    short4 s0 = short4(0), s1 = short4(0);\n"
    "    uint rem = cols - col;\n"
    "    if (rem > 0u) s0[0] = ptr[0];\n"
    "    if (rem > 1u) s0[1] = ptr[1];\n"
    "    if (rem > 2u) s0[2] = ptr[2];\n"
    "    if (rem > 3u) s0[3] = ptr[3];\n"
    "    if (rem > 4u) s1[0] = ptr[4];\n"
    "    if (rem > 5u) s1[1] = ptr[5];\n"
    "    if (rem > 6u) s1[2] = ptr[6];\n"
    "    return uint4(as_type<uint2>(s0), as_type<uint2>(s1));\n"
    "}\n"
    "\n"
    "static inline vec<half, 8> u4_to_half8(uint4 u)\n"
    "{\n"
    "    return vec<half, 8>(half4(as_type<short4>(u.xy)),\n"
    "                        half4(as_type<short4>(u.zw)));\n"
    "}\n"
    "\n"
    "// Exact signed base-256 split for all int16_t x in [-32768, 32767]:\n"
    "//   xl = char(x) in [-128, 127]\n"
    "//   xh = (int(x) + 128) >> 8 in [-128, 128]   (x == 256*xh + xl)\n"
    "//   xs = xh + xl in [-255, 254]\n"
    "static inline vec<half, 8> split_u4(uint4 u, uint ph)\n"
    "{\n"
    "    short4 s0 = as_type<short4>(u.xy);\n"
    "    short4 s1 = as_type<short4>(u.zw);\n"
    "    if (ph == 0u) {\n"
    "        return vec<half, 8>(half4((int4(s0) + 128) >> 8),\n"
    "                            half4((int4(s1) + 128) >> 8));\n"
    "    }\n"
    "    half4 l0 = half4(as_type<char4>(uchar4(as_type<ushort4>(s0))));\n"
    "    half4 l1 = half4(as_type<char4>(uchar4(as_type<ushort4>(s1))));\n"
    "    if (ph == 1u) {\n"
    "        return vec<half, 8>(l0, l1);\n"
    "    }\n"
    "    return vec<half, 8>(half4((int4(s0) + 128) >> 8) + l0,\n"
    "                        half4((int4(s1) + 128) >> 8) + l1);\n"
    "}\n"
    "\n"
    "static inline acc4_t f4_to_acc4(float4 fv)\n"
    "{\n"
    "    int4 iv = int4(fv);\n"
    "#if I16_OUT_I64\n"
    "    return ulong4(long4(iv));\n"
    "#else\n"
    "    return uint4(iv);\n"
    "#endif\n"
    "}\n"
    "\n"
    "static inline void store_out4_interior(device out_t *c, uint row, uint col,\n"
    "                                       uint n, bool c_align16, acc4_t val)\n"
    "{\n"
    "    device out_t *dst = c + ulong(row) * ulong(n) + ulong(col);\n"
    "#if I16_OUT_I64\n"
    "    long4 lv = long4(val);\n"
    "    if (c_align16) {\n"
    "        device long2 *d2 = (device long2 *)dst;\n"
    "        d2[0] = long2(lv.x, lv.y);\n"
    "        d2[1] = long2(lv.z, lv.w);\n"
    "    } else {\n"
    "        dst[0] = lv.x;\n"
    "        dst[1] = lv.y;\n"
    "        dst[2] = lv.z;\n"
    "        dst[3] = lv.w;\n"
    "    }\n"
    "#else\n"
    "    int4 iv = int4(val);\n"
    "    if (c_align16) {\n"
    "        *(device int4 *)dst = iv;\n"
    "    } else {\n"
    "        *(device packed_int4 *)dst = packed_int4(iv.x, iv.y, iv.z, iv.w);\n"
    "    }\n"
    "#endif\n"
    "}\n"
    "\n"
    "static inline void store_out4_safe(device out_t *c, uint row, uint m,\n"
    "                                   uint col, uint n, bool c_align16,\n"
    "                                   acc4_t val)\n"
    "{\n"
    "    if (row >= m || col >= n) {\n"
    "        return;\n"
    "    }\n"
    "    if (col + 4u <= n) {\n"
    "        store_out4_interior(c, row, col, n, c_align16, val);\n"
    "        return;\n"
    "    }\n"
    "    device out_t *dst = c + ulong(row) * ulong(n) + ulong(col);\n"
    "    uint rem = n - col;\n"
    "#if I16_OUT_I64\n"
    "    long4 lv = long4(val);\n"
    "    if (rem > 0u) dst[0] = lv.x;\n"
    "    if (rem > 1u) dst[1] = lv.y;\n"
    "    if (rem > 2u) dst[2] = lv.z;\n"
    "#else\n"
    "    int4 iv = int4(val);\n"
    "    if (rem > 0u) dst[0] = iv.x;\n"
    "    if (rem > 1u) dst[1] = iv.y;\n"
    "    if (rem > 2u) dst[2] = iv.z;\n"
    "#endif\n"
    "}\n"
    "\n"
    "static inline uint2 swizzle_tile(uint group, uint tiles_m, uint tiles_n,\n"
    "                                 uint bm, uint bn)\n"
    "{\n"
    "    uint span = 4u * tiles_n;\n"
    "    uint band = group / span;\n"
    "    uint first = band * 4u;\n"
    "    uint rows = min(4u, tiles_m - first);\n"
    "    uint within = group - band * span;\n"
    "    return uint2((first + within % rows) * bm, (within / rows) * bn);\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// 1-wide exact integer kernels (zero scan dispatch, full-range exact)\n"
    "// ----------------------------------------------------------------------\n"
    "kernel void i16_outer_k1(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    uint2 gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid.y < p.m && gid.x < p.n) {\n"
    "        c[ulong(gid.y) * ulong(p.n) + ulong(gid.x)] =\n"
    "            out_t(mul_exact(a[gid.y], b[gid.x]));\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void i16_gemv_n1(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
    "    ushort ti [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    threadgroup acc_t sbuf[4][32];\n"
    "    uint row = tgid * 4u + sg;\n"
    "    acc_t sum = 0;\n"
    "    if (row < p.m) {\n"
    "        device const short *ar = a + ulong(row) * ulong(p.k);\n"
    "        uint k128 = p.k & ~127u;\n"
    "        for (uint p0 = uint(ti) * 4u; p0 < k128; p0 += 128u) {\n"
    "            packed_short4 av = *(device const packed_short4 *)(ar + p0);\n"
    "            packed_short4 bv = *(device const packed_short4 *)(b + p0);\n"
    "            sum += mul_exact(av[0], bv[0]) + mul_exact(av[1], bv[1]) +\n"
    "                   mul_exact(av[2], bv[2]) + mul_exact(av[3], bv[3]);\n"
    "        }\n"
    "        for (uint t = k128 + ti; t < p.k; t += 32u) {\n"
    "            sum += mul_exact(ar[t], b[t]);\n"
    "        }\n"
    "    }\n"
    "    sbuf[sg][ti] = sum;\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (ti < 16u) sbuf[sg][ti] += sbuf[sg][ti + 16u];\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (ti < 8u)  sbuf[sg][ti] += sbuf[sg][ti + 8u];\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (ti < 4u)  sbuf[sg][ti] += sbuf[sg][ti + 4u];\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (ti < 2u)  sbuf[sg][ti] += sbuf[sg][ti + 2u];\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (ti == 0u && row < p.m) {\n"
    "        c[row] = out_t(sbuf[sg][0] + sbuf[sg][1]);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void i16_gemv_m1(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    threadgroup acc_t sbuf[8][32];\n"
    "    uint kw = tid >> 5;\n"
    "    uint ti = tid & 31u;\n"
    "    uint col = tgid * 32u + ti;\n"
    "    acc_t sum = 0;\n"
    "    if (col < p.n) {\n"
    "        uint k32 = p.k & ~31u;\n"
    "        ulong n64 = ulong(p.n);\n"
    "        for (uint p0 = kw * 4u; p0 < k32; p0 += 32u) {\n"
    "            short a0 = a[p0 + 0u], a1 = a[p0 + 1u];\n"
    "            short a2 = a[p0 + 2u], a3 = a[p0 + 3u];\n"
    "            device const short *bp = b + ulong(p0) * n64 + ulong(col);\n"
    "            sum += mul_exact(a0, bp[0]) +\n"
    "                   mul_exact(a1, bp[n64]) +\n"
    "                   mul_exact(a2, bp[2ull * n64]) +\n"
    "                   mul_exact(a3, bp[3ull * n64]);\n"
    "        }\n"
    "        for (uint t = k32 + kw; t < p.k; t += 8u) {\n"
    "            sum += mul_exact(a[t], b[ulong(t) * n64 + ulong(col)]);\n"
    "        }\n"
    "    }\n"
    "    sbuf[kw][ti] = sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (kw == 0u && col < p.n) {\n"
    "        acc_t tot = sbuf[0][ti] + sbuf[1][ti] + sbuf[2][ti] +\n"
    "                    sbuf[3][ti] + sbuf[4][ti] + sbuf[5][ti] +\n"
    "                    sbuf[6][ti] + sbuf[7][ti];\n"
    "        c[col] = out_t(tot);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// MMA macros\n"
    "// ----------------------------------------------------------------------\n"
    "#define MUL_2x2_BK16(acc, as, bs, LDA, LDB) { \\\n"
    "    simdgroup_matrix<half, 8, 8> a0, a1, b0, b1; \\\n"
    "    simdgroup_load(a0, (as) + 0u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(a1, (as) + 8u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(b0, (bs) + 0u, (LDB)); \\\n"
    "    simdgroup_load(b1, (bs) + 8u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]); simdgroup_load(a0, (as) + 0u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]); simdgroup_load(a1, (as) + 8u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_load(b0, (bs) + 8u * (LDB) + 0u, (LDB)); \\\n"
    "    simdgroup_load(b1, (bs) + 8u * (LDB) + 8u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]); }\n"
    "\n"
    "#define MUL_4x4_BK16(acc, as, bs, LDA, LDB) { \\\n"
    "    simdgroup_matrix<half, 8, 8> a0, a1, a2, a3, b0, b1; \\\n"
    "    simdgroup_load(a0, (as) + 0u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(a1, (as) + 8u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(a2, (as) + 16u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(a3, (as) + 24u * (LDA), (LDA)); \\\n"
    "    simdgroup_load(b0, (bs) + 0u, (LDB)); \\\n"
    "    simdgroup_load(b1, (bs) + 8u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]); \\\n"
    "    simdgroup_load(b0, (bs) + 16u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]); \\\n"
    "    simdgroup_load(b1, (bs) + 24u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][2], a0, b0, acc[0][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][2], a1, b0, acc[1][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][2], a2, b0, acc[2][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][2], a3, b0, acc[3][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][3], a0, b1, acc[0][3]); simdgroup_load(a0, (as) + 0u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][3], a1, b1, acc[1][3]); simdgroup_load(a1, (as) + 8u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][3], a2, b1, acc[2][3]); simdgroup_load(a2, (as) + 16u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][3], a3, b1, acc[3][3]); simdgroup_load(a3, (as) + 24u * (LDA) + 8u, (LDA)); \\\n"
    "    simdgroup_load(b0, (bs) + 8u * (LDB) + 0u, (LDB)); \\\n"
    "    simdgroup_load(b1, (bs) + 8u * (LDB) + 8u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]); \\\n"
    "    simdgroup_load(b0, (bs) + 8u * (LDB) + 16u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]); \\\n"
    "    simdgroup_load(b1, (bs) + 8u * (LDB) + 24u, (LDB)); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][2], a0, b0, acc[0][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][2], a1, b0, acc[1][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][2], a2, b0, acc[2][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][2], a3, b0, acc[3][2]); \\\n"
    "    simdgroup_multiply_accumulate(acc[0][3], a0, b1, acc[0][3]); \\\n"
    "    simdgroup_multiply_accumulate(acc[1][3], a1, b1, acc[1][3]); \\\n"
    "    simdgroup_multiply_accumulate(acc[2][3], a2, b1, acc[2][3]); \\\n"
    "    simdgroup_multiply_accumulate(acc[3][3], a3, b1, acc[3][3]); }\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// Tile Family A: 16x32x16 (64 threads, 1x2 sg, 2x2 tiles/sg)\n"
    "// ----------------------------------------------------------------------\n"
    "#define RUN_16x32_CHUNK(CVT_FN, CK, CK_END) { \\\n"
    "    uint cur = 0u; \\\n"
    "    if (inside_m && inside_n && ((CK_END) - (CK)) >= BK) { \\\n"
    "        uint full_steps = ((CK_END) - (CK)) / BK; \\\n"
    "        uint k_rem = (CK) + full_steps * BK; \\\n"
    "        vec<half, 8> ra = is_a ? CVT_FN(load_u4_ptr(ap + (CK), a_al16)) : vec<half, 8>(0.0h); \\\n"
    "        vec<half, 8> rb = CVT_FN(load_u4_ptr(bp + ulong(CK) * n64, b_al16)); \\\n"
    "        if (is_a) *(threadgroup vec<half, 8> *)(stage0 + r_a * LDA + c_a) = ra; \\\n"
    "        *(threadgroup vec<half, 8> *)(stage0 + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        for (uint step = 0u; step + 1u < full_steps; step++) { \\\n"
    "            uint kn = (CK) + (step + 1u) * BK; \\\n"
    "            if (is_a) ra = CVT_FN(load_u4_ptr(ap + kn, a_al16)); \\\n"
    "            rb = CVT_FN(load_u4_ptr(bp + ulong(kn) * n64, b_al16)); \\\n"
    "            threadgroup half *st = cur == 0u ? stage0 : stage1; \\\n"
    "            MUL_2x2_BK16(acc, st, st + BM * LDA + sg * 16u, LDA, LDB) \\\n"
    "            cur ^= 1u; \\\n"
    "            threadgroup half *ns = cur == 0u ? stage0 : stage1; \\\n"
    "            if (is_a) *(threadgroup vec<half, 8> *)(ns + r_a * LDA + c_a) = ra; \\\n"
    "            *(threadgroup vec<half, 8> *)(ns + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        } \\\n"
    "        if (k_rem < (CK_END)) { \\\n"
    "            if (is_a) ra = CVT_FN(load_u4_safe(a, row0 + r_a, p.m, k_rem + c_a, (CK_END), p.k)); \\\n"
    "            rb = CVT_FN(load_u4_safe(b, k_rem + r_b, (CK_END), col0 + c_b, p.n, p.n)); \\\n"
    "        } \\\n"
    "        threadgroup half *st = cur == 0u ? stage0 : stage1; \\\n"
    "        MUL_2x2_BK16(acc, st, st + BM * LDA + sg * 16u, LDA, LDB) \\\n"
    "        if (k_rem < (CK_END)) { \\\n"
    "            cur ^= 1u; \\\n"
    "            threadgroup half *ns = cur == 0u ? stage0 : stage1; \\\n"
    "            if (is_a) *(threadgroup vec<half, 8> *)(ns + r_a * LDA + c_a) = ra; \\\n"
    "            *(threadgroup vec<half, 8> *)(ns + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "            MUL_2x2_BK16(acc, ns, ns + BM * LDA + sg * 16u, LDA, LDB) \\\n"
    "        } \\\n"
    "    } else { \\\n"
    "        vec<half, 8> ra = is_a ? CVT_FN(load_u4_safe(a, row0 + r_a, p.m, (CK) + c_a, (CK_END), p.k)) : vec<half, 8>(0.0h); \\\n"
    "        vec<half, 8> rb = CVT_FN(load_u4_safe(b, (CK) + r_b, (CK_END), col0 + c_b, p.n, p.n)); \\\n"
    "        if (is_a) *(threadgroup vec<half, 8> *)(stage0 + r_a * LDA + c_a) = ra; \\\n"
    "        *(threadgroup vec<half, 8> *)(stage0 + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        for (uint k0 = (CK); k0 < (CK_END); k0 += BK) { \\\n"
    "            uint kn = k0 + BK; \\\n"
    "            if (kn < (CK_END)) { \\\n"
    "                if (is_a) ra = CVT_FN(load_u4_safe(a, row0 + r_a, p.m, kn + c_a, (CK_END), p.k)); \\\n"
    "                rb = CVT_FN(load_u4_safe(b, kn + r_b, (CK_END), col0 + c_b, p.n, p.n)); \\\n"
    "            } \\\n"
    "            threadgroup half *st = cur == 0u ? stage0 : stage1; \\\n"
    "            MUL_2x2_BK16(acc, st, st + BM * LDA + sg * 16u, LDA, LDB) \\\n"
    "            if (kn < (CK_END)) { \\\n"
    "                cur ^= 1u; \\\n"
    "                threadgroup half *ns = cur == 0u ? stage0 : stage1; \\\n"
    "                if (is_a) *(threadgroup vec<half, 8> *)(ns + r_a * LDA + c_a) = ra; \\\n"
    "                *(threadgroup vec<half, 8> *)(ns + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "            } \\\n"
    "        } \\\n"
    "    } \\\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
    "\n"
    "#define CVT_FAST(u) u4_to_half8(u)\n"
    "#define CVT_KARA(u) split_u4((u), ph)\n"
    "\n"
    "kernel void i16_fast_nochunk_16x32(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    device const i16_meta_ro *meta [[buffer(4)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint mode, ck_lim;\n"
    "    select_mode(meta->max_a, meta->max_b, p.k, mode, ck_lim);\n"
    "    if (mode != 0u) return;\n"
    "    constexpr uint BM = 16u, BN = 32u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage0 = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *stage1 = stage0 + STAGE;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    uint2 rc0 = swizzle_tile(group, p.tiles_m, p.tiles_n, BM, BN);\n"
    "    uint row0 = rc0.x, col0 = rc0.y;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    bool a_al16 = p.a_align16 != 0u, b_al16 = p.b_align16 != 0u, c_al16 = p.c_align16 != 0u;\n"
    "    bool is_a = tid < 32u;\n"
    "    uint r_a = tid >> 1, c_a = (tid & 1u) * 8u;\n"
    "    uint r_b = tid >> 2, c_b = (tid & 3u) * 8u;\n"
    "    ulong n64 = ulong(p.n);\n"
    "    device const short *ap = a + ulong(row0 + r_a) * ulong(p.k) + ulong(c_a);\n"
    "    device const short *bp = b + ulong(r_b) * n64 + ulong(col0 + c_b);\n"
    "    simdgroup_matrix<float, 8, 8> acc[2][2];\n"
    "    for (uint i = 0u; i < 2u; i++)\n"
    "        for (uint j = 0u; j < 2u; j++)\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    RUN_16x32_CHUNK(CVT_FAST, 0u, p.k)\n"
    "    for (uint i = 0u; i < 2u; i++)\n"
    "        for (uint j = 0u; j < 2u; j++)\n"
    "            simdgroup_store(acc[i][j], cblk + i * 8u * CS + sg * 16u + j * 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint v = 0u; v < 2u; v++) {\n"
    "        uint idx = tid + v * 64u;\n"
    "        uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "        acc4_t val = f4_to_acc4(*(threadgroup const float4 *)(cblk + lr * CS + lc));\n"
    "        store_out4_safe(c, row0 + lr, p.m, col0 + lc, p.n, c_al16, val);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void i16_fast_chunk_16x32(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    device const i16_meta_ro *meta [[buffer(4)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint mode, ck_lim;\n"
    "    select_mode(meta->max_a, meta->max_b, p.k, mode, ck_lim);\n"
    "    if (mode != 1u) return;\n"
    "    constexpr uint BM = 16u, BN = 32u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage0 = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *stage1 = stage0 + STAGE;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    uint2 rc0 = swizzle_tile(group, p.tiles_m, p.tiles_n, BM, BN);\n"
    "    uint row0 = rc0.x, col0 = rc0.y;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    bool a_al16 = p.a_align16 != 0u, b_al16 = p.b_align16 != 0u, c_al16 = p.c_align16 != 0u;\n"
    "    bool is_a = tid < 32u;\n"
    "    uint r_a = tid >> 1, c_a = (tid & 1u) * 8u;\n"
    "    uint r_b = tid >> 2, c_b = (tid & 3u) * 8u;\n"
    "    ulong n64 = ulong(p.n);\n"
    "    device const short *ap = a + ulong(row0 + r_a) * ulong(p.k) + ulong(c_a);\n"
    "    device const short *bp = b + ulong(r_b) * n64 + ulong(col0 + c_b);\n"
    "    acc4_t acc_u[2] = {acc4_t(0), acc4_t(0)};\n"
    "    for (uint ck = 0u; ck < p.k; ck += ck_lim) {\n"
    "        uint ck_end = min(ck + ck_lim, p.k);\n"
    "        simdgroup_matrix<float, 8, 8> acc[2][2];\n"
    "        for (uint i = 0u; i < 2u; i++)\n"
    "            for (uint j = 0u; j < 2u; j++)\n"
    "                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        RUN_16x32_CHUNK(CVT_FAST, ck, ck_end)\n"
    "        for (uint i = 0u; i < 2u; i++)\n"
    "            for (uint j = 0u; j < 2u; j++)\n"
    "                simdgroup_store(acc[i][j], cblk + i * 8u * CS + sg * 16u + j * 8u, CS);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint v = 0u; v < 2u; v++) {\n"
    "            uint idx = tid + v * 64u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            acc_u[v] += f4_to_acc4(*(threadgroup const float4 *)(cblk + lr * CS + lc));\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint v = 0u; v < 2u; v++) {\n"
    "        uint idx = tid + v * 64u;\n"
    "        uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "        store_out4_safe(c, row0 + lr, p.m, col0 + lc, p.n, c_al16, acc_u[v]);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void i16_kara_full_16x32(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    device const i16_meta_ro *meta [[buffer(4)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint mode, ck_lim;\n"
    "    select_mode(meta->max_a, meta->max_b, p.k, mode, ck_lim);\n"
    "    if (mode != 2u) return;\n"
    "    constexpr uint BM = 16u, BN = 32u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage0 = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *stage1 = stage0 + STAGE;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    uint2 rc0 = swizzle_tile(group, p.tiles_m, p.tiles_n, BM, BN);\n"
    "    uint row0 = rc0.x, col0 = rc0.y;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    bool a_al16 = p.a_align16 != 0u, b_al16 = p.b_align16 != 0u, c_al16 = p.c_align16 != 0u;\n"
    "    bool is_a = tid < 32u;\n"
    "    uint r_a = tid >> 1, c_a = (tid & 1u) * 8u;\n"
    "    uint r_b = tid >> 2, c_b = (tid & 3u) * 8u;\n"
    "    ulong n64 = ulong(p.n);\n"
    "    device const short *ap = a + ulong(row0 + r_a) * ulong(p.k) + ulong(c_a);\n"
    "    device const short *bp = b + ulong(r_b) * n64 + ulong(col0 + c_b);\n"
    "    acc4_t acc_u[2] = {acc4_t(0), acc4_t(0)};\n"
    "    for (uint ph = 0u; ph < 3u; ph++) {\n"
    "        uint ck_step = (ph < 2u) ? 1024u : 256u;\n"
    "        for (uint ck = 0u; ck < p.k; ck += ck_step) {\n"
    "            uint ck_end = min(ck + ck_step, p.k);\n"
    "            simdgroup_matrix<float, 8, 8> acc[2][2];\n"
    "            for (uint i = 0u; i < 2u; i++)\n"
    "                for (uint j = 0u; j < 2u; j++)\n"
    "                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            RUN_16x32_CHUNK(CVT_KARA, ck, ck_end)\n"
    "            for (uint i = 0u; i < 2u; i++)\n"
    "                for (uint j = 0u; j < 2u; j++)\n"
    "                    simdgroup_store(acc[i][j], cblk + i * 8u * CS + sg * 16u + j * 8u, CS);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint v = 0u; v < 2u; v++) {\n"
    "                uint idx = tid + v * 64u;\n"
    "                uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "                acc4_t u = f4_to_acc4(*(threadgroup const float4 *)(cblk + lr * CS + lc));\n"
    "                if (ph == 0u)      acc_u[v] += (u << 16) - (u << 8);\n"
    "                else if (ph == 1u) acc_u[v] += u - (u << 8);\n"
    "                else               acc_u[v] += (u << 8);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    for (uint v = 0u; v < 2u; v++) {\n"
    "        uint idx = tid + v * 64u;\n"
    "        uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "        store_out4_safe(c, row0 + lr, p.m, col0 + lc, p.n, c_al16, acc_u[v]);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// Tile Family B: 32x32x16 (128 threads, 2x2 sg, 2x2 tiles/sg)\n"
    "// ----------------------------------------------------------------------\n"
    "#define RUN_32x32_CHUNK(CVT_FN, CK, CK_END) { \\\n"
    "    uint cur = 0u; \\\n"
    "    if (inside_m && inside_n && ((CK_END) - (CK)) >= BK) { \\\n"
    "        uint full_steps = ((CK_END) - (CK)) / BK; \\\n"
    "        uint k_rem = (CK) + full_steps * BK; \\\n"
    "        vec<half, 8> rv = is_a ? CVT_FN(load_u4_ptr(ap + (CK), a_al16)) \\\n"
    "                               : CVT_FN(load_u4_ptr(bp + ulong(CK) * n64, b_al16)); \\\n"
    "        if (is_a) *(threadgroup vec<half, 8> *)(stage0 + r_a * LDA + c_a) = rv; \\\n"
    "        else      *(threadgroup vec<half, 8> *)(stage0 + BM * LDA + r_b * LDB + c_b) = rv; \\\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        for (uint step = 0u; step + 1u < full_steps; step++) { \\\n"
    "            uint kn = (CK) + (step + 1u) * BK; \\\n"
    "            rv = is_a ? CVT_FN(load_u4_ptr(ap + kn, a_al16)) \\\n"
    "                      : CVT_FN(load_u4_ptr(bp + ulong(kn) * n64, b_al16)); \\\n"
    "            threadgroup half *st = cur == 0u ? stage0 : stage1; \\\n"
    "            MUL_2x2_BK16(acc, st + sg_row * 16u * LDA, st + BM * LDA + sg_col * 16u, LDA, LDB) \\\n"
    "            cur ^= 1u; \\\n"
    "            threadgroup half *ns = cur == 0u ? stage0 : stage1; \\\n"
    "            if (is_a) *(threadgroup vec<half, 8> *)(ns + r_a * LDA + c_a) = rv; \\\n"
    "            else      *(threadgroup vec<half, 8> *)(ns + BM * LDA + r_b * LDB + c_b) = rv; \\\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        } \\\n"
    "        if (k_rem < (CK_END)) { \\\n"
    "            rv = is_a ? CVT_FN(load_u4_safe(a, row0 + r_a, p.m, k_rem + c_a, (CK_END), p.k)) \\\n"
    "                      : CVT_FN(load_u4_safe(b, k_rem + r_b, (CK_END), col0 + c_b, p.n, p.n)); \\\n"
    "        } \\\n"
    "        threadgroup half *st = cur == 0u ? stage0 : stage1; \\\n"
    "        MUL_2x2_BK16(acc, st + sg_row * 16u * LDA, st + BM * LDA + sg_col * 16u, LDA, LDB) \\\n"
    "        if (k_rem < (CK_END)) { \\\n"
    "            cur ^= 1u; \\\n"
    "            threadgroup half *ns = cur == 0u ? stage0 : stage1; \\\n"
    "            if (is_a) *(threadgroup vec<half, 8> *)(ns + r_a * LDA + c_a) = rv; \\\n"
    "            else      *(threadgroup vec<half, 8> *)(ns + BM * LDA + r_b * LDB + c_b) = rv; \\\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "            MUL_2x2_BK16(acc, ns + sg_row * 16u * LDA, ns + BM * LDA + sg_col * 16u, LDA, LDB) \\\n"
    "        } \\\n"
    "    } else { \\\n"
    "        vec<half, 8> rv = is_a ? CVT_FN(load_u4_safe(a, row0 + r_a, p.m, (CK) + c_a, (CK_END), p.k)) \\\n"
    "                               : CVT_FN(load_u4_safe(b, (CK) + r_b, (CK_END), col0 + c_b, p.n, p.n)); \\\n"
    "        if (is_a) *(threadgroup vec<half, 8> *)(stage0 + r_a * LDA + c_a) = rv; \\\n"
    "        else      *(threadgroup vec<half, 8> *)(stage0 + BM * LDA + r_b * LDB + c_b) = rv; \\\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        for (uint k0 = (CK); k0 < (CK_END); k0 += BK) { \\\n"
    "            uint kn = k0 + BK; \\\n"
    "            if (kn < (CK_END)) { \\\n"
    "                rv = is_a ? CVT_FN(load_u4_safe(a, row0 + r_a, p.m, kn + c_a, (CK_END), p.k)) \\\n"
    "                          : CVT_FN(load_u4_safe(b, kn + r_b, (CK_END), col0 + c_b, p.n, p.n)); \\\n"
    "            } \\\n"
    "            threadgroup half *st = cur == 0u ? stage0 : stage1; \\\n"
    "            MUL_2x2_BK16(acc, st + sg_row * 16u * LDA, st + BM * LDA + sg_col * 16u, LDA, LDB) \\\n"
    "            if (kn < (CK_END)) { \\\n"
    "                cur ^= 1u; \\\n"
    "                threadgroup half *ns = cur == 0u ? stage0 : stage1; \\\n"
    "                if (is_a) *(threadgroup vec<half, 8> *)(ns + r_a * LDA + c_a) = rv; \\\n"
    "                else      *(threadgroup vec<half, 8> *)(ns + BM * LDA + r_b * LDB + c_b) = rv; \\\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "            } \\\n"
    "        } \\\n"
    "    } \\\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
    "\n"
    "kernel void i16_fast_nochunk_32x32(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    device const i16_meta_ro *meta [[buffer(4)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint mode, ck_lim;\n"
    "    select_mode(meta->max_a, meta->max_b, p.k, mode, ck_lim);\n"
    "    if (mode != 0u) return;\n"
    "    constexpr uint BM = 32u, BN = 32u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage0 = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *stage1 = stage0 + STAGE;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    uint2 rc0 = swizzle_tile(group, p.tiles_m, p.tiles_n, BM, BN);\n"
    "    uint row0 = rc0.x, col0 = rc0.y;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    bool a_al16 = p.a_align16 != 0u, b_al16 = p.b_align16 != 0u, c_al16 = p.c_align16 != 0u;\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    bool is_a = tid < 64u;\n"
    "    uint t64 = tid & 63u;\n"
    "    uint r_a = t64 >> 1, c_a = (t64 & 1u) * 8u;\n"
    "    uint r_b = t64 >> 2, c_b = (t64 & 3u) * 8u;\n"
    "    ulong n64 = ulong(p.n);\n"
    "    device const short *ap = a + ulong(row0 + r_a) * ulong(p.k) + ulong(c_a);\n"
    "    device const short *bp = b + ulong(r_b) * n64 + ulong(col0 + c_b);\n"
    "    simdgroup_matrix<float, 8, 8> acc[2][2];\n"
    "    for (uint i = 0u; i < 2u; i++)\n"
    "        for (uint j = 0u; j < 2u; j++)\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    RUN_32x32_CHUNK(CVT_FAST, 0u, p.k)\n"
    "    for (uint i = 0u; i < 2u; i++)\n"
    "        for (uint j = 0u; j < 2u; j++)\n"
    "            simdgroup_store(acc[i][j], cblk + (sg_row * 16u + i * 8u) * CS + sg_col * 16u + j * 8u, CS);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (inside_m && inside_n) {\n"
    "        for (uint v = 0u; v < 2u; v++) {\n"
    "            uint idx = tid + v * 128u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            acc4_t val = f4_to_acc4(*(threadgroup const float4 *)(cblk + lr * CS + lc));\n"
    "            store_out4_interior(c, row0 + lr, col0 + lc, p.n, c_al16, val);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint v = 0u; v < 2u; v++) {\n"
    "            uint idx = tid + v * 128u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            acc4_t val = f4_to_acc4(*(threadgroup const float4 *)(cblk + lr * CS + lc));\n"
    "            store_out4_safe(c, row0 + lr, p.m, col0 + lc, p.n, c_al16, val);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void i16_fast_chunk_32x32(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    device const i16_meta_ro *meta [[buffer(4)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint mode, ck_lim;\n"
    "    select_mode(meta->max_a, meta->max_b, p.k, mode, ck_lim);\n"
    "    if (mode != 1u) return;\n"
    "    constexpr uint BM = 32u, BN = 32u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage0 = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *stage1 = stage0 + STAGE;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    uint2 rc0 = swizzle_tile(group, p.tiles_m, p.tiles_n, BM, BN);\n"
    "    uint row0 = rc0.x, col0 = rc0.y;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    bool a_al16 = p.a_align16 != 0u, b_al16 = p.b_align16 != 0u, c_al16 = p.c_align16 != 0u;\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    bool is_a = tid < 64u;\n"
    "    uint t64 = tid & 63u;\n"
    "    uint r_a = t64 >> 1, c_a = (t64 & 1u) * 8u;\n"
    "    uint r_b = t64 >> 2, c_b = (t64 & 3u) * 8u;\n"
    "    ulong n64 = ulong(p.n);\n"
    "    device const short *ap = a + ulong(row0 + r_a) * ulong(p.k) + ulong(c_a);\n"
    "    device const short *bp = b + ulong(r_b) * n64 + ulong(col0 + c_b);\n"
    "    acc4_t acc_u[2] = {acc4_t(0), acc4_t(0)};\n"
    "    for (uint ck = 0u; ck < p.k; ck += ck_lim) {\n"
    "        uint ck_end = min(ck + ck_lim, p.k);\n"
    "        simdgroup_matrix<float, 8, 8> acc[2][2];\n"
    "        for (uint i = 0u; i < 2u; i++)\n"
    "            for (uint j = 0u; j < 2u; j++)\n"
    "                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        RUN_32x32_CHUNK(CVT_FAST, ck, ck_end)\n"
    "        for (uint i = 0u; i < 2u; i++)\n"
    "            for (uint j = 0u; j < 2u; j++)\n"
    "                simdgroup_store(acc[i][j], cblk + (sg_row * 16u + i * 8u) * CS + sg_col * 16u + j * 8u, CS);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint v = 0u; v < 2u; v++) {\n"
    "            uint idx = tid + v * 128u;\n"
    "            uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "            acc_u[v] += f4_to_acc4(*(threadgroup const float4 *)(cblk + lr * CS + lc));\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint v = 0u; v < 2u; v++) {\n"
    "        uint idx = tid + v * 128u;\n"
    "        uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "        store_out4_safe(c, row0 + lr, p.m, col0 + lc, p.n, c_al16, acc_u[v]);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void i16_kara_full_32x32(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    device const i16_meta_ro *meta [[buffer(4)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint mode, ck_lim;\n"
    "    select_mode(meta->max_a, meta->max_b, p.k, mode, ck_lim);\n"
    "    if (mode != 2u) return;\n"
    "    constexpr uint BM = 32u, BN = 32u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage0 = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *stage1 = stage0 + STAGE;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    uint2 rc0 = swizzle_tile(group, p.tiles_m, p.tiles_n, BM, BN);\n"
    "    uint row0 = rc0.x, col0 = rc0.y;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    bool a_al16 = p.a_align16 != 0u, b_al16 = p.b_align16 != 0u, c_al16 = p.c_align16 != 0u;\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    bool is_a = tid < 64u;\n"
    "    uint t64 = tid & 63u;\n"
    "    uint r_a = t64 >> 1, c_a = (t64 & 1u) * 8u;\n"
    "    uint r_b = t64 >> 2, c_b = (t64 & 3u) * 8u;\n"
    "    ulong n64 = ulong(p.n);\n"
    "    device const short *ap = a + ulong(row0 + r_a) * ulong(p.k) + ulong(c_a);\n"
    "    device const short *bp = b + ulong(r_b) * n64 + ulong(col0 + c_b);\n"
    "    acc4_t acc_u[2] = {acc4_t(0), acc4_t(0)};\n"
    "    for (uint ph = 0u; ph < 3u; ph++) {\n"
    "        uint ck_step = (ph < 2u) ? 1024u : 256u;\n"
    "        for (uint ck = 0u; ck < p.k; ck += ck_step) {\n"
    "            uint ck_end = min(ck + ck_step, p.k);\n"
    "            simdgroup_matrix<float, 8, 8> acc[2][2];\n"
    "            for (uint i = 0u; i < 2u; i++)\n"
    "                for (uint j = 0u; j < 2u; j++)\n"
    "                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            RUN_32x32_CHUNK(CVT_KARA, ck, ck_end)\n"
    "            for (uint i = 0u; i < 2u; i++)\n"
    "                for (uint j = 0u; j < 2u; j++)\n"
    "                    simdgroup_store(acc[i][j], cblk + (sg_row * 16u + i * 8u) * CS + sg_col * 16u + j * 8u, CS);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint v = 0u; v < 2u; v++) {\n"
    "                uint idx = tid + v * 128u;\n"
    "                uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "                acc4_t u = f4_to_acc4(*(threadgroup const float4 *)(cblk + lr * CS + lc));\n"
    "                if (ph == 0u)      acc_u[v] += (u << 16) - (u << 8);\n"
    "                else if (ph == 1u) acc_u[v] += u - (u << 8);\n"
    "                else               acc_u[v] += (u << 8);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    for (uint v = 0u; v < 2u; v++) {\n"
    "        uint idx = tid + v * 128u;\n"
    "        uint lr = idx >> 3, lc = (idx & 7u) << 2;\n"
    "        store_out4_safe(c, row0 + lr, p.m, col0 + lc, p.n, c_al16, acc_u[v]);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ----------------------------------------------------------------------\n"
    "// Tile Family C: 64x64x16 Champion (128 threads, 2x2 sg, 4x4 tiles/sg)\n"
    "// ----------------------------------------------------------------------\n"
    "#define RUN_64x64_CHUNK(CVT_FN, CK, CK_END, USE_2X) { \\\n"
    "    uint cur = 0u; \\\n"
    "    if (inside_m && inside_n && ((CK_END) - (CK)) >= BK) { \\\n"
    "        uint full_steps = ((CK_END) - (CK)) / BK; \\\n"
    "        uint k_rem = (CK) + full_steps * BK; \\\n"
    "        vec<half, 8> ra = CVT_FN(load_u4_ptr(ap + (CK), a_al16)); \\\n"
    "        vec<half, 8> rb = CVT_FN(load_u4_ptr(bp + ulong(CK) * n64, b_al16)); \\\n"
    "        *(threadgroup vec<half, 8> *)(stage0 + r_a * LDA + c_a) = ra; \\\n"
    "        *(threadgroup vec<half, 8> *)(stage0 + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        uint step = 0u; \\\n"
    "        if (USE_2X) { \\\n"
    "            for (; step + 2u < full_steps; step += 2u) { \\\n"
    "                uint k1 = (CK) + (step + 1u) * BK; \\\n"
    "                ra = CVT_FN(load_u4_ptr(ap + k1, a_al16)); \\\n"
    "                rb = CVT_FN(load_u4_ptr(bp + ulong(k1) * n64, b_al16)); \\\n"
    "                MUL_4x4_BK16(acc, stage0 + sg_row * 32u * LDA, stage0 + BM * LDA + sg_col * 32u, LDA, LDB) \\\n"
    "                *(threadgroup vec<half, 8> *)(stage1 + r_a * LDA + c_a) = ra; \\\n"
    "                *(threadgroup vec<half, 8> *)(stage1 + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "                uint k2 = (CK) + (step + 2u) * BK; \\\n"
    "                ra = CVT_FN(load_u4_ptr(ap + k2, a_al16)); \\\n"
    "                rb = CVT_FN(load_u4_ptr(bp + ulong(k2) * n64, b_al16)); \\\n"
    "                MUL_4x4_BK16(acc, stage1 + sg_row * 32u * LDA, stage1 + BM * LDA + sg_col * 32u, LDA, LDB) \\\n"
    "                *(threadgroup vec<half, 8> *)(stage0 + r_a * LDA + c_a) = ra; \\\n"
    "                *(threadgroup vec<half, 8> *)(stage0 + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "            } \\\n"
    "        } \\\n"
    "        for (; step + 1u < full_steps; step++) { \\\n"
    "            uint kn = (CK) + (step + 1u) * BK; \\\n"
    "            ra = CVT_FN(load_u4_ptr(ap + kn, a_al16)); \\\n"
    "            rb = CVT_FN(load_u4_ptr(bp + ulong(kn) * n64, b_al16)); \\\n"
    "            threadgroup half *st = cur == 0u ? stage0 : stage1; \\\n"
    "            MUL_4x4_BK16(acc, st + sg_row * 32u * LDA, st + BM * LDA + sg_col * 32u, LDA, LDB) \\\n"
    "            cur ^= 1u; \\\n"
    "            threadgroup half *ns = cur == 0u ? stage0 : stage1; \\\n"
    "            *(threadgroup vec<half, 8> *)(ns + r_a * LDA + c_a) = ra; \\\n"
    "            *(threadgroup vec<half, 8> *)(ns + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        } \\\n"
    "        if (k_rem < (CK_END)) { \\\n"
    "            ra = CVT_FN(load_u4_safe(a, row0 + r_a, p.m, k_rem + c_a, (CK_END), p.k)); \\\n"
    "            rb = CVT_FN(load_u4_safe(b, k_rem + r_b, (CK_END), col0 + c_b, p.n, p.n)); \\\n"
    "        } \\\n"
    "        threadgroup half *st = cur == 0u ? stage0 : stage1; \\\n"
    "        MUL_4x4_BK16(acc, st + sg_row * 32u * LDA, st + BM * LDA + sg_col * 32u, LDA, LDB) \\\n"
    "        if (k_rem < (CK_END)) { \\\n"
    "            cur ^= 1u; \\\n"
    "            threadgroup half *ns = cur == 0u ? stage0 : stage1; \\\n"
    "            *(threadgroup vec<half, 8> *)(ns + r_a * LDA + c_a) = ra; \\\n"
    "            *(threadgroup vec<half, 8> *)(ns + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "            MUL_4x4_BK16(acc, ns + sg_row * 32u * LDA, ns + BM * LDA + sg_col * 32u, LDA, LDB) \\\n"
    "        } \\\n"
    "    } else { \\\n"
    "        vec<half, 8> ra = CVT_FN(load_u4_safe(a, row0 + r_a, p.m, (CK) + c_a, (CK_END), p.k)); \\\n"
    "        vec<half, 8> rb = CVT_FN(load_u4_safe(b, (CK) + r_b, (CK_END), col0 + c_b, p.n, p.n)); \\\n"
    "        *(threadgroup vec<half, 8> *)(stage0 + r_a * LDA + c_a) = ra; \\\n"
    "        *(threadgroup vec<half, 8> *)(stage0 + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "        for (uint k0 = (CK); k0 < (CK_END); k0 += BK) { \\\n"
    "            uint kn = k0 + BK; \\\n"
    "            if (kn < (CK_END)) { \\\n"
    "                ra = CVT_FN(load_u4_safe(a, row0 + r_a, p.m, kn + c_a, (CK_END), p.k)); \\\n"
    "                rb = CVT_FN(load_u4_safe(b, kn + r_b, (CK_END), col0 + c_b, p.n, p.n)); \\\n"
    "            } \\\n"
    "            threadgroup half *st = cur == 0u ? stage0 : stage1; \\\n"
    "            MUL_4x4_BK16(acc, st + sg_row * 32u * LDA, st + BM * LDA + sg_col * 32u, LDA, LDB) \\\n"
    "            if (kn < (CK_END)) { \\\n"
    "                cur ^= 1u; \\\n"
    "                threadgroup half *ns = cur == 0u ? stage0 : stage1; \\\n"
    "                *(threadgroup vec<half, 8> *)(ns + r_a * LDA + c_a) = ra; \\\n"
    "                *(threadgroup vec<half, 8> *)(ns + BM * LDA + r_b * LDB + c_b) = rb; \\\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "            } \\\n"
    "        } \\\n"
    "    } \\\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
    "\n"
    "kernel void i16_fast_nochunk_64x64(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    device const i16_meta_ro *meta [[buffer(4)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint mode, ck_lim;\n"
    "    select_mode(meta->max_a, meta->max_b, p.k, mode, ck_lim);\n"
    "    if (mode != 0u) return;\n"
    "    constexpr uint BM = 64u, BN = 64u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage0 = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *stage1 = stage0 + STAGE;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    uint2 rc0 = swizzle_tile(group, p.tiles_m, p.tiles_n, BM, BN);\n"
    "    uint row0 = rc0.x, col0 = rc0.y;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    bool a_al16 = p.a_align16 != 0u, b_al16 = p.b_align16 != 0u, c_al16 = p.c_align16 != 0u;\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    uint r_a = tid >> 1, c_a = (tid & 1u) * 8u;\n"
    "    uint r_b = tid >> 3, c_b = (tid & 7u) * 8u;\n"
    "    ulong n64 = ulong(p.n);\n"
    "    device const short *ap = a + ulong(row0 + r_a) * ulong(p.k) + ulong(c_a);\n"
    "    device const short *bp = b + ulong(r_b) * n64 + ulong(col0 + c_b);\n"
    "    simdgroup_matrix<float, 8, 8> acc[4][4];\n"
    "    for (uint i = 0u; i < 4u; i++)\n"
    "        for (uint j = 0u; j < 4u; j++)\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    RUN_64x64_CHUNK(CVT_FAST, 0u, p.k, true)\n"
    "    for (uint hr = 0u; hr < 2u; hr++) {\n"
    "        if (sg_row == hr) {\n"
    "            for (uint i = 0u; i < 4u; i++)\n"
    "                for (uint j = 0u; j < 4u; j++)\n"
    "                    simdgroup_store(acc[i][j], cblk + i * 8u * CS + sg_col * 32u + j * 8u, CS);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint rb_row = row0 + hr * 32u;\n"
    "        if (rb_row + 32u <= p.m && inside_n) {\n"
    "            for (uint v = 0u; v < 4u; v++) {\n"
    "                uint idx = tid + v * 128u;\n"
    "                uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "                acc4_t val = f4_to_acc4(*(threadgroup const float4 *)(cblk + lr * CS + lc));\n"
    "                store_out4_interior(c, rb_row + lr, col0 + lc, p.n, c_al16, val);\n"
    "            }\n"
    "        } else {\n"
    "            for (uint v = 0u; v < 4u; v++) {\n"
    "                uint idx = tid + v * 128u;\n"
    "                uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "                acc4_t val = f4_to_acc4(*(threadgroup const float4 *)(cblk + lr * CS + lc));\n"
    "                store_out4_safe(c, rb_row + lr, p.m, col0 + lc, p.n, c_al16, val);\n"
    "            }\n"
    "        }\n"
    "        if (hr == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void i16_fast_chunk_64x64(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    device const i16_meta_ro *meta [[buffer(4)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint mode, ck_lim;\n"
    "    select_mode(meta->max_a, meta->max_b, p.k, mode, ck_lim);\n"
    "    if (mode != 1u) return;\n"
    "    constexpr uint BM = 64u, BN = 64u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage0 = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *stage1 = stage0 + STAGE;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    uint2 rc0 = swizzle_tile(group, p.tiles_m, p.tiles_n, BM, BN);\n"
    "    uint row0 = rc0.x, col0 = rc0.y;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    bool a_al16 = p.a_align16 != 0u, b_al16 = p.b_align16 != 0u, c_al16 = p.c_align16 != 0u;\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    uint r_a = tid >> 1, c_a = (tid & 1u) * 8u;\n"
    "    uint r_b = tid >> 3, c_b = (tid & 7u) * 8u;\n"
    "    ulong n64 = ulong(p.n);\n"
    "    device const short *ap = a + ulong(row0 + r_a) * ulong(p.k) + ulong(c_a);\n"
    "    device const short *bp = b + ulong(r_b) * n64 + ulong(col0 + c_b);\n"
    "    acc4_t acc_u[8];\n"
    "    for (uint i = 0u; i < 8u; i++) acc_u[i] = acc4_t(0);\n"
    "    for (uint ck = 0u; ck < p.k; ck += ck_lim) {\n"
    "        uint ck_end = min(ck + ck_lim, p.k);\n"
    "        simdgroup_matrix<float, 8, 8> acc[4][4];\n"
    "        for (uint i = 0u; i < 4u; i++)\n"
    "            for (uint j = 0u; j < 4u; j++)\n"
    "                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        RUN_64x64_CHUNK(CVT_FAST, ck, ck_end, false)\n"
    "        for (uint hr = 0u; hr < 2u; hr++) {\n"
    "            if (sg_row == hr) {\n"
    "                for (uint i = 0u; i < 4u; i++)\n"
    "                    for (uint j = 0u; j < 4u; j++)\n"
    "                        simdgroup_store(acc[i][j], cblk + i * 8u * CS + sg_col * 32u + j * 8u, CS);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint v = 0u; v < 4u; v++) {\n"
    "                uint idx = tid + v * 128u;\n"
    "                uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "                acc_u[hr * 4u + v] += f4_to_acc4(*(threadgroup const float4 *)(cblk + lr * CS + lc));\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    for (uint hr = 0u; hr < 2u; hr++) {\n"
    "        uint rb_row = row0 + hr * 32u;\n"
    "        if (rb_row + 32u <= p.m && inside_n) {\n"
    "            for (uint v = 0u; v < 4u; v++) {\n"
    "                uint idx = tid + v * 128u;\n"
    "                uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "                store_out4_interior(c, rb_row + lr, col0 + lc, p.n, c_al16, acc_u[hr * 4u + v]);\n"
    "            }\n"
    "        } else {\n"
    "            for (uint v = 0u; v < 4u; v++) {\n"
    "                uint idx = tid + v * 128u;\n"
    "                uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "                store_out4_safe(c, rb_row + lr, p.m, col0 + lc, p.n, c_al16, acc_u[hr * 4u + v]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void i16_kara_full_64x64(\n"
    "    device const short *a [[buffer(0)]],\n"
    "    device const short *b [[buffer(1)]],\n"
    "    device out_t *c [[buffer(2)]],\n"
    "    constant i16_params &p [[buffer(3)]],\n"
    "    device const i16_meta_ro *meta [[buffer(4)]],\n"
    "    uint group [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint mode, ck_lim;\n"
    "    select_mode(meta->max_a, meta->max_b, p.k, mode, ck_lim);\n"
    "    if (mode != 2u) return;\n"
    "    constexpr uint BM = 64u, BN = 64u, BK = 16u, PAD = 8u;\n"
    "    constexpr uint LDA = BK + PAD, LDB = BN + PAD, CS = BN + PAD;\n"
    "    constexpr uint STAGE = BM * LDA + BK * LDB;\n"
    "    threadgroup float4 smem_vec[(STAGE * 2u * 2u + 15u) / 16u];\n"
    "    threadgroup half *stage0 = (threadgroup half *)smem_vec;\n"
    "    threadgroup half *stage1 = stage0 + STAGE;\n"
    "    threadgroup float *cblk = (threadgroup float *)smem_vec;\n"
    "    uint2 rc0 = swizzle_tile(group, p.tiles_m, p.tiles_n, BM, BN);\n"
    "    uint row0 = rc0.x, col0 = rc0.y;\n"
    "    bool inside_m = row0 + BM <= p.m;\n"
    "    bool inside_n = col0 + BN <= p.n;\n"
    "    bool a_al16 = p.a_align16 != 0u, b_al16 = p.b_align16 != 0u, c_al16 = p.c_align16 != 0u;\n"
    "    uint sg_row = sg >> 1, sg_col = sg & 1u;\n"
    "    uint r_a = tid >> 1, c_a = (tid & 1u) * 8u;\n"
    "    uint r_b = tid >> 3, c_b = (tid & 7u) * 8u;\n"
    "    ulong n64 = ulong(p.n);\n"
    "    device const short *ap = a + ulong(row0 + r_a) * ulong(p.k) + ulong(c_a);\n"
    "    device const short *bp = b + ulong(r_b) * n64 + ulong(col0 + c_b);\n"
    "    acc4_t acc_u[8];\n"
    "    for (uint i = 0u; i < 8u; i++) acc_u[i] = acc4_t(0);\n"
    "    for (uint ph = 0u; ph < 3u; ph++) {\n"
    "        uint ck_step = (ph < 2u) ? 1024u : 256u;\n"
    "        for (uint ck = 0u; ck < p.k; ck += ck_step) {\n"
    "            uint ck_end = min(ck + ck_step, p.k);\n"
    "            simdgroup_matrix<float, 8, 8> acc[4][4];\n"
    "            for (uint i = 0u; i < 4u; i++)\n"
    "                for (uint j = 0u; j < 4u; j++)\n"
    "                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            RUN_64x64_CHUNK(CVT_KARA, ck, ck_end, false)\n"
    "            for (uint hr = 0u; hr < 2u; hr++) {\n"
    "                if (sg_row == hr) {\n"
    "                    for (uint i = 0u; i < 4u; i++)\n"
    "                        for (uint j = 0u; j < 4u; j++)\n"
    "                            simdgroup_store(acc[i][j], cblk + i * 8u * CS + sg_col * 32u + j * 8u, CS);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint v = 0u; v < 4u; v++) {\n"
    "                    uint idx = tid + v * 128u;\n"
    "                    uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "                    acc4_t u = f4_to_acc4(*(threadgroup const float4 *)(cblk + lr * CS + lc));\n"
    "                    if (ph == 0u)      acc_u[hr * 4u + v] += (u << 16) - (u << 8);\n"
    "                    else if (ph == 1u) acc_u[hr * 4u + v] += u - (u << 8);\n"
    "                    else               acc_u[hr * 4u + v] += (u << 8);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint hr = 0u; hr < 2u; hr++) {\n"
    "        uint rb_row = row0 + hr * 32u;\n"
    "        if (rb_row + 32u <= p.m && inside_n) {\n"
    "            for (uint v = 0u; v < 4u; v++) {\n"
    "                uint idx = tid + v * 128u;\n"
    "                uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "                store_out4_interior(c, rb_row + lr, col0 + lc, p.n, c_al16, acc_u[hr * 4u + v]);\n"
    "            }\n"
    "        } else {\n"
    "            for (uint v = 0u; v < 4u; v++) {\n"
    "                uint idx = tid + v * 128u;\n"
    "                uint lr = idx >> 4, lc = (idx & 15u) << 2;\n"
    "                store_out4_safe(c, rb_row + lr, p.m, col0 + lc, p.n, c_al16, acc_u[hr * 4u + v]);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n";

static void set_message(char *message, size_t message_size, const char *text)
{
    if (message != NULL && message_size > 0) {
        snprintf(message, message_size, "%s", text);
    }
}

static bm_status build_pso(id<MTLDevice> dev, id<MTLLibrary> lib,
                           NSString *name,
                           id<MTLComputePipelineState> __strong *slot,
                           char *message, size_t message_size)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_message(message, message_size,
                    "missing Metal int16 GEMM kernel function");
        return BM_ERR_METAL;
    }
    NSError *error = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&error];
    if (pso == nil) {
        set_message(message, message_size,
                    error != nil ? error.localizedDescription.UTF8String
                                 : "Metal failed to create int16 GEMM PSO");
        return BM_ERR_METAL;
    }
    *slot = pso;
    return BM_OK;
}

static bm_status build_scan_locked(bm_gpu_i16gemm *eng, char *message,
                                   size_t message_size)
{
    if (eng->scan_built) {
        return BM_OK;
    }
    @autoreleasepool {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        NSError *error = nil;
        NSString *src = [NSString stringWithUTF8String:i16_scan_metal_source];
        id<MTLLibrary> lib = [eng->device newLibraryWithSource:src
                                                       options:opts
                                                         error:&error];
        if (lib == nil) {
            set_message(message, message_size,
                        error != nil ? error.localizedDescription.UTF8String
                                     : "Metal failed to compile int16 scan");
            return BM_ERR_METAL;
        }
        bm_status st = build_pso(eng->device, lib, @"i16_meta_init",
                                 &eng->meta_init, message, message_size);
        if (st == BM_OK) {
            st = build_pso(eng->device, lib, @"i16_scan_single",
                           &eng->scan_single, message, message_size);
        }
        if (st == BM_OK) {
            st = build_pso(eng->device, lib, @"i16_scan_multi",
                           &eng->scan_multi, message, message_size);
        }
        if (st != BM_OK) {
            return st;
        }
        eng->scan_built = 1;
    }
    return BM_OK;
}

static bm_status build_mode_locked(bm_gpu_i16gemm *eng, int is_i64,
                                   char *message, size_t message_size)
{
    bm_status st = build_scan_locked(eng, message, message_size);
    if (st != BM_OK) {
        return st;
    }
    i16_mode_pipelines *mp = &eng->modes[is_i64 ? 1 : 0];
    if (mp->built) {
        return BM_OK;
    }
    @autoreleasepool {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeSafe;
        opts.preprocessorMacros = @{
            @"I16_OUT_I64" : @(is_i64 ? 1 : 0),
        };
        NSError *error = nil;
        NSString *src = [NSString stringWithUTF8String:i16_gemm_metal_source];
        id<MTLLibrary> lib = [eng->device newLibraryWithSource:src
                                                       options:opts
                                                         error:&error];
        if (lib == nil) {
            set_message(message, message_size,
                        error != nil ? error.localizedDescription.UTF8String
                                     : "Metal failed to compile int16 GEMM");
            return BM_ERR_METAL;
        }
        struct {
            NSString *name;
            id<MTLComputePipelineState> __strong *slot;
        } targets[12] = {
            {@"i16_gemv_m1", &mp->gemv_m1},
            {@"i16_gemv_n1", &mp->gemv_n1},
            {@"i16_outer_k1", &mp->outer_k1},
            {@"i16_fast_nochunk_16x32", &mp->fast_nc_16x32},
            {@"i16_fast_chunk_16x32", &mp->fast_ck_16x32},
            {@"i16_kara_full_16x32", &mp->kara_16x32},
            {@"i16_fast_nochunk_32x32", &mp->fast_nc_32x32},
            {@"i16_fast_chunk_32x32", &mp->fast_ck_32x32},
            {@"i16_kara_full_32x32", &mp->kara_32x32},
            {@"i16_fast_nochunk_64x64", &mp->fast_nc_64x64},
            {@"i16_fast_chunk_64x64", &mp->fast_ck_64x64},
            {@"i16_kara_full_64x64", &mp->kara_64x64},
        };
        for (int i = 0; i < 12; i++) {
            st = build_pso(eng->device, lib, targets[i].name, targets[i].slot,
                           message, message_size);
            if (st != BM_OK) {
                return st;
            }
        }
        mp->built = 1;
    }
    return BM_OK;
}

bm_status bm_gpu_i16gemm_create(void *device, void *queue,
                                bm_gpu_i16gemm **out, char *message,
                                size_t message_size)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev == nil && q != nil) {
        dev = q.device;
    }
    if (dev == nil) {
        dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_message(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
    }
    if (q == nil) {
        q = [dev newCommandQueue];
        if (q == nil) {
            set_message(message, message_size,
                        "Metal refused to create command queue");
            return BM_ERR_METAL;
        }
    } else if (q.device != dev) {
        set_message(message, message_size, "command queue device mismatch");
        return BM_ERR_ARG;
    }

    bm_gpu_i16gemm *eng = calloc(1, sizeof *eng);
    if (eng == NULL) {
        set_message(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    eng->meta_buf = [dev newBufferWithLength:I16_META_SLOTS * I16_META_STRIDE
                                     options:MTLResourceStorageModePrivate];
    if (eng->meta_buf == nil) {
        free(eng);
        set_message(message, message_size,
                    "failed to allocate private metadata buffer");
        return BM_ERR_METAL;
    }
    eng->device = dev;
    eng->queue = q;
    atomic_init(&eng->meta_slot, 0u);
    pthread_mutex_init(&eng->lock, NULL);
    *out = eng;
    return BM_OK;
}

void bm_gpu_i16gemm_free(bm_gpu_i16gemm *eng)
{
    if (eng == NULL) {
        return;
    }
    eng->meta_init = nil;
    eng->scan_single = nil;
    eng->scan_multi = nil;
    for (int m = 0; m < 2; m++) {
        eng->modes[m].gemv_m1 = nil;
        eng->modes[m].gemv_n1 = nil;
        eng->modes[m].outer_k1 = nil;
        eng->modes[m].fast_nc_16x32 = nil;
        eng->modes[m].fast_ck_16x32 = nil;
        eng->modes[m].kara_16x32 = nil;
        eng->modes[m].fast_nc_32x32 = nil;
        eng->modes[m].fast_ck_32x32 = nil;
        eng->modes[m].kara_32x32 = nil;
        eng->modes[m].fast_nc_64x64 = nil;
        eng->modes[m].fast_ck_64x64 = nil;
        eng->modes[m].kara_64x64 = nil;
    }
    eng->meta_buf = nil;
    eng->queue = nil;
    eng->device = nil;
    pthread_mutex_destroy(&eng->lock);
    free(eng);
}

static int valid_out_mode(bm_i16gemm_out_mode mode)
{
    return mode == BM_I16GEMM_OUT_I32 || mode == BM_I16GEMM_OUT_I64;
}

bm_status bm_gpu_i16gemm_prepare(bm_gpu_i16gemm *eng, uint32_t m, uint32_t n,
                                 uint32_t k, bm_i16gemm_out_mode out_mode,
                                 char *message, size_t message_size)
{
    (void)m;
    (void)n;
    (void)k;
    if (eng == NULL || !valid_out_mode(out_mode)) {
        return BM_ERR_ARG;
    }
    const int is_i64 = (out_mode == BM_I16GEMM_OUT_I64) ? 1 : 0;
    pthread_mutex_lock(&eng->lock);
    bm_status st = build_mode_locked(eng, is_i64, message, message_size);
    pthread_mutex_unlock(&eng->lock);
    return st;
}

static int buf_range_bad(id<MTLBuffer> buf, size_t off, uint64_t need)
{
    if (buf == nil) {
        return 1;
    }
    const uint64_t len = (uint64_t)buf.length;
    if ((uint64_t)off > len || need > len - (uint64_t)off) {
        return 1;
    }
    return 0;
}

bm_status bm_gpu_i16gemm_encode(bm_gpu_i16gemm *eng, void *command_buffer,
                                uint32_t m, uint32_t n, uint32_t k,
                                void *a_buf, size_t a_off, void *b_buf,
                                size_t b_off, void *c_buf, size_t c_off,
                                bm_i16gemm_out_mode out_mode)
{
    if (eng == NULL || command_buffer == NULL || !valid_out_mode(out_mode)) {
        return BM_ERR_ARG;
    }
    if (m == 0u || n == 0u) {
        return BM_OK;
    }
    if (m > UINT32_MAX - 64u || n > UINT32_MAX - 64u || k > UINT32_MAX - 64u) {
        return BM_ERR_RANGE;
    }

    const int is_i64 = (out_mode == BM_I16GEMM_OUT_I64) ? 1 : 0;
    const uint64_t out_elem = is_i64 ? 8ull : 4ull;
    const size_t c_align_mask = is_i64 ? 7u : 3u;
    const uint64_t mn = (uint64_t)m * (uint64_t)n;
    if (mn > UINT64_MAX / out_elem) {
        return BM_ERR_RANGE;
    }
    const uint64_t c_bytes = mn * out_elem;

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> bc = (__bridge id<MTLBuffer>)c_buf;

    if ((c_off & c_align_mask) != 0u || buf_range_bad(bc, c_off, c_bytes)) {
        return BM_ERR_ARG;
    }
    if (k == 0u) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit == nil) {
            return BM_ERR_METAL;
        }
        [blit fillBuffer:bc
                   range:NSMakeRange(c_off, (NSUInteger)c_bytes)
                   value:0];
        [blit endEncoding];
        return BM_OK;
    }

    const uint64_t mk = (uint64_t)m * (uint64_t)k;
    const uint64_t kn = (uint64_t)k * (uint64_t)n;
    if (mk > UINT64_MAX / 2ull || kn > UINT64_MAX / 2ull) {
        return BM_ERR_RANGE;
    }
    const uint64_t a_bytes = mk * 2ull;
    const uint64_t b_bytes = kn * 2ull;
    if ((a_off & 1u) != 0u || (b_off & 1u) != 0u ||
        buf_range_bad(ba, a_off, a_bytes) ||
        buf_range_bad(bb, b_off, b_bytes)) {
        return BM_ERR_ARG;
    }

    id<MTLComputePipelineState> p_init = nil, p_scan_s = nil, p_scan_m = nil;
    id<MTLComputePipelineState> p_direct = nil;
    id<MTLComputePipelineState> p_nc = nil, p_ck = nil, p_full = nil;
    MTLSize grid = MTLSizeMake(1, 1, 1);
    MTLSize tg = MTLSizeMake(128, 1, 1);
    uint32_t tiles_m = 1u, tiles_n = 1u;
    int is_direct = 0;

    pthread_mutex_lock(&eng->lock);
    bm_status st = build_mode_locked(eng, is_i64, NULL, 0);
    if (st == BM_OK) {
        p_init = eng->meta_init;
        p_scan_s = eng->scan_single;
        p_scan_m = eng->scan_multi;
        i16_mode_pipelines *mp = &eng->modes[is_i64];
        if (k == 1u) {
            is_direct = 1;
            p_direct = mp->outer_k1;
            grid = MTLSizeMake((n + 15u) / 16u, (m + 15u) / 16u, 1);
            tg = MTLSizeMake(16, 16, 1);
        } else if (n == 1u) {
            is_direct = 1;
            p_direct = mp->gemv_n1;
            grid = MTLSizeMake((m + 3u) / 4u, 1, 1);
            tg = MTLSizeMake(128, 1, 1);
        } else if (m == 1u) {
            is_direct = 1;
            p_direct = mp->gemv_m1;
            grid = MTLSizeMake((n + 31u) / 32u, 1, 1);
            tg = MTLSizeMake(256, 1, 1);
        } else if (m <= 16u && n >= 32u) {
            p_nc = mp->fast_nc_16x32;
            p_ck = mp->fast_ck_16x32;
            p_full = mp->kara_16x32;
            tiles_m = (m + 15u) / 16u;
            tiles_n = (n + 31u) / 32u;
            grid = MTLSizeMake((NSUInteger)tiles_m * tiles_n, 1, 1);
            tg = MTLSizeMake(64, 1, 1);
        } else {
            const uint32_t tm64 = (m + 63u) / 64u;
            const uint32_t tn64 = (n + 63u) / 64u;
            if (m < 64u || n < 64u || (uint64_t)tm64 * tn64 < 80ull) {
                p_nc = mp->fast_nc_32x32;
                p_ck = mp->fast_ck_32x32;
                p_full = mp->kara_32x32;
                tiles_m = (m + 31u) / 32u;
                tiles_n = (n + 31u) / 32u;
                grid = MTLSizeMake((NSUInteger)tiles_m * tiles_n, 1, 1);
                tg = MTLSizeMake(128, 1, 1);
            } else {
                p_nc = mp->fast_nc_64x64;
                p_ck = mp->fast_ck_64x64;
                p_full = mp->kara_64x64;
                tiles_m = tm64;
                tiles_n = tn64;
                grid = MTLSizeMake((NSUInteger)tiles_m * tiles_n, 1, 1);
                tg = MTLSizeMake(128, 1, 1);
            }
        }
    }
    pthread_mutex_unlock(&eng->lock);
    if (st != BM_OK) {
        return st;
    }

    const uint64_t total_elems = mk + kn;
    uint32_t scan_tgs = I16_SCAN_MAX_TGS;
    uint32_t tg_a = 1u;
    if (total_elems > I16_SCAN_SINGLE_MAX) {
        uint64_t want = (total_elems + 16383ull) / 16384ull;
        if (want < 2ull) {
            want = 2ull;
        }
        if (want > I16_SCAN_MAX_TGS) {
            want = I16_SCAN_MAX_TGS;
        }
        scan_tgs = (uint32_t)want;
        uint64_t a_share = (mk * scan_tgs + total_elems / 2ull) / total_elems;
        if (a_share < 1ull) {
            a_share = 1ull;
        }
        if (a_share >= scan_tgs) {
            a_share = scan_tgs - 1u;
        }
        tg_a = (uint32_t)a_share;
    }

    i16_gpu_params params = {
        .count_a = mk,
        .count_b = kn,
        .m = m,
        .n = n,
        .k = k,
        .tiles_m = tiles_m,
        .tiles_n = tiles_n,
        .tg_a = tg_a,
        .a_off_align16 = ((a_off & 15u) == 0u) ? 1u : 0u,
        .b_off_align16 = ((b_off & 15u) == 0u) ? 1u : 0u,
        .a_align16 = ((a_off & 15u) == 0u && (k & 7u) == 0u) ? 1u : 0u,
        .b_align16 = ((b_off & 15u) == 0u && (n & 7u) == 0u) ? 1u : 0u,
        .c_align16 = ((c_off & 15u) == 0u &&
                      (is_i64 ? ((n & 1u) == 0u) : ((n & 3u) == 0u)))
                         ? 1u
                         : 0u,
        ._pad = 0u,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    if (is_direct) {
        [enc setComputePipelineState:p_direct];
        [enc setBuffer:ba offset:a_off atIndex:0];
        [enc setBuffer:bb offset:b_off atIndex:1];
        [enc setBuffer:bc offset:c_off atIndex:2];
        [enc setBytes:&params length:sizeof params atIndex:3];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        return BM_OK;
    }

    const size_t meta_off =
        (size_t)(atomic_fetch_add_explicit(&eng->meta_slot, 1u,
                                           memory_order_relaxed) &
                 (I16_META_SLOTS - 1u)) *
        I16_META_STRIDE;

    // Strategy S: serial single-encoder scan -> fast_nochunk -> fast_chunk ->
    // full Karatsuba. Exactly one of the three GEMM dispatches executes work;
    // the other two return on their first instruction (~2 us no-op).
    if (total_elems <= I16_SCAN_SINGLE_MAX) {
        [enc setComputePipelineState:p_scan_s];
        [enc setBuffer:ba offset:a_off atIndex:0];
        [enc setBuffer:bb offset:b_off atIndex:1];
        [enc setBuffer:eng->meta_buf offset:meta_off atIndex:2];
        [enc setBytes:&params length:sizeof params atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:p_init];
        [enc setBuffer:eng->meta_buf offset:meta_off atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        [enc setComputePipelineState:p_scan_m];
        [enc setBuffer:ba offset:a_off atIndex:0];
        [enc setBuffer:bb offset:b_off atIndex:1];
        [enc setBuffer:eng->meta_buf offset:meta_off atIndex:2];
        [enc setBytes:&params length:sizeof params atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(scan_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc setBuffer:ba offset:a_off atIndex:0];
    [enc setBuffer:bb offset:b_off atIndex:1];
    [enc setBuffer:bc offset:c_off atIndex:2];
    [enc setBytes:&params length:sizeof params atIndex:3];
    [enc setBuffer:eng->meta_buf offset:meta_off atIndex:4];

    [enc setComputePipelineState:p_nc];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

    [enc setComputePipelineState:p_ck];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

    [enc setComputePipelineState:p_full];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_i16gemm_run(bm_gpu_i16gemm *eng, uint32_t m, uint32_t n,
                             uint32_t k, void *a_buf, size_t a_off,
                             void *b_buf, size_t b_off, void *c_buf,
                             size_t c_off, bm_i16gemm_out_mode out_mode,
                             double *gpu_ns_out)
{
    if (eng == NULL || !valid_out_mode(out_mode)) {
        return BM_ERR_ARG;
    }
    if (m == 0u || n == 0u) {
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = 0.0;
        }
        return BM_OK;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status st = bm_gpu_i16gemm_encode(
            eng, (__bridge void *)cb, m, n, k, a_buf, a_off, b_buf, b_off,
            c_buf, c_off, out_mode);
        if (st != BM_OK) {
            return st;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            const CFTimeInterval s = cb.GPUStartTime;
            const CFTimeInterval e = cb.GPUEndTime;
            *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
        }
    }
    return BM_OK;
}
