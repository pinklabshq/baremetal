// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/sort.h>
#include <baremetal/timing.h>

#define BM_GPU_SORT_SPIN_TIMEOUT_NS 10000000000ull
#define BM_GPU_SORT_SCAN_WAVE 2097152u
#define BM_GPU_SORT_HETERO_1D_MIN 4194304u

// Internal hidden helper from src/cpu_sort.c for 2-pass 12+12 bit CPU sorting
// of pre-flipped MSB-256 buckets in whole-machine 1D hetero mode.
extern bm_status bm_cpu_sort_msb24_buckets(bm_cpu_sort *plan,
                                           const uint32_t *ord_in,
                                           const uint32_t *vals_in,
                                           uint32_t *keys_out,
                                           uint32_t *vals_out,
                                           const uint32_t *boff,
                                           uint32_t b_start, uint32_t b_end);

typedef struct gpu_sort_params {
    uint32_t n;
    uint32_t num_tiles;
    uint32_t tiles_per_chunk;
    uint32_t num_chunks;
    uint32_t shift;
    uint32_t first_pass;
    uint32_t last_pass;
    uint32_t dtype;
    uint32_t descending;
    uint32_t write_keys;
    uint32_t gen_idx;
    uint32_t in_aligned16;
} gpu_sort_params;

typedef struct gpu_single_params {
    uint32_t batch;
    uint32_t n;
    uint32_t dtype;
    uint32_t descending;
    uint32_t write_keys;
    uint32_t gen_idx;
} gpu_single_params;

typedef struct gpu_scan_params {
    uint32_t n;
    uint32_t exclusive;
    uint32_t in_aligned16;
    uint32_t out_aligned16;
} gpu_scan_params;

typedef struct gpu_scan_batch_params {
    uint32_t batch;
    uint32_t n;
    uint32_t exclusive;
} gpu_scan_batch_params;

typedef struct gpu_topk_params {
    uint32_t batch;
    uint32_t n;
    uint32_t k;
    uint32_t p;
    uint32_t splits;
    uint32_t chunk_sz;
    uint32_t dtype;
    uint32_t descending;
    uint32_t row_aligned16;
} gpu_topk_params;

// ---------------------------------------------------------------------------
// Metal Shading Language source (100% deadlock-free, zero inter-TG spin-wait,
// compiled at runtime with MTLMathModeSafe)
// ---------------------------------------------------------------------------

static const char sort_metal_part1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct gpu_sort_params {\n"
    "    uint n;\n"
    "    uint num_tiles;\n"
    "    uint tiles_per_chunk;\n"
    "    uint num_chunks;\n"
    "    uint shift;\n"
    "    uint first_pass;\n"
    "    uint last_pass;\n"
    "    uint dtype;\n"
    "    uint descending;\n"
    "    uint write_keys;\n"
    "    uint gen_idx;\n"
    "    uint in_aligned16;\n"
    "};\n"
    "\n"
    "struct gpu_single_params {\n"
    "    uint batch;\n"
    "    uint n;\n"
    "    uint dtype;\n"
    "    uint descending;\n"
    "    uint write_keys;\n"
    "    uint gen_idx;\n"
    "};\n"
    "\n"
    "struct gpu_scan_params {\n"
    "    uint n;\n"
    "    uint exclusive;\n"
    "    uint in_aligned16;\n"
    "    uint out_aligned16;\n"
    "};\n"
    "\n"
    "struct gpu_scan_batch_params {\n"
    "    uint batch;\n"
    "    uint n;\n"
    "    uint exclusive;\n"
    "};\n"
    "\n"
    "struct gpu_topk_params {\n"
    "    uint batch;\n"
    "    uint n;\n"
    "    uint k;\n"
    "    uint p;\n"
    "    uint splits;\n"
    "    uint chunk_sz;\n"
    "    uint dtype;\n"
    "    uint descending;\n"
    "    uint row_aligned16;\n"
    "};\n"
    "\n"
    "static inline uint key_to_ord(uint bits, uint dtype, uint desc) {\n"
    "    uint u = bits;\n"
    "    if (dtype == 1u) {\n"
    "        u = bits ^ 0x80000000u;\n"
    "    } else if (dtype == 2u) {\n"
    "        uint mask = (0u - (bits >> 31)) | 0x80000000u;\n"
    "        u = bits ^ mask;\n"
    "    }\n"
    "    return desc ? ~u : u;\n"
    "}\n"
    "\n"
    "static inline uint ord_to_key(uint u, uint dtype, uint desc) {\n"
    "    uint v = desc ? ~u : u;\n"
    "    if (dtype == 1u) {\n"
    "        return v ^ 0x80000000u;\n"
    "    }\n"
    "    if (dtype == 2u) {\n"
    "        uint mask = ((v >> 31) - 1u) | 0x80000000u;\n"
    "        return v ^ mask;\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "\n"
    "static inline bool pair_lt(uint k1, uint i1, uint k2, uint i2) {\n"
    "    return (k1 < k2) || (k1 == k2 && i1 < i2);\n"
    "}\n"
    "\n"
    "// --------------------------------------------------------------------\n"
    "// Coalesced tile-major 8-bit histograms (4096 or 8192 keys/TG, 256 th)\n"
    "// --------------------------------------------------------------------\n"
    "template<uint TILE>\n"
    "static inline void hist_tm_impl(device const uint *in_keys,\n"
    "                                device uint *th,\n"
    "                                threadgroup atomic_uint *hist,\n"
    "                                constant gpu_sort_params &p,\n"
    "                                uint tid, uint lid) {\n"
    "    atomic_store_explicit(&hist[lid], 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&hist[256u + lid], 0u, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint bank = (lid & 1u) * 256u;\n"
    "    uint base = tid * TILE;\n"
    "    uint end = min(base + TILE, p.n);\n"
    "    if (p.in_aligned16 != 0u && end - base == TILE) {\n"
    "        device const uint4 *in4 = (device const uint4 *)(in_keys + base);\n"
    "        constexpr uint VECS = TILE / 1024u;\n"
    "        for (uint v = 0; v < VECS; v++) {\n"
    "            uint4 k = in4[v * 256u + lid];\n"
    "            if (p.first_pass != 0u) {\n"
    "                k.x = key_to_ord(k.x, p.dtype, p.descending);\n"
    "                k.y = key_to_ord(k.y, p.dtype, p.descending);\n"
    "                k.z = key_to_ord(k.z, p.dtype, p.descending);\n"
    "                k.w = key_to_ord(k.w, p.dtype, p.descending);\n"
    "            }\n"
    "            atomic_fetch_add_explicit(&hist[bank + ((k.x >> p.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
    "            atomic_fetch_add_explicit(&hist[bank + ((k.y >> p.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
    "            atomic_fetch_add_explicit(&hist[bank + ((k.z >> p.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
    "            atomic_fetch_add_explicit(&hist[bank + ((k.w >> p.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = base + lid; i < end; i += 256u) {\n"
    "            uint k = in_keys[i];\n"
    "            if (p.first_pass != 0u) k = key_to_ord(k, p.dtype, p.descending);\n"
    "            atomic_fetch_add_explicit(&hist[bank + ((k >> p.shift) & 0xFFu)], 1u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint c = atomic_load_explicit(&hist[lid], memory_order_relaxed) +\n"
    "             atomic_load_explicit(&hist[256u + lid], memory_order_relaxed);\n"
    "    th[tid * 256u + lid] = c;\n"
    "}\n"
    "\n"
    "kernel void sort_hist_4k(device const uint *ik [[buffer(0)]],\n"
    "                         device uint *th [[buffer(1)]],\n"
    "                         constant gpu_sort_params &p [[buffer(2)]],\n"
    "                         uint tid [[threadgroup_position_in_grid]],\n"
    "                         uint lid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup atomic_uint h[512];\n"
    "    hist_tm_impl<4096u>(ik, th, h, p, tid, lid);\n"
    "}\n"
    "\n"
    "kernel void sort_hist_8k(device const uint *ik [[buffer(0)]],\n"
    "                         device uint *th [[buffer(1)]],\n"
    "                         constant gpu_sort_params &p [[buffer(2)]],\n"
    "                         uint tid [[threadgroup_position_in_grid]],\n"
    "                         uint lid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup atomic_uint h[512];\n"
    "    hist_tm_impl<8192u>(ik, th, h, p, tid, lid);\n"
    "}\n"
    "\n"
    "kernel void sort_scan_chunks(device uint *th [[buffer(0)]],\n"
    "                             device uint *cs [[buffer(1)]],\n"
    "                             constant gpu_sort_params &p [[buffer(2)]],\n"
    "                             uint ch [[threadgroup_position_in_grid]],\n"
    "                             uint lid [[thread_position_in_threadgroup]]) {\n"
    "    uint t0 = ch * p.tiles_per_chunk;\n"
    "    uint t1 = min(t0 + p.tiles_per_chunk, p.num_tiles);\n"
    "    uint run = 0u;\n"
    "    for (uint t = t0; t < t1; t++) {\n"
    "        uint idx = t * 256u + lid;\n"
    "        uint c = th[idx];\n"
    "        th[idx] = run;\n"
    "        run += c;\n"
    "    }\n"
    "    cs[ch * 256u + lid] = run;\n"
    "}\n"
    "\n"
    "kernel void sort_scan_global(device uint *cs [[buffer(0)]],\n"
    "                             device uint *boff_out [[buffer(1)]],\n"
    "                             constant gpu_sort_params &p [[buffer(2)]],\n"
    "                             uint lid [[thread_position_in_threadgroup]]) {\n"
    "    uint sum = 0u;\n"
    "    for (uint ch = 0u; ch < p.num_chunks; ch++) {\n"
    "        uint idx = ch * 256u + lid;\n"
    "        uint c = cs[idx];\n"
    "        cs[idx] = sum;\n"
    "        sum += c;\n"
    "    }\n"
    "    uint sg = lid >> 5, ln = lid & 31u;\n"
    "    uint sg_pre = simd_prefix_exclusive_sum(sum);\n"
    "    threadgroup uint st[8];\n"
    "    if (ln == 31u) st[sg] = sg_pre + sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        uint x = (ln < 8u) ? st[ln] : 0u;\n"
    "        uint xp = simd_prefix_exclusive_sum(x);\n"
    "        if (ln < 8u) st[ln] = xp;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint doff = st[sg] + sg_pre;\n"
    "    if (boff_out != nullptr) {\n"
    "        boff_out[lid] = doff;\n"
    "        if (lid == 255u) boff_out[256u] = doff + sum;\n"
    "    }\n"
    "    for (uint ch = 0u; ch < p.num_chunks; ch++) {\n"
    "        cs[ch * 256u + lid] += doff;\n"
    "    }\n"
    "}\n";

static const char sort_metal_part2[] =
    "\n"
    "#define BM_BALLOT_STEP(SRC, GIDX, KV_OUT, RV_OUT, SGH, SHIFT, FP, DT, DESC) do { \\\n"
    "    bool valid = ((GIDX) < p.n); \\\n"
    "    uint kv = valid ? (SRC)[(GIDX)] : 0u; \\\n"
    "    if (valid && (FP) != 0u) kv = key_to_ord(kv, (DT), (DESC)); \\\n"
    "    KV_OUT = kv; \\\n"
    "    uint dig = (kv >> (SHIFT)) & 0xFFu; \\\n"
    "    uint eq = uint((simd_vote::vote_t)simd_ballot(valid)); \\\n"
    "    for (uint b = 0u; b < 8u; b++) { \\\n"
    "        uint bit = (dig >> b) & 1u; \\\n"
    "        uint bal = uint((simd_vote::vote_t)simd_ballot(bit != 0u)); \\\n"
    "        eq &= (bit ? bal : ~bal); \\\n"
    "    } \\\n"
    "    uint pre = popcount(eq & lt_mask); \\\n"
    "    ushort bc = valid ? (SGH)[sg * 256u + dig] : 0; \\\n"
    "    RV_OUT = bc + (ushort)pre; \\\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "    if (valid && pre == 0u) (SGH)[sg * 256u + dig] = bc + (ushort)popcount(eq); \\\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "} while (0)\n"
    "\n"
    "// 512-thread full 4096-key local-sort + coalesced scatter (KEYS)\n"
    "kernel void sort_scatter_4k_keys(device const uint *in_keys [[buffer(0)]],\n"
    "                                 device uint *out_keys [[buffer(1)]],\n"
    "                                 device const uint *th [[buffer(2)]],\n"
    "                                 device const uint *cs [[buffer(3)]],\n"
    "                                 constant gpu_sort_params &p [[buffer(4)]],\n"
    "                                 uint tid [[threadgroup_position_in_grid]],\n"
    "                                 uint lid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup ushort sg_hist[16u * 256u];\n"
    "    threadgroup ushort bin_off[256u];\n"
    "    threadgroup uint base_off[256u];\n"
    "    threadgroup uint smem_k[4096u];\n"
    "    threadgroup uint st[8];\n"
    "    for (uint i = 0u; i < 8u; i++) sg_hist[i * 512u + lid] = 0;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint sg = lid >> 5, ln = lid & 31u;\n"
    "    uint lt_mask = (1u << ln) - 1u;\n"
    "    uint tile_base = tid * 4096u;\n"
    "    uint sg_base = tile_base + sg * 256u;\n"
    "    uint k0, k1, k2, k3, k4, k5, k6, k7;\n"
    "    ushort r0, r1, r2, r3, r4, r5, r6, r7;\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 0u*32u + ln, k0, r0, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 1u*32u + ln, k1, r1, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 2u*32u + ln, k2, r2, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 3u*32u + ln, k3, r3, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 4u*32u + ln, k4, r4, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 5u*32u + ln, k5, r5, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 6u*32u + ln, k6, r6, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 7u*32u + ln, k7, r7, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid < 256u) {\n"
    "        ushort run = 0;\n"
    "        for (uint s = 0u; s < 16u; s++) { ushort c = sg_hist[s * 256u + lid]; sg_hist[s * 256u + lid] = run; run += c; }\n"
    "        uint sp = simd_prefix_exclusive_sum((uint)run);\n"
    "        if (ln == 31u) st[sg] = sp + (uint)run;\n"
    "        bin_off[lid] = (ushort)sp;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        uint x = (ln < 8u) ? st[ln] : 0u;\n"
    "        uint xp = simd_prefix_exclusive_sum(x);\n"
    "        if (ln < 8u) st[ln] = xp;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid < 256u) {\n"
    "        uint bo = st[sg] + (uint)bin_off[lid];\n"
    "        bin_off[lid] = (ushort)bo;\n"
    "        uint ch = tid / p.tiles_per_chunk;\n"
    "        base_off[lid] = cs[ch * 256u + lid] + th[tid * 256u + lid] - bo;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#define BM_PUT_K4(E, KV, RV) do { if (sg_base + (E)*32u + ln < p.n) { uint d = ((KV) >> p.shift) & 0xFFu; smem_k[(uint)bin_off[d] + (uint)sg_hist[sg*256u + d] + (uint)(RV)] = (KV); } } while (0)\n"
    "    BM_PUT_K4(0u, k0, r0); BM_PUT_K4(1u, k1, r1); BM_PUT_K4(2u, k2, r2); BM_PUT_K4(3u, k3, r3);\n"
    "    BM_PUT_K4(4u, k4, r4); BM_PUT_K4(5u, k5, r5); BM_PUT_K4(6u, k6, r6); BM_PUT_K4(7u, k7, r7);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint valid_n = min(4096u, p.n - tile_base);\n"
    "    for (uint e = 0u; e < 8u; e++) {\n"
    "        uint idx = e * 512u + lid;\n"
    "        if (idx < valid_n) {\n"
    "            uint kv = smem_k[idx];\n"
    "            uint dig = (kv >> p.shift) & 0xFFu;\n"
    "            out_keys[base_off[dig] + idx] = p.last_pass != 0u ? ord_to_key(kv, p.dtype, p.descending) : kv;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 256-thread 4x sub-tiled 8192-key scatter (KEYS, fastest for N <= 4M)\n"
    "kernel void sort_scatter_8k_keys(device const uint *in_keys [[buffer(0)]],\n"
    "                                 device uint *out_keys [[buffer(1)]],\n"
    "                                 device const uint *th [[buffer(2)]],\n"
    "                                 device const uint *cs [[buffer(3)]],\n"
    "                                 constant gpu_sort_params &p [[buffer(4)]],\n"
    "                                 uint tid [[threadgroup_position_in_grid]],\n"
    "                                 uint lid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup ushort sg_hist[8u * 256u];\n"
    "    threadgroup ushort bin_off[256u];\n"
    "    threadgroup uint g_off[256u];\n"
    "    threadgroup uint base_off[256u];\n"
    "    threadgroup uint smem_k[2048u];\n"
    "    threadgroup uint st[8];\n"
    "    uint ch = tid / p.tiles_per_chunk;\n"
    "    g_off[lid] = cs[ch * 256u + lid] + th[tid * 256u + lid];\n"
    "    uint sg = lid >> 5, ln = lid & 31u;\n"
    "    uint lt_mask = (1u << ln) - 1u;\n"
    "    uint tile_base = tid * 8192u;\n"
    "    for (uint sub = 0u; sub < 4u; sub++) {\n"
    "        uint sub_base = tile_base + sub * 2048u;\n"
    "        if (sub_base >= p.n) break;\n"
    "        for (uint i = 0u; i < 8u; i++) sg_hist[i * 256u + lid] = 0;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint sg_base = sub_base + sg * 256u;\n"
    "        uint k0, k1, k2, k3, k4, k5, k6, k7;\n"
    "        ushort r0, r1, r2, r3, r4, r5, r6, r7;\n"
    "        BM_BALLOT_STEP(in_keys, sg_base + 0u*32u + ln, k0, r0, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "        BM_BALLOT_STEP(in_keys, sg_base + 1u*32u + ln, k1, r1, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "        BM_BALLOT_STEP(in_keys, sg_base + 2u*32u + ln, k2, r2, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "        BM_BALLOT_STEP(in_keys, sg_base + 3u*32u + ln, k3, r3, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "        BM_BALLOT_STEP(in_keys, sg_base + 4u*32u + ln, k4, r4, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "        BM_BALLOT_STEP(in_keys, sg_base + 5u*32u + ln, k5, r5, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "        BM_BALLOT_STEP(in_keys, sg_base + 6u*32u + ln, k6, r6, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "        BM_BALLOT_STEP(in_keys, sg_base + 7u*32u + ln, k7, r7, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ushort run = 0;\n"
    "        for (uint s = 0u; s < 8u; s++) { ushort c = sg_hist[s * 256u + lid]; sg_hist[s * 256u + lid] = run; run += c; }\n"
    "        uint sp = simd_prefix_exclusive_sum((uint)run);\n"
    "        if (ln == 31u) st[sg] = sp + (uint)run;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) { uint x = (ln < 8u) ? st[ln] : 0u; uint xp = simd_prefix_exclusive_sum(x); if (ln < 8u) st[ln] = xp; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint bo = st[sg] + sp;\n"
    "        bin_off[lid] = (ushort)bo;\n"
    "        uint go = g_off[lid];\n"
    "        base_off[lid] = go - bo;\n"
    "        g_off[lid] = go + (uint)run;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        BM_PUT_K4(0u, k0, r0); BM_PUT_K4(1u, k1, r1); BM_PUT_K4(2u, k2, r2); BM_PUT_K4(3u, k3, r3);\n"
    "        BM_PUT_K4(4u, k4, r4); BM_PUT_K4(5u, k5, r5); BM_PUT_K4(6u, k6, r6); BM_PUT_K4(7u, k7, r7);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint valid_n = min(2048u, p.n - sub_base);\n"
    "        for (uint e = 0u; e < 8u; e++) {\n"
    "            uint idx = e * 256u + lid;\n"
    "            if (idx < valid_n) {\n"
    "                uint kv = smem_k[idx];\n"
    "                uint dig = (kv >> p.shift) & 0xFFu;\n"
    "                out_keys[base_off[dig] + idx] = p.last_pass != 0u ? ord_to_key(kv, p.dtype, p.descending) : kv;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 512-thread full 4096-key local-sort + coalesced scatter (KV & ARGSORT)\n"
    "// Reuses smem_buf[4096] for keys then vals (29.5 KiB total TG RAM).\n"
    "kernel void sort_scatter_4k_kv(device const uint *in_keys [[buffer(0)]],\n"
    "                               device uint *out_keys [[buffer(1)]],\n"
    "                               device const uint *in_vals [[buffer(2)]],\n"
    "                               device uint *out_vals [[buffer(3)]],\n"
    "                               device const uint *th [[buffer(4)]],\n"
    "                               device const uint *cs [[buffer(5)]],\n"
    "                               constant gpu_sort_params &p [[buffer(6)]],\n"
    "                               uint tid [[threadgroup_position_in_grid]],\n"
    "                               uint lid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup ushort sg_hist[16u * 256u];\n"
    "    threadgroup ushort bin_off[256u];\n"
    "    threadgroup uint base_off[256u];\n"
    "    threadgroup uint smem_buf[4096u];\n"
    "    threadgroup uchar smem_d[4096u];\n"
    "    threadgroup uint st[8];\n"
    "    for (uint i = 0u; i < 8u; i++) sg_hist[i * 512u + lid] = 0;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint sg = lid >> 5, ln = lid & 31u;\n"
    "    uint lt_mask = (1u << ln) - 1u;\n"
    "    uint tile_base = tid * 4096u;\n"
    "    uint sg_base = tile_base + sg * 256u;\n"
    "    uint k0, k1, k2, k3, k4, k5, k6, k7;\n"
    "    ushort r0, r1, r2, r3, r4, r5, r6, r7;\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 0u*32u + ln, k0, r0, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 1u*32u + ln, k1, r1, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 2u*32u + ln, k2, r2, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 3u*32u + ln, k3, r3, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 4u*32u + ln, k4, r4, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 5u*32u + ln, k5, r5, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 6u*32u + ln, k6, r6, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    BM_BALLOT_STEP(in_keys, sg_base + 7u*32u + ln, k7, r7, sg_hist, p.shift, p.first_pass, p.dtype, p.descending);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid < 256u) {\n"
    "        ushort run = 0;\n"
    "        for (uint s = 0u; s < 16u; s++) { ushort c = sg_hist[s * 256u + lid]; sg_hist[s * 256u + lid] = run; run += c; }\n"
    "        uint sp = simd_prefix_exclusive_sum((uint)run);\n"
    "        if (ln == 31u) st[sg] = sp + (uint)run;\n"
    "        bin_off[lid] = (ushort)sp;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) { uint x = (ln < 8u) ? st[ln] : 0u; uint xp = simd_prefix_exclusive_sum(x); if (ln < 8u) st[ln] = xp; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid < 256u) {\n"
    "        uint bo = st[sg] + (uint)bin_off[lid];\n"
    "        bin_off[lid] = (ushort)bo;\n"
    "        uint ch = tid / p.tiles_per_chunk;\n"
    "        base_off[lid] = cs[ch * 256u + lid] + th[tid * 256u + lid] - bo;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#define BM_PUT_KD(E, KV, RV) do { \\\n"
    "    if (sg_base + (E)*32u + ln < p.n) { \\\n"
    "        uint d = ((KV) >> p.shift) & 0xFFu; \\\n"
    "        ushort lp = (ushort)((uint)bin_off[d] + (uint)sg_hist[sg*256u + d] + (uint)(RV)); \\\n"
    "        RV = lp; \\\n"
    "        smem_buf[lp] = (KV); \\\n"
    "        smem_d[lp] = (uchar)d; \\\n"
    "    } \\\n"
    "} while (0)\n"
    "    BM_PUT_KD(0u, k0, r0); BM_PUT_KD(1u, k1, r1); BM_PUT_KD(2u, k2, r2); BM_PUT_KD(3u, k3, r3);\n"
    "    BM_PUT_KD(4u, k4, r4); BM_PUT_KD(5u, k5, r5); BM_PUT_KD(6u, k6, r6); BM_PUT_KD(7u, k7, r7);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint valid_n = min(4096u, p.n - tile_base);\n"
    "    if (p.last_pass == 0u || p.write_keys != 0u) {\n"
    "        for (uint e = 0u; e < 8u; e++) {\n"
    "            uint idx = e * 512u + lid;\n"
    "            if (idx < valid_n) {\n"
    "                uint kv = smem_buf[idx];\n"
    "                uint dig = smem_d[idx];\n"
    "                out_keys[base_off[dig] + idx] = p.last_pass != 0u ? ord_to_key(kv, p.dtype, p.descending) : kv;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#define BM_PUT_V(E, RV) do { \\\n"
    "    uint gi = sg_base + (E)*32u + ln; \\\n"
    "    if (gi < p.n) smem_buf[(RV)] = (p.first_pass != 0u && p.gen_idx != 0u) ? gi : in_vals[gi]; \\\n"
    "} while (0)\n"
    "    BM_PUT_V(0u, r0); BM_PUT_V(1u, r1); BM_PUT_V(2u, r2); BM_PUT_V(3u, r3);\n"
    "    BM_PUT_V(4u, r4); BM_PUT_V(5u, r5); BM_PUT_V(6u, r6); BM_PUT_V(7u, r7);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint e = 0u; e < 8u; e++) {\n"
    "        uint idx = e * 512u + lid;\n"
    "        if (idx < valid_n) {\n"
    "            uint dig = smem_d[idx];\n"
    "            out_vals[base_off[dig] + idx] = smem_buf[idx];\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char sort_metal_part3[] =
    "\n"
    "// --------------------------------------------------------------------\n"
    "// Single-TG Radix Sort (1 dispatch, zero DRAM scratch!) & MSB small buckets\n"
    "// --------------------------------------------------------------------\n"
    "kernel void sort_single_tg_keys(device const uint *in_keys [[buffer(0)]],\n"
    "                                device uint *out_keys [[buffer(1)]],\n"
    "                                constant gpu_single_params &p [[buffer(2)]],\n"
    "                                uint row [[threadgroup_position_in_grid]],\n"
    "                                uint lid [[thread_position_in_threadgroup]]) {\n"
    "    uint n = p.n;\n"
    "    device const uint *src = in_keys + (size_t)row * n;\n"
    "    device uint *dst = out_keys + (size_t)row * n;\n"
    "    threadgroup ushort sg_hist[16u * 256u];\n"
    "    threadgroup ushort bin_off[256u];\n"
    "    threadgroup uint smem_k[4096u];\n"
    "    threadgroup uint st[8];\n"
    "    for (uint e = 0u; e < 8u; e++) {\n"
    "        uint i = e * 512u + lid;\n"
    "        if (i < n) smem_k[i] = key_to_ord(src[i], p.dtype, p.descending);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint sg = lid >> 5, ln = lid & 31u, lt_mask = (1u << ln) - 1u;\n"
    "    uint sg_base = sg * 256u;\n"
    "    for (uint pass = 0u; pass < 4u; pass++) {\n"
    "        uint shift = pass * 8u;\n"
    "        for (uint i = 0u; i < 8u; i++) sg_hist[i * 512u + lid] = 0;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint k0, k1, k2, k3, k4, k5, k6, k7;\n"
    "        ushort r0, r1, r2, r3, r4, r5, r6, r7;\n"
    "#define BM_STG_STEP(E, KV, RV) do { \\\n"
    "    uint ii = sg_base + (E)*32u + ln; bool v = (ii < n); uint kv = v ? smem_k[ii] : 0u; KV = kv; \\\n"
    "    uint d = (kv >> shift) & 0xFFu; uint eq = uint((simd_vote::vote_t)simd_ballot(v)); \\\n"
    "    for (uint bb = 0u; bb < 8u; bb++) { uint bt = (d >> bb) & 1u; uint bl = uint((simd_vote::vote_t)simd_ballot(bt != 0u)); eq &= (bt ? bl : ~bl); } \\\n"
    "    uint pre = popcount(eq & lt_mask); ushort bc = v ? sg_hist[sg*256u + d] : 0; RV = bc + (ushort)pre; \\\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "    if (v && pre == 0u) sg_hist[sg*256u + d] = bc + (ushort)popcount(eq); \\\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "} while (0)\n"
    "        BM_STG_STEP(0u, k0, r0); BM_STG_STEP(1u, k1, r1); BM_STG_STEP(2u, k2, r2); BM_STG_STEP(3u, k3, r3);\n"
    "        BM_STG_STEP(4u, k4, r4); BM_STG_STEP(5u, k5, r5); BM_STG_STEP(6u, k6, r6); BM_STG_STEP(7u, k7, r7);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid < 256u) {\n"
    "            ushort run = 0;\n"
    "            for (uint s = 0u; s < 16u; s++) { ushort c = sg_hist[s*256u + lid]; sg_hist[s*256u + lid] = run; run += c; }\n"
    "            uint sp = simd_prefix_exclusive_sum((uint)run);\n"
    "            if (ln == 31u) st[sg] = sp + (uint)run;\n"
    "            bin_off[lid] = (ushort)sp;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) { uint x = (ln < 8u) ? st[ln] : 0u; uint xp = simd_prefix_exclusive_sum(x); if (ln < 8u) st[ln] = xp; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid < 256u) bin_off[lid] = (ushort)(st[sg] + (uint)bin_off[lid]);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#define BM_STG_PUT(E, KV, RV) do { uint ii = sg_base + (E)*32u + ln; if (ii < n) { uint d = ((KV) >> shift) & 0xFFu; smem_k[(uint)bin_off[d] + (uint)sg_hist[sg*256u + d] + (uint)(RV)] = (KV); } } while (0)\n"
    "        BM_STG_PUT(0u, k0, r0); BM_STG_PUT(1u, k1, r1); BM_STG_PUT(2u, k2, r2); BM_STG_PUT(3u, k3, r3);\n"
    "        BM_STG_PUT(4u, k4, r4); BM_STG_PUT(5u, k5, r5); BM_STG_PUT(6u, k6, r6); BM_STG_PUT(7u, k7, r7);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint e = 0u; e < 8u; e++) {\n"
    "        uint i = e * 512u + lid;\n"
    "        if (i < n) dst[i] = ord_to_key(smem_k[i], p.dtype, p.descending);\n"
    "    }\n"
    "}\n"
    "\n"
    "// 256-thread single-TG KV/ARGSORT for n <= 2048 (20.5 KiB TG RAM)\n"
    "kernel void sort_single_tg_kv(device const uint *in_keys [[buffer(0)]],\n"
    "                              device uint *out_keys [[buffer(1)]],\n"
    "                              device const uint *in_vals [[buffer(2)]],\n"
    "                              device uint *out_vals [[buffer(3)]],\n"
    "                              constant gpu_single_params &p [[buffer(4)]],\n"
    "                              uint row [[threadgroup_position_in_grid]],\n"
    "                              uint lid [[thread_position_in_threadgroup]]) {\n"
    "    uint n = p.n;\n"
    "    device const uint *sk = in_keys + (size_t)row * n;\n"
    "    device const uint *sv = (in_vals != nullptr) ? (in_vals + (size_t)row * n) : nullptr;\n"
    "    device uint *dk = (out_keys != nullptr) ? (out_keys + (size_t)row * n) : nullptr;\n"
    "    device uint *dv = out_vals + (size_t)row * n;\n"
    "    threadgroup ushort sg_hist[8u * 256u];\n"
    "    threadgroup ushort bin_off[256u];\n"
    "    threadgroup uint smem_k[2048u];\n"
    "    threadgroup uint smem_v[2048u];\n"
    "    threadgroup uint st[8];\n"
    "    for (uint e = 0u; e < 8u; e++) {\n"
    "        uint i = e * 256u + lid;\n"
    "        if (i < n) {\n"
    "            smem_k[i] = key_to_ord(sk[i], p.dtype, p.descending);\n"
    "            smem_v[i] = (p.gen_idx != 0u) ? i : sv[i];\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint sg = lid >> 5, ln = lid & 31u, lt_mask = (1u << ln) - 1u;\n"
    "    uint sg_base = sg * 256u;\n"
    "    for (uint pass = 0u; pass < 4u; pass++) {\n"
    "        uint shift = pass * 8u;\n"
    "        for (uint i = 0u; i < 8u; i++) sg_hist[i * 256u + lid] = 0;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint k0, k1, k2, k3, k4, k5, k6, k7;\n"
    "        uint v0, v1, v2, v3, v4, v5, v6, v7;\n"
    "        ushort r0, r1, r2, r3, r4, r5, r6, r7;\n"
    "#define BM_STG_KVSTEP(E, KV, VV, RV) do { \\\n"
    "    uint ii = sg_base + (E)*32u + ln; bool v = (ii < n); \\\n"
    "    uint kv = v ? smem_k[ii] : 0u; KV = kv; VV = v ? smem_v[ii] : 0u; \\\n"
    "    uint d = (kv >> shift) & 0xFFu; uint eq = uint((simd_vote::vote_t)simd_ballot(v)); \\\n"
    "    for (uint bb = 0u; bb < 8u; bb++) { uint bt = (d >> bb) & 1u; uint bl = uint((simd_vote::vote_t)simd_ballot(bt != 0u)); eq &= (bt ? bl : ~bl); } \\\n"
    "    uint pre = popcount(eq & lt_mask); ushort bc = v ? sg_hist[sg*256u + d] : 0; RV = bc + (ushort)pre; \\\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "    if (v && pre == 0u) sg_hist[sg*256u + d] = bc + (ushort)popcount(eq); \\\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup); \\\n"
    "} while (0)\n"
    "        BM_STG_KVSTEP(0u, k0, v0, r0); BM_STG_KVSTEP(1u, k1, v1, r1); BM_STG_KVSTEP(2u, k2, v2, r2); BM_STG_KVSTEP(3u, k3, v3, r3);\n"
    "        BM_STG_KVSTEP(4u, k4, v4, r4); BM_STG_KVSTEP(5u, k5, v5, r5); BM_STG_KVSTEP(6u, k6, v6, r6); BM_STG_KVSTEP(7u, k7, v7, r7);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ushort run = 0;\n"
    "        for (uint s = 0u; s < 8u; s++) { ushort c = sg_hist[s*256u + lid]; sg_hist[s*256u + lid] = run; run += c; }\n"
    "        uint sp = simd_prefix_exclusive_sum((uint)run);\n"
    "        if (ln == 31u) st[sg] = sp + (uint)run;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) { uint x = (ln < 8u) ? st[ln] : 0u; uint xp = simd_prefix_exclusive_sum(x); if (ln < 8u) st[ln] = xp; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        bin_off[lid] = (ushort)(st[sg] + sp);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#define BM_STG_KVPUT(E, KV, VV, RV) do { uint ii = sg_base + (E)*32u + ln; if (ii < n) { uint d = ((KV) >> shift) & 0xFFu; uint lp = (uint)bin_off[d] + (uint)sg_hist[sg*256u + d] + (uint)(RV); smem_k[lp] = (KV); smem_v[lp] = (VV); } } while (0)\n"
    "        BM_STG_KVPUT(0u, k0, v0, r0); BM_STG_KVPUT(1u, k1, v1, r1); BM_STG_KVPUT(2u, k2, v2, r2); BM_STG_KVPUT(3u, k3, v3, r3);\n"
    "        BM_STG_KVPUT(4u, k4, v4, r4); BM_STG_KVPUT(5u, k5, v5, r5); BM_STG_KVPUT(6u, k6, v6, r6); BM_STG_KVPUT(7u, k7, v7, r7);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint e = 0u; e < 8u; e++) {\n"
    "        uint i = e * 256u + lid;\n"
    "        if (i < n) {\n"
    "            if (p.write_keys != 0u && dk != nullptr) dk[i] = ord_to_key(smem_k[i], p.dtype, p.descending);\n"
    "            dv[i] = smem_v[i];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Single-TG 24-bit (3-pass) bucket sorter for MSB-256 hetero small buckets\n"
    "kernel void sort_msb24_small_keys(device const uint *in_keys [[buffer(0)]],\n"
    "                                  device uint *out_keys [[buffer(1)]],\n"
    "                                  device const uint *boff [[buffer(2)]],\n"
    "                                  device const uint *blist [[buffer(3)]],\n"
    "                                  constant gpu_single_params &p [[buffer(4)]],\n"
    "                                  uint gid [[threadgroup_position_in_grid]],\n"
    "                                  uint lid [[thread_position_in_threadgroup]]) {\n"
    "    uint b = blist[gid];\n"
    "    uint start = boff[b], n = boff[b + 1u] - start;\n"
    "    if (n == 0u) return;\n"
    "    device const uint *src = in_keys + start;\n"
    "    device uint *dst = out_keys + start;\n"
    "    threadgroup ushort sg_hist[16u * 256u];\n"
    "    threadgroup ushort bin_off[256u];\n"
    "    threadgroup uint smem_k[4096u];\n"
    "    threadgroup uint st[8];\n"
    "    for (uint e = 0u; e < 8u; e++) { uint i = e * 512u + lid; if (i < n) smem_k[i] = src[i]; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint sg = lid >> 5, ln = lid & 31u, lt_mask = (1u << ln) - 1u;\n"
    "    uint sg_base = sg * 256u;\n"
    "    for (uint pass = 0u; pass < 3u; pass++) {\n"
    "        uint shift = pass * 8u;\n"
    "        for (uint i = 0u; i < 8u; i++) sg_hist[i * 512u + lid] = 0;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint k0, k1, k2, k3, k4, k5, k6, k7;\n"
    "        ushort r0, r1, r2, r3, r4, r5, r6, r7;\n"
    "        BM_STG_STEP(0u, k0, r0); BM_STG_STEP(1u, k1, r1); BM_STG_STEP(2u, k2, r2); BM_STG_STEP(3u, k3, r3);\n"
    "        BM_STG_STEP(4u, k4, r4); BM_STG_STEP(5u, k5, r5); BM_STG_STEP(6u, k6, r6); BM_STG_STEP(7u, k7, r7);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid < 256u) {\n"
    "            ushort run = 0;\n"
    "            for (uint s = 0u; s < 16u; s++) { ushort c = sg_hist[s*256u + lid]; sg_hist[s*256u + lid] = run; run += c; }\n"
    "            uint sp = simd_prefix_exclusive_sum((uint)run);\n"
    "            if (ln == 31u) st[sg] = sp + (uint)run;\n"
    "            bin_off[lid] = (ushort)sp;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) { uint x = (ln < 8u) ? st[ln] : 0u; uint xp = simd_prefix_exclusive_sum(x); if (ln < 8u) st[ln] = xp; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid < 256u) bin_off[lid] = (ushort)(st[sg] + (uint)bin_off[lid]);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        BM_STG_PUT(0u, k0, r0); BM_STG_PUT(1u, k1, r1); BM_STG_PUT(2u, k2, r2); BM_STG_PUT(3u, k3, r3);\n"
    "        BM_STG_PUT(4u, k4, r4); BM_STG_PUT(5u, k5, r5); BM_STG_PUT(6u, k6, r6); BM_STG_PUT(7u, k7, r7);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint e = 0u; e < 8u; e++) { uint i = e * 512u + lid; if (i < n) dst[i] = ord_to_key(smem_k[i], p.dtype, p.descending); }\n"
    "}\n"
    "\n"
    "kernel void sort_msb24_small_kv(device const uint *in_keys [[buffer(0)]],\n"
    "                                device uint *out_keys [[buffer(1)]],\n"
    "                                device const uint *in_vals [[buffer(2)]],\n"
    "                                device uint *out_vals [[buffer(3)]],\n"
    "                                device const uint *boff [[buffer(4)]],\n"
    "                                device const uint *blist [[buffer(5)]],\n"
    "                                constant gpu_single_params &p [[buffer(6)]],\n"
    "                                uint gid [[threadgroup_position_in_grid]],\n"
    "                                uint lid [[thread_position_in_threadgroup]]) {\n"
    "    uint b = blist[gid];\n"
    "    uint start = boff[b], n = boff[b + 1u] - start;\n"
    "    if (n == 0u) return;\n"
    "    device const uint *sk = in_keys + start;\n"
    "    device const uint *sv = in_vals + start;\n"
    "    device uint *dk = (out_keys != nullptr) ? (out_keys + start) : nullptr;\n"
    "    device uint *dv = out_vals + start;\n"
    "    threadgroup ushort sg_hist[8u * 256u];\n"
    "    threadgroup ushort bin_off[256u];\n"
    "    threadgroup uint smem_k[2048u];\n"
    "    threadgroup uint smem_v[2048u];\n"
    "    threadgroup uint st[8];\n"
    "    for (uint e = 0u; e < 8u; e++) { uint i = e * 256u + lid; if (i < n) { smem_k[i] = sk[i]; smem_v[i] = sv[i]; } }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint sg = lid >> 5, ln = lid & 31u, lt_mask = (1u << ln) - 1u;\n"
    "    uint sg_base = sg * 256u;\n"
    "    for (uint pass = 0u; pass < 3u; pass++) {\n"
    "        uint shift = pass * 8u;\n"
    "        for (uint i = 0u; i < 8u; i++) sg_hist[i * 256u + lid] = 0;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint k0, k1, k2, k3, k4, k5, k6, k7;\n"
    "        uint v0, v1, v2, v3, v4, v5, v6, v7;\n"
    "        ushort r0, r1, r2, r3, r4, r5, r6, r7;\n"
    "        BM_STG_KVSTEP(0u, k0, v0, r0); BM_STG_KVSTEP(1u, k1, v1, r1); BM_STG_KVSTEP(2u, k2, v2, r2); BM_STG_KVSTEP(3u, k3, v3, r3);\n"
    "        BM_STG_KVSTEP(4u, k4, v4, r4); BM_STG_KVSTEP(5u, k5, v5, r5); BM_STG_KVSTEP(6u, k6, v6, r6); BM_STG_KVSTEP(7u, k7, v7, r7);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        ushort run = 0;\n"
    "        for (uint s = 0u; s < 8u; s++) { ushort c = sg_hist[s*256u + lid]; sg_hist[s*256u + lid] = run; run += c; }\n"
    "        uint sp = simd_prefix_exclusive_sum((uint)run);\n"
    "        if (ln == 31u) st[sg] = sp + (uint)run;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) { uint x = (ln < 8u) ? st[ln] : 0u; uint xp = simd_prefix_exclusive_sum(x); if (ln < 8u) st[ln] = xp; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        bin_off[lid] = (ushort)(st[sg] + sp);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        BM_STG_KVPUT(0u, k0, v0, r0); BM_STG_KVPUT(1u, k1, v1, r1); BM_STG_KVPUT(2u, k2, v2, r2); BM_STG_KVPUT(3u, k3, v3, r3);\n"
    "        BM_STG_KVPUT(4u, k4, v4, r4); BM_STG_KVPUT(5u, k5, v5, r5); BM_STG_KVPUT(6u, k6, v6, r6); BM_STG_KVPUT(7u, k7, v7, r7);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint e = 0u; e < 8u; e++) {\n"
    "        uint i = e * 256u + lid;\n"
    "        if (i < n) {\n"
    "            if (p.write_keys != 0u && dk != nullptr) dk[i] = ord_to_key(smem_k[i], p.dtype, p.descending);\n"
    "            dv[i] = smem_v[i];\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char sort_metal_part4[] =
    "\n"
    "// --------------------------------------------------------------------\n"
    "// Prefix Scan: Single-TG (n <= 4096) & SLC-Waved Coalesced (U32/I32/F32)\n"
    "// --------------------------------------------------------------------\n"
    "template<typename T, typename T4>\n"
    "static inline void scan_single_tg_impl(device const T *in, device T *out,\n"
    "                                       threadgroup T4 *sm, threadgroup T *st,\n"
    "                                       constant gpu_scan_batch_params &p,\n"
    "                                       uint row, uint lid) {\n"
    "    uint n = p.n;\n"
    "    device const T *src = in + (size_t)row * n;\n"
    "    device T *dst = out + (size_t)row * n;\n"
    "    for (uint v = 0u; v < 4u; v++) {\n"
    "        uint idx4 = v * 256u + lid;\n"
    "        uint gi = idx4 * 4u;\n"
    "        sm[idx4] = T4(gi < n ? src[gi] : T(0),\n"
    "                      gi + 1u < n ? src[gi + 1u] : T(0),\n"
    "                      gi + 2u < n ? src[gi + 2u] : T(0),\n"
    "                      gi + 3u < n ? src[gi + 3u] : T(0));\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    T4 a0 = sm[lid * 4u + 0u], a1 = sm[lid * 4u + 1u];\n"
    "    T4 a2 = sm[lid * 4u + 2u], a3 = sm[lid * 4u + 3u];\n"
    "    T4 o0, o1, o2, o3;\n"
    "    T sum;\n"
    "    if (p.exclusive == 0u) {\n"
    "        a0.y += a0.x; a0.z += a0.y; a0.w += a0.z;\n"
    "        a1.x += a0.w; a1.y += a1.x; a1.z += a1.y; a1.w += a1.z;\n"
    "        a2.x += a1.w; a2.y += a2.x; a2.z += a2.y; a2.w += a2.z;\n"
    "        a3.x += a2.w; a3.y += a3.x; a3.z += a3.y; a3.w += a3.z;\n"
    "        o0 = a0; o1 = a1; o2 = a2; o3 = a3; sum = a3.w;\n"
    "    } else {\n"
    "        T s = T(0);\n"
    "        o0.x = s; s += a0.x; o0.y = s; s += a0.y; o0.z = s; s += a0.z; o0.w = s; s += a0.w;\n"
    "        o1.x = s; s += a1.x; o1.y = s; s += a1.y; o1.z = s; s += a1.z; o1.w = s; s += a1.w;\n"
    "        o2.x = s; s += a2.x; o2.y = s; s += a2.y; o2.z = s; s += a2.z; o2.w = s; s += a2.w;\n"
    "        o3.x = s; s += a3.x; o3.y = s; s += a3.y; o3.z = s; s += a3.z; o3.w = s; s += a3.w;\n"
    "        sum = s;\n"
    "    }\n"
    "    uint sg = lid >> 5, ln = lid & 31u;\n"
    "    T sg_pre = simd_prefix_exclusive_sum(sum);\n"
    "    if (ln == 31u) st[sg] = sg_pre + sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        T x = (ln < 8u) ? st[ln] : T(0);\n"
    "        T xp = simd_prefix_exclusive_sum(x);\n"
    "        if (ln < 8u) st[ln] = xp;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    T pref = st[sg] + sg_pre;\n"
    "    sm[lid * 4u + 0u] = o0 + pref;\n"
    "    sm[lid * 4u + 1u] = o1 + pref;\n"
    "    sm[lid * 4u + 2u] = o2 + pref;\n"
    "    sm[lid * 4u + 3u] = o3 + pref;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint v = 0u; v < 4u; v++) {\n"
    "        uint idx4 = v * 256u + lid;\n"
    "        T4 x = sm[idx4];\n"
    "        uint gi = idx4 * 4u;\n"
    "        if (gi < n) dst[gi] = x.x;\n"
    "        if (gi + 1u < n) dst[gi + 1u] = x.y;\n"
    "        if (gi + 2u < n) dst[gi + 2u] = x.z;\n"
    "        if (gi + 3u < n) dst[gi + 3u] = x.w;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void scan_single_u32(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]],\n"
    "                            constant gpu_scan_batch_params &p [[buffer(2)]],\n"
    "                            uint row [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup uint4 sm[1024]; threadgroup uint st[8];\n"
    "    scan_single_tg_impl<uint, uint4>(in, out, sm, st, p, row, lid);\n"
    "}\n"
    "kernel void scan_single_f32(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],\n"
    "                            constant gpu_scan_batch_params &p [[buffer(2)]],\n"
    "                            uint row [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float4 sm[1024]; threadgroup float st[8];\n"
    "    scan_single_tg_impl<float, float4>(in, out, sm, st, p, row, lid);\n"
    "}\n"
    "\n"
    "template<typename T, typename T4>\n"
    "static inline void scan_red_impl(device const T *in, device T *bs, threadgroup T *st,\n"
    "                                 constant gpu_scan_params &p, uint tid, uint lid) {\n"
    "    uint base = tid * 4096u;\n"
    "    T acc = T(0);\n"
    "    if (p.in_aligned16 != 0u && base + 4096u <= p.n) {\n"
    "        device const T4 *in4 = (device const T4 *)(in + base);\n"
    "        T4 s0 = in4[lid] + in4[256u + lid];\n"
    "        T4 s1 = in4[512u + lid] + in4[768u + lid];\n"
    "        T4 s = s0 + s1;\n"
    "        acc = (s.x + s.y) + (s.z + s.w);\n"
    "    } else {\n"
    "        for (uint i = base + lid; i < min(base + 4096u, p.n); i += 256u) acc += in[i];\n"
    "    }\n"
    "    uint sg = lid >> 5, ln = lid & 31u;\n"
    "    T sgs = simd_sum(acc);\n"
    "    if (ln == 0u) st[sg] = sgs;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        T x = (ln < 8u) ? st[ln] : T(0);\n"
    "        T tot = simd_sum(x);\n"
    "        if (ln == 0u) bs[tid] = tot;\n"
    "    }\n"
    "}\n"
    "\n"
    "template<typename T, typename T4>\n"
    "static inline void scan_dn_impl(device const T *in, device T *out, device const T *boff,\n"
    "                                threadgroup T4 *sm, threadgroup T *st,\n"
    "                                constant gpu_scan_params &p, uint tid, uint lid) {\n"
    "    uint base = tid * 4096u;\n"
    "    bool full = (base + 4096u <= p.n);\n"
    "    if (full && p.in_aligned16 != 0u) {\n"
    "        device const T4 *in4 = (device const T4 *)(in + base);\n"
    "        sm[lid] = in4[lid]; sm[256u + lid] = in4[256u + lid];\n"
    "        sm[512u + lid] = in4[512u + lid]; sm[768u + lid] = in4[768u + lid];\n"
    "    } else {\n"
    "        for (uint v = 0u; v < 4u; v++) {\n"
    "            uint idx4 = v * 256u + lid;\n"
    "            uint gi = base + idx4 * 4u;\n"
    "            sm[idx4] = T4(gi < p.n ? in[gi] : T(0),\n"
    "                          gi + 1u < p.n ? in[gi + 1u] : T(0),\n"
    "                          gi + 2u < p.n ? in[gi + 2u] : T(0),\n"
    "                          gi + 3u < p.n ? in[gi + 3u] : T(0));\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    T4 a0 = sm[lid * 4u + 0u], a1 = sm[lid * 4u + 1u];\n"
    "    T4 a2 = sm[lid * 4u + 2u], a3 = sm[lid * 4u + 3u];\n"
    "    T4 o0, o1, o2, o3;\n"
    "    T sum;\n"
    "    if (p.exclusive == 0u) {\n"
    "        a0.y += a0.x; a0.z += a0.y; a0.w += a0.z;\n"
    "        a1.x += a0.w; a1.y += a1.x; a1.z += a1.y; a1.w += a1.z;\n"
    "        a2.x += a1.w; a2.y += a2.x; a2.z += a2.y; a2.w += a2.z;\n"
    "        a3.x += a2.w; a3.y += a3.x; a3.z += a3.y; a3.w += a3.z;\n"
    "        o0 = a0; o1 = a1; o2 = a2; o3 = a3; sum = a3.w;\n"
    "    } else {\n"
    "        T s = T(0);\n"
    "        o0.x = s; s += a0.x; o0.y = s; s += a0.y; o0.z = s; s += a0.z; o0.w = s; s += a0.w;\n"
    "        o1.x = s; s += a1.x; o1.y = s; s += a1.y; o1.z = s; s += a1.z; o1.w = s; s += a1.w;\n"
    "        o2.x = s; s += a2.x; o2.y = s; s += a2.y; o2.z = s; s += a2.z; o2.w = s; s += a2.w;\n"
    "        o3.x = s; s += a3.x; o3.y = s; s += a3.y; o3.z = s; s += a3.z; o3.w = s; s += a3.w;\n"
    "        sum = s;\n"
    "    }\n"
    "    uint sg = lid >> 5, ln = lid & 31u;\n"
    "    T sg_pre = simd_prefix_exclusive_sum(sum);\n"
    "    if (ln == 31u) st[sg] = sg_pre + sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        T x = (ln < 8u) ? st[ln] : T(0);\n"
    "        T xp = simd_prefix_exclusive_sum(x);\n"
    "        if (ln < 8u) st[ln] = xp;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    T pref = boff[tid] + st[sg] + sg_pre;\n"
    "    sm[lid * 4u + 0u] = o0 + pref;\n"
    "    sm[lid * 4u + 1u] = o1 + pref;\n"
    "    sm[lid * 4u + 2u] = o2 + pref;\n"
    "    sm[lid * 4u + 3u] = o3 + pref;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (full && p.out_aligned16 != 0u) {\n"
    "        device T4 *out4 = (device T4 *)(out + base);\n"
    "        out4[lid] = sm[lid]; out4[256u + lid] = sm[256u + lid];\n"
    "        out4[512u + lid] = sm[512u + lid]; out4[768u + lid] = sm[768u + lid];\n"
    "    } else {\n"
    "        for (uint v = 0u; v < 4u; v++) {\n"
    "            uint idx4 = v * 256u + lid;\n"
    "            T4 x = sm[idx4];\n"
    "            uint gi = base + idx4 * 4u;\n"
    "            if (gi < p.n) out[gi] = x.x;\n"
    "            if (gi + 1u < p.n) out[gi + 1u] = x.y;\n"
    "            if (gi + 2u < p.n) out[gi + 2u] = x.z;\n"
    "            if (gi + 3u < p.n) out[gi + 3u] = x.w;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "template<typename T>\n"
    "static inline void scan_carry_impl(device T *a, device T *carry,\n"
    "                                   threadgroup T *st, threadgroup T &base_c,\n"
    "                                   uint n, uint reset, uint lid) {\n"
    "    uint off = lid * 16u;\n"
    "    T v[16];\n"
    "    T sum = T(0);\n"
    "    for (uint i = 0u; i < 16u; i++) { T x = (off + i < n) ? a[off + i] : T(0); v[i] = sum; sum += x; }\n"
    "    uint sg = lid >> 5, ln = lid & 31u;\n"
    "    T sg_pre = simd_prefix_exclusive_sum(sum);\n"
    "    if (lid == 0u) base_c = (reset != 0u) ? T(0) : carry[0];\n"
    "    if (ln == 31u) st[sg] = sg_pre + sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        T x = (ln < 8u) ? st[ln] : T(0);\n"
    "        T xp = simd_prefix_exclusive_sum(x);\n"
    "        if (ln < 8u) st[ln] = xp;\n"
    "        if (ln == 7u) carry[0] = base_c + xp + x;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    T pref = base_c + st[sg] + sg_pre;\n"
    "    for (uint i = 0u; i < 16u; i++) if (off + i < n) a[off + i] = pref + v[i];\n"
    "}\n"
    "\n"
    "kernel void scan_red_u32(device const uint *in [[buffer(0)]], device uint *bs [[buffer(1)]], constant gpu_scan_params &p [[buffer(2)]], uint tid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) { threadgroup uint st[8]; scan_red_impl<uint, uint4>(in, bs, st, p, tid, lid); }\n"
    "kernel void scan_red_f32(device const float *in [[buffer(0)]], device float *bs [[buffer(1)]], constant gpu_scan_params &p [[buffer(2)]], uint tid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) { threadgroup float st[8]; scan_red_impl<float, float4>(in, bs, st, p, tid, lid); }\n"
    "kernel void scan_dn_u32(device const uint *in [[buffer(0)]], device uint *out [[buffer(1)]], device const uint *bo [[buffer(2)]], constant gpu_scan_params &p [[buffer(3)]], uint tid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) { threadgroup uint4 sm[1024]; threadgroup uint st[8]; scan_dn_impl<uint, uint4>(in, out, bo, sm, st, p, tid, lid); }\n"
    "kernel void scan_dn_f32(device const float *in [[buffer(0)]], device float *out [[buffer(1)]], device const float *bo [[buffer(2)]], constant gpu_scan_params &p [[buffer(3)]], uint tid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) { threadgroup float4 sm[1024]; threadgroup float st[8]; scan_dn_impl<float, float4>(in, out, bo, sm, st, p, tid, lid); }\n"
    "kernel void scan_carry_u32(device uint *a [[buffer(0)]], device uint *carry [[buffer(1)]], constant uint &n [[buffer(2)]], constant uint &reset [[buffer(3)]], uint lid [[thread_position_in_threadgroup]]) { threadgroup uint st[8]; threadgroup uint bc; scan_carry_impl<uint>(a, carry, st, bc, n, reset, lid); }\n"
    "kernel void scan_carry_f32(device float *a [[buffer(0)]], device float *carry [[buffer(1)]], constant uint &n [[buffer(2)]], constant uint &reset [[buffer(3)]], uint lid [[thread_position_in_threadgroup]]) { threadgroup float st[8]; threadgroup float bc; scan_carry_impl<float>(a, carry, st, bc, n, reset, lid); }\n";

static const char sort_metal_part5[] =
    "\n"
    "// --------------------------------------------------------------------\n"
    "// Exact Batched Top-K (atomic-compaction threshold-rejecting bitonic)\n"
    "// --------------------------------------------------------------------\n"
    "static inline void bitonic_sort_tg(threadgroup uint *kk, threadgroup uint *ii, uint P, uint lid) {\n"
    "    for (uint sz = 2u; sz <= P; sz <<= 1) {\n"
    "        for (uint st = sz >> 1; st > 0u; st >>= 1) {\n"
    "            if (lid < (P >> 1)) {\n"
    "                uint pos = ((lid & ~(st - 1u)) << 1) | (lid & (st - 1u));\n"
    "                uint partner = pos ^ st;\n"
    "                bool dir = ((pos & sz) == 0u);\n"
    "                uint ka = kk[pos], ia = ii[pos], kb = kk[partner], ib = ii[partner];\n"
    "                if (dir ? pair_lt(kb, ib, ka, ia) : pair_lt(ka, ia, kb, ib)) {\n"
    "                    kk[pos] = kb; ii[pos] = ib;\n"
    "                    kk[partner] = ka; ii[partner] = ia;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void bitonic_merge_top(threadgroup uint *tk, threadgroup uint *ti,\n"
    "                                     threadgroup uint *ck, threadgroup uint *ci,\n"
    "                                     uint P, uint lid) {\n"
    "    bitonic_sort_tg(ck, ci, P, lid);\n"
    "    if (lid < P) {\n"
    "        uint ka = tk[lid], ia = ti[lid], kb = ck[P - 1u - lid], ib = ci[P - 1u - lid];\n"
    "        if (pair_lt(kb, ib, ka, ia)) { tk[lid] = kb; ti[lid] = ib; }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint st = P >> 1; st > 0u; st >>= 1) {\n"
    "        if (lid < (P >> 1)) {\n"
    "            uint pos = ((lid & ~(st - 1u)) << 1) | (lid & (st - 1u));\n"
    "            uint partner = pos ^ st;\n"
    "            uint ka = tk[pos], ia = ti[pos], kb = tk[partner], ib = ti[partner];\n"
    "            if (pair_lt(kb, ib, ka, ia)) {\n"
    "                tk[pos] = kb; ti[pos] = ib;\n"
    "                tk[partner] = ka; ti[partner] = ia;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void topk_stage1(device const uint *in_keys [[buffer(0)]],\n"
    "                        device uint *part_k [[buffer(1)]],\n"
    "                        device uint *part_i [[buffer(2)]],\n"
    "                        constant gpu_topk_params &p [[buffer(3)]],\n"
    "                        uint2 gid [[threadgroup_position_in_grid]],\n"
    "                        uint2 lid2 [[thread_position_in_threadgroup]]) {\n"
    "    uint lid = lid2.x, sp = gid.x, row = gid.y;\n"
    "    uint start = sp * p.chunk_sz;\n"
    "    uint end = min(start + p.chunk_sz, p.n);\n"
    "    uint P = p.p, K = p.k;\n"
    "    device const uint *row_in = in_keys + (size_t)row * p.n;\n"
    "\n"
    "    if (K == 1u) {\n"
    "        uint bk = 0xFFFFFFFFu, bi = 0xFFFFFFFFu, base = start;\n"
    "        if (p.row_aligned16 != 0u) {\n"
    "            while (base + 1024u <= end) {\n"
    "                device const uint4 *r4 = (device const uint4 *)(row_in + base);\n"
    "                uint4 v = r4[lid];\n"
    "                uint idx = base + lid * 4u;\n"
    "                uint k0 = key_to_ord(v.x, p.dtype, p.descending);\n"
    "                uint k1 = key_to_ord(v.y, p.dtype, p.descending);\n"
    "                uint k2 = key_to_ord(v.z, p.dtype, p.descending);\n"
    "                uint k3 = key_to_ord(v.w, p.dtype, p.descending);\n"
    "                if (pair_lt(k0, idx + 0u, bk, bi)) { bk = k0; bi = idx + 0u; }\n"
    "                if (pair_lt(k1, idx + 1u, bk, bi)) { bk = k1; bi = idx + 1u; }\n"
    "                if (pair_lt(k2, idx + 2u, bk, bi)) { bk = k2; bi = idx + 2u; }\n"
    "                if (pair_lt(k3, idx + 3u, bk, bi)) { bk = k3; bi = idx + 3u; }\n"
    "                base += 1024u;\n"
    "            }\n"
    "        }\n"
    "        for (uint i = base + lid; i < end; i += 256u) {\n"
    "            uint kv = key_to_ord(row_in[i], p.dtype, p.descending);\n"
    "            if (pair_lt(kv, i, bk, bi)) { bk = kv; bi = i; }\n"
    "        }\n"
    "        threadgroup uint rk[8], ri[8];\n"
    "        uint sg = lid >> 5, ln = lid & 31u;\n"
    "        uint mk = simd_min(bk);\n"
    "        uint mi = simd_min(bk == mk ? bi : 0xFFFFFFFFu);\n"
    "        if (ln == 0u) { rk[sg] = mk; ri[sg] = mi; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            uint xk = (ln < 8u) ? rk[ln] : 0xFFFFFFFFu;\n"
    "            uint xi = (ln < 8u) ? ri[ln] : 0xFFFFFFFFu;\n"
    "            uint fk = simd_min(xk);\n"
    "            uint fi = simd_min(xk == fk ? xi : 0xFFFFFFFFu);\n"
    "            if (ln == 0u) {\n"
    "                size_t o = (size_t)row * p.splits + sp;\n"
    "                part_k[o] = (p.splits == 1u) ? ord_to_key(fk, p.dtype, p.descending) : fk;\n"
    "                part_i[o] = fi;\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "\n"
    "    threadgroup uint tk[256], ti[256], ck[256], ci[256];\n"
    "    threadgroup atomic_uint cand_n;\n"
    "    threadgroup uint g_th_k, g_th_i;\n"
    "    uint init_idx = start + lid;\n"
    "    ck[lid] = (init_idx < end) ? key_to_ord(row_in[init_idx], p.dtype, p.descending) : 0xFFFFFFFFu;\n"
    "    ci[lid] = (init_idx < end) ? init_idx : 0xFFFFFFFFu;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    bitonic_sort_tg(ck, ci, 256u, lid);\n"
    "    if (lid < P) {\n"
    "        tk[lid] = (lid < K) ? ck[lid] : 0xFFFFFFFFu;\n"
    "        ti[lid] = (lid < K) ? ci[lid] : 0xFFFFFFFFu;\n"
    "    }\n"
    "    ck[lid] = 0xFFFFFFFFu; ci[lid] = 0xFFFFFFFFu;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);\n"
    "        g_th_k = tk[K - 1u]; g_th_i = ti[K - 1u];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint th_k = g_th_k, th_i = g_th_i;\n"
    "\n"
    "    uint base = start + 256u;\n"
    "    while (base < end) {\n"
    "        uint k0 = 0xFFFFFFFFu, k1 = 0xFFFFFFFFu, k2 = 0xFFFFFFFFu, k3 = 0xFFFFFFFFu;\n"
    "        uint i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu, i3 = 0xFFFFFFFFu;\n"
    "        bool p0 = false, p1 = false, p2 = false, p3 = false;\n"
    "        if (p.row_aligned16 != 0u && base + 1024u <= end) {\n"
    "            device const uint4 *r4 = (device const uint4 *)(row_in + base);\n"
    "            uint4 v = r4[lid];\n"
    "            uint ii = base + lid * 4u;\n"
    "            k0 = key_to_ord(v.x, p.dtype, p.descending); i0 = ii + 0u; p0 = pair_lt(k0, i0, th_k, th_i);\n"
    "            k1 = key_to_ord(v.y, p.dtype, p.descending); i1 = ii + 1u; p1 = pair_lt(k1, i1, th_k, th_i);\n"
    "            k2 = key_to_ord(v.z, p.dtype, p.descending); i2 = ii + 2u; p2 = pair_lt(k2, i2, th_k, th_i);\n"
    "            k3 = key_to_ord(v.w, p.dtype, p.descending); i3 = ii + 3u; p3 = pair_lt(k3, i3, th_k, th_i);\n"
    "        } else {\n"
    "            uint ii = base + lid;\n"
    "            if (ii < end) { k0 = key_to_ord(row_in[ii], p.dtype, p.descending); i0 = ii; p0 = pair_lt(k0, i0, th_k, th_i); } ii += 256u;\n"
    "            if (ii < end) { k1 = key_to_ord(row_in[ii], p.dtype, p.descending); i1 = ii; p1 = pair_lt(k1, i1, th_k, th_i); } ii += 256u;\n"
    "            if (ii < end) { k2 = key_to_ord(row_in[ii], p.dtype, p.descending); i2 = ii; p2 = pair_lt(k2, i2, th_k, th_i); } ii += 256u;\n"
    "            if (ii < end) { k3 = key_to_ord(row_in[ii], p.dtype, p.descending); i3 = ii; p3 = pair_lt(k3, i3, th_k, th_i); }\n"
    "        }\n"
    "#define BM_TRY_PUSH(PF, KV, IV) do { \\\n"
    "    if (PF) { \\\n"
    "        uint sl = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed); \\\n"
    "        if (sl < P) { ck[sl] = (KV); ci[sl] = (IV); PF = false; } \\\n"
    "    } \\\n"
    "} while (0)\n"
    "        BM_TRY_PUSH(p0, k0, i0); BM_TRY_PUSH(p1, k1, i1); BM_TRY_PUSH(p2, k2, i2); BM_TRY_PUSH(p3, k3, i3);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint cn = atomic_load_explicit(&cand_n, memory_order_relaxed);\n"
    "        while (cn >= P) {\n"
    "            bitonic_merge_top(tk, ti, ck, ci, P, lid);\n"
    "            if (lid < P) { ck[lid] = 0xFFFFFFFFu; ci[lid] = 0xFFFFFFFFu; }\n"
    "            if (lid == 0u) {\n"
    "                atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);\n"
    "                g_th_k = tk[K - 1u]; g_th_i = ti[K - 1u];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            th_k = g_th_k; th_i = g_th_i;\n"
    "            if (p0 && !pair_lt(k0, i0, th_k, th_i)) p0 = false;\n"
    "            if (p1 && !pair_lt(k1, i1, th_k, th_i)) p1 = false;\n"
    "            if (p2 && !pair_lt(k2, i2, th_k, th_i)) p2 = false;\n"
    "            if (p3 && !pair_lt(k3, i3, th_k, th_i)) p3 = false;\n"
    "            BM_TRY_PUSH(p0, k0, i0); BM_TRY_PUSH(p1, k1, i1); BM_TRY_PUSH(p2, k2, i2); BM_TRY_PUSH(p3, k3, i3);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            cn = atomic_load_explicit(&cand_n, memory_order_relaxed);\n"
    "        }\n"
    "        base += 1024u;\n"
    "    }\n"
    "    if (atomic_load_explicit(&cand_n, memory_order_relaxed) > 0u) {\n"
    "        bitonic_merge_top(tk, ti, ck, ci, P, lid);\n"
    "    }\n"
    "    if (lid < K) {\n"
    "        size_t o = ((size_t)row * p.splits + sp) * K + lid;\n"
    "        part_k[o] = (p.splits == 1u) ? ord_to_key(tk[lid], p.dtype, p.descending) : tk[lid];\n"
    "        part_i[o] = ti[lid];\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void topk_stage2(device const uint *part_k [[buffer(0)]],\n"
    "                        device const uint *part_i [[buffer(1)]],\n"
    "                        device uint *out_k [[buffer(2)]],\n"
    "                        device uint *out_i [[buffer(3)]],\n"
    "                        constant gpu_topk_params &p [[buffer(4)]],\n"
    "                        uint row [[threadgroup_position_in_grid]],\n"
    "                        uint lid [[thread_position_in_threadgroup]]) {\n"
    "    uint total = p.splits * p.k, P = p.p, K = p.k;\n"
    "    device const uint *rk = part_k + (size_t)row * total;\n"
    "    device const uint *ri = part_i + (size_t)row * total;\n"
    "    if (K == 1u) {\n"
    "        uint bk = 0xFFFFFFFFu, bi = 0xFFFFFFFFu;\n"
    "        for (uint i = lid; i < total; i += 256u) {\n"
    "            uint kv = rk[i], iv = ri[i];\n"
    "            if (pair_lt(kv, iv, bk, bi)) { bk = kv; bi = iv; }\n"
    "        }\n"
    "        threadgroup uint sk[8], si[8];\n"
    "        uint sg = lid >> 5, ln = lid & 31u;\n"
    "        uint mk = simd_min(bk), mi = simd_min(bk == mk ? bi : 0xFFFFFFFFu);\n"
    "        if (ln == 0u) { sk[sg] = mk; si[sg] = mi; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u) {\n"
    "            uint xk = (ln < 8u) ? sk[ln] : 0xFFFFFFFFu;\n"
    "            uint xi = (ln < 8u) ? si[ln] : 0xFFFFFFFFu;\n"
    "            uint fk = simd_min(xk), fi = simd_min(xk == fk ? xi : 0xFFFFFFFFu);\n"
    "            if (ln == 0u) { out_k[row] = ord_to_key(fk, p.dtype, p.descending); out_i[row] = fi; }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    threadgroup uint tk[256], ti[256], ck[256], ci[256];\n"
    "    threadgroup atomic_uint cand_n;\n"
    "    threadgroup uint g_th_k, g_th_i;\n"
    "    ck[lid] = (lid < total) ? rk[lid] : 0xFFFFFFFFu;\n"
    "    ci[lid] = (lid < total) ? ri[lid] : 0xFFFFFFFFu;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    bitonic_sort_tg(ck, ci, 256u, lid);\n"
    "    if (lid < P) {\n"
    "        tk[lid] = (lid < K) ? ck[lid] : 0xFFFFFFFFu;\n"
    "        ti[lid] = (lid < K) ? ci[lid] : 0xFFFFFFFFu;\n"
    "    }\n"
    "    ck[lid] = 0xFFFFFFFFu; ci[lid] = 0xFFFFFFFFu;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);\n"
    "        g_th_k = tk[K - 1u]; g_th_i = ti[K - 1u];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint th_k = g_th_k, th_i = g_th_i;\n"
    "    for (uint off = 256u; off < total; off += 256u) {\n"
    "        uint idx = off + lid;\n"
    "        uint kv = (idx < total) ? rk[idx] : 0xFFFFFFFFu;\n"
    "        uint iv = (idx < total) ? ri[idx] : 0xFFFFFFFFu;\n"
    "        bool pass = (idx < total) && pair_lt(kv, iv, th_k, th_i);\n"
    "        if (pass) {\n"
    "            uint sl = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed);\n"
    "            if (sl < P) { ck[sl] = kv; ci[sl] = iv; pass = false; }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint cn = atomic_load_explicit(&cand_n, memory_order_relaxed);\n"
    "        while (cn >= P) {\n"
    "            bitonic_merge_top(tk, ti, ck, ci, P, lid);\n"
    "            if (lid < P) { ck[lid] = 0xFFFFFFFFu; ci[lid] = 0xFFFFFFFFu; }\n"
    "            if (lid == 0u) {\n"
    "                atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);\n"
    "                g_th_k = tk[K - 1u]; g_th_i = ti[K - 1u];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            th_k = g_th_k; th_i = g_th_i;\n"
    "            if (pass && !pair_lt(kv, iv, th_k, th_i)) pass = false;\n"
    "            if (pass) {\n"
    "                uint sl = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed);\n"
    "                if (sl < P) { ck[sl] = kv; ci[sl] = iv; pass = false; }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            cn = atomic_load_explicit(&cand_n, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    if (atomic_load_explicit(&cand_n, memory_order_relaxed) > 0u) {\n"
    "        bitonic_merge_top(tk, ti, ck, ci, P, lid);\n"
    "    }\n"
    "    if (lid < K) {\n"
    "        size_t o = (size_t)row * K + lid;\n"
    "        out_k[o] = ord_to_key(tk[lid], p.dtype, p.descending);\n"
    "        out_i[o] = ti[lid];\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-device cached MTLLibrary & pipeline helpers
// ---------------------------------------------------------------------------

static pthread_mutex_t g_sort_lib_lock = PTHREAD_MUTEX_INITIALIZER;
static id<MTLDevice> g_sort_lib_dev;
static id<MTLLibrary> g_sort_lib;

static void set_msg(char *msg, size_t msg_sz, const char *text)
{
    if (msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "%s", text != NULL ? text : "");
    }
}

static bool valid_mode(bm_sort_mode mode)
{
    return mode == BM_SORT_AUTO || mode == BM_SORT_GPU ||
           mode == BM_SORT_CPU || mode == BM_SORT_HETERO;
}

static id<MTLLibrary> get_sort_library(id<MTLDevice> dev, char *msg,
                                       size_t msg_sz)
{
    pthread_mutex_lock(&g_sort_lib_lock);
    if (g_sort_lib_dev == dev && g_sort_lib != nil) {
        id<MTLLibrary> cached = g_sort_lib;
        pthread_mutex_unlock(&g_sort_lib_lock);
        return cached;
    }
    NSString *src = [NSString stringWithFormat:@"%s%s%s%s%s", sort_metal_part1,
                                               sort_metal_part2,
                                               sort_metal_part3,
                                               sort_metal_part4,
                                               sort_metal_part5];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        pthread_mutex_unlock(&g_sort_lib_lock);
        set_msg(msg, msg_sz,
                err ? err.localizedDescription.UTF8String
                    : "Metal sort library compile failed");
        return nil;
    }
    g_sort_lib_dev = dev;
    g_sort_lib = lib;
    pthread_mutex_unlock(&g_sort_lib_lock);
    return lib;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            const char *name, char *msg,
                                            size_t msg_sz)
{
    id<MTLFunction> fn =
        [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "missing Metal kernel %s", name);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz,
                err ? err.localizedDescription.UTF8String
                    : "Metal pipeline creation failed");
        return nil;
    }
    return pso;
}

// ---------------------------------------------------------------------------
// Plan struct & preparation
// ---------------------------------------------------------------------------

struct bm_gpu_sort {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t event_val;
    pthread_mutex_t lock;

    bm_sort_desc desc;
    size_t kin_bytes;
    size_t kout_bytes;
    size_t vout_bytes;
    size_t slice_in_bytes;
    size_t slice_kout_bytes;
    size_t slice_vout_bytes;

    bool gpu_ready;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> p_hist_4k;
    id<MTLComputePipelineState> p_hist_8k;
    id<MTLComputePipelineState> p_scan_ch;
    id<MTLComputePipelineState> p_scan_gl;
    id<MTLComputePipelineState> p_scat_4k_k;
    id<MTLComputePipelineState> p_scat_8k_k;
    id<MTLComputePipelineState> p_scat_4k_kv;
    id<MTLComputePipelineState> p_stg_k;
    id<MTLComputePipelineState> p_stg_kv;
    id<MTLComputePipelineState> p_msb24_k;
    id<MTLComputePipelineState> p_msb24_kv;
    id<MTLComputePipelineState> p_sc_stg;
    id<MTLComputePipelineState> p_sc_red;
    id<MTLComputePipelineState> p_sc_dn;
    id<MTLComputePipelineState> p_sc_car;
    id<MTLComputePipelineState> p_tk1;
    id<MTLComputePipelineState> p_tk2;

    // Private GPU scratch buffers
    id<MTLBuffer> scratch_k;
    id<MTLBuffer> scratch_k2; // lazy-allocated only if ARGSORT keys_out == NULL
    id<MTLBuffer> scratch_v;
    id<MTLBuffer> scratch_th;
    id<MTLBuffer> scratch_cs;
    id<MTLBuffer> scratch_scan1;
    id<MTLBuffer> scratch_carry;
    id<MTLBuffer> scratch_pk;
    id<MTLBuffer> scratch_pi;
    uint32_t topk_splits;
    uint32_t topk_chunk_sz;
    uint32_t topk_p;

    // Shared scratch for whole-machine 1D MSB-256 hetero sort (lazy)
    id<MTLBuffer> het_part_k;
    id<MTLBuffer> het_part_v;
    id<MTLBuffer> het_boff;
    id<MTLBuffer> het_blist;

    // CPU engine & adaptive hetero state
    bm_cpu_sort *cpu;
    double gpu_frac;
    double c_gpu_ns;
    double c_cpu_ns;
    uint32_t hetero_calls;
};

static void choose_topk_splits(uint32_t batch, uint32_t n, uint32_t k,
                               uint32_t *splits_out, uint32_t *csz_out,
                               uint32_t *p_out)
{
    uint32_t p = 32u;
    while (p < k) {
        p <<= 1;
    }
    uint32_t s = 1u;
    if (n > 4096u) {
        uint32_t target_tgs = (batch == 1u && n <= 262144u) ? 40u : 240u;
        s = (target_tgs + batch - 1u) / batch;
        if (s < 1u) {
            s = 1u;
        }
        uint32_t max_s = (n + 2047u) / 2048u;
        if (s > max_s) {
            s = max_s;
        }
        if (s > 256u) {
            s = 256u;
        }
    }
    uint32_t csz = (s == 1u) ? n : (((n + s - 1u) / s + 1023u) & ~1023u);
    if (csz < 256u) {
        csz = 256u;
    }
    s = (n + csz - 1u) / csz;
    if (s < 1u) {
        s = 1u;
    }
    *splits_out = s;
    *csz_out = csz;
    *p_out = p;
}

static bm_status ensure_gpu_prepared_locked(bm_gpu_sort *p, char *msg,
                                            size_t msg_sz)
{
    if (p->gpu_ready) {
        return BM_OK;
    }
    @autoreleasepool {
        id<MTLLibrary> lib = get_sort_library(p->device, msg, msg_sz);
        if (lib == nil) {
            return BM_ERR_METAL;
        }
        p->lib = lib;
        const bm_sort_desc *d = &p->desc;

        if (d->op == BM_SORT_OP_SCAN_INC || d->op == BM_SORT_OP_SCAN_EXC) {
            bool is_f32 = (d->dtype == BM_SORT_F32);
            if (d->n <= 4096u) {
                p->p_sc_stg = make_pso(
                    p->device, lib, is_f32 ? "scan_single_f32" : "scan_single_u32",
                    msg, msg_sz);
                if (p->p_sc_stg == nil) {
                    return BM_ERR_METAL;
                }
            } else {
                p->p_sc_red = make_pso(
                    p->device, lib, is_f32 ? "scan_red_f32" : "scan_red_u32",
                    msg, msg_sz);
                p->p_sc_dn = make_pso(
                    p->device, lib, is_f32 ? "scan_dn_f32" : "scan_dn_u32",
                    msg, msg_sz);
                p->p_sc_car = make_pso(
                    p->device, lib, is_f32 ? "scan_carry_f32" : "scan_carry_u32",
                    msg, msg_sz);
                if (!p->p_sc_red || !p->p_sc_dn || !p->p_sc_car) {
                    return BM_ERR_METAL;
                }
                p->scratch_scan1 =
                    [p->device newBufferWithLength:4096u * sizeof(uint32_t)
                                           options:MTLResourceStorageModePrivate];
                p->scratch_carry =
                    [p->device newBufferWithLength:16u
                                           options:MTLResourceStorageModePrivate];
                if (!p->scratch_scan1 || !p->scratch_carry) {
                    set_msg(msg, msg_sz, "GPU scan scratch allocation failed");
                    return BM_ERR_MEMORY;
                }
            }
        } else if (d->op == BM_SORT_OP_TOPK) {
            p->p_tk1 = make_pso(p->device, lib, "topk_stage1", msg, msg_sz);
            p->p_tk2 = make_pso(p->device, lib, "topk_stage2", msg, msg_sz);
            if (!p->p_tk1 || !p->p_tk2) {
                return BM_ERR_METAL;
            }
            choose_topk_splits(d->batch, d->n, d->k, &p->topk_splits,
                               &p->topk_chunk_sz, &p->topk_p);
            if (p->topk_splits > 1u) {
                size_t pb = (size_t)d->batch * p->topk_splits * d->k *
                            sizeof(uint32_t);
                p->scratch_pk =
                    [p->device newBufferWithLength:pb
                                           options:MTLResourceStorageModePrivate];
                p->scratch_pi =
                    [p->device newBufferWithLength:pb
                                           options:MTLResourceStorageModePrivate];
                if (!p->scratch_pk || !p->scratch_pi) {
                    set_msg(msg, msg_sz, "GPU topk scratch allocation failed");
                    return BM_ERR_MEMORY;
                }
            }
        } else {
            // KEYS, KV, ARGSORT
            bool is_kv =
                (d->op == BM_SORT_OP_KV || d->op == BM_SORT_OP_ARGSORT);
            uint32_t stg_lim = is_kv ? 2048u : 4096u;
            if (d->n <= stg_lim) {
                p->p_stg_k =
                    is_kv ? nil
                          : make_pso(p->device, lib, "sort_single_tg_keys", msg,
                                     msg_sz);
                p->p_stg_kv =
                    is_kv ? make_pso(p->device, lib, "sort_single_tg_kv", msg,
                                     msg_sz)
                          : nil;
                if ((is_kv && !p->p_stg_kv) || (!is_kv && !p->p_stg_k)) {
                    return BM_ERR_METAL;
                }
            } else {
                p->p_hist_4k =
                    make_pso(p->device, lib, "sort_hist_4k", msg, msg_sz);
                p->p_hist_8k =
                    make_pso(p->device, lib, "sort_hist_8k", msg, msg_sz);
                p->p_scan_ch =
                    make_pso(p->device, lib, "sort_scan_chunks", msg, msg_sz);
                p->p_scan_gl =
                    make_pso(p->device, lib, "sort_scan_global", msg, msg_sz);
                if (is_kv) {
                    p->p_scat_4k_kv = make_pso(
                        p->device, lib, "sort_scatter_4k_kv", msg, msg_sz);
                    p->p_msb24_kv = make_pso(
                        p->device, lib, "sort_msb24_small_kv", msg, msg_sz);
                } else {
                    p->p_scat_4k_k = make_pso(
                        p->device, lib, "sort_scatter_4k_keys", msg, msg_sz);
                    p->p_scat_8k_k = make_pso(
                        p->device, lib, "sort_scatter_8k_keys", msg, msg_sz);
                    p->p_msb24_k = make_pso(
                        p->device, lib, "sort_msb24_small_keys", msg, msg_sz);
                }
                if (!p->p_hist_4k || !p->p_hist_8k || !p->p_scan_ch ||
                    !p->p_scan_gl ||
                    (is_kv ? (!p->p_scat_4k_kv || !p->p_msb24_kv)
                           : (!p->p_scat_4k_k || !p->p_scat_8k_k ||
                              !p->p_msb24_k))) {
                    return BM_ERR_METAL;
                }
                size_t row_b = (size_t)d->n * sizeof(uint32_t);
                uint32_t max_tiles = (d->n + 4095u) / 4096u;
                size_t th_b = (size_t)max_tiles * 256u * sizeof(uint32_t);
                uint32_t max_tpc = (max_tiles + 63u) / 64u;
                if (max_tpc < 16u) {
                    max_tpc = 16u;
                }
                uint32_t max_ch = (max_tiles + max_tpc - 1u) / max_tpc;
                if (max_ch < 1u) {
                    max_ch = 1u;
                }
                size_t cs_b = (size_t)max_ch * 256u * sizeof(uint32_t);

                p->scratch_k =
                    [p->device newBufferWithLength:row_b
                                           options:MTLResourceStorageModePrivate];
                p->scratch_th =
                    [p->device newBufferWithLength:th_b
                                           options:MTLResourceStorageModePrivate];
                p->scratch_cs =
                    [p->device newBufferWithLength:cs_b
                                           options:MTLResourceStorageModePrivate];
                if (is_kv) {
                    p->scratch_v = [p->device
                        newBufferWithLength:row_b
                                    options:MTLResourceStorageModePrivate];
                }
                if (!p->scratch_k || !p->scratch_th || !p->scratch_cs ||
                    (is_kv && !p->scratch_v)) {
                    set_msg(msg, msg_sz, "GPU sort scratch allocation failed");
                    return BM_ERR_MEMORY;
                }
            }
        }
        p->gpu_ready = true;
        return BM_OK;
    }
}

static bm_status ensure_cpu_prepared_locked(bm_gpu_sort *p, char *msg,
                                            size_t msg_sz)
{
    if (p->cpu != NULL) {
        return BM_OK;
    }
    bm_status st = bm_cpu_sort_create(&p->desc, 0u, &p->cpu);
    if (st != BM_OK) {
        set_msg(msg, msg_sz, "CPU sort plan creation failed");
    }
    return st;
}

static bm_status ensure_het1d_scratch_locked(bm_gpu_sort *p)
{
    const bm_sort_desc *d = &p->desc;
    bool is_kv = (d->op == BM_SORT_OP_KV || d->op == BM_SORT_OP_ARGSORT);
    size_t row_b = (size_t)d->n * sizeof(uint32_t);
    if (p->het_part_k == nil) {
        p->het_part_k =
            [p->device newBufferWithLength:row_b
                                   options:MTLResourceStorageModeShared];
        if (p->het_part_k == nil) {
            return BM_ERR_MEMORY;
        }
    }
    if (is_kv && p->het_part_v == nil) {
        p->het_part_v =
            [p->device newBufferWithLength:row_b
                                   options:MTLResourceStorageModeShared];
        if (p->het_part_v == nil) {
            return BM_ERR_MEMORY;
        }
    }
    if (p->het_boff == nil) {
        p->het_boff =
            [p->device newBufferWithLength:257u * sizeof(uint32_t)
                                   options:MTLResourceStorageModeShared];
        if (p->het_boff == nil) {
            return BM_ERR_MEMORY;
        }
    }
    if (p->het_blist == nil) {
        p->het_blist =
            [p->device newBufferWithLength:256u * sizeof(uint32_t)
                                   options:MTLResourceStorageModeShared];
        if (p->het_blist == nil) {
            return BM_ERR_MEMORY;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Metal Encoding Helpers
// ---------------------------------------------------------------------------

static void encode_one_radix_pass(
    bm_gpu_sort *p, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src_k,
    size_t src_k_off, id<MTLBuffer> dst_k, size_t dst_k_off,
    id<MTLBuffer> src_v, size_t src_v_off, id<MTLBuffer> dst_v,
    size_t dst_v_off, id<MTLBuffer> boff_out, uint32_t n, uint32_t shift,
    uint32_t first_pass, uint32_t last_pass, uint32_t write_keys,
    uint32_t gen_idx, bool is_kv, bool use_8k)
{
    uint32_t tile = use_8k ? 8192u : 4096u;
    uint32_t nt = (n + tile - 1u) / tile;
    uint32_t tpc = (nt + 63u) / 64u;
    if (tpc < 16u) {
        tpc = 16u;
    }
    uint32_t nc = (nt + tpc - 1u) / tpc;
    if (nc < 1u) {
        nc = 1u;
    }
    gpu_sort_params sp = {
        .n = n,
        .num_tiles = nt,
        .tiles_per_chunk = tpc,
        .num_chunks = nc,
        .shift = shift,
        .first_pass = first_pass,
        .last_pass = last_pass,
        .dtype = (uint32_t)p->desc.dtype,
        .descending = (uint32_t)p->desc.descending,
        .write_keys = write_keys,
        .gen_idx = gen_idx,
        .in_aligned16 = ((src_k_off & 15u) == 0u) ? 1u : 0u,
    };

    [enc setComputePipelineState:use_8k ? p->p_hist_8k : p->p_hist_4k];
    [enc setBuffer:src_k offset:src_k_off atIndex:0];
    [enc setBuffer:p->scratch_th offset:0 atIndex:1];
    [enc setBytes:&sp length:sizeof sp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:p->p_scan_ch];
    [enc setBuffer:p->scratch_th offset:0 atIndex:0];
    [enc setBuffer:p->scratch_cs offset:0 atIndex:1];
    [enc setBytes:&sp length:sizeof sp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(nc, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:p->p_scan_gl];
    [enc setBuffer:p->scratch_cs offset:0 atIndex:0];
    [enc setBuffer:boff_out offset:0 atIndex:1];
    [enc setBytes:&sp length:sizeof sp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (is_kv) {
        [enc setComputePipelineState:p->p_scat_4k_kv];
        [enc setBuffer:src_k offset:src_k_off atIndex:0];
        [enc setBuffer:dst_k offset:dst_k_off atIndex:1];
        [enc setBuffer:src_v offset:src_v_off atIndex:2];
        [enc setBuffer:dst_v offset:dst_v_off atIndex:3];
        [enc setBuffer:p->scratch_th offset:0 atIndex:4];
        [enc setBuffer:p->scratch_cs offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof sp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    } else {
        [enc setComputePipelineState:use_8k ? p->p_scat_8k_k : p->p_scat_4k_k];
        [enc setBuffer:src_k offset:src_k_off atIndex:0];
        [enc setBuffer:dst_k offset:dst_k_off atIndex:1];
        [enc setBuffer:p->scratch_th offset:0 atIndex:2];
        [enc setBuffer:p->scratch_cs offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof sp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(use_8k ? 256 : 512, 1, 1)];
    }
}

static bm_status encode_gpu_range_locked(
    bm_gpu_sort *p, id<MTLCommandBuffer> cb, id<MTLBuffer> keys_in,
    size_t kin_off, id<MTLBuffer> vals_in, size_t vin_off,
    id<MTLBuffer> keys_out, size_t kout_off, id<MTLBuffer> vals_out,
    size_t vout_off, uint32_t batch_start, uint32_t batch_count)
{
    const bm_sort_desc *d = &p->desc;
    size_t base_kin = kin_off + (size_t)batch_start * p->slice_in_bytes;
    size_t base_vin = vin_off + (size_t)batch_start * p->slice_in_bytes;
    size_t base_kout = kout_off + (size_t)batch_start * p->slice_kout_bytes;
    size_t base_vout = vout_off + (size_t)batch_start * p->slice_vout_bytes;

    // Lazy scratch_k2 if ARGSORT caller passed keys_out == NULL on multi-block
    if (d->op == BM_SORT_OP_ARGSORT && keys_out == nil && d->n > 2048u &&
        p->scratch_k2 == nil) {
        p->scratch_k2 = [p->device
            newBufferWithLength:(size_t)d->n * sizeof(uint32_t)
                        options:MTLResourceStorageModePrivate];
        if (p->scratch_k2 == nil) {
            return BM_ERR_MEMORY;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    if (d->op == BM_SORT_OP_SCAN_INC || d->op == BM_SORT_OP_SCAN_EXC) {
        uint32_t exc = (d->op == BM_SORT_OP_SCAN_EXC) ? 1u : 0u;
        if (d->n <= 4096u) {
            gpu_scan_batch_params bp = {
                .batch = batch_count,
                .n = d->n,
                .exclusive = exc,
            };
            [enc setComputePipelineState:p->p_sc_stg];
            [enc setBuffer:keys_in offset:base_kin atIndex:0];
            [enc setBuffer:keys_out offset:base_kout atIndex:1];
            [enc setBytes:&bp length:sizeof bp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(batch_count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            for (uint32_t r = 0u; r < batch_count; r++) {
                size_t ri = base_kin + (size_t)r * p->slice_in_bytes;
                size_t ro = base_kout + (size_t)r * p->slice_kout_bytes;
                for (uint32_t off = 0u; off < d->n;
                     off += BM_GPU_SORT_SCAN_WAVE) {
                    uint32_t cur = d->n - off;
                    if (cur > BM_GPU_SORT_SCAN_WAVE) {
                        cur = BM_GPU_SORT_SCAN_WAVE;
                    }
                    uint32_t nt = (cur + 4095u) / 4096u;
                    uint32_t rst = (off == 0u) ? 1u : 0u;
                    size_t wi = ri + (size_t)off * sizeof(uint32_t);
                    size_t wo = ro + (size_t)off * sizeof(uint32_t);
                    gpu_scan_params sp = {
                        .n = cur,
                        .exclusive = exc,
                        .in_aligned16 = ((wi & 15u) == 0u) ? 1u : 0u,
                        .out_aligned16 = ((wo & 15u) == 0u) ? 1u : 0u,
                    };
                    [enc setComputePipelineState:p->p_sc_red];
                    [enc setBuffer:keys_in offset:wi atIndex:0];
                    [enc setBuffer:p->scratch_scan1 offset:0 atIndex:1];
                    [enc setBytes:&sp length:sizeof sp atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p->p_sc_car];
                    [enc setBuffer:p->scratch_scan1 offset:0 atIndex:0];
                    [enc setBuffer:p->scratch_carry offset:0 atIndex:1];
                    [enc setBytes:&nt length:sizeof nt atIndex:2];
                    [enc setBytes:&rst length:sizeof rst atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setComputePipelineState:p->p_sc_dn];
                    [enc setBuffer:keys_in offset:wi atIndex:0];
                    [enc setBuffer:keys_out offset:wo atIndex:1];
                    [enc setBuffer:p->scratch_scan1 offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof sp atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
        }
    } else if (d->op == BM_SORT_OP_TOPK) {
        uint32_t splits = p->topk_splits;
        uint32_t csz = p->topk_chunk_sz;
        uint32_t aligned16 =
            (((base_kin & 15u) == 0u) && (batch_count == 1u || (d->n & 3u) == 0u))
                ? 1u
                : 0u;
        gpu_topk_params tp = {
            .batch = batch_count,
            .n = d->n,
            .k = d->k,
            .p = p->topk_p,
            .splits = splits,
            .chunk_sz = csz,
            .dtype = (uint32_t)d->dtype,
            .descending = (uint32_t)d->descending,
            .row_aligned16 = aligned16,
        };
        [enc setComputePipelineState:p->p_tk1];
        [enc setBuffer:keys_in offset:base_kin atIndex:0];
        [enc setBuffer:(splits == 1u ? keys_out : p->scratch_pk)
                offset:(splits == 1u ? base_kout : 0u)
               atIndex:1];
        [enc setBuffer:(splits == 1u ? vals_out : p->scratch_pi)
                offset:(splits == 1u ? base_vout : 0u)
               atIndex:2];
        [enc setBytes:&tp length:sizeof tp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(splits, batch_count, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (splits > 1u) {
            [enc setComputePipelineState:p->p_tk2];
            [enc setBuffer:p->scratch_pk offset:0 atIndex:0];
            [enc setBuffer:p->scratch_pi offset:0 atIndex:1];
            [enc setBuffer:keys_out offset:base_kout atIndex:2];
            [enc setBuffer:vals_out offset:base_vout atIndex:3];
            [enc setBytes:&tp length:sizeof tp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(batch_count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        // KEYS, KV, ARGSORT
        bool is_kv = (d->op == BM_SORT_OP_KV || d->op == BM_SORT_OP_ARGSORT);
        uint32_t gen_idx = (d->op == BM_SORT_OP_ARGSORT) ? 1u : 0u;
        uint32_t write_keys = (keys_out != nil) ? 1u : 0u;
        uint32_t stg_lim = is_kv ? 2048u : 4096u;

        if (d->n <= stg_lim) {
            gpu_single_params sp = {
                .batch = batch_count,
                .n = d->n,
                .dtype = (uint32_t)d->dtype,
                .descending = (uint32_t)d->descending,
                .write_keys = write_keys,
                .gen_idx = gen_idx,
            };
            if (!is_kv) {
                [enc setComputePipelineState:p->p_stg_k];
                [enc setBuffer:keys_in offset:base_kin atIndex:0];
                [enc setBuffer:keys_out offset:base_kout atIndex:1];
                [enc setBytes:&sp length:sizeof sp atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(batch_count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            } else {
                [enc setComputePipelineState:p->p_stg_kv];
                [enc setBuffer:keys_in offset:base_kin atIndex:0];
                [enc setBuffer:keys_out offset:(keys_out != nil ? base_kout : 0u)
                       atIndex:1];
                [enc setBuffer:vals_in offset:(vals_in != nil ? base_vin : 0u)
                       atIndex:2];
                [enc setBuffer:vals_out offset:base_vout atIndex:3];
                [enc setBytes:&sp length:sizeof sp atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(batch_count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            bool use_8k = (!is_kv && d->n <= 4194304u);
            for (uint32_t r = 0u; r < batch_count; r++) {
                size_t r_kin = base_kin + (size_t)r * p->slice_in_bytes;
                size_t r_vin = base_vin + (size_t)r * p->slice_in_bytes;
                size_t r_kout = base_kout + (size_t)r * p->slice_kout_bytes;
                size_t r_vout = base_vout + (size_t)r * p->slice_vout_bytes;

                id<MTLBuffer> ping_k =
                    (keys_out != nil) ? keys_out : p->scratch_k2;
                size_t ping_k_off = (keys_out != nil) ? r_kout : 0u;

                for (uint32_t pass = 0u; pass < 4u; pass++) {
                    id<MTLBuffer> sk = (pass == 0u)
                                           ? keys_in
                                           : ((pass & 1u) ? p->scratch_k : ping_k);
                    size_t sk_off = (pass == 0u)
                                        ? r_kin
                                        : ((pass & 1u) ? 0u : ping_k_off);
                    id<MTLBuffer> dk = (pass & 1u) ? ping_k : p->scratch_k;
                    size_t dk_off = (pass & 1u) ? ping_k_off : 0u;

                    id<MTLBuffer> sv = nil;
                    size_t sv_off = 0u;
                    id<MTLBuffer> dv = nil;
                    size_t dv_off = 0u;
                    if (is_kv) {
                        sv = (pass == 0u)
                                 ? vals_in
                                 : ((pass & 1u) ? p->scratch_v : vals_out);
                        sv_off = (pass == 0u)
                                     ? (vals_in != nil ? r_vin : 0u)
                                     : ((pass & 1u) ? 0u : r_vout);
                        dv = (pass & 1u) ? vals_out : p->scratch_v;
                        dv_off = (pass & 1u) ? r_vout : 0u;
                    }

                    encode_one_radix_pass(p, enc, sk, sk_off, dk, dk_off, sv,
                                          sv_off, dv, dv_off, nil, d->n,
                                          pass * 8u, pass == 0u ? 1u : 0u,
                                          pass == 3u ? 1u : 0u, write_keys,
                                          gen_idx, is_kv, use_8k);
                }
            }
        }
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status wait_cb_event(id<MTLSharedEvent> ev, uint64_t sig,
                               id<MTLCommandBuffer> cb)
{
    uint64_t t0 = bm_cpu_now_ns();
    while (ev.signaledValue < sig) {
        __asm__ volatile("yield");
        if (bm_cpu_now_ns() - t0 > BM_GPU_SORT_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
    }
    if (cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static bool buf_is_private(id<MTLBuffer> b)
{
    return b != nil &&
           (b.storageMode == MTLStorageModePrivate || b.contents == NULL);
}

static bool ranges_overlap_invalid(id<MTLBuffer> a, size_t oa, size_t la,
                                   id<MTLBuffer> b, size_t ob, size_t lb,
                                   bool allow_exact_equal)
{
    if (a == nil || b == nil || a != b || la == 0u || lb == 0u) {
        return false;
    }
    if (allow_exact_equal && oa == ob && la == lb) {
        return false;
    }
    return (oa < ob + lb) && (ob < oa + la);
}

static bm_status validate_gpu_buffers(const bm_gpu_sort *p, id<MTLBuffer> ki,
                                      size_t oki, id<MTLBuffer> vi, size_t ovi,
                                      id<MTLBuffer> ko, size_t oko,
                                      id<MTLBuffer> vo, size_t ovo,
                                      bool *any_private_out)
{
    const bm_sort_desc *d = &p->desc;
    bool priv = false;

    if (ki == nil || (oki & 3u) != 0u || oki > ki.length ||
        p->kin_bytes > ki.length - oki) {
        return BM_ERR_ARG;
    }
    priv |= buf_is_private(ki);

    if (d->op == BM_SORT_OP_KEYS || d->op == BM_SORT_OP_SCAN_INC ||
        d->op == BM_SORT_OP_SCAN_EXC) {
        if (ko == nil || (oko & 3u) != 0u || oko > ko.length ||
            p->kout_bytes > ko.length - oko) {
            return BM_ERR_ARG;
        }
        priv |= buf_is_private(ko);
        if (ranges_overlap_invalid(ki, oki, p->kin_bytes, ko, oko,
                                   p->kout_bytes, true)) {
            return BM_ERR_ARG;
        }
    } else if (d->op == BM_SORT_OP_KV) {
        if (vi == nil || (ovi & 3u) != 0u || ovi > vi.length ||
            p->kin_bytes > vi.length - ovi || ko == nil || (oko & 3u) != 0u ||
            oko > ko.length || p->kout_bytes > ko.length - oko || vo == nil ||
            (ovo & 3u) != 0u || ovo > vo.length ||
            p->vout_bytes > vo.length - ovo) {
            return BM_ERR_ARG;
        }
        priv |= buf_is_private(vi) || buf_is_private(ko) || buf_is_private(vo);
        if (ranges_overlap_invalid(ki, oki, p->kin_bytes, ko, oko,
                                   p->kout_bytes, true) ||
            ranges_overlap_invalid(vi, ovi, p->kin_bytes, vo, ovo,
                                   p->vout_bytes, true) ||
            ranges_overlap_invalid(ki, oki, p->kin_bytes, vo, ovo,
                                   p->vout_bytes, false) ||
            ranges_overlap_invalid(vi, ovi, p->kin_bytes, ko, oko,
                                   p->kout_bytes, false) ||
            ranges_overlap_invalid(ko, oko, p->kout_bytes, vo, ovo,
                                   p->vout_bytes, false)) {
            return BM_ERR_ARG;
        }
    } else if (d->op == BM_SORT_OP_ARGSORT) {
        if (vo == nil || (ovo & 3u) != 0u || ovo > vo.length ||
            p->vout_bytes > vo.length - ovo) {
            return BM_ERR_ARG;
        }
        priv |= buf_is_private(vo);
        if (ranges_overlap_invalid(ki, oki, p->kin_bytes, vo, ovo,
                                   p->vout_bytes, false)) {
            return BM_ERR_ARG;
        }
        if (ko != nil) {
            if ((oko & 3u) != 0u || oko > ko.length ||
                p->kout_bytes > ko.length - oko) {
                return BM_ERR_ARG;
            }
            priv |= buf_is_private(ko);
            if (ranges_overlap_invalid(ki, oki, p->kin_bytes, ko, oko,
                                       p->kout_bytes, true) ||
                ranges_overlap_invalid(ko, oko, p->kout_bytes, vo, ovo,
                                       p->vout_bytes, false)) {
                return BM_ERR_ARG;
            }
        }
    } else if (d->op == BM_SORT_OP_TOPK) {
        if (ko == nil || (oko & 3u) != 0u || oko > ko.length ||
            p->kout_bytes > ko.length - oko || vo == nil || (ovo & 3u) != 0u ||
            ovo > vo.length || p->vout_bytes > vo.length - ovo) {
            return BM_ERR_ARG;
        }
        priv |= buf_is_private(ko) || buf_is_private(vo);
        if (ranges_overlap_invalid(ki, oki, p->kin_bytes, ko, oko,
                                   p->kout_bytes, false) ||
            ranges_overlap_invalid(ki, oki, p->kin_bytes, vo, ovo,
                                   p->vout_bytes, false) ||
            ranges_overlap_invalid(ko, oko, p->kout_bytes, vo, ovo,
                                   p->vout_bytes, false)) {
            return BM_ERR_ARG;
        }
    }

    if (any_private_out != NULL) {
        *any_private_out = priv;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Whole-machine 1D MSB-256 hetero execution (batch == 1, n >= 4M, sort ops)
// ---------------------------------------------------------------------------

static bm_status run_hetero_1d_msb_locked(bm_gpu_sort *p, id<MTLBuffer> ki,
                                          id<MTLBuffer> vi, id<MTLBuffer> ko,
                                          id<MTLBuffer> vo, double *gpu_ns_out)
{
    const bm_sort_desc *d = &p->desc;
    bool is_kv = (d->op == BM_SORT_OP_KV || d->op == BM_SORT_OP_ARGSORT);
    uint32_t gen_idx = (d->op == BM_SORT_OP_ARGSORT) ? 1u : 0u;
    uint32_t write_keys = (ko != nil) ? 1u : 0u;

    bm_status st = ensure_het1d_scratch_locked(p);
    if (st != BM_OK) {
        return st;
    }
    if (d->op == BM_SORT_OP_ARGSORT && ko == nil && p->scratch_k2 == nil) {
        p->scratch_k2 = [p->device
            newBufferWithLength:(size_t)d->n * sizeof(uint32_t)
                        options:MTLResourceStorageModePrivate];
        if (p->scratch_k2 == nil) {
            return BM_ERR_MEMORY;
        }
    }

    // Pass 0: GPU 8-bit MSB (byte 3) stable partition -> het_part_k (+ het_part_v)
    // and bucket boundaries het_boff[0..256].
    id<MTLCommandBuffer> cb0 =
        [p->queue commandBufferWithUnretainedReferences];
    if (cb0 == nil) {
        return BM_ERR_METAL;
    }
    id<MTLComputeCommandEncoder> e0 = [cb0 computeCommandEncoder];
    if (e0 == nil) {
        return BM_ERR_METAL;
    }
    encode_one_radix_pass(p, e0, ki, 0u, p->het_part_k, 0u, vi, 0u,
                          p->het_part_v, 0u, p->het_boff, d->n, 24u, 1u, 0u,
                          1u, gen_idx, is_kv, false);
    [e0 endEncoding];

    bool need_ts = (gpu_ns_out != NULL || p->hetero_calls < 3u);
    double gpu_dur_ns = 0.0;
    if (need_ts) {
        [cb0 commit];
        [cb0 waitUntilCompleted];
        if (cb0.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_METAL;
        }
        if (cb0.GPUEndTime > cb0.GPUStartTime) {
            gpu_dur_ns += (cb0.GPUEndTime - cb0.GPUStartTime) * 1e9;
        }
    } else {
        uint64_t sig0 = ++p->event_val;
        [cb0 encodeSignalEvent:p->event value:sig0];
        [cb0 commit];
        st = wait_cb_event(p->event, sig0, cb0);
        if (st != BM_OK) {
            return st;
        }
    }

    const uint32_t *boff = (const uint32_t *)p->het_boff.contents;
    uint32_t max_bn = 0u;
    for (uint32_t b = 0u; b < 256u; b++) {
        uint32_t bn = boff[b + 1u] - boff[b];
        if (bn > max_bn) {
            max_bn = bn;
        }
    }

    // Choose split_b in [1..255] closest to gpu_frac * n; if one bucket holds
    // >85% of all keys (extreme skew), run GPU 3-pass across all 256 buckets.
    uint32_t split_b = 256u;
    if (max_bn <= (d->n / 100u) * 85u) {
        uint32_t target = (uint32_t)(p->gpu_frac * (double)d->n);
        uint32_t best_diff = d->n;
        for (uint32_t b = 1u; b < 256u; b++) {
            uint32_t cnt_l = boff[b];
            if (cnt_l == 0u || cnt_l == d->n) {
                continue;
            }
            uint32_t diff =
                (cnt_l > target) ? (cnt_l - target) : (target - cnt_l);
            if (diff < best_diff) {
                best_diff = diff;
                split_b = b;
            }
        }
    }

    uint32_t gpu_elems = boff[split_b];
    uint32_t cpu_elems = d->n - gpu_elems;
    uint32_t small_lim = is_kv ? 2048u : 4096u;

    uint32_t *blist = (uint32_t *)p->het_blist.contents;
    uint32_t n_small = 0u;
    for (uint32_t b = 0u; b < split_b; b++) {
        uint32_t bn = boff[b + 1u] - boff[b];
        if (bn > 0u && bn <= small_lim) {
            blist[n_small++] = b;
        }
    }

    // Step 2: Concurrently encode GPU buckets [0, split_b) (3 passes: 0, 8, 16)
    // and run 10-core CPU 2-pass 12+12 bit LSD on buckets [split_b, 256)!
    id<MTLCommandBuffer> cb1 = nil;
    uint64_t sig1 = 0u;
    if (gpu_elems > 0u) {
        cb1 = [p->queue commandBufferWithUnretainedReferences];
        if (cb1 == nil) {
            return BM_ERR_METAL;
        }
        id<MTLComputeCommandEncoder> e1 = [cb1 computeCommandEncoder];
        if (e1 == nil) {
            return BM_ERR_METAL;
        }
        if (n_small > 0u) {
            gpu_single_params sp = {
                .batch = n_small,
                .n = 0u,
                .dtype = (uint32_t)d->dtype,
                .descending = (uint32_t)d->descending,
                .write_keys = write_keys,
                .gen_idx = 0u,
            };
            if (!is_kv) {
                [e1 setComputePipelineState:p->p_msb24_k];
                [e1 setBuffer:p->het_part_k offset:0 atIndex:0];
                [e1 setBuffer:ko offset:0 atIndex:1];
                [e1 setBuffer:p->het_boff offset:0 atIndex:2];
                [e1 setBuffer:p->het_blist offset:0 atIndex:3];
                [e1 setBytes:&sp length:sizeof sp atIndex:4];
                [e1 dispatchThreadgroups:MTLSizeMake(n_small, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            } else {
                [e1 setComputePipelineState:p->p_msb24_kv];
                [e1 setBuffer:p->het_part_k offset:0 atIndex:0];
                [e1 setBuffer:ko offset:0 atIndex:1];
                [e1 setBuffer:p->het_part_v offset:0 atIndex:2];
                [e1 setBuffer:vo offset:0 atIndex:3];
                [e1 setBuffer:p->het_boff offset:0 atIndex:4];
                [e1 setBuffer:p->het_blist offset:0 atIndex:5];
                [e1 setBytes:&sp length:sizeof sp atIndex:6];
                [e1 dispatchThreadgroups:MTLSizeMake(n_small, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        for (uint32_t b = 0u; b < split_b; b++) {
            uint32_t bs = boff[b];
            uint32_t bn = boff[b + 1u] - bs;
            if (bn <= small_lim) {
                continue;
            }
            size_t b_off = (size_t)bs * sizeof(uint32_t);
            id<MTLBuffer> ping_k = (ko != nil) ? ko : p->scratch_k2;
            size_t ping_k_off = (ko != nil) ? b_off : 0u;
            // 3 passes: 0 (part -> ping_k/vo), 1 (ping_k/vo -> scratch), 2 (scratch -> ko/vo)
            for (uint32_t pass = 0u; pass < 3u; pass++) {
                id<MTLBuffer> sk = (pass == 0u)
                                       ? p->het_part_k
                                       : ((pass == 1u) ? ping_k : p->scratch_k);
                size_t sk_off = (pass == 0u)
                                    ? b_off
                                    : ((pass == 1u) ? ping_k_off : 0u);
                id<MTLBuffer> dk = (pass == 1u) ? p->scratch_k : ping_k;
                size_t dk_off = (pass == 1u) ? 0u : ping_k_off;

                id<MTLBuffer> sv = nil, dv = nil;
                size_t sv_off = 0u, dv_off = 0u;
                if (is_kv) {
                    sv = (pass == 0u)
                             ? p->het_part_v
                             : ((pass == 1u) ? vo : p->scratch_v);
                    sv_off = (pass == 0u) ? b_off : ((pass == 1u) ? b_off : 0u);
                    dv = (pass == 1u) ? p->scratch_v : vo;
                    dv_off = (pass == 1u) ? 0u : b_off;
                }
                encode_one_radix_pass(p, e1, sk, sk_off, dk, dk_off, sv, sv_off,
                                      dv, dv_off, nil, bn, pass * 8u, 0u,
                                      pass == 2u ? 1u : 0u, write_keys, 0u,
                                      is_kv, false);
            }
        }
        [e1 endEncoding];
        if (!need_ts) {
            sig1 = ++p->event_val;
            [cb1 encodeSignalEvent:p->event value:sig1];
        }
    }

    uint64_t t0 = bm_cpu_now_ns();
    if (cb1 != nil) {
        [cb1 commit];
    }

    bm_status cpu_st = BM_OK;
    if (cpu_elems > 0u) {
        cpu_st = bm_cpu_sort_msb24_buckets(
            p->cpu, (const uint32_t *)p->het_part_k.contents,
            is_kv ? (const uint32_t *)p->het_part_v.contents : NULL,
            ko != nil ? (uint32_t *)ko.contents : NULL,
            is_kv ? (uint32_t *)vo.contents : NULL, boff, split_b, 256u);
    }
    uint64_t t_cpu = bm_cpu_now_ns() - t0;

    bm_status gpu_st = BM_OK;
    double gpu_p2_ns = 0.0;
    if (cb1 != nil) {
        if (need_ts) {
            [cb1 waitUntilCompleted];
            if (cb1.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_METAL;
            } else if (cb1.GPUEndTime > cb1.GPUStartTime) {
                gpu_p2_ns = (cb1.GPUEndTime - cb1.GPUStartTime) * 1e9;
                gpu_dur_ns += gpu_p2_ns;
            }
        } else {
            gpu_st = wait_cb_event(p->event, sig1, cb1);
        }
    }
    uint64_t t_gpu = bm_cpu_now_ns() - t0;
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = gpu_dur_ns;
    }

    if (cpu_st != BM_OK) {
        return cpu_st;
    }
    if (gpu_st != BM_OK) {
        return gpu_st;
    }

    // Calibrate gpu_frac smoothly for subsequent calls
    if (gpu_elems > 0u && cpu_elems > 0u && t_cpu > 0u && t_gpu > 0u) {
        const double t_launch = 55000.0;
        double obs_cpu = (double)t_cpu / (double)cpu_elems;
        if (p->c_cpu_ns <= 0.0) {
            p->c_cpu_ns = obs_cpu;
        } else {
            p->c_cpu_ns = 0.7 * p->c_cpu_ns + 0.3 * obs_cpu;
        }
        if (need_ts && gpu_p2_ns > 0.0) {
            double obs_gpu = gpu_p2_ns / (double)gpu_elems;
            if (p->c_gpu_ns <= 0.0) {
                p->c_gpu_ns = obs_gpu;
            } else {
                p->c_gpu_ns = 0.5 * p->c_gpu_ns + 0.5 * obs_gpu;
            }
            double denom = (p->c_gpu_ns + p->c_cpu_ns) * (double)d->n;
            if (denom > 0.0) {
                double f_tgt = (p->c_cpu_ns * (double)d->n - t_launch) / denom;
                if (f_tgt < 0.30) {
                    f_tgt = 0.30;
                } else if (f_tgt > 0.85) {
                    f_tgt = 0.85;
                }
                p->gpu_frac = f_tgt;
            }
        } else {
            int64_t wait_ns = (int64_t)t_gpu - (int64_t)t_cpu;
            if ((double)wait_ns > (double)t_cpu * 0.08 && p->gpu_frac > 0.30) {
                p->gpu_frac -= 0.03;
            } else if (wait_ns < 5000 &&
                       (double)t_cpu > (double)t_gpu * 1.08 &&
                       p->gpu_frac < 0.85) {
                p->gpu_frac += 0.03;
            }
        }
        if (p->hetero_calls < 1000u) {
            p->hetero_calls++;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public GPU & Whole-Machine API
// ---------------------------------------------------------------------------

bm_status bm_gpu_sort_create(void *device, void *queue,
                             const bm_sort_desc *desc, bm_gpu_sort **out,
                             char *message, size_t message_size)
{
    set_msg(message, message_size, "");
    if (desc == NULL || out == NULL) {
        set_msg(message, message_size, "NULL descriptor or output pointer");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (bm_sort_desc_check(desc) != BM_OK) {
        set_msg(message, message_size, "invalid sort descriptor");
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) {
            dev = q.device;
        }
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device does not match device");
            return BM_ERR_ARG;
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
                set_msg(message, message_size,
                        "Metal command queue creation failed");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size,
                    "Metal shared event creation failed");
            return BM_ERR_METAL;
        }

        bm_gpu_sort *p = (bm_gpu_sort *)calloc(1u, sizeof *p);
        if (p == NULL) {
            set_msg(message, message_size, "host allocation failed");
            return BM_ERR_MEMORY;
        }
        if (pthread_mutex_init(&p->lock, NULL) != 0) {
            free(p);
            set_msg(message, message_size, "mutex init failed");
            return BM_ERR_MEMORY;
        }
        p->device = dev;
        p->queue = q;
        p->event = ev;
        p->event_val = 0u;
        p->desc = *desc;
        p->kin_bytes = bm_sort_keys_in_bytes(desc);
        p->kout_bytes = bm_sort_keys_out_bytes(desc);
        p->vout_bytes = bm_sort_vals_out_bytes(desc);
        p->slice_in_bytes = p->kin_bytes / desc->batch;
        p->slice_kout_bytes = p->kout_bytes / desc->batch;
        p->slice_vout_bytes = p->vout_bytes / desc->batch;
        if (desc->batch == 1u) {
            p->gpu_frac = 0.55;
        } else if (desc->op == BM_SORT_OP_TOPK) {
            p->gpu_frac = 0.72;
        } else {
            p->gpu_frac = 0.65;
        }
        p->hetero_calls = 0u;

        *out = p;
        return BM_OK;
    }
}

void bm_gpu_sort_free(bm_gpu_sort *plan)
{
    if (plan == NULL) {
        return;
    }
    if (plan->cpu != NULL) {
        bm_cpu_sort_free(plan->cpu);
        plan->cpu = NULL;
    }
    pthread_mutex_destroy(&plan->lock);
    plan->p_hist_4k = nil;
    plan->p_hist_8k = nil;
    plan->p_scan_ch = nil;
    plan->p_scan_gl = nil;
    plan->p_scat_4k_k = nil;
    plan->p_scat_8k_k = nil;
    plan->p_scat_4k_kv = nil;
    plan->p_stg_k = nil;
    plan->p_stg_kv = nil;
    plan->p_msb24_k = nil;
    plan->p_msb24_kv = nil;
    plan->p_sc_stg = nil;
    plan->p_sc_red = nil;
    plan->p_sc_dn = nil;
    plan->p_sc_car = nil;
    plan->p_tk1 = nil;
    plan->p_tk2 = nil;
    plan->scratch_k = nil;
    plan->scratch_k2 = nil;
    plan->scratch_v = nil;
    plan->scratch_th = nil;
    plan->scratch_cs = nil;
    plan->scratch_scan1 = nil;
    plan->scratch_carry = nil;
    plan->scratch_pk = nil;
    plan->scratch_pi = nil;
    plan->het_part_k = nil;
    plan->het_part_v = nil;
    plan->het_boff = nil;
    plan->het_blist = nil;
    plan->lib = nil;
    plan->event = nil;
    plan->queue = nil;
    plan->device = nil;
    free(plan);
}

bm_status bm_gpu_sort_prepare(bm_gpu_sort *plan, bm_sort_mode mode,
                              char *message, size_t message_size)
{
    set_msg(message, message_size, "");
    if (plan == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid plan or execution mode");
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&plan->lock);
    bm_status st = BM_OK;
    if (mode != BM_SORT_CPU) {
        st = ensure_gpu_prepared_locked(plan, message, message_size);
    }
    if (st == BM_OK && mode != BM_SORT_GPU) {
        st = ensure_cpu_prepared_locked(plan, message, message_size);
    }
    if (st == BM_OK && mode == BM_SORT_HETERO && plan->desc.batch == 1u &&
        plan->desc.n >= BM_GPU_SORT_HETERO_1D_MIN &&
        (plan->desc.op == BM_SORT_OP_KEYS || plan->desc.op == BM_SORT_OP_KV ||
         plan->desc.op == BM_SORT_OP_ARGSORT)) {
        st = ensure_het1d_scratch_locked(plan);
        if (st != BM_OK) {
            set_msg(message, message_size,
                    "hetero shared partition scratch allocation failed");
        }
    }
    pthread_mutex_unlock(&plan->lock);
    return st;
}

bm_status bm_gpu_sort_encode(bm_gpu_sort *plan, void *command_buffer,
                             void *keys_in, size_t keys_in_off, void *vals_in,
                             size_t vals_in_off, void *keys_out,
                             size_t keys_out_off, void *vals_out,
                             size_t vals_out_off)
{
    if (plan == NULL || command_buffer == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> ki = (__bridge id<MTLBuffer>)keys_in;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vals_in;
        id<MTLBuffer> ko = (__bridge id<MTLBuffer>)keys_out;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vals_out;

        bm_status vst =
            validate_gpu_buffers(plan, ki, keys_in_off, vi, vals_in_off, ko,
                                 keys_out_off, vo, vals_out_off, NULL);
        if (vst != BM_OK) {
            return vst;
        }

        pthread_mutex_lock(&plan->lock);
        bm_status st = ensure_gpu_prepared_locked(plan, NULL, 0u);
        if (st == BM_OK) {
            st = encode_gpu_range_locked(plan, cb, ki, keys_in_off, vi,
                                         vals_in_off, ko, keys_out_off, vo,
                                         vals_out_off, 0u, plan->desc.batch);
        }
        pthread_mutex_unlock(&plan->lock);
        return st;
    }
}

bm_status bm_gpu_sort_run(bm_gpu_sort *plan, void *keys_in, void *vals_in,
                          void *keys_out, void *vals_out, bm_sort_mode mode,
                          double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (plan == NULL || !valid_mode(mode)) {
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLBuffer> ki = (__bridge id<MTLBuffer>)keys_in;
        id<MTLBuffer> vi = (__bridge id<MTLBuffer>)vals_in;
        id<MTLBuffer> ko = (__bridge id<MTLBuffer>)keys_out;
        id<MTLBuffer> vo = (__bridge id<MTLBuffer>)vals_out;

        bool is_private = false;
        bm_status vst = validate_gpu_buffers(plan, ki, 0u, vi, 0u, ko, 0u, vo,
                                             0u, &is_private);
        if (vst != BM_OK) {
            return vst;
        }

        // Strict private-buffer contract: NEVER allow private buffers on CPU
        // or HETERO across any active buffer slot.
        if ((mode == BM_SORT_CPU || mode == BM_SORT_HETERO) && is_private) {
            return BM_ERR_ARG;
        }

        const bm_sort_desc *d = &plan->desc;
        uint64_t total_elems = (uint64_t)d->batch * (uint64_t)d->n;
        bool is_sort_op =
            (d->op == BM_SORT_OP_KEYS || d->op == BM_SORT_OP_KV ||
             d->op == BM_SORT_OP_ARGSORT);
        bool can_het_1d =
            (d->batch == 1u && is_sort_op && d->n >= BM_GPU_SORT_HETERO_1D_MIN);
        bool can_het_batch = (d->batch >= 2u);

        bm_sort_mode eff = mode;
        if (eff == BM_SORT_AUTO) {
            if (is_private) {
                eff = BM_SORT_GPU;
            } else if (total_elems <= 262144ull && d->op != BM_SORT_OP_TOPK) {
                eff = BM_SORT_CPU;
            } else if (can_het_batch && total_elems >= 2097152ull) {
                // Whole-machine sorting pays across independent rows, where both
                // engines work on disjoint batches. On one 1D array HETERO
                // partitions by top byte and then merges the halves, and that
                // extra pass is what the GPU alone beats: 41.50 ms against
                // 19.47 at 64M keys, 6.90 against 6.18 at 16.7M, 3.43 against
                // 3.41 at 8M (medians of 11 interleaved pairs each).
                eff = BM_SORT_HETERO;
            } else {
                eff = BM_SORT_GPU;
            }
        }
        if (eff == BM_SORT_HETERO && !can_het_batch && !can_het_1d) {
            eff = BM_SORT_GPU;
        }

        pthread_mutex_lock(&plan->lock);
        bm_status st = BM_OK;

        if (eff == BM_SORT_CPU) {
            st = ensure_cpu_prepared_locked(plan, NULL, 0u);
            if (st == BM_OK) {
                st = bm_cpu_sort_run(
                    plan->cpu, ki.contents,
                    vi != nil ? (const uint32_t *)vi.contents : NULL,
                    ko != nil ? ko.contents : NULL,
                    vo != nil ? (uint32_t *)vo.contents : NULL);
            }
        } else if (eff == BM_SORT_GPU) {
            st = ensure_gpu_prepared_locked(plan, NULL, 0u);
            if (st == BM_OK) {
                id<MTLCommandBuffer> cb =
                    [plan->queue commandBufferWithUnretainedReferences];
                if (cb == nil) {
                    st = BM_ERR_METAL;
                } else {
                    st = encode_gpu_range_locked(plan, cb, ki, 0u, vi, 0u, ko,
                                                 0u, vo, 0u, 0u, d->batch);
                    if (st == BM_OK) {
                        if (gpu_ns_out != NULL) {
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (cb.status != MTLCommandBufferStatusCompleted) {
                                st = BM_ERR_METAL;
                            } else if (cb.GPUEndTime > cb.GPUStartTime) {
                                *gpu_ns_out =
                                    (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                            }
                        } else {
                            uint64_t sig = ++plan->event_val;
                            [cb encodeSignalEvent:plan->event value:sig];
                            [cb commit];
                            st = wait_cb_event(plan->event, sig, cb);
                        }
                    }
                }
            }
        } else if (can_het_1d) {
            // Whole-machine 1D MSB-256 hetero sort
            st = ensure_gpu_prepared_locked(plan, NULL, 0u);
            if (st == BM_OK) {
                st = ensure_cpu_prepared_locked(plan, NULL, 0u);
            }
            if (st == BM_OK) {
                st = run_hetero_1d_msb_locked(plan, ki, vi, ko, vo, gpu_ns_out);
            }
        } else {
            // Whole-machine batched hetero: GPU [0, gb) + CPU [gb, batch)
            st = ensure_gpu_prepared_locked(plan, NULL, 0u);
            if (st == BM_OK) {
                st = ensure_cpu_prepared_locked(plan, NULL, 0u);
            }
            if (st == BM_OK) {
                uint32_t b = d->batch;
                uint32_t gb = (uint32_t)(plan->gpu_frac * (double)b + 0.5);
                if (gb < 1u) {
                    gb = 1u;
                }
                if (gb >= b) {
                    gb = b - 1u;
                }
                uint32_t cb_cnt = b - gb;

                id<MTLCommandBuffer> cb =
                    [plan->queue commandBufferWithUnretainedReferences];
                if (cb == nil) {
                    st = BM_ERR_METAL;
                } else {
                    st = encode_gpu_range_locked(plan, cb, ki, 0u, vi, 0u, ko,
                                                 0u, vo, 0u, 0u, gb);
                }
                if (st == BM_OK) {
                    bool need_ts =
                        (gpu_ns_out != NULL || plan->hetero_calls < 3u);
                    uint64_t sig = 0u;
                    if (!need_ts) {
                        sig = ++plan->event_val;
                        [cb encodeSignalEvent:plan->event value:sig];
                    }
                    uint64_t t0 = bm_cpu_now_ns();
                    [cb commit];

                    bm_status cpu_st = bm_cpu_sort_run_range(
                        plan->cpu, ki.contents,
                        vi != nil ? (const uint32_t *)vi.contents : NULL,
                        ko != nil ? ko.contents : NULL,
                        vo != nil ? (uint32_t *)vo.contents : NULL, gb, cb_cnt);
                    uint64_t t_cpu = bm_cpu_now_ns() - t0;

                    bm_status gpu_st = BM_OK;
                    double gpu_dur_ns = 0.0;
                    if (need_ts) {
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            gpu_st = BM_ERR_METAL;
                        } else if (cb.GPUEndTime > cb.GPUStartTime) {
                            gpu_dur_ns =
                                (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                            if (gpu_ns_out != NULL) {
                                *gpu_ns_out = gpu_dur_ns;
                            }
                        }
                    } else {
                        gpu_st = wait_cb_event(plan->event, sig, cb);
                    }
                    uint64_t t_gpu = bm_cpu_now_ns() - t0;

                    if (cpu_st != BM_OK) {
                        st = cpu_st;
                    } else if (gpu_st != BM_OK) {
                        st = gpu_st;
                    } else if (t_cpu > 0u && t_gpu > 0u) {
                        const double t_launch = 55000.0;
                        double obs_cpu = (double)t_cpu / (double)cb_cnt;
                        if (plan->c_cpu_ns <= 0.0) {
                            plan->c_cpu_ns = obs_cpu;
                        } else {
                            plan->c_cpu_ns =
                                0.7 * plan->c_cpu_ns + 0.3 * obs_cpu;
                        }
                        if (need_ts && gpu_dur_ns > 0.0) {
                            double obs_gpu = gpu_dur_ns / (double)gb;
                            if (plan->c_gpu_ns <= 0.0) {
                                plan->c_gpu_ns = obs_gpu;
                            } else {
                                plan->c_gpu_ns =
                                    0.5 * plan->c_gpu_ns + 0.5 * obs_gpu;
                            }
                            double denom =
                                (plan->c_gpu_ns + plan->c_cpu_ns) * (double)b;
                            if (denom > 0.0) {
                                double f_tgt =
                                    (plan->c_cpu_ns * (double)b - t_launch) /
                                    denom;
                                if (f_tgt < 0.25) {
                                    f_tgt = 0.25;
                                } else if (f_tgt > 0.92) {
                                    f_tgt = 0.92;
                                }
                                plan->gpu_frac = f_tgt;
                            }
                        } else if (plan->c_cpu_ns > 0.0 &&
                                   plan->c_gpu_ns > 0.0) {
                            int64_t wait_ns = (int64_t)t_gpu - (int64_t)t_cpu;
                            double step = 1.0 / (double)b;
                            if ((double)wait_ns > plan->c_cpu_ns * 0.9 &&
                                gb > 1u) {
                                plan->gpu_frac -= step;
                                if (plan->gpu_frac < 0.25) {
                                    plan->gpu_frac = 0.25;
                                }
                            } else if (wait_ns < 2000 &&
                                       (double)t_cpu >
                                           (t_launch +
                                            plan->c_gpu_ns * (double)(gb + 1u)) *
                                               1.1 &&
                                       gb + 1u < b) {
                                plan->gpu_frac += step;
                                if (plan->gpu_frac > 0.92) {
                                    plan->gpu_frac = 0.92;
                                }
                            }
                        }
                        if (plan->hetero_calls < 1000u) {
                            plan->hetero_calls++;
                        }
                    }
                }
            }
        }

        pthread_mutex_unlock(&plan->lock);
        return st;
    }
}
