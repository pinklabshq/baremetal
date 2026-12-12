// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdio.h>

#include "gpu_gemm.h"

// The kernel, built with preprocessor macros naming the element types and
// every field of the tile.
static const char gemm_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "#define WM (GEMM_BM / GEMM_SGM)\n"
    "#define WN (GEMM_BN / GEMM_SGN)\n"
    "#define TM (WM / 8)\n"
    "#define TN (WN / 8)\n"
    "#define THREADS (GEMM_SGM * GEMM_SGN * 32)\n"
    "#define LDA (GEMM_BK + GEMM_PAD_SMEM)\n"
    "#define LDB (GEMM_BN + GEMM_PAD_SMEM)\n"
    "#define A_TOTAL (GEMM_BM * GEMM_BK / GEMM_VEC)\n"
    "#define B_TOTAL (GEMM_BK * GEMM_BN / GEMM_VEC)\n"
    "#define A_VECS ((A_TOTAL + THREADS - 1) / THREADS)\n"
    "#define B_VECS ((B_TOTAL + THREADS - 1) / THREADS)\n"
    "#define A_OWNS(idx) (A_TOTAL % THREADS == 0 || (idx) < A_TOTAL)\n"
    "#define B_OWNS(idx) (B_TOTAL % THREADS == 0 || (idx) < B_TOTAL)\n"
    "#define STAGE_ELEMS (GEMM_BM * LDA + GEMM_BK * LDB)\n"
    "#define STAGED_ELEMS (STAGE_ELEMS * GEMM_STAGES)\n"
    "#define C_STRIDE (GEMM_BN + GEMM_PAD_SMEM)\n"
    "#define C_BAND (GEMM_OUT_F32 \\\n"
    "                    ? ((GEMM_BM * C_STRIDE <= STAGED_ELEMS || GEMM_BM <= 32 || \\\n"
    "                        GEMM_SGM % 2 != 0) ? GEMM_BM : GEMM_BM / 2) \\\n"
    "                    : (GEMM_BM > 32 && GEMM_BK > 8 && GEMM_SGM % 2 == 0 \\\n"
    "                           ? GEMM_BM / 2 : GEMM_BM))\n"
    "#define C_ROUNDS (GEMM_BM / C_BAND)\n"
    "#define OUT_SLOTS (GEMM_DIRECT ? GEMM_SGM * GEMM_SGN * 64 : C_BAND * C_STRIDE)\n"
    "#define SMEM_WORDS (STAGED_ELEMS * sizeof(T) / 4 > OUT_SLOTS \\\n"
    "                        ? STAGED_ELEMS * sizeof(T) / 4 : OUT_SLOTS)\n"
    "// A staged load of GEMM_VEC elements at a 16-byte boundary, or two\n"
    "// packed_half4 loads when staging 8 halfs from unaligned rows.\n"
    "// Whether a staged vector lies wholly inside A or B, so it can be read\n"
    "// whole. A product the tile divides answers once a block; one with part\n"
    "// blocks keeps the answer for each vector, worked out before the k loop.\n"
    "#if GEMM_RAGGED\n"
    "#define A_IN(v) a_in[v]\n"
    "#define B_IN(v) b_in[v]\n"
    "#else\n"
    "#define A_IN(v) inside_m\n"
    "#define B_IN(v) inside_n\n"
    "#endif\n"
    "#if GEMM_VEC == 8\n"
    "#if GEMM_UNALIGNED_VEC8\n"
    "#define LOAD_FAST(p) TV(vec<T, 4>(*(device const GEMM_P4 *)(p)), \\\n"
    "                        vec<T, 4>(*(device const GEMM_P4 *)((p) + 4)))\n"
    "#else\n"
    "#define LOAD_FAST(p) TV(*(device const TV *)(p))\n"
    "#endif\n"
    "#if GEMM_UNALIGNED_A\n"
    "#define LOAD_FAST_A(p) TV(vec<T, 4>(*(device const GEMM_P4 *)(p)), \\\n"
    "                          vec<T, 4>(*(device const GEMM_P4 *)((p) + 4)))\n"
    "#else\n"
    "#define LOAD_FAST_A(p) TV(*(device const TV *)(p))\n"
    "#endif\n"
    "#if GEMM_UNALIGNED_B\n"
    "#define LOAD_FAST_B(p) TV(vec<T, 4>(*(device const GEMM_P4 *)(p)), \\\n"
    "                          vec<T, 4>(*(device const GEMM_P4 *)((p) + 4)))\n"
    "#else\n"
    "#define LOAD_FAST_B(p) TV(*(device const TV *)(p))\n"
    "#endif\n"
    "#else\n"
    "#define LOAD_FAST(p) TV(*(device const GEMM_P4 *)(p))\n"
    "#define LOAD_FAST_A(p) LOAD_FAST(p)\n"
    "#define LOAD_FAST_B(p) LOAD_FAST(p)\n"
    "#endif\n"
    "\n"
    "#if GEMM_UNROLL_KK\n"
    "#define GEMM_MULTIPLY_STEP GEMM_MULTIPLY_ALL_KK\n"
    "#else\n"
    "#define GEMM_MULTIPLY_STEP for (uint kk = 0; kk < GEMM_BK; kk += 8) { GEMM_MULTIPLY_SUMS }\n"
    "#endif\n"
    "\n"
    "typedef GEMM_T T;\n"
    "typedef vec<T, GEMM_VEC> TV;\n"
    "typedef vec<GEMM_OUT, 8> T8;\n"
    "typedef vec<T, 4> T4;\n"
    "\n"
    "struct gemm_shape {\n"
    "    uint m;\n"
    "    uint n;\n"
    "    uint k;\n"
    "    uint tiles_m;\n"
    "    uint tiles_n;\n"
    "#if GEMM_SHIFT\n"
    "    uint row_base;\n"
    "    uint col_base;\n"
    "#endif\n"
    "#if GEMM_SPLIT_K\n"
    "    uint k_q;\n"
    "    uint k_r;\n"
    "#endif\n"
    "};\n"
    "\n"
    "static inline TV load_vec(device const T *p, uint row, uint rows, uint col,\n"
    "                          uint cols, uint ld)\n"
    "{\n"
    "#if GEMM_EDGE_VEC && (GEMM_BM >= 16 || GEMM_BN >= 16)\n"
    "    if (row >= rows || col >= cols) {\n"
    "        return TV(0);\n"
    "    }\n"
    "    device const T *r = p + row * ld + col;\n"
    "    if (col + GEMM_VEC <= cols) {\n"
    "        return LOAD_FAST(r);\n"
    "    }\n"
    "    TV v = TV(0);\n"
    "    for (uint e = 0; e < GEMM_VEC; e++) {\n"
    "        if (col + e < cols) {\n"
    "            v[e] = r[e];\n"
    "        }\n"
    "    }\n"
    "    return v;\n"
    "#else\n"
    "    TV v = TV(0);\n"
    "    if (row < rows) {\n"
    "        device const T *r = p + row * ld;\n"
    "        for (uint e = 0; e < GEMM_VEC; e++) {\n"
    "            if (col + e < cols) {\n"
    "                v[e] = r[col + e];\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    return v;\n"
    "#endif\n"
    "}\n"
    "\n"
    "static inline void store_blocks(threadgroup T *stage, ushort tid,\n"
    "                                thread TV *ra, thread TV *rb)\n"
    "{\n"
    "    threadgroup T *as = stage;\n"
    "    threadgroup T *bs = stage + GEMM_BM * LDA;\n"
    "    for (uint v = 0; v < A_VECS; v++) {\n"
    "        uint idx = tid + v * THREADS;\n"
    "        uint r = idx / (GEMM_BK / GEMM_VEC);\n"
    "        uint q = (idx % (GEMM_BK / GEMM_VEC)) * GEMM_VEC;\n"
    "        if (A_OWNS(idx)) {\n"
    "            *(threadgroup TV *)(as + r * LDA + q) = ra[v];\n"
    "        }\n"
    "    }\n"
    "    for (uint v = 0; v < B_VECS; v++) {\n"
    "        uint idx = tid + v * THREADS;\n"
    "        uint r = idx / (GEMM_BN / GEMM_VEC);\n"
    "        uint q = (idx % (GEMM_BN / GEMM_VEC)) * GEMM_VEC;\n"
    "        if (B_OWNS(idx)) {\n"
    "            *(threadgroup TV *)(bs + r * LDB + q) = rb[v];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "#if GEMM_DIRECT\n"
    "static inline void store_sum(simdgroup_matrix<float, 8, 8> sum,\n"
    "                             device float *c, constant gemm_shape &s,\n"
    "                             uint r0, uint c0, threadgroup float *mine,\n"
    "                             ushort slot)\n"
    "{\n"
    "    if (r0 + 8 <= s.m && c0 + 8 <= s.n) {\n"
    "        simdgroup_store(sum, c + r0 * s.n + c0, s.n);\n"
    "        return;\n"
    "    }\n"
    "    if (r0 >= s.m || c0 >= s.n) {\n"
    "        return;\n"
    "    }\n"
    "    simdgroup_store(sum, mine, 8);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint e = slot; e < 64; e += 32) {\n"
    "        uint r = r0 + e / 8;\n"
    "        uint col = c0 + e % 8;\n"
    "        if (r < s.m && col < s.n) {\n"
    "            c[r * s.n + col] = mine[e];\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "#else\n"
    "static inline void keep_sum(simdgroup_matrix<float, 8, 8> sum,\n"
    "                            threadgroup float *cblk, uint row, uint col)\n"
    "{\n"
    "    simdgroup_store(sum, cblk + row * C_STRIDE + col, C_STRIDE);\n"
    "}\n"
    "\n"
    "static inline void store_band(device GEMM_OUT *c, constant gemm_shape &s,\n"
    "                              threadgroup const float *cblk, uint r0,\n"
    "                              uint c0, ushort tid)\n"
    "{\n"
    "#if GEMM_OUT_F32\n"
    "    uint per_row4 = GEMM_BN / 4;\n"
    "    if (r0 + C_BAND <= s.m && c0 + GEMM_BN <= s.n && s.n % 4 == 0) {\n"
    "        for (uint idx = tid; idx < C_BAND * per_row4; idx += THREADS) {\n"
    "            uint lr = idx / per_row4;\n"
    "            uint lc = (idx - lr * per_row4) * 4;\n"
    "            *(device float4 *)(c + (r0 + lr) * s.n + c0 + lc) =\n"
    "                *(threadgroup const float4 *)(cblk + lr * C_STRIDE + lc);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (c0 + GEMM_BN <= s.n) {\n"
    "        for (uint idx = tid; idx < C_BAND * per_row4; idx += THREADS) {\n"
    "            uint lr = idx / per_row4;\n"
    "            if (r0 + lr < s.m) {\n"
    "                uint lc = (idx - lr * per_row4) * 4;\n"
    "                float4 v = *(threadgroup const float4 *)(cblk + lr * C_STRIDE + lc);\n"
    "                *(device packed_float4 *)(c + (r0 + lr) * s.n + c0 + lc) =\n"
    "                    packed_float4(v.x, v.y, v.z, v.w);\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    for (uint idx = tid; idx < C_BAND * GEMM_BN; idx += THREADS) {\n"
    "        uint lr = idx / GEMM_BN;\n"
    "        uint lc = idx - lr * GEMM_BN;\n"
    "        if (r0 + lr < s.m && c0 + lc < s.n) {\n"
    "            c[(r0 + lr) * s.n + c0 + lc] = cblk[lr * C_STRIDE + lc];\n"
    "        }\n"
    "    }\n"
    "#else\n"
    "    uint per_row = GEMM_BN / 8;\n"
    "    if (r0 + C_BAND <= s.m && c0 + GEMM_BN <= s.n && s.n % 8 == 0) {\n"
    "        for (uint idx = tid; idx < C_BAND * per_row; idx += THREADS) {\n"
    "            uint lr = idx / per_row;\n"
    "            uint lc = (idx - lr * per_row) * 8;\n"
    "            threadgroup const float *e = cblk + lr * C_STRIDE + lc;\n"
    "            *(device T8 *)(c + (r0 + lr) * s.n + c0 + lc) =\n"
    "                T8(GEMM_OUT(e[0]), GEMM_OUT(e[1]), GEMM_OUT(e[2]),\n"
    "                   GEMM_OUT(e[3]), GEMM_OUT(e[4]), GEMM_OUT(e[5]),\n"
    "                   GEMM_OUT(e[6]), GEMM_OUT(e[7]));\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "#if GEMM_EDGE_VEC\n"
    "    if (c0 + GEMM_BN <= s.n) {\n"
    "        uint per_row4 = GEMM_BN / 4;\n"
    "        for (uint idx = tid; idx < C_BAND * per_row4; idx += THREADS) {\n"
    "            uint lr = idx / per_row4;\n"
    "            if (r0 + lr < s.m) {\n"
    "                uint lc = (idx - lr * per_row4) * 4;\n"
    "                threadgroup const float *e = cblk + lr * C_STRIDE + lc;\n"
    "                *(device GEMM_P4 *)(c + (r0 + lr) * s.n + c0 + lc) =\n"
    "                    GEMM_P4(GEMM_OUT(e[0]), GEMM_OUT(e[1]),\n"
    "                            GEMM_OUT(e[2]), GEMM_OUT(e[3]));\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "#endif\n"
    "    for (uint idx = tid; idx < C_BAND * GEMM_BN; idx += THREADS) {\n"
    "        uint lr = idx / GEMM_BN;\n"
    "        uint lc = idx - lr * GEMM_BN;\n"
    "        if (r0 + lr < s.m && c0 + lc < s.n) {\n"
    "            c[(r0 + lr) * s.n + c0 + lc] =\n"
    "                GEMM_OUT(cblk[lr * C_STRIDE + lc]);\n"
    "        }\n"
    "    }\n"
    "#endif\n"
    "}\n"
    "#endif\n"
    "\n"
    "kernel void gemm(device const T *a [[buffer(0)]],\n"
    "                 device const T *b [[buffer(1)]],\n"
    "                 device GEMM_OUT *c [[buffer(2)]],\n"
    "                 constant gemm_shape &s [[buffer(3)]],\n"
    "#if GEMM_SPLIT_K\n"
    "                 uint2 tg_pos [[threadgroup_position_in_grid]],\n"
    "#else\n"
    "                 uint group [[threadgroup_position_in_grid]],\n"
    "#endif\n"
    "                 ushort tid [[thread_index_in_threadgroup]],\n"
    "                 ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "#if GEMM_SPLIT_K\n"
    "    uint group = tg_pos.x;\n"
    "    uint slice = tg_pos.y;\n"
    "#endif\n"
    "#if GEMM_VEC == 8 || GEMM_OUT_F32\n"
    "    threadgroup float4 smem_vec[(SMEM_WORDS + 3) / 4];\n"
    "    threadgroup float *smem = (threadgroup float *)smem_vec;\n"
    "    threadgroup T *stage = (threadgroup T *)smem_vec;\n"
    "#else\n"
    "    threadgroup float smem[SMEM_WORDS];\n"
    "    threadgroup T *stage = (threadgroup T *)smem;\n"
    "#endif\n"
    "\n"
    "    uint span = GEMM_SWIZZLE * s.tiles_n;\n"
    "    uint band = group / span;\n"
    "    uint first = band * GEMM_SWIZZLE;\n"
    "    uint rows = min((uint)GEMM_SWIZZLE, s.tiles_m - first);\n"
    "    uint within = group - band * span;\n"
    "#if GEMM_SHIFT\n"
    "    uint row0 = s.row_base + (first + within % rows) * GEMM_BM;\n"
    "    uint col0 = s.col_base + (within / rows) * GEMM_BN;\n"
    "#else\n"
    "    uint row0 = (first + within % rows) * GEMM_BM;\n"
    "    uint col0 = (within / rows) * GEMM_BN;\n"
    "#endif\n"
    "\n"
    "    bool inside_m = row0 + GEMM_BM <= s.m;\n"
    "    bool inside_n = col0 + GEMM_BN <= s.n;\n"
    "    uint sg_row = sg / GEMM_SGN;\n"
    "    uint sg_col = sg % GEMM_SGN;\n"
    "\n"
    "    GEMM_DECLARE_SUMS\n"
    "\n"
    "    TV ra[A_VECS];\n"
    "    TV rb[B_VECS];\n"
    "    device const T *ap[A_VECS];\n"
    "    device const T *bp[B_VECS];\n"
    "    uint ao[A_VECS];\n"
    "    uint bo[B_VECS];\n"
    "#if GEMM_RAGGED\n"
    "    bool a_in[A_VECS];\n"
    "    bool b_in[B_VECS];\n"
    "#endif\n"
    "    for (uint v = 0; v < A_VECS; v++) {\n"
    "        uint idx = tid + v * THREADS;\n"
    "        uint r = idx / (GEMM_BK / GEMM_VEC);\n"
    "        uint q = (idx % (GEMM_BK / GEMM_VEC)) * GEMM_VEC;\n"
    "#if GEMM_RAGGED\n"
    "        a_in[v] = row0 + r < s.m;\n"
    "#endif\n"
    "        ap[v] = a + (row0 + r) * s.k + q;\n"
    "        ao[v] = r * LDA + q;\n"
    "    }\n"
    "    for (uint v = 0; v < B_VECS; v++) {\n"
    "        uint idx = tid + v * THREADS;\n"
    "        uint r = idx / (GEMM_BN / GEMM_VEC);\n"
    "        uint q = (idx % (GEMM_BN / GEMM_VEC)) * GEMM_VEC;\n"
    "#if GEMM_RAGGED\n"
    "        b_in[v] = col0 + q + GEMM_VEC <= s.n;\n"
    "#endif\n"
    "        bp[v] = b + r * s.n + col0 + q;\n"
    "        bo[v] = r * LDB + q;\n"
    "    }\n"
    "#if GEMM_SPLIT_K\n"
    "    uint step0 = slice * s.k_q + min(slice, s.k_r);\n"
    "    uint step1 = step0 + s.k_q + (slice < s.k_r ? 1u : 0u);\n"
    "    ulong k_start_u = ulong(step0) * ulong(GEMM_BK);\n"
    "    ulong k_end_u = ulong(step1) * ulong(GEMM_BK);\n"
    "    uint k_start = k_start_u < ulong(s.k) ? uint(k_start_u) : s.k;\n"
    "    uint k_end = k_end_u < ulong(s.k) ? uint(k_end_u) : s.k;\n"
    "    if (k_start < k_end) {\n"
    "#if GEMM_FAST_K && GEMM_STAGES == 2 && !GEMM_EDGE_K\n"
    "        if (inside_m && inside_n && k_end - k_start >= GEMM_BK) {\n"
    "            for (uint v = 0; v < A_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (A_OWNS(idx)) {\n"
    "                    ra[v] = LOAD_FAST_A(ap[v] + k_start);\n"
    "                }\n"
    "            }\n"
    "            for (uint v = 0; v < B_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (B_OWNS(idx)) {\n"
    "                    rb[v] = LOAD_FAST_B(bp[v] + k_start * s.n);\n"
    "                }\n"
    "            }\n"
    "            store_blocks(stage, tid, ra, rb);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint full_steps = (k_end - k_start) / GEMM_BK;\n"
    "            uint current = 0;\n"
    "            uint step = 0;\n"
    "            for (; step + 1 < full_steps; step++) {\n"
    "                uint knext = k_start + (step + 1) * GEMM_BK;\n"
    "                for (uint v = 0; v < A_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (A_OWNS(idx)) {\n"
    "                        ra[v] = LOAD_FAST_A(ap[v] + knext);\n"
    "                    }\n"
    "                }\n"
    "                for (uint v = 0; v < B_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (B_OWNS(idx)) {\n"
    "                        rb[v] = LOAD_FAST_B(bp[v] + knext * s.n);\n"
    "                    }\n"
    "                }\n"
    "                threadgroup const T *staged = stage + current * STAGE_ELEMS;\n"
    "                threadgroup const T *as = staged + sg_row * WM * LDA;\n"
    "                threadgroup const T *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "                GEMM_MULTIPLY_STEP\n"
    "                current ^= 1;\n"
    "                store_blocks(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            for (uint k0 = k_start + step * GEMM_BK; k0 < k_end; k0 += GEMM_BK) {\n"
    "                bool more = k0 + GEMM_BK < k_end;\n"
    "                if (more) {\n"
    "                    bool next_full = k_end - k0 >= 2 * GEMM_BK;\n"
    "                    for (uint v = 0; v < A_VECS; v++) {\n"
    "                        uint idx = tid + v * THREADS;\n"
    "                        if (A_OWNS(idx)) {\n"
    "                            ra[v] = next_full\n"
    "                                        ? LOAD_FAST_A(ap[v] + k0 + GEMM_BK)\n"
    "                                        : load_vec(a, row0 + ao[v] / LDA, s.m,\n"
    "                                                   k0 + GEMM_BK + ao[v] % LDA,\n"
    "                                                   k_end, s.k);\n"
    "                        }\n"
    "                    }\n"
    "                    for (uint v = 0; v < B_VECS; v++) {\n"
    "                        uint idx = tid + v * THREADS;\n"
    "                        if (B_OWNS(idx)) {\n"
    "                            rb[v] = next_full\n"
    "                                        ? LOAD_FAST_B(bp[v] +\n"
    "                                                      (k0 + GEMM_BK) * s.n)\n"
    "                                        : load_vec(b,\n"
    "                                                   k0 + GEMM_BK + bo[v] / LDB,\n"
    "                                                   k_end, col0 + bo[v] % LDB,\n"
    "                                                   s.n, s.n);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                threadgroup const T *staged = stage + current * STAGE_ELEMS;\n"
    "                threadgroup const T *as = staged + sg_row * WM * LDA;\n"
    "                threadgroup const T *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "                GEMM_MULTIPLY_STEP\n"
    "                if (more) {\n"
    "                    current ^= 1;\n"
    "                    store_blocks(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        } else {\n"
    "#endif\n"
    "        bool first_full = k_end - k_start >= GEMM_BK;\n"
    "        for (uint v = 0; v < A_VECS; v++) {\n"
    "            uint idx = tid + v * THREADS;\n"
    "            if (A_OWNS(idx)) {\n"
    "                ra[v] = A_IN(v) && first_full\n"
    "                            ? LOAD_FAST_A(ap[v] + k_start)\n"
    "                            : load_vec(a, row0 + ao[v] / LDA, s.m,\n"
    "                                       k_start + ao[v] % LDA, k_end,\n"
    "                                       s.k);\n"
    "            }\n"
    "        }\n"
    "        for (uint v = 0; v < B_VECS; v++) {\n"
    "            uint idx = tid + v * THREADS;\n"
    "            if (B_OWNS(idx)) {\n"
    "                rb[v] = B_IN(v) && first_full\n"
    "                            ? LOAD_FAST_B(bp[v] + k_start * s.n)\n"
    "                            : load_vec(b, k_start + bo[v] / LDB, k_end,\n"
    "                                       col0 + bo[v] % LDB, s.n, s.n);\n"
    "            }\n"
    "        }\n"
    "        store_blocks(stage, tid, ra, rb);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint current = 0;\n"
    "        for (uint k0 = k_start; k0 < k_end; k0 += GEMM_BK) {\n"
    "            bool more = k0 + GEMM_BK < k_end;\n"
    "            if (more) {\n"
    "                bool next_full = k_end - k0 >= 2 * GEMM_BK;\n"
    "                for (uint v = 0; v < A_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (A_OWNS(idx)) {\n"
    "                        ra[v] = A_IN(v) && next_full\n"
    "                                    ? LOAD_FAST_A(ap[v] + k0 + GEMM_BK)\n"
    "                                    : load_vec(a, row0 + ao[v] / LDA, s.m,\n"
    "                                               k0 + GEMM_BK + ao[v] % LDA,\n"
    "                                               k_end, s.k);\n"
    "                    }\n"
    "                }\n"
    "                for (uint v = 0; v < B_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (B_OWNS(idx)) {\n"
    "                        rb[v] = B_IN(v) && next_full\n"
    "                                    ? LOAD_FAST_B(bp[v] +\n"
    "                                                  (k0 + GEMM_BK) * s.n)\n"
    "                                    : load_vec(b,\n"
    "                                               k0 + GEMM_BK + bo[v] / LDB,\n"
    "                                               k_end, col0 + bo[v] % LDB,\n"
    "                                               s.n, s.n);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup const T *staged = stage + current * STAGE_ELEMS;\n"
    "            threadgroup const T *as = staged + sg_row * WM * LDA;\n"
    "            threadgroup const T *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "#if GEMM_EDGE_K\n"
    "            for (uint kk = 0; kk < GEMM_BK; kk += 8) {\n"
    "                if (kk == 0 || k0 + kk < k_end) {\n"
    "                    GEMM_MULTIPLY_SUMS\n"
    "                }\n"
    "            }\n"
    "#else\n"
    "            GEMM_MULTIPLY_STEP\n"
    "#endif\n"
    "            if (more) {\n"
    "#if GEMM_STAGES == 2\n"
    "                current ^= 1;\n"
    "#else\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#endif\n"
    "                store_blocks(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "#if GEMM_FAST_K && GEMM_STAGES == 2 && !GEMM_EDGE_K\n"
    "        }\n"
    "#endif\n"
    "    }\n"
    "#else\n"
    "#if GEMM_FAST_K && GEMM_STAGES == 2 && !GEMM_EDGE_K\n"
    "    if (inside_m && inside_n && s.k >= GEMM_BK) {\n"
    "        for (uint v = 0; v < A_VECS; v++) {\n"
    "            uint idx = tid + v * THREADS;\n"
    "            if (A_OWNS(idx)) {\n"
    "                ra[v] = LOAD_FAST_A(ap[v]);\n"
    "            }\n"
    "        }\n"
    "        for (uint v = 0; v < B_VECS; v++) {\n"
    "            uint idx = tid + v * THREADS;\n"
    "            if (B_OWNS(idx)) {\n"
    "                rb[v] = LOAD_FAST_B(bp[v]);\n"
    "            }\n"
    "        }\n"
    "        store_blocks(stage, tid, ra, rb);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint full_steps = s.k / GEMM_BK;\n"
    "        uint current = 0;\n"
    "        uint step = 0;\n"
    "#if GEMM_UNROLL_2X\n"
    "        for (; step + 2 < full_steps; step += 2) {\n"
    "            uint k1 = (step + 1) * GEMM_BK;\n"
    "            for (uint v = 0; v < A_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (A_OWNS(idx)) {\n"
    "                    ra[v] = LOAD_FAST_A(ap[v] + k1);\n"
    "                }\n"
    "            }\n"
    "            for (uint v = 0; v < B_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (B_OWNS(idx)) {\n"
    "                    rb[v] = LOAD_FAST_B(bp[v] + k1 * s.n);\n"
    "                }\n"
    "            }\n"
    "            {\n"
    "                threadgroup const T *as = stage + sg_row * WM * LDA;\n"
    "                threadgroup const T *bs = stage + GEMM_BM * LDA + sg_col * WN;\n"
    "                GEMM_MULTIPLY_STEP\n"
    "            }\n"
    "            store_blocks(stage + STAGE_ELEMS, tid, ra, rb);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint k2 = (step + 2) * GEMM_BK;\n"
    "            for (uint v = 0; v < A_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (A_OWNS(idx)) {\n"
    "                    ra[v] = LOAD_FAST_A(ap[v] + k2);\n"
    "                }\n"
    "            }\n"
    "            for (uint v = 0; v < B_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (B_OWNS(idx)) {\n"
    "                    rb[v] = LOAD_FAST_B(bp[v] + k2 * s.n);\n"
    "                }\n"
    "            }\n"
    "            {\n"
    "                threadgroup const T *as = stage + STAGE_ELEMS + sg_row * WM * LDA;\n"
    "                threadgroup const T *bs = stage + STAGE_ELEMS + GEMM_BM * LDA + sg_col * WN;\n"
    "                GEMM_MULTIPLY_STEP\n"
    "            }\n"
    "            store_blocks(stage, tid, ra, rb);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "#else\n"
    "        for (; step + 1 < full_steps; step++) {\n"
    "            uint knext = (step + 1) * GEMM_BK;\n"
    "            for (uint v = 0; v < A_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (A_OWNS(idx)) {\n"
    "                    ra[v] = LOAD_FAST_A(ap[v] + knext);\n"
    "                }\n"
    "            }\n"
    "            for (uint v = 0; v < B_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (B_OWNS(idx)) {\n"
    "                    rb[v] = LOAD_FAST_B(bp[v] + knext * s.n);\n"
    "                }\n"
    "            }\n"
    "            threadgroup const T *staged = stage + current * STAGE_ELEMS;\n"
    "            threadgroup const T *as = staged + sg_row * WM * LDA;\n"
    "            threadgroup const T *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "            GEMM_MULTIPLY_STEP\n"
    "            current ^= 1;\n"
    "            store_blocks(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "#endif\n"
    "        for (uint k0 = step * GEMM_BK; k0 < s.k; k0 += GEMM_BK) {\n"
    "            bool more = k0 + GEMM_BK < s.k;\n"
    "            if (more) {\n"
    "                bool next_full = k0 + 2 * GEMM_BK <= s.k;\n"
    "                for (uint v = 0; v < A_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (A_OWNS(idx)) {\n"
    "                        ra[v] = next_full\n"
    "                                    ? LOAD_FAST_A(ap[v] + k0 + GEMM_BK)\n"
    "                                    : load_vec(a, row0 + ao[v] / LDA, s.m,\n"
    "                                               k0 + GEMM_BK + ao[v] % LDA,\n"
    "                                               s.k, s.k);\n"
    "                    }\n"
    "                }\n"
    "                for (uint v = 0; v < B_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (B_OWNS(idx)) {\n"
    "                        rb[v] = next_full\n"
    "                                    ? LOAD_FAST_B(bp[v] +\n"
    "                                                  (k0 + GEMM_BK) * s.n)\n"
    "                                    : load_vec(b, k0 + GEMM_BK + bo[v] / LDB,\n"
    "                                               s.k, col0 + bo[v] % LDB, s.n,\n"
    "                                               s.n);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup const T *staged = stage + current * STAGE_ELEMS;\n"
    "            threadgroup const T *as = staged + sg_row * WM * LDA;\n"
    "            threadgroup const T *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "            GEMM_MULTIPLY_STEP\n"
    "            if (more) {\n"
    "                current ^= 1;\n"
    "                store_blocks(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "#if GEMM_RAGGED\n"
    "    } else if (s.k >= GEMM_BK) {\n"
    "        for (uint v = 0; v < A_VECS; v++) {\n"
    "            uint idx = tid + v * THREADS;\n"
    "            if (A_OWNS(idx)) {\n"
    "                ra[v] = a_in[v] ? LOAD_FAST_A(ap[v]) : TV(0);\n"
    "            }\n"
    "        }\n"
    "        for (uint v = 0; v < B_VECS; v++) {\n"
    "            uint idx = tid + v * THREADS;\n"
    "            if (B_OWNS(idx)) {\n"
    "                rb[v] = b_in[v] ? LOAD_FAST_B(bp[v])\n"
    "                                : load_vec(b, bo[v] / LDB, s.k,\n"
    "                                           col0 + bo[v] % LDB, s.n, s.n);\n"
    "            }\n"
    "        }\n"
    "        store_blocks(stage, tid, ra, rb);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint full_steps = s.k / GEMM_BK;\n"
    "        uint current = 0;\n"
    "        uint step = 0;\n"
    "        for (; step + 1 < full_steps; step++) {\n"
    "            uint knext = (step + 1) * GEMM_BK;\n"
    "            for (uint v = 0; v < A_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (A_OWNS(idx)) {\n"
    "                    ra[v] = a_in[v] ? LOAD_FAST_A(ap[v] + knext) : TV(0);\n"
    "                }\n"
    "            }\n"
    "            for (uint v = 0; v < B_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (B_OWNS(idx)) {\n"
    "                    rb[v] = b_in[v]\n"
    "                                ? LOAD_FAST_B(bp[v] + knext * s.n)\n"
    "                                : load_vec(b, knext + bo[v] / LDB, s.k,\n"
    "                                           col0 + bo[v] % LDB, s.n, s.n);\n"
    "                }\n"
    "            }\n"
    "            threadgroup const T *staged = stage + current * STAGE_ELEMS;\n"
    "            threadgroup const T *as = staged + sg_row * WM * LDA;\n"
    "            threadgroup const T *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "            GEMM_MULTIPLY_STEP\n"
    "            current ^= 1;\n"
    "            store_blocks(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        for (uint k0 = step * GEMM_BK; k0 < s.k; k0 += GEMM_BK) {\n"
    "            bool more = k0 + GEMM_BK < s.k;\n"
    "            if (more) {\n"
    "                bool next_full = k0 + 2 * GEMM_BK <= s.k;\n"
    "                for (uint v = 0; v < A_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (A_OWNS(idx)) {\n"
    "                        ra[v] = a_in[v] && next_full\n"
    "                                    ? LOAD_FAST_A(ap[v] + k0 + GEMM_BK)\n"
    "                                    : load_vec(a, row0 + ao[v] / LDA, s.m,\n"
    "                                               k0 + GEMM_BK + ao[v] % LDA,\n"
    "                                               s.k, s.k);\n"
    "                    }\n"
    "                }\n"
    "                for (uint v = 0; v < B_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (B_OWNS(idx)) {\n"
    "                        rb[v] = b_in[v] && next_full\n"
    "                                    ? LOAD_FAST_B(bp[v] +\n"
    "                                                  (k0 + GEMM_BK) * s.n)\n"
    "                                    : load_vec(b, k0 + GEMM_BK + bo[v] / LDB,\n"
    "                                               s.k, col0 + bo[v] % LDB, s.n,\n"
    "                                               s.n);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup const T *staged = stage + current * STAGE_ELEMS;\n"
    "            threadgroup const T *as = staged + sg_row * WM * LDA;\n"
    "            threadgroup const T *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "            GEMM_MULTIPLY_STEP\n"
    "            if (more) {\n"
    "                current ^= 1;\n"
    "                store_blocks(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "#endif\n"
    "    } else {\n"
    "#elif GEMM_FAST_K && GEMM_STAGES == 1 && !GEMM_EDGE_K\n"
    "    if (inside_m && inside_n && s.k >= GEMM_BK) {\n"
    "        for (uint v = 0; v < A_VECS; v++) {\n"
    "            uint idx = tid + v * THREADS;\n"
    "            if (A_OWNS(idx)) {\n"
    "                ra[v] = LOAD_FAST_A(ap[v]);\n"
    "            }\n"
    "        }\n"
    "        for (uint v = 0; v < B_VECS; v++) {\n"
    "            uint idx = tid + v * THREADS;\n"
    "            if (B_OWNS(idx)) {\n"
    "                rb[v] = LOAD_FAST_B(bp[v]);\n"
    "            }\n"
    "        }\n"
    "        store_blocks(stage, tid, ra, rb);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint full_steps = s.k / GEMM_BK;\n"
    "        uint step = 0;\n"
    "        for (; step + 1 < full_steps; step++) {\n"
    "            uint knext = (step + 1) * GEMM_BK;\n"
    "            for (uint v = 0; v < A_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (A_OWNS(idx)) {\n"
    "                    ra[v] = LOAD_FAST_A(ap[v] + knext);\n"
    "                }\n"
    "            }\n"
    "            for (uint v = 0; v < B_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (B_OWNS(idx)) {\n"
    "                    rb[v] = LOAD_FAST_B(bp[v] + knext * s.n);\n"
    "                }\n"
    "            }\n"
    "            threadgroup const T *as = stage + sg_row * WM * LDA;\n"
    "            threadgroup const T *bs = stage + GEMM_BM * LDA + sg_col * WN;\n"
    "            GEMM_MULTIPLY_STEP\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            store_blocks(stage, tid, ra, rb);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        for (uint k0 = step * GEMM_BK; k0 < s.k; k0 += GEMM_BK) {\n"
    "            bool more = k0 + GEMM_BK < s.k;\n"
    "            if (more) {\n"
    "                bool next_full = k0 + 2 * GEMM_BK <= s.k;\n"
    "                for (uint v = 0; v < A_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (A_OWNS(idx)) {\n"
    "                        ra[v] = next_full\n"
    "                                    ? LOAD_FAST_A(ap[v] + k0 + GEMM_BK)\n"
    "                                    : load_vec(a, row0 + ao[v] / LDA, s.m,\n"
    "                                               k0 + GEMM_BK + ao[v] % LDA,\n"
    "                                               s.k, s.k);\n"
    "                    }\n"
    "                }\n"
    "                for (uint v = 0; v < B_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (B_OWNS(idx)) {\n"
    "                        rb[v] = next_full\n"
    "                                    ? LOAD_FAST_B(bp[v] +\n"
    "                                                  (k0 + GEMM_BK) * s.n)\n"
    "                                    : load_vec(b, k0 + GEMM_BK + bo[v] / LDB,\n"
    "                                               s.k, col0 + bo[v] % LDB, s.n,\n"
    "                                               s.n);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup const T *as = stage + sg_row * WM * LDA;\n"
    "            threadgroup const T *bs = stage + GEMM_BM * LDA + sg_col * WN;\n"
    "            GEMM_MULTIPLY_STEP\n"
    "            if (more) {\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                store_blocks(stage, tid, ra, rb);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    } else {\n"
    "#endif\n"
    "    for (uint v = 0; v < A_VECS; v++) {\n"
    "        uint idx = tid + v * THREADS;\n"
    "        if (A_OWNS(idx)) {\n"
    "            ra[v] = A_IN(v) && GEMM_BK <= s.k\n"
    "                        ? LOAD_FAST_A(ap[v])\n"
    "                        : load_vec(a, row0 + ao[v] / LDA, s.m,\n"
    "                                   ao[v] % LDA, s.k, s.k);\n"
    "        }\n"
    "    }\n"
    "    for (uint v = 0; v < B_VECS; v++) {\n"
    "        uint idx = tid + v * THREADS;\n"
    "        if (B_OWNS(idx)) {\n"
    "            rb[v] = B_IN(v) && GEMM_BK <= s.k\n"
    "                        ? LOAD_FAST_B(bp[v])\n"
    "                        : load_vec(b, bo[v] / LDB, s.k,\n"
    "                                   col0 + bo[v] % LDB, s.n, s.n);\n"
    "        }\n"
    "    }\n"
    "    store_blocks(stage, tid, ra, rb);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint current = 0;\n"
    "    for (uint k0 = 0; k0 < s.k; k0 += GEMM_BK) {\n"
    "        bool more = k0 + GEMM_BK < s.k;\n"
    "        if (more) {\n"
    "            bool next_full = k0 + 2 * GEMM_BK <= s.k;\n"
    "            for (uint v = 0; v < A_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (A_OWNS(idx)) {\n"
    "                    ra[v] = A_IN(v) && next_full\n"
    "                                ? LOAD_FAST_A(ap[v] + k0 + GEMM_BK)\n"
    "                                : load_vec(a, row0 + ao[v] / LDA, s.m,\n"
    "                                           k0 + GEMM_BK + ao[v] % LDA, s.k,\n"
    "                                           s.k);\n"
    "                }\n"
    "            }\n"
    "            for (uint v = 0; v < B_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (B_OWNS(idx)) {\n"
    "                    rb[v] = B_IN(v) && next_full\n"
    "                                ? LOAD_FAST_B(bp[v] +\n"
    "                                              (k0 + GEMM_BK) * s.n)\n"
    "                                : load_vec(b, k0 + GEMM_BK + bo[v] / LDB,\n"
    "                                           s.k, col0 + bo[v] % LDB, s.n,\n"
    "                                           s.n);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup const T *staged = stage + current * STAGE_ELEMS;\n"
    "        threadgroup const T *as = staged + sg_row * WM * LDA;\n"
    "        threadgroup const T *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "#if GEMM_EDGE_K\n"
    "        for (uint kk = 0; kk < GEMM_BK; kk += 8) {\n"
    "            if (kk == 0 || k0 + kk < s.k) {\n"
    "                GEMM_MULTIPLY_SUMS\n"
    "            }\n"
    "        }\n"
    "#else\n"
    "        GEMM_MULTIPLY_STEP\n"
    "#endif\n"
    "        if (more) {\n"
    "#if GEMM_STAGES == 2\n"
    "            current ^= 1;\n"
    "#else\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#endif\n"
    "            store_blocks(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "#if GEMM_FAST_K && !GEMM_EDGE_K\n"
    "    }\n"
    "#endif\n"
    "#endif\n"
    "\n"
    "#if GEMM_DIRECT\n"
    "#if GEMM_SPLIT_K\n"
    "    c += ulong(slice) * ulong(s.m) * ulong(s.n);\n"
    "#endif\n"
    "    uint out_row = row0 + sg_row * WM;\n"
    "    uint out_col = col0 + sg_col * WN;\n"
    "    threadgroup float *mine = smem + sg * 64;\n"
    "    ushort slot = tid % 32;\n"
    "    GEMM_STORE_SUMS\n"
    "#else\n"
    "    threadgroup float *cblk = smem;\n"
    "    uint cb_col = sg_col * WN;\n"
    "    for (uint h = 0; h < C_ROUNDS; h++) {\n"
    "        uint cb_row = sg_row * WM - h * C_BAND;\n"
    "        if (cb_row < C_BAND) {\n"
    "            GEMM_STORE_SUMS\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        store_band(c, s, cblk, row0 + h * C_BAND, col0, tid);\n"
    "#if GEMM_OUT_F32\n"
    "        if (h + 1 < C_ROUNDS) {\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "#else\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#endif\n"
    "    }\n"
    "#endif\n"
    "}\n";

// The direct kernel for a small product: one 8 by 8 block of C per simdgroup,
// loaded straight from A and B with no staged blocks and no barrier. A product
// this small is a handful of blocks, so the staged tile leaves most of the GPU's
// cores idle: a 64 cubed product is one tile wide and runs on one core. Here
// every block is its own work, which spreads the product over the cores, and
// A and B are small enough to sit in the GPU's own cache.
static const char gemm_small_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct gemm_small_shape {\n"
    "    uint n;\n"
    "    uint k;\n"
    "    uint total;\n"
    "    uint blocks_n;\n"
    "};\n"
    "\n"
    "kernel void gemm_small(device const float *a [[buffer(0)]],\n"
    "                       device const float *b [[buffer(1)]],\n"
    "                       device float *c [[buffer(2)]],\n"
    "                       constant gemm_small_shape &s [[buffer(3)]],\n"
    "                       uint group [[threadgroup_position_in_grid]],\n"
    "                       ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    uint index = group * GEMM_SMALL_SIMDGROUPS + sg;\n"
    "    if (index >= s.total) {\n"
    "        return;\n"
    "    }\n"
    "    uint row_block = index / s.blocks_n;\n"
    "    uint col_block = index - row_block * s.blocks_n;\n"
    "    uint r0 = row_block * 8;\n"
    "    uint c0 = col_block * 8;\n"
    "    simdgroup_matrix<float, 8, 8> sum = simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    for (uint k0 = 0; k0 < s.k; k0 += 8) {\n"
    "        simdgroup_matrix<float, 8, 8> left;\n"
    "        simdgroup_matrix<float, 8, 8> right;\n"
    "        simdgroup_load(left, a + r0 * s.k + k0, s.k);\n"
    "        simdgroup_load(right, b + k0 * s.n + c0, s.n);\n"
    "        simdgroup_multiply_accumulate(sum, left, right, sum);\n"
    "    }\n"
    "    simdgroup_store(sum, c + r0 * s.n + c0, s.n);\n"
    "}\n";

// The shape the direct kernel reads from buffer 3.
typedef struct gemm_small_shape {
    uint32_t n;
    uint32_t k;
    uint32_t total;
    uint32_t blocks_n;
} gemm_small_shape;

id<MTLComputePipelineState> bm_gemm_small_pipeline(id<MTLDevice> device,
                                                   char *message,
                                                   size_t message_size)
{
    if (device == nil) {
        snprintf(message, message_size, "no Metal device");
        return nil;
    }
    NSError *error = nil;
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    options.preprocessorMacros =
        @{@"GEMM_SMALL_SIMDGROUPS" : @(BM_GEMM_SMALL_SIMDGROUPS)};
    id<MTLLibrary> library = [device newLibraryWithSource:@(gemm_small_source)
                                                 options:options
                                                   error:&error];
    id<MTLFunction> function =
        library == nil ? nil : [library newFunctionWithName:@"gemm_small"];
    id<MTLComputePipelineState> pipeline =
        function == nil ? nil
                        : [device newComputePipelineStateWithFunction:function
                                                                error:&error];
    if (pipeline == nil) {
        snprintf(message, message_size,
                 "Metal refused the direct GEMM kernel: %s",
                 error != nil ? error.localizedDescription.UTF8String
                              : "no reason given");
        return nil;
    }
    uint32_t threads = BM_GEMM_SMALL_SIMDGROUPS * 32u;
    if (pipeline.maxTotalThreadsPerThreadgroup < threads) {
        snprintf(message, message_size,
                 "the direct GEMM kernel runs at most %lu threads per "
                 "threadgroup, not the %u it is dispatched with",
                 (unsigned long)pipeline.maxTotalThreadsPerThreadgroup, threads);
        return nil;
    }
    return pipeline;
}

// Reduction kernel for split-K: sums plan->splits float32 partial slices per
// element in deterministic slice order 0..splits-1 and writes float32 or
// float16 to C.
static const char gemm_reduce_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct gemm_reduce_shape {\n"
    "    uint count;\n"
    "    uint splits;\n"
    "};\n"
    "\n"
    "kernel void gemm_reduce(device const float *scratch [[buffer(0)]],\n"
    "                        device GEMM_OUT *c [[buffer(1)]],\n"
    "                        constant gemm_reduce_shape &s [[buffer(2)]],\n"
    "                        uint idx [[thread_position_in_grid]])\n"
    "{\n"
    "    if (idx >= s.count) {\n"
    "        return;\n"
    "    }\n"
    "    ulong stride = ulong(s.count);\n"
    "    device const float *p = scratch + idx;\n"
    "    float acc = p[0];\n"
    "    uint slice = 1;\n"
    "    for (; slice + 3 < s.splits; slice += 4) {\n"
    "        float v0 = p[ulong(slice) * stride];\n"
    "        float v1 = p[ulong(slice + 1) * stride];\n"
    "        float v2 = p[ulong(slice + 2) * stride];\n"
    "        float v3 = p[ulong(slice + 3) * stride];\n"
    "        acc = (((acc + v0) + v1) + v2) + v3;\n"
    "    }\n"
    "    for (; slice < s.splits; slice++) {\n"
    "        acc += p[ulong(slice) * stride];\n"
    "    }\n"
    "    c[idx] = GEMM_OUT(acc);\n"
    "}\n";

static const char gemm_reduce_i8_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct gemm_reduce_shape {\n"
    "    uint count;\n"
    "    uint splits;\n"
    "};\n"
    "\n"
    "kernel void gemm_reduce(device const int *scratch [[buffer(0)]],\n"
    "                        device GEMM_OUT *c [[buffer(1)]],\n"
    "                        constant gemm_reduce_shape &s [[buffer(2)]],\n"
    "                        uint idx [[thread_position_in_grid]])\n"
    "{\n"
    "    if (idx >= s.count) {\n"
    "        return;\n"
    "    }\n"
    "    ulong stride = ulong(s.count);\n"
    "    device const int *p = scratch + idx;\n"
    "    uint acc = uint(p[0]);\n"
    "    uint slice = 1;\n"
    "    for (; slice + 3 < s.splits; slice += 4) {\n"
    "        uint v0 = uint(p[ulong(slice) * stride]);\n"
    "        uint v1 = uint(p[ulong(slice + 1) * stride]);\n"
    "        uint v2 = uint(p[ulong(slice + 2) * stride]);\n"
    "        uint v3 = uint(p[ulong(slice + 3) * stride]);\n"
    "        acc += v0;\n"
    "        acc += v1;\n"
    "        acc += v2;\n"
    "        acc += v3;\n"
    "    }\n"
    "    for (; slice < s.splits; slice++) {\n"
    "        acc += uint(p[ulong(slice) * stride]);\n"
    "    }\n"
    "#if GEMM_OUT_I32\n"
    "    c[idx] = int(acc);\n"
    "#else\n"
    "    c[idx] = float(int(acc));\n"
    "#endif\n"
    "}\n";

typedef struct gemm_reduce_shape {
    uint32_t count;
    uint32_t splits;
} gemm_reduce_shape;

id<MTLComputePipelineState>
bm_gemm_reduce_pipeline_dtype(id<MTLDevice> device, bm_gemm_dtype dtype,
                              char *message, size_t message_size)
{
    uint32_t element_bytes = bm_gemm_dtype_bytes(dtype);
    if (device == nil || element_bytes == 0) {
        snprintf(message, message_size,
                 "cannot build the GEMM reduction kernel for dtype %d",
                 (int)dtype);
        return nil;
    }
    NSError *error = nil;
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    const char *src = gemm_reduce_source;
    if (dtype == BM_GEMM_I8_I32 || dtype == BM_GEMM_I8_F32) {
        int out_i32 = dtype == BM_GEMM_I8_I32;
        src = gemm_reduce_i8_source;
        options.preprocessorMacros = @{
            @"GEMM_OUT" : out_i32 ? @"int" : @"float",
            @"GEMM_OUT_I32" : out_i32 ? @1 : @0,
        };
    } else {
        if (dtype == BM_GEMM_BF16) {
            options.languageVersion = MTLLanguageVersion3_1;
        }
        NSString *out_type = dtype == BM_GEMM_BF16
                                 ? @"bfloat"
                                 : (dtype == BM_GEMM_F16 ? @"half" : @"float");
        options.preprocessorMacros = @{
            @"GEMM_OUT" : out_type,
        };
    }
    id<MTLLibrary> library =
        [device newLibraryWithSource:@(src)
                             options:options
                               error:&error];
    id<MTLFunction> function =
        library == nil ? nil : [library newFunctionWithName:@"gemm_reduce"];
    id<MTLComputePipelineState> pipeline =
        function == nil ? nil
                        : [device newComputePipelineStateWithFunction:function
                                                                error:&error];
    if (pipeline == nil) {
        snprintf(message, message_size,
                 "Metal refused the GEMM reduction kernel: %s",
                 error != nil ? error.localizedDescription.UTF8String
                              : "no reason given");
        return nil;
    }
    return pipeline;
}

id<MTLComputePipelineState> bm_gemm_reduce_pipeline(id<MTLDevice> device,
                                                    uint32_t element_bytes,
                                                    char *message,
                                                    size_t message_size)
{
    if (element_bytes != 2 && element_bytes != 4) {
        snprintf(message, message_size,
                 "cannot build the GEMM reduction kernel for %u-byte elements",
                 element_bytes);
        return nil;
    }
    return bm_gemm_reduce_pipeline_dtype(
        device, element_bytes == 2 ? BM_GEMM_F16 : BM_GEMM_F32, message,
        message_size);
}

// The shape the kernel reads from buffer 3: what a product that runs as one
// dispatch over all of C takes.
typedef struct gemm_shape {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t tiles_m;
    uint32_t tiles_n;
} gemm_shape;

// The same, with the row and column the pass's blocks start at, which only a
// pass over part of C needs. Two shapes rather than one with the offsets left
// at zero keep the kernel of a whole product the one it was measured as.
typedef struct gemm_shift_shape {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t tiles_m;
    uint32_t tiles_n;
    uint32_t row_base;
    uint32_t col_base;
} gemm_shift_shape;

typedef struct gemm_split_shape {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t tiles_m;
    uint32_t tiles_n;
    uint32_t k_q;
    uint32_t k_r;
} gemm_split_shape;

typedef struct gemm_shift_split_shape {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t tiles_m;
    uint32_t tiles_n;
    uint32_t row_base;
    uint32_t col_base;
    uint32_t k_q;
    uint32_t k_r;
} gemm_shift_split_shape;

// The kernel's source for tile: gemm_source after the statements that
// declare, multiply and store one simdgroup's 8 by 8 sums, with one named
// variable per sum. A non-split float16 product keeps its sums in the
// threadgroup block of C instead of writing each of them out; direct float32
// and split-K float32-partial variants write each 8 by 8 sum straight out.
// The same sums kept in an array ran ten times slower once a simdgroup held
// 16 of them in float32. They are #define lines rather than preprocessor
// options, which cannot hold spaces.
static NSString *tile_source(const bm_gemm_tile *tile, int direct,
                             int unroll_kk)
{
    uint32_t rows = tile->bm / tile->sg_m / 8;
    uint32_t cols = tile->bn / tile->sg_n / 8;
    NSMutableString *declare = [NSMutableString string];
    NSMutableString *multiply = [NSMutableString string];
    NSMutableString *multiply_all = [NSMutableString string];
    NSMutableString *store = [NSMutableString string];
    for (uint32_t i = 0; i < rows; i++) {
        [multiply appendFormat:@"simdgroup_matrix<T, 8, 8> a%u; "
                               @"simdgroup_load(a%u, as + %u * LDA + kk, LDA); ",
                               i, i, 8 * i];
        for (uint32_t j = 0; j < cols; j++) {
            [declare appendFormat:@"simdgroup_matrix<float, 8, 8> sum%u_%u = "
                                  @"simdgroup_matrix<float, 8, 8>(0.0f); ",
                                  i, j];
            if (!direct) {
                [store appendFormat:@"keep_sum(sum%u_%u, cblk, cb_row + %u, "
                                    @"cb_col + %u); ",
                                    i, j, 8 * i, 8 * j];
            } else {
                [store appendFormat:@"store_sum(sum%u_%u, c, s, out_row + %u, "
                                    @"out_col + %u, mine, slot); ",
                                    i, j, 8 * i, 8 * j];
            }
        }
    }
    for (uint32_t j = 0; j < cols; j++) {
        [multiply appendFormat:@"{ simdgroup_matrix<T, 8, 8> b; "
                               @"simdgroup_load(b, bs + kk * LDB + %u, LDB); ",
                               8 * j];
        for (uint32_t i = 0; i < rows; i++) {
            [multiply appendFormat:@"simdgroup_multiply_accumulate(sum%u_%u, "
                                   @"a%u, b, sum%u_%u); ",
                                   i, j, i, i, j];
        }
        [multiply appendString:@"} "];
    }
    if (unroll_kk && tile->bk >= 16) {
        [multiply_all appendString:@"{ "];
        for (uint32_t i = 0; i < rows; i++) {
            [multiply_all
                appendFormat:@"simdgroup_matrix<T, 8, 8> a%u; "
                             @"simdgroup_load(a%u, as + %u * LDA, LDA); ",
                             i, i, 8 * i];
        }
        if (cols > 1) {
            [multiply_all appendString:@"simdgroup_matrix<T, 8, 8> b0, b1; "];
        } else {
            [multiply_all appendString:@"simdgroup_matrix<T, 8, 8> b0; "];
        }
        for (uint32_t kk = 0; kk < tile->bk; kk += 8) {
            int has_next = kk + 8 < tile->bk;
            [multiply_all
                appendFormat:@"simdgroup_load(b0, bs + %u * LDB, LDB); ", kk];
            for (uint32_t j = 0; j < cols; j++) {
                uint32_t cur = j & 1u;
                uint32_t nxt = cur ^ 1u;
                if (j + 1 < cols) {
                    [multiply_all
                        appendFormat:@"simdgroup_load(b%u, bs + %u * LDB + %u, "
                                     @"LDB); ",
                                     nxt, kk, 8 * (j + 1)];
                }
                for (uint32_t i = 0; i < rows; i++) {
                    [multiply_all
                        appendFormat:@"simdgroup_multiply_accumulate("
                                     @"sum%u_%u, a%u, b%u, sum%u_%u); ",
                                     i, j, i, cur, i, j];
                    if (has_next && j + 1 == cols) {
                        [multiply_all
                            appendFormat:@"simdgroup_load(a%u, as + %u * LDA + "
                                         @"%u, LDA); ",
                                         i, 8 * i, kk + 8];
                    }
                }
            }
        }
        [multiply_all appendString:@"} "];
    }
    return [NSString
        stringWithFormat:@"#define GEMM_DECLARE_SUMS %@\n"
                         @"#define GEMM_MULTIPLY_SUMS %@\n"
                         @"#define GEMM_MULTIPLY_ALL_KK %@\n"
                         @"#define GEMM_STORE_SUMS %@\n%s",
                         declare, multiply, multiply_all, store, gemm_source];
}

unsigned bm_gemm_pass_variant(const bm_gemm_plan *plan,
                              const bm_gemm_pass *pass)
{
    unsigned variant = pass->row0 != 0 || pass->col0 != 0 ? BM_GEMM_SHIFTED
                                                          : 0;
    // Ragged k-loop specialization hoists the interior-vs-edge row/column check
    // out of the k loop so interior blocks (and every block along the exact
    // side of a narrowed part pass) stay on the unpredicated fast-k path.
    // Keeping it off on split-K (where slices are short and duplicating the k
    // loop adds register pressure), below k = 128, and on tiny 16x16 / 8x8
    // tiles avoids overhead on short-k and small products.
    const bm_gemm_tile *tile = &pass->tile;
    const uint32_t threads = bm_gemm_tile_threads(tile);
    const int shifted_wide =
        (variant & BM_GEMM_SHIFTED) != 0 && (tile->bm >= 32 || tile->bn >= 32);
    if (plan->splits <= 1 && tile->stages == 2 && plan->k >= 128 &&
        (tile->bm >= 32 || tile->bn >= 32) &&
        (pass->rows % tile->bm != 0 || pass->cols % tile->bn != 0)) {
        variant |= BM_GEMM_RAGGED;
    }
    if (plan->splits > 1) {
        variant |= BM_GEMM_SPLIT_K;
    }
    const uint32_t k_rem = plan->k % tile->bk;
    if (tile->bm >= 32 && tile->bn >= 32 && tile->bk > 8 && plan->k <= 128 &&
        k_rem != 0 && k_rem <= tile->bk - 8) {
        variant |= BM_GEMM_EDGE_K;
    }
    if (pass->rows % tile->bm != 0 || pass->cols % tile->bn != 0 ||
        k_rem != 0 || plan->n % 8 != 0) {
        variant |= BM_GEMM_EDGE_VEC;
    }
    if (((tile->stages == 2 &&
          ((tile->bm >= 16 && tile->bn >= 16) || shifted_wide)) ||
         (tile->stages == 1 && tile->bm >= 16 && tile->bn >= 16)) &&
        plan->k > 32 && (variant & BM_GEMM_EDGE_K) == 0) {
        variant |= BM_GEMM_FAST_K;
    }
    if (tile->pad == 4 && tile->bk % 8 == 0 && tile->bn % 8 == 0 &&
        ((tile->bm >= 16 && tile->bn >= 16) || shifted_wide) &&
        ((tile->bm >= 32 && tile->bn >= 32) ||
         tile->bm * tile->bk / 4u > threads ||
         tile->bk * tile->bn / 4u > threads) &&
        (2ull * plan->m * plan->n * plan->k > BM_GEMM_TINY_FLOPS ||
         plan->k >= 128)) {
        variant |= BM_GEMM_WIDE_STAGE;
        if (plan->k % 8 == 0) {
            variant |= BM_GEMM_ALIGN_A8;
        }
        if (plan->n % 8 == 0 && pass->col0 % 8 == 0) {
            variant |= BM_GEMM_ALIGN_B8;
        }
    }
    if (plan->splits <= 1 && tile->bm >= 32 && tile->bn >= 32 &&
        tile->bn % 4 == 0 && (uint64_t)plan->m * plan->n >= 65536ull) {
        variant |= BM_GEMM_STAGED_STORE;
    }
    return variant;
}

// Exact signed int8 GEMM kernel: reads 1-byte char operands from device memory,
// stages lossless half blocks into threadgroup memory, accumulates 8x8 products
// in simdgroup_matrix<float, 8, 8>, and flushes every <= 1024-step chunk (whose
// worst-case |sum| <= 1024 * 128 * 128 = 2^24 is bit-for-bit exact in float32)
// into per-thread wrap-safe uint4 accumulators before writing int32 or float32
// outputs once at the end.
static const char gemm_i8_source[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "#define WM (GEMM_BM / GEMM_SGM)\n"
    "#define WN (GEMM_BN / GEMM_SGN)\n"
    "#define THREADS (GEMM_SGM * GEMM_SGN * 32)\n"
    "#define LDA (GEMM_BK + GEMM_PAD_SMEM)\n"
    "#define LDB (GEMM_BN + GEMM_PAD_SMEM)\n"
    "#define A_TOTAL (GEMM_BM * GEMM_BK / GEMM_VEC)\n"
    "#define B_TOTAL (GEMM_BK * GEMM_BN / GEMM_VEC)\n"
    "#define A_VECS ((A_TOTAL + THREADS - 1) / THREADS)\n"
    "#define B_VECS ((B_TOTAL + THREADS - 1) / THREADS)\n"
    "#define A_OWNS(idx) (A_TOTAL % THREADS == 0 || (idx) < A_TOTAL)\n"
    "#define B_OWNS(idx) (B_TOTAL % THREADS == 0 || (idx) < B_TOTAL)\n"
    "#define STAGE_ELEMS (GEMM_BM * LDA + GEMM_BK * LDB)\n"
    "#define STAGED_ELEMS (STAGE_ELEMS * GEMM_STAGES)\n"
    "#define C_STRIDE (GEMM_BN + GEMM_PAD_SMEM)\n"
    "#define C_BAND ((GEMM_BM * C_STRIDE <= STAGED_ELEMS / 2 || \\\n"
    "                 GEMM_BM <= 32 || GEMM_BK <= 8 || GEMM_SGM % 2 != 0) \\\n"
    "                    ? GEMM_BM : GEMM_BM / 2)\n"
    "#define C_ROUNDS (GEMM_BM / C_BAND)\n"
    "#define OUT_SLOTS (C_BAND * C_STRIDE)\n"
    "#define SMEM_WORDS (STAGED_ELEMS / 2 > OUT_SLOTS ? STAGED_ELEMS / 2 \\\n"
    "                                                 : OUT_SLOTS)\n"
    "#define PER_ROW4 (GEMM_BN / 4)\n"
    "#define BAND_TOTAL4 (C_BAND * PER_ROW4)\n"
    "#define BAND_VECS4 ((BAND_TOTAL4 + THREADS - 1) / THREADS)\n"
    "#define BAND_OWNS(idx) (BAND_TOTAL4 % THREADS == 0 || (idx) < BAND_TOTAL4)\n"
    "#define CHUNK_K ((1024 / GEMM_BK) * GEMM_BK)\n"
    "\n"
    "#if GEMM_RAGGED\n"
    "#define A_IN(v) a_in[v]\n"
    "#define B_IN(v) b_in[v]\n"
    "#else\n"
    "#define A_IN(v) inside_m\n"
    "#define B_IN(v) inside_n\n"
    "#endif\n"
    "\n"
    "typedef half T;\n"
    "typedef vec<half, GEMM_VEC> TV;\n"
    "\n"
    "#if GEMM_VEC == 8\n"
    "#if GEMM_UNALIGNED_A\n"
    "#define LOAD_FAST_A(p) TV(vec<half, 4>(*(device const packed_char4 *)(p)), \\\n"
    "                          vec<half, 4>(*(device const packed_char4 *)((p) + 4)))\n"
    "#else\n"
    "#define LOAD_FAST_A(p) TV(*(device const vec<char, 8> *)(p))\n"
    "#endif\n"
    "#if GEMM_UNALIGNED_B\n"
    "#define LOAD_FAST_B(p) TV(vec<half, 4>(*(device const packed_char4 *)(p)), \\\n"
    "                          vec<half, 4>(*(device const packed_char4 *)((p) + 4)))\n"
    "#else\n"
    "#define LOAD_FAST_B(p) TV(*(device const vec<char, 8> *)(p))\n"
    "#endif\n"
    "#else\n"
    "#define LOAD_FAST_A(p) TV(*(device const packed_char4 *)(p))\n"
    "#define LOAD_FAST_B(p) TV(*(device const packed_char4 *)(p))\n"
    "#endif\n"
    "\n"
    "#if GEMM_UNROLL_KK\n"
    "#define GEMM_MULTIPLY_STEP GEMM_MULTIPLY_ALL_KK\n"
    "#else\n"
    "#define GEMM_MULTIPLY_STEP for (uint kk = 0; kk < GEMM_BK; kk += 8) { GEMM_MULTIPLY_SUMS }\n"
    "#endif\n"
    "\n"
    "struct gemm_shape {\n"
    "    uint m;\n"
    "    uint n;\n"
    "    uint k;\n"
    "    uint tiles_m;\n"
    "    uint tiles_n;\n"
    "#if GEMM_SHIFT\n"
    "    uint row_base;\n"
    "    uint col_base;\n"
    "#endif\n"
    "#if GEMM_SPLIT_K\n"
    "    uint k_q;\n"
    "    uint k_r;\n"
    "#endif\n"
    "};\n"
    "\n"
    "static inline TV load_vec_i8(device const char *p, uint row, uint rows,\n"
    "                             uint col, uint cols, uint ld)\n"
    "{\n"
    "    if (row >= rows || col >= cols) {\n"
    "        return TV(0);\n"
    "    }\n"
    "    device const char *r = p + row * ld + col;\n"
    "    if (col + GEMM_VEC <= cols) {\n"
    "#if GEMM_VEC == 8\n"
    "        return TV(vec<half, 4>(*(device const packed_char4 *)(r)),\n"
    "                  vec<half, 4>(*(device const packed_char4 *)(r + 4)));\n"
    "#else\n"
    "        return TV(*(device const packed_char4 *)(r));\n"
    "#endif\n"
    "    }\n"
    "    TV v = TV(0);\n"
    "    for (uint e = 0; e < GEMM_VEC; e++) {\n"
    "        if (col + e < cols) {\n"
    "            v[e] = half(r[e]);\n"
    "        }\n"
    "    }\n"
    "    return v;\n"
    "}\n"
    "\n"
    "static inline void store_blocks_i8(threadgroup half *stage, ushort tid,\n"
    "                                   thread TV *ra, thread TV *rb)\n"
    "{\n"
    "    threadgroup half *as = stage;\n"
    "    threadgroup half *bs = stage + GEMM_BM * LDA;\n"
    "    for (uint v = 0; v < A_VECS; v++) {\n"
    "        uint idx = tid + v * THREADS;\n"
    "        uint r = idx / (GEMM_BK / GEMM_VEC);\n"
    "        uint q = (idx % (GEMM_BK / GEMM_VEC)) * GEMM_VEC;\n"
    "        if (A_OWNS(idx)) {\n"
    "            *(threadgroup TV *)(as + r * LDA + q) = ra[v];\n"
    "        }\n"
    "    }\n"
    "    for (uint v = 0; v < B_VECS; v++) {\n"
    "        uint idx = tid + v * THREADS;\n"
    "        uint r = idx / (GEMM_BN / GEMM_VEC);\n"
    "        uint q = (idx % (GEMM_BN / GEMM_VEC)) * GEMM_VEC;\n"
    "        if (B_OWNS(idx)) {\n"
    "            *(threadgroup TV *)(bs + r * LDB + q) = rb[v];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void keep_sum(simdgroup_matrix<float, 8, 8> sum,\n"
    "                            threadgroup float *cblk, uint row, uint col)\n"
    "{\n"
    "    simdgroup_store(sum, cblk + row * C_STRIDE + col, C_STRIDE);\n"
    "}\n"
    "\n"
    "kernel void gemm(device const char *a [[buffer(0)]],\n"
    "                 device const char *b [[buffer(1)]],\n"
    "                 device GEMM_OUT *c [[buffer(2)]],\n"
    "                 constant gemm_shape &s [[buffer(3)]],\n"
    "#if GEMM_SPLIT_K\n"
    "                 uint2 tg_pos [[threadgroup_position_in_grid]],\n"
    "#else\n"
    "                 uint group [[threadgroup_position_in_grid]],\n"
    "#endif\n"
    "                 ushort tid [[thread_index_in_threadgroup]],\n"
    "                 ushort sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "#if GEMM_SPLIT_K\n"
    "    uint group = tg_pos.x;\n"
    "    uint slice = tg_pos.y;\n"
    "#endif\n"
    "    threadgroup float4 smem_vec[(SMEM_WORDS + 3) / 4];\n"
    "    threadgroup float *smem = (threadgroup float *)smem_vec;\n"
    "    threadgroup half *stage = (threadgroup half *)smem_vec;\n"
    "\n"
    "    uint span = GEMM_SWIZZLE * s.tiles_n;\n"
    "    uint band = group / span;\n"
    "    uint first = band * GEMM_SWIZZLE;\n"
    "    uint rows = min((uint)GEMM_SWIZZLE, s.tiles_m - first);\n"
    "    uint within = group - band * span;\n"
    "#if GEMM_SHIFT\n"
    "    uint row0 = s.row_base + (first + within % rows) * GEMM_BM;\n"
    "    uint col0 = s.col_base + (within / rows) * GEMM_BN;\n"
    "#else\n"
    "    uint row0 = (first + within % rows) * GEMM_BM;\n"
    "    uint col0 = (within / rows) * GEMM_BN;\n"
    "#endif\n"
    "\n"
    "#if GEMM_SPLIT_K\n"
    "    c += ulong(slice) * ulong(s.m) * ulong(s.n);\n"
    "    uint step0 = slice * s.k_q + min(slice, s.k_r);\n"
    "    uint step1 = step0 + s.k_q + (slice < s.k_r ? 1u : 0u);\n"
    "    ulong k_start_u = ulong(step0) * ulong(GEMM_BK);\n"
    "    ulong k_end_u = ulong(step1) * ulong(GEMM_BK);\n"
    "    uint k_start = k_start_u < ulong(s.k) ? uint(k_start_u) : s.k;\n"
    "    uint k_end = k_end_u < ulong(s.k) ? uint(k_end_u) : s.k;\n"
    "    if (k_start >= k_end) {\n"
    "        for (uint idx = tid; idx < GEMM_BM * PER_ROW4; idx += THREADS) {\n"
    "            uint lr = idx / PER_ROW4;\n"
    "            if (row0 + lr < s.m) {\n"
    "                uint lc = (idx - lr * PER_ROW4) * 4;\n"
    "                if (col0 + lc + 4 <= s.n) {\n"
    "                    *(device packed_int4 *)(c + (row0 + lr) * s.n + col0 + lc) =\n"
    "                        packed_int4(0, 0, 0, 0);\n"
    "                } else {\n"
    "                    for (uint e = 0; e < 4; e++) {\n"
    "                        if (col0 + lc + e < s.n) {\n"
    "                            c[(row0 + lr) * s.n + col0 + lc + e] = 0;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "#else\n"
    "    uint k_start = 0;\n"
    "    uint k_end = s.k;\n"
    "#endif\n"
    "\n"
    "    bool inside_m = row0 + GEMM_BM <= s.m;\n"
    "    bool inside_n = col0 + GEMM_BN <= s.n;\n"
    "    uint sg_row = sg / GEMM_SGN;\n"
    "    uint sg_col = sg % GEMM_SGN;\n"
    "\n"
    "    GEMM_DECLARE_SUMS\n"
    "#if GEMM_I8_CHUNKED\n"
    "    uint4 acc[C_ROUNDS * BAND_VECS4];\n"
    "#endif\n"
    "\n"
    "    TV ra[A_VECS];\n"
    "    TV rb[B_VECS];\n"
    "    device const char *ap[A_VECS];\n"
    "    device const char *bp[B_VECS];\n"
    "    uint ao[A_VECS];\n"
    "    uint bo[B_VECS];\n"
    "#if GEMM_RAGGED\n"
    "    bool a_in[A_VECS];\n"
    "    bool b_in[B_VECS];\n"
    "#endif\n"
    "    for (uint v = 0; v < A_VECS; v++) {\n"
    "        uint idx = tid + v * THREADS;\n"
    "        uint r = idx / (GEMM_BK / GEMM_VEC);\n"
    "        uint q = (idx % (GEMM_BK / GEMM_VEC)) * GEMM_VEC;\n"
    "#if GEMM_RAGGED\n"
    "        a_in[v] = row0 + r < s.m;\n"
    "#endif\n"
    "        ap[v] = a + (row0 + r) * s.k + q;\n"
    "        ao[v] = r * LDA + q;\n"
    "    }\n"
    "    for (uint v = 0; v < B_VECS; v++) {\n"
    "        uint idx = tid + v * THREADS;\n"
    "        uint r = idx / (GEMM_BN / GEMM_VEC);\n"
    "        uint q = (idx % (GEMM_BN / GEMM_VEC)) * GEMM_VEC;\n"
    "#if GEMM_RAGGED\n"
    "        b_in[v] = col0 + q + GEMM_VEC <= s.n;\n"
    "#endif\n"
    "        bp[v] = b + r * s.n + col0 + q;\n"
    "        bo[v] = r * LDB + q;\n"
    "    }\n"
    "\n"
    "#if GEMM_I8_CHUNKED\n"
    "    for (uint ck = k_start; ck < k_end; ck += CHUNK_K) {\n"
    "        uint ck_end = min(ck + CHUNK_K, k_end);\n"
    "        bool first_chunk = (ck == k_start);\n"
    "        bool last_chunk = (ck_end == k_end);\n"
    "        if (!first_chunk) {\n"
    "            GEMM_ZERO_SUMS\n"
    "        }\n"
    "#else\n"
    "    {\n"
    "        uint ck = k_start;\n"
    "        uint ck_end = k_end;\n"
    "#endif\n"
    "#if GEMM_FAST_K && !GEMM_EDGE_K\n"
    "        if (inside_m && inside_n && ck_end - ck >= GEMM_BK) {\n"
    "            for (uint v = 0; v < A_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (A_OWNS(idx)) {\n"
    "                    ra[v] = LOAD_FAST_A(ap[v] + ck);\n"
    "                }\n"
    "            }\n"
    "            for (uint v = 0; v < B_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (B_OWNS(idx)) {\n"
    "                    rb[v] = LOAD_FAST_B(bp[v] + ck * s.n);\n"
    "                }\n"
    "            }\n"
    "            store_blocks_i8(stage, tid, ra, rb);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint full_steps = (ck_end - ck) / GEMM_BK;\n"
    "            uint current = 0;\n"
    "            for (uint step = 0; step + 1 < full_steps; step++) {\n"
    "                uint knext = ck + (step + 1) * GEMM_BK;\n"
    "                for (uint v = 0; v < A_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (A_OWNS(idx)) {\n"
    "                        ra[v] = LOAD_FAST_A(ap[v] + knext);\n"
    "                    }\n"
    "                }\n"
    "                for (uint v = 0; v < B_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (B_OWNS(idx)) {\n"
    "                        rb[v] = LOAD_FAST_B(bp[v] + knext * s.n);\n"
    "                    }\n"
    "                }\n"
    "                threadgroup const half *staged = stage + current * STAGE_ELEMS;\n"
    "                threadgroup const half *as = staged + sg_row * WM * LDA;\n"
    "                threadgroup const half *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "                GEMM_MULTIPLY_STEP\n"
    "#if GEMM_STAGES == 2\n"
    "                current ^= 1;\n"
    "#else\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#endif\n"
    "                store_blocks_i8(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            uint k_rem_start = ck + full_steps * GEMM_BK;\n"
    "            if (k_rem_start < ck_end) {\n"
    "                for (uint v = 0; v < A_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (A_OWNS(idx)) {\n"
    "                        ra[v] = load_vec_i8(a, row0 + ao[v] / LDA, s.m,\n"
    "                                            k_rem_start + ao[v] % LDA,\n"
    "                                            ck_end, s.k);\n"
    "                    }\n"
    "                }\n"
    "                for (uint v = 0; v < B_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (B_OWNS(idx)) {\n"
    "                        rb[v] = load_vec_i8(b, k_rem_start + bo[v] / LDB,\n"
    "                                            ck_end, col0 + bo[v] % LDB, s.n,\n"
    "                                            s.n);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            {\n"
    "                threadgroup const half *staged = stage + current * STAGE_ELEMS;\n"
    "                threadgroup const half *as = staged + sg_row * WM * LDA;\n"
    "                threadgroup const half *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "                GEMM_MULTIPLY_STEP\n"
    "            }\n"
    "            if (k_rem_start < ck_end) {\n"
    "#if GEMM_STAGES == 2\n"
    "                current ^= 1;\n"
    "#else\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#endif\n"
    "                store_blocks_i8(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                threadgroup const half *staged = stage + current * STAGE_ELEMS;\n"
    "                threadgroup const half *as = staged + sg_row * WM * LDA;\n"
    "                threadgroup const half *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "                GEMM_MULTIPLY_STEP\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#if GEMM_RAGGED && GEMM_STAGES == 2\n"
    "        } else if (ck_end - ck >= GEMM_BK) {\n"
    "            for (uint v = 0; v < A_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (A_OWNS(idx)) {\n"
    "                    ra[v] = a_in[v] ? LOAD_FAST_A(ap[v] + ck) : TV(0);\n"
    "                }\n"
    "            }\n"
    "            for (uint v = 0; v < B_VECS; v++) {\n"
    "                uint idx = tid + v * THREADS;\n"
    "                if (B_OWNS(idx)) {\n"
    "                    rb[v] = b_in[v] ? LOAD_FAST_B(bp[v] + ck * s.n)\n"
    "                                    : load_vec_i8(b, ck + bo[v] / LDB,\n"
    "                                                  ck_end, col0 + bo[v] % LDB,\n"
    "                                                  s.n, s.n);\n"
    "                }\n"
    "            }\n"
    "            store_blocks_i8(stage, tid, ra, rb);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint full_steps = (ck_end - ck) / GEMM_BK;\n"
    "            uint current = 0;\n"
    "            for (uint step = 0; step + 1 < full_steps; step++) {\n"
    "                uint knext = ck + (step + 1) * GEMM_BK;\n"
    "                for (uint v = 0; v < A_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (A_OWNS(idx)) {\n"
    "                        ra[v] = a_in[v] ? LOAD_FAST_A(ap[v] + knext) : TV(0);\n"
    "                    }\n"
    "                }\n"
    "                for (uint v = 0; v < B_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (B_OWNS(idx)) {\n"
    "                        rb[v] = b_in[v] ? LOAD_FAST_B(bp[v] + knext * s.n)\n"
    "                                        : load_vec_i8(b, knext + bo[v] / LDB,\n"
    "                                                      ck_end,\n"
    "                                                      col0 + bo[v] % LDB, s.n,\n"
    "                                                      s.n);\n"
    "                    }\n"
    "                }\n"
    "                threadgroup const half *staged = stage + current * STAGE_ELEMS;\n"
    "                threadgroup const half *as = staged + sg_row * WM * LDA;\n"
    "                threadgroup const half *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "                GEMM_MULTIPLY_STEP\n"
    "                current ^= 1;\n"
    "                store_blocks_i8(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            uint k_rem_start = ck + full_steps * GEMM_BK;\n"
    "            if (k_rem_start < ck_end) {\n"
    "                for (uint v = 0; v < A_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (A_OWNS(idx)) {\n"
    "                        ra[v] = load_vec_i8(a, row0 + ao[v] / LDA, s.m,\n"
    "                                            k_rem_start + ao[v] % LDA,\n"
    "                                            ck_end, s.k);\n"
    "                    }\n"
    "                }\n"
    "                for (uint v = 0; v < B_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (B_OWNS(idx)) {\n"
    "                        rb[v] = load_vec_i8(b, k_rem_start + bo[v] / LDB,\n"
    "                                            ck_end, col0 + bo[v] % LDB, s.n,\n"
    "                                            s.n);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            {\n"
    "                threadgroup const half *staged = stage + current * STAGE_ELEMS;\n"
    "                threadgroup const half *as = staged + sg_row * WM * LDA;\n"
    "                threadgroup const half *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "                GEMM_MULTIPLY_STEP\n"
    "            }\n"
    "            if (k_rem_start < ck_end) {\n"
    "                current ^= 1;\n"
    "                store_blocks_i8(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                threadgroup const half *staged = stage + current * STAGE_ELEMS;\n"
    "                threadgroup const half *as = staged + sg_row * WM * LDA;\n"
    "                threadgroup const half *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "                GEMM_MULTIPLY_STEP\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#endif\n"
    "        } else {\n"
    "#endif\n"
    "        bool first_full = ck_end - ck >= GEMM_BK;\n"
    "        for (uint v = 0; v < A_VECS; v++) {\n"
    "            uint idx = tid + v * THREADS;\n"
    "            if (A_OWNS(idx)) {\n"
    "                ra[v] = A_IN(v) && first_full\n"
    "                            ? LOAD_FAST_A(ap[v] + ck)\n"
    "                            : load_vec_i8(a, row0 + ao[v] / LDA, s.m,\n"
    "                                          ck + ao[v] % LDA, ck_end, s.k);\n"
    "            }\n"
    "        }\n"
    "        for (uint v = 0; v < B_VECS; v++) {\n"
    "            uint idx = tid + v * THREADS;\n"
    "            if (B_OWNS(idx)) {\n"
    "                rb[v] = B_IN(v) && first_full\n"
    "                            ? LOAD_FAST_B(bp[v] + ck * s.n)\n"
    "                            : load_vec_i8(b, ck + bo[v] / LDB, ck_end,\n"
    "                                          col0 + bo[v] % LDB, s.n, s.n);\n"
    "            }\n"
    "        }\n"
    "        store_blocks_i8(stage, tid, ra, rb);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint current = 0;\n"
    "        for (uint k0 = ck; k0 < ck_end; k0 += GEMM_BK) {\n"
    "            bool more = k0 + GEMM_BK < ck_end;\n"
    "            if (more) {\n"
    "                bool next_full = ck_end - k0 >= 2 * GEMM_BK;\n"
    "                for (uint v = 0; v < A_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (A_OWNS(idx)) {\n"
    "                        ra[v] = A_IN(v) && next_full\n"
    "                                    ? LOAD_FAST_A(ap[v] + k0 + GEMM_BK)\n"
    "                                    : load_vec_i8(a, row0 + ao[v] / LDA, s.m,\n"
    "                                                  k0 + GEMM_BK + ao[v] % LDA,\n"
    "                                                  ck_end, s.k);\n"
    "                    }\n"
    "                }\n"
    "                for (uint v = 0; v < B_VECS; v++) {\n"
    "                    uint idx = tid + v * THREADS;\n"
    "                    if (B_OWNS(idx)) {\n"
    "                        rb[v] = B_IN(v) && next_full\n"
    "                                    ? LOAD_FAST_B(bp[v] + (k0 + GEMM_BK) * s.n)\n"
    "                                    : load_vec_i8(b, k0 + GEMM_BK + bo[v] / LDB,\n"
    "                                                  ck_end, col0 + bo[v] % LDB,\n"
    "                                                  s.n, s.n);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup const half *staged = stage + current * STAGE_ELEMS;\n"
    "            threadgroup const half *as = staged + sg_row * WM * LDA;\n"
    "            threadgroup const half *bs = staged + GEMM_BM * LDA + sg_col * WN;\n"
    "#if GEMM_EDGE_K\n"
    "            for (uint kk = 0; kk < GEMM_BK; kk += 8) {\n"
    "                if (kk == 0 || k0 + kk < ck_end) {\n"
    "                    GEMM_MULTIPLY_SUMS\n"
    "                }\n"
    "            }\n"
    "#else\n"
    "            GEMM_MULTIPLY_STEP\n"
    "#endif\n"
    "            if (more) {\n"
    "#if GEMM_STAGES == 2\n"
    "                current ^= 1;\n"
    "#else\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#endif\n"
    "                store_blocks_i8(stage + current * STAGE_ELEMS, tid, ra, rb);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "#if GEMM_FAST_K && !GEMM_EDGE_K\n"
    "        }\n"
    "#endif\n"
    "\n"
    "        threadgroup float *cblk = smem;\n"
    "        uint cb_col = sg_col * WN;\n"
    "        for (uint h = 0; h < C_ROUNDS; h++) {\n"
    "            uint cb_row = sg_row * WM - h * C_BAND;\n"
    "            if (cb_row < C_BAND) {\n"
    "                GEMM_STORE_SUMS\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint r0 = row0 + h * C_BAND;\n"
    "#if GEMM_I8_CHUNKED\n"
    "            if (!last_chunk) {\n"
    "                for (uint j = 0; j < BAND_VECS4; j++) {\n"
    "                    uint idx = tid + j * THREADS;\n"
    "                    if (BAND_OWNS(idx)) {\n"
    "                        uint lr = idx / PER_ROW4;\n"
    "                        uint lc = (idx - lr * PER_ROW4) * 4;\n"
    "                        uint4 cur = uint4(int4(\n"
    "                            *(threadgroup const float4 *)(cblk + lr * C_STRIDE + lc)));\n"
    "                        acc[h * BAND_VECS4 + j] =\n"
    "                            first_chunk ? cur : (acc[h * BAND_VECS4 + j] + cur);\n"
    "                    }\n"
    "                }\n"
    "            } else\n"
    "#endif\n"
    "            {\n"
    "                if (r0 + C_BAND <= s.m && col0 + GEMM_BN <= s.n && s.n % 4 == 0) {\n"
    "                    for (uint j = 0; j < BAND_VECS4; j++) {\n"
    "                        uint idx = tid + j * THREADS;\n"
    "                        if (BAND_OWNS(idx)) {\n"
    "                            uint lr = idx / PER_ROW4;\n"
    "                            uint lc = (idx - lr * PER_ROW4) * 4;\n"
    "                            uint4 cur = uint4(int4(\n"
    "                                *(threadgroup const float4 *)(cblk + lr * C_STRIDE + lc)));\n"
    "#if GEMM_I8_CHUNKED\n"
    "                            uint4 tot =\n"
    "                                first_chunk ? cur : (acc[h * BAND_VECS4 + j] + cur);\n"
    "#else\n"
    "                            uint4 tot = cur;\n"
    "#endif\n"
    "#if GEMM_OUT_I32\n"
    "                            *(device int4 *)(c + (r0 + lr) * s.n + col0 + lc) =\n"
    "                                int4(tot);\n"
    "#else\n"
    "                            *(device float4 *)(c + (r0 + lr) * s.n + col0 + lc) =\n"
    "                                float4(int4(tot));\n"
    "#endif\n"
    "                        }\n"
    "                    }\n"
    "                } else if (col0 + GEMM_BN <= s.n) {\n"
    "                    for (uint j = 0; j < BAND_VECS4; j++) {\n"
    "                        uint idx = tid + j * THREADS;\n"
    "                        if (BAND_OWNS(idx)) {\n"
    "                            uint lr = idx / PER_ROW4;\n"
    "                            if (r0 + lr < s.m) {\n"
    "                                uint lc = (idx - lr * PER_ROW4) * 4;\n"
    "                                uint4 cur = uint4(int4(\n"
    "                                    *(threadgroup const float4 *)(cblk + lr * C_STRIDE + lc)));\n"
    "#if GEMM_I8_CHUNKED\n"
    "                                uint4 tot =\n"
    "                                    first_chunk ? cur : (acc[h * BAND_VECS4 + j] + cur);\n"
    "#else\n"
    "                                uint4 tot = cur;\n"
    "#endif\n"
    "#if GEMM_OUT_I32\n"
    "                                int4 ov = int4(tot);\n"
    "                                *(device packed_int4 *)(c + (r0 + lr) * s.n + col0 + lc) =\n"
    "                                    packed_int4(ov.x, ov.y, ov.z, ov.w);\n"
    "#else\n"
    "                                float4 ov = float4(int4(tot));\n"
    "                                *(device packed_float4 *)(c + (r0 + lr) * s.n + col0 + lc) =\n"
    "                                    packed_float4(ov.x, ov.y, ov.z, ov.w);\n"
    "#endif\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                } else {\n"
    "                    for (uint j = 0; j < BAND_VECS4; j++) {\n"
    "                        uint idx = tid + j * THREADS;\n"
    "                        if (BAND_OWNS(idx)) {\n"
    "                            uint lr = idx / PER_ROW4;\n"
    "                            if (r0 + lr < s.m) {\n"
    "                                uint lc = (idx - lr * PER_ROW4) * 4;\n"
    "                                uint4 cur = uint4(int4(\n"
    "                                    *(threadgroup const float4 *)(cblk + lr * C_STRIDE + lc)));\n"
    "#if GEMM_I8_CHUNKED\n"
    "                                uint4 tot =\n"
    "                                    first_chunk ? cur : (acc[h * BAND_VECS4 + j] + cur);\n"
    "#else\n"
    "                                uint4 tot = cur;\n"
    "#endif\n"
    "#if GEMM_OUT_I32\n"
    "                                int4 ov = int4(tot);\n"
    "#else\n"
    "                                float4 ov = float4(int4(tot));\n"
    "#endif\n"
    "                                if (col0 + lc + 0 < s.n)\n"
    "                                    c[(r0 + lr) * s.n + col0 + lc + 0] = ov.x;\n"
    "                                if (col0 + lc + 1 < s.n)\n"
    "                                    c[(r0 + lr) * s.n + col0 + lc + 1] = ov.y;\n"
    "                                if (col0 + lc + 2 < s.n)\n"
    "                                    c[(r0 + lr) * s.n + col0 + lc + 2] = ov.z;\n"
    "                                if (col0 + lc + 3 < s.n)\n"
    "                                    c[(r0 + lr) * s.n + col0 + lc + 3] = ov.w;\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "#if GEMM_I8_CHUNKED\n"
    "            if (h + 1 < C_ROUNDS || !last_chunk) {\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "#else\n"
    "            if (h + 1 < C_ROUNDS) {\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "#endif\n"
    "        }\n"
    "    }\n"
    "}\n";

static NSString *tile_source_i8(const bm_gemm_tile *tile, int unroll_kk)
{
    uint32_t rows = tile->bm / tile->sg_m / 8;
    uint32_t cols = tile->bn / tile->sg_n / 8;
    NSMutableString *declare = [NSMutableString string];
    NSMutableString *zero = [NSMutableString string];
    NSMutableString *multiply = [NSMutableString string];
    NSMutableString *multiply_all = [NSMutableString string];
    NSMutableString *store = [NSMutableString string];
    for (uint32_t i = 0; i < rows; i++) {
        [multiply appendFormat:@"simdgroup_matrix<T, 8, 8> a%u; "
                               @"simdgroup_load(a%u, as + %u * LDA + kk, LDA); ",
                               i, i, 8 * i];
        for (uint32_t j = 0; j < cols; j++) {
            [declare appendFormat:@"simdgroup_matrix<float, 8, 8> sum%u_%u = "
                                  @"simdgroup_matrix<float, 8, 8>(0.0f); ",
                                  i, j];
            [zero appendFormat:@"sum%u_%u = simdgroup_matrix<float, 8, 8>(0.0f); ",
                               i, j];
            [store appendFormat:@"keep_sum(sum%u_%u, cblk, cb_row + %u, "
                                @"cb_col + %u); ",
                                i, j, 8 * i, 8 * j];
        }
    }
    for (uint32_t j = 0; j < cols; j++) {
        [multiply appendFormat:@"{ simdgroup_matrix<T, 8, 8> b; "
                               @"simdgroup_load(b, bs + kk * LDB + %u, LDB); ",
                               8 * j];
        for (uint32_t i = 0; i < rows; i++) {
            [multiply appendFormat:@"simdgroup_multiply_accumulate(sum%u_%u, "
                                   @"a%u, b, sum%u_%u); ",
                                   i, j, i, i, j];
        }
        [multiply appendString:@"} "];
    }
    if (unroll_kk && tile->bk >= 16) {
        [multiply_all appendString:@"{ "];
        for (uint32_t i = 0; i < rows; i++) {
            [multiply_all
                appendFormat:@"simdgroup_matrix<T, 8, 8> a%u; "
                             @"simdgroup_load(a%u, as + %u * LDA, LDA); ",
                             i, i, 8 * i];
        }
        if (cols > 1) {
            [multiply_all appendString:@"simdgroup_matrix<T, 8, 8> b0, b1; "];
        } else {
            [multiply_all appendString:@"simdgroup_matrix<T, 8, 8> b0; "];
        }
        for (uint32_t kk = 0; kk < tile->bk; kk += 8) {
            int has_next = kk + 8 < tile->bk;
            [multiply_all
                appendFormat:@"simdgroup_load(b0, bs + %u * LDB, LDB); ", kk];
            for (uint32_t j = 0; j < cols; j++) {
                uint32_t cur = j & 1u;
                uint32_t nxt = cur ^ 1u;
                if (j + 1 < cols) {
                    [multiply_all
                        appendFormat:@"simdgroup_load(b%u, bs + %u * LDB + %u, "
                                     @"LDB); ",
                                     nxt, kk, 8 * (j + 1)];
                }
                for (uint32_t i = 0; i < rows; i++) {
                    [multiply_all
                        appendFormat:@"simdgroup_multiply_accumulate("
                                     @"sum%u_%u, a%u, b%u, sum%u_%u); ",
                                     i, j, i, cur, i, j];
                    if (has_next && j + 1 == cols) {
                        [multiply_all
                            appendFormat:@"simdgroup_load(a%u, as + %u * LDA + "
                                         @"%u, LDA); ",
                                         i, 8 * i, kk + 8];
                    }
                }
            }
        }
        [multiply_all appendString:@"} "];
    }
    return [NSString
        stringWithFormat:@"#define GEMM_DECLARE_SUMS %@\n"
                         @"#define GEMM_ZERO_SUMS %@\n"
                         @"#define GEMM_MULTIPLY_SUMS %@\n"
                         @"#define GEMM_MULTIPLY_ALL_KK %@\n"
                         @"#define GEMM_STORE_SUMS %@\n%s",
                         declare, zero, multiply, multiply_all, store,
                         gemm_i8_source];
}

unsigned bm_gemm_pass_variant_dtype(const bm_gemm_plan *plan,
                                    const bm_gemm_pass *pass,
                                    bm_gemm_dtype dtype)
{
    unsigned variant = bm_gemm_pass_variant(plan, pass);
    if (dtype == BM_GEMM_I8_I32 || dtype == BM_GEMM_I8_F32) {
        uint32_t bk = pass->tile.bk;
        uint32_t chunk_steps = 1024u / bk;
        uint32_t chunk_k = chunk_steps * bk;
        if (plan->splits <= 1) {
            if (plan->k <= chunk_k) {
                variant |= BM_GEMM_I8_NOCHUNK;
            }
        } else {
            uint32_t total_steps =
                (uint32_t)(((uint64_t)plan->k + bk - 1) / bk);
            uint32_t max_steps = (total_steps + plan->splits - 1) / plan->splits;
            if (max_steps <= chunk_steps) {
                variant |= BM_GEMM_I8_NOCHUNK;
            }
        }
    }
    return variant;
}

static id<MTLComputePipelineState>
gemm_i8_pipeline(id<MTLDevice> device, const bm_gemm_tile *tile,
                 bm_gemm_dtype dtype, unsigned variant, char *message,
                 size_t message_size)
{
    int split_k = (variant & BM_GEMM_SPLIT_K) != 0;
    int out_i32 = (dtype == BM_GEMM_I8_I32) || split_k;
    int chunked = (variant & BM_GEMM_I8_NOCHUNK) == 0;
    int wide = tile->bk % 8 == 0 && tile->bn % 8 == 0 &&
               (tile->bk + tile->pad) % 8 == 0 &&
               (tile->bn + tile->pad) % 8 == 0;
    int wide_stage = 0;
    if (!wide && (variant & BM_GEMM_WIDE_STAGE) != 0 &&
        tile->bk % 8 == 0 && tile->bn % 8 == 0) {
        bm_gemm_tile wide_tile = *tile;
        wide_tile.pad = 8;
        if (bm_gemm_tile_memory(&wide_tile, 1u) <= BM_GEMM_THREADGROUP_BYTES) {
            wide_stage = 1;
        }
    }
    int vec = (wide || wide_stage) ? 8 : 4;
    uint32_t pad_smem = wide_stage ? 8u : tile->pad;
    int unaligned_a = wide_stage && (variant & BM_GEMM_ALIGN_A8) == 0;
    int unaligned_b = wide_stage && (variant & BM_GEMM_ALIGN_B8) == 0;
    int fast_k = (variant & BM_GEMM_FAST_K) != 0 &&
                 (variant & BM_GEMM_EDGE_K) == 0;
    int unroll_kk = fast_k && tile->bk >= 16;
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    options.preprocessorMacros = @{
        @"GEMM_OUT" : out_i32 ? @"int" : @"float",
        @"GEMM_OUT_I32" : out_i32 ? @1 : @0,
        @"GEMM_I8_CHUNKED" : chunked ? @1 : @0,
        @"GEMM_VEC" : @(vec),
        @"GEMM_BM" : @(tile->bm),
        @"GEMM_BN" : @(tile->bn),
        @"GEMM_BK" : @(tile->bk),
        @"GEMM_SGM" : @(tile->sg_m),
        @"GEMM_SGN" : @(tile->sg_n),
        @"GEMM_PAD" : @(tile->pad),
        @"GEMM_PAD_SMEM" : @(pad_smem),
        @"GEMM_SWIZZLE" : @(tile->swizzle),
        @"GEMM_STAGES" : @(tile->stages),
        @"GEMM_SHIFT" : @((variant & BM_GEMM_SHIFTED) != 0),
        @"GEMM_RAGGED" : @((variant & BM_GEMM_RAGGED) != 0),
        @"GEMM_SPLIT_K" : @(split_k),
        @"GEMM_EDGE_K" : @((variant & BM_GEMM_EDGE_K) != 0),
        @"GEMM_FAST_K" : @(fast_k),
        @"GEMM_UNROLL_KK" : @(unroll_kk),
        @"GEMM_UNALIGNED_A" : @(unaligned_a),
        @"GEMM_UNALIGNED_B" : @(unaligned_b),
    };
    NSError *error = nil;
    id<MTLLibrary> library =
        [device newLibraryWithSource:tile_source_i8(tile, unroll_kk)
                             options:options
                               error:&error];
    id<MTLFunction> function = [library newFunctionWithName:@"gemm"];
    id<MTLComputePipelineState> pipeline =
        function == nil ? nil
                        : [device newComputePipelineStateWithFunction:function
                                                                error:&error];
    if (pipeline == nil) {
        snprintf(message, message_size, "Metal refused the int8 GEMM kernel: %s",
                 error != nil ? error.localizedDescription.UTF8String
                              : "no reason given");
        return nil;
    }
    if (pipeline.maxTotalThreadsPerThreadgroup <
        bm_gemm_tile_threads(tile)) {
        snprintf(message, message_size,
                 "the int8 GEMM kernel runs at most %lu threads per "
                 "threadgroup, not the tile's %u",
                 (unsigned long)pipeline.maxTotalThreadsPerThreadgroup,
                 bm_gemm_tile_threads(tile));
        return nil;
    }
    return pipeline;
}

id<MTLComputePipelineState> bm_gemm_pipeline_dtype(id<MTLDevice> device,
                                                   const bm_gemm_tile *tile,
                                                   bm_gemm_dtype dtype,
                                                   unsigned variant,
                                                   char *message,
                                                   size_t message_size)
{
    uint32_t element_bytes = bm_gemm_dtype_bytes(dtype);
    if (device == nil || element_bytes == 0 ||
        bm_gemm_tile_check(tile, element_bytes) != BM_OK) {
        snprintf(message, message_size, "the GEMM tile is not one the kernel "
                                        "can be built for");
        return nil;
    }
    if (dtype == BM_GEMM_I8_I32 || dtype == BM_GEMM_I8_F32) {
        return gemm_i8_pipeline(device, tile, dtype, variant, message,
                                message_size);
    }
    int half = element_bytes == 2;
    int bf16 = dtype == BM_GEMM_BF16;
    int split_k = (variant & BM_GEMM_SPLIT_K) != 0;
    int staged_f32 = 0;
    if (!half && !split_k && (variant & BM_GEMM_STAGED_STORE) != 0 &&
        tile->bn % 4 == 0) {
        uint32_t band = tile->bm > 32 && tile->sg_m % 2 == 0 ? tile->bm / 2
                                                             : tile->bm;
        uint32_t out_bytes = band * (tile->bn + tile->pad) * 4u;
        if (out_bytes <= BM_GEMM_THREADGROUP_BYTES) {
            staged_f32 = 1;
        }
    }
    int direct = (!half && !staged_f32) || split_k;
    // A 16-bit tile whose staged rows are whole groups of 8 elements stages
    // them 16 bytes at a time: one access a row where 4-element ones take two.
    // Only a product whose rows of A and B start on 16 bytes can take it
    // directly, which bm_gemm_choose decides from k and n. When only one or
    // neither operand is 8-aligned, BM_GEMM_WIDE_STAGE still stages 8 elements
    // per thread into an 8-padded threadgroup buffer using 16-byte loads for
    // any aligned operand and two packed 4-element loads for any unaligned
    // operand.
    int wide = half && tile->bk % 8 == 0 && tile->bn % 8 == 0 &&
               (tile->bk + tile->pad) % 8 == 0 &&
               (tile->bn + tile->pad) % 8 == 0;
    int wide_stage = 0;
    if (half && !wide && (variant & BM_GEMM_WIDE_STAGE) != 0 &&
        tile->bk % 8 == 0 && tile->bn % 8 == 0) {
        bm_gemm_tile wide_tile = *tile;
        wide_tile.pad = 8;
        if (bm_gemm_tile_memory(&wide_tile, element_bytes) <=
            BM_GEMM_THREADGROUP_BYTES) {
            wide_stage = 1;
        }
    }
    int vec = (wide || wide_stage) ? 8 : 4;
    uint32_t pad_smem = wide_stage ? 8u : tile->pad;
    int unaligned_a = wide_stage && (variant & BM_GEMM_ALIGN_A8) == 0;
    int unaligned_b = wide_stage && (variant & BM_GEMM_ALIGN_B8) == 0;
    uint32_t threads = bm_gemm_tile_threads(tile);
    uint32_t a_total = tile->bm * tile->bk / (uint32_t)vec;
    uint32_t b_total = tile->bk * tile->bn / (uint32_t)vec;
    uint32_t a_vecs = (a_total + threads - 1) / threads;
    uint32_t b_vecs = (b_total + threads - 1) / threads;
    int fast_k = (variant & BM_GEMM_FAST_K) != 0 &&
                 (tile->stages == 2 || half || tile->bm >= 32 ||
                  tile->bn >= 32) &&
                 (variant & BM_GEMM_EDGE_K) == 0;
    int unroll_2x = fast_k && half && !wide_stage && !split_k &&
                    (variant & BM_GEMM_RAGGED) == 0 &&
                    (variant & BM_GEMM_EDGE_VEC) == 0 &&
                    tile->bm == 64 && tile->bn == 64 &&
                    a_vecs == 1 && b_vecs == 1;
    int unroll_kk = fast_k && tile->bk >= 16 && !unroll_2x;
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    if (bf16) {
        options.languageVersion = MTLLanguageVersion3_1;
    }
    NSString *elem_type = bf16 ? @"bfloat" : (half ? @"half" : @"float");
    NSString *p4_type =
        bf16 ? @"packed_bfloat4" : (half ? @"packed_half4" : @"packed_float4");
    options.preprocessorMacros = @{
        @"GEMM_T" : elem_type,
        @"GEMM_OUT" : (!half || split_k) ? @"float" : elem_type,
        @"GEMM_P4" : p4_type,
        @"GEMM_VEC" : @(vec),
        @"GEMM_DIRECT" : direct ? @1 : @0,
        @"GEMM_OUT_F32" : staged_f32 ? @1 : @0,
        @"GEMM_BM" : @(tile->bm),
        @"GEMM_BN" : @(tile->bn),
        @"GEMM_BK" : @(tile->bk),
        @"GEMM_SGM" : @(tile->sg_m),
        @"GEMM_SGN" : @(tile->sg_n),
        @"GEMM_PAD" : @(tile->pad),
        @"GEMM_PAD_SMEM" : @(pad_smem),
        @"GEMM_SWIZZLE" : @(tile->swizzle),
        @"GEMM_STAGES" : @(tile->stages),
        @"GEMM_SHIFT" : @((variant & BM_GEMM_SHIFTED) != 0),
        @"GEMM_RAGGED" : @((variant & BM_GEMM_RAGGED) != 0),
        @"GEMM_SPLIT_K" : @(split_k),
        @"GEMM_EDGE_K" : @((variant & BM_GEMM_EDGE_K) != 0),
        @"GEMM_EDGE_VEC" : @((variant & BM_GEMM_EDGE_VEC) != 0),
        @"GEMM_FAST_K" : @(fast_k),
        @"GEMM_UNROLL_2X" : @(unroll_2x),
        @"GEMM_UNROLL_KK" : @(unroll_kk),
        @"GEMM_UNALIGNED_VEC8" : @(wide_stage),
        @"GEMM_UNALIGNED_A" : @(unaligned_a),
        @"GEMM_UNALIGNED_B" : @(unaligned_b),
    };
    NSError *error = nil;
    id<MTLLibrary> library =
        [device newLibraryWithSource:tile_source(tile, direct, unroll_kk)
                             options:options
                               error:&error];
    id<MTLFunction> function = [library newFunctionWithName:@"gemm"];
    id<MTLComputePipelineState> pipeline =
        function == nil ? nil
                        : [device newComputePipelineStateWithFunction:function
                                                                error:&error];
    if (pipeline == nil) {
        snprintf(message, message_size, "Metal refused the GEMM kernel: %s",
                 error != nil ? error.localizedDescription.UTF8String
                              : "no reason given");
        return nil;
    }
    if (pipeline.maxTotalThreadsPerThreadgroup <
        bm_gemm_tile_threads(tile)) {
        snprintf(message, message_size,
                 "the GEMM kernel runs at most %lu threads per threadgroup, "
                 "not the tile's %u",
                 (unsigned long)pipeline.maxTotalThreadsPerThreadgroup,
                 bm_gemm_tile_threads(tile));
        return nil;
    }
    return pipeline;
}

id<MTLComputePipelineState> bm_gemm_pipeline(id<MTLDevice> device,
                                             const bm_gemm_tile *tile,
                                             uint32_t element_bytes,
                                             unsigned variant, char *message,
                                             size_t message_size)
{
    if (element_bytes != 2 && element_bytes != 4) {
        snprintf(message, message_size, "the GEMM tile is not one the kernel "
                                        "can be built for");
        return nil;
    }
    return bm_gemm_pipeline_dtype(
        device, tile, element_bytes == 2 ? BM_GEMM_F16 : BM_GEMM_F32, variant,
        message, message_size);
}

void bm_gemm_encode(id<MTLComputeCommandEncoder> encoder,
                    id<MTLComputePipelineState> const *pipelines,
                    const bm_gemm_plan *plan, id<MTLBuffer> a, id<MTLBuffer> b,
                    id<MTLBuffer> c)
{
    for (uint32_t p = 0; p < plan->pass_count; p++) {
        const bm_gemm_pass *pass = &plan->passes[p];
        [encoder setComputePipelineState:pipelines[p]];
        [encoder setBuffer:a offset:0 atIndex:0];
        [encoder setBuffer:b offset:0 atIndex:1];
        [encoder setBuffer:c offset:0 atIndex:2];
        if (plan->small) {
            gemm_small_shape direct = {
                .n = plan->n,
                .k = plan->k,
                .total = (plan->m / 8) * (plan->n / 8),
                .blocks_n = plan->n / 8,
            };
            [encoder setBytes:&direct length:sizeof direct atIndex:3];
        } else {
            if (pass->row0 != 0 || pass->col0 != 0) {
                gemm_shift_shape shape = {
                    .m = plan->m,
                    .n = plan->n,
                    .k = plan->k,
                    .tiles_m = pass->tiles_m,
                    .tiles_n = pass->tiles_n,
                    .row_base = pass->row0,
                    .col_base = pass->col0,
                };
                [encoder setBytes:&shape length:sizeof shape atIndex:3];
            } else {
                gemm_shape shape = {
                    .m = plan->m,
                    .n = plan->n,
                    .k = plan->k,
                    .tiles_m = pass->tiles_m,
                    .tiles_n = pass->tiles_n,
                };
                [encoder setBytes:&shape length:sizeof shape atIndex:3];
            }
        }
        [encoder dispatchThreadgroups:MTLSizeMake(pass->groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(pass->threads, 1, 1)];
    }
}

void bm_gemm_encode_split(id<MTLComputeCommandEncoder> encoder,
                          id<MTLComputePipelineState> const *pipelines,
                          id<MTLComputePipelineState> reduce,
                          const bm_gemm_plan *plan, id<MTLBuffer> a,
                          id<MTLBuffer> b, id<MTLBuffer> c,
                          id<MTLBuffer> scratch)
{
    if (plan->splits <= 1) {
        bm_gemm_encode(encoder, pipelines, plan, a, b, c);
        return;
    }
    for (uint32_t p = 0; p < plan->pass_count; p++) {
        const bm_gemm_pass *pass = &plan->passes[p];
        uint32_t total_steps =
            (uint32_t)(((uint64_t)plan->k + pass->tile.bk - 1) /
                       pass->tile.bk);
        uint32_t k_q = total_steps / plan->splits;
        uint32_t k_r = total_steps % plan->splits;
        [encoder setComputePipelineState:pipelines[p]];
        [encoder setBuffer:a offset:0 atIndex:0];
        [encoder setBuffer:b offset:0 atIndex:1];
        [encoder setBuffer:scratch offset:0 atIndex:2];
        if (pass->row0 != 0 || pass->col0 != 0) {
            gemm_shift_split_shape shape = {
                .m = plan->m,
                .n = plan->n,
                .k = plan->k,
                .tiles_m = pass->tiles_m,
                .tiles_n = pass->tiles_n,
                .row_base = pass->row0,
                .col_base = pass->col0,
                .k_q = k_q,
                .k_r = k_r,
            };
            [encoder setBytes:&shape length:sizeof shape atIndex:3];
        } else {
            gemm_split_shape shape = {
                .m = plan->m,
                .n = plan->n,
                .k = plan->k,
                .tiles_m = pass->tiles_m,
                .tiles_n = pass->tiles_n,
                .k_q = k_q,
                .k_r = k_r,
            };
            [encoder setBytes:&shape length:sizeof shape atIndex:3];
        }
        [encoder dispatchThreadgroups:MTLSizeMake(pass->groups, plan->splits, 1)
                threadsPerThreadgroup:MTLSizeMake(pass->threads, 1, 1)];
    }
    uint32_t count = plan->m * plan->n;
    uint32_t tg = count <= 1024 ? 32u : (count <= 8192 ? 64u : 128u);
    NSUInteger max_tg = reduce.maxTotalThreadsPerThreadgroup;
    if (tg > max_tg) {
        tg = (uint32_t)max_tg;
    }
    uint32_t groups = (uint32_t)(((uint64_t)count + tg - 1) / tg);
    gemm_reduce_shape rshape = {
        .count = count,
        .splits = plan->splits,
    };
    [encoder setComputePipelineState:reduce];
    [encoder setBuffer:scratch offset:0 atIndex:0];
    [encoder setBuffer:c offset:0 atIndex:1];
    [encoder setBytes:&rshape length:sizeof rshape atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}
