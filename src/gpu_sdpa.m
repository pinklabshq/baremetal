// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <baremetal/sdpa.h>

#define BM_SDPA_TIMEOUT_MS 60000ULL
#define BM_SDPA_ALIGN_BYTES 256u

typedef struct sdpa_gpu_params {
    uint32_t batch;
    uint32_t hq;
    uint32_t hkv;
    uint32_t nq;
    uint32_t nkv;
    uint32_t d;
    float scale_log2;
    float inv_scale_log2_6;
    uint32_t causal;
    uint32_t q_blocks;
    uint32_t splits;
    uint32_t kv_stride;
} sdpa_gpu_params;

// Prefill FlashAttention kernel for FP16 and BF16:
// Loads Q transposed once into simdgroup matrices before the K/V loop, then
// computes S^T = K * Q^T and O += P * V with zero transpose=true loads inside
// the hot loop. All accumulations and softmax statistics stay in float32.
static const char sdpa_prefill_st_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "typedef FA_T T;\n"
    "typedef vec<T, FA_VEC> TV;\n"
    "typedef vec<T, 4> T4;\n"
    "#define THREADS (FA_NSG * 32)\n"
    "#define WM (FA_TM * 8)\n"
    "#define FA_BR (FA_NSG * WM)\n"
    "#define TD (FA_D / 8)\n"
    "#define TC (FA_BC / 8)\n"
    "#define LDKV (FA_D + FA_KVPAD)\n"
    "#define LDS_T (8 + FA_TPAD)\n"
    "#define LDP (FA_BC)\n"
    "#define S_FLOATS (FA_TM * FA_BC * LDS_T)\n"
    "#define P_FLOATS ((WM * LDP * sizeof(T) + 3) / 4)\n"
    "#define SG_FLOATS_1 (S_FLOATS > P_FLOATS ? S_FLOATS : P_FLOATS)\n"
    "#define SG_FLOATS (SG_FLOATS_1 > 64 ? SG_FLOATS_1 : 64)\n"
    "#define EPT (FA_BC / 4)\n"
    "struct sdpa_params {\n"
    "    uint batch, hq, hkv, nq, nkv, d;\n"
    "    float scale_log2;\n"
    "    float inv_scale_log2_6;\n"
    "    uint causal;\n"
    "    uint q_blocks;\n"
    "    uint splits;\n"
    "    uint kv_stride;\n"
    "};\n"
    "static inline void tg_load_fast(device const T *base, threadgroup T *dst,\n"
    "                                uint k0, uint tid) {\n"
    "    constexpr uint vecs_per_row = FA_D / FA_VEC;\n"
    "    constexpr uint total_vecs = FA_BC * vecs_per_row;\n"
    "    for (uint idx = tid; idx < total_vecs; idx += THREADS) {\n"
    "        uint r = idx / vecs_per_row;\n"
    "        uint c = (idx - r * vecs_per_row) * FA_VEC;\n"
    "        *(threadgroup TV *)(dst + r * LDKV + c) =\n"
    "            *(device const TV *)(base + (size_t)(k0 + r) * FA_D + c);\n"
    "    }\n"
    "}\n"
    "static inline void tg_load_safe(device const T *base, threadgroup T *dst,\n"
    "                                uint k0, uint nkv, uint tid) {\n"
    "    constexpr uint vecs_per_row = FA_D / FA_VEC;\n"
    "    constexpr uint total_vecs = FA_BC * vecs_per_row;\n"
    "    for (uint idx = tid; idx < total_vecs; idx += THREADS) {\n"
    "        uint r = idx / vecs_per_row;\n"
    "        uint c = (idx - r * vecs_per_row) * FA_VEC;\n"
    "        *(threadgroup TV *)(dst + r * LDKV + c) =\n"
    "            (k0 + r < nkv)\n"
    "                ? *(device const TV *)(base + (size_t)(k0 + r) * FA_D + c)\n"
    "                : TV(0);\n"
    "    }\n"
    "}\n"
    "kernel void sdpa_prefill_st(\n"
    "    device const T *Q [[buffer(0)]],\n"
    "    device const T *K [[buffer(1)]],\n"
    "    device const T *V [[buffer(2)]],\n"
    "    device T *O [[buffer(3)]],\n"
    "    constant sdpa_params &p [[buffer(4)]],\n"
    "    uint3 gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint per_b = p.hq * p.q_blocks;\n"
    "    uint b = gid.x / per_b;\n"
    "    uint rem = gid.x - b * per_b;\n"
    "    uint hq_idx, raw_qb;\n"
    "#if FA_GRID_MODE == 1\n"
    "    raw_qb = rem / p.hq;\n"
    "    hq_idx = rem - raw_qb * p.hq;\n"
    "#elif FA_GRID_MODE == 2\n"
    "    uint tile_h = min(4u, p.hq);\n"
    "    uint per_tile = tile_h * p.q_blocks;\n"
    "    uint h_tile = rem / per_tile;\n"
    "    uint h_base = h_tile * tile_h;\n"
    "    uint h_cnt = min(tile_h, p.hq - h_base);\n"
    "    uint rem2 = rem - h_base * p.q_blocks;\n"
    "    raw_qb = rem2 / h_cnt;\n"
    "    hq_idx = h_base + (rem2 - raw_qb * h_cnt);\n"
    "#elif FA_GRID_MODE == 3\n"
    "    uint tile_h = min(8u, p.hq);\n"
    "    uint per_tile = tile_h * p.q_blocks;\n"
    "    uint h_tile = rem / per_tile;\n"
    "    uint h_base = h_tile * tile_h;\n"
    "    uint h_cnt = min(tile_h, p.hq - h_base);\n"
    "    uint rem2 = rem - h_base * p.q_blocks;\n"
    "    raw_qb = rem2 / h_cnt;\n"
    "    hq_idx = h_base + (rem2 - raw_qb * h_cnt);\n"
    "#else\n"
    "    hq_idx = rem / p.q_blocks;\n"
    "    raw_qb = rem - hq_idx * p.q_blocks;\n"
    "#endif\n"
    "    uint qb = p.causal ? (p.q_blocks - 1 - raw_qb) : raw_qb;\n"
    "    uint hkv_idx = hq_idx / (p.hq / p.hkv);\n"
    "    uint q0 = qb * FA_BR;\n"
    "    if (q0 >= p.nq) return;\n"
    "    uint sg_q0 = q0 + sg_id * WM;\n"
    "    device const T *q_base = Q + ((size_t)b * p.hq + hq_idx) * p.nq * FA_D;\n"
    "    device const T *k_base = K + ((size_t)b * p.hkv + hkv_idx) * p.kv_stride * FA_D;\n"
    "    device const T *v_base = V + ((size_t)b * p.hkv + hkv_idx) * p.kv_stride * FA_D;\n"
    "    device T *o_base = O + ((size_t)b * p.hq + hq_idx) * p.nq * FA_D;\n"
    "    threadgroup T smem_k[FA_BC * LDKV];\n"
    "    threadgroup T smem_v[FA_BC * LDKV];\n"
    "    threadgroup float smem_s[FA_NSG * SG_FLOATS];\n"
    "    threadgroup float *my_s = smem_s + sg_id * SG_FLOATS;\n"
    "    threadgroup T *my_p = (threadgroup T *)my_s;\n"
    "    threadgroup float my_alpha_buf[FA_NSG * WM];\n"
    "    threadgroup float *my_alpha = my_alpha_buf + sg_id * WM;\n"
    "    simdgroup_matrix<T, 8, 8> q_reg_T[FA_TM][TD];\n"
    "    if (sg_q0 + WM <= p.nq) {\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            device const T *qr = q_base + (size_t)(sg_q0 + tm * 8) * FA_D;\n"
    "            #pragma unroll\n"
    "            for (uint td = 0; td < TD; td++)\n"
    "                simdgroup_load(q_reg_T[tm][td], qr + td * 8, FA_D, ulong2(0, 0), true);\n"
    "        }\n"
    "    } else {\n"
    "        threadgroup T *q_tmp = (threadgroup T *)my_s;\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            uint r0 = sg_q0 + tm * 8;\n"
    "            #pragma unroll\n"
    "            for (uint td = 0; td < TD; td++) {\n"
    "                for (uint e = lid; e < 64; e += 32) {\n"
    "                    uint r = e >> 3, c = e & 7;\n"
    "                    q_tmp[e] = (r0 + r < p.nq)\n"
    "                        ? q_base[(size_t)(r0 + r) * FA_D + td * 8 + c] : T(0);\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                simdgroup_load(q_reg_T[tm][td], q_tmp, 8, ulong2(0, 0), true);\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    simdgroup_matrix<float, 8, 8> o_acc[FA_TM][TD];\n"
    "    #pragma unroll\n"
    "    for (uint tm = 0; tm < FA_TM; tm++)\n"
    "        #pragma unroll\n"
    "        for (uint td = 0; td < TD; td++)\n"
    "            o_acc[tm][td] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    uint q_in_8 = lid & 7;\n"
    "    uint grp = lid >> 3;\n"
    "    float m_state[FA_TM];\n"
    "    float l_state[FA_TM];\n"
    "    #pragma unroll\n"
    "    for (uint tm = 0; tm < FA_TM; tm++) { m_state[tm] = -INFINITY; l_state[tm] = 0.0f; }\n"
    "    int causal_shift = (int)p.nkv - (int)p.nq;\n"
    "    uint q_end = min(q0 + FA_BR, p.nq);\n"
    "    uint k_limit = p.nkv;\n"
    "    if (p.causal) {\n"
    "        int last_valid = (int)(q_end - 1) + causal_shift + 1;\n"
    "        k_limit = last_valid <= 0 ? 0u : min(p.nkv, (uint)last_valid);\n"
    "    }\n"
    "    uint k_fast_limit = p.nkv;\n"
    "    if (p.causal) {\n"
    "        int first_diag = (int)q0 + causal_shift + 1;\n"
    "        k_fast_limit = first_diag <= 0 ? 0u : min(p.nkv, (uint)first_diag);\n"
    "    }\n"
    "    uint k_fast_end = (k_fast_limit / FA_BC) * FA_BC;\n"
    "    for (uint k0 = 0; k0 < k_fast_end; k0 += FA_BC) {\n"
    "        tg_load_fast(k_base, smem_k, k0, tid);\n"
    "        tg_load_fast(v_base, smem_v, k0, tid);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#if FA_CAUSAL_SKIP\n"
    "        if (sg_q0 < p.nq) {\n"
    "#endif\n"
    "        {\n"
    "            simdgroup_matrix<T, 8, 8> k_cur, k_nxt;\n"
    "            simdgroup_load(k_cur, smem_k, LDKV);\n"
    "            #pragma unroll\n"
    "            for (uint tc = 0; tc < TC; tc++) {\n"
    "                simdgroup_matrix<float, 8, 8> s_T[FA_TM];\n"
    "                #pragma unroll\n"
    "                for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                    s_T[tm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD; td++) {\n"
    "                    uint nxt_td = td + 1;\n"
    "                    uint nxt_tc = tc;\n"
    "                    if (nxt_td == TD) { nxt_td = 0; nxt_tc = tc + 1; }\n"
    "                    if (nxt_tc < TC)\n"
    "                        simdgroup_load(k_nxt, smem_k + (nxt_tc * 8) * LDKV + nxt_td * 8, LDKV);\n"
    "                    #pragma unroll\n"
    "                    for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                        simdgroup_multiply_accumulate(s_T[tm], k_cur, q_reg_T[tm][td], s_T[tm]);\n"
    "                    k_cur = k_nxt;\n"
    "                }\n"
    "                #pragma unroll\n"
    "                for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                    simdgroup_store(s_T[tm], my_s + tm * (FA_BC * LDS_T) + (tc * 8) * LDS_T, LDS_T);\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float vals[FA_TM][EPT];\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            threadgroup const float *st_base = my_s + tm * (FA_BC * LDS_T) + (grp * EPT) * LDS_T + q_in_8;\n"
    "            #pragma unroll\n"
    "            for (uint e = 0; e < EPT; e++) vals[tm][e] = st_base[e * LDS_T];\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float neg_ms_arr[FA_TM];\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            float tmax = vals[tm][0];\n"
    "            #pragma unroll\n"
    "            for (uint e = 1; e < EPT; e++) tmax = max(tmax, vals[tm][e]);\n"
    "            tmax = max(tmax, simd_shuffle_xor(tmax, 8));\n"
    "            tmax = max(tmax, simd_shuffle_xor(tmax, 16));\n"
    "            float m_old = m_state[tm];\n"
    "            bool update_m = (m_old == -INFINITY) || (tmax > m_old + p.inv_scale_log2_6);\n"
    "            float m_new = update_m ? tmax : m_old;\n"
    "            float alpha = (m_old == -INFINITY) ? 0.0f : (update_m ? exp2((m_old - m_new) * p.scale_log2) : 1.0f);\n"
    "            neg_ms_arr[tm] = -m_new * p.scale_log2;\n"
    "            if (simd_any(alpha != 1.0f && m_old != -INFINITY)) {\n"
    "                if (grp == 0) my_alpha[tm * 8 + q_in_8] = alpha;\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                my_s[lid] = 0.0f; my_s[lid + 32] = 0.0f;\n"
    "                if (lid < 8) my_s[lid * 8 + lid] = my_alpha[tm * 8 + lid];\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                simdgroup_matrix<float, 8, 8> dm;\n"
    "                simdgroup_load(dm, my_s, 8);\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD; td++) {\n"
    "                    simdgroup_matrix<float, 8, 8> tmp;\n"
    "                    simdgroup_multiply(tmp, dm, o_acc[tm][td]);\n"
    "                    o_acc[tm][td] = tmp;\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            l_state[tm] *= alpha;\n"
    "            m_state[tm] = m_new;\n"
    "        }\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            float neg_ms = neg_ms_arr[tm];\n"
    "            float tsum = 0.0f;\n"
    "            threadgroup T *p_row = my_p + (tm * 8 + q_in_8) * LDP + grp * EPT;\n"
    "            #pragma unroll\n"
    "            for (uint e = 0; e < EPT; e += 4) {\n"
    "                float p0 = exp2(fma(vals[tm][e + 0], p.scale_log2, neg_ms));\n"
    "                float p1 = exp2(fma(vals[tm][e + 1], p.scale_log2, neg_ms));\n"
    "                float p2 = exp2(fma(vals[tm][e + 2], p.scale_log2, neg_ms));\n"
    "                float p3 = exp2(fma(vals[tm][e + 3], p.scale_log2, neg_ms));\n"
    "                tsum += (p0 + p1) + (p2 + p3);\n"
    "                *(threadgroup T4 *)(p_row + e) = T4(T(p0), T(p1), T(p2), T(p3));\n"
    "            }\n"
    "            tsum += simd_shuffle_xor(tsum, 8);\n"
    "            tsum += simd_shuffle_xor(tsum, 16);\n"
    "            l_state[tm] += tsum;\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        {\n"
    "            simdgroup_matrix<T, 8, 8> v_cur, v_nxt;\n"
    "            simdgroup_load(v_cur, smem_v, LDKV);\n"
    "            #pragma unroll\n"
    "            for (uint tc = 0; tc < TC; tc++) {\n"
    "                simdgroup_matrix<T, 8, 8> pf[FA_TM];\n"
    "                #pragma unroll\n"
    "                for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                    simdgroup_load(pf[tm], my_p + (tm * 8) * LDP + tc * 8, LDP);\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD; td++) {\n"
    "                    uint nxt_td = td + 1;\n"
    "                    uint nxt_tc = tc;\n"
    "                    if (nxt_td == TD) { nxt_td = 0; nxt_tc = tc + 1; }\n"
    "                    if (nxt_tc < TC)\n"
    "                        simdgroup_load(v_nxt, smem_v + (nxt_tc * 8) * LDKV + nxt_td * 8, LDKV);\n"
    "                    #pragma unroll\n"
    "                    for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                        simdgroup_multiply_accumulate(o_acc[tm][td], pf[tm], v_cur, o_acc[tm][td]);\n"
    "                    v_cur = v_nxt;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "#if FA_CAUSAL_SKIP\n"
    "        }\n"
    "#endif\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint k0 = k_fast_end; k0 < k_limit; k0 += FA_BC) {\n"
    "        tg_load_safe(k_base, smem_k, k0, p.nkv, tid);\n"
    "        tg_load_safe(v_base, smem_v, k0, p.nkv, tid);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#if FA_CAUSAL_SKIP\n"
    "        if (sg_q0 < p.nq && (!p.causal || (int)k0 <= (int)(min(sg_q0 + WM, p.nq) - 1) + causal_shift)) {\n"
    "#endif\n"
    "        for (uint tc = 0; tc < TC; tc++) {\n"
    "            simdgroup_matrix<float, 8, 8> s_T[FA_TM];\n"
    "            #pragma unroll\n"
    "            for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                s_T[tm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            #pragma unroll\n"
    "            for (uint td = 0; td < TD; td++) {\n"
    "                simdgroup_matrix<T, 8, 8> kf;\n"
    "                simdgroup_load(kf, smem_k + (tc * 8) * LDKV + td * 8, LDKV);\n"
    "                #pragma unroll\n"
    "                for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                    simdgroup_multiply_accumulate(s_T[tm], kf, q_reg_T[tm][td], s_T[tm]);\n"
    "            }\n"
    "            #pragma unroll\n"
    "            for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                simdgroup_store(s_T[tm], my_s + tm * (FA_BC * LDS_T) + (tc * 8) * LDS_T, LDS_T);\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float vals[FA_TM][EPT];\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            uint q_row = sg_q0 + tm * 8 + q_in_8;\n"
    "            int max_valid_k = (int)q_row + causal_shift;\n"
    "            threadgroup const float *st_base = my_s + tm * (FA_BC * LDS_T) + (grp * EPT) * LDS_T + q_in_8;\n"
    "            for (uint e = 0; e < EPT; e++) {\n"
    "                uint k_col = k0 + grp * EPT + e;\n"
    "                bool valid = (k_col < p.nkv) && (!p.causal || (int)k_col <= max_valid_k);\n"
    "                vals[tm][e] = valid ? st_base[e * LDS_T] : -INFINITY;\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float neg_ms_arr[FA_TM];\n"
    "        bool valid_row[FA_TM];\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            float tmax = vals[tm][0];\n"
    "            for (uint e = 1; e < EPT; e++) tmax = max(tmax, vals[tm][e]);\n"
    "            tmax = max(tmax, simd_shuffle_xor(tmax, 8));\n"
    "            tmax = max(tmax, simd_shuffle_xor(tmax, 16));\n"
    "            float m_old = m_state[tm];\n"
    "            float m_new = max(m_old, tmax);\n"
    "            float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new > m_old) ? exp2((m_old - m_new) * p.scale_log2) : 1.0f);\n"
    "            valid_row[tm] = (m_new > -INFINITY);\n"
    "            neg_ms_arr[tm] = valid_row[tm] ? (-m_new * p.scale_log2) : 0.0f;\n"
    "            if (simd_any(alpha != 1.0f && m_old != -INFINITY)) {\n"
    "                if (grp == 0) my_alpha[tm * 8 + q_in_8] = alpha;\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                my_s[lid] = 0.0f; my_s[lid + 32] = 0.0f;\n"
    "                if (lid < 8) my_s[lid * 8 + lid] = my_alpha[tm * 8 + lid];\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                simdgroup_matrix<float, 8, 8> dm;\n"
    "                simdgroup_load(dm, my_s, 8);\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD; td++) {\n"
    "                    simdgroup_matrix<float, 8, 8> tmp;\n"
    "                    simdgroup_multiply(tmp, dm, o_acc[tm][td]);\n"
    "                    o_acc[tm][td] = tmp;\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            l_state[tm] *= alpha;\n"
    "            m_state[tm] = m_new;\n"
    "        }\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            float neg_ms = neg_ms_arr[tm];\n"
    "            bool ok = valid_row[tm];\n"
    "            float tsum = 0.0f;\n"
    "            threadgroup T *p_row = my_p + (tm * 8 + q_in_8) * LDP + grp * EPT;\n"
    "            for (uint e = 0; e < EPT; e += 4) {\n"
    "                float v0 = vals[tm][e + 0], v1 = vals[tm][e + 1];\n"
    "                float v2 = vals[tm][e + 2], v3 = vals[tm][e + 3];\n"
    "                float p0 = (ok && v0 > -INFINITY) ? exp2(fma(v0, p.scale_log2, neg_ms)) : 0.0f;\n"
    "                float p1 = (ok && v1 > -INFINITY) ? exp2(fma(v1, p.scale_log2, neg_ms)) : 0.0f;\n"
    "                float p2 = (ok && v2 > -INFINITY) ? exp2(fma(v2, p.scale_log2, neg_ms)) : 0.0f;\n"
    "                float p3 = (ok && v3 > -INFINITY) ? exp2(fma(v3, p.scale_log2, neg_ms)) : 0.0f;\n"
    "                tsum += (p0 + p1) + (p2 + p3);\n"
    "                *(threadgroup T4 *)(p_row + e) = T4(T(p0), T(p1), T(p2), T(p3));\n"
    "            }\n"
    "            tsum += simd_shuffle_xor(tsum, 8);\n"
    "            tsum += simd_shuffle_xor(tsum, 16);\n"
    "            l_state[tm] += tsum;\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        #pragma unroll\n"
    "        for (uint tc = 0; tc < TC; tc++) {\n"
    "            simdgroup_matrix<T, 8, 8> pf[FA_TM];\n"
    "            #pragma unroll\n"
    "            for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                simdgroup_load(pf[tm], my_p + (tm * 8) * LDP + tc * 8, LDP);\n"
    "            #pragma unroll\n"
    "            for (uint td = 0; td < TD; td++) {\n"
    "                simdgroup_matrix<T, 8, 8> vf;\n"
    "                simdgroup_load(vf, smem_v + (tc * 8) * LDKV + td * 8, LDKV);\n"
    "                #pragma unroll\n"
    "                for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                    simdgroup_multiply_accumulate(o_acc[tm][td], pf[tm], vf, o_acc[tm][td]);\n"
    "            }\n"
    "        }\n"
    "#if FA_CAUSAL_SKIP\n"
    "        }\n"
    "#endif\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    #pragma unroll\n"
    "    for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "        if (grp == 0) my_alpha[tm * 8 + q_in_8] = l_state[tm] > 0.0f ? (1.0f / l_state[tm]) : 0.0f;\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    #pragma unroll\n"
    "    for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "        uint r0 = sg_q0 + tm * 8;\n"
    "        #pragma unroll\n"
    "        for (uint td = 0; td < TD; td++) {\n"
    "            simdgroup_store(o_acc[tm][td], my_s, 8);\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (r0 + 8 <= p.nq) {\n"
    "                if (lid < 16) {\n"
    "                    uint r = lid >> 1, c = (lid & 1) * 4;\n"
    "                    float inv_l = my_alpha[tm * 8 + r];\n"
    "                    threadgroup const float *e = my_s + r * 8 + c;\n"
    "                    *(device T4 *)(o_base + (size_t)(r0 + r) * FA_D + td * 8 + c) =\n"
    "                        T4(T(e[0]*inv_l), T(e[1]*inv_l), T(e[2]*inv_l), T(e[3]*inv_l));\n"
    "                }\n"
    "            } else {\n"
    "                for (uint e = lid; e < 64; e += 32) {\n"
    "                    uint r = e >> 3, c = e & 7;\n"
    "                    if (r0 + r < p.nq)\n"
    "                        o_base[(size_t)(r0 + r) * FA_D + td * 8 + c] = T(my_s[e] * my_alpha[tm * 8 + r]);\n"
    "                }\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "}\n";

// Prefill FlashAttention kernel for FP32 (D-split register-resident Q,
// disjoint score/P/diagonal threadgroup storage fitting within 24 KiB).
static const char sdpa_prefill_f32_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "typedef float T;\n"
    "typedef float4 TV;\n"
    "#define FA_NSG (FA_SGM * FA_SGD)\n"
    "#define THREADS (FA_NSG * 32)\n"
    "#define WM (FA_TM * 8)\n"
    "#define FA_BR (FA_SGM * WM)\n"
    "#define WD (FA_D / FA_SGD)\n"
    "#define TD_SG (WD / 8)\n"
    "#define TC (FA_BC / 8)\n"
    "#define LDS (FA_BC + 4)\n"
    "#define LDP (FA_BC + 4)\n"
    "#define S_FLOATS (WM * LDS)\n"
    "#define EPI_FLOATS (8 * WD)\n"
    "#define SLOT_FLOATS (S_FLOATS > EPI_FLOATS ? S_FLOATS : EPI_FLOATS)\n"
    "#define BUF_FLOATS (FA_NSG * SLOT_FLOATS)\n"
    "#define ROWS_PER_SG (WM / FA_SGD)\n"
    "#define TPR (32 / ROWS_PER_SG)\n"
    "#define EPT_TOTAL (FA_BC / TPR)\n"
    "struct sdpa_params {\n"
    "    uint batch, hq, hkv, nq, nkv, d;\n"
    "    float scale_log2;\n"
    "    float inv_scale_log2_6;\n"
    "    uint causal;\n"
    "    uint q_blocks;\n"
    "    uint splits;\n"
    "    uint kv_stride;\n"
    "};\n"
    "kernel void sdpa_prefill_f32(\n"
    "    device const T *Q [[buffer(0)]],\n"
    "    device const T *K [[buffer(1)]],\n"
    "    device const T *V [[buffer(2)]],\n"
    "    device T *O [[buffer(3)]],\n"
    "    constant sdpa_params &p [[buffer(4)]],\n"
    "    uint3 gid [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint per_b = p.hq * p.q_blocks;\n"
    "    uint b = gid.x / per_b;\n"
    "    uint rem = gid.x - b * per_b;\n"
    "    uint hq_idx, raw_qb;\n"
    "#if FA_GRID_MODE == 1\n"
    "    raw_qb = rem / p.hq;\n"
    "    hq_idx = rem - raw_qb * p.hq;\n"
    "#elif FA_GRID_MODE == 2\n"
    "    uint tile_h = min(4u, p.hq);\n"
    "    uint per_tile = tile_h * p.q_blocks;\n"
    "    uint h_tile = rem / per_tile;\n"
    "    uint h_base = h_tile * tile_h;\n"
    "    uint h_cnt = min(tile_h, p.hq - h_base);\n"
    "    uint rem2 = rem - h_base * p.q_blocks;\n"
    "    raw_qb = rem2 / h_cnt;\n"
    "    hq_idx = h_base + (rem2 - raw_qb * h_cnt);\n"
    "#elif FA_GRID_MODE == 3\n"
    "    uint tile_h = min(8u, p.hq);\n"
    "    uint per_tile = tile_h * p.q_blocks;\n"
    "    uint h_tile = rem / per_tile;\n"
    "    uint h_base = h_tile * tile_h;\n"
    "    uint h_cnt = min(tile_h, p.hq - h_base);\n"
    "    uint rem2 = rem - h_base * p.q_blocks;\n"
    "    raw_qb = rem2 / h_cnt;\n"
    "    hq_idx = h_base + (rem2 - raw_qb * h_cnt);\n"
    "#else\n"
    "    hq_idx = rem / p.q_blocks;\n"
    "    raw_qb = rem - hq_idx * p.q_blocks;\n"
    "#endif\n"
    "    uint qb = p.causal ? (p.q_blocks - 1 - raw_qb) : raw_qb;\n"
    "    uint hkv_idx = hq_idx / (p.hq / p.hkv);\n"
    "    uint q0 = qb * FA_BR;\n"
    "    if (q0 >= p.nq) return;\n"
    "    uint sg_m = sg_id / FA_SGD;\n"
    "    uint sg_d = sg_id % FA_SGD;\n"
    "    uint d0 = sg_d * WD;\n"
    "    uint m0 = q0 + sg_m * WM;\n"
    "    device const T *q_base = Q + ((size_t)b * p.hq + hq_idx) * p.nq * FA_D;\n"
    "    device const T *k_base = K + ((size_t)b * p.hkv + hkv_idx) * p.kv_stride * FA_D;\n"
    "    device const T *v_base = V + ((size_t)b * p.hkv + hkv_idx) * p.kv_stride * FA_D;\n"
    "    device T *o_base = O + ((size_t)b * p.hq + hq_idx) * p.nq * FA_D;\n"
    "    threadgroup float smem_buf[BUF_FLOATS];\n"
    "    threadgroup float smem_p[FA_BR * LDP];\n"
    "    threadgroup float smem_diag[(FA_BR / 8) * 64];\n"
    "    threadgroup float smem_alpha[FA_BR];\n"
    "    threadgroup uint rescale_mask[FA_BR / 8];\n"
    "    for (uint i = tid; i < (FA_BR / 8) * 64; i += THREADS) smem_diag[i] = 0.0f;\n"
    "    threadgroup float *my_buf = smem_buf + sg_id * SLOT_FLOATS;\n"
    "    threadgroup float *rg_s0 = smem_buf + (sg_m * FA_SGD) * SLOT_FLOATS;\n"
    "    threadgroup float *rg_p = smem_p + (sg_m * WM) * LDP;\n"
    "    simdgroup_matrix<float, 8, 8> q_reg[FA_TM][TD_SG];\n"
    "    if (m0 + WM <= p.nq) {\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            device const T *qr = q_base + (size_t)(m0 + tm * 8) * FA_D + d0;\n"
    "            #pragma unroll\n"
    "            for (uint td = 0; td < TD_SG; td++)\n"
    "                simdgroup_load(q_reg[tm][td], qr + td * 8, FA_D);\n"
    "        }\n"
    "    } else {\n"
    "        threadgroup T *q_tmp = (threadgroup T *)my_buf;\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            uint r0 = m0 + tm * 8;\n"
    "            for (uint e = lid; e < 8 * WD; e += 32) {\n"
    "                uint r = e / WD, c = e - r * WD;\n"
    "                q_tmp[e] = (r0 + r < p.nq) ? q_base[(size_t)(r0 + r) * FA_D + d0 + c] : 0.0f;\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            #pragma unroll\n"
    "            for (uint td = 0; td < TD_SG; td++)\n"
    "                simdgroup_load(q_reg[tm][td], q_tmp + td * 8, WD);\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    simdgroup_matrix<float, 8, 8> o_acc[FA_TM][TD_SG];\n"
    "    #pragma unroll\n"
    "    for (uint tm = 0; tm < FA_TM; tm++)\n"
    "        #pragma unroll\n"
    "        for (uint td = 0; td < TD_SG; td++)\n"
    "            o_acc[tm][td] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    uint local_row = lid / TPR;\n"
    "    uint sub = lid - local_row * TPR;\n"
    "    float m_state = -INFINITY;\n"
    "    float l_state = 0.0f;\n"
    "    int causal_shift = (int)p.nkv - (int)p.nq;\n"
    "    uint q_end = min(q0 + FA_BR, p.nq);\n"
    "    uint k_limit = p.nkv;\n"
    "    if (p.causal) {\n"
    "        int last_valid = (int)(q_end - 1) + causal_shift + 1;\n"
    "        k_limit = last_valid <= 0 ? 0u : min(p.nkv, (uint)last_valid);\n"
    "    }\n"
    "    uint k_fast_limit = p.nkv;\n"
    "    if (p.causal) {\n"
    "        int first_diag = (int)q0 + causal_shift + 1;\n"
    "        k_fast_limit = first_diag <= 0 ? 0u : min(p.nkv, (uint)first_diag);\n"
    "    }\n"
    "    uint k_fast_end = (k_fast_limit / FA_BC) * FA_BC;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint k0 = 0; k0 < k_fast_end; k0 += FA_BC) {\n"
    "        simdgroup_matrix<float, 8, 8> k_cur, k_nxt;\n"
    "        simdgroup_load(k_cur, k_base + (size_t)k0 * FA_D + d0, FA_D, ulong2(0, 0), true);\n"
    "        #pragma unroll\n"
    "        for (uint tc = 0; tc < TC; tc++) {\n"
    "            simdgroup_matrix<float, 8, 8> s_col[FA_TM];\n"
    "            #pragma unroll\n"
    "            for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                s_col[tm] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            #pragma unroll\n"
    "            for (uint td = 0; td < TD_SG; td++) {\n"
    "                uint nxt_td = td + 1;\n"
    "                uint nxt_tc = tc;\n"
    "                if (nxt_td == TD_SG) { nxt_td = 0; nxt_tc = tc + 1; }\n"
    "                if (nxt_tc < TC)\n"
    "                    simdgroup_load(k_nxt, k_base + (size_t)(k0 + nxt_tc * 8) * FA_D + d0 + nxt_td * 8, FA_D, ulong2(0, 0), true);\n"
    "                #pragma unroll\n"
    "                for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                    simdgroup_multiply_accumulate(s_col[tm], q_reg[tm][td], k_cur, s_col[tm]);\n"
    "                k_cur = k_nxt;\n"
    "            }\n"
    "            #pragma unroll\n"
    "            for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                simdgroup_store(s_col[tm], my_buf + (tm * 8) * LDS + tc * 8, LDS);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float vals[EPT_TOTAL];\n"
    "        uint row_in_rg = sg_d * ROWS_PER_SG + local_row;\n"
    "        uint c_sub = sub * EPT_TOTAL;\n"
    "        uint row_off = row_in_rg * LDS + c_sub;\n"
    "        #pragma unroll\n"
    "        for (uint e = 0; e < EPT_TOTAL; e += 4) {\n"
    "            float4 sum4 = *(threadgroup const float4 *)(rg_s0 + row_off + e);\n"
    "            #pragma unroll\n"
    "            for (uint sd = 1; sd < FA_SGD; sd++)\n"
    "                sum4 += *(threadgroup const float4 *)(rg_s0 + sd * SLOT_FLOATS + row_off + e);\n"
    "            vals[e + 0] = sum4.x; vals[e + 1] = sum4.y;\n"
    "            vals[e + 2] = sum4.z; vals[e + 3] = sum4.w;\n"
    "        }\n"
    "        uint row_in_blk = sg_m * WM + row_in_rg;\n"
    "        float tmax = vals[0];\n"
    "        #pragma unroll\n"
    "        for (uint e = 1; e < EPT_TOTAL; e++) tmax = max(tmax, vals[e]);\n"
    "        tmax = max(tmax, simd_shuffle_xor(tmax, 1));\n"
    "        tmax = max(tmax, simd_shuffle_xor(tmax, 2));\n"
    "#if TPR == 8\n"
    "        tmax = max(tmax, simd_shuffle_xor(tmax, 4));\n"
    "#endif\n"
    "        float m_old = m_state;\n"
    "        bool update_m = (m_old == -INFINITY) || (tmax > m_old + p.inv_scale_log2_6);\n"
    "        float m_new = update_m ? tmax : m_old;\n"
    "        float alpha = (m_old == -INFINITY) ? 0.0f : (update_m ? exp2((m_old - m_new) * p.scale_log2) : 1.0f);\n"
    "        float neg_ms = -m_new * p.scale_log2;\n"
    "        float tsum = 0.0f;\n"
    "        threadgroup float *p_row = smem_p + row_in_blk * LDP + c_sub;\n"
    "        #pragma unroll\n"
    "        for (uint e = 0; e < EPT_TOTAL; e += 4) {\n"
    "            float p0 = exp2(fma(vals[e + 0], p.scale_log2, neg_ms));\n"
    "            float p1 = exp2(fma(vals[e + 1], p.scale_log2, neg_ms));\n"
    "            float p2 = exp2(fma(vals[e + 2], p.scale_log2, neg_ms));\n"
    "            float p3 = exp2(fma(vals[e + 3], p.scale_log2, neg_ms));\n"
    "            tsum += (p0 + p1) + (p2 + p3);\n"
    "            *(threadgroup float4 *)(p_row + e) = float4(p0, p1, p2, p3);\n"
    "        }\n"
    "        tsum += simd_shuffle_xor(tsum, 1);\n"
    "        tsum += simd_shuffle_xor(tsum, 2);\n"
    "#if TPR == 8\n"
    "        tsum += simd_shuffle_xor(tsum, 4);\n"
    "#endif\n"
    "        l_state = l_state * alpha + tsum;\n"
    "        m_state = m_new;\n"
    "        uint diag_idx = sg_m * FA_TM + (row_in_rg >> 3);\n"
    "        if (sub == 0) {\n"
    "            uint r8 = row_in_rg & 7;\n"
    "            smem_diag[diag_idx * 64 + r8 * 8 + r8] = alpha;\n"
    "        }\n"
    "        bool need = simd_any(alpha != 1.0f && m_old != -INFINITY);\n"
    "#if ROWS_PER_SG == 4\n"
    "        if (lid == 0 && (sg_d & 1) == 0) rescale_mask[diag_idx] = need ? 1u : 0u;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid == 0 && (sg_d & 1) == 1 && need) rescale_mask[diag_idx] = 1u;\n"
    "#else\n"
    "        if (lid == 0) rescale_mask[diag_idx] = need ? 1u : 0u;\n"
    "#endif\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            uint d_idx = sg_m * FA_TM + tm;\n"
    "            if (rescale_mask[d_idx] != 0u) {\n"
    "                simdgroup_matrix<float, 8, 8> dm;\n"
    "                simdgroup_load(dm, smem_diag + d_idx * 64, 8);\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD_SG; td++) {\n"
    "                    simdgroup_matrix<float, 8, 8> tmp;\n"
    "                    simdgroup_multiply(tmp, dm, o_acc[tm][td]);\n"
    "                    o_acc[tm][td] = tmp;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        simdgroup_matrix<float, 8, 8> v_cur, v_nxt;\n"
    "        simdgroup_load(v_cur, v_base + (size_t)k0 * FA_D + d0, FA_D);\n"
    "        #pragma unroll\n"
    "        for (uint tc = 0; tc < TC; tc++) {\n"
    "            simdgroup_matrix<float, 8, 8> pf[FA_TM];\n"
    "            #pragma unroll\n"
    "            for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                simdgroup_load(pf[tm], rg_p + (tm * 8) * LDP + tc * 8, LDP);\n"
    "            #pragma unroll\n"
    "            for (uint td = 0; td < TD_SG; td++) {\n"
    "                uint nxt_td = td + 1;\n"
    "                uint nxt_tc = tc;\n"
    "                if (nxt_td == TD_SG) { nxt_td = 0; nxt_tc = tc + 1; }\n"
    "                if (nxt_tc < TC)\n"
    "                    simdgroup_load(v_nxt, v_base + (size_t)(k0 + nxt_tc * 8) * FA_D + d0 + nxt_td * 8, FA_D);\n"
    "                #pragma unroll\n"
    "                for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                    simdgroup_multiply_accumulate(o_acc[tm][td], pf[tm], v_cur, o_acc[tm][td]);\n"
    "                v_cur = v_nxt;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint k0 = k_fast_end; k0 < k_limit; k0 += FA_BC) {\n"
    "        bool full_k = (k0 + FA_BC <= p.nkv);\n"
    "        simdgroup_matrix<float, 8, 8> s_acc[FA_TM][TC];\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++)\n"
    "            #pragma unroll\n"
    "            for (uint tc = 0; tc < TC; tc++)\n"
    "                s_acc[tm][tc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        for (uint tc = 0; tc < TC; tc++) {\n"
    "            uint r0 = k0 + tc * 8;\n"
    "            if (full_k) {\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD_SG; td++) {\n"
    "                    simdgroup_matrix<float, 8, 8> kf;\n"
    "                    simdgroup_load(kf, k_base + (size_t)r0 * FA_D + d0 + td * 8, FA_D, ulong2(0, 0), true);\n"
    "                    #pragma unroll\n"
    "                    for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                        simdgroup_multiply_accumulate(s_acc[tm][tc], q_reg[tm][td], kf, s_acc[tm][tc]);\n"
    "                }\n"
    "            } else {\n"
    "                for (uint e = lid; e < 8 * WD; e += 32) {\n"
    "                    uint r = e / WD, c = e - r * WD;\n"
    "                    my_buf[e] = (r0 + r < p.nkv) ? k_base[(size_t)(r0 + r) * FA_D + d0 + c] : 0.0f;\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD_SG; td++) {\n"
    "                    simdgroup_matrix<float, 8, 8> kf;\n"
    "                    simdgroup_load(kf, my_buf + td * 8, WD, ulong2(0, 0), true);\n"
    "                    #pragma unroll\n"
    "                    for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                        simdgroup_multiply_accumulate(s_acc[tm][tc], q_reg[tm][td], kf, s_acc[tm][tc]);\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++)\n"
    "            #pragma unroll\n"
    "            for (uint tc = 0; tc < TC; tc++)\n"
    "                simdgroup_store(s_acc[tm][tc], my_buf + (tm * 8) * LDS + tc * 8, LDS);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float vals[EPT_TOTAL];\n"
    "        uint row_in_rg = sg_d * ROWS_PER_SG + local_row;\n"
    "        uint c_sub = sub * EPT_TOTAL;\n"
    "        uint row_off = row_in_rg * LDS + c_sub;\n"
    "        for (uint e = 0; e < EPT_TOTAL; e += 4) {\n"
    "            float4 sum4 = *(threadgroup const float4 *)(rg_s0 + row_off + e);\n"
    "            for (uint sd = 1; sd < FA_SGD; sd++)\n"
    "                sum4 += *(threadgroup const float4 *)(rg_s0 + sd * SLOT_FLOATS + row_off + e);\n"
    "            vals[e + 0] = sum4.x; vals[e + 1] = sum4.y;\n"
    "            vals[e + 2] = sum4.z; vals[e + 3] = sum4.w;\n"
    "        }\n"
    "        uint row_in_blk = sg_m * WM + row_in_rg;\n"
    "        uint q_row = q0 + row_in_blk;\n"
    "        int max_valid_k = (int)q_row + causal_shift;\n"
    "        float tmax = -INFINITY;\n"
    "        for (uint e = 0; e < EPT_TOTAL; e++) {\n"
    "            uint k_col = k0 + c_sub + e;\n"
    "            bool valid = (k_col < p.nkv) && (!p.causal || (int)k_col <= max_valid_k);\n"
    "            float v = valid ? vals[e] : -INFINITY;\n"
    "            vals[e] = v;\n"
    "            tmax = max(tmax, v);\n"
    "        }\n"
    "        tmax = max(tmax, simd_shuffle_xor(tmax, 1));\n"
    "        tmax = max(tmax, simd_shuffle_xor(tmax, 2));\n"
    "#if TPR == 8\n"
    "        tmax = max(tmax, simd_shuffle_xor(tmax, 4));\n"
    "#endif\n"
    "        float m_old = m_state;\n"
    "        float m_new = max(m_old, tmax);\n"
    "        float alpha = (m_old == -INFINITY) ? 0.0f : ((m_new > m_old) ? exp2((m_old - m_new) * p.scale_log2) : 1.0f);\n"
    "        bool ok = (m_new > -INFINITY);\n"
    "        float neg_ms = ok ? (-m_new * p.scale_log2) : 0.0f;\n"
    "        float tsum = 0.0f;\n"
    "        threadgroup float *p_row = smem_p + row_in_blk * LDP + c_sub;\n"
    "        for (uint e = 0; e < EPT_TOTAL; e += 4) {\n"
    "            float v0 = vals[e + 0], v1 = vals[e + 1];\n"
    "            float v2 = vals[e + 2], v3 = vals[e + 3];\n"
    "            float p0 = (ok && v0 > -INFINITY) ? exp2(fma(v0, p.scale_log2, neg_ms)) : 0.0f;\n"
    "            float p1 = (ok && v1 > -INFINITY) ? exp2(fma(v1, p.scale_log2, neg_ms)) : 0.0f;\n"
    "            float p2 = (ok && v2 > -INFINITY) ? exp2(fma(v2, p.scale_log2, neg_ms)) : 0.0f;\n"
    "            float p3 = (ok && v3 > -INFINITY) ? exp2(fma(v3, p.scale_log2, neg_ms)) : 0.0f;\n"
    "            tsum += (p0 + p1) + (p2 + p3);\n"
    "            *(threadgroup float4 *)(p_row + e) = float4(p0, p1, p2, p3);\n"
    "        }\n"
    "        tsum += simd_shuffle_xor(tsum, 1);\n"
    "        tsum += simd_shuffle_xor(tsum, 2);\n"
    "#if TPR == 8\n"
    "        tsum += simd_shuffle_xor(tsum, 4);\n"
    "#endif\n"
    "        l_state = l_state * alpha + tsum;\n"
    "        m_state = m_new;\n"
    "        uint diag_idx = sg_m * FA_TM + (row_in_rg >> 3);\n"
    "        if (sub == 0) {\n"
    "            uint r8 = row_in_rg & 7;\n"
    "            smem_diag[diag_idx * 64 + r8 * 8 + r8] = alpha;\n"
    "        }\n"
    "        bool need = simd_any(alpha != 1.0f && m_old != -INFINITY);\n"
    "#if ROWS_PER_SG == 4\n"
    "        if (lid == 0 && (sg_d & 1) == 0) rescale_mask[diag_idx] = need ? 1u : 0u;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid == 0 && (sg_d & 1) == 1 && need) rescale_mask[diag_idx] = 1u;\n"
    "#else\n"
    "        if (lid == 0) rescale_mask[diag_idx] = need ? 1u : 0u;\n"
    "#endif\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        #pragma unroll\n"
    "        for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "            uint d_idx = sg_m * FA_TM + tm;\n"
    "            if (rescale_mask[d_idx] != 0u) {\n"
    "                simdgroup_matrix<float, 8, 8> dm;\n"
    "                simdgroup_load(dm, smem_diag + d_idx * 64, 8);\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD_SG; td++) {\n"
    "                    simdgroup_matrix<float, 8, 8> tmp;\n"
    "                    simdgroup_multiply(tmp, dm, o_acc[tm][td]);\n"
    "                    o_acc[tm][td] = tmp;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (uint tc = 0; tc < TC; tc++) {\n"
    "            uint r0 = k0 + tc * 8;\n"
    "            simdgroup_matrix<float, 8, 8> pf[FA_TM];\n"
    "            #pragma unroll\n"
    "            for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                simdgroup_load(pf[tm], rg_p + (tm * 8) * LDP + tc * 8, LDP);\n"
    "            if (full_k) {\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD_SG; td++) {\n"
    "                    simdgroup_matrix<float, 8, 8> vf;\n"
    "                    simdgroup_load(vf, v_base + (size_t)r0 * FA_D + d0 + td * 8, FA_D);\n"
    "                    #pragma unroll\n"
    "                    for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                        simdgroup_multiply_accumulate(o_acc[tm][td], pf[tm], vf, o_acc[tm][td]);\n"
    "                }\n"
    "            } else {\n"
    "                for (uint e = lid; e < 8 * WD; e += 32) {\n"
    "                    uint r = e / WD, c = e - r * WD;\n"
    "                    my_buf[e] = (r0 + r < p.nkv) ? v_base[(size_t)(r0 + r) * FA_D + d0 + c] : 0.0f;\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD_SG; td++) {\n"
    "                    simdgroup_matrix<float, 8, 8> vf;\n"
    "                    simdgroup_load(vf, my_buf + td * 8, WD);\n"
    "                    #pragma unroll\n"
    "                    for (uint tm = 0; tm < FA_TM; tm++)\n"
    "                        simdgroup_multiply_accumulate(o_acc[tm][td], pf[tm], vf, o_acc[tm][td]);\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    {\n"
    "        uint row_in_rg = sg_d * ROWS_PER_SG + local_row;\n"
    "        uint row_in_blk = sg_m * WM + row_in_rg;\n"
    "        if (sub == 0) smem_alpha[row_in_blk] = l_state > 0.0f ? (1.0f / l_state) : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    constexpr uint out_vecs_per_row = WD / 4;\n"
    "    constexpr uint band_vecs = 8 * out_vecs_per_row;\n"
    "    #pragma unroll\n"
    "    for (uint tm = 0; tm < FA_TM; tm++) {\n"
    "        #pragma unroll\n"
    "        for (uint td = 0; td < TD_SG; td++)\n"
    "            simdgroup_store(o_acc[tm][td], my_buf + td * 8, WD);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint r0 = m0 + tm * 8;\n"
    "        uint blk_r0 = sg_m * WM + tm * 8;\n"
    "        for (uint idx = lid; idx < band_vecs; idx += 32) {\n"
    "            uint r = idx / out_vecs_per_row;\n"
    "            if (r0 + r < p.nq) {\n"
    "                float inv_l = smem_alpha[blk_r0 + r];\n"
    "                uint c = (idx - r * out_vecs_per_row) * 4;\n"
    "                threadgroup const float *src = my_buf + r * WD + c;\n"
    "                *(device float4 *)(o_base + (size_t)(r0 + r) * FA_D + d0 + c) =\n"
    "                    float4(src[0] * inv_l, src[1] * inv_l, src[2] * inv_l, src[3] * inv_l);\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n";

// Split-KV FlashDecoding kernels (partial pass + deterministic LSE combine).
// Shares each KV fetch across up to G_TILE GQA query heads, accumulates in
// float32, and supports FP16, BF16, FP32, D=64/128, causal/non-causal, Nq >= 1.
static const char sdpa_decode_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "typedef DEC_T T;\n"
    "typedef vec<T, 4> T4;\n"
    "#define D4 (DEC_D / 4)\n"
    "#define NSG DEC_NSG\n"
    "#define G_TILE DEC_GTILE\n"
    "#define UNROLL 2\n"
    "struct sdpa_params {\n"
    "    uint batch, hq, hkv, nq, nkv, d;\n"
    "    float scale_log2;\n"
    "    float inv_scale_log2_6;\n"
    "    uint causal;\n"
    "    uint q_blocks;\n"
    "    uint splits;\n"
    "    uint kv_stride;\n"
    "};\n"
    "kernel void sdpa_decode_part(\n"
    "    device const T *Q [[buffer(0)]],\n"
    "    device const T *K [[buffer(1)]],\n"
    "    device const T *V [[buffer(2)]],\n"
    "    device float *part_o [[buffer(3)]],\n"
    "    device float *part_m [[buffer(4)]],\n"
    "    device float *part_l [[buffer(5)]],\n"
    "    constant sdpa_params &p [[buffer(6)]],\n"
    "    uint3 gid [[threadgroup_position_in_grid]],\n"
    "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "    uint lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint split_id = gid.x;\n"
    "    uint tile_idx = gid.y;\n"
    "    uint bq = gid.z;\n"
    "    uint b = bq / p.nq;\n"
    "    uint qi = bq - b * p.nq;\n"
    "    uint g_ratio = p.hq / p.hkv;\n"
    "    uint tiles_per_kv = (g_ratio + G_TILE - 1) / G_TILE;\n"
    "    uint hkv_idx = tile_idx / tiles_per_kv;\n"
    "    uint g_in_kv = (tile_idx - hkv_idx * tiles_per_kv) * G_TILE;\n"
    "    uint hq_base = hkv_idx * g_ratio + g_in_kv;\n"
    "    uint g_cnt = min((uint)G_TILE, g_ratio - g_in_kv);\n"
    "    uint max_k = p.nkv;\n"
    "    if (p.causal) {\n"
    "        int lim = (int)qi + ((int)p.nkv - (int)p.nq) + 1;\n"
    "        max_k = lim <= 0 ? 0u : min(p.nkv, (uint)lim);\n"
    "    }\n"
    "    uint chunk = (max_k + p.splits - 1) / p.splits;\n"
    "    uint k_start = split_id * chunk;\n"
    "    uint k_end = min(k_start + chunk, max_k);\n"
    "    float4 qv[G_TILE];\n"
    "    #pragma unroll\n"
    "    for (uint g = 0; g < G_TILE; g++) {\n"
    "        if (g < g_cnt && lid < D4) {\n"
    "            size_t qoff = (((size_t)b * p.hq + hq_base + g) * p.nq + qi) * DEC_D + lid * 4;\n"
    "            qv[g] = float4(*(device const T4 *)(Q + qoff));\n"
    "        } else {\n"
    "            qv[g] = float4(0.0f);\n"
    "        }\n"
    "    }\n"
    "    float m_st[G_TILE], l_st[G_TILE];\n"
    "    float4 acc[G_TILE];\n"
    "    #pragma unroll\n"
    "    for (uint g = 0; g < G_TILE; g++) { m_st[g] = -INFINITY; l_st[g] = 0.0f; acc[g] = float4(0.0f); }\n"
    "    device const T *k_base = K + ((size_t)b * p.hkv + hkv_idx) * p.kv_stride * DEC_D;\n"
    "    device const T *v_base = V + ((size_t)b * p.hkv + hkv_idx) * p.kv_stride * DEC_D;\n"
    "    uint k = k_start + sg_id;\n"
    "    constexpr uint stride = NSG * UNROLL;\n"
    "    for (; k < k_end && (k_end - k) > NSG * (UNROLL - 1); k += stride) {\n"
    "        #pragma unroll\n"
    "        for (uint u = 0; u < UNROLL; u++) {\n"
    "            uint ku = k + u * NSG;\n"
    "            float4 kv = (lid < D4) ? float4(*(device const T4 *)(k_base + (size_t)ku * DEC_D + lid * 4)) : float4(0.0f);\n"
    "            float4 vv = (lid < D4) ? float4(*(device const T4 *)(v_base + (size_t)ku * DEC_D + lid * 4)) : float4(0.0f);\n"
    "            #pragma unroll\n"
    "            for (uint g = 0; g < G_TILE; g++) {\n"
    "                float d = dot(qv[g], kv);\n"
    "#if D4 == 16\n"
    "                d += simd_shuffle_xor(d, 1);\n"
    "                d += simd_shuffle_xor(d, 2);\n"
    "                d += simd_shuffle_xor(d, 4);\n"
    "                d += simd_shuffle_xor(d, 8);\n"
    "#else\n"
    "                d = simd_sum(d);\n"
    "#endif\n"
    "                float s = d * p.scale_log2;\n"
    "                float m_new = fmax(m_st[g], s);\n"
    "                float alpha = (m_st[g] == -INFINITY) ? 0.0f : exp2(m_st[g] - m_new);\n"
    "                float w = exp2(s - m_new);\n"
    "                m_st[g] = m_new;\n"
    "                l_st[g] = l_st[g] * alpha + w;\n"
    "                acc[g] = acc[g] * alpha + vv * w;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (; k < k_end; k += NSG) {\n"
    "        float4 kv = (lid < D4) ? float4(*(device const T4 *)(k_base + (size_t)k * DEC_D + lid * 4)) : float4(0.0f);\n"
    "        float4 vv = (lid < D4) ? float4(*(device const T4 *)(v_base + (size_t)k * DEC_D + lid * 4)) : float4(0.0f);\n"
    "        #pragma unroll\n"
    "        for (uint g = 0; g < G_TILE; g++) {\n"
    "            float d = dot(qv[g], kv);\n"
    "#if D4 == 16\n"
    "            d += simd_shuffle_xor(d, 1);\n"
    "            d += simd_shuffle_xor(d, 2);\n"
    "            d += simd_shuffle_xor(d, 4);\n"
    "            d += simd_shuffle_xor(d, 8);\n"
    "#else\n"
    "            d = simd_sum(d);\n"
    "#endif\n"
    "            float s = d * p.scale_log2;\n"
    "            float m_new = fmax(m_st[g], s);\n"
    "            float alpha = (m_st[g] == -INFINITY) ? 0.0f : exp2(m_st[g] - m_new);\n"
    "            float w = exp2(s - m_new);\n"
    "            m_st[g] = m_new;\n"
    "            l_st[g] = l_st[g] * alpha + w;\n"
    "            acc[g] = acc[g] * alpha + vv * w;\n"
    "        }\n"
    "    }\n"
    "    threadgroup float sm_m[G_TILE][NSG];\n"
    "    threadgroup float sm_l[G_TILE][NSG];\n"
    "    threadgroup float4 sm_o[G_TILE][NSG][D4];\n"
    "    #pragma unroll\n"
    "    for (uint g = 0; g < G_TILE; g++) {\n"
    "        if (lid == 0) { sm_m[g][sg_id] = m_st[g]; sm_l[g][sg_id] = l_st[g]; }\n"
    "        if (lid < D4) sm_o[g][sg_id][lid] = acc[g];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0) {\n"
    "        #pragma unroll\n"
    "        for (uint g = 0; g < G_TILE; g++) {\n"
    "            if (g >= g_cnt) break;\n"
    "            float gm = -INFINITY;\n"
    "            for (uint s = 0; s < NSG; s++) gm = fmax(gm, sm_m[g][s]);\n"
    "            float gl = 0.0f;\n"
    "            float4 go = float4(0.0f);\n"
    "            for (uint s = 0; s < NSG; s++) {\n"
    "                float ms = sm_m[g][s];\n"
    "                float a = (ms == -INFINITY) ? 0.0f : exp2(ms - gm);\n"
    "                gl += sm_l[g][s] * a;\n"
    "                if (lid < D4) go += sm_o[g][s][lid] * a;\n"
    "            }\n"
    "            size_t slot = (((size_t)b * p.nq + qi) * p.hq + hq_base + g) * p.splits + split_id;\n"
    "            if (lid == 0) { part_m[slot] = gm; part_l[slot] = gl; }\n"
    "            if (lid < D4) *(device float4 *)(part_o + slot * DEC_D + lid * 4) = go;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "kernel void sdpa_decode_combine(\n"
    "    device const float *part_o [[buffer(0)]],\n"
    "    device const float *part_m [[buffer(1)]],\n"
    "    device const float *part_l [[buffer(2)]],\n"
    "    device T *O [[buffer(3)]],\n"
    "    constant sdpa_params &p [[buffer(4)]],\n"
    "    uint3 gid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint hq_idx = gid.x;\n"
    "    uint bq = gid.y;\n"
    "    uint b = bq / p.nq;\n"
    "    uint qi = bq - b * p.nq;\n"
    "    if (hq_idx >= p.hq || b >= p.batch) return;\n"
    "    size_t base_slot = (((size_t)b * p.nq + qi) * p.hq + hq_idx) * p.splits;\n"
    "    float gm = -INFINITY;\n"
    "    for (uint s = 0; s < p.splits; s++) gm = fmax(gm, part_m[base_slot + s]);\n"
    "    float gl = 0.0f;\n"
    "    float4 go = float4(0.0f);\n"
    "    for (uint s = 0; s < p.splits; s++) {\n"
    "        float ms = part_m[base_slot + s];\n"
    "        float a = (ms == -INFINITY) ? 0.0f : exp2(ms - gm);\n"
    "        gl += part_l[base_slot + s] * a;\n"
    "        if (lid < D4) go += *(device const float4 *)(part_o + (base_slot + s) * DEC_D + lid * 4) * a;\n"
    "    }\n"
    "    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;\n"
    "    if (lid < D4) {\n"
    "        size_t ooff = (((size_t)b * p.hq + hq_idx) * p.nq + qi) * DEC_D + lid * 4;\n"
    "        *(device T4 *)(O + ooff) = T4(go * inv_l);\n"
    "    }\n"
    "}\n";

static int mul_size_overflow(size_t a, size_t b, size_t *out)
{
    return __builtin_mul_overflow(a, b, out);
}

static int add_size_overflow(size_t a, size_t b, size_t *out)
{
    return __builtin_add_overflow(a, b, out);
}

static int align_up_size(size_t v, size_t align, size_t *out)
{
    size_t rem = v % align;
    if (rem == 0) {
        *out = v;
        return 0;
    }
    return add_size_overflow(v, align - rem, out);
}

static int decode_scratch_layout(const bm_sdpa_desc *desc, uint32_t splits,
                                 size_t *off_m, size_t *off_l, size_t *total)
{
    size_t slots = 0;
    if (mul_size_overflow((size_t)desc->batch, (size_t)desc->seq_q, &slots) ||
        mul_size_overflow(slots, (size_t)desc->heads_q, &slots) ||
        mul_size_overflow(slots, (size_t)splits, &slots)) {
        return 1;
    }
    size_t o_raw = 0, o_aligned = 0;
    size_t ml_raw = 0, ml_aligned = 0;
    if (mul_size_overflow(slots, (size_t)desc->head_dim, &o_raw) ||
        mul_size_overflow(o_raw, sizeof(float), &o_raw) ||
        align_up_size(o_raw, BM_SDPA_ALIGN_BYTES, &o_aligned)) {
        return 1;
    }
    if (mul_size_overflow(slots, sizeof(float), &ml_raw) ||
        align_up_size(ml_raw, BM_SDPA_ALIGN_BYTES, &ml_aligned)) {
        return 1;
    }
    size_t off2 = 0, sum = 0;
    if (add_size_overflow(o_aligned, ml_aligned, &off2) ||
        add_size_overflow(off2, ml_aligned, &sum)) {
        return 1;
    }
    if (off_m != NULL) {
        *off_m = o_aligned;
    }
    if (off_l != NULL) {
        *off_l = off2;
    }
    if (total != NULL) {
        *total = sum;
    }
    return 0;
}

bm_status bm_sdpa_plan_make_strided(const bm_sdpa_desc *desc,
                                    uint32_t kv_stride, bm_sdpa_plan *plan_out)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0 || desc->heads_q == 0 || desc->heads_kv == 0 ||
        desc->seq_q == 0 || desc->seq_kv == 0) {
        return BM_ERR_ARG;
    }
    if (desc->heads_q % desc->heads_kv != 0) {
        return BM_ERR_ARG;
    }
    if (desc->head_dim != 64u && desc->head_dim != 128u) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_SDPA_F32 && desc->dtype != BM_SDPA_F16 &&
        desc->dtype != BM_SDPA_BF16) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->scale) || desc->scale <= 0.0f) {
        return BM_ERR_ARG;
    }
    if (desc->seq_q > (uint32_t)INT32_MAX ||
        desc->seq_kv > (uint32_t)INT32_MAX) {
        return BM_ERR_ARG;
    }
    if (kv_stride != 0u &&
        (kv_stride < desc->seq_kv || kv_stride > (uint32_t)INT32_MAX)) {
        return BM_ERR_ARG;
    }
    if (desc->causal != 0 && desc->seq_q > desc->seq_kv) {
        return BM_ERR_ARG;
    }

    uint32_t eff_stride = (kv_stride != 0u) ? kv_stride : desc->seq_kv;
    size_t elem_size = (desc->dtype == BM_SDPA_F32) ? 4u : 2u;
    size_t q_bytes = 0, kv_bytes = 0;
    if (mul_size_overflow((size_t)desc->batch, (size_t)desc->heads_q,
                          &q_bytes) ||
        mul_size_overflow(q_bytes, (size_t)desc->seq_q, &q_bytes) ||
        mul_size_overflow(q_bytes, (size_t)desc->head_dim, &q_bytes) ||
        mul_size_overflow(q_bytes, elem_size, &q_bytes)) {
        return BM_ERR_ARG;
    }
    if (mul_size_overflow((size_t)desc->batch, (size_t)desc->heads_kv,
                          &kv_bytes) ||
        mul_size_overflow(kv_bytes, (size_t)eff_stride, &kv_bytes) ||
        mul_size_overflow(kv_bytes, (size_t)desc->head_dim, &kv_bytes) ||
        mul_size_overflow(kv_bytes, elem_size, &kv_bytes)) {
        return BM_ERR_ARG;
    }

    bm_sdpa_plan plan = {0};
    plan.q_bytes = q_bytes;
    plan.kv_bytes = kv_bytes;
    plan.o_bytes = q_bytes;

    uint64_t bhq = (uint64_t)desc->batch * (uint64_t)desc->heads_q;
    int use_decode = (desc->seq_q == 1u) ||
                     (desc->seq_q <= 8u && desc->seq_kv >= 256u && bhq <= 64u);

    if (use_decode) {
        uint32_t g_ratio = desc->heads_q / desc->heads_kv;
        uint32_t gtile = 1u;
        if (g_ratio >= 4u && (g_ratio % 4u) == 0u) {
            gtile = 4u;
        } else if (g_ratio >= 2u && (g_ratio % 2u) == 0u) {
            gtile = 2u;
        }
        uint32_t tiles_per_kv = (g_ratio + gtile - 1u) / gtile;
        uint64_t base_groups = (uint64_t)desc->batch * (uint64_t)desc->seq_q *
                               (uint64_t)desc->heads_kv *
                               (uint64_t)tiles_per_kv;
        uint64_t target = 256u;
        uint64_t splits =
            base_groups > 0 ? (target + base_groups - 1u) / base_groups : 1u;
        uint64_t max_by_kv = ((uint64_t)desc->seq_kv + 31u) / 32u;
        if (splits > max_by_kv) {
            splits = max_by_kv;
        }
        if (splits > 64u) {
            splits = 64u;
        }
        if (splits < 1u) {
            splits = 1u;
        }

        size_t scratch = 0;
        if (decode_scratch_layout(desc, (uint32_t)splits, NULL, NULL,
                                  &scratch)) {
            return BM_ERR_ARG;
        }

        plan.mode = BM_SDPA_MODE_DECODE;
        plan.block_q = 1u;
        plan.block_kv = 0u;
        plan.simdgroups = 2u;
        plan.splits = (uint32_t)splits;
        plan.gqa_tile = gtile;
        plan.grid_mode = 0u;
        plan.scratch_bytes = scratch;
    } else {
        plan.mode = BM_SDPA_MODE_PREFILL;
        plan.block_kv = 32u;
        plan.splits = 1u;
        plan.gqa_tile = 1u;
        plan.scratch_bytes = 0u;

        if (desc->dtype == BM_SDPA_F32) {
            plan.block_q = 32u;
            plan.simdgroups = (desc->head_dim == 128u) ? 8u : 4u;
            if (desc->causal != 0) {
                plan.grid_mode = (desc->seq_q <= 512u && desc->head_dim == 64u)
                                     ? 1u
                                     : 2u;
            } else {
                plan.grid_mode = 0u;
            }
        } else if (desc->head_dim == 128u) {
            plan.block_q = 64u;
            plan.simdgroups = 8u;
            if (desc->causal != 0) {
                if (desc->seq_q <= 1536u ||
                    (desc->seq_q <= 2048u && desc->heads_kv < desc->heads_q)) {
                    plan.grid_mode = 1u;
                } else {
                    plan.grid_mode = 3u;
                }
            } else {
                plan.grid_mode = 0u;
            }
        } else {
            // head_dim == 64, FP16/BF16
            if (desc->causal != 0 && desc->seq_q <= 1536u) {
                plan.block_q = 32u;
                plan.simdgroups = 4u;
                plan.grid_mode = 1u;
            } else if (desc->causal != 0) {
                plan.block_q = 64u;
                plan.simdgroups = 4u;
                plan.grid_mode = (desc->seq_q <= 2048u) ? 1u : 3u;
            } else {
                plan.block_q = 64u;
                plan.simdgroups = 4u;
                plan.grid_mode = 0u;
            }
        }
    }

    if (plan_out != NULL) {
        *plan_out = plan;
    }
    return BM_OK;
}

bm_status bm_sdpa_plan_make(const bm_sdpa_desc *desc, bm_sdpa_plan *plan_out)
{
    return bm_sdpa_plan_make_strided(desc, 0u, plan_out);
}

@interface BMSDPAEngine : NSObject {
@public
    pthread_mutex_t _lock;
    int _lockInit;
}
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLSharedEvent> event;
@property(nonatomic, assign) uint64_t signalValue;
@property(nonatomic, strong)
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
@property(nonatomic, strong) id<MTLBuffer> scratch;
@property(nonatomic, strong) id<MTLBuffer> dummyBuf;
@end

@implementation BMSDPAEngine
- (void)dealloc
{
    if (_lockInit) {
        pthread_mutex_destroy(&_lock);
        _lockInit = 0;
    }
}
@end

static NSString *dtype_msl_name(bm_sdpa_dtype dtype)
{
    switch (dtype) {
    case BM_SDPA_F16:
        return @"half";
    case BM_SDPA_BF16:
        return @"bfloat";
    case BM_SDPA_F32:
    default:
        return @"float";
    }
}

static id<MTLComputePipelineState>
compile_pipeline(id<MTLDevice> device, NSString *source, NSString *fn_name,
                 bm_sdpa_dtype dtype)
{
    NSError *error = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeFast;
    if (dtype == BM_SDPA_BF16) {
        opts.languageVersion = MTLLanguageVersion3_1;
    }
    id<MTLLibrary> lib = [device newLibraryWithSource:source
                                              options:opts
                                                error:&error];
    if (lib == nil) {
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        return nil;
    }
    return [device newComputePipelineStateWithFunction:fn error:&error];
}

static bm_status ensure_prefill_pipeline(BMSDPAEngine *eng,
                                         const bm_sdpa_desc *desc,
                                         const bm_sdpa_plan *plan,
                                         id<MTLComputePipelineState> *out_pso)
{
    uint32_t tm = 1u;
    if (desc->dtype == BM_SDPA_F32) {
        tm = 2u;
    } else if (desc->head_dim == 64u) {
        tm = (plan->block_q == 64u) ? 2u : 1u;
    }
    int causal_skip = (desc->dtype != BM_SDPA_F32 && desc->causal != 0) ? 1 : 0;
    NSString *key = [NSString
        stringWithFormat:@"pf_%d_%u_%u_%u_%u_%d", (int)desc->dtype,
                         desc->head_dim, plan->simdgroups, tm, plan->grid_mode,
                         causal_skip];
    id<MTLComputePipelineState> pso = eng.pipelines[key];
    if (pso == nil) {
        NSString *src = nil;
        NSString *fn = nil;
        if (desc->dtype == BM_SDPA_F32) {
            uint32_t sgd = (desc->head_dim == 128u) ? 4u : 2u;
            src = [NSString
                stringWithFormat:@"#define FA_D %u\n#define FA_SGM 2\n"
                                  "#define FA_SGD %u\n#define FA_TM 2\n"
                                  "#define FA_BC 32\n#define FA_GRID_MODE %u\n"
                                  "%s",
                                 desc->head_dim, sgd, plan->grid_mode,
                                 sdpa_prefill_f32_msl];
            fn = @"sdpa_prefill_f32";
        } else {
            src = [NSString
                stringWithFormat:@"#define FA_T %@\n#define FA_VEC 8\n"
                                  "#define FA_D %u\n#define FA_NSG %u\n"
                                  "#define FA_TM %u\n#define FA_BC 32\n"
                                  "#define FA_KVPAD 8\n#define FA_TPAD 1\n"
                                  "#define FA_GRID_MODE %u\n"
                                  "#define FA_CAUSAL_SKIP %d\n%s",
                                 dtype_msl_name(desc->dtype), desc->head_dim,
                                 plan->simdgroups, tm, plan->grid_mode,
                                 causal_skip, sdpa_prefill_st_msl];
            fn = @"sdpa_prefill_st";
        }
        pso = compile_pipeline(eng.device, src, fn, desc->dtype);
        if (pso == nil) {
            return BM_ERR_METAL;
        }
        eng.pipelines[key] = pso;
    }
    if (out_pso != NULL) {
        *out_pso = pso;
    }
    return BM_OK;
}

static bm_status ensure_decode_resources(
    BMSDPAEngine *eng, const bm_sdpa_desc *desc, const bm_sdpa_plan *plan,
    id<MTLComputePipelineState> *out_part,
    id<MTLComputePipelineState> *out_combine)
{
    NSString *key_part =
        [NSString stringWithFormat:@"dp_%d_%u_%u_%u", (int)desc->dtype,
                                   desc->head_dim, plan->simdgroups,
                                   plan->gqa_tile];
    NSString *key_comb =
        [NSString stringWithFormat:@"dc_%d_%u", (int)desc->dtype,
                                   desc->head_dim];
    id<MTLComputePipelineState> p_part = eng.pipelines[key_part];
    id<MTLComputePipelineState> p_comb = eng.pipelines[key_comb];
    if (p_part == nil || p_comb == nil) {
        NSString *src = [NSString
            stringWithFormat:@"#define DEC_T %@\n#define DEC_D %u\n"
                              "#define DEC_NSG %u\n#define DEC_GTILE %u\n%s",
                             dtype_msl_name(desc->dtype), desc->head_dim,
                             plan->simdgroups, plan->gqa_tile, sdpa_decode_msl];
        NSError *error = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        if (desc->dtype == BM_SDPA_BF16) {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
        id<MTLLibrary> lib = [eng.device newLibraryWithSource:src
                                                      options:opts
                                                        error:&error];
        if (lib == nil) {
            return BM_ERR_METAL;
        }
        if (p_part == nil) {
            id<MTLFunction> f1 = [lib newFunctionWithName:@"sdpa_decode_part"];
            p_part = f1 != nil
                         ? [eng.device newComputePipelineStateWithFunction:f1
                                                                     error:&error]
                         : nil;
            if (p_part == nil) {
                return BM_ERR_METAL;
            }
            eng.pipelines[key_part] = p_part;
        }
        if (p_comb == nil) {
            id<MTLFunction> f2 =
                [lib newFunctionWithName:@"sdpa_decode_combine"];
            p_comb = f2 != nil
                         ? [eng.device newComputePipelineStateWithFunction:f2
                                                                     error:&error]
                         : nil;
            if (p_comb == nil) {
                return BM_ERR_METAL;
            }
            eng.pipelines[key_comb] = p_comb;
        }
    }
    if (plan->scratch_bytes > 0 &&
        (eng.scratch == nil || eng.scratch.length < plan->scratch_bytes)) {
        id<MTLBuffer> buf =
            [eng.device newBufferWithLength:plan->scratch_bytes
                                    options:MTLResourceStorageModePrivate];
        if (buf == nil) {
            return BM_ERR_MEMORY;
        }
        eng.scratch = buf;
    }
    if (out_part != NULL) {
        *out_part = p_part;
    }
    if (out_combine != NULL) {
        *out_combine = p_comb;
    }
    return BM_OK;
}

bm_status bm_sdpa_create(void *device_ptr, void *queue_ptr,
                         bm_sdpa_engine **out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_ptr;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue_ptr;
        if (dev == nil && q != nil) {
            dev = q.device;
        }
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            return BM_ERR_METAL;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
        }
        if (q == nil) {
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            return BM_ERR_METAL;
        }
        BMSDPAEngine *eng = [BMSDPAEngine new];
        if (eng == nil) {
            return BM_ERR_MEMORY;
        }
        id<MTLBuffer> dummy =
            [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
        if (dummy == nil) {
            return BM_ERR_MEMORY;
        }
        if (pthread_mutex_init(&eng->_lock, NULL) != 0) {
            return BM_ERR_MEMORY;
        }
        eng->_lockInit = 1;
        eng.device = dev;
        eng.queue = q;
        eng.event = ev;
        eng.signalValue = 0;
        eng.pipelines = [NSMutableDictionary new];
        eng.dummyBuf = dummy;
        *out = (bm_sdpa_engine *)CFBridgingRetain(eng);
    }
    return BM_OK;
}

void bm_sdpa_free(bm_sdpa_engine *engine)
{
    if (engine == NULL) {
        return;
    }
    @autoreleasepool {
        BMSDPAEngine *eng = (__bridge_transfer BMSDPAEngine *)engine;
        (void)eng;
    }
}

bm_status bm_sdpa_prepare(bm_sdpa_engine *engine, const bm_sdpa_desc *desc)
{
    if (engine == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_plan plan;
    bm_status status = bm_sdpa_plan_make(desc, &plan);
    if (status != BM_OK) {
        return status;
    }
    @autoreleasepool {
        BMSDPAEngine *eng = (__bridge BMSDPAEngine *)engine;
        pthread_mutex_lock(&eng->_lock);
        if (plan.mode == BM_SDPA_MODE_DECODE) {
            status = ensure_decode_resources(eng, desc, &plan, NULL, NULL);
        } else {
            status = ensure_prefill_pipeline(eng, desc, &plan, NULL);
        }
        pthread_mutex_unlock(&eng->_lock);
        return status;
    }
}

static bm_status sdpa_encode_strided_locked(BMSDPAEngine *eng,
                                            id<MTLCommandBuffer> cb,
                                            const bm_sdpa_desc *desc,
                                            uint32_t kv_stride,
                                            const bm_sdpa_plan *plan,
                                            id<MTLBuffer> bq, id<MTLBuffer> bk,
                                            id<MTLBuffer> bv, id<MTLBuffer> bo)
{
    if (bq.length < plan->q_bytes || bk.length < plan->kv_bytes ||
        bv.length < plan->kv_bytes || bo.length < plan->o_bytes) {
        return BM_ERR_ARG;
    }

    const float log2e = 1.44269504088896340736f;
    float scale_log2 = desc->scale * log2e;
    sdpa_gpu_params par;
    par.batch = desc->batch;
    par.hq = desc->heads_q;
    par.hkv = desc->heads_kv;
    par.nq = desc->seq_q;
    par.nkv = desc->seq_kv;
    par.d = desc->head_dim;
    par.scale_log2 = scale_log2;
    par.inv_scale_log2_6 = 6.0f / scale_log2;
    par.causal = desc->causal ? 1u : 0u;
    par.splits = plan->splits;
    par.kv_stride = (kv_stride != 0u) ? kv_stride : desc->seq_kv;

    if (plan->mode == BM_SDPA_MODE_DECODE) {
        id<MTLComputePipelineState> p_part = nil;
        id<MTLComputePipelineState> p_comb = nil;
        bm_status status =
            ensure_decode_resources(eng, desc, plan, &p_part, &p_comb);
        if (status != BM_OK) {
            return status;
        }
        size_t off_m = 0, off_l = 0, total = 0;
        if (decode_scratch_layout(desc, plan->splits, &off_m, &off_l, &total)) {
            return BM_ERR_ARG;
        }
        par.q_blocks = 1u;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            return BM_ERR_METAL;
        }
        uint32_t g_ratio = desc->heads_q / desc->heads_kv;
        uint32_t tiles_per_kv = (g_ratio + plan->gqa_tile - 1u) / plan->gqa_tile;
        MTLSize g1 = MTLSizeMake(
            (NSUInteger)plan->splits,
            (NSUInteger)((size_t)desc->heads_kv * tiles_per_kv),
            (NSUInteger)((size_t)desc->batch * desc->seq_q));
        MTLSize t1 = MTLSizeMake((NSUInteger)(plan->simdgroups * 32u), 1, 1);
        [enc setComputePipelineState:p_part];
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:eng.scratch offset:0 atIndex:3];
        [enc setBuffer:eng.scratch offset:off_m atIndex:4];
        [enc setBuffer:eng.scratch offset:off_l atIndex:5];
        [enc setBytes:&par length:sizeof(par) atIndex:6];
        [enc dispatchThreadgroups:g1 threadsPerThreadgroup:t1];

        MTLSize g2 =
            MTLSizeMake((NSUInteger)desc->heads_q,
                        (NSUInteger)((size_t)desc->batch * desc->seq_q), 1);
        MTLSize t2 = MTLSizeMake(32, 1, 1);
        [enc setComputePipelineState:p_comb];
        [enc setBuffer:eng.scratch offset:0 atIndex:0];
        [enc setBuffer:eng.scratch offset:off_m atIndex:1];
        [enc setBuffer:eng.scratch offset:off_l atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc setBytes:&par length:sizeof(par) atIndex:4];
        [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];
        [enc endEncoding];
        return BM_OK;
    }

    id<MTLComputePipelineState> pso = nil;
    bm_status status = ensure_prefill_pipeline(eng, desc, plan, &pso);
    if (status != BM_OK) {
        return status;
    }
    uint32_t q_blocks = (desc->seq_q + plan->block_q - 1u) / plan->block_q;
    par.q_blocks = q_blocks;
    size_t total_groups = 0;
    if (mul_size_overflow((size_t)desc->batch, (size_t)desc->heads_q,
                          &total_groups) ||
        mul_size_overflow(total_groups, (size_t)q_blocks, &total_groups)) {
        return BM_ERR_ARG;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:bq offset:0 atIndex:0];
    [enc setBuffer:bk offset:0 atIndex:1];
    [enc setBuffer:bv offset:0 atIndex:2];
    [enc setBuffer:bo offset:0 atIndex:3];
    [enc setBytes:&par length:sizeof(par) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)total_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)(plan->simdgroups * 32u),
                                          1, 1)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_sdpa_encode_strided(bm_sdpa_engine *engine, void *command_buffer,
                                 const bm_sdpa_desc *desc, uint32_t kv_stride,
                                 void *q_buf, void *k_buf, void *v_buf,
                                 void *o_buf)
{
    if (engine == NULL || command_buffer == NULL || desc == NULL ||
        q_buf == NULL || k_buf == NULL || v_buf == NULL || o_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_plan plan;
    bm_status status = bm_sdpa_plan_make_strided(desc, kv_stride, &plan);
    if (status != BM_OK) {
        return status;
    }
    @autoreleasepool {
        BMSDPAEngine *eng = (__bridge BMSDPAEngine *)engine;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> bq = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> bk = (__bridge id<MTLBuffer>)k_buf;
        id<MTLBuffer> bv = (__bridge id<MTLBuffer>)v_buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)o_buf;
        pthread_mutex_lock(&eng->_lock);
        status = sdpa_encode_strided_locked(eng, cb, desc, kv_stride, &plan, bq,
                                            bk, bv, bo);
        pthread_mutex_unlock(&eng->_lock);
    }
    return status;
}

bm_status bm_sdpa_encode(bm_sdpa_engine *engine, void *command_buffer,
                         const bm_sdpa_desc *desc, void *q_buf, void *k_buf,
                         void *v_buf, void *o_buf)
{
    return bm_sdpa_encode_strided(engine, command_buffer, desc, 0u, q_buf,
                                  k_buf, v_buf, o_buf);
}

bm_status bm_sdpa_run_strided(bm_sdpa_engine *engine, const bm_sdpa_desc *desc,
                              uint32_t kv_stride, void *q_buf, void *k_buf,
                              void *v_buf, void *o_buf, double *gpu_ns_out)
{
    if (engine == NULL || desc == NULL || q_buf == NULL || k_buf == NULL ||
        v_buf == NULL || o_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_plan plan;
    bm_status status = bm_sdpa_plan_make_strided(desc, kv_stride, &plan);
    if (status != BM_OK) {
        return status;
    }
    @autoreleasepool {
        BMSDPAEngine *eng = (__bridge BMSDPAEngine *)engine;
        id<MTLBuffer> bq = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> bk = (__bridge id<MTLBuffer>)k_buf;
        id<MTLBuffer> bv = (__bridge id<MTLBuffer>)v_buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)o_buf;
        id<MTLCommandBuffer> cb = nil;
        id<MTLSharedEvent> ev = nil;
        uint64_t val = 0;

        pthread_mutex_lock(&eng->_lock);
        cb = [eng.queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->_lock);
            return BM_ERR_METAL;
        }
        status = sdpa_encode_strided_locked(eng, cb, desc, kv_stride, &plan, bq,
                                            bk, bv, bo);
        if (status != BM_OK) {
            pthread_mutex_unlock(&eng->_lock);
            return status;
        }
        if (gpu_ns_out == NULL) {
            ev = eng.event;
            val = eng.signalValue + 1u;
            eng.signalValue = val;
            [cb encodeSignalEvent:ev value:val];
        }
        [cb commit];
        pthread_mutex_unlock(&eng->_lock);

        if (gpu_ns_out != NULL) {
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                return BM_ERR_GPU;
            }
            CFTimeInterval s = cb.GPUStartTime;
            CFTimeInterval e = cb.GPUEndTime;
            *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
            return BM_OK;
        }
        if (![ev waitUntilSignaledValue:val timeoutMS:BM_SDPA_TIMEOUT_MS]) {
            return BM_ERR_GPU;
        }
        if (cb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
    }
    return BM_OK;
}

bm_status bm_sdpa_run(bm_sdpa_engine *engine, const bm_sdpa_desc *desc,
                      void *q_buf, void *k_buf, void *v_buf, void *o_buf,
                      double *gpu_ns_out)
{
    return bm_sdpa_run_strided(engine, desc, 0u, q_buf, k_buf, v_buf, o_buf,
                               gpu_ns_out);
}


// ---------------------------------------------------------------------------
// PagedAttention & Quantized (Int8 / Q4) KV-Cache FlashDecoding
// ---------------------------------------------------------------------------

typedef struct sdpa_paged_gpu_params {
    uint32_t batch;
    uint32_t hq;
    uint32_t hkv;
    uint32_t nq;
    uint32_t max_seq_kv;
    uint32_t d;
    uint32_t bs;
    uint32_t num_blocks;
    uint32_t max_blks_per_seq;
    uint32_t ng;
    uint32_t gs_shift;
    float scale_log2;
    uint32_t causal;
    uint32_t splits;
    uint32_t g_tile;
    uint32_t q_pack;
} sdpa_paged_gpu_params;

// Native (FP32 / FP16 / BF16) split-KV PagedAttention partial kernel.
// Uses 32 threads/token for D=128 and 16 threads/token (2 tokens/sg) for D=64
// so all 32 simdgroup threads stay active. Strict float32 accumulation under
// MTLMathModeSafe.
static const char sdpa_paged_native_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "typedef P_T T;\n"
    "typedef vec<T, 4> T4;\n"
    "#define D4 (P_D / 4)\n"
    "#define NSG P_NSG\n"
    "#define GTILE P_GTILE\n"
    "#if P_D == 64\n"
    "#define WORKERS (NSG * 2)\n"
    "#else\n"
    "#define WORKERS NSG\n"
    "#endif\n"
    "struct paged_params {\n"
    "    uint batch, hq, hkv, nq, max_seq_kv, d, bs, num_blocks,\n"
    "         max_blks_per_seq, ng, gs_shift;\n"
    "    float scale_log2;\n"
    "    uint causal, splits, g_tile, q_pack;\n"
    "};\n"
    "kernel void sdpa_paged_native_part(\n"
    "    device const T *Q [[buffer(0)]],\n"
    "    device const T *K [[buffer(1)]],\n"
    "    device const T *V [[buffer(2)]],\n"
    "    device const uint *bt [[buffer(3)]],\n"
    "    device const uint *slens [[buffer(4)]],\n"
    "    device float *po [[buffer(5)]],\n"
    "    device float *pm [[buffer(6)]],\n"
    "    device float *pl [[buffer(7)]],\n"
    "    constant paged_params &p [[buffer(8)]],\n"
    "    uint3 gid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint split_id = gid.x;\n"
    "    uint tile_idx = gid.y;\n"
    "    uint bq = gid.z;\n"
    "    uint b = bq / p.nq;\n"
    "    uint qi = bq - b * p.nq;\n"
    "    uint g_ratio = p.hq / p.hkv;\n"
    "    uint tiles_per_kv = (g_ratio + GTILE - 1u) / GTILE;\n"
    "    uint hkv = tile_idx / tiles_per_kv;\n"
    "    uint g_in = (tile_idx - hkv * tiles_per_kv) * GTILE;\n"
    "    uint hq_base = hkv * g_ratio + g_in;\n"
    "    uint g_cnt = min((uint)GTILE, g_ratio - g_in);\n"
    "    uint sl = min(slens[b], p.max_seq_kv);\n"
    "    uint max_k = sl;\n"
    "    if (p.causal != 0u) {\n"
    "        int lim = (int)qi + (int)sl - (int)p.nq + 1;\n"
    "        max_k = (lim <= 0) ? 0u : min(sl, (uint)lim);\n"
    "    }\n"
    "    uint total_blks = (max_k + p.bs - 1u) / p.bs;\n"
    "    uint b_chunk = (total_blks + p.splits - 1u) / p.splits;\n"
    "    uint b_start = split_id * b_chunk;\n"
    "    uint b_end = min(b_start + b_chunk, total_blks);\n"
    "#if P_D == 64\n"
    "    uint sub = lid >> 4;\n"
    "    uint col = lid & 15u;\n"
    "    uint wid = sg * 2u + sub;\n"
    "#else\n"
    "    uint sub = 0u;\n"
    "    uint col = lid;\n"
    "    uint wid = sg;\n"
    "#endif\n"
    "    float4 qv[GTILE];\n"
    "    #pragma unroll\n"
    "    for (uint g = 0; g < GTILE; g++) {\n"
    "        if (g < g_cnt) {\n"
    "            size_t qo = (((size_t)b * p.hq + hq_base + g) * p.nq + qi) * P_D + col * 4u;\n"
    "            qv[g] = float4(*(device const T4 *)(Q + qo));\n"
    "        } else {\n"
    "            qv[g] = float4(0.0f);\n"
    "        }\n"
    "    }\n"
    "    float mst[GTILE], lst[GTILE];\n"
    "    float4 acc[GTILE];\n"
    "    #pragma unroll\n"
    "    for (uint g = 0; g < GTILE; g++) {\n"
    "        mst[g] = -INFINITY;\n"
    "        lst[g] = 0.0f;\n"
    "        acc[g] = float4(0.0f);\n"
    "    }\n"
    "    device const uint *bt_row = bt + (size_t)b * p.max_blks_per_seq;\n"
    "    size_t blk_stride = (size_t)p.hkv * p.bs * P_D;\n"
    "    size_t h_off = (size_t)hkv * p.bs * P_D;\n"
    "    for (uint lb = b_start; lb < b_end; lb++) {\n"
    "        uint pb = bt_row[lb];\n"
    "        if (pb >= p.num_blocks) continue;\n"
    "        uint tok0 = lb * p.bs;\n"
    "        uint tend = min(p.bs, max_k - tok0);\n"
    "        device const T *kb = K + (size_t)pb * blk_stride + h_off;\n"
    "        device const T *vb = V + (size_t)pb * blk_stride + h_off;\n"
    "        for (uint t = wid; t < tend; t += WORKERS) {\n"
    "            float4 kv = float4(*(device const T4 *)(kb + (size_t)t * P_D + col * 4u));\n"
    "            float4 vv = float4(*(device const T4 *)(vb + (size_t)t * P_D + col * 4u));\n"
    "            #pragma unroll\n"
    "            for (uint g = 0; g < GTILE; g++) {\n"
    "                float d = fma(qv[g].x, kv.x, fma(qv[g].y, kv.y, fma(qv[g].z, kv.z, qv[g].w * kv.w)));\n"
    "#if P_D == 64\n"
    "                d += simd_shuffle_xor(d, 1);\n"
    "                d += simd_shuffle_xor(d, 2);\n"
    "                d += simd_shuffle_xor(d, 4);\n"
    "                d += simd_shuffle_xor(d, 8);\n"
    "#else\n"
    "                d = simd_sum(d);\n"
    "#endif\n"
    "                float s = d * p.scale_log2;\n"
    "                float mn = fmax(mst[g], s);\n"
    "                float al = (mst[g] == -INFINITY) ? 0.0f : fast::exp2(mst[g] - mn);\n"
    "                float w = fast::exp2(s - mn);\n"
    "                mst[g] = mn;\n"
    "                lst[g] = fma(lst[g], al, w);\n"
    "                acc[g] = fma(acc[g], al, vv * w);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup float sm_m[WORKERS], sm_l[WORKERS];\n"
    "    threadgroup float4 sm_o[WORKERS][D4];\n"
    "    for (uint g = 0; g < g_cnt; g++) {\n"
    "        if (col == 0u) {\n"
    "            sm_m[wid] = mst[g];\n"
    "            sm_l[wid] = lst[g];\n"
    "        }\n"
    "        sm_o[wid][col] = acc[g];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u && sub == 0u) {\n"
    "            float gm = -INFINITY;\n"
    "            for (uint s = 0; s < WORKERS; s++) gm = fmax(gm, sm_m[s]);\n"
    "            float gl = 0.0f;\n"
    "            float4 go = float4(0.0f);\n"
    "            for (uint s = 0; s < WORKERS; s++) {\n"
    "                float ms = sm_m[s];\n"
    "                float a = (ms == -INFINITY) ? 0.0f : fast::exp2(ms - gm);\n"
    "                gl = fma(sm_l[s], a, gl);\n"
    "                go = fma(sm_o[s][col], a, go);\n"
    "            }\n"
    "            size_t slot = (((size_t)b * p.nq + qi) * p.hq + hq_base + g) * p.splits + split_id;\n"
    "            if (col == 0u) { pm[slot] = gm; pl[slot] = gl; }\n"
    "            *(device float4 *)(po + slot * P_D + col * 4u) = go;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n";

// Quantized Int8 / Q4 simdgroup-matrix PagedAttention partial kernel (FP16 Q/O).
// Each simdgroup independently owns physical pages (zero threadgroup_barrier in
// main loop), unpacks 16 tokens per chunk via coalesced 16-byte uint4 loads
// under MTLMathModeSafe (bit-exact parity with Apple MPSGraph dequantizeTensor),
// packs up to 8 query rows (GQA heads x q_pack speculative decode tokens) into
// Q^T registers, and accumulates S^T and O strictly in float32.
static const char sdpa_paged_quant_mma_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#define NSG P_NSG\n"
    "#define TD (P_D / 8)\n"
    "#define D4 (P_D / 4)\n"
    "#define LDKV (P_D + 8)\n"
    "#define LDS_T 9\n"
    "#define KV_ROW_BYTES (P_IS_Q4 ? (P_D / 2) : P_D)\n"
    "struct paged_params {\n"
    "    uint batch, hq, hkv, nq, max_seq_kv, d, bs, num_blocks,\n"
    "         max_blks_per_seq, ng, gs_shift;\n"
    "    float scale_log2;\n"
    "    uint causal, splits, g_tile, q_pack;\n"
    "};\n"
    "#define UNPACK8_TO_SMEM(w, b2, s2, dst) \\\n"
    "    { \\\n"
    "        half2 q04 = (as_type<half2>(((w) & 0x000F000Fu) | 0x64006400u) + (b2)) * (s2); \\\n"
    "        half2 q15 = (as_type<half2>((((w) >> 4) & 0x000F000Fu) | 0x64006400u) + (b2)) * (s2); \\\n"
    "        half2 q26 = (as_type<half2>((((w) >> 8) & 0x000F000Fu) | 0x64006400u) + (b2)) * (s2); \\\n"
    "        half2 q37 = (as_type<half2>((((w) >> 12) & 0x000F000Fu) | 0x64006400u) + (b2)) * (s2); \\\n"
    "        *(threadgroup half4 *)(dst) = half4(q04.x, q15.x, q26.x, q37.x); \\\n"
    "        *(threadgroup half4 *)((dst) + 4) = half4(q04.y, q15.y, q26.y, q37.y); \\\n"
    "    }\n"
    "static inline void dequant_chunk_to_smem(\n"
    "    device const uchar *kv_blk,\n"
    "    device const half *sc_buf,\n"
    "    device const uchar *zp_buf,\n"
    "    size_t g_blk,\n"
    "    uint sub_t, uint cnt, uint tok_l, uint half_d,\n"
    "    uint ng, uint g_base, uint g_step,\n"
    "    threadgroup half *sm_kv)\n"
    "{\n"
    "    constexpr uint half_elems = P_D / 2u;\n"
    "    uint d_off = half_d * half_elems;\n"
    "    threadgroup half *dst = sm_kv + tok_l * LDKV + d_off;\n"
    "    if (tok_l >= cnt) {\n"
    "        #pragma unroll\n"
    "        for (uint c = 0; c < half_elems; c += 8u) {\n"
    "            *(threadgroup vec<half, 8> *)(dst + c) = vec<half, 8>(0);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    uint t = sub_t + tok_l;\n"
    "    size_t gi0 = g_blk + (size_t)t * ng + g_base;\n"
    "#if P_IS_Q4\n"
    "#if P_D == 128\n"
    "    device const uint4 *src = (device const uint4 *)(kv_blk + (size_t)t * 64u + half_d * 32u);\n"
    "    uint4 w0 = src[0], w1 = src[1];\n"
    "    size_t gi1 = gi0 + g_step;\n"
    "    half2 s0 = half2(sc_buf[gi0]), s1 = half2(sc_buf[gi1]);\n"
    "#if P_HAS_Z\n"
    "    uchar zb0 = zp_buf[gi0 >> 1], zb1 = zp_buf[gi1 >> 1];\n"
    "    half2 b0 = half2(-(1024.0h + half((gi0 & 1ul) ? ((zb0 >> 4) & 0xFu) : (zb0 & 0xFu))));\n"
    "    half2 b1 = half2(-(1024.0h + half((gi1 & 1ul) ? ((zb1 >> 4) & 0xFu) : (zb1 & 0xFu))));\n"
    "#else\n"
    "    (void)zp_buf;\n"
    "    half2 b0 = half2(-1024.0h), b1 = half2(-1024.0h);\n"
    "#endif\n"
    "    UNPACK8_TO_SMEM(w0.x, b0, s0, dst + 0)\n"
    "    UNPACK8_TO_SMEM(w0.y, b0, s0, dst + 8)\n"
    "    UNPACK8_TO_SMEM(w0.z, b0, s0, dst + 16)\n"
    "    UNPACK8_TO_SMEM(w0.w, b0, s0, dst + 24)\n"
    "    UNPACK8_TO_SMEM(w1.x, b1, s1, dst + 32)\n"
    "    UNPACK8_TO_SMEM(w1.y, b1, s1, dst + 40)\n"
    "    UNPACK8_TO_SMEM(w1.z, b1, s1, dst + 48)\n"
    "    UNPACK8_TO_SMEM(w1.w, b1, s1, dst + 56)\n"
    "#else\n"
    "    (void)g_step;\n"
    "    uint4 w0 = *(device const uint4 *)(kv_blk + (size_t)t * 32u + half_d * 16u);\n"
    "    half2 s0 = half2(sc_buf[gi0]);\n"
    "#if P_HAS_Z\n"
    "    uchar zb0 = zp_buf[gi0 >> 1];\n"
    "    half2 b0 = half2(-(1024.0h + half((gi0 & 1ul) ? ((zb0 >> 4) & 0xFu) : (zb0 & 0xFu))));\n"
    "#else\n"
    "    (void)zp_buf;\n"
    "    half2 b0 = half2(-1024.0h);\n"
    "#endif\n"
    "    UNPACK8_TO_SMEM(w0.x, b0, s0, dst + 0)\n"
    "    UNPACK8_TO_SMEM(w0.y, b0, s0, dst + 8)\n"
    "    UNPACK8_TO_SMEM(w0.z, b0, s0, dst + 16)\n"
    "    UNPACK8_TO_SMEM(w0.w, b0, s0, dst + 24)\n"
    "#endif\n"
    "#else\n"
    "#if P_D == 128\n"
    "    device const uint4 *src = (device const uint4 *)(kv_blk + (size_t)t * 128u + d_off);\n"
    "    size_t gi1 = gi0 + g_step;\n"
    "    half s0 = sc_buf[gi0], s1 = sc_buf[gi1];\n"
    "#if P_HAS_Z\n"
    "    half z0 = half((int)zp_buf[gi0]), z1 = half((int)zp_buf[gi1]);\n"
    "#else\n"
    "    (void)zp_buf;\n"
    "#endif\n"
    "    #pragma unroll\n"
    "    for (uint u = 0; u < 4u; u++) {\n"
    "        uint4 w = src[u];\n"
    "        half sc = (u < 2u) ? s0 : s1;\n"
    "#if P_HAS_Z\n"
    "        half zp = (u < 2u) ? z0 : z1;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 0u)  = (half4(as_type<uchar4>(w.x)) - half4(zp)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 4u)  = (half4(as_type<uchar4>(w.y)) - half4(zp)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 8u)  = (half4(as_type<uchar4>(w.z)) - half4(zp)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 12u) = (half4(as_type<uchar4>(w.w)) - half4(zp)) * sc;\n"
    "#else\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 0u)  = half4(as_type<char4>(w.x)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 4u)  = half4(as_type<char4>(w.y)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 8u)  = half4(as_type<char4>(w.z)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 12u) = half4(as_type<char4>(w.w)) * sc;\n"
    "#endif\n"
    "    }\n"
    "#else\n"
    "    (void)g_step;\n"
    "    device const uint4 *src = (device const uint4 *)(kv_blk + (size_t)t * 64u + d_off);\n"
    "    half sc = sc_buf[gi0];\n"
    "#if P_HAS_Z\n"
    "    half zp = half((int)zp_buf[gi0]);\n"
    "#else\n"
    "    (void)zp_buf;\n"
    "#endif\n"
    "    #pragma unroll\n"
    "    for (uint u = 0; u < 2u; u++) {\n"
    "        uint4 w = src[u];\n"
    "#if P_HAS_Z\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 0u)  = (half4(as_type<uchar4>(w.x)) - half4(zp)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 4u)  = (half4(as_type<uchar4>(w.y)) - half4(zp)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 8u)  = (half4(as_type<uchar4>(w.z)) - half4(zp)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 12u) = (half4(as_type<uchar4>(w.w)) - half4(zp)) * sc;\n"
    "#else\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 0u)  = half4(as_type<char4>(w.x)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 4u)  = half4(as_type<char4>(w.y)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 8u)  = half4(as_type<char4>(w.z)) * sc;\n"
    "        *(threadgroup half4 *)(dst + u * 16u + 12u) = half4(as_type<char4>(w.w)) * sc;\n"
    "#endif\n"
    "    }\n"
    "#endif\n"
    "#endif\n"
    "}\n"
    "kernel void sdpa_paged_quant_mma_part(\n"
    "    device const half *Q [[buffer(0)]],\n"
    "    device const uchar *K [[buffer(1)]],\n"
    "    device const uchar *V [[buffer(2)]],\n"
    "    device const half *KS [[buffer(3)]],\n"
    "    device const half *VS [[buffer(4)]],\n"
    "    device const uchar *KZ [[buffer(5)]],\n"
    "    device const uchar *VZ [[buffer(6)]],\n"
    "    device const uint *bt [[buffer(7)]],\n"
    "    device const uint *slens [[buffer(8)]],\n"
    "    device float *po [[buffer(9)]],\n"
    "    device float *pm [[buffer(10)]],\n"
    "    device float *pl [[buffer(11)]],\n"
    "    constant paged_params &p [[buffer(12)]],\n"
    "    uint3 gid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint split_id = gid.x;\n"
    "    uint tile_idx = gid.y;\n"
    "    uint g_ratio = p.hq / p.hkv;\n"
    "    uint tiles_per_kv = (g_ratio + p.g_tile - 1u) / p.g_tile;\n"
    "    uint hkv = tile_idx / tiles_per_kv;\n"
    "    uint g_in = (tile_idx - hkv * tiles_per_kv) * p.g_tile;\n"
    "    uint hq_base = hkv * g_ratio + g_in;\n"
    "    uint g_cnt = min(p.g_tile, g_ratio - g_in);\n"
    "    uint q_tiles = (p.nq + p.q_pack - 1u) / p.q_pack;\n"
    "    uint b = gid.z / q_tiles;\n"
    "    uint qt = gid.z - b * q_tiles;\n"
    "    uint qi_base = qt * p.q_pack;\n"
    "    uint q_cnt = min(p.q_pack, p.nq - qi_base);\n"
    "    uint rows_active = q_cnt * g_cnt;\n"
    "    uint sl = min(slens[b], p.max_seq_kv);\n"
    "    uint max_k_blk = sl;\n"
    "    if (p.causal != 0u) {\n"
    "        int lim_hi = (int)(qi_base + q_cnt - 1u) + (int)sl - (int)p.nq + 1;\n"
    "        max_k_blk = (lim_hi <= 0) ? 0u : min(sl, (uint)lim_hi);\n"
    "    }\n"
    "    uint total_blks = (max_k_blk + p.bs - 1u) / p.bs;\n"
    "    uint b_chunk = (total_blks + p.splits - 1u) / p.splits;\n"
    "    uint b_start = split_id * b_chunk;\n"
    "    uint b_end = min(b_start + b_chunk, total_blks);\n"
    "    threadgroup half smem_kv_all[NSG * 16 * LDKV];\n"
    "    threadgroup float smem_s_all[NSG * 16 * LDS_T];\n"
    "    threadgroup half *sm_kv = smem_kv_all + sg * (16 * LDKV);\n"
    "    threadgroup float *sm_s = smem_s_all + sg * (16 * LDS_T);\n"
    "    threadgroup half *sm_p = (threadgroup half *)sm_s;\n"
    "    constexpr uint vecs_per_row = P_D / 8u;\n"
    "    constexpr uint q_vecs = 8u * vecs_per_row;\n"
    "    for (uint idx = lid; idx < q_vecs; idx += 32u) {\n"
    "        uint r = idx / vecs_per_row;\n"
    "        uint c8 = (idx - r * vecs_per_row) * 8u;\n"
    "        if (r < rows_active) {\n"
    "            uint rq = r / g_cnt;\n"
    "            uint rg = r - rq * g_cnt;\n"
    "            size_t qo = (((size_t)b * p.hq + hq_base + rg) * p.nq + qi_base + rq) * P_D + c8;\n"
    "            *(threadgroup vec<half, 8> *)(sm_kv + r * LDKV + c8) =\n"
    "                *(device const vec<half, 8> *)(Q + qo);\n"
    "        } else {\n"
    "            *(threadgroup vec<half, 8> *)(sm_kv + r * LDKV + c8) = vec<half, 8>(0);\n"
    "        }\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    simdgroup_matrix<half, 8, 8> q_T[TD];\n"
    "    #pragma unroll\n"
    "    for (uint td = 0; td < TD; td++) {\n"
    "        simdgroup_load(q_T[td], sm_kv + td * 8u, LDKV, ulong2(0, 0), true);\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    simdgroup_matrix<float, 8, 8> o_acc[TD];\n"
    "    #pragma unroll\n"
    "    for (uint td = 0; td < TD; td++) {\n"
    "        o_acc[td] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    }\n"
    "    uint q_in_8 = lid & 7u;\n"
    "    uint grp4 = lid >> 3;\n"
    "    uint row_max_k = 0u;\n"
    "    if (q_in_8 < rows_active) {\n"
    "        uint rq = q_in_8 / g_cnt;\n"
    "        if (p.causal != 0u) {\n"
    "            int rl = (int)(qi_base + rq) + (int)sl - (int)p.nq + 1;\n"
    "            row_max_k = (rl <= 0) ? 0u : min(sl, (uint)rl);\n"
    "        } else {\n"
    "            row_max_k = sl;\n"
    "        }\n"
    "    }\n"
    "    float m_st = -INFINITY;\n"
    "    float l_st = 0.0f;\n"
    "    uint tok_l = lid >> 1;\n"
    "    uint half_d = lid & 1u;\n"
    "    uint g_base = (half_d * (P_D / 2u)) >> p.gs_shift;\n"
    "    uint g_step = (32u >> p.gs_shift);\n"
    "    device const uint *bt_row = bt + (size_t)b * p.max_blks_per_seq;\n"
    "    size_t blk_kv = (size_t)p.hkv * p.bs * KV_ROW_BYTES;\n"
    "    size_t h_kv = (size_t)hkv * p.bs * KV_ROW_BYTES;\n"
    "    size_t blk_g = (size_t)p.hkv * p.bs * p.ng;\n"
    "    size_t h_g = (size_t)hkv * p.bs * p.ng;\n"
    "    for (uint lb = b_start + sg; lb < b_end; lb += NSG) {\n"
    "        uint pb = bt_row[lb];\n"
    "        if (pb >= p.num_blocks) continue;\n"
    "        uint tok0 = lb * p.bs;\n"
    "        uint tend = min(p.bs, max_k_blk - tok0);\n"
    "        device const uchar *kb_blk = K + (size_t)pb * blk_kv + h_kv;\n"
    "        device const uchar *vb_blk = V + (size_t)pb * blk_kv + h_kv;\n"
    "        size_t g_blk = (size_t)pb * blk_g + h_g;\n"
    "        for (uint sub_t = 0; sub_t < tend; sub_t += 16u) {\n"
    "            uint cnt = min(16u, tend - sub_t);\n"
    "            dequant_chunk_to_smem(kb_blk, KS, KZ, g_blk, sub_t, cnt,\n"
    "                                  tok_l, half_d, p.ng, g_base, g_step,\n"
    "                                  sm_kv);\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            {\n"
    "                simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_matrix<float, 8, 8> s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD; td++) {\n"
    "                    simdgroup_matrix<half, 8, 8> k0, k1;\n"
    "                    simdgroup_load(k0, sm_kv + td * 8u, LDKV);\n"
    "                    simdgroup_load(k1, sm_kv + 8u * LDKV + td * 8u, LDKV);\n"
    "                    simdgroup_multiply_accumulate(s0, k0, q_T[td], s0);\n"
    "                    simdgroup_multiply_accumulate(s1, k1, q_T[td], s1);\n"
    "                }\n"
    "                simdgroup_store(s0, sm_s, LDS_T);\n"
    "                simdgroup_store(s1, sm_s + 8u * LDS_T, LDS_T);\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint kcol0 = grp4 * 4u;\n"
    "            uint k_abs0 = tok0 + sub_t + kcol0;\n"
    "            threadgroup const float *st_base = sm_s + kcol0 * LDS_T + q_in_8;\n"
    "            bool ok0 = (k_abs0 + 0u < row_max_k);\n"
    "            bool ok1 = (k_abs0 + 1u < row_max_k);\n"
    "            bool ok2 = (k_abs0 + 2u < row_max_k);\n"
    "            bool ok3 = (k_abs0 + 3u < row_max_k);\n"
    "            float v0 = ok0 ? st_base[0 * LDS_T] : -INFINITY;\n"
    "            float v1 = ok1 ? st_base[1 * LDS_T] : -INFINITY;\n"
    "            float v2 = ok2 ? st_base[2 * LDS_T] : -INFINITY;\n"
    "            float v3 = ok3 ? st_base[3 * LDS_T] : -INFINITY;\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float tmax = fmax(fmax(v0, v1), fmax(v2, v3));\n"
    "            tmax = fmax(tmax, simd_shuffle_xor(tmax, 8));\n"
    "            tmax = fmax(tmax, simd_shuffle_xor(tmax, 16));\n"
    "            float m_old = m_st;\n"
    "            float m_new = fmax(m_old, tmax);\n"
    "            bool valid_row = (m_new > -INFINITY);\n"
    "            float alpha = (m_old == -INFINITY) ? 0.0f\n"
    "                          : ((m_new > m_old) ? fast::exp2((m_old - m_new) * p.scale_log2) : 1.0f);\n"
    "            if (simd_any(alpha != 1.0f && m_old != -INFINITY)) {\n"
    "                sm_s[lid] = 0.0f;\n"
    "                sm_s[lid + 32u] = 0.0f;\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (grp4 == 0u) sm_s[q_in_8 * 8u + q_in_8] = alpha;\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                simdgroup_matrix<float, 8, 8> dm;\n"
    "                simdgroup_load(dm, sm_s, 8);\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD; td++) {\n"
    "                    simdgroup_matrix<float, 8, 8> tmp;\n"
    "                    simdgroup_multiply(tmp, dm, o_acc[td]);\n"
    "                    o_acc[td] = tmp;\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            float neg_ms = valid_row ? (-m_new * p.scale_log2) : 0.0f;\n"
    "            float p0 = (valid_row && ok0) ? fast::exp2(fma(v0, p.scale_log2, neg_ms)) : 0.0f;\n"
    "            float p1 = (valid_row && ok1) ? fast::exp2(fma(v1, p.scale_log2, neg_ms)) : 0.0f;\n"
    "            float p2 = (valid_row && ok2) ? fast::exp2(fma(v2, p.scale_log2, neg_ms)) : 0.0f;\n"
    "            float p3 = (valid_row && ok3) ? fast::exp2(fma(v3, p.scale_log2, neg_ms)) : 0.0f;\n"
    "            float tsum = (p0 + p1) + (p2 + p3);\n"
    "            tsum += simd_shuffle_xor(tsum, 8);\n"
    "            tsum += simd_shuffle_xor(tsum, 16);\n"
    "            l_st = fma(l_st, alpha, tsum);\n"
    "            m_st = m_new;\n"
    "            *(threadgroup half4 *)(sm_p + q_in_8 * 16u + kcol0) =\n"
    "                half4(half(p0), half(p1), half(p2), half(p3));\n"
    "            dequant_chunk_to_smem(vb_blk, VS, VZ, g_blk, sub_t, cnt,\n"
    "                                  tok_l, half_d, p.ng, g_base, g_step,\n"
    "                                  sm_kv);\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            {\n"
    "                simdgroup_matrix<half, 8, 8> pf0, pf1;\n"
    "                simdgroup_load(pf0, sm_p, 16);\n"
    "                simdgroup_load(pf1, sm_p + 8u, 16);\n"
    "                #pragma unroll\n"
    "                for (uint td = 0; td < TD; td++) {\n"
    "                    simdgroup_matrix<half, 8, 8> vf0, vf1;\n"
    "                    simdgroup_load(vf0, sm_kv + td * 8u, LDKV);\n"
    "                    simdgroup_load(vf1, sm_kv + 8u * LDKV + td * 8u, LDKV);\n"
    "                    simdgroup_multiply_accumulate(o_acc[td], pf0, vf0, o_acc[td]);\n"
    "                    simdgroup_multiply_accumulate(o_acc[td], pf1, vf1, o_acc[td]);\n"
    "                }\n"
    "            }\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    threadgroup float *sg_m = (threadgroup float *)smem_s_all;\n"
    "    threadgroup float *sg_l = sg_m + NSG * 8u;\n"
    "    threadgroup float *sg_o = (threadgroup float *)smem_kv_all;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (grp4 == 0u) {\n"
    "        sg_m[sg * 8u + q_in_8] = m_st;\n"
    "        sg_l[sg * 8u + q_in_8] = l_st;\n"
    "    }\n"
    "    threadgroup float *my_o = sg_o + sg * (8u * P_D);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    #pragma unroll\n"
    "    for (uint td = 0; td < TD; td++) {\n"
    "        simdgroup_store(o_acc[td], my_o + td * 8u, P_D);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        for (uint r = 0; r < rows_active; r++) {\n"
    "            float gm = -INFINITY;\n"
    "            for (uint s = 0; s < NSG; s++) gm = fmax(gm, sg_m[s * 8u + r]);\n"
    "            float gl = 0.0f;\n"
    "            float4 go = float4(0.0f);\n"
    "            for (uint s = 0; s < NSG; s++) {\n"
    "                float ms = sg_m[s * 8u + r];\n"
    "                float a = (ms == -INFINITY) ? 0.0f : fast::exp2((ms - gm) * p.scale_log2);\n"
    "                gl = fma(sg_l[s * 8u + r], a, gl);\n"
    "                if (lid < D4) {\n"
    "                    go = fma(*(threadgroup const float4 *)(sg_o + s * (8u * P_D) + r * P_D + lid * 4u), a, go);\n"
    "                }\n"
    "            }\n"
    "            uint rq = r / g_cnt;\n"
    "            uint rg = r - rq * g_cnt;\n"
    "            size_t slot = (((size_t)b * p.nq + qi_base + rq) * p.hq + hq_base + rg) * p.splits + split_id;\n"
    "            if (lid == 0u) {\n"
    "                pm[slot] = (gm == -INFINITY) ? -INFINITY : (gm * p.scale_log2);\n"
    "                pl[slot] = gl;\n"
    "            }\n"
    "            if (lid < D4) {\n"
    "                *(device float4 *)(po + slot * P_D + lid * 4u) = go;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n";

// Quantized Int8 / Q4 PagedAttention partial kernel for BF16 Q/O (keeps full
// float32 range for bfloat Q while dequantizing K/V bit-exact in half under
// MTLMathModeSafe and accumulating strictly in float32).
static const char sdpa_paged_quant_bf16_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#define D4 (P_D / 4)\n"
    "#define NSG P_NSG\n"
    "#define GTILE P_GTILE\n"
    "#if P_D == 64\n"
    "#define WORKERS (NSG * 2)\n"
    "#else\n"
    "#define WORKERS NSG\n"
    "#endif\n"
    "#define KV_ROW_BYTES (P_IS_Q4 ? (P_D / 2) : P_D)\n"
    "struct paged_params {\n"
    "    uint batch, hq, hkv, nq, max_seq_kv, d, bs, num_blocks,\n"
    "         max_blks_per_seq, ng, gs_shift;\n"
    "    float scale_log2;\n"
    "    uint causal, splits, g_tile, q_pack;\n"
    "};\n"
    "static inline float4 load_dequant4(device const uchar *row,\n"
    "                                   device const half *sc_buf,\n"
    "                                   device const uchar *zp_buf,\n"
    "                                   size_t gi, uint col)\n"
    "{\n"
    "    half sc = sc_buf[gi];\n"
    "#if P_IS_Q4\n"
    "    uint w = (uint)((device const ushort *)row)[col];\n"
    "#if P_HAS_Z\n"
    "    uchar zb = zp_buf[gi >> 1];\n"
    "    half zp = half((gi & 1ul) ? ((zb >> 4) & 0xFu) : (zb & 0xFu));\n"
    "    half b0 = -(1024.0h + zp);\n"
    "#else\n"
    "    (void)zp_buf;\n"
    "    half b0 = -1024.0h;\n"
    "#endif\n"
    "    half2 h02 = (as_type<half2>(((w & 0xFu) | ((w & 0x0F00u) << 8)) | 0x64006400u) + half2(b0)) * half2(sc);\n"
    "    half2 h13 = (as_type<half2>((((w >> 4) & 0xFu) | (((w >> 12) & 0xFu) << 16)) | 0x64006400u) + half2(b0)) * half2(sc);\n"
    "    return float4(h02.x, h13.x, h02.y, h13.y);\n"
    "#else\n"
    "    uchar4 c4 = *(device const uchar4 *)(row + col * 4u);\n"
    "#if P_HAS_Z\n"
    "    half zp = half((int)zp_buf[gi]);\n"
    "    return float4((half4(c4) - half4(zp)) * sc);\n"
    "#else\n"
    "    (void)zp_buf;\n"
    "    return float4(half4(as_type<char4>(c4)) * sc);\n"
    "#endif\n"
    "#endif\n"
    "}\n"
    "kernel void sdpa_paged_quant_bf16_part(\n"
    "    device const bfloat *Q [[buffer(0)]],\n"
    "    device const uchar *K [[buffer(1)]],\n"
    "    device const uchar *V [[buffer(2)]],\n"
    "    device const half *KS [[buffer(3)]],\n"
    "    device const half *VS [[buffer(4)]],\n"
    "    device const uchar *KZ [[buffer(5)]],\n"
    "    device const uchar *VZ [[buffer(6)]],\n"
    "    device const uint *bt [[buffer(7)]],\n"
    "    device const uint *slens [[buffer(8)]],\n"
    "    device float *po [[buffer(9)]],\n"
    "    device float *pm [[buffer(10)]],\n"
    "    device float *pl [[buffer(11)]],\n"
    "    constant paged_params &p [[buffer(12)]],\n"
    "    uint3 gid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint split_id = gid.x;\n"
    "    uint tile_idx = gid.y;\n"
    "    uint bq = gid.z;\n"
    "    uint b = bq / p.nq;\n"
    "    uint qi = bq - b * p.nq;\n"
    "    uint g_ratio = p.hq / p.hkv;\n"
    "    uint tiles_per_kv = (g_ratio + GTILE - 1u) / GTILE;\n"
    "    uint hkv = tile_idx / tiles_per_kv;\n"
    "    uint g_in = (tile_idx - hkv * tiles_per_kv) * GTILE;\n"
    "    uint hq_base = hkv * g_ratio + g_in;\n"
    "    uint g_cnt = min((uint)GTILE, g_ratio - g_in);\n"
    "    uint sl = min(slens[b], p.max_seq_kv);\n"
    "    uint max_k = sl;\n"
    "    if (p.causal != 0u) {\n"
    "        int lim = (int)qi + (int)sl - (int)p.nq + 1;\n"
    "        max_k = (lim <= 0) ? 0u : min(sl, (uint)lim);\n"
    "    }\n"
    "    uint total_blks = (max_k + p.bs - 1u) / p.bs;\n"
    "    uint b_chunk = (total_blks + p.splits - 1u) / p.splits;\n"
    "    uint b_start = split_id * b_chunk;\n"
    "    uint b_end = min(b_start + b_chunk, total_blks);\n"
    "#if P_D == 64\n"
    "    uint sub = lid >> 4;\n"
    "    uint col = lid & 15u;\n"
    "    uint wid = sg * 2u + sub;\n"
    "#else\n"
    "    uint sub = 0u;\n"
    "    uint col = lid;\n"
    "    uint wid = sg;\n"
    "#endif\n"
    "    uint grp = (col * 4u) >> p.gs_shift;\n"
    "    float4 qv[GTILE];\n"
    "    #pragma unroll\n"
    "    for (uint g = 0; g < GTILE; g++) {\n"
    "        if (g < g_cnt) {\n"
    "            size_t qo = (((size_t)b * p.hq + hq_base + g) * p.nq + qi) * P_D + col * 4u;\n"
    "            qv[g] = float4(*(device const vec<bfloat, 4> *)(Q + qo));\n"
    "        } else {\n"
    "            qv[g] = float4(0.0f);\n"
    "        }\n"
    "    }\n"
    "    float mst[GTILE], lst[GTILE];\n"
    "    float4 acc[GTILE];\n"
    "    #pragma unroll\n"
    "    for (uint g = 0; g < GTILE; g++) {\n"
    "        mst[g] = -INFINITY;\n"
    "        lst[g] = 0.0f;\n"
    "        acc[g] = float4(0.0f);\n"
    "    }\n"
    "    device const uint *bt_row = bt + (size_t)b * p.max_blks_per_seq;\n"
    "    size_t blk_kv = (size_t)p.hkv * p.bs * KV_ROW_BYTES;\n"
    "    size_t h_kv = (size_t)hkv * p.bs * KV_ROW_BYTES;\n"
    "    size_t blk_g = (size_t)p.hkv * p.bs * p.ng;\n"
    "    size_t h_g = (size_t)hkv * p.bs * p.ng;\n"
    "    for (uint lb = b_start; lb < b_end; lb++) {\n"
    "        uint pb = bt_row[lb];\n"
    "        if (pb >= p.num_blocks) continue;\n"
    "        uint tok0 = lb * p.bs;\n"
    "        uint tend = min(p.bs, max_k - tok0);\n"
    "        device const uchar *kb = K + (size_t)pb * blk_kv + h_kv;\n"
    "        device const uchar *vb = V + (size_t)pb * blk_kv + h_kv;\n"
    "        size_t g_blk = (size_t)pb * blk_g + h_g;\n"
    "        for (uint t = wid; t < tend; t += WORKERS) {\n"
    "            size_t gi = g_blk + (size_t)t * p.ng + grp;\n"
    "            float4 kv = load_dequant4(kb + (size_t)t * KV_ROW_BYTES, KS, KZ, gi, col);\n"
    "            float4 vv = load_dequant4(vb + (size_t)t * KV_ROW_BYTES, VS, VZ, gi, col);\n"
    "            #pragma unroll\n"
    "            for (uint g = 0; g < GTILE; g++) {\n"
    "                float d = fma(qv[g].x, kv.x, fma(qv[g].y, kv.y, fma(qv[g].z, kv.z, qv[g].w * kv.w)));\n"
    "#if P_D == 64\n"
    "                d += simd_shuffle_xor(d, 1);\n"
    "                d += simd_shuffle_xor(d, 2);\n"
    "                d += simd_shuffle_xor(d, 4);\n"
    "                d += simd_shuffle_xor(d, 8);\n"
    "#else\n"
    "                d = simd_sum(d);\n"
    "#endif\n"
    "                float s = d * p.scale_log2;\n"
    "                float mn = fmax(mst[g], s);\n"
    "                float al = (mst[g] == -INFINITY) ? 0.0f : fast::exp2(mst[g] - mn);\n"
    "                float w = fast::exp2(s - mn);\n"
    "                mst[g] = mn;\n"
    "                lst[g] = fma(lst[g], al, w);\n"
    "                acc[g] = fma(acc[g], al, vv * w);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup float sm_m[WORKERS], sm_l[WORKERS];\n"
    "    threadgroup float4 sm_o[WORKERS][D4];\n"
    "    for (uint g = 0; g < g_cnt; g++) {\n"
    "        if (col == 0u) {\n"
    "            sm_m[wid] = mst[g];\n"
    "            sm_l[wid] = lst[g];\n"
    "        }\n"
    "        sm_o[wid][col] = acc[g];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sg == 0u && sub == 0u) {\n"
    "            float gm = -INFINITY;\n"
    "            for (uint s = 0; s < WORKERS; s++) gm = fmax(gm, sm_m[s]);\n"
    "            float gl = 0.0f;\n"
    "            float4 go = float4(0.0f);\n"
    "            for (uint s = 0; s < WORKERS; s++) {\n"
    "                float ms = sm_m[s];\n"
    "                float a = (ms == -INFINITY) ? 0.0f : fast::exp2(ms - gm);\n"
    "                gl = fma(sm_l[s], a, gl);\n"
    "                go = fma(sm_o[s][col], a, go);\n"
    "            }\n"
    "            size_t slot = (((size_t)b * p.nq + qi) * p.hq + hq_base + g) * p.splits + split_id;\n"
    "            if (col == 0u) { pm[slot] = gm; pl[slot] = gl; }\n"
    "            *(device float4 *)(po + slot * P_D + col * 4u) = go;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n";

// Deterministic float32 log-sum-exp combine kernel shared by all paged formats.
static const char sdpa_paged_combine_msl[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "typedef P_T T;\n"
    "typedef vec<T, 4> T4;\n"
    "#define D4 (P_D / 4)\n"
    "struct paged_params {\n"
    "    uint batch, hq, hkv, nq, max_seq_kv, d, bs, num_blocks,\n"
    "         max_blks_per_seq, ng, gs_shift;\n"
    "    float scale_log2;\n"
    "    uint causal, splits, g_tile, q_pack;\n"
    "};\n"
    "kernel void sdpa_paged_combine(\n"
    "    device const float *po [[buffer(0)]],\n"
    "    device const float *pm [[buffer(1)]],\n"
    "    device const float *pl [[buffer(2)]],\n"
    "    device T *O [[buffer(3)]],\n"
    "    constant paged_params &p [[buffer(4)]],\n"
    "    uint3 gid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    uint hq = gid.x;\n"
    "    uint bq = gid.y;\n"
    "    uint b = bq / p.nq;\n"
    "    uint qi = bq - b * p.nq;\n"
    "    if (hq >= p.hq || b >= p.batch) return;\n"
    "    size_t base = (((size_t)b * p.nq + qi) * p.hq + hq) * p.splits;\n"
    "    float gm = -INFINITY;\n"
    "    for (uint s = 0; s < p.splits; s++) gm = fmax(gm, pm[base + s]);\n"
    "    float gl = 0.0f;\n"
    "    float4 go = float4(0.0f);\n"
    "    for (uint s = 0; s < p.splits; s++) {\n"
    "        float ms = pm[base + s];\n"
    "        float a = (ms == -INFINITY) ? 0.0f : fast::exp2(ms - gm);\n"
    "        gl = fma(pl[base + s], a, gl);\n"
    "        if (lid < D4) {\n"
    "            go = fma(*(device const float4 *)(po + (base + s) * P_D + lid * 4u), a, go);\n"
    "        }\n"
    "    }\n"
    "    float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;\n"
    "    if (lid < D4) {\n"
    "        size_t ooff = (((size_t)b * p.hq + hq) * p.nq + qi) * P_D + lid * 4u;\n"
    "        *(device T4 *)(O + ooff) = T4(go * inv);\n"
    "    }\n"
    "}\n";

static int paged_scratch_layout(const bm_sdpa_paged_desc *desc, uint32_t splits,
                                size_t *off_m, size_t *off_l, size_t *total)
{
    size_t slots = 0;
    if (mul_size_overflow((size_t)desc->batch, (size_t)desc->seq_q, &slots) ||
        mul_size_overflow(slots, (size_t)desc->heads_q, &slots) ||
        mul_size_overflow(slots, (size_t)splits, &slots)) {
        return 1;
    }
    size_t o_raw = 0, o_aligned = 0;
    size_t ml_raw = 0, ml_aligned = 0;
    if (mul_size_overflow(slots, (size_t)desc->head_dim, &o_raw) ||
        mul_size_overflow(o_raw, sizeof(float), &o_raw) ||
        align_up_size(o_raw, BM_SDPA_ALIGN_BYTES, &o_aligned)) {
        return 1;
    }
    if (mul_size_overflow(slots, sizeof(float), &ml_raw) ||
        align_up_size(ml_raw, BM_SDPA_ALIGN_BYTES, &ml_aligned)) {
        return 1;
    }
    size_t off2 = 0, sum = 0;
    if (add_size_overflow(o_aligned, ml_aligned, &off2) ||
        add_size_overflow(off2, ml_aligned, &sum)) {
        return 1;
    }
    if (off_m != NULL) {
        *off_m = o_aligned;
    }
    if (off_l != NULL) {
        *off_l = off2;
    }
    if (total != NULL) {
        *total = sum;
    }
    return 0;
}

static uint32_t paged_gs_shift(uint32_t gs)
{
    if (gs == 32u) {
        return 5u;
    }
    if (gs == 64u) {
        return 6u;
    }
    return 7u;
}

bm_status bm_sdpa_paged_plan_make(const bm_sdpa_paged_desc *desc,
                                  bm_sdpa_paged_plan *plan_out)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->heads_q == 0u || desc->heads_kv == 0u ||
        desc->seq_q == 0u || desc->seq_q > 16u || desc->max_seq_kv == 0u ||
        desc->num_blocks == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->heads_q % desc->heads_kv != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->head_dim != 64u && desc->head_dim != 128u) {
        return BM_ERR_ARG;
    }
    if (desc->block_size != 16u && desc->block_size != 32u) {
        return BM_ERR_ARG;
    }
    if (desc->max_seq_kv > (uint32_t)INT32_MAX ||
        desc->num_blocks > (uint32_t)INT32_MAX ||
        desc->max_blocks_per_seq > (uint32_t)INT32_MAX) {
        return BM_ERR_ARG;
    }
    uint32_t need_blocks = (desc->max_seq_kv - 1u) / desc->block_size + 1u;
    if (desc->max_blocks_per_seq < need_blocks) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->scale) || desc->scale <= 0.0f) {
        return BM_ERR_ARG;
    }
    if (desc->dtype != BM_SDPA_F32 && desc->dtype != BM_SDPA_F16 &&
        desc->dtype != BM_SDPA_BF16) {
        return BM_ERR_ARG;
    }

    uint32_t ng = 0u;
    if (desc->kv_format == BM_SDPA_KV_NATIVE) {
        if (desc->group_size != 0u || desc->has_zeros != 0) {
            return BM_ERR_ARG;
        }
    } else if (desc->kv_format == BM_SDPA_KV_I8 ||
               desc->kv_format == BM_SDPA_KV_Q4) {
        if (desc->dtype != BM_SDPA_F16 && desc->dtype != BM_SDPA_BF16) {
            return BM_ERR_ARG;
        }
        if ((desc->group_size != 32u && desc->group_size != 64u &&
             desc->group_size != desc->head_dim) ||
            (desc->head_dim % desc->group_size) != 0u) {
            return BM_ERR_ARG;
        }
        ng = desc->head_dim / desc->group_size;
    } else {
        return BM_ERR_ARG;
    }

    size_t elem_size = (desc->dtype == BM_SDPA_F32) ? 4u : 2u;
    size_t q_bytes = 0u;
    if (mul_size_overflow((size_t)desc->batch, (size_t)desc->heads_q,
                          &q_bytes) ||
        mul_size_overflow(q_bytes, (size_t)desc->seq_q, &q_bytes) ||
        mul_size_overflow(q_bytes, (size_t)desc->head_dim, &q_bytes) ||
        mul_size_overflow(q_bytes, elem_size, &q_bytes)) {
        return BM_ERR_ARG;
    }

    size_t kv_tokens = 0u;
    if (mul_size_overflow((size_t)desc->num_blocks, (size_t)desc->heads_kv,
                          &kv_tokens) ||
        mul_size_overflow(kv_tokens, (size_t)desc->block_size, &kv_tokens)) {
        return BM_ERR_ARG;
    }

    size_t kv_bytes = 0u, scale_bytes = 0u, zero_bytes = 0u;
    if (desc->kv_format == BM_SDPA_KV_NATIVE) {
        if (mul_size_overflow(kv_tokens, (size_t)desc->head_dim, &kv_bytes) ||
            mul_size_overflow(kv_bytes, elem_size, &kv_bytes)) {
            return BM_ERR_ARG;
        }
    } else if (desc->kv_format == BM_SDPA_KV_I8) {
        size_t total_groups = 0u;
        if (mul_size_overflow(kv_tokens, (size_t)desc->head_dim, &kv_bytes) ||
            mul_size_overflow(kv_tokens, (size_t)ng, &total_groups) ||
            mul_size_overflow(total_groups, 2u, &scale_bytes)) {
            return BM_ERR_ARG;
        }
        if (desc->has_zeros != 0) {
            zero_bytes = total_groups;
        }
    } else {
        // BM_SDPA_KV_Q4
        size_t total_groups = 0u, zp_plus1 = 0u;
        if (mul_size_overflow(kv_tokens, (size_t)(desc->head_dim / 2u),
                              &kv_bytes) ||
            mul_size_overflow(kv_tokens, (size_t)ng, &total_groups) ||
            mul_size_overflow(total_groups, 2u, &scale_bytes)) {
            return BM_ERR_ARG;
        }
        if (desc->has_zeros != 0) {
            if (add_size_overflow(total_groups, 1u, &zp_plus1)) {
                return BM_ERR_ARG;
            }
            zero_bytes = zp_plus1 / 2u;
        }
    }

    size_t bt_bytes = 0u, sl_bytes = 0u;
    if (mul_size_overflow((size_t)desc->batch, (size_t)desc->max_blocks_per_seq,
                          &bt_bytes) ||
        mul_size_overflow(bt_bytes, sizeof(uint32_t), &bt_bytes) ||
        mul_size_overflow((size_t)desc->batch, sizeof(uint32_t), &sl_bytes)) {
        return BM_ERR_ARG;
    }

    uint32_t g_ratio = desc->heads_q / desc->heads_kv;
    int use_quant_mma =
        (desc->kv_format != BM_SDPA_KV_NATIVE && desc->dtype == BM_SDPA_F16);

    uint32_t g_tile = 1u;
    uint32_t q_pack = 1u;
    uint32_t nsg = 2u;
    if (use_quant_mma) {
        if (g_ratio >= 8u && (g_ratio % 8u) == 0u) {
            g_tile = 8u;
        } else if (g_ratio >= 4u && (g_ratio % 4u) == 0u) {
            g_tile = 4u;
        } else if (g_ratio >= 2u && (g_ratio % 2u) == 0u) {
            g_tile = 2u;
        }
        uint32_t max_q_pack = 8u / g_tile;
        q_pack = (desc->seq_q < max_q_pack) ? desc->seq_q : max_q_pack;
        if (q_pack < 1u) {
            q_pack = 1u;
        }
        nsg = (desc->max_seq_kv >= 8192u && need_blocks >= 64u) ? 4u : 2u;
    } else {
        if (g_ratio >= 4u && (g_ratio % 4u) == 0u) {
            g_tile = 4u;
        } else if (g_ratio >= 2u && (g_ratio % 2u) == 0u) {
            g_tile = 2u;
        }
        q_pack = 1u;
        nsg = 2u;
    }

    uint32_t tiles_per_kv = (g_ratio + g_tile - 1u) / g_tile;
    uint32_t q_tiles = (desc->seq_q + q_pack - 1u) / q_pack;
    uint64_t base_groups = (uint64_t)desc->batch * (uint64_t)q_tiles *
                           (uint64_t)desc->heads_kv * (uint64_t)tiles_per_kv;

    uint64_t target = 256u;
    if (use_quant_mma) {
        if (desc->max_seq_kv <= 4096u && base_groups <= 16u) {
            target = 128u;
        } else if (desc->max_seq_kv >= 32768u) {
            target = 512u;
        } else if (base_groups >= 32u) {
            target = 1024u;
        }
    } else {
        if (base_groups >= 32u && need_blocks >= 64u) {
            target = 1024u;
        }
    }

    uint64_t splits =
        base_groups > 0u ? (target + base_groups - 1u) / base_groups : 1u;
    uint64_t max_by_blks =
        use_quant_mma && need_blocks >= nsg ? (uint64_t)(need_blocks / nsg)
                                            : (uint64_t)need_blocks;
    if (max_by_blks < 1u) {
        max_by_blks = 1u;
    }
    if (splits > max_by_blks) {
        splits = max_by_blks;
    }
    if (splits > 64u) {
        splits = 64u;
    }
    if (splits < 1u) {
        splits = 1u;
    }

    size_t scratch = 0u;
    if (paged_scratch_layout(desc, (uint32_t)splits, NULL, NULL, &scratch)) {
        return BM_ERR_ARG;
    }

    if (plan_out != NULL) {
        bm_sdpa_paged_plan plan = {0};
        plan.simdgroups = nsg;
        plan.splits = (uint32_t)splits;
        plan.gqa_tile = g_tile;
        plan.q_pack = q_pack;
        plan.num_groups = ng;
        plan.q_bytes = q_bytes;
        plan.o_bytes = q_bytes;
        plan.k_cache_bytes = kv_bytes;
        plan.v_cache_bytes = kv_bytes;
        plan.k_scale_bytes = scale_bytes;
        plan.v_scale_bytes = scale_bytes;
        plan.k_zero_bytes = zero_bytes;
        plan.v_zero_bytes = zero_bytes;
        plan.block_table_bytes = bt_bytes;
        plan.seq_lens_bytes = sl_bytes;
        plan.scratch_bytes = scratch;
        *plan_out = plan;
    }
    return BM_OK;
}

static id<MTLComputePipelineState>
compile_pipeline_safe(id<MTLDevice> device, NSString *source, NSString *fn_name,
                      bm_sdpa_dtype dtype)
{
    NSError *error = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    if (dtype == BM_SDPA_BF16) {
        opts.languageVersion = MTLLanguageVersion3_1;
    }
    id<MTLLibrary> lib = [device newLibraryWithSource:source
                                              options:opts
                                                error:&error];
    if (lib == nil) {
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        return nil;
    }
    return [device newComputePipelineStateWithFunction:fn error:&error];
}

static bm_status ensure_paged_resources_locked(
    BMSDPAEngine *eng, const bm_sdpa_paged_desc *desc,
    const bm_sdpa_paged_plan *plan, id<MTLComputePipelineState> *out_part,
    id<MTLComputePipelineState> *out_comb)
{
    int has_z = (desc->has_zeros != 0) ? 1 : 0;
    int is_q4 = (desc->kv_format == BM_SDPA_KV_Q4) ? 1 : 0;
    int use_mma =
        (desc->kv_format != BM_SDPA_KV_NATIVE && desc->dtype == BM_SDPA_F16);

    NSString *key_part = nil;
    if (desc->kv_format == BM_SDPA_KV_NATIVE) {
        key_part = [NSString
            stringWithFormat:@"pgn_%d_%u_%u_%u", (int)desc->dtype,
                             desc->head_dim, plan->simdgroups, plan->gqa_tile];
    } else if (use_mma) {
        key_part = [NSString
            stringWithFormat:@"pgm_%d_%d_%u_%u", is_q4, has_z, desc->head_dim,
                             plan->simdgroups];
    } else {
        key_part = [NSString
            stringWithFormat:@"pgb_%d_%d_%u_%u_%u", is_q4, has_z,
                             desc->head_dim, plan->simdgroups, plan->gqa_tile];
    }
    NSString *key_comb =
        [NSString stringWithFormat:@"pgc_%d_%u", (int)desc->dtype,
                                   desc->head_dim];

    id<MTLComputePipelineState> p_part = eng.pipelines[key_part];
    if (p_part == nil) {
        NSString *src = nil;
        NSString *fn = nil;
        if (desc->kv_format == BM_SDPA_KV_NATIVE) {
            src = [NSString
                stringWithFormat:@"#define P_T %@\n#define P_D %u\n"
                                  "#define P_NSG %u\n#define P_GTILE %u\n%s",
                                 dtype_msl_name(desc->dtype), desc->head_dim,
                                 plan->simdgroups, plan->gqa_tile,
                                 sdpa_paged_native_msl];
            fn = @"sdpa_paged_native_part";
        } else if (use_mma) {
            src = [NSString
                stringWithFormat:@"#define P_D %u\n#define P_NSG %u\n"
                                  "#define P_IS_Q4 %d\n#define P_HAS_Z %d\n%s",
                                 desc->head_dim, plan->simdgroups, is_q4, has_z,
                                 sdpa_paged_quant_mma_msl];
            fn = @"sdpa_paged_quant_mma_part";
        } else {
            src = [NSString
                stringWithFormat:@"#define P_D %u\n#define P_NSG %u\n"
                                  "#define P_GTILE %u\n#define P_IS_Q4 %d\n"
                                  "#define P_HAS_Z %d\n%s",
                                 desc->head_dim, plan->simdgroups,
                                 plan->gqa_tile, is_q4, has_z,
                                 sdpa_paged_quant_bf16_msl];
            fn = @"sdpa_paged_quant_bf16_part";
        }
        p_part = compile_pipeline_safe(eng.device, src, fn, desc->dtype);
        if (p_part == nil) {
            return BM_ERR_METAL;
        }
        eng.pipelines[key_part] = p_part;
    }

    id<MTLComputePipelineState> p_comb = eng.pipelines[key_comb];
    if (p_comb == nil) {
        NSString *src = [NSString
            stringWithFormat:@"#define P_T %@\n#define P_D %u\n%s",
                             dtype_msl_name(desc->dtype), desc->head_dim,
                             sdpa_paged_combine_msl];
        p_comb = compile_pipeline_safe(eng.device, src, @"sdpa_paged_combine",
                                       desc->dtype);
        if (p_comb == nil) {
            return BM_ERR_METAL;
        }
        eng.pipelines[key_comb] = p_comb;
    }

    if (plan->scratch_bytes > 0u &&
        (eng.scratch == nil || eng.scratch.length < plan->scratch_bytes)) {
        id<MTLBuffer> buf =
            [eng.device newBufferWithLength:plan->scratch_bytes
                                    options:MTLResourceStorageModePrivate];
        if (buf == nil) {
            return BM_ERR_MEMORY;
        }
        eng.scratch = buf;
    }
    if (out_part != NULL) {
        *out_part = p_part;
    }
    if (out_comb != NULL) {
        *out_comb = p_comb;
    }
    return BM_OK;
}

bm_status bm_sdpa_paged_prepare(bm_sdpa_engine *engine,
                                const bm_sdpa_paged_desc *desc)
{
    if (engine == NULL || desc == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_plan plan;
    bm_status status = bm_sdpa_paged_plan_make(desc, &plan);
    if (status != BM_OK) {
        return status;
    }
    @autoreleasepool {
        BMSDPAEngine *eng = (__bridge BMSDPAEngine *)engine;
        pthread_mutex_lock(&eng->_lock);
        status = ensure_paged_resources_locked(eng, desc, &plan, NULL, NULL);
        pthread_mutex_unlock(&eng->_lock);
    }
    return status;
}

static bm_status sdpa_paged_encode_locked(BMSDPAEngine *eng,
                                          id<MTLCommandBuffer> cb,
                                          const bm_sdpa_paged_desc *desc,
                                          const bm_sdpa_paged_plan *plan,
                                          const bm_sdpa_paged_buffers *bufs)
{
    if (bufs->q == NULL || bufs->k_cache == NULL || bufs->v_cache == NULL ||
        bufs->block_tables == NULL || bufs->seq_lens == NULL ||
        bufs->o == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> bq = (__bridge id<MTLBuffer>)bufs->q;
    id<MTLBuffer> bk = (__bridge id<MTLBuffer>)bufs->k_cache;
    id<MTLBuffer> bv = (__bridge id<MTLBuffer>)bufs->v_cache;
    id<MTLBuffer> bbt = (__bridge id<MTLBuffer>)bufs->block_tables;
    id<MTLBuffer> bsl = (__bridge id<MTLBuffer>)bufs->seq_lens;
    id<MTLBuffer> bo = (__bridge id<MTLBuffer>)bufs->o;

    if (bq.length < plan->q_bytes || bk.length < plan->k_cache_bytes ||
        bv.length < plan->v_cache_bytes ||
        bbt.length < plan->block_table_bytes ||
        bsl.length < plan->seq_lens_bytes || bo.length < plan->o_bytes) {
        return BM_ERR_ARG;
    }

    id<MTLBuffer> bks = nil, bvs = nil, bkz = nil, bvz = nil;
    if (plan->k_scale_bytes > 0u) {
        if (bufs->k_scales == NULL || bufs->v_scales == NULL) {
            return BM_ERR_ARG;
        }
        bks = (__bridge id<MTLBuffer>)bufs->k_scales;
        bvs = (__bridge id<MTLBuffer>)bufs->v_scales;
        if (bks.length < plan->k_scale_bytes ||
            bvs.length < plan->v_scale_bytes) {
            return BM_ERR_ARG;
        }
    }
    if (plan->k_zero_bytes > 0u) {
        if (bufs->k_zeros == NULL || bufs->v_zeros == NULL) {
            return BM_ERR_ARG;
        }
        bkz = (__bridge id<MTLBuffer>)bufs->k_zeros;
        bvz = (__bridge id<MTLBuffer>)bufs->v_zeros;
        if (bkz.length < plan->k_zero_bytes ||
            bvz.length < plan->v_zero_bytes) {
            return BM_ERR_ARG;
        }
    } else {
        bkz = eng.dummyBuf;
        bvz = eng.dummyBuf;
    }

    id<MTLComputePipelineState> p_part = nil;
    id<MTLComputePipelineState> p_comb = nil;
    bm_status status =
        ensure_paged_resources_locked(eng, desc, plan, &p_part, &p_comb);
    if (status != BM_OK) {
        return status;
    }

    size_t off_m = 0u, off_l = 0u, total = 0u;
    if (paged_scratch_layout(desc, plan->splits, &off_m, &off_l, &total)) {
        return BM_ERR_ARG;
    }

    const float log2e = 1.44269504088896340736f;
    sdpa_paged_gpu_params par = {0};
    par.batch = desc->batch;
    par.hq = desc->heads_q;
    par.hkv = desc->heads_kv;
    par.nq = desc->seq_q;
    par.max_seq_kv = desc->max_seq_kv;
    par.d = desc->head_dim;
    par.bs = desc->block_size;
    par.num_blocks = desc->num_blocks;
    par.max_blks_per_seq = desc->max_blocks_per_seq;
    par.ng = plan->num_groups;
    par.gs_shift = (desc->group_size > 0u) ? paged_gs_shift(desc->group_size)
                                           : 0u;
    par.scale_log2 = desc->scale * log2e;
    par.causal = desc->causal ? 1u : 0u;
    par.splits = plan->splits;
    par.g_tile = plan->gqa_tile;
    par.q_pack = plan->q_pack;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    uint32_t g_ratio = desc->heads_q / desc->heads_kv;
    uint32_t tiles_per_kv = (g_ratio + plan->gqa_tile - 1u) / plan->gqa_tile;
    uint32_t q_tiles = (desc->seq_q + plan->q_pack - 1u) / plan->q_pack;
    MTLSize g1 =
        MTLSizeMake((NSUInteger)plan->splits,
                    (NSUInteger)((size_t)desc->heads_kv * tiles_per_kv),
                    (NSUInteger)((size_t)desc->batch * q_tiles));
    MTLSize t1 = MTLSizeMake((NSUInteger)(plan->simdgroups * 32u), 1, 1);

    [enc setComputePipelineState:p_part];
    if (desc->kv_format == BM_SDPA_KV_NATIVE) {
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:bbt offset:0 atIndex:3];
        [enc setBuffer:bsl offset:0 atIndex:4];
        [enc setBuffer:eng.scratch offset:0 atIndex:5];
        [enc setBuffer:eng.scratch offset:off_m atIndex:6];
        [enc setBuffer:eng.scratch offset:off_l atIndex:7];
        [enc setBytes:&par length:sizeof(par) atIndex:8];
    } else {
        [enc setBuffer:bq offset:0 atIndex:0];
        [enc setBuffer:bk offset:0 atIndex:1];
        [enc setBuffer:bv offset:0 atIndex:2];
        [enc setBuffer:bks offset:0 atIndex:3];
        [enc setBuffer:bvs offset:0 atIndex:4];
        [enc setBuffer:bkz offset:0 atIndex:5];
        [enc setBuffer:bvz offset:0 atIndex:6];
        [enc setBuffer:bbt offset:0 atIndex:7];
        [enc setBuffer:bsl offset:0 atIndex:8];
        [enc setBuffer:eng.scratch offset:0 atIndex:9];
        [enc setBuffer:eng.scratch offset:off_m atIndex:10];
        [enc setBuffer:eng.scratch offset:off_l atIndex:11];
        [enc setBytes:&par length:sizeof(par) atIndex:12];
    }
    [enc dispatchThreadgroups:g1 threadsPerThreadgroup:t1];

    MTLSize g2 =
        MTLSizeMake((NSUInteger)desc->heads_q,
                    (NSUInteger)((size_t)desc->batch * desc->seq_q), 1);
    MTLSize t2 = MTLSizeMake(32, 1, 1);
    [enc setComputePipelineState:p_comb];
    [enc setBuffer:eng.scratch offset:0 atIndex:0];
    [enc setBuffer:eng.scratch offset:off_m atIndex:1];
    [enc setBuffer:eng.scratch offset:off_l atIndex:2];
    [enc setBuffer:bo offset:0 atIndex:3];
    [enc setBytes:&par length:sizeof(par) atIndex:4];
    [enc dispatchThreadgroups:g2 threadsPerThreadgroup:t2];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_sdpa_paged_encode(bm_sdpa_engine *engine, void *command_buffer,
                               const bm_sdpa_paged_desc *desc,
                               const bm_sdpa_paged_buffers *bufs)
{
    if (engine == NULL || command_buffer == NULL || desc == NULL ||
        bufs == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_plan plan;
    bm_status status = bm_sdpa_paged_plan_make(desc, &plan);
    if (status != BM_OK) {
        return status;
    }
    @autoreleasepool {
        BMSDPAEngine *eng = (__bridge BMSDPAEngine *)engine;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        pthread_mutex_lock(&eng->_lock);
        status = sdpa_paged_encode_locked(eng, cb, desc, &plan, bufs);
        pthread_mutex_unlock(&eng->_lock);
    }
    return status;
}

bm_status bm_sdpa_paged_run(bm_sdpa_engine *engine,
                            const bm_sdpa_paged_desc *desc,
                            const bm_sdpa_paged_buffers *bufs,
                            double *gpu_ns_out)
{
    if (engine == NULL || desc == NULL || bufs == NULL) {
        return BM_ERR_ARG;
    }
    bm_sdpa_paged_plan plan;
    bm_status status = bm_sdpa_paged_plan_make(desc, &plan);
    if (status != BM_OK) {
        return status;
    }
    @autoreleasepool {
        BMSDPAEngine *eng = (__bridge BMSDPAEngine *)engine;
        id<MTLCommandBuffer> cb = nil;
        id<MTLSharedEvent> ev = nil;
        uint64_t val = 0;

        pthread_mutex_lock(&eng->_lock);
        cb = [eng.queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->_lock);
            return BM_ERR_METAL;
        }
        status = sdpa_paged_encode_locked(eng, cb, desc, &plan, bufs);
        if (status != BM_OK) {
            pthread_mutex_unlock(&eng->_lock);
            return status;
        }
        if (gpu_ns_out == NULL) {
            ev = eng.event;
            val = eng.signalValue + 1u;
            eng.signalValue = val;
            [cb encodeSignalEvent:ev value:val];
        }
        [cb commit];
        pthread_mutex_unlock(&eng->_lock);

        if (gpu_ns_out != NULL) {
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                return BM_ERR_GPU;
            }
            CFTimeInterval s = cb.GPUStartTime;
            CFTimeInterval e = cb.GPUEndTime;
            *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
            return BM_OK;
        }
        if (![ev waitUntilSignaledValue:val timeoutMS:BM_SDPA_TIMEOUT_MS]) {
            return BM_ERR_GPU;
        }
        if (cb.status == MTLCommandBufferStatusError) {
            return BM_ERR_GPU;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Host KV-Cache Quantization / Dequantization Helpers (Int8 & Q4)
// ---------------------------------------------------------------------------

static inline float sdpa_f16_bits_to_f32(uint16_t bits)
{
    _Float16 h;
    memcpy(&h, &bits, sizeof h);
    return (float)h;
}

static inline uint16_t sdpa_f32_to_f16_bits(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t bits;
    memcpy(&bits, &h, sizeof bits);
    return bits;
}

static int validate_quant_dims(uint32_t num_blocks, uint32_t heads_kv,
                               uint32_t block_size, uint32_t head_dim,
                               uint32_t group_size, size_t *tokens_out)
{
    if (num_blocks == 0u || heads_kv == 0u) {
        return 0;
    }
    if (block_size != 16u && block_size != 32u) {
        return 0;
    }
    if (head_dim != 64u && head_dim != 128u) {
        return 0;
    }
    if ((group_size != 32u && group_size != 64u && group_size != head_dim) ||
        (head_dim % group_size) != 0u) {
        return 0;
    }
    size_t toks = 0u, elems = 0u;
    if (mul_size_overflow((size_t)num_blocks, (size_t)heads_kv, &toks) ||
        mul_size_overflow(toks, (size_t)block_size, &toks) ||
        mul_size_overflow(toks, (size_t)head_dim, &elems)) {
        return 0;
    }
    *tokens_out = toks;
    return 1;
}

bm_status bm_sdpa_quantize_kv_i8(uint32_t num_blocks, uint32_t heads_kv,
                                 uint32_t block_size, uint32_t head_dim,
                                 uint32_t group_size, int has_zeros,
                                 const uint16_t *src_f16, uint8_t *dst_q,
                                 uint16_t *dst_scales_f16,
                                 uint8_t *dst_zeros_u8)
{
    size_t tokens = 0u;
    if (!validate_quant_dims(num_blocks, heads_kv, block_size, head_dim,
                             group_size, &tokens)) {
        return BM_ERR_ARG;
    }
    if (src_f16 == NULL || dst_q == NULL || dst_scales_f16 == NULL ||
        (has_zeros != 0 && dst_zeros_u8 == NULL)) {
        return BM_ERR_ARG;
    }
    uint32_t ng = head_dim / group_size;
    for (size_t t = 0u; t < tokens; t++) {
        const uint16_t *row = src_f16 + t * head_dim;
        uint8_t *qrow = dst_q + t * head_dim;
        for (uint32_t g = 0u; g < ng; g++) {
            uint32_t c0 = g * group_size;
            size_t gi = t * ng + g;
            if (has_zeros == 0) {
                float max_abs = 0.0f;
                for (uint32_t i = 0u; i < group_size; i++) {
                    float v = sdpa_f16_bits_to_f32(row[c0 + i]);
                    if (!isfinite(v)) {
                        return BM_ERR_ARG;
                    }
                    float av = fabsf(v);
                    if (av > max_abs) {
                        max_abs = av;
                    }
                }
                float sc_raw = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
                uint16_t sc_bits = sdpa_f32_to_f16_bits(sc_raw);
                float sc = sdpa_f16_bits_to_f32(sc_bits);
                if (max_abs > 0.0f && sc == 0.0f) {
                    sc_bits = 0x0001u; // smallest positive FP16 subnormal
                    sc = sdpa_f16_bits_to_f32(sc_bits);
                }
                dst_scales_f16[gi] = sc_bits;
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                for (uint32_t i = 0u; i < group_size; i++) {
                    float v = sdpa_f16_bits_to_f32(row[c0 + i]);
                    long qv = lrintf(v * inv);
                    if (qv < -127) {
                        qv = -127;
                    } else if (qv > 127) {
                        qv = 127;
                    }
                    qrow[c0 + i] = (uint8_t)(int8_t)qv;
                }
            } else {
                float vmin = sdpa_f16_bits_to_f32(row[c0]);
                float vmax = vmin;
                for (uint32_t i = 0u; i < group_size; i++) {
                    float v = sdpa_f16_bits_to_f32(row[c0 + i]);
                    if (!isfinite(v)) {
                        return BM_ERR_ARG;
                    }
                    if (v < vmin) {
                        vmin = v;
                    }
                    if (v > vmax) {
                        vmax = v;
                    }
                }
                float span = vmax - vmin;
                uint16_t sc_bits = 0u;
                uint8_t zp = 0u;
                if (span == 0.0f) {
                    if (vmin == 0.0f) {
                        sc_bits = 0u;
                        zp = 0u;
                        dst_scales_f16[gi] = sc_bits;
                        dst_zeros_u8[gi] = zp;
                        for (uint32_t i = 0u; i < group_size; i++) {
                            qrow[c0 + i] = 0u;
                        }
                    } else {
                        sc_bits = sdpa_f32_to_f16_bits(fabsf(vmin) / 255.0f);
                        float sc = sdpa_f16_bits_to_f32(sc_bits);
                        if (sc == 0.0f) {
                            sc_bits = 0x0001u;
                            sc = sdpa_f16_bits_to_f32(sc_bits);
                        }
                        dst_scales_f16[gi] = sc_bits;
                        zp = (vmin > 0.0f) ? 0u : 255u;
                        long qv = lrintf(vmin / sc) + (long)zp;
                        if (qv < 0) {
                            qv = 0;
                        } else if (qv > 255) {
                            qv = 255;
                        }
                        dst_zeros_u8[gi] = zp;
                        for (uint32_t i = 0u; i < group_size; i++) {
                            qrow[c0 + i] = (uint8_t)qv;
                        }
                    }
                } else {
                    float sc_raw = span / 255.0f;
                    sc_bits = sdpa_f32_to_f16_bits(sc_raw);
                    float sc = sdpa_f16_bits_to_f32(sc_bits);
                    if (sc == 0.0f) {
                        sc_bits = 0x0001u;
                        sc = sdpa_f16_bits_to_f32(sc_bits);
                    }
                    float inv = 1.0f / sc;
                    long z = lrintf(-vmin * inv);
                    if (z < 0) {
                        z = 0;
                    } else if (z > 255) {
                        z = 255;
                    }
                    zp = (uint8_t)z;
                    dst_scales_f16[gi] = sc_bits;
                    dst_zeros_u8[gi] = zp;
                    for (uint32_t i = 0u; i < group_size; i++) {
                        float v = sdpa_f16_bits_to_f32(row[c0 + i]);
                        long qv = lrintf(v * inv) + z;
                        if (qv < 0) {
                            qv = 0;
                        } else if (qv > 255) {
                            qv = 255;
                        }
                        qrow[c0 + i] = (uint8_t)qv;
                    }
                }
            }
        }
    }
    return BM_OK;
}

bm_status bm_sdpa_dequantize_kv_i8(uint32_t num_blocks, uint32_t heads_kv,
                                   uint32_t block_size, uint32_t head_dim,
                                   uint32_t group_size, int has_zeros,
                                   const uint8_t *src_q,
                                   const uint16_t *src_scales_f16,
                                   const uint8_t *src_zeros_u8,
                                   uint16_t *dst_f16)
{
    size_t tokens = 0u;
    if (!validate_quant_dims(num_blocks, heads_kv, block_size, head_dim,
                             group_size, &tokens)) {
        return BM_ERR_ARG;
    }
    if (src_q == NULL || src_scales_f16 == NULL || dst_f16 == NULL ||
        (has_zeros != 0 && src_zeros_u8 == NULL)) {
        return BM_ERR_ARG;
    }
    uint32_t ng = head_dim / group_size;
    for (size_t t = 0u; t < tokens; t++) {
        const uint8_t *qrow = src_q + t * head_dim;
        uint16_t *orow = dst_f16 + t * head_dim;
        for (uint32_t g = 0u; g < ng; g++) {
            size_t gi = t * ng + g;
            _Float16 s16;
            memcpy(&s16, &src_scales_f16[gi], sizeof s16);
            uint32_t c0 = g * group_size;
            if (has_zeros == 0) {
                for (uint32_t i = 0u; i < group_size; i++) {
                    int qv = (int)(int8_t)qrow[c0 + i];
                    _Float16 out = s16 * (_Float16)qv;
                    memcpy(&orow[c0 + i], &out, sizeof out);
                }
            } else {
                int zv = (int)src_zeros_u8[gi];
                for (uint32_t i = 0u; i < group_size; i++) {
                    int qv = (int)qrow[c0 + i];
                    _Float16 out = s16 * (_Float16)(qv - zv);
                    memcpy(&orow[c0 + i], &out, sizeof out);
                }
            }
        }
    }
    return BM_OK;
}

bm_status bm_sdpa_quantize_kv_q4(uint32_t num_blocks, uint32_t heads_kv,
                                 uint32_t block_size, uint32_t head_dim,
                                 uint32_t group_size, int has_zeros,
                                 const uint16_t *src_f16, uint8_t *dst_q_u4,
                                 uint16_t *dst_scales_f16,
                                 uint8_t *dst_zeros_u4)
{
    size_t tokens = 0u;
    if (!validate_quant_dims(num_blocks, heads_kv, block_size, head_dim,
                             group_size, &tokens)) {
        return BM_ERR_ARG;
    }
    if (src_f16 == NULL || dst_q_u4 == NULL || dst_scales_f16 == NULL ||
        (has_zeros != 0 && dst_zeros_u4 == NULL)) {
        return BM_ERR_ARG;
    }
    uint32_t ng = head_dim / group_size;
    if (has_zeros != 0) {
        size_t zbytes = (tokens * ng + 1u) / 2u;
        memset(dst_zeros_u4, 0, zbytes);
    }
    for (size_t t = 0u; t < tokens; t++) {
        const uint16_t *row = src_f16 + t * head_dim;
        uint8_t *qrow = dst_q_u4 + t * (head_dim / 2u);
        for (uint32_t g = 0u; g < ng; g++) {
            uint32_t c0 = g * group_size;
            size_t gi = t * ng + g;
            float vmin = sdpa_f16_bits_to_f32(row[c0]);
            float vmax = vmin;
            for (uint32_t i = 0u; i < group_size; i++) {
                float v = sdpa_f16_bits_to_f32(row[c0 + i]);
                if (!isfinite(v)) {
                    return BM_ERR_ARG;
                }
                if (v < vmin) {
                    vmin = v;
                }
                if (v > vmax) {
                    vmax = v;
                }
            }
            uint16_t sc_bits = 0u;
            long z = 0;
            float inv = 0.0f;
            if (has_zeros == 0) {
                float hi = (vmax > 0.0f) ? vmax : 0.0f;
                sc_bits = sdpa_f32_to_f16_bits(hi / 15.0f);
                float sc = sdpa_f16_bits_to_f32(sc_bits);
                if (hi > 0.0f && sc == 0.0f) {
                    sc_bits = 0x0001u;
                    sc = sdpa_f16_bits_to_f32(sc_bits);
                }
                inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            } else {
                float span = vmax - vmin;
                if (span == 0.0f) {
                    if (vmin == 0.0f) {
                        sc_bits = 0u;
                        z = 0;
                        inv = 0.0f;
                    } else {
                        sc_bits = sdpa_f32_to_f16_bits(fabsf(vmin) / 15.0f);
                        float sc = sdpa_f16_bits_to_f32(sc_bits);
                        if (sc == 0.0f) {
                            sc_bits = 0x0001u;
                            sc = sdpa_f16_bits_to_f32(sc_bits);
                        }
                        z = (vmin > 0.0f) ? 0 : 15;
                        inv = 1.0f / sc;
                    }
                } else {
                    sc_bits = sdpa_f32_to_f16_bits(span / 15.0f);
                    float sc = sdpa_f16_bits_to_f32(sc_bits);
                    if (sc == 0.0f) {
                        sc_bits = 0x0001u;
                        sc = sdpa_f16_bits_to_f32(sc_bits);
                    }
                    inv = 1.0f / sc;
                    z = lrintf(-vmin * inv);
                    if (z < 0) {
                        z = 0;
                    } else if (z > 15) {
                        z = 15;
                    }
                }
                uint8_t zn = (uint8_t)(z & 0xFu);
                if ((gi & 1u) == 0u) {
                    dst_zeros_u4[gi >> 1] =
                        (uint8_t)((dst_zeros_u4[gi >> 1] & 0xF0u) | zn);
                } else {
                    dst_zeros_u4[gi >> 1] =
                        (uint8_t)((dst_zeros_u4[gi >> 1] & 0x0Fu) | (zn << 4));
                }
            }
            dst_scales_f16[gi] = sc_bits;
            for (uint32_t i = 0u; i < group_size; i += 2u) {
                float v0 = sdpa_f16_bits_to_f32(row[c0 + i]);
                float v1 = sdpa_f16_bits_to_f32(row[c0 + i + 1u]);
                long q0 = (inv > 0.0f) ? (lrintf(v0 * inv) + z) : z;
                long q1 = (inv > 0.0f) ? (lrintf(v1 * inv) + z) : z;
                if (q0 < 0) q0 = 0;
                if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0;
                if (q1 > 15) q1 = 15;
                qrow[(c0 + i) >> 1] =
                    (uint8_t)((q0 & 0xFu) | ((q1 & 0xFu) << 4));
            }
        }
    }
    return BM_OK;
}

bm_status bm_sdpa_dequantize_kv_q4(uint32_t num_blocks, uint32_t heads_kv,
                                   uint32_t block_size, uint32_t head_dim,
                                   uint32_t group_size, int has_zeros,
                                   const uint8_t *src_q_u4,
                                   const uint16_t *src_scales_f16,
                                   const uint8_t *src_zeros_u4,
                                   uint16_t *dst_f16)
{
    size_t tokens = 0u;
    if (!validate_quant_dims(num_blocks, heads_kv, block_size, head_dim,
                             group_size, &tokens)) {
        return BM_ERR_ARG;
    }
    if (src_q_u4 == NULL || src_scales_f16 == NULL || dst_f16 == NULL ||
        (has_zeros != 0 && src_zeros_u4 == NULL)) {
        return BM_ERR_ARG;
    }
    uint32_t ng = head_dim / group_size;
    for (size_t t = 0u; t < tokens; t++) {
        const uint8_t *qrow = src_q_u4 + t * (head_dim / 2u);
        uint16_t *orow = dst_f16 + t * head_dim;
        for (uint32_t g = 0u; g < ng; g++) {
            size_t gi = t * ng + g;
            _Float16 s16;
            memcpy(&s16, &src_scales_f16[gi], sizeof s16);
            int zv = 0;
            if (has_zeros != 0) {
                uint8_t zb = src_zeros_u4[gi >> 1];
                zv = (gi & 1u) ? (int)((zb >> 4) & 0xFu) : (int)(zb & 0xFu);
            }
            uint32_t c0 = g * group_size;
            for (uint32_t i = 0u; i < group_size; i += 2u) {
                uint8_t qb = qrow[(c0 + i) >> 1];
                int q0 = (int)(qb & 0xFu);
                int q1 = (int)((qb >> 4) & 0xFu);
                _Float16 o0 = s16 * (_Float16)(q0 - zv);
                _Float16 o1 = s16 * (_Float16)(q1 - zv);
                memcpy(&orow[c0 + i], &o0, sizeof o0);
                memcpy(&orow[c0 + i + 1u], &o1, sizeof o1);
            }
        }
    }
    return BM_OK;
}
