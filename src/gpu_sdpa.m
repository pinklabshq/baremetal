// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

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

@interface BMSDPAEngine : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLSharedEvent> event;
@property(nonatomic, assign) uint64_t signalValue;
@property(nonatomic, strong)
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
@property(nonatomic, strong) id<MTLBuffer> scratch;
@end

@implementation BMSDPAEngine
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
        eng.device = dev;
        eng.queue = q;
        eng.event = ev;
        eng.signalValue = 0;
        eng.pipelines = [NSMutableDictionary new];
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
        if (plan.mode == BM_SDPA_MODE_DECODE) {
            return ensure_decode_resources(eng, desc, &plan, NULL, NULL);
        }
        return ensure_prefill_pipeline(eng, desc, &plan, NULL);
    }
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
        if (bq.length < plan.q_bytes || bk.length < plan.kv_bytes ||
            bv.length < plan.kv_bytes || bo.length < plan.o_bytes) {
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
        par.splits = plan.splits;
        par.kv_stride = (kv_stride != 0u) ? kv_stride : desc->seq_kv;

        if (plan.mode == BM_SDPA_MODE_DECODE) {
            id<MTLComputePipelineState> p_part = nil;
            id<MTLComputePipelineState> p_comb = nil;
            status = ensure_decode_resources(eng, desc, &plan, &p_part, &p_comb);
            if (status != BM_OK) {
                return status;
            }
            size_t off_m = 0, off_l = 0, total = 0;
            if (decode_scratch_layout(desc, plan.splits, &off_m, &off_l,
                                      &total)) {
                return BM_ERR_ARG;
            }
            par.q_blocks = 1u;

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                return BM_ERR_METAL;
            }
            uint32_t g_ratio = desc->heads_q / desc->heads_kv;
            uint32_t tiles_per_kv =
                (g_ratio + plan.gqa_tile - 1u) / plan.gqa_tile;
            MTLSize g1 = MTLSizeMake(
                (NSUInteger)plan.splits,
                (NSUInteger)((size_t)desc->heads_kv * tiles_per_kv),
                (NSUInteger)((size_t)desc->batch * desc->seq_q));
            MTLSize t1 = MTLSizeMake((NSUInteger)(plan.simdgroups * 32u), 1, 1);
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
        status = ensure_prefill_pipeline(eng, desc, &plan, &pso);
        if (status != BM_OK) {
            return status;
        }
        uint32_t q_blocks = (desc->seq_q + plan.block_q - 1u) / plan.block_q;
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
            threadsPerThreadgroup:MTLSizeMake(
                                      (NSUInteger)(plan.simdgroups * 32u), 1,
                                      1)];
        [enc endEncoding];
    }
    return BM_OK;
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
    @autoreleasepool {
        BMSDPAEngine *eng = (__bridge BMSDPAEngine *)engine;
        id<MTLCommandBuffer> cb = [eng.queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status status =
            bm_sdpa_encode_strided(engine, (__bridge void *)cb, desc, kv_stride,
                                   q_buf, k_buf, v_buf, o_buf);
        if (status != BM_OK) {
            return status;
        }
        if (gpu_ns_out != NULL) {
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status == MTLCommandBufferStatusError) {
                return BM_ERR_GPU;
            }
            CFTimeInterval s = cb.GPUStartTime;
            CFTimeInterval e = cb.GPUEndTime;
            *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
            return BM_OK;
        }
        uint64_t val = eng.signalValue + 1u;
        eng.signalValue = val;
        [cb encodeSignalEvent:eng.event value:val];
        [cb commit];
        if (![eng.event waitUntilSignaledValue:val
                                     timeoutMS:BM_SDPA_TIMEOUT_MS]) {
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
