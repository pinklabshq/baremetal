// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/knn.h>
#include <baremetal/timing.h>

// Internal zero-copy borrowed constructor defined in src/cpu_knn.c.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_knn_create_borrowed(const bm_knn_desc *desc, const void *db,
                           const float *db_norms, float max_db_norm2,
                           uint32_t threads, bm_cpu_knn **out);

#define KNN_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define KNN_HETERO_RATE_WEIGHT 0.5
#define KNN_HETERO_SNAP_RATIO 1.35
#define KNN_HETERO_OVERHEAD_CAP_NS 2000000ull
#define KNN_HETERO_HYSTERESIS 0.02
#define KNN_HETERO_MIN_FRAC 0.55
#define KNN_HETERO_MAX_FRAC 0.88

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline size_t knn_elem_bytes(bm_knn_dtype dt)
{
    return dt == BM_KNN_F16 ? sizeof(uint16_t) : sizeof(float);
}

static inline int is_buf_private(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_buf_range(id<MTLBuffer> buf, size_t off, size_t need,
                                  size_t align)
{
    if (buf == nil) {
        return 0;
    }
    if ((off % align) != 0u) {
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
    if (a != b || a_len == 0u || b_len == 0u) {
        return 0;
    }
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static inline float f16_to_f32_scalar(uint16_t h)
{
    const __fp16 *p = (const __fp16 *)&h;
    return (float)(*p);
}

static float compute_db_norms_host(const void *db, uint32_t count, uint32_t dim,
                                   bm_knn_dtype dt, bm_knn_metric metric,
                                   float *out)
{
    float mx = 0.0f;
    if (dt == BM_KNN_F16) {
        const uint16_t *src = (const uint16_t *)db;
        for (uint32_t i = 0u; i < count; i++) {
            const uint16_t *row = src + (size_t)i * dim;
            double acc = 0.0;
            for (uint32_t t = 0u; t < dim; t++) {
                const double v = (double)f16_to_f32_scalar(row[t]);
                acc += v * v;
            }
            const float n2 = (float)acc;
            if (n2 > mx) {
                mx = n2;
            }
            if (metric == BM_KNN_COSINE) {
                out[i] = acc > 0.0 ? (float)(1.0 / sqrt(acc)) : 0.0f;
            } else {
                out[i] = n2;
            }
        }
    } else {
        const float *src = (const float *)db;
        for (uint32_t i = 0u; i < count; i++) {
            const float *row = src + (size_t)i * dim;
            double acc = 0.0;
            for (uint32_t t = 0u; t < dim; t++) {
                const double v = (double)row[t];
                acc += v * v;
            }
            const float n2 = (float)acc;
            if (n2 > mx) {
                mx = n2;
            }
            if (metric == BM_KNN_COSINE) {
                out[i] = acc > 0.0 ? (float)(1.0 / sqrt(acc)) : 0.0f;
            } else {
                out[i] = n2;
            }
        }
    }
    return mx;
}

static inline int knn_host_better(float sa, uint32_t ia, float sb, uint32_t ib,
                                  int is_min)
{
    if (is_min) {
        return sa < sb || (sa == sb && ia < ib);
    }
    return sa > sb || (sa == sb && ia < ib);
}

static void merge_two_way_host(uint32_t m, uint32_t k, int is_min,
                               const float *gs, const uint32_t *gi,
                               const float *cs, const uint32_t *ci,
                               float *out_s, uint32_t *out_i)
{
    for (uint32_t r = 0u; r < m; r++) {
        const float *as = gs + (size_t)r * k;
        const uint32_t *ai = gi + (size_t)r * k;
        const float *bs = cs + (size_t)r * k;
        const uint32_t *bi = ci + (size_t)r * k;
        float *ds = out_s + (size_t)r * k;
        uint32_t *di = out_i + (size_t)r * k;
        uint32_t ia = 0u, ib = 0u;
        for (uint32_t u = 0u; u < k; u++) {
            const int take_a =
                (ib >= k) ||
                (ia < k && knn_host_better(as[ia], ai[ia], bs[ib], bi[ib],
                                           is_min));
            if (take_a) {
                ds[u] = as[ia] == 0.0f ? 0.0f : as[ia];
                di[u] = ai[ia];
                ia++;
            } else {
                ds[u] = bs[ib] == 0.0f ? 0.0f : bs[ib];
                di[u] = bi[ib];
                ib++;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared MSL Parameter Struct
// ---------------------------------------------------------------------------

typedef struct gpu_knn_params {
    uint32_t m;
    uint32_t n_start;
    uint32_t n_count;
    uint32_t d;
    uint32_t d_pad;
    uint32_t topk;
    uint32_t parts;
    uint32_t bm;
    uint32_t metric; // 0=IP, 1=COSINE, 2=L2
    float cancel_scale;
    float max_db_norm2;
    uint32_t pad0;
} gpu_knn_params;

// ---------------------------------------------------------------------------
// Metal Shading Language Source (MTLMathModeSafe, strict float32 accumulation,
// function-constant specialized metric & fast/general path, explicit named
// scalar simdgroup_matrix accumulators, O(log K) binary heap, <= 64 regs/th)
// ---------------------------------------------------------------------------

static NSString *knn_metal_source(void)
{
    return @
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "\n"
    "constant uint K_METRIC [[function_constant(0)]];\n"
    "constant bool K_FAST   [[function_constant(1)]];\n"
    "\n"
    "struct KnnParams {\n"
    "    uint m;\n"
    "    uint n_start;\n"
    "    uint n_count;\n"
    "    uint d;\n"
    "    uint d_pad;\n"
    "    uint topk;\n"
    "    uint parts;\n"
    "    uint bm;\n"
    "    uint metric;\n"
    "    float cancel_scale;\n"
    "    float max_db_norm2;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "static inline float canon_zero(float v) {\n"
    "    return v == 0.0f ? 0.0f : v;\n"
    "}\n"
    "static inline bool is_better_max(float sa, uint ia, float sb, uint ib) {\n"
    "    return (sa > sb) || (sa == sb && ia < ib);\n"
    "}\n"
    "static inline bool is_better_min(float sa, uint ia, float sb, uint ib) {\n"
    "    return (sa < sb) || (sa == sb && ia < ib);\n"
    "}\n"
    "static inline bool is_better(float sa, uint ia, float sb, uint ib, bool is_min) {\n"
    "    return is_min ? is_better_min(sa, ia, sb, ib) : is_better_max(sa, ia, sb, ib);\n"
    "}\n"
    "\n"
    "// O(log K) binary heap push into device memory (root = worst of top-K).\n"
    "static inline void dev_bheap_push(device float *hs, device uint *hi, uint k,\n"
    "                                  thread float &th, thread uint &thi,\n"
    "                                  thread uint &cnt, float s, uint idx,\n"
    "                                  bool is_min) {\n"
    "    s = canon_zero(s);\n"
    "    if (cnt < k) {\n"
    "        uint pos = cnt++;\n"
    "        while (pos > 0u) {\n"
    "            uint par = (pos - 1u) >> 1;\n"
    "            float ps = hs[par]; uint pi = hi[par];\n"
    "            if (is_better(ps, pi, s, idx, is_min)) {\n"
    "                hs[pos] = ps; hi[pos] = pi; pos = par;\n"
    "            } else break;\n"
    "        }\n"
    "        hs[pos] = s; hi[pos] = idx;\n"
    "        if (cnt == k) { th = hs[0]; thi = hi[0]; }\n"
    "        return;\n"
    "    }\n"
    "    if (!is_better(s, idx, th, thi, is_min)) return;\n"
    "    uint pos = 0u;\n"
    "    for (;;) {\n"
    "        uint l = (pos << 1) + 1u;\n"
    "        if (l >= k) break;\n"
    "        uint w = l; float ws = hs[l]; uint wi = hi[l];\n"
    "        uint r = l + 1u;\n"
    "        if (r < k) {\n"
    "            float rs = hs[r]; uint ri = hi[r];\n"
    "            if (is_better(ws, wi, rs, ri, is_min)) { w = r; ws = rs; wi = ri; }\n"
    "        }\n"
    "        if (is_better(s, idx, ws, wi, is_min)) {\n"
    "            hs[pos] = ws; hi[pos] = wi; pos = w;\n"
    "        } else break;\n"
    "    }\n"
    "    hs[pos] = s; hi[pos] = idx;\n"
    "    th = hs[0]; thi = hi[0];\n"
    "}\n"
    "\n"
    "// O(log K) binary heap push into threadgroup memory.\n"
    "static inline void tg_bheap_push(threadgroup float *hs, threadgroup uint *hi,\n"
    "                                 uint k, thread float &th, thread uint &thi,\n"
    "                                 thread uint &cnt, float s, uint idx,\n"
    "                                 bool is_min) {\n"
    "    s = canon_zero(s);\n"
    "    if (cnt < k) {\n"
    "        uint pos = cnt++;\n"
    "        while (pos > 0u) {\n"
    "            uint par = (pos - 1u) >> 1;\n"
    "            float ps = hs[par]; uint pi = hi[par];\n"
    "            if (is_better(ps, pi, s, idx, is_min)) {\n"
    "                hs[pos] = ps; hi[pos] = pi; pos = par;\n"
    "            } else break;\n"
    "        }\n"
    "        hs[pos] = s; hi[pos] = idx;\n"
    "        if (cnt == k) { th = hs[0]; thi = hi[0]; }\n"
    "        return;\n"
    "    }\n"
    "    if (!is_better(s, idx, th, thi, is_min)) return;\n"
    "    uint pos = 0u;\n"
    "    for (;;) {\n"
    "        uint l = (pos << 1) + 1u;\n"
    "        if (l >= k) break;\n"
    "        uint w = l; float ws = hs[l]; uint wi = hi[l];\n"
    "        uint r = l + 1u;\n"
    "        if (r < k) {\n"
    "            float rs = hs[r]; uint ri = hi[r];\n"
    "            if (is_better(ws, wi, rs, ri, is_min)) { w = r; ws = rs; wi = ri; }\n"
    "        }\n"
    "        if (is_better(s, idx, ws, wi, is_min)) {\n"
    "            hs[pos] = ws; hi[pos] = wi; pos = w;\n"
    "        } else break;\n"
    "    }\n"
    "    hs[pos] = s; hi[pos] = idx;\n"
    "    th = hs[0]; thi = hi[0];\n"
    "}\n"
    "\n"
    "// 1. Pre-pass: Query norms + Q_T [m_tiles, d_pad, bm] packing.\n"
    "kernel void pack_qt_norms_f16(\n"
    "    const device half *Q [[buffer(0)]], device half *Q_T [[buffer(1)]],\n"
    "    device float *q_norms [[buffer(2)]], constant KnnParams &P [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float red[8];\n"
    "    const uint r = tgid, d = P.d, d_pad = P.d_pad, bm = P.bm;\n"
    "    if (r >= P.m) {\n"
    "        if (bm > 0u) {\n"
    "            device half *dst = Q_T + (ulong)(r / bm) * (ulong)d_pad * bm + (r % bm);\n"
    "            for (uint t = lid; t < d_pad; t += 256u) dst[(ulong)t * bm] = half(0.0h);\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    const device half *qr = Q + (ulong)r * d;\n"
    "    float acc = 0.0f;\n"
    "    if (bm > 0u) {\n"
    "        device half *dst = Q_T + (ulong)(r / bm) * (ulong)d_pad * bm + (r % bm);\n"
    "        for (uint t = lid; t < d; t += 256u) {\n"
    "            half h = qr[t]; float f = float(h); acc = fma(f, f, acc);\n"
    "            dst[(ulong)t * bm] = h;\n"
    "        }\n"
    "        for (uint t = d + lid; t < d_pad; t += 256u) dst[(ulong)t * bm] = half(0.0h);\n"
    "    } else {\n"
    "        for (uint t = lid; t < d; t += 256u) { float f = float(qr[t]); acc = fma(f, f, acc); }\n"
    "    }\n"
    "    if (P.metric != 0u) {\n"
    "        acc = simd_sum(acc);\n"
    "        if (sgl == 0u) red[sg] = acc;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid == 0u) {\n"
    "            float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];\n"
    "            q_norms[r] = (P.metric == 1u) ? (tot > 0.0f ? (1.0f / sqrt(tot)) : 0.0f) : tot;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void pack_qt_norms_f32(\n"
    "    const device float *Q [[buffer(0)]], device float *Q_T [[buffer(1)]],\n"
    "    device float *q_norms [[buffer(2)]], constant KnnParams &P [[buffer(3)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float red[8];\n"
    "    const uint r = tgid, d = P.d, d_pad = P.d_pad, bm = P.bm;\n"
    "    if (r >= P.m) {\n"
    "        if (bm > 0u) {\n"
    "            device float *dst = Q_T + (ulong)(r / bm) * (ulong)d_pad * bm + (r % bm);\n"
    "            for (uint t = lid; t < d_pad; t += 256u) dst[(ulong)t * bm] = 0.0f;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    const device float *qr = Q + (ulong)r * d;\n"
    "    float acc = 0.0f;\n"
    "    if (bm > 0u) {\n"
    "        device float *dst = Q_T + (ulong)(r / bm) * (ulong)d_pad * bm + (r % bm);\n"
    "        for (uint t = lid; t < d; t += 256u) {\n"
    "            float f = qr[t]; acc = fma(f, f, acc); dst[(ulong)t * bm] = f;\n"
    "        }\n"
    "        for (uint t = d + lid; t < d_pad; t += 256u) dst[(ulong)t * bm] = 0.0f;\n"
    "    } else {\n"
    "        for (uint t = lid; t < d; t += 256u) { float f = qr[t]; acc = fma(f, f, acc); }\n"
    "    }\n"
    "    if (P.metric != 0u) {\n"
    "        acc = simd_sum(acc);\n"
    "        if (sgl == 0u) red[sg] = acc;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid == 0u) {\n"
    "            float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];\n"
    "            q_norms[r] = (P.metric == 1u) ? (tot > 0.0f ? (1.0f / sqrt(tot)) : 0.0f) : tot;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 2. Barrier-free 1-simdgroup-per-partition M=1..4 streaming kernels (direct L2).\n"
    "static inline float dot_h8(vec<half, 8> a, vec<half, 8> b) {\n"
    "    float4 s = fma(float4(a.lo), float4(b.lo), float4(a.hi) * float4(b.hi));\n"
    "    return (s.x + s.y) + (s.z + s.w);\n"
    "}\n"
    "static inline float l2_h8(vec<half, 8> a, vec<half, 8> b) {\n"
    "    float4 dl = float4(a.lo) - float4(b.lo), dh = float4(a.hi) - float4(b.hi);\n"
    "    float4 s = fma(dl, dl, dh * dh);\n"
    "    return (s.x + s.y) + (s.z + s.w);\n"
    "}\n"
    "static inline vec<half, 8> load_h8_packed(const device half *p) {\n"
    "    return vec<half, 8>(half4(*reinterpret_cast<const device packed_half4 *>(p)),\n"
    "                        half4(*reinterpret_cast<const device packed_half4 *>(p + 4u)));\n"
    "}\n"
    "\n"
    "kernel void stream_m14_f16(\n"
    "    const device half *Q [[buffer(0)]], const device half *DB [[buffer(1)]],\n"
    "    const device float *q_norms [[buffer(2)]], const device float *db_norms [[buffer(3)]],\n"
    "    device float *part_s [[buffer(4)]], device uint *part_i [[buffer(5)]],\n"
    "    constant KnnParams &P [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]], uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float hs[4][128];\n"
    "    threadgroup uint hi[4][128];\n"
    "    const uint part = tgid, parts = P.parts, m = P.m, d = P.d, k = P.topk;\n"
    "    const bool is_min = (K_METRIC == 2u);\n"
    "    const float worst = is_min ? INFINITY : -INFINITY;\n"
    "    const uint n0 = P.n_start + uint(((ulong)part * (ulong)P.n_count) / (ulong)parts);\n"
    "    const uint n1 = P.n_start + uint(((ulong)(part + 1u) * (ulong)P.n_count) / (ulong)parts);\n"
    "    float th_v[4] = {worst, worst, worst, worst};\n"
    "    uint th_i[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};\n"
    "    uint cnt[4] = {0u, 0u, 0u, 0u};\n"
    "    const uint d8 = d >> 3u;\n"
    "    if (m == 1u) {\n"
    "        const float qn = (K_METRIC == 1u) ? q_norms[0] : 0.0f;\n"
    "        uint j = n0;\n"
    "        if ((d & 7u) == 0u) {\n"
    "            for (; j + 4u <= n1; j += 4u) {\n"
    "                const device vec<half, 8> *d0 = reinterpret_cast<const device vec<half, 8> *>(DB + (ulong)(j + 0u) * d);\n"
    "                const device vec<half, 8> *d1 = reinterpret_cast<const device vec<half, 8> *>(DB + (ulong)(j + 1u) * d);\n"
    "                const device vec<half, 8> *d2 = reinterpret_cast<const device vec<half, 8> *>(DB + (ulong)(j + 2u) * d);\n"
    "                const device vec<half, 8> *d3 = reinterpret_cast<const device vec<half, 8> *>(DB + (ulong)(j + 3u) * d);\n"
    "                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
    "                for (uint t = sgl; t < d8; t += 32u) {\n"
    "                    vec<half, 8> qv = load_h8_packed(Q + (t << 3u));\n"
    "                    if (is_min) {\n"
    "                        a0 += l2_h8(qv, d0[t]); a1 += l2_h8(qv, d1[t]);\n"
    "                        a2 += l2_h8(qv, d2[t]); a3 += l2_h8(qv, d3[t]);\n"
    "                    } else {\n"
    "                        a0 += dot_h8(qv, d0[t]); a1 += dot_h8(qv, d1[t]);\n"
    "                        a2 += dot_h8(qv, d2[t]); a3 += dot_h8(qv, d3[t]);\n"
    "                    }\n"
    "                }\n"
    "                a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);\n"
    "                if (sgl == 0u) {\n"
    "                    float vv[4] = {a0, a1, a2, a3};\n"
    "                    for (uint u = 0u; u < 4u; u++) {\n"
    "                        float sc = vv[u];\n"
    "                        if (K_METRIC == 1u) { float dn = db_norms[j + u]; sc = (qn == 0.0f || dn == 0.0f) ? 0.0f : (sc * qn) * dn; }\n"
    "                        else if (is_min) { sc = sc > 0.0f ? sc : 0.0f; }\n"
    "                        tg_bheap_push(hs[0], hi[0], k, th_v[0], th_i[0], cnt[0], sc, j + u, is_min);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (; j < n1; j++) {\n"
    "            const device half *dj = DB + (ulong)j * d;\n"
    "            float a = 0.0f;\n"
    "            for (uint t = sgl; t < d; t += 32u) {\n"
    "                float qf = float(Q[t]), df = float(dj[t]);\n"
    "                if (is_min) { float dfv = qf - df; a = fma(dfv, dfv, a); } else { a = fma(qf, df, a); }\n"
    "            }\n"
    "            a = simd_sum(a);\n"
    "            if (sgl == 0u) {\n"
    "                if (K_METRIC == 1u) { float dn = db_norms[j]; a = (qn == 0.0f || dn == 0.0f) ? 0.0f : (a * qn) * dn; }\n"
    "                else if (is_min) { a = a > 0.0f ? a : 0.0f; }\n"
    "                tg_bheap_push(hs[0], hi[0], k, th_v[0], th_i[0], cnt[0], a, j, is_min);\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        float qn[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "        if (K_METRIC == 1u) { for (uint r = 0u; r < m; r++) qn[r] = q_norms[r]; }\n"
    "        uint j = n0;\n"
    "        if ((d & 7u) == 0u) {\n"
    "            for (; j + 2u <= n1; j += 2u) {\n"
    "                const device vec<half, 8> *d0 = reinterpret_cast<const device vec<half, 8> *>(DB + (ulong)(j + 0u) * d);\n"
    "                const device vec<half, 8> *d1 = reinterpret_cast<const device vec<half, 8> *>(DB + (ulong)(j + 1u) * d);\n"
    "                float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f, a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;\n"
    "                for (uint t = sgl; t < d8; t += 32u) {\n"
    "                    vec<half, 8> v0 = d0[t], v1 = d1[t];\n"
    "                    vec<half, 8> q0 = load_h8_packed(Q + (t << 3u));\n"
    "                    vec<half, 8> q1 = load_h8_packed(Q + (ulong)d + (t << 3u));\n"
    "                    if (is_min) {\n"
    "                        a00 += l2_h8(q0, v0); a01 += l2_h8(q0, v1); a10 += l2_h8(q1, v0); a11 += l2_h8(q1, v1);\n"
    "                        if (m > 2u) { vec<half, 8> q2 = load_h8_packed(Q + 2ul * d + (t << 3u)); a20 += l2_h8(q2, v0); a21 += l2_h8(q2, v1); }\n"
    "                        if (m > 3u) { vec<half, 8> q3 = load_h8_packed(Q + 3ul * d + (t << 3u)); a30 += l2_h8(q3, v0); a31 += l2_h8(q3, v1); }\n"
    "                    } else {\n"
    "                        a00 += dot_h8(q0, v0); a01 += dot_h8(q0, v1); a10 += dot_h8(q1, v0); a11 += dot_h8(q1, v1);\n"
    "                        if (m > 2u) { vec<half, 8> q2 = load_h8_packed(Q + 2ul * d + (t << 3u)); a20 += dot_h8(q2, v0); a21 += dot_h8(q2, v1); }\n"
    "                        if (m > 3u) { vec<half, 8> q3 = load_h8_packed(Q + 3ul * d + (t << 3u)); a30 += dot_h8(q3, v0); a31 += dot_h8(q3, v1); }\n"
    "                    }\n"
    "                }\n"
    "                a00 = simd_sum(a00); a01 = simd_sum(a01); a10 = simd_sum(a10); a11 = simd_sum(a11);\n"
    "                if (m > 2u) { a20 = simd_sum(a20); a21 = simd_sum(a21); }\n"
    "                if (m > 3u) { a30 = simd_sum(a30); a31 = simd_sum(a31); }\n"
    "                if (sgl == 0u) {\n"
    "                    float s0[4] = {a00, a10, a20, a30}, s1[4] = {a01, a11, a21, a31};\n"
    "                    float dn0 = (K_METRIC == 1u) ? db_norms[j + 0u] : 0.0f;\n"
    "                    float dn1 = (K_METRIC == 1u) ? db_norms[j + 1u] : 0.0f;\n"
    "                    for (uint r = 0u; r < m; r++) {\n"
    "                        float v0 = s0[r], v1 = s1[r];\n"
    "                        if (K_METRIC == 1u) {\n"
    "                            v0 = (qn[r] == 0.0f || dn0 == 0.0f) ? 0.0f : (v0 * qn[r]) * dn0;\n"
    "                            v1 = (qn[r] == 0.0f || dn1 == 0.0f) ? 0.0f : (v1 * qn[r]) * dn1;\n"
    "                        } else if (is_min) { v0 = v0 > 0.0f ? v0 : 0.0f; v1 = v1 > 0.0f ? v1 : 0.0f; }\n"
    "                        tg_bheap_push(hs[r], hi[r], k, th_v[r], th_i[r], cnt[r], v0, j + 0u, is_min);\n"
    "                        tg_bheap_push(hs[r], hi[r], k, th_v[r], th_i[r], cnt[r], v1, j + 1u, is_min);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (; j < n1; j++) {\n"
    "            const device half *dj = DB + (ulong)j * d;\n"
    "            float dn = (K_METRIC == 1u) ? db_norms[j] : 0.0f;\n"
    "            for (uint r = 0u; r < m; r++) {\n"
    "                const device half *qr = Q + (ulong)r * d;\n"
    "                float a = 0.0f;\n"
    "                for (uint t = sgl; t < d; t += 32u) {\n"
    "                    float qf = float(qr[t]), df = float(dj[t]);\n"
    "                    if (is_min) { float dfv = qf - df; a = fma(dfv, dfv, a); } else { a = fma(qf, df, a); }\n"
    "                }\n"
    "                a = simd_sum(a);\n"
    "                if (sgl == 0u) {\n"
    "                    if (K_METRIC == 1u) a = (qn[r] == 0.0f || dn == 0.0f) ? 0.0f : (a * qn[r]) * dn;\n"
    "                    else if (is_min) a = a > 0.0f ? a : 0.0f;\n"
    "                    tg_bheap_push(hs[r], hi[r], k, th_v[r], th_i[r], cnt[r], a, j, is_min);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint r = 0u; r < m; r++) {\n"
    "        uint c = simd_broadcast_first(cnt[r]);\n"
    "        device float *os = part_s + ((ulong)r * parts + part) * k;\n"
    "        device uint *oi = part_i + ((ulong)r * parts + part) * k;\n"
    "        for (uint u = sgl; u < k; u += 32u) {\n"
    "            if (u < c) { os[u] = hs[r][u]; oi[u] = hi[r][u]; } else { os[u] = worst; oi[u] = 0xFFFFFFFFu; }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void stream_m14_f32(\n"
    "    const device float *Q [[buffer(0)]], const device float *DB [[buffer(1)]],\n"
    "    const device float *q_norms [[buffer(2)]], const device float *db_norms [[buffer(3)]],\n"
    "    device float *part_s [[buffer(4)]], device uint *part_i [[buffer(5)]],\n"
    "    constant KnnParams &P [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]], uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float hs[4][128];\n"
    "    threadgroup uint hi[4][128];\n"
    "    const uint part = tgid, parts = P.parts, m = P.m, d = P.d, k = P.topk;\n"
    "    const bool is_min = (K_METRIC == 2u);\n"
    "    const float worst = is_min ? INFINITY : -INFINITY;\n"
    "    const uint n0 = P.n_start + uint(((ulong)part * (ulong)P.n_count) / (ulong)parts);\n"
    "    const uint n1 = P.n_start + uint(((ulong)(part + 1u) * (ulong)P.n_count) / (ulong)parts);\n"
    "    float th_v[4] = {worst, worst, worst, worst};\n"
    "    uint th_i[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};\n"
    "    uint cnt[4] = {0u, 0u, 0u, 0u};\n"
    "    const uint d4 = d >> 2u;\n"
    "    if (m == 1u) {\n"
    "        const float qn = (K_METRIC == 1u) ? q_norms[0] : 0.0f;\n"
    "        uint j = n0;\n"
    "        if ((d & 3u) == 0u) {\n"
    "            for (; j + 4u <= n1; j += 4u) {\n"
    "                const device float4 *d0 = reinterpret_cast<const device float4 *>(DB + (ulong)(j + 0u) * d);\n"
    "                const device float4 *d1 = reinterpret_cast<const device float4 *>(DB + (ulong)(j + 1u) * d);\n"
    "                const device float4 *d2 = reinterpret_cast<const device float4 *>(DB + (ulong)(j + 2u) * d);\n"
    "                const device float4 *d3 = reinterpret_cast<const device float4 *>(DB + (ulong)(j + 3u) * d);\n"
    "                float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);\n"
    "                for (uint t = sgl; t < d4; t += 32u) {\n"
    "                    float4 qv = float4(*reinterpret_cast<const device packed_float4 *>(Q + (t << 2u)));\n"
    "                    if (is_min) {\n"
    "                        float4 x0 = qv - d0[t], x1 = qv - d1[t], x2 = qv - d2[t], x3 = qv - d3[t];\n"
    "                        a0 = fma(x0, x0, a0); a1 = fma(x1, x1, a1); a2 = fma(x2, x2, a2); a3 = fma(x3, x3, a3);\n"
    "                    } else {\n"
    "                        a0 = fma(qv, d0[t], a0); a1 = fma(qv, d1[t], a1); a2 = fma(qv, d2[t], a2); a3 = fma(qv, d3[t], a3);\n"
    "                    }\n"
    "                }\n"
    "                float s0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));\n"
    "                float s1 = simd_sum((a1.x + a1.y) + (a1.z + a1.w));\n"
    "                float s2 = simd_sum((a2.x + a2.y) + (a2.z + a2.w));\n"
    "                float s3 = simd_sum((a3.x + a3.y) + (a3.z + a3.w));\n"
    "                if (sgl == 0u) {\n"
    "                    float vv[4] = {s0, s1, s2, s3};\n"
    "                    for (uint u = 0u; u < 4u; u++) {\n"
    "                        float sc = vv[u];\n"
    "                        if (K_METRIC == 1u) { float dn = db_norms[j + u]; sc = (qn == 0.0f || dn == 0.0f) ? 0.0f : (sc * qn) * dn; }\n"
    "                        else if (is_min) { sc = sc > 0.0f ? sc : 0.0f; }\n"
    "                        tg_bheap_push(hs[0], hi[0], k, th_v[0], th_i[0], cnt[0], sc, j + u, is_min);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (; j < n1; j++) {\n"
    "            const device float *dj = DB + (ulong)j * d;\n"
    "            float a = 0.0f;\n"
    "            for (uint t = sgl; t < d; t += 32u) {\n"
    "                float qf = Q[t], df = dj[t];\n"
    "                if (is_min) { float dfv = qf - df; a = fma(dfv, dfv, a); } else { a = fma(qf, df, a); }\n"
    "            }\n"
    "            a = simd_sum(a);\n"
    "            if (sgl == 0u) {\n"
    "                if (K_METRIC == 1u) { float dn = db_norms[j]; a = (qn == 0.0f || dn == 0.0f) ? 0.0f : (a * qn) * dn; }\n"
    "                else if (is_min) { a = a > 0.0f ? a : 0.0f; }\n"
    "                tg_bheap_push(hs[0], hi[0], k, th_v[0], th_i[0], cnt[0], a, j, is_min);\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        float qn[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
    "        if (K_METRIC == 1u) { for (uint r = 0u; r < m; r++) qn[r] = q_norms[r]; }\n"
    "        uint j = n0;\n"
    "        if ((d & 3u) == 0u) {\n"
    "            for (; j + 2u <= n1; j += 2u) {\n"
    "                const device float4 *d0 = reinterpret_cast<const device float4 *>(DB + (ulong)(j + 0u) * d);\n"
    "                const device float4 *d1 = reinterpret_cast<const device float4 *>(DB + (ulong)(j + 1u) * d);\n"
    "                float4 a00 = float4(0.0f), a01 = float4(0.0f), a10 = float4(0.0f), a11 = float4(0.0f);\n"
    "                float4 a20 = float4(0.0f), a21 = float4(0.0f), a30 = float4(0.0f), a31 = float4(0.0f);\n"
    "                for (uint t = sgl; t < d4; t += 32u) {\n"
    "                    float4 v0 = d0[t], v1 = d1[t];\n"
    "                    float4 q0 = float4(*reinterpret_cast<const device packed_float4 *>(Q + (t << 2u)));\n"
    "                    float4 q1 = float4(*reinterpret_cast<const device packed_float4 *>(Q + (ulong)d + (t << 2u)));\n"
    "                    if (is_min) {\n"
    "                        float4 x00 = q0 - v0, x01 = q0 - v1, x10 = q1 - v0, x11 = q1 - v1;\n"
    "                        a00 = fma(x00, x00, a00); a01 = fma(x01, x01, a01); a10 = fma(x10, x10, a10); a11 = fma(x11, x11, a11);\n"
    "                        if (m > 2u) { float4 q2 = float4(*reinterpret_cast<const device packed_float4 *>(Q + 2ul * d + (t << 2u))); float4 x20 = q2 - v0, x21 = q2 - v1; a20 = fma(x20, x20, a20); a21 = fma(x21, x21, a21); }\n"
    "                        if (m > 3u) { float4 q3 = float4(*reinterpret_cast<const device packed_float4 *>(Q + 3ul * d + (t << 2u))); float4 x30 = q3 - v0, x31 = q3 - v1; a30 = fma(x30, x30, a30); a31 = fma(x31, x31, a31); }\n"
    "                    } else {\n"
    "                        a00 = fma(q0, v0, a00); a01 = fma(q0, v1, a01); a10 = fma(q1, v0, a10); a11 = fma(q1, v1, a11);\n"
    "                        if (m > 2u) { float4 q2 = float4(*reinterpret_cast<const device packed_float4 *>(Q + 2ul * d + (t << 2u))); a20 = fma(q2, v0, a20); a21 = fma(q2, v1, a21); }\n"
    "                        if (m > 3u) { float4 q3 = float4(*reinterpret_cast<const device packed_float4 *>(Q + 3ul * d + (t << 2u))); a30 = fma(q3, v0, a30); a31 = fma(q3, v1, a31); }\n"
    "                    }\n"
    "                }\n"
    "                float s0[4], s1[4];\n"
    "                s0[0] = simd_sum((a00.x + a00.y) + (a00.z + a00.w)); s1[0] = simd_sum((a01.x + a01.y) + (a01.z + a01.w));\n"
    "                s0[1] = simd_sum((a10.x + a10.y) + (a10.z + a10.w)); s1[1] = simd_sum((a11.x + a11.y) + (a11.z + a11.w));\n"
    "                s0[2] = m > 2u ? simd_sum((a20.x + a20.y) + (a20.z + a20.w)) : 0.0f;\n"
    "                s1[2] = m > 2u ? simd_sum((a21.x + a21.y) + (a21.z + a21.w)) : 0.0f;\n"
    "                s0[3] = m > 3u ? simd_sum((a30.x + a30.y) + (a30.z + a30.w)) : 0.0f;\n"
    "                s1[3] = m > 3u ? simd_sum((a31.x + a31.y) + (a31.z + a31.w)) : 0.0f;\n"
    "                if (sgl == 0u) {\n"
    "                    float dn0 = (K_METRIC == 1u) ? db_norms[j + 0u] : 0.0f;\n"
    "                    float dn1 = (K_METRIC == 1u) ? db_norms[j + 1u] : 0.0f;\n"
    "                    for (uint r = 0u; r < m; r++) {\n"
    "                        float v0 = s0[r], v1 = s1[r];\n"
    "                        if (K_METRIC == 1u) {\n"
    "                            v0 = (qn[r] == 0.0f || dn0 == 0.0f) ? 0.0f : (v0 * qn[r]) * dn0;\n"
    "                            v1 = (qn[r] == 0.0f || dn1 == 0.0f) ? 0.0f : (v1 * qn[r]) * dn1;\n"
    "                        } else if (is_min) { v0 = v0 > 0.0f ? v0 : 0.0f; v1 = v1 > 0.0f ? v1 : 0.0f; }\n"
    "                        tg_bheap_push(hs[r], hi[r], k, th_v[r], th_i[r], cnt[r], v0, j + 0u, is_min);\n"
    "                        tg_bheap_push(hs[r], hi[r], k, th_v[r], th_i[r], cnt[r], v1, j + 1u, is_min);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (; j < n1; j++) {\n"
    "            const device float *dj = DB + (ulong)j * d;\n"
    "            float dn = (K_METRIC == 1u) ? db_norms[j] : 0.0f;\n"
    "            for (uint r = 0u; r < m; r++) {\n"
    "                const device float *qr = Q + (ulong)r * d;\n"
    "                float a = 0.0f;\n"
    "                for (uint t = sgl; t < d; t += 32u) {\n"
    "                    float qf = qr[t], df = dj[t];\n"
    "                    if (is_min) { float dfv = qf - df; a = fma(dfv, dfv, a); } else { a = fma(qf, df, a); }\n"
    "                }\n"
    "                a = simd_sum(a);\n"
    "                if (sgl == 0u) {\n"
    "                    if (K_METRIC == 1u) a = (qn[r] == 0.0f || dn == 0.0f) ? 0.0f : (a * qn[r]) * dn;\n"
    "                    else if (is_min) a = a > 0.0f ? a : 0.0f;\n"
    "                    tg_bheap_push(hs[r], hi[r], k, th_v[r], th_i[r], cnt[r], a, j, is_min);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint r = 0u; r < m; r++) {\n"
    "        uint c = simd_broadcast_first(cnt[r]);\n"
    "        device float *os = part_s + ((ulong)r * parts + part) * k;\n"
    "        device uint *oi = part_i + ((ulong)r * parts + part) * k;\n"
    "        for (uint u = sgl; u < k; u += 32u) {\n"
    "            if (u < c) { os[u] = hs[r][u]; oi[u] = hi[r][u]; } else { os[u] = worst; oi[u] = 0xFFFFFFFFu; }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 3. Register-lean score transform & 4-threads-per-row / 8-threads-per-row epilogues\n"
    "//    ZERO local float arrays! Reads winning values directly from smem (< 0.5% hit rate).\n"
    "static inline float apply_metric(float dot_v, float qn, float dn) {\n"
    "    if (K_METRIC == 1u) {\n"
    "        return (qn == 0.0f || dn == 0.0f) ? 0.0f : (dot_v * qn) * dn;\n"
    "    }\n"
    "    if (K_METRIC == 2u) {\n"
    "        float d = fma(-2.0f, dot_v, qn + dn);\n"
    "        return d > 0.0f ? d : 0.0f;\n"
    "    }\n"
    "    return dot_v;\n"
    "}\n"
    "\n"
    "static inline void scan_band_4tpr(\n"
    "    const threadgroup float *sc, uint sc_ld, const threadgroup float *dn_tg,\n"
    "    uint qr_off, uint m0, uint m_total, uint nb, uint vc,\n"
    "    const device float *q_norms, device float *part_s, device uint *part_i,\n"
    "    uint parts, uint pid, uint K,\n"
    "    threadgroup float *r_th, threadgroup uint *r_thi, threadgroup uint *r_cnt,\n"
    "    ushort tid) {\n"
    "    const bool is_min = (K_METRIC == 2u);\n"
    "    const uint lr = tid >> 2, sub4 = tid & 3u, qr_id = qr_off + lr;\n"
    "    if (m0 + qr_id >= m_total) return;\n"
    "    const float qn = (K_METRIC != 0u) ? q_norms[m0 + qr_id] : 0.0f;\n"
    "    float th = r_th[qr_id];\n"
    "    uint hcnt = r_cnt[qr_id];\n"
    "    const uint c_lo = sub4 * 16u, c_hi = min(c_lo + 16u, vc);\n"
    "    const uint thi0 = r_thi[qr_id];\n"
    "    uint mask = 0u;\n"
    "    for (uint c = c_lo; c < c_hi; c++) {\n"
    "        float v = apply_metric(sc[c * sc_ld + lr], qn, (K_METRIC != 0u) ? dn_tg[c] : 0.0f);\n"
    "        bool tie = (v == th && (nb + c) < thi0);\n"
    "        if (hcnt < K || tie || (is_min ? (v < th) : (v > th))) mask |= (1u << (c - c_lo));\n"
    "    }\n"
    "    uint m_any = mask | simd_shuffle_xor(mask, 1u);\n"
    "    m_any |= simd_shuffle_xor(m_any, 2u);\n"
    "    if (m_any == 0u) return;\n"
    "    uint m0_b = mask;\n"
    "    uint m1_b = simd_shuffle_xor(mask, 1u);\n"
    "    uint m2_b = simd_shuffle_xor(mask, 2u);\n"
    "    uint m3_b = simd_shuffle_xor(mask, 3u);\n"
    "    if (sub4 == 0u) {\n"
    "        uint thi = r_thi[qr_id];\n"
    "        device float *my_hs = part_s + ((ulong)(m0 + qr_id) * parts + pid) * K;\n"
    "        device uint  *my_hi = part_i + ((ulong)(m0 + qr_id) * parts + pid) * K;\n"
    "        uint masks[4] = {m0_b, m1_b, m2_b, m3_b};\n"
    "        for (uint q4 = 0u; q4 < 4u; q4++) {\n"
    "            uint mm = masks[q4];\n"
    "            while (mm != 0u) {\n"
    "                uint b = ctz(mm); mm &= (mm - 1u); uint c = q4 * 16u + b;\n"
    "                float v = apply_metric(sc[c * sc_ld + lr], qn, (K_METRIC != 0u) ? dn_tg[c] : 0.0f);\n"
    "                dev_bheap_push(my_hs, my_hi, K, th, thi, hcnt, v, nb + c, is_min);\n"
    "            }\n"
    "        }\n"
    "        r_th[qr_id] = th; r_thi[qr_id] = thi; r_cnt[qr_id] = hcnt;\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void scan_band_8tpr(\n"
    "    const threadgroup float *sc, uint sc_ld, const threadgroup float *dn_tg,\n"
    "    uint m0, uint m_total, uint nb, uint vc,\n"
    "    const device float *q_norms, device float *part_s, device uint *part_i,\n"
    "    uint parts, uint pid, uint K,\n"
    "    threadgroup float *r_th, threadgroup uint *r_thi, threadgroup uint *r_cnt,\n"
    "    ushort tid) {\n"
    "    const bool is_min = (K_METRIC == 2u);\n"
    "    const uint lr = tid >> 3, sub8 = tid & 7u;\n"
    "    if (m0 + lr >= m_total) return;\n"
    "    const float qn = (K_METRIC != 0u) ? q_norms[m0 + lr] : 0.0f;\n"
    "    float th = r_th[lr];\n"
    "    uint hcnt = r_cnt[lr];\n"
    "    const uint c_lo = sub8 * 8u, c_hi = min(c_lo + 8u, vc);\n"
    "    const uint thi0 = r_thi[lr];\n"
    "    uint mask = 0u;\n"
    "    for (uint c = c_lo; c < c_hi; c++) {\n"
    "        float v = apply_metric(sc[c * sc_ld + lr], qn, (K_METRIC != 0u) ? dn_tg[c] : 0.0f);\n"
    "        bool tie = (v == th && (nb + c) < thi0);\n"
    "        if (hcnt < K || tie || (is_min ? (v < th) : (v > th))) mask |= (1u << (c - c_lo));\n"
    "    }\n"
    "    uint m_any = mask | simd_shuffle_xor(mask, 1u);\n"
    "    m_any |= simd_shuffle_xor(m_any, 2u);\n"
    "    m_any |= simd_shuffle_xor(m_any, 4u);\n"
    "    if (m_any == 0u) return;\n"
    "    uint m0_b = mask;\n"
    "    uint m1_b = simd_shuffle_xor(mask, 1u);\n"
    "    uint m2_b = simd_shuffle_xor(mask, 2u);\n"
    "    uint m3_b = simd_shuffle_xor(mask, 3u);\n"
    "    uint m4_b = simd_shuffle_xor(mask, 4u);\n"
    "    uint m5_b = simd_shuffle_xor(mask, 5u);\n"
    "    uint m6_b = simd_shuffle_xor(mask, 6u);\n"
    "    uint m7_b = simd_shuffle_xor(mask, 7u);\n"
    "    if (sub8 == 0u) {\n"
    "        uint thi = r_thi[lr];\n"
    "        device float *my_hs = part_s + ((ulong)(m0 + lr) * parts + pid) * K;\n"
    "        device uint  *my_hi = part_i + ((ulong)(m0 + lr) * parts + pid) * K;\n"
    "        uint masks[8] = {m0_b, m1_b, m2_b, m3_b, m4_b, m5_b, m6_b, m7_b};\n"
    "        for (uint q8 = 0u; q8 < 8u; q8++) {\n"
    "            uint mm = masks[q8];\n"
    "            while (mm != 0u) {\n"
    "                uint b = ctz(mm); mm &= (mm - 1u); uint c = q8 * 8u + b;\n"
    "                float v = apply_metric(sc[c * sc_ld + lr], qn, (K_METRIC != 0u) ? dn_tg[c] : 0.0f);\n"
    "                dev_bheap_push(my_hs, my_hi, K, th, thi, hcnt, v, nb + c, is_min);\n"
    "            }\n"
    "        }\n"
    "        r_th[lr] = th; r_thi[lr] = thi; r_cnt[lr] = hcnt;\n"
    "    }\n"
    "}\n"
    "\n"
    "// 4. Register-pipelined 2-stage 64x64x16 FP16 S^T = D * Q_T (10.5 KiB smem, <= 64 regs/th)\n"
    "#define MMA_F16_64(ds, qs) \\\n"
    "    do { \\\n"
    "        simdgroup_matrix<half, 8, 8> a0, a1, a2, a3, b0, b1; \\\n"
    "        simdgroup_load(a0, (ds) + 0u * 24u, 24u); simdgroup_load(a1, (ds) + 8u * 24u, 24u); \\\n"
    "        simdgroup_load(a2, (ds) + 16u * 24u, 24u); simdgroup_load(a3, (ds) + 24u * 24u, 24u); \\\n"
    "        simdgroup_load(b0, (qs) + 0u, 72u); simdgroup_load(b1, (qs) + 8u, 72u); \\\n"
    "        simdgroup_multiply_accumulate(c0_0, a0, b0, c0_0); simdgroup_multiply_accumulate(c1_0, a1, b0, c1_0); \\\n"
    "        simdgroup_multiply_accumulate(c2_0, a2, b0, c2_0); simdgroup_multiply_accumulate(c3_0, a3, b0, c3_0); \\\n"
    "        simdgroup_load(b0, (qs) + 16u, 72u); \\\n"
    "        simdgroup_multiply_accumulate(c0_1, a0, b1, c0_1); simdgroup_multiply_accumulate(c1_1, a1, b1, c1_1); \\\n"
    "        simdgroup_multiply_accumulate(c2_1, a2, b1, c2_1); simdgroup_multiply_accumulate(c3_1, a3, b1, c3_1); \\\n"
    "        simdgroup_load(b1, (qs) + 24u, 72u); \\\n"
    "        simdgroup_multiply_accumulate(c0_2, a0, b0, c0_2); simdgroup_multiply_accumulate(c1_2, a1, b0, c1_2); \\\n"
    "        simdgroup_multiply_accumulate(c2_2, a2, b0, c2_2); simdgroup_multiply_accumulate(c3_2, a3, b0, c3_2); \\\n"
    "        simdgroup_multiply_accumulate(c0_3, a0, b1, c0_3); simdgroup_load(a0, (ds) + 0u * 24u + 8u, 24u); \\\n"
    "        simdgroup_multiply_accumulate(c1_3, a1, b1, c1_3); simdgroup_load(a1, (ds) + 8u * 24u + 8u, 24u); \\\n"
    "        simdgroup_multiply_accumulate(c2_3, a2, b1, c2_3); simdgroup_load(a2, (ds) + 16u * 24u + 8u, 24u); \\\n"
    "        simdgroup_multiply_accumulate(c3_3, a3, b1, c3_3); simdgroup_load(a3, (ds) + 24u * 24u + 8u, 24u); \\\n"
    "        simdgroup_load(b0, (qs) + 8u * 72u, 72u); simdgroup_load(b1, (qs) + 8u * 72u + 8u, 72u); \\\n"
    "        simdgroup_multiply_accumulate(c0_0, a0, b0, c0_0); simdgroup_multiply_accumulate(c1_0, a1, b0, c1_0); \\\n"
    "        simdgroup_multiply_accumulate(c2_0, a2, b0, c2_0); simdgroup_multiply_accumulate(c3_0, a3, b0, c3_0); \\\n"
    "        simdgroup_load(b0, (qs) + 8u * 72u + 16u, 72u); \\\n"
    "        simdgroup_multiply_accumulate(c0_1, a0, b1, c0_1); simdgroup_multiply_accumulate(c1_1, a1, b1, c1_1); \\\n"
    "        simdgroup_multiply_accumulate(c2_1, a2, b1, c2_1); simdgroup_multiply_accumulate(c3_1, a3, b1, c3_1); \\\n"
    "        simdgroup_load(b1, (qs) + 8u * 72u + 24u, 72u); \\\n"
    "        simdgroup_multiply_accumulate(c0_2, a0, b0, c0_2); simdgroup_multiply_accumulate(c1_2, a1, b0, c1_2); \\\n"
    "        simdgroup_multiply_accumulate(c2_2, a2, b0, c2_2); simdgroup_multiply_accumulate(c3_2, a3, b0, c3_2); \\\n"
    "        simdgroup_multiply_accumulate(c0_3, a0, b1, c0_3); simdgroup_multiply_accumulate(c1_3, a1, b1, c1_3); \\\n"
    "        simdgroup_multiply_accumulate(c2_3, a2, b1, c2_3); simdgroup_multiply_accumulate(c3_3, a3, b1, c3_3); \\\n"
    "    } while (0)\n"
    "\n"
    "kernel void fused_64x64_f16(\n"
    "    device const half *QT [[buffer(0)]], device const half *DB [[buffer(1)]],\n"
    "    device const float *q_norms [[buffer(2)]], device const float *db_norms [[buffer(3)]],\n"
    "    device float *part_s [[buffer(4)]], device uint *part_i [[buffer(5)]],\n"
    "    constant KnnParams &P [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    const uint mt = tgid.x, pid = tgid.y, m0 = mt * 64u, K = P.topk;\n"
    "    const bool is_min = (K_METRIC == 2u);\n"
    "    const float worst = is_min ? INFINITY : -INFINITY;\n"
    "    const uint n0 = P.n_start + uint(((ulong)pid * (ulong)P.n_count) / (ulong)P.parts);\n"
    "    const uint n1 = P.n_start + uint(((ulong)(pid + 1u) * (ulong)P.n_count) / (ulong)P.parts);\n"
    "    threadgroup float r_th[64];\n"
    "    threadgroup uint  r_thi[64];\n"
    "    threadgroup uint  r_cnt[64];\n"
    "    threadgroup float dn_tg[64];\n"
    "    if (tid < 64u) { r_th[tid] = worst; r_thi[tid] = 0xFFFFFFFFu; r_cnt[tid] = 0u; }\n"
    "    constexpr uint LDD = 24u, LDQ = 72u;\n"
    "    constexpr uint STAGE_D = 64u * LDD, STAGE_Q = 16u * LDQ, STAGE = STAGE_D + STAGE_Q;\n"
    "    threadgroup float4 smem_raw[672];\n"
    "    threadgroup half *stage = (threadgroup half *)smem_raw;\n"
    "    threadgroup float *sc = (threadgroup float *)smem_raw;\n"
    "    device const half *qt_base = QT + (ulong)mt * P.d_pad * 64u;\n"
    "    const uint sg_d = (sg >> 1) * 32u, sg_q = (sg & 1u) * 32u;\n"
    "    const uint dr = tid >> 1, dc = (tid & 1u) << 3;\n"
    "    const uint qr = tid >> 3, qc = (tid & 7u) << 3;\n"
    "    const uint doff = dr * LDD + dc, qoff = STAGE_D + qr * LDQ + qc;\n"
    "    device const half *qt_ptr = qt_base + (ulong)qr * 64u + qc;\n"
    "    for (uint nb = n0; nb < n1; nb += 64u) {\n"
    "        const uint vc = min(64u, n1 - nb);\n"
    "        simdgroup_matrix<float, 8, 8> c0_0(0.0f), c0_1(0.0f), c0_2(0.0f), c0_3(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> c1_0(0.0f), c1_1(0.0f), c1_2(0.0f), c1_3(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> c2_0(0.0f), c2_1(0.0f), c2_2(0.0f), c2_3(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> c3_0(0.0f), c3_1(0.0f), c3_2(0.0f), c3_3(0.0f);\n"
    "        if (K_FAST) {\n"
    "            const uint row_idx = min(nb + dr, n1 - 1u);\n"
    "            device const half *db_ptr = DB + (ulong)row_idx * P.d + dc;\n"
    "            vec<half, 8> rd = *(device const vec<half, 8> *)db_ptr;\n"
    "            vec<half, 8> rq = *(device const vec<half, 8> *)qt_ptr;\n"
    "            *(threadgroup vec<half, 8> *)(stage + doff) = rd;\n"
    "            *(threadgroup vec<half, 8> *)(stage + qoff) = rq;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint cur = 0u;\n"
    "            const uint nsteps = P.d_pad >> 4;\n"
    "            for (uint st = 0u; st + 1u < nsteps; st++) {\n"
    "                const uint kn = (st + 1u) << 4;\n"
    "                rd = *(device const vec<half, 8> *)(db_ptr + kn);\n"
    "                rq = *(device const vec<half, 8> *)(qt_ptr + (ulong)kn * 64u);\n"
    "                threadgroup const half *ds = stage + cur * STAGE + sg_d * LDD;\n"
    "                threadgroup const half *qs = stage + cur * STAGE + STAGE_D + sg_q;\n"
    "                MMA_F16_64(ds, qs);\n"
    "                cur ^= 1u;\n"
    "                *(threadgroup vec<half, 8> *)(stage + cur * STAGE + doff) = rd;\n"
    "                *(threadgroup vec<half, 8> *)(stage + cur * STAGE + qoff) = rq;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            threadgroup const half *ds = stage + cur * STAGE + sg_d * LDD;\n"
    "            threadgroup const half *qs = stage + cur * STAGE + STAGE_D + sg_q;\n"
    "            MMA_F16_64(ds, qs);\n"
    "        } else {\n"
    "            device const half *db_tile = DB + (ulong)nb * P.d;\n"
    "            for (uint kk = 0u; kk < P.d_pad; kk += 16u) {\n"
    "                for (uint u = 0u; u < 8u; u++) {\n"
    "                    uint col = kk + dc + u;\n"
    "                    stage[doff + u] = (dr < vc && col < P.d) ? db_tile[(ulong)dr * P.d + col] : half(0.0h);\n"
    "                }\n"
    "                *(threadgroup vec<half, 8> *)(stage + qoff) = *(device const vec<half, 8> *)(qt_ptr + (ulong)kk * 64u);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                MMA_F16_64(stage + sg_d * LDD, stage + STAGE_D + sg_q);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        if (K_METRIC != 0u && tid < 64u) dn_tg[tid] = (tid < vc) ? db_norms[nb + tid] : 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint half_q = 0u; half_q < 2u; half_q++) {\n"
    "            if ((sg & 1u) == half_q) {\n"
    "                simdgroup_store(c0_0, sc + (sg_d + 0u) * 33u + 0u, 33u); simdgroup_store(c0_1, sc + (sg_d + 0u) * 33u + 8u, 33u);\n"
    "                simdgroup_store(c0_2, sc + (sg_d + 0u) * 33u + 16u, 33u); simdgroup_store(c0_3, sc + (sg_d + 0u) * 33u + 24u, 33u);\n"
    "                simdgroup_store(c1_0, sc + (sg_d + 8u) * 33u + 0u, 33u); simdgroup_store(c1_1, sc + (sg_d + 8u) * 33u + 8u, 33u);\n"
    "                simdgroup_store(c1_2, sc + (sg_d + 8u) * 33u + 16u, 33u); simdgroup_store(c1_3, sc + (sg_d + 8u) * 33u + 24u, 33u);\n"
    "                simdgroup_store(c2_0, sc + (sg_d + 16u) * 33u + 0u, 33u); simdgroup_store(c2_1, sc + (sg_d + 16u) * 33u + 8u, 33u);\n"
    "                simdgroup_store(c2_2, sc + (sg_d + 16u) * 33u + 16u, 33u); simdgroup_store(c2_3, sc + (sg_d + 16u) * 33u + 24u, 33u);\n"
    "                simdgroup_store(c3_0, sc + (sg_d + 24u) * 33u + 0u, 33u); simdgroup_store(c3_1, sc + (sg_d + 24u) * 33u + 8u, 33u);\n"
    "                simdgroup_store(c3_2, sc + (sg_d + 24u) * 33u + 16u, 33u); simdgroup_store(c3_3, sc + (sg_d + 24u) * 33u + 24u, 33u);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            scan_band_4tpr(sc, 33u, dn_tg, half_q * 32u, m0, P.m, nb, vc, q_norms,\n"
    "                           part_s, part_i, P.parts, pid, K, r_th, r_thi, r_cnt, tid);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    if (tid < 64u && m0 + tid < P.m && r_cnt[tid] < K) {\n"
    "        device float *my_hs = part_s + ((ulong)(m0 + tid) * P.parts + pid) * K;\n"
    "        device uint  *my_hi = part_i + ((ulong)(m0 + tid) * P.parts + pid) * K;\n"
    "        for (uint u = r_cnt[tid]; u < K; u++) { my_hs[u] = worst; my_hi[u] = 0xFFFFFFFFu; }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 5. Register-pipelined 2-stage 64x64x8 FP32 S^T = D * Q_T (10.25 KiB smem, <= 64 regs/th)\n"
    "#define MMA_F32_64(ds, qs) \\\n"
    "    do { \\\n"
    "        simdgroup_matrix<float, 8, 8> a0, a1, a2, a3, b0, b1; \\\n"
    "        simdgroup_load(a0, (ds) + 0u * 12u, 12u); simdgroup_load(a1, (ds) + 8u * 12u, 12u); \\\n"
    "        simdgroup_load(a2, (ds) + 16u * 12u, 12u); simdgroup_load(a3, (ds) + 24u * 12u, 12u); \\\n"
    "        simdgroup_load(b0, (qs) + 0u, 68u); simdgroup_load(b1, (qs) + 8u, 68u); \\\n"
    "        simdgroup_multiply_accumulate(c0_0, a0, b0, c0_0); simdgroup_multiply_accumulate(c1_0, a1, b0, c1_0); \\\n"
    "        simdgroup_multiply_accumulate(c2_0, a2, b0, c2_0); simdgroup_multiply_accumulate(c3_0, a3, b0, c3_0); \\\n"
    "        simdgroup_load(b0, (qs) + 16u, 68u); \\\n"
    "        simdgroup_multiply_accumulate(c0_1, a0, b1, c0_1); simdgroup_multiply_accumulate(c1_1, a1, b1, c1_1); \\\n"
    "        simdgroup_multiply_accumulate(c2_1, a2, b1, c2_1); simdgroup_multiply_accumulate(c3_1, a3, b1, c3_1); \\\n"
    "        simdgroup_load(b1, (qs) + 24u, 68u); \\\n"
    "        simdgroup_multiply_accumulate(c0_2, a0, b0, c0_2); simdgroup_multiply_accumulate(c1_2, a1, b0, c1_2); \\\n"
    "        simdgroup_multiply_accumulate(c2_2, a2, b0, c2_2); simdgroup_multiply_accumulate(c3_2, a3, b0, c3_2); \\\n"
    "        simdgroup_multiply_accumulate(c0_3, a0, b1, c0_3); simdgroup_multiply_accumulate(c1_3, a1, b1, c1_3); \\\n"
    "        simdgroup_multiply_accumulate(c2_3, a2, b1, c2_3); simdgroup_multiply_accumulate(c3_3, a3, b1, c3_3); \\\n"
    "    } while (0)\n"
    "\n"
    "kernel void fused_64x64_f32(\n"
    "    device const float *QT [[buffer(0)]], device const float *DB [[buffer(1)]],\n"
    "    device const float *q_norms [[buffer(2)]], device const float *db_norms [[buffer(3)]],\n"
    "    device float *part_s [[buffer(4)]], device uint *part_i [[buffer(5)]],\n"
    "    constant KnnParams &P [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    const uint mt = tgid.x, pid = tgid.y, m0 = mt * 64u, K = P.topk;\n"
    "    const bool is_min = (K_METRIC == 2u);\n"
    "    const float worst = is_min ? INFINITY : -INFINITY;\n"
    "    const uint n0 = P.n_start + uint(((ulong)pid * (ulong)P.n_count) / (ulong)P.parts);\n"
    "    const uint n1 = P.n_start + uint(((ulong)(pid + 1u) * (ulong)P.n_count) / (ulong)P.parts);\n"
    "    threadgroup float r_th[64];\n"
    "    threadgroup uint  r_thi[64];\n"
    "    threadgroup uint  r_cnt[64];\n"
    "    threadgroup float dn_tg[64];\n"
    "    if (tid < 64u) { r_th[tid] = worst; r_thi[tid] = 0xFFFFFFFFu; r_cnt[tid] = 0u; }\n"
    "    constexpr uint LDD = 12u, LDQ = 68u;\n"
    "    constexpr uint STAGE_D = 64u * LDD, STAGE_Q = 8u * LDQ, STAGE = STAGE_D + STAGE_Q;\n"
    "    threadgroup float4 smem_raw[656];\n"
    "    threadgroup float *stage = (threadgroup float *)smem_raw;\n"
    "    threadgroup float *sc = (threadgroup float *)smem_raw;\n"
    "    device const float *qt_base = QT + (ulong)mt * P.d_pad * 64u;\n"
    "    const uint sg_d = (sg >> 1) * 32u, sg_q = (sg & 1u) * 32u;\n"
    "    const uint dr = tid >> 1, dc = (tid & 1u) << 2;\n"
    "    const uint qr = tid >> 4, qc = (tid & 15u) << 2;\n"
    "    const uint doff = dr * LDD + dc, qoff = STAGE_D + qr * LDQ + qc;\n"
    "    device const float *qt_ptr = qt_base + (ulong)qr * 64u + qc;\n"
    "    for (uint nb = n0; nb < n1; nb += 64u) {\n"
    "        const uint vc = min(64u, n1 - nb);\n"
    "        simdgroup_matrix<float, 8, 8> c0_0(0.0f), c0_1(0.0f), c0_2(0.0f), c0_3(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> c1_0(0.0f), c1_1(0.0f), c1_2(0.0f), c1_3(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> c2_0(0.0f), c2_1(0.0f), c2_2(0.0f), c2_3(0.0f);\n"
    "        simdgroup_matrix<float, 8, 8> c3_0(0.0f), c3_1(0.0f), c3_2(0.0f), c3_3(0.0f);\n"
    "        if (K_FAST) {\n"
    "            const uint row_idx = min(nb + dr, n1 - 1u);\n"
    "            device const float *db_ptr = DB + (ulong)row_idx * P.d + dc;\n"
    "            float4 rd = *(device const float4 *)db_ptr;\n"
    "            float4 rq = *(device const float4 *)qt_ptr;\n"
    "            *(threadgroup float4 *)(stage + doff) = rd;\n"
    "            *(threadgroup float4 *)(stage + qoff) = rq;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint cur = 0u;\n"
    "            const uint nsteps = P.d_pad >> 3;\n"
    "            for (uint st = 0u; st + 1u < nsteps; st++) {\n"
    "                const uint kn = (st + 1u) << 3;\n"
    "                rd = *(device const float4 *)(db_ptr + kn);\n"
    "                rq = *(device const float4 *)(qt_ptr + (ulong)kn * 64u);\n"
    "                threadgroup const float *ds = stage + cur * STAGE + sg_d * LDD;\n"
    "                threadgroup const float *qs = stage + cur * STAGE + STAGE_D + sg_q;\n"
    "                MMA_F32_64(ds, qs);\n"
    "                cur ^= 1u;\n"
    "                *(threadgroup float4 *)(stage + cur * STAGE + doff) = rd;\n"
    "                *(threadgroup float4 *)(stage + cur * STAGE + qoff) = rq;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            threadgroup const float *ds = stage + cur * STAGE + sg_d * LDD;\n"
    "            threadgroup const float *qs = stage + cur * STAGE + STAGE_D + sg_q;\n"
    "            MMA_F32_64(ds, qs);\n"
    "        } else {\n"
    "            device const float *db_tile = DB + (ulong)nb * P.d;\n"
    "            for (uint kk = 0u; kk < P.d_pad; kk += 8u) {\n"
    "                for (uint u = 0u; u < 4u; u++) {\n"
    "                    uint col = kk + dc + u;\n"
    "                    stage[doff + u] = (dr < vc && col < P.d) ? db_tile[(ulong)dr * P.d + col] : 0.0f;\n"
    "                }\n"
    "                *(threadgroup float4 *)(stage + qoff) = *(device const float4 *)(qt_ptr + (ulong)kk * 64u);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                MMA_F32_64(stage + sg_d * LDD, stage + STAGE_D + sg_q);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        if (K_METRIC != 0u && tid < 64u) dn_tg[tid] = (tid < vc) ? db_norms[nb + tid] : 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint half_q = 0u; half_q < 2u; half_q++) {\n"
    "            if ((sg & 1u) == half_q) {\n"
    "                simdgroup_store(c0_0, sc + (sg_d + 0u) * 33u + 0u, 33u); simdgroup_store(c0_1, sc + (sg_d + 0u) * 33u + 8u, 33u);\n"
    "                simdgroup_store(c0_2, sc + (sg_d + 0u) * 33u + 16u, 33u); simdgroup_store(c0_3, sc + (sg_d + 0u) * 33u + 24u, 33u);\n"
    "                simdgroup_store(c1_0, sc + (sg_d + 8u) * 33u + 0u, 33u); simdgroup_store(c1_1, sc + (sg_d + 8u) * 33u + 8u, 33u);\n"
    "                simdgroup_store(c1_2, sc + (sg_d + 8u) * 33u + 16u, 33u); simdgroup_store(c1_3, sc + (sg_d + 8u) * 33u + 24u, 33u);\n"
    "                simdgroup_store(c2_0, sc + (sg_d + 16u) * 33u + 0u, 33u); simdgroup_store(c2_1, sc + (sg_d + 16u) * 33u + 8u, 33u);\n"
    "                simdgroup_store(c2_2, sc + (sg_d + 16u) * 33u + 16u, 33u); simdgroup_store(c2_3, sc + (sg_d + 16u) * 33u + 24u, 33u);\n"
    "                simdgroup_store(c3_0, sc + (sg_d + 24u) * 33u + 0u, 33u); simdgroup_store(c3_1, sc + (sg_d + 24u) * 33u + 8u, 33u);\n"
    "                simdgroup_store(c3_2, sc + (sg_d + 24u) * 33u + 16u, 33u); simdgroup_store(c3_3, sc + (sg_d + 24u) * 33u + 24u, 33u);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            scan_band_4tpr(sc, 33u, dn_tg, half_q * 32u, m0, P.m, nb, vc, q_norms,\n"
    "                           part_s, part_i, P.parts, pid, K, r_th, r_thi, r_cnt, tid);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    if (tid < 64u && m0 + tid < P.m && r_cnt[tid] < K) {\n"
    "        device float *my_hs = part_s + ((ulong)(m0 + tid) * P.parts + pid) * K;\n"
    "        device uint  *my_hi = part_i + ((ulong)(m0 + tid) * P.parts + pid) * K;\n"
    "        for (uint u = r_cnt[tid]; u < K; u++) { my_hs[u] = worst; my_hi[u] = 0xFFFFFFFFu; }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 6. Register-pipelined 128-thread (4-sg) 16x64 FP16 & FP32 kernels (M = 5..32)\n"
    "#define MMA_F16_16(ds, qs) \\\n"
    "    do { \\\n"
    "        simdgroup_matrix<half, 8, 8> a0, a1, b0, b1; \\\n"
    "        simdgroup_load(a0, (ds) + 0u * 24u, 24u); simdgroup_load(a1, (ds) + 8u * 24u, 24u); \\\n"
    "        simdgroup_load(b0, (qs) + 0u, 24u); simdgroup_load(b1, (qs) + 8u, 24u); \\\n"
    "        simdgroup_multiply_accumulate(c0_0, a0, b0, c0_0); simdgroup_multiply_accumulate(c1_0, a1, b0, c1_0); \\\n"
    "        simdgroup_multiply_accumulate(c0_1, a0, b1, c0_1); simdgroup_multiply_accumulate(c1_1, a1, b1, c1_1); \\\n"
    "        simdgroup_load(a0, (ds) + 0u * 24u + 8u, 24u); simdgroup_load(a1, (ds) + 8u * 24u + 8u, 24u); \\\n"
    "        simdgroup_load(b0, (qs) + 8u * 24u + 0u, 24u); simdgroup_load(b1, (qs) + 8u * 24u + 8u, 24u); \\\n"
    "        simdgroup_multiply_accumulate(c0_0, a0, b0, c0_0); simdgroup_multiply_accumulate(c1_0, a1, b0, c1_0); \\\n"
    "        simdgroup_multiply_accumulate(c0_1, a0, b1, c0_1); simdgroup_multiply_accumulate(c1_1, a1, b1, c1_1); \\\n"
    "    } while (0)\n"
    "\n"
    "kernel void fused_16x64_f16(\n"
    "    device const half *QT [[buffer(0)]], device const half *DB [[buffer(1)]],\n"
    "    device const float *q_norms [[buffer(2)]], device const float *db_norms [[buffer(3)]],\n"
    "    device float *part_s [[buffer(4)]], device uint *part_i [[buffer(5)]],\n"
    "    constant KnnParams &P [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    const uint mt = tgid.x, pid = tgid.y, m0 = mt * 16u, K = P.topk;\n"
    "    const bool is_min = (K_METRIC == 2u);\n"
    "    const float worst = is_min ? INFINITY : -INFINITY;\n"
    "    const uint n0 = P.n_start + uint(((ulong)pid * (ulong)P.n_count) / (ulong)P.parts);\n"
    "    const uint n1 = P.n_start + uint(((ulong)(pid + 1u) * (ulong)P.n_count) / (ulong)P.parts);\n"
    "    threadgroup float r_th[16];\n"
    "    threadgroup uint  r_thi[16];\n"
    "    threadgroup uint  r_cnt[16];\n"
    "    threadgroup float dn_tg[64];\n"
    "    if (tid < 16u) { r_th[tid] = worst; r_thi[tid] = 0xFFFFFFFFu; r_cnt[tid] = 0u; }\n"
    "    constexpr uint LDD = 24u, LDQ = 24u;\n"
    "    constexpr uint STAGE_D = 64u * LDD, STAGE_Q = 16u * LDQ, STAGE = STAGE_D + STAGE_Q;\n"
    "    threadgroup float4 smem_raw[480];\n"
    "    threadgroup half *stage = (threadgroup half *)smem_raw;\n"
    "    threadgroup float *sc = (threadgroup float *)smem_raw;\n"
    "    device const half *qt_base = QT + (ulong)mt * P.d_pad * 16u;\n"
    "    const uint sg_d = sg * 16u;\n"
    "    const uint dr = tid >> 1, dc = (tid & 1u) << 3;\n"
    "    const uint qr = tid >> 1, qc = (tid & 1u) << 3;\n"
    "    const uint doff = dr * LDD + dc, qoff = STAGE_D + qr * LDQ + qc;\n"
    "    device const half *qt_ptr = qt_base + (ulong)qr * 16u + qc;\n"
    "    for (uint nb = n0; nb < n1; nb += 64u) {\n"
    "        const uint vc = min(64u, n1 - nb);\n"
    "        simdgroup_matrix<float, 8, 8> c0_0(0.0f), c0_1(0.0f), c1_0(0.0f), c1_1(0.0f);\n"
    "        if (K_FAST) {\n"
    "            const uint row_idx = min(nb + dr, n1 - 1u);\n"
    "            device const half *db_ptr = DB + (ulong)row_idx * P.d + dc;\n"
    "            vec<half, 8> rd = *(device const vec<half, 8> *)db_ptr;\n"
    "            *(threadgroup vec<half, 8> *)(stage + doff) = rd;\n"
    "            if (tid < 32u) *(threadgroup vec<half, 8> *)(stage + qoff) = *(device const vec<half, 8> *)qt_ptr;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint cur = 0u;\n"
    "            const uint nsteps = P.d_pad >> 4;\n"
    "            for (uint st = 0u; st + 1u < nsteps; st++) {\n"
    "                const uint kn = (st + 1u) << 4;\n"
    "                rd = *(device const vec<half, 8> *)(db_ptr + kn);\n"
    "                vec<half, 8> rq = (tid < 32u) ? *(device const vec<half, 8> *)(qt_ptr + (ulong)kn * 16u) : vec<half, 8>(0.0h);\n"
    "                MMA_F16_16(stage + cur * STAGE + sg_d * LDD, stage + cur * STAGE + STAGE_D);\n"
    "                cur ^= 1u;\n"
    "                *(threadgroup vec<half, 8> *)(stage + cur * STAGE + doff) = rd;\n"
    "                if (tid < 32u) *(threadgroup vec<half, 8> *)(stage + cur * STAGE + qoff) = rq;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            MMA_F16_16(stage + cur * STAGE + sg_d * LDD, stage + cur * STAGE + STAGE_D);\n"
    "        } else {\n"
    "            device const half *db_tile = DB + (ulong)nb * P.d;\n"
    "            for (uint kk = 0u; kk < P.d_pad; kk += 16u) {\n"
    "                for (uint u = 0u; u < 8u; u++) {\n"
    "                    uint col = kk + dc + u;\n"
    "                    stage[doff + u] = (dr < vc && col < P.d) ? db_tile[(ulong)dr * P.d + col] : half(0.0h);\n"
    "                }\n"
    "                if (tid < 32u) *(threadgroup vec<half, 8> *)(stage + qoff) = *(device const vec<half, 8> *)(qt_ptr + (ulong)kk * 16u);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                MMA_F16_16(stage + sg_d * LDD, stage + STAGE_D);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        if (K_METRIC != 0u && tid < 64u) dn_tg[tid] = (tid < vc) ? db_norms[nb + tid] : 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        simdgroup_store(c0_0, sc + (sg_d + 0u) * 17u + 0u, 17u);\n"
    "        simdgroup_store(c0_1, sc + (sg_d + 0u) * 17u + 8u, 17u);\n"
    "        simdgroup_store(c1_0, sc + (sg_d + 8u) * 17u + 0u, 17u);\n"
    "        simdgroup_store(c1_1, sc + (sg_d + 8u) * 17u + 8u, 17u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        scan_band_8tpr(sc, 17u, dn_tg, m0, P.m, nb, vc, q_norms,\n"
    "                       part_s, part_i, P.parts, pid, K, r_th, r_thi, r_cnt, tid);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid < 16u && m0 + tid < P.m && r_cnt[tid] < K) {\n"
    "        device float *my_hs = part_s + ((ulong)(m0 + tid) * P.parts + pid) * K;\n"
    "        device uint  *my_hi = part_i + ((ulong)(m0 + tid) * P.parts + pid) * K;\n"
    "        for (uint u = r_cnt[tid]; u < K; u++) { my_hs[u] = worst; my_hi[u] = 0xFFFFFFFFu; }\n"
    "    }\n"
    "}\n"
    "\n"
    "#define MMA_F32_16(ds, qs) \\\n"
    "    do { \\\n"
    "        simdgroup_matrix<float, 8, 8> a0, a1, b0, b1; \\\n"
    "        simdgroup_load(a0, (ds) + 0u * 12u, 12u); simdgroup_load(a1, (ds) + 8u * 12u, 12u); \\\n"
    "        simdgroup_load(b0, (qs) + 0u, 20u); simdgroup_load(b1, (qs) + 8u, 20u); \\\n"
    "        simdgroup_multiply_accumulate(c0_0, a0, b0, c0_0); simdgroup_multiply_accumulate(c1_0, a1, b0, c1_0); \\\n"
    "        simdgroup_multiply_accumulate(c0_1, a0, b1, c0_1); simdgroup_multiply_accumulate(c1_1, a1, b1, c1_1); \\\n"
    "    } while (0)\n"
    "\n"
    "kernel void fused_16x64_f32(\n"
    "    device const float *QT [[buffer(0)]], device const float *DB [[buffer(1)]],\n"
    "    device const float *q_norms [[buffer(2)]], device const float *db_norms [[buffer(3)]],\n"
    "    device float *part_s [[buffer(4)]], device uint *part_i [[buffer(5)]],\n"
    "    constant KnnParams &P [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    ushort tid [[thread_index_in_threadgroup]],\n"
    "    ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
    "    const uint mt = tgid.x, pid = tgid.y, m0 = mt * 16u, K = P.topk;\n"
    "    const bool is_min = (K_METRIC == 2u);\n"
    "    const float worst = is_min ? INFINITY : -INFINITY;\n"
    "    const uint n0 = P.n_start + uint(((ulong)pid * (ulong)P.n_count) / (ulong)P.parts);\n"
    "    const uint n1 = P.n_start + uint(((ulong)(pid + 1u) * (ulong)P.n_count) / (ulong)P.parts);\n"
    "    threadgroup float r_th[16];\n"
    "    threadgroup uint  r_thi[16];\n"
    "    threadgroup uint  r_cnt[16];\n"
    "    threadgroup float dn_tg[64];\n"
    "    if (tid < 16u) { r_th[tid] = worst; r_thi[tid] = 0xFFFFFFFFu; r_cnt[tid] = 0u; }\n"
    "    constexpr uint LDD = 12u, LDQ = 20u;\n"
    "    constexpr uint STAGE_D = 64u * LDD, STAGE_Q = 8u * LDQ, STAGE = STAGE_D + STAGE_Q;\n"
    "    threadgroup float4 smem_raw[464];\n"
    "    threadgroup float *stage = (threadgroup float *)smem_raw;\n"
    "    threadgroup float *sc = (threadgroup float *)smem_raw;\n"
    "    device const float *qt_base = QT + (ulong)mt * P.d_pad * 16u;\n"
    "    const uint sg_d = sg * 16u;\n"
    "    const uint dr = tid >> 1, dc = (tid & 1u) << 2;\n"
    "    const uint qr = tid >> 2, qc = (tid & 3u) << 2;\n"
    "    const uint doff = dr * LDD + dc, qoff = STAGE_D + qr * LDQ + qc;\n"
    "    device const float *qt_ptr = qt_base + (ulong)qr * 16u + qc;\n"
    "    for (uint nb = n0; nb < n1; nb += 64u) {\n"
    "        const uint vc = min(64u, n1 - nb);\n"
    "        simdgroup_matrix<float, 8, 8> c0_0(0.0f), c0_1(0.0f), c1_0(0.0f), c1_1(0.0f);\n"
    "        if (K_FAST) {\n"
    "            const uint row_idx = min(nb + dr, n1 - 1u);\n"
    "            device const float *db_ptr = DB + (ulong)row_idx * P.d + dc;\n"
    "            float4 rd = *(device const float4 *)db_ptr;\n"
    "            *(threadgroup float4 *)(stage + doff) = rd;\n"
    "            if (tid < 32u) *(threadgroup float4 *)(stage + qoff) = *(device const float4 *)qt_ptr;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint cur = 0u;\n"
    "            const uint nsteps = P.d_pad >> 3;\n"
    "            for (uint st = 0u; st + 1u < nsteps; st++) {\n"
    "                const uint kn = (st + 1u) << 3;\n"
    "                rd = *(device const float4 *)(db_ptr + kn);\n"
    "                float4 rq = (tid < 32u) ? *(device const float4 *)(qt_ptr + (ulong)kn * 16u) : float4(0.0f);\n"
    "                MMA_F32_16(stage + cur * STAGE + sg_d * LDD, stage + cur * STAGE + STAGE_D);\n"
    "                cur ^= 1u;\n"
    "                *(threadgroup float4 *)(stage + cur * STAGE + doff) = rd;\n"
    "                if (tid < 32u) *(threadgroup float4 *)(stage + cur * STAGE + qoff) = rq;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            MMA_F32_16(stage + cur * STAGE + sg_d * LDD, stage + cur * STAGE + STAGE_D);\n"
    "        } else {\n"
    "            device const float *db_tile = DB + (ulong)nb * P.d;\n"
    "            for (uint kk = 0u; kk < P.d_pad; kk += 8u) {\n"
    "                for (uint u = 0u; u < 4u; u++) {\n"
    "                    uint col = kk + dc + u;\n"
    "                    stage[doff + u] = (dr < vc && col < P.d) ? db_tile[(ulong)dr * P.d + col] : 0.0f;\n"
    "                }\n"
    "                if (tid < 32u) *(threadgroup float4 *)(stage + qoff) = *(device const float4 *)(qt_ptr + (ulong)kk * 16u);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                MMA_F32_16(stage + sg_d * LDD, stage + STAGE_D);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        if (K_METRIC != 0u && tid < 64u) dn_tg[tid] = (tid < vc) ? db_norms[nb + tid] : 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        simdgroup_store(c0_0, sc + (sg_d + 0u) * 17u + 0u, 17u);\n"
    "        simdgroup_store(c0_1, sc + (sg_d + 0u) * 17u + 8u, 17u);\n"
    "        simdgroup_store(c1_0, sc + (sg_d + 8u) * 17u + 0u, 17u);\n"
    "        simdgroup_store(c1_1, sc + (sg_d + 8u) * 17u + 8u, 17u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        scan_band_8tpr(sc, 17u, dn_tg, m0, P.m, nb, vc, q_norms,\n"
    "                       part_s, part_i, P.parts, pid, K, r_th, r_thi, r_cnt, tid);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid < 16u && m0 + tid < P.m && r_cnt[tid] < K) {\n"
    "        device float *my_hs = part_s + ((ulong)(m0 + tid) * P.parts + pid) * K;\n"
    "        device uint  *my_hi = part_i + ((ulong)(m0 + tid) * P.parts + pid) * K;\n"
    "        for (uint u = r_cnt[tid]; u < K; u++) { my_hs[u] = worst; my_hi[u] = 0xFFFFFFFFu; }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 7. Parallel 256-thread bitonic threshold-rejecting Stage-2 merge (K=1..128).\n"
    "kernel void merge_topk_par(\n"
    "    const device float *part_s [[buffer(0)]], const device uint *part_i [[buffer(1)]],\n"
    "    device float *out_s [[buffer(2)]], device uint *out_i [[buffer(3)]],\n"
    "    constant KnnParams &P [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float ks[256];\n"
    "    threadgroup uint ki[256];\n"
    "    threadgroup uint sg_any[8];\n"
    "    const uint r = tgid, k = P.topk, total = P.parts * k;\n"
    "    const bool is_min = (P.metric == 2u);\n"
    "    const float worst = is_min ? INFINITY : -INFINITY;\n"
    "    const device float *ps = part_s + (ulong)r * total;\n"
    "    const device uint *pi = part_i + (ulong)r * total;\n"
    "    ks[lid] = worst; ki[lid] = 0xFFFFFFFFu;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint base = 0u; base < total; base += 128u) {\n"
    "        float sv = worst; uint iv = 0xFFFFFFFFu; bool pass = false;\n"
    "        if (lid < 128u) {\n"
    "            uint pos = base + lid;\n"
    "            if (pos < total) {\n"
    "                iv = pi[pos];\n"
    "                if (iv != 0xFFFFFFFFu) {\n"
    "                    sv = canon_zero(ps[pos]);\n"
    "                    if (base == 0u || ki[k - 1u] == 0xFFFFFFFFu ||\n"
    "                        is_better(sv, iv, ks[k - 1u], ki[k - 1u], is_min)) pass = true;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        uint sga = simd_any(pass) ? 1u : 0u;\n"
    "        if (sgl == 0u) sg_any[sg] = sga;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        bool any_pass = ((sg_any[0] | sg_any[1] | sg_any[2] | sg_any[3]) != 0u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (!any_pass) continue;\n"
    "        if (lid < 128u) { ks[128u + lid] = sv; ki[128u + lid] = iv; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint sz = 2u; sz <= 256u; sz <<= 1u) {\n"
    "            for (uint st = sz >> 1u; st > 0u; st >>= 1u) {\n"
    "                uint partner = lid ^ st;\n"
    "                if (partner > lid) {\n"
    "                    float sa = ks[lid], sb = ks[partner];\n"
    "                    uint ia = ki[lid], ib = ki[partner];\n"
    "                    bool a_wins = (ia == 0xFFFFFFFFu) ? false : ((ib == 0xFFFFFFFFu) ? true : is_better(sa, ia, sb, ib, is_min));\n"
    "                    if (((lid & sz) == 0u) != a_wins) { ks[lid] = sb; ki[lid] = ib; ks[partner] = sa; ki[partner] = ia; }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (lid < k) { out_s[(ulong)r * k + lid] = canon_zero(ks[lid]); out_i[(ulong)r * k + lid] = ki[lid]; }\n"
    "}\n"
    "\n"
    "// 8. Single-CB exact direct-L2 winner refinement + automatic cancellation fallback.\n"
    "static inline void sort_k_128_tg(threadgroup float *rs, threadgroup uint *ri, uint k, uint lid) {\n"
    "    if (lid >= k && lid < 128u) { rs[lid] = INFINITY; ri[lid] = 0xFFFFFFFFu; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint sz = 2u; sz <= 128u; sz <<= 1u) {\n"
    "        for (uint st = sz >> 1u; st > 0u; st >>= 1u) {\n"
    "            uint partner = lid ^ st;\n"
    "            if (partner > lid) {\n"
    "                float sa = rs[lid], sb = rs[partner]; uint ia = ri[lid], ib = ri[partner];\n"
    "                bool a_wins = (ia == 0xFFFFFFFFu) ? false : ((ib == 0xFFFFFFFFu) ? true : is_better_min(sa, ia, sb, ib));\n"
    "                if (((lid & sz) == 0u) != a_wins) { rs[lid] = sb; ri[lid] = ib; rs[partner] = sa; ri[partner] = ia; }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void l2_refine_and_check_f16(\n"
    "    const device half *Q [[buffer(0)]], const device half *DB [[buffer(1)]],\n"
    "    const device float *q_norms [[buffer(2)]], device float *out_s [[buffer(3)]],\n"
    "    device uint *out_i [[buffer(4)]], device uint *fb_flags [[buffer(5)]],\n"
    "    constant KnnParams &P [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float rs[128]; threadgroup uint ri[128];\n"
    "    const uint r = tgid, k = P.topk, d = P.d;\n"
    "    const device half *qr = Q + (ulong)r * d;\n"
    "    for (uint u = sg; u < k; u += 4u) {\n"
    "        uint j = out_i[(ulong)r * k + u];\n"
    "        float acc = 0.0f;\n"
    "        const device half *dj = DB + (ulong)j * d;\n"
    "        for (uint t = sgl; t < d; t += 32u) { float df = float(qr[t]) - float(dj[t]); acc = fma(df, df, acc); }\n"
    "        acc = simd_sum(acc);\n"
    "        if (sgl == 0u) { rs[u] = acc > 0.0f ? acc : 0.0f; ri[u] = j; }\n"
    "    }\n"
    "    sort_k_128_tg(rs, ri, k, lid);\n"
    "    if (lid < k) { out_s[(ulong)r * k + lid] = rs[lid]; out_i[(ulong)r * k + lid] = ri[lid]; }\n"
    "    if (lid == 0u) {\n"
    "        float kth = rs[k - 1u]; uint ki_last = ri[k - 1u];\n"
    "        bool triv = (kth == 0.0f && ki_last == P.n_start + k - 1u);\n"
    "        float band = P.cancel_scale * (q_norms[r] + P.max_db_norm2 + 1e-6f);\n"
    "        fb_flags[r] = (!triv && P.n_count > k && kth <= band) ? 1u : 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void l2_refine_and_check_f32(\n"
    "    const device float *Q [[buffer(0)]], const device float *DB [[buffer(1)]],\n"
    "    const device float *q_norms [[buffer(2)]], device float *out_s [[buffer(3)]],\n"
    "    device uint *out_i [[buffer(4)]], device uint *fb_flags [[buffer(5)]],\n"
    "    constant KnnParams &P [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float rs[128]; threadgroup uint ri[128];\n"
    "    const uint r = tgid, k = P.topk, d = P.d;\n"
    "    const device float *qr = Q + (ulong)r * d;\n"
    "    for (uint u = sg; u < k; u += 4u) {\n"
    "        uint j = out_i[(ulong)r * k + u];\n"
    "        float acc = 0.0f;\n"
    "        const device float *dj = DB + (ulong)j * d;\n"
    "        for (uint t = sgl; t < d; t += 32u) { float df = qr[t] - dj[t]; acc = fma(df, df, acc); }\n"
    "        acc = simd_sum(acc);\n"
    "        if (sgl == 0u) { rs[u] = acc > 0.0f ? acc : 0.0f; ri[u] = j; }\n"
    "    }\n"
    "    sort_k_128_tg(rs, ri, k, lid);\n"
    "    if (lid < k) { out_s[(ulong)r * k + lid] = rs[lid]; out_i[(ulong)r * k + lid] = ri[lid]; }\n"
    "    if (lid == 0u) {\n"
    "        float kth = rs[k - 1u]; uint ki_last = ri[k - 1u];\n"
    "        bool triv = (kth == 0.0f && ki_last == P.n_start + k - 1u);\n"
    "        float band = P.cancel_scale * (q_norms[r] + P.max_db_norm2 + 1e-6f);\n"
    "        fb_flags[r] = (!triv && P.n_count > k && kth <= band) ? 1u : 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void l2_direct_fallback_f16(\n"
    "    const device half *Q [[buffer(0)]], const device half *DB [[buffer(1)]],\n"
    "    const device uint *fb_flags [[buffer(2)]], device float *out_s [[buffer(3)]],\n"
    "    device uint *out_i [[buffer(4)]], constant KnnParams &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint r = tgid;\n"
    "    if (fb_flags[r] == 0u) return;\n"
    "    threadgroup float hs[4][128]; threadgroup uint hi[4][128]; threadgroup uint hcnt[4];\n"
    "    threadgroup float ms[128]; threadgroup uint mi[128];\n"
    "    const uint k = P.topk, d = P.d;\n"
    "    const device half *qr = Q + (ulong)r * d;\n"
    "    float th_v = INFINITY; uint th_i = 0xFFFFFFFFu; uint cnt = 0u;\n"
    "    for (uint j = P.n_start + sg; j < P.n_start + P.n_count; j += 4u) {\n"
    "        const device half *dj = DB + (ulong)j * d;\n"
    "        float acc = 0.0f;\n"
    "        for (uint t = sgl; t < d; t += 32u) { float df = float(qr[t]) - float(dj[t]); acc = fma(df, df, acc); }\n"
    "        acc = simd_sum(acc);\n"
    "        if (sgl == 0u) tg_bheap_push(hs[sg], hi[sg], k, th_v, th_i, cnt, acc > 0.0f ? acc : 0.0f, j, true);\n"
    "    }\n"
    "    if (sgl == 0u) hcnt[sg] = cnt;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float m_th = INFINITY; uint m_ti = 0xFFFFFFFFu; uint m_c = 0u;\n"
    "        for (uint s = 0u; s < 4u; s++)\n"
    "            for (uint u = 0u; u < hcnt[s]; u++)\n"
    "                tg_bheap_push(ms, mi, k, m_th, m_ti, m_c, hs[s][u], hi[s][u], true);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    sort_k_128_tg(ms, mi, k, lid);\n"
    "    if (lid < k) { out_s[(ulong)r * k + lid] = ms[lid]; out_i[(ulong)r * k + lid] = mi[lid]; }\n"
    "}\n"
    "\n"
    "kernel void l2_direct_fallback_f32(\n"
    "    const device float *Q [[buffer(0)]], const device float *DB [[buffer(1)]],\n"
    "    const device uint *fb_flags [[buffer(2)]], device float *out_s [[buffer(3)]],\n"
    "    device uint *out_i [[buffer(4)]], constant KnnParams &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]], uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint r = tgid;\n"
    "    if (fb_flags[r] == 0u) return;\n"
    "    threadgroup float hs[4][128]; threadgroup uint hi[4][128]; threadgroup uint hcnt[4];\n"
    "    threadgroup float ms[128]; threadgroup uint mi[128];\n"
    "    const uint k = P.topk, d = P.d;\n"
    "    const device float *qr = Q + (ulong)r * d;\n"
    "    float th_v = INFINITY; uint th_i = 0xFFFFFFFFu; uint cnt = 0u;\n"
    "    for (uint j = P.n_start + sg; j < P.n_start + P.n_count; j += 4u) {\n"
    "        const device float *dj = DB + (ulong)j * d;\n"
    "        float acc = 0.0f;\n"
    "        for (uint t = sgl; t < d; t += 32u) { float df = qr[t] - dj[t]; acc = fma(df, df, acc); }\n"
    "        acc = simd_sum(acc);\n"
    "        if (sgl == 0u) tg_bheap_push(hs[sg], hi[sg], k, th_v, th_i, cnt, acc > 0.0f ? acc : 0.0f, j, true);\n"
    "    }\n"
    "    if (sgl == 0u) hcnt[sg] = cnt;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float m_th = INFINITY; uint m_ti = 0xFFFFFFFFu; uint m_c = 0u;\n"
    "        for (uint s = 0u; s < 4u; s++)\n"
    "            for (uint u = 0u; u < hcnt[s]; u++)\n"
    "                tg_bheap_push(ms, mi, k, m_th, m_ti, m_c, hs[s][u], hi[s][u], true);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    sort_k_128_tg(ms, mi, k, lid);\n"
    "    if (lid < k) { out_s[(ulong)r * k + lid] = ms[lid]; out_i[(ulong)r * k + lid] = mi[lid]; }\n"
    "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Function-Constant-Specialized Pipelines
// ---------------------------------------------------------------------------

typedef struct knn_gpu_cache {
    uint64_t registry_id;
    struct knn_gpu_cache *next;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pack_f16;
    id<MTLComputePipelineState> pack_f32;
    id<MTLComputePipelineState> stream_m14_f16[3];
    id<MTLComputePipelineState> stream_m14_f32[3];
    // [metric 0..2][fast 0..1]
    id<MTLComputePipelineState> fused_16x64_f16[3][2];
    id<MTLComputePipelineState> fused_16x64_f32[3][2];
    id<MTLComputePipelineState> fused_64x64_f16[3][2];
    id<MTLComputePipelineState> fused_64x64_f32[3][2];
    id<MTLComputePipelineState> merge_par;
    id<MTLComputePipelineState> l2_refine_f16;
    id<MTLComputePipelineState> l2_refine_f32;
    id<MTLComputePipelineState> l2_fallback_f16;
    id<MTLComputePipelineState> l2_fallback_f32;
} knn_gpu_cache;

static pthread_mutex_t g_knn_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static knn_gpu_cache *g_knn_cache_head = NULL;

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            MTLFunctionConstantValues *fcv,
                                            char *msg, size_t msg_sz)
{
    NSError *err = nil;
    id<MTLFunction> fn = fcv != nil
                             ? [lib newFunctionWithName:name
                                         constantValues:fcv
                                                  error:&err]
                             : [lib newFunctionWithName:name];
    if (fn == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "Metal KNN function missing from library");
        }
        return nil;
    }
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "Metal KNN pipeline creation failed");
        }
    }
    return pso;
}

static knn_gpu_cache *get_gpu_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    const uint64_t reg_id = dev.registryID;
    pthread_mutex_lock(&g_knn_cache_lock);
    for (knn_gpu_cache *c = g_knn_cache_head; c != NULL; c = c->next) {
        if (c->registry_id == reg_id) {
            pthread_mutex_unlock(&g_knn_cache_lock);
            return c;
        }
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:knn_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "Metal KNN library compilation failed");
        }
        pthread_mutex_unlock(&g_knn_cache_lock);
        return NULL;
    }

    knn_gpu_cache *node = calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory caching Metal KNN pipelines");
        pthread_mutex_unlock(&g_knn_cache_lock);
        return NULL;
    }
    node->registry_id = reg_id;
    node->lib = lib;
    node->pack_f16 = make_pso(dev, lib, @"pack_qt_norms_f16", nil, msg, msg_sz);
    node->pack_f32 = make_pso(dev, lib, @"pack_qt_norms_f32", nil, msg, msg_sz);
    node->merge_par = make_pso(dev, lib, @"merge_topk_par", nil, msg, msg_sz);
    node->l2_refine_f16 =
        make_pso(dev, lib, @"l2_refine_and_check_f16", nil, msg, msg_sz);
    node->l2_refine_f32 =
        make_pso(dev, lib, @"l2_refine_and_check_f32", nil, msg, msg_sz);
    node->l2_fallback_f16 =
        make_pso(dev, lib, @"l2_direct_fallback_f16", nil, msg, msg_sz);
    node->l2_fallback_f32 =
        make_pso(dev, lib, @"l2_direct_fallback_f32", nil, msg, msg_sz);

    int ok = (node->pack_f16 != nil && node->pack_f32 != nil &&
              node->merge_par != nil && node->l2_refine_f16 != nil &&
              node->l2_refine_f32 != nil && node->l2_fallback_f16 != nil &&
              node->l2_fallback_f32 != nil);

    for (uint32_t m = 0u; m < 3u && ok; m++) {
        MTLFunctionConstantValues *fcv_s =
            [[MTLFunctionConstantValues alloc] init];
        [fcv_s setConstantValue:&m type:MTLDataTypeUInt atIndex:0];
        node->stream_m14_f16[m] =
            make_pso(dev, lib, @"stream_m14_f16", fcv_s, msg, msg_sz);
        node->stream_m14_f32[m] =
            make_pso(dev, lib, @"stream_m14_f32", fcv_s, msg, msg_sz);
        if (node->stream_m14_f16[m] == nil || node->stream_m14_f32[m] == nil) {
            ok = 0;
            break;
        }
        for (int f = 0; f < 2 && ok; f++) {
            bool bf = (f != 0);
            MTLFunctionConstantValues *fcv =
                [[MTLFunctionConstantValues alloc] init];
            [fcv setConstantValue:&m type:MTLDataTypeUInt atIndex:0];
            [fcv setConstantValue:&bf type:MTLDataTypeBool atIndex:1];
            node->fused_16x64_f16[m][f] =
                make_pso(dev, lib, @"fused_16x64_f16", fcv, msg, msg_sz);
            node->fused_16x64_f32[m][f] =
                make_pso(dev, lib, @"fused_16x64_f32", fcv, msg, msg_sz);
            node->fused_64x64_f16[m][f] =
                make_pso(dev, lib, @"fused_64x64_f16", fcv, msg, msg_sz);
            node->fused_64x64_f32[m][f] =
                make_pso(dev, lib, @"fused_64x64_f32", fcv, msg, msg_sz);
            if (node->fused_16x64_f16[m][f] == nil ||
                node->fused_16x64_f32[m][f] == nil ||
                node->fused_64x64_f16[m][f] == nil ||
                node->fused_64x64_f32[m][f] == nil) {
                ok = 0;
            }
        }
    }

    if (!ok) {
        node->lib = nil;
        node->pack_f16 = nil;
        node->pack_f32 = nil;
        node->merge_par = nil;
        node->l2_refine_f16 = nil;
        node->l2_refine_f32 = nil;
        node->l2_fallback_f16 = nil;
        node->l2_fallback_f32 = nil;
        for (uint32_t m = 0u; m < 3u; m++) {
            node->stream_m14_f16[m] = nil;
            node->stream_m14_f32[m] = nil;
            for (int f = 0; f < 2; f++) {
                node->fused_16x64_f16[m][f] = nil;
                node->fused_16x64_f32[m][f] = nil;
                node->fused_64x64_f16[m][f] = nil;
                node->fused_64x64_f32[m][f] = nil;
            }
        }
        free(node);
        pthread_mutex_unlock(&g_knn_cache_lock);
        return NULL;
    }

    node->next = g_knn_cache_head;
    g_knn_cache_head = node;
    pthread_mutex_unlock(&g_knn_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Race-Free ARC Scratch Pool for Composable bm_gpu_knn_encode
// ---------------------------------------------------------------------------

@interface BmKnnScratch : NSObject
@property(nonatomic, strong) id<MTLBuffer> qtBuf;
@property(nonatomic, strong) id<MTLBuffer> qnBuf;
@property(nonatomic, strong) id<MTLBuffer> partSBuf;
@property(nonatomic, strong) id<MTLBuffer> partIBuf;
@property(nonatomic, strong) id<MTLBuffer> fbBuf;
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmKnnScratch
@end

@interface BmKnnScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmKnnScratch *> *_slots;
}
- (instancetype)init;
- (BmKnnScratch *)borrowForDevice:(id<MTLDevice>)dev
                          qtBytes:(size_t)qtBytes
                          qnBytes:(size_t)qnBytes
                        partBytes:(size_t)partBytes
                          fbBytes:(size_t)fbBytes;
- (void)recycle:(BmKnnScratch *)sc;
@end

@implementation BmKnnScratchPool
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

- (BmKnnScratch *)borrowForDevice:(id<MTLDevice>)dev
                          qtBytes:(size_t)qtBytes
                          qnBytes:(size_t)qnBytes
                        partBytes:(size_t)partBytes
                          fbBytes:(size_t)fbBytes
{
    BmKnnScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmKnnScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmKnnScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    const size_t min_qt = qtBytes > 0u ? qtBytes : 16u;
    const size_t min_qn = qnBytes > 0u ? qnBytes : 16u;
    const size_t min_pt = partBytes > 0u ? partBytes : 16u;
    const size_t min_fb = fbBytes > 0u ? fbBytes : 16u;

    if (sc.qtBuf == nil || sc.qtBuf.length < min_qt) {
        sc.qtBuf = [dev newBufferWithLength:min_qt
                                    options:MTLResourceStorageModePrivate];
    }
    if (sc.qnBuf == nil || sc.qnBuf.length < min_qn) {
        sc.qnBuf = [dev newBufferWithLength:min_qn
                                    options:MTLResourceStorageModePrivate];
    }
    if (sc.partSBuf == nil || sc.partSBuf.length < min_pt) {
        sc.partSBuf = [dev newBufferWithLength:min_pt
                                       options:MTLResourceStorageModePrivate];
    }
    if (sc.partIBuf == nil || sc.partIBuf.length < min_pt) {
        sc.partIBuf = [dev newBufferWithLength:min_pt
                                       options:MTLResourceStorageModePrivate];
    }
    if (sc.fbBuf == nil || sc.fbBuf.length < min_fb) {
        sc.fbBuf = [dev newBufferWithLength:min_fb
                                    options:MTLResourceStorageModePrivate];
    }
    if (sc.qtBuf == nil || sc.qnBuf == nil || sc.partSBuf == nil ||
        sc.partIBuf == nil || sc.fbBuf == nil) {
        return nil;
    }
    return sc;
}

- (void)recycle:(BmKnnScratch *)sc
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

// ---------------------------------------------------------------------------
// bm_gpu_knn Handle
// ---------------------------------------------------------------------------

struct bm_gpu_knn {
    bm_knn_desc desc;
    size_t elem_bytes;
    size_t db_bytes;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;

    id<MTLBuffer> db_buf;
    id<MTLBuffer> norms_buf;
    float *db_norms_host;
    float max_db_norm2;

    knn_gpu_cache *cache;
    int gpu_prepared;
    bm_cpu_knn *cpu_idx;

    BmKnnScratch *search_scratch;
    BmKnnScratchPool *encode_pool;

    id<MTLBuffer> hetero_gpu_s;
    id<MTLBuffer> hetero_gpu_i;
    float *hetero_cpu_s;
    uint32_t *hetero_cpu_i;
    size_t hetero_merge_cap;

    uint32_t hetero_last_m;
    uint32_t hetero_calls;
    double hetero_gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;

    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_knn *idx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + KNN_GPU_SPIN_TIMEOUT_NS;
    while (idx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * KNN_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = KNN_HETERO_RATE_WEIGHT * cur +
                (1.0 - KNN_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > KNN_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    const double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / KNN_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = KNN_HETERO_RATE_WEIGHT * cur +
                (1.0 - KNN_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static double hetero_default_frac(bm_knn_dtype dt)
{
    return dt == BM_KNN_F16 ? 0.70 : 0.65;
}

static void hetero_rebalance(bm_gpu_knn *idx, uint32_t m)
{
    if (idx->gpu_rate <= 0.0 || idx->cpu_rate <= 0.0) {
        return;
    }
    const double total_work =
        2.0 * (double)m * (double)idx->desc.db_count * (double)idx->desc.dim;
    const double oh = idx->gpu_launch_ns + idx->gpu_wake_ns;
    const double t_cpu_all = total_work / idx->cpu_rate;
    const double t_gpu_all = total_work / idx->gpu_rate;
    double f = (t_cpu_all - oh) / (t_gpu_all + t_cpu_all);
    if (f < KNN_HETERO_MIN_FRAC) {
        f = KNN_HETERO_MIN_FRAC;
    }
    if (f > KNN_HETERO_MAX_FRAC) {
        f = KNN_HETERO_MAX_FRAC;
    }
    if (fabs(f - idx->hetero_gpu_frac) >= KNN_HETERO_HYSTERESIS) {
        idx->hetero_gpu_frac = f;
    }
}

static uint32_t choose_gpu_parts(uint32_t m, uint32_t n_count, uint32_t bm)
{
    if (n_count == 0u) {
        return 1u;
    }
    uint32_t p;
    if (m <= 4u) {
        p = n_count / 256u;
        if (p > 256u) {
            p = 256u;
        }
    } else if (bm == 16u) {
        const uint32_t m_tiles = (m + 15u) / 16u;
        p = 256u / (m_tiles > 0u ? m_tiles : 1u);
        if (p < 64u) {
            p = 64u;
        }
        if (p > 256u) {
            p = 256u;
        }
        const uint32_t max_p = n_count / 64u;
        if (p > max_p) {
            p = max_p;
        }
    } else {
        const uint32_t m_tiles = (m + bm - 1u) / bm;
        p = 512u / (m_tiles > 0u ? m_tiles : 1u);
        if (p < 32u) {
            p = 32u;
        }
        if (p > 128u) {
            p = 128u;
        }
        const uint32_t max_p = n_count / 64u;
        if (p > max_p) {
            p = max_p;
        }
    }
    if (p < 1u) {
        p = 1u;
    }
    if (p > n_count) {
        p = n_count;
    }
    return p;
}

static void plan_gpu_tile(uint32_t m, bm_knn_dtype dt, uint32_t d,
                          uint32_t n_count, uint32_t *bm_out,
                          uint32_t *d_pad_out, uint32_t *parts_out)
{
    const uint32_t bk = dt == BM_KNN_F16 ? 16u : 8u;
    uint32_t bm = 0u;
    if (m >= 5u && m <= 32u) {
        bm = 16u;
    } else if (m >= 33u) {
        bm = 64u;
    }
    const uint32_t d_pad = ((d + bk - 1u) / bk) * bk;
    const uint32_t parts = choose_gpu_parts(m, n_count, bm);
    *bm_out = bm;
    *d_pad_out = d_pad;
    *parts_out = parts;
}

static bm_status ensure_search_scratch_locked(bm_gpu_knn *idx, size_t qt_bytes,
                                              size_t qn_bytes,
                                              size_t part_bytes,
                                              size_t fb_bytes)
{
    if (idx->search_scratch == nil) {
        idx->search_scratch = [[BmKnnScratch alloc] init];
    }
    BmKnnScratch *sc = idx->search_scratch;
    const size_t min_qt = qt_bytes > 0u ? qt_bytes : 16u;
    const size_t min_qn = qn_bytes > 0u ? qn_bytes : 16u;
    const size_t min_pt = part_bytes > 0u ? part_bytes : 16u;
    const size_t min_fb = fb_bytes > 0u ? fb_bytes : 16u;
    if (sc.qtBuf == nil || sc.qtBuf.length < min_qt) {
        sc.qtBuf = [idx->dev newBufferWithLength:min_qt
                                         options:MTLResourceStorageModePrivate];
    }
    if (sc.qnBuf == nil || sc.qnBuf.length < min_qn) {
        sc.qnBuf = [idx->dev newBufferWithLength:min_qn
                                         options:MTLResourceStorageModePrivate];
    }
    if (sc.partSBuf == nil || sc.partSBuf.length < min_pt) {
        sc.partSBuf =
            [idx->dev newBufferWithLength:min_pt
                                  options:MTLResourceStorageModePrivate];
    }
    if (sc.partIBuf == nil || sc.partIBuf.length < min_pt) {
        sc.partIBuf =
            [idx->dev newBufferWithLength:min_pt
                                  options:MTLResourceStorageModePrivate];
    }
    if (sc.fbBuf == nil || sc.fbBuf.length < min_fb) {
        sc.fbBuf = [idx->dev newBufferWithLength:min_fb
                                         options:MTLResourceStorageModePrivate];
    }
    if (sc.qtBuf == nil || sc.qnBuf == nil || sc.partSBuf == nil ||
        sc.partIBuf == nil || sc.fbBuf == nil) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static bm_status ensure_hetero_merge_locked(bm_gpu_knn *idx, size_t elems)
{
    if (idx->hetero_merge_cap >= elems) {
        return BM_OK;
    }
    const size_t bytes = elems * sizeof(float);
    id<MTLBuffer> gs = [idx->dev newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> gi = [idx->dev newBufferWithLength:bytes
                                             options:MTLResourceStorageModeShared];
    float *cs = malloc(bytes);
    uint32_t *ci = malloc(bytes);
    if (gs == nil || gi == nil || cs == NULL || ci == NULL) {
        free(cs);
        free(ci);
        return BM_ERR_MEMORY;
    }
    idx->hetero_gpu_s = gs;
    idx->hetero_gpu_i = gi;
    free(idx->hetero_cpu_s);
    free(idx->hetero_cpu_i);
    idx->hetero_cpu_s = cs;
    idx->hetero_cpu_i = ci;
    idx->hetero_merge_cap = elems;
    return BM_OK;
}

static bm_status encode_gpu_range(const bm_gpu_knn *idx, id<MTLCommandBuffer> cb,
                                  BmKnnScratch *sc, uint32_t m,
                                  id<MTLBuffer> q_buf, size_t q_off,
                                  uint32_t n_start, uint32_t n_count,
                                  uint32_t topk, id<MTLBuffer> scores_buf,
                                  size_t scores_off, id<MTLBuffer> indices_buf,
                                  size_t indices_off)
{
    const bm_knn_dtype dt = idx->desc.dtype;
    const bm_knn_metric metric = idx->desc.metric;
    const uint32_t mi = (uint32_t)metric;
    const uint32_t d = idx->desc.dim;
    const uint32_t bk = dt == BM_KNN_F16 ? 16u : 8u;
    const int fast_d = ((d & (bk - 1u)) == 0u) ? 1 : 0;

    uint32_t bm = 0u, d_pad = 0u, parts = 1u;
    plan_gpu_tile(m, dt, d, n_count, &bm, &d_pad, &parts);

    gpu_knn_params params = {
        .m = m,
        .n_start = n_start,
        .n_count = n_count,
        .d = d,
        .d_pad = d_pad,
        .topk = topk,
        .parts = parts,
        .bm = bm,
        .metric = mi,
        .cancel_scale = 8.0f * (float)(d + 16u) * (1.0f / 16777216.0f),
        .max_db_norm2 = idx->max_db_norm2,
        .pad0 = 0u,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    const knn_gpu_cache *c = idx->cache;

    if (bm > 0u || metric == BM_KNN_COSINE) {
        const uint32_t m_tiles = bm > 0u ? (m + bm - 1u) / bm : 0u;
        const uint32_t n_tgs = bm > 0u ? (m_tiles * bm) : m;
        [enc setComputePipelineState:(dt == BM_KNN_F16 ? c->pack_f16
                                                       : c->pack_f32)];
        [enc setBuffer:q_buf offset:q_off atIndex:0];
        [enc setBuffer:sc.qtBuf offset:0 atIndex:1];
        [enc setBuffer:sc.qnBuf offset:0 atIndex:2];
        [enc setBytes:&params length:sizeof params atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (bm == 0u) {
        [enc setComputePipelineState:(dt == BM_KNN_F16
                                          ? c->stream_m14_f16[mi]
                                          : c->stream_m14_f32[mi])];
        [enc setBuffer:q_buf offset:q_off atIndex:0];
        [enc setBuffer:idx->db_buf offset:0 atIndex:1];
        [enc setBuffer:sc.qnBuf offset:0 atIndex:2];
        [enc setBuffer:idx->norms_buf offset:0 atIndex:3];
        [enc setBuffer:sc.partSBuf offset:0 atIndex:4];
        [enc setBuffer:sc.partIBuf offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof params atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(parts, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else if (bm == 16u) {
        const uint32_t m_tiles = (m + 15u) / 16u;
        [enc setComputePipelineState:(dt == BM_KNN_F16
                                          ? c->fused_16x64_f16[mi][fast_d]
                                          : c->fused_16x64_f32[mi][fast_d])];
        [enc setBuffer:sc.qtBuf offset:0 atIndex:0];
        [enc setBuffer:idx->db_buf offset:0 atIndex:1];
        [enc setBuffer:sc.qnBuf offset:0 atIndex:2];
        [enc setBuffer:idx->norms_buf offset:0 atIndex:3];
        [enc setBuffer:sc.partSBuf offset:0 atIndex:4];
        [enc setBuffer:sc.partIBuf offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof params atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(m_tiles, parts, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const uint32_t m_tiles = (m + 63u) / 64u;
        [enc setComputePipelineState:(dt == BM_KNN_F16
                                          ? c->fused_64x64_f16[mi][fast_d]
                                          : c->fused_64x64_f32[mi][fast_d])];
        [enc setBuffer:sc.qtBuf offset:0 atIndex:0];
        [enc setBuffer:idx->db_buf offset:0 atIndex:1];
        [enc setBuffer:sc.qnBuf offset:0 atIndex:2];
        [enc setBuffer:idx->norms_buf offset:0 atIndex:3];
        [enc setBuffer:sc.partSBuf offset:0 atIndex:4];
        [enc setBuffer:sc.partIBuf offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof params atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(m_tiles, parts, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc setComputePipelineState:c->merge_par];
    [enc setBuffer:sc.partSBuf offset:0 atIndex:0];
    [enc setBuffer:sc.partIBuf offset:0 atIndex:1];
    [enc setBuffer:scores_buf offset:scores_off atIndex:2];
    [enc setBuffer:indices_buf offset:indices_off atIndex:3];
    [enc setBytes:&params length:sizeof params atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (metric == BM_KNN_L2 && bm > 0u) {
        [enc setComputePipelineState:(dt == BM_KNN_F16 ? c->l2_refine_f16
                                                       : c->l2_refine_f32)];
        [enc setBuffer:q_buf offset:q_off atIndex:0];
        [enc setBuffer:idx->db_buf offset:0 atIndex:1];
        [enc setBuffer:sc.qnBuf offset:0 atIndex:2];
        [enc setBuffer:scores_buf offset:scores_off atIndex:3];
        [enc setBuffer:indices_buf offset:indices_off atIndex:4];
        [enc setBuffer:sc.fbBuf offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof params atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:(dt == BM_KNN_F16 ? c->l2_fallback_f16
                                                       : c->l2_fallback_f32)];
        [enc setBuffer:q_buf offset:q_off atIndex:0];
        [enc setBuffer:idx->db_buf offset:0 atIndex:1];
        [enc setBuffer:sc.fbBuf offset:0 atIndex:2];
        [enc setBuffer:scores_buf offset:scores_off atIndex:3];
        [enc setBuffer:indices_buf offset:indices_off atIndex:4];
        [enc setBytes:&params length:sizeof params atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status prepare_locked(bm_gpu_knn *idx, bm_knn_mode mode, char *msg,
                                size_t msg_sz)
{
    if (mode == BM_KNN_CPU) {
        return BM_OK;
    }
    if (!idx->gpu_prepared) {
        idx->cache = get_gpu_cache(idx->dev, msg, msg_sz);
        if (idx->cache == NULL) {
            return BM_ERR_METAL;
        }
        idx->gpu_prepared = 1;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

bm_status bm_gpu_knn_create(void *device, void *queue, const bm_knn_desc *desc,
                            const void *db, bm_gpu_knn **out, char *message,
                            size_t message_size)
{
    if (desc == NULL || db == NULL || out == NULL) {
        set_msg(message, message_size, "null argument to bm_gpu_knn_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (desc->dim == 0u || desc->db_count == 0u || desc->topk == 0u ||
        desc->topk > BM_KNN_MAX_TOPK || desc->topk > desc->db_count ||
        (desc->dtype != BM_KNN_F32 && desc->dtype != BM_KNN_F16) ||
        (desc->metric != BM_KNN_IP && desc->metric != BM_KNN_COSINE &&
         desc->metric != BM_KNN_L2)) {
        set_msg(message, message_size, "invalid KNN descriptor");
        return BM_ERR_ARG;
    }
    const size_t eb = knn_elem_bytes(desc->dtype);
    if ((size_t)desc->db_count > SIZE_MAX / eb / (size_t)desc->dim) {
        set_msg(message, message_size, "KNN database size overflow");
        return BM_ERR_RANGE;
    }
    const size_t db_bytes = (size_t)desc->db_count * (size_t)desc->dim * eb;

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) {
            dev = q.device;
        }
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
        }
        if (q == nil) {
            set_msg(message, message_size,
                    "failed to create Metal command queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size,
                    "Metal queue does not belong to device");
            return BM_ERR_ARG;
        }

        bm_gpu_knn *idx = calloc(1u, sizeof *idx);
        if (idx == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&idx->lock, NULL);
        idx->desc = *desc;
        idx->elem_bytes = eb;
        idx->db_bytes = db_bytes;
        idx->dev = dev;
        idx->queue = q;
        idx->event = [dev newSharedEvent];
        idx->encode_pool = [[BmKnnScratchPool alloc] init];
        idx->hetero_gpu_frac = hetero_default_frac(desc->dtype);

        if (idx->event == nil || idx->encode_pool == nil) {
            bm_gpu_knn_free(idx);
            set_msg(message, message_size, "Metal refused KNN event");
            return BM_ERR_METAL;
        }

        idx->db_buf = [dev newBufferWithBytes:db
                                       length:db_bytes
                                      options:MTLResourceStorageModeShared];
        if (idx->db_buf == nil) {
            bm_gpu_knn_free(idx);
            set_msg(message, message_size, "Metal refused KNN DB buffer");
            return BM_ERR_METAL;
        }

        if (desc->metric != BM_KNN_IP) {
            const size_t nbytes = (size_t)desc->db_count * sizeof(float);
            idx->db_norms_host = malloc(nbytes);
            if (idx->db_norms_host == NULL) {
                bm_gpu_knn_free(idx);
                set_msg(message, message_size, "out of memory for DB norms");
                return BM_ERR_MEMORY;
            }
            idx->max_db_norm2 =
                compute_db_norms_host(idx->db_buf.contents, desc->db_count,
                                      desc->dim, desc->dtype, desc->metric,
                                      idx->db_norms_host);

            id<MTLBuffer> st_norms =
                [dev newBufferWithBytes:idx->db_norms_host
                                 length:nbytes
                                options:MTLResourceStorageModeShared];
            idx->norms_buf =
                [dev newBufferWithLength:nbytes
                                 options:MTLResourceStorageModePrivate];
            if (st_norms == nil || idx->norms_buf == nil) {
                bm_gpu_knn_free(idx);
                set_msg(message, message_size,
                        "Metal refused private DB norms buffer");
                return BM_ERR_METAL;
            }
            id<MTLCommandBuffer> bcb = [q commandBuffer];
            id<MTLBlitCommandEncoder> blit =
                bcb != nil ? [bcb blitCommandEncoder] : nil;
            if (blit == nil) {
                bm_gpu_knn_free(idx);
                set_msg(message, message_size,
                        "Metal refused blit encoder for DB norms");
                return BM_ERR_METAL;
            }
            [blit copyFromBuffer:st_norms
                    sourceOffset:0
                        toBuffer:idx->norms_buf
               destinationOffset:0
                            size:nbytes];
            [blit endEncoding];
            [bcb commit];
            [bcb waitUntilCompleted];
            if (bcb.status != MTLCommandBufferStatusCompleted) {
                bm_gpu_knn_free(idx);
                set_msg(message, message_size,
                        "Metal blit upload of DB norms failed");
                return BM_ERR_GPU;
            }
        } else {
            idx->norms_buf =
                [dev newBufferWithLength:16u
                                 options:MTLResourceStorageModePrivate];
            if (idx->norms_buf == nil) {
                bm_gpu_knn_free(idx);
                set_msg(message, message_size, "Metal refused dummy norm buf");
                return BM_ERR_METAL;
            }
        }

        bm_status cst = bm_cpu_knn_create_borrowed(
            &idx->desc, idx->db_buf.contents, idx->db_norms_host,
            idx->max_db_norm2, 0u, &idx->cpu_idx);
        if (cst != BM_OK) {
            bm_gpu_knn_free(idx);
            set_msg(message, message_size, "failed to create paired CPU KNN");
            return cst;
        }

        *out = idx;
        return BM_OK;
    }
}

void bm_gpu_knn_free(bm_gpu_knn *idx)
{
    if (idx == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&idx->lock);
        bm_cpu_knn_free(idx->cpu_idx);
        free(idx->db_norms_host);
        free(idx->hetero_cpu_s);
        free(idx->hetero_cpu_i);
        idx->dev = nil;
        idx->queue = nil;
        idx->event = nil;
        idx->db_buf = nil;
        idx->norms_buf = nil;
        idx->search_scratch = nil;
        idx->encode_pool = nil;
        idx->hetero_gpu_s = nil;
        idx->hetero_gpu_i = nil;
        free(idx);
    }
}

bm_status bm_gpu_knn_prepare(bm_gpu_knn *idx, bm_knn_mode mode, char *message,
                             size_t message_size)
{
    if (idx == NULL || mode < BM_KNN_AUTO || mode > BM_KNN_HETERO) {
        set_msg(message, message_size, "invalid KNN index or mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        pthread_mutex_lock(&idx->lock);
        bm_status st = prepare_locked(idx, mode, message, message_size);
        pthread_mutex_unlock(&idx->lock);
        return st;
    }
}

bm_status bm_gpu_knn_encode(bm_gpu_knn *idx, void *command_buffer, uint32_t m,
                            void *q_buf, size_t q_off, uint32_t topk,
                            void *scores_buf, size_t scores_off,
                            void *indices_buf, size_t indices_off)
{
    if (idx == NULL || command_buffer == NULL || q_buf == NULL ||
        scores_buf == NULL || indices_buf == NULL || m == 0u || topk == 0u ||
        topk > BM_KNN_MAX_TOPK || topk > idx->desc.db_count) {
        return BM_ERR_ARG;
    }
    if ((size_t)m > SIZE_MAX / idx->elem_bytes / (size_t)idx->desc.dim ||
        (size_t)m > SIZE_MAX / sizeof(float) / (size_t)topk) {
        return BM_ERR_ARG;
    }
    const size_t q_bytes = (size_t)m * (size_t)idx->desc.dim * idx->elem_bytes;
    const size_t out_bytes = (size_t)m * (size_t)topk * sizeof(float);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> qb = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)scores_buf;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)indices_buf;

        if (cb.device != idx->dev || qb.device != idx->dev ||
            sb.device != idx->dev || ib.device != idx->dev) {
            return BM_ERR_ARG;
        }
        if (!check_buf_range(qb, q_off, q_bytes, 4u) ||
            !check_buf_range(sb, scores_off, out_bytes, 4u) ||
            !check_buf_range(ib, indices_off, out_bytes, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(sb, scores_off, out_bytes, ib, indices_off,
                         out_bytes) ||
            bufs_overlap(sb, scores_off, out_bytes, qb, q_off, q_bytes) ||
            bufs_overlap(ib, indices_off, out_bytes, qb, q_off, q_bytes) ||
            bufs_overlap(sb, scores_off, out_bytes, idx->db_buf, 0u,
                         idx->db_bytes) ||
            bufs_overlap(ib, indices_off, out_bytes, idx->db_buf, 0u,
                         idx->db_bytes)) {
            return BM_ERR_ARG;
        }

        pthread_mutex_lock(&idx->lock);
        bm_status ps = prepare_locked(idx, BM_KNN_GPU, NULL, 0u);
        if (ps != BM_OK) {
            pthread_mutex_unlock(&idx->lock);
            return ps;
        }
        BmKnnScratchPool *pool = idx->encode_pool;
        pthread_mutex_unlock(&idx->lock);

        uint32_t bm = 0u, d_pad = 0u, parts = 1u;
        plan_gpu_tile(m, idx->desc.dtype, idx->desc.dim, idx->desc.db_count,
                      &bm, &d_pad, &parts);
        const size_t m_tiles = bm > 0u ? ((size_t)m + bm - 1u) / bm : 0u;
        const size_t qt_bytes =
            bm > 0u ? m_tiles * (size_t)d_pad * (size_t)bm * idx->elem_bytes
                    : 16u;
        const size_t qn_bytes = (size_t)m * sizeof(float);
        const size_t part_bytes =
            (size_t)m * (size_t)parts * (size_t)topk * sizeof(float);
        const size_t fb_bytes = (size_t)m * sizeof(uint32_t);

        BmKnnScratch *sc = [pool borrowForDevice:idx->dev
                                         qtBytes:qt_bytes
                                         qnBytes:qn_bytes
                                       partBytes:part_bytes
                                         fbBytes:fb_bytes];
        if (sc == nil) {
            return BM_ERR_METAL;
        }

        bm_status st = encode_gpu_range(idx, cb, sc, m, qb, q_off, 0u,
                                        idx->desc.db_count, topk, sb,
                                        scores_off, ib, indices_off);
        if (st != BM_OK) {
            [pool recycle:sc];
            return st;
        }
        uint64_t next_sig = sc.doneSig + 1u;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_knn_search(bm_gpu_knn *idx, uint32_t m, void *q_buf,
                            uint32_t topk, void *scores_buf, void *indices_buf,
                            bm_knn_mode mode, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (idx == NULL || q_buf == NULL || scores_buf == NULL ||
        indices_buf == NULL || m == 0u || topk == 0u ||
        topk > BM_KNN_MAX_TOPK || topk > idx->desc.db_count ||
        mode < BM_KNN_AUTO || mode > BM_KNN_HETERO) {
        return BM_ERR_ARG;
    }
    if ((size_t)m > SIZE_MAX / idx->elem_bytes / (size_t)idx->desc.dim ||
        (size_t)m > SIZE_MAX / sizeof(float) / (size_t)topk) {
        return BM_ERR_ARG;
    }
    const size_t q_bytes = (size_t)m * (size_t)idx->desc.dim * idx->elem_bytes;
    const size_t out_bytes = (size_t)m * (size_t)topk * sizeof(float);

    @autoreleasepool {
        id<MTLBuffer> qb = (__bridge id<MTLBuffer>)q_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)scores_buf;
        id<MTLBuffer> ib = (__bridge id<MTLBuffer>)indices_buf;

        if (qb.device != idx->dev || sb.device != idx->dev ||
            ib.device != idx->dev) {
            return BM_ERR_ARG;
        }
        if (!check_buf_range(qb, 0u, q_bytes, idx->elem_bytes) ||
            !check_buf_range(sb, 0u, out_bytes, 4u) ||
            !check_buf_range(ib, 0u, out_bytes, 4u)) {
            return BM_ERR_ARG;
        }
        if (qb == sb || qb == ib || sb == ib || sb == idx->db_buf ||
            ib == idx->db_buf) {
            return BM_ERR_ARG;
        }

        const int any_private =
            is_buf_private(qb) || is_buf_private(sb) || is_buf_private(ib);
        if ((mode == BM_KNN_CPU || mode == BM_KNN_HETERO) && any_private) {
            return BM_ERR_ARG;
        }

        const double total_flops = 2.0 * (double)m *
                                   (double)idx->desc.db_count *
                                   (double)idx->desc.dim;
        bm_knn_mode eff_mode = mode;
        if (eff_mode == BM_KNN_AUTO) {
            if (any_private) {
                eff_mode = BM_KNN_GPU;
            } else if (m >= 32u && total_flops >= 25.0e9 &&
                       idx->desc.db_count >= 2u * topk + 1024u) {
                eff_mode = BM_KNN_HETERO;
            } else if (total_flops < 2.0e7 && idx->desc.db_count <= 4096u) {
                eff_mode = BM_KNN_CPU;
            } else {
                eff_mode = BM_KNN_GPU;
            }
        }

        if (eff_mode == BM_KNN_CPU) {
            return bm_cpu_knn_search(idx->cpu_idx, m, qb.contents, topk,
                                     (float *)sb.contents,
                                     (uint32_t *)ib.contents);
        }

        pthread_mutex_lock(&idx->lock);
        bm_status ps = prepare_locked(idx, eff_mode, NULL, 0u);
        if (ps != BM_OK) {
            pthread_mutex_unlock(&idx->lock);
            return ps;
        }

        if (eff_mode == BM_KNN_GPU || idx->desc.db_count < 2u * topk) {
            uint32_t bm = 0u, d_pad = 0u, parts = 1u;
            plan_gpu_tile(m, idx->desc.dtype, idx->desc.dim, idx->desc.db_count,
                          &bm, &d_pad, &parts);
            const size_t m_tiles = bm > 0u ? ((size_t)m + bm - 1u) / bm : 0u;
            const size_t qt_bytes =
                bm > 0u ? m_tiles * (size_t)d_pad * (size_t)bm * idx->elem_bytes
                        : 16u;
            const size_t qn_bytes = (size_t)m * sizeof(float);
            const size_t part_bytes =
                (size_t)m * (size_t)parts * (size_t)topk * sizeof(float);
            const size_t fb_bytes = (size_t)m * sizeof(uint32_t);

            bm_status sc_st = ensure_search_scratch_locked(
                idx, qt_bytes, qn_bytes, part_bytes, fb_bytes);
            if (sc_st != BM_OK) {
                pthread_mutex_unlock(&idx->lock);
                return sc_st;
            }

            id<MTLCommandBuffer> cb =
                [idx->queue commandBufferWithUnretainedReferences];
            if (cb == nil) {
                pthread_mutex_unlock(&idx->lock);
                return BM_ERR_METAL;
            }
            bm_status st = encode_gpu_range(idx, cb, idx->search_scratch, m, qb,
                                            0u, 0u, idx->desc.db_count, topk,
                                            sb, 0u, ib, 0u);
            if (st != BM_OK) {
                pthread_mutex_unlock(&idx->lock);
                return st;
            }
            if (gpu_ns_out != NULL) {
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    pthread_mutex_unlock(&idx->lock);
                    return BM_ERR_GPU;
                }
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            } else {
                const uint64_t sig = ++idx->signal;
                [cb encodeSignalEvent:idx->event value:sig];
                [cb commit];
                st = wait_event_spin(idx, sig);
            }
            pthread_mutex_unlock(&idx->lock);
            return st;
        }

        if (idx->hetero_last_m != m) {
            idx->hetero_last_m = m;
            idx->hetero_calls = 0u;
            idx->gpu_rate = 0.0;
            idx->cpu_rate = 0.0;
            idx->hetero_gpu_frac = hetero_default_frac(idx->desc.dtype);
        }

        const uint32_t n_total = idx->desc.db_count;
        uint32_t split_n =
            (uint32_t)llround(idx->hetero_gpu_frac * (double)n_total);
        split_n = (split_n + 32u) & ~63u;
        if (split_n < topk) {
            split_n = topk;
        }
        if (split_n > n_total - topk) {
            split_n = n_total - topk;
        }
        const uint32_t cpu_n = n_total - split_n;

        const size_t mk = (size_t)m * (size_t)topk;
        bm_status m_st = ensure_hetero_merge_locked(idx, mk);
        if (m_st != BM_OK) {
            pthread_mutex_unlock(&idx->lock);
            return m_st;
        }

        uint32_t bm = 0u, d_pad = 0u, parts = 1u;
        plan_gpu_tile(m, idx->desc.dtype, idx->desc.dim, split_n, &bm, &d_pad,
                      &parts);
        const size_t m_tiles = bm > 0u ? ((size_t)m + bm - 1u) / bm : 0u;
        const size_t qt_bytes =
            bm > 0u ? m_tiles * (size_t)d_pad * (size_t)bm * idx->elem_bytes
                    : 16u;
        const size_t qn_bytes = (size_t)m * sizeof(float);
        const size_t part_bytes =
            (size_t)m * (size_t)parts * (size_t)topk * sizeof(float);
        const size_t fb_bytes = (size_t)m * sizeof(uint32_t);

        bm_status sc_st = ensure_search_scratch_locked(
            idx, qt_bytes, qn_bytes, part_bytes, fb_bytes);
        if (sc_st != BM_OK) {
            pthread_mutex_unlock(&idx->lock);
            return sc_st;
        }

        id<MTLCommandBuffer> cb =
            [idx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pthread_mutex_unlock(&idx->lock);
            return BM_ERR_METAL;
        }
        bm_status enc_st = encode_gpu_range(
            idx, cb, idx->search_scratch, m, qb, 0u, 0u, split_n, topk,
            idx->hetero_gpu_s, 0u, idx->hetero_gpu_i, 0u);
        if (enc_st != BM_OK) {
            pthread_mutex_unlock(&idx->lock);
            return enc_st;
        }

        const int need_timestamps =
            (gpu_ns_out != NULL) ||
            (idx->hetero_calls >= 1u && idx->hetero_calls < 5u) ||
            (idx->hetero_calls >= 5u && (idx->hetero_calls & 63u) == 0u);
        uint64_t sig = 0ull;
        const uint64_t t_commit = bm_cpu_now_ns();
        if (!need_timestamps) {
            sig = ++idx->signal;
            [cb encodeSignalEvent:idx->event value:sig];
        }
        [cb commit];

        const uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = bm_cpu_knn_search_range(
            idx->cpu_idx, m, qb.contents, split_n, cpu_n, topk,
            idx->hetero_cpu_s, idx->hetero_cpu_i);
        const uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gpu_st = BM_OK;
        uint64_t t_wake = 0ull;
        if (need_timestamps) {
            [cb waitUntilCompleted];
            t_wake = bm_cpu_now_ns();
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            }
        } else {
            gpu_st = wait_event_spin(idx, sig);
            t_wake = bm_cpu_now_ns();
        }

        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            merge_two_way_host(
                m, topk, idx->desc.metric == BM_KNN_L2,
                (const float *)idx->hetero_gpu_s.contents,
                (const uint32_t *)idx->hetero_gpu_i.contents,
                idx->hetero_cpu_s, idx->hetero_cpu_i, (float *)sb.contents,
                (uint32_t *)ib.contents);

            const double gpu_work =
                2.0 * (double)m * (double)split_n * (double)idx->desc.dim;
            const double cpu_work =
                2.0 * (double)m * (double)cpu_n * (double)idx->desc.dim;

            if (need_timestamps) {
                const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                if (ge > gs && gs > 0.0) {
                    const uint64_t gs_ns = host_sec_ns(gs);
                    const uint64_t ge_ns = host_sec_ns(ge);
                    const uint64_t g_dur = ge_ns > gs_ns ? (ge_ns - gs_ns) : 0ull;
                    if (gpu_ns_out != NULL) {
                        *gpu_ns_out = (double)g_dur;
                    }
                    if (idx->hetero_calls >= 1u && g_dur > 0ull) {
                        update_rate(&idx->gpu_rate, gpu_work, g_dur);
                        if (gs_ns > t_commit) {
                            update_latency(&idx->gpu_launch_ns,
                                           gs_ns - t_commit);
                        }
                        if (t_wake > ge_ns && t_wake > t_cpu1 + 5000ull) {
                            update_latency(&idx->gpu_wake_ns, t_wake - ge_ns);
                        }
                    }
                }
            } else if (idx->hetero_calls >= 1u && t_wake > t_cpu1 + 5000ull &&
                       t_wake > t_commit) {
                const uint64_t wall_g = t_wake - t_commit;
                const double oh = idx->gpu_launch_ns + idx->gpu_wake_ns;
                const uint64_t est_k =
                    (double)wall_g > oh ? (wall_g - (uint64_t)oh) : wall_g;
                if (est_k > 0ull) {
                    update_rate(&idx->gpu_rate, gpu_work, est_k);
                }
            }
            if (idx->hetero_calls >= 1u && t_cpu1 > t_cpu0) {
                update_rate(&idx->cpu_rate, cpu_work, t_cpu1 - t_cpu0);
            }
            idx->hetero_calls++;
            if (idx->hetero_calls >= 2u) {
                hetero_rebalance(idx, m);
            }
        }

        pthread_mutex_unlock(&idx->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}
