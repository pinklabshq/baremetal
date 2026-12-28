// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

#include <baremetal/cluster.h>
#include <baremetal/timing.h>

// Hidden CPU slice entry points defined in src/cpu_cluster.c for HETERO.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_cluster_kmeans_slice_f32(
    uint32_t n_start, uint32_t n_count, uint32_t k, uint32_t d, const float *x,
    const float *c, const float *x_norm2_pre, uint32_t *labels, float *min_dist,
    double *sum_out, uint64_t *cnt_out, double *inertia_out,
    double *far_dist_out, uint32_t *far_idx_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cluster_gmm_slice_f32(uint32_t n_start, uint32_t n_count, uint32_t k,
                             uint32_t d, const float *x, const float *weights,
                             const float *means, const float *vars,
                             double reg_covar, double *ll_out, double *nk_out,
                             double *s1_out, double *s2_out, float *mu_g_out,
                             int *used_direct_out, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_cluster_logreg_slice_f32(uint32_t n_start, uint32_t n_count, uint32_t d,
                                const float *x, const float *y, const float *w,
                                double b, double *loss_sum_out,
                                double *gb_sum_out, double *gw_sum_out,
                                uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_cluster_kmpp_d2_slice_f32(uint32_t n_start, uint32_t n_count, uint32_t d,
                                 const float *x, const float *center,
                                 float *min_d2, int is_first, double *sum_out,
                                 uint32_t threads);

#define CL_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define CL_HETERO_RATE_WEIGHT 0.5
#define CL_HETERO_SNAP_RATIO 1.35
#define CL_HETERO_OVERHEAD_CAP_NS 2000000ull
#define CL_HETERO_HYSTERESIS 0.02
#define CL_HETERO_MIN_FRAC 0.15
#define CL_HETERO_MAX_FRAC 0.94
#define CL_HETERO_CAL_CALLS 4u
#define CL_MAX_PART_BYTES ((size_t)16u << 20)
#define CL_LR_NTG 160u
#define CL_PHILOX_M0 0xD2511F53u
#define CL_PHILOX_M1 0xCD9E8D57u
#define CL_PHILOX_W0 0x9E3779B9u
#define CL_PHILOX_W1 0xBB67AE85u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int is_buf_private(id<MTLBuffer> buf)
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

static int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static inline uint64_t host_uptime_ns(void)
{
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline uint32_t clamp_tg(id<MTLComputePipelineState> pso, uint32_t want)
{
    const uint32_t lim = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    uint32_t tg = want < lim ? want : lim;
    return tg < 1u ? 1u : tg;
}

static inline uint32_t align_tg_simd(id<MTLComputePipelineState> pso,
                                     uint32_t want)
{
    uint32_t tg = clamp_tg(pso, want);
    if (tg >= 32u) {
        tg &= ~31u;
    }
    return tg < 1u ? 1u : tg;
}

static uint64_t hash_u64(uint64_t h, uint64_t v)
{
    return (h * 1315423911ull) ^ v;
}

// Minimum element step so GPU [0, split) and CPU [split, total) land on
// strictly disjoint 128-byte Apple Silicon cache lines in MTLStorageModeShared.
static inline uint64_t cacheline_step_u64(uint64_t row_bytes)
{
    uint64_t r = row_bytes & 127ull;
    if (r == 0ull) {
        return 1ull;
    }
    uint64_t a = r, b = 128ull;
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return 128ull / a;
}

static inline uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0ull ? 1ull : a;
}

static inline uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    return (a / gcd_u64(a, b)) * b;
}

static inline uint64_t gpu_philox_u64(uint64_t seed, uint64_t step)
{
    uint32_t c0 = (uint32_t)step;
    uint32_t c1 = (uint32_t)(step >> 32);
    uint32_t c2 = 0x4B4D5050u;
    uint32_t c3 = 0u;
    uint32_t k0 = (uint32_t)seed;
    uint32_t k1 = (uint32_t)(seed >> 32);
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = (uint64_t)CL_PHILOX_M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)CL_PHILOX_M1 * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)p1;
        uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)p0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += CL_PHILOX_W0;
        k1 += CL_PHILOX_W1;
    }
    return ((uint64_t)c1 << 32) | (uint64_t)c0;
}

static inline double gpu_philox_uniform(uint64_t seed, uint64_t step)
{
    return (double)(gpu_philox_u64(seed, step) >> 11) * 0x1.0p-53;
}

// ---------------------------------------------------------------------------
// Shared Host / Metal MSL Structs
// ---------------------------------------------------------------------------

typedef struct gpu_km_p {
    uint32_t n_start;
    uint32_t n_count;
    uint32_t k;
    uint32_t d;
    uint32_t n_parts;
    uint32_t has_min_dist;
    uint32_t fixed_iters;
    uint32_t iter_idx;
    float err_eps;
    float tol_sq;
    uint32_t is_first;
    uint32_t pad0;
} gpu_km_p;

// Indirect dispatch args sit at exact offsets:
//   off 0:  refine_ind[3] (12 B, 16B-padded)
//   off 16: empty_ind[3]  (12 B, 16B-padded)
typedef struct gpu_km_state {
    uint32_t refine_ind[4];
    uint32_t empty_ind[4];
    uint32_t suspect_cnt;
    uint32_t n_empty;
    uint32_t empty_total;
    uint32_t converged;
    uint32_t iters_done;
    uint32_t far_idx;
    float far_dist;
    float max_shift_sq;
    float inertia_hi;
    float inertia_lo;
    uint32_t pad[2];
} gpu_km_state;

typedef struct gpu_gmm_p {
    uint32_t n_start;
    uint32_t n_count;
    uint32_t k;
    uint32_t d;
    uint32_t n_parts;
    uint32_t fixed_iters;
    uint32_t iter_idx;
    uint32_t has_ll_out;
    float reg_covar;
    float tol;
    uint32_t total_n;
    uint32_t pad0;
} gpu_gmm_p;

// Indirect dispatch args sit at exact offsets:
//   off 0:  fused64_ind[3]  (12 B)
//   off 16: fused128_ind[3] (12 B)
//   off 32: fusedgen_ind[3] (12 B)
//   off 48: direct_ind[3]   (12 B)
typedef struct gpu_gmm_state {
    uint32_t fused64_ind[4];
    uint32_t fused128_ind[4];
    uint32_t fusedgen_ind[4];
    uint32_t direct_ind[4];
    uint32_t use_direct;
    uint32_t converged;
    uint32_t iters_done;
    uint32_t pad0;
    float ll_hi;
    float ll_lo;
    float prev_ll_hi;
    float prev_ll_lo;
    float ll_change;
    float pad1;
    float pad2;
    float pad3;
} gpu_gmm_state;

typedef struct gpu_lr_p {
    uint32_t n_start;
    uint32_t n_count;
    uint32_t d;
    uint32_t ntg;
    uint32_t no_intercept;
    uint32_t has_scalars;
    uint32_t total_n;
    uint32_t pad0;
    float b;
    float lambda;
    float pad1;
    float pad2;
} gpu_lr_p;

// ---------------------------------------------------------------------------
// Metal Shading Language Source (Compiled at Runtime under MTLMathModeSafe)
// Part A: K-Means Zero-Materialization simdgroup_float8x8, Refinement,
//         Deterministic Non-Atomic M-Step, Empty Recovery, & K-Means++
// ---------------------------------------------------------------------------

static NSString *const kClusterMslPartA = @
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "\n"
    "struct KmParams {\n"
    "    uint n_start;\n"
    "    uint n_count;\n"
    "    uint k;\n"
    "    uint d;\n"
    "    uint n_parts;\n"
    "    uint has_min_dist;\n"
    "    uint fixed_iters;\n"
    "    uint iter_idx;\n"
    "    float err_eps;\n"
    "    float tol_sq;\n"
    "    uint is_first;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "struct KmState {\n"
    "    uint refine_ind[4];\n"
    "    uint empty_ind[4];\n"
    "    atomic_uint suspect_cnt;\n"
    "    uint n_empty;\n"
    "    uint empty_total;\n"
    "    uint converged;\n"
    "    uint iters_done;\n"
    "    uint far_idx;\n"
    "    float far_dist;\n"
    "    float max_shift_sq;\n"
    "    float inertia_hi;\n"
    "    float inertia_lo;\n"
    "    uint pad[2];\n"
    "};\n"
    "\n"
    "static inline float2 twosum_add(float2 a, float b) {\n"
    "    float s = a.x + b;\n"
    "    float v = s - a.x;\n"
    "    float e = (a.x - (s - v)) + (b - v);\n"
    "    return float2(s, a.y + e);\n"
    "}\n"
    "\n"
    "static inline float2 twosum_pair(float2 a, float2 b) {\n"
    "    float2 r = twosum_add(a, b.x);\n"
    "    r.y += b.y;\n"
    "    float s = r.x + r.y;\n"
    "    return float2(s, r.y - (s - r.x));\n"
    "}\n"
    "\n"
    "static inline void km_merge_cand(\n"
    "    thread float &bd, thread uint &bk,\n"
    "    thread float &lb1, thread uint &k1, thread float &lb2,\n"
    "    float obd, uint obk, float olb1, uint ok1, float olb2) {\n"
    "    if (obk != 0xFFFFFFFFu) {\n"
    "        if (obd < bd || (obd == bd && obk < bk)) { bd = obd; bk = obk; }\n"
    "        if (olb1 < lb1) {\n"
    "            lb2 = min(lb1, lb2);\n"
    "            lb1 = olb1; k1 = ok1;\n"
    "        } else if (olb1 < lb2) {\n"
    "            lb2 = olb1;\n"
    "        }\n"
    "        if (olb2 < lb2) lb2 = olb2;\n"
    "    }\n"
    "}\n"
    "\n"
    "// 4 rows per 128-thread TG (1 simdgroup/row, zero TG barrier).\n"
    "kernel void km_norm2_f32(\n"
    "    const device float *M [[buffer(0)]],\n"
    "    device float *out_n2 [[buffer(1)]],\n"
    "    constant uint4 &info [[buffer(2)]], // x=row_start, y=row_count, z=d\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    const uint local_r = tgid * 4u + sg;\n"
    "    if (local_r >= info.y) return;\n"
    "    const uint gr = info.x + local_r;\n"
    "    const uint d = info.z;\n"
    "    const device float *row = M + (ulong)gr * d;\n"
    "    float acc = 0.0f;\n"
    "    uint q = sgl * 4u;\n"
    "    if ((d & 3u) == 0u) {\n"
    "        for (; q + 4u <= d; q += 128u) {\n"
    "            float4 v = *reinterpret_cast<const device float4 *>(row + q);\n"
    "            acc = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, acc))));\n"
    "        }\n"
    "    } else {\n"
    "        for (uint t = sgl; t < d; t += 32u) {\n"
    "            float v = row[t];\n"
    "            acc = fma(v, v, acc);\n"
    "        }\n"
    "    }\n"
    "    acc = simd_sum(acc);\n"
    "    if (sgl == 0u) out_n2[local_r] = acc;\n"
    "}\n"
    "\n"
    "kernel void km_state_reset_iter(\n"
    "    device KmState *st [[buffer(0)]],\n"
    "    constant KmParams &P [[buffer(1)]],\n"
    "    uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid != 0u) return;\n"
    "    if (P.is_first != 0u) {\n"
    "        st->empty_total = 0u;\n"
    "        st->converged = 0u;\n"
    "        st->iters_done = 0u;\n"
    "        st->max_shift_sq = 0.0f;\n"
    "        st->inertia_hi = 0.0f;\n"
    "        st->inertia_lo = 0.0f;\n"
    "    }\n"
    "    atomic_store_explicit(&st->suspect_cnt, 0u, memory_order_relaxed);\n"
    "    st->refine_ind[0] = 0u; st->refine_ind[1] = 1u; st->refine_ind[2] = 1u;\n"
    "    st->empty_ind[0] = 0u;  st->empty_ind[1] = 1u;  st->empty_ind[2] = 1u;\n"
    "    st->n_empty = 0u;\n"
    "}\n"
    "\n"
    "// Zero-materialization 64x64x16 simdgroup_float8x8 K-Means assign.\n"
    "// Explicit named scalar accumulators c00..c33 (zero stack spills).\n"
    "// Bank-free TG staging (17u / 65u / 33u), 8.8 KiB total TG RAM.\n"
    "kernel void km_assign_tiled_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *C [[buffer(1)]],\n"
    "    const device float *xn2 [[buffer(2)]],\n"
    "    const device float *cn2 [[buffer(3)]],\n"
    "    device uint *labels [[buffer(4)]],\n"
    "    device float *min_dist [[buffer(5)]],\n"
    "    device uint2 *suspects [[buffer(6)]],\n"
    "    device KmState *st [[buffer(7)]],\n"
    "    constant KmParams &P [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    if (P.iter_idx > 0u && st->converged != 0u) return;\n"
    "\n"
    "    threadgroup float smem[2128]; // [64*17] + [16*65] aliased as [4*16*33]\n"
    "    threadgroup float tg_xn2[64];\n"
    "    threadgroup float tg_cn2[64];\n"
    "\n"
    "    const uint r_base = tgid * 64u;\n"
    "    if (r_base >= P.n_count) return;\n"
    "    const uint k = P.k;\n"
    "    const uint d = P.d;\n"
    "    const uint sg_r = (sg >> 1) * 32u;\n"
    "    const uint sg_c = (sg & 1u) * 32u;\n"
    "    const uint my_loc_r = sg_r + sgl;\n"
    "    const bool d_aligned4 = ((d & 3u) == 0u);\n"
    "\n"
    "    if (lid < 64u) {\n"
    "        uint lr = r_base + lid;\n"
    "        tg_xn2[lid] = (lr < P.n_count) ? xn2[lr] : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    const float my_xn2 = tg_xn2[my_loc_r];\n"
    "    float bd = INFINITY;\n"
    "    uint bk = 0xFFFFFFFFu;\n"
    "    float lb1 = INFINITY;\n"
    "    uint k1 = 0xFFFFFFFFu;\n"
    "    float lb2 = INFINITY;\n"
    "\n"
    "    threadgroup float *smem_a = smem;\n"
    "    threadgroup float *smem_b = smem + 1088u;\n"
    "    threadgroup float *smem_s = smem + sg * 528u; // 16 * 33\n"
    "\n"
    "    for (uint k0 = 0u; k0 < k; k0 += 64u) {\n"
    "        if (lid < 64u) {\n"
    "            uint kk = k0 + lid;\n"
    "            tg_cn2[lid] = (kk < k) ? cn2[kk] : 0.0f;\n"
    "        }\n"
    "        simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
    "        simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
    "        simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);\n"
    "        simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);\n"
    "\n"
    "        for (uint d0 = 0u; d0 < d; d0 += 16u) {\n"
    "            const uint lr0 = lid >> 2;\n"
    "            const uint d4 = (lid & 3u) << 2;\n"
    "            const uint gd = d0 + d4;\n"
    "            // Stage X [64, 16] -> smem_a[64][17]\n"
    "            for (uint rep = 0u; rep < 2u; rep++) {\n"
    "                const uint r_l = lr0 + rep * 32u;\n"
    "                const uint lr = r_base + r_l;\n"
    "                float4 xv = float4(0.0f);\n"
    "                if (lr < P.n_count) {\n"
    "                    const device float *xr = X + (ulong)(P.n_start + lr) * d;\n"
    "                    if (d_aligned4 && gd + 4u <= d) {\n"
    "                        xv = *reinterpret_cast<const device float4 *>(xr + gd);\n"
    "                    } else {\n"
    "                        if (gd + 0u < d) xv.x = xr[gd + 0u];\n"
    "                        if (gd + 1u < d) xv.y = xr[gd + 1u];\n"
    "                        if (gd + 2u < d) xv.z = xr[gd + 2u];\n"
    "                        if (gd + 3u < d) xv.w = xr[gd + 3u];\n"
    "                    }\n"
    "                }\n"
    "                threadgroup float *da = smem_a + r_l * 17u + d4;\n"
    "                da[0] = xv.x; da[1] = xv.y; da[2] = xv.z; da[3] = xv.w;\n"
    "            }\n"
    "            // Stage C^T [16, 64] -> smem_b[16][65]\n"
    "            for (uint rep = 0u; rep < 2u; rep++) {\n"
    "                const uint c_l = lr0 + rep * 32u;\n"
    "                const uint kk = k0 + c_l;\n"
    "                float4 cv = float4(0.0f);\n"
    "                if (kk < k) {\n"
    "                    const device float *cr = C + (ulong)kk * d;\n"
    "                    if (d_aligned4 && gd + 4u <= d) {\n"
    "                        cv = *reinterpret_cast<const device float4 *>(cr + gd);\n"
    "                    } else {\n"
    "                        if (gd + 0u < d) cv.x = cr[gd + 0u];\n"
    "                        if (gd + 1u < d) cv.y = cr[gd + 1u];\n"
    "                        if (gd + 2u < d) cv.z = cr[gd + 2u];\n"
    "                        if (gd + 3u < d) cv.w = cr[gd + 3u];\n"
    "                    }\n"
    "                }\n"
    "                smem_b[(d4 + 0u) * 65u + c_l] = cv.x;\n"
    "                smem_b[(d4 + 1u) * 65u + c_l] = cv.y;\n"
    "                smem_b[(d4 + 2u) * 65u + c_l] = cv.z;\n"
    "                smem_b[(d4 + 3u) * 65u + c_l] = cv.w;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "            for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "                simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
    "                simdgroup_load(a0, smem_a + (sg_r +  0u) * 17u + kk, 17u);\n"
    "                simdgroup_load(a1, smem_a + (sg_r +  8u) * 17u + kk, 17u);\n"
    "                simdgroup_load(a2, smem_a + (sg_r + 16u) * 17u + kk, 17u);\n"
    "                simdgroup_load(a3, smem_a + (sg_r + 24u) * 17u + kk, 17u);\n"
    "                simdgroup_load(b0, smem_b + kk * 65u + sg_c +  0u, 65u);\n"
    "                simdgroup_load(b1, smem_b + kk * 65u + sg_c +  8u, 65u);\n"
    "                simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "                simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "                simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
    "                simdgroup_multiply_accumulate(c30, a3, b0, c30);\n"
    "                simdgroup_load(b0, smem_b + kk * 65u + sg_c + 16u, 65u);\n"
    "                simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "                simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "                simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
    "                simdgroup_multiply_accumulate(c31, a3, b1, c31);\n"
    "                simdgroup_load(b1, smem_b + kk * 65u + sg_c + 24u, 65u);\n"
    "                simdgroup_multiply_accumulate(c02, a0, b0, c02);\n"
    "                simdgroup_multiply_accumulate(c12, a1, b0, c12);\n"
    "                simdgroup_multiply_accumulate(c22, a2, b0, c22);\n"
    "                simdgroup_multiply_accumulate(c32, a3, b0, c32);\n"
    "                simdgroup_multiply_accumulate(c03, a0, b1, c03);\n"
    "                simdgroup_multiply_accumulate(c13, a1, b1, c13);\n"
    "                simdgroup_multiply_accumulate(c23, a2, b1, c23);\n"
    "                simdgroup_multiply_accumulate(c33, a3, b1, c33);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "\n"
    "        // Two-half epilogue reusing smem (0 bank conflicts, all 32 threads active).\n"
    "        const uint r_loc = sgl & 15u;\n"
    "        const uint c_off = (sgl >> 4) * 16u;\n"
    "        const uint k_col_base = k0 + sg_c + c_off;\n"
    "\n"
    "        // Half 0: rows sg_r + 0..15\n"
    "        simdgroup_store(c00, smem_s + 0u * 33u +  0u, 33u);\n"
    "        simdgroup_store(c01, smem_s + 0u * 33u +  8u, 33u);\n"
    "        simdgroup_store(c02, smem_s + 0u * 33u + 16u, 33u);\n"
    "        simdgroup_store(c03, smem_s + 0u * 33u + 24u, 33u);\n"
    "        simdgroup_store(c10, smem_s + 8u * 33u +  0u, 33u);\n"
    "        simdgroup_store(c11, smem_s + 8u * 33u +  8u, 33u);\n"
    "        simdgroup_store(c12, smem_s + 8u * 33u + 16u, 33u);\n"
    "        simdgroup_store(c13, smem_s + 8u * 33u + 24u, 33u);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        {\n"
    "            const float rxn = tg_xn2[sg_r + r_loc];\n"
    "            const threadgroup float *dr = smem_s + r_loc * 33u + c_off;\n"
    "            float tbd = INFINITY, tlb1 = INFINITY, tlb2 = INFINITY;\n"
    "            uint tbk = 0xFFFFFFFFu, tk1 = 0xFFFFFFFFu;\n"
    "            for (uint u = 0u; u < 16u; u++) {\n"
    "                const uint kj = k_col_base + u;\n"
    "                if (kj >= k) break;\n"
    "                const float sn = rxn + tg_cn2[sg_c + c_off + u];\n"
    "                const float dv = max(0.0f, fma(-2.0f, dr[u], sn));\n"
    "                const float lb = dv - P.err_eps * sn;\n"
    "                if (dv < tbd) { tbd = dv; tbk = kj; }\n"
    "                if (lb < tlb1) { tlb2 = tlb1; tlb1 = lb; tk1 = kj; }\n"
    "                else if (lb < tlb2) { tlb2 = lb; }\n"
    "            }\n"
    "            float pbd = simd_shuffle_xor(tbd, 16u);\n"
    "            uint pbk = simd_shuffle_xor(tbk, 16u);\n"
    "            float plb1 = simd_shuffle_xor(tlb1, 16u);\n"
    "            uint pk1 = simd_shuffle_xor(tk1, 16u);\n"
    "            float plb2 = simd_shuffle_xor(tlb2, 16u);\n"
    "            if (sgl < 16u) {\n"
    "                km_merge_cand(bd, bk, lb1, k1, lb2, tbd, tbk, tlb1, tk1, tlb2);\n"
    "                km_merge_cand(bd, bk, lb1, k1, lb2, pbd, pbk, plb1, pk1, plb2);\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        // Half 1: rows sg_r + 16..31\n"
    "        simdgroup_store(c20, smem_s + 0u * 33u +  0u, 33u);\n"
    "        simdgroup_store(c21, smem_s + 0u * 33u +  8u, 33u);\n"
    "        simdgroup_store(c22, smem_s + 0u * 33u + 16u, 33u);\n"
    "        simdgroup_store(c23, smem_s + 0u * 33u + 24u, 33u);\n"
    "        simdgroup_store(c30, smem_s + 8u * 33u +  0u, 33u);\n"
    "        simdgroup_store(c31, smem_s + 8u * 33u +  8u, 33u);\n"
    "        simdgroup_store(c32, smem_s + 8u * 33u + 16u, 33u);\n"
    "        simdgroup_store(c33, smem_s + 8u * 33u + 24u, 33u);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        {\n"
    "            const float rxn = tg_xn2[sg_r + 16u + r_loc];\n"
    "            const threadgroup float *dr = smem_s + r_loc * 33u + c_off;\n"
    "            float tbd = INFINITY, tlb1 = INFINITY, tlb2 = INFINITY;\n"
    "            uint tbk = 0xFFFFFFFFu, tk1 = 0xFFFFFFFFu;\n"
    "            for (uint u = 0u; u < 16u; u++) {\n"
    "                const uint kj = k_col_base + u;\n"
    "                if (kj >= k) break;\n"
    "                const float sn = rxn + tg_cn2[sg_c + c_off + u];\n"
    "                const float dv = max(0.0f, fma(-2.0f, dr[u], sn));\n"
    "                const float lb = dv - P.err_eps * sn;\n"
    "                if (dv < tbd) { tbd = dv; tbk = kj; }\n"
    "                if (lb < tlb1) { tlb2 = tlb1; tlb1 = lb; tk1 = kj; }\n"
    "                else if (lb < tlb2) { tlb2 = lb; }\n"
    "            }\n"
    "            float pbd = simd_shuffle_xor(tbd, 16u);\n"
    "            uint pbk = simd_shuffle_xor(tbk, 16u);\n"
    "            float plb1 = simd_shuffle_xor(tlb1, 16u);\n"
    "            uint pk1 = simd_shuffle_xor(tk1, 16u);\n"
    "            float plb2 = simd_shuffle_xor(tlb2, 16u);\n"
    "            if (sgl >= 16u) {\n"
    "                km_merge_cand(bd, bk, lb1, k1, lb2, pbd, pbk, plb1, pk1, plb2);\n"
    "                km_merge_cand(bd, bk, lb1, k1, lb2, tbd, tbk, tlb1, tk1, tlb2);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    // Cross-simdgroup final merge (sg 1 -> sg 0, sg 3 -> sg 2).\n"
    "    if ((sg & 1u) != 0u) {\n"
    "        uint base = ((sg >> 1) * 32u + sgl) * 5u;\n"
    "        smem[base + 0u] = bd;\n"
    "        smem[base + 1u] = as_type<float>(bk);\n"
    "        smem[base + 2u] = lb1;\n"
    "        smem[base + 3u] = as_type<float>(k1);\n"
    "        smem[base + 4u] = lb2;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    if ((sg & 1u) == 0u) {\n"
    "        const uint lr = r_base + my_loc_r;\n"
    "        if (lr >= P.n_count) return;\n"
    "        uint base = my_loc_r * 5u;\n"
    "        km_merge_cand(bd, bk, lb1, k1, lb2,\n"
    "                      smem[base + 0u], as_type<uint>(smem[base + 1u]),\n"
    "                      smem[base + 2u], as_type<uint>(smem[base + 3u]),\n"
    "                      smem[base + 4u]);\n"
    "        const uint gi = P.n_start + lr;\n"
    "        labels[gi] = bk;\n"
    "        const float canon_d = (bd == 0.0f) ? 0.0f : bd;\n"
    "        if (P.has_min_dist != 0u) min_dist[gi] = canon_d;\n"
    "        const float berr = P.err_eps * (my_xn2 + cn2[bk]);\n"
    "        if (bk != k1 || lb2 <= bd + berr) {\n"
    "            uint pos = atomic_fetch_add_explicit(&st->suspect_cnt, 1u,\n"
    "                                                 memory_order_relaxed);\n"
    "            suspects[pos] = uint2(gi, 1u);\n"
    "        } else if (bd < 64.0f * berr) {\n"
    "            uint pos = atomic_fetch_add_explicit(&st->suspect_cnt, 1u,\n"
    "                                                 memory_order_relaxed);\n"
    "            suspects[pos] = uint2(gi, 0u);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void km_prep_refine_f32(\n"
    "    device KmState *st [[buffer(0)]],\n"
    "    constant KmParams &P [[buffer(1)]],\n"
    "    uint tid [[thread_position_in_grid]]) {\n"
    "    if (tid != 0u) return;\n"
    "    if (P.iter_idx > 0u && st->converged != 0u) {\n"
    "        st->refine_ind[0] = 0u;\n"
    "        return;\n"
    "    }\n"
    "    uint cnt = atomic_load_explicit(&st->suspect_cnt, memory_order_relaxed);\n"
    "    st->refine_ind[0] = cnt;\n"
    "    st->refine_ind[1] = 1u;\n"
    "    st->refine_ind[2] = 1u;\n"
    "}\n"
    "\n"
    "// Indirectly dispatched ONLY for cancellation/tie suspect rows.\n"
    "kernel void km_refine_direct_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *C [[buffer(1)]],\n"
    "    device uint *labels [[buffer(2)]],\n"
    "    device float *min_dist [[buffer(3)]],\n"
    "    const device uint2 *suspects [[buffer(4)]],\n"
    "    constant KmParams &P [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float red_d[4];\n"
    "    threadgroup uint red_k[4];\n"
    "    const uint2 entry = suspects[tgid];\n"
    "    const uint gi = entry.x;\n"
    "    const uint full_k = entry.y;\n"
    "    const uint d = P.d;\n"
    "    const device float *xr = X + (ulong)gi * d;\n"
    "    if (full_k == 0u) {\n"
    "        const uint bk = labels[gi];\n"
    "        const device float *cr = C + (ulong)bk * d;\n"
    "        float acc = 0.0f;\n"
    "        for (uint q = lid; q < d; q += 128u) {\n"
    "            float df = xr[q] - cr[q];\n"
    "            acc = fma(df, df, acc);\n"
    "        }\n"
    "        acc = simd_sum(acc);\n"
    "        if (sgl == 0u) red_d[sg] = acc;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid == 0u && P.has_min_dist != 0u) {\n"
    "            float tot = (red_d[0] + red_d[1]) + (red_d[2] + red_d[3]);\n"
    "            min_dist[gi] = tot <= 0.0f ? 0.0f : tot;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    float best_d = INFINITY;\n"
    "    uint best_k = 0u;\n"
    "    for (uint kj = sg; kj < P.k; kj += 4u) {\n"
    "        const device float *cr = C + (ulong)kj * d;\n"
    "        float acc = 0.0f;\n"
    "        for (uint q = sgl; q < d; q += 32u) {\n"
    "            float df = xr[q] - cr[q];\n"
    "            acc = fma(df, df, acc);\n"
    "        }\n"
    "        acc = simd_sum(acc);\n"
    "        if (sgl == 0u) {\n"
    "            if (acc < best_d || (acc == best_d && kj < best_k)) {\n"
    "                best_d = acc; best_k = kj;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (sgl == 0u) { red_d[sg] = best_d; red_k[sg] = best_k; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float fd = INFINITY;\n"
    "        uint fk = 0u;\n"
    "        for (uint u = 0u; u < 4u; u++) {\n"
    "            if (red_d[u] < fd || (red_d[u] == fd && red_k[u] < fk)) {\n"
    "                fd = red_d[u]; fk = red_k[u];\n"
    "            }\n"
    "        }\n"
    "        labels[gi] = fk;\n"
    "        if (P.has_min_dist != 0u) min_dist[gi] = fd <= 0.0f ? 0.0f : fd;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Inertia-only reduction (for standalone assign info->inertia).\n"
    "kernel void km_reduce_inertia_f32(\n"
    "    const device float *min_dist [[buffer(0)]],\n"
    "    device float2 *part_in [[buffer(1)]],\n"
    "    constant KmParams &P [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float2 sbuf[8];\n"
    "    const uint np = P.n_parts;\n"
    "    const uint r0 = P.n_start + uint(((ulong)tgid * P.n_count) / np);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(tgid + 1u) * P.n_count) / np);\n"
    "    float2 acc = float2(0.0f);\n"
    "    for (uint i = r0 + lid; i < r1; i += 256u) {\n"
    "        acc = twosum_add(acc, min_dist[i]);\n"
    "    }\n"
    "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
    "        float ox = simd_shuffle_down(acc.x, off);\n"
    "        float oy = simd_shuffle_down(acc.y, off);\n"
    "        acc = twosum_pair(acc, float2(ox, oy));\n"
    "    }\n"
    "    if (sgl == 0u) sbuf[sg] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float2 tot = float2(0.0f);\n"
    "        for (uint u = 0u; u < 8u; u++) tot = twosum_pair(tot, sbuf[u]);\n"
    "        part_in[tgid] = tot;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void km_reduce_inertia_final_f32(\n"
    "    const device float2 *part_in [[buffer(0)]],\n"
    "    device KmState *st [[buffer(1)]],\n"
    "    constant KmParams &P [[buffer(2)]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    if (lid != 0u) return;\n"
    "    float2 tot = float2(0.0f);\n"
    "    for (uint p = 0u; p < P.n_parts; p++) tot = twosum_pair(tot, part_in[p]);\n"
    "    st->inertia_hi = tot.x;\n"
    "    st->inertia_lo = tot.y;\n"
    "}\n"
    "\n"
    "// Deterministic zero-atomic 2D-tiled M-step accumulation.\n"
    "// Grid: (P, ceil(D/128)), 128 threads/TG.\n"
    "kernel void km_accum_part_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device uint *labels [[buffer(1)]],\n"
    "    const device float *min_dist [[buffer(2)]],\n"
    "    device float *part_sum [[buffer(3)]],\n"
    "    device uint *part_cnt [[buffer(4)]],\n"
    "    device float2 *part_in [[buffer(5)]],\n"
    "    device float *part_far_d [[buffer(6)]],\n"
    "    device uint *part_far_i [[buffer(7)]],\n"
    "    device KmState *st [[buffer(8)]],\n"
    "    constant KmParams &P [[buffer(9)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    if (P.iter_idx > 0u && st->converged != 0u) return;\n"
    "    threadgroup uint tg_lbl[128];\n"
    "    threadgroup atomic_uint tg_cnt[1024];\n"
    "    threadgroup float2 s_in[4];\n"
    "    threadgroup float s_fd[4];\n"
    "    threadgroup uint s_fi[4];\n"
    "\n"
    "    const uint p = tgid.x;\n"
    "    const uint d_tile = tgid.y;\n"
    "    const uint my_d = d_tile * 128u + lid;\n"
    "    const uint k = P.k;\n"
    "    const uint d = P.d;\n"
    "    const uint np = P.n_parts;\n"
    "    const uint r0 = P.n_start + uint(((ulong)p * P.n_count) / np);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(p + 1u) * P.n_count) / np);\n"
    "    device float *psum = part_sum + (ulong)p * (ulong)k * d;\n"
    "    device uint *pcnt = part_cnt + (ulong)p * k;\n"
    "    const bool use_tg_cnt = (d_tile == 0u && k <= 1024u);\n"
    "\n"
    "    if (my_d < d) {\n"
    "        for (uint j = 0u; j < k; j++) psum[(ulong)j * d + my_d] = 0.0f;\n"
    "    }\n"
    "    if (d_tile == 0u) {\n"
    "        if (use_tg_cnt) {\n"
    "            for (uint j = lid; j < k; j += 128u) {\n"
    "                atomic_store_explicit(&tg_cnt[j], 0u, memory_order_relaxed);\n"
    "            }\n"
    "        } else {\n"
    "            for (uint j = lid; j < k; j += 128u) pcnt[j] = 0u;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float2 in_acc = float2(0.0f);\n"
    "    float far_d = -1.0f;\n"
    "    uint far_i = r0;\n"
    "\n"
    "    for (uint base = r0; base < r1; base += 128u) {\n"
    "        const uint cnt = min(128u, r1 - base);\n"
    "        if (lid < cnt) {\n"
    "            const uint lbl_i = labels[base + lid];\n"
    "            tg_lbl[lid] = lbl_i;\n"
    "            if (d_tile == 0u) {\n"
    "                if (use_tg_cnt) {\n"
    "                    atomic_fetch_add_explicit(&tg_cnt[lbl_i], 1u, memory_order_relaxed);\n"
    "                }\n"
    "                float md = min_dist[base + lid];\n"
    "                in_acc = twosum_add(in_acc, md);\n"
    "                if (md > far_d || (md == far_d && (base + lid) < far_i)) {\n"
    "                    far_d = md; far_i = base + lid;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (my_d < d) {\n"
    "            for (uint u = 0u; u < cnt; u++) {\n"
    "                const uint lbl = tg_lbl[u];\n"
    "                psum[(ulong)lbl * d + my_d] += X[(ulong)(base + u) * d + my_d];\n"
    "            }\n"
    "        }\n"
    "        if (d_tile == 0u && !use_tg_cnt && lid == 0u) {\n"
    "            for (uint u = 0u; u < cnt; u++) pcnt[tg_lbl[u]] += 1u;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (use_tg_cnt) {\n"
    "        for (uint j = lid; j < k; j += 128u) {\n"
    "            pcnt[j] = atomic_load_explicit(&tg_cnt[j], memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    if (d_tile == 0u) {\n"
    "        for (uint off = 16u; off > 0u; off >>= 1u) {\n"
    "            float ox = simd_shuffle_down(in_acc.x, off);\n"
    "            float oy = simd_shuffle_down(in_acc.y, off);\n"
    "            in_acc = twosum_pair(in_acc, float2(ox, oy));\n"
    "            float ofd = simd_shuffle_down(far_d, off);\n"
    "            uint ofi = simd_shuffle_down(far_i, off);\n"
    "            if (ofd > far_d || (ofd == far_d && ofi < far_i)) {\n"
    "                far_d = ofd; far_i = ofi;\n"
    "            }\n"
    "        }\n"
    "        if (sgl == 0u) { s_in[sg] = in_acc; s_fd[sg] = far_d; s_fi[sg] = far_i; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid == 0u) {\n"
    "            float2 ti = float2(0.0f);\n"
    "            float tfd = -1.0f;\n"
    "            uint tfi = r0;\n"
    "            for (uint u = 0u; u < 4u; u++) {\n"
    "                ti = twosum_pair(ti, s_in[u]);\n"
    "                if (s_fd[u] > tfd || (s_fd[u] == tfd && s_fi[u] < tfi)) {\n"
    "                    tfd = s_fd[u]; tfi = s_fi[u];\n"
    "                }\n"
    "            }\n"
    "            part_in[p] = ti;\n"
    "            part_far_d[p] = tfd;\n"
    "            part_far_i[p] = tfi;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Reduces P partitions into updated centroids C_out (or partial sums for HETERO).\n"
    "kernel void km_mstep_reduce_f32(\n"
    "    const device float *part_sum [[buffer(0)]],\n"
    "    const device uint *part_cnt [[buffer(1)]],\n"
    "    device float *C_io [[buffer(2)]],\n"
    "    device float *shift_sq [[buffer(3)]],\n"
    "    device uint *empty_mask [[buffer(4)]],\n"
    "    device KmState *st [[buffer(5)]],\n"
    "    constant KmParams &P [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    if (P.iter_idx > 0u && st->converged != 0u) return;\n"
    "    threadgroup float sbuf[4];\n"
    "    const uint kj = tgid;\n"
    "    if (kj >= P.k) return;\n"
    "    const uint d = P.d;\n"
    "    const uint np = P.n_parts;\n"
    "    const ulong kd_stride = (ulong)P.k * d;\n"
    "\n"
    "    uint tot_cnt = 0u;\n"
    "    for (uint p = 0u; p < np; p++) tot_cnt += part_cnt[(ulong)p * P.k + kj];\n"
    "    if (lid == 0u) empty_mask[kj] = (tot_cnt == 0u) ? 1u : 0u;\n"
    "    if (tot_cnt == 0u) {\n"
    "        if (lid == 0u) shift_sq[kj] = 0.0f;\n"
    "        return;\n"
    "    }\n"
    "    const float inv_cnt = 1.0f / float(tot_cnt);\n"
    "    float sh = 0.0f;\n"
    "    device float *cj = C_io + (ulong)kj * d;\n"
    "    for (uint q = lid; q < d; q += 128u) {\n"
    "        float2 acc = float2(0.0f);\n"
    "        for (uint p = 0u; p < np; p++) {\n"
    "            acc = twosum_add(acc, part_sum[(ulong)p * kd_stride + (ulong)kj * d + q]);\n"
    "        }\n"
    "        float nv = (acc.x + acc.y) * inv_cnt;\n"
    "        float df = nv - cj[q];\n"
    "        sh = fma(df, df, sh);\n"
    "        cj[q] = nv;\n"
    "    }\n"
    "    sh = simd_sum(sh);\n"
    "    if (sgl == 0u) sbuf[sg] = sh;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) shift_sq[kj] = (sbuf[0] + sbuf[1]) + (sbuf[2] + sbuf[3]);\n"
    "}\n"
    "\n"
    "// Partial reduction for HETERO: outputs float2 compensated sums + uint counts.\n"
    "kernel void km_reduce_partial_f32(\n"
    "    const device float *part_sum [[buffer(0)]],\n"
    "    const device uint *part_cnt [[buffer(1)]],\n"
    "    const device float2 *part_in [[buffer(2)]],\n"
    "    const device float *part_far_d [[buffer(3)]],\n"
    "    const device uint *part_far_i [[buffer(4)]],\n"
    "    device float2 *out_sum [[buffer(5)]],\n"
    "    device uint *out_cnt [[buffer(6)]],\n"
    "    device KmState *st [[buffer(7)]],\n"
    "    constant KmParams &P [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    const uint kj = tgid;\n"
    "    if (kj >= P.k) return;\n"
    "    const uint d = P.d;\n"
    "    const uint np = P.n_parts;\n"
    "    const ulong kd_stride = (ulong)P.k * d;\n"
    "    if (lid == 0u) {\n"
    "        uint tot = 0u;\n"
    "        for (uint p = 0u; p < np; p++) tot += part_cnt[(ulong)p * P.k + kj];\n"
    "        out_cnt[kj] = tot;\n"
    "        if (kj == 0u) {\n"
    "            float2 ti = float2(0.0f);\n"
    "            float tfd = -1.0f;\n"
    "            uint tfi = P.n_start;\n"
    "            for (uint p = 0u; p < np; p++) {\n"
    "                ti = twosum_pair(ti, part_in[p]);\n"
    "                if (part_far_d[p] > tfd ||\n"
    "                    (part_far_d[p] == tfd && part_far_i[p] < tfi)) {\n"
    "                    tfd = part_far_d[p]; tfi = part_far_i[p];\n"
    "                }\n"
    "            }\n"
    "            st->inertia_hi = ti.x; st->inertia_lo = ti.y;\n"
    "            st->far_dist = tfd; st->far_idx = tfi;\n"
    "        }\n"
    "    }\n"
    "    for (uint q = lid; q < d; q += 128u) {\n"
    "        float2 acc = float2(0.0f);\n"
    "        for (uint p = 0u; p < np; p++) {\n"
    "            acc = twosum_add(acc, part_sum[(ulong)p * kd_stride + (ulong)kj * d + q]);\n"
    "        }\n"
    "        out_sum[(ulong)kj * d + q] = acc;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void km_mstep_check_f32(\n"
    "    const device float *shift_sq [[buffer(0)]],\n"
    "    const device uint *empty_mask [[buffer(1)]],\n"
    "    const device float2 *part_in [[buffer(2)]],\n"
    "    const device float *part_far_d [[buffer(3)]],\n"
    "    const device uint *part_far_i [[buffer(4)]],\n"
    "    device uint *empty_list [[buffer(5)]],\n"
    "    device KmState *st [[buffer(6)]],\n"
    "    constant KmParams &P [[buffer(7)]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    if (lid != 0u) return;\n"
    "    if (P.iter_idx > 0u && st->converged != 0u) {\n"
    "        st->empty_ind[0] = 0u;\n"
    "        return;\n"
    "    }\n"
    "    float2 ti = float2(0.0f);\n"
    "    float tfd = -1.0f;\n"
    "    uint tfi = P.n_start;\n"
    "    for (uint p = 0u; p < P.n_parts; p++) {\n"
    "        ti = twosum_pair(ti, part_in[p]);\n"
    "        if (part_far_d[p] > tfd || (part_far_d[p] == tfd && part_far_i[p] < tfi)) {\n"
    "            tfd = part_far_d[p]; tfi = part_far_i[p];\n"
    "        }\n"
    "    }\n"
    "    st->inertia_hi = ti.x; st->inertia_lo = ti.y;\n"
    "    st->far_dist = tfd; st->far_idx = tfi;\n"
    "    float msh = 0.0f;\n"
    "    uint ne = 0u;\n"
    "    for (uint j = 0u; j < P.k; j++) {\n"
    "        if (empty_mask[j] != 0u) empty_list[ne++] = j;\n"
    "        if (shift_sq[j] > msh) msh = shift_sq[j];\n"
    "    }\n"
    "    st->n_empty = ne;\n"
    "    st->empty_total += ne;\n"
    "    st->max_shift_sq = msh;\n"
    "    st->iters_done = P.iter_idx + 1u;\n"
    "    if (ne > 0u) {\n"
    "        st->empty_ind[0] = 1u;\n"
    "        st->empty_ind[1] = 1u;\n"
    "        st->empty_ind[2] = 1u;\n"
    "    } else {\n"
    "        st->empty_ind[0] = 0u;\n"
    "        if (P.fixed_iters == 0u && msh <= P.tol_sq) st->converged = 1u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void km_empty_recover_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    device float *C_io [[buffer(1)]],\n"
    "    device float *min_dist_work [[buffer(2)]],\n"
    "    const device uint *empty_list [[buffer(3)]],\n"
    "    device KmState *st [[buffer(4)]],\n"
    "    constant KmParams &P [[buffer(5)]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float s_fd[8];\n"
    "    threadgroup uint s_fi[8];\n"
    "    threadgroup float s_sh[8];\n"
    "    threadgroup uint chosen_i;\n"
    "    const uint ne = st->n_empty;\n"
    "    const uint d = P.d;\n"
    "    for (uint e = 0u; e < ne; e++) {\n"
    "        const uint kj = empty_list[e];\n"
    "        if (e == 0u) {\n"
    "            if (lid == 0u) chosen_i = st->far_idx;\n"
    "        } else {\n"
    "            float fd = -1.0f;\n"
    "            uint fi = P.n_start;\n"
    "            for (uint i = lid; i < P.n_count; i += 256u) {\n"
    "                float v = min_dist_work[P.n_start + i];\n"
    "                if (v > fd || (v == fd && (P.n_start + i) < fi)) {\n"
    "                    fd = v; fi = P.n_start + i;\n"
    "                }\n"
    "            }\n"
    "            for (uint off = 16u; off > 0u; off >>= 1u) {\n"
    "                float ofd = simd_shuffle_down(fd, off);\n"
    "                uint ofi = simd_shuffle_down(fi, off);\n"
    "                if (ofd > fd || (ofd == fd && ofi < fi)) { fd = ofd; fi = ofi; }\n"
    "            }\n"
    "            if (sgl == 0u) { s_fd[sg] = fd; s_fi[sg] = fi; }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (lid == 0u) {\n"
    "                float bfd = -1.0f; uint bfi = P.n_start;\n"
    "                for (uint u = 0u; u < 8u; u++) {\n"
    "                    if (s_fd[u] > bfd || (s_fd[u] == bfd && s_fi[u] < bfi)) {\n"
    "                        bfd = s_fd[u]; bfi = s_fi[u];\n"
    "                    }\n"
    "                }\n"
    "                chosen_i = (bfd < 0.0f) ? (P.n_start + (kj % P.n_count)) : bfi;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const uint pick = chosen_i;\n"
    "        if (lid == 0u) min_dist_work[pick] = -1.0f;\n"
    "        float sh = 0.0f;\n"
    "        const device float *xp = X + (ulong)pick * d;\n"
    "        device float *cj = C_io + (ulong)kj * d;\n"
    "        for (uint q = lid; q < d; q += 256u) {\n"
    "            float nv = xp[q];\n"
    "            float df = nv - cj[q];\n"
    "            sh = fma(df, df, sh);\n"
    "            cj[q] = nv;\n"
    "        }\n"
    "        sh = simd_sum(sh);\n"
    "        if (sgl == 0u) s_sh[sg] = sh;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (lid == 0u) {\n"
    "            float tot = ((s_sh[0] + s_sh[1]) + (s_sh[2] + s_sh[3])) +\n"
    "                        ((s_sh[4] + s_sh[5]) + (s_sh[6] + s_sh[7]));\n"
    "            if (tot > st->max_shift_sq) st->max_shift_sq = tot;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (lid == 0u && P.fixed_iters == 0u && st->max_shift_sq <= P.tol_sq) {\n"
    "        st->converged = 1u;\n"
    "    }\n"
    "}\n"
    "\n"
    "// K-Means++ O(N*D) incremental min_d2 update + partial sum.\n"
    "kernel void kmpp_update_d2_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *center [[buffer(1)]],\n"
    "    device float *min_d2 [[buffer(2)]],\n"
    "    device float2 *part_sum [[buffer(3)]],\n"
    "    constant KmParams &P [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float2 sbuf[4];\n"
    "    const uint np = P.n_parts;\n"
    "    const uint r0 = P.n_start + uint(((ulong)tgid * P.n_count) / np);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(tgid + 1u) * P.n_count) / np);\n"
    "    const uint d = P.d;\n"
    "    float2 acc = float2(0.0f);\n"
    "    for (uint r = r0 + sg; r < r1; r += 4u) {\n"
    "        const device float *xr = X + (ulong)r * d;\n"
    "        float dist = 0.0f;\n"
    "        for (uint q = sgl; q < d; q += 32u) {\n"
    "            float df = xr[q] - center[q];\n"
    "            dist = fma(df, df, dist);\n"
    "        }\n"
    "        dist = simd_sum(dist);\n"
    "        if (sgl == 0u) {\n"
    "            dist = dist <= 0.0f ? 0.0f : dist;\n"
    "            float md = (P.is_first != 0u) ? dist : min(min_d2[r], dist);\n"
    "            min_d2[r] = md;\n"
    "            acc = twosum_add(acc, md);\n"
    "        }\n"
    "    }\n"
    "    if (sgl == 0u) sbuf[sg] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float2 tot = twosum_pair(twosum_pair(sbuf[0], sbuf[1]),\n"
    "                                 twosum_pair(sbuf[2], sbuf[3]));\n"
    "        part_sum[tgid] = tot;\n"
    "    }\n"
    "}\n"
    "\n"
    "// K-Means++ greedy multi-trial potential evaluation.\n"
    "kernel void kmpp_trial_pot_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *min_d2 [[buffer(1)]],\n"
    "    const device uint *cands [[buffer(2)]],\n"
    "    device float2 *part_pots [[buffer(3)]],\n"
    "    constant KmParams &P [[buffer(4)]], // P.k = n_trials\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float2 sbuf[4];\n"
    "    const uint p = tgid.x;\n"
    "    const uint t = tgid.y;\n"
    "    const uint np = P.n_parts;\n"
    "    const uint r0 = P.n_start + uint(((ulong)p * P.n_count) / np);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(p + 1u) * P.n_count) / np);\n"
    "    const uint d = P.d;\n"
    "    const device float *ct = X + (ulong)cands[t] * d;\n"
    "    float2 acc = float2(0.0f);\n"
    "    for (uint r = r0 + sg; r < r1; r += 4u) {\n"
    "        const device float *xr = X + (ulong)r * d;\n"
    "        float dist = 0.0f;\n"
    "        for (uint q = sgl; q < d; q += 32u) {\n"
    "            float df = xr[q] - ct[q];\n"
    "            dist = fma(df, df, dist);\n"
    "        }\n"
    "        dist = simd_sum(dist);\n"
    "        if (sgl == 0u) {\n"
    "            float md = min(min_d2[r], max(0.0f, dist));\n"
    "            acc = twosum_add(acc, md);\n"
    "        }\n"
    "    }\n"
    "    if (sgl == 0u) sbuf[sg] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float2 tot = twosum_pair(twosum_pair(sbuf[0], sbuf[1]),\n"
    "                                 twosum_pair(sbuf[2], sbuf[3]));\n"
    "        part_pots[(ulong)t * np + p] = tot;\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part B:
// Zero-Materialization Fused Diagonal GMM EM + Single-Pass Logistic Regression
// ---------------------------------------------------------------------------

static NSString *const kClusterMslPartB = @
    "struct GmmParams {\n"
    "    uint n_start;\n"
    "    uint n_count;\n"
    "    uint k;\n"
    "    uint d;\n"
    "    uint n_parts;\n"
    "    uint fixed_iters;\n"
    "    uint iter_idx;\n"
    "    uint has_ll_out;\n"
    "    float reg_covar;\n"
    "    float tol;\n"
    "    uint total_n;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "struct GmmState {\n"
    "    uint fused64_ind[4];\n"
    "    uint fused128_ind[4];\n"
    "    uint fusedgen_ind[4];\n"
    "    uint direct_ind[4];\n"
    "    uint use_direct;\n"
    "    uint converged;\n"
    "    uint iters_done;\n"
    "    uint pad0;\n"
    "    float ll_hi;\n"
    "    float ll_lo;\n"
    "    float prev_ll_hi;\n"
    "    float prev_ll_lo;\n"
    "    float ll_change;\n"
    "    float pad1;\n"
    "    float pad2;\n"
    "    float pad3;\n"
    "};\n"
    "\n"
    "struct LrParams {\n"
    "    uint n_start;\n"
    "    uint n_count;\n"
    "    uint d;\n"
    "    uint ntg;\n"
    "    uint no_intercept;\n"
    "    uint has_scalars;\n"
    "    uint total_n;\n"
    "    uint pad0;\n"
    "    float b;\n"
    "    float lambda;\n"
    "    float pad1;\n"
    "    float pad2;\n"
    "};\n"
    "\n"
    "constant float kLog2Pi = 1.83787706640934548f;\n"
    "constant float kGmmDirectThresh = 4096.0f;\n"
    "\n"
    "static inline float stable_log1p_pos(float e) {\n"
    "    return (e < 1e-4f) ? fma(-0.5f * e, e, e) : log(1.0f + e);\n"
    "}\n"
    "\n"
    "// Prepares global mean shift mu_g, precision matrices W_B/W_A, constants,\n"
    "// and indirect dispatch selection for fused vs direct GMM EM.\n"
    "kernel void gmm_prep_f32(\n"
    "    const device float *weights [[buffer(0)]],\n"
    "    const device float *means [[buffer(1)]],\n"
    "    const device float *vars [[buffer(2)]],\n"
    "    device float *mu_g [[buffer(3)]],\n"
    "    device float *wb [[buffer(4)]],\n"
    "    device float *wa [[buffer(5)]],\n"
    "    device float *inv_var [[buffer(6)]],\n"
    "    device float *log_const [[buffer(7)]],\n"
    "    device float *c_quad [[buffer(8)]],\n"
    "    device GmmState *st [[buffer(9)]],\n"
    "    constant GmmParams &P [[buffer(10)]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float tg_max_q[4];\n"
    "    if (lid == 0u && P.iter_idx == 0u) {\n"
    "        st->converged = 0u;\n"
    "        st->iters_done = 0u;\n"
    "        st->ll_hi = 0.0f; st->ll_lo = 0.0f;\n"
    "        st->prev_ll_hi = 0.0f; st->prev_ll_lo = 0.0f;\n"
    "        st->ll_change = 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (P.iter_idx > 0u && st->converged != 0u) {\n"
    "        if (lid == 0u) {\n"
    "            st->fused64_ind[0] = 0u; st->fused128_ind[0] = 0u;\n"
    "            st->fusedgen_ind[0] = 0u; st->direct_ind[0] = 0u;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    const uint k = P.k;\n"
    "    const uint d = P.d;\n"
    "    const float inv_k = 1.0f / float(k);\n"
    "    for (uint q = lid; q < d; q += 128u) {\n"
    "        float2 sm = float2(0.0f);\n"
    "        for (uint c = 0u; c < k; c++) sm = twosum_add(sm, means[(ulong)c * d + q]);\n"
    "        mu_g[q] = (sm.x + sm.y) * inv_k;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "\n"
    "    float my_max_q = 0.0f;\n"
    "    for (uint c = lid; c < k; c += 128u) {\n"
    "        float lw = log(max(weights[c], 1e-30f));\n"
    "        float2 ldet = float2(0.0f);\n"
    "        float2 qmu = float2(0.0f);\n"
    "        for (uint q = 0u; q < d; q++) {\n"
    "            ulong idx = (ulong)c * d + q;\n"
    "            float v = max(vars[idx], P.reg_covar);\n"
    "            float iv = 1.0f / v;\n"
    "            inv_var[idx] = iv;\n"
    "            ldet = twosum_add(ldet, kLog2Pi + log(v));\n"
    "            float ms = means[idx] - mu_g[q];\n"
    "            wb[idx] = ms * iv;\n"
    "            wa[idx] = -0.5f * iv;\n"
    "            float mq = (ms * ms) * iv;\n"
    "            if (mq > my_max_q) my_max_q = mq;\n"
    "            qmu = twosum_add(qmu, mq);\n"
    "        }\n"
    "        float ld_v = ldet.x + ldet.y;\n"
    "        float qm_v = qmu.x + qmu.y;\n"
    "        log_const[c] = lw - 0.5f * ld_v;\n"
    "        c_quad[c] = lw - 0.5f * (ld_v + qm_v);\n"
    "    }\n"
    "    my_max_q = simd_max(my_max_q);\n"
    "    if (sgl == 0u) tg_max_q[sg] = my_max_q;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float mq = max(max(tg_max_q[0], tg_max_q[1]),\n"
    "                       max(tg_max_q[2], tg_max_q[3]));\n"
    "        uint use_dir = (mq > kGmmDirectThresh || d < 8u || k < 4u) ? 1u : 0u;\n"
    "        st->use_direct = use_dir;\n"
    "        st->fused64_ind[0] = 0u;  st->fused64_ind[1] = 1u;  st->fused64_ind[2] = 1u;\n"
    "        st->fused128_ind[0] = 0u; st->fused128_ind[1] = 1u; st->fused128_ind[2] = 1u;\n"
    "        st->fusedgen_ind[0] = 0u; st->fusedgen_ind[1] = 1u; st->fusedgen_ind[2] = 1u;\n"
    "        st->direct_ind[0] = 0u;   st->direct_ind[1] = 1u;   st->direct_ind[2] = 1u;\n"
    "        if (use_dir != 0u) {\n"
    "            st->direct_ind[0] = P.n_parts;\n"
    "        } else if (k <= 64u) {\n"
    "            st->fused64_ind[0] = P.n_parts;\n"
    "        } else if (k <= 128u) {\n"
    "            st->fused128_ind[0] = P.n_parts;\n"
    "        } else {\n"
    "            st->fusedgen_ind[0] = P.n_parts;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Helper macro: 4x4 named-scalar simdgroup_float8x8 step over BK=16.\n"
    "#define GMM_MMA_4X4_STEP(SA, STR_A, SB, STR_B, SGR, SGC) \\\n"
    "    for (uint kk = 0u; kk < 16u; kk += 8u) { \\\n"
    "        simdgroup_float8x8 a0, a1, a2, a3, b0, b1; \\\n"
    "        simdgroup_load(a0, (SA) + ((SGR) +  0u) * (STR_A) + kk, (STR_A)); \\\n"
    "        simdgroup_load(a1, (SA) + ((SGR) +  8u) * (STR_A) + kk, (STR_A)); \\\n"
    "        simdgroup_load(a2, (SA) + ((SGR) + 16u) * (STR_A) + kk, (STR_A)); \\\n"
    "        simdgroup_load(a3, (SA) + ((SGR) + 24u) * (STR_A) + kk, (STR_A)); \\\n"
    "        simdgroup_load(b0, (SB) + kk * (STR_B) + (SGC) +  0u, (STR_B)); \\\n"
    "        simdgroup_load(b1, (SB) + kk * (STR_B) + (SGC) +  8u, (STR_B)); \\\n"
    "        simdgroup_multiply_accumulate(c00, a0, b0, c00); \\\n"
    "        simdgroup_multiply_accumulate(c10, a1, b0, c10); \\\n"
    "        simdgroup_multiply_accumulate(c20, a2, b0, c20); \\\n"
    "        simdgroup_multiply_accumulate(c30, a3, b0, c30); \\\n"
    "        simdgroup_load(b0, (SB) + kk * (STR_B) + (SGC) + 16u, (STR_B)); \\\n"
    "        simdgroup_multiply_accumulate(c01, a0, b1, c01); \\\n"
    "        simdgroup_multiply_accumulate(c11, a1, b1, c11); \\\n"
    "        simdgroup_multiply_accumulate(c21, a2, b1, c21); \\\n"
    "        simdgroup_multiply_accumulate(c31, a3, b1, c31); \\\n"
    "        simdgroup_load(b1, (SB) + kk * (STR_B) + (SGC) + 24u, (STR_B)); \\\n"
    "        simdgroup_multiply_accumulate(c02, a0, b0, c02); \\\n"
    "        simdgroup_multiply_accumulate(c12, a1, b0, c12); \\\n"
    "        simdgroup_multiply_accumulate(c22, a2, b0, c22); \\\n"
    "        simdgroup_multiply_accumulate(c32, a3, b0, c32); \\\n"
    "        simdgroup_multiply_accumulate(c03, a0, b1, c03); \\\n"
    "        simdgroup_multiply_accumulate(c13, a1, b1, c13); \\\n"
    "        simdgroup_multiply_accumulate(c23, a2, b1, c23); \\\n"
    "        simdgroup_multiply_accumulate(c33, a3, b1, c33); \\\n"
    "    }\n"
    "\n"
    "// Helper macro: 2x4 named-scalar simdgroup_float8x8 step over BK=16.\n"
    "#define GMM_MMA_2X4_STEP(SA, STR_A, SB, STR_B, SGR, SGC) \\\n"
    "    for (uint kk = 0u; kk < 16u; kk += 8u) { \\\n"
    "        simdgroup_float8x8 a0, a1, b0, b1; \\\n"
    "        simdgroup_load(a0, (SA) + ((SGR) + 0u) * (STR_A) + kk, (STR_A)); \\\n"
    "        simdgroup_load(a1, (SA) + ((SGR) + 8u) * (STR_A) + kk, (STR_A)); \\\n"
    "        simdgroup_load(b0, (SB) + kk * (STR_B) + (SGC) +  0u, (STR_B)); \\\n"
    "        simdgroup_load(b1, (SB) + kk * (STR_B) + (SGC) +  8u, (STR_B)); \\\n"
    "        simdgroup_multiply_accumulate(e00, a0, b0, e00); \\\n"
    "        simdgroup_multiply_accumulate(e10, a1, b0, e10); \\\n"
    "        simdgroup_load(b0, (SB) + kk * (STR_B) + (SGC) + 16u, (STR_B)); \\\n"
    "        simdgroup_multiply_accumulate(e01, a0, b1, e01); \\\n"
    "        simdgroup_multiply_accumulate(e11, a1, b1, e11); \\\n"
    "        simdgroup_load(b1, (SB) + kk * (STR_B) + (SGC) + 24u, (STR_B)); \\\n"
    "        simdgroup_multiply_accumulate(e02, a0, b0, e02); \\\n"
    "        simdgroup_multiply_accumulate(e12, a1, b0, e12); \\\n"
    "        simdgroup_multiply_accumulate(e03, a0, b1, e03); \\\n"
    "        simdgroup_multiply_accumulate(e13, a1, b1, e13); \\\n"
    "    }\n"
    "\n"
    "// 1-Pass Zero-Materialization Fused E+M for K <= 64 (BM=64, BN=64, 256 thr).\n"
    "// Keeps sum1 & sum2 100% persistent in simdgroup registers when D <= 64!\n"
    "kernel void gmm_em_fused_64_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *mu_g [[buffer(1)]],\n"
    "    const device float *wb [[buffer(2)]],\n"
    "    const device float *wa [[buffer(3)]],\n"
    "    const device float *c_quad [[buffer(4)]],\n"
    "    device float *part_nk [[buffer(5)]],\n"
    "    device float *part_s1 [[buffer(6)]],\n"
    "    device float *part_s2 [[buffer(7)]],\n"
    "    device float2 *part_ll [[buffer(8)]],\n"
    "    constant GmmParams &P [[buffer(9)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float smem[4096];    // 16 KiB: E-step A+B -> R[64][64] -> epilogue\n"
    "    threadgroup float smem_x[1040];  // 8*65 X' + 8*65 X'^2 (or 16*65 drain)\n"
    "    threadgroup float tg_cq[64];\n"
    "    threadgroup float tg_nk[64];\n"
    "    threadgroup float2 tg_ll[8];\n"
    "\n"
    "    const uint p = tgid;\n"
    "    const uint np = P.n_parts;\n"
    "    const uint k = P.k;\n"
    "    const uint d = P.d;\n"
    "    const uint r0 = P.n_start + uint(((ulong)p * P.n_count) / np);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(p + 1u) * P.n_count) / np);\n"
    "    const ulong kd = (ulong)k * d;\n"
    "    device float *pnk = part_nk + (ulong)p * k;\n"
    "    device float *ps1 = part_s1 + (ulong)p * kd;\n"
    "    device float *ps2 = part_s2 + (ulong)p * kd;\n"
    "\n"
    "    if (lid < 64u) {\n"
    "        tg_cq[lid] = (lid < k) ? c_quad[lid] : -1e30f;\n"
    "        tg_nk[lid] = 0.0f;\n"
    "    }\n"
    "    if (d > 64u) {\n"
    "        for (ulong idx = lid; idx < kd; idx += 256u) {\n"
    "            ps1[idx] = 0.0f;\n"
    "            ps2[idx] = 0.0f;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    const uint sg_r = (sg >> 1) * 16u;\n"
    "    const uint sg_c = (sg & 1u) * 32u;\n"
    "    threadgroup float *smem_a = smem;\n"
    "    threadgroup float *smem_b = smem + 1088u;\n"
    "    float2 ll_acc = float2(0.0f);\n"
    "    const bool d_aligned4 = ((d & 3u) == 0u);\n"
    "\n"
    "    simdgroup_float8x8 s1_00(0.0f), s1_01(0.0f), s1_02(0.0f), s1_03(0.0f);\n"
    "    simdgroup_float8x8 s1_10(0.0f), s1_11(0.0f), s1_12(0.0f), s1_13(0.0f);\n"
    "    simdgroup_float8x8 s2_00(0.0f), s2_01(0.0f), s2_02(0.0f), s2_03(0.0f);\n"
    "    simdgroup_float8x8 s2_10(0.0f), s2_11(0.0f), s2_12(0.0f), s2_13(0.0f);\n"
    "\n"
    "    for (uint base = r0; base < r1; base += 64u) {\n"
    "        const uint rows = min(64u, r1 - base);\n"
    "        simdgroup_float8x8 e00(0.0f), e01(0.0f), e02(0.0f), e03(0.0f);\n"
    "        simdgroup_float8x8 e10(0.0f), e11(0.0f), e12(0.0f), e13(0.0f);\n"
    "\n"
    "        const uint lr = lid >> 2;\n"
    "        const uint d4 = (lid & 3u) << 2;\n"
    "        for (uint d0 = 0u; d0 < d; d0 += 16u) {\n"
    "            const uint gd = d0 + d4;\n"
    "            float4 mg = float4(0.0f);\n"
    "            float4 xv = float4(0.0f);\n"
    "            float4 bv = float4(0.0f);\n"
    "            if (d_aligned4 && gd + 4u <= d) {\n"
    "                mg = *reinterpret_cast<const device float4 *>(mu_g + gd);\n"
    "                if (lr < rows) {\n"
    "                    xv = *reinterpret_cast<const device float4 *>(X + (ulong)(base + lr) * d + gd) - mg;\n"
    "                }\n"
    "                if (lr < k) {\n"
    "                    bv = *reinterpret_cast<const device float4 *>(wb + (ulong)lr * d + gd);\n"
    "                }\n"
    "            } else {\n"
    "                if (gd + 0u < d) mg.x = mu_g[gd + 0u];\n"
    "                if (gd + 1u < d) mg.y = mu_g[gd + 1u];\n"
    "                if (gd + 2u < d) mg.z = mu_g[gd + 2u];\n"
    "                if (gd + 3u < d) mg.w = mu_g[gd + 3u];\n"
    "                if (lr < rows) {\n"
    "                    const device float *xr = X + (ulong)(base + lr) * d;\n"
    "                    if (gd + 0u < d) xv.x = xr[gd + 0u] - mg.x;\n"
    "                    if (gd + 1u < d) xv.y = xr[gd + 1u] - mg.y;\n"
    "                    if (gd + 2u < d) xv.z = xr[gd + 2u] - mg.z;\n"
    "                    if (gd + 3u < d) xv.w = xr[gd + 3u] - mg.w;\n"
    "                }\n"
    "                if (lr < k) {\n"
    "                    const device float *br = wb + (ulong)lr * d;\n"
    "                    if (gd + 0u < d) bv.x = br[gd + 0u];\n"
    "                    if (gd + 1u < d) bv.y = br[gd + 1u];\n"
    "                    if (gd + 2u < d) bv.z = br[gd + 2u];\n"
    "                    if (gd + 3u < d) bv.w = br[gd + 3u];\n"
    "                }\n"
    "            }\n"
    "            threadgroup float *da = smem_a + lr * 17u + d4;\n"
    "            da[0] = xv.x; da[1] = xv.y; da[2] = xv.z; da[3] = xv.w;\n"
    "            smem_b[(d4 + 0u) * 65u + lr] = bv.x;\n"
    "            smem_b[(d4 + 1u) * 65u + lr] = bv.y;\n"
    "            smem_b[(d4 + 2u) * 65u + lr] = bv.z;\n"
    "            smem_b[(d4 + 3u) * 65u + lr] = bv.w;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            GMM_MMA_2X4_STEP(smem_a, 17u, smem_b, 65u, sg_r, sg_c)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "            float4 x2 = xv * xv;\n"
    "            float4 av = float4(0.0f);\n"
    "            if (lr < k) {\n"
    "                if (d_aligned4 && gd + 4u <= d) {\n"
    "                    av = *reinterpret_cast<const device float4 *>(wa + (ulong)lr * d + gd);\n"
    "                } else {\n"
    "                    const device float *ar = wa + (ulong)lr * d;\n"
    "                    if (gd + 0u < d) av.x = ar[gd + 0u];\n"
    "                    if (gd + 1u < d) av.y = ar[gd + 1u];\n"
    "                    if (gd + 2u < d) av.z = ar[gd + 2u];\n"
    "                    if (gd + 3u < d) av.w = ar[gd + 3u];\n"
    "                }\n"
    "            }\n"
    "            da[0] = x2.x; da[1] = x2.y; da[2] = x2.z; da[3] = x2.w;\n"
    "            smem_b[(d4 + 0u) * 65u + lr] = av.x;\n"
    "            smem_b[(d4 + 1u) * 65u + lr] = av.y;\n"
    "            smem_b[(d4 + 2u) * 65u + lr] = av.z;\n"
    "            smem_b[(d4 + 3u) * 65u + lr] = av.w;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            GMM_MMA_2X4_STEP(smem_a, 17u, smem_b, 65u, sg_r, sg_c)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "\n"
    "        simdgroup_store(e00, smem + (sg_r + 0u) * 64u + sg_c +  0u, 64u);\n"
    "        simdgroup_store(e01, smem + (sg_r + 0u) * 64u + sg_c +  8u, 64u);\n"
    "        simdgroup_store(e02, smem + (sg_r + 0u) * 64u + sg_c + 16u, 64u);\n"
    "        simdgroup_store(e03, smem + (sg_r + 0u) * 64u + sg_c + 24u, 64u);\n"
    "        simdgroup_store(e10, smem + (sg_r + 8u) * 64u + sg_c +  0u, 64u);\n"
    "        simdgroup_store(e11, smem + (sg_r + 8u) * 64u + sg_c +  8u, 64u);\n"
    "        simdgroup_store(e12, smem + (sg_r + 8u) * 64u + sg_c + 16u, 64u);\n"
    "        simdgroup_store(e13, smem + (sg_r + 8u) * 64u + sg_c + 24u, 64u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        // 4 threads/row (same simdgroup) -> LogSumExp -> normalized R[64][64].\n"
    "        {\n"
    "            const uint my_r = lid >> 2;\n"
    "            const uint q_c = (lid & 3u) * 16u;\n"
    "            threadgroup float *rr = smem + my_r * 64u + q_c;\n"
    "            if (my_r < rows) {\n"
    "                float mx = -INFINITY;\n"
    "                for (uint u = 0u; u < 16u; u++) {\n"
    "                    uint kc = q_c + u;\n"
    "                    float v = (kc < k) ? (rr[u] + tg_cq[kc]) : -INFINITY;\n"
    "                    rr[u] = v;\n"
    "                    if (v > mx) mx = v;\n"
    "                }\n"
    "                mx = max(mx, simd_shuffle_xor(mx, 1u));\n"
    "                mx = max(mx, simd_shuffle_xor(mx, 2u));\n"
    "                float se = 0.0f;\n"
    "                for (uint u = 0u; u < 16u; u++) {\n"
    "                    uint kc = q_c + u;\n"
    "                    float e = (kc < k) ? exp(rr[u] - mx) : 0.0f;\n"
    "                    rr[u] = e;\n"
    "                    se += e;\n"
    "                }\n"
    "                se = se + simd_shuffle_xor(se, 1u);\n"
    "                se = se + simd_shuffle_xor(se, 2u);\n"
    "                if ((lid & 3u) == 0u) {\n"
    "                    ll_acc = twosum_add(ll_acc, mx + log(se));\n"
    "                }\n"
    "                const float inv_s = 1.0f / se;\n"
    "                for (uint u = 0u; u < 16u; u++) rr[u] *= inv_s;\n"
    "            } else {\n"
    "                for (uint u = 0u; u < 16u; u++) rr[u] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (lid < k) {\n"
    "            float s = 0.0f;\n"
    "            for (uint r = 0u; r < rows; r++) s += smem[r * 64u + lid];\n"
    "            tg_nk[lid] += s;\n"
    "        }\n"
    "\n"
    "        // Fused single-pass M-step (sum1 and sum2 together in 1 read of X!).\n"
    "        if (d <= 64u) {\n"
    "            const uint ml = lid >> 5;\n"
    "            const uint dl = (lid & 31u) * 2u;\n"
    "            for (uint m0 = 0u; m0 < rows; m0 += 8u) {\n"
    "                float v0 = 0.0f, v1 = 0.0f;\n"
    "                if (m0 + ml < rows) {\n"
    "                    const device float *xr = X + (ulong)(base + m0 + ml) * d;\n"
    "                    if (dl + 0u < d) v0 = xr[dl + 0u] - mu_g[dl + 0u];\n"
    "                    if (dl + 1u < d) v1 = xr[dl + 1u] - mu_g[dl + 1u];\n"
    "                }\n"
    "                smem_x[ml * 65u + dl + 0u] = v0;\n"
    "                smem_x[ml * 65u + dl + 1u] = v1;\n"
    "                smem_x[520u + ml * 65u + dl + 0u] = v0 * v0;\n"
    "                smem_x[520u + ml * 65u + dl + 1u] = v1 * v1;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "                simdgroup_float8x8 a0, a1, b0, b1;\n"
    "                simdgroup_load(a0, smem + m0 * 64u + sg_r + 0u, 64u, ulong2(0, 0), true);\n"
    "                simdgroup_load(a1, smem + m0 * 64u + sg_r + 8u, 64u, ulong2(0, 0), true);\n"
    "                simdgroup_load(b0, smem_x + sg_c +  0u, 65u);\n"
    "                simdgroup_load(b1, smem_x + sg_c +  8u, 65u);\n"
    "                simdgroup_multiply_accumulate(s1_00, a0, b0, s1_00);\n"
    "                simdgroup_multiply_accumulate(s1_10, a1, b0, s1_10);\n"
    "                simdgroup_load(b0, smem_x + sg_c + 16u, 65u);\n"
    "                simdgroup_multiply_accumulate(s1_01, a0, b1, s1_01);\n"
    "                simdgroup_multiply_accumulate(s1_11, a1, b1, s1_11);\n"
    "                simdgroup_load(b1, smem_x + sg_c + 24u, 65u);\n"
    "                simdgroup_multiply_accumulate(s1_02, a0, b0, s1_02);\n"
    "                simdgroup_multiply_accumulate(s1_12, a1, b0, s1_12);\n"
    "                simdgroup_multiply_accumulate(s1_03, a0, b1, s1_03);\n"
    "                simdgroup_multiply_accumulate(s1_13, a1, b1, s1_13);\n"
    "\n"
    "                simdgroup_load(b0, smem_x + 520u + sg_c +  0u, 65u);\n"
    "                simdgroup_load(b1, smem_x + 520u + sg_c +  8u, 65u);\n"
    "                simdgroup_multiply_accumulate(s2_00, a0, b0, s2_00);\n"
    "                simdgroup_multiply_accumulate(s2_10, a1, b0, s2_10);\n"
    "                simdgroup_load(b0, smem_x + 520u + sg_c + 16u, 65u);\n"
    "                simdgroup_multiply_accumulate(s2_01, a0, b1, s2_01);\n"
    "                simdgroup_multiply_accumulate(s2_11, a1, b1, s2_11);\n"
    "                simdgroup_load(b1, smem_x + 520u + sg_c + 24u, 65u);\n"
    "                simdgroup_multiply_accumulate(s2_02, a0, b0, s2_02);\n"
    "                simdgroup_multiply_accumulate(s2_12, a1, b0, s2_12);\n"
    "                simdgroup_multiply_accumulate(s2_03, a0, b1, s2_03);\n"
    "                simdgroup_multiply_accumulate(s2_13, a1, b1, s2_13);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        } else {\n"
    "            const uint ml = lid >> 5;\n"
    "            const uint dl = (lid & 31u) * 2u;\n"
    "            for (uint d_blk = 0u; d_blk < d; d_blk += 64u) {\n"
    "                simdgroup_float8x8 t1_00(0.0f), t1_01(0.0f), t1_02(0.0f), t1_03(0.0f);\n"
    "                simdgroup_float8x8 t1_10(0.0f), t1_11(0.0f), t1_12(0.0f), t1_13(0.0f);\n"
    "                simdgroup_float8x8 t2_00(0.0f), t2_01(0.0f), t2_02(0.0f), t2_03(0.0f);\n"
    "                simdgroup_float8x8 t2_10(0.0f), t2_11(0.0f), t2_12(0.0f), t2_13(0.0f);\n"
    "                for (uint m0 = 0u; m0 < rows; m0 += 8u) {\n"
    "                    float v0 = 0.0f, v1 = 0.0f;\n"
    "                    if (m0 + ml < rows) {\n"
    "                        const device float *xr = X + (ulong)(base + m0 + ml) * d;\n"
    "                        uint gd0 = d_blk + dl;\n"
    "                        if (gd0 + 0u < d) v0 = xr[gd0 + 0u] - mu_g[gd0 + 0u];\n"
    "                        if (gd0 + 1u < d) v1 = xr[gd0 + 1u] - mu_g[gd0 + 1u];\n"
    "                    }\n"
    "                    smem_x[ml * 65u + dl + 0u] = v0;\n"
    "                    smem_x[ml * 65u + dl + 1u] = v1;\n"
    "                    smem_x[520u + ml * 65u + dl + 0u] = v0 * v0;\n"
    "                    smem_x[520u + ml * 65u + dl + 1u] = v1 * v1;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "                    simdgroup_float8x8 a0, a1, b0, b1;\n"
    "                    simdgroup_load(a0, smem + m0 * 64u + sg_r + 0u, 64u, ulong2(0, 0), true);\n"
    "                    simdgroup_load(a1, smem + m0 * 64u + sg_r + 8u, 64u, ulong2(0, 0), true);\n"
    "                    simdgroup_load(b0, smem_x + sg_c +  0u, 65u);\n"
    "                    simdgroup_load(b1, smem_x + sg_c +  8u, 65u);\n"
    "                    simdgroup_multiply_accumulate(t1_00, a0, b0, t1_00);\n"
    "                    simdgroup_multiply_accumulate(t1_10, a1, b0, t1_10);\n"
    "                    simdgroup_load(b0, smem_x + sg_c + 16u, 65u);\n"
    "                    simdgroup_multiply_accumulate(t1_01, a0, b1, t1_01);\n"
    "                    simdgroup_multiply_accumulate(t1_11, a1, b1, t1_11);\n"
    "                    simdgroup_load(b1, smem_x + sg_c + 24u, 65u);\n"
    "                    simdgroup_multiply_accumulate(t1_02, a0, b0, t1_02);\n"
    "                    simdgroup_multiply_accumulate(t1_12, a1, b0, t1_12);\n"
    "                    simdgroup_multiply_accumulate(t1_03, a0, b1, t1_03);\n"
    "                    simdgroup_multiply_accumulate(t1_13, a1, b1, t1_13);\n"
    "\n"
    "                    simdgroup_load(b0, smem_x + 520u + sg_c +  0u, 65u);\n"
    "                    simdgroup_load(b1, smem_x + 520u + sg_c +  8u, 65u);\n"
    "                    simdgroup_multiply_accumulate(t2_00, a0, b0, t2_00);\n"
    "                    simdgroup_multiply_accumulate(t2_10, a1, b0, t2_10);\n"
    "                    simdgroup_load(b0, smem_x + 520u + sg_c + 16u, 65u);\n"
    "                    simdgroup_multiply_accumulate(t2_01, a0, b1, t2_01);\n"
    "                    simdgroup_multiply_accumulate(t2_11, a1, b1, t2_11);\n"
    "                    simdgroup_load(b1, smem_x + 520u + sg_c + 24u, 65u);\n"
    "                    simdgroup_multiply_accumulate(t2_02, a0, b0, t2_02);\n"
    "                    simdgroup_multiply_accumulate(t2_12, a1, b0, t2_12);\n"
    "                    simdgroup_multiply_accumulate(t2_03, a0, b1, t2_03);\n"
    "                    simdgroup_multiply_accumulate(t2_13, a1, b1, t2_13);\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                for (uint pass = 0u; pass < 2u; pass++) {\n"
    "                    device float *dst = (pass == 0u) ? ps1 : ps2;\n"
    "                    for (uint band = 0u; band < 4u; band++) {\n"
    "                        if ((sg >> 1) == band) {\n"
    "                            if (pass == 0u) {\n"
    "                                simdgroup_store(t1_00, smem_x + 0u * 65u + sg_c +  0u, 65u);\n"
    "                                simdgroup_store(t1_01, smem_x + 0u * 65u + sg_c +  8u, 65u);\n"
    "                                simdgroup_store(t1_02, smem_x + 0u * 65u + sg_c + 16u, 65u);\n"
    "                                simdgroup_store(t1_03, smem_x + 0u * 65u + sg_c + 24u, 65u);\n"
    "                                simdgroup_store(t1_10, smem_x + 8u * 65u + sg_c +  0u, 65u);\n"
    "                                simdgroup_store(t1_11, smem_x + 8u * 65u + sg_c +  8u, 65u);\n"
    "                                simdgroup_store(t1_12, smem_x + 8u * 65u + sg_c + 16u, 65u);\n"
    "                                simdgroup_store(t1_13, smem_x + 8u * 65u + sg_c + 24u, 65u);\n"
    "                            } else {\n"
    "                                simdgroup_store(t2_00, smem_x + 0u * 65u + sg_c +  0u, 65u);\n"
    "                                simdgroup_store(t2_01, smem_x + 0u * 65u + sg_c +  8u, 65u);\n"
    "                                simdgroup_store(t2_02, smem_x + 0u * 65u + sg_c + 16u, 65u);\n"
    "                                simdgroup_store(t2_03, smem_x + 0u * 65u + sg_c + 24u, 65u);\n"
    "                                simdgroup_store(t2_10, smem_x + 8u * 65u + sg_c +  0u, 65u);\n"
    "                                simdgroup_store(t2_11, smem_x + 8u * 65u + sg_c +  8u, 65u);\n"
    "                                simdgroup_store(t2_12, smem_x + 8u * 65u + sg_c + 16u, 65u);\n"
    "                                simdgroup_store(t2_13, smem_x + 8u * 65u + sg_c + 24u, 65u);\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        const uint col = lid & 63u;\n"
    "                        const uint gd = d_blk + col;\n"
    "                        if (gd < d) {\n"
    "                            const uint r0_b = (lid >> 6) * 4u;\n"
    "                            for (uint u = 0u; u < 4u; u++) {\n"
    "                                uint gk = band * 16u + r0_b + u;\n"
    "                                if (gk < k) dst[(ulong)gk * d + gd] += smem_x[(r0_b + u) * 65u + col];\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Single epilogue store for persistent D <= 64 path (0 DRAM RMW in loop!).\n"
    "    if (d <= 64u) {\n"
    "        simdgroup_store(s1_00, smem + (sg_r + 0u) * 64u + sg_c +  0u, 64u);\n"
    "        simdgroup_store(s1_01, smem + (sg_r + 0u) * 64u + sg_c +  8u, 64u);\n"
    "        simdgroup_store(s1_02, smem + (sg_r + 0u) * 64u + sg_c + 16u, 64u);\n"
    "        simdgroup_store(s1_03, smem + (sg_r + 0u) * 64u + sg_c + 24u, 64u);\n"
    "        simdgroup_store(s1_10, smem + (sg_r + 8u) * 64u + sg_c +  0u, 64u);\n"
    "        simdgroup_store(s1_11, smem + (sg_r + 8u) * 64u + sg_c +  8u, 64u);\n"
    "        simdgroup_store(s1_12, smem + (sg_r + 8u) * 64u + sg_c + 16u, 64u);\n"
    "        simdgroup_store(s1_13, smem + (sg_r + 8u) * 64u + sg_c + 24u, 64u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = lid; idx < k * d; idx += 256u) {\n"
    "            uint gk = idx / d, gd = idx % d;\n"
    "            ps1[idx] = smem[gk * 64u + gd];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        simdgroup_store(s2_00, smem + (sg_r + 0u) * 64u + sg_c +  0u, 64u);\n"
    "        simdgroup_store(s2_01, smem + (sg_r + 0u) * 64u + sg_c +  8u, 64u);\n"
    "        simdgroup_store(s2_02, smem + (sg_r + 0u) * 64u + sg_c + 16u, 64u);\n"
    "        simdgroup_store(s2_03, smem + (sg_r + 0u) * 64u + sg_c + 24u, 64u);\n"
    "        simdgroup_store(s2_10, smem + (sg_r + 8u) * 64u + sg_c +  0u, 64u);\n"
    "        simdgroup_store(s2_11, smem + (sg_r + 8u) * 64u + sg_c +  8u, 64u);\n"
    "        simdgroup_store(s2_12, smem + (sg_r + 8u) * 64u + sg_c + 16u, 64u);\n"
    "        simdgroup_store(s2_13, smem + (sg_r + 8u) * 64u + sg_c + 24u, 64u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = lid; idx < k * d; idx += 256u) {\n"
    "            uint gk = idx / d, gd = idx % d;\n"
    "            ps2[idx] = smem[gk * 64u + gd];\n"
    "        }\n"
    "    }\n"
    "\n"
    "    if (lid < k) pnk[lid] = tg_nk[lid];\n"
    "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
    "        float ox = simd_shuffle_down(ll_acc.x, off);\n"
    "        float oy = simd_shuffle_down(ll_acc.y, off);\n"
    "        ll_acc = twosum_pair(ll_acc, float2(ox, oy));\n"
    "    }\n"
    "    if (sgl == 0u) tg_ll[sg] = ll_acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float2 tot = float2(0.0f);\n"
    "        for (uint u = 0u; u < 8u; u++) tot = twosum_pair(tot, tg_ll[u]);\n"
    "        part_ll[p] = tot;\n"
    "    }\n"
    "}\n"
    "\n"
    "// 1-Pass Zero-Materialization Fused E+M for 65 <= K <= 128 (BM=32, BN=128, 256 thr).\n"
    "// Keeps sum1[128][64] & sum2[128][64] 100% persistent in registers when D <= 64!\n"
    "kernel void gmm_em_fused_128_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *mu_g [[buffer(1)]],\n"
    "    const device float *wb [[buffer(2)]],\n"
    "    const device float *wa [[buffer(3)]],\n"
    "    const device float *c_quad [[buffer(4)]],\n"
    "    device float *part_nk [[buffer(5)]],\n"
    "    device float *part_s1 [[buffer(6)]],\n"
    "    device float *part_s2 [[buffer(7)]],\n"
    "    device float2 *part_ll [[buffer(8)]],\n"
    "    constant GmmParams &P [[buffer(9)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float smem[4096];   // 16 KiB: E-step A+B -> R[32][128] -> epilogue\n"
    "    threadgroup float smem_x[1040]; // 8*65 X' + 8*65 X'^2 (or 16*65 drain)\n"
    "    threadgroup float tg_cq[128];\n"
    "    threadgroup float tg_nk[128];\n"
    "    threadgroup float2 tg_ll[8];\n"
    "\n"
    "    const uint p = tgid;\n"
    "    const uint np = P.n_parts;\n"
    "    const uint k = P.k;\n"
    "    const uint d = P.d;\n"
    "    const uint r0 = P.n_start + uint(((ulong)p * P.n_count) / np);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(p + 1u) * P.n_count) / np);\n"
    "    const ulong kd = (ulong)k * d;\n"
    "    device float *pnk = part_nk + (ulong)p * k;\n"
    "    device float *ps1 = part_s1 + (ulong)p * kd;\n"
    "    device float *ps2 = part_s2 + (ulong)p * kd;\n"
    "\n"
    "    if (lid < 128u) {\n"
    "        tg_cq[lid] = (lid < k) ? c_quad[lid] : -1e30f;\n"
    "        tg_nk[lid] = 0.0f;\n"
    "    }\n"
    "    if (d > 64u) {\n"
    "        for (ulong idx = lid; idx < kd; idx += 256u) { ps1[idx] = 0.0f; ps2[idx] = 0.0f; }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    const uint es_r = (sg >> 2) * 16u;\n"
    "    const uint es_c = (sg & 3u) * 32u;\n"
    "    const uint ms_r = (sg >> 1) * 32u;\n"
    "    const uint ms_c = (sg & 1u) * 32u;\n"
    "    threadgroup float *smem_a = smem;\n"
    "    threadgroup float *smem_b = smem + 544u;\n"
    "    float2 ll_acc = float2(0.0f);\n"
    "    const bool d_aligned4 = ((d & 3u) == 0u);\n"
    "\n"
    "    simdgroup_float8x8 s1_00(0.0f), s1_01(0.0f), s1_02(0.0f), s1_03(0.0f);\n"
    "    simdgroup_float8x8 s1_10(0.0f), s1_11(0.0f), s1_12(0.0f), s1_13(0.0f);\n"
    "    simdgroup_float8x8 s1_20(0.0f), s1_21(0.0f), s1_22(0.0f), s1_23(0.0f);\n"
    "    simdgroup_float8x8 s1_30(0.0f), s1_31(0.0f), s1_32(0.0f), s1_33(0.0f);\n"
    "    simdgroup_float8x8 s2_00(0.0f), s2_01(0.0f), s2_02(0.0f), s2_03(0.0f);\n"
    "    simdgroup_float8x8 s2_10(0.0f), s2_11(0.0f), s2_12(0.0f), s2_13(0.0f);\n"
    "    simdgroup_float8x8 s2_20(0.0f), s2_21(0.0f), s2_22(0.0f), s2_23(0.0f);\n"
    "    simdgroup_float8x8 s2_30(0.0f), s2_31(0.0f), s2_32(0.0f), s2_33(0.0f);\n"
    "\n"
    "    for (uint base = r0; base < r1; base += 32u) {\n"
    "        const uint rows = min(32u, r1 - base);\n"
    "        simdgroup_float8x8 e00(0.0f), e01(0.0f), e02(0.0f), e03(0.0f);\n"
    "        simdgroup_float8x8 e10(0.0f), e11(0.0f), e12(0.0f), e13(0.0f);\n"
    "\n"
    "        const uint xr_i = lid >> 3;\n"
    "        const uint xd_2 = (lid & 7u) * 2u;\n"
    "        const uint b_cl = lid & 127u;\n"
    "        const uint b_dh = (lid >> 7) * 8u;\n"
    "        for (uint d0 = 0u; d0 < d; d0 += 16u) {\n"
    "            float xv0 = 0.0f, xv1 = 0.0f;\n"
    "            if (xr_i < rows) {\n"
    "                const device float *xr = X + (ulong)(base + xr_i) * d;\n"
    "                uint gd0 = d0 + xd_2;\n"
    "                if (gd0 + 0u < d) xv0 = xr[gd0 + 0u] - mu_g[gd0 + 0u];\n"
    "                if (gd0 + 1u < d) xv1 = xr[gd0 + 1u] - mu_g[gd0 + 1u];\n"
    "            }\n"
    "            smem_a[xr_i * 17u + xd_2 + 0u] = xv0;\n"
    "            smem_a[xr_i * 17u + xd_2 + 1u] = xv1;\n"
    "\n"
    "            const uint bgd = d0 + b_dh;\n"
    "            if (b_cl < k && d_aligned4 && bgd + 8u <= d) {\n"
    "                float4 b0 = *reinterpret_cast<const device float4 *>(wb + (ulong)b_cl * d + bgd + 0u);\n"
    "                float4 b1 = *reinterpret_cast<const device float4 *>(wb + (ulong)b_cl * d + bgd + 4u);\n"
    "                smem_b[(b_dh + 0u) * 129u + b_cl] = b0.x;\n"
    "                smem_b[(b_dh + 1u) * 129u + b_cl] = b0.y;\n"
    "                smem_b[(b_dh + 2u) * 129u + b_cl] = b0.z;\n"
    "                smem_b[(b_dh + 3u) * 129u + b_cl] = b0.w;\n"
    "                smem_b[(b_dh + 4u) * 129u + b_cl] = b1.x;\n"
    "                smem_b[(b_dh + 5u) * 129u + b_cl] = b1.y;\n"
    "                smem_b[(b_dh + 6u) * 129u + b_cl] = b1.z;\n"
    "                smem_b[(b_dh + 7u) * 129u + b_cl] = b1.w;\n"
    "            } else {\n"
    "                const device float *br = wb + (ulong)b_cl * d;\n"
    "                for (uint u = 0u; u < 8u; u++) {\n"
    "                    smem_b[(b_dh + u) * 129u + b_cl] = (b_cl < k && bgd + u < d) ? br[bgd + u] : 0.0f;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            GMM_MMA_2X4_STEP(smem_a, 17u, smem_b, 129u, es_r, es_c)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "            smem_a[xr_i * 17u + xd_2 + 0u] = xv0 * xv0;\n"
    "            smem_a[xr_i * 17u + xd_2 + 1u] = xv1 * xv1;\n"
    "            if (b_cl < k && d_aligned4 && bgd + 8u <= d) {\n"
    "                float4 a0 = *reinterpret_cast<const device float4 *>(wa + (ulong)b_cl * d + bgd + 0u);\n"
    "                float4 a1 = *reinterpret_cast<const device float4 *>(wa + (ulong)b_cl * d + bgd + 4u);\n"
    "                smem_b[(b_dh + 0u) * 129u + b_cl] = a0.x;\n"
    "                smem_b[(b_dh + 1u) * 129u + b_cl] = a0.y;\n"
    "                smem_b[(b_dh + 2u) * 129u + b_cl] = a0.z;\n"
    "                smem_b[(b_dh + 3u) * 129u + b_cl] = a0.w;\n"
    "                smem_b[(b_dh + 4u) * 129u + b_cl] = a1.x;\n"
    "                smem_b[(b_dh + 5u) * 129u + b_cl] = a1.y;\n"
    "                smem_b[(b_dh + 6u) * 129u + b_cl] = a1.z;\n"
    "                smem_b[(b_dh + 7u) * 129u + b_cl] = a1.w;\n"
    "            } else {\n"
    "                const device float *ar = wa + (ulong)b_cl * d;\n"
    "                for (uint u = 0u; u < 8u; u++) {\n"
    "                    smem_b[(b_dh + u) * 129u + b_cl] = (b_cl < k && bgd + u < d) ? ar[bgd + u] : 0.0f;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            GMM_MMA_2X4_STEP(smem_a, 17u, smem_b, 129u, es_r, es_c)\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "\n"
    "        simdgroup_store(e00, smem + (es_r + 0u) * 128u + es_c +  0u, 128u);\n"
    "        simdgroup_store(e01, smem + (es_r + 0u) * 128u + es_c +  8u, 128u);\n"
    "        simdgroup_store(e02, smem + (es_r + 0u) * 128u + es_c + 16u, 128u);\n"
    "        simdgroup_store(e03, smem + (es_r + 0u) * 128u + es_c + 24u, 128u);\n"
    "        simdgroup_store(e10, smem + (es_r + 8u) * 128u + es_c +  0u, 128u);\n"
    "        simdgroup_store(e11, smem + (es_r + 8u) * 128u + es_c +  8u, 128u);\n"
    "        simdgroup_store(e12, smem + (es_r + 8u) * 128u + es_c + 16u, 128u);\n"
    "        simdgroup_store(e13, smem + (es_r + 8u) * 128u + es_c + 24u, 128u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        // 8 threads/row (same simdgroup) -> LogSumExp -> normalized R[32][128].\n"
    "        {\n"
    "            const uint my_r = lid >> 3;\n"
    "            const uint q_c = (lid & 7u) * 16u;\n"
    "            threadgroup float *rr = smem + my_r * 128u + q_c;\n"
    "            if (my_r < rows) {\n"
    "                float mx = -INFINITY;\n"
    "                for (uint u = 0u; u < 16u; u++) {\n"
    "                    uint kc = q_c + u;\n"
    "                    float v = (kc < k) ? (rr[u] + tg_cq[kc]) : -INFINITY;\n"
    "                    rr[u] = v;\n"
    "                    if (v > mx) mx = v;\n"
    "                }\n"
    "                mx = max(mx, simd_shuffle_xor(mx, 1u));\n"
    "                mx = max(mx, simd_shuffle_xor(mx, 2u));\n"
    "                mx = max(mx, simd_shuffle_xor(mx, 4u));\n"
    "                float se = 0.0f;\n"
    "                for (uint u = 0u; u < 16u; u++) {\n"
    "                    uint kc = q_c + u;\n"
    "                    float e = (kc < k) ? exp(rr[u] - mx) : 0.0f;\n"
    "                    rr[u] = e;\n"
    "                    se += e;\n"
    "                }\n"
    "                se = se + simd_shuffle_xor(se, 1u);\n"
    "                se = se + simd_shuffle_xor(se, 2u);\n"
    "                se = se + simd_shuffle_xor(se, 4u);\n"
    "                if ((lid & 7u) == 0u) {\n"
    "                    ll_acc = twosum_add(ll_acc, mx + log(se));\n"
    "                }\n"
    "                const float inv_s = 1.0f / se;\n"
    "                for (uint u = 0u; u < 16u; u++) rr[u] *= inv_s;\n"
    "            } else {\n"
    "                for (uint u = 0u; u < 16u; u++) rr[u] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (lid < k) {\n"
    "            float s = 0.0f;\n"
    "            for (uint r = 0u; r < rows; r++) s += smem[r * 128u + lid];\n"
    "            tg_nk[lid] += s;\n"
    "        }\n"
    "\n"
    "        if (d <= 64u) {\n"
    "            const uint ml = lid >> 5;\n"
    "            const uint dl = (lid & 31u) * 2u;\n"
    "            for (uint m0 = 0u; m0 < rows; m0 += 8u) {\n"
    "                float v0 = 0.0f, v1 = 0.0f;\n"
    "                if (m0 + ml < rows) {\n"
    "                    const device float *xr = X + (ulong)(base + m0 + ml) * d;\n"
    "                    if (dl + 0u < d) v0 = xr[dl + 0u] - mu_g[dl + 0u];\n"
    "                    if (dl + 1u < d) v1 = xr[dl + 1u] - mu_g[dl + 1u];\n"
    "                }\n"
    "                smem_x[ml * 65u + dl + 0u] = v0;\n"
    "                smem_x[ml * 65u + dl + 1u] = v1;\n"
    "                smem_x[520u + ml * 65u + dl + 0u] = v0 * v0;\n"
    "                smem_x[520u + ml * 65u + dl + 1u] = v1 * v1;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "                simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
    "                simdgroup_load(a0, smem + m0 * 128u + ms_r +  0u, 128u, ulong2(0, 0), true);\n"
    "                simdgroup_load(a1, smem + m0 * 128u + ms_r +  8u, 128u, ulong2(0, 0), true);\n"
    "                simdgroup_load(a2, smem + m0 * 128u + ms_r + 16u, 128u, ulong2(0, 0), true);\n"
    "                simdgroup_load(a3, smem + m0 * 128u + ms_r + 24u, 128u, ulong2(0, 0), true);\n"
    "                simdgroup_load(b0, smem_x + ms_c +  0u, 65u);\n"
    "                simdgroup_load(b1, smem_x + ms_c +  8u, 65u);\n"
    "                simdgroup_multiply_accumulate(s1_00, a0, b0, s1_00);\n"
    "                simdgroup_multiply_accumulate(s1_10, a1, b0, s1_10);\n"
    "                simdgroup_multiply_accumulate(s1_20, a2, b0, s1_20);\n"
    "                simdgroup_multiply_accumulate(s1_30, a3, b0, s1_30);\n"
    "                simdgroup_load(b0, smem_x + ms_c + 16u, 65u);\n"
    "                simdgroup_multiply_accumulate(s1_01, a0, b1, s1_01);\n"
    "                simdgroup_multiply_accumulate(s1_11, a1, b1, s1_11);\n"
    "                simdgroup_multiply_accumulate(s1_21, a2, b1, s1_21);\n"
    "                simdgroup_multiply_accumulate(s1_31, a3, b1, s1_31);\n"
    "                simdgroup_load(b1, smem_x + ms_c + 24u, 65u);\n"
    "                simdgroup_multiply_accumulate(s1_02, a0, b0, s1_02);\n"
    "                simdgroup_multiply_accumulate(s1_12, a1, b0, s1_12);\n"
    "                simdgroup_multiply_accumulate(s1_22, a2, b0, s1_22);\n"
    "                simdgroup_multiply_accumulate(s1_32, a3, b0, s1_32);\n"
    "                simdgroup_multiply_accumulate(s1_03, a0, b1, s1_03);\n"
    "                simdgroup_multiply_accumulate(s1_13, a1, b1, s1_13);\n"
    "                simdgroup_multiply_accumulate(s1_23, a2, b1, s1_23);\n"
    "                simdgroup_multiply_accumulate(s1_33, a3, b1, s1_33);\n"
    "\n"
    "                simdgroup_load(b0, smem_x + 520u + ms_c +  0u, 65u);\n"
    "                simdgroup_load(b1, smem_x + 520u + ms_c +  8u, 65u);\n"
    "                simdgroup_multiply_accumulate(s2_00, a0, b0, s2_00);\n"
    "                simdgroup_multiply_accumulate(s2_10, a1, b0, s2_10);\n"
    "                simdgroup_multiply_accumulate(s2_20, a2, b0, s2_20);\n"
    "                simdgroup_multiply_accumulate(s2_30, a3, b0, s2_30);\n"
    "                simdgroup_load(b0, smem_x + 520u + ms_c + 16u, 65u);\n"
    "                simdgroup_multiply_accumulate(s2_01, a0, b1, s2_01);\n"
    "                simdgroup_multiply_accumulate(s2_11, a1, b1, s2_11);\n"
    "                simdgroup_multiply_accumulate(s2_21, a2, b1, s2_21);\n"
    "                simdgroup_multiply_accumulate(s2_31, a3, b1, s2_31);\n"
    "                simdgroup_load(b1, smem_x + 520u + ms_c + 24u, 65u);\n"
    "                simdgroup_multiply_accumulate(s2_02, a0, b0, s2_02);\n"
    "                simdgroup_multiply_accumulate(s2_12, a1, b0, s2_12);\n"
    "                simdgroup_multiply_accumulate(s2_22, a2, b0, s2_22);\n"
    "                simdgroup_multiply_accumulate(s2_32, a3, b0, s2_32);\n"
    "                simdgroup_multiply_accumulate(s2_03, a0, b1, s2_03);\n"
    "                simdgroup_multiply_accumulate(s2_13, a1, b1, s2_13);\n"
    "                simdgroup_multiply_accumulate(s2_23, a2, b1, s2_23);\n"
    "                simdgroup_multiply_accumulate(s2_33, a3, b1, s2_33);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        } else {\n"
    "            const uint ml = lid >> 5;\n"
    "            const uint dl = (lid & 31u) * 2u;\n"
    "            for (uint d_blk = 0u; d_blk < d; d_blk += 64u) {\n"
    "                for (uint pass = 0u; pass < 2u; pass++) {\n"
    "                    simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
    "                    simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
    "                    simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);\n"
    "                    simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);\n"
    "                    for (uint m0 = 0u; m0 < rows; m0 += 8u) {\n"
    "                        float v0 = 0.0f, v1 = 0.0f;\n"
    "                        if (m0 + ml < rows) {\n"
    "                            const device float *xr = X + (ulong)(base + m0 + ml) * d;\n"
    "                            uint gd0 = d_blk + dl;\n"
    "                            if (gd0 + 0u < d) v0 = xr[gd0 + 0u] - mu_g[gd0 + 0u];\n"
    "                            if (gd0 + 1u < d) v1 = xr[gd0 + 1u] - mu_g[gd0 + 1u];\n"
    "                        }\n"
    "                        smem_x[ml * 65u + dl + 0u] = (pass == 0u) ? v0 : (v0 * v0);\n"
    "                        smem_x[ml * 65u + dl + 1u] = (pass == 0u) ? v1 : (v1 * v1);\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
    "                        simdgroup_load(a0, smem + m0 * 128u + ms_r +  0u, 128u, ulong2(0, 0), true);\n"
    "                        simdgroup_load(a1, smem + m0 * 128u + ms_r +  8u, 128u, ulong2(0, 0), true);\n"
    "                        simdgroup_load(a2, smem + m0 * 128u + ms_r + 16u, 128u, ulong2(0, 0), true);\n"
    "                        simdgroup_load(a3, smem + m0 * 128u + ms_r + 24u, 128u, ulong2(0, 0), true);\n"
    "                        simdgroup_load(b0, smem_x + ms_c +  0u, 65u);\n"
    "                        simdgroup_load(b1, smem_x + ms_c +  8u, 65u);\n"
    "                        simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "                        simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "                        simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
    "                        simdgroup_multiply_accumulate(c30, a3, b0, c30);\n"
    "                        simdgroup_load(b0, smem_x + ms_c + 16u, 65u);\n"
    "                        simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "                        simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "                        simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
    "                        simdgroup_multiply_accumulate(c31, a3, b1, c31);\n"
    "                        simdgroup_load(b1, smem_x + ms_c + 24u, 65u);\n"
    "                        simdgroup_multiply_accumulate(c02, a0, b0, c02);\n"
    "                        simdgroup_multiply_accumulate(c12, a1, b0, c12);\n"
    "                        simdgroup_multiply_accumulate(c22, a2, b0, c22);\n"
    "                        simdgroup_multiply_accumulate(c32, a3, b0, c32);\n"
    "                        simdgroup_multiply_accumulate(c03, a0, b1, c03);\n"
    "                        simdgroup_multiply_accumulate(c13, a1, b1, c13);\n"
    "                        simdgroup_multiply_accumulate(c23, a2, b1, c23);\n"
    "                        simdgroup_multiply_accumulate(c33, a3, b1, c33);\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                    device float *dst = (pass == 0u) ? ps1 : ps2;\n"
    "                    for (uint band = 0u; band < 8u; band++) {\n"
    "                        if ((sg >> 1) == (band >> 1)) {\n"
    "                            if ((band & 1u) == 0u) {\n"
    "                                simdgroup_store(c00, smem_x + 0u * 65u + ms_c +  0u, 65u);\n"
    "                                simdgroup_store(c01, smem_x + 0u * 65u + ms_c +  8u, 65u);\n"
    "                                simdgroup_store(c02, smem_x + 0u * 65u + ms_c + 16u, 65u);\n"
    "                                simdgroup_store(c03, smem_x + 0u * 65u + ms_c + 24u, 65u);\n"
    "                                simdgroup_store(c10, smem_x + 8u * 65u + ms_c +  0u, 65u);\n"
    "                                simdgroup_store(c11, smem_x + 8u * 65u + ms_c +  8u, 65u);\n"
    "                                simdgroup_store(c12, smem_x + 8u * 65u + ms_c + 16u, 65u);\n"
    "                                simdgroup_store(c13, smem_x + 8u * 65u + ms_c + 24u, 65u);\n"
    "                            } else {\n"
    "                                simdgroup_store(c20, smem_x + 0u * 65u + ms_c +  0u, 65u);\n"
    "                                simdgroup_store(c21, smem_x + 0u * 65u + ms_c +  8u, 65u);\n"
    "                                simdgroup_store(c22, smem_x + 0u * 65u + ms_c + 16u, 65u);\n"
    "                                simdgroup_store(c23, smem_x + 0u * 65u + ms_c + 24u, 65u);\n"
    "                                simdgroup_store(c30, smem_x + 8u * 65u + ms_c +  0u, 65u);\n"
    "                                simdgroup_store(c31, smem_x + 8u * 65u + ms_c +  8u, 65u);\n"
    "                                simdgroup_store(c32, smem_x + 8u * 65u + ms_c + 16u, 65u);\n"
    "                                simdgroup_store(c33, smem_x + 8u * 65u + ms_c + 24u, 65u);\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        const uint col = lid & 63u;\n"
    "                        const uint gd = d_blk + col;\n"
    "                        if (gd < d) {\n"
    "                            const uint r0_b = (lid >> 6) * 4u;\n"
    "                            for (uint u = 0u; u < 4u; u++) {\n"
    "                                uint gk = band * 16u + r0_b + u;\n"
    "                                if (gk < k) dst[(ulong)gk * d + gd] += smem_x[(r0_b + u) * 65u + col];\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Single epilogue store for persistent D <= 64 path (0 DRAM RMW in loop!).\n"
    "    if (d <= 64u) {\n"
    "        for (uint pass = 0u; pass < 2u; pass++) {\n"
    "            device float *dst = (pass == 0u) ? ps1 : ps2;\n"
    "            for (uint half_k = 0u; half_k < 2u; half_k++) {\n"
    "                if ((sg >> 2) == half_k) {\n"
    "                    uint lr_b = ((sg >> 1) & 1u) * 32u;\n"
    "                    if (pass == 0u) {\n"
    "                        simdgroup_store(s1_00, smem + (lr_b +  0u) * 64u + ms_c +  0u, 64u);\n"
    "                        simdgroup_store(s1_01, smem + (lr_b +  0u) * 64u + ms_c +  8u, 64u);\n"
    "                        simdgroup_store(s1_02, smem + (lr_b +  0u) * 64u + ms_c + 16u, 64u);\n"
    "                        simdgroup_store(s1_03, smem + (lr_b +  0u) * 64u + ms_c + 24u, 64u);\n"
    "                        simdgroup_store(s1_10, smem + (lr_b +  8u) * 64u + ms_c +  0u, 64u);\n"
    "                        simdgroup_store(s1_11, smem + (lr_b +  8u) * 64u + ms_c +  8u, 64u);\n"
    "                        simdgroup_store(s1_12, smem + (lr_b +  8u) * 64u + ms_c + 16u, 64u);\n"
    "                        simdgroup_store(s1_13, smem + (lr_b +  8u) * 64u + ms_c + 24u, 64u);\n"
    "                        simdgroup_store(s1_20, smem + (lr_b + 16u) * 64u + ms_c +  0u, 64u);\n"
    "                        simdgroup_store(s1_21, smem + (lr_b + 16u) * 64u + ms_c +  8u, 64u);\n"
    "                        simdgroup_store(s1_22, smem + (lr_b + 16u) * 64u + ms_c + 16u, 64u);\n"
    "                        simdgroup_store(s1_23, smem + (lr_b + 16u) * 64u + ms_c + 24u, 64u);\n"
    "                        simdgroup_store(s1_30, smem + (lr_b + 24u) * 64u + ms_c +  0u, 64u);\n"
    "                        simdgroup_store(s1_31, smem + (lr_b + 24u) * 64u + ms_c +  8u, 64u);\n"
    "                        simdgroup_store(s1_32, smem + (lr_b + 24u) * 64u + ms_c + 16u, 64u);\n"
    "                        simdgroup_store(s1_33, smem + (lr_b + 24u) * 64u + ms_c + 24u, 64u);\n"
    "                    } else {\n"
    "                        simdgroup_store(s2_00, smem + (lr_b +  0u) * 64u + ms_c +  0u, 64u);\n"
    "                        simdgroup_store(s2_01, smem + (lr_b +  0u) * 64u + ms_c +  8u, 64u);\n"
    "                        simdgroup_store(s2_02, smem + (lr_b +  0u) * 64u + ms_c + 16u, 64u);\n"
    "                        simdgroup_store(s2_03, smem + (lr_b +  0u) * 64u + ms_c + 24u, 64u);\n"
    "                        simdgroup_store(s2_10, smem + (lr_b +  8u) * 64u + ms_c +  0u, 64u);\n"
    "                        simdgroup_store(s2_11, smem + (lr_b +  8u) * 64u + ms_c +  8u, 64u);\n"
    "                        simdgroup_store(s2_12, smem + (lr_b +  8u) * 64u + ms_c + 16u, 64u);\n"
    "                        simdgroup_store(s2_13, smem + (lr_b +  8u) * 64u + ms_c + 24u, 64u);\n"
    "                        simdgroup_store(s2_20, smem + (lr_b + 16u) * 64u + ms_c +  0u, 64u);\n"
    "                        simdgroup_store(s2_21, smem + (lr_b + 16u) * 64u + ms_c +  8u, 64u);\n"
    "                        simdgroup_store(s2_22, smem + (lr_b + 16u) * 64u + ms_c + 16u, 64u);\n"
    "                        simdgroup_store(s2_23, smem + (lr_b + 16u) * 64u + ms_c + 24u, 64u);\n"
    "                        simdgroup_store(s2_30, smem + (lr_b + 24u) * 64u + ms_c +  0u, 64u);\n"
    "                        simdgroup_store(s2_31, smem + (lr_b + 24u) * 64u + ms_c +  8u, 64u);\n"
    "                        simdgroup_store(s2_32, smem + (lr_b + 24u) * 64u + ms_c + 16u, 64u);\n"
    "                        simdgroup_store(s2_33, smem + (lr_b + 24u) * 64u + ms_c + 24u, 64u);\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint k_base = half_k * 64u;\n"
    "                uint k_cnt = (k > k_base) ? min(64u, k - k_base) : 0u;\n"
    "                for (uint idx = lid; idx < k_cnt * d; idx += 256u) {\n"
    "                    uint lk = idx / d, gd = idx % d;\n"
    "                    dst[(ulong)(k_base + lk) * d + gd] = smem[lk * 64u + gd];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    if (lid < k) pnk[lid] = tg_nk[lid];\n"
    "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
    "        float ox = simd_shuffle_down(ll_acc.x, off);\n"
    "        float oy = simd_shuffle_down(ll_acc.y, off);\n"
    "        ll_acc = twosum_pair(ll_acc, float2(ox, oy));\n"
    "    }\n"
    "    if (sgl == 0u) tg_ll[sg] = ll_acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float2 tot = float2(0.0f);\n"
    "        for (uint u = 0u; u < 8u; u++) tot = twosum_pair(tot, tg_ll[u]);\n"
    "        part_ll[p] = tot;\n"
    "    }\n"
    "}\n"
    "\n"
    "// General Zero-Materialization 2-pass online LSE + M-step for K > 128.\n"
    "kernel void gmm_em_fused_gen_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *mu_g [[buffer(1)]],\n"
    "    const device float *wb [[buffer(2)]],\n"
    "    const device float *wa [[buffer(3)]],\n"
    "    const device float *c_quad [[buffer(4)]],\n"
    "    device float *part_nk [[buffer(5)]],\n"
    "    device float *part_s1 [[buffer(6)]],\n"
    "    device float *part_s2 [[buffer(7)]],\n"
    "    device float2 *part_ll [[buffer(8)]],\n"
    "    constant GmmParams &P [[buffer(9)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float smem[4096];\n"
    "    threadgroup float smem_x[1040];\n"
    "    threadgroup float row_mx[64];\n"
    "    threadgroup float row_se[64];\n"
    "    threadgroup float2 tg_ll[4];\n"
    "\n"
    "    const uint p = tgid;\n"
    "    const uint np = P.n_parts;\n"
    "    const uint k = P.k;\n"
    "    const uint d = P.d;\n"
    "    const uint r0 = P.n_start + uint(((ulong)p * P.n_count) / np);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(p + 1u) * P.n_count) / np);\n"
    "    const ulong kd = (ulong)k * d;\n"
    "    device float *pnk = part_nk + (ulong)p * k;\n"
    "    device float *ps1 = part_s1 + (ulong)p * kd;\n"
    "    device float *ps2 = part_s2 + (ulong)p * kd;\n"
    "    for (uint c = lid; c < k; c += 128u) pnk[c] = 0.0f;\n"
    "    for (ulong idx = lid; idx < kd; idx += 128u) { ps1[idx] = 0.0f; ps2[idx] = 0.0f; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    const uint sg_r = (sg >> 1) * 32u;\n"
    "    const uint sg_c = (sg & 1u) * 32u;\n"
    "    threadgroup float *smem_a = smem;\n"
    "    threadgroup float *smem_b = smem + 1088u;\n"
    "    float2 ll_acc = float2(0.0f);\n"
    "\n"
    "    for (uint base = r0; base < r1; base += 64u) {\n"
    "        const uint rows = min(64u, r1 - base);\n"
    "        if (lid < 64u) { row_mx[lid] = -INFINITY; row_se[lid] = 0.0f; }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        // Pass 1 & 2 over K tiles of 64.\n"
    "        for (uint phase = 0u; phase < 2u; phase++) {\n"
    "            for (uint k0 = 0u; k0 < k; k0 += 64u) {\n"
    "                simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n"
    "                simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n"
    "                simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);\n"
    "                simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);\n"
    "                for (uint d0 = 0u; d0 < d; d0 += 16u) {\n"
    "                    const uint lr0 = lid >> 2;\n"
    "                    const uint d4 = (lid & 3u) << 2;\n"
    "                    const uint gd = d0 + d4;\n"
    "                    float4 mg = float4(0.0f);\n"
    "                    if (gd + 0u < d) mg.x = mu_g[gd + 0u];\n"
    "                    if (gd + 1u < d) mg.y = mu_g[gd + 1u];\n"
    "                    if (gd + 2u < d) mg.z = mu_g[gd + 2u];\n"
    "                    if (gd + 3u < d) mg.w = mu_g[gd + 3u];\n"
    "                    float4 xv0 = float4(0.0f), xv1 = float4(0.0f);\n"
    "                    if (lr0 < rows) {\n"
    "                        const device float *xr = X + (ulong)(base + lr0) * d;\n"
    "                        if (gd + 0u < d) xv0.x = xr[gd + 0u] - mg.x;\n"
    "                        if (gd + 1u < d) xv0.y = xr[gd + 1u] - mg.y;\n"
    "                        if (gd + 2u < d) xv0.z = xr[gd + 2u] - mg.z;\n"
    "                        if (gd + 3u < d) xv0.w = xr[gd + 3u] - mg.w;\n"
    "                    }\n"
    "                    if (lr0 + 32u < rows) {\n"
    "                        const device float *xr = X + (ulong)(base + lr0 + 32u) * d;\n"
    "                        if (gd + 0u < d) xv1.x = xr[gd + 0u] - mg.x;\n"
    "                        if (gd + 1u < d) xv1.y = xr[gd + 1u] - mg.y;\n"
    "                        if (gd + 2u < d) xv1.z = xr[gd + 2u] - mg.z;\n"
    "                        if (gd + 3u < d) xv1.w = xr[gd + 3u] - mg.w;\n"
    "                    }\n"
    "                    threadgroup float *da0 = smem_a + lr0 * 17u + d4;\n"
    "                    da0[0] = xv0.x; da0[1] = xv0.y; da0[2] = xv0.z; da0[3] = xv0.w;\n"
    "                    threadgroup float *da1 = smem_a + (lr0 + 32u) * 17u + d4;\n"
    "                    da1[0] = xv1.x; da1[1] = xv1.y; da1[2] = xv1.z; da1[3] = xv1.w;\n"
    "                    for (uint rep = 0u; rep < 2u; rep++) {\n"
    "                        const uint cl = lr0 + rep * 32u;\n"
    "                        const uint gk = k0 + cl;\n"
    "                        float4 bv = float4(0.0f);\n"
    "                        if (gk < k) {\n"
    "                            const device float *br = wb + (ulong)gk * d;\n"
    "                            if (gd + 0u < d) bv.x = br[gd + 0u];\n"
    "                            if (gd + 1u < d) bv.y = br[gd + 1u];\n"
    "                            if (gd + 2u < d) bv.z = br[gd + 2u];\n"
    "                            if (gd + 3u < d) bv.w = br[gd + 3u];\n"
    "                        }\n"
    "                        smem_b[(d4 + 0u) * 65u + cl] = bv.x;\n"
    "                        smem_b[(d4 + 1u) * 65u + cl] = bv.y;\n"
    "                        smem_b[(d4 + 2u) * 65u + cl] = bv.z;\n"
    "                        smem_b[(d4 + 3u) * 65u + cl] = bv.w;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    GMM_MMA_4X4_STEP(smem_a, 17u, smem_b, 65u, sg_r, sg_c)\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    float4 x20 = xv0 * xv0, x21 = xv1 * xv1;\n"
    "                    da0[0] = x20.x; da0[1] = x20.y; da0[2] = x20.z; da0[3] = x20.w;\n"
    "                    da1[0] = x21.x; da1[1] = x21.y; da1[2] = x21.z; da1[3] = x21.w;\n"
    "                    for (uint rep = 0u; rep < 2u; rep++) {\n"
    "                        const uint cl = lr0 + rep * 32u;\n"
    "                        const uint gk = k0 + cl;\n"
    "                        float4 av = float4(0.0f);\n"
    "                        if (gk < k) {\n"
    "                            const device float *ar = wa + (ulong)gk * d;\n"
    "                            if (gd + 0u < d) av.x = ar[gd + 0u];\n"
    "                            if (gd + 1u < d) av.y = ar[gd + 1u];\n"
    "                            if (gd + 2u < d) av.z = ar[gd + 2u];\n"
    "                            if (gd + 3u < d) av.w = ar[gd + 3u];\n"
    "                        }\n"
    "                        smem_b[(d4 + 0u) * 65u + cl] = av.x;\n"
    "                        smem_b[(d4 + 1u) * 65u + cl] = av.y;\n"
    "                        smem_b[(d4 + 2u) * 65u + cl] = av.z;\n"
    "                        smem_b[(d4 + 3u) * 65u + cl] = av.w;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    GMM_MMA_4X4_STEP(smem_a, 17u, smem_b, 65u, sg_r, sg_c)\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "\n"
    "                simdgroup_store(c00, smem + (sg_r +  0u) * 64u + sg_c +  0u, 64u);\n"
    "                simdgroup_store(c01, smem + (sg_r +  0u) * 64u + sg_c +  8u, 64u);\n"
    "                simdgroup_store(c02, smem + (sg_r +  0u) * 64u + sg_c + 16u, 64u);\n"
    "                simdgroup_store(c03, smem + (sg_r +  0u) * 64u + sg_c + 24u, 64u);\n"
    "                simdgroup_store(c10, smem + (sg_r +  8u) * 64u + sg_c +  0u, 64u);\n"
    "                simdgroup_store(c11, smem + (sg_r +  8u) * 64u + sg_c +  8u, 64u);\n"
    "                simdgroup_store(c12, smem + (sg_r +  8u) * 64u + sg_c + 16u, 64u);\n"
    "                simdgroup_store(c13, smem + (sg_r +  8u) * 64u + sg_c + 24u, 64u);\n"
    "                simdgroup_store(c20, smem + (sg_r + 16u) * 64u + sg_c +  0u, 64u);\n"
    "                simdgroup_store(c21, smem + (sg_r + 16u) * 64u + sg_c +  8u, 64u);\n"
    "                simdgroup_store(c22, smem + (sg_r + 16u) * 64u + sg_c + 16u, 64u);\n"
    "                simdgroup_store(c23, smem + (sg_r + 16u) * 64u + sg_c + 24u, 64u);\n"
    "                simdgroup_store(c30, smem + (sg_r + 24u) * 64u + sg_c +  0u, 64u);\n"
    "                simdgroup_store(c31, smem + (sg_r + 24u) * 64u + sg_c +  8u, 64u);\n"
    "                simdgroup_store(c32, smem + (sg_r + 24u) * 64u + sg_c + 16u, 64u);\n"
    "                simdgroup_store(c33, smem + (sg_r + 24u) * 64u + sg_c + 24u, 64u);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "                const uint my_r = lid >> 1;\n"
    "                const uint half_c = (lid & 1u) * 32u;\n"
    "                threadgroup float *rr = smem + my_r * 64u + half_c;\n"
    "                if (phase == 0u) {\n"
    "                    if (my_r < rows) {\n"
    "                        float old_mx = row_mx[my_r];\n"
    "                        float mx = old_mx;\n"
    "                        for (uint u = 0u; u < 32u; u++) {\n"
    "                            uint gk = k0 + half_c + u;\n"
    "                            float v = (gk < k) ? (rr[u] + c_quad[gk]) : -INFINITY;\n"
    "                            rr[u] = v;\n"
    "                            if (v > mx) mx = v;\n"
    "                        }\n"
    "                        mx = max(mx, simd_shuffle_xor(mx, 1u));\n"
    "                        float se = 0.0f;\n"
    "                        for (uint u = 0u; u < 32u; u++) {\n"
    "                            uint gk = k0 + half_c + u;\n"
    "                            se += (gk < k) ? exp(rr[u] - mx) : 0.0f;\n"
    "                        }\n"
    "                        se = se + simd_shuffle_xor(se, 1u);\n"
    "                        if ((lid & 1u) == 0u) {\n"
    "                            float prev_s = row_se[my_r];\n"
    "                            if (mx > old_mx && prev_s > 0.0f) prev_s *= exp(old_mx - mx);\n"
    "                            row_mx[my_r] = mx;\n"
    "                            row_se[my_r] = prev_s + se;\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    continue;\n"
    "                }\n"
    "\n"
    "                if (my_r < rows) {\n"
    "                    float mx = row_mx[my_r];\n"
    "                    float inv_s = 1.0f / row_se[my_r];\n"
    "                    for (uint u = 0u; u < 32u; u++) {\n"
    "                        uint gk = k0 + half_c + u;\n"
    "                        rr[u] = (gk < k) ? (exp(rr[u] + c_quad[gk] - mx) * inv_s) : 0.0f;\n"
    "                    }\n"
    "                } else {\n"
    "                    for (uint u = 0u; u < 32u; u++) rr[u] = 0.0f;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "                if (lid < 64u && (k0 + lid) < k) {\n"
    "                    float s = 0.0f;\n"
    "                    for (uint r = 0u; r < rows; r++) s += smem[r * 64u + lid];\n"
    "                    pnk[k0 + lid] += s;\n"
    "                }\n"
    "\n"
    "                for (uint d_blk = 0u; d_blk < d; d_blk += 64u) {\n"
    "                    for (uint pass = 0u; pass < 2u; pass++) {\n"
    "                        c00 = simdgroup_float8x8(0.0f); c01 = simdgroup_float8x8(0.0f);\n"
    "                        c02 = simdgroup_float8x8(0.0f); c03 = simdgroup_float8x8(0.0f);\n"
    "                        c10 = simdgroup_float8x8(0.0f); c11 = simdgroup_float8x8(0.0f);\n"
    "                        c12 = simdgroup_float8x8(0.0f); c13 = simdgroup_float8x8(0.0f);\n"
    "                        c20 = simdgroup_float8x8(0.0f); c21 = simdgroup_float8x8(0.0f);\n"
    "                        c22 = simdgroup_float8x8(0.0f); c23 = simdgroup_float8x8(0.0f);\n"
    "                        c30 = simdgroup_float8x8(0.0f); c31 = simdgroup_float8x8(0.0f);\n"
    "                        c32 = simdgroup_float8x8(0.0f); c33 = simdgroup_float8x8(0.0f);\n"
    "                        for (uint m0 = 0u; m0 < rows; m0 += 16u) {\n"
    "                            const uint ml = lid >> 3;\n"
    "                            const uint dl = (lid & 7u) * 8u;\n"
    "                            threadgroup float *dx = smem_x + ml * 65u + dl;\n"
    "                            if (m0 + ml < rows) {\n"
    "                                const device float *xr = X + (ulong)(base + m0 + ml) * d;\n"
    "                                for (uint u = 0u; u < 8u; u++) {\n"
    "                                    uint gd = d_blk + dl + u;\n"
    "                                    float v = (gd < d) ? (xr[gd] - mu_g[gd]) : 0.0f;\n"
    "                                    dx[u] = (pass == 0u) ? v : (v * v);\n"
    "                                }\n"
    "                            } else {\n"
    "                                for (uint u = 0u; u < 8u; u++) dx[u] = 0.0f;\n"
    "                            }\n"
    "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                            for (uint mm = 0u; mm < 16u; mm += 8u) {\n"
    "                                simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
    "                                simdgroup_load(a0, smem + (m0 + mm) * 64u + sg_r +  0u, 64u, ulong2(0, 0), true);\n"
    "                                simdgroup_load(a1, smem + (m0 + mm) * 64u + sg_r +  8u, 64u, ulong2(0, 0), true);\n"
    "                                simdgroup_load(a2, smem + (m0 + mm) * 64u + sg_r + 16u, 64u, ulong2(0, 0), true);\n"
    "                                simdgroup_load(a3, smem + (m0 + mm) * 64u + sg_r + 24u, 64u, ulong2(0, 0), true);\n"
    "                                simdgroup_load(b0, smem_x + mm * 65u + sg_c +  0u, 65u);\n"
    "                                simdgroup_load(b1, smem_x + mm * 65u + sg_c +  8u, 65u);\n"
    "                                simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "                                simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "                                simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
    "                                simdgroup_multiply_accumulate(c30, a3, b0, c30);\n"
    "                                simdgroup_load(b0, smem_x + mm * 65u + sg_c + 16u, 65u);\n"
    "                                simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "                                simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "                                simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
    "                                simdgroup_multiply_accumulate(c31, a3, b1, c31);\n"
    "                                simdgroup_load(b1, smem_x + mm * 65u + sg_c + 24u, 65u);\n"
    "                                simdgroup_multiply_accumulate(c02, a0, b0, c02);\n"
    "                                simdgroup_multiply_accumulate(c12, a1, b0, c12);\n"
    "                                simdgroup_multiply_accumulate(c22, a2, b0, c22);\n"
    "                                simdgroup_multiply_accumulate(c32, a3, b0, c32);\n"
    "                                simdgroup_multiply_accumulate(c03, a0, b1, c03);\n"
    "                                simdgroup_multiply_accumulate(c13, a1, b1, c13);\n"
    "                                simdgroup_multiply_accumulate(c23, a2, b1, c23);\n"
    "                                simdgroup_multiply_accumulate(c33, a3, b1, c33);\n"
    "                            }\n"
    "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        }\n"
    "                        device float *dst = (pass == 0u) ? ps1 : ps2;\n"
    "                        for (uint band = 0u; band < 4u; band++) {\n"
    "                            const uint br = band * 16u;\n"
    "                            if ((band < 2u && sg < 2u) || (band >= 2u && sg >= 2u)) {\n"
    "                                if ((band & 1u) == 0u) {\n"
    "                                    simdgroup_store(c00, smem_x + 0u * 65u + sg_c +  0u, 65u);\n"
    "                                    simdgroup_store(c01, smem_x + 0u * 65u + sg_c +  8u, 65u);\n"
    "                                    simdgroup_store(c02, smem_x + 0u * 65u + sg_c + 16u, 65u);\n"
    "                                    simdgroup_store(c03, smem_x + 0u * 65u + sg_c + 24u, 65u);\n"
    "                                    simdgroup_store(c10, smem_x + 8u * 65u + sg_c +  0u, 65u);\n"
    "                                    simdgroup_store(c11, smem_x + 8u * 65u + sg_c +  8u, 65u);\n"
    "                                    simdgroup_store(c12, smem_x + 8u * 65u + sg_c + 16u, 65u);\n"
    "                                    simdgroup_store(c13, smem_x + 8u * 65u + sg_c + 24u, 65u);\n"
    "                                } else {\n"
    "                                    simdgroup_store(c20, smem_x + 0u * 65u + sg_c +  0u, 65u);\n"
    "                                    simdgroup_store(c21, smem_x + 0u * 65u + sg_c +  8u, 65u);\n"
    "                                    simdgroup_store(c22, smem_x + 0u * 65u + sg_c + 16u, 65u);\n"
    "                                    simdgroup_store(c23, smem_x + 0u * 65u + sg_c + 24u, 65u);\n"
    "                                    simdgroup_store(c30, smem_x + 8u * 65u + sg_c +  0u, 65u);\n"
    "                                    simdgroup_store(c31, smem_x + 8u * 65u + sg_c +  8u, 65u);\n"
    "                                    simdgroup_store(c32, smem_x + 8u * 65u + sg_c + 16u, 65u);\n"
    "                                    simdgroup_store(c33, smem_x + 8u * 65u + sg_c + 24u, 65u);\n"
    "                                }\n"
    "                            }\n"
    "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                            const uint dl = lid & 63u;\n"
    "                            const uint gd = d_blk + dl;\n"
    "                            if (gd < d) {\n"
    "                                const uint r_start = (lid >> 6) * 8u;\n"
    "                                for (uint u = 0u; u < 8u; u++) {\n"
    "                                    uint gk = k0 + br + r_start + u;\n"
    "                                    if (gk < k) dst[(ulong)gk * d + gd] += smem_x[(r_start + u) * 65u + dl];\n"
    "                                }\n"
    "                            }\n"
    "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            if (phase == 0u && lid < rows) {\n"
    "                ll_acc = twosum_add(ll_acc, row_mx[lid] + log(row_se[lid]));\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
    "        float ox = simd_shuffle_down(ll_acc.x, off);\n"
    "        float oy = simd_shuffle_down(ll_acc.y, off);\n"
    "        ll_acc = twosum_pair(ll_acc, float2(ox, oy));\n"
    "    }\n"
    "    if (sgl == 0u) tg_ll[sg] = ll_acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        part_ll[p] = twosum_pair(twosum_pair(tg_ll[0], tg_ll[1]),\n"
    "                                 twosum_pair(tg_ll[2], tg_ll[3]));\n"
    "    }\n"
    "}\n"
    "\n"
    "// Exact direct cancellation-safe GMM E+M fallback (centered on mu_old).\n"
    "kernel void gmm_em_direct_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *means [[buffer(1)]],\n"
    "    const device float *inv_var [[buffer(2)]],\n"
    "    const device float *log_const [[buffer(3)]],\n"
    "    device float *part_nk [[buffer(4)]],\n"
    "    device float *part_s1 [[buffer(5)]],\n"
    "    device float *part_s2 [[buffer(6)]],\n"
    "    device float2 *part_ll [[buffer(7)]],\n"
    "    constant GmmParams &P [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float tg_red[4];\n"
    "    threadgroup float tg_mx;\n"
    "    threadgroup float tg_se;\n"
    "    const uint p = tgid;\n"
    "    const uint np = P.n_parts;\n"
    "    const uint k = P.k;\n"
    "    const uint d = P.d;\n"
    "    const uint r0 = P.n_start + uint(((ulong)p * P.n_count) / np);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(p + 1u) * P.n_count) / np);\n"
    "    const ulong kd = (ulong)k * d;\n"
    "    device float *pnk = part_nk + (ulong)p * k;\n"
    "    device float *ps1 = part_s1 + (ulong)p * kd;\n"
    "    device float *ps2 = part_s2 + (ulong)p * kd;\n"
    "    for (uint c = lid; c < k; c += 128u) pnk[c] = 0.0f;\n"
    "    for (ulong idx = lid; idx < kd; idx += 128u) { ps1[idx] = 0.0f; ps2[idx] = 0.0f; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float2 ll_acc = float2(0.0f);\n"
    "    for (uint r = r0; r < r1; r++) {\n"
    "        const device float *xr = X + (ulong)r * d;\n"
    "        float mx = -INFINITY;\n"
    "        for (uint c = 0u; c < k; c++) {\n"
    "            const device float *mc = means + (ulong)c * d;\n"
    "            const device float *iv = inv_var + (ulong)c * d;\n"
    "            float qsum = 0.0f;\n"
    "            for (uint q = lid; q < d; q += 128u) {\n"
    "                float df = xr[q] - mc[q];\n"
    "                qsum = fma(df * df, iv[q], qsum);\n"
    "            }\n"
    "            qsum = simd_sum(qsum);\n"
    "            if (sgl == 0u) tg_red[sg] = qsum;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (lid == 0u) {\n"
    "                float tot = (tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3]);\n"
    "                float lp = fma(-0.5f, tot, log_const[c]);\n"
    "                if (lp > mx) mx = lp;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (lid == 0u) tg_mx = mx;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const float rmx = tg_mx;\n"
    "        float se = 0.0f;\n"
    "        for (uint c = 0u; c < k; c++) {\n"
    "            const device float *mc = means + (ulong)c * d;\n"
    "            const device float *iv = inv_var + (ulong)c * d;\n"
    "            float qsum = 0.0f;\n"
    "            for (uint q = lid; q < d; q += 128u) {\n"
    "                float df = xr[q] - mc[q];\n"
    "                qsum = fma(df * df, iv[q], qsum);\n"
    "            }\n"
    "            qsum = simd_sum(qsum);\n"
    "            if (sgl == 0u) tg_red[sg] = qsum;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (lid == 0u) {\n"
    "                float tot = (tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3]);\n"
    "                se += exp(fma(-0.5f, tot, log_const[c]) - rmx);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (lid == 0u) {\n"
    "            tg_se = se;\n"
    "            ll_acc = twosum_add(ll_acc, rmx + log(se));\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const float inv_se = 1.0f / tg_se;\n"
    "        for (uint c = 0u; c < k; c++) {\n"
    "            const device float *mc = means + (ulong)c * d;\n"
    "            const device float *iv = inv_var + (ulong)c * d;\n"
    "            float qsum = 0.0f;\n"
    "            for (uint q = lid; q < d; q += 128u) {\n"
    "                float df = xr[q] - mc[q];\n"
    "                qsum = fma(df * df, iv[q], qsum);\n"
    "            }\n"
    "            qsum = simd_sum(qsum);\n"
    "            if (sgl == 0u) tg_red[sg] = qsum;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            float tot = (tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3]);\n"
    "            float resp = exp(fma(-0.5f, tot, log_const[c]) - rmx) * inv_se;\n"
    "            if (lid == 0u) pnk[c] += resp;\n"
    "            for (uint q = lid; q < d; q += 128u) {\n"
    "                ulong idx = (ulong)c * d + q;\n"
    "                float df = xr[q] - mc[q];\n"
    "                ps1[idx] = fma(resp, xr[q], ps1[idx]);\n"
    "                ps2[idx] = fma(resp, df * df, ps2[idx]);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    if (lid == 0u) part_ll[p] = ll_acc;\n"
    "}\n"
    "\n"
    "kernel void gmm_mstep_f32(\n"
    "    const device float *part_nk [[buffer(0)]],\n"
    "    const device float *part_s1 [[buffer(1)]],\n"
    "    const device float *part_s2 [[buffer(2)]],\n"
    "    const device float *mu_g [[buffer(3)]],\n"
    "    device float *weights [[buffer(4)]],\n"
    "    device float *means [[buffer(5)]],\n"
    "    device float *vars [[buffer(6)]],\n"
    "    device GmmState *st [[buffer(7)]],\n"
    "    constant GmmParams &P [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    if (P.iter_idx > 0u && st->converged != 0u) return;\n"
    "    const uint c = tgid;\n"
    "    if (c >= P.k) return;\n"
    "    const uint d = P.d;\n"
    "    const uint np = P.n_parts;\n"
    "    const ulong kd = (ulong)P.k * d;\n"
    "    float2 nk_acc = float2(0.0f);\n"
    "    for (uint p = 0u; p < np; p++) nk_acc = twosum_add(nk_acc, part_nk[(ulong)p * P.k + c]);\n"
    "    const float nkc = nk_acc.x + nk_acc.y;\n"
    "    if (lid == 0u) {\n"
    "        weights[c] = (nkc > 1e-12f) ? (nkc / float(P.total_n)) : 1e-12f;\n"
    "    }\n"
    "    const uint use_dir = st->use_direct;\n"
    "    for (uint q = lid; q < d; q += 128u) {\n"
    "        ulong idx = (ulong)c * d + q;\n"
    "        if (nkc > 1e-12f) {\n"
    "            float2 a1 = float2(0.0f), a2 = float2(0.0f);\n"
    "            for (uint p = 0u; p < np; p++) {\n"
    "                ulong off = (ulong)p * kd + idx;\n"
    "                a1 = twosum_add(a1, part_s1[off]);\n"
    "                a2 = twosum_add(a2, part_s2[off]);\n"
    "            }\n"
    "            float inv_nk = 1.0f / nkc;\n"
    "            float s1v = (a1.x + a1.y) * inv_nk;\n"
    "            float s2v = (a2.x + a2.y) * inv_nk;\n"
    "            float nm, nv;\n"
    "            if (use_dir != 0u) {\n"
    "                float old_m = means[idx];\n"
    "                nm = s1v;\n"
    "                float dm = nm - old_m;\n"
    "                nv = fma(-dm, dm, s2v);\n"
    "            } else {\n"
    "                nm = s1v + mu_g[q];\n"
    "                nv = fma(-s1v, s1v, s2v);\n"
    "            }\n"
    "            means[idx] = nm;\n"
    "            vars[idx] = max(nv, P.reg_covar);\n"
    "        } else {\n"
    "            vars[idx] = P.reg_covar;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void gmm_mstep_fin_f32(\n"
    "    const device float2 *part_ll [[buffer(0)]],\n"
    "    device float *weights [[buffer(1)]],\n"
    "    device float *ll_out [[buffer(2)]],\n"
    "    device GmmState *st [[buffer(3)]],\n"
    "    constant GmmParams &P [[buffer(4)]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    if (lid != 0u) return;\n"
    "    if (P.iter_idx > 0u && st->converged != 0u) return;\n"
    "    float2 ws = float2(0.0f);\n"
    "    for (uint c = 0u; c < P.k; c++) ws = twosum_add(ws, weights[c]);\n"
    "    float wtot = ws.x + ws.y;\n"
    "    if (wtot > 0.0f) {\n"
    "        float inv_w = 1.0f / wtot;\n"
    "        for (uint c = 0u; c < P.k; c++) weights[c] *= inv_w;\n"
    "    }\n"
    "    float2 ll = float2(0.0f);\n"
    "    for (uint p = 0u; p < P.n_parts; p++) ll = twosum_pair(ll, part_ll[p]);\n"
    "    if (P.iter_idx > 0u) {\n"
    "        float diff = fabs((ll.x - st->prev_ll_hi) + (ll.y - st->prev_ll_lo)) / float(P.total_n);\n"
    "        st->ll_change = diff;\n"
    "        if (P.fixed_iters == 0u && diff <= P.tol) st->converged = 1u;\n"
    "    }\n"
    "    st->ll_hi = ll.x; st->ll_lo = ll.y;\n"
    "    st->prev_ll_hi = ll.x; st->prev_ll_lo = ll.y;\n"
    "    st->iters_done = P.iter_idx + 1u;\n"
    "    if (P.has_ll_out != 0u) ll_out[0] = ll.x + ll.y;\n"
    "}\n"
    "\n"
    "kernel void gmm_reduce_partial_f32(\n"
    "    const device float *part_nk [[buffer(0)]],\n"
    "    const device float *part_s1 [[buffer(1)]],\n"
    "    const device float *part_s2 [[buffer(2)]],\n"
    "    const device float2 *part_ll [[buffer(3)]],\n"
    "    device float2 *out_nk [[buffer(4)]],\n"
    "    device float2 *out_s1 [[buffer(5)]],\n"
    "    device float2 *out_s2 [[buffer(6)]],\n"
    "    device GmmState *st [[buffer(7)]],\n"
    "    constant GmmParams &P [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    const uint c = tgid;\n"
    "    if (c >= P.k) return;\n"
    "    const uint d = P.d;\n"
    "    const uint np = P.n_parts;\n"
    "    const ulong kd = (ulong)P.k * d;\n"
    "    if (lid == 0u) {\n"
    "        float2 nk = float2(0.0f);\n"
    "        for (uint p = 0u; p < np; p++) nk = twosum_add(nk, part_nk[(ulong)p * P.k + c]);\n"
    "        out_nk[c] = nk;\n"
    "        if (c == 0u) {\n"
    "            float2 ll = float2(0.0f);\n"
    "            for (uint p = 0u; p < np; p++) ll = twosum_pair(ll, part_ll[p]);\n"
    "            st->ll_hi = ll.x; st->ll_lo = ll.y;\n"
    "        }\n"
    "    }\n"
    "    for (uint q = lid; q < d; q += 128u) {\n"
    "        ulong idx = (ulong)c * d + q;\n"
    "        float2 a1 = float2(0.0f), a2 = float2(0.0f);\n"
    "        for (uint p = 0u; p < np; p++) {\n"
    "            ulong off = (ulong)p * kd + idx;\n"
    "            a1 = twosum_add(a1, part_s1[off]);\n"
    "            a2 = twosum_add(a2, part_s2[off]);\n"
    "        }\n"
    "        out_s1[idx] = a1;\n"
    "        out_s2[idx] = a2;\n"
    "    }\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Single-Pass Register-Fused L2 Logistic Regression (1 DRAM Read of X!)\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void lr_fused_f4_256(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *Y [[buffer(1)]],\n"
    "    const device float *W [[buffer(2)]],\n"
    "    device float *part_gw [[buffer(3)]],\n"
    "    device float2 *part_loss [[buffer(4)]],\n"
    "    device float2 *part_gb [[buffer(5)]],\n"
    "    constant LrParams &P [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float tg_gw[4][256];\n"
    "    threadgroup float2 tg_loss[4];\n"
    "    threadgroup float2 tg_gb[4];\n"
    "\n"
    "    const uint d4 = P.d >> 2;\n"
    "    const device float4 *W4 = reinterpret_cast<const device float4 *>(W);\n"
    "    const float4 w0 = (sgl < d4) ? W4[sgl] : float4(0.0f);\n"
    "    const float4 w1 = (sgl + 32u < d4) ? W4[sgl + 32u] : float4(0.0f);\n"
    "    float4 g0 = float4(0.0f), g1 = float4(0.0f);\n"
    "    float2 l_acc = float2(0.0f), gb_acc = float2(0.0f);\n"
    "\n"
    "    const uint r0 = P.n_start + uint(((ulong)tgid * P.n_count) / P.ntg);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(tgid + 1u) * P.n_count) / P.ntg);\n"
    "    const float b_eff = (P.no_intercept != 0u) ? 0.0f : P.b;\n"
    "\n"
    "    for (uint i = r0 + sg; i < r1; i += 4u) {\n"
    "        const device float4 *X4 = reinterpret_cast<const device float4 *>(X + (ulong)i * P.d);\n"
    "        const float4 x0 = (sgl < d4) ? X4[sgl] : float4(0.0f);\n"
    "        const float4 x1 = (sgl + 32u < d4) ? X4[sgl + 32u] : float4(0.0f);\n"
    "        float z = dot(x0, w0) + dot(x1, w1);\n"
    "        z = simd_sum(z) + b_eff;\n"
    "        const float yi = Y[i];\n"
    "        const float az = fabs(z);\n"
    "        const float e = exp(-az);\n"
    "        const float sp = stable_log1p_pos(e);\n"
    "        const float li = (z >= 0.0f) ? fma(z, 1.0f - yi, sp) : fma(-yi, z, sp);\n"
    "        const float pr = (z >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));\n"
    "        const float res = pr - yi;\n"
    "        if (sgl == 0u) {\n"
    "            l_acc = twosum_add(l_acc, li);\n"
    "            gb_acc = twosum_add(gb_acc, res);\n"
    "        }\n"
    "        g0 = fma(x0, float4(res), g0);\n"
    "        g1 = fma(x1, float4(res), g1);\n"
    "    }\n"
    "\n"
    "    if (sgl < d4) {\n"
    "        uint off = sgl * 4u;\n"
    "        tg_gw[sg][off + 0u] = g0.x; tg_gw[sg][off + 1u] = g0.y;\n"
    "        tg_gw[sg][off + 2u] = g0.z; tg_gw[sg][off + 3u] = g0.w;\n"
    "    }\n"
    "    if (sgl + 32u < d4) {\n"
    "        uint off = (sgl + 32u) * 4u;\n"
    "        tg_gw[sg][off + 0u] = g1.x; tg_gw[sg][off + 1u] = g1.y;\n"
    "        tg_gw[sg][off + 2u] = g1.z; tg_gw[sg][off + 3u] = g1.w;\n"
    "    }\n"
    "    if (sgl == 0u) { tg_loss[sg] = l_acc; tg_gb[sg] = gb_acc; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    device float *pgw = part_gw + (ulong)tgid * P.d;\n"
    "    for (uint q = lid; q < P.d; q += 128u) {\n"
    "        pgw[q] = (tg_gw[0][q] + tg_gw[1][q]) + (tg_gw[2][q] + tg_gw[3][q]);\n"
    "    }\n"
    "    if (lid == 0u) {\n"
    "        part_loss[tgid] = twosum_pair(twosum_pair(tg_loss[0], tg_loss[1]),\n"
    "                                      twosum_pair(tg_loss[2], tg_loss[3]));\n"
    "        part_gb[tgid] = twosum_pair(twosum_pair(tg_gb[0], tg_gb[1]),\n"
    "                                    twosum_pair(tg_gb[2], tg_gb[3]));\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lr_fused_f4_512(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *Y [[buffer(1)]],\n"
    "    const device float *W [[buffer(2)]],\n"
    "    device float *part_gw [[buffer(3)]],\n"
    "    device float2 *part_loss [[buffer(4)]],\n"
    "    device float2 *part_gb [[buffer(5)]],\n"
    "    constant LrParams &P [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float tg_gw[4][512];\n"
    "    threadgroup float2 tg_loss[4];\n"
    "    threadgroup float2 tg_gb[4];\n"
    "\n"
    "    const uint d4 = P.d >> 2;\n"
    "    const device float4 *W4 = reinterpret_cast<const device float4 *>(W);\n"
    "    const float4 w0 = (sgl +  0u < d4) ? W4[sgl +  0u] : float4(0.0f);\n"
    "    const float4 w1 = (sgl + 32u < d4) ? W4[sgl + 32u] : float4(0.0f);\n"
    "    const float4 w2 = (sgl + 64u < d4) ? W4[sgl + 64u] : float4(0.0f);\n"
    "    const float4 w3 = (sgl + 96u < d4) ? W4[sgl + 96u] : float4(0.0f);\n"
    "    float4 g0 = float4(0.0f), g1 = float4(0.0f);\n"
    "    float4 g2 = float4(0.0f), g3 = float4(0.0f);\n"
    "    float2 l_acc = float2(0.0f), gb_acc = float2(0.0f);\n"
    "\n"
    "    const uint r0 = P.n_start + uint(((ulong)tgid * P.n_count) / P.ntg);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(tgid + 1u) * P.n_count) / P.ntg);\n"
    "    const float b_eff = (P.no_intercept != 0u) ? 0.0f : P.b;\n"
    "\n"
    "    for (uint i = r0 + sg; i < r1; i += 4u) {\n"
    "        const device float4 *X4 = reinterpret_cast<const device float4 *>(X + (ulong)i * P.d);\n"
    "        const float4 x0 = (sgl +  0u < d4) ? X4[sgl +  0u] : float4(0.0f);\n"
    "        const float4 x1 = (sgl + 32u < d4) ? X4[sgl + 32u] : float4(0.0f);\n"
    "        const float4 x2 = (sgl + 64u < d4) ? X4[sgl + 64u] : float4(0.0f);\n"
    "        const float4 x3 = (sgl + 96u < d4) ? X4[sgl + 96u] : float4(0.0f);\n"
    "        float z = (dot(x0, w0) + dot(x1, w1)) + (dot(x2, w2) + dot(x3, w3));\n"
    "        z = simd_sum(z) + b_eff;\n"
    "        const float yi = Y[i];\n"
    "        const float az = fabs(z);\n"
    "        const float e = exp(-az);\n"
    "        const float sp = stable_log1p_pos(e);\n"
    "        const float li = (z >= 0.0f) ? fma(z, 1.0f - yi, sp) : fma(-yi, z, sp);\n"
    "        const float pr = (z >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));\n"
    "        const float res = pr - yi;\n"
    "        if (sgl == 0u) {\n"
    "            l_acc = twosum_add(l_acc, li);\n"
    "            gb_acc = twosum_add(gb_acc, res);\n"
    "        }\n"
    "        g0 = fma(x0, float4(res), g0);\n"
    "        g1 = fma(x1, float4(res), g1);\n"
    "        g2 = fma(x2, float4(res), g2);\n"
    "        g3 = fma(x3, float4(res), g3);\n"
    "    }\n"
    "\n"
    "    if (sgl +  0u < d4) { uint o = (sgl +  0u)*4u; tg_gw[sg][o]=g0.x; tg_gw[sg][o+1]=g0.y; tg_gw[sg][o+2]=g0.z; tg_gw[sg][o+3]=g0.w; }\n"
    "    if (sgl + 32u < d4) { uint o = (sgl + 32u)*4u; tg_gw[sg][o]=g1.x; tg_gw[sg][o+1]=g1.y; tg_gw[sg][o+2]=g1.z; tg_gw[sg][o+3]=g1.w; }\n"
    "    if (sgl + 64u < d4) { uint o = (sgl + 64u)*4u; tg_gw[sg][o]=g2.x; tg_gw[sg][o+1]=g2.y; tg_gw[sg][o+2]=g2.z; tg_gw[sg][o+3]=g2.w; }\n"
    "    if (sgl + 96u < d4) { uint o = (sgl + 96u)*4u; tg_gw[sg][o]=g3.x; tg_gw[sg][o+1]=g3.y; tg_gw[sg][o+2]=g3.z; tg_gw[sg][o+3]=g3.w; }\n"
    "    if (sgl == 0u) { tg_loss[sg] = l_acc; tg_gb[sg] = gb_acc; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    device float *pgw = part_gw + (ulong)tgid * P.d;\n"
    "    for (uint q = lid; q < P.d; q += 128u) {\n"
    "        pgw[q] = (tg_gw[0][q] + tg_gw[1][q]) + (tg_gw[2][q] + tg_gw[3][q]);\n"
    "    }\n"
    "    if (lid == 0u) {\n"
    "        part_loss[tgid] = twosum_pair(twosum_pair(tg_loss[0], tg_loss[1]),\n"
    "                                      twosum_pair(tg_loss[2], tg_loss[3]));\n"
    "        part_gb[tgid] = twosum_pair(twosum_pair(tg_gb[0], tg_gb[1]),\n"
    "                                    twosum_pair(tg_gb[2], tg_gb[3]));\n"
    "    }\n"
    "}\n"
    "\n"
    "// Single-pass register-fused Logistic Regression for d <= 128 with any\n"
    "// row stride. Same reduction and same threadgroup state as\n"
    "// lr_fused_f4_256, but the row is loaded with scalar lanes instead of\n"
    "// float4, so X does not have to be 16-byte aligned at every row. The\n"
    "// slots past d are multiplied by zero weights and contribute nothing.\n"
    "kernel void lr_fused_gen_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *Y [[buffer(1)]],\n"
    "    const device float *W [[buffer(2)]],\n"
    "    device float *part_gw [[buffer(3)]],\n"
    "    device float2 *part_loss [[buffer(4)]],\n"
    "    device float2 *part_gb [[buffer(5)]],\n"
    "    constant LrParams &P [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float tg_gw[4][128];\n"
    "    threadgroup float2 tg_loss[4];\n"
    "    threadgroup float2 tg_gb[4];\n"
    "\n"
    "    const uint d = P.d;\n"
    "    const bool k1 = (sgl + 32u < d), k2 = (sgl + 64u < d);\n"
    "    const bool k3 = (sgl + 96u < d);\n"
    "    const float w0 = (sgl < d) ? W[sgl] : 0.0f;\n"
    "    const float w1 = k1 ? W[sgl + 32u] : 0.0f;\n"
    "    const float w2 = k2 ? W[sgl + 64u] : 0.0f;\n"
    "    const float w3 = k3 ? W[sgl + 96u] : 0.0f;\n"
    "    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;\n"
    "    float2 l_acc = float2(0.0f), gb_acc = float2(0.0f);\n"
    "\n"
    "    const uint r0 = P.n_start + uint(((ulong)tgid * P.n_count) / P.ntg);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(tgid + 1u) * P.n_count) / P.ntg);\n"
    "    const float b_eff = (P.no_intercept != 0u) ? 0.0f : P.b;\n"
    "\n"
    "    for (uint i = r0 + sg; i < r1; i += 4u) {\n"
    "        const device float *xr = X + (ulong)i * d;\n"
    "        const float x0 = (sgl < d) ? xr[sgl] : 0.0f;\n"
    "        const float x1 = k1 ? xr[sgl + 32u] : 0.0f;\n"
    "        const float x2 = k2 ? xr[sgl + 64u] : 0.0f;\n"
    "        const float x3 = k3 ? xr[sgl + 96u] : 0.0f;\n"
    "        float z = fma(x0, w0, fma(x1, w1, fma(x2, w2, x3 * w3)));\n"
    "        z = simd_sum(z) + b_eff;\n"
    "        const float yi = Y[i];\n"
    "        const float az = fabs(z);\n"
    "        const float e = exp(-az);\n"
    "        const float sp = stable_log1p_pos(e);\n"
    "        const float li = (z >= 0.0f) ? fma(z, 1.0f - yi, sp) : fma(-yi, z, sp);\n"
    "        const float pr = (z >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));\n"
    "        const float res = pr - yi;\n"
    "        if (sgl == 0u) {\n"
    "            l_acc = twosum_add(l_acc, li);\n"
    "            gb_acc = twosum_add(gb_acc, res);\n"
    "        }\n"
    "        g0 = fma(x0, res, g0);\n"
    "        g1 = fma(x1, res, g1);\n"
    "        g2 = fma(x2, res, g2);\n"
    "        g3 = fma(x3, res, g3);\n"
    "    }\n"
    "\n"
    "    if (sgl < d) tg_gw[sg][sgl] = g0;\n"
    "    if (k1) tg_gw[sg][sgl + 32u] = g1;\n"
    "    if (k2) tg_gw[sg][sgl + 64u] = g2;\n"
    "    if (k3) tg_gw[sg][sgl + 96u] = g3;\n"
    "    if (sgl == 0u) { tg_loss[sg] = l_acc; tg_gb[sg] = gb_acc; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    device float *pgw = part_gw + (ulong)tgid * P.d;\n"
    "    for (uint q = lid; q < P.d; q += 128u) {\n"
    "        pgw[q] = (tg_gw[0][q] + tg_gw[1][q]) + (tg_gw[2][q] + tg_gw[3][q]);\n"
    "    }\n"
    "    if (lid == 0u) {\n"
    "        part_loss[tgid] = twosum_pair(twosum_pair(tg_loss[0], tg_loss[1]),\n"
    "                                      twosum_pair(tg_loss[2], tg_loss[3]));\n"
    "        part_gb[tgid] = twosum_pair(twosum_pair(tg_gb[0], tg_gb[1]),\n"
    "                                    twosum_pair(tg_gb[2], tg_gb[3]));\n"
    "    }\n"
    "}\n"
    "\n"
    "// Single-pass register-fused Logistic Regression for d <= 512 with any\n"
    "// row stride: lr_fused_gen_f32 widened to sixteen lane slots.\n"
    "kernel void lr_fused_wide_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *Y [[buffer(1)]],\n"
    "    const device float *W [[buffer(2)]],\n"
    "    device float *part_gw [[buffer(3)]],\n"
    "    device float2 *part_loss [[buffer(4)]],\n"
    "    device float2 *part_gb [[buffer(5)]],\n"
    "    constant LrParams &P [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float tg_gw[4][512];\n"
    "    threadgroup float2 tg_loss[4];\n"
    "    threadgroup float2 tg_gb[4];\n"
    "\n"
    "    const uint d = P.d;\n"
    "    float wv[16];\n"
    "    float gv[16];\n"
    "    for (uint u = 0u; u < 16u; u++) {\n"
    "        const uint q = sgl + u * 32u;\n"
    "        wv[u] = (q < d) ? W[q] : 0.0f;\n"
    "        gv[u] = 0.0f;\n"
    "    }\n"
    "    float2 l_acc = float2(0.0f), gb_acc = float2(0.0f);\n"
    "\n"
    "    const uint r0 = P.n_start + uint(((ulong)tgid * P.n_count) / P.ntg);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(tgid + 1u) * P.n_count) / P.ntg);\n"
    "    const float b_eff = (P.no_intercept != 0u) ? 0.0f : P.b;\n"
    "\n"
    "    for (uint i = r0 + sg; i < r1; i += 4u) {\n"
    "        const device float *xr = X + (ulong)i * d;\n"
    "        float xv[16];\n"
    "        float z = 0.0f;\n"
    "        for (uint u = 0u; u < 16u; u++) {\n"
    "            const uint q = sgl + u * 32u;\n"
    "            xv[u] = (q < d) ? xr[q] : 0.0f;\n"
    "            z = fma(xv[u], wv[u], z);\n"
    "        }\n"
    "        z = simd_sum(z) + b_eff;\n"
    "        const float yi = Y[i];\n"
    "        const float az = fabs(z);\n"
    "        const float e = exp(-az);\n"
    "        const float sp = stable_log1p_pos(e);\n"
    "        const float li = (z >= 0.0f) ? fma(z, 1.0f - yi, sp) : fma(-yi, z, sp);\n"
    "        const float pr = (z >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));\n"
    "        const float res = pr - yi;\n"
    "        if (sgl == 0u) {\n"
    "            l_acc = twosum_add(l_acc, li);\n"
    "            gb_acc = twosum_add(gb_acc, res);\n"
    "        }\n"
    "        for (uint u = 0u; u < 16u; u++) {\n"
    "            gv[u] = fma(xv[u], res, gv[u]);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    for (uint u = 0u; u < 16u; u++) {\n"
    "        const uint q = sgl + u * 32u;\n"
    "        if (q < d) tg_gw[sg][q] = gv[u];\n"
    "    }\n"
    "    if (sgl == 0u) { tg_loss[sg] = l_acc; tg_gb[sg] = gb_acc; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    device float *pgw = part_gw + (ulong)tgid * P.d;\n"
    "    for (uint q = lid; q < P.d; q += 128u) {\n"
    "        pgw[q] = (tg_gw[0][q] + tg_gw[1][q]) + (tg_gw[2][q] + tg_gw[3][q]);\n"
    "    }\n"
    "    if (lid == 0u) {\n"
    "        part_loss[tgid] = twosum_pair(twosum_pair(tg_loss[0], tg_loss[1]),\n"
    "                                      twosum_pair(tg_loss[2], tg_loss[3]));\n"
    "        part_gb[tgid] = twosum_pair(twosum_pair(tg_gb[0], tg_gb[1]),\n"
    "                                    twosum_pair(tg_gb[2], tg_gb[3]));\n"
    "    }\n"
    "}\n"
    "\n"
    "// General 2-pass coalesced Logistic Regression for odd D or D > 512.\n"
    "kernel void lr_2pass_z_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *Y [[buffer(1)]],\n"
    "    const device float *W [[buffer(2)]],\n"
    "    device float *resid [[buffer(3)]],\n"
    "    device float2 *part_loss [[buffer(4)]],\n"
    "    device float2 *part_gb [[buffer(5)]],\n"
    "    constant LrParams &P [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float2 tg_loss[4];\n"
    "    threadgroup float2 tg_gb[4];\n"
    "    const uint r0 = P.n_start + uint(((ulong)tgid * P.n_count) / P.ntg);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(tgid + 1u) * P.n_count) / P.ntg);\n"
    "    const uint d = P.d;\n"
    "    const float b_eff = (P.no_intercept != 0u) ? 0.0f : P.b;\n"
    "    float2 l_acc = float2(0.0f), gb_acc = float2(0.0f);\n"
    "\n"
    "    for (uint i = r0 + sg; i < r1; i += 4u) {\n"
    "        const device float *xr = X + (ulong)i * d;\n"
    "        float z = 0.0f;\n"
    "        for (uint q = sgl; q < d; q += 32u) z = fma(xr[q], W[q], z);\n"
    "        z = simd_sum(z) + b_eff;\n"
    "        if (sgl == 0u) {\n"
    "            const float yi = Y[i];\n"
    "            const float az = fabs(z);\n"
    "            const float e = exp(-az);\n"
    "            const float sp = stable_log1p_pos(e);\n"
    "            const float li = (z >= 0.0f) ? fma(z, 1.0f - yi, sp) : fma(-yi, z, sp);\n"
    "            const float pr = (z >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));\n"
    "            const float res = pr - yi;\n"
    "            resid[i - P.n_start] = res;\n"
    "            l_acc = twosum_add(l_acc, li);\n"
    "            gb_acc = twosum_add(gb_acc, res);\n"
    "        }\n"
    "    }\n"
    "    if (sgl == 0u) { tg_loss[sg] = l_acc; tg_gb[sg] = gb_acc; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        part_loss[tgid] = twosum_pair(twosum_pair(tg_loss[0], tg_loss[1]),\n"
    "                                      twosum_pair(tg_loss[2], tg_loss[3]));\n"
    "        part_gb[tgid] = twosum_pair(twosum_pair(tg_gb[0], tg_gb[1]),\n"
    "                                    twosum_pair(tg_gb[2], tg_gb[3]));\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lr_2pass_xtr_f32(\n"
    "    const device float *X [[buffer(0)]],\n"
    "    const device float *resid [[buffer(1)]],\n"
    "    device float *part_gw [[buffer(2)]],\n"
    "    constant LrParams &P [[buffer(3)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup float tg_r[128];\n"
    "    const uint p = tgid.x;\n"
    "    const uint my_d = tgid.y * 128u + lid;\n"
    "    const uint d = P.d;\n"
    "    const uint r0 = P.n_start + uint(((ulong)p * P.n_count) / P.ntg);\n"
    "    const uint r1 = P.n_start + uint(((ulong)(p + 1u) * P.n_count) / P.ntg);\n"
    "    float acc = 0.0f;\n"
    "    for (uint base = r0; base < r1; base += 128u) {\n"
    "        const uint cnt = min(128u, r1 - base);\n"
    "        if (lid < cnt) tg_r[lid] = resid[base + lid - P.n_start];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (my_d < d) {\n"
    "            for (uint u = 0u; u < cnt; u++) {\n"
    "                acc = fma(X[(ulong)(base + u) * d + my_d], tg_r[u], acc);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (my_d < d) part_gw[(ulong)p * d + my_d] = acc;\n"
    "}\n"
    "\n"
    "kernel void lr_reduce_f32(\n"
    "    const device float *W [[buffer(0)]],\n"
    "    const device float *part_gw [[buffer(1)]],\n"
    "    const device float2 *part_loss [[buffer(2)]],\n"
    "    const device float2 *part_gb [[buffer(3)]],\n"
    "    device float *grad_w [[buffer(4)]],\n"
    "    device float *out_scalars [[buffer(5)]],\n"
    "    constant LrParams &P [[buffer(6)]],\n"
    "    uint lid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint sgl [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float2 s_wn2[8];\n"
    "    const uint d = P.d;\n"
    "    const uint ntg = P.ntg;\n"
    "    const float inv_n = 1.0f / float(P.total_n);\n"
    "    float2 wn2 = float2(0.0f);\n"
    "    for (uint q = lid; q < d; q += 256u) {\n"
    "        float2 acc = float2(0.0f);\n"
    "        for (uint p = 0u; p < ntg; p++) acc = twosum_add(acc, part_gw[(ulong)p * d + q]);\n"
    "        float wq = W[q];\n"
    "        wn2 = twosum_add(wn2, wq * wq);\n"
    "        grad_w[q] = fma(P.lambda, wq, (acc.x + acc.y) * inv_n);\n"
    "    }\n"
    "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
    "        float ox = simd_shuffle_down(wn2.x, off);\n"
    "        float oy = simd_shuffle_down(wn2.y, off);\n"
    "        wn2 = twosum_pair(wn2, float2(ox, oy));\n"
    "    }\n"
    "    if (sgl == 0u) s_wn2[sg] = wn2;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u && P.has_scalars != 0u) {\n"
    "        float2 tot_w2 = float2(0.0f);\n"
    "        for (uint u = 0u; u < 8u; u++) tot_w2 = twosum_pair(tot_w2, s_wn2[u]);\n"
    "        float2 tot_l = float2(0.0f), tot_gb = float2(0.0f);\n"
    "        for (uint p = 0u; p < ntg; p++) {\n"
    "            tot_l = twosum_pair(tot_l, part_loss[p]);\n"
    "            tot_gb = twosum_pair(tot_gb, part_gb[p]);\n"
    "        }\n"
    "        float reg = 0.5f * P.lambda * (tot_w2.x + tot_w2.y);\n"
    "        out_scalars[0] = (tot_l.x + tot_l.y) * inv_n + reg;\n"
    "        out_scalars[1] = (P.no_intercept != 0u) ? 0.0f : ((tot_gb.x + tot_gb.y) * inv_n);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lr_reduce_partial_f32(\n"
    "    const device float *part_gw [[buffer(0)]],\n"
    "    const device float2 *part_loss [[buffer(1)]],\n"
    "    const device float2 *part_gb [[buffer(2)]],\n"
    "    device float2 *out_gw [[buffer(3)]],\n"
    "    device float2 *out_meta [[buffer(4)]],\n"
    "    constant LrParams &P [[buffer(5)]],\n"
    "    uint lid [[thread_index_in_threadgroup]]) {\n"
    "    const uint d = P.d;\n"
    "    const uint ntg = P.ntg;\n"
    "    for (uint q = lid; q < d; q += 256u) {\n"
    "        float2 acc = float2(0.0f);\n"
    "        for (uint p = 0u; p < ntg; p++) acc = twosum_add(acc, part_gw[(ulong)p * d + q]);\n"
    "        out_gw[q] = acc;\n"
    "    }\n"
    "    if (lid == 0u) {\n"
    "        float2 tl = float2(0.0f), tg = float2(0.0f);\n"
    "        for (uint p = 0u; p < ntg; p++) {\n"
    "            tl = twosum_pair(tl, part_loss[p]);\n"
    "            tg = twosum_pair(tg, part_gb[p]);\n"
    "        }\n"
    "        out_meta[0] = tl;\n"
    "        out_meta[1] = tg;\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Compiled Pipeline Cache with ARC Cleanup on Partial Failure
// ---------------------------------------------------------------------------

typedef struct cluster_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> km_norm2;
    id<MTLComputePipelineState> km_state_reset;
    id<MTLComputePipelineState> km_assign_tiled;
    id<MTLComputePipelineState> km_prep_refine;
    id<MTLComputePipelineState> km_refine_direct;
    id<MTLComputePipelineState> km_reduce_inertia;
    id<MTLComputePipelineState> km_reduce_inertia_fin;
    id<MTLComputePipelineState> km_accum_part;
    id<MTLComputePipelineState> km_mstep_reduce;
    id<MTLComputePipelineState> km_reduce_partial;
    id<MTLComputePipelineState> km_mstep_check;
    id<MTLComputePipelineState> km_empty_recover;
    id<MTLComputePipelineState> kmpp_update_d2;
    id<MTLComputePipelineState> kmpp_trial_pot;
    id<MTLComputePipelineState> gmm_prep;
    id<MTLComputePipelineState> gmm_em_fused_64;
    id<MTLComputePipelineState> gmm_em_fused_128;
    id<MTLComputePipelineState> gmm_em_fused_gen;
    id<MTLComputePipelineState> gmm_em_direct;
    id<MTLComputePipelineState> gmm_mstep;
    id<MTLComputePipelineState> gmm_mstep_fin;
    id<MTLComputePipelineState> gmm_reduce_partial;
    id<MTLComputePipelineState> lr_fused_f4_256;
    id<MTLComputePipelineState> lr_fused_f4_512;
    id<MTLComputePipelineState> lr_fused_gen;
    id<MTLComputePipelineState> lr_fused_wide;
    id<MTLComputePipelineState> lr_2pass_z;
    id<MTLComputePipelineState> lr_2pass_xtr;
    id<MTLComputePipelineState> lr_reduce;
    id<MTLComputePipelineState> lr_reduce_partial;
    struct cluster_gpu_cache *next;
} cluster_gpu_cache;

static pthread_mutex_t g_cl_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static cluster_gpu_cache *g_cl_cache_head = NULL;

static void clear_cluster_cache(cluster_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->dev = nil;
    c->lib = nil;
    c->km_norm2 = nil;
    c->km_state_reset = nil;
    c->km_assign_tiled = nil;
    c->km_prep_refine = nil;
    c->km_refine_direct = nil;
    c->km_reduce_inertia = nil;
    c->km_reduce_inertia_fin = nil;
    c->km_accum_part = nil;
    c->km_mstep_reduce = nil;
    c->km_reduce_partial = nil;
    c->km_mstep_check = nil;
    c->km_empty_recover = nil;
    c->kmpp_update_d2 = nil;
    c->kmpp_trial_pot = nil;
    c->gmm_prep = nil;
    c->gmm_em_fused_64 = nil;
    c->gmm_em_fused_128 = nil;
    c->gmm_em_fused_gen = nil;
    c->gmm_em_direct = nil;
    c->gmm_mstep = nil;
    c->gmm_mstep_fin = nil;
    c->gmm_reduce_partial = nil;
    c->lr_fused_f4_256 = nil;
    c->lr_fused_f4_512 = nil;
    c->lr_fused_gen = nil;
    c->lr_fused_wide = nil;
    c->lr_2pass_z = nil;
    c->lr_2pass_xtr = nil;
    c->lr_reduce = nil;
    c->lr_reduce_partial = nil;
}

static id<MTLComputePipelineState>
make_cl_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, char *msg,
            size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "missing Metal kernel: %s",
                     name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "PSO %s failed: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static cluster_gpu_cache *get_cluster_gpu_cache(id<MTLDevice> dev, char *msg,
                                                size_t msg_sz)
{
    pthread_mutex_lock(&g_cl_cache_lock);
    for (cluster_gpu_cache *cur = g_cl_cache_head; cur != NULL;
         cur = cur->next) {
        if (cur->dev == dev) {
            pthread_mutex_unlock(&g_cl_cache_lock);
            return cur;
        }
    }

    NSString *full_src =
        [kClusterMslPartA stringByAppendingString:kClusterMslPartB];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:full_src
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_cl_cache_lock);
        return NULL;
    }

    cluster_gpu_cache *node =
        (cluster_gpu_cache *)calloc(1u, sizeof(cluster_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of memory allocating shader cache");
        pthread_mutex_unlock(&g_cl_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    node->km_norm2 = make_cl_pso(dev, lib, @"km_norm2_f32", msg, msg_sz);
    node->km_state_reset =
        make_cl_pso(dev, lib, @"km_state_reset_iter", msg, msg_sz);
    node->km_assign_tiled =
        make_cl_pso(dev, lib, @"km_assign_tiled_f32", msg, msg_sz);
    node->km_prep_refine =
        make_cl_pso(dev, lib, @"km_prep_refine_f32", msg, msg_sz);
    node->km_refine_direct =
        make_cl_pso(dev, lib, @"km_refine_direct_f32", msg, msg_sz);
    node->km_reduce_inertia =
        make_cl_pso(dev, lib, @"km_reduce_inertia_f32", msg, msg_sz);
    node->km_reduce_inertia_fin =
        make_cl_pso(dev, lib, @"km_reduce_inertia_final_f32", msg, msg_sz);
    node->km_accum_part =
        make_cl_pso(dev, lib, @"km_accum_part_f32", msg, msg_sz);
    node->km_mstep_reduce =
        make_cl_pso(dev, lib, @"km_mstep_reduce_f32", msg, msg_sz);
    node->km_reduce_partial =
        make_cl_pso(dev, lib, @"km_reduce_partial_f32", msg, msg_sz);
    node->km_mstep_check =
        make_cl_pso(dev, lib, @"km_mstep_check_f32", msg, msg_sz);
    node->km_empty_recover =
        make_cl_pso(dev, lib, @"km_empty_recover_f32", msg, msg_sz);
    node->kmpp_update_d2 =
        make_cl_pso(dev, lib, @"kmpp_update_d2_f32", msg, msg_sz);
    node->kmpp_trial_pot =
        make_cl_pso(dev, lib, @"kmpp_trial_pot_f32", msg, msg_sz);
    node->gmm_prep = make_cl_pso(dev, lib, @"gmm_prep_f32", msg, msg_sz);
    node->gmm_em_fused_64 =
        make_cl_pso(dev, lib, @"gmm_em_fused_64_f32", msg, msg_sz);
    node->gmm_em_fused_128 =
        make_cl_pso(dev, lib, @"gmm_em_fused_128_f32", msg, msg_sz);
    node->gmm_em_fused_gen =
        make_cl_pso(dev, lib, @"gmm_em_fused_gen_f32", msg, msg_sz);
    node->gmm_em_direct =
        make_cl_pso(dev, lib, @"gmm_em_direct_f32", msg, msg_sz);
    node->gmm_mstep = make_cl_pso(dev, lib, @"gmm_mstep_f32", msg, msg_sz);
    node->gmm_mstep_fin =
        make_cl_pso(dev, lib, @"gmm_mstep_fin_f32", msg, msg_sz);
    node->gmm_reduce_partial =
        make_cl_pso(dev, lib, @"gmm_reduce_partial_f32", msg, msg_sz);
    node->lr_fused_f4_256 =
        make_cl_pso(dev, lib, @"lr_fused_f4_256", msg, msg_sz);
    node->lr_fused_f4_512 =
        make_cl_pso(dev, lib, @"lr_fused_f4_512", msg, msg_sz);
    node->lr_fused_gen =
        make_cl_pso(dev, lib, @"lr_fused_gen_f32", msg, msg_sz);
    node->lr_fused_wide =
        make_cl_pso(dev, lib, @"lr_fused_wide_f32", msg, msg_sz);
    node->lr_2pass_z = make_cl_pso(dev, lib, @"lr_2pass_z_f32", msg, msg_sz);
    node->lr_2pass_xtr =
        make_cl_pso(dev, lib, @"lr_2pass_xtr_f32", msg, msg_sz);
    node->lr_reduce = make_cl_pso(dev, lib, @"lr_reduce_f32", msg, msg_sz);
    node->lr_reduce_partial =
        make_cl_pso(dev, lib, @"lr_reduce_partial_f32", msg, msg_sz);

    const int ok =
        (node->km_norm2 != nil && node->km_state_reset != nil &&
         node->km_assign_tiled != nil && node->km_prep_refine != nil &&
         node->km_refine_direct != nil && node->km_reduce_inertia != nil &&
         node->km_reduce_inertia_fin != nil && node->km_accum_part != nil &&
         node->km_mstep_reduce != nil && node->km_reduce_partial != nil &&
         node->km_mstep_check != nil && node->km_empty_recover != nil &&
         node->kmpp_update_d2 != nil && node->kmpp_trial_pot != nil &&
         node->gmm_prep != nil && node->gmm_em_fused_64 != nil &&
         node->gmm_em_fused_128 != nil && node->gmm_em_fused_gen != nil &&
         node->gmm_em_direct != nil && node->gmm_mstep != nil &&
         node->gmm_mstep_fin != nil && node->gmm_reduce_partial != nil &&
         node->lr_fused_f4_256 != nil && node->lr_fused_f4_512 != nil &&
         node->lr_fused_gen != nil && node->lr_fused_wide != nil &&
         node->lr_2pass_z != nil && node->lr_2pass_xtr != nil &&
         node->lr_reduce != nil && node->lr_reduce_partial != nil);

    if (!ok) {
        clear_cluster_cache(node);
        free(node);
        pthread_mutex_unlock(&g_cl_cache_lock);
        return NULL;
    }

    node->next = g_cl_cache_head;
    g_cl_cache_head = node;
    pthread_mutex_unlock(&g_cl_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    CSC_PRIV_0 = 0,  // xn2 / mu_g / resid
    CSC_PRIV_1 = 1,  // cn2 / wb / part_gw
    CSC_PRIV_2 = 2,  // suspects / wa / part_loss
    CSC_PRIV_3 = 3,  // part_sum / inv_var / part_gb
    CSC_PRIV_4 = 4,  // part_cnt / log_const
    CSC_PRIV_5 = 5,  // part_in / c_quad
    CSC_PRIV_6 = 6,  // part_far_d / part_nk
    CSC_PRIV_7 = 7,  // part_far_i / part_s1
    CSC_PRIV_8 = 8,  // shift_sq / part_s2
    CSC_PRIV_9 = 9,  // empty_mask / part_ll
    CSC_PRIV_10 = 10, // empty_list
    CSC_PRIV_11 = 11, // scratch labels / scratch min_dist (never dummy_buf!)
    CSC_PRIV_12 = 12, // scratch min_dist / scratch ll_out / scratch scalars
    CSC_PRIV_COUNT = 13
};

@interface BmClusterScratch : NSObject {
  @public
    id<MTLBuffer> _priv[CSC_PRIV_COUNT];
    id<MTLBuffer> _state;
    id<MTLBuffer> _shared[4];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmClusterScratch
- (void)dealloc
{
    for (int i = 0; i < CSC_PRIV_COUNT; i++) {
        _priv[i] = nil;
    }
    _state = nil;
    for (int i = 0; i < 4; i++) {
        _shared[i] = nil;
    }
}
@end

static int ensure_c_priv(BmClusterScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_c_state(BmClusterScratch *sc, id<MTLDevice> dev, size_t bytes)
{
    const size_t need = bytes > 256u ? bytes : 256u;
    if (sc->_state == nil || sc->_state.length < need) {
        sc->_state = [dev newBufferWithLength:need
                                      options:MTLResourceStorageModeShared];
    }
    return sc->_state != nil;
}

static int ensure_c_shared(BmClusterScratch *sc, id<MTLDevice> dev, int slot,
                           size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_shared[slot] == nil || sc->_shared[slot].length < need) {
        sc->_shared[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModeShared];
    }
    return sc->_shared[slot] != nil;
}

@interface BmClusterScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmClusterScratch *> *_slots;
}
- (BmClusterScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmClusterScratch *)sc;
@end

@implementation BmClusterScratchPool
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

- (BmClusterScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmClusterScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmClusterScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmClusterScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmClusterScratch *)sc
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
// GPU Cluster Handle, Synchronization, & Adaptive Hetero Split Calibration
// ---------------------------------------------------------------------------

enum {
    CL_OP_KM_ASSIGN = 0,
    CL_OP_KM_FIT = 1,
    CL_OP_GMM_EM = 2,
    CL_OP_LOGREG = 3,
    CL_OP_KMPP = 4,
    CL_OP_COUNT = 5
};

typedef struct cl_hetero_state {
    double gpu_frac;
    uint64_t shape_key;
    uint32_t calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} cl_hetero_state;

struct bm_gpu_cluster {
    bm_cluster_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    cluster_gpu_cache *cache;

    BmClusterScratch *sync_scratch;
    BmClusterScratchPool *encode_pool;

    float user_split_frac;
    cl_hetero_state hetero[CL_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_cluster *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + CL_GPU_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_cluster *ctx,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++ctx->signal;
    [cb encodeSignalEvent:ctx->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(ctx, sig);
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
    if (*slot <= 0.0 || cur > (*slot) * CL_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = CL_HETERO_RATE_WEIGHT * cur +
                (1.0 - CL_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > CL_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    const double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / CL_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = CL_HETERO_RATE_WEIGHT * cur +
                (1.0 - CL_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static double hetero_pick_frac_locked(bm_gpu_cluster *ctx, int op, uint64_t key,
                                      double default_frac, int *cal_wait_out)
{
    cl_hetero_state *hs = &ctx->hetero[op];
    if (hs->shape_key != key) {
        hs->shape_key = key;
        hs->calls = 0u;
        hs->gpu_rate = 0.0;
        hs->cpu_rate = 0.0;
        hs->gpu_launch_ns = 0.0;
        hs->gpu_frac = default_frac;
    }
    if (ctx->user_split_frac > 0.0f) {
        *cal_wait_out = 0;
        return (double)ctx->user_split_frac;
    }
    // Use [cb waitUntilCompleted] on calls 0..3 so GPUStartTime/GPUEndTime are
    // strictly populated before recording GPU rate.
    *cal_wait_out = (hs->calls < CL_HETERO_CAL_CALLS) ? 1 : 0;
    return hs->gpu_frac;
}

// Computes strictly 128-byte cache-line aligned GPU sample count g_n in
// [align, max_gpu] where max_gpu = ((total - align) / align) * align.
// Returns 0 if total < 2 * align (cannot split disjointly on 128B boundaries).
static uint32_t hetero_aligned_split(uint32_t total, uint64_t align,
                                     double frac)
{
    if (align == 0ull) {
        align = 1ull;
    }
    if ((uint64_t)total < 2ull * align) {
        return 0u;
    }
    const uint64_t max_gpu = (((uint64_t)total - align) / align) * align;
    if (max_gpu < align) {
        return 0u;
    }
    uint64_t raw = (uint64_t)llround((double)total * frac);
    uint64_t g = ((raw + align / 2ull) / align) * align;
    if (g < align) {
        g = align;
    }
    if (g > max_gpu) {
        g = max_gpu;
    }
    return (uint32_t)g;
}

static void hetero_record_locked(bm_gpu_cluster *ctx, int op, double total_work,
                                 double gpu_work, double cpu_work,
                                 id<MTLCommandBuffer> cb, uint64_t t_submit_ns,
                                 uint64_t cpu_dur_ns)
{
    cl_hetero_state *hs = &ctx->hetero[op];
    hs->calls++;
    const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
    const uint64_t gpu_start_ns = host_sec_ns(gs);
    const uint64_t gpu_end_ns = host_sec_ns(ge);
    const uint64_t gpu_dur_ns =
        (gpu_end_ns > gpu_start_ns && gs > 0.0) ? (gpu_end_ns - gpu_start_ns)
                                                : 0ull;
    if (gpu_dur_ns > 0ull) {
        update_rate(&hs->gpu_rate, gpu_work, gpu_dur_ns);
        if (gpu_start_ns > t_submit_ns) {
            update_latency(&hs->gpu_launch_ns, gpu_start_ns - t_submit_ns);
        }
    }
    if (cpu_dur_ns > 0ull) {
        update_rate(&hs->cpu_rate, cpu_work, cpu_dur_ns);
    }
    if (ctx->user_split_frac > 0.0f || hs->gpu_rate <= 0.0 ||
        hs->cpu_rate <= 0.0) {
        return;
    }
    const double oh = hs->gpu_launch_ns;
    const double t_cpu_all = total_work / hs->cpu_rate;
    const double t_gpu_all = total_work / hs->gpu_rate;
    double f = (t_cpu_all - oh) / (t_gpu_all + t_cpu_all);
    if (f < CL_HETERO_MIN_FRAC) {
        f = CL_HETERO_MIN_FRAC;
    }
    if (f > CL_HETERO_MAX_FRAC) {
        f = CL_HETERO_MAX_FRAC;
    }
    if (fabs(f - hs->gpu_frac) >= CL_HETERO_HYSTERESIS) {
        hs->gpu_frac = f;
    }
}

static uint32_t choose_km_parts(uint32_t n_count, uint32_t k, uint32_t d)
{
    const size_t kd_bytes = (size_t)k * d * sizeof(float);
    uint32_t p = (kd_bytes > 0u && kd_bytes < CL_MAX_PART_BYTES)
                     ? (uint32_t)(CL_MAX_PART_BYTES / kd_bytes)
                     : 1u;
    const uint32_t cap = (kd_bytes >= 65536u) ? 40u : 80u;
    if (p > cap) {
        p = cap;
    }
    uint32_t max_p = (n_count + 255u) / 256u;
    if (max_p < 1u) {
        max_p = 1u;
    }
    if (p > max_p) {
        p = max_p;
    }
    return p < 1u ? 1u : p;
}

static uint32_t choose_gmm_parts(uint32_t n_count, uint32_t k, uint32_t d)
{
    const size_t two_kd = 2u * (size_t)k * d * sizeof(float);
    uint32_t p = (two_kd > 0u && two_kd < CL_MAX_PART_BYTES)
                     ? (uint32_t)(CL_MAX_PART_BYTES / two_kd)
                     : 1u;
    if (p > 60u) {
        p = 60u;
    }
    uint32_t max_p = (n_count + 63u) / 64u;
    if (max_p < 1u) {
        max_p = 1u;
    }
    if (p > max_p) {
        p = max_p;
    }
    return p < 1u ? 1u : p;
}

static uint32_t choose_lr_ntg(uint32_t n_count)
{
    uint32_t ntg = (n_count + 63u) / 64u;
    if (ntg > CL_LR_NTG) {
        ntg = CL_LR_NTG;
    }
    return ntg < 1u ? 1u : ntg;
}

// ---------------------------------------------------------------------------
// Lifecycle API
// ---------------------------------------------------------------------------

bm_status bm_gpu_cluster_create(void *device, void *queue, bm_cluster_mode mode,
                                bm_gpu_cluster **out, char *message,
                                size_t message_size)
{
    if (out == NULL || mode < BM_CLUSTER_AUTO || mode > BM_CLUSTER_HETERO) {
        set_msg(message, message_size,
                "invalid argument to bm_gpu_cluster_create");
        return BM_ERR_ARG;
    }
    *out = NULL;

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
            set_msg(message, message_size, "failed to create Metal queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size,
                    "Metal queue does not belong to device");
            return BM_ERR_ARG;
        }

        cluster_gpu_cache *cache =
            get_cluster_gpu_cache(dev, message, message_size);
        if (cache == NULL) {
            return BM_ERR_METAL;
        }

        bm_gpu_cluster *ctx = (bm_gpu_cluster *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&ctx->lock, NULL);
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->cache = cache;
        ctx->event = [dev newSharedEvent];
        ctx->sync_scratch = [[BmClusterScratch alloc] init];
        ctx->encode_pool = [[BmClusterScratchPool alloc] init];

        if (ctx->event == nil || ctx->sync_scratch == nil ||
            ctx->encode_pool == nil) {
            bm_gpu_cluster_free(ctx);
            set_msg(message, message_size,
                    "failed to allocate Metal cluster resources");
            return BM_ERR_METAL;
        }

        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_cluster_free(bm_gpu_cluster *ctx)
{
    if (ctx == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->dev = nil;
        ctx->queue = nil;
        ctx->event = nil;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->cache = NULL;
        free(ctx);
    }
}

bm_status bm_gpu_cluster_set_split(bm_gpu_cluster *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac > 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac > 0.0f ? gpu_frac : 0.0f;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Core Internal GPU Encoders (Zero Host Wait, Zero Shared Dummy Writes)
// ---------------------------------------------------------------------------

static bm_status encode_km_assign_inner(
    bm_gpu_cluster *ctx, id<MTLCommandBuffer> cb, BmClusterScratch *sc,
    uint32_t n_start, uint32_t n_count, uint32_t k, uint32_t d,
    id<MTLBuffer> x_buf, size_t x_off, id<MTLBuffer> c_buf, size_t c_off,
    id<MTLBuffer> labels_buf, size_t labels_off, id<MTLBuffer> min_dist_buf,
    size_t min_dist_off, int compute_xn2, int reduce_inertia)
{
    cluster_gpu_cache *ch = ctx->cache;
    const int need_md_storage = (min_dist_buf != nil) || reduce_inertia;
    const size_t xn2_bytes = (size_t)n_count * sizeof(float);
    const size_t cn2_bytes = (size_t)k * sizeof(float);
    const size_t susp_bytes = (size_t)n_count * 2u * sizeof(uint32_t);
    const uint32_t red_parts =
        (n_count + 2047u) / 2048u < 64u ? ((n_count + 2047u) / 2048u) : 64u;
    const uint32_t use_red_p = red_parts < 1u ? 1u : red_parts;

    if (!ensure_c_state(sc, ctx->dev, sizeof(gpu_km_state)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_0, xn2_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_1, cn2_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_2, susp_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_5,
                       (size_t)use_red_p * 2u * sizeof(float)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_12,
                       (min_dist_buf == nil && need_md_storage)
                           ? ((size_t)(n_start + n_count) * sizeof(float))
                           : 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLBuffer> md_target =
        (min_dist_buf != nil) ? min_dist_buf : sc->_priv[CSC_PRIV_12];
    const size_t md_target_off = (min_dist_buf != nil) ? min_dist_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    gpu_km_p p = {0};
    p.n_start = n_start;
    p.n_count = n_count;
    p.k = k;
    p.d = d;
    p.n_parts = use_red_p;
    p.has_min_dist = need_md_storage ? 1u : 0u;
    p.err_eps = 4.0f * (float)(d + 4u) * 5.9604644775390625e-8f;
    p.is_first = 1u;

    // 1. Reset state + indirect counters.
    [enc setComputePipelineState:ch->km_state_reset];
    [enc setBuffer:sc->_state offset:0 atIndex:0];
    [enc setBytes:&p length:sizeof p atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    // 2. Norms of X (when compute_xn2) and C.
    [enc setComputePipelineState:ch->km_norm2];
    const uint32_t tg_n2 = align_tg_simd(ch->km_norm2, 128u);
    if (compute_xn2) {
        uint32_t xinfo[4] = {n_start, n_count, d, 0u};
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_0] offset:0 atIndex:1];
        [enc setBytes:xinfo length:sizeof xinfo atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_count + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_n2, 1, 1)];
    }
    {
        uint32_t cinfo[4] = {0u, k, d, 0u};
        [enc setBuffer:c_buf offset:c_off atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:1];
        [enc setBytes:cinfo length:sizeof cinfo atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((k + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_n2, 1, 1)];
    }

    // 3. Zero-materialization tiled simdgroup_float8x8 assignment.
    [enc setComputePipelineState:ch->km_assign_tiled];
    const uint32_t tg_as = align_tg_simd(ch->km_assign_tiled, 128u);
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:c_buf offset:c_off atIndex:1];
    [enc setBuffer:sc->_priv[CSC_PRIV_0] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:3];
    [enc setBuffer:labels_buf offset:labels_off atIndex:4];
    [enc setBuffer:md_target offset:md_target_off atIndex:5];
    [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:6];
    [enc setBuffer:sc->_state offset:0 atIndex:7];
    [enc setBytes:&p length:sizeof p atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((n_count + 63u) / 64u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_as, 1, 1)];

    // 4. Indirect cancellation / tie-break direct refinement (0 TGs normally).
    [enc setComputePipelineState:ch->km_prep_refine];
    [enc setBuffer:sc->_state offset:0 atIndex:0];
    [enc setBytes:&p length:sizeof p atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    [enc setComputePipelineState:ch->km_refine_direct];
    const uint32_t tg_ref = align_tg_simd(ch->km_refine_direct, 128u);
    [enc setBuffer:x_buf offset:x_off atIndex:0];
    [enc setBuffer:c_buf offset:c_off atIndex:1];
    [enc setBuffer:labels_buf offset:labels_off atIndex:2];
    [enc setBuffer:md_target offset:md_target_off atIndex:3];
    [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                           indirectBufferOffset:0
                          threadsPerThreadgroup:MTLSizeMake(tg_ref, 1, 1)];

    // 5. Optional inertia reduction into state.
    if (reduce_inertia) {
        [enc setComputePipelineState:ch->km_reduce_inertia];
        const uint32_t tg_ri = align_tg_simd(ch->km_reduce_inertia, 256u);
        [enc setBuffer:md_target offset:md_target_off atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(use_red_p, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_ri, 1, 1)];

        [enc setComputePipelineState:ch->km_reduce_inertia_fin];
        [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:0];
        [enc setBuffer:sc->_state offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_km_fit_inner(
    bm_gpu_cluster *ctx, id<MTLCommandBuffer> cb, BmClusterScratch *sc,
    uint32_t n, uint32_t k, uint32_t d, id<MTLBuffer> x_buf, size_t x_off,
    id<MTLBuffer> c_init_buf, size_t c_init_off, id<MTLBuffer> c_out_buf,
    size_t c_out_off, id<MTLBuffer> labels_buf, size_t labels_off,
    id<MTLBuffer> min_dist_buf, size_t min_dist_off, uint32_t max_iters,
    float tol_sq, int fixed_iters)
{
    cluster_gpu_cache *ch = ctx->cache;
    const uint32_t n_parts = choose_km_parts(n, k, d);
    const uint32_t red_p = (n + 2047u) / 2048u < 64u
                               ? ((n + 2047u) / 2048u)
                               : 64u;
    const uint32_t use_rp = red_p < 1u ? 1u : red_p;
    const uint32_t max_in_parts = n_parts > use_rp ? n_parts : use_rp;
    const size_t c_bytes = (size_t)k * d * sizeof(float);
    const size_t n_bytes = (size_t)n * sizeof(float);
    const size_t psum_bytes = (size_t)n_parts * c_bytes;

    if (!ensure_c_state(sc, ctx->dev, sizeof(gpu_km_state)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_0, n_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_1, (size_t)k * sizeof(float)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_2,
                       (size_t)n * 2u * sizeof(uint32_t)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_3, psum_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_4,
                       (size_t)n_parts * k * sizeof(uint32_t)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_5,
                       (size_t)max_in_parts * 2u * sizeof(float)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_6,
                       (size_t)n_parts * sizeof(float)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_7,
                       (size_t)n_parts * sizeof(uint32_t)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_8, (size_t)k * sizeof(float)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_9,
                       (size_t)k * sizeof(uint32_t)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_10,
                       (size_t)k * sizeof(uint32_t)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_11,
                       labels_buf == nil ? ((size_t)n * sizeof(uint32_t))
                                         : 64u) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_12, n_bytes)) {
        return BM_ERR_MEMORY;
    }

    // Copy c_init -> c_out if distinct buffers or offsets.
    if (c_out_buf != c_init_buf || c_out_off != c_init_off) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit == nil) {
            return BM_ERR_METAL;
        }
        [blit copyFromBuffer:c_init_buf
                sourceOffset:c_init_off
                    toBuffer:c_out_buf
           destinationOffset:c_out_off
                        size:c_bytes];
        [blit endEncoding];
    }

    id<MTLBuffer> lbl_t =
        (labels_buf != nil) ? labels_buf : sc->_priv[CSC_PRIV_11];
    const size_t lbl_off = (labels_buf != nil) ? labels_off : 0u;
    id<MTLBuffer> md_work = sc->_priv[CSC_PRIV_12];

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    // Compute x_norm2 ONCE for all Lloyd's iterations!
    const uint32_t tg_n2 = align_tg_simd(ch->km_norm2, 128u);
    const uint32_t tg_as = align_tg_simd(ch->km_assign_tiled, 128u);
    const uint32_t tg_ref = align_tg_simd(ch->km_refine_direct, 128u);
    const uint32_t tg_ac = align_tg_simd(ch->km_accum_part, 128u);
    const uint32_t tg_mr = align_tg_simd(ch->km_mstep_reduce, 128u);
    const uint32_t tg_er = align_tg_simd(ch->km_empty_recover, 256u);
    const uint32_t d_tiles = (d + 127u) / 128u;
    const float err_eps = 4.0f * (float)(d + 4u) * 5.9604644775390625e-8f;

    {
        uint32_t xinfo[4] = {0u, n, d, 0u};
        [enc setComputePipelineState:ch->km_norm2];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_0] offset:0 atIndex:1];
        [enc setBytes:xinfo length:sizeof xinfo atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_n2, 1, 1)];
    }

    for (uint32_t it = 0u; it < max_iters; it++) {
        gpu_km_p p = {0};
        p.n_start = 0u;
        p.n_count = n;
        p.k = k;
        p.d = d;
        p.n_parts = n_parts;
        p.has_min_dist = 1u;
        p.fixed_iters = fixed_iters ? 1u : 0u;
        p.iter_idx = it;
        p.err_eps = err_eps;
        p.tol_sq = tol_sq;
        p.is_first = (it == 0u) ? 1u : 0u;

        [enc setComputePipelineState:ch->km_state_reset];
        [enc setBuffer:sc->_state offset:0 atIndex:0];
        [enc setBytes:&p length:sizeof p atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        uint32_t cinfo[4] = {0u, k, d, 0u};
        [enc setComputePipelineState:ch->km_norm2];
        [enc setBuffer:c_out_buf offset:c_out_off atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:1];
        [enc setBytes:cinfo length:sizeof cinfo atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((k + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_n2, 1, 1)];

        [enc setComputePipelineState:ch->km_assign_tiled];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:c_out_buf offset:c_out_off atIndex:1];
        [enc setBuffer:sc->_priv[CSC_PRIV_0] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:3];
        [enc setBuffer:lbl_t offset:lbl_off atIndex:4];
        [enc setBuffer:md_work offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:6];
        [enc setBuffer:sc->_state offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof p atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((n + 63u) / 64u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_as, 1, 1)];

        [enc setComputePipelineState:ch->km_prep_refine];
        [enc setBuffer:sc->_state offset:0 atIndex:0];
        [enc setBytes:&p length:sizeof p atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        [enc setComputePipelineState:ch->km_refine_direct];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:c_out_buf offset:c_out_off atIndex:1];
        [enc setBuffer:lbl_t offset:lbl_off atIndex:2];
        [enc setBuffer:md_work offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(tg_ref, 1, 1)];

        [enc setComputePipelineState:ch->km_accum_part];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:lbl_t offset:lbl_off atIndex:1];
        [enc setBuffer:md_work offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_3] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[CSC_PRIV_4] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[CSC_PRIV_6] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[CSC_PRIV_7] offset:0 atIndex:7];
        [enc setBuffer:sc->_state offset:0 atIndex:8];
        [enc setBytes:&p length:sizeof p atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(n_parts, d_tiles, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_ac, 1, 1)];

        [enc setComputePipelineState:ch->km_mstep_reduce];
        [enc setBuffer:sc->_priv[CSC_PRIV_3] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_4] offset:0 atIndex:1];
        [enc setBuffer:c_out_buf offset:c_out_off atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_8] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[CSC_PRIV_9] offset:0 atIndex:4];
        [enc setBuffer:sc->_state offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(k, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_mr, 1, 1)];

        [enc setComputePipelineState:ch->km_mstep_check];
        [enc setBuffer:sc->_priv[CSC_PRIV_8] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_9] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_6] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[CSC_PRIV_7] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[CSC_PRIV_10] offset:0 atIndex:5];
        [enc setBuffer:sc->_state offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof p atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        [enc setComputePipelineState:ch->km_empty_recover];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:c_out_buf offset:c_out_off atIndex:1];
        [enc setBuffer:md_work offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_10] offset:0 atIndex:3];
        [enc setBuffer:sc->_state offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                               indirectBufferOffset:16
                              threadsPerThreadgroup:MTLSizeMake(tg_er, 1, 1)];
    }

    // Final assignment pass so labels, min_dist_buf, and inertia strictly match
    // final c_out (runs unconditionally with iter_idx = 0, is_first = 0).
    {
        gpu_km_p fp = {0};
        fp.n_start = 0u;
        fp.n_count = n;
        fp.k = k;
        fp.d = d;
        fp.n_parts = use_rp;
        fp.has_min_dist = 1u;
        fp.iter_idx = 0u;
        fp.err_eps = err_eps;
        fp.is_first = 0u;

        id<MTLBuffer> md_final =
            (min_dist_buf != nil) ? min_dist_buf : md_work;
        const size_t md_final_off = (min_dist_buf != nil) ? min_dist_off : 0u;

        [enc setComputePipelineState:ch->km_state_reset];
        [enc setBuffer:sc->_state offset:0 atIndex:0];
        [enc setBytes:&fp length:sizeof fp atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        uint32_t cinfo[4] = {0u, k, d, 0u};
        [enc setComputePipelineState:ch->km_norm2];
        [enc setBuffer:c_out_buf offset:c_out_off atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:1];
        [enc setBytes:cinfo length:sizeof cinfo atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((k + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_n2, 1, 1)];

        [enc setComputePipelineState:ch->km_assign_tiled];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:c_out_buf offset:c_out_off atIndex:1];
        [enc setBuffer:sc->_priv[CSC_PRIV_0] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:3];
        [enc setBuffer:lbl_t offset:lbl_off atIndex:4];
        [enc setBuffer:md_final offset:md_final_off atIndex:5];
        [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:6];
        [enc setBuffer:sc->_state offset:0 atIndex:7];
        [enc setBytes:&fp length:sizeof fp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((n + 63u) / 64u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_as, 1, 1)];

        [enc setComputePipelineState:ch->km_prep_refine];
        [enc setBuffer:sc->_state offset:0 atIndex:0];
        [enc setBytes:&fp length:sizeof fp atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        [enc setComputePipelineState:ch->km_refine_direct];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:c_out_buf offset:c_out_off atIndex:1];
        [enc setBuffer:lbl_t offset:lbl_off atIndex:2];
        [enc setBuffer:md_final offset:md_final_off atIndex:3];
        [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:4];
        [enc setBytes:&fp length:sizeof fp atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(tg_ref, 1, 1)];

        const uint32_t tg_ri = align_tg_simd(ch->km_reduce_inertia, 256u);
        [enc setComputePipelineState:ch->km_reduce_inertia];
        [enc setBuffer:md_final offset:md_final_off atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:1];
        [enc setBytes:&fp length:sizeof fp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(use_rp, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_ri, 1, 1)];

        [enc setComputePipelineState:ch->km_reduce_inertia_fin];
        [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:0];
        [enc setBuffer:sc->_state offset:0 atIndex:1];
        [enc setBytes:&fp length:sizeof fp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_gmm_em_inner(
    bm_gpu_cluster *ctx, id<MTLCommandBuffer> cb, BmClusterScratch *sc,
    uint32_t n_start, uint32_t n_count, uint32_t total_n, uint32_t k,
    uint32_t d, id<MTLBuffer> x_buf, size_t x_off, id<MTLBuffer> w_init_buf,
    size_t w_init_off, id<MTLBuffer> mu_init_buf, size_t mu_init_off,
    id<MTLBuffer> var_init_buf, size_t var_init_off, id<MTLBuffer> w_out_buf,
    size_t w_out_off, id<MTLBuffer> mu_out_buf, size_t mu_out_off,
    id<MTLBuffer> var_out_buf, size_t var_out_off, id<MTLBuffer> ll_out_buf,
    size_t ll_out_off, uint32_t max_iters, float reg_covar, float tol,
    int fixed_iters, int partial_only)
{
    cluster_gpu_cache *ch = ctx->cache;
    const uint32_t n_parts = choose_gmm_parts(n_count, k, d);
    const size_t w_bytes = (size_t)k * sizeof(float);
    const size_t kd_bytes = (size_t)k * d * sizeof(float);

    if (!ensure_c_state(sc, ctx->dev, sizeof(gpu_gmm_state)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_0, (size_t)d * sizeof(float)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_1, kd_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_2, kd_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_3, kd_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_4, w_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_5, w_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_6, (size_t)n_parts * w_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_7, (size_t)n_parts * kd_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_8, (size_t)n_parts * kd_bytes) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_9,
                       (size_t)n_parts * 2u * sizeof(float)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_12, 64u)) {
        return BM_ERR_MEMORY;
    }

    if (partial_only) {
        if (!ensure_c_shared(sc, ctx->dev, 0,
                             (size_t)k * 2u * sizeof(float)) ||
            !ensure_c_shared(sc, ctx->dev, 1,
                             (size_t)k * d * 2u * sizeof(float)) ||
            !ensure_c_shared(sc, ctx->dev, 2,
                             (size_t)k * d * 2u * sizeof(float)) ||
            !ensure_c_shared(sc, ctx->dev, 3, (size_t)d * sizeof(float))) {
            return BM_ERR_MEMORY;
        }
    }

    if (!partial_only) {
        const int need_copy =
            (w_out_buf != w_init_buf || w_out_off != w_init_off) ||
            (mu_out_buf != mu_init_buf || mu_out_off != mu_init_off) ||
            (var_out_buf != var_init_buf || var_out_off != var_init_off);
        if (need_copy) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            if (blit == nil) {
                return BM_ERR_METAL;
            }
            if (w_out_buf != w_init_buf || w_out_off != w_init_off) {
                [blit copyFromBuffer:w_init_buf
                        sourceOffset:w_init_off
                            toBuffer:w_out_buf
                   destinationOffset:w_out_off
                                size:w_bytes];
            }
            if (mu_out_buf != mu_init_buf || mu_out_off != mu_init_off) {
                [blit copyFromBuffer:mu_init_buf
                        sourceOffset:mu_init_off
                            toBuffer:mu_out_buf
                   destinationOffset:mu_out_off
                                size:kd_bytes];
            }
            if (var_out_buf != var_init_buf || var_out_off != var_init_off) {
                [blit copyFromBuffer:var_init_buf
                        sourceOffset:var_init_off
                            toBuffer:var_out_buf
                   destinationOffset:var_out_off
                                size:kd_bytes];
            }
            [blit endEncoding];
        }
    }

    id<MTLBuffer> w_cur = partial_only ? w_init_buf : w_out_buf;
    size_t w_cur_off = partial_only ? w_init_off : w_out_off;
    id<MTLBuffer> mu_cur = partial_only ? mu_init_buf : mu_out_buf;
    size_t mu_cur_off = partial_only ? mu_init_off : mu_out_off;
    id<MTLBuffer> var_cur = partial_only ? var_init_buf : var_out_buf;
    size_t var_cur_off = partial_only ? var_init_off : var_out_off;
    id<MTLBuffer> mu_g_buf =
        partial_only ? sc->_shared[3] : sc->_priv[CSC_PRIV_0];
    id<MTLBuffer> ll_target =
        (ll_out_buf != nil) ? ll_out_buf : sc->_priv[CSC_PRIV_12];
    const size_t ll_target_off = (ll_out_buf != nil) ? ll_out_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    const uint32_t tg_prep = align_tg_simd(ch->gmm_prep, 128u);
    const uint32_t tg_f64 = align_tg_simd(ch->gmm_em_fused_64, 256u);
    const uint32_t tg_f128 = align_tg_simd(ch->gmm_em_fused_128, 256u);
    const uint32_t tg_fgen = align_tg_simd(ch->gmm_em_fused_gen, 128u);
    const uint32_t tg_dir = align_tg_simd(ch->gmm_em_direct, 128u);
    const uint32_t tg_ms = align_tg_simd(ch->gmm_mstep, 128u);
    const uint32_t tg_rp = align_tg_simd(ch->gmm_reduce_partial, 128u);
    const uint32_t steps = partial_only ? 1u : max_iters;

    for (uint32_t it = 0u; it < steps; it++) {
        gpu_gmm_p p = {0};
        p.n_start = n_start;
        p.n_count = n_count;
        p.k = k;
        p.d = d;
        p.n_parts = n_parts;
        p.fixed_iters = fixed_iters ? 1u : 0u;
        p.iter_idx = it;
        p.has_ll_out = (ll_out_buf != nil) ? 1u : 0u;
        p.reg_covar = reg_covar;
        p.tol = tol;
        p.total_n = total_n;

        [enc setComputePipelineState:ch->gmm_prep];
        [enc setBuffer:w_cur offset:w_cur_off atIndex:0];
        [enc setBuffer:mu_cur offset:mu_cur_off atIndex:1];
        [enc setBuffer:var_cur offset:var_cur_off atIndex:2];
        [enc setBuffer:mu_g_buf offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[CSC_PRIV_3] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[CSC_PRIV_4] offset:0 atIndex:7];
        [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:8];
        [enc setBuffer:sc->_state offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof p atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_prep, 1, 1)];

        // Indirect dispatch selects exact optimal kernel (fused64 / fused128 /
        // fusedgen / direct) with zero host sync.
        if (k <= 64u) {
            [enc setComputePipelineState:ch->gmm_em_fused_64];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:mu_g_buf offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[CSC_PRIV_6] offset:0 atIndex:5];
            [enc setBuffer:sc->_priv[CSC_PRIV_7] offset:0 atIndex:6];
            [enc setBuffer:sc->_priv[CSC_PRIV_8] offset:0 atIndex:7];
            [enc setBuffer:sc->_priv[CSC_PRIV_9] offset:0 atIndex:8];
            [enc setBytes:&p length:sizeof p atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(tg_f64, 1,
                                                                    1)];
        } else if (k <= 128u) {
            [enc setComputePipelineState:ch->gmm_em_fused_128];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:mu_g_buf offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[CSC_PRIV_6] offset:0 atIndex:5];
            [enc setBuffer:sc->_priv[CSC_PRIV_7] offset:0 atIndex:6];
            [enc setBuffer:sc->_priv[CSC_PRIV_8] offset:0 atIndex:7];
            [enc setBuffer:sc->_priv[CSC_PRIV_9] offset:0 atIndex:8];
            [enc setBytes:&p length:sizeof p atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                                   indirectBufferOffset:16
                                  threadsPerThreadgroup:MTLSizeMake(tg_f128, 1,
                                                                    1)];
        } else {
            [enc setComputePipelineState:ch->gmm_em_fused_gen];
            [enc setBuffer:x_buf offset:x_off atIndex:0];
            [enc setBuffer:mu_g_buf offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[CSC_PRIV_6] offset:0 atIndex:5];
            [enc setBuffer:sc->_priv[CSC_PRIV_7] offset:0 atIndex:6];
            [enc setBuffer:sc->_priv[CSC_PRIV_8] offset:0 atIndex:7];
            [enc setBuffer:sc->_priv[CSC_PRIV_9] offset:0 atIndex:8];
            [enc setBytes:&p length:sizeof p atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                                   indirectBufferOffset:32
                                  threadsPerThreadgroup:MTLSizeMake(tg_fgen, 1,
                                                                    1)];
        }

        [enc setComputePipelineState:ch->gmm_em_direct];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:mu_cur offset:mu_cur_off atIndex:1];
        [enc setBuffer:sc->_priv[CSC_PRIV_3] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_4] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[CSC_PRIV_6] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[CSC_PRIV_7] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[CSC_PRIV_8] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[CSC_PRIV_9] offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof p atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                               indirectBufferOffset:48
                              threadsPerThreadgroup:MTLSizeMake(tg_dir, 1, 1)];

        if (partial_only) {
            [enc setComputePipelineState:ch->gmm_reduce_partial];
            [enc setBuffer:sc->_priv[CSC_PRIV_6] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[CSC_PRIV_7] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[CSC_PRIV_8] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[CSC_PRIV_9] offset:0 atIndex:3];
            [enc setBuffer:sc->_shared[0] offset:0 atIndex:4];
            [enc setBuffer:sc->_shared[1] offset:0 atIndex:5];
            [enc setBuffer:sc->_shared[2] offset:0 atIndex:6];
            [enc setBuffer:sc->_state offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof p atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(k, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_rp, 1, 1)];
        } else {
            [enc setComputePipelineState:ch->gmm_mstep];
            [enc setBuffer:sc->_priv[CSC_PRIV_6] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[CSC_PRIV_7] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[CSC_PRIV_8] offset:0 atIndex:2];
            [enc setBuffer:mu_g_buf offset:0 atIndex:3];
            [enc setBuffer:w_cur offset:w_cur_off atIndex:4];
            [enc setBuffer:mu_cur offset:mu_cur_off atIndex:5];
            [enc setBuffer:var_cur offset:var_cur_off atIndex:6];
            [enc setBuffer:sc->_state offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof p atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(k, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_ms, 1, 1)];

            [enc setComputePipelineState:ch->gmm_mstep_fin];
            [enc setBuffer:sc->_priv[CSC_PRIV_9] offset:0 atIndex:0];
            [enc setBuffer:w_cur offset:w_cur_off atIndex:1];
            [enc setBuffer:ll_target offset:ll_target_off atIndex:2];
            [enc setBuffer:sc->_state offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof p atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_lr_grad_inner(
    bm_gpu_cluster *ctx, id<MTLCommandBuffer> cb, BmClusterScratch *sc,
    uint32_t n_start, uint32_t n_count, uint32_t total_n, uint32_t d,
    id<MTLBuffer> x_buf, size_t x_off, id<MTLBuffer> y_buf, size_t y_off,
    id<MTLBuffer> w_buf, size_t w_off, float b, float lambda, int no_intercept,
    id<MTLBuffer> grad_w_buf, size_t grad_w_off, id<MTLBuffer> out_scalars_buf,
    size_t out_scalars_off, int partial_only)
{
    cluster_gpu_cache *ch = ctx->cache;
    const uint32_t ntg = choose_lr_ntg(n_count);
    const int use_f4_256 = (d <= 256u) && ((d & 3u) == 0u);
    const int use_f4_512 = (!use_f4_256) && (d <= 512u) && ((d & 3u) == 0u);
    // Row lengths that are not a multiple of 4 cannot use the float4 kernels,
    // because every row then starts at a different 16-byte phase. They used to
    // fall back to the two-pass pair (lr_2pass_z_f32 + lr_2pass_xtr_f32), which
    // streams X twice and round-trips resid[n] through VRAM; these scalar-lane
    // fused kernels keep the single pass over X and only lose the vector load.
    const int use_gen = (!use_f4_256) && (!use_f4_512) && (d <= 128u);
    const int use_wide =
        (!use_f4_256) && (!use_f4_512) && (!use_gen) && (d <= 512u);
    const int use_fused = use_f4_256 || use_f4_512 || use_gen || use_wide;

    if (!ensure_c_priv(sc, ctx->dev, CSC_PRIV_0,
                       use_fused ? 64u : ((size_t)n_count * sizeof(float))) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_1,
                       (size_t)ntg * d * sizeof(float)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_2,
                       (size_t)ntg * 2u * sizeof(float)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_3,
                       (size_t)ntg * 2u * sizeof(float)) ||
        !ensure_c_priv(sc, ctx->dev, CSC_PRIV_12, 64u)) {
        return BM_ERR_MEMORY;
    }

    if (partial_only) {
        if (!ensure_c_shared(sc, ctx->dev, 0, (size_t)d * 2u * sizeof(float)) ||
            !ensure_c_shared(sc, ctx->dev, 1, 4u * sizeof(float))) {
            return BM_ERR_MEMORY;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    gpu_lr_p p = {0};
    p.n_start = n_start;
    p.n_count = n_count;
    p.d = d;
    p.ntg = ntg;
    p.no_intercept = no_intercept ? 1u : 0u;
    p.has_scalars = (out_scalars_buf != nil) ? 1u : 0u;
    p.total_n = total_n;
    p.b = b;
    p.lambda = lambda;

    if (use_f4_256) {
        const uint32_t tg = align_tg_simd(ch->lr_fused_f4_256, 128u);
        [enc setComputePipelineState:ch->lr_fused_f4_256];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:y_buf offset:y_off atIndex:1];
        [enc setBuffer:w_buf offset:w_off atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[CSC_PRIV_3] offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else if (use_f4_512 || use_gen || use_wide) {
        id<MTLComputePipelineState> fpso =
            use_f4_512 ? ch->lr_fused_f4_512
                       : (use_gen ? ch->lr_fused_gen : ch->lr_fused_wide);
        const uint32_t tg = align_tg_simd(fpso, 128u);
        [enc setComputePipelineState:fpso];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:y_buf offset:y_off atIndex:1];
        [enc setBuffer:w_buf offset:w_off atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[CSC_PRIV_3] offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else {
        const uint32_t tg_z = align_tg_simd(ch->lr_2pass_z, 128u);
        const uint32_t tg_x = align_tg_simd(ch->lr_2pass_xtr, 128u);
        [enc setComputePipelineState:ch->lr_2pass_z];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:y_buf offset:y_off atIndex:1];
        [enc setBuffer:w_buf offset:w_off atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_0] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[CSC_PRIV_3] offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_z, 1, 1)];

        [enc setComputePipelineState:ch->lr_2pass_xtr];
        [enc setBuffer:x_buf offset:x_off atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_0] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, (d + 127u) / 128u, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
    }

    if (partial_only) {
        const uint32_t tg_rp = align_tg_simd(ch->lr_reduce_partial, 256u);
        [enc setComputePipelineState:ch->lr_reduce_partial];
        [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[CSC_PRIV_3] offset:0 atIndex:2];
        [enc setBuffer:sc->_shared[0] offset:0 atIndex:3];
        [enc setBuffer:sc->_shared[1] offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_rp, 1, 1)];
    } else {
        id<MTLBuffer> sc_target = (out_scalars_buf != nil)
                                      ? out_scalars_buf
                                      : sc->_priv[CSC_PRIV_12];
        const size_t sc_off =
            (out_scalars_buf != nil) ? out_scalars_off : 0u;
        const uint32_t tg_r = align_tg_simd(ch->lr_reduce, 256u);
        [enc setComputePipelineState:ch->lr_reduce];
        [enc setBuffer:w_buf offset:w_off atIndex:0];
        [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[CSC_PRIV_3] offset:0 atIndex:3];
        [enc setBuffer:grad_w_buf offset:grad_w_off atIndex:4];
        [enc setBuffer:sc_target offset:sc_off atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_r, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_cluster_kmeans_assign_encode(
    bm_gpu_cluster *ctx, void *cb_ptr, uint32_t n, uint32_t k, uint32_t d,
    void *x_ptr, size_t x_off, void *c_ptr, size_t c_off, void *labels_ptr,
    size_t labels_off, void *min_dist_ptr, size_t min_dist_off,
    const bm_cluster_kmeans_params *params)
{
    bm_status st = bm_cluster_kmeans_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (ctx == NULL || cb_ptr == NULL || n == 0u || k == 0u || d == 0u ||
        x_ptr == NULL || c_ptr == NULL || labels_ptr == NULL) {
        return BM_ERR_ARG;
    }
    if (params != NULL && params->dtype == BM_CLUSTER_F64) {
        return BM_ERR_UNSUPPORTED;
    }

    size_t x_bytes = 0u, c_bytes = 0u, l_bytes = 0u, m_bytes = 0u;
    if (mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        mul_sz_ovf(x_bytes, sizeof(float), &x_bytes) ||
        mul_sz_ovf((size_t)k, (size_t)d, &c_bytes) ||
        mul_sz_ovf(c_bytes, sizeof(float), &c_bytes) ||
        mul_sz_ovf((size_t)n, sizeof(uint32_t), &l_bytes) ||
        mul_sz_ovf((size_t)n, sizeof(float), &m_bytes)) {
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> cb_c = (__bridge id<MTLBuffer>)c_ptr;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)labels_ptr;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)min_dist_ptr;
        if (cb.device != ctx->dev ||
            !check_buf_range(xb, ctx->dev, x_off, x_bytes, 4u) ||
            !check_buf_range(cb_c, ctx->dev, c_off, c_bytes, 4u) ||
            !check_buf_range(lb, ctx->dev, labels_off, l_bytes, 4u) ||
            (mb != nil &&
             !check_buf_range(mb, ctx->dev, min_dist_off, m_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(lb, labels_off, l_bytes, xb, x_off, x_bytes) ||
            bufs_overlap(lb, labels_off, l_bytes, cb_c, c_off, c_bytes) ||
            (mb != nil &&
             (bufs_overlap(mb, min_dist_off, m_bytes, xb, x_off, x_bytes) ||
              bufs_overlap(mb, min_dist_off, m_bytes, cb_c, c_off, c_bytes) ||
              bufs_overlap(mb, min_dist_off, m_bytes, lb, labels_off,
                           l_bytes)))) {
            return BM_ERR_ARG;
        }

        BmClusterScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        st = encode_km_assign_inner(ctx, cb, sc, 0u, n, k, d, xb, x_off, cb_c,
                                    c_off, lb, labels_off, mb, min_dist_off, 1,
                                    0);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_cluster_kmeans_fit_encode(
    bm_gpu_cluster *ctx, void *cb_ptr, uint32_t n, uint32_t k, uint32_t d,
    void *x_ptr, size_t x_off, void *c_init_ptr, size_t c_init_off,
    void *c_out_ptr, size_t c_out_off, void *labels_ptr, size_t labels_off,
    void *min_dist_ptr, size_t min_dist_off,
    const bm_cluster_kmeans_params *params)
{
    bm_status st = bm_cluster_kmeans_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (ctx == NULL || cb_ptr == NULL || n == 0u || k == 0u || d == 0u ||
        x_ptr == NULL || c_init_ptr == NULL || c_out_ptr == NULL) {
        return BM_ERR_ARG;
    }
    if (params != NULL && params->dtype == BM_CLUSTER_F64) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 100u;
    const double tol =
        (params != NULL && params->tol > 0.0) ? params->tol : 1e-4;
    const int fixed =
        params != NULL && ((params->flags & BM_CLUSTER_KM_FIXED_ITERS) != 0u);

    size_t x_bytes = 0u, c_bytes = 0u, l_bytes = 0u, m_bytes = 0u;
    if (mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        mul_sz_ovf(x_bytes, sizeof(float), &x_bytes) ||
        mul_sz_ovf((size_t)k, (size_t)d, &c_bytes) ||
        mul_sz_ovf(c_bytes, sizeof(float), &c_bytes) ||
        mul_sz_ovf((size_t)n, sizeof(uint32_t), &l_bytes) ||
        mul_sz_ovf((size_t)n, sizeof(float), &m_bytes)) {
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> cib = (__bridge id<MTLBuffer>)c_init_ptr;
        id<MTLBuffer> cob = (__bridge id<MTLBuffer>)c_out_ptr;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)labels_ptr;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)min_dist_ptr;
        if (cb.device != ctx->dev ||
            !check_buf_range(xb, ctx->dev, x_off, x_bytes, 4u) ||
            !check_buf_range(cib, ctx->dev, c_init_off, c_bytes, 4u) ||
            !check_buf_range(cob, ctx->dev, c_out_off, c_bytes, 4u) ||
            (lb != nil &&
             !check_buf_range(lb, ctx->dev, labels_off, l_bytes, 4u)) ||
            (mb != nil &&
             !check_buf_range(mb, ctx->dev, min_dist_off, m_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        const int same_c = (cob == cib && c_out_off == c_init_off);
        if (bufs_overlap(cob, c_out_off, c_bytes, xb, x_off, x_bytes) ||
            (!same_c &&
             bufs_overlap(cob, c_out_off, c_bytes, cib, c_init_off, c_bytes)) ||
            (lb != nil &&
             (bufs_overlap(lb, labels_off, l_bytes, xb, x_off, x_bytes) ||
              bufs_overlap(lb, labels_off, l_bytes, cib, c_init_off, c_bytes) ||
              bufs_overlap(lb, labels_off, l_bytes, cob, c_out_off, c_bytes))) ||
            (mb != nil &&
             (bufs_overlap(mb, min_dist_off, m_bytes, xb, x_off, x_bytes) ||
              bufs_overlap(mb, min_dist_off, m_bytes, cib, c_init_off, c_bytes) ||
              bufs_overlap(mb, min_dist_off, m_bytes, cob, c_out_off, c_bytes) ||
              (lb != nil && bufs_overlap(mb, min_dist_off, m_bytes, lb,
                                         labels_off, l_bytes))))) {
            return BM_ERR_ARG;
        }

        BmClusterScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        st = encode_km_fit_inner(ctx, cb, sc, n, k, d, xb, x_off, cib,
                                 c_init_off, cob, c_out_off, lb, labels_off, mb,
                                 min_dist_off, max_iters, (float)(tol * tol),
                                 fixed);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_cluster_gmm_em_encode(
    bm_gpu_cluster *ctx, void *cb_ptr, uint32_t n, uint32_t k, uint32_t d,
    void *x_ptr, size_t x_off, void *wi_ptr, size_t wi_off, void *mi_ptr,
    size_t mi_off, void *vi_ptr, size_t vi_off, void *wo_ptr, size_t wo_off,
    void *mo_ptr, size_t mo_off, void *vo_ptr, size_t vo_off, void *ll_ptr,
    size_t ll_off, const bm_cluster_gmm_params *params)
{
    bm_status st = bm_cluster_gmm_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (ctx == NULL || cb_ptr == NULL || n == 0u || k == 0u || d == 0u ||
        x_ptr == NULL || wi_ptr == NULL || mi_ptr == NULL || vi_ptr == NULL ||
        wo_ptr == NULL || mo_ptr == NULL || vo_ptr == NULL) {
        return BM_ERR_ARG;
    }
    if (params != NULL && params->dtype == BM_CLUSTER_F64) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 10u;
    const double tol =
        (params != NULL && params->tol > 0.0) ? params->tol : 1e-4;
    const double reg = (params != NULL && params->reg_covar > 0.0)
                           ? params->reg_covar
                           : BM_CLUSTER_GMM_MIN_REG_COVAR;
    const int fixed =
        params != NULL && ((params->flags & BM_CLUSTER_GMM_FIXED_ITERS) != 0u);

    size_t x_bytes = 0u, w_bytes = 0u, kd_bytes = 0u;
    if (mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        mul_sz_ovf(x_bytes, sizeof(float), &x_bytes) ||
        mul_sz_ovf((size_t)k, sizeof(float), &w_bytes) ||
        mul_sz_ovf((size_t)k, (size_t)d, &kd_bytes) ||
        mul_sz_ovf(kd_bytes, sizeof(float), &kd_bytes)) {
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> wib = (__bridge id<MTLBuffer>)wi_ptr;
        id<MTLBuffer> mib = (__bridge id<MTLBuffer>)mi_ptr;
        id<MTLBuffer> vib = (__bridge id<MTLBuffer>)vi_ptr;
        id<MTLBuffer> wob = (__bridge id<MTLBuffer>)wo_ptr;
        id<MTLBuffer> mob = (__bridge id<MTLBuffer>)mo_ptr;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)vo_ptr;
        id<MTLBuffer> llb = (__bridge id<MTLBuffer>)ll_ptr;
        if (cb.device != ctx->dev ||
            !check_buf_range(xb, ctx->dev, x_off, x_bytes, 4u) ||
            !check_buf_range(wib, ctx->dev, wi_off, w_bytes, 4u) ||
            !check_buf_range(mib, ctx->dev, mi_off, kd_bytes, 4u) ||
            !check_buf_range(vib, ctx->dev, vi_off, kd_bytes, 4u) ||
            !check_buf_range(wob, ctx->dev, wo_off, w_bytes, 4u) ||
            !check_buf_range(mob, ctx->dev, mo_off, kd_bytes, 4u) ||
            !check_buf_range(vob, ctx->dev, vo_off, kd_bytes, 4u) ||
            (llb != nil &&
             !check_buf_range(llb, ctx->dev, ll_off, sizeof(float), 4u))) {
            return BM_ERR_ARG;
        }
        const int same_w = (wob == wib && wo_off == wi_off);
        const int same_m = (mob == mib && mo_off == mi_off);
        const int same_v = (vob == vib && vo_off == vi_off);
        if (bufs_overlap(wob, wo_off, w_bytes, xb, x_off, x_bytes) ||
            bufs_overlap(mob, mo_off, kd_bytes, xb, x_off, x_bytes) ||
            bufs_overlap(vob, vo_off, kd_bytes, xb, x_off, x_bytes) ||
            bufs_overlap(wob, wo_off, w_bytes, mob, mo_off, kd_bytes) ||
            bufs_overlap(wob, wo_off, w_bytes, vob, vo_off, kd_bytes) ||
            bufs_overlap(mob, mo_off, kd_bytes, vob, vo_off, kd_bytes) ||
            (!same_w && bufs_overlap(wob, wo_off, w_bytes, wib, wi_off, w_bytes)) ||
            (!same_m && bufs_overlap(mob, mo_off, kd_bytes, mib, mi_off, kd_bytes)) ||
            (!same_v && bufs_overlap(vob, vo_off, kd_bytes, vib, vi_off, kd_bytes)) ||
            bufs_overlap(wob, wo_off, w_bytes, mib, mi_off, kd_bytes) ||
            bufs_overlap(wob, wo_off, w_bytes, vib, vi_off, kd_bytes) ||
            bufs_overlap(mob, mo_off, kd_bytes, wib, wi_off, w_bytes) ||
            bufs_overlap(mob, mo_off, kd_bytes, vib, vi_off, kd_bytes) ||
            bufs_overlap(vob, vo_off, kd_bytes, wib, wi_off, w_bytes) ||
            bufs_overlap(vob, vo_off, kd_bytes, mib, mi_off, kd_bytes) ||
            (llb != nil &&
             (bufs_overlap(llb, ll_off, 4u, xb, x_off, x_bytes) ||
              bufs_overlap(llb, ll_off, 4u, wib, wi_off, w_bytes) ||
              bufs_overlap(llb, ll_off, 4u, mib, mi_off, kd_bytes) ||
              bufs_overlap(llb, ll_off, 4u, vib, vi_off, kd_bytes) ||
              bufs_overlap(llb, ll_off, 4u, wob, wo_off, w_bytes) ||
              bufs_overlap(llb, ll_off, 4u, mob, mo_off, kd_bytes) ||
              bufs_overlap(llb, ll_off, 4u, vob, vo_off, kd_bytes)))) {
            return BM_ERR_ARG;
        }

        BmClusterScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        st = encode_gmm_em_inner(ctx, cb, sc, 0u, n, n, k, d, xb, x_off, wib,
                                 wi_off, mib, mi_off, vib, vi_off, wob, wo_off,
                                 mob, mo_off, vob, vo_off, llb, ll_off,
                                 max_iters, (float)reg, (float)tol, fixed, 0);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_cluster_logreg_grad_encode(
    bm_gpu_cluster *ctx, void *cb_ptr, uint32_t n, uint32_t d, void *x_ptr,
    size_t x_off, void *y_ptr, size_t y_off, void *w_ptr, size_t w_off, float b,
    void *gw_ptr, size_t gw_off, void *sc_ptr, size_t sc_off,
    const bm_cluster_logreg_params *params)
{
    bm_status st = bm_cluster_logreg_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (ctx == NULL || cb_ptr == NULL || n == 0u || d == 0u || x_ptr == NULL ||
        y_ptr == NULL || w_ptr == NULL || gw_ptr == NULL || !isfinite(b)) {
        return BM_ERR_ARG;
    }
    if (params != NULL && params->dtype == BM_CLUSTER_F64) {
        return BM_ERR_UNSUPPORTED;
    }
    const float lambda = params != NULL ? (float)params->lambda : 0.0f;
    const int no_int =
        params != NULL &&
        ((params->flags & BM_CLUSTER_LOGREG_NO_INTERCEPT) != 0u);

    size_t x_bytes = 0u, y_bytes = 0u, w_bytes = 0u;
    if (mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        mul_sz_ovf(x_bytes, sizeof(float), &x_bytes) ||
        mul_sz_ovf((size_t)n, sizeof(float), &y_bytes) ||
        mul_sz_ovf((size_t)d, sizeof(float), &w_bytes)) {
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_ptr;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> gwb = (__bridge id<MTLBuffer>)gw_ptr;
        id<MTLBuffer> scb = (__bridge id<MTLBuffer>)sc_ptr;
        if (cb.device != ctx->dev ||
            !check_buf_range(xb, ctx->dev, x_off, x_bytes, 4u) ||
            !check_buf_range(yb, ctx->dev, y_off, y_bytes, 4u) ||
            !check_buf_range(wb, ctx->dev, w_off, w_bytes, 4u) ||
            !check_buf_range(gwb, ctx->dev, gw_off, w_bytes, 4u) ||
            (scb != nil &&
             !check_buf_range(scb, ctx->dev, sc_off, 2u * sizeof(float), 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(gwb, gw_off, w_bytes, xb, x_off, x_bytes) ||
            bufs_overlap(gwb, gw_off, w_bytes, yb, y_off, y_bytes) ||
            bufs_overlap(gwb, gw_off, w_bytes, wb, w_off, w_bytes) ||
            (scb != nil &&
             (bufs_overlap(scb, sc_off, 8u, xb, x_off, x_bytes) ||
              bufs_overlap(scb, sc_off, 8u, yb, y_off, y_bytes) ||
              bufs_overlap(scb, sc_off, 8u, wb, w_off, w_bytes) ||
              bufs_overlap(scb, sc_off, 8u, gwb, gw_off, w_bytes)))) {
            return BM_ERR_ARG;
        }

        BmClusterScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) {
            return BM_ERR_METAL;
        }
        st = encode_lr_grad_inner(ctx, cb, sc, 0u, n, n, d, xb, x_off, yb,
                                  y_off, wb, w_off, b, lambda, no_int, gwb,
                                  gw_off, scb, sc_off, 0);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Synchronous GPU / CPU / HETERO / AUTO Public APIs
// ---------------------------------------------------------------------------

// Which k-means kernel an AUTO decision is being made for. The GPU arms lose
// to the CPU engine on different axes: k-means++ loses on every size below a
// few million points and on every width up to 64 dimensions, assign loses
// below ~64k points and below 2.0e7 flops, and fit only wins once the
// per-iteration point count is large enough to spread over both engines.
typedef enum cl_km_op {
    CL_KM_OTHER = 0,
    CL_KM_PP,
    CL_KM_ASSIGN,
    CL_KM_FIT
} cl_km_op;

static bm_cluster_mode resolve_exec_mode(bm_cluster_mode req, int any_private,
                                         bm_cluster_dtype dt, cl_km_op op,
                                         double work_flops, uint32_t n,
                                         uint32_t k, uint32_t d)
{
    if (req == BM_CLUSTER_AUTO) {
        if (any_private) {
            return BM_CLUSTER_GPU;
        }
        if (dt == BM_CLUSTER_F64) {
            return BM_CLUSTER_CPU;
        }
        if (n < 1024u) {
            return BM_CLUSTER_CPU;
        }
        switch (op) {
        case CL_KM_PP:
            // Measured on the M4 Pro over n = 65 536..1 048 576 at d = 32..256
            // and k = 8..1024: the CPU engine wins by 1.1x-44x below 1.0e9
            // flops at every width (44x on 2048 identical points at d = 128),
            // and up to 2.5e9 while d <= 128. The width is its own clause
            // because at equal flops a d = 256 row is 1.16x-1.34x against the
            // CPU (n*d = 3.4e7 at n = 131 072, d = 256) where a d = 128 row of
            // the same n*d is 1.13x for it (n = 262 144, d = 128). Above the
            // band the tail below decides, which is the route every one of
            // those rows took before this cut.
            // A wide candidate set is the third clause: at 4.3e9 flops the CPU
            // wins 2.0x-2.5x at k = 512-1024 (the GPU streams X once per
            // candidate) and loses 1.10x at k = 128, so k decides there.
            if (work_flops < 1.0e9) {
                return BM_CLUSTER_CPU;
            }
            if (work_flops < 2.5e9 && d <= 128u) {
                return BM_CLUSTER_CPU;
            }
            if (work_flops < 4.5e9 && k >= 256u) {
                return BM_CLUSTER_CPU;
            }
            break;
        case CL_KM_ASSIGN:
            // Measured: the CPU engine wins 1.5x-15x below ~32k points at every
            // width and below 2.0e7 flops (0.085 ms against 0.183 on 16 384
            // uniform points), and above that the GPU engine is the route these
            // rows always had. A split arm would win 5x on degenerate point
            // sets and lose 1.2x-1.7x on uniform ones, and nothing in (n, k, d)
            // separates the two, so the split is not offered here.
            if (n <= 32768u || work_flops < 2.0e7) {
                return BM_CLUSTER_CPU;
            }
            break;
        case CL_KM_FIT:
            // Measured: the CPU engine wins only where the per-iteration work
            // is tiny (0.718 ms against 0.847 on 8 192 points of width 3, where
            // the GPU has nothing to overlap). At 16 384 points of width 16 the
            // GPU takes it by 1.4x, so the band stops at 2.0e7 flops.
            if (n <= 16384u && work_flops < 2.0e7) {
                return BM_CLUSTER_CPU;
            }
            break;
        default:
            break;
        }
        if (work_flops < 2.0e6) {
            return BM_CLUSTER_CPU;
        }
        if (work_flops >= 2.0e9 && n >= 65536u) {
            return BM_CLUSTER_HETERO;
        }
        return BM_CLUSTER_GPU;
    }
    return req;
}

bm_status bm_gpu_cluster_kmeans_assign(bm_gpu_cluster *ctx, uint32_t n,
                                       uint32_t k, uint32_t d, void *x_ptr,
                                       void *c_ptr, void *labels_ptr,
                                       void *min_dist_ptr,
                                       const bm_cluster_kmeans_params *params,
                                       bm_cluster_kmeans_info *info)
{
    bm_status st = bm_cluster_kmeans_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (ctx == NULL || n == 0u || k == 0u || d == 0u || x_ptr == NULL ||
        c_ptr == NULL || labels_ptr == NULL) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const size_t eb = (dt == BM_CLUSTER_F64) ? sizeof(double) : sizeof(float);
    size_t x_bytes = 0u, c_bytes = 0u, l_bytes = 0u, m_bytes = 0u;
    if (mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        mul_sz_ovf((size_t)k, (size_t)d, &c_bytes) ||
        mul_sz_ovf(c_bytes, eb, &c_bytes) ||
        mul_sz_ovf((size_t)n, sizeof(uint32_t), &l_bytes) ||
        mul_sz_ovf((size_t)n, eb, &m_bytes)) {
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> cb_c = (__bridge id<MTLBuffer>)c_ptr;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)labels_ptr;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)min_dist_ptr;
        if (!check_buf_range(xb, ctx->dev, 0u, x_bytes, eb) ||
            !check_buf_range(cb_c, ctx->dev, 0u, c_bytes, eb) ||
            !check_buf_range(lb, ctx->dev, 0u, l_bytes, 4u) ||
            (mb != nil && !check_buf_range(mb, ctx->dev, 0u, m_bytes, eb))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(lb, 0u, l_bytes, xb, 0u, x_bytes) ||
            bufs_overlap(lb, 0u, l_bytes, cb_c, 0u, c_bytes) ||
            (mb != nil &&
             (bufs_overlap(mb, 0u, m_bytes, xb, 0u, x_bytes) ||
              bufs_overlap(mb, 0u, m_bytes, cb_c, 0u, c_bytes) ||
              bufs_overlap(mb, 0u, m_bytes, lb, 0u, l_bytes)))) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_buf_private(xb) || is_buf_private(cb_c) ||
                             is_buf_private(lb) ||
                             (mb != nil && is_buf_private(mb));
        if ((ctx->mode == BM_CLUSTER_CPU || ctx->mode == BM_CLUSTER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const double work = 2.0 * (double)n * (double)k * (double)d;
        const bm_cluster_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, dt, CL_KM_ASSIGN, work, n,
                              k, d);

        if (eff == BM_CLUSTER_CPU) {
            return bm_cpu_cluster_kmeans_assign(
                n, k, d, xb.contents, cb_c.contents, (uint32_t *)lb.contents,
                mb != nil ? mb.contents : NULL, params, info);
        }
        if (dt == BM_CLUSTER_F64) {
            return BM_ERR_UNSUPPORTED;
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_CLUSTER_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_km_assign_inner(ctx, cb, ctx->sync_scratch, 0u, n, k, d,
                                        xb, 0u, cb_c, 0u, lb, 0u, mb, 0u, 1,
                                        info != NULL ? 1 : 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            double gpu_ns = 0.0;
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
            if (st == BM_OK && info != NULL) {
                const gpu_km_state *gs =
                    (const gpu_km_state *)ctx->sync_scratch->_state.contents;
                memset(info, 0, sizeof *info);
                info->iters = 1u;
                info->inertia = (double)gs->inertia_hi + (double)gs->inertia_lo;
                info->converged = 1;
                info->gpu_ns = gpu_ns;
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // BM_CLUSTER_HETERO: 128-byte cache-line disjoint sample split.
        const uint64_t align =
            lcm_u64(cacheline_step_u64(4ull),
                    cacheline_step_u64((uint64_t)d * sizeof(float)));
        const uint64_t skey =
            hash_u64(hash_u64(hash_u64(0x4B4D41ull, n), k), d);
        int cal_wait = 0;
        const double frac = hetero_pick_frac_locked(ctx, CL_OP_KM_ASSIGN, skey,
                                                    0.66, &cal_wait);
        const uint32_t g_n = hetero_aligned_split(n, align, frac);
        if (g_n == 0u) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_km_assign_inner(ctx, cb, ctx->sync_scratch, 0u, n, k, d,
                                        xb, 0u, cb_c, 0u, lb, 0u, mb, 0u, 1,
                                        info != NULL ? 1 : 0);
            if (st == BM_OK) {
                double gpu_ns = 0.0;
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
                if (st == BM_OK && info != NULL) {
                    const gpu_km_state *gs =
                        (const gpu_km_state *)ctx->sync_scratch->_state.contents;
                    memset(info, 0, sizeof *info);
                    info->iters = 1u;
                    info->inertia =
                        (double)gs->inertia_hi + (double)gs->inertia_lo;
                    info->converged = 1;
                    info->gpu_ns = gpu_ns;
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        const uint32_t c_n = n - g_n;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_km_assign_inner(ctx, cb, ctx->sync_scratch, 0u, g_n, k, d,
                                    xb, 0u, cb_c, 0u, lb, 0u, mb, 0u, 1,
                                    info != NULL ? 1 : 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        const int need_wait_ts = cal_wait || (info != NULL);
        uint64_t sig = 0ull;
        if (!need_wait_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t t_submit = host_uptime_ns();
        [cb commit];

        double cpu_inertia = 0.0;
        const uint64_t t_c0 = host_uptime_ns();
        bm_status cpu_st = bm_cpu_cluster_kmeans_slice_f32(
            g_n, c_n, k, d, (const float *)xb.contents,
            (const float *)cb_c.contents, NULL, (uint32_t *)lb.contents,
            mb != nil ? (float *)mb.contents : NULL, NULL, NULL, &cpu_inertia,
            NULL, NULL, params != NULL ? params->threads : 0u);
        const uint64_t cpu_dur = host_uptime_ns() - t_c0;

        bm_status gpu_st = BM_OK;
        if (need_wait_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            }
        } else {
            gpu_st = wait_event_spin(ctx, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }

        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(ctx, CL_OP_KM_ASSIGN, (double)n, (double)g_n,
                                 (double)c_n, cb, t_submit, cpu_dur);
            if (info != NULL) {
                const gpu_km_state *gs =
                    (const gpu_km_state *)ctx->sync_scratch->_state.contents;
                const CFTimeInterval gstart = cb.GPUStartTime,
                                     gend = cb.GPUEndTime;
                memset(info, 0, sizeof *info);
                info->iters = 1u;
                info->inertia = (double)gs->inertia_hi +
                                (double)gs->inertia_lo + cpu_inertia;
                info->converged = 1;
                info->gpu_ns = (gend > gstart && gstart > 0.0)
                                   ? (gend - gstart) * 1e9
                                   : 0.0;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_cluster_kmeans_fit(bm_gpu_cluster *ctx, uint32_t n, uint32_t k,
                                    uint32_t d, void *x_ptr, void *c_init_ptr,
                                    void *c_out_ptr, void *labels_ptr,
                                    void *min_dist_ptr,
                                    const bm_cluster_kmeans_params *params,
                                    bm_cluster_kmeans_info *info)
{
    bm_status st = bm_cluster_kmeans_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (ctx == NULL || n == 0u || k == 0u || d == 0u || x_ptr == NULL ||
        c_init_ptr == NULL || c_out_ptr == NULL) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 100u;
    const double tol =
        (params != NULL && params->tol > 0.0) ? params->tol : 1e-4;
    const int fixed =
        params != NULL && ((params->flags & BM_CLUSTER_KM_FIXED_ITERS) != 0u);
    const size_t eb = (dt == BM_CLUSTER_F64) ? sizeof(double) : sizeof(float);

    size_t x_bytes = 0u, c_bytes = 0u, l_bytes = 0u, m_bytes = 0u;
    if (mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        mul_sz_ovf((size_t)k, (size_t)d, &c_bytes) ||
        mul_sz_ovf(c_bytes, eb, &c_bytes) ||
        mul_sz_ovf((size_t)n, sizeof(uint32_t), &l_bytes) ||
        mul_sz_ovf((size_t)n, eb, &m_bytes)) {
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> cib = (__bridge id<MTLBuffer>)c_init_ptr;
        id<MTLBuffer> cob = (__bridge id<MTLBuffer>)c_out_ptr;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)labels_ptr;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)min_dist_ptr;
        if (!check_buf_range(xb, ctx->dev, 0u, x_bytes, eb) ||
            !check_buf_range(cib, ctx->dev, 0u, c_bytes, eb) ||
            !check_buf_range(cob, ctx->dev, 0u, c_bytes, eb) ||
            (lb != nil && !check_buf_range(lb, ctx->dev, 0u, l_bytes, 4u)) ||
            (mb != nil && !check_buf_range(mb, ctx->dev, 0u, m_bytes, eb))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(cob, 0u, c_bytes, xb, 0u, x_bytes) ||
            (lb != nil && (bufs_overlap(lb, 0u, l_bytes, xb, 0u, x_bytes) ||
                           bufs_overlap(lb, 0u, l_bytes, cib, 0u, c_bytes) ||
                           bufs_overlap(lb, 0u, l_bytes, cob, 0u, c_bytes))) ||
            (mb != nil && (bufs_overlap(mb, 0u, m_bytes, xb, 0u, x_bytes) ||
                           bufs_overlap(mb, 0u, m_bytes, cib, 0u, c_bytes) ||
                           bufs_overlap(mb, 0u, m_bytes, cob, 0u, c_bytes) ||
                           (lb != nil &&
                            bufs_overlap(mb, 0u, m_bytes, lb, 0u, l_bytes))))) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_buf_private(xb) || is_buf_private(cib) ||
                             is_buf_private(cob) ||
                             (lb != nil && is_buf_private(lb)) ||
                             (mb != nil && is_buf_private(mb));
        if ((ctx->mode == BM_CLUSTER_CPU || ctx->mode == BM_CLUSTER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const double work =
            2.0 * (double)n * (double)k * (double)d * (double)max_iters;
        const bm_cluster_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, dt, CL_KM_FIT, work, n,
                              k, d);

        if (eff == BM_CLUSTER_CPU) {
            return bm_cpu_cluster_kmeans_fit(
                n, k, d, xb.contents, cib.contents, cob.contents,
                lb != nil ? (uint32_t *)lb.contents : NULL,
                mb != nil ? mb.contents : NULL, params, info);
        }
        if (dt == BM_CLUSTER_F64) {
            return BM_ERR_UNSUPPORTED;
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_CLUSTER_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_km_fit_inner(ctx, cb, ctx->sync_scratch, n, k, d, xb,
                                     0u, cib, 0u, cob, 0u, lb, 0u, mb, 0u,
                                     max_iters, (float)(tol * tol), fixed);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            double gpu_ns = 0.0;
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
            if (st == BM_OK && info != NULL) {
                const gpu_km_state *gs =
                    (const gpu_km_state *)ctx->sync_scratch->_state.contents;
                memset(info, 0, sizeof *info);
                info->iters = gs->iters_done;
                info->empty_recovered = gs->empty_total;
                info->inertia = (double)gs->inertia_hi + (double)gs->inertia_lo;
                info->max_shift = sqrt((double)gs->max_shift_sq);
                info->converged = gs->converged != 0u ? 1 : 0;
                info->gpu_ns = gpu_ns;
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // BM_CLUSTER_HETERO: Disjoint sample-slab GPU [0, g_n) + Dual-SME2 CPU
        // [g_n, n) merging tiny O(K*D) partial centroid sums/counts in float64!
        const uint64_t align =
            lcm_u64(cacheline_step_u64(4ull),
                    cacheline_step_u64((uint64_t)d * sizeof(float)));
        const uint64_t skey =
            hash_u64(hash_u64(hash_u64(0x4B4D46ull, n), k), d);
        int cal_wait = 0;
        const double frac = hetero_pick_frac_locked(ctx, CL_OP_KM_FIT, skey,
                                                    0.66, &cal_wait);
        const uint32_t g_n = hetero_aligned_split(n, align, frac);
        if (g_n == 0u) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_km_fit_inner(ctx, cb, ctx->sync_scratch, n, k, d, xb,
                                     0u, cib, 0u, cob, 0u, lb, 0u, mb, 0u,
                                     max_iters, (float)(tol * tol), fixed);
            if (st == BM_OK) {
                double gpu_ns = 0.0;
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
                if (st == BM_OK && info != NULL) {
                    const gpu_km_state *gs =
                        (const gpu_km_state *)ctx->sync_scratch->_state.contents;
                    memset(info, 0, sizeof *info);
                    info->iters = gs->iters_done;
                    info->empty_recovered = gs->empty_total;
                    info->inertia =
                        (double)gs->inertia_hi + (double)gs->inertia_lo;
                    info->max_shift = sqrt((double)gs->max_shift_sq);
                    info->converged = gs->converged != 0u ? 1 : 0;
                    info->gpu_ns = gpu_ns;
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        const uint32_t c_n = n - g_n;
        BmClusterScratch *sc = ctx->sync_scratch;
        cluster_gpu_cache *ch = ctx->cache;
        const uint32_t n_parts = choose_km_parts(g_n, k, d);
        const size_t kd = (size_t)k * d;

        if (!ensure_c_state(sc, ctx->dev, sizeof(gpu_km_state)) ||
            !ensure_c_priv(sc, ctx->dev, CSC_PRIV_0,
                           (size_t)g_n * sizeof(float)) ||
            !ensure_c_priv(sc, ctx->dev, CSC_PRIV_1,
                           (size_t)k * sizeof(float)) ||
            !ensure_c_priv(sc, ctx->dev, CSC_PRIV_2,
                           (size_t)g_n * 2u * sizeof(uint32_t)) ||
            !ensure_c_priv(sc, ctx->dev, CSC_PRIV_3,
                           (size_t)n_parts * c_bytes) ||
            !ensure_c_priv(sc, ctx->dev, CSC_PRIV_4,
                           (size_t)n_parts * k * sizeof(uint32_t)) ||
            !ensure_c_priv(sc, ctx->dev, CSC_PRIV_5,
                           (size_t)n_parts * 2u * sizeof(float)) ||
            !ensure_c_priv(sc, ctx->dev, CSC_PRIV_6,
                           (size_t)n_parts * sizeof(float)) ||
            !ensure_c_priv(sc, ctx->dev, CSC_PRIV_7,
                           (size_t)n_parts * sizeof(uint32_t)) ||
            !ensure_c_shared(sc, ctx->dev, 0, kd * 2u * sizeof(float)) ||
            !ensure_c_shared(sc, ctx->dev, 1, (size_t)k * sizeof(uint32_t)) ||
            !ensure_c_shared(sc, ctx->dev, 2,
                             lb == nil ? l_bytes : 64u) ||
            !ensure_c_shared(sc, ctx->dev, 3,
                             mb == nil ? m_bytes : 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        double *cpu_sums = (double *)malloc(kd * sizeof(double));
        uint64_t *cpu_cnts = (uint64_t *)malloc((size_t)k * sizeof(uint64_t));
        uint8_t *used_far = NULL;
        if (!cpu_sums || !cpu_cnts) {
            free(cpu_sums);
            free(cpu_cnts);
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        const float *x_host = (const float *)xb.contents;
        float *c_host = (float *)cob.contents;
        if (cob != cib) {
            memcpy(c_host, cib.contents, c_bytes);
        }
        // Leave cpu_xn2 NULL so the first GPU command buffer launches with zero
        // serial CPU pre-pass; cl_km_f32_worker computes xn2 in L1 across all
        // NEON cores alongside packing!
        const float *cpu_xn2 = NULL;

        id<MTLBuffer> lbl_b = (lb != nil) ? lb : sc->_shared[2];
        id<MTLBuffer> md_b = (mb != nil) ? mb : sc->_shared[3];
        uint32_t *lbl_host = (uint32_t *)lbl_b.contents;
        float *md_host = (float *)md_b.contents;

        const uint32_t tg_n2 = align_tg_simd(ch->km_norm2, 128u);
        const uint32_t tg_as = align_tg_simd(ch->km_assign_tiled, 128u);
        const uint32_t tg_ref = align_tg_simd(ch->km_refine_direct, 128u);
        const uint32_t tg_ac = align_tg_simd(ch->km_accum_part, 128u);
        const uint32_t tg_rp = align_tg_simd(ch->km_reduce_partial, 128u);
        const uint32_t d_tiles = (d + 127u) / 128u;
        const float err_eps = 4.0f * (float)(d + 4u) * 5.9604644775390625e-8f;
        const double tol_sq = tol * tol;
        const uint32_t cpu_thr = params != NULL ? params->threads : 0u;

        uint32_t iters_done = 0u;
        uint32_t empty_total = 0u;
        double last_inertia = 0.0;
        double max_shift_sq = 0.0;
        int converged = 0;
        double total_gpu_ns = 0.0;
        uint64_t cal_cpu_ns = 0ull;
        id<MTLCommandBuffer> cal_cb = nil;
        uint64_t cal_submit_ns = 0ull;

        for (uint32_t it = 0u; it < max_iters; it++) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (cb == nil || enc == nil) {
                st = BM_ERR_METAL;
                break;
            }
            gpu_km_p p = {0};
            p.n_start = 0u;
            p.n_count = g_n;
            p.k = k;
            p.d = d;
            p.n_parts = n_parts;
            p.has_min_dist = 1u;
            p.iter_idx = 0u;
            p.err_eps = err_eps;
            p.is_first = 1u;

            [enc setComputePipelineState:ch->km_state_reset];
            [enc setBuffer:sc->_state offset:0 atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:ch->km_norm2];
            if (it == 0u) {
                uint32_t xinfo[4] = {0u, g_n, d, 0u};
                [enc setBuffer:xb offset:0 atIndex:0];
                [enc setBuffer:sc->_priv[CSC_PRIV_0] offset:0 atIndex:1];
                [enc setBytes:xinfo length:sizeof xinfo atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((g_n + 3u) / 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_n2, 1, 1)];
            }
            {
                uint32_t cinfo[4] = {0u, k, d, 0u};
                [enc setBuffer:cob offset:0 atIndex:0];
                [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:1];
                [enc setBytes:cinfo length:sizeof cinfo atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((k + 3u) / 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_n2, 1, 1)];
            }

            [enc setComputePipelineState:ch->km_assign_tiled];
            [enc setBuffer:xb offset:0 atIndex:0];
            [enc setBuffer:cob offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[CSC_PRIV_0] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[CSC_PRIV_1] offset:0 atIndex:3];
            [enc setBuffer:lbl_b offset:0 atIndex:4];
            [enc setBuffer:md_b offset:0 atIndex:5];
            [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:6];
            [enc setBuffer:sc->_state offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof p atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((g_n + 63u) / 64u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_as, 1, 1)];

            [enc setComputePipelineState:ch->km_prep_refine];
            [enc setBuffer:sc->_state offset:0 atIndex:0];
            [enc setBytes:&p length:sizeof p atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

            [enc setComputePipelineState:ch->km_refine_direct];
            [enc setBuffer:xb offset:0 atIndex:0];
            [enc setBuffer:cob offset:0 atIndex:1];
            [enc setBuffer:lbl_b offset:0 atIndex:2];
            [enc setBuffer:md_b offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[CSC_PRIV_2] offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof p atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:sc->_state
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(tg_ref, 1,
                                                                    1)];

            [enc setComputePipelineState:ch->km_accum_part];
            [enc setBuffer:xb offset:0 atIndex:0];
            [enc setBuffer:lbl_b offset:0 atIndex:1];
            [enc setBuffer:md_b offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[CSC_PRIV_3] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[CSC_PRIV_4] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:5];
            [enc setBuffer:sc->_priv[CSC_PRIV_6] offset:0 atIndex:6];
            [enc setBuffer:sc->_priv[CSC_PRIV_7] offset:0 atIndex:7];
            [enc setBuffer:sc->_state offset:0 atIndex:8];
            [enc setBytes:&p length:sizeof p atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, d_tiles, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_ac, 1, 1)];

            [enc setComputePipelineState:ch->km_reduce_partial];
            [enc setBuffer:sc->_priv[CSC_PRIV_3] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[CSC_PRIV_4] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[CSC_PRIV_5] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[CSC_PRIV_6] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[CSC_PRIV_7] offset:0 atIndex:4];
            [enc setBuffer:sc->_shared[0] offset:0 atIndex:5];
            [enc setBuffer:sc->_shared[1] offset:0 atIndex:6];
            [enc setBuffer:sc->_state offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof p atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(k, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_rp, 1, 1)];
            [enc endEncoding];

            const int need_wait_ts = (cal_wait && it == 0u) || (info != NULL);
            uint64_t sig = 0ull;
            if (!need_wait_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t t_sub = host_uptime_ns();
            [cb commit];

            double cpu_in = 0.0, cpu_fd = -1.0;
            uint32_t cpu_fi = g_n;
            const uint64_t tc0 = host_uptime_ns();
            bm_status cpu_st = bm_cpu_cluster_kmeans_slice_f32(
                g_n, c_n, k, d, x_host, c_host, cpu_xn2, lbl_host, md_host,
                cpu_sums, cpu_cnts, &cpu_in, &cpu_fd, &cpu_fi, cpu_thr);
            const uint64_t c_dur = host_uptime_ns() - tc0;

            bm_status gpu_st = BM_OK;
            if (need_wait_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gpu_st = BM_ERR_GPU;
                } else {
                    const CFTimeInterval g0 = cb.GPUStartTime,
                                         g1 = cb.GPUEndTime;
                    if (g1 > g0 && g0 > 0.0) {
                        total_gpu_ns += (g1 - g0) * 1e9;
                    }
                }
            } else {
                gpu_st = wait_event_spin(ctx, sig);
                if (gpu_st == BM_OK &&
                    cb.status == MTLCommandBufferStatusError) {
                    gpu_st = BM_ERR_GPU;
                }
            }
            if (gpu_st != BM_OK || cpu_st != BM_OK) {
                st = gpu_st != BM_OK ? gpu_st : cpu_st;
                break;
            }
            if (it == 0u) {
                cal_cb = cb;
                cal_submit_ns = t_sub;
                cal_cpu_ns = c_dur;
            }

            // Merge tiny O(K*D) partial sums & counts on host in float64.
            const gpu_km_state *gs = (const gpu_km_state *)sc->_state.contents;
            const float *gpu_s2 = (const float *)sc->_shared[0].contents;
            const uint32_t *gpu_cnt = (const uint32_t *)sc->_shared[1].contents;
            last_inertia =
                (double)gs->inertia_hi + (double)gs->inertia_lo + cpu_in;
            double glob_fd = (double)gs->far_dist;
            uint32_t glob_fi = gs->far_idx;
            if (cpu_fd > glob_fd || (cpu_fd == glob_fd && cpu_fi < glob_fi)) {
                glob_fd = cpu_fd;
                glob_fi = cpu_fi;
            }

            uint32_t n_empty = 0u;
            for (uint32_t j = 0u; j < k; j++) {
                if ((uint64_t)gpu_cnt[j] + cpu_cnts[j] == 0u) {
                    n_empty++;
                }
            }
            if (n_empty > 1u && used_far == NULL) {
                used_far = (uint8_t *)calloc(n, 1u);
                if (used_far == NULL) {
                    st = BM_ERR_MEMORY;
                    break;
                }
            } else if (n_empty > 1u) {
                memset(used_far, 0, n);
            }

            max_shift_sq = 0.0;
            uint32_t empty_seen = 0u;
            for (uint32_t j = 0u; j < k; j++) {
                const uint64_t tot_c = (uint64_t)gpu_cnt[j] + cpu_cnts[j];
                double sh = 0.0;
                float *cj = c_host + (size_t)j * d;
                if (tot_c > 0u) {
                    const double inv_c = 1.0 / (double)tot_c;
                    const double *cs = cpu_sums + (size_t)j * d;
                    const float *gs_j = gpu_s2 + (size_t)j * d * 2u;
                    for (uint32_t q = 0u; q < d; q++) {
                        const double tot_s = (double)gs_j[2u * q] +
                                             (double)gs_j[2u * q + 1u] + cs[q];
                        const float nv = (float)(tot_s * inv_c);
                        const double df = (double)nv - (double)cj[q];
                        sh = fma(df, df, sh);
                        cj[q] = nv;
                    }
                } else {
                    empty_total++;
                    uint32_t pick = 0u;
                    if (empty_seen == 0u) {
                        pick = glob_fi;
                    } else {
                        double bd = -1.0;
                        for (uint32_t r = 0u; r < n; r++) {
                            if (used_far[r]) {
                                continue;
                            }
                            if ((double)md_host[r] > bd) {
                                bd = (double)md_host[r];
                                pick = r;
                            }
                        }
                        if (bd < 0.0) {
                            pick = j % n;
                        }
                    }
                    if (used_far != NULL) {
                        used_far[pick] = 1u;
                    }
                    empty_seen++;
                    const float *xp = x_host + (size_t)pick * d;
                    for (uint32_t q = 0u; q < d; q++) {
                        const double df = (double)xp[q] - (double)cj[q];
                        sh = fma(df, df, sh);
                        cj[q] = xp[q];
                    }
                }
                if (sh > max_shift_sq) {
                    max_shift_sq = sh;
                }
            }

            iters_done = it + 1u;
            if (!fixed && max_shift_sq <= tol_sq) {
                converged = 1;
                break;
            }
        }

        if (st == BM_OK && cal_cb != nil) {
            hetero_record_locked(ctx, CL_OP_KM_FIT, (double)n, (double)g_n,
                                 (double)c_n, cal_cb, cal_submit_ns,
                                 cal_cpu_ns);
        }

        // Final assignment pass matching final c_out when centroids moved.
        if (st == BM_OK && max_shift_sq > 0.0) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                st = BM_ERR_METAL;
            } else {
                st = encode_km_assign_inner(ctx, cb, sc, 0u, g_n, k, d, xb, 0u,
                                            cob, 0u, lbl_b, 0u, md_b, 0u, 0,
                                            info != NULL ? 1 : 0);
            }
            if (st == BM_OK) {
                const int need_ts = (info != NULL);
                uint64_t sig = 0ull;
                if (!need_ts) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                double cpu_in = 0.0;
                bm_status cpu_st = bm_cpu_cluster_kmeans_slice_f32(
                    g_n, c_n, k, d, x_host, c_host, cpu_xn2, lbl_host, md_host,
                    NULL, NULL, &cpu_in, NULL, NULL, cpu_thr);
                bm_status gpu_st = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gpu_st = BM_ERR_GPU;
                    } else {
                        const CFTimeInterval g0 = cb.GPUStartTime,
                                             g1 = cb.GPUEndTime;
                        if (g1 > g0 && g0 > 0.0) {
                            total_gpu_ns += (g1 - g0) * 1e9;
                        }
                    }
                } else {
                    gpu_st = wait_event_spin(ctx, sig);
                    if (gpu_st == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gpu_st = BM_ERR_GPU;
                    }
                }
                if (gpu_st != BM_OK || cpu_st != BM_OK) {
                    st = gpu_st != BM_OK ? gpu_st : cpu_st;
                } else if (info != NULL) {
                    const gpu_km_state *gs =
                        (const gpu_km_state *)sc->_state.contents;
                    last_inertia = (double)gs->inertia_hi +
                                   (double)gs->inertia_lo + cpu_in;
                }
            }
        }

        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->iters = iters_done;
            info->empty_recovered = empty_total;
            info->inertia = last_inertia;
            info->max_shift = sqrt(max_shift_sq);
            info->converged = converged;
            info->gpu_ns = total_gpu_ns;
        }

        free(used_far);
        free(cpu_sums);
        free(cpu_cnts);
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_cluster_kmeans_pp(bm_gpu_cluster *ctx, uint32_t n, uint32_t k,
                                   uint32_t d, void *x_ptr, void *c_out_ptr,
                                   void *chosen_ptr,
                                   const bm_cluster_kmeans_pp_params *params,
                                   bm_cluster_kmeans_info *info)
{
    bm_status st = bm_cluster_kmeans_pp_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (ctx == NULL || n == 0u || k == 0u || k > n || d == 0u ||
        x_ptr == NULL || c_out_ptr == NULL) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const uint64_t seed = params != NULL ? params->seed : 0ull;
    const uint32_t n_trials =
        (params != NULL && params->n_local_trials > 0u)
            ? params->n_local_trials
            : 1u;
    const size_t eb = (dt == BM_CLUSTER_F64) ? sizeof(double) : sizeof(float);

    size_t x_bytes = 0u, c_bytes = 0u, idx_bytes = 0u;
    if (mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        mul_sz_ovf((size_t)k, (size_t)d, &c_bytes) ||
        mul_sz_ovf(c_bytes, eb, &c_bytes) ||
        mul_sz_ovf((size_t)k, sizeof(uint32_t), &idx_bytes)) {
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> cob = (__bridge id<MTLBuffer>)c_out_ptr;
        id<MTLBuffer> idxb = (__bridge id<MTLBuffer>)chosen_ptr;
        if (!check_buf_range(xb, ctx->dev, 0u, x_bytes, eb) ||
            !check_buf_range(cob, ctx->dev, 0u, c_bytes, eb) ||
            (idxb != nil &&
             !check_buf_range(idxb, ctx->dev, 0u, idx_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(cob, 0u, c_bytes, xb, 0u, x_bytes) ||
            (idxb != nil &&
             (bufs_overlap(idxb, 0u, idx_bytes, xb, 0u, x_bytes) ||
              bufs_overlap(idxb, 0u, idx_bytes, cob, 0u, c_bytes)))) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_buf_private(xb) || is_buf_private(cob) ||
                             (idxb != nil && is_buf_private(idxb));
        if ((ctx->mode == BM_CLUSTER_CPU || ctx->mode == BM_CLUSTER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const double work = (double)n * (double)k * (double)d;
        const bm_cluster_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, dt, CL_KM_PP, work, n, k,
                              d);

        if (eff == BM_CLUSTER_CPU) {
            return bm_cpu_cluster_kmeans_pp(
                n, k, d, xb.contents, cob.contents,
                idxb != nil ? (uint32_t *)idxb.contents : NULL, params, info);
        }
        if (dt == BM_CLUSTER_F64) {
            return BM_ERR_UNSUPPORTED;
        }

        pthread_mutex_lock(&ctx->lock);
        BmClusterScratch *sc = ctx->sync_scratch;
        cluster_gpu_cache *ch = ctx->cache;
        const uint32_t use_hetero = (eff == BM_CLUSTER_HETERO);
        const uint64_t align =
            lcm_u64(cacheline_step_u64(4ull),
                    cacheline_step_u64((uint64_t)d * sizeof(float)));
        int cal_wait = 0;
        uint32_t g_n = n;
        if (use_hetero) {
            const uint64_t skey =
                hash_u64(hash_u64(hash_u64(0x4B4D50ull, n), k), d);
            const double frac = hetero_pick_frac_locked(ctx, CL_OP_KMPP, skey,
                                                        0.65, &cal_wait);
            uint32_t split = hetero_aligned_split(n, align, frac);
            if (split > 0u) {
                g_n = split;
            }
        }
        const uint32_t c_n = n - g_n;
        const uint32_t np = choose_lr_ntg(g_n);
        const uint32_t np_all = choose_lr_ntg(n);
        const uint32_t max_np = np_all > np ? np_all : np;

        if (!ensure_c_shared(sc, ctx->dev, 0, (size_t)n * sizeof(float)) ||
            !ensure_c_shared(sc, ctx->dev, 1,
                             (size_t)max_np * n_trials * 2u * sizeof(float)) ||
            !ensure_c_shared(sc, ctx->dev, 2,
                             (size_t)n_trials * sizeof(uint32_t)) ||
            !ensure_c_shared(sc, ctx->dev, 3, idx_bytes)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        uint8_t *chosen = (uint8_t *)calloc(n, 1u);
        if (chosen == NULL) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        float *md_host = (float *)sc->_shared[0].contents;
        const float *ps_host = (const float *)sc->_shared[1].contents;
        uint32_t *cands_host = (uint32_t *)sc->_shared[2].contents;
        uint32_t *idx_stg = (uint32_t *)sc->_shared[3].contents;
        const uint32_t tg_u = align_tg_simd(ch->kmpp_update_d2, 128u);
        const uint32_t tg_t = align_tg_simd(ch->kmpp_trial_pot, 128u);
        const size_t row_bytes = (size_t)d * sizeof(float);
        double total_gpu_ns = 0.0;
        double total_d2 = 0.0;
        uint64_t rng_step = 1ull;

        for (uint32_t c_idx = 0u; c_idx < k; c_idx++) {
            uint32_t pick = 0u;
            if (c_idx == 0u) {
                pick = (uint32_t)(gpu_philox_u64(seed, 0ull) % (uint64_t)n);
            } else if (total_d2 <= 0.0) {
                for (uint32_t i = 0u; i < n; i++) {
                    if (!chosen[i]) {
                        pick = i;
                        break;
                    }
                }
                rng_step += n_trials;
            } else if (n_trials == 1u) {
                const double target =
                    gpu_philox_uniform(seed, rng_step++) * total_d2;
                double acc = 0.0;
                uint32_t last_pos = n - 1u;
                pick = UINT32_MAX;
                for (uint32_t i = 0u; i < n; i++) {
                    const double v = (double)md_host[i];
                    if (v > 0.0) {
                        last_pos = i;
                    }
                    acc += v;
                    if (acc > target) {
                        pick = i;
                        break;
                    }
                }
                if (pick == UINT32_MAX) {
                    pick = !chosen[last_pos] ? last_pos : 0u;
                    if (chosen[pick]) {
                        for (uint32_t i = 0u; i < n; i++) {
                            if (!chosen[i]) {
                                pick = i;
                                break;
                            }
                        }
                    }
                }
            } else {
                for (uint32_t t = 0u; t < n_trials; t++) {
                    const double target =
                        gpu_philox_uniform(seed, rng_step++) * total_d2;
                    double acc = 0.0;
                    uint32_t lp = n - 1u;
                    uint32_t cand = UINT32_MAX;
                    for (uint32_t i = 0u; i < n; i++) {
                        const double v = (double)md_host[i];
                        if (v > 0.0) {
                            lp = i;
                        }
                        acc += v;
                        if (acc > target) {
                            cand = i;
                            break;
                        }
                    }
                    if (cand == UINT32_MAX) {
                        cand = lp;
                    }
                    cands_host[t] = cand;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    st = BM_ERR_METAL;
                    break;
                }
                gpu_km_p tp = {0};
                tp.n_start = 0u;
                tp.n_count = n;
                tp.k = n_trials;
                tp.d = d;
                tp.n_parts = np_all;
                [enc setComputePipelineState:ch->kmpp_trial_pot];
                [enc setBuffer:xb offset:0 atIndex:0];
                [enc setBuffer:sc->_shared[0] offset:0 atIndex:1];
                [enc setBuffer:sc->_shared[2] offset:0 atIndex:2];
                [enc setBuffer:sc->_shared[1] offset:0 atIndex:3];
                [enc setBytes:&tp length:sizeof tp atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(np_all, n_trials, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_t, 1, 1)];
                [enc endEncoding];
                st = commit_and_wait_locked(
                    ctx, cb, 0, info != NULL ? &total_gpu_ns : NULL);
                if (st != BM_OK) {
                    break;
                }
                double best_pot = INFINITY;
                pick = cands_host[0];
                for (uint32_t t = 0u; t < n_trials; t++) {
                    double pot = 0.0;
                    for (uint32_t p = 0u; p < np_all; p++) {
                        const size_t o = ((size_t)t * np_all + p) * 2u;
                        pot += (double)ps_host[o] + (double)ps_host[o + 1u];
                    }
                    if (pot < best_pot) {
                        best_pot = pot;
                        pick = cands_host[t];
                    }
                }
            }

            chosen[pick] = 1u;
            idx_stg[c_idx] = pick;

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                st = BM_ERR_METAL;
                break;
            }
            // Copy chosen center X[pick] -> c_out[c_idx] via GPU blit
            // (supports MTLStorageModePrivate X and c_out!).
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            if (blit == nil) {
                st = BM_ERR_METAL;
                break;
            }
            [blit copyFromBuffer:xb
                    sourceOffset:(size_t)pick * row_bytes
                        toBuffer:cob
               destinationOffset:(size_t)c_idx * row_bytes
                            size:row_bytes];
            [blit endEncoding];

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                st = BM_ERR_METAL;
                break;
            }
            gpu_km_p up = {0};
            up.n_start = 0u;
            up.n_count = g_n;
            up.d = d;
            up.n_parts = np;
            up.is_first = (c_idx == 0u) ? 1u : 0u;
            [enc setComputePipelineState:ch->kmpp_update_d2];
            [enc setBuffer:xb offset:0 atIndex:0];
            [enc setBuffer:cob offset:(size_t)c_idx * row_bytes atIndex:1];
            [enc setBuffer:sc->_shared[0] offset:0 atIndex:2];
            [enc setBuffer:sc->_shared[1] offset:0 atIndex:3];
            [enc setBytes:&up length:sizeof up atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(np, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_u, 1, 1)];
            [enc endEncoding];

            const int need_ts =
                (c_n > 0u && cal_wait && c_idx == 0u) || (info != NULL);
            uint64_t sig = 0ull;
            if (!need_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t t_sub = host_uptime_ns();
            [cb commit];

            double cpu_sum = 0.0;
            uint64_t c_dur = 0ull;
            if (c_n > 0u) {
                const uint64_t tc0 = host_uptime_ns();
                const float *xh = (const float *)xb.contents;
                bm_cpu_cluster_kmpp_d2_slice_f32(
                    g_n, c_n, d, xh, xh + (size_t)pick * d, md_host,
                    c_idx == 0u ? 1 : 0, &cpu_sum,
                    params != NULL ? params->threads : 0u);
                c_dur = host_uptime_ns() - tc0;
            }

            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    st = BM_ERR_GPU;
                    break;
                }
                const CFTimeInterval g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
                if (g1 > g0 && g0 > 0.0) {
                    total_gpu_ns += (g1 - g0) * 1e9;
                }
            } else {
                st = wait_event_spin(ctx, sig);
                if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
                if (st != BM_OK) {
                    break;
                }
            }
            if (c_n > 0u && c_idx == 0u) {
                hetero_record_locked(ctx, CL_OP_KMPP, (double)n, (double)g_n,
                                     (double)c_n, cb, t_sub, c_dur);
            }

            total_d2 = cpu_sum;
            for (uint32_t p = 0u; p < np; p++) {
                total_d2 +=
                    (double)ps_host[2u * p] + (double)ps_host[2u * p + 1u];
            }
        }

        if (st == BM_OK && idxb != nil) {
            if (is_buf_private(idxb)) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLBlitCommandEncoder> blit =
                    cb != nil ? [cb blitCommandEncoder] : nil;
                if (cb == nil || blit == nil) {
                    st = BM_ERR_METAL;
                } else {
                    [blit copyFromBuffer:sc->_shared[3]
                            sourceOffset:0
                                toBuffer:idxb
                       destinationOffset:0
                                    size:idx_bytes];
                    [blit endEncoding];
                    st = commit_and_wait_locked(ctx, cb, 0, NULL);
                }
            } else {
                memcpy(idxb.contents, idx_stg, idx_bytes);
            }
        }

        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->iters = k;
            info->inertia = total_d2;
            info->converged = 1;
            info->gpu_ns = total_gpu_ns;
        }

        free(chosen);
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_cluster_gmm_em(bm_gpu_cluster *ctx, uint32_t n, uint32_t k,
                                uint32_t d, void *x_ptr, void *wi_ptr,
                                void *mi_ptr, void *vi_ptr, void *wo_ptr,
                                void *mo_ptr, void *vo_ptr,
                                const bm_cluster_gmm_params *params,
                                bm_cluster_gmm_info *info)
{
    bm_status st = bm_cluster_gmm_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (ctx == NULL || n == 0u || k == 0u || d == 0u || x_ptr == NULL ||
        wi_ptr == NULL || mi_ptr == NULL || vi_ptr == NULL || wo_ptr == NULL ||
        mo_ptr == NULL || vo_ptr == NULL) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 10u;
    const double tol =
        (params != NULL && params->tol > 0.0) ? params->tol : 1e-4;
    const double reg = (params != NULL && params->reg_covar > 0.0)
                           ? params->reg_covar
                           : BM_CLUSTER_GMM_MIN_REG_COVAR;
    const int fixed =
        params != NULL && ((params->flags & BM_CLUSTER_GMM_FIXED_ITERS) != 0u);
    const size_t eb = (dt == BM_CLUSTER_F64) ? sizeof(double) : sizeof(float);

    size_t x_bytes = 0u, w_bytes = 0u, kd_bytes = 0u;
    if (mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        mul_sz_ovf((size_t)k, eb, &w_bytes) ||
        mul_sz_ovf((size_t)k, (size_t)d, &kd_bytes) ||
        mul_sz_ovf(kd_bytes, eb, &kd_bytes)) {
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> wib = (__bridge id<MTLBuffer>)wi_ptr;
        id<MTLBuffer> mib = (__bridge id<MTLBuffer>)mi_ptr;
        id<MTLBuffer> vib = (__bridge id<MTLBuffer>)vi_ptr;
        id<MTLBuffer> wob = (__bridge id<MTLBuffer>)wo_ptr;
        id<MTLBuffer> mob = (__bridge id<MTLBuffer>)mo_ptr;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)vo_ptr;
        if (!check_buf_range(xb, ctx->dev, 0u, x_bytes, eb) ||
            !check_buf_range(wib, ctx->dev, 0u, w_bytes, eb) ||
            !check_buf_range(mib, ctx->dev, 0u, kd_bytes, eb) ||
            !check_buf_range(vib, ctx->dev, 0u, kd_bytes, eb) ||
            !check_buf_range(wob, ctx->dev, 0u, w_bytes, eb) ||
            !check_buf_range(mob, ctx->dev, 0u, kd_bytes, eb) ||
            !check_buf_range(vob, ctx->dev, 0u, kd_bytes, eb)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(wob, 0u, w_bytes, xb, 0u, x_bytes) ||
            bufs_overlap(mob, 0u, kd_bytes, xb, 0u, x_bytes) ||
            bufs_overlap(vob, 0u, kd_bytes, xb, 0u, x_bytes) ||
            bufs_overlap(wob, 0u, w_bytes, mob, 0u, kd_bytes) ||
            bufs_overlap(wob, 0u, w_bytes, vob, 0u, kd_bytes) ||
            bufs_overlap(mob, 0u, kd_bytes, vob, 0u, kd_bytes) ||
            bufs_overlap(wob, 0u, w_bytes, mib, 0u, kd_bytes) ||
            bufs_overlap(wob, 0u, w_bytes, vib, 0u, kd_bytes) ||
            bufs_overlap(mob, 0u, kd_bytes, wib, 0u, w_bytes) ||
            bufs_overlap(mob, 0u, kd_bytes, vib, 0u, kd_bytes) ||
            bufs_overlap(vob, 0u, kd_bytes, wib, 0u, w_bytes) ||
            bufs_overlap(vob, 0u, kd_bytes, mib, 0u, kd_bytes)) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_buf_private(xb) || is_buf_private(wib) ||
                             is_buf_private(mib) || is_buf_private(vib) ||
                             is_buf_private(wob) || is_buf_private(mob) ||
                             is_buf_private(vob);
        if ((ctx->mode == BM_CLUSTER_CPU || ctx->mode == BM_CLUSTER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const double work =
            8.0 * (double)n * (double)k * (double)d * (double)max_iters;
        const bm_cluster_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, dt, CL_KM_OTHER, work,
                              n, k, d);

        if (eff == BM_CLUSTER_CPU) {
            return bm_cpu_cluster_gmm_em(
                n, k, d, xb.contents, wib.contents, mib.contents, vib.contents,
                wob.contents, mob.contents, vob.contents, params, info);
        }
        if (dt == BM_CLUSTER_F64) {
            return BM_ERR_UNSUPPORTED;
        }

        // Validate positivity of shared initial weights/variances.
        const size_t kd = (size_t)k * d;
        if (!is_buf_private(wib)) {
            const float *wi = (const float *)wib.contents;
            for (uint32_t c = 0u; c < k; c++) {
                if (!isfinite(wi[c]) || wi[c] <= 0.0f) {
                    return BM_ERR_ARG;
                }
            }
        }
        if (!is_buf_private(vib)) {
            const float *vi = (const float *)vib.contents;
            for (size_t q = 0u; q < kd; q++) {
                if (!isfinite(vi[q]) || vi[q] <= 0.0f) {
                    return BM_ERR_ARG;
                }
            }
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_CLUSTER_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_gmm_em_inner(
                ctx, cb, ctx->sync_scratch, 0u, n, n, k, d, xb, 0u, wib, 0u,
                mib, 0u, vib, 0u, wob, 0u, mob, 0u, vob, 0u, nil, 0u, max_iters,
                (float)reg, (float)tol, fixed, 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            double gpu_ns = 0.0;
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
            if (st == BM_OK && info != NULL) {
                const gpu_gmm_state *gs =
                    (const gpu_gmm_state *)ctx->sync_scratch->_state.contents;
                memset(info, 0, sizeof *info);
                info->iters = gs->iters_done;
                info->log_likelihood = (double)gs->ll_hi + (double)gs->ll_lo;
                info->ll_change = (double)gs->ll_change;
                info->converged = gs->converged != 0u ? 1 : 0;
                info->gpu_ns = gpu_ns;
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // BM_CLUSTER_HETERO: Disjoint GPU [0, g_n) + Dual-SME2 CPU [g_n, n)
        // merging O(K*D) sufficient stats canonically in float64!
        const uint64_t align =
            lcm_u64(cacheline_step_u64(4ull),
                    cacheline_step_u64((uint64_t)d * sizeof(float)));
        const uint64_t skey =
            hash_u64(hash_u64(hash_u64(0x474D4Dull, n), k), d);
        int cal_wait = 0;
        const double frac = hetero_pick_frac_locked(ctx, CL_OP_GMM_EM, skey,
                                                    0.66, &cal_wait);
        const uint32_t g_n = hetero_aligned_split(n, align, frac);
        if (g_n == 0u) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_gmm_em_inner(
                ctx, cb, ctx->sync_scratch, 0u, n, n, k, d, xb, 0u, wib, 0u,
                mib, 0u, vib, 0u, wob, 0u, mob, 0u, vob, 0u, nil, 0u, max_iters,
                (float)reg, (float)tol, fixed, 0);
            if (st == BM_OK) {
                double gpu_ns = 0.0;
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
                if (st == BM_OK && info != NULL) {
                    const gpu_gmm_state *gs =
                        (const gpu_gmm_state *)ctx->sync_scratch->_state
                            .contents;
                    memset(info, 0, sizeof *info);
                    info->iters = gs->iters_done;
                    info->log_likelihood =
                        (double)gs->ll_hi + (double)gs->ll_lo;
                    info->ll_change = (double)gs->ll_change;
                    info->converged = gs->converged != 0u ? 1 : 0;
                    info->gpu_ns = gpu_ns;
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        const uint32_t c_n = n - g_n;
        float *wo = (float *)wob.contents;
        float *mo = (float *)mob.contents;
        float *vo = (float *)vob.contents;
        if (wob != wib) {
            memcpy(wo, wib.contents, w_bytes);
        }
        if (mob != mib) {
            memcpy(mo, mib.contents, kd_bytes);
        }
        if (vob != vib) {
            memcpy(vo, vib.contents, kd_bytes);
        }

        double *cpu_nk = (double *)malloc((size_t)k * sizeof(double));
        double *cpu_s1 = (double *)malloc(kd * sizeof(double));
        double *cpu_s2 = (double *)malloc(kd * sizeof(double));
        float *cpu_mug = (float *)malloc((size_t)d * sizeof(float));
        if (!cpu_nk || !cpu_s1 || !cpu_s2 || !cpu_mug) {
            free(cpu_nk);
            free(cpu_s1);
            free(cpu_s2);
            free(cpu_mug);
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        BmClusterScratch *sc = ctx->sync_scratch;
        const float *x_host = (const float *)xb.contents;
        const uint32_t cpu_thr = params != NULL ? params->threads : 0u;
        double prev_ll = 0.0, last_ll = 0.0, ll_change = 0.0;
        double total_gpu_ns = 0.0;
        uint32_t iters_done = 0u;
        int converged = 0;
        id<MTLCommandBuffer> cal_cb = nil;
        uint64_t cal_sub = 0ull, cal_cdur = 0ull;

        for (uint32_t it = 0u; it < max_iters; it++) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                st = BM_ERR_METAL;
                break;
            }
            st = encode_gmm_em_inner(
                ctx, cb, sc, 0u, g_n, n, k, d, xb, 0u, wob, 0u, mob, 0u, vob,
                0u, wob, 0u, mob, 0u, vob, 0u, nil, 0u, 1u, (float)reg,
                (float)tol, 1, 1);
            if (st != BM_OK) {
                break;
            }
            const int need_ts = (cal_wait && it == 0u) || (info != NULL);
            uint64_t sig = 0ull;
            if (!need_ts) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            const uint64_t t_sub = host_uptime_ns();
            [cb commit];

            double cpu_ll = 0.0;
            int cpu_dir = 0;
            const uint64_t tc0 = host_uptime_ns();
            bm_status cpu_st = bm_cpu_cluster_gmm_slice_f32(
                g_n, c_n, k, d, x_host, wo, mo, vo, reg, &cpu_ll, cpu_nk,
                cpu_s1, cpu_s2, cpu_mug, &cpu_dir, cpu_thr);
            const uint64_t c_dur = host_uptime_ns() - tc0;

            bm_status gpu_st = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gpu_st = BM_ERR_GPU;
                } else {
                    const CFTimeInterval g0 = cb.GPUStartTime,
                                         g1 = cb.GPUEndTime;
                    if (g1 > g0 && g0 > 0.0) {
                        total_gpu_ns += (g1 - g0) * 1e9;
                    }
                }
            } else {
                gpu_st = wait_event_spin(ctx, sig);
                if (gpu_st == BM_OK &&
                    cb.status == MTLCommandBufferStatusError) {
                    gpu_st = BM_ERR_GPU;
                }
            }
            if (gpu_st != BM_OK || cpu_st != BM_OK) {
                st = gpu_st != BM_OK ? gpu_st : cpu_st;
                break;
            }
            if (it == 0u) {
                cal_cb = cb;
                cal_sub = t_sub;
                cal_cdur = c_dur;
            }

            // Canonical float64 merge (handles any mix of shifted/direct).
            const gpu_gmm_state *gs =
                (const gpu_gmm_state *)sc->_state.contents;
            const int gpu_dir = gs->use_direct != 0u;
            const float *gnk = (const float *)sc->_shared[0].contents;
            const float *gs1 = (const float *)sc->_shared[1].contents;
            const float *gs2 = (const float *)sc->_shared[2].contents;
            const float *gmug = (const float *)sc->_shared[3].contents;
            last_ll = (double)gs->ll_hi + (double)gs->ll_lo + cpu_ll;

            double w_sum = 0.0;
            for (uint32_t c = 0u; c < k; c++) {
                const double gnkc =
                    (double)gnk[2u * c] + (double)gnk[2u * c + 1u];
                const double cnkc = cpu_nk[c];
                const double tot_nk = gnkc + cnkc;
                const double wc =
                    tot_nk > 1e-12 ? (tot_nk / (double)n) : 1e-12;
                wo[c] = (float)wc;
                w_sum += wc;
                float *mc = mo + (size_t)c * d;
                float *vc = vo + (size_t)c * d;
                if (tot_nk > 1e-12) {
                    const double inv_nk = 1.0 / tot_nk;
                    for (uint32_t q = 0u; q < d; q++) {
                        const size_t idx = (size_t)c * d + q;
                        const double old_mu = (double)mc[q];
                        const double g1v =
                            (double)gs1[2u * idx] + (double)gs1[2u * idx + 1u];
                        const double g2v =
                            (double)gs2[2u * idx] + (double)gs2[2u * idx + 1u];
                        const double c1v = cpu_s1[idx];
                        const double c2v = cpu_s2[idx];

                        double g_sumx, g_d2;
                        if (gpu_dir) {
                            g_sumx = g1v;
                            g_d2 = g2v;
                        } else {
                            const double mg = (double)gmug[q];
                            const double dl = mg - old_mu;
                            g_sumx = g1v + gnkc * mg;
                            g_d2 = g2v + 2.0 * dl * g1v + gnkc * dl * dl;
                        }
                        double c_sumx, c_d2;
                        if (cpu_dir) {
                            c_sumx = c1v;
                            c_d2 = c2v;
                        } else {
                            const double mg = (double)cpu_mug[q];
                            const double dl = mg - old_mu;
                            c_sumx = c1v + cnkc * mg;
                            c_d2 = c2v + 2.0 * dl * c1v + cnkc * dl * dl;
                        }

                        const double new_mu = (g_sumx + c_sumx) * inv_nk;
                        const double dm = new_mu - old_mu;
                        double new_var = (g_d2 + c_d2) * inv_nk - dm * dm;
                        if (new_var < reg) {
                            new_var = reg;
                        }
                        mc[q] = (float)new_mu;
                        vc[q] = (float)new_var;
                    }
                } else {
                    for (uint32_t q = 0u; q < d; q++) {
                        vc[q] = (float)reg;
                    }
                }
            }
            if (w_sum > 0.0) {
                for (uint32_t c = 0u; c < k; c++) {
                    wo[c] = (float)((double)wo[c] / w_sum);
                }
            }
            iters_done = it + 1u;
            if (it > 0u) {
                ll_change = fabs(last_ll - prev_ll) / (double)n;
                if (!fixed && ll_change <= tol) {
                    converged = 1;
                    break;
                }
            }
            prev_ll = last_ll;
        }

        if (st == BM_OK && cal_cb != nil) {
            hetero_record_locked(ctx, CL_OP_GMM_EM, (double)n, (double)g_n,
                                 (double)c_n, cal_cb, cal_sub, cal_cdur);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->iters = iters_done;
            info->log_likelihood = last_ll;
            info->ll_change = ll_change;
            info->converged = converged;
            info->gpu_ns = total_gpu_ns;
        }

        free(cpu_nk);
        free(cpu_s1);
        free(cpu_s2);
        free(cpu_mug);
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_cluster_logreg_grad(bm_gpu_cluster *ctx, uint32_t n,
                                     uint32_t d, void *x_ptr, void *y_ptr,
                                     void *w_ptr, float b, void *gw_ptr,
                                     void *sc_ptr,
                                     const bm_cluster_logreg_params *params,
                                     bm_cluster_logreg_info *info)
{
    bm_status st = bm_cluster_logreg_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (ctx == NULL || n == 0u || d == 0u || x_ptr == NULL || y_ptr == NULL ||
        w_ptr == NULL || gw_ptr == NULL || !isfinite(b)) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const double lambda = params != NULL ? params->lambda : 0.0;
    const int no_int =
        params != NULL &&
        ((params->flags & BM_CLUSTER_LOGREG_NO_INTERCEPT) != 0u);
    const size_t eb = (dt == BM_CLUSTER_F64) ? sizeof(double) : sizeof(float);

    size_t x_bytes = 0u, y_bytes = 0u, w_bytes = 0u;
    if (mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        mul_sz_ovf((size_t)n, eb, &y_bytes) ||
        mul_sz_ovf((size_t)d, eb, &w_bytes)) {
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_ptr;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> gwb = (__bridge id<MTLBuffer>)gw_ptr;
        id<MTLBuffer> scb = (__bridge id<MTLBuffer>)sc_ptr;
        if (!check_buf_range(xb, ctx->dev, 0u, x_bytes, eb) ||
            !check_buf_range(yb, ctx->dev, 0u, y_bytes, eb) ||
            !check_buf_range(wb, ctx->dev, 0u, w_bytes, eb) ||
            !check_buf_range(gwb, ctx->dev, 0u, w_bytes, eb) ||
            (scb != nil &&
             !check_buf_range(scb, ctx->dev, 0u, 2u * sizeof(float), 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(gwb, 0u, w_bytes, xb, 0u, x_bytes) ||
            bufs_overlap(gwb, 0u, w_bytes, yb, 0u, y_bytes) ||
            bufs_overlap(gwb, 0u, w_bytes, wb, 0u, w_bytes) ||
            (scb != nil && (bufs_overlap(scb, 0u, 8u, xb, 0u, x_bytes) ||
                            bufs_overlap(scb, 0u, 8u, yb, 0u, y_bytes) ||
                            bufs_overlap(scb, 0u, 8u, wb, 0u, w_bytes) ||
                            bufs_overlap(scb, 0u, 8u, gwb, 0u, w_bytes)))) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_buf_private(xb) || is_buf_private(yb) ||
                             is_buf_private(wb) || is_buf_private(gwb) ||
                             (scb != nil && is_buf_private(scb));
        if ((ctx->mode == BM_CLUSTER_CPU || ctx->mode == BM_CLUSTER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const double work = 4.0 * (double)n * (double)d;
        const bm_cluster_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, dt, CL_KM_OTHER, work,
                              n, 0u, d);

        if (eff == BM_CLUSTER_CPU) {
            double gb = 0.0, loss = 0.0;
            st = bm_cpu_cluster_logreg_grad(
                n, d, xb.contents, yb.contents, wb.contents, (double)b,
                gwb.contents, &gb, &loss, params, info);
            if (st == BM_OK && scb != nil) {
                float *sc_o = (float *)scb.contents;
                sc_o[0] = (float)loss;
                sc_o[1] = (float)gb;
            }
            return st;
        }
        if (dt == BM_CLUSTER_F64) {
            return BM_ERR_UNSUPPORTED;
        }

        pthread_mutex_lock(&ctx->lock);
        BmClusterScratch *sc = ctx->sync_scratch;
        if (eff == BM_CLUSTER_GPU) {
            id<MTLBuffer> sc_target = scb;
            if (info != NULL && (scb == nil || is_buf_private(scb))) {
                if (!ensure_c_shared(sc, ctx->dev, 2, 16u)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                sc_target = sc->_shared[2];
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_lr_grad_inner(ctx, cb, sc, 0u, n, n, d, xb, 0u, yb, 0u,
                                      wb, 0u, b, (float)lambda, no_int, gwb, 0u,
                                      sc_target, 0u, 0);
            if (st == BM_OK && scb != nil && sc_target != scb) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                if (blit == nil) {
                    st = BM_ERR_METAL;
                } else {
                    [blit copyFromBuffer:sc_target
                            sourceOffset:0
                                toBuffer:scb
                       destinationOffset:0
                                    size:2u * sizeof(float)];
                    [blit endEncoding];
                }
            }
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            double gpu_ns = 0.0;
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
            if (st == BM_OK && info != NULL) {
                const float *sv = (const float *)sc_target.contents;
                double g_inf = fabs((double)sv[1]);
                if (!is_buf_private(gwb)) {
                    const float *gw_h = (const float *)gwb.contents;
                    for (uint32_t q = 0u; q < d; q++) {
                        if (fabs((double)gw_h[q]) > g_inf) {
                            g_inf = fabs((double)gw_h[q]);
                        }
                    }
                }
                memset(info, 0, sizeof *info);
                info->iters = 1u;
                info->evals = 1u;
                info->loss = (double)sv[0];
                info->grad_b = (double)sv[1];
                info->grad_norm_inf = g_inf;
                info->converged = 1;
                info->gpu_ns = gpu_ns;
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // BM_CLUSTER_HETERO: Disjoint GPU [0, g_n) + 10-core NEON CPU [g_n, n).
        const uint64_t align =
            lcm_u64(cacheline_step_u64(4ull),
                    cacheline_step_u64((uint64_t)d * sizeof(float)));
        const uint64_t skey = hash_u64(hash_u64(0x4C5247ull, n), d);
        int cal_wait = 0;
        const double frac = hetero_pick_frac_locked(ctx, CL_OP_LOGREG, skey,
                                                    0.75, &cal_wait);
        const uint32_t g_n = hetero_aligned_split(n, align, frac);
        if (g_n == 0u) {
            id<MTLBuffer> sc_target = scb;
            if (info != NULL && scb == nil) {
                if (!ensure_c_shared(sc, ctx->dev, 2, 16u)) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                sc_target = sc->_shared[2];
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_lr_grad_inner(ctx, cb, sc, 0u, n, n, d, xb, 0u, yb, 0u,
                                      wb, 0u, b, (float)lambda, no_int, gwb, 0u,
                                      sc_target, 0u, 0);
            if (st == BM_OK) {
                double gpu_ns = 0.0;
                st = commit_and_wait_locked(ctx, cb, 0,
                                            info != NULL ? &gpu_ns : NULL);
                if (st == BM_OK && info != NULL) {
                    const float *sv = (const float *)sc_target.contents;
                    double g_inf = fabs((double)sv[1]);
                    const float *gw_h = (const float *)gwb.contents;
                    for (uint32_t q = 0u; q < d; q++) {
                        if (fabs((double)gw_h[q]) > g_inf) {
                            g_inf = fabs((double)gw_h[q]);
                        }
                    }
                    memset(info, 0, sizeof *info);
                    info->iters = 1u;
                    info->evals = 1u;
                    info->loss = (double)sv[0];
                    info->grad_b = (double)sv[1];
                    info->grad_norm_inf = g_inf;
                    info->converged = 1;
                    info->gpu_ns = gpu_ns;
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        const uint32_t c_n = n - g_n;
        double *cpu_gw = (double *)malloc((size_t)d * sizeof(double));
        if (cpu_gw == NULL) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            free(cpu_gw);
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_lr_grad_inner(ctx, cb, sc, 0u, g_n, n, d, xb, 0u, yb, 0u,
                                  wb, 0u, b, (float)lambda, no_int, gwb, 0u,
                                  nil, 0u, 1);
        if (st != BM_OK) {
            free(cpu_gw);
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        const int need_ts = cal_wait || (info != NULL);
        uint64_t sig = 0ull;
        if (!need_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        const uint64_t t_sub = host_uptime_ns();
        [cb commit];

        double cpu_l = 0.0, cpu_gb = 0.0;
        const uint64_t tc0 = host_uptime_ns();
        bm_status cpu_st = bm_cpu_cluster_logreg_slice_f32(
            g_n, c_n, d, (const float *)xb.contents, (const float *)yb.contents,
            (const float *)wb.contents, no_int ? 0.0 : (double)b, &cpu_l,
            &cpu_gb, cpu_gw, params != NULL ? params->threads : 0u);
        const uint64_t c_dur = host_uptime_ns() - tc0;

        bm_status gpu_st = BM_OK;
        if (need_ts) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            }
        } else {
            gpu_st = wait_event_spin(ctx, sig);
            if (gpu_st == BM_OK && cb.status == MTLCommandBufferStatusError) {
                gpu_st = BM_ERR_GPU;
            }
        }

        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            hetero_record_locked(ctx, CL_OP_LOGREG, (double)n, (double)g_n,
                                 (double)c_n, cb, t_sub, c_dur);
            const float *ggw = (const float *)sc->_shared[0].contents;
            const float *gmeta = (const float *)sc->_shared[1].contents;
            const float *w_h = (const float *)wb.contents;
            float *gw_h = (float *)gwb.contents;
            const double inv_n = 1.0 / (double)n;
            double wn2 = 0.0, g_inf = 0.0;
            for (uint32_t q = 0u; q < d; q++) {
                const double wq = (double)w_h[q];
                wn2 = fma(wq, wq, wn2);
                const double gtot = (double)ggw[2u * q] +
                                    (double)ggw[2u * q + 1u] + cpu_gw[q];
                const double gq = fma(lambda, wq, gtot * inv_n);
                gw_h[q] = (float)gq;
                if (fabs(gq) > g_inf) {
                    g_inf = fabs(gq);
                }
            }
            const double loss =
                ((double)gmeta[0] + (double)gmeta[1] + cpu_l) * inv_n +
                0.5 * lambda * wn2;
            const double gb =
                no_int ? 0.0
                       : (((double)gmeta[2] + (double)gmeta[3] + cpu_gb) *
                          inv_n);
            if (fabs(gb) > g_inf) {
                g_inf = fabs(gb);
            }
            if (scb != nil) {
                float *sv = (float *)scb.contents;
                sv[0] = (float)loss;
                sv[1] = (float)gb;
            }
            if (info != NULL) {
                const CFTimeInterval g0 = cb.GPUStartTime, g1 = cb.GPUEndTime;
                memset(info, 0, sizeof *info);
                info->iters = 1u;
                info->evals = 1u;
                info->loss = loss;
                info->grad_b = gb;
                info->grad_norm_inf = g_inf;
                info->converged = 1;
                info->gpu_ns =
                    (g1 > g0 && g0 > 0.0) ? (g1 - g0) * 1e9 : 0.0;
            }
        }

        free(cpu_gw);
        pthread_mutex_unlock(&ctx->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}

bm_status bm_gpu_cluster_logreg_fit(bm_gpu_cluster *ctx, uint32_t n, uint32_t d,
                                    void *x_ptr, void *y_ptr, void *wi_ptr,
                                    float b_init, void *wo_ptr, float *b_out,
                                    const bm_cluster_logreg_params *params,
                                    bm_cluster_logreg_info *info)
{
    bm_status st = bm_cluster_logreg_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (ctx == NULL || n == 0u || d == 0u || x_ptr == NULL || y_ptr == NULL ||
        wo_ptr == NULL || !isfinite(b_init)) {
        return BM_ERR_ARG;
    }
    const bm_cluster_dtype dt =
        params != NULL ? params->dtype : BM_CLUSTER_F32;
    const double tol =
        (params != NULL && params->tol > 0.0) ? params->tol : 1e-5;
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 100u;
    const uint32_t m_hist = (params != NULL && params->lbfgs_m > 0u)
                                ? params->lbfgs_m
                                : BM_CLUSTER_LOGREG_DEFAULT_LBFGS_M;
    const int no_int =
        params != NULL &&
        ((params->flags & BM_CLUSTER_LOGREG_NO_INTERCEPT) != 0u);
    const int fixed =
        params != NULL &&
        ((params->flags & BM_CLUSTER_LOGREG_FIXED_ITERS) != 0u);
    if (!no_int && b_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t eb = (dt == BM_CLUSTER_F64) ? sizeof(double) : sizeof(float);

    size_t x_bytes = 0u, y_bytes = 0u, w_bytes = 0u;
    if (mul_sz_ovf((size_t)n, (size_t)d, &x_bytes) ||
        mul_sz_ovf(x_bytes, eb, &x_bytes) ||
        mul_sz_ovf((size_t)n, eb, &y_bytes) ||
        mul_sz_ovf((size_t)d, eb, &w_bytes)) {
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_ptr;
        id<MTLBuffer> wib = (__bridge id<MTLBuffer>)wi_ptr;
        id<MTLBuffer> wob = (__bridge id<MTLBuffer>)wo_ptr;
        if (!check_buf_range(xb, ctx->dev, 0u, x_bytes, eb) ||
            !check_buf_range(yb, ctx->dev, 0u, y_bytes, eb) ||
            !check_buf_range(wob, ctx->dev, 0u, w_bytes, eb) ||
            (wib != nil && !check_buf_range(wib, ctx->dev, 0u, w_bytes, eb))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(wob, 0u, w_bytes, xb, 0u, x_bytes) ||
            bufs_overlap(wob, 0u, w_bytes, yb, 0u, y_bytes)) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_buf_private(xb) || is_buf_private(yb) ||
                             is_buf_private(wob) ||
                             (wib != nil && is_buf_private(wib));
        if ((ctx->mode == BM_CLUSTER_CPU || ctx->mode == BM_CLUSTER_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const double work = 4.0 * (double)n * (double)d * (double)max_iters;
        const bm_cluster_mode eff =
            resolve_exec_mode(ctx->mode, any_priv, dt, CL_KM_OTHER, work,
                              n, 0u, d);

        if (eff == BM_CLUSTER_CPU) {
            double bo = 0.0;
            st = bm_cpu_cluster_logreg_fit(
                n, d, xb.contents, yb.contents,
                wib != nil ? wib.contents : NULL, (double)b_init, wob.contents,
                no_int ? NULL : &bo, params, info);
            if (st == BM_OK && b_out != NULL) {
                *b_out = (float)bo;
            }
            return st;
        }
        if (dt == BM_CLUSTER_F64) {
            return BM_ERR_UNSUPPORTED;
        }

        // L-BFGS driver backed by bm_gpu_cluster_logreg_grad using shared
        // staging buffers for W and grad_W so X, Y, W_init, W_out can all be
        // MTLStorageModePrivate under GPU/AUTO!
        id<MTLBuffer> w_stg =
            [ctx->dev newBufferWithLength:(w_bytes > 64u ? w_bytes : 64u)
                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> gw_stg =
            [ctx->dev newBufferWithLength:(w_bytes > 64u ? w_bytes : 64u)
                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> sc_stg =
            [ctx->dev newBufferWithLength:64u
                                  options:MTLResourceStorageModeShared];
        if (w_stg == nil || gw_stg == nil || sc_stg == nil) {
            return BM_ERR_MEMORY;
        }

        const size_t p_dim = (size_t)d + (no_int ? 0u : 1u);
        double *cur_p = (double *)calloc(p_dim, sizeof(double));
        double *cur_g = (double *)calloc(p_dim, sizeof(double));
        double *try_p = (double *)calloc(p_dim, sizeof(double));
        double *try_g = (double *)calloc(p_dim, sizeof(double));
        double *dir = (double *)calloc(p_dim, sizeof(double));
        double *q_vec = (double *)calloc(p_dim, sizeof(double));
        double *s_hist = (double *)calloc((size_t)m_hist * p_dim, sizeof(double));
        double *y_hist = (double *)calloc((size_t)m_hist * p_dim, sizeof(double));
        double *rho_h = (double *)calloc(m_hist, sizeof(double));
        double *alpha_h = (double *)calloc(m_hist, sizeof(double));
        if (!cur_p || !cur_g || !try_p || !try_g || !dir || !q_vec || !s_hist ||
            !y_hist || !rho_h || !alpha_h) {
            free(cur_p);
            free(cur_g);
            free(try_p);
            free(try_g);
            free(dir);
            free(q_vec);
            free(s_hist);
            free(y_hist);
            free(rho_h);
            free(alpha_h);
            return BM_ERR_MEMORY;
        }

        if (wib != nil) {
            if (is_buf_private(wib)) {
                pthread_mutex_lock(&ctx->lock);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLBlitCommandEncoder> blit =
                    cb != nil ? [cb blitCommandEncoder] : nil;
                if (cb == nil || blit == nil) {
                    st = BM_ERR_METAL;
                } else {
                    [blit copyFromBuffer:wib
                            sourceOffset:0
                                toBuffer:w_stg
                       destinationOffset:0
                                    size:w_bytes];
                    [blit endEncoding];
                    st = commit_and_wait_locked(ctx, cb, 0, NULL);
                }
                pthread_mutex_unlock(&ctx->lock);
            } else {
                memcpy(w_stg.contents, wib.contents, w_bytes);
            }
            if (st == BM_OK) {
                const float *wi = (const float *)w_stg.contents;
                for (uint32_t q = 0u; q < d; q++) {
                    cur_p[q] = (double)wi[q];
                }
            }
        }
        if (!no_int) {
            cur_p[d] = (double)b_init;
        }

        float *wf = (float *)w_stg.contents;
        const float *gwf = (const float *)gw_stg.contents;
        const float *scf = (const float *)sc_stg.contents;
        double total_gpu_ns = 0.0;
        double cur_loss = 0.0, cur_gb = 0.0;
        uint32_t evals = 0u;

        if (st == BM_OK) {
            for (uint32_t q = 0u; q < d; q++) {
                wf[q] = (float)cur_p[q];
            }
            bm_cluster_logreg_info gi = {0};
            st = bm_gpu_cluster_logreg_grad(
                ctx, n, d, x_ptr, y_ptr, (__bridge void *)w_stg,
                no_int ? 0.0f : (float)cur_p[d], (__bridge void *)gw_stg,
                (__bridge void *)sc_stg, params, info != NULL ? &gi : NULL);
            if (st == BM_OK) {
                cur_loss = (double)scf[0];
                cur_gb = (double)scf[1];
                for (uint32_t q = 0u; q < d; q++) {
                    cur_g[q] = (double)gwf[q];
                }
                if (!no_int) {
                    cur_g[d] = cur_gb;
                }
                total_gpu_ns += gi.gpu_ns;
                evals++;
            }
        }

        uint32_t h_cnt = 0u, h_head = 0u, iters_done = 0u;
        int converged = 0;
        double g_inf = 0.0;
        for (size_t q = 0u; q < p_dim; q++) {
            if (fabs(cur_g[q]) > g_inf) {
                g_inf = fabs(cur_g[q]);
            }
        }
        if (st == BM_OK && !fixed && g_inf <= tol) {
            converged = 1;
        }

        for (uint32_t it = 0u; st == BM_OK && !converged && it < max_iters;
             it++) {
            memcpy(q_vec, cur_g, p_dim * sizeof(double));
            for (uint32_t j = 0u; j < h_cnt; j++) {
                const uint32_t slot = (h_head + m_hist - 1u - j) % m_hist;
                const double *sk = s_hist + (size_t)slot * p_dim;
                const double *yk = y_hist + (size_t)slot * p_dim;
                double dsq = 0.0;
                for (size_t q = 0u; q < p_dim; q++) {
                    dsq = fma(sk[q], q_vec[q], dsq);
                }
                const double a = rho_h[slot] * dsq;
                alpha_h[j] = a;
                for (size_t q = 0u; q < p_dim; q++) {
                    q_vec[q] = fma(-a, yk[q], q_vec[q]);
                }
            }
            double gamma = 1.0;
            if (h_cnt > 0u) {
                const uint32_t last = (h_head + m_hist - 1u) % m_hist;
                const double *sk = s_hist + (size_t)last * p_dim;
                const double *yk = y_hist + (size_t)last * p_dim;
                double sy = 0.0, yy = 0.0;
                for (size_t q = 0u; q < p_dim; q++) {
                    sy = fma(sk[q], yk[q], sy);
                    yy = fma(yk[q], yk[q], yy);
                }
                if (yy > 1e-30 && sy > 0.0) {
                    gamma = sy / yy;
                }
            }
            for (size_t q = 0u; q < p_dim; q++) {
                dir[q] = gamma * q_vec[q];
            }
            for (uint32_t j = h_cnt; j > 0u; j--) {
                const uint32_t idx = j - 1u;
                const uint32_t slot = (h_head + m_hist - 1u - idx) % m_hist;
                const double *sk = s_hist + (size_t)slot * p_dim;
                const double *yk = y_hist + (size_t)slot * p_dim;
                double dyr = 0.0;
                for (size_t q = 0u; q < p_dim; q++) {
                    dyr = fma(yk[q], dir[q], dyr);
                }
                const double sc_k = alpha_h[idx] - rho_h[slot] * dyr;
                for (size_t q = 0u; q < p_dim; q++) {
                    dir[q] = fma(sc_k, sk[q], dir[q]);
                }
            }
            double dg = 0.0;
            for (size_t q = 0u; q < p_dim; q++) {
                dir[q] = -dir[q];
                dg = fma(dir[q], cur_g[q], dg);
            }
            if (!(dg < 0.0)) {
                h_cnt = 0u;
                dg = 0.0;
                for (size_t q = 0u; q < p_dim; q++) {
                    dir[q] = -cur_g[q];
                    dg = fma(dir[q], cur_g[q], dg);
                }
            }

            double step = (h_cnt == 0u && g_inf > 1.0) ? (1.0 / g_inf) : 1.0;
            double try_loss = cur_loss, try_gb = cur_gb;
            int accepted = 0;
            for (int ls = 0; ls < 24; ls++) {
                for (size_t q = 0u; q < p_dim; q++) {
                    try_p[q] = cur_p[q] + step * dir[q];
                }
                for (uint32_t q = 0u; q < d; q++) {
                    wf[q] = (float)try_p[q];
                }
                bm_cluster_logreg_info gi = {0};
                st = bm_gpu_cluster_logreg_grad(
                    ctx, n, d, x_ptr, y_ptr, (__bridge void *)w_stg,
                    no_int ? 0.0f : (float)try_p[d], (__bridge void *)gw_stg,
                    (__bridge void *)sc_stg, params, info != NULL ? &gi : NULL);
                if (st != BM_OK) {
                    break;
                }
                total_gpu_ns += gi.gpu_ns;
                try_loss = (double)scf[0];
                try_gb = (double)scf[1];
                for (uint32_t q = 0u; q < d; q++) {
                    try_g[q] = (double)gwf[q];
                }
                if (!no_int) {
                    try_g[d] = try_gb;
                }
                evals++;
                if (isfinite(try_loss) &&
                    try_loss <= cur_loss + 1e-4 * step * dg) {
                    accepted = 1;
                    break;
                }
                step *= 0.5;
            }
            if (st != BM_OK) {
                break;
            }
            iters_done = it + 1u;
            if (!accepted) {
                break;
            }

            double sy = 0.0;
            double *sk = s_hist + (size_t)h_head * p_dim;
            double *yk = y_hist + (size_t)h_head * p_dim;
            for (size_t q = 0u; q < p_dim; q++) {
                sk[q] = try_p[q] - cur_p[q];
                yk[q] = try_g[q] - cur_g[q];
                sy = fma(sk[q], yk[q], sy);
            }
            if (sy > 1e-18) {
                rho_h[h_head] = 1.0 / sy;
                h_head = (h_head + 1u) % m_hist;
                if (h_cnt < m_hist) {
                    h_cnt++;
                }
            }
            memcpy(cur_p, try_p, p_dim * sizeof(double));
            memcpy(cur_g, try_g, p_dim * sizeof(double));
            cur_loss = try_loss;
            cur_gb = try_gb;
            g_inf = 0.0;
            for (size_t q = 0u; q < p_dim; q++) {
                if (fabs(cur_g[q]) > g_inf) {
                    g_inf = fabs(cur_g[q]);
                }
            }
            if (!fixed && g_inf <= tol) {
                converged = 1;
                break;
            }
        }

        if (st == BM_OK) {
            for (uint32_t q = 0u; q < d; q++) {
                wf[q] = (float)cur_p[q];
            }
            if (is_buf_private(wob)) {
                pthread_mutex_lock(&ctx->lock);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLBlitCommandEncoder> blit =
                    cb != nil ? [cb blitCommandEncoder] : nil;
                if (cb == nil || blit == nil) {
                    st = BM_ERR_METAL;
                } else {
                    [blit copyFromBuffer:w_stg
                            sourceOffset:0
                                toBuffer:wob
                       destinationOffset:0
                                    size:w_bytes];
                    [blit endEncoding];
                    st = commit_and_wait_locked(ctx, cb, 0, NULL);
                }
                pthread_mutex_unlock(&ctx->lock);
            } else {
                memcpy(wob.contents, wf, w_bytes);
            }
        }

        if (st == BM_OK) {
            if (b_out != NULL) {
                *b_out = no_int ? 0.0f : (float)cur_p[d];
            }
            if (info != NULL) {
                memset(info, 0, sizeof *info);
                info->iters = iters_done;
                info->evals = evals;
                info->loss = cur_loss;
                info->grad_b = cur_gb;
                info->grad_norm_inf = g_inf;
                info->converged = converged;
                info->gpu_ns = total_gpu_ns;
            }
        }

        free(cur_p);
        free(cur_g);
        free(try_p);
        free(try_g);
        free(dir);
        free(q_vec);
        free(s_hist);
        free(y_hist);
        free(rho_h);
        free(alpha_h);
        return st;
    }
}
