// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/solver.h>
#include <baremetal/timing.h>

// Hidden CPU helpers defined in src/cpu_solver.c.
typedef struct bm_cpu_solver_view {
    uint32_t n;
    uint32_t full_nnz;
    uint32_t eff_block_size;
    uint32_t n_blocks;
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const double *val_f64;
    const float *val_f32;
    const double *m_inv_f64;
    const float *m_inv_f32;
    const double *blk_inv_f64;
    const float *blk_inv_f32;
} bm_cpu_solver_view;

__attribute__((visibility("hidden"))) void
bm_cpu_solver_get_view(const bm_cpu_solver *plan, bm_cpu_solver_view *out);

__attribute__((visibility("hidden"))) void bm_cpu_solver_hetero_step_f64(
    const bm_cpu_solver *plan, const double *b, double *x, double *r_buf,
    const float *dx_32, double scale, int do_update, int x_is_zero,
    double stop_tol, float *rhs_32, double *rnorm_out, double *bnorm_out);

__attribute__((visibility("hidden"))) void
bm_cpu_solver_true_res_f32(const bm_cpu_solver *plan, const float *b,
                           const float *x, double *rnorm_out,
                           double *bnorm_out);

#define SOLVER_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define SOLVER_GPU_NTG 256u
#define SOLVER_GPU_TG_SIZE 256u
#define SOLVER_GPU_LONG_MIN 513u
#define SOLVER_GPU_LONG_CHUNK 1024u
#define SOLVER_GPU_DEFAULT_BATCH_K 32u
#define SOLVER_AUTO_CPU_MAX_N 4096u
#define SOLVER_AUTO_CPU_MAX_NNZ 65536u
#define SOLVER_AUTO_F64_CPU_MAX_N 16384u
#define SOLVER_AUTO_F64_CPU_MAX_NNZ 200000u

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

static inline int check_buf_range(id<MTLBuffer> buf, size_t off, size_t need,
                                  size_t align)
{
    if (buf == nil || (off % align) != 0u) {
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

static inline size_t solver_elem_bytes(bm_solver_dtype dt)
{
    return dt == BM_SOLVER_F64 ? sizeof(double) : sizeof(float);
}

// ---------------------------------------------------------------------------
// Shared Host / MSL Parameter & State Structs
// ---------------------------------------------------------------------------

typedef struct gpu_solver_params {
    uint32_t n;
    uint32_t nnz;
    uint32_t precond_kind; // 0 = none, 1 = jacobi, 2 = block_jacobi
    uint32_t block_size;   // 1, 2, or 4
    uint32_t n_blocks;
    uint32_t ntg;
    uint32_t has_long;
    uint32_t max_iters;
    float rtol;
    float atol;
    uint32_t m;     // GMRES restart m
    uint32_t cur_j; // GMRES Arnoldi step j
    uint32_t v_stride;
    uint32_t n_long;
    uint32_t n_chunks;
    uint32_t pad0;
    uint32_t x_aligned16;
    uint32_t pad1;
    uint32_t pad2;
    uint32_t pad3;
} gpu_solver_params;

typedef struct gpu_long_chunk {
    uint32_t nz_start;
    uint32_t nz_end;
} gpu_long_chunk;

typedef struct gpu_long_row {
    uint32_t row;
    uint32_t c_start;
    uint32_t c_count;
} gpu_long_row;

typedef struct gpu_solver_state {
    float alpha;
    float beta;
    float omega;
    float tol;
    float denom;
    float inv_h_next;
    float rz_old_hi;
    float rz_old_lo;
    float rho_old_hi;
    float rho_old_lo;
    float rnorm2_hi;
    float rnorm2_lo;
    float bnorm2_hi;
    float bnorm2_lo;
    uint32_t iters;
    uint32_t converged; // 0 = running, 1 = converged, 2 = breakdown
    uint32_t half_conv;
    uint32_t cycle_done;
    uint32_t cycle_k;
    uint32_t first_cycle;
    uint32_t reorth;
    float wn2_hi;
    float wn2_lo;
    uint32_t pad[9];
} gpu_solver_state; // 128 bytes

// ---------------------------------------------------------------------------
// Metal Shading Language Kernels (MTLMathModeSafe, 48-bit Compensated Dots)
// ---------------------------------------------------------------------------

static const char solver_msl_part1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "struct SolverP {\n"
    "    uint n, nnz, precond_kind, block_size, n_blocks, ntg, has_long, max_iters;\n"
    "    float rtol, atol;\n"
    "    uint m, cur_j, v_stride, n_long, n_chunks, pad0;\n"
    "    uint x_aligned16, pad1, pad2, pad3;\n"
    "};\n"
    "struct LongChunk { uint nz_start, nz_end; };\n"
    "struct LongRow { uint row, c_start, c_count; };\n"
    "struct SolverState {\n"
    "    float alpha, beta, omega, tol, denom, inv_h_next;\n"
    "    float rz_old_hi, rz_old_lo, rho_old_hi, rho_old_lo;\n"
    "    float rnorm2_hi, rnorm2_lo, bnorm2_hi, bnorm2_lo;\n"
    "    uint iters, converged, half_conv, cycle_done, cycle_k, first_cycle;\n"
    "    uint reorth;\n"
    "    float wn2_hi, wn2_lo;\n"
    "    uint pad[9];\n"
    "};\n"
    "\n"
    "// 48-bit compensated double-float (hi, lo) arithmetic under MTLMathModeSafe.\n"
    "static inline float2 two_sum(float a, float b) {\n"
    "    float s = a + b;\n"
    "    float v = s - a;\n"
    "    float e = (a - (s - v)) + (b - v);\n"
    "    return float2(s, e);\n"
    "}\n"
    "static inline float2 ds_add(float2 a, float2 b) {\n"
    "    float2 s = two_sum(a.x, b.x);\n"
    "    float e = s.y + a.y + b.y;\n"
    "    return two_sum(s.x, e);\n"
    "}\n"
    "static inline float2 ds_add_f(float2 a, float b) {\n"
    "    float2 s = two_sum(a.x, b);\n"
    "    return two_sum(s.x, s.y + a.y);\n"
    "}\n"
    "static inline float2 ds_simd_sum(float2 x) {\n"
    "    for (ushort off = 16u; off > 0u; off >>= 1u) {\n"
    "        float2 o = float2(simd_shuffle_down(x.x, off),\n"
    "                          simd_shuffle_down(x.y, off));\n"
    "        x = ds_add(x, o);\n"
    "    }\n"
    "    return x;\n"
    "}\n"
    "static inline float2 ds_tg_sum(float2 x, threadgroup float2 *smem, uint lid) {\n"
    "    uint sg_id = lid >> 5u;\n"
    "    uint sg_tid = lid & 31u;\n"
    "    x = ds_simd_sum(x);\n"
    "    if (sg_tid == 0u) smem[sg_id] = x;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_id == 0u) {\n"
    "        float2 v = (sg_tid < 8u) ? smem[sg_tid] : float2(0.0f);\n"
    "        v = ds_simd_sum(v);\n"
    "        if (sg_tid == 0u) smem[0] = v;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float2 res = smem[0];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return res;\n"
    "}\n"
    "static inline float2 ds_reduce_parts(device const float2 *parts, uint cnt,\n"
    "                                     threadgroup float2 *smem, uint lid) {\n"
    "    float2 acc = float2(0.0f);\n"
    "    for (uint i = lid; i < cnt; i += 256u) acc = ds_add(acc, parts[i]);\n"
    "    return ds_tg_sum(acc, smem, lid);\n"
    "}\n"
    "static inline float ds_val(float2 a) { return a.x + a.y; }\n"
    "\n"
    "// Long-row (len > 512) 2-pass CSR SpMV helper for power-law matrices.\n"
    "kernel void spmv_long_chunk(\n"
    "    device const uint *col_idx [[buffer(0)]],\n"
    "    device const float *values [[buffer(1)]],\n"
    "    device const float *x [[buffer(2)]],\n"
    "    device const LongChunk *chunks [[buffer(3)]],\n"
    "    device float2 *chunk_out [[buffer(4)]],\n"
    "    device const SolverState *st [[buffer(5)]],\n"
    "    constant SolverP &p [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u || st->cycle_done != 0u || tgid >= p.n_chunks) return;\n"
    "    LongChunk ch = chunks[tgid];\n"
    "    float2 acc = float2(0.0f);\n"
    "    for (uint k = ch.nz_start + lid; k < ch.nz_end; k += 256u) {\n"
    "        acc = ds_add_f(acc, values[k] * x[col_idx[k]]);\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 tot = ds_tg_sum(acc, smem, lid);\n"
    "    if (lid == 0u) chunk_out[tgid] = tot;\n"
    "}\n"
    "\n"
    "kernel void spmv_long_reduce(\n"
    "    device const LongRow *lrows [[buffer(0)]],\n"
    "    device const float2 *chunk_out [[buffer(1)]],\n"
    "    device float *y [[buffer(2)]],\n"
    "    device const SolverState *st [[buffer(3)]],\n"
    "    constant SolverP &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u || st->cycle_done != 0u || tgid >= p.n_long) return;\n"
    "    LongRow lr = lrows[tgid];\n"
    "    float2 acc = float2(0.0f);\n"
    "    for (uint i = lid; i < lr.c_count; i += 256u) {\n"
    "        acc = ds_add(acc, chunk_out[lr.c_start + i]);\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 tot = ds_tg_sum(acc, smem, lid);\n"
    "    if (lid == 0u) y[lr.row] = ds_val(tot);\n"
    "}\n"
    "\n"
    "// General CSR SpMV helper for one row (returns sum of values[k]*x[col[k]]).\n"
    "static inline float csr_row_dot(device const uint *col_idx,\n"
    "                                device const float *values,\n"
    "                                device const float *x,\n"
    "                                uint ks, uint ke) {\n"
    "    float acc0 = 0.0f, acc1 = 0.0f;\n"
    "    uint k = ks;\n"
    "    for (; k + 4u <= ke; k += 4u) {\n"
    "        acc0 = fma(values[k], x[col_idx[k]], acc0);\n"
    "        acc1 = fma(values[k + 1u], x[col_idx[k + 1u]], acc1);\n"
    "        acc0 = fma(values[k + 2u], x[col_idx[k + 2u]], acc0);\n"
    "        acc1 = fma(values[k + 3u], x[col_idx[k + 3u]], acc1);\n"
    "    }\n"
    "    float sum = acc0 + acc1;\n"
    "    for (; k < ke; k++) sum = fma(values[k], x[col_idx[k]], sum);\n"
    "    return sum;\n"
    "}\n"
    "\n"
    "// Preconditioner helper: apply M_inv to a scalar element or block.\n"
    "static inline void apply_precond_block(\n"
    "    device const float *m_inv, device const float *blk_inv,\n"
    "    uint kind, uint bs, uint i, thread float *rv, thread float *zv) {\n"
    "    if (kind == 0u) {\n"
    "        for (uint l = 0u; l < bs; l++) zv[l] = rv[l];\n"
    "    } else if (kind == 1u) {\n"
    "        for (uint l = 0u; l < bs; l++) zv[l] = m_inv[i + l] * rv[l];\n"
    "    } else {\n"
    "        device const float *bp = blk_inv + (ulong)(i / bs) * (bs * bs);\n"
    "        for (uint lr = 0u; lr < bs; lr++) {\n"
    "            float s = 0.0f;\n"
    "            for (uint lc = 0u; lc < bs; lc++) s = fma(bp[lr * bs + lc], rv[lc], s);\n"
    "            zv[lr] = s;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// PCG Kernels (3-dispatch folded-reduction batched single-CB loop)\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "// Zero state & compute initial true residual r = b - A*x (1T/row), rnorm2, bnorm2.\n"
    "kernel void pcg_init_res(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device const float *values [[buffer(2)]],\n"
    "    device const float *b [[buffer(3)]],\n"
    "    device const float *x [[buffer(4)]],\n"
    "    device float *r [[buffer(5)]],\n"
    "    device const float *q_long [[buffer(6)]],\n"
    "    device float2 *p_rn [[buffer(7)]],\n"
    "    device float2 *p_bn [[buffer(8)]],\n"
    "    constant SolverP &p [[buffer(9)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    float2 rn2 = float2(0.0f), bn2 = float2(0.0f);\n"
    "    for (uint row = gid; row < p.n; row += gsz) {\n"
    "        float bi = b[row];\n"
    "        float ri;\n"
    "        if (p.pad2 != 0u) {\n"
    "            ri = bi;\n"
    "        } else {\n"
    "            uint ks = row_ptr[row], ke = row_ptr[row + 1u];\n"
    "            float ax = (p.has_long && (ke - ks) >= 513u)\n"
    "                           ? q_long[row]\n"
    "                           : csr_row_dot(col_idx, values, x, ks, ke);\n"
    "            ri = bi - ax;\n"
    "        }\n"
    "        r[row] = ri;\n"
    "        rn2 = ds_add_f(rn2, ri * ri);\n"
    "        bn2 = ds_add_f(bn2, bi * bi);\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 tr = ds_tg_sum(rn2, smem, lid);\n"
    "    float2 tb = ds_tg_sum(bn2, smem, lid);\n"
    "    if (lid == 0u) { p_rn[tgid] = tr; p_bn[tgid] = tb; }\n"
    "}\n"
    "\n"
    "// Apply preconditioner z = M_inv * r, p = z, reduce rz0, finalize init state.\n"
    "kernel void pcg_init_precond(\n"
    "    device const float *r [[buffer(0)]],\n"
    "    device const float *m_inv [[buffer(1)]],\n"
    "    device const float *blk_inv [[buffer(2)]],\n"
    "    device float *z [[buffer(3)]],\n"
    "    device float *pv [[buffer(4)]],\n"
    "    device const float2 *p_rn [[buffer(5)]],\n"
    "    device const float2 *p_bn [[buffer(6)]],\n"
    "    device float2 *p_rz [[buffer(7)]],\n"
    "    device SolverState *st [[buffer(8)]],\n"
    "    constant SolverP &p [[buffer(9)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 rn2 = ds_reduce_parts(p_rn, p.ntg, smem, lid);\n"
    "    float2 bn2 = ds_reduce_parts(p_bn, p.ntg, smem, lid);\n"
    "    float rn = sqrt(max(0.0f, ds_val(rn2)));\n"
    "    float bn = sqrt(max(0.0f, ds_val(bn2)));\n"
    "    float denom = (bn > 0.0f) ? bn : ((rn > 0.0f) ? rn : 1.0f);\n"
    "    float tol = fma(p.rtol, denom, p.atol);\n"
    "    if (tgid == 0u && lid == 0u) {\n"
    "        st->denom = denom;\n"
    "        st->tol = tol;\n"
    "        st->rnorm2_hi = rn2.x; st->rnorm2_lo = rn2.y;\n"
    "        st->bnorm2_hi = bn2.x; st->bnorm2_lo = bn2.y;\n"
    "        st->iters = 0u;\n"
    "        st->cycle_done = 0u;\n"
    "        st->half_conv = 0u;\n"
    "        if (!isfinite(rn) || !isfinite(bn)) {\n"
    "            st->converged = 2u;\n"
    "        } else if (rn <= tol) {\n"
    "            st->converged = 1u;\n"
    "        } else if (p.nnz == 0u) {\n"
    "            st->converged = 2u;\n"
    "        } else {\n"
    "            st->converged = 0u;\n"
    "        }\n"
    "    }\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    float2 rz = float2(0.0f);\n"
    "    if (p.precond_kind == 2u && p.block_size > 1u) {\n"
    "        const uint bs = p.block_size;\n"
    "        for (uint b = gid; b < p.n_blocks; b += gsz) {\n"
    "            uint base = b * bs;\n"
    "            float rv[4], zv[4];\n"
    "            for (uint l = 0u; l < bs; l++) rv[l] = r[base + l];\n"
    "            apply_precond_block(m_inv, blk_inv, 2u, bs, base, rv, zv);\n"
    "            for (uint l = 0u; l < bs; l++) {\n"
    "                z[base + l] = zv[l]; pv[base + l] = zv[l];\n"
    "                rz = ds_add_f(rz, rv[l] * zv[l]);\n"
    "            }\n"
    "        }\n"
    "        uint tail0 = p.n_blocks * bs;\n"
    "        for (uint i = tail0 + gid; i < p.n; i += gsz) {\n"
    "            float ri = r[i]; float zi = m_inv[i] * ri;\n"
    "            z[i] = zi; pv[i] = zi; rz = ds_add_f(rz, ri * zi);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = gid; i < p.n; i += gsz) {\n"
    "            float ri = r[i];\n"
    "            float zi = (p.precond_kind == 1u) ? (m_inv[i] * ri) : ri;\n"
    "            z[i] = zi; pv[i] = zi; rz = ds_add_f(rz, ri * zi);\n"
    "        }\n"
    "    }\n"
    "    float2 trz = ds_tg_sum(rz, smem, lid);\n"
    "    if (lid == 0u) p_rz[tgid] = trz;\n"
    "}\n"
    "\n"
    "// Finalize rz_old from p_rz (1 TG) after pcg_init_precond.\n"
    "kernel void pcg_init_rz(\n"
    "    device const float2 *p_rz [[buffer(0)]],\n"
    "    device SolverState *st [[buffer(1)]],\n"
    "    constant SolverP &p [[buffer(2)]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 rz = ds_reduce_parts(p_rz, p.ntg, smem, lid);\n"
    "    if (lid == 0u) {\n"
    "        st->rz_old_hi = rz.x; st->rz_old_lo = rz.y;\n"
    "        float v = ds_val(rz);\n"
    "        if (st->converged == 0u && (!isfinite(v) || fabs(v) <= 1e-36f)) {\n"
    "            st->converged = 2u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// PCG Dispatch 1 (1T/row): q = A * p fused with pq = dot(p, q).\n"
    "kernel void pcg_spmv_dot_1t(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device const float *values [[buffer(2)]],\n"
    "    device const float *pv [[buffer(3)]],\n"
    "    device float *qv [[buffer(4)]],\n"
    "    device float2 *p_pq [[buffer(5)]],\n"
    "    device const SolverState *st [[buffer(6)]],\n"
    "    constant SolverP &p [[buffer(7)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u) return;\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    float2 pq = float2(0.0f);\n"
    "    for (uint row = gid; row < p.n; row += gsz) {\n"
    "        uint ks = row_ptr[row], ke = row_ptr[row + 1u];\n"
    "        float qr = (p.has_long && (ke - ks) >= 513u)\n"
    "                       ? qv[row]\n"
    "                       : csr_row_dot(col_idx, values, pv, ks, ke);\n"
    "        if (!(p.has_long && (ke - ks) >= 513u)) qv[row] = qr;\n"
    "        pq = ds_add_f(pq, pv[row] * qr);\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 tot = ds_tg_sum(pq, smem, lid);\n"
    "    if (lid == 0u) p_pq[tgid] = tot;\n"
    "}\n"
    "\n"
    "// PCG Dispatch 1 (sub8: 8 threads/row for medium-degree 27-pt stencils).\n"
    "kernel void pcg_spmv_dot_sub8(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device const float *values [[buffer(2)]],\n"
    "    device const float *pv [[buffer(3)]],\n"
    "    device float *qv [[buffer(4)]],\n"
    "    device float2 *p_pq [[buffer(5)]],\n"
    "    device const SolverState *st [[buffer(6)]],\n"
    "    constant SolverP &p [[buffer(7)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u) return;\n"
    "    const uint sub_id = (tgid * 256u + lid) >> 3u;\n"
    "    const uint sub_tid = lid & 7u;\n"
    "    const uint sub_grid = p.ntg * 32u;\n"
    "    float2 pq = float2(0.0f);\n"
    "    for (uint row = sub_id; row < p.n; row += sub_grid) {\n"
    "        uint ks = row_ptr[row], ke = row_ptr[row + 1u];\n"
    "        float qr;\n"
    "        if (p.has_long && (ke - ks) >= 513u) {\n"
    "            qr = (sub_tid == 0u) ? qv[row] : 0.0f;\n"
    "        } else {\n"
    "            float s = 0.0f;\n"
    "            for (uint k = ks + sub_tid; k < ke; k += 8u) {\n"
    "                s = fma(values[k], pv[col_idx[k]], s);\n"
    "            }\n"
    "            s += simd_shuffle_down(s, 4u);\n"
    "            s += simd_shuffle_down(s, 2u);\n"
    "            s += simd_shuffle_down(s, 1u);\n"
    "            qr = s;\n"
    "            if (sub_tid == 0u) qv[row] = qr;\n"
    "        }\n"
    "        if (sub_tid == 0u) pq = ds_add_f(pq, pv[row] * qr);\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 tot = ds_tg_sum(pq, smem, lid);\n"
    "    if (lid == 0u) p_pq[tgid] = tot;\n"
    "}\n"
    "\n"
    "// PCG Dispatch 2: folded alpha finalize + 4-way fused (x, r, z, rz_new, rnorm2).\n"
    "// Strictly disjoint inputs (st_in, p_pq) and outputs (st_out, p_rz, p_rn).\n"
    "kernel void pcg_vec_update(\n"
    "    device float *x [[buffer(0)]],\n"
    "    device const float *pv [[buffer(1)]],\n"
    "    device float *r [[buffer(2)]],\n"
    "    device const float *qv [[buffer(3)]],\n"
    "    device const float *m_inv [[buffer(4)]],\n"
    "    device const float *blk_inv [[buffer(5)]],\n"
    "    device float *z [[buffer(6)]],\n"
    "    device const float2 *p_pq [[buffer(7)]],\n"
    "    device float2 *p_rz [[buffer(8)]],\n"
    "    device float2 *p_rn [[buffer(9)]],\n"
    "    device const SolverState *st_in [[buffer(10)]],\n"
    "    device SolverState *st_out [[buffer(11)]],\n"
    "    constant SolverP &p [[buffer(12)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st_in->converged != 0u) {\n"
    "        if (tgid == 0u && lid == 0u) *st_out = *st_in;\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 pq2 = ds_reduce_parts(p_pq, p.ntg, smem, lid);\n"
    "    float pq = ds_val(pq2);\n"
    "    float rz_old = st_in->rz_old_hi + st_in->rz_old_lo;\n"
    "    float alpha = (isfinite(pq) && pq > 1e-36f) ? (rz_old / pq) : 0.0f;\n"
    "    if (!isfinite(pq) || pq <= 1e-36f || !isfinite(alpha)) {\n"
    "        if (tgid == 0u && lid == 0u) {\n"
    "            SolverState s = *st_in;\n"
    "            s.converged = 2u;\n"
    "            *st_out = s;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (tgid == 0u && lid == 0u) {\n"
    "        SolverState s = *st_in;\n"
    "        s.alpha = alpha;\n"
    "        *st_out = s;\n"
    "    }\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    float2 rz = float2(0.0f), rn = float2(0.0f);\n"
    "    if (p.precond_kind == 2u && p.block_size > 1u) {\n"
    "        const uint bs = p.block_size;\n"
    "        for (uint b = gid; b < p.n_blocks; b += gsz) {\n"
    "            uint base = b * bs;\n"
    "            float rv[4], zv[4];\n"
    "            for (uint l = 0u; l < bs; l++) {\n"
    "                x[base + l] = fma(alpha, pv[base + l], x[base + l]);\n"
    "                float ri = fma(-alpha, qv[base + l], r[base + l]);\n"
    "                r[base + l] = ri; rv[l] = ri;\n"
    "                rn = ds_add_f(rn, ri * ri);\n"
    "            }\n"
    "            apply_precond_block(m_inv, blk_inv, 2u, bs, base, rv, zv);\n"
    "            for (uint l = 0u; l < bs; l++) {\n"
    "                z[base + l] = zv[l];\n"
    "                rz = ds_add_f(rz, rv[l] * zv[l]);\n"
    "            }\n"
    "        }\n"
    "        uint tail0 = p.n_blocks * bs;\n"
    "        for (uint i = tail0 + gid; i < p.n; i += gsz) {\n"
    "            x[i] = fma(alpha, pv[i], x[i]);\n"
    "            float ri = fma(-alpha, qv[i], r[i]);\n"
    "            float zi = m_inv[i] * ri;\n"
    "            r[i] = ri; z[i] = zi;\n"
    "            rz = ds_add_f(rz, ri * zi); rn = ds_add_f(rn, ri * ri);\n"
    "        }\n"
    "    } else if (p.x_aligned16 != 0u) {\n"
    "        const uint n4 = p.n >> 2u;\n"
    "        device float4 *x4 = (device float4 *)x;\n"
    "        device const float4 *p4 = (device const float4 *)pv;\n"
    "        device float4 *r4 = (device float4 *)r;\n"
    "        device const float4 *q4 = (device const float4 *)qv;\n"
    "        device const float4 *m4 = (device const float4 *)m_inv;\n"
    "        device float4 *z4 = (device float4 *)z;\n"
    "        const float4 va = float4(alpha);\n"
    "        for (uint i = gid; i < n4; i += gsz) {\n"
    "            x4[i] = fma(va, p4[i], x4[i]);\n"
    "            float4 rv = fma(-va, q4[i], r4[i]);\n"
    "            float4 zv = (p.precond_kind == 1u) ? (m4[i] * rv) : rv;\n"
    "            r4[i] = rv; z4[i] = zv;\n"
    "            float4 pr = rv * zv;\n"
    "            float4 rr = rv * rv;\n"
    "            rz = ds_add_f(rz, (pr.x + pr.y) + (pr.z + pr.w));\n"
    "            rn = ds_add_f(rn, (rr.x + rr.y) + (rr.z + rr.w));\n"
    "        }\n"
    "        for (uint i = (n4 << 2u) + gid; i < p.n; i += gsz) {\n"
    "            x[i] = fma(alpha, pv[i], x[i]);\n"
    "            float ri = fma(-alpha, qv[i], r[i]);\n"
    "            float zi = (p.precond_kind == 1u) ? (m_inv[i] * ri) : ri;\n"
    "            r[i] = ri; z[i] = zi;\n"
    "            rz = ds_add_f(rz, ri * zi); rn = ds_add_f(rn, ri * ri);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = gid; i < p.n; i += gsz) {\n"
    "            x[i] = fma(alpha, pv[i], x[i]);\n"
    "            float ri = fma(-alpha, qv[i], r[i]);\n"
    "            float zi = (p.precond_kind == 1u) ? (m_inv[i] * ri) : ri;\n"
    "            r[i] = ri; z[i] = zi;\n"
    "            rz = ds_add_f(rz, ri * zi); rn = ds_add_f(rn, ri * ri);\n"
    "        }\n"
    "    }\n"
    "    float2 trz = ds_tg_sum(rz, smem, lid);\n"
    "    float2 trn = ds_tg_sum(rn, smem, lid);\n"
    "    if (lid == 0u) { p_rz[tgid] = trz; p_rn[tgid] = trn; }\n"
    "}\n"
    "\n"
    "// PCG Dispatch 3: folded beta/convergence finalize + p = z + beta * p.\n"
    "// Strictly disjoint state: reads st_in (const), writes st_out.\n"
    "kernel void pcg_p_update(\n"
    "    device const float *z [[buffer(0)]],\n"
    "    device float *pv [[buffer(1)]],\n"
    "    device const float2 *p_rz [[buffer(2)]],\n"
    "    device const float2 *p_rn [[buffer(3)]],\n"
    "    device const SolverState *st_in [[buffer(4)]],\n"
    "    device SolverState *st_out [[buffer(5)]],\n"
    "    constant SolverP &p [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st_in->converged != 0u) {\n"
    "        if (tgid == 0u && lid == 0u) *st_out = *st_in;\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 rz_new2 = ds_reduce_parts(p_rz, p.ntg, smem, lid);\n"
    "    float2 rn2 = ds_reduce_parts(p_rn, p.ntg, smem, lid);\n"
    "    float rz_new = ds_val(rz_new2);\n"
    "    float rn = sqrt(max(0.0f, ds_val(rn2)));\n"
    "    float rz_old = st_in->rz_old_hi + st_in->rz_old_lo;\n"
    "    uint next_it = st_in->iters + 1u;\n"
    "    uint done = 0u;\n"
    "    if (!isfinite(rn) || !isfinite(rz_new)) {\n"
    "        done = 2u;\n"
    "    } else if (rn <= st_in->tol) {\n"
    "        done = 1u;\n"
    "    } else if (next_it >= p.max_iters || fabs(rz_old) <= 1e-36f || fabs(rz_new) <= 1e-36f) {\n"
    "        done = 2u;\n"
    "    }\n"
    "    float beta = (done == 0u) ? (rz_new / rz_old) : 0.0f;\n"
    "    if (done == 0u && !isfinite(beta)) done = 2u;\n"
    "    if (tgid == 0u && lid == 0u) {\n"
    "        SolverState s = *st_in;\n"
    "        s.iters = next_it;\n"
    "        s.rnorm2_hi = rn2.x; s.rnorm2_lo = rn2.y;\n"
    "        s.rz_old_hi = rz_new2.x; s.rz_old_lo = rz_new2.y;\n"
    "        s.beta = beta;\n"
    "        if (done != 0u) s.converged = done;\n"
    "        *st_out = s;\n"
    "    }\n"
    "    if (done != 0u) return;\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    const uint n4 = p.n >> 2u;\n"
    "    device const float4 *z4 = (device const float4 *)z;\n"
    "    device float4 *p4 = (device float4 *)pv;\n"
    "    const float4 vb = float4(beta);\n"
    "    for (uint i = gid; i < n4; i += gsz) p4[i] = fma(vb, p4[i], z4[i]);\n"
    "    for (uint i = (n4 << 2u) + gid; i < p.n; i += gsz) pv[i] = fma(beta, pv[i], z[i]);\n"
    "}\n";

static const char solver_msl_part2[] =
    "// -----------------------------------------------------------------------\n"
    "// BiCGSTAB Kernels (5-dispatch folded-reduction batched single-CB loop)\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void bicg_init_precond(\n"
    "    device const float *r [[buffer(0)]],\n"
    "    device const float *m_inv [[buffer(1)]],\n"
    "    device const float *blk_inv [[buffer(2)]],\n"
    "    device float *r_hat [[buffer(3)]],\n"
    "    device float *pv [[buffer(4)]],\n"
    "    device float *p_hat [[buffer(5)]],\n"
    "    device const float2 *p_rn [[buffer(6)]],\n"
    "    device const float2 *p_bn [[buffer(7)]],\n"
    "    device SolverState *st [[buffer(8)]],\n"
    "    constant SolverP &p [[buffer(9)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 rn2 = ds_reduce_parts(p_rn, p.ntg, smem, lid);\n"
    "    float2 bn2 = ds_reduce_parts(p_bn, p.ntg, smem, lid);\n"
    "    float rn = sqrt(max(0.0f, ds_val(rn2)));\n"
    "    float bn = sqrt(max(0.0f, ds_val(bn2)));\n"
    "    float denom = (bn > 0.0f) ? bn : ((rn > 0.0f) ? rn : 1.0f);\n"
    "    float tol = fma(p.rtol, denom, p.atol);\n"
    "    if (tgid == 0u && lid == 0u) {\n"
    "        st->denom = denom; st->tol = tol;\n"
    "        st->rnorm2_hi = rn2.x; st->rnorm2_lo = rn2.y;\n"
    "        st->bnorm2_hi = bn2.x; st->bnorm2_lo = bn2.y;\n"
    "        st->rho_old_hi = rn2.x; st->rho_old_lo = rn2.y;\n"
    "        st->iters = 0u; st->half_conv = 0u; st->cycle_done = 0u;\n"
    "        if (!isfinite(rn) || !isfinite(bn)) st->converged = 2u;\n"
    "        else if (rn <= tol) st->converged = 1u;\n"
    "        else if (p.nnz == 0u || ds_val(rn2) <= 1e-36f) st->converged = 2u;\n"
    "        else st->converged = 0u;\n"
    "    }\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    if (p.precond_kind == 2u && p.block_size > 1u) {\n"
    "        const uint bs = p.block_size;\n"
    "        for (uint b = gid; b < p.n_blocks; b += gsz) {\n"
    "            uint base = b * bs;\n"
    "            float rv[4], zv[4];\n"
    "            for (uint l = 0u; l < bs; l++) {\n"
    "                float ri = r[base + l]; rv[l] = ri;\n"
    "                r_hat[base + l] = ri; pv[base + l] = ri;\n"
    "            }\n"
    "            apply_precond_block(m_inv, blk_inv, 2u, bs, base, rv, zv);\n"
    "            for (uint l = 0u; l < bs; l++) p_hat[base + l] = zv[l];\n"
    "        }\n"
    "        uint tail0 = p.n_blocks * bs;\n"
    "        for (uint i = tail0 + gid; i < p.n; i += gsz) {\n"
    "            float ri = r[i]; r_hat[i] = ri; pv[i] = ri; p_hat[i] = m_inv[i] * ri;\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = gid; i < p.n; i += gsz) {\n"
    "            float ri = r[i]; r_hat[i] = ri; pv[i] = ri;\n"
    "            p_hat[i] = (p.precond_kind == 1u) ? (m_inv[i] * ri) : ri;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// BiCG Dispatch 1: v = A * p_hat fused with dot(r_hat, v).\n"
    "kernel void bicg_spmv_v_1t(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device const float *values [[buffer(2)]],\n"
    "    device const float *p_hat [[buffer(3)]],\n"
    "    device const float *r_hat [[buffer(4)]],\n"
    "    device float *v [[buffer(5)]],\n"
    "    device float2 *p_rv [[buffer(6)]],\n"
    "    device const SolverState *st [[buffer(7)]],\n"
    "    constant SolverP &p [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u) return;\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    float2 rv = float2(0.0f);\n"
    "    for (uint row = gid; row < p.n; row += gsz) {\n"
    "        uint ks = row_ptr[row], ke = row_ptr[row + 1u];\n"
    "        float vr = (p.has_long && (ke - ks) >= 513u)\n"
    "                       ? v[row]\n"
    "                       : csr_row_dot(col_idx, values, p_hat, ks, ke);\n"
    "        if (!(p.has_long && (ke - ks) >= 513u)) v[row] = vr;\n"
    "        rv = ds_add_f(rv, r_hat[row] * vr);\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 tot = ds_tg_sum(rv, smem, lid);\n"
    "    if (lid == 0u) p_rv[tgid] = tot;\n"
    "}\n"
    "\n"
    "kernel void bicg_spmv_v_sub8(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device const float *values [[buffer(2)]],\n"
    "    device const float *p_hat [[buffer(3)]],\n"
    "    device const float *r_hat [[buffer(4)]],\n"
    "    device float *v [[buffer(5)]],\n"
    "    device float2 *p_rv [[buffer(6)]],\n"
    "    device const SolverState *st [[buffer(7)]],\n"
    "    constant SolverP &p [[buffer(8)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u) return;\n"
    "    const uint sub_id = (tgid * 256u + lid) >> 3u;\n"
    "    const uint sub_tid = lid & 7u;\n"
    "    const uint sub_grid = p.ntg * 32u;\n"
    "    float2 rv = float2(0.0f);\n"
    "    for (uint row = sub_id; row < p.n; row += sub_grid) {\n"
    "        uint ks = row_ptr[row], ke = row_ptr[row + 1u];\n"
    "        float vr;\n"
    "        if (p.has_long && (ke - ks) >= 513u) {\n"
    "            vr = (sub_tid == 0u) ? v[row] : 0.0f;\n"
    "        } else {\n"
    "            float s = 0.0f;\n"
    "            for (uint k = ks + sub_tid; k < ke; k += 8u) s = fma(values[k], p_hat[col_idx[k]], s);\n"
    "            s += simd_shuffle_down(s, 4u);\n"
    "            s += simd_shuffle_down(s, 2u);\n"
    "            s += simd_shuffle_down(s, 1u);\n"
    "            vr = s;\n"
    "            if (sub_tid == 0u) v[row] = vr;\n"
    "        }\n"
    "        if (sub_tid == 0u) rv = ds_add_f(rv, r_hat[row] * vr);\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 tot = ds_tg_sum(rv, smem, lid);\n"
    "    if (lid == 0u) p_rv[tgid] = tot;\n"
    "}\n"
    "\n"
    "// BiCG Dispatch 2: folded alpha + s = r - alpha*v, s_hat = M_inv*s, snorm2.\n"
    "// Disjoint state: st_in (const) -> st_out; disjoint partials: p_rv -> p_sn.\n"
    "kernel void bicg_s_update(\n"
    "    device const float *r [[buffer(0)]],\n"
    "    device const float *v [[buffer(1)]],\n"
    "    device const float *m_inv [[buffer(2)]],\n"
    "    device const float *blk_inv [[buffer(3)]],\n"
    "    device float *s [[buffer(4)]],\n"
    "    device float *s_hat [[buffer(5)]],\n"
    "    device const float2 *p_rv [[buffer(6)]],\n"
    "    device float2 *p_sn [[buffer(7)]],\n"
    "    device const SolverState *st_in [[buffer(8)]],\n"
    "    device SolverState *st_out [[buffer(9)]],\n"
    "    constant SolverP &p [[buffer(10)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st_in->converged != 0u) {\n"
    "        if (tgid == 0u && lid == 0u) *st_out = *st_in;\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float rv = ds_val(ds_reduce_parts(p_rv, p.ntg, smem, lid));\n"
    "    float rho_old = st_in->rho_old_hi + st_in->rho_old_lo;\n"
    "    float alpha = (isfinite(rv) && fabs(rv) > 1e-36f) ? (rho_old / rv) : 0.0f;\n"
    "    if (!isfinite(rv) || fabs(rv) <= 1e-36f || !isfinite(alpha)) {\n"
    "        if (tgid == 0u && lid == 0u) {\n"
    "            SolverState st = *st_in;\n"
    "            st.converged = 2u;\n"
    "            *st_out = st;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (tgid == 0u && lid == 0u) {\n"
    "        SolverState st = *st_in;\n"
    "        st.alpha = alpha;\n"
    "        *st_out = st;\n"
    "    }\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    float2 sn2 = float2(0.0f);\n"
    "    if (p.precond_kind == 2u && p.block_size > 1u) {\n"
    "        const uint bs = p.block_size;\n"
    "        for (uint b = gid; b < p.n_blocks; b += gsz) {\n"
    "            uint base = b * bs;\n"
    "            float sv[4], shv[4];\n"
    "            for (uint l = 0u; l < bs; l++) {\n"
    "                float si = fma(-alpha, v[base + l], r[base + l]);\n"
    "                s[base + l] = si; sv[l] = si;\n"
    "                sn2 = ds_add_f(sn2, si * si);\n"
    "            }\n"
    "            apply_precond_block(m_inv, blk_inv, 2u, bs, base, sv, shv);\n"
    "            for (uint l = 0u; l < bs; l++) s_hat[base + l] = shv[l];\n"
    "        }\n"
    "        uint tail0 = p.n_blocks * bs;\n"
    "        for (uint i = tail0 + gid; i < p.n; i += gsz) {\n"
    "            float si = fma(-alpha, v[i], r[i]);\n"
    "            s[i] = si; s_hat[i] = m_inv[i] * si;\n"
    "            sn2 = ds_add_f(sn2, si * si);\n"
    "        }\n"
    "    } else {\n"
    "        const uint n4 = p.n >> 2u;\n"
    "        device const float4 *r4 = (device const float4 *)r;\n"
    "        device const float4 *v4 = (device const float4 *)v;\n"
    "        device const float4 *m4 = (device const float4 *)m_inv;\n"
    "        device float4 *s4 = (device float4 *)s;\n"
    "        device float4 *sh4 = (device float4 *)s_hat;\n"
    "        const float4 va = float4(alpha);\n"
    "        for (uint i = gid; i < n4; i += gsz) {\n"
    "            float4 sv = fma(-va, v4[i], r4[i]);\n"
    "            s4[i] = sv;\n"
    "            sh4[i] = (p.precond_kind == 1u) ? (m4[i] * sv) : sv;\n"
    "            float4 ss = sv * sv;\n"
    "            sn2 = ds_add_f(sn2, (ss.x + ss.y) + (ss.z + ss.w));\n"
    "        }\n"
    "        for (uint i = (n4 << 2u) + gid; i < p.n; i += gsz) {\n"
    "            float si = fma(-alpha, v[i], r[i]);\n"
    "            s[i] = si;\n"
    "            s_hat[i] = (p.precond_kind == 1u) ? (m_inv[i] * si) : si;\n"
    "            sn2 = ds_add_f(sn2, si * si);\n"
    "        }\n"
    "    }\n"
    "    float2 tsn = ds_tg_sum(sn2, smem, lid);\n"
    "    if (lid == 0u) p_sn[tgid] = tsn;\n"
    "}\n"
    "\n"
    "// BiCG Dispatch 3 (1T/row): check half-step convergence (updating x if hit),\n"
    "// else t = A * s_hat fused with dot(t, s) and dot(t, t).\n"
    "// Disjoint state: st_in (const) -> st_out; disjoint partials: p_sn -> p_ts, p_tt.\n"
    "kernel void bicg_spmv_t_1t(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device const float *values [[buffer(2)]],\n"
    "    device const float *s_hat [[buffer(3)]],\n"
    "    device const float *s [[buffer(4)]],\n"
    "    device const float *p_hat [[buffer(5)]],\n"
    "    device float *x [[buffer(6)]],\n"
    "    device float *t [[buffer(7)]],\n"
    "    device const float2 *p_sn [[buffer(8)]],\n"
    "    device float2 *p_ts [[buffer(9)]],\n"
    "    device float2 *p_tt [[buffer(10)]],\n"
    "    device const SolverState *st_in [[buffer(11)]],\n"
    "    device SolverState *st_out [[buffer(12)]],\n"
    "    constant SolverP &p [[buffer(13)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st_in->converged != 0u) {\n"
    "        if (tgid == 0u && lid == 0u) *st_out = *st_in;\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 sn2 = ds_reduce_parts(p_sn, p.ntg, smem, lid);\n"
    "    float sn = sqrt(max(0.0f, ds_val(sn2)));\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    if (!isfinite(sn)) {\n"
    "        if (tgid == 0u && lid == 0u) {\n"
    "            SolverState st = *st_in;\n"
    "            st.converged = 2u;\n"
    "            *st_out = st;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (sn <= st_in->tol) {\n"
    "        float alpha = st_in->alpha;\n"
    "        for (uint i = gid; i < p.n; i += gsz) x[i] = fma(alpha, p_hat[i], x[i]);\n"
    "        if (tgid == 0u && lid == 0u) {\n"
    "            SolverState st = *st_in;\n"
    "            st.iters = st.iters + 1u;\n"
    "            st.rnorm2_hi = sn2.x; st.rnorm2_lo = sn2.y;\n"
    "            st.converged = 1u;\n"
    "            *st_out = st;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (tgid == 0u && lid == 0u) *st_out = *st_in;\n"
    "    float2 ts = float2(0.0f), tt = float2(0.0f);\n"
    "    for (uint row = gid; row < p.n; row += gsz) {\n"
    "        uint ks = row_ptr[row], ke = row_ptr[row + 1u];\n"
    "        float tr = (p.has_long && (ke - ks) >= 513u)\n"
    "                       ? t[row]\n"
    "                       : csr_row_dot(col_idx, values, s_hat, ks, ke);\n"
    "        if (!(p.has_long && (ke - ks) >= 513u)) t[row] = tr;\n"
    "        ts = ds_add_f(ts, tr * s[row]);\n"
    "        tt = ds_add_f(tt, tr * tr);\n"
    "    }\n"
    "    float2 tts = ds_tg_sum(ts, smem, lid);\n"
    "    float2 ttt = ds_tg_sum(tt, smem, lid);\n"
    "    if (lid == 0u) { p_ts[tgid] = tts; p_tt[tgid] = ttt; }\n"
    "}\n"
    "\n"
    "kernel void bicg_spmv_t_sub8(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device const float *values [[buffer(2)]],\n"
    "    device const float *s_hat [[buffer(3)]],\n"
    "    device const float *s [[buffer(4)]],\n"
    "    device const float *p_hat [[buffer(5)]],\n"
    "    device float *x [[buffer(6)]],\n"
    "    device float *t [[buffer(7)]],\n"
    "    device const float2 *p_sn [[buffer(8)]],\n"
    "    device float2 *p_ts [[buffer(9)]],\n"
    "    device float2 *p_tt [[buffer(10)]],\n"
    "    device const SolverState *st_in [[buffer(11)]],\n"
    "    device SolverState *st_out [[buffer(12)]],\n"
    "    constant SolverP &p [[buffer(13)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st_in->converged != 0u) {\n"
    "        if (tgid == 0u && lid == 0u) *st_out = *st_in;\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 sn2 = ds_reduce_parts(p_sn, p.ntg, smem, lid);\n"
    "    float sn = sqrt(max(0.0f, ds_val(sn2)));\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    if (!isfinite(sn)) {\n"
    "        if (tgid == 0u && lid == 0u) {\n"
    "            SolverState st = *st_in;\n"
    "            st.converged = 2u;\n"
    "            *st_out = st;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (sn <= st_in->tol) {\n"
    "        float alpha = st_in->alpha;\n"
    "        for (uint i = gid; i < p.n; i += gsz) x[i] = fma(alpha, p_hat[i], x[i]);\n"
    "        if (tgid == 0u && lid == 0u) {\n"
    "            SolverState st = *st_in;\n"
    "            st.iters = st.iters + 1u;\n"
    "            st.rnorm2_hi = sn2.x; st.rnorm2_lo = sn2.y;\n"
    "            st.converged = 1u;\n"
    "            *st_out = st;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (tgid == 0u && lid == 0u) *st_out = *st_in;\n"
    "    const uint sub_id = gid >> 3u;\n"
    "    const uint sub_tid = lid & 7u;\n"
    "    const uint sub_grid = p.ntg * 32u;\n"
    "    float2 ts = float2(0.0f), tt = float2(0.0f);\n"
    "    for (uint row = sub_id; row < p.n; row += sub_grid) {\n"
    "        uint ks = row_ptr[row], ke = row_ptr[row + 1u];\n"
    "        float tr;\n"
    "        if (p.has_long && (ke - ks) >= 513u) {\n"
    "            tr = (sub_tid == 0u) ? t[row] : 0.0f;\n"
    "        } else {\n"
    "            float sv = 0.0f;\n"
    "            for (uint k = ks + sub_tid; k < ke; k += 8u) sv = fma(values[k], s_hat[col_idx[k]], sv);\n"
    "            sv += simd_shuffle_down(sv, 4u);\n"
    "            sv += simd_shuffle_down(sv, 2u);\n"
    "            sv += simd_shuffle_down(sv, 1u);\n"
    "            tr = sv;\n"
    "            if (sub_tid == 0u) t[row] = tr;\n"
    "        }\n"
    "        if (sub_tid == 0u) {\n"
    "            ts = ds_add_f(ts, tr * s[row]);\n"
    "            tt = ds_add_f(tt, tr * tr);\n"
    "        }\n"
    "    }\n"
    "    float2 tts = ds_tg_sum(ts, smem, lid);\n"
    "    float2 ttt = ds_tg_sum(tt, smem, lid);\n"
    "    if (lid == 0u) { p_ts[tgid] = tts; p_tt[tgid] = ttt; }\n"
    "}\n"
    "\n"
    "// BiCG Dispatch 4: folded omega + x += alpha*p_hat + omega*s_hat, r = s - omega*t.\n"
    "// Disjoint state: st_in -> st_out; disjoint partials: p_ts, p_tt -> p_rho, p_rn.\n"
    "kernel void bicg_xr_update(\n"
    "    device float *x [[buffer(0)]],\n"
    "    device float *r [[buffer(1)]],\n"
    "    device const float *p_hat [[buffer(2)]],\n"
    "    device const float *s_hat [[buffer(3)]],\n"
    "    device const float *s [[buffer(4)]],\n"
    "    device const float *t [[buffer(5)]],\n"
    "    device const float *r_hat [[buffer(6)]],\n"
    "    device const float2 *p_ts [[buffer(7)]],\n"
    "    device const float2 *p_tt [[buffer(8)]],\n"
    "    device float2 *p_rho [[buffer(9)]],\n"
    "    device float2 *p_rn [[buffer(10)]],\n"
    "    device const SolverState *st_in [[buffer(11)]],\n"
    "    device SolverState *st_out [[buffer(12)]],\n"
    "    constant SolverP &p [[buffer(13)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st_in->converged != 0u) {\n"
    "        if (tgid == 0u && lid == 0u) *st_out = *st_in;\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float ts = ds_val(ds_reduce_parts(p_ts, p.ntg, smem, lid));\n"
    "    float tt = ds_val(ds_reduce_parts(p_tt, p.ntg, smem, lid));\n"
    "    float omega = (isfinite(tt) && tt > 1e-36f) ? (ts / tt) : 0.0f;\n"
    "    if (!isfinite(tt) || tt <= 1e-36f || !isfinite(omega)) {\n"
    "        if (tgid == 0u && lid == 0u) {\n"
    "            SolverState st = *st_in;\n"
    "            st.converged = 2u;\n"
    "            *st_out = st;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (tgid == 0u && lid == 0u) {\n"
    "        SolverState st = *st_in;\n"
    "        st.omega = omega;\n"
    "        *st_out = st;\n"
    "    }\n"
    "    float alpha = st_in->alpha;\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    float2 rho = float2(0.0f), rn = float2(0.0f);\n"
    "    if (p.x_aligned16 != 0u) {\n"
    "        const uint n4 = p.n >> 2u;\n"
    "        device float4 *x4 = (device float4 *)x;\n"
    "        device float4 *r4 = (device float4 *)r;\n"
    "        device const float4 *ph4 = (device const float4 *)p_hat;\n"
    "        device const float4 *sh4 = (device const float4 *)s_hat;\n"
    "        device const float4 *s4 = (device const float4 *)s;\n"
    "        device const float4 *t4 = (device const float4 *)t;\n"
    "        device const float4 *rh4 = (device const float4 *)r_hat;\n"
    "        const float4 va = float4(alpha), vw = float4(omega);\n"
    "        for (uint i = gid; i < n4; i += gsz) {\n"
    "            x4[i] = fma(vw, sh4[i], fma(va, ph4[i], x4[i]));\n"
    "            float4 rv = fma(-vw, t4[i], s4[i]);\n"
    "            r4[i] = rv;\n"
    "            float4 hr = rh4[i] * rv;\n"
    "            float4 rr = rv * rv;\n"
    "            rho = ds_add_f(rho, (hr.x + hr.y) + (hr.z + hr.w));\n"
    "            rn = ds_add_f(rn, (rr.x + rr.y) + (rr.z + rr.w));\n"
    "        }\n"
    "        for (uint i = (n4 << 2u) + gid; i < p.n; i += gsz) {\n"
    "            x[i] = fma(omega, s_hat[i], fma(alpha, p_hat[i], x[i]));\n"
    "            float ri = fma(-omega, t[i], s[i]);\n"
    "            r[i] = ri;\n"
    "            rho = ds_add_f(rho, r_hat[i] * ri);\n"
    "            rn = ds_add_f(rn, ri * ri);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = gid; i < p.n; i += gsz) {\n"
    "            x[i] = fma(omega, s_hat[i], fma(alpha, p_hat[i], x[i]));\n"
    "            float ri = fma(-omega, t[i], s[i]);\n"
    "            r[i] = ri;\n"
    "            rho = ds_add_f(rho, r_hat[i] * ri);\n"
    "            rn = ds_add_f(rn, ri * ri);\n"
    "        }\n"
    "    }\n"
    "    float2 trho = ds_tg_sum(rho, smem, lid);\n"
    "    float2 trn = ds_tg_sum(rn, smem, lid);\n"
    "    if (lid == 0u) { p_rho[tgid] = trho; p_rn[tgid] = trn; }\n"
    "}\n"
    "\n"
    "// BiCG Dispatch 5: folded beta/convergence + p = r + beta*(p - omega*v), p_hat.\n"
    "// Disjoint state: st_in (const) -> st_out.\n"
    "kernel void bicg_p_update(\n"
    "    device const float *r [[buffer(0)]],\n"
    "    device const float *v [[buffer(1)]],\n"
    "    device const float *m_inv [[buffer(2)]],\n"
    "    device const float *blk_inv [[buffer(3)]],\n"
    "    device float *pv [[buffer(4)]],\n"
    "    device float *p_hat [[buffer(5)]],\n"
    "    device const float2 *p_rho [[buffer(6)]],\n"
    "    device const float2 *p_rn [[buffer(7)]],\n"
    "    device const SolverState *st_in [[buffer(8)]],\n"
    "    device SolverState *st_out [[buffer(9)]],\n"
    "    constant SolverP &p [[buffer(10)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st_in->converged != 0u) {\n"
    "        if (tgid == 0u && lid == 0u) *st_out = *st_in;\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 rho_new2 = ds_reduce_parts(p_rho, p.ntg, smem, lid);\n"
    "    float2 rn2 = ds_reduce_parts(p_rn, p.ntg, smem, lid);\n"
    "    float rho_new = ds_val(rho_new2);\n"
    "    float rn = sqrt(max(0.0f, ds_val(rn2)));\n"
    "    float rho_old = st_in->rho_old_hi + st_in->rho_old_lo;\n"
    "    float alpha = st_in->alpha;\n"
    "    float omega = st_in->omega;\n"
    "    uint next_it = st_in->iters + 1u;\n"
    "    uint done = 0u;\n"
    "    if (!isfinite(rn) || !isfinite(rho_new)) done = 2u;\n"
    "    else if (rn <= st_in->tol) done = 1u;\n"
    "    else if (next_it >= p.max_iters || fabs(omega) <= 1e-36f ||\n"
    "             fabs(rho_old) <= 1e-36f || fabs(rho_new) <= 1e-36f) done = 2u;\n"
    "    float beta = (done == 0u) ? ((rho_new / rho_old) * (alpha / omega)) : 0.0f;\n"
    "    if (done == 0u && !isfinite(beta)) done = 2u;\n"
    "    if (tgid == 0u && lid == 0u) {\n"
    "        SolverState st = *st_in;\n"
    "        st.iters = next_it;\n"
    "        st.rnorm2_hi = rn2.x; st.rnorm2_lo = rn2.y;\n"
    "        st.rho_old_hi = rho_new2.x; st.rho_old_lo = rho_new2.y;\n"
    "        st.beta = beta;\n"
    "        if (done != 0u) st.converged = done;\n"
    "        *st_out = st;\n"
    "    }\n"
    "    if (done != 0u) return;\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    if (p.precond_kind == 2u && p.block_size > 1u) {\n"
    "        const uint bs = p.block_size;\n"
    "        for (uint b = gid; b < p.n_blocks; b += gsz) {\n"
    "            uint base = b * bs;\n"
    "            float pl[4], phl[4];\n"
    "            for (uint l = 0u; l < bs; l++) {\n"
    "                float pi = fma(beta, fma(-omega, v[base + l], pv[base + l]), r[base + l]);\n"
    "                pv[base + l] = pi; pl[l] = pi;\n"
    "            }\n"
    "            apply_precond_block(m_inv, blk_inv, 2u, bs, base, pl, phl);\n"
    "            for (uint l = 0u; l < bs; l++) p_hat[base + l] = phl[l];\n"
    "        }\n"
    "        uint tail0 = p.n_blocks * bs;\n"
    "        for (uint i = tail0 + gid; i < p.n; i += gsz) {\n"
    "            float pi = fma(beta, fma(-omega, v[i], pv[i]), r[i]);\n"
    "            pv[i] = pi; p_hat[i] = m_inv[i] * pi;\n"
    "        }\n"
    "    } else {\n"
    "        const uint n4 = p.n >> 2u;\n"
    "        device const float4 *r4 = (device const float4 *)r;\n"
    "        device const float4 *v4 = (device const float4 *)v;\n"
    "        device const float4 *m4 = (device const float4 *)m_inv;\n"
    "        device float4 *p4 = (device float4 *)pv;\n"
    "        device float4 *ph4 = (device float4 *)p_hat;\n"
    "        const float4 vb = float4(beta), vw = float4(omega);\n"
    "        for (uint i = gid; i < n4; i += gsz) {\n"
    "            float4 pnew = fma(vb, fma(-vw, v4[i], p4[i]), r4[i]);\n"
    "            p4[i] = pnew;\n"
    "            ph4[i] = (p.precond_kind == 1u) ? (m4[i] * pnew) : pnew;\n"
    "        }\n"
    "        for (uint i = (n4 << 2u) + gid; i < p.n; i += gsz) {\n"
    "            float pi = fma(beta, fma(-omega, v[i], pv[i]), r[i]);\n"
    "            pv[i] = pi;\n"
    "            p_hat[i] = (p.precond_kind == 1u) ? (m_inv[i] * pi) : pi;\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char solver_msl_part3[] =
    "// -----------------------------------------------------------------------\n"
    "// Restarted GMRES(m) Kernels (Entire m-step Cycle in ONE Command Buffer)\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "// Normalize V[0] = r / beta, z = M_inv * V[0], init g[0..m] and cycle state.\n"
    "// Disjoint state: reads st_in (const), writes st_out.\n"
    "kernel void gmres_init_cycle(\n"
    "    device const float *r [[buffer(0)]],\n"
    "    device const float *m_inv [[buffer(1)]],\n"
    "    device const float *blk_inv [[buffer(2)]],\n"
    "    device float *V [[buffer(3)]],\n"
    "    device float *z [[buffer(4)]],\n"
    "    device float *g_vec [[buffer(5)]],\n"
    "    device const float2 *p_rn [[buffer(6)]],\n"
    "    device const float2 *p_bn [[buffer(7)]],\n"
    "    device const SolverState *st_in [[buffer(8)]],\n"
    "    device SolverState *st_out [[buffer(9)]],\n"
    "    constant SolverP &p [[buffer(10)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st_in->converged != 0u) {\n"
    "        if (tgid == 0u && lid == 0u) {\n"
    "            SolverState st = *st_in;\n"
    "            st.cycle_done = 1u;\n"
    "            *st_out = st;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 rn2 = ds_reduce_parts(p_rn, p.ntg, smem, lid);\n"
    "    float2 bn2 = ds_reduce_parts(p_bn, p.ntg, smem, lid);\n"
    "    float rn = sqrt(max(0.0f, ds_val(rn2)));\n"
    "    float bn = sqrt(max(0.0f, ds_val(bn2)));\n"
    "    uint is_first = (st_in->first_cycle == 0u);\n"
    "    float denom = is_first ? ((bn > 0.0f) ? bn : ((rn > 0.0f) ? rn : 1.0f)) : st_in->denom;\n"
    "    float tol = is_first ? fma(p.rtol, denom, p.atol) : st_in->tol;\n"
    "    uint done = 0u;\n"
    "    if (!isfinite(rn) || !isfinite(bn)) done = 2u;\n"
    "    else if (rn <= tol) done = 1u;\n"
    "    else if (st_in->iters >= p.max_iters || p.nnz == 0u || rn <= 1e-36f) done = 2u;\n"
    "    float inv = (done == 0u) ? (1.0f / rn) : 0.0f;\n"
    "    if (tgid == 0u && lid == 0u) {\n"
    "        SolverState st = *st_in;\n"
    "        st.denom = denom; st.tol = tol;\n"
    "        st.rnorm2_hi = rn2.x; st.rnorm2_lo = rn2.y;\n"
    "        if (is_first) { st.bnorm2_hi = bn2.x; st.bnorm2_lo = bn2.y; st.first_cycle = 1u; }\n"
    "        st.cycle_k = 0u;\n"
    "        st.half_conv = 0u;\n"
    "        st.cycle_done = (done != 0u) ? 1u : 0u;\n"
    "        st.converged = done;\n"
    "        st.inv_h_next = inv;\n"
    "        *st_out = st;\n"
    "        g_vec[0] = rn;\n"
    "        for (uint k = 1u; k <= p.m; k++) g_vec[k] = 0.0f;\n"
    "    }\n"
    "    if (done != 0u) return;\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    if (p.precond_kind == 2u && p.block_size > 1u) {\n"
    "        const uint bs = p.block_size;\n"
    "        for (uint b = gid; b < p.n_blocks; b += gsz) {\n"
    "            uint base = b * bs;\n"
    "            float v0[4], zv[4];\n"
    "            for (uint l = 0u; l < bs; l++) { float vi = r[base + l] * inv; V[base + l] = vi; v0[l] = vi; }\n"
    "            apply_precond_block(m_inv, blk_inv, 2u, bs, base, v0, zv);\n"
    "            for (uint l = 0u; l < bs; l++) z[base + l] = zv[l];\n"
    "        }\n"
    "        uint tail0 = p.n_blocks * bs;\n"
    "        for (uint i = tail0 + gid; i < p.n; i += gsz) {\n"
    "            float vi = r[i] * inv; V[i] = vi; z[i] = m_inv[i] * vi;\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = gid; i < p.n; i += gsz) {\n"
    "            float vi = r[i] * inv; V[i] = vi;\n"
    "            z[i] = (p.precond_kind == 1u) ? (m_inv[i] * vi) : vi;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// GMRES SpMV: w = A * z fused with ||w_old||_2^2 for DGKS conditional CGS2.\n"
    "kernel void gmres_spmv_1t(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device const float *values [[buffer(2)]],\n"
    "    device const float *z [[buffer(3)]],\n"
    "    device float *w [[buffer(4)]],\n"
    "    device float2 *p_wold [[buffer(5)]],\n"
    "    device const SolverState *st [[buffer(6)]],\n"
    "    constant SolverP &p [[buffer(7)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u || st->cycle_done != 0u) return;\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    float2 wn2 = float2(0.0f);\n"
    "    for (uint row = gid; row < p.n; row += gsz) {\n"
    "        uint ks = row_ptr[row], ke = row_ptr[row + 1u];\n"
    "        float wr = (p.has_long && (ke - ks) >= 513u)\n"
    "                       ? w[row]\n"
    "                       : csr_row_dot(col_idx, values, z, ks, ke);\n"
    "        if (!(p.has_long && (ke - ks) >= 513u)) w[row] = wr;\n"
    "        wn2 = ds_add_f(wn2, wr * wr);\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 tot = ds_tg_sum(wn2, smem, lid);\n"
    "    if (lid == 0u) p_wold[tgid] = tot;\n"
    "}\n"
    "\n"
    "kernel void gmres_spmv_sub8(\n"
    "    device const uint *row_ptr [[buffer(0)]],\n"
    "    device const uint *col_idx [[buffer(1)]],\n"
    "    device const float *values [[buffer(2)]],\n"
    "    device const float *z [[buffer(3)]],\n"
    "    device float *w [[buffer(4)]],\n"
    "    device float2 *p_wold [[buffer(5)]],\n"
    "    device const SolverState *st [[buffer(6)]],\n"
    "    constant SolverP &p [[buffer(7)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u || st->cycle_done != 0u) return;\n"
    "    const uint sub_id = (tgid * 256u + lid) >> 3u;\n"
    "    const uint sub_tid = lid & 7u;\n"
    "    const uint sub_grid = p.ntg * 32u;\n"
    "    float2 wn2 = float2(0.0f);\n"
    "    for (uint row = sub_id; row < p.n; row += sub_grid) {\n"
    "        uint ks = row_ptr[row], ke = row_ptr[row + 1u];\n"
    "        float wr;\n"
    "        if (p.has_long && (ke - ks) >= 513u) {\n"
    "            wr = (sub_tid == 0u) ? w[row] : 0.0f;\n"
    "        } else {\n"
    "            float s = 0.0f;\n"
    "            for (uint k = ks + sub_tid; k < ke; k += 8u) s = fma(values[k], z[col_idx[k]], s);\n"
    "            s += simd_shuffle_down(s, 4u);\n"
    "            s += simd_shuffle_down(s, 2u);\n"
    "            s += simd_shuffle_down(s, 1u);\n"
    "            wr = s;\n"
    "            if (sub_tid == 0u) w[row] = wr;\n"
    "        }\n"
    "        if (sub_tid == 0u) wn2 = ds_add_f(wn2, wr * wr);\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 tot = ds_tg_sum(wn2, smem, lid);\n"
    "    if (lid == 0u) p_wold[tgid] = tot;\n"
    "}\n"
    "\n"
    "// GMRES CGS batched dot products: partials[k * ntg + tgid] = dot(V[k], w) for k=0..j.\n"
    "// Dispatched with grid (ntg, (j + 8) / 8, 1) -> up to 8 basis cols per w load.\n"
    "kernel void gmres_cgs_dots(\n"
    "    device const float *V [[buffer(0)]],\n"
    "    device const float *w [[buffer(1)]],\n"
    "    device float2 *partials [[buffer(2)]],\n"
    "    device const SolverState *st [[buffer(3)]],\n"
    "    constant SolverP &p [[buffer(4)]],\n"
    "    uint3 tgid3 [[threadgroup_position_in_grid]],\n"
    "    uint3 lid3 [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u || st->cycle_done != 0u ||\n"
    "        (p.pad1 != 0u && st->reorth == 0u)) return;\n"
    "    const uint tgid = tgid3.x;\n"
    "    const uint lid = lid3.x;\n"
    "    const uint k0 = tgid3.y * 8u;\n"
    "    const uint j = p.cur_j;\n"
    "    if (k0 > j) return;\n"
    "    const uint cnt = min(8u, j + 1u - k0);\n"
    "    const ulong vs = (ulong)p.v_stride;\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    const uint n4 = p.n >> 2u;\n"
    "    device const float4 *w4 = (device const float4 *)w;\n"
    "    device const float4 *V0 = (device const float4 *)(V + (ulong)(k0 + 0u) * vs);\n"
    "    device const float4 *V1 = (cnt > 1u) ? (device const float4 *)(V + (ulong)(k0 + 1u) * vs) : V0;\n"
    "    device const float4 *V2 = (cnt > 2u) ? (device const float4 *)(V + (ulong)(k0 + 2u) * vs) : V0;\n"
    "    device const float4 *V3 = (cnt > 3u) ? (device const float4 *)(V + (ulong)(k0 + 3u) * vs) : V0;\n"
    "    device const float4 *V4 = (cnt > 4u) ? (device const float4 *)(V + (ulong)(k0 + 4u) * vs) : V0;\n"
    "    device const float4 *V5 = (cnt > 5u) ? (device const float4 *)(V + (ulong)(k0 + 5u) * vs) : V0;\n"
    "    device const float4 *V6 = (cnt > 6u) ? (device const float4 *)(V + (ulong)(k0 + 6u) * vs) : V0;\n"
    "    device const float4 *V7 = (cnt > 7u) ? (device const float4 *)(V + (ulong)(k0 + 7u) * vs) : V0;\n"
    "    float2 a0 = float2(0.0f), a1 = float2(0.0f), a2 = float2(0.0f), a3 = float2(0.0f);\n"
    "    float2 a4 = float2(0.0f), a5 = float2(0.0f), a6 = float2(0.0f), a7 = float2(0.0f);\n"
    "    for (uint i = gid; i < n4; i += gsz) {\n"
    "        float4 wi = w4[i];\n"
    "        float4 d0 = V0[i] * wi;\n"
    "        a0 = ds_add_f(a0, (d0.x + d0.y) + (d0.z + d0.w));\n"
    "        if (cnt > 1u) { float4 d1 = V1[i] * wi; a1 = ds_add_f(a1, (d1.x + d1.y) + (d1.z + d1.w)); }\n"
    "        if (cnt > 2u) { float4 d2 = V2[i] * wi; a2 = ds_add_f(a2, (d2.x + d2.y) + (d2.z + d2.w)); }\n"
    "        if (cnt > 3u) { float4 d3 = V3[i] * wi; a3 = ds_add_f(a3, (d3.x + d3.y) + (d3.z + d3.w)); }\n"
    "        if (cnt > 4u) { float4 d4 = V4[i] * wi; a4 = ds_add_f(a4, (d4.x + d4.y) + (d4.z + d4.w)); }\n"
    "        if (cnt > 5u) { float4 d5 = V5[i] * wi; a5 = ds_add_f(a5, (d5.x + d5.y) + (d5.z + d5.w)); }\n"
    "        if (cnt > 6u) { float4 d6 = V6[i] * wi; a6 = ds_add_f(a6, (d6.x + d6.y) + (d6.z + d6.w)); }\n"
    "        if (cnt > 7u) { float4 d7 = V7[i] * wi; a7 = ds_add_f(a7, (d7.x + d7.y) + (d7.z + d7.w)); }\n"
    "    }\n"
    "    for (uint i = (n4 << 2u) + gid; i < p.n; i += gsz) {\n"
    "        float wi = w[i];\n"
    "        a0 = ds_add_f(a0, V[(ulong)(k0 + 0u) * vs + i] * wi);\n"
    "        if (cnt > 1u) a1 = ds_add_f(a1, V[(ulong)(k0 + 1u) * vs + i] * wi);\n"
    "        if (cnt > 2u) a2 = ds_add_f(a2, V[(ulong)(k0 + 2u) * vs + i] * wi);\n"
    "        if (cnt > 3u) a3 = ds_add_f(a3, V[(ulong)(k0 + 3u) * vs + i] * wi);\n"
    "        if (cnt > 4u) a4 = ds_add_f(a4, V[(ulong)(k0 + 4u) * vs + i] * wi);\n"
    "        if (cnt > 5u) a5 = ds_add_f(a5, V[(ulong)(k0 + 5u) * vs + i] * wi);\n"
    "        if (cnt > 6u) a6 = ds_add_f(a6, V[(ulong)(k0 + 6u) * vs + i] * wi);\n"
    "        if (cnt > 7u) a7 = ds_add_f(a7, V[(ulong)(k0 + 7u) * vs + i] * wi);\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 t0 = ds_tg_sum(a0, smem, lid);\n"
    "    if (lid == 0u) partials[(ulong)(k0 + 0u) * p.ntg + tgid] = t0;\n"
    "    if (cnt > 1u) { float2 t1 = ds_tg_sum(a1, smem, lid); if (lid == 0u) partials[(ulong)(k0 + 1u) * p.ntg + tgid] = t1; }\n"
    "    if (cnt > 2u) { float2 t2 = ds_tg_sum(a2, smem, lid); if (lid == 0u) partials[(ulong)(k0 + 2u) * p.ntg + tgid] = t2; }\n"
    "    if (cnt > 3u) { float2 t3 = ds_tg_sum(a3, smem, lid); if (lid == 0u) partials[(ulong)(k0 + 3u) * p.ntg + tgid] = t3; }\n"
    "    if (cnt > 4u) { float2 t4 = ds_tg_sum(a4, smem, lid); if (lid == 0u) partials[(ulong)(k0 + 4u) * p.ntg + tgid] = t4; }\n"
    "    if (cnt > 5u) { float2 t5 = ds_tg_sum(a5, smem, lid); if (lid == 0u) partials[(ulong)(k0 + 5u) * p.ntg + tgid] = t5; }\n"
    "    if (cnt > 6u) { float2 t6 = ds_tg_sum(a6, smem, lid); if (lid == 0u) partials[(ulong)(k0 + 6u) * p.ntg + tgid] = t6; }\n"
    "    if (cnt > 7u) { float2 t7 = ds_tg_sum(a7, smem, lid); if (lid == 0u) partials[(ulong)(k0 + 7u) * p.ntg + tgid] = t7; }\n"
    "}\n"
    "\n"
    "// Reduce partials[k * ntg ..] -> h_tmp[k] and store/accumulate into H[k, j].\n"
    "// Grid: (j + 1, 1, 1) x 256 threads. pad0 == 0 -> store, pad0 == 1 -> add.\n"
    "kernel void gmres_reduce_h(\n"
    "    device const float2 *partials [[buffer(0)]],\n"
    "    device float *h_tmp [[buffer(1)]],\n"
    "    device float *H [[buffer(2)]],\n"
    "    device const SolverState *st [[buffer(3)]],\n"
    "    constant SolverP &p [[buffer(4)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u || st->cycle_done != 0u ||\n"
    "        (p.pad1 != 0u && st->reorth == 0u) || tgid > p.cur_j) return;\n"
    "    threadgroup float2 smem[8];\n"
    "    float v = ds_val(ds_reduce_parts(partials + (ulong)tgid * p.ntg, p.ntg, smem, lid));\n"
    "    if (lid == 0u) {\n"
    "        h_tmp[tgid] = v;\n"
    "        ulong idx = (ulong)tgid * p.m + p.cur_j;\n"
    "        H[idx] = (p.pad0 != 0u) ? (H[idx] + v) : v;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Subtract w -= sum_{k=0..j} h_tmp[k] * V[k] (h_tmp cached in TG memory)\n"
    "// and reduce ||w||_2^2 into p_wn.\n"
    "kernel void gmres_cgs_axpy(\n"
    "    device const float *V [[buffer(0)]],\n"
    "    device const float *h_tmp [[buffer(1)]],\n"
    "    device float *w [[buffer(2)]],\n"
    "    device float2 *p_wn [[buffer(3)]],\n"
    "    device const SolverState *st [[buffer(4)]],\n"
    "    constant SolverP &p [[buffer(5)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u || st->cycle_done != 0u ||\n"
    "        (p.pad1 != 0u && st->reorth == 0u)) return;\n"
    "    const uint j = p.cur_j;\n"
    "    threadgroup float sh[256];\n"
    "    if (lid <= j) sh[lid] = -h_tmp[lid];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const ulong vs = (ulong)p.v_stride;\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    const uint n4 = p.n >> 2u;\n"
    "    device float4 *w4 = (device float4 *)w;\n"
    "    float2 wn2 = float2(0.0f);\n"
    "    for (uint i = gid; i < n4; i += gsz) {\n"
    "        float4 wi = w4[i];\n"
    "        for (uint k = 0u; k <= j; k++) {\n"
    "            device const float4 *Vk = (device const float4 *)(V + (ulong)k * vs);\n"
    "            wi = fma(float4(sh[k]), Vk[i], wi);\n"
    "        }\n"
    "        w4[i] = wi;\n"
    "        float4 ww = wi * wi;\n"
    "        wn2 = ds_add_f(wn2, (ww.x + ww.y) + (ww.z + ww.w));\n"
    "    }\n"
    "    for (uint i = (n4 << 2u) + gid; i < p.n; i += gsz) {\n"
    "        float wi = w[i];\n"
    "        for (uint k = 0u; k <= j; k++) wi = fma(sh[k], V[(ulong)k * vs + i], wi);\n"
    "        w[i] = wi;\n"
    "        wn2 = ds_add_f(wn2, wi * wi);\n"
    "    }\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 tot = ds_tg_sum(wn2, smem, lid);\n"
    "    if (lid == 0u) p_wn[tgid] = tot;\n"
    "}\n"
    "\n"
    "// Single-TG DGKS reorthogonalization check (eta = 1/sqrt(2), eta^2 = 0.5).\n"
    "kernel void gmres_dgks_check(\n"
    "    device const float2 *p_old [[buffer(0)]],\n"
    "    device const float2 *p_new [[buffer(1)]],\n"
    "    device SolverState *st [[buffer(2)]],\n"
    "    constant SolverP &p [[buffer(3)]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u || st->cycle_done != 0u) return;\n"
    "    threadgroup float2 smem[8];\n"
    "    float2 old2 = ds_reduce_parts(p_old, p.ntg, smem, lid);\n"
    "    float2 new2 = ds_reduce_parts(p_new, p.ntg, smem, lid);\n"
    "    if (lid == 0u) {\n"
    "        float wo = ds_val(old2);\n"
    "        float wn = ds_val(new2);\n"
    "        st->wn2_hi = new2.x; st->wn2_lo = new2.y;\n"
    "        // DGKS eta = 0.25 (eta^2 = 0.0625): skip pass 2 unless norm dropped >4x.\n"
    "        st->reorth = (wn < 0.0625f * wo) ? 1u : 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Single-TG Givens update + convergence check + optional triangular back-sub.\n"
    "kernel void gmres_givens(\n"
    "    device const float2 *p_wn [[buffer(0)]],\n"
    "    device float *H [[buffer(1)]],\n"
    "    device float *cs_vec [[buffer(2)]],\n"
    "    device float *sn_vec [[buffer(3)]],\n"
    "    device float *g_vec [[buffer(4)]],\n"
    "    device float *y_vec [[buffer(5)]],\n"
    "    device SolverState *st [[buffer(6)]],\n"
    "    constant SolverP &p [[buffer(7)]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u || st->cycle_done != 0u) return;\n"
    "    float wn2;\n"
    "    if (st->reorth != 0u) {\n"
    "        threadgroup float2 smem[8];\n"
    "        wn2 = ds_val(ds_reduce_parts(p_wn, p.ntg, smem, lid));\n"
    "    } else {\n"
    "        wn2 = st->wn2_hi + st->wn2_lo;\n"
    "    }\n"
    "    if (lid != 0u) return;\n"
    "    const uint j = p.cur_j;\n"
    "    const uint m = p.m;\n"
    "    float hj1 = sqrt(max(0.0f, wn2));\n"
    "    H[(ulong)(j + 1u) * m + j] = hj1;\n"
    "    st->inv_h_next = (hj1 > 1e-36f) ? (1.0f / hj1) : 0.0f;\n"
    "    for (uint k = 0u; k < j; k++) {\n"
    "        float h0 = H[(ulong)k * m + j];\n"
    "        float h1 = H[(ulong)(k + 1u) * m + j];\n"
    "        float c = cs_vec[k], s = sn_vec[k];\n"
    "        H[(ulong)k * m + j] = fma(c, h0, s * h1);\n"
    "        H[(ulong)(k + 1u) * m + j] = fma(-s, h0, c * h1);\n"
    "    }\n"
    "    float a = H[(ulong)j * m + j];\n"
    "    float b = H[(ulong)(j + 1u) * m + j];\n"
    "    float r = length(float2(a, b));\n"
    "    float c = (r > 1e-36f) ? (a / r) : 1.0f;\n"
    "    float s = (r > 1e-36f) ? (b / r) : 0.0f;\n"
    "    cs_vec[j] = c; sn_vec[j] = s;\n"
    "    H[(ulong)j * m + j] = r;\n"
    "    H[(ulong)(j + 1u) * m + j] = 0.0f;\n"
    "    float gj = g_vec[j];\n"
    "    g_vec[j] = c * gj;\n"
    "    g_vec[j + 1u] = -s * gj;\n"
    "    uint next_it = st->iters + 1u;\n"
    "    st->iters = next_it;\n"
    "    st->cycle_k = j + 1u;\n"
    "    float est = fabs(g_vec[j + 1u]);\n"
    "    if (!isfinite(est) || est <= st->tol || hj1 <= 1e-36f ||\n"
    "        next_it >= p.max_iters || st->cycle_k >= m) {\n"
    "        st->cycle_done = 1u;\n"
    "        if (!isfinite(est)) st->half_conv = 2u;\n"
    "        else if (est <= st->tol || hj1 <= 1e-36f) st->half_conv = 1u;\n"
    "        uint k = st->cycle_k;\n"
    "        for (int row = int(k) - 1; row >= 0; row--) {\n"
    "            float rhs = g_vec[row];\n"
    "            for (uint col = uint(row) + 1u; col < k; col++) {\n"
    "                rhs = fma(-H[(ulong)row * m + col], y_vec[col], rhs);\n"
    "            }\n"
    "            float d = H[(ulong)row * m + uint(row)];\n"
    "            y_vec[row] = (fabs(d) > 1e-36f) ? (rhs / d) : 0.0f;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Normalize V[j+1] = w * inv_h_next and fuse z = M_inv * V[j+1].\n"
    "kernel void gmres_norm_next(\n"
    "    device const float *w [[buffer(0)]],\n"
    "    device const float *m_inv [[buffer(1)]],\n"
    "    device const float *blk_inv [[buffer(2)]],\n"
    "    device float *V [[buffer(3)]],\n"
    "    device float *z [[buffer(4)]],\n"
    "    device const SolverState *st [[buffer(5)]],\n"
    "    constant SolverP &p [[buffer(6)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (st->converged != 0u || st->cycle_done != 0u) return;\n"
    "    const float inv = st->inv_h_next;\n"
    "    device float *Vj1 = V + (ulong)(p.cur_j + 1u) * p.v_stride;\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    if (p.precond_kind == 2u && p.block_size > 1u) {\n"
    "        const uint bs = p.block_size;\n"
    "        for (uint b = gid; b < p.n_blocks; b += gsz) {\n"
    "            uint base = b * bs;\n"
    "            float vl[4], zl[4];\n"
    "            for (uint l = 0u; l < bs; l++) { float vi = w[base + l] * inv; Vj1[base + l] = vi; vl[l] = vi; }\n"
    "            apply_precond_block(m_inv, blk_inv, 2u, bs, base, vl, zl);\n"
    "            for (uint l = 0u; l < bs; l++) z[base + l] = zl[l];\n"
    "        }\n"
    "        uint tail0 = p.n_blocks * bs;\n"
    "        for (uint i = tail0 + gid; i < p.n; i += gsz) {\n"
    "            float vi = w[i] * inv; Vj1[i] = vi; z[i] = m_inv[i] * vi;\n"
    "        }\n"
    "    } else {\n"
    "        const uint n4 = p.n >> 2u;\n"
    "        device const float4 *w4 = (device const float4 *)w;\n"
    "        device const float4 *m4 = (device const float4 *)m_inv;\n"
    "        device float4 *v4 = (device float4 *)Vj1;\n"
    "        device float4 *z4 = (device float4 *)z;\n"
    "        const float4 vi4 = float4(inv);\n"
    "        for (uint i = gid; i < n4; i += gsz) {\n"
    "            float4 vv = w4[i] * vi4;\n"
    "            v4[i] = vv;\n"
    "            z4[i] = (p.precond_kind == 1u) ? (m4[i] * vv) : vv;\n"
    "        }\n"
    "        for (uint i = (n4 << 2u) + gid; i < p.n; i += gsz) {\n"
    "            float vi = w[i] * inv; Vj1[i] = vi;\n"
    "            z[i] = (p.precond_kind == 1u) ? (m_inv[i] * vi) : vi;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// End-of-cycle update: u = V[0..k-1] * y (y cached in TG), x += M_inv * u.\n"
    "// Disjoint state: reads st_in (const), writes st_out (clearing cycle_done).\n"
    "kernel void gmres_update_x(\n"
    "    device const float *V [[buffer(0)]],\n"
    "    device const float *y_vec [[buffer(1)]],\n"
    "    device const float *m_inv [[buffer(2)]],\n"
    "    device const float *blk_inv [[buffer(3)]],\n"
    "    device float *x [[buffer(4)]],\n"
    "    device const SolverState *st_in [[buffer(5)]],\n"
    "    device SolverState *st_out [[buffer(6)]],\n"
    "    constant SolverP &p [[buffer(7)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    if (tgid == 0u && lid == 0u) {\n"
    "        SolverState st = *st_in;\n"
    "        st.cycle_done = 0u;\n"
    "        *st_out = st;\n"
    "    }\n"
    "    if (st_in->converged != 0u) return;\n"
    "    const uint k_cnt = st_in->cycle_k;\n"
    "    if (k_cnt == 0u) return;\n"
    "    threadgroup float sy[256];\n"
    "    if (lid < k_cnt) sy[lid] = y_vec[lid];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const ulong vs = (ulong)p.v_stride;\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    if (p.precond_kind == 2u && p.block_size > 1u) {\n"
    "        const uint bs = p.block_size;\n"
    "        for (uint b = gid; b < p.n_blocks; b += gsz) {\n"
    "            uint base = b * bs;\n"
    "            float ul[4] = {0.0f, 0.0f, 0.0f, 0.0f}, zl[4];\n"
    "            for (uint q = 0u; q < k_cnt; q++) {\n"
    "                float yq = sy[q];\n"
    "                for (uint l = 0u; l < bs; l++) ul[l] = fma(yq, V[(ulong)q * vs + base + l], ul[l]);\n"
    "            }\n"
    "            apply_precond_block(m_inv, blk_inv, 2u, bs, base, ul, zl);\n"
    "            for (uint l = 0u; l < bs; l++) x[base + l] += zl[l];\n"
    "        }\n"
    "        uint tail0 = p.n_blocks * bs;\n"
    "        for (uint i = tail0 + gid; i < p.n; i += gsz) {\n"
    "            float ui = 0.0f;\n"
    "            for (uint q = 0u; q < k_cnt; q++) ui = fma(sy[q], V[(ulong)q * vs + i], ui);\n"
    "            x[i] += m_inv[i] * ui;\n"
    "        }\n"
    "    } else if (p.x_aligned16 != 0u) {\n"
    "        const uint n4 = p.n >> 2u;\n"
    "        device float4 *x4 = (device float4 *)x;\n"
    "        device const float4 *m4 = (device const float4 *)m_inv;\n"
    "        for (uint i = gid; i < n4; i += gsz) {\n"
    "            float4 ui = float4(0.0f);\n"
    "            for (uint q = 0u; q < k_cnt; q++) {\n"
    "                device const float4 *Vq = (device const float4 *)(V + (ulong)q * vs);\n"
    "                ui = fma(float4(sy[q]), Vq[i], ui);\n"
    "            }\n"
    "            x4[i] += (p.precond_kind == 1u) ? (m4[i] * ui) : ui;\n"
    "        }\n"
    "        for (uint i = (n4 << 2u) + gid; i < p.n; i += gsz) {\n"
    "            float ui = 0.0f;\n"
    "            for (uint q = 0u; q < k_cnt; q++) ui = fma(sy[q], V[(ulong)q * vs + i], ui);\n"
    "            x[i] += (p.precond_kind == 1u) ? (m_inv[i] * ui) : ui;\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = gid; i < p.n; i += gsz) {\n"
    "            float ui = 0.0f;\n"
    "            for (uint q = 0u; q < k_cnt; q++) ui = fma(sy[q], V[(ulong)q * vs + i], ui);\n"
    "            x[i] += (p.precond_kind == 1u) ? (m_inv[i] * ui) : ui;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Zero float buffer helper (for fresh x=0 on GPU inner solve).\n"
    "kernel void solver_zero_f32(\n"
    "    device float *dst [[buffer(0)]],\n"
    "    constant SolverP &p [[buffer(1)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint lid [[thread_position_in_threadgroup]]) {\n"
    "    const uint gid = tgid * 256u + lid;\n"
    "    const uint gsz = p.ntg * 256u;\n"
    "    if (p.x_aligned16 != 0u) {\n"
    "        const uint n4 = p.n >> 2u;\n"
    "        device float4 *d4 = (device float4 *)dst;\n"
    "        for (uint i = gid; i < n4; i += gsz) d4[i] = float4(0.0f);\n"
    "        for (uint i = (n4 << 2u) + gid; i < p.n; i += gsz) dst[i] = 0.0f;\n"
    "    } else {\n"
    "        for (uint i = gid; i < p.n; i += gsz) dst[i] = 0.0f;\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & PSOs (Clean ARC Partial-Init Teardown)
// ---------------------------------------------------------------------------

typedef struct solver_gpu_cache {
    uint64_t registry_id;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> spmv_long_chunk;
    id<MTLComputePipelineState> spmv_long_reduce;
    id<MTLComputePipelineState> pcg_init_res;
    id<MTLComputePipelineState> pcg_init_precond;
    id<MTLComputePipelineState> pcg_init_rz;
    id<MTLComputePipelineState> pcg_spmv_dot_1t;
    id<MTLComputePipelineState> pcg_spmv_dot_sub8;
    id<MTLComputePipelineState> pcg_vec_update;
    id<MTLComputePipelineState> pcg_p_update;
    id<MTLComputePipelineState> bicg_init_precond;
    id<MTLComputePipelineState> bicg_spmv_v_1t;
    id<MTLComputePipelineState> bicg_spmv_v_sub8;
    id<MTLComputePipelineState> bicg_s_update;
    id<MTLComputePipelineState> bicg_spmv_t_1t;
    id<MTLComputePipelineState> bicg_spmv_t_sub8;
    id<MTLComputePipelineState> bicg_xr_update;
    id<MTLComputePipelineState> bicg_p_update;
    id<MTLComputePipelineState> gmres_init_cycle;
    id<MTLComputePipelineState> gmres_spmv_1t;
    id<MTLComputePipelineState> gmres_spmv_sub8;
    id<MTLComputePipelineState> gmres_cgs_dots;
    id<MTLComputePipelineState> gmres_reduce_h;
    id<MTLComputePipelineState> gmres_cgs_axpy;
    id<MTLComputePipelineState> gmres_dgks_check;
    id<MTLComputePipelineState> gmres_givens;
    id<MTLComputePipelineState> gmres_norm_next;
    id<MTLComputePipelineState> gmres_update_x;
    id<MTLComputePipelineState> zero_f32;
    struct solver_gpu_cache *next;
} solver_gpu_cache;

static pthread_mutex_t g_solver_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static solver_gpu_cache *g_solver_cache_head = NULL;

static void clear_solver_cache(solver_gpu_cache *c)
{
    if (c == NULL) {
        return;
    }
    c->lib = nil;
    c->spmv_long_chunk = nil;
    c->spmv_long_reduce = nil;
    c->pcg_init_res = nil;
    c->pcg_init_precond = nil;
    c->pcg_init_rz = nil;
    c->pcg_spmv_dot_1t = nil;
    c->pcg_spmv_dot_sub8 = nil;
    c->pcg_vec_update = nil;
    c->pcg_p_update = nil;
    c->bicg_init_precond = nil;
    c->bicg_spmv_v_1t = nil;
    c->bicg_spmv_v_sub8 = nil;
    c->bicg_s_update = nil;
    c->bicg_spmv_t_1t = nil;
    c->bicg_spmv_t_sub8 = nil;
    c->bicg_xr_update = nil;
    c->bicg_p_update = nil;
    c->gmres_init_cycle = nil;
    c->gmres_spmv_1t = nil;
    c->gmres_spmv_sub8 = nil;
    c->gmres_cgs_dots = nil;
    c->gmres_reduce_h = nil;
    c->gmres_cgs_axpy = nil;
    c->gmres_dgks_check = nil;
    c->gmres_givens = nil;
    c->gmres_norm_next = nil;
    c->gmres_update_x = nil;
    c->zero_f32 = nil;
}

static id<MTLComputePipelineState> make_solver_pso(id<MTLDevice> dev,
                                                   id<MTLLibrary> lib,
                                                   NSString *name, char *msg,
                                                   size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "missing solver Metal kernel function");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile solver PSO");
    }
    return pso;
}

static solver_gpu_cache *get_solver_cache(id<MTLDevice> dev, char *msg,
                                          size_t msg_sz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_solver_cache_lock);
    for (solver_gpu_cache *cur = g_solver_cache_head; cur != NULL;
         cur = cur->next) {
        if (cur->registry_id == rid) {
            pthread_mutex_unlock(&g_solver_cache_lock);
            return cur;
        }
    }

    solver_gpu_cache *node = calloc(1u, sizeof *node);
    if (node == NULL) {
        pthread_mutex_unlock(&g_solver_cache_lock);
        set_msg(msg, msg_sz, "out of memory for solver GPU cache");
        return NULL;
    }
    node->registry_id = rid;

    NSString *src = [NSString
        stringWithFormat:@"%s\n%s\n%s", solver_msl_part1, solver_msl_part2,
                         solver_msl_part3];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    node->lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (node->lib == nil) {
        set_msg(msg, msg_sz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile solver Metal library");
        clear_solver_cache(node);
        free(node);
        pthread_mutex_unlock(&g_solver_cache_lock);
        return NULL;
    }

    node->spmv_long_chunk =
        make_solver_pso(dev, node->lib, @"spmv_long_chunk", msg, msg_sz);
    node->spmv_long_reduce =
        make_solver_pso(dev, node->lib, @"spmv_long_reduce", msg, msg_sz);
    node->pcg_init_res =
        make_solver_pso(dev, node->lib, @"pcg_init_res", msg, msg_sz);
    node->pcg_init_precond =
        make_solver_pso(dev, node->lib, @"pcg_init_precond", msg, msg_sz);
    node->pcg_init_rz =
        make_solver_pso(dev, node->lib, @"pcg_init_rz", msg, msg_sz);
    node->pcg_spmv_dot_1t =
        make_solver_pso(dev, node->lib, @"pcg_spmv_dot_1t", msg, msg_sz);
    node->pcg_spmv_dot_sub8 =
        make_solver_pso(dev, node->lib, @"pcg_spmv_dot_sub8", msg, msg_sz);
    node->pcg_vec_update =
        make_solver_pso(dev, node->lib, @"pcg_vec_update", msg, msg_sz);
    node->pcg_p_update =
        make_solver_pso(dev, node->lib, @"pcg_p_update", msg, msg_sz);
    node->bicg_init_precond =
        make_solver_pso(dev, node->lib, @"bicg_init_precond", msg, msg_sz);
    node->bicg_spmv_v_1t =
        make_solver_pso(dev, node->lib, @"bicg_spmv_v_1t", msg, msg_sz);
    node->bicg_spmv_v_sub8 =
        make_solver_pso(dev, node->lib, @"bicg_spmv_v_sub8", msg, msg_sz);
    node->bicg_s_update =
        make_solver_pso(dev, node->lib, @"bicg_s_update", msg, msg_sz);
    node->bicg_spmv_t_1t =
        make_solver_pso(dev, node->lib, @"bicg_spmv_t_1t", msg, msg_sz);
    node->bicg_spmv_t_sub8 =
        make_solver_pso(dev, node->lib, @"bicg_spmv_t_sub8", msg, msg_sz);
    node->bicg_xr_update =
        make_solver_pso(dev, node->lib, @"bicg_xr_update", msg, msg_sz);
    node->bicg_p_update =
        make_solver_pso(dev, node->lib, @"bicg_p_update", msg, msg_sz);
    node->gmres_init_cycle =
        make_solver_pso(dev, node->lib, @"gmres_init_cycle", msg, msg_sz);
    node->gmres_spmv_1t =
        make_solver_pso(dev, node->lib, @"gmres_spmv_1t", msg, msg_sz);
    node->gmres_spmv_sub8 =
        make_solver_pso(dev, node->lib, @"gmres_spmv_sub8", msg, msg_sz);
    node->gmres_cgs_dots =
        make_solver_pso(dev, node->lib, @"gmres_cgs_dots", msg, msg_sz);
    node->gmres_reduce_h =
        make_solver_pso(dev, node->lib, @"gmres_reduce_h", msg, msg_sz);
    node->gmres_cgs_axpy =
        make_solver_pso(dev, node->lib, @"gmres_cgs_axpy", msg, msg_sz);
    node->gmres_dgks_check =
        make_solver_pso(dev, node->lib, @"gmres_dgks_check", msg, msg_sz);
    node->gmres_givens =
        make_solver_pso(dev, node->lib, @"gmres_givens", msg, msg_sz);
    node->gmres_norm_next =
        make_solver_pso(dev, node->lib, @"gmres_norm_next", msg, msg_sz);
    node->gmres_update_x =
        make_solver_pso(dev, node->lib, @"gmres_update_x", msg, msg_sz);
    node->zero_f32 =
        make_solver_pso(dev, node->lib, @"solver_zero_f32", msg, msg_sz);

    const int ok =
        (node->spmv_long_chunk != nil && node->spmv_long_reduce != nil &&
         node->pcg_init_res != nil && node->pcg_init_precond != nil &&
         node->pcg_init_rz != nil && node->pcg_spmv_dot_1t != nil &&
         node->pcg_spmv_dot_sub8 != nil && node->pcg_vec_update != nil &&
         node->pcg_p_update != nil && node->bicg_init_precond != nil &&
         node->bicg_spmv_v_1t != nil && node->bicg_spmv_v_sub8 != nil &&
         node->bicg_s_update != nil && node->bicg_spmv_t_1t != nil &&
         node->bicg_spmv_t_sub8 != nil && node->bicg_xr_update != nil &&
         node->bicg_p_update != nil && node->gmres_init_cycle != nil &&
         node->gmres_spmv_1t != nil && node->gmres_spmv_sub8 != nil &&
         node->gmres_cgs_dots != nil && node->gmres_reduce_h != nil &&
         node->gmres_cgs_axpy != nil && node->gmres_dgks_check != nil &&
         node->gmres_givens != nil &&
         node->gmres_norm_next != nil && node->gmres_update_x != nil &&
         node->zero_f32 != nil);
    if (!ok) {
        clear_solver_cache(node);
        free(node);
        pthread_mutex_unlock(&g_solver_cache_lock);
        return NULL;
    }

    node->next = g_solver_cache_head;
    g_solver_cache_head = node;
    pthread_mutex_unlock(&g_solver_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (callback-free, TSan-clean)
// ---------------------------------------------------------------------------

enum {
    SC_VEC_0 = 0, // r
    SC_VEC_1 = 1, // z / r_hat / w
    SC_VEC_2 = 2, // p
    SC_VEC_3 = 3, // q / p_hat
    SC_VEC_4 = 4, // v
    SC_VEC_5 = 5, // s
    SC_VEC_6 = 6, // s_hat
    SC_VEC_7 = 7, // t
    SC_PART_0 = 8,
    SC_PART_1 = 9,
    SC_PART_2 = 10,
    SC_PART_3 = 11,
    SC_LONG_PART = 12,
    SC_GMRES_V = 13,
    SC_GMRES_META = 14, // H, cs, sn, g, y, h_tmp
    SC_STATE_0 = 15,    // Ping-pong shared gpu_solver_state (128 B)
    SC_STATE_1 = 16,    // Ping-pong shared gpu_solver_state (128 B)
    SC_SLOT_COUNT = 17
};

@interface BmSolverScratch : NSObject {
  @public
    id<MTLBuffer> _buf[SC_SLOT_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmSolverScratch
- (void)dealloc
{
    for (int i = 0; i < SC_SLOT_COUNT; i++) {
        _buf[i] = nil;
    }
}
@end

static int ensure_sc_buf(BmSolverScratch *sc, id<MTLDevice> dev, int slot,
                         size_t bytes, MTLResourceOptions opts)
{
    const size_t need = bytes > 128u ? bytes : 128u;
    if (sc->_buf[slot] == nil || sc->_buf[slot].length < need) {
        sc->_buf[slot] = [dev newBufferWithLength:need options:opts];
    }
    return sc->_buf[slot] != nil;
}

@interface BmSolverScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmSolverScratch *> *_slots;
}
- (BmSolverScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmSolverScratch *)sc;
@end

@implementation BmSolverScratchPool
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

- (BmSolverScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmSolverScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmSolverScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmSolverScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmSolverScratch *)sc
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
// GPU Solver Plan Handle & Private Matrix Upload
// ---------------------------------------------------------------------------

struct bm_gpu_solver {
    bm_solver_desc desc;
    bm_solver_mode mode;
    uint32_t n;
    uint32_t full_nnz;
    uint32_t precond_kind; // 0 = none, 1 = jacobi, 2 = block_jacobi
    uint32_t eff_block_size;
    uint32_t n_blocks;
    uint32_t ntg;
    int use_sub8;
    uint32_t n_long;
    uint32_t n_chunks;
    uint32_t user_batch_k;
    uint32_t hetero_calls;

    bm_cpu_solver *cpu_plan;

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    solver_gpu_cache *cache;

    // Immutable FP32 matrix & preconditioner blitted into private GPU memory.
    id<MTLBuffer> row_ptr_buf;
    id<MTLBuffer> col_idx_buf;
    id<MTLBuffer> values_buf;
    id<MTLBuffer> m_inv_buf;
    id<MTLBuffer> blk_inv_buf;
    id<MTLBuffer> long_chunks_buf;
    id<MTLBuffer> long_rows_buf;
    id<MTLBuffer> dummy_buf;

    BmSolverScratch *sync_scratch;
    BmSolverScratchPool *encode_pool;

    // Reusable buffers for BM_SOLVER_HETERO mixed-precision FP64 refinement.
    void *hetero_r64_raw;
    double *hetero_r64;
    id<MTLBuffer> hetero_rhs32;
    id<MTLBuffer> hetero_dx32;

    pthread_mutex_t lock;
};

static pthread_mutex_t g_solver_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static solver_gpu_cache *lazy_cache_build(bm_gpu_solver *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    solver_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_solver_build_lock);
    if (c->cache == NULL) {
        solver_gpu_cache *built = get_solver_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    solver_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_solver_build_lock);
    return out;
}

static solver_gpu_cache *lazy_cache_get(const bm_gpu_solver *ctx_in)
{
    return lazy_cache_build((bm_gpu_solver *)ctx_in, NULL, 0u);
}

static id<MTLBuffer> upload_private_buf(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q, const void *src,
                                        size_t bytes)
{
    const size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> stg =
        [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> priv =
        [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (stg == nil || priv == nil) {
        return nil;
    }
    memset(stg.contents, 0, sz);
    if (src != NULL && bytes > 0u) {
        memcpy(stg.contents, src, bytes);
    }
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (cb == nil || blit == nil) {
        return nil;
    }
    [blit copyFromBuffer:stg
             sourceOffset:0
                 toBuffer:priv
        destinationOffset:0
                     size:sz];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return nil;
    }
    return priv;
}

static bm_status wait_solver_event_spin(bm_gpu_solver *plan, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + SOLVER_GPU_SPIN_TIMEOUT_NS;
    while (plan->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_solver *plan,
                                        id<MTLCommandBuffer> cb,
                                        int want_timestamps,
                                        double *gpu_ns_accum)
{
    if (want_timestamps) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_accum != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            if (ge > gs && gs > 0.0) {
                *gpu_ns_accum += (ge - gs) * 1e9;
            }
        }
        return BM_OK;
    }
    const uint64_t sig = ++plan->signal;
    [cb encodeSignalEvent:plan->event value:sig];
    [cb commit];
    bm_status st = wait_solver_event_spin(plan, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static uint32_t pick_batch_k(const bm_gpu_solver *plan,
                             const bm_solver_params *params, uint32_t rem)
{
    uint32_t k = SOLVER_GPU_DEFAULT_BATCH_K;
    if (params != NULL && params->batch_k > 0u) {
        k = params->batch_k;
    } else if (plan->user_batch_k > 0u) {
        k = plan->user_batch_k;
    } else {
        k = SOLVER_GPU_DEFAULT_BATCH_K;
    }
    if (k > rem && rem > 0u) {
        k = rem;
    }
    if (k == 0u) {
        k = 1u;
    }
    return k;
}

typedef struct gpu_resolved_params {
    double rtol;
    double atol;
    uint32_t max_iters;
    uint32_t restart_m;
    uint32_t batch_k;
} gpu_resolved_params;

static bm_status resolve_gpu_params(const bm_solver_desc *desc,
                                    const bm_solver_params *params,
                                    gpu_resolved_params *out)
{
    if (params != NULL) {
        bm_status st = bm_solver_params_check(params);
        if (st != BM_OK) {
            return st;
        }
    }
    const double def_rtol = (desc->dtype == BM_SOLVER_F64) ? 1e-10 : 1e-5;
    out->rtol = (params != NULL && params->rtol > 0.0) ? params->rtol : def_rtol;
    out->atol = (params != NULL) ? params->atol : 0.0;

    uint32_t def_max = desc->n;
    if (def_max < 200u) {
        def_max = 200u;
    }
    if (def_max > 2000u) {
        def_max = 2000u;
    }
    out->max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : def_max;

    uint32_t rm =
        (params != NULL && params->restart_m > 0u) ? params->restart_m : 30u;
    if (rm > desc->n) {
        rm = desc->n;
    }
    if (rm == 0u) {
        rm = 1u;
    }
    out->restart_m = rm;
    out->batch_k = (params != NULL) ? params->batch_k : 0u;
    return BM_OK;
}

static bm_status validate_gpu_bx(const bm_gpu_solver *plan, id<MTLBuffer> bb,
                                 size_t b_off, id<MTLBuffer> xb, size_t x_off,
                                 int *any_priv)
{
    if (plan == NULL || bb == nil || xb == nil) {
        return BM_ERR_ARG;
    }
    if (bb.device != plan->dev || xb.device != plan->dev) {
        return BM_ERR_ARG;
    }
    const size_t eb = solver_elem_bytes(plan->desc.dtype);
    const size_t vec_bytes = (size_t)plan->n * eb;
    if (!check_buf_range(bb, b_off, vec_bytes, eb) ||
        !check_buf_range(xb, x_off, vec_bytes, eb) ||
        bufs_overlap(bb, b_off, vec_bytes, xb, x_off, vec_bytes)) {
        return BM_ERR_ARG;
    }
    if (any_priv != NULL) {
        *any_priv = is_buf_private(bb) || is_buf_private(xb);
    }
    return BM_OK;
}

static bm_status ensure_pcg_scratch(const bm_gpu_solver *plan,
                                    BmSolverScratch *sc)
{
    const size_t vec_bytes = ((size_t)plan->n * sizeof(float) + 15u) & ~(size_t)15u;
    const size_t part_bytes = (size_t)plan->ntg * 2u * sizeof(float);
    const size_t lp_bytes =
        (plan->n_chunks > 0u ? (size_t)plan->n_chunks : 1u) * 2u * sizeof(float);
    for (int s = SC_VEC_0; s <= SC_VEC_3; s++) {
        if (!ensure_sc_buf(sc, plan->dev, s, vec_bytes,
                           MTLResourceStorageModePrivate)) {
            return BM_ERR_MEMORY;
        }
    }
    if (!ensure_sc_buf(sc, plan->dev, SC_PART_0, part_bytes,
                       MTLResourceStorageModePrivate) ||
        !ensure_sc_buf(sc, plan->dev, SC_PART_1, part_bytes,
                       MTLResourceStorageModePrivate) ||
        !ensure_sc_buf(sc, plan->dev, SC_PART_2, part_bytes,
                       MTLResourceStorageModePrivate) ||
        !ensure_sc_buf(sc, plan->dev, SC_PART_3, part_bytes,
                       MTLResourceStorageModePrivate) ||
        !ensure_sc_buf(sc, plan->dev, SC_LONG_PART, lp_bytes,
                       MTLResourceStorageModePrivate) ||
        !ensure_sc_buf(sc, plan->dev, SC_STATE_0, sizeof(gpu_solver_state),
                       MTLResourceStorageModeShared) ||
        !ensure_sc_buf(sc, plan->dev, SC_STATE_1, sizeof(gpu_solver_state),
                       MTLResourceStorageModeShared)) {
        return BM_ERR_MEMORY;
    }
    return BM_OK;
}

static bm_status ensure_bicg_scratch(const bm_gpu_solver *plan,
                                     BmSolverScratch *sc)
{
    bm_status st = ensure_pcg_scratch(plan, sc);
    if (st != BM_OK) {
        return st;
    }
    const size_t vec_bytes = ((size_t)plan->n * sizeof(float) + 15u) & ~(size_t)15u;
    for (int s = SC_VEC_4; s <= SC_VEC_7; s++) {
        if (!ensure_sc_buf(sc, plan->dev, s, vec_bytes,
                           MTLResourceStorageModePrivate)) {
            return BM_ERR_MEMORY;
        }
    }
    return BM_OK;
}

static void gmres_meta_layout(uint32_t m, size_t *off_cs_out,
                              size_t *off_sn_out, size_t *off_g_out,
                              size_t *off_y_out, size_t *off_ht_out,
                              size_t *total_bytes_out)
{
    const size_t h_bytes =
        (((size_t)(m + 1u) * (size_t)m * sizeof(float)) + 255u) &
        ~(size_t)255u;
    const size_t vec_bytes =
        (((size_t)(m + 1u) * sizeof(float)) + 255u) & ~(size_t)255u;
    const size_t off_cs = h_bytes;
    const size_t off_sn = off_cs + vec_bytes;
    const size_t off_g = off_sn + vec_bytes;
    const size_t off_y = off_g + vec_bytes;
    const size_t off_ht = off_y + vec_bytes;
    const size_t total = off_ht + vec_bytes;
    if (off_cs_out != NULL) {
        *off_cs_out = off_cs;
    }
    if (off_sn_out != NULL) {
        *off_sn_out = off_sn;
    }
    if (off_g_out != NULL) {
        *off_g_out = off_g;
    }
    if (off_y_out != NULL) {
        *off_y_out = off_y;
    }
    if (off_ht_out != NULL) {
        *off_ht_out = off_ht;
    }
    if (total_bytes_out != NULL) {
        *total_bytes_out = total;
    }
}

static bm_status ensure_gmres_scratch(const bm_gpu_solver *plan,
                                      BmSolverScratch *sc, uint32_t m,
                                      uint32_t *v_stride_out)
{
    bm_status st = ensure_pcg_scratch(plan, sc);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t v_stride = (plan->n + 3u) & ~3u;
    *v_stride_out = v_stride;
    const size_t v_bytes = (size_t)(m + 1u) * (size_t)v_stride * sizeof(float);
    const size_t part_bytes =
        (size_t)(m + 1u) * (size_t)plan->ntg * 2u * sizeof(float);
    // Meta layout (all 256-byte aligned sub-ranges):
    // H[(m+1)*m], cs[m], sn[m], g[m+1], y[m], h_tmp[m+1]
    size_t meta_bytes = 0u;
    gmres_meta_layout(m, NULL, NULL, NULL, NULL, NULL, &meta_bytes);
    if (!ensure_sc_buf(sc, plan->dev, SC_GMRES_V, v_bytes,
                       MTLResourceStorageModePrivate) ||
        !ensure_sc_buf(sc, plan->dev, SC_PART_0, part_bytes,
                       MTLResourceStorageModePrivate) ||
        !ensure_sc_buf(sc, plan->dev, SC_GMRES_META, meta_bytes,
                       MTLResourceStorageModePrivate)) {
        return BM_ERR_MEMORY;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Metal Compute Encoding Helpers (Zero Host Waits)
// ---------------------------------------------------------------------------

static void encode_long_spmv(const bm_gpu_solver *plan,
                             id<MTLComputeCommandEncoder> enc,
                             BmSolverScratch *sc, int state_slot,
                             id<MTLBuffer> x_buf, size_t x_off,
                             id<MTLBuffer> y_buf, size_t y_off,
                             const gpu_solver_params *pr)
{
    if (plan->n_long == 0u || plan->n_chunks == 0u) {
        return;
    }
    [enc setComputePipelineState:lazy_cache_get(plan)->spmv_long_chunk];
    [enc setBuffer:plan->col_idx_buf offset:0 atIndex:0];
    [enc setBuffer:plan->values_buf offset:0 atIndex:1];
    [enc setBuffer:x_buf offset:x_off atIndex:2];
    [enc setBuffer:plan->long_chunks_buf offset:0 atIndex:3];
    [enc setBuffer:sc->_buf[SC_LONG_PART] offset:0 atIndex:4];
    [enc setBuffer:sc->_buf[state_slot] offset:0 atIndex:5];
    [enc setBytes:pr length:sizeof *pr atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(plan->n_chunks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(plan)->spmv_long_reduce];
    [enc setBuffer:plan->long_rows_buf offset:0 atIndex:0];
    [enc setBuffer:sc->_buf[SC_LONG_PART] offset:0 atIndex:1];
    [enc setBuffer:y_buf offset:y_off atIndex:2];
    [enc setBuffer:sc->_buf[state_slot] offset:0 atIndex:3];
    [enc setBytes:pr length:sizeof *pr atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(plan->n_long, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1)];
}

static gpu_solver_params make_gpu_params(const bm_gpu_solver *plan, float rtol,
                                         float atol, uint32_t max_iters,
                                         uint32_t m, uint32_t v_stride,
                                         size_t x_off)
{
    gpu_solver_params pr;
    memset(&pr, 0, sizeof pr);
    pr.n = plan->n;
    pr.nnz = plan->full_nnz;
    pr.precond_kind = plan->precond_kind;
    pr.block_size = plan->eff_block_size;
    pr.n_blocks = plan->n_blocks;
    pr.ntg = plan->ntg;
    pr.has_long = (plan->n_long > 0u) ? 1u : 0u;
    pr.max_iters = max_iters;
    pr.rtol = rtol;
    pr.atol = atol;
    pr.m = m;
    pr.v_stride = v_stride;
    pr.n_long = plan->n_long;
    pr.n_chunks = plan->n_chunks;
    pr.x_aligned16 = ((x_off & 15u) == 0u) ? 1u : 0u;
    return pr;
}

static void encode_pcg_init(const bm_gpu_solver *plan, id<MTLCommandBuffer> cb,
                            BmSolverScratch *sc, id<MTLBuffer> bb, size_t b_off,
                            id<MTLBuffer> xb, size_t x_off, int zero_x,
                            const gpu_solver_params *pr)
{
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit fillBuffer:sc->_buf[SC_STATE_0]
               range:NSMakeRange(0, sizeof(gpu_solver_state))
               value:0];
    [blit fillBuffer:sc->_buf[SC_STATE_1]
               range:NSMakeRange(0, sizeof(gpu_solver_state))
               value:0];
    [blit endEncoding];

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (zero_x) {
        [enc setComputePipelineState:lazy_cache_get(plan)->zero_f32];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBytes:pr length:sizeof *pr atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(plan->ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1)];
    }
    if (!zero_x && plan->n_long > 0u) {
        encode_long_spmv(plan, enc, sc, SC_STATE_0, xb, x_off,
                         sc->_buf[SC_VEC_3], 0, pr);
    } else if (zero_x && plan->n_long > 0u) {
        [enc setComputePipelineState:lazy_cache_get(plan)->zero_f32];
        [enc setBuffer:sc->_buf[SC_VEC_3] offset:0 atIndex:0];
        [enc setBytes:pr length:sizeof *pr atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(plan->ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1)];
    }

    [enc setComputePipelineState:lazy_cache_get(plan)->pcg_init_res];
    [enc setBuffer:plan->row_ptr_buf offset:0 atIndex:0];
    [enc setBuffer:plan->col_idx_buf offset:0 atIndex:1];
    [enc setBuffer:plan->values_buf offset:0 atIndex:2];
    [enc setBuffer:bb offset:b_off atIndex:3];
    [enc setBuffer:xb offset:x_off atIndex:4];
    [enc setBuffer:sc->_buf[SC_VEC_0] offset:0 atIndex:5];
    [enc setBuffer:sc->_buf[SC_VEC_3] offset:0 atIndex:6];
    [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:7];
    [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:8];
    [enc setBytes:pr length:sizeof *pr atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(plan->ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(plan)->pcg_init_precond];
    [enc setBuffer:sc->_buf[SC_VEC_0] offset:0 atIndex:0];
    [enc setBuffer:plan->m_inv_buf offset:0 atIndex:1];
    [enc setBuffer:plan->blk_inv_buf offset:0 atIndex:2];
    [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:3];
    [enc setBuffer:sc->_buf[SC_VEC_2] offset:0 atIndex:4];
    [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:5];
    [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:6];
    [enc setBuffer:sc->_buf[SC_PART_2] offset:0 atIndex:7];
    [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:8];
    [enc setBytes:pr length:sizeof *pr atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(plan->ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(plan)->pcg_init_rz];
    [enc setBuffer:sc->_buf[SC_PART_2] offset:0 atIndex:0];
    [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:1];
    [enc setBytes:pr length:sizeof *pr atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1)];
    [enc endEncoding];
}

static void encode_pcg_steps(const bm_gpu_solver *plan, id<MTLCommandBuffer> cb,
                             BmSolverScratch *sc, id<MTLBuffer> xb,
                             size_t x_off, uint32_t steps,
                             const gpu_solver_params *pr)
{
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    id<MTLComputePipelineState> spmv_pso = plan->use_sub8
                                               ? lazy_cache_get(plan)->pcg_spmv_dot_sub8
                                               : lazy_cache_get(plan)->pcg_spmv_dot_1t;
    const MTLSize grid = MTLSizeMake(plan->ntg, 1, 1);
    const MTLSize tg = MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1);

    for (uint32_t s = 0u; s < steps; s++) {
        encode_long_spmv(plan, enc, sc, SC_STATE_0, sc->_buf[SC_VEC_2], 0,
                         sc->_buf[SC_VEC_3], 0, pr);

        [enc setComputePipelineState:spmv_pso];
        [enc setBuffer:plan->row_ptr_buf offset:0 atIndex:0];
        [enc setBuffer:plan->col_idx_buf offset:0 atIndex:1];
        [enc setBuffer:plan->values_buf offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[SC_VEC_2] offset:0 atIndex:3];
        [enc setBuffer:sc->_buf[SC_VEC_3] offset:0 atIndex:4];
        [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:5];
        [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:6];
        [enc setBytes:pr length:sizeof *pr atIndex:7];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [enc setComputePipelineState:lazy_cache_get(plan)->pcg_vec_update];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:sc->_buf[SC_VEC_2] offset:0 atIndex:1];
        [enc setBuffer:sc->_buf[SC_VEC_0] offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[SC_VEC_3] offset:0 atIndex:3];
        [enc setBuffer:plan->m_inv_buf offset:0 atIndex:4];
        [enc setBuffer:plan->blk_inv_buf offset:0 atIndex:5];
        [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:6];
        [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:7];
        [enc setBuffer:sc->_buf[SC_PART_2] offset:0 atIndex:8];
        [enc setBuffer:sc->_buf[SC_PART_3] offset:0 atIndex:9];
        [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:10];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:11];
        [enc setBytes:pr length:sizeof *pr atIndex:12];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [enc setComputePipelineState:lazy_cache_get(plan)->pcg_p_update];
        [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[SC_VEC_2] offset:0 atIndex:1];
        [enc setBuffer:sc->_buf[SC_PART_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[SC_PART_3] offset:0 atIndex:3];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:4];
        [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:5];
        [enc setBytes:pr length:sizeof *pr atIndex:6];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
    [enc endEncoding];
}

static void encode_bicg_init(const bm_gpu_solver *plan, id<MTLCommandBuffer> cb,
                             BmSolverScratch *sc, id<MTLBuffer> bb,
                             size_t b_off, id<MTLBuffer> xb, size_t x_off,
                             int zero_x, const gpu_solver_params *pr)
{
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit fillBuffer:sc->_buf[SC_STATE_0]
               range:NSMakeRange(0, sizeof(gpu_solver_state))
               value:0];
    [blit fillBuffer:sc->_buf[SC_STATE_1]
               range:NSMakeRange(0, sizeof(gpu_solver_state))
               value:0];
    [blit endEncoding];

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (zero_x) {
        [enc setComputePipelineState:lazy_cache_get(plan)->zero_f32];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBytes:pr length:sizeof *pr atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(plan->ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1)];
    }
    if (!zero_x && plan->n_long > 0u) {
        encode_long_spmv(plan, enc, sc, SC_STATE_0, xb, x_off,
                         sc->_buf[SC_VEC_4], 0, pr);
    } else if (zero_x && plan->n_long > 0u) {
        [enc setComputePipelineState:lazy_cache_get(plan)->zero_f32];
        [enc setBuffer:sc->_buf[SC_VEC_4] offset:0 atIndex:0];
        [enc setBytes:pr length:sizeof *pr atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(plan->ntg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1)];
    }

    [enc setComputePipelineState:lazy_cache_get(plan)->pcg_init_res];
    [enc setBuffer:plan->row_ptr_buf offset:0 atIndex:0];
    [enc setBuffer:plan->col_idx_buf offset:0 atIndex:1];
    [enc setBuffer:plan->values_buf offset:0 atIndex:2];
    [enc setBuffer:bb offset:b_off atIndex:3];
    [enc setBuffer:xb offset:x_off atIndex:4];
    [enc setBuffer:sc->_buf[SC_VEC_0] offset:0 atIndex:5];
    [enc setBuffer:sc->_buf[SC_VEC_4] offset:0 atIndex:6];
    [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:7];
    [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:8];
    [enc setBytes:pr length:sizeof *pr atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(plan->ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(plan)->bicg_init_precond];
    [enc setBuffer:sc->_buf[SC_VEC_0] offset:0 atIndex:0];
    [enc setBuffer:plan->m_inv_buf offset:0 atIndex:1];
    [enc setBuffer:plan->blk_inv_buf offset:0 atIndex:2];
    [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:3]; // r_hat
    [enc setBuffer:sc->_buf[SC_VEC_2] offset:0 atIndex:4]; // p
    [enc setBuffer:sc->_buf[SC_VEC_3] offset:0 atIndex:5]; // p_hat
    [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:6];
    [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:7];
    [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:8];
    [enc setBytes:pr length:sizeof *pr atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(plan->ntg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1)];
    [enc endEncoding];
}

static void encode_bicg_steps(const bm_gpu_solver *plan,
                              id<MTLCommandBuffer> cb, BmSolverScratch *sc,
                              id<MTLBuffer> xb, size_t x_off, uint32_t steps,
                              const gpu_solver_params *pr)
{
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    id<MTLComputePipelineState> spmv_v = plan->use_sub8
                                             ? lazy_cache_get(plan)->bicg_spmv_v_sub8
                                             : lazy_cache_get(plan)->bicg_spmv_v_1t;
    id<MTLComputePipelineState> spmv_t = plan->use_sub8
                                             ? lazy_cache_get(plan)->bicg_spmv_t_sub8
                                             : lazy_cache_get(plan)->bicg_spmv_t_1t;
    const MTLSize grid = MTLSizeMake(plan->ntg, 1, 1);
    const MTLSize tg = MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1);

    for (uint32_t s = 0u; s < steps; s++) {
        encode_long_spmv(plan, enc, sc, SC_STATE_0, sc->_buf[SC_VEC_3], 0,
                         sc->_buf[SC_VEC_4], 0, pr);

        [enc setComputePipelineState:spmv_v];
        [enc setBuffer:plan->row_ptr_buf offset:0 atIndex:0];
        [enc setBuffer:plan->col_idx_buf offset:0 atIndex:1];
        [enc setBuffer:plan->values_buf offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[SC_VEC_3] offset:0 atIndex:3];
        [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:4];
        [enc setBuffer:sc->_buf[SC_VEC_4] offset:0 atIndex:5];
        [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:6];
        [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:7];
        [enc setBytes:pr length:sizeof *pr atIndex:8];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [enc setComputePipelineState:lazy_cache_get(plan)->bicg_s_update];
        [enc setBuffer:sc->_buf[SC_VEC_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[SC_VEC_4] offset:0 atIndex:1];
        [enc setBuffer:plan->m_inv_buf offset:0 atIndex:2];
        [enc setBuffer:plan->blk_inv_buf offset:0 atIndex:3];
        [enc setBuffer:sc->_buf[SC_VEC_5] offset:0 atIndex:4];
        [enc setBuffer:sc->_buf[SC_VEC_6] offset:0 atIndex:5];
        [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:6];
        [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:7];
        [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:8];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:9];
        [enc setBytes:pr length:sizeof *pr atIndex:10];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        encode_long_spmv(plan, enc, sc, SC_STATE_1, sc->_buf[SC_VEC_6], 0,
                         sc->_buf[SC_VEC_7], 0, pr);

        [enc setComputePipelineState:spmv_t];
        [enc setBuffer:plan->row_ptr_buf offset:0 atIndex:0];
        [enc setBuffer:plan->col_idx_buf offset:0 atIndex:1];
        [enc setBuffer:plan->values_buf offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[SC_VEC_6] offset:0 atIndex:3];
        [enc setBuffer:sc->_buf[SC_VEC_5] offset:0 atIndex:4];
        [enc setBuffer:sc->_buf[SC_VEC_3] offset:0 atIndex:5];
        [enc setBuffer:xb offset:x_off atIndex:6];
        [enc setBuffer:sc->_buf[SC_VEC_7] offset:0 atIndex:7];
        [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:8];
        [enc setBuffer:sc->_buf[SC_PART_2] offset:0 atIndex:9];
        [enc setBuffer:sc->_buf[SC_PART_3] offset:0 atIndex:10];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:11];
        [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:12];
        [enc setBytes:pr length:sizeof *pr atIndex:13];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [enc setComputePipelineState:lazy_cache_get(plan)->bicg_xr_update];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBuffer:sc->_buf[SC_VEC_0] offset:0 atIndex:1];
        [enc setBuffer:sc->_buf[SC_VEC_3] offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[SC_VEC_6] offset:0 atIndex:3];
        [enc setBuffer:sc->_buf[SC_VEC_5] offset:0 atIndex:4];
        [enc setBuffer:sc->_buf[SC_VEC_7] offset:0 atIndex:5];
        [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:6];
        [enc setBuffer:sc->_buf[SC_PART_2] offset:0 atIndex:7];
        [enc setBuffer:sc->_buf[SC_PART_3] offset:0 atIndex:8];
        [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:9];
        [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:10];
        [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:11];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:12];
        [enc setBytes:pr length:sizeof *pr atIndex:13];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [enc setComputePipelineState:lazy_cache_get(plan)->bicg_p_update];
        [enc setBuffer:sc->_buf[SC_VEC_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[SC_VEC_4] offset:0 atIndex:1];
        [enc setBuffer:plan->m_inv_buf offset:0 atIndex:2];
        [enc setBuffer:plan->blk_inv_buf offset:0 atIndex:3];
        [enc setBuffer:sc->_buf[SC_VEC_2] offset:0 atIndex:4];
        [enc setBuffer:sc->_buf[SC_VEC_3] offset:0 atIndex:5];
        [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:6];
        [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:7];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:8];
        [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:9];
        [enc setBytes:pr length:sizeof *pr atIndex:10];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }
    [enc endEncoding];
}

// Encodes ONE complete m-step restarted GMRES cycle into cb (zero host syncs).
static void encode_gmres_cycle(const bm_gpu_solver *plan,
                               id<MTLCommandBuffer> cb, BmSolverScratch *sc,
                               id<MTLBuffer> bb, size_t b_off, id<MTLBuffer> xb,
                               size_t x_off, int is_first_cb, int zero_x,
                               const gpu_solver_params *pr_in)
{
    const uint32_t m = pr_in->m;
    const size_t off_H = 0u;
    size_t off_cs = 0u, off_sn = 0u, off_g = 0u, off_y = 0u, off_ht = 0u;
    gmres_meta_layout(m, &off_cs, &off_sn, &off_g, &off_y, &off_ht, NULL);

    if (is_first_cb) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:sc->_buf[SC_STATE_0]
                   range:NSMakeRange(0, sizeof(gpu_solver_state))
                   value:0];
        [blit fillBuffer:sc->_buf[SC_STATE_1]
                   range:NSMakeRange(0, sizeof(gpu_solver_state))
                   value:0];
        [blit endEncoding];
    }

    gpu_solver_params pr = *pr_in;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const MTLSize grid = MTLSizeMake(plan->ntg, 1, 1);
    const MTLSize tg = MTLSizeMake(SOLVER_GPU_TG_SIZE, 1, 1);
    id<MTLComputePipelineState> spmv_pso = plan->use_sub8
                                               ? lazy_cache_get(plan)->gmres_spmv_sub8
                                               : lazy_cache_get(plan)->gmres_spmv_1t;

    if (is_first_cb && zero_x) {
        [enc setComputePipelineState:lazy_cache_get(plan)->zero_f32];
        [enc setBuffer:xb offset:x_off atIndex:0];
        [enc setBytes:&pr length:sizeof pr atIndex:1];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }

    // True residual r = b - A*x at start of cycle.
    if (!(is_first_cb && zero_x) && plan->n_long > 0u) {
        encode_long_spmv(plan, enc, sc, SC_STATE_0, xb, x_off,
                         sc->_buf[SC_VEC_3], 0, &pr);
    } else if (is_first_cb && zero_x && plan->n_long > 0u) {
        [enc setComputePipelineState:lazy_cache_get(plan)->zero_f32];
        [enc setBuffer:sc->_buf[SC_VEC_3] offset:0 atIndex:0];
        [enc setBytes:&pr length:sizeof pr atIndex:1];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }

    [enc setComputePipelineState:lazy_cache_get(plan)->pcg_init_res];
    [enc setBuffer:plan->row_ptr_buf offset:0 atIndex:0];
    [enc setBuffer:plan->col_idx_buf offset:0 atIndex:1];
    [enc setBuffer:plan->values_buf offset:0 atIndex:2];
    [enc setBuffer:bb offset:b_off atIndex:3];
    [enc setBuffer:xb offset:x_off atIndex:4];
    [enc setBuffer:sc->_buf[SC_VEC_0] offset:0 atIndex:5];
    [enc setBuffer:sc->_buf[SC_VEC_3] offset:0 atIndex:6];
    [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:7];
    [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:8];
    [enc setBytes:&pr length:sizeof pr atIndex:9];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

    [enc setComputePipelineState:lazy_cache_get(plan)->gmres_init_cycle];
    [enc setBuffer:sc->_buf[SC_VEC_0] offset:0 atIndex:0];
    [enc setBuffer:plan->m_inv_buf offset:0 atIndex:1];
    [enc setBuffer:plan->blk_inv_buf offset:0 atIndex:2];
    [enc setBuffer:sc->_buf[SC_GMRES_V] offset:0 atIndex:3];
    [enc setBuffer:sc->_buf[SC_VEC_2] offset:0 atIndex:4]; // z
    [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_g atIndex:5];
    [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:6];
    [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:7];
    [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:8];
    [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:9];
    [enc setBytes:&pr length:sizeof pr atIndex:10];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

    for (uint32_t j = 0u; j < m; j++) {
        pr.cur_j = j;
        pr.pad0 = 0u;
        pr.pad1 = 0u;
        const uint32_t y_slices = (j + 8u) / 8u;

        // w = A * z fused with ||w_old||_2^2 -> SC_PART_1
        encode_long_spmv(plan, enc, sc, SC_STATE_1, sc->_buf[SC_VEC_2], 0,
                         sc->_buf[SC_VEC_1], 0, &pr);
        [enc setComputePipelineState:spmv_pso];
        [enc setBuffer:plan->row_ptr_buf offset:0 atIndex:0];
        [enc setBuffer:plan->col_idx_buf offset:0 atIndex:1];
        [enc setBuffer:plan->values_buf offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[SC_VEC_2] offset:0 atIndex:3];
        [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:4]; // w
        [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:5];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:6];
        [enc setBytes:&pr length:sizeof pr atIndex:7];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        // CGS Pass 1: dots -> reduce -> axpy + ||w_new||_2^2 -> SC_PART_2
        [enc setComputePipelineState:lazy_cache_get(plan)->gmres_cgs_dots];
        [enc setBuffer:sc->_buf[SC_GMRES_V] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:1];
        [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(plan->ntg, y_slices, 1)
            threadsPerThreadgroup:tg];

        pr.pad0 = 0u; // store H[k, j]
        pr.pad1 = 0u;
        [enc setComputePipelineState:lazy_cache_get(plan)->gmres_reduce_h];
        [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_ht atIndex:1];
        [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_H atIndex:2];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(j + 1u, 1, 1)
            threadsPerThreadgroup:tg];

        pr.pad0 = 1u; // axpy + ||w_new||_2^2 -> SC_PART_2
        pr.pad1 = 0u;
        [enc setComputePipelineState:lazy_cache_get(plan)->gmres_cgs_axpy];
        [enc setBuffer:sc->_buf[SC_GMRES_V] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_ht atIndex:1];
        [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[SC_PART_2] offset:0 atIndex:3];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof pr atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        // DGKS conditional check: reorth = (||w_new||^2 < 0.25 * ||w_old||^2)
        [enc setComputePipelineState:lazy_cache_get(plan)->gmres_dgks_check];
        [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[SC_PART_2] offset:0 atIndex:1];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:2];
        [enc setBytes:&pr length:sizeof pr atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg];

        // CGS Pass 2 (conditional DGKS reorthogonalization): skipped if reorth == 0
        pr.pad1 = 1u;
        [enc setComputePipelineState:lazy_cache_get(plan)->gmres_cgs_dots];
        [enc setBuffer:sc->_buf[SC_GMRES_V] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:1];
        [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(plan->ntg, y_slices, 1)
            threadsPerThreadgroup:tg];

        pr.pad0 = 1u; // add into H[k, j]
        pr.pad1 = 1u;
        [enc setComputePipelineState:lazy_cache_get(plan)->gmres_reduce_h];
        [enc setBuffer:sc->_buf[SC_PART_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_ht atIndex:1];
        [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_H atIndex:2];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:3];
        [enc setBytes:&pr length:sizeof pr atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(j + 1u, 1, 1)
            threadsPerThreadgroup:tg];

        pr.pad0 = 1u; // axpy + ||w_new2||_2^2 -> SC_PART_1
        pr.pad1 = 1u;
        [enc setComputePipelineState:lazy_cache_get(plan)->gmres_cgs_axpy];
        [enc setBuffer:sc->_buf[SC_GMRES_V] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_ht atIndex:1];
        [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:2];
        [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:3];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:4];
        [enc setBytes:&pr length:sizeof pr atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        // Givens rotation + convergence check + optional back-sub
        pr.pad1 = 0u;
        [enc setComputePipelineState:lazy_cache_get(plan)->gmres_givens];
        [enc setBuffer:sc->_buf[SC_PART_1] offset:0 atIndex:0];
        [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_H atIndex:1];
        [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_cs atIndex:2];
        [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_sn atIndex:3];
        [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_g atIndex:4];
        [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_y atIndex:5];
        [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:6];
        [enc setBytes:&pr length:sizeof pr atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg];

        if (j + 1u < m) {
            [enc setComputePipelineState:lazy_cache_get(plan)->gmres_norm_next];
            [enc setBuffer:sc->_buf[SC_VEC_1] offset:0 atIndex:0];
            [enc setBuffer:plan->m_inv_buf offset:0 atIndex:1];
            [enc setBuffer:plan->blk_inv_buf offset:0 atIndex:2];
            [enc setBuffer:sc->_buf[SC_GMRES_V] offset:0 atIndex:3];
            [enc setBuffer:sc->_buf[SC_VEC_2] offset:0 atIndex:4];
            [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:5];
            [enc setBytes:&pr length:sizeof pr atIndex:6];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
    }

    // End-of-cycle update x += M_inv * (V * y), copying state back to SC_STATE_0.
    [enc setComputePipelineState:lazy_cache_get(plan)->gmres_update_x];
    [enc setBuffer:sc->_buf[SC_GMRES_V] offset:0 atIndex:0];
    [enc setBuffer:sc->_buf[SC_GMRES_META] offset:off_y atIndex:1];
    [enc setBuffer:plan->m_inv_buf offset:0 atIndex:2];
    [enc setBuffer:plan->blk_inv_buf offset:0 atIndex:3];
    [enc setBuffer:xb offset:x_off atIndex:4];
    [enc setBuffer:sc->_buf[SC_STATE_1] offset:0 atIndex:5];
    [enc setBuffer:sc->_buf[SC_STATE_0] offset:0 atIndex:6];
    [enc setBytes:&pr length:sizeof pr atIndex:7];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
}

// ---------------------------------------------------------------------------
// Public Create / Free / Batch-K API
// ---------------------------------------------------------------------------

bm_status bm_gpu_solver_create(void *device, void *queue, bm_solver_mode mode,
                               const bm_solver_desc *desc,
                               const uint32_t *row_ptr,
                               const uint32_t *col_idx, const void *values,
                               bm_gpu_solver **out, char *message,
                               size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    if (mode != BM_SOLVER_AUTO && mode != BM_SOLVER_GPU &&
        mode != BM_SOLVER_CPU && mode != BM_SOLVER_HETERO) {
        set_msg(message, message_size, "invalid solver mode");
        return BM_ERR_ARG;
    }
    bm_status st = bm_solver_structure_check(desc, row_ptr, col_idx);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid solver descriptor or CSR");
        return st;
    }
    if (desc->nnz > 0u && values == NULL) {
        set_msg(message, message_size, "values is NULL with nnz > 0");
        return BM_ERR_ARG;
    }
    if (desc->dtype == BM_SOLVER_F64 && mode == BM_SOLVER_GPU) {
        set_msg(message, message_size,
                "BM_SOLVER_F64 is unsupported on pure BM_SOLVER_GPU");
        return BM_ERR_UNSUPPORTED;
    }

    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev != nil && q != nil && q.device != dev) {
        set_msg(message, message_size, "queue device does not match device");
        return BM_ERR_ARG;
    }
    if (dev == nil) {
        dev = (q != nil) ? q.device : MTLCreateSystemDefaultDevice();
    }
    if (dev == nil) {
        set_msg(message, message_size, "no Metal device available");
        return BM_ERR_METAL;
    }
    if (q == nil) {
        q = [dev newCommandQueue];
    }
    if (q == nil) {
        set_msg(message, message_size, "failed to create Metal command queue");
        return BM_ERR_METAL;
    }


    // Build paired CPU plan (also validates finiteness, expands symmetric CSR,
    // and builds exact Jacobi / Block-Jacobi preconditioner once).
    bm_cpu_solver *cpu_plan = NULL;
    st = bm_cpu_solver_create(desc, row_ptr, col_idx, values, 0u, &cpu_plan);
    if (st != BM_OK) {
        set_msg(message, message_size, "failed to create paired CPU solver");
        return st;
    }

    bm_cpu_solver_view view;
    bm_cpu_solver_get_view(cpu_plan, &view);

    bm_gpu_solver *plan = calloc(1u, sizeof *plan);
    if (plan == NULL) {
        bm_cpu_solver_free(cpu_plan);
        set_msg(message, message_size, "out of memory for bm_gpu_solver");
        return BM_ERR_MEMORY;
    }
    plan->desc = *desc;
    plan->mode = mode;
    plan->n = view.n;
    plan->full_nnz = view.full_nnz;
    plan->eff_block_size = view.eff_block_size;
    plan->n_blocks = view.n_blocks;
    if (desc->precond == BM_SOLVER_PRECOND_NONE) {
        plan->precond_kind = 0u;
    } else if (view.eff_block_size > 1u && view.n_blocks > 0u) {
        plan->precond_kind = 2u;
    } else {
        plan->precond_kind = 1u;
    }
    plan->ntg = SOLVER_GPU_NTG;
    if (plan->n < SOLVER_GPU_TG_SIZE) {
        plan->ntg = 1u;
    } else {
        uint32_t max_tg = (plan->n + SOLVER_GPU_TG_SIZE - 1u) / SOLVER_GPU_TG_SIZE;
        if (max_tg < plan->ntg) {
            plan->ntg = max_tg;
        }
    }

    // Classify row degrees: choose sub8 for medium-degree grids (e.g. 27-pt)
    // and split hub rows (>= 513 nnz) into 2-pass chunked long-row SpMV.
    uint32_t max_deg = 0u;
    uint32_t n_long = 0u;
    uint64_t n_chunks = 0ull;
    for (uint32_t r = 0u; r < view.n; r++) {
        uint32_t d = view.row_ptr[r + 1u] - view.row_ptr[r];
        if (d > max_deg) {
            max_deg = d;
        }
        if (d >= SOLVER_GPU_LONG_MIN) {
            n_long++;
            n_chunks += (d + SOLVER_GPU_LONG_CHUNK - 1u) / SOLVER_GPU_LONG_CHUNK;
        }
    }
    const double avg_deg = (view.n > 0u) ? ((double)view.full_nnz / view.n) : 0.0;
    plan->use_sub8 = (avg_deg >= 14.0 && plan->n >= 4096u) ? 1 : 0;
    plan->n_long = n_long;
    plan->n_chunks = (uint32_t)n_chunks;

    plan->cpu_plan = cpu_plan;
    plan->dev = dev;
    plan->queue = q;
    plan->event = [dev newSharedEvent];
    plan->dummy_buf =
        [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];
    plan->sync_scratch = [[BmSolverScratch alloc] init];
    plan->encode_pool = [[BmSolverScratchPool alloc] init];
    pthread_mutex_init(&plan->lock, NULL);

    if (plan->event == nil || plan->dummy_buf == nil ||
        plan->sync_scratch == nil || plan->encode_pool == nil) {
        bm_gpu_solver_free(plan);
        set_msg(message, message_size, "failed to create Metal sync objects");
        return BM_ERR_METAL;
    }

    // Build FP32 copies of values / preconditioner for GPU (exact cast for F64).
    float *tmp_val = NULL;
    const float *val32_src = view.val_f32;
    if (desc->dtype == BM_SOLVER_F64 && view.full_nnz > 0u) {
        tmp_val = malloc((size_t)view.full_nnz * sizeof(float));
        if (tmp_val == NULL) {
            bm_gpu_solver_free(plan);
            return BM_ERR_MEMORY;
        }
        for (uint32_t p = 0u; p < view.full_nnz; p++) {
            tmp_val[p] = (float)view.val_f64[p];
        }
        val32_src = tmp_val;
    }

    float *tmp_minv = NULL;
    const float *minv32_src = view.m_inv_f32;
    if (plan->precond_kind != 0u && desc->dtype == BM_SOLVER_F64) {
        tmp_minv = malloc((size_t)view.n * sizeof(float));
        if (tmp_minv == NULL) {
            free(tmp_val);
            bm_gpu_solver_free(plan);
            return BM_ERR_MEMORY;
        }
        for (uint32_t i = 0u; i < view.n; i++) {
            tmp_minv[i] = (float)view.m_inv_f64[i];
        }
        minv32_src = tmp_minv;
    }

    float *tmp_binv = NULL;
    const float *binv32_src = view.blk_inv_f32;
    const size_t blk_cnt =
        (size_t)view.n_blocks * view.eff_block_size * view.eff_block_size;
    if (plan->precond_kind == 2u && desc->dtype == BM_SOLVER_F64 &&
        blk_cnt > 0u) {
        tmp_binv = malloc(blk_cnt * sizeof(float));
        if (tmp_binv == NULL) {
            free(tmp_val);
            free(tmp_minv);
            bm_gpu_solver_free(plan);
            return BM_ERR_MEMORY;
        }
        for (size_t i = 0u; i < blk_cnt; i++) {
            tmp_binv[i] = (float)view.blk_inv_f64[i];
        }
        binv32_src = tmp_binv;
    }

    plan->row_ptr_buf = upload_private_buf(
        dev, q, view.row_ptr, ((size_t)view.n + 1u) * sizeof(uint32_t));
    plan->col_idx_buf =
        (view.full_nnz > 0u)
            ? upload_private_buf(dev, q, view.col_idx,
                                 (size_t)view.full_nnz * sizeof(uint32_t))
            : plan->dummy_buf;
    plan->values_buf =
        (view.full_nnz > 0u)
            ? upload_private_buf(dev, q, val32_src,
                                 (size_t)view.full_nnz * sizeof(float))
            : plan->dummy_buf;
    plan->m_inv_buf =
        (plan->precond_kind != 0u)
            ? upload_private_buf(dev, q, minv32_src,
                                 (size_t)view.n * sizeof(float))
            : plan->dummy_buf;
    plan->blk_inv_buf =
        (plan->precond_kind == 2u && blk_cnt > 0u)
            ? upload_private_buf(dev, q, binv32_src, blk_cnt * sizeof(float))
            : plan->dummy_buf;

    free(tmp_val);
    free(tmp_minv);
    free(tmp_binv);

    if (plan->row_ptr_buf == nil || plan->col_idx_buf == nil ||
        plan->values_buf == nil || plan->m_inv_buf == nil ||
        plan->blk_inv_buf == nil) {
        bm_gpu_solver_free(plan);
        set_msg(message, message_size, "failed to upload private CSR buffers");
        return BM_ERR_METAL;
    }

    if (n_long > 0u && n_chunks > 0ull) {
        gpu_long_row *lrows = malloc((size_t)n_long * sizeof *lrows);
        gpu_long_chunk *lchunks = malloc((size_t)n_chunks * sizeof *lchunks);
        if (lrows == NULL || lchunks == NULL) {
            free(lrows);
            free(lchunks);
            bm_gpu_solver_free(plan);
            return BM_ERR_MEMORY;
        }
        uint32_t li = 0u, ci = 0u;
        for (uint32_t r = 0u; r < view.n; r++) {
            uint32_t ks = view.row_ptr[r], ke = view.row_ptr[r + 1u];
            if (ke - ks >= SOLVER_GPU_LONG_MIN) {
                uint32_t c0 = ci;
                for (uint32_t p = ks; p < ke; p += SOLVER_GPU_LONG_CHUNK) {
                    uint32_t pe = p + SOLVER_GPU_LONG_CHUNK;
                    if (pe > ke) {
                        pe = ke;
                    }
                    lchunks[ci].nz_start = p;
                    lchunks[ci].nz_end = pe;
                    ci++;
                }
                lrows[li].row = r;
                lrows[li].c_start = c0;
                lrows[li].c_count = ci - c0;
                li++;
            }
        }
        plan->long_rows_buf =
            upload_private_buf(dev, q, lrows, (size_t)n_long * sizeof *lrows);
        plan->long_chunks_buf = upload_private_buf(
            dev, q, lchunks, (size_t)n_chunks * sizeof *lchunks);
        free(lrows);
        free(lchunks);
        if (plan->long_rows_buf == nil || plan->long_chunks_buf == nil) {
            bm_gpu_solver_free(plan);
            return BM_ERR_METAL;
        }
    } else {
        plan->long_rows_buf = plan->dummy_buf;
        plan->long_chunks_buf = plan->dummy_buf;
    }

    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_SOLVER_CPU && mode != BM_SOLVER_AUTO &&
        lazy_cache_build(plan, message, message_size) == NULL) {
        bm_gpu_solver_free(plan);
        return BM_ERR_METAL;
    }
    *out = plan;
    return BM_OK;
}

void bm_gpu_solver_free(bm_gpu_solver *plan)
{
    if (plan == NULL) {
        return;
    }
    bm_cpu_solver_free(plan->cpu_plan);
    free(plan->hetero_r64_raw);
    plan->hetero_r64_raw = NULL;
    plan->hetero_r64 = NULL;
    plan->hetero_rhs32 = nil;
    plan->hetero_dx32 = nil;
    plan->sync_scratch = nil;
    plan->encode_pool = nil;
    plan->row_ptr_buf = nil;
    plan->col_idx_buf = nil;
    plan->values_buf = nil;
    plan->m_inv_buf = nil;
    plan->blk_inv_buf = nil;
    plan->long_chunks_buf = nil;
    plan->long_rows_buf = nil;
    plan->dummy_buf = nil;
    plan->event = nil;
    plan->queue = nil;
    plan->dev = nil;
    pthread_mutex_destroy(&plan->lock);
    free(plan);
}

bm_status bm_gpu_solver_set_batch_k(bm_gpu_solver *plan, uint32_t batch_k)
{
    if (plan == NULL || batch_k > BM_SOLVER_MAX_BATCH_K) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&plan->lock);
    plan->user_batch_k = batch_k;
    pthread_mutex_unlock(&plan->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Composable Zero-Wait Single-CB Encoders (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_solver_pcg_encode(bm_gpu_solver *plan, void *cb_ptr,
                                   void *b_buf, size_t b_off, void *x_buf,
                                   size_t x_off, const bm_solver_params *params)
{
    if (plan == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    if (plan->desc.dtype == BM_SOLVER_F64) {
        return BM_ERR_UNSUPPORTED;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
    if (cb.device != plan->dev) {
        return BM_ERR_ARG;
    }
    bm_status st = validate_gpu_bx(plan, bb, b_off, xb, x_off, NULL);
    if (st != BM_OK) {
        return st;
    }
    gpu_resolved_params rp;
    st = resolve_gpu_params(&plan->desc, params, &rp);
    if (st != BM_OK) {
        return st;
    }

    BmSolverScratch *sc = [plan->encode_pool borrowForDevice:plan->dev];
    if (sc == nil) {
        return BM_ERR_METAL;
    }
    st = ensure_pcg_scratch(plan, sc);
    if (st != BM_OK) {
        [plan->encode_pool recycle:sc];
        return st;
    }

    const uint32_t steps = rp.max_iters < 512u ? rp.max_iters : 512u;
    const gpu_solver_params pr = make_gpu_params(
        plan, (float)(0.90 * rp.rtol), (float)rp.atol, rp.max_iters, 0u, 0u,
        x_off);
    encode_pcg_init(plan, cb, sc, bb, b_off, xb, x_off, 0, &pr);
    encode_pcg_steps(plan, cb, sc, xb, x_off, steps, &pr);

    const uint64_t next_sig = sc.doneSig + 1u;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    [plan->encode_pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_solver_bicgstab_encode(bm_gpu_solver *plan, void *cb_ptr,
                                        void *b_buf, size_t b_off, void *x_buf,
                                        size_t x_off,
                                        const bm_solver_params *params)
{
    if (plan == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    if (plan->desc.dtype == BM_SOLVER_F64) {
        return BM_ERR_UNSUPPORTED;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
    if (cb.device != plan->dev) {
        return BM_ERR_ARG;
    }
    bm_status st = validate_gpu_bx(plan, bb, b_off, xb, x_off, NULL);
    if (st != BM_OK) {
        return st;
    }
    gpu_resolved_params rp;
    st = resolve_gpu_params(&plan->desc, params, &rp);
    if (st != BM_OK) {
        return st;
    }

    BmSolverScratch *sc = [plan->encode_pool borrowForDevice:plan->dev];
    if (sc == nil) {
        return BM_ERR_METAL;
    }
    st = ensure_bicg_scratch(plan, sc);
    if (st != BM_OK) {
        [plan->encode_pool recycle:sc];
        return st;
    }

    const uint32_t steps = rp.max_iters < 512u ? rp.max_iters : 512u;
    const gpu_solver_params pr = make_gpu_params(
        plan, (float)(0.90 * rp.rtol), (float)rp.atol, rp.max_iters, 0u, 0u,
        x_off);
    encode_bicg_init(plan, cb, sc, bb, b_off, xb, x_off, 0, &pr);
    encode_bicg_steps(plan, cb, sc, xb, x_off, steps, &pr);

    const uint64_t next_sig = sc.doneSig + 1u;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    [plan->encode_pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_solver_gmres_encode(bm_gpu_solver *plan, void *cb_ptr,
                                     void *b_buf, size_t b_off, void *x_buf,
                                     size_t x_off,
                                     const bm_solver_params *params)
{
    if (plan == NULL || cb_ptr == NULL) {
        return BM_ERR_ARG;
    }
    if (plan->desc.dtype == BM_SOLVER_F64) {
        return BM_ERR_UNSUPPORTED;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
    if (cb.device != plan->dev) {
        return BM_ERR_ARG;
    }
    bm_status st = validate_gpu_bx(plan, bb, b_off, xb, x_off, NULL);
    if (st != BM_OK) {
        return st;
    }
    gpu_resolved_params rp;
    st = resolve_gpu_params(&plan->desc, params, &rp);
    if (st != BM_OK) {
        return st;
    }

    BmSolverScratch *sc = [plan->encode_pool borrowForDevice:plan->dev];
    if (sc == nil) {
        return BM_ERR_METAL;
    }
    uint32_t v_stride = 0u;
    st = ensure_gmres_scratch(plan, sc, rp.restart_m, &v_stride);
    if (st != BM_OK) {
        [plan->encode_pool recycle:sc];
        return st;
    }

    uint32_t cycles = (rp.max_iters + rp.restart_m - 1u) / rp.restart_m;
    if (cycles > 16u) {
        cycles = 16u;
    }
    const gpu_solver_params pr = make_gpu_params(
        plan, (float)(0.92 * rp.rtol), (float)rp.atol, rp.max_iters,
        rp.restart_m, v_stride, x_off);
    for (uint32_t cy = 0u; cy < cycles; cy++) {
        encode_gmres_cycle(plan, cb, sc, bb, b_off, xb, x_off, cy == 0u, 0,
                           &pr);
    }

    const uint64_t next_sig = sc.doneSig + 1u;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    [plan->encode_pool recycle:sc];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Synchronous Pure-GPU Runners (PCG, BiCGSTAB, GMRES — Locked)
// ---------------------------------------------------------------------------

static bm_status gpu_measure_true_res_locked(bm_gpu_solver *plan,
                                             BmSolverScratch *sc,
                                             id<MTLBuffer> bb, id<MTLBuffer> xb,
                                             int want_ts, double *gpu_ns_accum,
                                             double *rnorm_out,
                                             double *bnorm_out)
{
    const gpu_solver_params pr =
        make_gpu_params(plan, 0.0f, 0.0f, 1u, 0u, 0u, 0u);
    id<MTLCommandBuffer> cb = [plan->queue commandBuffer];
    if (cb == nil) {
        return BM_ERR_METAL;
    }
    encode_pcg_init(plan, cb, sc, bb, 0, xb, 0, 0, &pr);
    bm_status st = commit_and_wait_locked(plan, cb, want_ts, gpu_ns_accum);
    if (st != BM_OK) {
        return st;
    }
    const gpu_solver_state *sv =
        (const gpu_solver_state *)sc->_buf[SC_STATE_0].contents;
    double rn2 = (double)sv->rnorm2_hi + (double)sv->rnorm2_lo;
    double bn2 = (double)sv->bnorm2_hi + (double)sv->bnorm2_lo;
    if (rnorm_out != NULL) {
        *rnorm_out = sqrt(rn2 > 0.0 ? rn2 : 0.0);
    }
    if (bnorm_out != NULL) {
        *bnorm_out = sqrt(bn2 > 0.0 ? bn2 : 0.0);
    }
    return BM_OK;
}

static bm_status gpu_run_pcg_locked(bm_gpu_solver *plan, id<MTLBuffer> bb,
                                    id<MTLBuffer> xb, int zero_x, int x_is_zero,
                                    int skip_true_res,
                                    const bm_solver_params *raw_params,
                                    const gpu_resolved_params *rp, int want_ts,
                                    bm_solver_info *info)
{
    BmSolverScratch *sc = plan->sync_scratch;
    bm_status st = ensure_pcg_scratch(plan, sc);
    if (st != BM_OK) {
        return st;
    }

    double gpu_ns = 0.0;
    uint32_t total_iters = 0u;
    int converged = 0;
    double denom = 1.0;
    double true_rn = 0.0;
    const float inner_rtol = (float)(0.90 * rp->rtol);
    int resets = 0;

    for (;;) {
        const uint32_t rem =
            (rp->max_iters > total_iters) ? (rp->max_iters - total_iters) : 0u;
        const uint32_t first_k =
            (rem > 0u) ? pick_batch_k(plan, raw_params, rem) : 0u;
        gpu_solver_params pr =
            make_gpu_params(plan, inner_rtol, (float)rp->atol, rem, 0u, 0u, 0u);
        gpu_solver_params pr_init = pr;
        pr_init.pad2 = (resets == 0 && (zero_x || x_is_zero)) ? 1u : 0u;

        // Combine init + first K iterations in ONE single command buffer!
        id<MTLCommandBuffer> cb = [plan->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        encode_pcg_init(plan, cb, sc, bb, 0, xb, 0, (resets == 0 && zero_x),
                        &pr_init);
        if (first_k > 0u) {
            encode_pcg_steps(plan, cb, sc, xb, 0, first_k, &pr);
        }
        st = commit_and_wait_locked(plan, cb, want_ts, &gpu_ns);
        if (st != BM_OK) {
            return st;
        }

        const gpu_solver_state *sv =
            (const gpu_solver_state *)sc->_buf[SC_STATE_0].contents;
        if (resets == 0) {
            denom = (sv->denom > 0.0f) ? (double)sv->denom : 1.0;
        }
        uint32_t run_iters = sv->iters;
        uint32_t state_conv = sv->converged;

        while (state_conv == 0u && run_iters < rem) {
            const uint32_t k = pick_batch_k(plan, raw_params, rem - run_iters);
            id<MTLCommandBuffer> cb2 = [plan->queue commandBuffer];
            if (cb2 == nil) {
                return BM_ERR_METAL;
            }
            encode_pcg_steps(plan, cb2, sc, xb, 0, k, &pr);
            st = commit_and_wait_locked(plan, cb2, want_ts, &gpu_ns);
            if (st != BM_OK) {
                return st;
            }
            run_iters = sv->iters;
            state_conv = sv->converged;
        }
        total_iters += run_iters;

        if (skip_true_res) {
            double rn2 = (double)sv->rnorm2_hi + (double)sv->rnorm2_lo;
            true_rn = sqrt(rn2 > 0.0 ? rn2 : 0.0);
            converged = (state_conv == 1u) ? 1 : 0;
            break;
        }

        // Verify exact true residual after solve stops.
        double bn_chk = 0.0;
        st = gpu_measure_true_res_locked(plan, sc, bb, xb, want_ts, &gpu_ns,
                                         &true_rn, &bn_chk);
        if (st != BM_OK) {
            return st;
        }
        if (resets == 0 && total_iters == 0u) {
            denom = (bn_chk > 0.0) ? bn_chk : ((true_rn > 0.0) ? true_rn : 1.0);
        }
        const double target = rp->rtol * denom + rp->atol;
        if (isfinite(true_rn) && true_rn <= target) {
            converged = 1;
            break;
        }
        if (state_conv == 1u && total_iters < rp->max_iters && resets < 2 &&
            plan->full_nnz > 0u) {
            // Recursive residual drifted slightly below true residual; restart.
            resets++;
            continue;
        }
        converged = 0;
        break;
    }

    if (info != NULL) {
        info->iters = total_iters;
        info->rel_residual = (denom > 0.0) ? (true_rn / denom) : 0.0;
        info->converged = converged;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

static bm_status gpu_run_bicg_locked(bm_gpu_solver *plan, id<MTLBuffer> bb,
                                     id<MTLBuffer> xb, int zero_x,
                                     int x_is_zero, int skip_true_res,
                                     const bm_solver_params *raw_params,
                                     const gpu_resolved_params *rp, int want_ts,
                                     bm_solver_info *info)
{
    BmSolverScratch *sc = plan->sync_scratch;
    bm_status st = ensure_bicg_scratch(plan, sc);
    if (st != BM_OK) {
        return st;
    }

    double gpu_ns = 0.0;
    uint32_t total_iters = 0u;
    int converged = 0;
    double denom = 1.0;
    double true_rn = 0.0;
    const float inner_rtol = (float)(0.90 * rp->rtol);
    int resets = 0;

    for (;;) {
        const uint32_t rem =
            (rp->max_iters > total_iters) ? (rp->max_iters - total_iters) : 0u;
        const uint32_t first_k =
            (rem > 0u) ? pick_batch_k(plan, raw_params, rem) : 0u;
        gpu_solver_params pr =
            make_gpu_params(plan, inner_rtol, (float)rp->atol, rem, 0u, 0u, 0u);
        gpu_solver_params pr_init = pr;
        pr_init.pad2 = (resets == 0 && (zero_x || x_is_zero)) ? 1u : 0u;

        id<MTLCommandBuffer> cb = [plan->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        encode_bicg_init(plan, cb, sc, bb, 0, xb, 0, (resets == 0 && zero_x),
                         &pr_init);
        if (first_k > 0u) {
            encode_bicg_steps(plan, cb, sc, xb, 0, first_k, &pr);
        }
        st = commit_and_wait_locked(plan, cb, want_ts, &gpu_ns);
        if (st != BM_OK) {
            return st;
        }

        const gpu_solver_state *sv =
            (const gpu_solver_state *)sc->_buf[SC_STATE_0].contents;
        if (resets == 0) {
            denom = (sv->denom > 0.0f) ? (double)sv->denom : 1.0;
        }
        uint32_t run_iters = sv->iters;
        uint32_t state_conv = sv->converged;

        while (state_conv == 0u && run_iters < rem) {
            const uint32_t k = pick_batch_k(plan, raw_params, rem - run_iters);
            id<MTLCommandBuffer> cb2 = [plan->queue commandBuffer];
            if (cb2 == nil) {
                return BM_ERR_METAL;
            }
            encode_bicg_steps(plan, cb2, sc, xb, 0, k, &pr);
            st = commit_and_wait_locked(plan, cb2, want_ts, &gpu_ns);
            if (st != BM_OK) {
                return st;
            }
            run_iters = sv->iters;
            state_conv = sv->converged;
        }
        total_iters += run_iters;

        if (skip_true_res) {
            double rn2 = (double)sv->rnorm2_hi + (double)sv->rnorm2_lo;
            true_rn = sqrt(rn2 > 0.0 ? rn2 : 0.0);
            converged = (state_conv == 1u) ? 1 : 0;
            break;
        }

        double bn_chk = 0.0;
        st = gpu_measure_true_res_locked(plan, sc, bb, xb, want_ts, &gpu_ns,
                                         &true_rn, &bn_chk);
        if (st != BM_OK) {
            return st;
        }
        if (resets == 0 && total_iters == 0u) {
            denom = (bn_chk > 0.0) ? bn_chk : ((true_rn > 0.0) ? true_rn : 1.0);
        }
        const double target = rp->rtol * denom + rp->atol;
        if (isfinite(true_rn) && true_rn <= target) {
            converged = 1;
            break;
        }
        if (state_conv == 1u && total_iters < rp->max_iters && resets < 2 &&
            plan->full_nnz > 0u) {
            resets++;
            continue;
        }
        converged = 0;
        break;
    }

    if (info != NULL) {
        info->iters = total_iters;
        info->rel_residual = (denom > 0.0) ? (true_rn / denom) : 0.0;
        info->converged = converged;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

static bm_status gpu_run_gmres_locked(bm_gpu_solver *plan, id<MTLBuffer> bb,
                                      id<MTLBuffer> xb, int zero_x,
                                      int x_is_zero, int skip_true_res,
                                      const gpu_resolved_params *rp,
                                      int want_ts, bm_solver_info *info)
{
    BmSolverScratch *sc = plan->sync_scratch;
    uint32_t v_stride = 0u;
    bm_status st = ensure_gmres_scratch(plan, sc, rp->restart_m, &v_stride);
    if (st != BM_OK) {
        return st;
    }

    double gpu_ns = 0.0;
    gpu_solver_params pr = make_gpu_params(
        plan, (float)(0.92 * rp->rtol), (float)rp->atol, rp->max_iters,
        rp->restart_m, v_stride, 0u);

    int first_cb = 1;
    uint32_t total_iters = 0u;
    double denom = 1.0;
    double true_rn = 0.0;
    int measured_true = 0;
    int fast_conv = 0;
    uint32_t cycles_cap = (rp->max_iters + rp->restart_m - 1u) / rp->restart_m + 2u;
    for (uint32_t cy = 0u; cy < cycles_cap; cy++) {
        id<MTLCommandBuffer> cb = [plan->queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        pr.pad2 = (first_cb && (zero_x || x_is_zero)) ? 1u : 0u;
        encode_gmres_cycle(plan, cb, sc, bb, 0, xb, 0, first_cb,
                           (first_cb && zero_x), &pr);
        first_cb = 0;
        st = commit_and_wait_locked(plan, cb, want_ts, &gpu_ns);
        if (st != BM_OK) {
            return st;
        }
        const gpu_solver_state *sv =
            (const gpu_solver_state *)sc->_buf[SC_STATE_0].contents;
        total_iters = sv->iters;
        denom = (sv->denom > 0.0f) ? (double)sv->denom : 1.0;
        if (sv->converged != 0u || sv->iters >= rp->max_iters ||
            sv->half_conv == 2u) {
            fast_conv = (sv->converged == 1u) ? 1 : 0;
            break;
        }
        if (sv->half_conv == 1u) {
            if (skip_true_res) {
                fast_conv = 1;
                measured_true = 1;
                break;
            }
            // Givens estimate hit tol: verify exact true residual now without
            // encoding another full m-step cycle CB.
            double bn_chk = 0.0;
            st = gpu_measure_true_res_locked(plan, sc, bb, xb, want_ts, &gpu_ns,
                                             &true_rn, &bn_chk);
            if (st != BM_OK) {
                return st;
            }
            if (total_iters == 0u) {
                denom = (bn_chk > 0.0) ? bn_chk
                                       : ((true_rn > 0.0) ? true_rn : 1.0);
            }
            const double target = rp->rtol * denom + rp->atol;
            if (isfinite(true_rn) && true_rn <= target) {
                measured_true = 1;
                fast_conv = 1;
                break;
            }
            // True residual not yet below target: restore state so next cycle
            // continues cleanly from total_iters with original denom/tol.
            gpu_solver_state *sm =
                (gpu_solver_state *)sc->_buf[SC_STATE_0].contents;
            memset(sm, 0, sizeof *sm);
            sm->iters = total_iters;
            sm->denom = (float)denom;
            sm->tol = (float)(0.92 * rp->rtol * denom + rp->atol);
            sm->first_cycle = 1u;
        }
    }

    if (!measured_true && !skip_true_res) {
        double bn_chk = 0.0;
        st = gpu_measure_true_res_locked(plan, sc, bb, xb, want_ts, &gpu_ns,
                                         &true_rn, &bn_chk);
        if (st != BM_OK) {
            return st;
        }
        if (total_iters == 0u) {
            denom = (bn_chk > 0.0) ? bn_chk : ((true_rn > 0.0) ? true_rn : 1.0);
        }
        const double target = rp->rtol * denom + rp->atol;
        fast_conv = (isfinite(true_rn) && true_rn <= target) ? 1 : 0;
    }

    if (info != NULL) {
        info->iters = total_iters;
        info->rel_residual = (denom > 0.0) ? (true_rn / denom) : 0.0;
        info->converged = fast_conv;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Whole-Machine Mixed-Precision FP64 Iterative Refinement (CPU FP64 + GPU FP32)
// ---------------------------------------------------------------------------

enum {
    SOLVER_ALG_PCG = 0,
    SOLVER_ALG_BICGSTAB = 1,
    SOLVER_ALG_GMRES = 2
};

static bm_status ensure_hetero_f64_bufs(bm_gpu_solver *plan)
{
    if (plan->hetero_r64 == NULL) {
        void *p = NULL;
        // Add +640 B lead skew so r64 avoids L1D/L2 set aliasing with
        // page-aligned b64 and x64 on power-of-two grids (e.g. 64^3).
        size_t sz =
            (((size_t)plan->n * sizeof(double) + 127u) & ~(size_t)127u) + 640u;
        if (posix_memalign(&p, 128u, sz) != 0) {
            return BM_ERR_MEMORY;
        }
        plan->hetero_r64_raw = p;
        plan->hetero_r64 = (double *)((uint8_t *)p + 640u);
    }
    const size_t f32_sz =
        ((size_t)plan->n * sizeof(float) > 128u) ? (size_t)plan->n * sizeof(float) : 128u;
    if (plan->hetero_rhs32 == nil || plan->hetero_rhs32.length < f32_sz) {
        plan->hetero_rhs32 =
            [plan->dev newBufferWithLength:f32_sz
                                   options:MTLResourceStorageModeShared];
    }
    if (plan->hetero_dx32 == nil || plan->hetero_dx32.length < f32_sz) {
        plan->hetero_dx32 =
            [plan->dev newBufferWithLength:f32_sz
                                   options:MTLResourceStorageModeShared];
    }
    if (plan->hetero_rhs32 == nil || plan->hetero_dx32 == nil) {
        return BM_ERR_MEMORY;
    }
    return BM_OK;
}

static int check_finite_and_zero_f64(const double *b, const double *x,
                                     uint32_t n, int *x_zero_out)
{
    const uint64_t *bu = (const uint64_t *)b;
    const uint64_t *xu = (const uint64_t *)x;
    const uint64x2_t emask = vdupq_n_u64(0x7ff0000000000000ull);
    const uint64x2_t amask = vdupq_n_u64(0x7fffffffffffffffull);
    uint64x2_t bad = vdupq_n_u64(0ull);
    uint64x2_t xnz = vdupq_n_u64(0ull);
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        uint64x2_t b0 = vld1q_u64(bu + i);
        uint64x2_t b1 = vld1q_u64(bu + i + 2u);
        uint64x2_t x0 = vld1q_u64(xu + i);
        uint64x2_t x1 = vld1q_u64(xu + i + 2u);
        bad = vorrq_u64(bad, vceqq_u64(vandq_u64(b0, emask), emask));
        bad = vorrq_u64(bad, vceqq_u64(vandq_u64(b1, emask), emask));
        bad = vorrq_u64(bad, vceqq_u64(vandq_u64(x0, emask), emask));
        bad = vorrq_u64(bad, vceqq_u64(vandq_u64(x1, emask), emask));
        xnz = vorrq_u64(xnz, vandq_u64(vorrq_u64(x0, x1), amask));
    }
    if (vmaxvq_u32(vreinterpretq_u32_u64(bad)) != 0u) {
        return 0;
    }
    uint64_t nz = (uint64_t)vmaxvq_u32(vreinterpretq_u32_u64(xnz));
    for (; i < n; i++) {
        if (!isfinite(b[i]) || !isfinite(x[i])) {
            return 0;
        }
        if (x[i] != 0.0) {
            nz |= 1ull;
        }
    }
    *x_zero_out = (nz == 0ull);
    return 1;
}

static int check_finite_and_zero_f32(const float *b, const float *x, uint32_t n,
                                     int *x_zero_out)
{
    const uint32_t *bu = (const uint32_t *)b;
    const uint32_t *xu = (const uint32_t *)x;
    const uint32x4_t emask = vdupq_n_u32(0x7f800000u);
    const uint32x4_t amask = vdupq_n_u32(0x7fffffffu);
    uint32x4_t bad = vdupq_n_u32(0u);
    uint32x4_t xnz = vdupq_n_u32(0u);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        uint32x4_t b0 = vld1q_u32(bu + i);
        uint32x4_t b1 = vld1q_u32(bu + i + 4u);
        uint32x4_t x0 = vld1q_u32(xu + i);
        uint32x4_t x1 = vld1q_u32(xu + i + 4u);
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(b0, emask), emask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(b1, emask), emask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(x0, emask), emask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(x1, emask), emask));
        xnz = vorrq_u32(xnz, vandq_u32(vorrq_u32(x0, x1), amask));
    }
    if (vmaxvq_u32(bad) != 0u) {
        return 0;
    }
    uint32_t nz = vmaxvq_u32(xnz);
    for (; i < n; i++) {
        if (!isfinite(b[i]) || !isfinite(x[i])) {
            return 0;
        }
        if (x[i] != 0.0f) {
            nz |= 1u;
        }
    }
    *x_zero_out = (nz == 0u);
    return 1;
}

static bm_status hetero_run_f64_locked(bm_gpu_solver *plan, int alg,
                                       const double *b64, double *x64,
                                       const bm_solver_params *raw_params,
                                       const gpu_resolved_params *rp,
                                       bm_solver_info *info)
{
    int x_is_zero = 0;
    if (!check_finite_and_zero_f64(b64, x64, plan->n, &x_is_zero)) {
        return BM_ERR_NONFINITE;
    }

    bm_status st = ensure_hetero_f64_bufs(plan);
    if (st != BM_OK) {
        return st;
    }

    // Use waitUntilCompleted on calls 0..3 (calibration window) or when caller
    // requests diagnostics via info != NULL.
    const int cal_wait = (plan->hetero_calls < 4u) || (info != NULL);
    plan->hetero_calls++;

    double *r64 = plan->hetero_r64;
    float *rhs32 = (float *)plan->hetero_rhs32.contents;
    const float *dx32 = (const float *)plan->hetero_dx32.contents;

    double rnorm = 0.0, bnorm = 0.0;
    bm_cpu_solver_hetero_step_f64(plan->cpu_plan, b64, x64, r64, NULL, 0.0, 0,
                                  x_is_zero, 0.0, rhs32, &rnorm, &bnorm);

    const double denom =
        (bnorm > 0.0) ? bnorm : ((rnorm > 0.0) ? rnorm : 1.0);
    const double tol = rp->rtol * denom + rp->atol;

    uint32_t total_iters = 0u;
    double total_gpu_ns = 0.0;
    int converged = 0;

    if (rnorm <= tol) {
        converged = 1;
        goto finish;
    }
    if (plan->full_nnz == 0u) {
        converged = 0;
        goto finish;
    }

    int need_cpu_fallback = 0;
    const uint32_t max_outer = 12u;
    uint32_t first_outer_iters = 0u;

    for (uint32_t outer = 0u; outer < max_outer && total_iters < rp->max_iters;
         outer++) {
        const uint32_t rem = rp->max_iters - total_iters;
        // Reserve budget for CPU FP64 fallback if FP32 stalls on ill-conditioned A.
        uint32_t inner_cap = rp->max_iters / 2u;
        if (inner_cap < 256u) {
            inner_cap = 256u;
        }
        if (outer > 0u && first_outer_iters > 0u) {
            uint32_t scaled = first_outer_iters * 3u;
            if (scaled < 64u) {
                scaled = 64u;
            }
            if (scaled < inner_cap) {
                inner_cap = scaled;
            }
        }
        const uint32_t inner_max = (rem < inner_cap) ? rem : inner_cap;

        const double need = tol / rnorm;
        // Reach 1e-10 in 2 outer FP32 solves (~1e-5 each) and 1e-12 in 3 outer
        // solves, staying safely above the FP32 recursive-residual drift floor.
        double inner_rtol = 0.35 * need;
        if (inner_rtol < 1e-5) {
            inner_rtol = 1e-5;
        }
        if (inner_rtol > 0.1) {
            inner_rtol = 0.1;
        }

        gpu_resolved_params irp = *rp;
        irp.rtol = inner_rtol;
        irp.atol = 0.0;
        irp.max_iters = inner_max;

        bm_solver_info iinfo;
        memset(&iinfo, 0, sizeof iinfo);

        if (alg == SOLVER_ALG_PCG) {
            st = gpu_run_pcg_locked(plan, plan->hetero_rhs32, plan->hetero_dx32,
                                    1, 1, 1, raw_params, &irp, cal_wait,
                                    &iinfo);
        } else if (alg == SOLVER_ALG_BICGSTAB) {
            st = gpu_run_bicg_locked(plan, plan->hetero_rhs32,
                                     plan->hetero_dx32, 1, 1, 1, raw_params,
                                     &irp, cal_wait, &iinfo);
        } else {
            st = gpu_run_gmres_locked(plan, plan->hetero_rhs32,
                                      plan->hetero_dx32, 1, 1, 1, &irp,
                                      cal_wait, &iinfo);
        }
        if (st != BM_OK) {
            return st;
        }
        total_iters += iinfo.iters;
        total_gpu_ns += iinfo.gpu_ns;
        if (outer == 0u) {
            first_outer_iters = iinfo.iters;
        }

        const double old_rnorm = rnorm;
        double new_rnorm = 0.0;
        bm_cpu_solver_hetero_step_f64(plan->cpu_plan, b64, x64, r64, dx32,
                                      old_rnorm, 1, 0, tol, rhs32, &new_rnorm,
                                      NULL);

        if (isfinite(new_rnorm) && new_rnorm <= tol) {
            rnorm = new_rnorm;
            converged = 1;
            break;
        }

        // Automatic fallback to exact 10-core CPU FP64 when ill-conditioning
        // prevents FP32 inner convergence or stalls residual reduction.
        if (!iinfo.converged || !isfinite(new_rnorm) ||
            new_rnorm >= 0.75 * old_rnorm) {
            if (!isfinite(new_rnorm) || new_rnorm >= old_rnorm) {
                // Roll back the non-improving FP32 update before CPU handoff.
                for (uint32_t i = 0u; i < plan->n; i++) {
                    x64[i] = fma(-old_rnorm, (double)dx32[i], x64[i]);
                }
                rnorm = old_rnorm;
            } else {
                rnorm = new_rnorm;
            }
            need_cpu_fallback = 1;
            break;
        }
        rnorm = new_rnorm;
    }

    if (!converged && (need_cpu_fallback || total_iters < rp->max_iters)) {
        const uint32_t rem =
            (rp->max_iters > total_iters) ? (rp->max_iters - total_iters) : 0u;
        if (rem > 0u) {
            bm_solver_params cp;
            memset(&cp, 0, sizeof cp);
            cp.rtol = rp->rtol;
            cp.atol = rp->atol;
            cp.max_iters = rem;
            cp.restart_m = rp->restart_m;
            bm_solver_info cinfo;
            memset(&cinfo, 0, sizeof cinfo);
            if (alg == SOLVER_ALG_PCG) {
                st = bm_cpu_solver_pcg(plan->cpu_plan, b64, x64, &cp, &cinfo);
            } else if (alg == SOLVER_ALG_BICGSTAB) {
                st = bm_cpu_solver_bicgstab(plan->cpu_plan, b64, x64, &cp,
                                            &cinfo);
            } else {
                st = bm_cpu_solver_gmres(plan->cpu_plan, b64, x64, &cp, &cinfo);
            }
            if (st != BM_OK) {
                return st;
            }
            total_iters += cinfo.iters;
            converged = cinfo.converged;
            rnorm = cinfo.rel_residual * denom;
        }
    }

finish:
    if (info != NULL) {
        info->iters = total_iters;
        info->rel_residual = (denom > 0.0) ? (rnorm / denom) : 0.0;
        info->converged = converged;
        info->gpu_ns = total_gpu_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Synchronous Dispatchers (AUTO, GPU, CPU, HETERO)
// ---------------------------------------------------------------------------

static bm_status solver_dispatch_sync(bm_gpu_solver *plan, int alg, void *b_buf,
                                      void *x_buf,
                                      const bm_solver_params *params,
                                      bm_solver_info *info)
{
    if (plan == NULL) {
        return BM_ERR_ARG;
    }
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_buf;
    id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
    int any_priv = 0;
    bm_status st = validate_gpu_bx(plan, bb, 0u, xb, 0u, &any_priv);
    if (st != BM_OK) {
        return st;
    }
    gpu_resolved_params rp;
    st = resolve_gpu_params(&plan->desc, params, &rp);
    if (st != BM_OK) {
        return st;
    }

    // Strict MTLStorageModePrivate enforcement across modes.
    bm_solver_mode eff = plan->mode;
    if (eff == BM_SOLVER_CPU || eff == BM_SOLVER_HETERO) {
        if (any_priv) {
            return BM_ERR_ARG;
        }
    } else if (eff == BM_SOLVER_AUTO) {
        if (plan->desc.dtype == BM_SOLVER_F64) {
            if (any_priv) {
                return BM_ERR_ARG;
            }
            if (plan->n <= SOLVER_AUTO_F64_CPU_MAX_N &&
                plan->full_nnz <= SOLVER_AUTO_F64_CPU_MAX_NNZ) {
                eff = BM_SOLVER_CPU;
            } else {
                eff = BM_SOLVER_HETERO;
            }
        } else {
            if (any_priv) {
                eff = BM_SOLVER_GPU;
            } else if (plan->n <= SOLVER_AUTO_CPU_MAX_N &&
                       plan->full_nnz <= SOLVER_AUTO_CPU_MAX_NNZ) {
                eff = BM_SOLVER_CPU;
            } else {
                eff = BM_SOLVER_GPU;
            }
        }
    }

    if (eff == BM_SOLVER_CPU) {
        const void *bp = bb.contents;
        void *xp = xb.contents;
        if (alg == SOLVER_ALG_PCG) {
            return bm_cpu_solver_pcg(plan->cpu_plan, bp, xp, params, info);
        }
        if (alg == SOLVER_ALG_BICGSTAB) {
            return bm_cpu_solver_bicgstab(plan->cpu_plan, bp, xp, params, info);
        }
        return bm_cpu_solver_gmres(plan->cpu_plan, bp, xp, params, info);
    }

    if (eff == BM_SOLVER_GPU && plan->desc.dtype == BM_SOLVER_F64) {
        return BM_ERR_UNSUPPORTED;
    }

    // Check shared-buffer finiteness upfront (NEON branchless) and detect x==0.
    int x_is_zero = 0;
    if (!any_priv && plan->desc.dtype == BM_SOLVER_F32) {
        if (!check_finite_and_zero_f32((const float *)bb.contents,
                                       (const float *)xb.contents, plan->n,
                                       &x_is_zero)) {
            return BM_ERR_NONFINITE;
        }
    }

    pthread_mutex_lock(&plan->lock);
    if (eff == BM_SOLVER_HETERO && plan->desc.dtype == BM_SOLVER_F64) {
        st = hetero_run_f64_locked(plan, alg, (const double *)bb.contents,
                                   (double *)xb.contents, params, &rp, info);
    } else {
        const int want_ts =
            (info != NULL) ||
            (eff == BM_SOLVER_HETERO && plan->hetero_calls < 4u);
        if (eff == BM_SOLVER_HETERO) {
            plan->hetero_calls++;
        }
        bm_solver_info ginfo;
        memset(&ginfo, 0, sizeof ginfo);
        if (alg == SOLVER_ALG_PCG) {
            st = gpu_run_pcg_locked(plan, bb, xb, 0, x_is_zero, 0, params, &rp,
                                    want_ts, &ginfo);
        } else if (alg == SOLVER_ALG_BICGSTAB) {
            st = gpu_run_bicg_locked(plan, bb, xb, 0, x_is_zero, 0, params, &rp,
                                     want_ts, &ginfo);
        } else {
            st = gpu_run_gmres_locked(plan, bb, xb, 0, x_is_zero, 0, &rp,
                                      want_ts, &ginfo);
        }
        if (st == BM_OK && eff == BM_SOLVER_HETERO && !any_priv) {
            // Exact pure-double verification on CPU for F32 HETERO; refine on
            // CPU if GPU stopped short of true double residual.
            double trn = 0.0, tbn = 0.0;
            bm_cpu_solver_true_res_f32(plan->cpu_plan,
                                       (const float *)bb.contents,
                                       (const float *)xb.contents, &trn, &tbn);
            const double denom = (tbn > 0.0) ? tbn : ((trn > 0.0) ? trn : 1.0);
            const double target = rp.rtol * denom + rp.atol;
            ginfo.rel_residual = trn / denom;
            ginfo.converged = (isfinite(trn) && trn <= target) ? 1 : 0;
            if (!ginfo.converged && ginfo.iters < rp.max_iters &&
                plan->full_nnz > 0u) {
                bm_solver_params cp;
                memset(&cp, 0, sizeof cp);
                cp.rtol = rp.rtol;
                cp.atol = rp.atol;
                cp.max_iters = rp.max_iters - ginfo.iters;
                cp.restart_m = rp.restart_m;
                bm_solver_info cinfo;
                memset(&cinfo, 0, sizeof cinfo);
                if (alg == SOLVER_ALG_PCG) {
                    st = bm_cpu_solver_pcg(plan->cpu_plan, bb.contents,
                                           xb.contents, &cp, &cinfo);
                } else if (alg == SOLVER_ALG_BICGSTAB) {
                    st = bm_cpu_solver_bicgstab(plan->cpu_plan, bb.contents,
                                                xb.contents, &cp, &cinfo);
                } else {
                    st = bm_cpu_solver_gmres(plan->cpu_plan, bb.contents,
                                             xb.contents, &cp, &cinfo);
                }
                if (st == BM_OK) {
                    ginfo.iters += cinfo.iters;
                    ginfo.rel_residual = cinfo.rel_residual;
                    ginfo.converged = cinfo.converged;
                }
            }
        }
        if (st == BM_OK && info != NULL) {
            *info = ginfo;
        }
    }
    pthread_mutex_unlock(&plan->lock);
    return st;
}

bm_status bm_gpu_solver_pcg(bm_gpu_solver *plan, void *b_buf, void *x_buf,
                            const bm_solver_params *params,
                            bm_solver_info *info)
{
    return solver_dispatch_sync(plan, SOLVER_ALG_PCG, b_buf, x_buf, params,
                                info);
}

bm_status bm_gpu_solver_bicgstab(bm_gpu_solver *plan, void *b_buf, void *x_buf,
                                 const bm_solver_params *params,
                                 bm_solver_info *info)
{
    return solver_dispatch_sync(plan, SOLVER_ALG_BICGSTAB, b_buf, x_buf, params,
                                info);
}

bm_status bm_gpu_solver_gmres(bm_gpu_solver *plan, void *b_buf, void *x_buf,
                              const bm_solver_params *params,
                              bm_solver_info *info)
{
    return solver_dispatch_sync(plan, SOLVER_ALG_GMRES, b_buf, x_buf, params,
                                info);
}
