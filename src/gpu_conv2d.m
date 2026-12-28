// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/conv2d.h>
#include <baremetal/timing.h>

#define CONV_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define CONV_HETERO_RATE_WEIGHT 0.5
#define CONV_HETERO_SNAP_RATIO 1.35
#define CONV_HETERO_OVERHEAD_CAP_NS 2000000ull
#define CONV_WINO_MAX_SCRATCH_FLOATS 33554432u // 128 MiB cap across V + M

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static int is_buf_private(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static int check_buf_range(id<MTLBuffer> buf, size_t off, size_t need,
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

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

// ---------------------------------------------------------------------------
// Metal Shader Parameter Structs (shared layout with MSL)
// ---------------------------------------------------------------------------

typedef struct gpu_wino_params {
    uint32_t n;
    uint32_t hi, wi;
    uint32_t ho, wo;
    uint32_t ci, co;
    uint32_t ci_pad, co_pad;
    uint32_t ph, pw;
    uint32_t th, tw;
    uint32_t p_base;
    uint32_t p_cnt;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t has_bias;
    uint32_t act;
} gpu_wino_params;

typedef struct gpu_bgemm_params {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t batch;
    uint32_t tiles_m;
    uint32_t tiles_n;
} gpu_bgemm_params;

typedef struct gpu_igemm_params {
    uint32_t n;
    uint32_t hi, wi;
    uint32_t ho, wo;
    uint32_t ci, co;
    uint32_t ci_g, co_g, co_g_pad;
    uint32_t kh, kw;
    uint32_t sh, sw;
    uint32_t ph, pw;
    uint32_t dh, dw;
    uint32_t groups;
    uint32_t kk, kk_pad;
    uint32_t pos_base;
    uint32_t m_cur;
    uint32_t tiles_m, tiles_n;
    uint32_t has_bias;
    uint32_t act;
} gpu_igemm_params;

typedef struct gpu_dw_params {
    uint32_t n;
    uint32_t hi, wi;
    uint32_t ho, wo;
    uint32_t c;
    uint32_t kh, kw;
    uint32_t sh, sw;
    uint32_t ph, pw;
    uint32_t dh, dw;
    uint32_t row_start;
    uint32_t row_count;
    uint32_t has_bias;
    uint32_t act;
    uint32_t aligned_vec;
} gpu_dw_params;

// ---------------------------------------------------------------------------
// MSL Shader Source Generators (100% spill-free, strict float32 accumulation)
// ---------------------------------------------------------------------------

static NSString *act_helper_msl(bm_conv2d_act act)
{
    switch (act) {
    case BM_CONV2D_ACT_RELU:
        return @"static inline float conv_apply_act(float x) { return x > 0.0f ? x : 0.0f; }\n";
    case BM_CONV2D_ACT_SILU:
        return @"static inline float conv_apply_act(float x) {\n"
               @"    float e = exp(-fabs(x));\n"
               @"    return x >= 0.0f ? x / (1.0f + e) : (x * e) / (1.0f + e);\n"
               @"}\n";
    case BM_CONV2D_ACT_GELU:
        return @"static inline float conv_apply_act(float x) {\n"
               @"    float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);\n"
               @"    float e = exp(-2.0f * fabs(u));\n"
               @"    return u >= 0.0f ? x / (1.0f + e) : (x * e) / (1.0f + e);\n"
               @"}\n";
    default:
        return @"static inline float conv_apply_act(float x) { return x; }\n";
    }
}

// Spill-free named-accumulator batched float32 GEMM:
//   C[b, M, N] = A[b, M, K] * B[b, K, N]
// K and N are guaranteed multiples of 16 (Ci_pad, Co_pad) so every load/store
// is aligned float4 with zero ragged K/N branches inside the hot loop.
static NSString *build_batched_gemm_msl(uint32_t bm, uint32_t bn, uint32_t bk,
                                        uint32_t sgm, uint32_t sgn,
                                        uint32_t pad, uint32_t stages,
                                        uint32_t swizzle)
{
    uint32_t rows = bm / sgm / 8u;
    uint32_t cols = bn / sgn / 8u;
    NSMutableString *decl = [NSMutableString string];
    NSMutableString *mult = [NSMutableString string];
    NSMutableString *store = [NSMutableString string];
    for (uint32_t i = 0u; i < rows; i++) {
        for (uint32_t j = 0u; j < cols; j++) {
            [decl appendFormat:
                @"simdgroup_matrix<float, 8, 8> sum%u_%u = "
                @"simdgroup_matrix<float, 8, 8>(0.0f);\n",
                i, j];
            [store appendFormat:
                @"simdgroup_store(sum%u_%u, cblk + (sg_r - rb + %u) * CS + "
                @"sg_c + %u, CS);\n",
                i, j, 8u * i, 8u * j];
        }
    }
    [mult appendString:@"{\n"];
    for (uint32_t i = 0u; i < rows; i++) {
        [mult appendFormat:
            @"simdgroup_matrix<float, 8, 8> a%u; "
            @"simdgroup_load(a%u, as + %u * LDA, LDA);\n",
            i, i, 8u * i];
    }
    [mult appendString:cols > 1u ? @"simdgroup_matrix<float, 8, 8> b0, b1;\n"
                                 : @"simdgroup_matrix<float, 8, 8> b0;\n"];
    for (uint32_t kk = 0u; kk < bk; kk += 8u) {
        int has_next = kk + 8u < bk;
        [mult appendFormat:@"simdgroup_load(b0, bs + %u * LDB, LDB);\n", kk];
        for (uint32_t j = 0u; j < cols; j++) {
            uint32_t cur = j & 1u, nxt = cur ^ 1u;
            if (j + 1u < cols) {
                [mult appendFormat:
                    @"simdgroup_load(b%u, bs + %u * LDB + %u, LDB);\n",
                    nxt, kk, 8u * (j + 1u)];
            }
            for (uint32_t i = 0u; i < rows; i++) {
                [mult appendFormat:
                    @"simdgroup_multiply_accumulate(sum%u_%u, a%u, b%u, "
                    @"sum%u_%u);\n",
                    i, j, i, cur, i, j];
                if (has_next && j + 1u == cols) {
                    [mult appendFormat:
                        @"simdgroup_load(a%u, as + %u * LDA + %u, LDA);\n",
                        i, 8u * i, kk + 8u];
                }
            }
        }
    }
    [mult appendString:@"}\n"];

    return [NSString stringWithFormat:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"struct gpu_bgemm_params { uint m, n, k, batch, tiles_m, tiles_n; };\n"
        @"kernel void conv_bgemm(\n"
        @"  device const float *A [[buffer(0)]],\n"
        @"  device const float *B [[buffer(1)]],\n"
        @"  device float *C [[buffer(2)]],\n"
        @"  constant gpu_bgemm_params &p [[buffer(3)]],\n"
        @"  uint2 tg_pos [[threadgroup_position_in_grid]],\n"
        @"  ushort tid [[thread_index_in_threadgroup]],\n"
        @"  ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        @"  constexpr uint BM=%u, BN=%u, BK=%u, SGM=%u, SGN=%u, PAD=%u, "
        @"STAGES=%u, SWIZ=%u;\n"
        @"  constexpr uint WM = BM/SGM, WN = BN/SGN, THREADS = SGM*SGN*32;\n"
        @"  constexpr uint LDA = BK+PAD, LDB = BN+PAD, STAGE_EL = BM*LDA + BK*LDB;\n"
        @"  constexpr uint A_TOT = BM*BK/4, B_TOT = BK*BN/4;\n"
        @"  constexpr uint A_VECS = (A_TOT+THREADS-1)/THREADS;\n"
        @"  constexpr uint B_VECS = (B_TOT+THREADS-1)/THREADS;\n"
        @"  uint group = tg_pos.x, b = tg_pos.y;\n"
        @"  uint span = SWIZ * p.tiles_n;\n"
        @"  uint band = group / span;\n"
        @"  uint first = band * SWIZ;\n"
        @"  uint rband = min((uint)SWIZ, p.tiles_m - first);\n"
        @"  uint within = group - band * span;\n"
        @"  uint m0 = (first + within %% rband) * BM;\n"
        @"  uint n0 = (within / rband) * BN;\n"
        @"  device const float *Ab = A + (ulong)b * p.m * p.k;\n"
        @"  device const float *Bb = B + (ulong)b * p.k * p.n;\n"
        @"  device float *Cb = C + (ulong)b * p.m * p.n;\n"
        @"  threadgroup float4 smem_v[(STAGE_EL * STAGES + 3) / 4];\n"
        @"  threadgroup float *stage = (threadgroup float *)smem_v;\n"
        @"  uint sg_r = (sg / SGN) * WM, sg_c = (sg %% SGN) * WN;\n"
        @"  %@\n"
        @"  bool in_m = m0 + BM <= p.m, in_n = n0 + BN <= p.n;\n"
        @"  uint ar[A_VECS], aq[A_VECS], br[B_VECS], bq[B_VECS];\n"
        @"  for (uint v = 0; v < A_VECS; v++) { uint idx = tid + v*THREADS; "
        @"ar[v] = idx/(BK/4); aq[v] = (idx%%(BK/4))*4; }\n"
        @"  for (uint v = 0; v < B_VECS; v++) { uint idx = tid + v*THREADS; "
        @"br[v] = idx/(BN/4); bq[v] = (idx%%(BN/4))*4; }\n"
        @"  float4 ra[A_VECS], rb[B_VECS];\n"
        @"  uint cur = 0;\n"
        @"  uint steps = p.k / BK;\n"
        @"  if (STAGES == 2 && steps >= 1) {\n"
        @"    for (uint v = 0; v < A_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (A_TOT%%THREADS==0 || idx<A_TOT) ra[v] = (in_m || m0+ar[v]<p.m) "
        @"? *(device const float4 *)(Ab + (ulong)(m0+ar[v])*p.k + aq[v]) : float4(0); }\n"
        @"    for (uint v = 0; v < B_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (B_TOT%%THREADS==0 || idx<B_TOT) rb[v] = (in_n || n0+bq[v]<p.n) "
        @"? *(device const float4 *)(Bb + (ulong)br[v]*p.n + n0+bq[v]) : float4(0); }\n"
        @"    threadgroup float *as0 = stage, *bs0 = stage + BM*LDA;\n"
        @"    for (uint v = 0; v < A_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (A_TOT%%THREADS==0 || idx<A_TOT) *(threadgroup float4 *)(as0 + ar[v]*LDA + aq[v]) = ra[v]; }\n"
        @"    for (uint v = 0; v < B_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (B_TOT%%THREADS==0 || idx<B_TOT) *(threadgroup float4 *)(bs0 + br[v]*LDB + bq[v]) = rb[v]; }\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    for (uint st = 0; st < steps; st++) {\n"
        @"      bool more = st + 1 < steps;\n"
        @"      if (more) {\n"
        @"        uint kn = (st + 1) * BK;\n"
        @"        for (uint v = 0; v < A_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (A_TOT%%THREADS==0 || idx<A_TOT) ra[v] = (in_m || m0+ar[v]<p.m) "
        @"? *(device const float4 *)(Ab + (ulong)(m0+ar[v])*p.k + kn + aq[v]) : float4(0); }\n"
        @"        for (uint v = 0; v < B_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (B_TOT%%THREADS==0 || idx<B_TOT) rb[v] = (in_n || n0+bq[v]<p.n) "
        @"? *(device const float4 *)(Bb + (ulong)(kn+br[v])*p.n + n0+bq[v]) : float4(0); }\n"
        @"      }\n"
        @"      threadgroup const float *staged = stage + cur * STAGE_EL;\n"
        @"      threadgroup const float *as = staged + sg_r * LDA;\n"
        @"      threadgroup const float *bs = staged + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      if (more) {\n"
        @"        cur ^= 1;\n"
        @"        threadgroup float *asw = stage + cur * STAGE_EL, *bsw = asw + BM*LDA;\n"
        @"        for (uint v = 0; v < A_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (A_TOT%%THREADS==0 || idx<A_TOT) *(threadgroup float4 *)(asw + ar[v]*LDA + aq[v]) = ra[v]; }\n"
        @"        for (uint v = 0; v < B_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (B_TOT%%THREADS==0 || idx<B_TOT) *(threadgroup float4 *)(bsw + br[v]*LDB + bq[v]) = rb[v]; }\n"
        @"      }\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"  } else {\n"
        @"    for (uint k0 = 0; k0 < p.k; k0 += BK) {\n"
        @"      threadgroup float *asw = stage, *bsw = stage + BM*LDA;\n"
        @"      for (uint v = 0; v < A_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (A_TOT%%THREADS==0 || idx<A_TOT) *(threadgroup float4 *)(asw + ar[v]*LDA + aq[v]) = "
        @"(in_m || m0+ar[v]<p.m) ? *(device const float4 *)(Ab + (ulong)(m0+ar[v])*p.k + k0 + aq[v]) : float4(0); }\n"
        @"      for (uint v = 0; v < B_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (B_TOT%%THREADS==0 || idx<B_TOT) *(threadgroup float4 *)(bsw + br[v]*LDB + bq[v]) = "
        @"(in_n || n0+bq[v]<p.n) ? *(device const float4 *)(Bb + (ulong)(k0+br[v])*p.n + n0+bq[v]) : float4(0); }\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"      threadgroup const float *as = stage + sg_r * LDA;\n"
        @"      threadgroup const float *bs = stage + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"  }\n"
        @"  threadgroup float *cblk = stage;\n"
        @"  constexpr uint CS = BN + PAD;\n"
        @"  constexpr uint BAND = (BM > 32 && (BM * CS > STAGE_EL * STAGES)) ? (BM / 2) : BM;\n"
        @"  for (uint rnd = 0; rnd < BM / BAND; rnd++) {\n"
        @"    uint rb = rnd * BAND;\n"
        @"    if (sg_r >= rb && sg_r < rb + BAND) { %@ }\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    for (uint idx = tid; idx < BAND * (BN / 4); idx += THREADS) {\n"
        @"      uint lr = idx / (BN / 4), lc = (idx %% (BN / 4)) * 4;\n"
        @"      if (m0 + rb + lr < p.m && n0 + lc < p.n)\n"
        @"        *(device float4 *)(Cb + (ulong)(m0 + rb + lr) * p.n + n0 + lc) = "
        @"*(threadgroup const float4 *)(cblk + lr * CS + lc);\n"
        @"    }\n"
        @"    if (rnd + 1 < BM / BAND) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"  }\n"
        @"}\n",
        bm, bn, bk, sgm, sgn, pad, stages, swizzle, decl, mult, mult, store];
}

// Winograd F(2x2, 3x3) and F(4x4, 3x3) spill-free 1-channel-per-thread transforms
// supporting arbitrary Ci/Co via zero-padded Ci_pad/Co_pad and row-range masking.
static NSString *build_wino_tx_msl(int is_f16, bm_conv2d_act act)
{
    NSString *t = is_f16 ? @"half" : @"float";
    NSString *act_fn = act_helper_msl(act);
    return [NSString stringWithFormat:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"typedef %@ IO_T;\n"
        @"%@\n"
        @"struct gpu_wino_params {\n"
        @"  uint n, hi, wi, ho, wo, ci, co, ci_pad, co_pad, ph, pw, th, tw;\n"
        @"  uint p_base, p_cnt, row_start, row_end, has_bias, act;\n"
        @"};\n"
        @"\n"
        @"kernel void wino2_filter(\n"
        @"  device const IO_T *w_ohwi [[buffer(0)]], device float *U [[buffer(1)]],\n"
        @"  constant gpu_wino_params &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {\n"
        @"  uint ci = gid.x, co = gid.y;\n"
        @"  if (ci >= p.ci_pad || co >= p.co_pad) return;\n"
        @"  ulong sst = (ulong)p.ci_pad * p.co_pad, off = (ulong)ci * p.co_pad + co;\n"
        @"  if (ci >= p.ci || co >= p.co) {\n"
        @"    for (uint a = 0; a < 16; a++) U[a * sst + off] = 0.0f;\n"
        @"    return;\n"
        @"  }\n"
        @"  float g[3][3];\n"
        @"  for (uint r = 0; r < 3; r++)\n"
        @"    for (uint c = 0; c < 3; c++)\n"
        @"      g[r][c] = float(w_ohwi[(((ulong)co * 3 + r) * 3 + c) * p.ci + ci]);\n"
        @"  float tr[4][3];\n"
        @"  for (uint c = 0; c < 3; c++) {\n"
        @"    float s = g[0][c] + g[2][c];\n"
        @"    tr[0][c] = g[0][c]; tr[1][c] = 0.5f * (s + g[1][c]);\n"
        @"    tr[2][c] = 0.5f * (s - g[1][c]); tr[3][c] = g[2][c];\n"
        @"  }\n"
        @"  for (uint r = 0; r < 4; r++) {\n"
        @"    float s = tr[r][0] + tr[r][2];\n"
        @"    U[(r*4+0)*sst+off] = tr[r][0];\n"
        @"    U[(r*4+1)*sst+off] = 0.5f * (s + tr[r][1]);\n"
        @"    U[(r*4+2)*sst+off] = 0.5f * (s - tr[r][1]);\n"
        @"    U[(r*4+3)*sst+off] = tr[r][2];\n"
        @"  }\n"
        @"}\n"
        @"\n"
        @"kernel void wino2_in(\n"
        @"  device const IO_T *in_buf [[buffer(0)]], device float *V [[buffer(1)]],\n"
        @"  constant gpu_wino_params &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {\n"
        @"  uint c = gid.x, pl = gid.y;\n"
        @"  if (c >= p.ci_pad || pl >= p.p_cnt) return;\n"
        @"  ulong sst = (ulong)p.p_cnt * p.ci_pad, off = (ulong)pl * p.ci_pad + c;\n"
        @"  if (c >= p.ci) { for (uint a = 0; a < 16; a++) V[a * sst + off] = 0.0f; return; }\n"
        @"  uint pt = p.p_base + pl, timg = p.th * p.tw;\n"
        @"  uint n = pt / timg, rem = pt - n * timg;\n"
        @"  uint ty = rem / p.tw, tx = rem - ty * p.tw;\n"
        @"  int y0 = (int)(ty * 2) - (int)p.ph, x0 = (int)(tx * 2) - (int)p.pw;\n"
        @"  ulong bn = (ulong)n * p.hi * p.wi * p.ci + c, rs = (ulong)p.wi * p.ci;\n"
        @"  float t00,t01,t02,t03, t10,t11,t12,t13, t20,t21,t22,t23, t30,t31,t32,t33;\n"
        @"  #define LD2(r,s) ((y0+(r)>=0 && y0+(r)<(int)p.hi && x0+(s)>=0 && x0+(s)<(int)p.wi) ? float(in_buf[bn+(ulong)(y0+(r))*rs+(ulong)(x0+(s))*p.ci]) : 0.0f)\n"
        @"  { float d0=LD2(0,0),d1=LD2(1,0),d2=LD2(2,0),d3=LD2(3,0); t00=d0-d2; t10=d1+d2; t20=d2-d1; t30=d1-d3; }\n"
        @"  { float d0=LD2(0,1),d1=LD2(1,1),d2=LD2(2,1),d3=LD2(3,1); t01=d0-d2; t11=d1+d2; t21=d2-d1; t31=d1-d3; }\n"
        @"  { float d0=LD2(0,2),d1=LD2(1,2),d2=LD2(2,2),d3=LD2(3,2); t02=d0-d2; t12=d1+d2; t22=d2-d1; t32=d1-d3; }\n"
        @"  { float d0=LD2(0,3),d1=LD2(1,3),d2=LD2(2,3),d3=LD2(3,3); t03=d0-d2; t13=d1+d2; t23=d2-d1; t33=d1-d3; }\n"
        @"  #undef LD2\n"
        @"  V[ 0*sst+off]=t00-t02; V[ 1*sst+off]=t01+t02; V[ 2*sst+off]=t02-t01; V[ 3*sst+off]=t01-t03;\n"
        @"  V[ 4*sst+off]=t10-t12; V[ 5*sst+off]=t11+t12; V[ 6*sst+off]=t12-t11; V[ 7*sst+off]=t11-t13;\n"
        @"  V[ 8*sst+off]=t20-t22; V[ 9*sst+off]=t21+t22; V[10*sst+off]=t22-t21; V[11*sst+off]=t21-t23;\n"
        @"  V[12*sst+off]=t30-t32; V[13*sst+off]=t31+t32; V[14*sst+off]=t32-t31; V[15*sst+off]=t31-t33;\n"
        @"}\n"
        @"\n"
        @"kernel void wino2_out(\n"
        @"  device const float *M [[buffer(0)]], device const IO_T *bias [[buffer(1)]],\n"
        @"  device IO_T *out_buf [[buffer(2)]], constant gpu_wino_params &p [[buffer(3)]],\n"
        @"  uint2 gid [[thread_position_in_grid]]) {\n"
        @"  uint c = gid.x, pl = gid.y;\n"
        @"  if (c >= p.co || pl >= p.p_cnt) return;\n"
        @"  uint pt = p.p_base + pl, timg = p.th * p.tw;\n"
        @"  uint n = pt / timg, rem = pt - n * timg;\n"
        @"  uint ty = rem / p.tw, tx = rem - ty * p.tw;\n"
        @"  ulong sst = (ulong)p.p_cnt * p.co_pad, off = (ulong)pl * p.co_pad + c;\n"
        @"  float t00,t01,t02,t03, t10,t11,t12,t13;\n"
        @"  { float m0=M[0*sst+off],m1=M[4*sst+off],m2=M[8*sst+off],m3=M[12*sst+off]; t00=m0+m1+m2; t10=m1-m2-m3; }\n"
        @"  { float m0=M[1*sst+off],m1=M[5*sst+off],m2=M[9*sst+off],m3=M[13*sst+off]; t01=m0+m1+m2; t11=m1-m2-m3; }\n"
        @"  { float m0=M[2*sst+off],m1=M[6*sst+off],m2=M[10*sst+off],m3=M[14*sst+off]; t02=m0+m1+m2; t12=m1-m2-m3; }\n"
        @"  { float m0=M[3*sst+off],m1=M[7*sst+off],m2=M[11*sst+off],m3=M[15*sst+off]; t03=m0+m1+m2; t13=m1-m2-m3; }\n"
        @"  float bv = p.has_bias ? float(bias[c]) : 0.0f;\n"
        @"  uint y0 = ty * 2, x0 = tx * 2;\n"
        @"  ulong bn = (ulong)n * p.ho * p.wo * p.co + c, rs = (ulong)p.wo * p.co;\n"
        @"  uint gr0 = n * p.ho + y0;\n"
        @"  if (y0 < p.ho && gr0 >= p.row_start && gr0 < p.row_end) {\n"
        @"    if (x0 < p.wo) out_buf[bn + y0*rs + x0*p.co] = IO_T(conv_apply_act(t00+t01+t02+bv));\n"
        @"    if (x0+1 < p.wo) out_buf[bn + y0*rs + (x0+1)*p.co] = IO_T(conv_apply_act(t01-t02-t03+bv));\n"
        @"  }\n"
        @"  uint gr1 = gr0 + 1;\n"
        @"  if (y0+1 < p.ho && gr1 >= p.row_start && gr1 < p.row_end) {\n"
        @"    if (x0 < p.wo) out_buf[bn + (y0+1)*rs + x0*p.co] = IO_T(conv_apply_act(t10+t11+t12+bv));\n"
        @"    if (x0+1 < p.wo) out_buf[bn + (y0+1)*rs + (x0+1)*p.co] = IO_T(conv_apply_act(t11-t12-t13+bv));\n"
        @"  }\n"
        @"}\n"
        @"\n"
        @"kernel void wino4_filter(\n"
        @"  device const IO_T *w_ohwi [[buffer(0)]], device float *U [[buffer(1)]],\n"
        @"  constant gpu_wino_params &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {\n"
        @"  uint ci = gid.x, co = gid.y;\n"
        @"  if (ci >= p.ci_pad || co >= p.co_pad) return;\n"
        @"  ulong sst = (ulong)p.ci_pad * p.co_pad, off = (ulong)ci * p.co_pad + co;\n"
        @"  if (ci >= p.ci || co >= p.co) {\n"
        @"    for (uint a = 0; a < 36; a++) U[a * sst + off] = 0.0f;\n"
        @"    return;\n"
        @"  }\n"
        @"  float g[3][3];\n"
        @"  for (uint r = 0; r < 3; r++)\n"
        @"    for (uint c = 0; c < 3; c++)\n"
        @"      g[r][c] = float(w_ohwi[(((ulong)co * 3 + r) * 3 + c) * p.ci + ci]);\n"
        @"  float tr[6][3];\n"
        @"  for (uint c = 0; c < 3; c++) {\n"
        @"    float g0=g[0][c],g1=g[1][c],g2=g[2][c],t0=-g0-g2,t1=(1.0f/24.0f)*g0+(1.0f/6.0f)*g2,t2=(1.0f/12.0f)*g1;\n"
        @"    tr[0][c]=0.25f*g0; tr[1][c]=(1.0f/6.0f)*(t0-g1); tr[2][c]=(1.0f/6.0f)*(t0+g1);\n"
        @"    tr[3][c]=t1+t2; tr[4][c]=t1-t2; tr[5][c]=g2;\n"
        @"  }\n"
        @"  for (uint r = 0; r < 6; r++) {\n"
        @"    float g0=tr[r][0],g1=tr[r][1],g2=tr[r][2],s0=-g0-g2,s1=(1.0f/24.0f)*g0+(1.0f/6.0f)*g2,s2=(1.0f/12.0f)*g1;\n"
        @"    U[(r*6+0)*sst+off]=0.25f*g0; U[(r*6+1)*sst+off]=(1.0f/6.0f)*(s0-g1);\n"
        @"    U[(r*6+2)*sst+off]=(1.0f/6.0f)*(s0+g1); U[(r*6+3)*sst+off]=s1+s2;\n"
        @"    U[(r*6+4)*sst+off]=s1-s2; U[(r*6+5)*sst+off]=g2;\n"
        @"  }\n"
        @"}\n"
        @"\n"
        @"kernel void wino4_in(\n"
        @"  device const IO_T *in_buf [[buffer(0)]], device float *V [[buffer(1)]],\n"
        @"  constant gpu_wino_params &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {\n"
        @"  uint c = gid.x, pl = gid.y;\n"
        @"  if (c >= p.ci_pad || pl >= p.p_cnt) return;\n"
        @"  ulong sst = (ulong)p.p_cnt * p.ci_pad, off = (ulong)pl * p.ci_pad + c;\n"
        @"  if (c >= p.ci) { for (uint a = 0; a < 36; a++) V[a * sst + off] = 0.0f; return; }\n"
        @"  uint pt = p.p_base + pl, timg = p.th * p.tw;\n"
        @"  uint n = pt / timg, rem = pt - n * timg;\n"
        @"  uint ty = rem / p.tw, tx = rem - ty * p.tw;\n"
        @"  int y0 = (int)(ty * 4) - (int)p.ph, x0 = (int)(tx * 4) - (int)p.pw;\n"
        @"  ulong bn = (ulong)n * p.hi * p.wi * p.ci + c, rs = (ulong)p.wi * p.ci;\n"
        @"  float t00,t01,t02,t03,t04,t05, t10,t11,t12,t13,t14,t15, t20,t21,t22,t23,t24,t25;\n"
        @"  float t30,t31,t32,t33,t34,t35, t40,t41,t42,t43,t44,t45, t50,t51,t52,t53,t54,t55;\n"
        @"  #define LD4(r,s) ((y0+(r)>=0 && y0+(r)<(int)p.hi && x0+(s)>=0 && x0+(s)<(int)p.wi) ? float(in_buf[bn+(ulong)(y0+(r))*rs+(ulong)(x0+(s))*p.ci]) : 0.0f)\n"
        @"  #define COL4(s, o0,o1,o2,o3,o4,o5) { \\\n"
        @"    float d0=LD4(0,s),d1=LD4(1,s),d2=LD4(2,s),d3=LD4(3,s),d4=LD4(4,s),d5=LD4(5,s); \\\n"
        @"    o0 = 4.0f*d0 - 5.0f*d2 + d4; \\\n"
        @"    float a = -4.0f*d2 + d4, b = -4.0f*d1 + d3; o1 = a + b; o2 = a - b; \\\n"
        @"    float cv = d4 - d2, ev = 2.0f*(d3 - d1); o3 = cv + ev; o4 = cv - ev; \\\n"
        @"    o5 = 4.0f*d1 - 5.0f*d3 + d5; }\n"
        @"  COL4(0, t00,t10,t20,t30,t40,t50) COL4(1, t01,t11,t21,t31,t41,t51)\n"
        @"  COL4(2, t02,t12,t22,t32,t42,t52) COL4(3, t03,t13,t23,t33,t43,t53)\n"
        @"  COL4(4, t04,t14,t24,t34,t44,t54) COL4(5, t05,t15,t25,t35,t45,t55)\n"
        @"  #undef COL4\n"
        @"  #undef LD4\n"
        @"  #define ROW4(r, d0,d1,d2,d3,d4,d5) { \\\n"
        @"    V[(r*6+0)*sst+off] = 4.0f*d0 - 5.0f*d2 + d4; \\\n"
        @"    float a = -4.0f*d2 + d4, b = -4.0f*d1 + d3; \\\n"
        @"    V[(r*6+1)*sst+off] = a + b; V[(r*6+2)*sst+off] = a - b; \\\n"
        @"    float cv = d4 - d2, ev = 2.0f*(d3 - d1); \\\n"
        @"    V[(r*6+3)*sst+off] = cv + ev; V[(r*6+4)*sst+off] = cv - ev; \\\n"
        @"    V[(r*6+5)*sst+off] = 4.0f*d1 - 5.0f*d3 + d5; }\n"
        @"  ROW4(0, t00,t01,t02,t03,t04,t05) ROW4(1, t10,t11,t12,t13,t14,t15)\n"
        @"  ROW4(2, t20,t21,t22,t23,t24,t25) ROW4(3, t30,t31,t32,t33,t34,t35)\n"
        @"  ROW4(4, t40,t41,t42,t43,t44,t45) ROW4(5, t50,t51,t52,t53,t54,t55)\n"
        @"  #undef ROW4\n"
        @"}\n"
        @"\n"
        @"kernel void wino4_out(\n"
        @"  device const float *M [[buffer(0)]], device const IO_T *bias [[buffer(1)]],\n"
        @"  device IO_T *out_buf [[buffer(2)]], constant gpu_wino_params &p [[buffer(3)]],\n"
        @"  uint2 gid [[thread_position_in_grid]]) {\n"
        @"  uint c = gid.x, pl = gid.y;\n"
        @"  if (c >= p.co || pl >= p.p_cnt) return;\n"
        @"  uint pt = p.p_base + pl, timg = p.th * p.tw;\n"
        @"  uint n = pt / timg, rem = pt - n * timg;\n"
        @"  uint ty = rem / p.tw, tx = rem - ty * p.tw;\n"
        @"  ulong sst = (ulong)p.p_cnt * p.co_pad, off = (ulong)pl * p.co_pad + c;\n"
        @"  float t00,t01,t02,t03,t04,t05, t10,t11,t12,t13,t14,t15;\n"
        @"  float t20,t21,t22,t23,t24,t25, t30,t31,t32,t33,t34,t35;\n"
        @"  #define OCOL4(s, o0,o1,o2,o3) { \\\n"
        @"    float m0=M[(0*6+s)*sst+off],m1=M[(1*6+s)*sst+off],m2=M[(2*6+s)*sst+off]; \\\n"
        @"    float m3=M[(3*6+s)*sst+off],m4=M[(4*6+s)*sst+off],m5=M[(5*6+s)*sst+off]; \\\n"
        @"    float p12=m1+m2, d12=m1-m2, p34=m3+m4, d34=m3-m4; \\\n"
        @"    o0=m0+p12+p34; o1=d12+2.0f*d34; o2=p12+4.0f*p34; o3=d12+8.0f*d34+m5; }\n"
        @"  OCOL4(0, t00,t10,t20,t30) OCOL4(1, t01,t11,t21,t31)\n"
        @"  OCOL4(2, t02,t12,t22,t32) OCOL4(3, t03,t13,t23,t33)\n"
        @"  OCOL4(4, t04,t14,t24,t34) OCOL4(5, t05,t15,t25,t35)\n"
        @"  #undef OCOL4\n"
        @"  float bv = p.has_bias ? float(bias[c]) : 0.0f;\n"
        @"  uint y0 = ty * 4, x0 = tx * 4;\n"
        @"  ulong bn = (ulong)n * p.ho * p.wo * p.co + c, rs = (ulong)p.wo * p.co;\n"
        @"  #define OROW4(r, m0,m1,m2,m3,m4,m5) { \\\n"
        @"    uint gr = n * p.ho + y0 + (r); \\\n"
        @"    if (y0+(r) < p.ho && gr >= p.row_start && gr < p.row_end) { \\\n"
        @"      float p12=m1+m2, d12=m1-m2, p34=m3+m4, d34=m3-m4; \\\n"
        @"      ulong rb = bn + (ulong)(y0+(r))*rs; \\\n"
        @"      if (x0+0 < p.wo) out_buf[rb+(x0+0)*p.co] = IO_T(conv_apply_act(m0+p12+p34+bv)); \\\n"
        @"      if (x0+1 < p.wo) out_buf[rb+(x0+1)*p.co] = IO_T(conv_apply_act(d12+2.0f*d34+bv)); \\\n"
        @"      if (x0+2 < p.wo) out_buf[rb+(x0+2)*p.co] = IO_T(conv_apply_act(p12+4.0f*p34+bv)); \\\n"
        @"      if (x0+3 < p.wo) out_buf[rb+(x0+3)*p.co] = IO_T(conv_apply_act(d12+8.0f*d34+m5+bv)); }}\n"
        @"  OROW4(0, t00,t01,t02,t03,t04,t05) OROW4(1, t10,t11,t12,t13,t14,t15)\n"
        @"  OROW4(2, t20,t21,t22,t23,t24,t25) OROW4(3, t30,t31,t32,t33,t34,t35)\n"
        @"  #undef OROW4\n"
        @"}\n",
        t, act_fn];
}

// Spill-free Implicit-GEMM + Direct 1x1 + OHWI->HWIO weight packer MSL.
// Supports arbitrary Kh, Kw, sh, sw, ph, pw, dh, dw, groups, ragged Ci/Co,
// non-16B-aligned offsets, optional bias, and all 4 activations.
static NSString *build_igemm_msl(int is_f16, uint32_t bm, uint32_t bn,
                                 uint32_t bk, uint32_t sgm, uint32_t sgn,
                                 uint32_t pad, int is_1x1, int aligned_a,
                                 bm_conv2d_act act)
{
    NSString *t = is_f16 ? @"half" : @"float";
    NSString *act_fn = act_helper_msl(act);
    uint32_t vec = is_f16 ? 8u : 4u;
    uint32_t rows = bm / sgm / 8u;
    uint32_t cols = bn / sgn / 8u;
    NSMutableString *decl = [NSMutableString string];
    NSMutableString *mult = [NSMutableString string];
    NSMutableString *store = [NSMutableString string];
    for (uint32_t i = 0u; i < rows; i++) {
        for (uint32_t j = 0u; j < cols; j++) {
            [decl appendFormat:
                @"simdgroup_matrix<float, 8, 8> sum%u_%u = "
                @"simdgroup_matrix<float, 8, 8>(0.0f);\n",
                i, j];
            [store appendFormat:
                @"simdgroup_store(sum%u_%u, cblk + (sg_r - rb + %u) * CS + "
                @"sg_c + %u, CS);\n",
                i, j, 8u * i, 8u * j];
        }
    }
    [mult appendString:@"{\n"];
    for (uint32_t i = 0u; i < rows; i++) {
        [mult appendFormat:
            @"simdgroup_matrix<T, 8, 8> a%u; "
            @"simdgroup_load(a%u, as + %u * LDA, LDA);\n",
            i, i, 8u * i];
    }
    [mult appendString:cols > 1u ? @"simdgroup_matrix<T, 8, 8> b0, b1;\n"
                                 : @"simdgroup_matrix<T, 8, 8> b0;\n"];
    for (uint32_t kk = 0u; kk < bk; kk += 8u) {
        int has_next = kk + 8u < bk;
        [mult appendFormat:@"simdgroup_load(b0, bs + %u * LDB, LDB);\n", kk];
        for (uint32_t j = 0u; j < cols; j++) {
            uint32_t cur = j & 1u, nxt = cur ^ 1u;
            if (j + 1u < cols) {
                [mult appendFormat:
                    @"simdgroup_load(b%u, bs + %u * LDB + %u, LDB);\n",
                    nxt, kk, 8u * (j + 1u)];
            }
            for (uint32_t i = 0u; i < rows; i++) {
                [mult appendFormat:
                    @"simdgroup_multiply_accumulate(sum%u_%u, a%u, b%u, "
                    @"sum%u_%u);\n",
                    i, j, i, cur, i, j];
                if (has_next && j + 1u == cols) {
                    [mult appendFormat:
                        @"simdgroup_load(a%u, as + %u * LDA + %u, LDA);\n",
                        i, 8u * i, kk + 8u];
                }
            }
        }
    }
    [mult appendString:@"}\n"];

    return [NSString stringWithFormat:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"typedef %@ T;\n"
        @"typedef vec<T, %u> TV;\n"
        @"%@\n"
        @"struct gpu_igemm_params {\n"
        @"  uint n, hi, wi, ho, wo, ci, co, ci_g, co_g, co_g_pad;\n"
        @"  uint kh, kw, sh, sw, ph, pw, dh, dw, groups, kk, kk_pad;\n"
        @"  uint pos_base, m_cur, tiles_m, tiles_n, has_bias, act;\n"
        @"};\n"
        @"\n"
        @"kernel void pack_w_hwio(\n"
        @"  device const T *w_ohwi [[buffer(0)]], device T *w_hwio [[buffer(1)]],\n"
        @"  constant gpu_igemm_params &p [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {\n"
        @"  uint co = gid.x, k = gid.y, g = gid.z;\n"
        @"  if (co >= p.co_g_pad || k >= p.kk_pad || g >= p.groups) return;\n"
        @"  ulong dst = ((ulong)g * p.kk_pad + k) * p.co_g_pad + co;\n"
        @"  if (co < p.co_g && k < p.kk) {\n"
        @"    w_hwio[dst] = w_ohwi[(ulong)(g * p.co_g + co) * p.kk + k];\n"
        @"  } else {\n"
        @"    w_hwio[dst] = T(0);\n"
        @"  }\n"
        @"}\n"
        @"\n"
        @"static inline TV load_igemm_a(device const T *in_buf, constant gpu_igemm_params &p,\n"
        @"                              uint g, uint pos, uint k0) {\n"
        @"  TV v = TV(0);\n"
        @"  if (pos >= p.pos_base + p.m_cur) return v;\n"
        @"  uint c_base = g * p.ci_g;\n"
        @"  if (%d) {\n"
        @"    ulong off = (ulong)pos * p.ci + c_base + k0;\n"
        @"    if (%d && k0 + %u <= p.ci_g) {\n"
        @"      return *(device const TV *)(in_buf + off);\n"
        @"    }\n"
        @"    for (uint e = 0; e < %u; e++) {\n"
        @"      if (k0 + e < p.ci_g) v[e] = in_buf[off + e];\n"
        @"    }\n"
        @"    return v;\n"
        @"  }\n"
        @"  uint row = pos / p.wo, xo = pos - row * p.wo;\n"
        @"  uint n = row / p.ho, yo = row - n * p.ho;\n"
        @"  int iy0 = (int)(yo * p.sh) - (int)p.ph;\n"
        @"  int ix0 = (int)(xo * p.sw) - (int)p.pw;\n"
        @"  if (%d) {\n"
        @"    uint kwc = p.kw * p.ci_g;\n"
        @"    uint ky = k0 / kwc;\n"
        @"    uint rem = k0 - ky * kwc;\n"
        @"    uint kx = rem / p.ci_g;\n"
        @"    uint ci = rem - kx * p.ci_g;\n"
        @"    if (ky < p.kh) {\n"
        @"      int iy = iy0 + (int)(ky * p.dh);\n"
        @"      int ix = ix0 + (int)(kx * p.dw);\n"
        @"      if (iy >= 0 && iy < (int)p.hi && ix >= 0 && ix < (int)p.wi) {\n"
        @"        ulong off = (((ulong)n * p.hi + (uint)iy) * p.wi + (uint)ix) * p.ci + c_base + ci;\n"
        @"        return *(device const TV *)(in_buf + off);\n"
        @"      }\n"
        @"    }\n"
        @"    return v;\n"
        @"  }\n"
        @"  uint kwc = p.kw * p.ci_g;\n"
        @"  for (uint e = 0; e < %u; e++) {\n"
        @"    uint k = k0 + e;\n"
        @"    if (k >= p.kk) break;\n"
        @"    uint ky = k / kwc;\n"
        @"    uint rem = k - ky * kwc;\n"
        @"    uint kx = rem / p.ci_g;\n"
        @"    uint ci = rem - kx * p.ci_g;\n"
        @"    int iy = iy0 + (int)(ky * p.dh);\n"
        @"    int ix = ix0 + (int)(kx * p.dw);\n"
        @"    if (iy >= 0 && iy < (int)p.hi && ix >= 0 && ix < (int)p.wi) {\n"
        @"      v[e] = in_buf[(((ulong)n * p.hi + (uint)iy) * p.wi + (uint)ix) * p.ci + c_base + ci];\n"
        @"    }\n"
        @"  }\n"
        @"  return v;\n"
        @"}\n"
        @"\n"
        @"kernel void conv_igemm(\n"
        @"  device const T *in_buf [[buffer(0)]],\n"
        @"  device const T *w_hwio [[buffer(1)]],\n"
        @"  device const T *bias [[buffer(2)]],\n"
        @"  device T *out_buf [[buffer(3)]],\n"
        @"  constant gpu_igemm_params &p [[buffer(4)]],\n"
        @"  uint3 tg_pos [[threadgroup_position_in_grid]],\n"
        @"  ushort tid [[thread_index_in_threadgroup]],\n"
        @"  ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
        @"  constexpr uint BM=%u, BN=%u, BK=%u, SGM=%u, SGN=%u, PAD=%u, VEC=%u;\n"
        @"  constexpr uint WM = BM/SGM, WN = BN/SGN, THREADS = SGM*SGN*32;\n"
        @"  constexpr uint LDA = BK+PAD, LDB = BN+PAD, STAGE_EL = BM*LDA + BK*LDB;\n"
        @"  constexpr uint A_TOT = BM*BK/VEC, B_TOT = BK*BN/VEC;\n"
        @"  constexpr uint A_VECS = (A_TOT+THREADS-1)/THREADS;\n"
        @"  constexpr uint B_VECS = (B_TOT+THREADS-1)/THREADS;\n"
        @"  constexpr uint SWIZ = 4;\n"
        @"  uint group = tg_pos.x, g = tg_pos.y;\n"
        @"  uint span = SWIZ * p.tiles_n;\n"
        @"  uint band = group / span;\n"
        @"  uint first = band * SWIZ;\n"
        @"  uint rband = min(SWIZ, p.tiles_m - first);\n"
        @"  uint within = group - band * span;\n"
        @"  uint m0 = (first + within %% rband) * BM;\n"
        @"  uint n0 = (within / rband) * BN;\n"
        @"  device const T *Bg = w_hwio + (ulong)g * p.kk_pad * p.co_g_pad;\n"
        @"  constexpr uint CS = BN + PAD;\n"
        @"  constexpr uint C_BAND = (BM > 32) ? (BM / 2) : BM;\n"
        @"  constexpr uint SMEM_W = (STAGE_EL * 2 * sizeof(T) / 4 > C_BAND * CS) "
        @"? (STAGE_EL * 2 * sizeof(T) / 4) : (C_BAND * CS);\n"
        @"  threadgroup float4 smem_v[(SMEM_W + 3) / 4];\n"
        @"  threadgroup T *stage = (threadgroup T *)smem_v;\n"
        @"  uint sg_r = (sg / SGN) * WM, sg_c = (sg %% SGN) * WN;\n"
        @"  %@\n"
        @"  uint ar[A_VECS], aq[A_VECS], br[B_VECS], bq[B_VECS];\n"
        @"  for (uint v = 0; v < A_VECS; v++) { uint idx = tid + v*THREADS; "
        @"ar[v] = idx/(BK/VEC); aq[v] = (idx%%(BK/VEC))*VEC; }\n"
        @"  for (uint v = 0; v < B_VECS; v++) { uint idx = tid + v*THREADS; "
        @"br[v] = idx/(BN/VEC); bq[v] = (idx%%(BN/VEC))*VEC; }\n"
        @"  TV ra[A_VECS], rb[B_VECS];\n"
        @"  uint steps = p.kk_pad / BK;\n"
        @"  uint cur = 0;\n"
        @"  if (steps >= 1) {\n"
        @"    for (uint v = 0; v < A_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (A_TOT%%THREADS==0 || idx<A_TOT) ra[v] = load_igemm_a(in_buf, p, g, p.pos_base + m0 + ar[v], aq[v]); }\n"
        @"    for (uint v = 0; v < B_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (B_TOT%%THREADS==0 || idx<B_TOT) rb[v] = (n0+bq[v] < p.co_g_pad) "
        @"? *(device const TV *)(Bg + (ulong)br[v]*p.co_g_pad + n0+bq[v]) : TV(0); }\n"
        @"    threadgroup T *as0 = stage, *bs0 = stage + BM*LDA;\n"
        @"    for (uint v = 0; v < A_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (A_TOT%%THREADS==0 || idx<A_TOT) *(threadgroup TV *)(as0 + ar[v]*LDA + aq[v]) = ra[v]; }\n"
        @"    for (uint v = 0; v < B_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (B_TOT%%THREADS==0 || idx<B_TOT) *(threadgroup TV *)(bs0 + br[v]*LDB + bq[v]) = rb[v]; }\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    for (uint st = 0; st < steps; st++) {\n"
        @"      bool more = st + 1 < steps;\n"
        @"      if (more) {\n"
        @"        uint kn = (st + 1) * BK;\n"
        @"        for (uint v = 0; v < A_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (A_TOT%%THREADS==0 || idx<A_TOT) ra[v] = load_igemm_a(in_buf, p, g, p.pos_base + m0 + ar[v], kn + aq[v]); }\n"
        @"        for (uint v = 0; v < B_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (B_TOT%%THREADS==0 || idx<B_TOT) rb[v] = (n0+bq[v] < p.co_g_pad) "
        @"? *(device const TV *)(Bg + (ulong)(kn+br[v])*p.co_g_pad + n0+bq[v]) : TV(0); }\n"
        @"      }\n"
        @"      threadgroup const T *staged = stage + cur * STAGE_EL;\n"
        @"      threadgroup const T *as = staged + sg_r * LDA;\n"
        @"      threadgroup const T *bs = staged + BM * LDA + sg_c;\n"
        @"      %@\n"
        @"      if (more) {\n"
        @"        cur ^= 1;\n"
        @"        threadgroup T *asw = stage + cur * STAGE_EL, *bsw = asw + BM*LDA;\n"
        @"        for (uint v = 0; v < A_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (A_TOT%%THREADS==0 || idx<A_TOT) *(threadgroup TV *)(asw + ar[v]*LDA + aq[v]) = ra[v]; }\n"
        @"        for (uint v = 0; v < B_VECS; v++) { uint idx = tid + v*THREADS; "
        @"if (B_TOT%%THREADS==0 || idx<B_TOT) *(threadgroup TV *)(bsw + br[v]*LDB + bq[v]) = rb[v]; }\n"
        @"      }\n"
        @"      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    }\n"
        @"  }\n"
        @"  threadgroup float *cblk = (threadgroup float *)smem_v;\n"
        @"  uint o_base = g * p.co_g;\n"
        @"  for (uint rnd = 0; rnd < BM / C_BAND; rnd++) {\n"
        @"    uint rb = rnd * C_BAND;\n"
        @"    if (sg_r >= rb && sg_r < rb + C_BAND) { %@ }\n"
        @"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"    for (uint idx = tid; idx < C_BAND * BN; idx += THREADS) {\n"
        @"      uint lr = idx / BN, lc = idx - lr * BN;\n"
        @"      uint mr = m0 + rb + lr, nc = n0 + lc;\n"
        @"      if (mr < p.m_cur && nc < p.co_g) {\n"
        @"        float v = cblk[lr * CS + lc];\n"
        @"        if (p.has_bias) v += float(bias[o_base + nc]);\n"
        @"        out_buf[(ulong)(p.pos_base + mr) * p.co + o_base + nc] = T(conv_apply_act(v));\n"
        @"      }\n"
        @"    }\n"
        @"    if (rnd + 1 < BM / C_BAND) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"  }\n"
        @"}\n",
        t, vec, act_fn, is_1x1, aligned_a, vec, vec, aligned_a, vec,
        bm, bn, bk, sgm, sgn, pad, vec, decl, mult, store];
}

// Depthwise Metal kernels:
// 1. dw_k3_4px_f16 (FP16 aligned 3x3 s1 d1: ~250 GB/s)
// 2. dw_4x1_al / dw_4x1_gen (compile-time unrolled 3x3, 5x5, 7x7 s1 d1)
// 3. dw_general (arbitrary Kh, Kw, sh, sw, ph, pw, dh, dw, any C, FP16/FP32)
static NSString *build_dw_msl(int is_f16, uint32_t fixed_k, bm_conv2d_act act)
{
    NSString *t = is_f16 ? @"half" : @"float";
    NSString *act_fn = act_helper_msl(act);
    uint32_t vec = is_f16 ? 8u : 4u;
    return [NSString stringWithFormat:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"typedef %@ T;\n"
        @"typedef vec<T, %u> TV;\n"
        @"%@\n"
        @"struct gpu_dw_params {\n"
        @"  uint n, hi, wi, ho, wo, c, kh, kw, sh, sw, ph, pw, dh, dw;\n"
        @"  uint row_start, row_count, has_bias, act, aligned_vec;\n"
        @"};\n"
        @"\n"
        @"// Fast 3x3 FP16 4-px-per-thread halo-tiled kernel (128 threads, >250 GB/s)\n"
        @"kernel void dw_k3_4px_f16(\n"
        @"  device const half *in_buf [[buffer(0)]], device const half *w_ohwi [[buffer(1)]],\n"
        @"  device const half *bias [[buffer(2)]], device half *out_buf [[buffer(3)]],\n"
        @"  constant gpu_dw_params &p [[buffer(4)]],\n"
        @"  uint3 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {\n"
        @"  constexpr uint TH=8, TW=8, CT=32, HH=10, HW=10;\n"
        @"  uint c0 = gid.x * CT, x0 = gid.y * TW;\n"
        @"  uint tiles_h = (p.ho + TH - 1) / TH;\n"
        @"  uint n = gid.z / tiles_h, y0 = (gid.z - n * tiles_h) * TH;\n"
        @"  uint gr_base = n * p.ho + y0;\n"
        @"  uint r_end = p.row_start + p.row_count;\n"
        @"  if (gr_base >= r_end || gr_base + TH <= p.row_start) return;\n"
        @"  threadgroup half tile[HH * HW * CT];\n"
        @"  threadgroup half wh[9 * CT];\n"
        @"  for (uint idx = tid; idx < 9 * CT; idx += 128) {\n"
        @"    uint kk = idx / CT, lc = idx - kk * CT;\n"
        @"    wh[idx] = (c0 + lc < p.c) ? w_ohwi[(ulong)(c0 + lc) * 9 + kk] : half(0);\n"
        @"  }\n"
        @"  for (uint idx = tid; idx < HH * HW * 4; idx += 128) {\n"
        @"    uint lc8 = (idx & 3u) * 8u, pix = idx >> 2;\n"
        @"    uint ly = pix / HW, lx = pix - ly * HW;\n"
        @"    int iy = (int)(y0 + ly) - (int)p.ph, ix = (int)(x0 + lx) - (int)p.pw;\n"
        @"    vec<half, 8> v = vec<half, 8>(0);\n"
        @"    if (iy >= 0 && iy < (int)p.hi && ix >= 0 && ix < (int)p.wi && c0 + lc8 + 8 <= p.c)\n"
        @"      v = *(device const vec<half, 8> *)(in_buf + (((ulong)n * p.hi + (uint)iy) * p.wi + (uint)ix) * p.c + c0 + lc8);\n"
        @"    *(threadgroup vec<half, 8> *)(tile + (ly * HW + lx) * CT + lc8) = v;\n"
        @"  }\n"
        @"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"  uint lc4 = (tid & 7u) * 4u, xq = ((tid >> 3) & 1u) * 4u, ly = tid >> 4;\n"
        @"  uint gc = c0 + lc4;\n"
        @"  uint yk = y0 + ly;\n"
        @"  uint gr = n * p.ho + yk;\n"
        @"  if (yk < p.ho && gr >= p.row_start && gr < r_end && gc + 4 <= p.c) {\n"
        @"    float4 bv = p.has_bias ? float4(*(device const half4 *)(bias + gc)) : float4(0);\n"
        @"    float4 a0 = bv, a1 = bv, a2 = bv, a3 = bv;\n"
        @"    for (uint kh = 0; kh < 3; kh++) {\n"
        @"      threadgroup const half *row = tile + ((ly + kh) * HW + xq) * CT + lc4;\n"
        @"      float4 x0v = float4(*(threadgroup const half4 *)(row + 0 * CT));\n"
        @"      float4 x1v = float4(*(threadgroup const half4 *)(row + 1 * CT));\n"
        @"      float4 x2v = float4(*(threadgroup const half4 *)(row + 2 * CT));\n"
        @"      for (uint kw = 0; kw < 3; kw++) {\n"
        @"        float4 x3v = float4(*(threadgroup const half4 *)(row + (kw + 3) * CT));\n"
        @"        float4 wv = float4(*(threadgroup const half4 *)(wh + (kh * 3 + kw) * CT + lc4));\n"
        @"        a0 = fma(x0v, wv, a0); a1 = fma(x1v, wv, a1);\n"
        @"        a2 = fma(x2v, wv, a2); a3 = fma(x3v, wv, a3);\n"
        @"        x0v = x1v; x1v = x2v; x2v = x3v;\n"
        @"      }\n"
        @"    }\n"
        @"    if (p.act != 0u) {\n"
        @"      a0 = float4(conv_apply_act(a0.x),conv_apply_act(a0.y),conv_apply_act(a0.z),conv_apply_act(a0.w));\n"
        @"      a1 = float4(conv_apply_act(a1.x),conv_apply_act(a1.y),conv_apply_act(a1.z),conv_apply_act(a1.w));\n"
        @"      a2 = float4(conv_apply_act(a2.x),conv_apply_act(a2.y),conv_apply_act(a2.z),conv_apply_act(a2.w));\n"
        @"      a3 = float4(conv_apply_act(a3.x),conv_apply_act(a3.y),conv_apply_act(a3.z),conv_apply_act(a3.w));\n"
        @"    }\n"
        @"    ulong ob = (((ulong)n * p.ho + yk) * p.wo + x0 + xq) * p.c + gc;\n"
        @"    if (x0+xq+0 < p.wo) *(device half4 *)(out_buf + ob + 0*p.c) = half4(a0);\n"
        @"    if (x0+xq+1 < p.wo) *(device half4 *)(out_buf + ob + 1*p.c) = half4(a1);\n"
        @"    if (x0+xq+2 < p.wo) *(device half4 *)(out_buf + ob + 2*p.c) = half4(a2);\n"
        @"    if (x0+xq+3 < p.wo) *(device half4 *)(out_buf + ob + 3*p.c) = half4(a3);\n"
        @"  }\n"
        @"}\n"
        @"\n"
        @"// Conflict-free 4-vertical-row-per-thread halo-tiled depthwise kernel (aligned 16B loads)\n"
        @"kernel void dw_4x1_al(\n"
        @"  device const T *in_buf [[buffer(0)]], device const T *w_ohwi [[buffer(1)]],\n"
        @"  device const T *bias [[buffer(2)]], device T *out_buf [[buffer(3)]],\n"
        @"  constant gpu_dw_params &p [[buffer(4)]],\n"
        @"  uint3 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {\n"
        @"  constexpr uint TH = 8, TW = 8, CT = 32, KK = %u, VEC = %u, VPR = CT / VEC;\n"
        @"  constexpr uint HH = TH + KK - 1, HW = TW + KK - 1;\n"
        @"  uint c0 = gid.x * CT, x0 = gid.y * TW;\n"
        @"  uint tiles_h = (p.ho + TH - 1) / TH;\n"
        @"  uint n = gid.z / tiles_h, y0 = (gid.z - n * tiles_h) * TH;\n"
        @"  uint gr_base = n * p.ho + y0;\n"
        @"  uint r_end = p.row_start + p.row_count;\n"
        @"  if (gr_base >= r_end || gr_base + TH <= p.row_start) return;\n"
        @"  threadgroup T tile[HH * HW * CT];\n"
        @"  threadgroup float wf[KK * KK * CT];\n"
        @"  for (uint idx = tid; idx < KK * KK * CT; idx += 512) {\n"
        @"    uint kk = idx / CT, lc = idx - kk * CT;\n"
        @"    wf[idx] = (c0 + lc < p.c) ? float(w_ohwi[(ulong)(c0 + lc) * (KK * KK) + kk]) : 0.0f;\n"
        @"  }\n"
        @"  for (uint idx = tid; idx < HH * HW * VPR; idx += 512) {\n"
        @"    uint lcv = (idx %% VPR) * VEC, pix = idx / VPR;\n"
        @"    uint ly = pix / HW, lx = pix - ly * HW;\n"
        @"    int iy = (int)(y0 + ly) - (int)p.ph, ix = (int)(x0 + lx) - (int)p.pw;\n"
        @"    TV v = TV(0);\n"
        @"    if (iy >= 0 && iy < (int)p.hi && ix >= 0 && ix < (int)p.wi && c0 + lcv < p.c)\n"
        @"      v = *(device const TV *)(in_buf + (((ulong)n * p.hi + (uint)iy) * p.wi + (uint)ix) * p.c + c0 + lcv);\n"
        @"    *(threadgroup TV *)(tile + (ly * HW + lx) * CT + lcv) = v;\n"
        @"  }\n"
        @"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"  uint lc = tid & 31u, sg = tid >> 5;\n"
        @"  uint ly = (sg >> 3) * 4u, lx = sg & 7u, gc = c0 + lc;\n"
        @"  if (x0 + lx < p.wo && gc < p.c) {\n"
        @"    float bv = p.has_bias ? float(bias[gc]) : 0.0f;\n"
        @"    float a0 = bv, a1 = bv, a2 = bv, a3 = bv;\n"
        @"    for (uint kw = 0; kw < KK; kw++) {\n"
        @"      threadgroup const T *col = tile + (ly * HW + lx + kw) * CT + lc;\n"
        @"      float x0v = float(col[0 * HW * CT]);\n"
        @"      float x1v = float(col[1 * HW * CT]);\n"
        @"      float x2v = float(col[2 * HW * CT]);\n"
        @"      for (uint kh = 0; kh < KK; kh++) {\n"
        @"        float x3v = float(col[(kh + 3) * HW * CT]);\n"
        @"        float wv = wf[(kh * KK + kw) * CT + lc];\n"
        @"        a0 = fma(x0v, wv, a0); a1 = fma(x1v, wv, a1);\n"
        @"        a2 = fma(x2v, wv, a2); a3 = fma(x3v, wv, a3);\n"
        @"        x0v = x1v; x1v = x2v; x2v = x3v;\n"
        @"      }\n"
        @"    }\n"
        @"    ulong base = (ulong)n * p.ho * p.wo * p.c + (ulong)(x0 + lx) * p.c + gc;\n"
        @"    ulong rs = (ulong)p.wo * p.c;\n"
        @"    #define ST_DW(k, av) { uint yk = y0+ly+(k), gr = n*p.ho+yk; \\\n"
        @"      if (yk < p.ho && gr >= p.row_start && gr < r_end) out_buf[base + (ulong)yk * rs] = T(conv_apply_act(av)); }\n"
        @"    ST_DW(0, a0) ST_DW(1, a1) ST_DW(2, a2) ST_DW(3, a3)\n"
        @"    #undef ST_DW\n"
        @"  }\n"
        @"}\n"
        @"\n"
        @"// Conflict-free 4-vertical-row-per-thread halo-tiled depthwise kernel (arbitrary C/offset)\n"
        @"kernel void dw_4x1_gen(\n"
        @"  device const T *in_buf [[buffer(0)]], device const T *w_ohwi [[buffer(1)]],\n"
        @"  device const T *bias [[buffer(2)]], device T *out_buf [[buffer(3)]],\n"
        @"  constant gpu_dw_params &p [[buffer(4)]],\n"
        @"  uint3 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {\n"
        @"  constexpr uint TH = 8, TW = 8, CT = 32, KK = %u;\n"
        @"  constexpr uint HH = TH + KK - 1, HW = TW + KK - 1;\n"
        @"  uint c0 = gid.x * CT, x0 = gid.y * TW;\n"
        @"  uint tiles_h = (p.ho + TH - 1) / TH;\n"
        @"  uint n = gid.z / tiles_h, y0 = (gid.z - n * tiles_h) * TH;\n"
        @"  uint gr_base = n * p.ho + y0;\n"
        @"  uint r_end = p.row_start + p.row_count;\n"
        @"  if (gr_base >= r_end || gr_base + TH <= p.row_start) return;\n"
        @"  threadgroup T tile[HH * HW * CT];\n"
        @"  threadgroup float wf[KK * KK * CT];\n"
        @"  for (uint idx = tid; idx < KK * KK * CT; idx += 512) {\n"
        @"    uint kk = idx / CT, lc = idx - kk * CT;\n"
        @"    wf[idx] = (c0 + lc < p.c) ? float(w_ohwi[(ulong)(c0 + lc) * (KK * KK) + kk]) : 0.0f;\n"
        @"  }\n"
        @"  for (uint idx = tid; idx < HH * HW * CT; idx += 512) {\n"
        @"    uint lc = idx & 31u, pix = idx >> 5;\n"
        @"    uint ly = pix / HW, lx = pix - ly * HW;\n"
        @"    int iy = (int)(y0 + ly) - (int)p.ph, ix = (int)(x0 + lx) - (int)p.pw;\n"
        @"    T v = T(0);\n"
        @"    if (iy >= 0 && iy < (int)p.hi && ix >= 0 && ix < (int)p.wi && c0 + lc < p.c)\n"
        @"      v = in_buf[(((ulong)n * p.hi + (uint)iy) * p.wi + (uint)ix) * p.c + c0 + lc];\n"
        @"    tile[idx] = v;\n"
        @"  }\n"
        @"  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        @"  uint lc = tid & 31u, sg = tid >> 5;\n"
        @"  uint ly = (sg >> 3) * 4u, lx = sg & 7u, gc = c0 + lc;\n"
        @"  if (x0 + lx < p.wo && gc < p.c) {\n"
        @"    float bv = p.has_bias ? float(bias[gc]) : 0.0f;\n"
        @"    float a0 = bv, a1 = bv, a2 = bv, a3 = bv;\n"
        @"    for (uint kw = 0; kw < KK; kw++) {\n"
        @"      threadgroup const T *col = tile + (ly * HW + lx + kw) * CT + lc;\n"
        @"      float x0v = float(col[0 * HW * CT]);\n"
        @"      float x1v = float(col[1 * HW * CT]);\n"
        @"      float x2v = float(col[2 * HW * CT]);\n"
        @"      for (uint kh = 0; kh < KK; kh++) {\n"
        @"        float x3v = float(col[(kh + 3) * HW * CT]);\n"
        @"        float wv = wf[(kh * KK + kw) * CT + lc];\n"
        @"        a0 = fma(x0v, wv, a0); a1 = fma(x1v, wv, a1);\n"
        @"        a2 = fma(x2v, wv, a2); a3 = fma(x3v, wv, a3);\n"
        @"        x0v = x1v; x1v = x2v; x2v = x3v;\n"
        @"      }\n"
        @"    }\n"
        @"    ulong base = (ulong)n * p.ho * p.wo * p.c + (ulong)(x0 + lx) * p.c + gc;\n"
        @"    ulong rs = (ulong)p.wo * p.c;\n"
        @"    #define ST_DW(k, av) { uint yk = y0+ly+(k), gr = n*p.ho+yk; \\\n"
        @"      if (yk < p.ho && gr >= p.row_start && gr < r_end) out_buf[base + (ulong)yk * rs] = T(conv_apply_act(av)); }\n"
        @"    ST_DW(0, a0) ST_DW(1, a1) ST_DW(2, a2) ST_DW(3, a3)\n"
        @"    #undef ST_DW\n"
        @"  }\n"
        @"}\n"
        @"\n"
        @"// General depthwise fallback (arbitrary Kh, Kw, sh, sw, ph, pw, dh, dw)\n"
        @"kernel void dw_general(\n"
        @"  device const T *in_buf [[buffer(0)]], device const T *w_ohwi [[buffer(1)]],\n"
        @"  device const T *bias [[buffer(2)]], device T *out_buf [[buffer(3)]],\n"
        @"  constant gpu_dw_params &p [[buffer(4)]],\n"
        @"  uint3 gid [[thread_position_in_grid]]) {\n"
        @"  uint c = gid.x, xo = gid.y, lr = gid.z;\n"
        @"  if (c >= p.c || xo >= p.wo || lr >= p.row_count) return;\n"
        @"  uint gr = p.row_start + lr;\n"
        @"  uint n = gr / p.ho, yo = gr - n * p.ho;\n"
        @"  int iy0 = (int)(yo * p.sh) - (int)p.ph;\n"
        @"  int ix0 = (int)(xo * p.sw) - (int)p.pw;\n"
        @"  float acc = p.has_bias ? float(bias[c]) : 0.0f;\n"
        @"  device const T *wc = w_ohwi + (ulong)c * p.kh * p.kw;\n"
        @"  ulong bn = (ulong)n * p.hi * p.wi * p.c + c, rs = (ulong)p.wi * p.c;\n"
        @"  for (uint ky = 0; ky < p.kh; ky++) {\n"
        @"    int iy = iy0 + (int)(ky * p.dh);\n"
        @"    if (iy < 0 || iy >= (int)p.hi) continue;\n"
        @"    ulong r_off = bn + (ulong)(uint)iy * rs;\n"
        @"    for (uint kx = 0; kx < p.kw; kx++) {\n"
        @"      int ix = ix0 + (int)(kx * p.dw);\n"
        @"      if (ix < 0 || ix >= (int)p.wi) continue;\n"
        @"      acc = fma(float(in_buf[r_off + (ulong)(uint)ix * p.c]), float(wc[ky * p.kw + kx]), acc);\n"
        @"    }\n"
        @"  }\n"
        @"  out_buf[(((ulong)n * p.ho + yo) * p.wo + xo) * p.c + c] = T(conv_apply_act(acc));\n"
        @"}\n",
        t, vec, act_fn, fixed_k, vec, fixed_k];
}

// ---------------------------------------------------------------------------
// GPU Plan Structure
// ---------------------------------------------------------------------------

// AUTO's CPU arm. Below the GPU dispatch floor the paired CPU plan is 3-1000x
// faster, but only on the shapes whose CPU path vectorises: grouped and
// depthwise convolutions, and a 1x1 or 3x3/5x5 with too few input channels,
// go through CPU code that loses to a 100 us GPU dispatch at every size tested.
// The flop cut (5e6) leaves an 8x margin on the widest shape that moves to the
// CPU arm in the routing sweep, so the load-dependent CPU pool wake (5 us idle,
// 100-300 us under load) cannot turn one of these rows into a loss.
#define CONV2D_AUTO_CPU_TINY_FLOPS 1.0e5
#define CONV2D_AUTO_CPU_MAX_FLOPS 5.0e6
#define CONV2D_AUTO_CPU_MIN_CI_1X1 8u
#define CONV2D_AUTO_CPU_MIN_CI 16u

typedef enum gpu_exec_path {
    GPU_PATH_DIRECT_1X1 = 0,
    GPU_PATH_DEPTHWISE = 1,
    GPU_PATH_WINO2 = 2,
    GPU_PATH_WINO4 = 3,
    GPU_PATH_IMPLICIT_GEMM = 4,
} gpu_exec_path;

struct bm_gpu_conv2d {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    id<MTLBuffer> dummy_buf;
    uint64_t signal;

    bm_conv2d_desc desc;
    uint32_t ho, wo;
    size_t elem_bytes;
    size_t in_bytes, w_bytes, b_bytes, out_bytes;
    double total_flops;

    bm_conv2d_algo forced_algo;
    gpu_exec_path path;
    int prepared;

    // Compiled pipelines
    id<MTLComputePipelineState> p_wino_flt;
    id<MTLComputePipelineState> p_wino_in;
    id<MTLComputePipelineState> p_wino_out;
    id<MTLComputePipelineState> p_bgemm_64;
    id<MTLComputePipelineState> p_bgemm_32;

    id<MTLComputePipelineState> p_pack_w;
    id<MTLComputePipelineState> p_igemm_64_al;
    id<MTLComputePipelineState> p_igemm_32_al;
    id<MTLComputePipelineState> p_igemm_64_gen;
    id<MTLComputePipelineState> p_igemm_32_gen;

    id<MTLComputePipelineState> p_dw_k3_fast;
    id<MTLComputePipelineState> p_dw_4x1_al;
    id<MTLComputePipelineState> p_dw_4x1_gen;
    id<MTLComputePipelineState> p_dw_gen;
    uint32_t dw_fixed_k;

    // Private scratch & cached transformed weights
    id<MTLBuffer> cached_w_priv;
    id<MTLBuffer> dyn_w_priv;
    void *cached_w_handle;
    size_t cached_w_off;
    int has_cached_w;

    id<MTLBuffer> v_priv;
    id<MTLBuffer> m_priv;
    uint32_t wino_p_chunk;
    uint32_t ci_pad, co_pad;
    uint32_t kk_pad, co_g_pad;

    // Paired CPU plan & adaptive hetero balance state
    bm_cpu_conv2d *cpu_plan;
    const void *cpu_static_w;
    const void *cpu_cached_w;
    const void *cpu_cached_b;
    int has_cpu_static_w;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
    uint32_t hetero_calls;
    uint32_t hetero_split;

    pthread_mutex_t lock;
};

static id<MTLComputePipelineState>
compile_pipeline(id<MTLDevice> dev, NSString *src, NSString *fn, char *message,
                 size_t message_size)
{
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (message != NULL && message_size > 0u) {
            snprintf(message, message_size, "Metal compile error (%s): %s",
                     fn.UTF8String,
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        return nil;
    }
    id<MTLFunction> f = [lib newFunctionWithName:fn];
    if (f == nil) {
        set_msg(message, message_size, "Metal function missing from library");
        return nil;
    }
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:f error:&err];
    if (pso == nil) {
        if (message != NULL && message_size > 0u) {
            snprintf(message, message_size, "Metal pipeline error (%s): %s",
                     fn.UTF8String,
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
    }
    return pso;
}

static int gpu_algo_compatible(const bm_conv2d_desc *d, bm_conv2d_algo algo)
{
    switch (algo) {
    case BM_CONV2D_ALGO_AUTO:
    case BM_CONV2D_ALGO_IMPLICIT_GEMM:
        return 1;
    case BM_CONV2D_ALGO_DIRECT_1X1:
        return d->kh == 1u && d->kw == 1u && d->sh == 1u && d->sw == 1u &&
               d->ph == 0u && d->pw == 0u && d->groups == 1u;
    case BM_CONV2D_ALGO_DEPTHWISE:
        return d->groups == d->ci && d->ci == d->co;
    case BM_CONV2D_ALGO_WINOGRAD_2X2:
        return d->kh == 3u && d->kw == 3u && d->sh == 1u && d->sw == 1u &&
               d->dh == 1u && d->dw == 1u && d->groups == 1u;
    default:
        return 0;
    }
}

static gpu_exec_path pick_gpu_path(const bm_conv2d_desc *d, uint32_t ho,
                                   uint32_t wo, bm_conv2d_algo algo)
{
    bm_conv2d_algo a =
        algo == BM_CONV2D_ALGO_AUTO ? bm_conv2d_select_algo(d) : algo;
    if (a == BM_CONV2D_ALGO_DIRECT_1X1) {
        return GPU_PATH_DIRECT_1X1;
    }
    if (a == BM_CONV2D_ALGO_DEPTHWISE) {
        return GPU_PATH_DEPTHWISE;
    }
    if (a == BM_CONV2D_ALGO_WINOGRAD_2X2) {
        // Explicit WINOGRAD_2X2 forces exact F(2x2, 3x3).
        // AUTO promotes medium/large spatial & channel shapes to strict-FP32
        // F(4x4, 3x3) (16.7-19.1 effective TFLOPS on M4 Pro G16).
        if (algo == BM_CONV2D_ALGO_AUTO && ho >= 24u && wo >= 24u &&
            d->ci >= 64u && d->co >= 64u) {
            return GPU_PATH_WINO4;
        }
        return GPU_PATH_WINO2;
    }
    return GPU_PATH_IMPLICIT_GEMM;
}

// 1 when AUTO should run the paired CPU plan instead of the GPU. Keyed on the
// plan's flop estimate and on the shape terms that decide whether the CPU plan
// has a vectorised path for it.
static int auto_prefers_cpu(const bm_gpu_conv2d *plan)
{
    const bm_conv2d_desc *d = &plan->desc;
    if (plan->total_flops < CONV2D_AUTO_CPU_TINY_FLOPS) {
        return 1;
    }
    if (d->groups != 1u || plan->total_flops >= CONV2D_AUTO_CPU_MAX_FLOPS) {
        return 0;
    }
    if (d->kh == 1u && d->kw == 1u) {
        return d->ci >= CONV2D_AUTO_CPU_MIN_CI_1X1;
    }
    return d->ci >= CONV2D_AUTO_CPU_MIN_CI;
}

static uint32_t compute_wino_p_chunk(uint32_t total_p, uint32_t slices,
                                     uint32_t ci_pad, uint32_t co_pad)
{
    if (total_p == 0u) {
        return 1u;
    }
    uint64_t per_tile = (uint64_t)slices * ((uint64_t)ci_pad + (uint64_t)co_pad);
    uint64_t total_floats = per_tile * (uint64_t)total_p;
    if (total_floats > CONV_WINO_MAX_SCRATCH_FLOATS) {
        uint32_t chunk = (uint32_t)(CONV_WINO_MAX_SCRATCH_FLOATS / per_tile);
        chunk = (chunk / 64u) * 64u;
        if (chunk < 64u) {
            chunk = 64u;
        }
        return chunk < total_p ? chunk : total_p;
    }
    return total_p;
}

// ---------------------------------------------------------------------------
// Internal GPU Encode (supports arbitrary output row slice [row_start, row_end))
// Caller MUST hold plan->lock and have validated buffer bounds & prepared state!
// ---------------------------------------------------------------------------

static bm_status encode_gpu_rows_locked(bm_gpu_conv2d *plan,
                                        id<MTLCommandBuffer> cb,
                                        id<MTLBuffer> in_buf, size_t in_off,
                                        id<MTLBuffer> w_buf, size_t w_off,
                                        id<MTLBuffer> bias_buf, size_t bias_off,
                                        id<MTLBuffer> out_buf, size_t out_off,
                                        uint32_t row_start, uint32_t row_count)
{
    if (row_count == 0u) {
        return BM_OK;
    }
    const bm_conv2d_desc *d = &plan->desc;
    id<MTLBuffer> b_bind = d->has_bias ? bias_buf : plan->dummy_buf;
    size_t b_off_bind = d->has_bias ? bias_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    if (plan->path == GPU_PATH_WINO2 || plan->path == GPU_PATH_WINO4) {
        int is_f4 = plan->path == GPU_PATH_WINO4;
        uint32_t mt = is_f4 ? 4u : 2u;
        uint32_t slices = is_f4 ? 36u : 16u;
        uint32_t th = (plan->ho + mt - 1u) / mt;
        uint32_t tw = (plan->wo + mt - 1u) / mt;
        uint32_t row_end = row_start + row_count;

        // Determine contiguous tile range [p_first, p_last) covering [row_start, row_end)
        uint32_t n0 = row_start / plan->ho;
        uint32_t y0_in_n0 = row_start - n0 * plan->ho;
        uint32_t n1 = (row_end - 1u) / plan->ho;
        uint32_t y1_in_n1 = (row_end - 1u) - n1 * plan->ho;
        uint32_t p_first = (n0 * th + y0_in_n0 / mt) * tw;
        uint32_t p_last = (n1 * th + y1_in_n1 / mt + 1u) * tw;
        uint32_t p_total = p_last - p_first;

        // Filter buffer: reuse cached U if static weight matches, else transform on the fly
        id<MTLBuffer> u_use = nil;
        if (plan->has_cached_w && (__bridge void *)w_buf == plan->cached_w_handle &&
            w_off == plan->cached_w_off) {
            u_use = plan->cached_w_priv;
        } else {
            u_use = plan->dyn_w_priv;
            gpu_wino_params fp = {
                .n = d->n, .hi = d->hi, .wi = d->wi, .ho = plan->ho, .wo = plan->wo,
                .ci = d->ci, .co = d->co, .ci_pad = plan->ci_pad, .co_pad = plan->co_pad,
                .ph = d->ph, .pw = d->pw, .th = th, .tw = tw,
                .p_base = 0u, .p_cnt = 0u, .row_start = row_start, .row_end = row_end,
                .has_bias = (uint32_t)d->has_bias, .act = (uint32_t)d->act,
            };
            [enc setComputePipelineState:plan->p_wino_flt];
            [enc setBuffer:w_buf offset:w_off atIndex:0];
            [enc setBuffer:u_use offset:0 atIndex:1];
            [enc setBytes:&fp length:sizeof fp atIndex:2];
            [enc dispatchThreads:MTLSizeMake(plan->ci_pad, plan->co_pad, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }

        uint32_t chunk = plan->wino_p_chunk;
        for (uint32_t off = 0u; off < p_total; off += chunk) {
            uint32_t pc = p_total - off < chunk ? (p_total - off) : chunk;
            gpu_wino_params wp = {
                .n = d->n, .hi = d->hi, .wi = d->wi, .ho = plan->ho, .wo = plan->wo,
                .ci = d->ci, .co = d->co, .ci_pad = plan->ci_pad, .co_pad = plan->co_pad,
                .ph = d->ph, .pw = d->pw, .th = th, .tw = tw,
                .p_base = p_first + off, .p_cnt = pc,
                .row_start = row_start, .row_end = row_end,
                .has_bias = (uint32_t)d->has_bias, .act = (uint32_t)d->act,
            };

            // Stage 1: Input transform
            [enc setComputePipelineState:plan->p_wino_in];
            [enc setBuffer:in_buf offset:in_off atIndex:0];
            [enc setBuffer:plan->v_priv offset:0 atIndex:1];
            [enc setBytes:&wp length:sizeof wp atIndex:2];
            [enc dispatchThreads:MTLSizeMake(plan->ci_pad, pc, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            // Stage 2: Batched 16- or 36-slice float32 GEMM
            uint32_t tm64 = (pc + 63u) / 64u;
            uint32_t tn64 = (plan->co_pad + 63u) / 64u;
            int use_64 = (pc >= 64u && plan->co_pad >= 64u &&
                          (uint64_t)tm64 * tn64 * slices >= 80ull);
            uint32_t bm = use_64 ? 64u : 32u;
            uint32_t bn = use_64 ? 64u : 32u;
            gpu_bgemm_params bp = {
                .m = pc,
                .n = plan->co_pad,
                .k = plan->ci_pad,
                .batch = slices,
                .tiles_m = (pc + bm - 1u) / bm,
                .tiles_n = (plan->co_pad + bn - 1u) / bn,
            };
            [enc setComputePipelineState:use_64 ? plan->p_bgemm_64 : plan->p_bgemm_32];
            [enc setBuffer:plan->v_priv offset:0 atIndex:0];
            [enc setBuffer:u_use offset:0 atIndex:1];
            [enc setBuffer:plan->m_priv offset:0 atIndex:2];
            [enc setBytes:&bp length:sizeof bp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((size_t)bp.tiles_m * bp.tiles_n,
                                                  slices, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Stage 3: Output transform + bias + activation
            [enc setComputePipelineState:plan->p_wino_out];
            [enc setBuffer:plan->m_priv offset:0 atIndex:0];
            [enc setBuffer:b_bind offset:b_off_bind atIndex:1];
            [enc setBuffer:out_buf offset:out_off atIndex:2];
            [enc setBytes:&wp length:sizeof wp atIndex:3];
            [enc dispatchThreads:MTLSizeMake(d->co, pc, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
    } else if (plan->path == GPU_PATH_DEPTHWISE) {
        uint32_t dw_vec = d->dtype == BM_CONV2D_F16 ? 8u : 4u;
        uint32_t dw_aligned_vec =
            ((in_off & 15u) == 0u && (d->ci % dw_vec) == 0u) ? 1u : 0u;
        gpu_dw_params dp = {
            .n = d->n, .hi = d->hi, .wi = d->wi, .ho = plan->ho, .wo = plan->wo,
            .c = d->ci, .kh = d->kh, .kw = d->kw, .sh = d->sh, .sw = d->sw,
            .ph = d->ph, .pw = d->pw, .dh = d->dh, .dw = d->dw,
            .row_start = row_start, .row_count = row_count,
            .has_bias = (uint32_t)d->has_bias, .act = (uint32_t)d->act,
            .aligned_vec = dw_aligned_vec,
        };
        int use_k3_fast = (plan->p_dw_k3_fast != nil &&
                           (in_off & 15u) == 0u && (out_off & 7u) == 0u &&
                           (!d->has_bias || (bias_off & 7u) == 0u) &&
                           (d->ci % 8u) == 0u);
        if (use_k3_fast) {
            [enc setComputePipelineState:plan->p_dw_k3_fast];
            [enc setBuffer:in_buf offset:in_off atIndex:0];
            [enc setBuffer:w_buf offset:w_off atIndex:1];
            [enc setBuffer:b_bind offset:b_off_bind atIndex:2];
            [enc setBuffer:out_buf offset:out_off atIndex:3];
            [enc setBytes:&dp length:sizeof dp atIndex:4];
            uint32_t tiles_h = (plan->ho + 7u) / 8u;
            MTLSize grid = MTLSizeMake((d->ci + 31u) / 32u, (plan->wo + 7u) / 8u,
                                       (size_t)d->n * tiles_h);
            [enc dispatchThreadgroups:grid
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (plan->p_dw_4x1_al != nil) {
            id<MTLComputePipelineState> pso =
                dw_aligned_vec ? plan->p_dw_4x1_al : plan->p_dw_4x1_gen;
            [enc setComputePipelineState:pso];
            [enc setBuffer:in_buf offset:in_off atIndex:0];
            [enc setBuffer:w_buf offset:w_off atIndex:1];
            [enc setBuffer:b_bind offset:b_off_bind atIndex:2];
            [enc setBuffer:out_buf offset:out_off atIndex:3];
            [enc setBytes:&dp length:sizeof dp atIndex:4];
            uint32_t tiles_h = (plan->ho + 7u) / 8u;
            MTLSize grid = MTLSizeMake((d->ci + 31u) / 32u, (plan->wo + 7u) / 8u,
                                       (size_t)d->n * tiles_h);
            [enc dispatchThreadgroups:grid
                threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        } else {
            [enc setComputePipelineState:plan->p_dw_gen];
            [enc setBuffer:in_buf offset:in_off atIndex:0];
            [enc setBuffer:w_buf offset:w_off atIndex:1];
            [enc setBuffer:b_bind offset:b_off_bind atIndex:2];
            [enc setBuffer:out_buf offset:out_off atIndex:3];
            [enc setBytes:&dp length:sizeof dp atIndex:4];
            [enc dispatchThreads:MTLSizeMake(d->ci, plan->wo, row_count)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 2)];
        }
    } else {
        // DIRECT_1X1 or IMPLICIT_GEMM
        uint32_t ci_g = d->ci / d->groups;
        uint32_t co_g = d->co / d->groups;
        uint32_t kk = d->kh * d->kw * ci_g;
        uint32_t m_cur = row_count * plan->wo;
        uint32_t pos_base = row_start * plan->wo;
        uint32_t vec = d->dtype == BM_CONV2D_F16 ? 8u : 4u;
        int aligned_a = (ci_g % vec == 0u) && ((in_off & 15u) == 0u) &&
                        ((d->ci * plan->elem_bytes) % 16u == 0u);

        uint32_t tm64 = (m_cur + 63u) / 64u;
        uint32_t tn64 = (plan->co_g_pad + 63u) / 64u;
        int use_64 = (m_cur >= 64u && plan->co_g_pad >= 64u &&
                      (uint64_t)tm64 * tn64 * d->groups >= 40ull);
        uint32_t bm = use_64 ? 64u : 32u;
        uint32_t bn = use_64 ? 64u : 32u;

        gpu_igemm_params ip = {
            .n = d->n, .hi = d->hi, .wi = d->wi, .ho = plan->ho, .wo = plan->wo,
            .ci = d->ci, .co = d->co, .ci_g = ci_g, .co_g = co_g,
            .co_g_pad = plan->co_g_pad,
            .kh = d->kh, .kw = d->kw, .sh = d->sh, .sw = d->sw,
            .ph = d->ph, .pw = d->pw, .dh = d->dh, .dw = d->dw,
            .groups = d->groups, .kk = kk, .kk_pad = plan->kk_pad,
            .pos_base = pos_base, .m_cur = m_cur,
            .tiles_m = (m_cur + bm - 1u) / bm,
            .tiles_n = (plan->co_g_pad + bn - 1u) / bn,
            .has_bias = (uint32_t)d->has_bias, .act = (uint32_t)d->act,
        };

        id<MTLBuffer> w_use = nil;
        if (plan->has_cached_w && (__bridge void *)w_buf == plan->cached_w_handle &&
            w_off == plan->cached_w_off) {
            w_use = plan->cached_w_priv;
        } else {
            w_use = plan->dyn_w_priv;
            [enc setComputePipelineState:plan->p_pack_w];
            [enc setBuffer:w_buf offset:w_off atIndex:0];
            [enc setBuffer:w_use offset:0 atIndex:1];
            [enc setBytes:&ip length:sizeof ip atIndex:2];
            [enc dispatchThreads:MTLSizeMake(plan->co_g_pad, plan->kk_pad, d->groups)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }

        id<MTLComputePipelineState> pso =
            aligned_a ? (use_64 ? plan->p_igemm_64_al : plan->p_igemm_32_al)
                      : (use_64 ? plan->p_igemm_64_gen : plan->p_igemm_32_gen);
        [enc setComputePipelineState:pso];
        [enc setBuffer:in_buf offset:in_off atIndex:0];
        [enc setBuffer:w_use offset:0 atIndex:1];
        [enc setBuffer:b_bind offset:b_off_bind atIndex:2];
        [enc setBuffer:out_buf offset:out_off atIndex:3];
        [enc setBytes:&ip length:sizeof ip atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((size_t)ip.tiles_m * ip.tiles_n,
                                              d->groups, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Adaptive Hetero Split Helpers
// ---------------------------------------------------------------------------

static uint32_t hetero_row_quantum(const bm_gpu_conv2d *plan)
{
    if (plan->path == GPU_PATH_WINO4) {
        return 4u;
    }
    if (plan->path == GPU_PATH_WINO2) {
        return 2u;
    }
    return 1u;
}

static uint32_t hetero_seed_split(const bm_gpu_conv2d *plan)
{
    uint32_t R = plan->desc.n * plan->ho;
    uint32_t q = hetero_row_quantum(plan);
    if (R < 2u * q) {
        return R;
    }
    // Initial 72% GPU / 28% CPU split matches measured G16 vs SME2 ratio.
    uint32_t rows = (uint32_t)(((double)R * 0.72 / (double)q) + 0.5) * q;
    if (rows < q) {
        rows = q;
    }
    if (rows > R - q) {
        rows = R - q;
    }
    return rows;
}

static void update_rate(double *rate, double flops, uint64_t ns)
{
    if (ns == 0ull || flops <= 0.0) {
        return;
    }
    double m = flops / (double)ns;
    if (*rate <= 0.0 || m > CONV_HETERO_SNAP_RATIO * (*rate)) {
        *rate = m;
    } else {
        *rate = (1.0 - CONV_HETERO_RATE_WEIGHT) * (*rate) +
                CONV_HETERO_RATE_WEIGHT * m;
    }
}

static void update_latency(double *lat, uint64_t ns)
{
    if (ns == 0ull || ns >= CONV_HETERO_OVERHEAD_CAP_NS) {
        return;
    }
    double m = (double)ns;
    if (*lat <= 0.0 || m * CONV_HETERO_SNAP_RATIO < *lat) {
        *lat = m;
    } else {
        *lat = (1.0 - CONV_HETERO_RATE_WEIGHT) * (*lat) +
               CONV_HETERO_RATE_WEIGHT * m;
    }
}

static void hetero_rebalance(bm_gpu_conv2d *plan)
{
    if (plan->gpu_rate <= 0.0 || plan->cpu_rate <= 0.0) {
        return;
    }
    uint32_t R = plan->desc.n * plan->ho;
    uint32_t q = hetero_row_quantum(plan);
    if (R < 2u * q) {
        plan->hetero_split = R;
        return;
    }
    double share = plan->gpu_rate / (plan->gpu_rate + plan->cpu_rate);
    double target = (double)R * share;
    double overhead = plan->gpu_launch_ns + plan->gpu_wake_ns;
    if (overhead > 0.0 && plan->total_flops > 0.0) {
        double fpr = plan->total_flops / (double)R;
        double eff = (plan->gpu_rate * plan->cpu_rate) /
                     (plan->gpu_rate + plan->cpu_rate);
        double shift = overhead * eff / fpr;
        target = target > shift ? (target - shift) : 0.0;
    }
    uint32_t rows = (uint32_t)floor(target / (double)q + 0.5) * q;
    if (R >= 4u * q) {
        // Keep at least half the rows on the GPU so a cold P-state start
        // cannot starve the GPU into staying at low clock frequencies.
        uint32_t lo = (uint32_t)floor((double)R * 0.55 / (double)q) * q;
        uint32_t hi = (uint32_t)ceil((double)R * 0.88 / (double)q) * q;
        if (lo < q) lo = q;
        if (hi > R - q) hi = R - q;
        if (rows < lo) rows = lo;
        if (rows > hi) rows = hi;
    }
    if (rows < q) {
        rows = q;
    }
    if (rows > R - q) {
        rows = R - q;
    }
    plan->hetero_split = rows;
}

static bm_status wait_event_spin(bm_gpu_conv2d *plan, uint64_t sig)
{
    uint64_t deadline = bm_cpu_now_ns() + CONV_GPU_SPIN_TIMEOUT_NS;
    while (plan->event.signaledValue < sig) {
        if (bm_cpu_now_ns() > deadline) {
            [plan->event waitUntilSignaledValue:sig timeoutMS:1000];
            if (plan->event.signaledValue < sig) {
                return BM_ERR_GPU;
            }
            break;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public GPU & Whole-Machine API
// ---------------------------------------------------------------------------

bm_status bm_gpu_conv2d_create(void *device, void *queue,
                               const bm_conv2d_desc *desc, bm_gpu_conv2d **out,
                               char *message, size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "null output plan pointer");
        return BM_ERR_ARG;
    }
    uint32_t ho = 0u, wo = 0u;
    bm_status st = bm_conv2d_desc_check(desc, &ho, &wo);
    if (st != BM_OK) {
        set_msg(message, message_size, "invalid conv2d descriptor");
        return st;
    }

    @autoreleasepool {
        id<MTLDevice> dev =
            device != NULL ? (__bridge id<MTLDevice>)device
                           : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        id<MTLCommandQueue> q =
            queue != NULL ? (__bridge id<MTLCommandQueue>)queue
                          : [dev newCommandQueue];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        id<MTLBuffer> dummy =
            [dev newBufferWithLength:16u options:MTLResourceStorageModePrivate];
        if (q == nil || ev == nil || dummy == nil) {
            set_msg(message, message_size,
                    "Metal refused queue, shared event, or scratch buffer");
            return BM_ERR_METAL;
        }

        bm_gpu_conv2d *plan = calloc(1u, sizeof *plan);
        if (plan == NULL) {
            set_msg(message, message_size, "out of host memory");
            return BM_ERR_MEMORY;
        }
        if (pthread_mutex_init(&plan->lock, NULL) != 0) {
            free(plan);
            set_msg(message, message_size, "failed to initialize mutex");
            return BM_ERR_MEMORY;
        }
        plan->device = dev;
        plan->queue = q;
        plan->event = ev;
        plan->dummy_buf = dummy;
        plan->desc = *desc;
        plan->ho = ho;
        plan->wo = wo;
        plan->elem_bytes = desc->dtype == BM_CONV2D_F32 ? 4u : 2u;
        plan->in_bytes = (size_t)desc->n * desc->hi * desc->wi * desc->ci *
                         plan->elem_bytes;
        plan->w_bytes = (size_t)desc->co * desc->kh * desc->kw *
                        (desc->ci / desc->groups) * plan->elem_bytes;
        plan->b_bytes = (size_t)desc->co * plan->elem_bytes;
        plan->out_bytes =
            (size_t)desc->n * ho * wo * desc->co * plan->elem_bytes;
        plan->total_flops = 2.0 * (double)desc->n * ho * wo * desc->co *
                            desc->kh * desc->kw * (desc->ci / desc->groups);
        plan->forced_algo = BM_CONV2D_ALGO_AUTO;
        plan->path = pick_gpu_path(desc, ho, wo, BM_CONV2D_ALGO_AUTO);
        plan->hetero_split = hetero_seed_split(plan);
        *out = plan;
    }
    return BM_OK;
}

void bm_gpu_conv2d_free(bm_gpu_conv2d *plan)
{
    if (plan == NULL) {
        return;
    }
    @autoreleasepool {
        bm_cpu_conv2d_free(plan->cpu_plan);
        plan->cpu_plan = NULL;
        pthread_mutex_destroy(&plan->lock);
        plan->p_wino_flt = nil;
        plan->p_wino_in = nil;
        plan->p_wino_out = nil;
        plan->p_bgemm_64 = nil;
        plan->p_bgemm_32 = nil;
        plan->p_pack_w = nil;
        plan->p_igemm_64_al = nil;
        plan->p_igemm_32_al = nil;
        plan->p_igemm_64_gen = nil;
        plan->p_igemm_32_gen = nil;
        plan->p_dw_k3_fast = nil;
        plan->p_dw_4x1_al = nil;
        plan->p_dw_4x1_gen = nil;
        plan->p_dw_gen = nil;
        plan->cached_w_priv = nil;
        plan->dyn_w_priv = nil;
        plan->v_priv = nil;
        plan->m_priv = nil;
        plan->dummy_buf = nil;
        plan->event = nil;
        plan->queue = nil;
        plan->device = nil;
        free(plan);
    }
}

bm_status bm_gpu_conv2d_set_algo(bm_gpu_conv2d *plan, bm_conv2d_algo algo)
{
    if (plan == NULL || !gpu_algo_compatible(&plan->desc, algo)) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&plan->lock);
    gpu_exec_path np = pick_gpu_path(&plan->desc, plan->ho, plan->wo, algo);
    plan->forced_algo = algo;
    if (np != plan->path) {
        plan->path = np;
        plan->prepared = 0;
        plan->has_cached_w = 0;
        plan->cached_w_handle = NULL;
        plan->cached_w_off = 0u;
        plan->hetero_split = hetero_seed_split(plan);
        plan->gpu_rate = 0.0;
        plan->cpu_rate = 0.0;
        plan->hetero_calls = 0u;
    }
    if (plan->cpu_plan != NULL) {
        bm_cpu_conv2d_set_algo(plan->cpu_plan, algo);
        plan->cpu_cached_w = NULL;
        plan->cpu_cached_b = NULL;
        plan->cpu_static_w = NULL;
        plan->has_cpu_static_w = 0;
    }
    pthread_mutex_unlock(&plan->lock);
    return BM_OK;
}

static bm_status prepare_locked(bm_gpu_conv2d *plan, bm_conv2d_mode mode,
                                void *weight_buf, size_t weight_off,
                                char *message, size_t message_size)
{
    const bm_conv2d_desc *d = &plan->desc;
    int is_f16 = d->dtype == BM_CONV2D_F16;

    id<MTLBuffer> w_mtl = (__bridge id<MTLBuffer>)weight_buf;
    if (w_mtl != nil &&
        !check_buf_range(w_mtl, weight_off, plan->w_bytes, plan->elem_bytes)) {
        set_msg(message, message_size,
                "weight buffer is undersized or misaligned");
        return BM_ERR_ARG;
    }

    // Build GPU pipelines & private scratch unless pure CPU mode
    if (mode != BM_CONV2D_CPU && !plan->prepared) {
        if (plan->path == GPU_PATH_WINO2 || plan->path == GPU_PATH_WINO4) {
            int is_f4 = plan->path == GPU_PATH_WINO4;
            uint32_t mt = is_f4 ? 4u : 2u;
            uint32_t slices = is_f4 ? 36u : 16u;
            uint32_t th = (plan->ho + mt - 1u) / mt;
            uint32_t tw = (plan->wo + mt - 1u) / mt;
            uint32_t total_p = d->n * th * tw;
            plan->ci_pad = (d->ci + 15u) & ~15u;
            plan->co_pad = (d->co + 15u) & ~15u;
            plan->wino_p_chunk =
                compute_wino_p_chunk(total_p, slices, plan->ci_pad, plan->co_pad);

            NSString *tx_src = build_wino_tx_msl(is_f16, d->act);
            plan->p_wino_flt = compile_pipeline(
                plan->device, tx_src, is_f4 ? @"wino4_filter" : @"wino2_filter",
                message, message_size);
            plan->p_wino_in = compile_pipeline(
                plan->device, tx_src, is_f4 ? @"wino4_in" : @"wino2_in",
                message, message_size);
            plan->p_wino_out = compile_pipeline(
                plan->device, tx_src, is_f4 ? @"wino4_out" : @"wino2_out",
                message, message_size);
            NSString *g64 = build_batched_gemm_msl(64, 64, 16, 2, 2, 4, 2, 4);
            NSString *g32 = build_batched_gemm_msl(32, 32, 16, 2, 2, 4, 2, 4);
            plan->p_bgemm_64 = compile_pipeline(plan->device, g64, @"conv_bgemm",
                                                message, message_size);
            plan->p_bgemm_32 = compile_pipeline(plan->device, g32, @"conv_bgemm",
                                                message, message_size);
            if (!plan->p_wino_flt || !plan->p_wino_in || !plan->p_wino_out ||
                !plan->p_bgemm_64 || !plan->p_bgemm_32) {
                return BM_ERR_METAL;
            }
            size_t u_bytes =
                (size_t)slices * plan->ci_pad * plan->co_pad * sizeof(float);
            size_t v_bytes = (size_t)slices * plan->wino_p_chunk *
                             plan->ci_pad * sizeof(float);
            size_t m_bytes = (size_t)slices * plan->wino_p_chunk *
                             plan->co_pad * sizeof(float);
            plan->cached_w_priv =
                [plan->device newBufferWithLength:u_bytes
                                          options:MTLResourceStorageModePrivate];
            plan->dyn_w_priv =
                [plan->device newBufferWithLength:u_bytes
                                          options:MTLResourceStorageModePrivate];
            plan->v_priv =
                [plan->device newBufferWithLength:v_bytes
                                          options:MTLResourceStorageModePrivate];
            plan->m_priv =
                [plan->device newBufferWithLength:m_bytes
                                          options:MTLResourceStorageModePrivate];
            if (!plan->cached_w_priv || !plan->dyn_w_priv || !plan->v_priv ||
                !plan->m_priv) {
                set_msg(message, message_size,
                        "cannot allocate Winograd private scratch");
                return BM_ERR_MEMORY;
            }
        } else if (plan->path == GPU_PATH_DEPTHWISE) {
            int s1d1 = (d->sh == 1u && d->sw == 1u && d->dh == 1u && d->dw == 1u);
            uint32_t fk = (s1d1 && d->kh == d->kw &&
                           (d->kh == 3u || d->kh == 5u || d->kh == 7u))
                              ? d->kh
                              : 3u;
            plan->dw_fixed_k = fk;
            NSString *dw_src = build_dw_msl(is_f16, fk, d->act);
            plan->p_dw_gen = compile_pipeline(plan->device, dw_src, @"dw_general",
                                              message, message_size);
            if (!plan->p_dw_gen) {
                return BM_ERR_METAL;
            }
            if (s1d1 && d->kh == d->kw &&
                (d->kh == 3u || d->kh == 5u || d->kh == 7u)) {
                plan->p_dw_4x1_al = compile_pipeline(
                    plan->device, dw_src, @"dw_4x1_al", message, message_size);
                plan->p_dw_4x1_gen = compile_pipeline(
                    plan->device, dw_src, @"dw_4x1_gen", message, message_size);
                if (!plan->p_dw_4x1_al || !plan->p_dw_4x1_gen) {
                    return BM_ERR_METAL;
                }
                if (is_f16 && d->kh == 3u) {
                    plan->p_dw_k3_fast = compile_pipeline(
                        plan->device, dw_src, @"dw_k3_4px_f16", message,
                        message_size);
                    if (!plan->p_dw_k3_fast) {
                        return BM_ERR_METAL;
                    }
                }
            }
        } else {
            // DIRECT_1X1 or IMPLICIT_GEMM
            int is_1x1 = plan->path == GPU_PATH_DIRECT_1X1;
            uint32_t ci_g = d->ci / d->groups;
            uint32_t co_g = d->co / d->groups;
            uint32_t kk = d->kh * d->kw * ci_g;
            uint32_t pad = is_f16 ? 8u : 4u;
            plan->kk_pad = (kk + 15u) & ~15u;
            plan->co_g_pad = (co_g + 15u) & ~15u;

            NSString *s64a =
                build_igemm_msl(is_f16, 64, 64, 16, 2, 2, pad, is_1x1, 1, d->act);
            NSString *s32a =
                build_igemm_msl(is_f16, 32, 32, 16, 2, 2, pad, is_1x1, 1, d->act);
            NSString *s64g =
                build_igemm_msl(is_f16, 64, 64, 16, 2, 2, pad, is_1x1, 0, d->act);
            NSString *s32g =
                build_igemm_msl(is_f16, 32, 32, 16, 2, 2, pad, is_1x1, 0, d->act);

            plan->p_pack_w = compile_pipeline(
                plan->device, s64g, @"pack_w_hwio", message, message_size);
            plan->p_igemm_64_al = compile_pipeline(
                plan->device, s64a, @"conv_igemm", message, message_size);
            plan->p_igemm_32_al = compile_pipeline(
                plan->device, s32a, @"conv_igemm", message, message_size);
            plan->p_igemm_64_gen = compile_pipeline(
                plan->device, s64g, @"conv_igemm", message, message_size);
            plan->p_igemm_32_gen = compile_pipeline(
                plan->device, s32g, @"conv_igemm", message, message_size);
            if (!plan->p_pack_w || !plan->p_igemm_64_al ||
                !plan->p_igemm_32_al || !plan->p_igemm_64_gen ||
                !plan->p_igemm_32_gen) {
                return BM_ERR_METAL;
            }
            size_t wb = (size_t)d->groups * plan->kk_pad * plan->co_g_pad *
                        plan->elem_bytes;
            plan->cached_w_priv =
                [plan->device newBufferWithLength:wb
                                          options:MTLResourceStorageModePrivate];
            plan->dyn_w_priv =
                [plan->device newBufferWithLength:wb
                                          options:MTLResourceStorageModePrivate];
            if (!plan->cached_w_priv || !plan->dyn_w_priv) {
                set_msg(message, message_size,
                        "cannot allocate weight packing private scratch");
                return BM_ERR_MEMORY;
            }
        }
        plan->prepared = 1;
    }

    // Pre-transform / pre-pack static GPU weight when supplied
    if (mode != BM_CONV2D_CPU && w_mtl != nil &&
        plan->path != GPU_PATH_DEPTHWISE) {
        id<MTLCommandBuffer> cb = [plan->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            set_msg(message, message_size,
                    "Metal refused filter pre-transform command buffer");
            return BM_ERR_METAL;
        }
        if (plan->path == GPU_PATH_WINO2 || plan->path == GPU_PATH_WINO4) {
            uint32_t mt = plan->path == GPU_PATH_WINO4 ? 4u : 2u;
            gpu_wino_params fp = {
                .n = d->n, .hi = d->hi, .wi = d->wi, .ho = plan->ho, .wo = plan->wo,
                .ci = d->ci, .co = d->co, .ci_pad = plan->ci_pad, .co_pad = plan->co_pad,
                .ph = d->ph, .pw = d->pw,
                .th = (plan->ho + mt - 1u) / mt, .tw = (plan->wo + mt - 1u) / mt,
                .p_base = 0u, .p_cnt = 0u, .row_start = 0u, .row_end = d->n * plan->ho,
                .has_bias = (uint32_t)d->has_bias, .act = (uint32_t)d->act,
            };
            [enc setComputePipelineState:plan->p_wino_flt];
            [enc setBuffer:w_mtl offset:weight_off atIndex:0];
            [enc setBuffer:plan->cached_w_priv offset:0 atIndex:1];
            [enc setBytes:&fp length:sizeof fp atIndex:2];
            [enc dispatchThreads:MTLSizeMake(plan->ci_pad, plan->co_pad, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        } else {
            uint32_t ci_g = d->ci / d->groups;
            uint32_t co_g = d->co / d->groups;
            gpu_igemm_params ip;
            memset(&ip, 0, sizeof ip);
            ip.ci_g = ci_g;
            ip.co_g = co_g;
            ip.co_g_pad = plan->co_g_pad;
            ip.groups = d->groups;
            ip.kk = d->kh * d->kw * ci_g;
            ip.kk_pad = plan->kk_pad;
            [enc setComputePipelineState:plan->p_pack_w];
            [enc setBuffer:w_mtl offset:weight_off atIndex:0];
            [enc setBuffer:plan->cached_w_priv offset:0 atIndex:1];
            [enc setBytes:&ip length:sizeof ip atIndex:2];
            [enc dispatchThreads:MTLSizeMake(plan->co_g_pad, plan->kk_pad, d->groups)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            set_msg(message, message_size,
                    "GPU filter pre-transform command buffer failed");
            return BM_ERR_GPU;
        }
        plan->cached_w_handle = weight_buf;
        plan->cached_w_off = weight_off;
        plan->has_cached_w = 1;
    } else if (w_mtl == nil) {
        plan->has_cached_w = 0;
        plan->cached_w_handle = NULL;
        plan->cached_w_off = 0u;
    }

    // Prepare paired CPU plan when CPU / HETERO / AUTO
    if (mode == BM_CONV2D_CPU || mode == BM_CONV2D_HETERO ||
        mode == BM_CONV2D_AUTO) {
        if (w_mtl == nil && plan->has_cpu_static_w && plan->cpu_plan != NULL) {
            bm_cpu_conv2d_free(plan->cpu_plan);
            plan->cpu_plan = NULL;
            plan->cpu_static_w = NULL;
            plan->cpu_cached_w = NULL;
            plan->cpu_cached_b = NULL;
            plan->has_cpu_static_w = 0;
        }
        if (plan->cpu_plan == NULL) {
            bm_status st = bm_cpu_conv2d_create(d, 0u, &plan->cpu_plan);
            if (st != BM_OK) {
                set_msg(message, message_size,
                        "failed to create paired CPU conv2d plan");
                return st;
            }
            if (plan->forced_algo != BM_CONV2D_ALGO_AUTO) {
                bm_cpu_conv2d_set_algo(plan->cpu_plan, plan->forced_algo);
            } else if (mode == BM_CONV2D_HETERO &&
                       plan->path == GPU_PATH_WINO4 &&
                       (uint64_t)36u * (uint64_t)d->ci * (uint64_t)d->co *
                               4ull >
                           24ull * 1024ull * 1024ull) {
                // Keep paired CPU transformed weights inside DRAM headroom when
                // competing with GPU Winograd on large-channel shapes (e.g. C=640).
                bm_cpu_conv2d_set_algo(plan->cpu_plan,
                                       BM_CONV2D_ALGO_WINOGRAD_2X2);
            }
        }
        if (w_mtl != nil && !is_buf_private(w_mtl)) {
            const uint8_t *wp = (const uint8_t *)w_mtl.contents + weight_off;
            plan->cpu_static_w = wp;
            plan->has_cpu_static_w = 1;
            if (!d->has_bias) {
                bm_status st =
                    bm_cpu_conv2d_set_weights(plan->cpu_plan, wp, NULL);
                if (st != BM_OK) {
                    set_msg(message, message_size,
                            "failed to pre-pack CPU weights");
                    return st;
                }
                plan->cpu_cached_w = wp;
                plan->cpu_cached_b = NULL;
            } else {
                plan->cpu_cached_w = NULL;
                plan->cpu_cached_b = NULL;
            }
        }
    }
    return BM_OK;
}

bm_status bm_gpu_conv2d_prepare(bm_gpu_conv2d *plan, bm_conv2d_mode mode,
                                void *weight_buf, size_t weight_off,
                                char *message, size_t message_size)
{
    if (plan == NULL || mode < BM_CONV2D_AUTO || mode > BM_CONV2D_HETERO) {
        set_msg(message, message_size, "invalid plan or conv2d mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        pthread_mutex_lock(&plan->lock);
        bm_status st =
            prepare_locked(plan, mode, weight_buf, weight_off, message,
                           message_size);
        pthread_mutex_unlock(&plan->lock);
        return st;
    }
}

bm_status bm_gpu_conv2d_encode(bm_gpu_conv2d *plan, void *command_buffer,
                               void *in_buf, size_t in_off, void *w_buf,
                               size_t w_off, void *bias_buf, size_t bias_off,
                               void *out_buf, size_t out_off)
{
    if (plan == NULL || command_buffer == NULL || in_buf == NULL ||
        w_buf == NULL || out_buf == NULL) {
        return BM_ERR_ARG;
    }
    if (plan->desc.has_bias && bias_buf == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> bw = (__bridge id<MTLBuffer>)w_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bias_buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out_buf;

        if (!check_buf_range(bi, in_off, plan->in_bytes, plan->elem_bytes) ||
            !check_buf_range(bw, w_off, plan->w_bytes, plan->elem_bytes) ||
            !check_buf_range(bo, out_off, plan->out_bytes, plan->elem_bytes) ||
            (plan->desc.has_bias &&
             !check_buf_range(bb, bias_off, plan->b_bytes, plan->elem_bytes))) {
            return BM_ERR_ARG;
        }

        pthread_mutex_lock(&plan->lock);
        if (!plan->prepared) {
            bm_status ps =
                prepare_locked(plan, BM_CONV2D_GPU, NULL, 0u, NULL, 0u);
            if (ps != BM_OK) {
                pthread_mutex_unlock(&plan->lock);
                return ps;
            }
        }
        bm_status st = encode_gpu_rows_locked(
            plan, cb, bi, in_off, bw, w_off, bb, bias_off, bo, out_off, 0u,
            plan->desc.n * plan->ho);
        pthread_mutex_unlock(&plan->lock);
        return st;
    }
}

bm_status bm_gpu_conv2d_run(bm_gpu_conv2d *plan, void *in_buf, void *w_buf,
                            void *bias_buf, void *out_buf, bm_conv2d_mode mode,
                            double *gpu_ns_out)
{
    if (plan == NULL || in_buf == NULL || w_buf == NULL || out_buf == NULL ||
        mode < BM_CONV2D_AUTO || mode > BM_CONV2D_HETERO) {
        return BM_ERR_ARG;
    }
    if (plan->desc.has_bias && bias_buf == NULL) {
        return BM_ERR_ARG;
    }
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }

    @autoreleasepool {
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)in_buf;
        id<MTLBuffer> bw = (__bridge id<MTLBuffer>)w_buf;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bias_buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)out_buf;

        if (!check_buf_range(bi, 0u, plan->in_bytes, plan->elem_bytes) ||
            !check_buf_range(bw, 0u, plan->w_bytes, plan->elem_bytes) ||
            !check_buf_range(bo, 0u, plan->out_bytes, plan->elem_bytes) ||
            (plan->desc.has_bias &&
             !check_buf_range(bb, 0u, plan->b_bytes, plan->elem_bytes))) {
            return BM_ERR_ARG;
        }

        int any_private = is_buf_private(bi) || is_buf_private(bw) ||
                          is_buf_private(bo) ||
                          (plan->desc.has_bias && is_buf_private(bb));

        // Strictly reject MTLStorageModePrivate on CPU and HETERO across all 4 slots!
        if ((mode == BM_CONV2D_CPU || mode == BM_CONV2D_HETERO) && any_private) {
            return BM_ERR_ARG;
        }

        uint32_t total_rows = plan->desc.n * plan->ho;
        bm_conv2d_mode eff_mode = mode;
        if (eff_mode == BM_CONV2D_AUTO) {
            if (!any_private && auto_prefers_cpu(plan)) {
                eff_mode = BM_CONV2D_CPU;
            } else if (any_private || plan->path == GPU_PATH_DEPTHWISE ||
                       plan->total_flops < 1.5e9 || total_rows < 32u) {
                eff_mode = BM_CONV2D_GPU;
            } else {
                eff_mode = BM_CONV2D_HETERO;
            }
        }

        pthread_mutex_lock(&plan->lock);

        if (eff_mode != BM_CONV2D_CPU && !plan->prepared) {
            bm_status ps = prepare_locked(plan, eff_mode, NULL, 0u, NULL, 0u);
            if (ps != BM_OK) {
                pthread_mutex_unlock(&plan->lock);
                return ps;
            }
        }
        if ((eff_mode == BM_CONV2D_CPU || eff_mode == BM_CONV2D_HETERO) &&
            plan->cpu_plan == NULL) {
            bm_status ps =
                prepare_locked(plan, eff_mode, NULL, 0u, NULL, 0u);
            if (ps != BM_OK) {
                pthread_mutex_unlock(&plan->lock);
                return ps;
            }
        }

        // Pure CPU path
        if (eff_mode == BM_CONV2D_CPU) {
            const void *wp = bw.contents;
            const void *bp = plan->desc.has_bias ? bb.contents : NULL;
            if (plan->has_cpu_static_w && wp == plan->cpu_static_w &&
                (wp != plan->cpu_cached_w || bp != plan->cpu_cached_b)) {
                bm_status cs = bm_cpu_conv2d_set_weights(plan->cpu_plan, wp, bp);
                if (cs != BM_OK) {
                    pthread_mutex_unlock(&plan->lock);
                    return cs;
                }
                plan->cpu_cached_w = wp;
                plan->cpu_cached_b = bp;
            }
            bm_status st = bm_cpu_conv2d_run(plan->cpu_plan, bi.contents, wp,
                                             bp, bo.contents);
            pthread_mutex_unlock(&plan->lock);
            return st;
        }

        // Pure GPU path
        if (eff_mode == BM_CONV2D_GPU) {
            id<MTLCommandBuffer> cb = [plan->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&plan->lock);
                return BM_ERR_METAL;
            }
            bm_status st = encode_gpu_rows_locked(plan, cb, bi, 0u, bw, 0u, bb,
                                                  0u, bo, 0u, 0u, total_rows);
            if (st != BM_OK) {
                pthread_mutex_unlock(&plan->lock);
                return st;
            }
            if (gpu_ns_out != NULL) {
                [cb commit];
                pthread_mutex_unlock(&plan->lock);
                [cb waitUntilCompleted];
                pthread_mutex_lock(&plan->lock);
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    pthread_mutex_unlock(&plan->lock);
                    return BM_ERR_GPU;
                }
                CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                *gpu_ns_out =
                    (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
            } else {
                uint64_t sig = ++plan->signal;
                [cb encodeSignalEvent:plan->event value:sig];
                [cb commit];
                pthread_mutex_unlock(&plan->lock);
                st = wait_event_spin(plan, sig);
                pthread_mutex_lock(&plan->lock);
            }
            pthread_mutex_unlock(&plan->lock);
            return st;
        }

        // Whole-Machine Hybrid path (BM_CONV2D_HETERO)
        const void *wp = bw.contents;
        const void *bp = plan->desc.has_bias ? bb.contents : NULL;
        if (plan->has_cpu_static_w && wp == plan->cpu_static_w &&
            (wp != plan->cpu_cached_w || bp != plan->cpu_cached_b)) {
            bm_status cs = bm_cpu_conv2d_set_weights(plan->cpu_plan, wp, bp);
            if (cs != BM_OK) {
                pthread_mutex_unlock(&plan->lock);
                return cs;
            }
            plan->cpu_cached_w = wp;
            plan->cpu_cached_b = bp;
        }

        uint32_t gpu_rows = plan->hetero_split;
        if (gpu_rows > total_rows) {
            gpu_rows = total_rows;
        }
        uint32_t cpu_rows = total_rows - gpu_rows;

        if (gpu_rows == 0u) {
            bm_status st = bm_cpu_conv2d_run(plan->cpu_plan, bi.contents, wp,
                                             bp, bo.contents);
            pthread_mutex_unlock(&plan->lock);
            return st;
        }

        id<MTLCommandBuffer> cb = [plan->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&plan->lock);
            return BM_ERR_METAL;
        }
        bm_status st = encode_gpu_rows_locked(plan, cb, bi, 0u, bw, 0u, bb, 0u,
                                              bo, 0u, 0u, gpu_rows);
        if (st != BM_OK) {
            pthread_mutex_unlock(&plan->lock);
            return st;
        }

        // Call 0 warms CPU scratch page faults and GPU P-state without polluting
        // rate estimates; calls 1..4 and periodic probes (every 64 calls)
        // calibrate with GPUStartTime/GPUEndTime so P-state ramps snap promptly.
        int need_timestamps =
            (gpu_ns_out != NULL) ||
            (plan->hetero_calls >= 1u && plan->hetero_calls < 5u) ||
            (plan->hetero_calls >= 5u && (plan->hetero_calls & 63u) == 0u);
        uint64_t sig = 0ull;
        uint64_t t_commit = bm_cpu_now_ns();
        if (!need_timestamps) {
            sig = ++plan->signal;
            [cb encodeSignalEvent:plan->event value:sig];
        }
        [cb commit];

        uint64_t t_cpu0 = bm_cpu_now_ns();
        bm_status cpu_st = BM_OK;
        if (cpu_rows > 0u) {
            cpu_st = bm_cpu_conv2d_run_rows(plan->cpu_plan, bi.contents, wp, bp,
                                            bo.contents, gpu_rows, cpu_rows);
        }
        uint64_t t_cpu1 = bm_cpu_now_ns();

        bm_status gpu_st = BM_OK;
        uint64_t t_wake = 0ull;
        if (need_timestamps) {
            [cb waitUntilCompleted];
            t_wake = bm_cpu_now_ns();
            if (cb.status != MTLCommandBufferStatusCompleted) {
                gpu_st = BM_ERR_GPU;
            }
        } else {
            gpu_st = wait_event_spin(plan, sig);
            t_wake = bm_cpu_now_ns();
        }

        if (gpu_st == BM_OK && cpu_st == BM_OK) {
            double g_flops = plan->total_flops * ((double)gpu_rows / (double)total_rows);
            double c_flops = plan->total_flops * ((double)cpu_rows / (double)total_rows);
            if (need_timestamps) {
                CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                if (ge > gs && gs > 0.0) {
                    uint64_t gs_ns = host_sec_ns(gs);
                    uint64_t ge_ns = host_sec_ns(ge);
                    uint64_t g_dur = ge_ns > gs_ns ? (ge_ns - gs_ns) : 0ull;
                    if (gpu_ns_out != NULL) {
                        *gpu_ns_out = (double)g_dur;
                    }
                    if (plan->hetero_calls >= 1u) {
                        if (g_dur > 0ull) {
                            update_rate(&plan->gpu_rate, g_flops, g_dur);
                        }
                        if (gs_ns > t_commit) {
                            update_latency(&plan->gpu_launch_ns, gs_ns - t_commit);
                        }
                        if (t_wake > ge_ns && t_wake > t_cpu1 + 5000ull) {
                            update_latency(&plan->gpu_wake_ns, t_wake - ge_ns);
                        }
                    }
                }
            } else if (plan->hetero_calls >= 1u &&
                       t_wake > t_cpu1 + 5000ull && t_wake > t_commit) {
                // Fast-spin path where GPU finished after CPU: refine GPU rate
                uint64_t wall_g = t_wake - t_commit;
                double oh = plan->gpu_launch_ns + plan->gpu_wake_ns;
                uint64_t est_k =
                    (double)wall_g > oh ? (wall_g - (uint64_t)oh) : wall_g;
                if (est_k > 0ull) {
                    update_rate(&plan->gpu_rate, g_flops, est_k);
                }
            }
            if (plan->hetero_calls >= 1u && cpu_rows > 0u && t_cpu1 > t_cpu0) {
                update_rate(&plan->cpu_rate, c_flops, t_cpu1 - t_cpu0);
            }
            plan->hetero_calls++;
            if (plan->hetero_calls >= 2u) {
                hetero_rebalance(plan);
            }
        }

        pthread_mutex_unlock(&plan->lock);
        return gpu_st != BM_OK ? gpu_st : cpu_st;
    }
}
