// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/qsim.h>
#include <baremetal/timing.h>

// Shared hidden planner structs and CPU range-slice helpers from src/cpu_qsim.c.
#define QSIM_BORN_BLOCK_SIZE 256u
#define QSIM_ADJ_MAX_BLK_PARAMS 64u

typedef enum qsim_step_kind {
    QSIM_STEP_BLOCK = 0,
    QSIM_STEP_DIAG_BATCH = 1,
    QSIM_STEP_MCPHASE_ADJ = 2
} qsim_step_kind;

typedef enum qsim_blk_op {
    QSIM_BLK_OP_1Q = 0,
    QSIM_BLK_OP_2Q = 1,
    QSIM_BLK_OP_TOFFOLI = 2,
    QSIM_BLK_OP_MCPHASE = 3
} qsim_blk_op;

typedef struct qsim_blk_gate {
    uint32_t op;
    uint32_t lq0;
    uint32_t lq1;
    uint32_t lq2;
    int32_t param_idx;
    uint32_t local_pidx;
    float phase;
    uint32_t pad;
    bm_qsim_c32 u[16];
    bm_qsim_c32 du[16];
} qsim_blk_gate;

typedef struct qsim_diag_op {
    uint32_t mask0;
    uint32_t mask1;
    double turns0;
    double turns1;
    uint32_t kind;
    uint32_t q0;
    uint32_t q1;
    uint32_t pad;
} qsim_diag_op;

typedef struct qsim_plan_step {
    qsim_step_kind kind;
    uint32_t k;
    uint32_t qubits[BM_QSIM_MAX_FUSED_K];
    uint32_t n_gates;
    uint32_t blk_n_params;
    uint32_t blk_param_map[QSIM_ADJ_MAX_BLK_PARAMS];
    qsim_blk_gate *blk_gates;
    qsim_diag_op *diag_ops;
    uint32_t mc_mask;
    int32_t mc_param_idx;
    float mc_theta;
} qsim_plan_step;

typedef struct qsim_plan {
    qsim_plan_step *steps;
    uint32_t n_steps;
    uint32_t cap_steps;
    uint32_t n_diag_batches;
    uint32_t total_gates_fused;
} qsim_plan;

__attribute__((visibility("hidden"))) void bm_qsim_plan_free(qsim_plan *plan);
__attribute__((visibility("hidden"))) bm_status
bm_qsim_plan_build(const bm_qsim_gate *gates, uint32_t n_gates,
                   uint32_t n_qubits, uint32_t max_k_req, int no_fuse,
                   int adjoint_mode, qsim_plan *plan);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_apply_1q_range(const bm_qsim_c32 *psi_in, bm_qsim_c32 *psi_out,
                           uint32_t n_qubits, uint32_t q,
                           const bm_qsim_c32 u[4], uint64_t p_start,
                           uint64_t p_end, uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_apply_2q_range(const bm_qsim_c32 *psi_in, bm_qsim_c32 *psi_out,
                           uint32_t n_qubits, uint32_t q0, uint32_t q1,
                           const bm_qsim_c32 u[16], uint64_t q_start,
                           uint64_t q_end, uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_apply_diag_range(const bm_qsim_c32 *psi_in, bm_qsim_c32 *psi_out,
                             const bm_qsim_c32 *diag_vals,
                             const bm_qsim_diag_desc *desc, uint64_t i_start,
                             uint64_t i_end);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_exec_block_range(const bm_qsim_c32 *psi_in, bm_qsim_c32 *psi_out,
                             uint32_t n_qubits, const qsim_plan_step *step,
                             uint64_t b_start, uint64_t b_end,
                             uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_exec_diag_batch_range(const bm_qsim_c32 *psi_in,
                                  bm_qsim_c32 *psi_out, uint32_t n_qubits,
                                  const qsim_plan_step *step, uint64_t i_start,
                                  uint64_t i_end, uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_pauli_range(const bm_qsim_c32 *psi,
                        const bm_qsim_pauli_term *terms,
                        const bm_qsim_pauli_params *params, uint64_t i_start,
                        uint64_t i_end, double *expect_out, double *norm2_out,
                        double *term_out);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_born_blocks_range(const bm_qsim_c32 *psi, uint32_t n_qubits,
                              uint64_t b_start, uint64_t b_end,
                              double *block_sums_out, uint32_t threads);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_born_shots_range(const bm_qsim_c32 *psi, uint32_t n_qubits,
                             const double *block_cdf, uint64_t n_blocks,
                             double total_prob, uint64_t seed,
                             uint32_t s_start, uint32_t s_end,
                             uint32_t *shots_out, uint32_t threads);

#define QSIM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define QSIM_HETERO_CAL_CALLS 4u
#define QSIM_HETERO_RATE_WEIGHT 0.5
#define QSIM_HETERO_SNAP_RATIO 1.15
#define QSIM_HETERO_OH_CAP_NS 80000ull
#define QSIM_HETERO_HYSTERESIS 0.02
#define QSIM_HETERO_MIN_FRAC 0.15
#define QSIM_HETERO_MAX_FRAC 0.96
#define QSIM_HETERO_MIN_QUBITS 14u
#define QSIM_AUTO_GPU_MIN_QUBITS 14u
#define QSIM_PAU_MAX_NTG 256u
#define QSIM_ADJ_MAX_NTG 256u
#define QSIM_BORN_SCAN_CHUNK 512u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_qsim_mode m)
{
    return m >= BM_QSIM_AUTO && m <= BM_QSIM_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int mul_overflow_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline int bufs_partial_overlap(id<MTLBuffer> a, size_t a_off,
                                       id<MTLBuffer> b, size_t b_off,
                                       size_t len)
{
    if (a == nil || b == nil || len == 0u) return 0;
    if (a == b && a_off == b_off) return 0;
    return bufs_overlap(a, a_off, len, b, b_off, len);
}

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t a = stride_bytes & 127ull;
    uint64_t b = 128ull;
    while (a != 0ull) {
        uint64_t t = b % a;
        b = a;
        a = t;
    }
    return 128ull / b;
}

static inline uint64_t shape_key_qsim(uint32_t a, uint32_t b, uint32_t c,
                                      uint32_t d)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0xD6E8FEB86659FD93ull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static inline int check_tg_fit(id<MTLComputePipelineState> pso, uint32_t tg)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= tg;
}

static inline bm_status check_u_c32(const bm_qsim_c32 *u, uint32_t n)
{
    if (u == NULL) return BM_ERR_ARG;
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(u[i].re) || !isfinite(u[i].im)) return BM_ERR_NONFINITE;
        if (fabsf(u[i].re) > 1.0e18f || fabsf(u[i].im) > 1.0e18f) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs (100% Layout-Matched)
// ---------------------------------------------------------------------------

typedef struct gpu_qsim_1q_p {
    uint64_t p_start;
    uint64_t p_count;
    uint32_t q;
    uint32_t pad0;
    float u[8];
} gpu_qsim_1q_p;

typedef struct gpu_qsim_2q_p {
    uint64_t q_start;
    uint64_t q_count;
    uint32_t q_lo;
    uint32_t q_hi;
    uint32_t q0;
    uint32_t q1;
    float u[32];
} gpu_qsim_2q_p;

typedef struct gpu_qsim_diag_p {
    uint64_t i_start;
    uint64_t i_count;
    uint32_t kind;
    uint32_t ctrl_mask;
    uint32_t n_targets;
    uint32_t inplace;
    float cs;
    float sn;
    uint32_t targets[BM_QSIM_MAX_DIAG_TABLE_QUBITS];
} gpu_qsim_diag_p;

typedef struct gpu_qsim_blk_p {
    uint64_t b_start;
    uint64_t b_count;
    uint32_t k;
    uint32_t n_gates;
    uint32_t gate_off;
    uint32_t blk_n_params;
    uint32_t qubits[6];
    uint32_t ntg;
    uint32_t pad0;
} gpu_qsim_blk_p;

typedef struct gpu_qsim_blk_gate {
    uint32_t op;
    uint32_t lq0;
    uint32_t lq1;
    uint32_t lq2;
    uint32_t has_param;
    uint32_t local_pidx;
    float cs;
    float sn;
    uint32_t mat_off;   // offset into float2 mat_data[]
    uint32_t dmat_off;  // offset into float2 mat_data[] (adjoint only)
    uint32_t pad0;
    uint32_t pad1;
} gpu_qsim_blk_gate;

typedef struct gpu_qsim_diag_op {
    uint32_t mask0;
    uint32_t kind;
    uint32_t q0;
    uint32_t q1;
    uint32_t turns_u32;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_qsim_diag_op;

typedef struct gpu_qsim_diag_batch_p {
    uint64_t i_start;
    uint64_t i_count;
    uint32_t op_off;
    uint32_t n_ops;
} gpu_qsim_diag_batch_p;

typedef struct gpu_qsim_pauli_term {
    uint32_t x_mask;
    uint32_t z_mask;
    uint32_t ny4;
    uint32_t msb;
    float coeff;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_qsim_pauli_term;

typedef struct gpu_qsim_pauli_grp {
    uint32_t x_mask;
    uint32_t msb_bit;
    uint32_t t_off;
    uint32_t t_cnt;
} gpu_qsim_pauli_grp;

typedef struct gpu_qsim_pauli_p {
    uint64_t i_start;
    uint64_t i_end;
    uint32_t n_terms;
    uint32_t ntg;
    uint32_t want_terms;
    uint32_t want_summary;
    uint32_t n_exp_parts;
    uint32_t h_ntg;
} gpu_qsim_pauli_p;

typedef struct gpu_qsim_born_p {
    uint64_t n_amps;
    uint64_t n_blocks;
    uint64_t b_start;
    uint64_t b_count;
    uint32_t s_start;
    uint32_t s_count;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t want_summary;
    uint32_t pad0;
} gpu_qsim_born_p;

typedef struct gpu_qsim_mcadj_p {
    uint64_t n_amps;
    uint32_t mask;
    uint32_t has_param;
    float cs;
    float sn;
    uint32_t ntg;
    uint32_t global_pidx;
} gpu_qsim_mcadj_p;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal 3.1 Shaders (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *qsim_metal_source(void)
{
    NSMutableString *src = [NSMutableString stringWithCapacity:48000];
    [src appendString:@
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct Q1P {\n"
        "    ulong p_start; ulong p_count;\n"
        "    uint q; uint pad0;\n"
        "    float u[8];\n"
        "};\n"
        "struct Q2P {\n"
        "    ulong q_start; ulong q_count;\n"
        "    uint q_lo; uint q_hi; uint q0; uint q1;\n"
        "    float u[32];\n"
        "};\n"
        "struct DiagP {\n"
        "    ulong i_start; ulong i_count;\n"
        "    uint kind; uint ctrl_mask; uint n_targets; uint inplace;\n"
        "    float cs; float sn;\n"
        "    uint targets[12];\n"
        "};\n"
        "struct BlkP {\n"
        "    ulong b_start; ulong b_count;\n"
        "    uint k; uint n_gates; uint gate_off; uint blk_n_params;\n"
        "    uint qubits[6];\n"
        "    uint ntg; uint pad0;\n"
        "};\n"
        "struct BlkGate {\n"
        "    uint op; uint lq0; uint lq1; uint lq2;\n"
        "    uint has_param; uint local_pidx; float cs; float sn;\n"
        "    uint mat_off; uint dmat_off; uint pad0; uint pad1;\n"
        "};\n"
        "struct DiagOp {\n"
        "    uint mask0; uint kind; uint q0; uint q1;\n"
        "    uint turns_u32; uint pad0; uint pad1; uint pad2;\n"
        "};\n"
        "struct DiagBatchP {\n"
        "    ulong i_start; ulong i_count; uint op_off; uint n_ops;\n"
        "};\n"
        "struct PauliTerm {\n"
        "    uint x_mask; uint z_mask; uint ny4; uint msb;\n"
        "    float coeff; uint pad0; uint pad1; uint pad2;\n"
        "};\n"
        "struct PauliGrp {\n"
        "    uint x_mask; uint msb_bit; uint t_off; uint t_cnt;\n"
        "};\n"
        "struct PauliP {\n"
        "    ulong i_start; ulong i_end;\n"
        "    uint n_terms; uint ntg; uint want_terms; uint want_summary;\n"
        "    uint n_exp_parts; uint h_ntg;\n"
        "};\n"
        "struct BornP {\n"
        "    ulong n_amps; ulong n_blocks; ulong b_start; ulong b_count;\n"
        "    uint s_start; uint s_count; uint seed_lo; uint seed_hi;\n"
        "    uint want_summary; uint pad0;\n"
        "};\n"
        "struct McAdjP {\n"
        "    ulong n_amps; uint mask; uint has_param;\n"
        "    float cs; float sn; uint ntg; uint global_pidx;\n"
        "};\n"
        "\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 dd_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 dd_add(float2 a, float b) {\n"
        "    float2 s = dd_two_sum(a.x, b);\n"
        "    float lo = s.y + a.y;\n"
        "    return dd_two_sum(s.x, lo);\n"
        "}\n"
        "static inline float2 dd_add_dd(float2 a, float2 b) {\n"
        "    float2 s = dd_two_sum(a.x, b.x);\n"
        "    float lo = s.y + a.y + b.y;\n"
        "    return dd_two_sum(s.x, lo);\n"
        "}\n"
        "static inline float2 dd_sub_dd(float2 a, float2 b) {\n"
        "    return dd_add_dd(a, float2(-b.x, -b.y));\n"
        "}\n"
        "static inline float2 dd_mul_dd(float2 a, float2 b) {\n"
        "    float p = a.x * b.x;\n"
        "    float e = fma(a.x, b.x, -p);\n"
        "    e = fma(a.x, b.y, fma(a.y, b.x, e));\n"
        "    return dd_two_sum(p, e);\n"
        "}\n"
        "static inline bool dd_le(float2 a, float2 b) {\n"
        "    return (a.x < b.x) || (a.x == b.x && a.y <= b.y);\n"
        "}\n"
        "static inline bool dd_gt(float2 a, float2 b) {\n"
        "    return (a.x > b.x) || (a.x == b.x && a.y > b.y);\n"
        "}\n"
        "static inline uint4 philox4x32_10(uint c0, uint c1, uint c2, uint c3,\n"
        "                                  uint k0, uint k1) {\n"
        "    for (uint s = 0u; s < 10u; s++) {\n"
        "        ulong p0 = ulong(0xD2511F53u) * ulong(c0);\n"
        "        ulong p1 = ulong(0xCD9E8D57u) * ulong(c2);\n"
        "        uint hi0 = uint(p0 >> 32), lo0 = uint(p0);\n"
        "        uint hi1 = uint(p1 >> 32), lo1 = uint(p1);\n"
        "        c0 = hi1 ^ c1 ^ k0; c1 = lo1;\n"
        "        c2 = hi0 ^ c3 ^ k1; c3 = lo0;\n"
        "        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;\n"
        "    }\n"
        "    return uint4(c0, c1, c2, c3);\n"
        "}\n"
        "static inline float2 shuf_xor_f2(float2 v, ushort mask) {\n"
        "    return float2(simd_shuffle_xor(v.x, mask), simd_shuffle_xor(v.y, mask));\n"
        "}\n"
        "static inline ulong insert_zeros(ulong b, constant uint *qs, uint k) {\n"
        "    ulong res = b;\n"
        "    for (uint j = 0u; j < k; j++) {\n"
        "        ulong lm = (1ul << qs[j]) - 1ul;\n"
        "        res = ((res & ~lm) << 1) | (res & lm);\n"
        "    }\n"
        "    return res;\n"
        "}\n"
        "\n"
        "kernel void qsim_zero_f32(device float *dst [[buffer(0)]],\n"
        "                          constant uint &n [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) dst[gid] = 0.0f;\n"
        "}\n"
        "kernel void qsim_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                          constant uint &n [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) dst[gid] = 0u;\n"
        "}\n"
        "kernel void qsim_init_basis_f32(device float2 *psi [[buffer(0)]],\n"
        "                                constant ulong &n_amps [[buffer(1)]],\n"
        "                                constant uint &basis [[buffer(2)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    ulong i = ulong(gid);\n"
        "    if (i < n_amps) psi[i] = (i == ulong(basis)) ? float2(1.0f, 0.0f) : float2(0.0f, 0.0f);\n"
        "}\n"
        "kernel void qsim_copy_f32(device const float2 *src [[buffer(0)]],\n"
        "                          device float2 *dst [[buffer(1)]],\n"
        "                          constant ulong &n_amps [[buffer(2)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    ulong i = ulong(gid);\n"
        "    if (i < n_amps) dst[i] = src[i];\n"
        "}\n"
        "\n"
        "kernel void qsim_apply_1q_f32(constant Q1P &P [[buffer(0)]],\n"
        "                              device const float2 *psi_in [[buffer(1)]],\n"
        "                              device float2 *psi_out [[buffer(2)]],\n"
        "                              uint gid [[thread_position_in_grid]]) {\n"
        "    ulong k = ulong(gid);\n"
        "    if (k >= P.p_count) return;\n"
        "    ulong p = P.p_start + k;\n"
        "    ulong stride = 1ul << P.q;\n"
        "    ulong lm = stride - 1ul;\n"
        "    ulong i0 = ((p & ~lm) << 1) | (p & lm);\n"
        "    ulong i1 = i0 | stride;\n"
        "    float2 a0 = psi_in[i0];\n"
        "    float2 a1 = psi_in[i1];\n"
        "    float2 u00 = float2(P.u[0], P.u[1]), u01 = float2(P.u[2], P.u[3]);\n"
        "    float2 u10 = float2(P.u[4], P.u[5]), u11 = float2(P.u[6], P.u[7]);\n"
        "    psi_out[i0] = cmul(u00, a0) + cmul(u01, a1);\n"
        "    psi_out[i1] = cmul(u10, a0) + cmul(u11, a1);\n"
        "}\n"
        "\n"
        "kernel void qsim_apply_2q_f32(constant Q2P &P [[buffer(0)]],\n"
        "                              device const float2 *psi_in [[buffer(1)]],\n"
        "                              device float2 *psi_out [[buffer(2)]],\n"
        "                              uint gid [[thread_position_in_grid]]) {\n"
        "    ulong k = ulong(gid);\n"
        "    if (k >= P.q_count) return;\n"
        "    ulong q = P.q_start + k;\n"
        "    ulong lm0 = (1ul << P.q_lo) - 1ul;\n"
        "    ulong b = ((q & ~lm0) << 1) | (q & lm0);\n"
        "    ulong lm1 = (1ul << P.q_hi) - 1ul;\n"
        "    b = ((b & ~lm1) << 1) | (b & lm1);\n"
        "    ulong s0 = 1ul << P.q0;\n"
        "    ulong s1 = 1ul << P.q1;\n"
        "    ulong i00 = b, i01 = b | s1, i10 = b | s0, i11 = b | s0 | s1;\n"
        "    float2 a0 = psi_in[i00], a1 = psi_in[i01], a2 = psi_in[i10], a3 = psi_in[i11];\n"
        "    float2 r0 = cmul(float2(P.u[0], P.u[1]), a0) + cmul(float2(P.u[2], P.u[3]), a1) +\n"
        "                cmul(float2(P.u[4], P.u[5]), a2) + cmul(float2(P.u[6], P.u[7]), a3);\n"
        "    float2 r1 = cmul(float2(P.u[8], P.u[9]), a0) + cmul(float2(P.u[10], P.u[11]), a1) +\n"
        "                cmul(float2(P.u[12], P.u[13]), a2) + cmul(float2(P.u[14], P.u[15]), a3);\n"
        "    float2 r2 = cmul(float2(P.u[16], P.u[17]), a0) + cmul(float2(P.u[18], P.u[19]), a1) +\n"
        "                cmul(float2(P.u[20], P.u[21]), a2) + cmul(float2(P.u[22], P.u[23]), a3);\n"
        "    float2 r3 = cmul(float2(P.u[24], P.u[25]), a0) + cmul(float2(P.u[26], P.u[27]), a1) +\n"
        "                cmul(float2(P.u[28], P.u[29]), a2) + cmul(float2(P.u[30], P.u[31]), a3);\n"
        "    psi_out[i00] = r0; psi_out[i01] = r1; psi_out[i10] = r2; psi_out[i11] = r3;\n"
        "}\n"
        "\n"
        "kernel void qsim_apply_diag_f32(constant DiagP &P [[buffer(0)]],\n"
        "                                device const float2 *psi_in [[buffer(1)]],\n"
        "                                device float2 *psi_out [[buffer(2)]],\n"
        "                                device const float2 *diag [[buffer(3)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    ulong k = ulong(gid);\n"
        "    if (k >= P.i_count) return;\n"
        "    ulong idx = P.i_start + k;\n"
        "    uint u = uint(idx);\n"
        "    if ((u & P.ctrl_mask) != P.ctrl_mask) {\n"
        "        if (P.inplace == 0u) psi_out[idx] = psi_in[idx];\n"
        "        return;\n"
        "    }\n"
        "    float2 a = psi_in[idx];\n"
        "    float2 d;\n"
        "    if (P.kind == 0u) {\n"
        "        d = float2(P.cs, P.sn);\n"
        "    } else if (P.kind == 1u) {\n"
        "        uint sub = 0u;\n"
        "        for (uint t = 0u; t < P.n_targets; t++) {\n"
        "            sub = (sub << 1) | ((u >> P.targets[t]) & 1u);\n"
        "        }\n"
        "        d = diag[sub];\n"
        "    } else {\n"
        "        d = diag[idx];\n"
        "    }\n"
        "    psi_out[idx] = cmul(a, d);\n"
        "}\n"
    ];
    [src appendString:@
        "\n"
        "// Uniform register-shuffle fused k=6 gate-block core (32 threads = 64 amps).\n"
        "static inline void exec_block6_regs(thread float2 &a0, thread float2 &a1,\n"
        "                                    device const BlkGate *gates,\n"
        "                                    device const float2 *mats,\n"
        "                                    uint gate_off, uint n_gates, uint sg_i) {\n"
        "    for (uint g = 0u; g < n_gates; g++) {\n"
        "        BlkGate bg = gates[gate_off + g];\n"
        "        if (bg.op == 0u) {\n"
        "            uint lq = bg.lq0;\n"
        "            device const float2 *U = mats + bg.mat_off;\n"
        "            if (lq == 5u) {\n"
        "                float2 n0 = cmul(U[0], a0) + cmul(U[1], a1);\n"
        "                float2 n1 = cmul(U[2], a0) + cmul(U[3], a1);\n"
        "                a0 = n0; a1 = n1;\n"
        "            } else {\n"
        "                ushort mask = ushort(1u << lq);\n"
        "                float2 f0 = shuf_xor_f2(a0, mask);\n"
        "                float2 f1 = shuf_xor_f2(a1, mask);\n"
        "                uint b = (sg_i >> lq) & 1u;\n"
        "                float2 u_same = U[b * 2u + b];\n"
        "                float2 u_flip = U[b * 2u + (b ^ 1u)];\n"
        "                a0 = cmul(u_same, a0) + cmul(u_flip, f0);\n"
        "                a1 = cmul(u_same, a1) + cmul(u_flip, f1);\n"
        "            }\n"
        "        } else if (bg.op == 1u) {\n"
        "            uint lq0 = bg.lq0, lq1 = bg.lq1;\n"
        "            device const float2 *U = mats + bg.mat_off;\n"
        "            if (lq0 == 5u) {\n"
        "                ushort m1 = ushort(1u << lq1);\n"
        "                float2 f0 = shuf_xor_f2(a0, m1);\n"
        "                float2 f1 = shuf_xor_f2(a1, m1);\n"
        "                uint b1 = (sg_i >> lq1) & 1u;\n"
        "                float2 v00 = b1 == 0u ? a0 : f0;\n"
        "                float2 v01 = b1 == 0u ? f0 : a0;\n"
        "                float2 v10 = b1 == 0u ? a1 : f1;\n"
        "                float2 v11 = b1 == 0u ? f1 : a1;\n"
        "                uint r0 = b1; uint r1 = 2u + b1;\n"
        "                a0 = cmul(U[r0*4u+0u], v00) + cmul(U[r0*4u+1u], v01) +\n"
        "                     cmul(U[r0*4u+2u], v10) + cmul(U[r0*4u+3u], v11);\n"
        "                a1 = cmul(U[r1*4u+0u], v00) + cmul(U[r1*4u+1u], v01) +\n"
        "                     cmul(U[r1*4u+2u], v10) + cmul(U[r1*4u+3u], v11);\n"
        "            } else if (lq1 == 5u) {\n"
        "                ushort m0 = ushort(1u << lq0);\n"
        "                float2 f0 = shuf_xor_f2(a0, m0);\n"
        "                float2 f1 = shuf_xor_f2(a1, m0);\n"
        "                uint b0 = (sg_i >> lq0) & 1u;\n"
        "                float2 v00 = b0 == 0u ? a0 : f0;\n"
        "                float2 v01 = b0 == 0u ? a1 : f1;\n"
        "                float2 v10 = b0 == 0u ? f0 : a0;\n"
        "                float2 v11 = b0 == 0u ? f1 : a1;\n"
        "                uint r0 = (b0 << 1); uint r1 = r0 | 1u;\n"
        "                a0 = cmul(U[r0*4u+0u], v00) + cmul(U[r0*4u+1u], v01) +\n"
        "                     cmul(U[r0*4u+2u], v10) + cmul(U[r0*4u+3u], v11);\n"
        "                a1 = cmul(U[r1*4u+0u], v00) + cmul(U[r1*4u+1u], v01) +\n"
        "                     cmul(U[r1*4u+2u], v10) + cmul(U[r1*4u+3u], v11);\n"
        "            } else {\n"
        "                ushort m0 = ushort(1u << lq0);\n"
        "                ushort m1 = ushort(1u << lq1);\n"
        "                ushort m01 = m0 | m1;\n"
        "                float2 f1_0 = shuf_xor_f2(a0, m1), f1_1 = shuf_xor_f2(a1, m1);\n"
        "                float2 f0_0 = shuf_xor_f2(a0, m0), f0_1 = shuf_xor_f2(a1, m0);\n"
        "                float2 f01_0 = shuf_xor_f2(a0, m01), f01_1 = shuf_xor_f2(a1, m01);\n"
        "                uint r = (((sg_i >> lq0) & 1u) << 1) | ((sg_i >> lq1) & 1u);\n"
        "                float2 u0 = U[r*4u + r], u1 = U[r*4u + (r ^ 1u)];\n"
        "                float2 u2 = U[r*4u + (r ^ 2u)], u3 = U[r*4u + (r ^ 3u)];\n"
        "                a0 = cmul(u0, a0) + cmul(u1, f1_0) + cmul(u2, f0_0) + cmul(u3, f01_0);\n"
        "                a1 = cmul(u0, a1) + cmul(u1, f1_1) + cmul(u2, f0_1) + cmul(u3, f01_1);\n"
        "            }\n"
        "        } else if (bg.op == 2u) {\n"
        "            uint lc0 = bg.lq0, lc1 = bg.lq1, lt = bg.lq2;\n"
        "            if (lt == 5u) {\n"
        "                if ((((sg_i >> lc0) & 1u) != 0u) && (((sg_i >> lc1) & 1u) != 0u)) {\n"
        "                    float2 t = a0; a0 = a1; a1 = t;\n"
        "                }\n"
        "            } else {\n"
        "                ushort mt = ushort(1u << lt);\n"
        "                float2 s0 = shuf_xor_f2(a0, mt);\n"
        "                float2 s1 = shuf_xor_f2(a1, mt);\n"
        "                bool c0_0 = (lc0 != 5u) && (((sg_i >> lc0) & 1u) != 0u);\n"
        "                bool c1_0 = (lc1 != 5u) && (((sg_i >> lc1) & 1u) != 0u);\n"
        "                if (c0_0 && c1_0) a0 = s0;\n"
        "                bool c0_1 = (lc0 == 5u) || (((sg_i >> lc0) & 1u) != 0u);\n"
        "                bool c1_1 = (lc1 == 5u) || (((sg_i >> lc1) & 1u) != 0u);\n"
        "                if (c0_1 && c1_1) a1 = s1;\n"
        "            }\n"
        "        } else if (bg.op == 3u) {\n"
        "            uint cm = bg.lq0;\n"
        "            float2 ph = float2(bg.cs, bg.sn);\n"
        "            if ((sg_i & cm) == cm) a0 = cmul(a0, ph);\n"
        "            if (((sg_i | 32u) & cm) == cm) a1 = cmul(a1, ph);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Direct register-shuffle k=6 kernel (0 B TG SRAM, 0 barriers, 4 simdgroups/TG).\n"
        "kernel void qsim_block6_direct_f32(\n"
        "    constant BlkP &P [[buffer(0)]],\n"
        "    device const float2 *psi_in [[buffer(1)]],\n"
        "    device float2 *psi_out [[buffer(2)]],\n"
        "    device const BlkGate *gates [[buffer(3)]],\n"
        "    device const float2 *mats [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    ulong blk_loc = ulong(tgid) * 4ul + ulong(sg_id);\n"
        "    if (blk_loc >= P.b_count) return;\n"
        "    ulong base = insert_zeros(P.b_start + blk_loc, P.qubits, 6u);\n"
        "    ulong off0 = 0ul;\n"
        "    for (uint j = 0u; j < 5u; j++) {\n"
        "        if (((sg_i >> j) & 1u) != 0u) off0 |= (1ul << P.qubits[j]);\n"
        "    }\n"
        "    ulong off1 = off0 | (1ul << P.qubits[5]);\n"
        "    float2 a0 = psi_in[base + off0];\n"
        "    float2 a1 = psi_in[base + off1];\n"
        "    exec_block6_regs(a0, a1, gates, mats, P.gate_off, P.n_gates, sg_i);\n"
        "    psi_out[base + off0] = a0;\n"
        "    psi_out[base + off1] = a1;\n"
        "}\n"
        "\n"
        "// TG-coalesced 16-block k=6 kernel (128 threads, 8.7 KiB bank-free TG SRAM).\n"
        "kernel void qsim_block6_coalesced_f32(\n"
        "    constant BlkP &P [[buffer(0)]],\n"
        "    device const float2 *psi_in [[buffer(1)]],\n"
        "    device float2 *psi_out [[buffer(2)]],\n"
        "    device const BlkGate *gates [[buffer(3)]],\n"
        "    device const float2 *mats [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float tg_re[64 * 17];\n"
        "    threadgroup float tg_im[64 * 17];\n"
        "    ulong b0 = ulong(tgid) * 16ul;\n"
        "    if (b0 >= P.b_count) return;\n"
        "    uint bi = lid & 15u;\n"
        "    uint m_grp = lid >> 4;\n"
        "    bool valid_b = (b0 + ulong(bi) < P.b_count);\n"
        "    ulong base_b = valid_b ? insert_zeros(P.b_start + b0 + ulong(bi), P.qubits, 6u) : 0ul;\n"
        "    for (uint u = 0u; u < 8u; u++) {\n"
        "        uint m = m_grp + u * 8u;\n"
        "        ulong mo = 0ul;\n"
        "        for (uint j = 0u; j < 6u; j++) {\n"
        "            if (((m >> j) & 1u) != 0u) mo |= (1ul << P.qubits[j]);\n"
        "        }\n"
        "        float2 v = valid_b ? psi_in[base_b + mo] : float2(0.0f, 0.0f);\n"
        "        tg_re[m * 17u + bi] = v.x;\n"
        "        tg_im[m * 17u + bi] = v.y;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint r = 0u; r < 4u; r++) {\n"
        "        uint my_bi = sg_id * 4u + r;\n"
        "        if (b0 + ulong(my_bi) < P.b_count) {\n"
        "            float2 a0 = float2(tg_re[sg_i * 17u + my_bi], tg_im[sg_i * 17u + my_bi]);\n"
        "            float2 a1 = float2(tg_re[(sg_i + 32u) * 17u + my_bi], tg_im[(sg_i + 32u) * 17u + my_bi]);\n"
        "            exec_block6_regs(a0, a1, gates, mats, P.gate_off, P.n_gates, sg_i);\n"
        "            tg_re[sg_i * 17u + my_bi] = a0.x; tg_im[sg_i * 17u + my_bi] = a0.y;\n"
        "            tg_re[(sg_i + 32u) * 17u + my_bi] = a1.x; tg_im[(sg_i + 32u) * 17u + my_bi] = a1.y;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (valid_b) {\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            uint m = m_grp + u * 8u;\n"
        "            ulong mo = 0ul;\n"
        "            for (uint j = 0u; j < 6u; j++) {\n"
        "                if (((m >> j) & 1u) != 0u) mo |= (1ul << P.qubits[j]);\n"
        "            }\n"
        "            psi_out[base_b + mo] = float2(tg_re[m * 17u + bi], tg_im[m * 17u + bi]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Small k in 1..5 fused block kernel (supports n_qubits = 1..5 & NO_FUSE).\n"
        "kernel void qsim_block_small_f32(\n"
        "    constant BlkP &P [[buffer(0)]],\n"
        "    device const float2 *psi_in [[buffer(1)]],\n"
        "    device float2 *psi_out [[buffer(2)]],\n"
        "    device const BlkGate *gates [[buffer(3)]],\n"
        "    device const float2 *mats [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    ulong blk_loc = ulong(tgid);\n"
        "    if (blk_loc >= P.b_count) return;\n"
        "    uint m_cnt = 1u << P.k;\n"
        "    ulong base = insert_zeros(P.b_start + blk_loc, P.qubits, P.k);\n"
        "    ulong off = 0ul;\n"
        "    bool active = (sg_i < m_cnt);\n"
        "    if (active) {\n"
        "        for (uint j = 0u; j < P.k; j++) {\n"
        "            if (((sg_i >> j) & 1u) != 0u) off |= (1ul << P.qubits[j]);\n"
        "        }\n"
        "    }\n"
        "    float2 a0 = active ? psi_in[base + off] : float2(0.0f, 0.0f);\n"
        "    for (uint g = 0u; g < P.n_gates; g++) {\n"
        "        BlkGate bg = gates[P.gate_off + g];\n"
        "        if (bg.op == 0u) {\n"
        "            uint lq = bg.lq0;\n"
        "            device const float2 *U = mats + bg.mat_off;\n"
        "            float2 f0 = shuf_xor_f2(a0, ushort(1u << lq));\n"
        "            uint b = (sg_i >> lq) & 1u;\n"
        "            a0 = cmul(U[b * 2u + b], a0) + cmul(U[b * 2u + (b ^ 1u)], f0);\n"
        "        } else if (bg.op == 1u) {\n"
        "            uint lq0 = bg.lq0, lq1 = bg.lq1;\n"
        "            device const float2 *U = mats + bg.mat_off;\n"
        "            ushort m0 = ushort(1u << lq0), m1 = ushort(1u << lq1);\n"
        "            float2 f1 = shuf_xor_f2(a0, m1);\n"
        "            float2 f0 = shuf_xor_f2(a0, m0);\n"
        "            float2 f01 = shuf_xor_f2(a0, m0 | m1);\n"
        "            uint r = (((sg_i >> lq0) & 1u) << 1) | ((sg_i >> lq1) & 1u);\n"
        "            a0 = cmul(U[r*4u + r], a0) + cmul(U[r*4u + (r^1u)], f1) +\n"
        "                 cmul(U[r*4u + (r^2u)], f0) + cmul(U[r*4u + (r^3u)], f01);\n"
        "        } else if (bg.op == 2u) {\n"
        "            uint lc0 = bg.lq0, lc1 = bg.lq1, lt = bg.lq2;\n"
        "            float2 s0 = shuf_xor_f2(a0, ushort(1u << lt));\n"
        "            if ((((sg_i >> lc0) & 1u) != 0u) && (((sg_i >> lc1) & 1u) != 0u)) a0 = s0;\n"
        "        } else if (bg.op == 3u) {\n"
        "            if ((sg_i & bg.lq0) == bg.lq0) a0 = cmul(a0, float2(bg.cs, bg.sn));\n"
        "        }\n"
        "    }\n"
        "    if (active) psi_out[base + off] = a0;\n"
        "}\n"
        "\n"
        "// Fused commuting diagonal-phase batch with 48-bit Knuth TwoSum turns.\n"
        "kernel void qsim_diag_batch_f32(\n"
        "    constant DiagBatchP &P [[buffer(0)]],\n"
        "    device const float2 *psi_in [[buffer(1)]],\n"
        "    device float2 *psi_out [[buffer(2)]],\n"
        "    device const DiagOp *ops [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint tg_size [[threads_per_threadgroup]]) {\n"
        "    threadgroup DiagOp s_ops[256];\n"
        "    ulong k = ulong(gid);\n"
        "    ulong idx = P.i_start + k;\n"
        "    uint u = uint(idx);\n"
        "    uint ph_u = 0u;\n"
        "    for (uint base_o = 0u; base_o < P.n_ops; base_o += 256u) {\n"
        "        uint cnt = min(256u, P.n_ops - base_o);\n"
        "        for (uint j = lid; j < cnt; j += tg_size) {\n"
        "            s_ops[j] = ops[P.op_off + base_o + j];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (k < P.i_count) {\n"
        "            for (uint j = 0u; j < cnt; j++) {\n"
        "                DiagOp op = s_ops[j];\n"
        "                if (op.kind == 0u) {\n"
        "                    ph_u += ((u & op.mask0) == op.mask0) ? op.turns_u32 : 0u;\n"
        "                } else if (op.kind == 1u) {\n"
        "                    ph_u += (((u >> op.q0) & 1u) != 0u) ? op.turns_u32 : (0u - op.turns_u32);\n"
        "                } else {\n"
        "                    ph_u += ((((u >> op.q0) ^ (u >> op.q1)) & 1u) != 0u) ? op.turns_u32 : (0u - op.turns_u32);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (k >= P.i_count) return;\n"
        "    float ang = float(ph_u >> 8) * 3.7450702829239288e-7f +\n"
        "                float(ph_u & 255u) * 1.4629180792671597e-9f;\n"
        "    float2 ph = float2(precise::cos(ang), precise::sin(ang));\n"
        "    psi_out[idx] = cmul(psi_in[idx], ph);\n"
        "}\n"
    ];
    [src appendString:@
        "\n"
        "// Multi-term Pauli-string expectation <psi| H |psi> with 48-bit TwoSum.\n"
        "kernel void qsim_pauli_expect_part_f32(\n"
        "    constant PauliP &P [[buffer(0)]],\n"
        "    device const float2 *psi [[buffer(1)]],\n"
        "    device const PauliTerm *terms [[buffer(2)]],\n"
        "    device float2 *part_exp [[buffer(3)]],\n"
        "    device float2 *part_n2 [[buffer(4)]],\n"
        "    device float2 *part_terms [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 s_psi[256];\n"
        "    threadgroup float2 s_red_e[256];\n"
        "    threadgroup float2 s_red_n[256];\n"
        "    ulong n_tiles = ((P.i_end - P.i_start) + 255ul) >> 8;\n"
        "    float2 acc_e = float2(0.0f, 0.0f);\n"
        "    float2 acc_n = float2(0.0f, 0.0f);\n"
        "    if (P.want_terms == 0u) {\n"
        "        for (ulong tile = ulong(tgid); tile < n_tiles; tile += ulong(P.ntg)) {\n"
        "            ulong base = P.i_start + (tile << 8);\n"
        "            ulong idx = base + ulong(lid);\n"
        "            bool v = (idx < P.i_end);\n"
        "            float2 a = v ? psi[idx] : float2(0.0f, 0.0f);\n"
        "            s_psi[lid] = a;\n"
        "            float p_prob = fma(a.x, a.x, a.y * a.y);\n"
        "            acc_n = dd_add(acc_n, p_prob);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            uint u = uint(idx);\n"
        "            float tile_e = 0.0f;\n"
        "            for (uint m = 0u; m < P.n_terms; m++) {\n"
        "                PauliTerm tm = terms[m];\n"
        "                uint xm = tm.x_mask, zm = tm.z_mask;\n"
        "                if (xm == 0u) {\n"
        "                    float sgn = (zm != 0u && (popcount(u & zm) & 1u) != 0u) ? -1.0f : 1.0f;\n"
        "                    tile_e = fma(tm.coeff * sgn, p_prob, tile_e);\n"
        "                } else {\n"
        "                    float2 b;\n"
        "                    float mul = 1.0f;\n"
        "                    if (xm < 32u) {\n"
        "                        b = shuf_xor_f2(a, ushort(xm));\n"
        "                    } else if (xm < 256u) {\n"
        "                        b = s_psi[lid ^ xm];\n"
        "                    } else {\n"
        "                        if ((uint(base) & tm.msb) != 0u) continue;\n"
        "                        b = v ? psi[ulong(u ^ xm)] : float2(0.0f, 0.0f);\n"
        "                        mul = 2.0f;\n"
        "                    }\n"
        "                    float sgn = ((popcount(u & zm) & 1u) != 0u) ? -mul : mul;\n"
        "                    float val;\n"
        "                    if (tm.ny4 == 0u) val = fma(b.x, a.x, b.y * a.y);\n"
        "                    else if (tm.ny4 == 2u) val = -fma(b.x, a.x, b.y * a.y);\n"
        "                    else if (tm.ny4 == 1u) val = fma(b.y, a.x, -b.x * a.y);\n"
        "                    else val = fma(b.x, a.y, -b.y * a.x);\n"
        "                    tile_e = fma(tm.coeff * sgn, val, tile_e);\n"
        "                }\n"
        "            }\n"
        "            acc_e = dd_add(acc_e, tile_e);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        s_red_e[lid] = acc_e; s_red_n[lid] = acc_n;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "            if (lid < st) {\n"
        "                s_red_e[lid] = dd_add_dd(s_red_e[lid], s_red_e[lid + st]);\n"
        "                s_red_n[lid] = dd_add_dd(s_red_n[lid], s_red_n[lid + st]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (lid == 0u) {\n"
        "            part_exp[tgid] = s_red_e[0];\n"
        "            part_n2[tgid] = s_red_n[0];\n"
        "        }\n"
        "    } else {\n"
        "        // Per-term mode: reduce each term across tiles into part_terms[tgid * M + m].\n"
        "        for (ulong tile = ulong(tgid); tile < n_tiles; tile += ulong(P.ntg)) {\n"
        "            ulong base = P.i_start + (tile << 8);\n"
        "            ulong idx = base + ulong(lid);\n"
        "            bool v = (idx < P.i_end);\n"
        "            float2 a = v ? psi[idx] : float2(0.0f, 0.0f);\n"
        "            acc_n = dd_add(acc_n, fma(a.x, a.x, a.y * a.y));\n"
        "        }\n"
        "        s_red_n[lid] = acc_n;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "            if (lid < st) s_red_n[lid] = dd_add_dd(s_red_n[lid], s_red_n[lid + st]);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (lid == 0u) part_n2[tgid] = s_red_n[0];\n"
        "        float2 tot_e = float2(0.0f, 0.0f);\n"
        "        for (uint m = 0u; m < P.n_terms; m++) {\n"
        "            PauliTerm tm = terms[m];\n"
        "            uint xm = tm.x_mask, zm = tm.z_mask;\n"
        "            float2 t_acc = float2(0.0f, 0.0f);\n"
        "            for (ulong tile = ulong(tgid); tile < n_tiles; tile += ulong(P.ntg)) {\n"
        "                ulong base = P.i_start + (tile << 8);\n"
        "                if (xm >= 256u && ((uint(base) & tm.msb) != 0u)) continue;\n"
        "                ulong idx = base + ulong(lid);\n"
        "                bool v = (idx < P.i_end);\n"
        "                float2 a = v ? psi[idx] : float2(0.0f, 0.0f);\n"
        "                uint u = uint(idx);\n"
        "                float contrib = 0.0f;\n"
        "                if (xm == 0u) {\n"
        "                    float p = fma(a.x, a.x, a.y * a.y);\n"
        "                    float sgn = (zm != 0u && (popcount(u & zm) & 1u) != 0u) ? -1.0f : 1.0f;\n"
        "                    contrib = sgn * p;\n"
        "                } else {\n"
        "                    float2 b;\n"
        "                    float mul = 1.0f;\n"
        "                    if (xm < 32u) {\n"
        "                        b = shuf_xor_f2(a, ushort(xm));\n"
        "                    } else {\n"
        "                        b = v ? psi[ulong(u ^ xm)] : float2(0.0f, 0.0f);\n"
        "                        if (xm >= 256u) mul = 2.0f;\n"
        "                    }\n"
        "                    float sgn = ((popcount(u & zm) & 1u) != 0u) ? -mul : mul;\n"
        "                    float val;\n"
        "                    if (tm.ny4 == 0u) val = fma(b.x, a.x, b.y * a.y);\n"
        "                    else if (tm.ny4 == 2u) val = -fma(b.x, a.x, b.y * a.y);\n"
        "                    else if (tm.ny4 == 1u) val = fma(b.y, a.x, -b.x * a.y);\n"
        "                    else val = fma(b.x, a.y, -b.y * a.x);\n"
        "                    contrib = sgn * val;\n"
        "                }\n"
        "                t_acc = dd_add(t_acc, contrib);\n"
        "            }\n"
        "            s_red_e[lid] = t_acc;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "                if (lid < st) s_red_e[lid] = dd_add_dd(s_red_e[lid], s_red_e[lid + st]);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (lid == 0u) {\n"
        "                float2 ts = s_red_e[0];\n"
        "                part_terms[ulong(tgid) * ulong(P.n_terms) + ulong(m)] = ts;\n"
        "                tot_e = dd_add_dd(tot_e, dd_mul_dd(ts, float2(tm.coeff, 0.0f)));\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (lid == 0u) part_exp[tgid] = tot_e;\n"
        "    }\n"
        "    (void)sg_id; (void)sg_i;\n"
        "}\n"
        "\n"
        "kernel void qsim_pauli_high_xm_f32(\n"
        "    constant PauliP &P [[buffer(0)]],\n"
        "    device const float2 *psi [[buffer(1)]],\n"
        "    device const PauliTerm *terms [[buffer(2)]],\n"
        "    device const PauliGrp *groups [[buffer(3)]],\n"
        "    device float2 *part_exp [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_red[256];\n"
        "    PauliGrp grp = groups[tgid.y];\n"
        "    ulong bit = 1ul << grp.msb_bit;\n"
        "    ulong mask_lo = bit - 1ul;\n"
        "    ulong mask_2 = (bit << 1) - 1ul;\n"
        "    ulong p_start = ((P.i_start >> (grp.msb_bit + 1u)) << grp.msb_bit) +\n"
        "                    min(P.i_start & mask_2, bit);\n"
        "    ulong p_end = ((P.i_end >> (grp.msb_bit + 1u)) << grp.msb_bit) +\n"
        "                  min(P.i_end & mask_2, bit);\n"
        "    ulong xm = ulong(grp.x_mask);\n"
        "    ulong stride = ulong(P.h_ntg) * 256ul;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (ulong p = p_start + ulong(tgid.x) * 256ul + ulong(lid); p < p_end; p += stride) {\n"
        "        ulong u = ((p & ~mask_lo) << 1) | (p & mask_lo);\n"
        "        float2 a = psi[u];\n"
        "        float2 b = psi[u ^ xm];\n"
        "        float dot = fma(b.x, a.x, b.y * a.y);\n"
        "        float cr = fma(b.y, a.x, -b.x * a.y);\n"
        "        float e = 0.0f;\n"
        "        uint u32 = uint(u);\n"
        "        for (uint j = 0u; j < grp.t_cnt; j++) {\n"
        "            PauliTerm tm = terms[grp.t_off + j];\n"
        "            float sgn = ((popcount(u32 & tm.z_mask) & 1u) != 0u) ? -2.0f : 2.0f;\n"
        "            float v = (tm.ny4 == 0u) ? dot : ((tm.ny4 == 2u) ? -dot : ((tm.ny4 == 1u) ? cr : -cr));\n"
        "            e = fma(tm.coeff * sgn, v, e);\n"
        "        }\n"
        "        acc = dd_add(acc, e);\n"
        "    }\n"
        "    s_red[lid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) s_red[lid] = dd_add_dd(s_red[lid], s_red[lid + st]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        part_exp[ulong(P.ntg) + ulong(tgid.y) * ulong(P.h_ntg) + ulong(tgid.x)] = s_red[0];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void qsim_pauli_expect_reduce_f32(\n"
        "    constant PauliP &P [[buffer(0)]],\n"
        "    device const float2 *part_exp [[buffer(1)]],\n"
        "    device const float2 *part_n2 [[buffer(2)]],\n"
        "    device const float2 *part_terms [[buffer(3)]],\n"
        "    device float *expect_out [[buffer(4)]],\n"
        "    device float *term_out [[buffer(5)]],\n"
        "    device float *summary_out [[buffer(6)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_e[256];\n"
        "    threadgroup float2 s_n[256];\n"
        "    float2 le = float2(0.0f, 0.0f), ln = float2(0.0f, 0.0f);\n"
        "    for (uint i = lid; i < P.n_exp_parts; i += 256u) {\n"
        "        le = dd_add_dd(le, part_exp[i]);\n"
        "    }\n"
        "    for (uint i = lid; i < P.ntg; i += 256u) {\n"
        "        ln = dd_add_dd(ln, part_n2[i]);\n"
        "    }\n"
        "    s_e[lid] = le; s_n[lid] = ln;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) {\n"
        "            s_e[lid] = dd_add_dd(s_e[lid], s_e[lid + st]);\n"
        "            s_n[lid] = dd_add_dd(s_n[lid], s_n[lid + st]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        float ev = s_e[0].x + s_e[0].y;\n"
        "        float nv = s_n[0].x + s_n[0].y;\n"
        "        expect_out[0] = ev;\n"
        "        if (P.want_summary != 0u) {\n"
        "            summary_out[0] = ev;\n"
        "            summary_out[1] = nv;\n"
        "            summary_out[2] = 0.0f;\n"
        "            summary_out[3] = (!isfinite(ev) || !isfinite(nv)) ? 1.0f : 0.0f;\n"
        "        }\n"
        "    }\n"
        "    if (P.want_terms != 0u) {\n"
        "        for (uint m = lid; m < P.n_terms; m += 256u) {\n"
        "            float2 st = float2(0.0f, 0.0f);\n"
        "            for (uint i = 0u; i < P.ntg; i++) {\n"
        "                st = dd_add_dd(st, part_terms[ulong(i) * ulong(P.n_terms) + ulong(m)]);\n"
        "            }\n"
        "            term_out[m] = st.x + st.y;\n"
        "        }\n"
        "    }\n"
        "}\n"
    ];
    [src appendString:@
        "\n"
        "// Born-rule block sums + hierarchical 48-bit TwoSum scan + Philox shots.\n"
        "kernel void qsim_born_blocks_f32(\n"
        "    constant BornP &P [[buffer(0)]],\n"
        "    device const float2 *psi [[buffer(1)]],\n"
        "    device float2 *block_sums [[buffer(2)]],\n"
        "    device atomic<uint> *nf_flag [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_p[256];\n"
        "    ulong b_loc = ulong(tgid);\n"
        "    if (b_loc >= P.b_count) return;\n"
        "    ulong b = P.b_start + b_loc;\n"
        "    ulong idx = (b << 8) + ulong(lid);\n"
        "    float p = 0.0f;\n"
        "    if (idx < P.n_amps) {\n"
        "        float2 a = psi[idx];\n"
        "        p = fma(a.x, a.x, a.y * a.y);\n"
        "        if (!isfinite(p)) {\n"
        "            atomic_fetch_or_explicit(nf_flag, 1u, memory_order_relaxed);\n"
        "            p = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    s_p[lid] = float2(p, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) s_p[lid] = dd_add_dd(s_p[lid], s_p[lid + st]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        block_sums[b] = s_p[0];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void qsim_born_scan_chunk_f32(\n"
        "    device const float2 *in_v [[buffer(0)]],\n"
        "    device float2 *out_v [[buffer(1)]],\n"
        "    device float2 *chunk_sums [[buffer(2)]],\n"
        "    constant ulong &n_elems [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s[512];\n"
        "    ulong base = ulong(tgid) * 512ul;\n"
        "    ulong i0 = base + ulong(lid);\n"
        "    ulong i1 = base + ulong(lid + 256u);\n"
        "    s[lid] = (i0 < n_elems) ? in_v[i0] : float2(0.0f, 0.0f);\n"
        "    s[lid + 256u] = (i1 < n_elems) ? in_v[i1] : float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint offset = 1u;\n"
        "    for (uint d = 256u; d > 0u; d >>= 1u) {\n"
        "        if (lid < d) {\n"
        "            uint ai = offset * (2u * lid + 1u) - 1u;\n"
        "            uint bi = offset * (2u * lid + 2u) - 1u;\n"
        "            s[bi] = dd_add_dd(s[ai], s[bi]);\n"
        "        }\n"
        "        offset <<= 1u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        chunk_sums[tgid] = s[511];\n"
        "        s[511] = float2(0.0f, 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint d = 1u; d < 512u; d <<= 1u) {\n"
        "        offset >>= 1u;\n"
        "        if (lid < d) {\n"
        "            uint ai = offset * (2u * lid + 1u) - 1u;\n"
        "            uint bi = offset * (2u * lid + 2u) - 1u;\n"
        "            float2 t = s[ai];\n"
        "            s[ai] = s[bi];\n"
        "            s[bi] = dd_add_dd(s[bi], t);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (i0 < n_elems) out_v[i0] = s[lid];\n"
        "    if (i1 < n_elems) out_v[i1] = s[lid + 256u];\n"
        "}\n"
        "\n"
        "kernel void qsim_born_scan_add_f32(\n"
        "    device float2 *vals [[buffer(0)]],\n"
        "    device const float2 *chunk_off [[buffer(1)]],\n"
        "    constant ulong &n_elems [[buffer(2)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    float2 add = chunk_off[tgid];\n"
        "    ulong base = ulong(tgid) * 512ul;\n"
        "    ulong i0 = base + ulong(lid);\n"
        "    ulong i1 = base + ulong(lid + 256u);\n"
        "    if (i0 < n_elems) vals[i0] = dd_add_dd(vals[i0], add);\n"
        "    if (i1 < n_elems) vals[i1] = dd_add_dd(vals[i1], add);\n"
        "}\n"
        "\n"
        "kernel void qsim_born_set_total_f32(\n"
        "    device float2 *block_cdf [[buffer(0)]],\n"
        "    device const float2 *top_sums [[buffer(1)]],\n"
        "    device const uint *nf_flag [[buffer(2)]],\n"
        "    device float *summary_out [[buffer(3)]],\n"
        "    constant BornP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    float2 tot = top_sums[0];\n"
        "    uint nf = nf_flag[0];\n"
        "    float tv = tot.x + tot.y;\n"
        "    bool bad_nf = (nf != 0u) || !isfinite(tv);\n"
        "    block_cdf[P.n_blocks] = bad_nf ? float2(0.0f, 0.0f) : tot;\n"
        "    if (P.want_summary != 0u) {\n"
        "        summary_out[0] = tv;\n"
        "        summary_out[1] = 0.0f;\n"
        "        summary_out[2] = 0.0f;\n"
        "        summary_out[3] = bad_nf ? 1.0f : ((tv <= 0.0f) ? 2.0f : 0.0f);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void qsim_born_shots_f32(\n"
        "    constant BornP &P [[buffer(0)]],\n"
        "    device const float2 *psi [[buffer(1)]],\n"
        "    device const float2 *block_cdf [[buffer(2)]],\n"
        "    device uint *shots_out [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.s_count) return;\n"
        "    uint s = P.s_start + gid;\n"
        "    float2 total_prob = block_cdf[P.n_blocks];\n"
        "    if (!(total_prob.x > 0.0f) || !isfinite(total_prob.x)) {\n"
        "        shots_out[s] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    uint4 r = philox4x32_10(s, 0u, 0u, 0u, P.seed_lo, P.seed_hi);\n"
        "    float u_hi = float(r.x >> 8) * 5.9604644775390625e-8f;\n"
        "    float u_lo = float(r.y >> 8) * 3.5527136788005009e-15f;\n"
        "    float2 u48 = dd_two_sum(u_hi, u_lo);\n"
        "    float2 target = dd_mul_dd(u48, total_prob);\n"
        "    ulong lo = 0ul, hi = P.n_blocks;\n"
        "    while (lo + 1ul < hi) {\n"
        "        ulong mid = lo + ((hi - lo) >> 1);\n"
        "        if (dd_le(block_cdf[mid], target)) lo = mid;\n"
        "        else hi = mid;\n"
        "    }\n"
        "    while (lo > 0ul && block_cdf[lo].x == block_cdf[lo + 1ul].x &&\n"
        "           block_cdf[lo].y == block_cdf[lo + 1ul].y) {\n"
        "        lo--;\n"
        "    }\n"
        "    float2 rem = dd_sub_dd(target, block_cdf[lo]);\n"
        "    ulong i0 = lo << 8;\n"
        "    ulong i1 = min(i0 + 256ul, P.n_amps);\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    ulong chosen = i0, last_nz = i0;\n"
        "    bool found = false;\n"
        "    for (ulong i = i0; i < i1; i++) {\n"
        "        float2 a = psi[i];\n"
        "        float p = fma(a.x, a.x, a.y * a.y);\n"
        "        if (p > 0.0f) last_nz = i;\n"
        "        acc = dd_add(acc, p);\n"
        "        if (dd_gt(acc, rem)) { chosen = i; found = true; break; }\n"
        "    }\n"
        "    shots_out[s] = uint(found ? chosen : last_nz);\n"
        "}\n"
    ];
    [src appendString:@
        "\n"
        "// Adjoint differentiation: |lambda> = H |psi> + fused 6-qubit backward sweep.\n"
        "kernel void qsim_apply_ham_f32(\n"
        "    constant PauliP &P [[buffer(0)]],\n"
        "    device const float2 *psi [[buffer(1)]],\n"
        "    device const PauliTerm *terms [[buffer(2)]],\n"
        "    device float2 *lam_out [[buffer(3)]],\n"
        "    device float2 *part_exp [[buffer(4)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_psi[256];\n"
        "    threadgroup float2 s_red[256];\n"
        "    ulong n_tiles = ((P.i_end - P.i_start) + 255ul) >> 8;\n"
        "    float2 acc_e = float2(0.0f, 0.0f);\n"
        "    for (ulong tile = ulong(tgid); tile < n_tiles; tile += ulong(P.ntg)) {\n"
        "        ulong base = P.i_start + (tile << 8);\n"
        "        ulong idx = base + ulong(lid);\n"
        "        bool v = (idx < P.i_end);\n"
        "        float2 a = v ? psi[idx] : float2(0.0f, 0.0f);\n"
        "        s_psi[lid] = a;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint u = uint(idx);\n"
        "        float2 lsum = float2(0.0f, 0.0f);\n"
        "        for (uint m = 0u; m < P.n_terms; m++) {\n"
        "            PauliTerm tm = terms[m];\n"
        "            uint xm = tm.x_mask, zm = tm.z_mask;\n"
        "            float2 pv;\n"
        "            if (xm == 0u) pv = a;\n"
        "            else if (xm < 32u) pv = shuf_xor_f2(a, ushort(xm));\n"
        "            else if (xm < 256u) pv = s_psi[lid ^ xm];\n"
        "            else pv = v ? psi[ulong(u ^ xm)] : float2(0.0f, 0.0f);\n"
        "            uint src_u = u ^ xm;\n"
        "            float sgn = ((popcount(src_u & zm) & 1u) != 0u) ? -tm.coeff : tm.coeff;\n"
        "            float2 tv;\n"
        "            if (tm.ny4 == 0u) tv = float2(sgn * pv.x, sgn * pv.y);\n"
        "            else if (tm.ny4 == 2u) tv = float2(-sgn * pv.x, -sgn * pv.y);\n"
        "            else if (tm.ny4 == 1u) tv = float2(-sgn * pv.y, sgn * pv.x);\n"
        "            else tv = float2(sgn * pv.y, -sgn * pv.x);\n"
        "            lsum += tv;\n"
        "        }\n"
        "        if (v) {\n"
        "            lam_out[idx] = lsum;\n"
        "            acc_e = dd_add(acc_e, fma(a.x, lsum.x, a.y * lsum.y));\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    s_red[lid] = acc_e;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) s_red[lid] = dd_add_dd(s_red[lid], s_red[lid + st]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) part_exp[tgid] = s_red[0];\n"
        "}\n"
        "\n"
        "kernel void qsim_ham_reduce_e_f32(\n"
        "    device const float2 *part_exp [[buffer(0)]],\n"
        "    device float *expect_out [[buffer(1)]],\n"
        "    constant uint &ntg [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    float2 s = float2(0.0f, 0.0f);\n"
        "    for (uint i = 0u; i < ntg; i++) s = dd_add_dd(s, part_exp[i]);\n"
        "    expect_out[0] = s.x + s.y;\n"
        "}\n"
        "\n"
        "// Fused k=6 adjoint backward block (persistent 128-thread TGs, 0 atomics).\n"
        "kernel void qsim_adj_block6_f32(\n"
        "    constant BlkP &P [[buffer(0)]],\n"
        "    device float2 *psi [[buffer(1)]],\n"
        "    device float2 *lam [[buffer(2)]],\n"
        "    device const BlkGate *gates [[buffer(3)]],\n"
        "    device const float2 *mats [[buffer(4)]],\n"
        "    device float2 *grad_parts [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 sg_g[4 * 64];\n"
        "    uint np = P.blk_n_params;\n"
        "    for (uint i = lid; i < 256u; i += 128u) sg_g[i] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    ulong stride_sg = ulong(P.ntg) * 4ul;\n"
        "    ulong off0 = 0ul;\n"
        "    for (uint j = 0u; j < 5u; j++) {\n"
        "        if (((sg_i >> j) & 1u) != 0u) off0 |= (1ul << P.qubits[j]);\n"
        "    }\n"
        "    ulong off1 = off0 | (1ul << P.qubits[5]);\n"
        "    for (ulong blk = ulong(tgid) * 4ul + ulong(sg_id); blk < P.b_count; blk += stride_sg) {\n"
        "        ulong base = insert_zeros(P.b_start + blk, P.qubits, 6u);\n"
        "        float2 p0 = psi[base + off0], p1 = psi[base + off1];\n"
        "        float2 l0 = lam[base + off0], l1 = lam[base + off1];\n"
        "        for (uint g = 0u; g < P.n_gates; g++) {\n"
        "            BlkGate bg = gates[P.gate_off + g];\n"
        "            if (bg.op == 0u) {\n"
        "                uint lq = bg.lq0;\n"
        "                device const float2 *U = mats + bg.mat_off;\n"
        "                if (lq == 5u) {\n"
        "                    float2 np0 = cmul(U[0], p0) + cmul(U[1], p1);\n"
        "                    float2 np1 = cmul(U[2], p0) + cmul(U[3], p1);\n"
        "                    p0 = np0; p1 = np1;\n"
        "                    if (bg.has_param != 0u) {\n"
        "                        device const float2 *D = mats + bg.dmat_off;\n"
        "                        float2 d0 = cmul(D[0], p0) + cmul(D[1], p1);\n"
        "                        float2 d1 = cmul(D[2], p0) + cmul(D[3], p1);\n"
        "                        float contrib = 2.0f * (fma(l0.x, d0.x, l0.y * d0.y) +\n"
        "                                                fma(l1.x, d1.x, l1.y * d1.y));\n"
        "                        float ssum = simd_sum(contrib);\n"
        "                        if (sg_i == 0u) {\n"
        "                            uint slot = sg_id * 64u + bg.local_pidx;\n"
        "                            sg_g[slot] = dd_add(sg_g[slot], ssum);\n"
        "                        }\n"
        "                    }\n"
        "                    float2 nl0 = cmul(U[0], l0) + cmul(U[1], l1);\n"
        "                    float2 nl1 = cmul(U[2], l0) + cmul(U[3], l1);\n"
        "                    l0 = nl0; l1 = nl1;\n"
        "                } else {\n"
        "                    ushort mk = ushort(1u << lq);\n"
        "                    uint b = (sg_i >> lq) & 1u;\n"
        "                    float2 us = U[b*2u + b], uf = U[b*2u + (b^1u)];\n"
        "                    float2 fp0 = shuf_xor_f2(p0, mk), fp1 = shuf_xor_f2(p1, mk);\n"
        "                    p0 = cmul(us, p0) + cmul(uf, fp0);\n"
        "                    p1 = cmul(us, p1) + cmul(uf, fp1);\n"
        "                    if (bg.has_param != 0u) {\n"
        "                        device const float2 *D = mats + bg.dmat_off;\n"
        "                        float2 ds = D[b*2u + b], df = D[b*2u + (b^1u)];\n"
        "                        float2 dp0 = shuf_xor_f2(p0, mk), dp1 = shuf_xor_f2(p1, mk);\n"
        "                        float2 d0 = cmul(ds, p0) + cmul(df, dp0);\n"
        "                        float2 d1 = cmul(ds, p1) + cmul(df, dp1);\n"
        "                        float contrib = 2.0f * (fma(l0.x, d0.x, l0.y * d0.y) +\n"
        "                                                fma(l1.x, d1.x, l1.y * d1.y));\n"
        "                        float ssum = simd_sum(contrib);\n"
        "                        if (sg_i == 0u) {\n"
        "                            uint slot = sg_id * 64u + bg.local_pidx;\n"
        "                            sg_g[slot] = dd_add(sg_g[slot], ssum);\n"
        "                        }\n"
        "                    }\n"
        "                    float2 fl0 = shuf_xor_f2(l0, mk), fl1 = shuf_xor_f2(l1, mk);\n"
        "                    l0 = cmul(us, l0) + cmul(uf, fl0);\n"
        "                    l1 = cmul(us, l1) + cmul(uf, fl1);\n"
        "                }\n"
        "            } else if (bg.op == 1u) {\n"
        "                uint lq0 = bg.lq0, lq1 = bg.lq1;\n"
        "                device const float2 *U = mats + bg.mat_off;\n"
        "                if (lq0 == 5u) {\n"
        "                    ushort m1 = ushort(1u << lq1);\n"
        "                    uint b1 = (sg_i >> lq1) & 1u;\n"
        "                    uint r0 = b1, r1 = 2u + b1;\n"
        "                    float2 fp0 = shuf_xor_f2(p0, m1), fp1 = shuf_xor_f2(p1, m1);\n"
        "                    float2 v00 = b1==0u?p0:fp0, v01 = b1==0u?fp0:p0;\n"
        "                    float2 v10 = b1==0u?p1:fp1, v11 = b1==0u?fp1:p1;\n"
        "                    p0 = cmul(U[r0*4u+0u],v00)+cmul(U[r0*4u+1u],v01)+cmul(U[r0*4u+2u],v10)+cmul(U[r0*4u+3u],v11);\n"
        "                    p1 = cmul(U[r1*4u+0u],v00)+cmul(U[r1*4u+1u],v01)+cmul(U[r1*4u+2u],v10)+cmul(U[r1*4u+3u],v11);\n"
        "                    if (bg.has_param != 0u) {\n"
        "                        device const float2 *D = mats + bg.dmat_off;\n"
        "                        float2 df0 = shuf_xor_f2(p0, m1), df1 = shuf_xor_f2(p1, m1);\n"
        "                        float2 w00 = b1==0u?p0:df0, w01 = b1==0u?df0:p0;\n"
        "                        float2 w10 = b1==0u?p1:df1, w11 = b1==0u?df1:p1;\n"
        "                        float2 d0 = cmul(D[r0*4u+0u],w00)+cmul(D[r0*4u+1u],w01)+cmul(D[r0*4u+2u],w10)+cmul(D[r0*4u+3u],w11);\n"
        "                        float2 d1 = cmul(D[r1*4u+0u],w00)+cmul(D[r1*4u+1u],w01)+cmul(D[r1*4u+2u],w10)+cmul(D[r1*4u+3u],w11);\n"
        "                        float ssum = simd_sum(2.0f * (fma(l0.x,d0.x,l0.y*d0.y)+fma(l1.x,d1.x,l1.y*d1.y)));\n"
        "                        if (sg_i == 0u) { uint slot = sg_id*64u+bg.local_pidx; sg_g[slot]=dd_add(sg_g[slot], ssum); }\n"
        "                    }\n"
        "                    float2 fl0 = shuf_xor_f2(l0, m1), fl1 = shuf_xor_f2(l1, m1);\n"
        "                    float2 z00 = b1==0u?l0:fl0, z01 = b1==0u?fl0:l0;\n"
        "                    float2 z10 = b1==0u?l1:fl1, z11 = b1==0u?fl1:l1;\n"
        "                    l0 = cmul(U[r0*4u+0u],z00)+cmul(U[r0*4u+1u],z01)+cmul(U[r0*4u+2u],z10)+cmul(U[r0*4u+3u],z11);\n"
        "                    l1 = cmul(U[r1*4u+0u],z00)+cmul(U[r1*4u+1u],z01)+cmul(U[r1*4u+2u],z10)+cmul(U[r1*4u+3u],z11);\n"
        "                } else if (lq1 == 5u) {\n"
        "                    ushort m0 = ushort(1u << lq0);\n"
        "                    uint b0 = (sg_i >> lq0) & 1u;\n"
        "                    uint r0 = (b0 << 1), r1 = r0 | 1u;\n"
        "                    float2 fp0 = shuf_xor_f2(p0, m0), fp1 = shuf_xor_f2(p1, m0);\n"
        "                    float2 v00 = b0==0u?p0:fp0, v01 = b0==0u?p1:fp1;\n"
        "                    float2 v10 = b0==0u?fp0:p0, v11 = b0==0u?fp1:p1;\n"
        "                    p0 = cmul(U[r0*4u+0u],v00)+cmul(U[r0*4u+1u],v01)+cmul(U[r0*4u+2u],v10)+cmul(U[r0*4u+3u],v11);\n"
        "                    p1 = cmul(U[r1*4u+0u],v00)+cmul(U[r1*4u+1u],v01)+cmul(U[r1*4u+2u],v10)+cmul(U[r1*4u+3u],v11);\n"
        "                    if (bg.has_param != 0u) {\n"
        "                        device const float2 *D = mats + bg.dmat_off;\n"
        "                        float2 df0 = shuf_xor_f2(p0, m0), df1 = shuf_xor_f2(p1, m0);\n"
        "                        float2 w00 = b0==0u?p0:df0, w01 = b0==0u?p1:df1;\n"
        "                        float2 w10 = b0==0u?df0:p0, w11 = b0==0u?df1:p1;\n"
        "                        float2 d0 = cmul(D[r0*4u+0u],w00)+cmul(D[r0*4u+1u],w01)+cmul(D[r0*4u+2u],w10)+cmul(D[r0*4u+3u],w11);\n"
        "                        float2 d1 = cmul(D[r1*4u+0u],w00)+cmul(D[r1*4u+1u],w01)+cmul(D[r1*4u+2u],w10)+cmul(D[r1*4u+3u],w11);\n"
        "                        float ssum = simd_sum(2.0f * (fma(l0.x,d0.x,l0.y*d0.y)+fma(l1.x,d1.x,l1.y*d1.y)));\n"
        "                        if (sg_i == 0u) { uint slot = sg_id*64u+bg.local_pidx; sg_g[slot]=dd_add(sg_g[slot], ssum); }\n"
        "                    }\n"
        "                    float2 fl0 = shuf_xor_f2(l0, m0), fl1 = shuf_xor_f2(l1, m0);\n"
        "                    float2 z00 = b0==0u?l0:fl0, z01 = b0==0u?l1:fl1;\n"
        "                    float2 z10 = b0==0u?fl0:l0, z11 = b0==0u?fl1:l1;\n"
        "                    l0 = cmul(U[r0*4u+0u],z00)+cmul(U[r0*4u+1u],z01)+cmul(U[r0*4u+2u],z10)+cmul(U[r0*4u+3u],z11);\n"
        "                    l1 = cmul(U[r1*4u+0u],z00)+cmul(U[r1*4u+1u],z01)+cmul(U[r1*4u+2u],z10)+cmul(U[r1*4u+3u],z11);\n"
        "                } else {\n"
        "                    ushort m0 = ushort(1u << lq0), m1 = ushort(1u << lq1), m01 = m0 | m1;\n"
        "                    uint r = (((sg_i >> lq0) & 1u) << 1) | ((sg_i >> lq1) & 1u);\n"
        "                    float2 u0 = U[r*4u+r], u1 = U[r*4u+(r^1u)], u2 = U[r*4u+(r^2u)], u3 = U[r*4u+(r^3u)];\n"
        "                    float2 f1_0 = shuf_xor_f2(p0, m1), f1_1 = shuf_xor_f2(p1, m1);\n"
        "                    float2 f0_0 = shuf_xor_f2(p0, m0), f0_1 = shuf_xor_f2(p1, m0);\n"
        "                    float2 f01_0 = shuf_xor_f2(p0, m01), f01_1 = shuf_xor_f2(p1, m01);\n"
        "                    p0 = cmul(u0,p0)+cmul(u1,f1_0)+cmul(u2,f0_0)+cmul(u3,f01_0);\n"
        "                    p1 = cmul(u0,p1)+cmul(u1,f1_1)+cmul(u2,f0_1)+cmul(u3,f01_1);\n"
        "                    if (bg.has_param != 0u) {\n"
        "                        device const float2 *D = mats + bg.dmat_off;\n"
        "                        float2 d0c = D[r*4u+r], d1c = D[r*4u+(r^1u)], d2c = D[r*4u+(r^2u)], d3c = D[r*4u+(r^3u)];\n"
        "                        float2 g1_0 = shuf_xor_f2(p0, m1), g1_1 = shuf_xor_f2(p1, m1);\n"
        "                        float2 g0_0 = shuf_xor_f2(p0, m0), g0_1 = shuf_xor_f2(p1, m0);\n"
        "                        float2 g01_0 = shuf_xor_f2(p0, m01), g01_1 = shuf_xor_f2(p1, m01);\n"
        "                        float2 d0 = cmul(d0c,p0)+cmul(d1c,g1_0)+cmul(d2c,g0_0)+cmul(d3c,g01_0);\n"
        "                        float2 d1 = cmul(d0c,p1)+cmul(d1c,g1_1)+cmul(d2c,g0_1)+cmul(d3c,g01_1);\n"
        "                        float ssum = simd_sum(2.0f * (fma(l0.x,d0.x,l0.y*d0.y)+fma(l1.x,d1.x,l1.y*d1.y)));\n"
        "                        if (sg_i == 0u) { uint slot = sg_id*64u+bg.local_pidx; sg_g[slot]=dd_add(sg_g[slot], ssum); }\n"
        "                    }\n"
        "                    float2 k1_0 = shuf_xor_f2(l0, m1), k1_1 = shuf_xor_f2(l1, m1);\n"
        "                    float2 k0_0 = shuf_xor_f2(l0, m0), k0_1 = shuf_xor_f2(l1, m0);\n"
        "                    float2 k01_0 = shuf_xor_f2(l0, m01), k01_1 = shuf_xor_f2(l1, m01);\n"
        "                    l0 = cmul(u0,l0)+cmul(u1,k1_0)+cmul(u2,k0_0)+cmul(u3,k01_0);\n"
        "                    l1 = cmul(u0,l1)+cmul(u1,k1_1)+cmul(u2,k0_1)+cmul(u3,k01_1);\n"
        "                }\n"
        "            } else if (bg.op == 2u) {\n"
        "                uint lc0 = bg.lq0, lc1 = bg.lq1, lt = bg.lq2;\n"
        "                if (lt == 5u) {\n"
        "                    if ((((sg_i>>lc0)&1u)!=0u) && (((sg_i>>lc1)&1u)!=0u)) {\n"
        "                        float2 tp = p0; p0 = p1; p1 = tp;\n"
        "                        float2 tl = l0; l0 = l1; l1 = tl;\n"
        "                    }\n"
        "                } else {\n"
        "                    ushort mt = ushort(1u << lt);\n"
        "                    float2 sp0 = shuf_xor_f2(p0, mt), sp1 = shuf_xor_f2(p1, mt);\n"
        "                    float2 sl0 = shuf_xor_f2(l0, mt), sl1 = shuf_xor_f2(l1, mt);\n"
        "                    bool c0 = (lc0!=5u)&&(((sg_i>>lc0)&1u)!=0u)&&(lc1!=5u)&&(((sg_i>>lc1)&1u)!=0u);\n"
        "                    bool c1 = ((lc0==5u)||(((sg_i>>lc0)&1u)!=0u))&&((lc1==5u)||(((sg_i>>lc1)&1u)!=0u));\n"
        "                    if (c0) { p0 = sp0; l0 = sl0; }\n"
        "                    if (c1) { p1 = sp1; l1 = sl1; }\n"
        "                }\n"
        "            } else if (bg.op == 3u) {\n"
        "                uint cm = bg.lq0; float2 ph = float2(bg.cs, bg.sn);\n"
        "                if ((sg_i & cm) == cm) { p0 = cmul(p0, ph); l0 = cmul(l0, ph); }\n"
        "                if (((sg_i | 32u) & cm) == cm) { p1 = cmul(p1, ph); l1 = cmul(l1, ph); }\n"
        "            }\n"
        "        }\n"
        "        psi[base + off0] = p0; psi[base + off1] = p1;\n"
        "        lam[base + off0] = l0; lam[base + off1] = l1;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < np) {\n"
        "        float2 s = dd_add_dd(dd_add_dd(sg_g[lid], sg_g[64u + lid]),\n"
        "                             dd_add_dd(sg_g[128u + lid], sg_g[192u + lid]));\n"
        "        grad_parts[ulong(tgid) * ulong(np) + ulong(lid)] = s;\n"
        "    }\n"
        "}\n"
        "\n"
        "// TG-coalesced 8-block k=6 adjoint backward block (11.0 KiB SRAM, 2x occupancy, 0 bank conflicts).\n"
        "kernel void qsim_adj_block6_coalesced_f32(\n"
        "    constant BlkP &P [[buffer(0)]],\n"
        "    device float2 *psi [[buffer(1)]],\n"
        "    device float2 *lam [[buffer(2)]],\n"
        "    device const BlkGate *gates [[buffer(3)]],\n"
        "    device const float2 *mats [[buffer(4)]],\n"
        "    device float2 *grad_parts [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 s_psi[64][9];\n"
        "    threadgroup float2 s_lam[64][9];\n"
        "    threadgroup float2 sg_g[4 * 64];\n"
        "    uint np = P.blk_n_params;\n"
        "    for (uint i = lid; i < 256u; i += 128u) sg_g[i] = float2(0.0f, 0.0f);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    ulong ngrp = P.b_count >> 3;\n"
        "    uint col = lid & 7u;\n"
        "    uint r0 = lid >> 3;\n"
        "    ulong r_offs[4];\n"
        "    for (uint k = 0u; k < 4u; k++) {\n"
        "        uint r = r0 + k * 16u;\n"
        "        ulong o = 0ul;\n"
        "        for (uint j = 0u; j < 6u; j++) {\n"
        "            if (((r >> j) & 1u) != 0u) o |= (1ul << P.qubits[j]);\n"
        "        }\n"
        "        r_offs[k] = o;\n"
        "    }\n"
        "    for (ulong grp = ulong(tgid); grp < ngrp; grp += ulong(P.ntg)) {\n"
        "        ulong base0 = insert_zeros(P.b_start + (grp << 3), P.qubits, 6u);\n"
        "        for (uint k = 0u; k < 4u; k++) {\n"
        "            uint r = r0 + k * 16u;\n"
        "            ulong idx = base0 + r_offs[k] + ulong(col);\n"
        "            s_psi[r][col] = psi[idx];\n"
        "            s_lam[r][col] = lam[idx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint bc = 0u; bc < 2u; bc++) {\n"
        "            uint c = sg_id * 2u + bc;\n"
        "            float2 p0 = s_psi[sg_i][c], p1 = s_psi[sg_i + 32u][c];\n"
        "            float2 l0 = s_lam[sg_i][c], l1 = s_lam[sg_i + 32u][c];\n"
        "            for (uint g = 0u; g < P.n_gates; g++) {\n"
        "                BlkGate bg = gates[P.gate_off + g];\n"
        "                if (bg.op == 0u) {\n"
        "                    uint lq = bg.lq0;\n"
        "                    device const float2 *U = mats + bg.mat_off;\n"
        "                    if (lq == 5u) {\n"
        "                        float2 np0 = cmul(U[0], p0) + cmul(U[1], p1);\n"
        "                        float2 np1 = cmul(U[2], p0) + cmul(U[3], p1);\n"
        "                        p0 = np0; p1 = np1;\n"
        "                        if (bg.has_param != 0u) {\n"
        "                            device const float2 *D = mats + bg.dmat_off;\n"
        "                            float2 d0 = cmul(D[0], p0) + cmul(D[1], p1);\n"
        "                            float2 d1 = cmul(D[2], p0) + cmul(D[3], p1);\n"
        "                            float ssum = simd_sum(2.0f * (fma(l0.x, d0.x, l0.y * d0.y) + fma(l1.x, d1.x, l1.y * d1.y)));\n"
        "                            if (sg_i == 0u) { uint slot = sg_id * 64u + bg.local_pidx; sg_g[slot] = dd_add(sg_g[slot], ssum); }\n"
        "                        }\n"
        "                        float2 nl0 = cmul(U[0], l0) + cmul(U[1], l1);\n"
        "                        float2 nl1 = cmul(U[2], l0) + cmul(U[3], l1);\n"
        "                        l0 = nl0; l1 = nl1;\n"
        "                    } else {\n"
        "                        ushort mk = ushort(1u << lq);\n"
        "                        uint b = (sg_i >> lq) & 1u;\n"
        "                        float2 us = U[b*2u + b], uf = U[b*2u + (b^1u)];\n"
        "                        float2 fp0 = shuf_xor_f2(p0, mk), fp1 = shuf_xor_f2(p1, mk);\n"
        "                        p0 = cmul(us, p0) + cmul(uf, fp0);\n"
        "                        p1 = cmul(us, p1) + cmul(uf, fp1);\n"
        "                        if (bg.has_param != 0u) {\n"
        "                            device const float2 *D = mats + bg.dmat_off;\n"
        "                            float2 ds = D[b*2u + b], df = D[b*2u + (b^1u)];\n"
        "                            float2 dp0 = shuf_xor_f2(p0, mk), dp1 = shuf_xor_f2(p1, mk);\n"
        "                            float2 d0 = cmul(ds, p0) + cmul(df, dp0);\n"
        "                            float2 d1 = cmul(ds, p1) + cmul(df, dp1);\n"
        "                            float ssum = simd_sum(2.0f * (fma(l0.x, d0.x, l0.y * d0.y) + fma(l1.x, d1.x, l1.y * d1.y)));\n"
        "                            if (sg_i == 0u) { uint slot = sg_id * 64u + bg.local_pidx; sg_g[slot] = dd_add(sg_g[slot], ssum); }\n"
        "                        }\n"
        "                        float2 fl0 = shuf_xor_f2(l0, mk), fl1 = shuf_xor_f2(l1, mk);\n"
        "                        l0 = cmul(us, l0) + cmul(uf, fl0);\n"
        "                        l1 = cmul(us, l1) + cmul(uf, fl1);\n"
        "                    }\n"
        "                } else if (bg.op == 1u) {\n"
        "                    uint lq0 = bg.lq0, lq1 = bg.lq1;\n"
        "                    device const float2 *U = mats + bg.mat_off;\n"
        "                    if (lq0 == 5u) {\n"
        "                        ushort m1 = ushort(1u << lq1); uint b1 = (sg_i >> lq1) & 1u;\n"
        "                        uint r0 = b1, r1 = 2u + b1;\n"
        "                        float2 fp0 = shuf_xor_f2(p0, m1), fp1 = shuf_xor_f2(p1, m1);\n"
        "                        float2 v00 = b1==0u?p0:fp0, v01 = b1==0u?fp0:p0, v10 = b1==0u?p1:fp1, v11 = b1==0u?fp1:p1;\n"
        "                        p0 = cmul(U[r0*4u+0u],v00)+cmul(U[r0*4u+1u],v01)+cmul(U[r0*4u+2u],v10)+cmul(U[r0*4u+3u],v11);\n"
        "                        p1 = cmul(U[r1*4u+0u],v00)+cmul(U[r1*4u+1u],v01)+cmul(U[r1*4u+2u],v10)+cmul(U[r1*4u+3u],v11);\n"
        "                        if (bg.has_param != 0u) {\n"
        "                            device const float2 *D = mats + bg.dmat_off;\n"
        "                            float2 df0 = shuf_xor_f2(p0, m1), df1 = shuf_xor_f2(p1, m1);\n"
        "                            float2 w00 = b1==0u?p0:df0, w01 = b1==0u?df0:p0, w10 = b1==0u?p1:df1, w11 = b1==0u?df1:p1;\n"
        "                            float2 d0 = cmul(D[r0*4u+0u],w00)+cmul(D[r0*4u+1u],w01)+cmul(D[r0*4u+2u],w10)+cmul(D[r0*4u+3u],w11);\n"
        "                            float2 d1 = cmul(D[r1*4u+0u],w00)+cmul(D[r1*4u+1u],w01)+cmul(D[r1*4u+2u],w10)+cmul(D[r1*4u+3u],w11);\n"
        "                            float ssum = simd_sum(2.0f * (fma(l0.x,d0.x,l0.y*d0.y)+fma(l1.x,d1.x,l1.y*d1.y)));\n"
        "                            if (sg_i == 0u) { uint slot = sg_id*64u+bg.local_pidx; sg_g[slot]=dd_add(sg_g[slot], ssum); }\n"
        "                        }\n"
        "                        float2 fl0 = shuf_xor_f2(l0, m1), fl1 = shuf_xor_f2(l1, m1);\n"
        "                        float2 z00 = b1==0u?l0:fl0, z01 = b1==0u?fl0:l0, z10 = b1==0u?l1:fl1, z11 = b1==0u?fl1:l1;\n"
        "                        l0 = cmul(U[r0*4u+0u],z00)+cmul(U[r0*4u+1u],z01)+cmul(U[r0*4u+2u],z10)+cmul(U[r0*4u+3u],z11);\n"
        "                        l1 = cmul(U[r1*4u+0u],z00)+cmul(U[r1*4u+1u],z01)+cmul(U[r1*4u+2u],z10)+cmul(U[r1*4u+3u],z11);\n"
        "                    } else if (lq1 == 5u) {\n"
        "                        ushort m0 = ushort(1u << lq0); uint b0 = (sg_i >> lq0) & 1u;\n"
        "                        uint r0 = (b0 << 1), r1 = r0 | 1u;\n"
        "                        float2 fp0 = shuf_xor_f2(p0, m0), fp1 = shuf_xor_f2(p1, m0);\n"
        "                        float2 v00 = b0==0u?p0:fp0, v01 = b0==0u?p1:fp1, v10 = b0==0u?fp0:p0, v11 = b0==0u?fp1:p1;\n"
        "                        p0 = cmul(U[r0*4u+0u],v00)+cmul(U[r0*4u+1u],v01)+cmul(U[r0*4u+2u],v10)+cmul(U[r0*4u+3u],v11);\n"
        "                        p1 = cmul(U[r1*4u+0u],v00)+cmul(U[r1*4u+1u],v01)+cmul(U[r1*4u+2u],v10)+cmul(U[r1*4u+3u],v11);\n"
        "                        if (bg.has_param != 0u) {\n"
        "                            device const float2 *D = mats + bg.dmat_off;\n"
        "                            float2 df0 = shuf_xor_f2(p0, m0), df1 = shuf_xor_f2(p1, m0);\n"
        "                            float2 w00 = b0==0u?p0:df0, w01 = b0==0u?p1:df1, w10 = b0==0u?df0:p0, w11 = b0==0u?df1:p1;\n"
        "                            float2 d0 = cmul(D[r0*4u+0u],w00)+cmul(D[r0*4u+1u],w01)+cmul(D[r0*4u+2u],w10)+cmul(D[r0*4u+3u],w11);\n"
        "                            float2 d1 = cmul(D[r1*4u+0u],w00)+cmul(D[r1*4u+1u],w01)+cmul(D[r1*4u+2u],w10)+cmul(D[r1*4u+3u],w11);\n"
        "                            float ssum = simd_sum(2.0f * (fma(l0.x,d0.x,l0.y*d0.y)+fma(l1.x,d1.x,l1.y*d1.y)));\n"
        "                            if (sg_i == 0u) { uint slot = sg_id*64u+bg.local_pidx; sg_g[slot]=dd_add(sg_g[slot], ssum); }\n"
        "                        }\n"
        "                        float2 fl0 = shuf_xor_f2(l0, m0), fl1 = shuf_xor_f2(l1, m0);\n"
        "                        float2 z00 = b0==0u?l0:fl0, z01 = b0==0u?l1:fl1, z10 = b0==0u?fl0:l0, z11 = b0==0u?fl1:l1;\n"
        "                        l0 = cmul(U[r0*4u+0u],z00)+cmul(U[r0*4u+1u],z01)+cmul(U[r0*4u+2u],z10)+cmul(U[r0*4u+3u],z11);\n"
        "                        l1 = cmul(U[r1*4u+0u],z00)+cmul(U[r1*4u+1u],z01)+cmul(U[r1*4u+2u],z10)+cmul(U[r1*4u+3u],z11);\n"
        "                    } else {\n"
        "                        ushort m0 = ushort(1u << lq0), m1 = ushort(1u << lq1), m01 = m0 | m1;\n"
        "                        uint r = (((sg_i >> lq0) & 1u) << 1) | ((sg_i >> lq1) & 1u);\n"
        "                        float2 u0 = U[r*4u+r], u1 = U[r*4u+(r^1u)], u2 = U[r*4u+(r^2u)], u3 = U[r*4u+(r^3u)];\n"
        "                        float2 f1_0 = shuf_xor_f2(p0, m1), f1_1 = shuf_xor_f2(p1, m1);\n"
        "                        float2 f0_0 = shuf_xor_f2(p0, m0), f0_1 = shuf_xor_f2(p1, m0);\n"
        "                        float2 f01_0 = shuf_xor_f2(p0, m01), f01_1 = shuf_xor_f2(p1, m01);\n"
        "                        p0 = cmul(u0,p0)+cmul(u1,f1_0)+cmul(u2,f0_0)+cmul(u3,f01_0);\n"
        "                        p1 = cmul(u0,p1)+cmul(u1,f1_1)+cmul(u2,f0_1)+cmul(u3,f01_1);\n"
        "                        if (bg.has_param != 0u) {\n"
        "                            device const float2 *D = mats + bg.dmat_off;\n"
        "                            float2 d0c = D[r*4u+r], d1c = D[r*4u+(r^1u)], d2c = D[r*4u+(r^2u)], d3c = D[r*4u+(r^3u)];\n"
        "                            float2 g1_0 = shuf_xor_f2(p0, m1), g1_1 = shuf_xor_f2(p1, m1);\n"
        "                            float2 g0_0 = shuf_xor_f2(p0, m0), g0_1 = shuf_xor_f2(p1, m0);\n"
        "                            float2 g01_0 = shuf_xor_f2(p0, m01), g01_1 = shuf_xor_f2(p1, m01);\n"
        "                            float2 d0 = cmul(d0c,p0)+cmul(d1c,g1_0)+cmul(d2c,g0_0)+cmul(d3c,g01_0);\n"
        "                            float2 d1 = cmul(d0c,p1)+cmul(d1c,g1_1)+cmul(d2c,g0_1)+cmul(d3c,g01_1);\n"
        "                            float ssum = simd_sum(2.0f * (fma(l0.x,d0.x,l0.y*d0.y)+fma(l1.x,d1.x,l1.y*d1.y)));\n"
        "                            if (sg_i == 0u) { uint slot = sg_id*64u+bg.local_pidx; sg_g[slot]=dd_add(sg_g[slot], ssum); }\n"
        "                        }\n"
        "                        float2 k1_0 = shuf_xor_f2(l0, m1), k1_1 = shuf_xor_f2(l1, m1);\n"
        "                        float2 k0_0 = shuf_xor_f2(l0, m0), k0_1 = shuf_xor_f2(l1, m0);\n"
        "                        float2 k01_0 = shuf_xor_f2(l0, m01), k01_1 = shuf_xor_f2(l1, m01);\n"
        "                        l0 = cmul(u0,l0)+cmul(u1,k1_0)+cmul(u2,k0_0)+cmul(u3,k01_0);\n"
        "                        l1 = cmul(u0,l1)+cmul(u1,k1_1)+cmul(u2,k0_1)+cmul(u3,k01_1);\n"
        "                    }\n"
        "                } else if (bg.op == 2u) {\n"
        "                    uint lc0 = bg.lq0, lc1 = bg.lq1, lt = bg.lq2;\n"
        "                    if (lt == 5u) {\n"
        "                        if ((((sg_i>>lc0)&1u)!=0u) && (((sg_i>>lc1)&1u)!=0u)) {\n"
        "                            float2 tp = p0; p0 = p1; p1 = tp;\n"
        "                            float2 tl = l0; l0 = l1; l1 = tl;\n"
        "                        }\n"
        "                    } else {\n"
        "                        ushort mt = ushort(1u << lt);\n"
        "                        float2 sp0 = shuf_xor_f2(p0, mt), sp1 = shuf_xor_f2(p1, mt);\n"
        "                        float2 sl0 = shuf_xor_f2(l0, mt), sl1 = shuf_xor_f2(l1, mt);\n"
        "                        bool c0 = (lc0!=5u)&&(((sg_i>>lc0)&1u)!=0u)&&(lc1!=5u)&&(((sg_i>>lc1)&1u)!=0u);\n"
        "                        bool c1 = ((lc0==5u)||(((sg_i>>lc0)&1u)!=0u))&&((lc1==5u)||(((sg_i>>lc1)&1u)!=0u));\n"
        "                        if (c0) { p0 = sp0; l0 = sl0; }\n"
        "                        if (c1) { p1 = sp1; l1 = sl1; }\n"
        "                    }\n"
        "                } else if (bg.op == 3u) {\n"
        "                    uint cm = bg.lq0; float2 ph = float2(bg.cs, bg.sn);\n"
        "                    if ((sg_i & cm) == cm) { p0 = cmul(p0, ph); l0 = cmul(l0, ph); }\n"
        "                    if (((sg_i | 32u) & cm) == cm) { p1 = cmul(p1, ph); l1 = cmul(l1, ph); }\n"
        "                }\n"
        "            }\n"
        "            s_psi[sg_i][c] = p0; s_psi[sg_i + 32u][c] = p1;\n"
        "            s_lam[sg_i][c] = l0; s_lam[sg_i + 32u][c] = l1;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k < 4u; k++) {\n"
        "            uint r = r0 + k * 16u;\n"
        "            ulong idx = base0 + r_offs[k] + ulong(col);\n"
        "            psi[idx] = s_psi[r][col];\n"
        "            lam[idx] = s_lam[r][col];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid < np) {\n"
        "        float2 s = dd_add_dd(dd_add_dd(sg_g[lid], sg_g[64u + lid]),\n"
        "                             dd_add_dd(sg_g[128u + lid], sg_g[192u + lid]));\n"
        "        grad_parts[ulong(tgid) * ulong(np) + ulong(lid)] = s;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Small k in 1..5 adjoint backward block (supports n_qubits = 1..5 & NO_FUSE).\n"
        "kernel void qsim_adj_block_small_f32(\n"
        "    constant BlkP &P [[buffer(0)]],\n"
        "    device float2 *psi [[buffer(1)]],\n"
        "    device float2 *lam [[buffer(2)]],\n"
        "    device const BlkGate *gates [[buffer(3)]],\n"
        "    device const float2 *mats [[buffer(4)]],\n"
        "    device float2 *grad_parts [[buffer(5)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sg_i [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 sg_g[64];\n"
        "    uint np = P.blk_n_params;\n"
        "    for (uint i = sg_i; i < np; i += 32u) sg_g[i] = float2(0.0f, 0.0f);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint m_cnt = 1u << P.k;\n"
        "    bool active = (sg_i < m_cnt);\n"
        "    ulong off = 0ul;\n"
        "    if (active) {\n"
        "        for (uint j = 0u; j < P.k; j++) {\n"
        "            if (((sg_i >> j) & 1u) != 0u) off |= (1ul << P.qubits[j]);\n"
        "        }\n"
        "    }\n"
        "    for (ulong blk = ulong(tgid); blk < P.b_count; blk += ulong(P.ntg)) {\n"
        "        ulong base = insert_zeros(P.b_start + blk, P.qubits, P.k);\n"
        "        float2 p0 = active ? psi[base + off] : float2(0.0f, 0.0f);\n"
        "        float2 l0 = active ? lam[base + off] : float2(0.0f, 0.0f);\n"
        "        for (uint g = 0u; g < P.n_gates; g++) {\n"
        "            BlkGate bg = gates[P.gate_off + g];\n"
        "            if (bg.op == 0u) {\n"
        "                uint lq = bg.lq0; ushort mk = ushort(1u << lq);\n"
        "                uint b = (sg_i >> lq) & 1u;\n"
        "                device const float2 *U = mats + bg.mat_off;\n"
        "                float2 us = U[b*2u+b], uf = U[b*2u+(b^1u)];\n"
        "                float2 fp = shuf_xor_f2(p0, mk);\n"
        "                p0 = active ? (cmul(us, p0) + cmul(uf, fp)) : float2(0.0f, 0.0f);\n"
        "                if (bg.has_param != 0u) {\n"
        "                    device const float2 *D = mats + bg.dmat_off;\n"
        "                    float2 dp = shuf_xor_f2(p0, mk);\n"
        "                    float2 d0 = cmul(D[b*2u+b], p0) + cmul(D[b*2u+(b^1u)], dp);\n"
        "                    float c = active ? 2.0f * fma(l0.x, d0.x, l0.y * d0.y) : 0.0f;\n"
        "                    float ssum = simd_sum(c);\n"
        "                    if (sg_i == 0u) sg_g[bg.local_pidx] = dd_add(sg_g[bg.local_pidx], ssum);\n"
        "                }\n"
        "                float2 fl = shuf_xor_f2(l0, mk);\n"
        "                l0 = active ? (cmul(us, l0) + cmul(uf, fl)) : float2(0.0f, 0.0f);\n"
        "            } else if (bg.op == 1u) {\n"
        "                uint lq0 = bg.lq0, lq1 = bg.lq1;\n"
        "                ushort m0 = ushort(1u<<lq0), m1 = ushort(1u<<lq1), m01 = m0|m1;\n"
        "                uint r = (((sg_i>>lq0)&1u)<<1) | ((sg_i>>lq1)&1u);\n"
        "                device const float2 *U = mats + bg.mat_off;\n"
        "                float2 u0=U[r*4u+r], u1=U[r*4u+(r^1u)], u2=U[r*4u+(r^2u)], u3=U[r*4u+(r^3u)];\n"
        "                float2 f1=shuf_xor_f2(p0,m1), f0=shuf_xor_f2(p0,m0), f01=shuf_xor_f2(p0,m01);\n"
        "                p0 = active ? (cmul(u0,p0)+cmul(u1,f1)+cmul(u2,f0)+cmul(u3,f01)) : float2(0.0f,0.0f);\n"
        "                if (bg.has_param != 0u) {\n"
        "                    device const float2 *D = mats + bg.dmat_off;\n"
        "                    float2 g1=shuf_xor_f2(p0,m1), g0=shuf_xor_f2(p0,m0), g01=shuf_xor_f2(p0,m01);\n"
        "                    float2 d0 = cmul(D[r*4u+r],p0)+cmul(D[r*4u+(r^1u)],g1)+cmul(D[r*4u+(r^2u)],g0)+cmul(D[r*4u+(r^3u)],g01);\n"
        "                    float c = active ? 2.0f * fma(l0.x, d0.x, l0.y * d0.y) : 0.0f;\n"
        "                    float ssum = simd_sum(c);\n"
        "                    if (sg_i == 0u) sg_g[bg.local_pidx] = dd_add(sg_g[bg.local_pidx], ssum);\n"
        "                }\n"
        "                float2 k1=shuf_xor_f2(l0,m1), k0=shuf_xor_f2(l0,m0), k01=shuf_xor_f2(l0,m01);\n"
        "                l0 = active ? (cmul(u0,l0)+cmul(u1,k1)+cmul(u2,k0)+cmul(u3,k01)) : float2(0.0f,0.0f);\n"
        "            } else if (bg.op == 2u) {\n"
        "                ushort mt = ushort(1u << bg.lq2);\n"
        "                float2 sp = shuf_xor_f2(p0, mt), sl = shuf_xor_f2(l0, mt);\n"
        "                if (active && (((sg_i>>bg.lq0)&1u)!=0u) && (((sg_i>>bg.lq1)&1u)!=0u)) { p0 = sp; l0 = sl; }\n"
        "            } else if (bg.op == 3u) {\n"
        "                if (active && (sg_i & bg.lq0) == bg.lq0) {\n"
        "                    float2 ph = float2(bg.cs, bg.sn);\n"
        "                    p0 = cmul(p0, ph); l0 = cmul(l0, ph);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (active) { psi[base + off] = p0; lam[base + off] = l0; }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = sg_i; i < np; i += 32u) {\n"
        "        grad_parts[ulong(tgid) * ulong(np) + ulong(i)] = sg_g[i];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void qsim_adj_mcphase_f32(\n"
        "    constant McAdjP &P [[buffer(0)]],\n"
        "    device float2 *psi [[buffer(1)]],\n"
        "    device float2 *lam [[buffer(2)]],\n"
        "    device float2 *grad_parts [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_g[256];\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    ulong stride = ulong(P.ntg) * 256ul;\n"
        "    float2 ph = float2(P.cs, P.sn);\n"
        "    for (ulong i = ulong(tgid) * 256ul + ulong(lid); i < P.n_amps; i += stride) {\n"
        "        if ((uint(i) & P.mask) == P.mask) {\n"
        "            float2 pv = psi[i], lv = lam[i];\n"
        "            if (P.has_param != 0u) {\n"
        "                acc = dd_add(acc, 2.0f * fma(lv.y, pv.x, -lv.x * pv.y));\n"
        "            }\n"
        "            psi[i] = cmul(pv, ph);\n"
        "            lam[i] = cmul(lv, ph);\n"
        "        }\n"
        "    }\n"
        "    if (P.has_param == 0u) return;\n"
        "    s_g[lid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) s_g[lid] = dd_add_dd(s_g[lid], s_g[lid + st]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) grad_parts[tgid] = s_g[0];\n"
        "}\n"
        "\n"
        "kernel void qsim_adj_accum_grad_f32(\n"
        "    device const float2 *grad_parts [[buffer(0)]],\n"
        "    device const uint *param_map [[buffer(1)]],\n"
        "    device float2 *grad_dd [[buffer(2)]],\n"
        "    constant uint2 &np_ntg [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint np = np_ntg.x, ntg = np_ntg.y;\n"
        "    if (gid != 0u) return;\n"
        "    // Accumulate sequentially to allow shared param_idx (weight tying) with 0 races.\n"
        "    for (uint p = 0u; p < np; p++) {\n"
        "        float2 s = float2(0.0f, 0.0f);\n"
        "        for (uint t = 0u; t < ntg; t++) {\n"
        "            s = dd_add_dd(s, grad_parts[ulong(t) * ulong(np) + ulong(p)]);\n"
        "        }\n"
        "        uint gidx = param_map[p];\n"
        "        grad_dd[gidx] = dd_add_dd(grad_dd[gidx], s);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void qsim_adj_finalize_f32(\n"
        "    device const float2 *grad_dd [[buffer(0)]],\n"
        "    device const float *expect_in [[buffer(1)]],\n"
        "    device float *grad_out [[buffer(2)]],\n"
        "    device float *expect_out [[buffer(3)]],\n"
        "    device float *summary_out [[buffer(4)]],\n"
        "    constant uint4 &cfg [[buffer(5)]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint snf[256];\n"
        "    uint n_params = cfg.x, want_exp = cfg.y, want_sum = cfg.z;\n"
        "    uint nf = 0u;\n"
        "    for (uint p = lid; p < n_params; p += 256u) {\n"
        "        float g = grad_dd[p].x + grad_dd[p].y;\n"
        "        grad_out[p] = g;\n"
        "        if (!isfinite(g)) nf = 1u;\n"
        "    }\n"
        "    snf[lid] = nf;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint st = 128u; st > 0u; st >>= 1u) {\n"
        "        if (lid < st) snf[lid] |= snf[lid + st];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        float ev = expect_in[0];\n"
        "        if (want_exp != 0u) expect_out[0] = ev;\n"
        "        if (want_sum != 0u) {\n"
        "            summary_out[0] = ev;\n"
        "            summary_out[1] = 0.0f;\n"
        "            summary_out[2] = 0.0f;\n"
        "            summary_out[3] = (snf[0] != 0u || !isfinite(ev)) ? 1.0f : 0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n"
    ];
    return src;
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Compute Pipelines (ARC-Clean Error Recovery)
// ---------------------------------------------------------------------------

typedef struct qsim_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> zero_f32;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> init_basis;
    id<MTLComputePipelineState> copy_f32;
    id<MTLComputePipelineState> apply_1q;
    id<MTLComputePipelineState> apply_2q;
    id<MTLComputePipelineState> apply_diag;
    id<MTLComputePipelineState> block6_direct;
    id<MTLComputePipelineState> block6_coalesced;
    id<MTLComputePipelineState> block_small;
    id<MTLComputePipelineState> diag_batch;
    id<MTLComputePipelineState> pauli_part;
    id<MTLComputePipelineState> pauli_high_xm;
    id<MTLComputePipelineState> pauli_reduce;
    id<MTLComputePipelineState> born_blocks;
    id<MTLComputePipelineState> born_scan_chunk;
    id<MTLComputePipelineState> born_scan_add;
    id<MTLComputePipelineState> born_set_total;
    id<MTLComputePipelineState> born_shots;
    id<MTLComputePipelineState> apply_ham;
    id<MTLComputePipelineState> ham_reduce_e;
    id<MTLComputePipelineState> adj_block6;
    id<MTLComputePipelineState> adj_block6_coalesced;
    id<MTLComputePipelineState> adj_block_small;
    id<MTLComputePipelineState> adj_mcphase;
    id<MTLComputePipelineState> adj_accum_grad;
    id<MTLComputePipelineState> adj_finalize;
    struct qsim_gpu_cache *next;
} qsim_gpu_cache;

static pthread_mutex_t g_qsim_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static qsim_gpu_cache *g_qsim_cache_head = NULL;

static void clear_qsim_cache(qsim_gpu_cache *n)
{
    if (n == NULL) return;
    n->dev = nil;
    n->lib = nil;
    n->ro_dummy = nil;
    n->zero_f32 = nil;
    n->zero_u32 = nil;
    n->init_basis = nil;
    n->copy_f32 = nil;
    n->apply_1q = nil;
    n->apply_2q = nil;
    n->apply_diag = nil;
    n->block6_direct = nil;
    n->block6_coalesced = nil;
    n->block_small = nil;
    n->diag_batch = nil;
    n->pauli_part = nil;
    n->pauli_high_xm = nil;
    n->pauli_reduce = nil;
    n->born_blocks = nil;
    n->born_scan_chunk = nil;
    n->born_scan_add = nil;
    n->born_set_total = nil;
    n->born_shots = nil;
    n->apply_ham = nil;
    n->ham_reduce_e = nil;
    n->adj_block6 = nil;
    n->adj_block6_coalesced = nil;
    n->adj_block_small = nil;
    n->adj_mcphase = nil;
    n->adj_accum_grad = nil;
    n->adj_finalize = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msz > 0u && msg[0] == '\0') {
            snprintf(msg, msz, "missing Metal kernel %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msz > 0u && msg[0] == '\0') {
        snprintf(msg, msz, "PSO build failed for %s: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static qsim_gpu_cache *get_qsim_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msz)
{
    pthread_mutex_lock(&g_qsim_cache_lock);
    for (qsim_gpu_cache *c = g_qsim_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_qsim_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:qsim_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_qsim_cache_lock);
        return NULL;
    }
    qsim_gpu_cache *n = (qsim_gpu_cache *)calloc(1u, sizeof(qsim_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating qsim GPU cache");
        pthread_mutex_unlock(&g_qsim_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) {
        memset(n->ro_dummy.contents, 0, 256u);
    }
    n->zero_f32 = make_pso(dev, lib, @"qsim_zero_f32", msg, msz);
    n->zero_u32 = make_pso(dev, lib, @"qsim_zero_u32", msg, msz);
    n->init_basis = make_pso(dev, lib, @"qsim_init_basis_f32", msg, msz);
    n->copy_f32 = make_pso(dev, lib, @"qsim_copy_f32", msg, msz);
    n->apply_1q = make_pso(dev, lib, @"qsim_apply_1q_f32", msg, msz);
    n->apply_2q = make_pso(dev, lib, @"qsim_apply_2q_f32", msg, msz);
    n->apply_diag = make_pso(dev, lib, @"qsim_apply_diag_f32", msg, msz);
    n->block6_direct = make_pso(dev, lib, @"qsim_block6_direct_f32", msg, msz);
    n->block6_coalesced =
        make_pso(dev, lib, @"qsim_block6_coalesced_f32", msg, msz);
    n->block_small = make_pso(dev, lib, @"qsim_block_small_f32", msg, msz);
    n->diag_batch = make_pso(dev, lib, @"qsim_diag_batch_f32", msg, msz);
    n->pauli_part =
        make_pso(dev, lib, @"qsim_pauli_expect_part_f32", msg, msz);
    n->pauli_high_xm = make_pso(dev, lib, @"qsim_pauli_high_xm_f32", msg, msz);
    n->pauli_reduce =
        make_pso(dev, lib, @"qsim_pauli_expect_reduce_f32", msg, msz);
    n->born_blocks = make_pso(dev, lib, @"qsim_born_blocks_f32", msg, msz);
    n->born_scan_chunk =
        make_pso(dev, lib, @"qsim_born_scan_chunk_f32", msg, msz);
    n->born_scan_add = make_pso(dev, lib, @"qsim_born_scan_add_f32", msg, msz);
    n->born_set_total =
        make_pso(dev, lib, @"qsim_born_set_total_f32", msg, msz);
    n->born_shots = make_pso(dev, lib, @"qsim_born_shots_f32", msg, msz);
    n->apply_ham = make_pso(dev, lib, @"qsim_apply_ham_f32", msg, msz);
    n->ham_reduce_e = make_pso(dev, lib, @"qsim_ham_reduce_e_f32", msg, msz);
    n->adj_block6 = make_pso(dev, lib, @"qsim_adj_block6_f32", msg, msz);
    n->adj_block6_coalesced =
        make_pso(dev, lib, @"qsim_adj_block6_coalesced_f32", msg, msz);
    n->adj_block_small =
        make_pso(dev, lib, @"qsim_adj_block_small_f32", msg, msz);
    n->adj_mcphase = make_pso(dev, lib, @"qsim_adj_mcphase_f32", msg, msz);
    n->adj_accum_grad =
        make_pso(dev, lib, @"qsim_adj_accum_grad_f32", msg, msz);
    n->adj_finalize = make_pso(dev, lib, @"qsim_adj_finalize_f32", msg, msz);

    const int ok =
        (n->ro_dummy != nil && n->zero_f32 != nil && n->zero_u32 != nil &&
         n->init_basis != nil && n->copy_f32 != nil && n->apply_1q != nil &&
         n->apply_2q != nil && n->apply_diag != nil &&
         n->block6_direct != nil && n->block6_coalesced != nil &&
         n->block_small != nil && n->diag_batch != nil &&
         n->pauli_part != nil && n->pauli_high_xm != nil &&
         n->pauli_reduce != nil && n->born_blocks != nil &&
         n->born_scan_chunk != nil && n->born_scan_add != nil &&
         n->born_set_total != nil && n->born_shots != nil &&
         n->apply_ham != nil && n->ham_reduce_e != nil &&
         n->adj_block6 != nil && n->adj_block6_coalesced != nil &&
         n->adj_block_small != nil && n->adj_mcphase != nil &&
         n->adj_accum_grad != nil && n->adj_finalize != nil);
    if (!ok) {
        clear_qsim_cache(n);
        free(n);
        pthread_mutex_unlock(&g_qsim_cache_lock);
        return NULL;
    }
    n->next = g_qsim_cache_head;
    g_qsim_cache_head = n;
    pthread_mutex_unlock(&g_qsim_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    QSIM_SC_PRIV_0 = 0, // psi_work / block_sums / part_exp
    QSIM_SC_PRIV_1 = 1, // lam_work / block_cdf / part_n2
    QSIM_SC_PRIV_2 = 2, // l1_sums / part_terms / grad_parts
    QSIM_SC_PRIV_3 = 3, // l1_off / grad_dd
    QSIM_SC_PRIV_4 = 4, // l2_sums / nf_flag / exp_tmp
    QSIM_SC_PRIV_5 = 5, // l2_off
    QSIM_SC_PRIV_6 = 6, // l3_sums
    QSIM_SC_PRIV_COUNT = 7
};

enum {
    QSIM_SC_SH_GATES = 0, // BlkGate[] / PauliTerm[]
    QSIM_SC_SH_MATS = 1,  // float2[] matrices
    QSIM_SC_SH_DIAG = 2,  // DiagOp[] / param_map[]
    QSIM_SC_SH_STAT = 3,  // summary / scalar readback
    QSIM_SC_SH_EXTRA = 4, // extra shared scratch (hetero block sums / terms)
    QSIM_SC_SH_COUNT = 5
};

@interface BmQsimScratch : NSObject {
  @public
    id<MTLBuffer> _priv[QSIM_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[QSIM_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmQsimScratch
- (void)dealloc
{
    for (int i = 0; i < QSIM_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < QSIM_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmQsimScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmQsimScratch *sc, id<MTLDevice> dev, int slot,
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

@interface BmQsimScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmQsimScratch *> *_slots;
}
- (BmQsimScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmQsimScratch *)sc;
@end

@implementation BmQsimScratchPool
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
- (BmQsimScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmQsimScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmQsimScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmQsimScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmQsimScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine Handle, Sync, & Shape-Key-Aware Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    QSIM_OP_GATE = 0,
    QSIM_OP_CIRCUIT = 1,
    QSIM_OP_PAULI = 2,
    QSIM_OP_SAMPLE = 3,
    QSIM_OP_COUNT = 4
};

typedef struct qsim_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} qsim_hetero_state;

struct bm_gpu_qsim {
    bm_qsim_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    qsim_gpu_cache *cache;
    BmQsimScratch *sync_scratch;
    BmQsimScratchPool *encode_pool;
    float user_split_frac;
    qsim_hetero_state hetero[QSIM_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_qsim_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static qsim_gpu_cache *lazy_cache_build(bm_gpu_qsim *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    qsim_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_qsim_build_lock);
    if (c->cache == NULL) {
        qsim_gpu_cache *built = get_qsim_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    qsim_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_qsim_build_lock);
    return out;
}

static qsim_gpu_cache *lazy_cache_get(const bm_gpu_qsim *ctx_in)
{
    return lazy_cache_build((bm_gpu_qsim *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_qsim *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + QSIM_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_qsim *eng,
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
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * QSIM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = QSIM_HETERO_RATE_WEIGHT * cur +
                (1.0 - QSIM_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > QSIM_HETERO_OH_CAP_NS) ns = QSIM_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_qsim *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    qsim_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < QSIM_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_qsim *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    qsim_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        // Equalize completion time: launch + (f*W)/rg = ((1-f)*W)/rc
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den = total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < QSIM_HETERO_MIN_FRAC) f = QSIM_HETERO_MIN_FRAC;
        if (f > QSIM_HETERO_MAX_FRAC) f = QSIM_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= QSIM_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb, uint64_t wall,
                                      uint64_t gns, uint64_t cpu_ns)
{
    if (cb.GPUStartTime > cb.kernelStartTime && cb.kernelStartTime > 0.0) {
        const double d = (cb.GPUStartTime - cb.kernelStartTime) * 1e9;
        if (d > 0.0 && d < (double)QSIM_HETERO_OH_CAP_NS) {
            return (uint64_t)d;
        }
    }
    if (wall > cpu_ns + 5000ull && wall > gns) {
        return wall - gns;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_qsim *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    qsim_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
    update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static uint64_t compute_aligned_gpu_count(uint64_t total, uint64_t align,
                                          double frac)
{
    if (total < 2ull * align) return total;
    const uint64_t max_gpu = ((total - align) / align) * align;
    if (max_gpu < align) return total;
    uint64_t g = (uint64_t)llround((double)total * frac);
    g = ((g + align / 2ull) / align) * align;
    if (g < align) g = align;
    if (g > max_gpu) g = max_gpu;
    return g;
}

static bm_qsim_mode resolve_mode(bm_gpu_qsim *eng, int any_priv,
                                 uint32_t n_qubits)
{
    if (eng->mode == BM_QSIM_CPU) return BM_QSIM_CPU;
    if (eng->mode == BM_QSIM_GPU) return BM_QSIM_GPU;
    if (eng->mode == BM_QSIM_HETERO) return BM_QSIM_HETERO;
    // BM_QSIM_AUTO: private buffers ALWAYS run on GPU (even n_qubits = 1, 2!).
    if (any_priv) return BM_QSIM_GPU;
    if (n_qubits < QSIM_AUTO_GPU_MIN_QUBITS) return BM_QSIM_CPU;
    return BM_QSIM_GPU;
}

bm_status bm_gpu_qsim_create(void *device, void *queue, bm_qsim_mode mode,
                             bm_gpu_qsim **out, char *message,
                             size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_qsim_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "queue.device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create MTLCommandQueue");
            return BM_ERR_METAL;
        }

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmQsimScratch *sync_sc = [[BmQsimScratch alloc] init];
        BmQsimScratchPool *pool = [[BmQsimScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_qsim *eng = (bm_gpu_qsim *)calloc(1u, sizeof(bm_gpu_qsim));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_QSIM_CPU && mode != BM_QSIM_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_qsim_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_qsim_free(bm_gpu_qsim *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_qsim_set_split(bm_gpu_qsim *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) {
        memset(ctx->hetero, 0, sizeof ctx->hetero);
    }
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal GPU Plan Packing & Encoding Helpers
// ---------------------------------------------------------------------------

static void pack_pauli_terms(const bm_qsim_pauli_term *terms, uint32_t n_terms,
                             gpu_qsim_pauli_term *out)
{
    for (uint32_t m = 0u; m < n_terms; m++) {
        const uint32_t xm = terms[m].x_mask;
        const uint32_t zm = terms[m].z_mask;
        out[m].x_mask = xm;
        out[m].z_mask = zm;
        out[m].ny4 = (uint32_t)__builtin_popcount(xm & zm) & 3u;
        out[m].msb = xm != 0u ? (1u << (31u - (uint32_t)__builtin_clz(xm))) : 0u;
        out[m].coeff = terms[m].coeff;
        out[m].pad0 = 0u;
        out[m].pad1 = 0u;
        out[m].pad2 = 0u;
    }
}

// Computes exact byte requirements for packing a qsim_plan onto GPU shared buffers.
static void plan_gpu_sizes(const qsim_plan *plan, uint32_t *tot_bg_out,
                           uint32_t *tot_mats_out, uint32_t *tot_dops_out,
                           uint32_t *tot_pmap_out)
{
    uint32_t bg = 0u, mats = 0u, dops = 0u, pmap = 0u;
    for (uint32_t s = 0u; s < plan->n_steps; s++) {
        const qsim_plan_step *st = &plan->steps[s];
        if (st->kind == QSIM_STEP_BLOCK) {
            bg += st->n_gates;
            for (uint32_t g = 0u; g < st->n_gates; g++) {
                const qsim_blk_gate *b = &st->blk_gates[g];
                if (b->op == QSIM_BLK_OP_1Q) {
                    mats += (b->param_idx >= 0) ? 8u : 4u;
                } else if (b->op == QSIM_BLK_OP_2Q) {
                    mats += (b->param_idx >= 0) ? 32u : 16u;
                }
            }
            pmap += st->blk_n_params;
        } else if (st->kind == QSIM_STEP_DIAG_BATCH) {
            dops += st->n_gates;
        } else if (st->kind == QSIM_STEP_MCPHASE_ADJ && st->mc_param_idx >= 0) {
            pmap += 1u;
        }
    }
    *tot_bg_out = bg;
    *tot_mats_out = mats;
    *tot_dops_out = dops;
    *tot_pmap_out = pmap;
}

static void plan_gpu_pack(const qsim_plan *plan, gpu_qsim_blk_gate *bg_out,
                          bm_qsim_c32 *mats_out, gpu_qsim_diag_op *dops_out,
                          uint32_t *pmap_out, uint32_t *step_gate_offs,
                          uint32_t *step_dop_offs, uint32_t *step_pmap_offs)
{
    uint32_t bg_c = 0u, mat_c = 0u, dop_c = 0u, pm_c = 0u;
    for (uint32_t s = 0u; s < plan->n_steps; s++) {
        const qsim_plan_step *st = &plan->steps[s];
        if (step_gate_offs) step_gate_offs[s] = bg_c;
        if (step_dop_offs) step_dop_offs[s] = dop_c;
        if (step_pmap_offs) step_pmap_offs[s] = pm_c;
        if (st->kind == QSIM_STEP_BLOCK) {
            for (uint32_t g = 0u; g < st->n_gates; g++) {
                const qsim_blk_gate *src = &st->blk_gates[g];
                gpu_qsim_blk_gate dst;
                memset(&dst, 0, sizeof dst);
                dst.op = src->op;
                dst.lq0 = src->lq0;
                dst.lq1 = src->lq1;
                dst.lq2 = src->lq2;
                dst.has_param = src->param_idx >= 0 ? 1u : 0u;
                dst.local_pidx = src->local_pidx;
                if (src->op == QSIM_BLK_OP_MCPHASE) {
                    dst.cs = (float)cos((double)src->phase);
                    dst.sn = (float)sin((double)src->phase);
                }
                if (src->op == QSIM_BLK_OP_1Q) {
                    dst.mat_off = mat_c;
                    memcpy(mats_out + mat_c, src->u, 4u * sizeof(bm_qsim_c32));
                    mat_c += 4u;
                    if (src->param_idx >= 0) {
                        dst.dmat_off = mat_c;
                        memcpy(mats_out + mat_c, src->du,
                               4u * sizeof(bm_qsim_c32));
                        mat_c += 4u;
                    }
                } else if (src->op == QSIM_BLK_OP_2Q) {
                    dst.mat_off = mat_c;
                    memcpy(mats_out + mat_c, src->u, 16u * sizeof(bm_qsim_c32));
                    mat_c += 16u;
                    if (src->param_idx >= 0) {
                        dst.dmat_off = mat_c;
                        memcpy(mats_out + mat_c, src->du,
                               16u * sizeof(bm_qsim_c32));
                        mat_c += 16u;
                    }
                }
                bg_out[bg_c++] = dst;
            }
            if (pmap_out && st->blk_n_params > 0u) {
                memcpy(pmap_out + pm_c, st->blk_param_map,
                       (size_t)st->blk_n_params * sizeof(uint32_t));
                pm_c += st->blk_n_params;
            }
        } else if (st->kind == QSIM_STEP_DIAG_BATCH) {
            for (uint32_t g = 0u; g < st->n_gates; g++) {
                const qsim_diag_op *src = &st->diag_ops[g];
                gpu_qsim_diag_op dst;
                memset(&dst, 0, sizeof dst);
                dst.mask0 = src->mask0;
                dst.kind = src->kind;
                dst.q0 = src->q0;
                dst.q1 = src->q1;
                const double fr = src->turns0 - floor(src->turns0);
                dst.turns_u32 = (uint32_t)(uint64_t)llround(fr * 4294967296.0);
                dops_out[dop_c++] = dst;
            }
        } else if (st->kind == QSIM_STEP_MCPHASE_ADJ && st->mc_param_idx >= 0) {
            if (pmap_out) pmap_out[pm_c] = (uint32_t)st->mc_param_idx;
            pm_c += 1u;
        }
    }
}

static inline uint32_t count_low4_in_step(const qsim_plan_step *step)
{
    uint32_t c = 0u;
    for (uint32_t i = 0u; i < step->k; i++) {
        if (step->qubits[i] < 4u) c++;
    }
    return c;
}

static void encode_block_step(id<MTLComputeCommandEncoder> enc,
                              qsim_gpu_cache *c, id<MTLBuffer> in_b,
                              size_t in_off, id<MTLBuffer> out_b,
                              size_t out_off, id<MTLBuffer> gates_b,
                              id<MTLBuffer> mats_b, const qsim_plan_step *step,
                              uint32_t gate_off, uint64_t b_start,
                              uint64_t b_count)
{
    if (b_count == 0ull) return;
    gpu_qsim_blk_p bp;
    memset(&bp, 0, sizeof bp);
    bp.b_start = b_start;
    bp.b_count = b_count;
    bp.k = step->k;
    bp.n_gates = step->n_gates;
    bp.gate_off = gate_off;
    for (uint32_t i = 0u; i < step->k; i++) bp.qubits[i] = step->qubits[i];

    [enc setBytes:&bp length:sizeof bp atIndex:0];
    [enc setBuffer:in_b offset:in_off atIndex:1];
    [enc setBuffer:out_b offset:out_off atIndex:2];
    [enc setBuffer:gates_b offset:0u atIndex:3];
    [enc setBuffer:mats_b offset:0u atIndex:4];

    if (step->k == 6u) {
        const uint32_t low_in = count_low4_in_step(step);
        if (low_in <= 2u && b_count >= 16ull) {
            [enc setComputePipelineState:c->block6_coalesced];
            const NSUInteger ntg = (NSUInteger)((b_count + 15ull) / 16ull);
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->block6_direct];
            const NSUInteger ntg = (NSUInteger)((b_count + 3ull) / 4ull);
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    } else {
        [enc setComputePipelineState:c->block_small];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }
}

static void encode_diag_batch_step(id<MTLComputeCommandEncoder> enc,
                                   qsim_gpu_cache *c, id<MTLBuffer> in_b,
                                   size_t in_off, id<MTLBuffer> out_b,
                                   size_t out_off, id<MTLBuffer> dops_b,
                                   uint32_t op_off, uint32_t n_ops,
                                   uint64_t i_start, uint64_t i_count)
{
    if (i_count == 0ull) return;
    gpu_qsim_diag_batch_p dp = {i_start, i_count, op_off, n_ops};
    [enc setComputePipelineState:c->diag_batch];
    [enc setBytes:&dp length:sizeof dp atIndex:0];
    [enc setBuffer:in_b offset:in_off atIndex:1];
    [enc setBuffer:out_b offset:out_off atIndex:2];
    [enc setBuffer:dops_b offset:0u atIndex:3];
    const NSUInteger ntg = (NSUInteger)((i_count + 255ull) / 256ull);
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Composable Single-Command-Buffer Metal Encoders (Zero Host Waits)
// ---------------------------------------------------------------------------

bm_status bm_gpu_qsim_apply_1q_f32_encode(bm_gpu_qsim *ctx, void *cb,
                                          void *psi_in_buf, size_t psi_in_off,
                                          void *psi_out_buf, size_t psi_out_off,
                                          uint32_t n_qubits, uint32_t q,
                                          const bm_qsim_c32 u[4])
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || psi_in_buf == NULL ||
        psi_out_buf == NULL || u == NULL || n_qubits == 0u ||
        n_qubits > BM_QSIM_MAX_QUBITS || q >= n_qubits) {
        return BM_ERR_ARG;
    }
    bm_status st = check_u_c32(u, 4u);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)psi_out_buf;
        const uint64_t n_amps = 1ull << n_qubits;
        const size_t bytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        if (!check_range(in_b, psi_in_off, bytes, 8u) ||
            !check_range(out_b, psi_out_off, bytes, 8u) ||
            bufs_partial_overlap(in_b, psi_in_off, out_b, psi_out_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (!check_tg_fit(lazy_cache_get(ctx)->apply_1q, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        const uint64_t n_pairs = 1ull << (n_qubits - 1u);
        gpu_qsim_1q_p p;
        memset(&p, 0, sizeof p);
        p.p_start = 0ull;
        p.p_count = n_pairs;
        p.q = q;
        for (uint32_t i = 0u; i < 4u; i++) {
            p.u[2u * i] = u[i].re;
            p.u[2u * i + 1u] = u[i].im;
        }
        [enc setComputePipelineState:lazy_cache_get(ctx)->apply_1q];
        [enc setBytes:&p length:sizeof p atIndex:0];
        [enc setBuffer:in_b offset:psi_in_off atIndex:1];
        [enc setBuffer:out_b offset:psi_out_off atIndex:2];
        const NSUInteger tg = n_pairs < 256ull ? (NSUInteger)n_pairs : 256u;
        const NSUInteger ntg = (NSUInteger)((n_pairs + tg - 1ull) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_qsim_apply_2q_f32_encode(bm_gpu_qsim *ctx, void *cb,
                                          void *psi_in_buf, size_t psi_in_off,
                                          void *psi_out_buf, size_t psi_out_off,
                                          uint32_t n_qubits, uint32_t q0,
                                          uint32_t q1, const bm_qsim_c32 u[16])
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || psi_in_buf == NULL ||
        psi_out_buf == NULL || u == NULL || n_qubits < 2u ||
        n_qubits > BM_QSIM_MAX_QUBITS || q0 >= n_qubits || q1 >= n_qubits ||
        q0 == q1) {
        return BM_ERR_ARG;
    }
    bm_status st = check_u_c32(u, 16u);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)psi_out_buf;
        const uint64_t n_amps = 1ull << n_qubits;
        const size_t bytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        if (!check_range(in_b, psi_in_off, bytes, 8u) ||
            !check_range(out_b, psi_out_off, bytes, 8u) ||
            bufs_partial_overlap(in_b, psi_in_off, out_b, psi_out_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (!check_tg_fit(lazy_cache_get(ctx)->apply_2q, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        const uint64_t n_quads = 1ull << (n_qubits - 2u);
        gpu_qsim_2q_p p;
        memset(&p, 0, sizeof p);
        p.q_start = 0ull;
        p.q_count = n_quads;
        p.q_lo = q0 < q1 ? q0 : q1;
        p.q_hi = q0 < q1 ? q1 : q0;
        p.q0 = q0;
        p.q1 = q1;
        for (uint32_t i = 0u; i < 16u; i++) {
            p.u[2u * i] = u[i].re;
            p.u[2u * i + 1u] = u[i].im;
        }
        [enc setComputePipelineState:lazy_cache_get(ctx)->apply_2q];
        [enc setBytes:&p length:sizeof p atIndex:0];
        [enc setBuffer:in_b offset:psi_in_off atIndex:1];
        [enc setBuffer:out_b offset:psi_out_off atIndex:2];
        const NSUInteger tg = n_quads < 256ull ? (NSUInteger)n_quads : 256u;
        const NSUInteger ntg = (NSUInteger)((n_quads + tg - 1ull) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }
}

bm_status bm_gpu_qsim_apply_diag_f32_encode(bm_gpu_qsim *ctx, void *cb,
                                            void *psi_in_buf, size_t psi_in_off,
                                            void *psi_out_buf,
                                            size_t psi_out_off, void *diag_buf,
                                            size_t diag_off,
                                            const bm_qsim_diag_desc *desc)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == NULL || psi_in_buf == NULL ||
        psi_out_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_qsim_diag_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> diag_b = (__bridge id<MTLBuffer>)diag_buf;
        const uint64_t n_amps = 1ull << desc->n_qubits;
        const size_t bytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        if (!check_range(in_b, psi_in_off, bytes, 8u) ||
            !check_range(out_b, psi_out_off, bytes, 8u) ||
            bufs_partial_overlap(in_b, psi_in_off, out_b, psi_out_off, bytes)) {
            return BM_ERR_ARG;
        }
        if (desc->kind == BM_QSIM_DIAG_TABLE) {
            const size_t dbytes =
                (size_t)(1ull << desc->n_targets) * sizeof(bm_qsim_c32);
            if (!check_range(diag_b, diag_off, dbytes, 8u) ||
                bufs_overlap(out_b, psi_out_off, bytes, diag_b, diag_off,
                             dbytes)) {
                return BM_ERR_ARG;
            }
        } else if (desc->kind == BM_QSIM_DIAG_FULL) {
            if (!check_range(diag_b, diag_off, bytes, 8u) ||
                bufs_overlap(out_b, psi_out_off, bytes, diag_b, diag_off,
                             bytes)) {
                return BM_ERR_ARG;
            }
        }
        if (!check_tg_fit(lazy_cache_get(ctx)->apply_diag, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        gpu_qsim_diag_p p;
        memset(&p, 0, sizeof p);
        p.i_start = 0ull;
        p.i_count = n_amps;
        p.kind = (uint32_t)desc->kind;
        p.ctrl_mask = desc->ctrl_mask;
        p.n_targets = desc->n_targets;
        p.inplace = (in_b == out_b && psi_in_off == psi_out_off) ? 1u : 0u;
        p.cs = (float)cos((double)desc->phase);
        p.sn = (float)sin((double)desc->phase);
        for (uint32_t i = 0u; i < desc->n_targets; i++) {
            p.targets[i] = desc->targets[i];
        }
        [enc setComputePipelineState:lazy_cache_get(ctx)->apply_diag];
        [enc setBytes:&p length:sizeof p atIndex:0];
        [enc setBuffer:in_b offset:psi_in_off atIndex:1];
        [enc setBuffer:out_b offset:psi_out_off atIndex:2];
        [enc setBuffer:(diag_b != nil ? diag_b : lazy_cache_get(ctx)->ro_dummy)
                offset:(diag_b != nil ? diag_off : 0u)
               atIndex:3];
        const NSUInteger tg = n_amps < 256ull ? (NSUInteger)n_amps : 256u;
        const NSUInteger ntg = (NSUInteger)((n_amps + tg - 1ull) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }
}

static bm_status encode_circuit_with_scratch(
    bm_gpu_qsim *ctx, id<MTLCommandBuffer> mcb, BmQsimScratch *sc,
    id<MTLBuffer> in_b, size_t in_off, id<MTLBuffer> out_b, size_t out_off,
    const qsim_plan *plan, uint32_t n_qubits)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    qsim_gpu_cache *c = lazy_cache_get(ctx);
    if (!check_tg_fit(c->init_basis, 256u) ||
        !check_tg_fit(c->copy_f32, 256u) ||
        !check_tg_fit(c->block6_direct, 128u) ||
        !check_tg_fit(c->block6_coalesced, 128u) ||
        !check_tg_fit(c->block_small, 32u) ||
        !check_tg_fit(c->diag_batch, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    uint32_t tot_bg = 0u, tot_mats = 0u, tot_dops = 0u, tot_pmap = 0u;
    plan_gpu_sizes(plan, &tot_bg, &tot_mats, &tot_dops, &tot_pmap);
    const size_t bg_bytes =
        (size_t)(tot_bg > 0u ? tot_bg : 1u) * sizeof(gpu_qsim_blk_gate);
    const size_t mat_bytes =
        (size_t)(tot_mats > 0u ? tot_mats : 1u) * sizeof(bm_qsim_c32);
    const size_t dop_bytes =
        (size_t)(tot_dops > 0u ? tot_dops : 1u) * sizeof(gpu_qsim_diag_op);
    if (!ensure_sh(sc, ctx->dev, QSIM_SC_SH_GATES, bg_bytes) ||
        !ensure_sh(sc, ctx->dev, QSIM_SC_SH_MATS, mat_bytes) ||
        !ensure_sh(sc, ctx->dev, QSIM_SC_SH_DIAG, dop_bytes)) {
        return BM_ERR_MEMORY;
    }

    uint32_t *step_goffs = NULL;
    uint32_t *step_doffs = NULL;
    if (plan->n_steps > 0u) {
        step_goffs = (uint32_t *)malloc((size_t)plan->n_steps * sizeof(uint32_t));
        step_doffs = (uint32_t *)malloc((size_t)plan->n_steps * sizeof(uint32_t));
        if (step_goffs == NULL || step_doffs == NULL) {
            free(step_goffs);
            free(step_doffs);
            return BM_ERR_MEMORY;
        }
        plan_gpu_pack(plan, (gpu_qsim_blk_gate *)sc->_sh[QSIM_SC_SH_GATES].contents,
                      (bm_qsim_c32 *)sc->_sh[QSIM_SC_SH_MATS].contents,
                      (gpu_qsim_diag_op *)sc->_sh[QSIM_SC_SH_DIAG].contents,
                      NULL, step_goffs, step_doffs, NULL);
    }

    // All validation and allocation complete BEFORE opening compute encoder!
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) {
        free(step_goffs);
        free(step_doffs);
        return BM_ERR_METAL;
    }
    const uint64_t n_amps = 1ull << n_qubits;
    id<MTLBuffer> cur_in = in_b;
    size_t cur_in_off = in_off;
    if (cur_in == nil) {
        const uint32_t basis0 = 0u;
        [enc setComputePipelineState:c->init_basis];
        [enc setBuffer:out_b offset:out_off atIndex:0];
        [enc setBytes:&n_amps length:sizeof n_amps atIndex:1];
        [enc setBytes:&basis0 length:sizeof basis0 atIndex:2];
        const NSUInteger tg = n_amps < 256ull ? (NSUInteger)n_amps : 256u;
        const NSUInteger ntg = (NSUInteger)((n_amps + tg - 1ull) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        cur_in = out_b;
        cur_in_off = out_off;
    } else if (plan->n_steps == 0u &&
               !(cur_in == out_b && cur_in_off == out_off)) {
        [enc setComputePipelineState:c->copy_f32];
        [enc setBuffer:cur_in offset:cur_in_off atIndex:0];
        [enc setBuffer:out_b offset:out_off atIndex:1];
        [enc setBytes:&n_amps length:sizeof n_amps atIndex:2];
        const NSUInteger tg = n_amps < 256ull ? (NSUInteger)n_amps : 256u;
        const NSUInteger ntg = (NSUInteger)((n_amps + tg - 1ull) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }

    for (uint32_t s = 0u; s < plan->n_steps; s++) {
        const qsim_plan_step *step = &plan->steps[s];
        id<MTLBuffer> sb = (s == 0u) ? cur_in : out_b;
        const size_t soff = (s == 0u) ? cur_in_off : out_off;
        if (step->kind == QSIM_STEP_BLOCK) {
            const uint64_t n_blocks = 1ull << (n_qubits - step->k);
            encode_block_step(enc, c, sb, soff, out_b, out_off,
                              sc->_sh[QSIM_SC_SH_GATES],
                              sc->_sh[QSIM_SC_SH_MATS], step, step_goffs[s],
                              0ull, n_blocks);
        } else {
            encode_diag_batch_step(enc, c, sb, soff, out_b, out_off,
                                   sc->_sh[QSIM_SC_SH_DIAG], step_doffs[s],
                                   step->n_gates, 0ull, n_amps);
        }
    }
    [enc endEncoding];
    free(step_goffs);
    free(step_doffs);
    return BM_OK;
}

bm_status bm_gpu_qsim_run_circuit_f32_encode(
    bm_gpu_qsim *ctx, void *cb, void *psi_in_buf, size_t psi_in_off,
    void *psi_out_buf, size_t psi_out_off, const bm_qsim_gate *gates,
    const bm_qsim_circuit_params *params)
{
    if (ctx == NULL || cb == NULL || psi_out_buf == NULL) return BM_ERR_ARG;
    bm_status st = bm_qsim_circuit_check(gates, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)psi_out_buf;
        const uint64_t n_amps = 1ull << params->n_qubits;
        const size_t bytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        if (!check_range(out_b, psi_out_off, bytes, 8u)) return BM_ERR_ARG;
        if (in_b != nil) {
            if (!check_range(in_b, psi_in_off, bytes, 8u) ||
                bufs_partial_overlap(in_b, psi_in_off, out_b, psi_out_off,
                                     bytes)) {
                return BM_ERR_ARG;
            }
        }
        qsim_plan plan;
        st = bm_qsim_plan_build(
            gates, params->n_gates, params->n_qubits, params->max_block_qubits,
            (params->flags & BM_QSIM_CIRCUIT_NO_FUSE) != 0u, 0, &plan);
        if (st != BM_OK) return st;

        BmQsimScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) {
            bm_qsim_plan_free(&plan);
            return BM_ERR_METAL;
        }
        st = encode_circuit_with_scratch(ctx, mcb, sc, in_b, psi_in_off, out_b,
                                         psi_out_off, &plan, params->n_qubits);
        bm_qsim_plan_free(&plan);
        if (st == BM_OK) {
            const uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

static int cmp_gpu_pauli_xm(const void *a, const void *b)
{
    const uint32_t xa = ((const gpu_qsim_pauli_term *)a)->x_mask;
    const uint32_t xb = ((const gpu_qsim_pauli_term *)b)->x_mask;
    return (xa > xb) - (xa < xb);
}

static bm_status encode_pauli_with_scratch(
    bm_gpu_qsim *ctx, id<MTLCommandBuffer> mcb, BmQsimScratch *sc,
    id<MTLBuffer> psi_b, size_t psi_off, const bm_qsim_pauli_term *terms,
    id<MTLBuffer> exp_b, size_t exp_off, id<MTLBuffer> term_b, size_t term_off,
    id<MTLBuffer> sum_b, size_t sum_off, uint32_t n_qubits, uint32_t n_terms,
    uint64_t i_start, uint64_t i_end)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    qsim_gpu_cache *c = lazy_cache_get(ctx);
    if (!check_tg_fit(c->pauli_part, 256u) ||
        !check_tg_fit(c->pauli_high_xm, 256u) ||
        !check_tg_fit(c->pauli_reduce, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t span = i_end > i_start ? (i_end - i_start) : 0ull;
    const uint64_t n_tiles = (span + 255ull) / 256ull;
    const uint32_t ntg =
        n_tiles == 0ull
            ? 1u
            : (n_tiles < QSIM_PAU_MAX_NTG ? (uint32_t)n_tiles
                                          : QSIM_PAU_MAX_NTG);

    // Pre-group x_mask >= 256 terms on host when term_b == nil so every unique
    // high-stride x_mask runs 100% coalesced over N/2 active pairs!
    uint32_t n_local = n_terms;
    uint32_t n_hgroups = 0u;
    uint32_t h_ntg = 0u;
    gpu_qsim_pauli_term *packed_tmp = NULL;
    gpu_qsim_pauli_grp *grps_tmp = NULL;

    if (term_b == nil && n_terms > 0u) {
        packed_tmp = (gpu_qsim_pauli_term *)malloc(
            (size_t)n_terms * sizeof(gpu_qsim_pauli_term));
        grps_tmp = (gpu_qsim_pauli_grp *)malloc(
            (size_t)n_terms * sizeof(gpu_qsim_pauli_grp));
        if (packed_tmp == NULL || grps_tmp == NULL) {
            free(packed_tmp);
            free(grps_tmp);
            return BM_ERR_MEMORY;
        }
        uint32_t loc_c = 0u;
        uint32_t hi_c = 0u;
        for (uint32_t m = 0u; m < n_terms; m++) {
            gpu_qsim_pauli_term pt;
            pack_pauli_terms(&terms[m], 1u, &pt);
            if (pt.x_mask < 256u) {
                packed_tmp[loc_c++] = pt;
            } else {
                packed_tmp[n_terms - 1u - hi_c] = pt;
                hi_c++;
            }
        }
        n_local = loc_c;
        if (hi_c > 0u) {
            gpu_qsim_pauli_term *hptr = packed_tmp + n_local;
            qsort(hptr, hi_c, sizeof(gpu_qsim_pauli_term), cmp_gpu_pauli_xm);
            uint32_t i = 0u;
            while (i < hi_c) {
                const uint32_t xm = hptr[i].x_mask;
                uint32_t j = i + 1u;
                while (j < hi_c && hptr[j].x_mask == xm) j++;
                grps_tmp[n_hgroups].x_mask = xm;
                grps_tmp[n_hgroups].msb_bit =
                    31u - (uint32_t)__builtin_clz(xm);
                grps_tmp[n_hgroups].t_off = n_local + i;
                grps_tmp[n_hgroups].t_cnt = j - i;
                n_hgroups++;
                i = j;
            }
            const uint64_t max_pairs = (span + 1ull) >> 1;
            const uint64_t h_tiles = (max_pairs + 255ull) / 256ull;
            h_ntg = h_tiles == 0ull ? 1u
                                    : (h_tiles < 128ull ? (uint32_t)h_tiles
                                                        : 128u);
        }
    }

    size_t n_exp_parts = (size_t)ntg;
    if (n_hgroups > 0u) {
        size_t h_parts = 0u;
        if (mul_overflow_sz((size_t)n_hgroups, (size_t)h_ntg, &h_parts) ||
            n_exp_parts > SIZE_MAX - h_parts) {
            free(packed_tmp);
            free(grps_tmp);
            return BM_ERR_RANGE;
        }
        n_exp_parts += h_parts;
    }

    const size_t t_bytes = (size_t)n_terms * sizeof(gpu_qsim_pauli_term);
    const size_t grp_bytes = (size_t)(n_hgroups > 0u ? n_hgroups : 1u) *
                             sizeof(gpu_qsim_pauli_grp);
    size_t p_exp_bytes = 0u;
    if (mul_overflow_sz(n_exp_parts, sizeof(bm_qsim_c32), &p_exp_bytes)) {
        free(packed_tmp);
        free(grps_tmp);
        return BM_ERR_RANGE;
    }
    const size_t p_n2_bytes = (size_t)ntg * sizeof(bm_qsim_c32);
    size_t pt_bytes = 64u;
    if (term_b != nil) {
        size_t cnt = 0u;
        if (mul_overflow_sz((size_t)ntg, (size_t)n_terms, &cnt) ||
            mul_overflow_sz(cnt, sizeof(bm_qsim_c32), &pt_bytes)) {
            free(packed_tmp);
            free(grps_tmp);
            return BM_ERR_RANGE;
        }
    }
    if (!ensure_sh(sc, ctx->dev, QSIM_SC_SH_GATES, t_bytes) ||
        !ensure_sh(sc, ctx->dev, QSIM_SC_SH_DIAG, grp_bytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_0, p_exp_bytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_1, p_n2_bytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_2, pt_bytes)) {
        free(packed_tmp);
        free(grps_tmp);
        return BM_ERR_MEMORY;
    }
    if (packed_tmp != NULL) {
        memcpy(sc->_sh[QSIM_SC_SH_GATES].contents, packed_tmp, t_bytes);
        if (n_hgroups > 0u) {
            memcpy(sc->_sh[QSIM_SC_SH_DIAG].contents, grps_tmp,
                   (size_t)n_hgroups * sizeof(gpu_qsim_pauli_grp));
        }
        free(packed_tmp);
        free(grps_tmp);
    } else {
        pack_pauli_terms(
            terms, n_terms,
            (gpu_qsim_pauli_term *)sc->_sh[QSIM_SC_SH_GATES].contents);
    }
    (void)n_qubits;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    gpu_qsim_pauli_p pp = {i_start,
                           i_end,
                           term_b != nil ? n_terms : n_local,
                           ntg,
                           term_b != nil ? 1u : 0u,
                           sum_b != nil ? 1u : 0u,
                           (uint32_t)n_exp_parts,
                           h_ntg};
    [enc setComputePipelineState:c->pauli_part];
    [enc setBytes:&pp length:sizeof pp atIndex:0];
    [enc setBuffer:psi_b offset:psi_off atIndex:1];
    [enc setBuffer:sc->_sh[QSIM_SC_SH_GATES] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_0] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_1] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_2] offset:0u atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (term_b == nil && n_hgroups > 0u) {
        [enc setComputePipelineState:c->pauli_high_xm];
        [enc setBytes:&pp length:sizeof pp atIndex:0];
        [enc setBuffer:psi_b offset:psi_off atIndex:1];
        [enc setBuffer:sc->_sh[QSIM_SC_SH_GATES] offset:0u atIndex:2];
        [enc setBuffer:sc->_sh[QSIM_SC_SH_DIAG] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[QSIM_SC_PRIV_0] offset:0u atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(h_ntg, n_hgroups, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    gpu_qsim_pauli_p rpp = pp;
    rpp.n_terms = n_terms;
    [enc setComputePipelineState:c->pauli_reduce];
    [enc setBytes:&rpp length:sizeof rpp atIndex:0];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_0] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_1] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_2] offset:0u atIndex:3];
    [enc setBuffer:exp_b offset:exp_off atIndex:4];
    [enc setBuffer:(term_b != nil ? term_b : c->ro_dummy)
            offset:(term_b != nil ? term_off : 0u)
           atIndex:5];
    [enc setBuffer:(sum_b != nil ? sum_b : c->ro_dummy)
            offset:(sum_b != nil ? sum_off : 0u)
           atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_qsim_pauli_expect_f32_encode(
    bm_gpu_qsim *ctx, void *cb, void *psi_buf, size_t psi_off,
    const bm_qsim_pauli_term *terms, void *expect_buf, size_t expect_off,
    void *term_out_buf, size_t term_out_off, void *summary_buf,
    size_t summary_off, const bm_qsim_pauli_params *params)
{
    if (ctx == NULL || cb == NULL || psi_buf == NULL || expect_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_qsim_pauli_check(terms, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> psi_b = (__bridge id<MTLBuffer>)psi_buf;
        id<MTLBuffer> exp_b = (__bridge id<MTLBuffer>)expect_buf;
        id<MTLBuffer> term_b = (__bridge id<MTLBuffer>)term_out_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        const uint64_t n_amps = 1ull << params->n_qubits;
        const size_t pbytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        const size_t tbytes = (size_t)params->n_terms * sizeof(float);
        const size_t sbytes = BM_QSIM_SUMMARY_FLOATS * sizeof(float);
        if (!check_range(psi_b, psi_off, pbytes, 8u) ||
            !check_range(exp_b, expect_off, sizeof(float), 4u) ||
            bufs_overlap(exp_b, expect_off, sizeof(float), psi_b, psi_off,
                         pbytes)) {
            return BM_ERR_ARG;
        }
        if (term_b != nil) {
            if (!check_range(term_b, term_out_off, tbytes, 4u) ||
                bufs_overlap(term_b, term_out_off, tbytes, psi_b, psi_off,
                             pbytes) ||
                bufs_overlap(term_b, term_out_off, tbytes, exp_b, expect_off,
                             sizeof(float))) {
                return BM_ERR_ARG;
            }
        }
        if (sum_b != nil) {
            if (!check_range(sum_b, summary_off, sbytes, 4u) ||
                bufs_overlap(sum_b, summary_off, sbytes, psi_b, psi_off,
                             pbytes) ||
                bufs_overlap(sum_b, summary_off, sbytes, exp_b, expect_off,
                             sizeof(float)) ||
                (term_b != nil &&
                 bufs_overlap(sum_b, summary_off, sbytes, term_b, term_out_off,
                              tbytes))) {
                return BM_ERR_ARG;
            }
        }
        BmQsimScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_pauli_with_scratch(
            ctx, mcb, sc, psi_b, psi_off, terms, exp_b, expect_off, term_b,
            term_out_off, sum_b, summary_off, params->n_qubits, params->n_terms,
            0ull, n_amps);
        if (st == BM_OK) {
            const uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

static bm_status encode_born_with_scratch(
    bm_gpu_qsim *ctx, id<MTLCommandBuffer> mcb, BmQsimScratch *sc,
    id<MTLBuffer> psi_b, size_t psi_off, id<MTLBuffer> shots_b,
    size_t shots_off, id<MTLBuffer> sum_b, size_t sum_off,
    const bm_qsim_sample_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    qsim_gpu_cache *c = lazy_cache_get(ctx);
    if (!check_tg_fit(c->zero_u32, 32u) ||
        !check_tg_fit(c->born_blocks, 256u) ||
        !check_tg_fit(c->born_scan_chunk, 256u) ||
        !check_tg_fit(c->born_scan_add, 256u) ||
        !check_tg_fit(c->born_set_total, 32u) ||
        !check_tg_fit(c->born_shots, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t n_amps = 1ull << params->n_qubits;
    const uint64_t n_blocks =
        (n_amps + QSIM_BORN_BLOCK_SIZE - 1ull) / QSIM_BORN_BLOCK_SIZE;
    const uint64_t n_l1 = (n_blocks + QSIM_BORN_SCAN_CHUNK - 1ull) /
                          QSIM_BORN_SCAN_CHUNK;
    const uint64_t n_l2 = (n_l1 + QSIM_BORN_SCAN_CHUNK - 1ull) /
                          QSIM_BORN_SCAN_CHUNK;

    const size_t b_bytes = (size_t)(n_blocks + 1ull) * sizeof(bm_qsim_c32);
    const size_t l1_bytes = (size_t)(n_l1 > 0ull ? n_l1 : 1ull) * sizeof(bm_qsim_c32);
    const size_t l2_bytes = (size_t)(n_l2 > 0ull ? n_l2 : 1ull) * sizeof(bm_qsim_c32);
    if (!ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_0, b_bytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_1, b_bytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_2, l1_bytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_3, l1_bytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_4, 64u) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_5, l2_bytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_6, l2_bytes)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    const uint32_t one = 1u;
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_4] offset:0u atIndex:0];
    [enc setBytes:&one length:sizeof one atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    gpu_qsim_born_p bp;
    memset(&bp, 0, sizeof bp);
    bp.n_amps = n_amps;
    bp.n_blocks = n_blocks;
    bp.b_start = 0ull;
    bp.b_count = n_blocks;
    bp.s_start = 0u;
    bp.s_count = params->n_shots;
    bp.seed_lo = (uint32_t)(params->seed & 0xFFFFFFFFull);
    bp.seed_hi = (uint32_t)(params->seed >> 32);
    bp.want_summary = sum_b != nil ? 1u : 0u;

    [enc setComputePipelineState:c->born_blocks];
    [enc setBytes:&bp length:sizeof bp atIndex:0];
    [enc setBuffer:psi_b offset:psi_off atIndex:1];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_0] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_4] offset:0u atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_blocks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // Hierarchical 48-bit TwoSum exclusive scan of block_sums -> block_cdf.
    id<MTLBuffer> top_sum_buf = sc->_priv[QSIM_SC_PRIV_2];
    [enc setComputePipelineState:c->born_scan_chunk];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_1] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_2] offset:0u atIndex:2];
    [enc setBytes:&n_blocks length:sizeof n_blocks atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_l1, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (n_l1 > 1ull) {
        [enc setComputePipelineState:c->born_scan_chunk];
        [enc setBuffer:sc->_priv[QSIM_SC_PRIV_2] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[QSIM_SC_PRIV_3] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[QSIM_SC_PRIV_5] offset:0u atIndex:2];
        [enc setBytes:&n_l1 length:sizeof n_l1 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_l2, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        top_sum_buf = sc->_priv[QSIM_SC_PRIV_5];

        if (n_l2 > 1ull) {
            [enc setComputePipelineState:c->born_scan_chunk];
            [enc setBuffer:sc->_priv[QSIM_SC_PRIV_5] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[QSIM_SC_PRIV_6] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[QSIM_SC_PRIV_2] offset:0u atIndex:2];
            [enc setBytes:&n_l2 length:sizeof n_l2 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            top_sum_buf = sc->_priv[QSIM_SC_PRIV_2];

            [enc setComputePipelineState:c->born_scan_add];
            [enc setBuffer:sc->_priv[QSIM_SC_PRIV_3] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[QSIM_SC_PRIV_6] offset:0u atIndex:1];
            [enc setBytes:&n_l1 length:sizeof n_l1 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_l2, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        [enc setComputePipelineState:c->born_scan_add];
        [enc setBuffer:sc->_priv[QSIM_SC_PRIV_1] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[QSIM_SC_PRIV_3] offset:0u atIndex:1];
        [enc setBytes:&n_blocks length:sizeof n_blocks atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_l1, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc setComputePipelineState:c->born_set_total];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_1] offset:0u atIndex:0];
    [enc setBuffer:top_sum_buf offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_4] offset:0u atIndex:2];
    [enc setBuffer:(sum_b != nil ? sum_b : c->ro_dummy)
            offset:(sum_b != nil ? sum_off : 0u)
           atIndex:3];
    [enc setBytes:&bp length:sizeof bp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    [enc setComputePipelineState:c->born_shots];
    [enc setBytes:&bp length:sizeof bp atIndex:0];
    [enc setBuffer:psi_b offset:psi_off atIndex:1];
    [enc setBuffer:sc->_priv[QSIM_SC_PRIV_1] offset:0u atIndex:2];
    [enc setBuffer:shots_b offset:shots_off atIndex:3];
    const NSUInteger stg =
        params->n_shots < 256u ? (NSUInteger)params->n_shots : 256u;
    const NSUInteger sntg =
        (NSUInteger)((params->n_shots + (uint32_t)stg - 1u) / (uint32_t)stg);
    [enc dispatchThreadgroups:MTLSizeMake(sntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(stg, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_qsim_sample_shots_f32_encode(
    bm_gpu_qsim *ctx, void *cb, void *psi_buf, size_t psi_off, void *shots_buf,
    size_t shots_off, void *summary_buf, size_t summary_off,
    const bm_qsim_sample_params *params)
{
    if (ctx == NULL || cb == NULL || psi_buf == NULL || shots_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_qsim_sample_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> psi_b = (__bridge id<MTLBuffer>)psi_buf;
        id<MTLBuffer> shots_b = (__bridge id<MTLBuffer>)shots_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        const uint64_t n_amps = 1ull << params->n_qubits;
        const size_t pbytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        const size_t shbytes = (size_t)params->n_shots * sizeof(uint32_t);
        const size_t sbytes = BM_QSIM_SUMMARY_FLOATS * sizeof(float);
        if (!check_range(psi_b, psi_off, pbytes, 8u) ||
            !check_range(shots_b, shots_off, shbytes, 4u) ||
            bufs_overlap(shots_b, shots_off, shbytes, psi_b, psi_off, pbytes)) {
            return BM_ERR_ARG;
        }
        if (sum_b != nil) {
            if (!check_range(sum_b, summary_off, sbytes, 4u) ||
                bufs_overlap(sum_b, summary_off, sbytes, psi_b, psi_off,
                             pbytes) ||
                bufs_overlap(sum_b, summary_off, sbytes, shots_b, shots_off,
                             shbytes)) {
                return BM_ERR_ARG;
            }
        }
        BmQsimScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_born_with_scratch(ctx, mcb, sc, psi_b, psi_off, shots_b,
                                      shots_off, sum_b, summary_off, params);
        if (st == BM_OK) {
            const uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

static bm_status encode_adjoint_with_scratch(
    bm_gpu_qsim *ctx, id<MTLCommandBuffer> mcb, BmQsimScratch *sc,
    id<MTLBuffer> psi_in_b, size_t psi_in_off, id<MTLBuffer> psi_out_b,
    size_t psi_out_off, const bm_qsim_gate *gates,
    const bm_qsim_pauli_term *terms, id<MTLBuffer> exp_b, size_t exp_off,
    id<MTLBuffer> grad_b, size_t grad_off, id<MTLBuffer> sum_b, size_t sum_off,
    const bm_qsim_adjoint_params *params, uint32_t *fwd_blk_out,
    uint32_t *bwd_blk_out)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    qsim_gpu_cache *c = lazy_cache_get(ctx);
    if (!check_tg_fit(c->zero_f32, 256u) ||
        !check_tg_fit(c->init_basis, 256u) ||
        !check_tg_fit(c->copy_f32, 256u) ||
        !check_tg_fit(c->block6_direct, 128u) ||
        !check_tg_fit(c->block6_coalesced, 128u) ||
        !check_tg_fit(c->block_small, 32u) ||
        !check_tg_fit(c->diag_batch, 256u) ||
        !check_tg_fit(c->apply_ham, 256u) ||
        !check_tg_fit(c->ham_reduce_e, 32u) ||
        !check_tg_fit(c->adj_block6, 128u) ||
        !check_tg_fit(c->adj_block6_coalesced, 128u) ||
        !check_tg_fit(c->adj_block_small, 32u) ||
        !check_tg_fit(c->adj_mcphase, 256u) ||
        !check_tg_fit(c->adj_accum_grad, 32u) ||
        !check_tg_fit(c->adj_finalize, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    const int no_fuse = (params->flags & BM_QSIM_CIRCUIT_NO_FUSE) != 0u;
    qsim_plan fwd_plan, bwd_plan;
    bm_status st = bm_qsim_plan_build(gates, params->n_gates, params->n_qubits,
                                      params->max_block_qubits, no_fuse, 0,
                                      &fwd_plan);
    if (st != BM_OK) return st;
    st = bm_qsim_plan_build(gates, params->n_gates, params->n_qubits,
                            params->max_block_qubits, no_fuse, 1, &bwd_plan);
    if (st != BM_OK) {
        bm_qsim_plan_free(&fwd_plan);
        return st;
    }

    uint32_t f_bg = 0u, f_mat = 0u, f_dop = 0u, f_pm = 0u;
    uint32_t b_bg = 0u, b_mat = 0u, b_dop = 0u, b_pm = 0u;
    plan_gpu_sizes(&fwd_plan, &f_bg, &f_mat, &f_dop, &f_pm);
    plan_gpu_sizes(&bwd_plan, &b_bg, &b_mat, &b_dop, &b_pm);

    const uint64_t n_amps = 1ull << params->n_qubits;
    const size_t pbytes = (size_t)n_amps * sizeof(bm_qsim_c32);
    const size_t tot_bg_bytes =
        (size_t)(f_bg + b_bg > 0u ? f_bg + b_bg : 1u) *
        sizeof(gpu_qsim_blk_gate);
    const size_t tot_mat_bytes =
        (size_t)(f_mat + b_mat > 0u ? f_mat + b_mat : 1u) * sizeof(bm_qsim_c32);
    const size_t tot_dop_bytes =
        (size_t)(f_dop > 0u ? f_dop : 1u) * sizeof(gpu_qsim_diag_op);
    const size_t tot_pm_bytes =
        (size_t)(b_pm > 0u ? b_pm : 1u) * sizeof(uint32_t);
    const size_t pterms_bytes =
        (size_t)params->n_terms * sizeof(gpu_qsim_pauli_term);

    const uint64_t n_tiles = (n_amps + 255ull) / 256ull;
    const uint32_t h_ntg =
        n_tiles < QSIM_PAU_MAX_NTG ? (uint32_t)n_tiles : QSIM_PAU_MAX_NTG;
    // Size grad_parts to max(h_ntg, QSIM_ADJ_MAX_NTG * QSIM_ADJ_MAX_BLK_PARAMS)!
    const size_t gp_bytes = (size_t)QSIM_ADJ_MAX_NTG *
                            QSIM_ADJ_MAX_BLK_PARAMS * sizeof(bm_qsim_c32);
    const size_t gdd_bytes = (size_t)params->n_params * sizeof(bm_qsim_c32);
    const size_t sh_diag_need =
        (tot_dop_bytes + 255u) + (tot_pm_bytes + 255u) + pterms_bytes;

    if (!ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_0, pbytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_1, pbytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_2, gp_bytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_3, gdd_bytes) ||
        !ensure_priv(sc, ctx->dev, QSIM_SC_PRIV_4, 64u) ||
        !ensure_sh(sc, ctx->dev, QSIM_SC_SH_GATES, tot_bg_bytes) ||
        !ensure_sh(sc, ctx->dev, QSIM_SC_SH_MATS, tot_mat_bytes) ||
        !ensure_sh(sc, ctx->dev, QSIM_SC_SH_DIAG, sh_diag_need)) {
        bm_qsim_plan_free(&fwd_plan);
        bm_qsim_plan_free(&bwd_plan);
        return BM_ERR_MEMORY;
    }

    const size_t dop_off_b = 0u;
    const size_t pm_off_b = (tot_dop_bytes + 255u) & ~(size_t)255u;
    const size_t pt_off_b = (pm_off_b + tot_pm_bytes + 255u) & ~(size_t)255u;

    uint32_t *f_go = NULL, *f_do = NULL, *b_go = NULL, *b_po = NULL;
    if (fwd_plan.n_steps > 0u) {
        f_go = (uint32_t *)malloc((size_t)fwd_plan.n_steps * sizeof(uint32_t));
        f_do = (uint32_t *)malloc((size_t)fwd_plan.n_steps * sizeof(uint32_t));
    }
    if (bwd_plan.n_steps > 0u) {
        b_go = (uint32_t *)malloc((size_t)bwd_plan.n_steps * sizeof(uint32_t));
        b_po = (uint32_t *)malloc((size_t)bwd_plan.n_steps * sizeof(uint32_t));
    }
    if ((fwd_plan.n_steps > 0u && (f_go == NULL || f_do == NULL)) ||
        (bwd_plan.n_steps > 0u && (b_go == NULL || b_po == NULL))) {
        free(f_go);
        free(f_do);
        free(b_go);
        free(b_po);
        bm_qsim_plan_free(&fwd_plan);
        bm_qsim_plan_free(&bwd_plan);
        return BM_ERR_MEMORY;
    }

    gpu_qsim_blk_gate *bg_base =
        (gpu_qsim_blk_gate *)sc->_sh[QSIM_SC_SH_GATES].contents;
    bm_qsim_c32 *mat_base = (bm_qsim_c32 *)sc->_sh[QSIM_SC_SH_MATS].contents;
    uint8_t *diag_raw = (uint8_t *)sc->_sh[QSIM_SC_SH_DIAG].contents;

    plan_gpu_pack(&fwd_plan, bg_base, mat_base,
                  (gpu_qsim_diag_op *)(diag_raw + dop_off_b), NULL, f_go, f_do,
                  NULL);
    plan_gpu_pack(&bwd_plan, bg_base + f_bg, mat_base + f_mat, NULL,
                  (uint32_t *)(diag_raw + pm_off_b), b_go, NULL, b_po);
    for (uint32_t g = 0u; g < b_bg; g++) {
        bg_base[f_bg + g].mat_off += f_mat;
        if (bg_base[f_bg + g].has_param) bg_base[f_bg + g].dmat_off += f_mat;
    }
    pack_pauli_terms(terms, params->n_terms,
                     (gpu_qsim_pauli_term *)(diag_raw + pt_off_b));

    // All validation, packing & allocations completed BEFORE opening encoder!
    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
    if (enc == nil) {
        free(f_go);
        free(f_do);
        free(b_go);
        free(b_po);
        bm_qsim_plan_free(&fwd_plan);
        bm_qsim_plan_free(&bwd_plan);
        return BM_ERR_METAL;
    }

    id<MTLBuffer> psi_w = sc->_priv[QSIM_SC_PRIV_0];
    id<MTLBuffer> lam_w = sc->_priv[QSIM_SC_PRIV_1];
    id<MTLBuffer> gparts = sc->_priv[QSIM_SC_PRIV_2];
    id<MTLBuffer> gdd = sc->_priv[QSIM_SC_PRIV_3];
    id<MTLBuffer> exp_tmp = sc->_priv[QSIM_SC_PRIV_4];

    // Zero grad_dd[n_params] (2*n_params floats).
    const uint32_t gdd_f = params->n_params * 2u;
    [enc setComputePipelineState:c->zero_f32];
    [enc setBuffer:gdd offset:0u atIndex:0];
    [enc setBytes:&gdd_f length:sizeof gdd_f atIndex:1];
    const NSUInteger ztg = gdd_f < 256u ? (NSUInteger)gdd_f : 256u;
    [enc dispatchThreadgroups:MTLSizeMake((gdd_f + ztg - 1u) / ztg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ztg, 1u, 1u)];

    // 1. Forward pass into psi_w.
    id<MTLBuffer> cur_in = psi_in_b;
    size_t cur_in_off = psi_in_off;
    if (cur_in == nil) {
        const uint32_t b0 = 0u;
        [enc setComputePipelineState:c->init_basis];
        [enc setBuffer:psi_w offset:0u atIndex:0];
        [enc setBytes:&n_amps length:sizeof n_amps atIndex:1];
        [enc setBytes:&b0 length:sizeof b0 atIndex:2];
        const NSUInteger tg = n_amps < 256ull ? (NSUInteger)n_amps : 256u;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_amps + tg - 1ull) / tg), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        cur_in = psi_w;
        cur_in_off = 0u;
    } else if (fwd_plan.n_steps == 0u) {
        [enc setComputePipelineState:c->copy_f32];
        [enc setBuffer:cur_in offset:cur_in_off atIndex:0];
        [enc setBuffer:psi_w offset:0u atIndex:1];
        [enc setBytes:&n_amps length:sizeof n_amps atIndex:2];
        const NSUInteger tg = n_amps < 256ull ? (NSUInteger)n_amps : 256u;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_amps + tg - 1ull) / tg), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }
    for (uint32_t s = 0u; s < fwd_plan.n_steps; s++) {
        const qsim_plan_step *step = &fwd_plan.steps[s];
        id<MTLBuffer> sb = (s == 0u) ? cur_in : psi_w;
        const size_t soff = (s == 0u) ? cur_in_off : 0u;
        if (step->kind == QSIM_STEP_BLOCK) {
            const uint64_t nb = 1ull << (params->n_qubits - step->k);
            encode_block_step(enc, c, sb, soff, psi_w, 0u,
                              sc->_sh[QSIM_SC_SH_GATES],
                              sc->_sh[QSIM_SC_SH_MATS], step, f_go[s], 0ull,
                              nb);
        } else {
            encode_diag_batch_step(enc, c, sb, soff, psi_w, 0u,
                                   sc->_sh[QSIM_SC_SH_DIAG], f_do[s],
                                   step->n_gates, 0ull, n_amps);
        }
    }
    if (psi_out_b != nil) {
        [enc setComputePipelineState:c->copy_f32];
        [enc setBuffer:psi_w offset:0u atIndex:0];
        [enc setBuffer:psi_out_b offset:psi_out_off atIndex:1];
        [enc setBytes:&n_amps length:sizeof n_amps atIndex:2];
        const NSUInteger tg = n_amps < 256ull ? (NSUInteger)n_amps : 256u;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_amps + tg - 1ull) / tg), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }

    // 2. |lam_w> = H |psi_w> and E = Re(<psi_w | lam_w>).
    gpu_qsim_pauli_p hp = {0ull, n_amps, params->n_terms, h_ntg, 0u, 0u, h_ntg, 0u};
    [enc setComputePipelineState:c->apply_ham];
    [enc setBytes:&hp length:sizeof hp atIndex:0];
    [enc setBuffer:psi_w offset:0u atIndex:1];
    [enc setBuffer:sc->_sh[QSIM_SC_SH_DIAG] offset:pt_off_b atIndex:2];
    [enc setBuffer:lam_w offset:0u atIndex:3];
    [enc setBuffer:gparts offset:0u atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(h_ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:c->ham_reduce_e];
    [enc setBuffer:gparts offset:0u atIndex:0];
    [enc setBuffer:exp_tmp offset:0u atIndex:1];
    [enc setBytes:&h_ntg length:sizeof h_ntg atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    // 3. Fused backward adjoint sweep over reversed DAG blocks.
    for (uint32_t s = 0u; s < bwd_plan.n_steps; s++) {
        const qsim_plan_step *step = &bwd_plan.steps[s];
        if (step->kind == QSIM_STEP_BLOCK) {
            const uint64_t nb = 1ull << (params->n_qubits - step->k);
            gpu_qsim_blk_p bp;
            memset(&bp, 0, sizeof bp);
            bp.b_start = 0ull;
            bp.b_count = nb;
            bp.k = step->k;
            bp.n_gates = step->n_gates;
            bp.gate_off = f_bg + b_go[s];
            bp.blk_n_params = step->blk_n_params;
            for (uint32_t i = 0u; i < step->k; i++) bp.qubits[i] = step->qubits[i];

            uint32_t ntg;
            if (step->k == 6u && step->qubits[0] >= 3u && nb >= 8ull &&
                (nb & 7ull) == 0ull) {
                const uint64_t ngrp = nb >> 3;
                ntg = ngrp < QSIM_ADJ_MAX_NTG ? (uint32_t)ngrp
                                              : QSIM_ADJ_MAX_NTG;
                bp.ntg = ntg;
                [enc setComputePipelineState:c->adj_block6_coalesced];
                [enc setBytes:&bp length:sizeof bp atIndex:0];
                [enc setBuffer:psi_w offset:0u atIndex:1];
                [enc setBuffer:lam_w offset:0u atIndex:2];
                [enc setBuffer:sc->_sh[QSIM_SC_SH_GATES] offset:0u atIndex:3];
                [enc setBuffer:sc->_sh[QSIM_SC_SH_MATS] offset:0u atIndex:4];
                [enc setBuffer:gparts offset:0u atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else if (step->k == 6u) {
                const uint64_t need_tg = (nb + 3ull) / 4ull;
                ntg = need_tg < QSIM_ADJ_MAX_NTG ? (uint32_t)need_tg
                                                 : QSIM_ADJ_MAX_NTG;
                bp.ntg = ntg;
                [enc setComputePipelineState:c->adj_block6];
                [enc setBytes:&bp length:sizeof bp atIndex:0];
                [enc setBuffer:psi_w offset:0u atIndex:1];
                [enc setBuffer:lam_w offset:0u atIndex:2];
                [enc setBuffer:sc->_sh[QSIM_SC_SH_GATES] offset:0u atIndex:3];
                [enc setBuffer:sc->_sh[QSIM_SC_SH_MATS] offset:0u atIndex:4];
                [enc setBuffer:gparts offset:0u atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                ntg = nb < QSIM_ADJ_MAX_NTG ? (uint32_t)nb : QSIM_ADJ_MAX_NTG;
                bp.ntg = ntg;
                [enc setComputePipelineState:c->adj_block_small];
                [enc setBytes:&bp length:sizeof bp atIndex:0];
                [enc setBuffer:psi_w offset:0u atIndex:1];
                [enc setBuffer:lam_w offset:0u atIndex:2];
                [enc setBuffer:sc->_sh[QSIM_SC_SH_GATES] offset:0u atIndex:3];
                [enc setBuffer:sc->_sh[QSIM_SC_SH_MATS] offset:0u atIndex:4];
                [enc setBuffer:gparts offset:0u atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            }
            if (step->blk_n_params > 0u) {
                uint32_t np_ntg[2] = {step->blk_n_params, ntg};
                [enc setComputePipelineState:c->adj_accum_grad];
                [enc setBuffer:gparts offset:0u atIndex:0];
                [enc setBuffer:sc->_sh[QSIM_SC_SH_DIAG]
                        offset:pm_off_b + (size_t)b_po[s] * sizeof(uint32_t)
                       atIndex:1];
                [enc setBuffer:gdd offset:0u atIndex:2];
                [enc setBytes:np_ntg length:sizeof np_ntg atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            }
        } else if (step->kind == QSIM_STEP_MCPHASE_ADJ) {
            const uint32_t ntg =
                n_tiles < QSIM_ADJ_MAX_NTG ? (uint32_t)n_tiles : QSIM_ADJ_MAX_NTG;
            gpu_qsim_mcadj_p mp;
            mp.n_amps = n_amps;
            mp.mask = step->mc_mask;
            mp.has_param = step->mc_param_idx >= 0 ? 1u : 0u;
            mp.cs = (float)cos(-(double)step->mc_theta);
            mp.sn = (float)sin(-(double)step->mc_theta);
            mp.ntg = ntg;
            mp.global_pidx =
                step->mc_param_idx >= 0 ? (uint32_t)step->mc_param_idx : 0u;
            [enc setComputePipelineState:c->adj_mcphase];
            [enc setBytes:&mp length:sizeof mp atIndex:0];
            [enc setBuffer:psi_w offset:0u atIndex:1];
            [enc setBuffer:lam_w offset:0u atIndex:2];
            [enc setBuffer:gparts offset:0u atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            if (step->mc_param_idx >= 0) {
                uint32_t np_ntg[2] = {1u, ntg};
                [enc setComputePipelineState:c->adj_accum_grad];
                [enc setBuffer:gparts offset:0u atIndex:0];
                [enc setBuffer:sc->_sh[QSIM_SC_SH_DIAG]
                        offset:pm_off_b + (size_t)b_po[s] * sizeof(uint32_t)
                       atIndex:1];
                [enc setBuffer:gdd offset:0u atIndex:2];
                [enc setBytes:np_ntg length:sizeof np_ntg atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            }
        }
    }

    // 4. Finalize grad_out, optional expect_out, optional summary_out.
    uint32_t cfg[4] = {params->n_params, exp_b != nil ? 1u : 0u,
                       sum_b != nil ? 1u : 0u, 0u};
    [enc setComputePipelineState:c->adj_finalize];
    [enc setBuffer:gdd offset:0u atIndex:0];
    [enc setBuffer:exp_tmp offset:0u atIndex:1];
    [enc setBuffer:grad_b offset:grad_off atIndex:2];
    [enc setBuffer:(exp_b != nil ? exp_b : c->ro_dummy)
            offset:(exp_b != nil ? exp_off : 0u)
           atIndex:3];
    [enc setBuffer:(sum_b != nil ? sum_b : c->ro_dummy)
            offset:(sum_b != nil ? sum_off : 0u)
           atIndex:4];
    [enc setBytes:cfg length:sizeof cfg atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    [enc endEncoding];

    if (fwd_blk_out) *fwd_blk_out = fwd_plan.n_steps;
    if (bwd_blk_out) *bwd_blk_out = bwd_plan.n_steps;
    free(f_go);
    free(f_do);
    free(b_go);
    free(b_po);
    bm_qsim_plan_free(&fwd_plan);
    bm_qsim_plan_free(&bwd_plan);
    return BM_OK;
}

bm_status bm_gpu_qsim_adjoint_grad_f32_encode(
    bm_gpu_qsim *ctx, void *cb, void *psi_in_buf, size_t psi_in_off,
    void *psi_out_buf, size_t psi_out_off, const bm_qsim_gate *gates,
    const bm_qsim_pauli_term *terms, void *expect_buf, size_t expect_off,
    void *grad_buf, size_t grad_off, void *summary_buf, size_t summary_off,
    const bm_qsim_adjoint_params *params)
{
    if (ctx == NULL || cb == NULL || grad_buf == NULL) return BM_ERR_ARG;
    bm_status st = bm_qsim_adjoint_params_check(gates, terms, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> exp_b = (__bridge id<MTLBuffer>)expect_buf;
        id<MTLBuffer> grad_b = (__bridge id<MTLBuffer>)grad_buf;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary_buf;
        const uint64_t n_amps = 1ull << params->n_qubits;
        const size_t pbytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        const size_t gbytes = (size_t)params->n_params * sizeof(float);
        const size_t sbytes = BM_QSIM_SUMMARY_FLOATS * sizeof(float);

        if (!check_range(grad_b, grad_off, gbytes, 4u)) return BM_ERR_ARG;
        if (in_b != nil && !check_range(in_b, psi_in_off, pbytes, 8u)) {
            return BM_ERR_ARG;
        }
        if (out_b != nil && !check_range(out_b, psi_out_off, pbytes, 8u)) {
            return BM_ERR_ARG;
        }
        if (in_b != nil && out_b != nil &&
            bufs_partial_overlap(in_b, psi_in_off, out_b, psi_out_off, pbytes)) {
            return BM_ERR_ARG;
        }
        if (exp_b != nil && !check_range(exp_b, expect_off, sizeof(float), 4u)) {
            return BM_ERR_ARG;
        }
        if (sum_b != nil && !check_range(sum_b, summary_off, sbytes, 4u)) {
            return BM_ERR_ARG;
        }
        // Full M x M output-output and M x N output-input overlap checks.
        if (bufs_overlap(grad_b, grad_off, gbytes, in_b, psi_in_off, pbytes) ||
            bufs_overlap(grad_b, grad_off, gbytes, out_b, psi_out_off, pbytes) ||
            bufs_overlap(grad_b, grad_off, gbytes, exp_b, expect_off, sizeof(float)) ||
            bufs_overlap(grad_b, grad_off, gbytes, sum_b, summary_off, sbytes)) {
            return BM_ERR_ARG;
        }
        if (exp_b != nil &&
            (bufs_overlap(exp_b, expect_off, sizeof(float), in_b, psi_in_off, pbytes) ||
             bufs_overlap(exp_b, expect_off, sizeof(float), out_b, psi_out_off, pbytes) ||
             bufs_overlap(exp_b, expect_off, sizeof(float), sum_b, summary_off, sbytes))) {
            return BM_ERR_ARG;
        }
        if (sum_b != nil &&
            (bufs_overlap(sum_b, summary_off, sbytes, in_b, psi_in_off, pbytes) ||
             bufs_overlap(sum_b, summary_off, sbytes, out_b, psi_out_off, pbytes))) {
            return BM_ERR_ARG;
        }

        BmQsimScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_adjoint_with_scratch(
            ctx, mcb, sc, in_b, psi_in_off, out_b, psi_out_off, gates, terms,
            exp_b, expect_off, grad_b, grad_off, sum_b, summary_off, params,
            NULL, NULL);
        if (st == BM_OK) {
            const uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [mcb encodeSignalEvent:sc.doneEvent value:sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Synchronous & Whole-Machine (BM_QSIM_HETERO) Public Metal APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_qsim_apply_1q_f32(bm_gpu_qsim *ctx, void *psi_in_buf,
                                   void *psi_out_buf, uint32_t n_qubits,
                                   uint32_t q, const bm_qsim_c32 u[4],
                                   uint32_t threads)
{
    if (ctx == NULL || psi_in_buf == NULL || psi_out_buf == NULL || u == NULL ||
        n_qubits == 0u || n_qubits > BM_QSIM_MAX_QUBITS || q >= n_qubits ||
        threads > BM_QSIM_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    bm_status st = check_u_c32(u, 4u);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)psi_out_buf;
        const uint64_t n_amps = 1ull << n_qubits;
        const size_t bytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        if (!check_range(in_b, 0u, bytes, 8u) ||
            !check_range(out_b, 0u, bytes, 8u)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(in_b) || is_private_buf(out_b);
        const bm_qsim_mode eff = resolve_mode(ctx, any_priv, n_qubits);
        if ((eff == BM_QSIM_CPU || eff == BM_QSIM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_QSIM_CPU) {
            return bm_cpu_qsim_apply_1q_f32((const bm_qsim_c32 *)in_b.contents,
                                            (bm_qsim_c32 *)out_b.contents,
                                            n_qubits, q, u, threads);
        }
        if (!check_tg_fit(lazy_cache_get(ctx)->apply_1q, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }

        const uint64_t n_pairs = 1ull << (n_qubits - 1u);
        const uint64_t align = 1ull << (q < 4u ? 3u : 4u);
        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_QSIM_HETERO &&
            (ctx->user_split_frac > 0.0f || n_qubits >= QSIM_HETERO_MIN_QUBITS) &&
            n_pairs >= 2ull * align) {
            const uint64_t key = shape_key_qsim(1u, n_qubits, q, 0u);
            const double frac = hetero_choose_frac(ctx, QSIM_OP_GATE, key,
                                                   (double)n_pairs, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_qsim_apply_1q_f32(
                    (const bm_qsim_c32 *)in_b.contents,
                    (bm_qsim_c32 *)out_b.contents, n_qubits, q, u, threads);
            }
            const uint64_t g_pairs =
                compute_aligned_gpu_count(n_pairs, align, frac);
            const int cal_w = want_hetero_cal_wait(ctx, QSIM_OP_GATE, key);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            gpu_qsim_1q_p p;
            memset(&p, 0, sizeof p);
            p.p_start = 0ull;
            p.p_count = g_pairs;
            p.q = q;
            for (uint32_t i = 0u; i < 4u; i++) {
                p.u[2u * i] = u[i].re;
                p.u[2u * i + 1u] = u[i].im;
            }
            [enc setComputePipelineState:lazy_cache_get(ctx)->apply_1q];
            [enc setBytes:&p length:sizeof p atIndex:0];
            [enc setBuffer:in_b offset:0u atIndex:1];
            [enc setBuffer:out_b offset:0u atIndex:2];
            const NSUInteger tg = g_pairs < 256ull ? (NSUInteger)g_pairs : 256u;
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((g_pairs + tg - 1ull) / tg), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
            [enc endEncoding];

            const uint64_t t_sub = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!cal_w) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];
            const uint64_t t_c0 = bm_cpu_now_ns();
            st = bm_cpu_qsim_apply_1q_range((const bm_qsim_c32 *)in_b.contents,
                                            (bm_qsim_c32 *)out_b.contents,
                                            n_qubits, q, u, g_pairs, n_pairs,
                                            threads);
            const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
            if (cal_w) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    st = BM_ERR_GPU;
                } else {
                    const uint64_t wall = bm_cpu_now_ns() - t_sub;
                    const double gdur =
                        (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0)
                            ? (cb.GPUEndTime - cb.GPUStartTime) * 1e9
                            : (double)wall;
                    const uint64_t gns = gdur > 1.0 ? (uint64_t)gdur : 1ull;
                    const uint64_t lns =
                        measure_gpu_launch_ns(cb, wall, gns, cpu_ns);
                    hetero_record(ctx, QSIM_OP_GATE, key, (double)g_pairs,
                                  (double)(n_pairs - g_pairs), gns, cpu_ns, lns);
                }
            } else {
                bm_status wst = wait_event_spin(ctx, sig);
                if (wst != BM_OK || cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = bm_gpu_qsim_apply_1q_f32_encode(ctx, (__bridge void *)cb,
                                             psi_in_buf, 0u, psi_out_buf, 0u,
                                             n_qubits, q, u);
        if (st == BM_OK) st = commit_and_wait_locked(ctx, cb, 0, NULL);
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_qsim_apply_2q_f32(bm_gpu_qsim *ctx, void *psi_in_buf,
                                   void *psi_out_buf, uint32_t n_qubits,
                                   uint32_t q0, uint32_t q1,
                                   const bm_qsim_c32 u[16], uint32_t threads)
{
    if (ctx == NULL || psi_in_buf == NULL || psi_out_buf == NULL || u == NULL ||
        n_qubits < 2u || n_qubits > BM_QSIM_MAX_QUBITS || q0 >= n_qubits ||
        q1 >= n_qubits || q0 == q1 || threads > BM_QSIM_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    bm_status st = check_u_c32(u, 16u);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)psi_out_buf;
        const uint64_t n_amps = 1ull << n_qubits;
        const size_t bytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        if (!check_range(in_b, 0u, bytes, 8u) ||
            !check_range(out_b, 0u, bytes, 8u)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(in_b) || is_private_buf(out_b);
        const bm_qsim_mode eff = resolve_mode(ctx, any_priv, n_qubits);
        if ((eff == BM_QSIM_CPU || eff == BM_QSIM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_QSIM_CPU) {
            return bm_cpu_qsim_apply_2q_f32((const bm_qsim_c32 *)in_b.contents,
                                            (bm_qsim_c32 *)out_b.contents,
                                            n_qubits, q0, q1, u, threads);
        }
        if (!check_tg_fit(lazy_cache_get(ctx)->apply_2q, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }

        const uint64_t n_quads = 1ull << (n_qubits - 2u);
        const uint32_t low_in = (q0 < 4u ? 1u : 0u) + (q1 < 4u ? 1u : 0u);
        const uint64_t align = 1ull << (4u - low_in);
        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_QSIM_HETERO &&
            (ctx->user_split_frac > 0.0f || n_qubits >= QSIM_HETERO_MIN_QUBITS) &&
            n_quads >= 2ull * align) {
            const uint64_t key = shape_key_qsim(2u, n_qubits, q0, q1);
            const double frac = hetero_choose_frac(ctx, QSIM_OP_GATE, key,
                                                   (double)n_quads, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_qsim_apply_2q_f32(
                    (const bm_qsim_c32 *)in_b.contents,
                    (bm_qsim_c32 *)out_b.contents, n_qubits, q0, q1, u,
                    threads);
            }
            const uint64_t g_quads =
                compute_aligned_gpu_count(n_quads, align, frac);
            const int cal_w = want_hetero_cal_wait(ctx, QSIM_OP_GATE, key);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            gpu_qsim_2q_p p;
            memset(&p, 0, sizeof p);
            p.q_start = 0ull;
            p.q_count = g_quads;
            p.q_lo = q0 < q1 ? q0 : q1;
            p.q_hi = q0 < q1 ? q1 : q0;
            p.q0 = q0;
            p.q1 = q1;
            for (uint32_t i = 0u; i < 16u; i++) {
                p.u[2u * i] = u[i].re;
                p.u[2u * i + 1u] = u[i].im;
            }
            [enc setComputePipelineState:lazy_cache_get(ctx)->apply_2q];
            [enc setBytes:&p length:sizeof p atIndex:0];
            [enc setBuffer:in_b offset:0u atIndex:1];
            [enc setBuffer:out_b offset:0u atIndex:2];
            const NSUInteger tg = g_quads < 256ull ? (NSUInteger)g_quads : 256u;
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((g_quads + tg - 1ull) / tg), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
            [enc endEncoding];

            const uint64_t t_sub = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!cal_w) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];
            const uint64_t t_c0 = bm_cpu_now_ns();
            st = bm_cpu_qsim_apply_2q_range((const bm_qsim_c32 *)in_b.contents,
                                            (bm_qsim_c32 *)out_b.contents,
                                            n_qubits, q0, q1, u, g_quads,
                                            n_quads, threads);
            const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
            if (cal_w) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    st = BM_ERR_GPU;
                } else {
                    const uint64_t wall = bm_cpu_now_ns() - t_sub;
                    const double gdur =
                        (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0)
                            ? (cb.GPUEndTime - cb.GPUStartTime) * 1e9
                            : (double)wall;
                    const uint64_t gns = gdur > 1.0 ? (uint64_t)gdur : 1ull;
                    const uint64_t lns =
                        measure_gpu_launch_ns(cb, wall, gns, cpu_ns);
                    hetero_record(ctx, QSIM_OP_GATE, key, (double)g_quads,
                                  (double)(n_quads - g_quads), gns, cpu_ns, lns);
                }
            } else {
                bm_status wst = wait_event_spin(ctx, sig);
                if (wst != BM_OK || cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = bm_gpu_qsim_apply_2q_f32_encode(ctx, (__bridge void *)cb,
                                             psi_in_buf, 0u, psi_out_buf, 0u,
                                             n_qubits, q0, q1, u);
        if (st == BM_OK) st = commit_and_wait_locked(ctx, cb, 0, NULL);
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_qsim_apply_diag_f32(bm_gpu_qsim *ctx, void *psi_in_buf,
                                     void *psi_out_buf, void *diag_buf,
                                     const bm_qsim_diag_desc *desc)
{
    if (ctx == NULL || psi_in_buf == NULL || psi_out_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_qsim_diag_desc_check(desc);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> diag_b = (__bridge id<MTLBuffer>)diag_buf;
        const uint64_t n_amps = 1ull << desc->n_qubits;
        const size_t bytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        if (!check_range(in_b, 0u, bytes, 8u) ||
            !check_range(out_b, 0u, bytes, 8u)) {
            return BM_ERR_ARG;
        }
        if (desc->kind == BM_QSIM_DIAG_TABLE) {
            const size_t dbytes =
                (size_t)(1ull << desc->n_targets) * sizeof(bm_qsim_c32);
            if (!check_range(diag_b, 0u, dbytes, 8u) || out_b == diag_b) {
                return BM_ERR_ARG;
            }
        } else if (desc->kind == BM_QSIM_DIAG_FULL) {
            if (!check_range(diag_b, 0u, bytes, 8u) || out_b == diag_b) {
                return BM_ERR_ARG;
            }
        }
        const int any_priv =
            is_private_buf(in_b) || is_private_buf(out_b) ||
            (desc->kind != BM_QSIM_DIAG_MCPHASE && is_private_buf(diag_b));
        const bm_qsim_mode eff = resolve_mode(ctx, any_priv, desc->n_qubits);
        if ((eff == BM_QSIM_CPU || eff == BM_QSIM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_QSIM_CPU) {
            return bm_cpu_qsim_apply_diag_f32(
                (const bm_qsim_c32 *)in_b.contents,
                (bm_qsim_c32 *)out_b.contents,
                desc->kind != BM_QSIM_DIAG_MCPHASE
                    ? (const bm_qsim_c32 *)diag_b.contents
                    : NULL,
                desc);
        }
        if (!check_tg_fit(lazy_cache_get(ctx)->apply_diag, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
        const uint64_t align = cacheline_step_u64(sizeof(bm_qsim_c32));
        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_QSIM_HETERO &&
            (ctx->user_split_frac > 0.0f ||
             desc->n_qubits >= QSIM_HETERO_MIN_QUBITS) &&
            n_amps >= 2ull * align) {
            const uint64_t key =
                shape_key_qsim(3u, desc->n_qubits, (uint32_t)desc->kind,
                               desc->n_targets);
            const double frac = hetero_choose_frac(ctx, QSIM_OP_GATE, key,
                                                   (double)n_amps, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_qsim_apply_diag_f32(
                    (const bm_qsim_c32 *)in_b.contents,
                    (bm_qsim_c32 *)out_b.contents,
                    desc->kind != BM_QSIM_DIAG_MCPHASE
                        ? (const bm_qsim_c32 *)diag_b.contents
                        : NULL,
                    desc);
            }
            const uint64_t g_n = compute_aligned_gpu_count(n_amps, align, frac);
            const int cal_w = want_hetero_cal_wait(ctx, QSIM_OP_GATE, key);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            gpu_qsim_diag_p p;
            memset(&p, 0, sizeof p);
            p.i_start = 0ull;
            p.i_count = g_n;
            p.kind = (uint32_t)desc->kind;
            p.ctrl_mask = desc->ctrl_mask;
            p.n_targets = desc->n_targets;
            p.inplace = (in_b == out_b) ? 1u : 0u;
            p.cs = (float)cos((double)desc->phase);
            p.sn = (float)sin((double)desc->phase);
            for (uint32_t i = 0u; i < desc->n_targets; i++) {
                p.targets[i] = desc->targets[i];
            }
            [enc setComputePipelineState:lazy_cache_get(ctx)->apply_diag];
            [enc setBytes:&p length:sizeof p atIndex:0];
            [enc setBuffer:in_b offset:0u atIndex:1];
            [enc setBuffer:out_b offset:0u atIndex:2];
            [enc setBuffer:(diag_b != nil ? diag_b : lazy_cache_get(ctx)->ro_dummy)
                    offset:0u
                   atIndex:3];
            const NSUInteger tg = g_n < 256ull ? (NSUInteger)g_n : 256u;
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((g_n + tg - 1ull) / tg), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
            [enc endEncoding];

            const uint64_t t_sub = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!cal_w) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];
            const uint64_t t_c0 = bm_cpu_now_ns();
            st = bm_cpu_qsim_apply_diag_range(
                (const bm_qsim_c32 *)in_b.contents,
                (bm_qsim_c32 *)out_b.contents,
                desc->kind != BM_QSIM_DIAG_MCPHASE
                    ? (const bm_qsim_c32 *)diag_b.contents
                    : NULL,
                desc, g_n, n_amps);
            const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
            if (cal_w) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    st = BM_ERR_GPU;
                } else {
                    const uint64_t wall = bm_cpu_now_ns() - t_sub;
                    const double gdur =
                        (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0)
                            ? (cb.GPUEndTime - cb.GPUStartTime) * 1e9
                            : (double)wall;
                    const uint64_t gns = gdur > 1.0 ? (uint64_t)gdur : 1ull;
                    const uint64_t lns =
                        measure_gpu_launch_ns(cb, wall, gns, cpu_ns);
                    hetero_record(ctx, QSIM_OP_GATE, key, (double)g_n,
                                  (double)(n_amps - g_n), gns, cpu_ns, lns);
                }
            } else {
                bm_status wst = wait_event_spin(ctx, sig);
                if (wst != BM_OK || cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = bm_gpu_qsim_apply_diag_f32_encode(ctx, (__bridge void *)cb,
                                               psi_in_buf, 0u, psi_out_buf, 0u,
                                               diag_buf, 0u, desc);
        if (st == BM_OK) st = commit_and_wait_locked(ctx, cb, 0, NULL);
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_qsim_run_circuit_f32(bm_gpu_qsim *ctx, void *psi_in_buf,
                                      void *psi_out_buf,
                                      const bm_qsim_gate *gates,
                                      const bm_qsim_circuit_params *params,
                                      bm_qsim_circuit_info *info)
{
    if (ctx == NULL || psi_out_buf == NULL) return BM_ERR_ARG;
    bm_status st = bm_qsim_circuit_check(gates, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)psi_out_buf;
        const uint64_t n_amps = 1ull << params->n_qubits;
        const size_t bytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        if (!check_range(out_b, 0u, bytes, 8u)) return BM_ERR_ARG;
        if (in_b != nil && !check_range(in_b, 0u, bytes, 8u)) return BM_ERR_ARG;

        const int any_priv =
            is_private_buf(out_b) || (in_b != nil && is_private_buf(in_b));
        const bm_qsim_mode eff = resolve_mode(ctx, any_priv, params->n_qubits);
        if ((eff == BM_QSIM_CPU || eff == BM_QSIM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_QSIM_CPU) {
            return bm_cpu_qsim_run_circuit_f32(
                in_b != nil ? (const bm_qsim_c32 *)in_b.contents : NULL,
                (bm_qsim_c32 *)out_b.contents, gates, params, info);
        }

        qsim_plan plan;
        st = bm_qsim_plan_build(
            gates, params->n_gates, params->n_qubits, params->max_block_qubits,
            (params->flags & BM_QSIM_CIRCUIT_NO_FUSE) != 0u, 0, &plan);
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_QSIM_HETERO && plan.n_steps > 0u &&
            (ctx->user_split_frac > 0.0f ||
             params->n_qubits >= QSIM_HETERO_MIN_QUBITS)) {
            qsim_gpu_cache *c = lazy_cache_get(ctx);
            if (!check_tg_fit(c->block6_direct, 128u) ||
                !check_tg_fit(c->block6_coalesced, 128u) ||
                !check_tg_fit(c->block_small, 32u) ||
                !check_tg_fit(c->diag_batch, 256u)) {
                pthread_mutex_unlock(&ctx->lock);
                bm_qsim_plan_free(&plan);
                return BM_ERR_UNSUPPORTED;
            }
            const uint64_t key =
                shape_key_qsim(params->n_qubits, params->n_gates, plan.n_steps,
                               params->max_block_qubits);
            int use_single_cb_gpu = 0;
            if (ctx->user_split_frac == 0.0f && plan.n_steps > 1u) {
                if (params->n_qubits < 24u) {
                    // Statevectors <= 64 MiB keep strong GPU L2/SLC locality
                    // across fused steps in a single command buffer without
                    // per-step CPU/GPU cache-coherency invalidations.
                    use_single_cb_gpu = 1;
                } else {
                    qsim_hetero_state *tr = &ctx->hetero[QSIM_OP_CIRCUIT];
                    if (tr->key == key && tr->recal == 0u &&
                        tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
                        const double total_w =
                            (double)n_amps * (double)plan.n_steps;
                        const double l_step = tr->gpu_launch_ns > 20000.0
                                                  ? tr->gpu_launch_ns
                                                  : 20000.0;
                        const double t_single_cb =
                            l_step + total_w / tr->gpu_rate;
                        const double t_split =
                            (double)plan.n_steps * l_step +
                            total_w / (tr->gpu_rate + tr->cpu_rate);
                        if (t_single_cb <= t_split) {
                            use_single_cb_gpu = 1;
                            tr->calls++;
                            tr->recal = ((tr->calls & 63u) == 0u) ? 1u : 0u;
                        }
                    }
                }
            }
            const double frac =
                use_single_cb_gpu
                    ? 1.0
                    : hetero_choose_frac(ctx, QSIM_OP_CIRCUIT, key,
                                         (double)n_amps, 0.78);
            if (!use_single_cb_gpu && frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                bm_qsim_plan_free(&plan);
                return bm_cpu_qsim_run_circuit_f32(
                    in_b != nil ? (const bm_qsim_c32 *)in_b.contents : NULL,
                    (bm_qsim_c32 *)out_b.contents, gates, params, info);
            }
            if (!use_single_cb_gpu) {

            // Pre-allocate ALL host and GPU scratch BEFORE creating any CB!
            uint32_t tot_bg = 0u, tot_mats = 0u, tot_dops = 0u, tot_pm = 0u;
            plan_gpu_sizes(&plan, &tot_bg, &tot_mats, &tot_dops, &tot_pm);
            const size_t bg_b =
                (size_t)(tot_bg > 0u ? tot_bg : 1u) * sizeof(gpu_qsim_blk_gate);
            const size_t mat_b =
                (size_t)(tot_mats > 0u ? tot_mats : 1u) * sizeof(bm_qsim_c32);
            const size_t dop_b =
                (size_t)(tot_dops > 0u ? tot_dops : 1u) *
                sizeof(gpu_qsim_diag_op);
            uint32_t *step_go =
                (uint32_t *)malloc((size_t)plan.n_steps * sizeof(uint32_t));
            uint32_t *step_do =
                (uint32_t *)malloc((size_t)plan.n_steps * sizeof(uint32_t));
            if (step_go == NULL || step_do == NULL ||
                !ensure_sh(ctx->sync_scratch, ctx->dev, QSIM_SC_SH_GATES, bg_b) ||
                !ensure_sh(ctx->sync_scratch, ctx->dev, QSIM_SC_SH_MATS, mat_b) ||
                !ensure_sh(ctx->sync_scratch, ctx->dev, QSIM_SC_SH_DIAG, dop_b)) {
                free(step_go);
                free(step_do);
                pthread_mutex_unlock(&ctx->lock);
                bm_qsim_plan_free(&plan);
                return BM_ERR_MEMORY;
            }
            plan_gpu_pack(
                &plan,
                (gpu_qsim_blk_gate *)ctx->sync_scratch->_sh[QSIM_SC_SH_GATES]
                    .contents,
                (bm_qsim_c32 *)ctx->sync_scratch->_sh[QSIM_SC_SH_MATS].contents,
                (gpu_qsim_diag_op *)ctx->sync_scratch->_sh[QSIM_SC_SH_DIAG]
                    .contents,
                NULL, step_go, step_do, NULL);

            bm_qsim_c32 *out_ptr = (bm_qsim_c32 *)out_b.contents;
            id<MTLBuffer> cur_in_b = in_b;
            const bm_qsim_c32 *cur_in_ptr =
                in_b != nil ? (const bm_qsim_c32 *)in_b.contents : NULL;
            if (cur_in_b == nil) {
                st = bm_cpu_qsim_init_basis_f32(out_ptr, params->n_qubits, 0u,
                                                params->threads);
                if (st != BM_OK) {
                    free(step_go);
                    free(step_do);
                    pthread_mutex_unlock(&ctx->lock);
                    bm_qsim_plan_free(&plan);
                    return st;
                }
                cur_in_b = out_b;
                cur_in_ptr = out_ptr;
            }

            const int cal_w = want_hetero_cal_wait(ctx, QSIM_OP_CIRCUIT, key);
            double gpu_ns_tot = 0.0;
            uint64_t cpu_ns_tot = 0ull;
            uint64_t launch_ns_tot = 0ull;
            double gpu_work_tot = 0.0;
            double cpu_work_tot = 0.0;

            for (uint32_t s = 0u; s < plan.n_steps && st == BM_OK; s++) {
                const qsim_plan_step *step = &plan.steps[s];
                id<MTLBuffer> sb = (s == 0u) ? cur_in_b : out_b;
                const bm_qsim_c32 *sptr = (s == 0u) ? cur_in_ptr : out_ptr;
                if (step->kind == QSIM_STEP_BLOCK) {
                    const uint64_t nb = 1ull << (params->n_qubits - step->k);
                    const uint32_t c_low = 4u - count_low4_in_step(step);
                    const uint64_t min_al = 1ull << c_low;
                    const uint64_t align =
                        (nb >= 32ull && min_al < 16ull) ? 16ull : min_al;
                    const uint64_t g_nb =
                        (nb >= 2ull * align)
                            ? compute_aligned_gpu_count(nb, align, frac)
                            : nb;
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    if (cb == nil) {
                        st = BM_ERR_METAL;
                        break;
                    }
                    id<MTLComputeCommandEncoder> enc =
                        [cb computeCommandEncoder];
                    if (enc == nil) {
                        st = BM_ERR_METAL;
                        break;
                    }
                    encode_block_step(
                        enc, c, sb, 0u, out_b, 0u,
                        ctx->sync_scratch->_sh[QSIM_SC_SH_GATES],
                        ctx->sync_scratch->_sh[QSIM_SC_SH_MATS], step,
                        step_go[s], 0ull, g_nb);
                    [enc endEncoding];

                    const uint64_t t_sub = bm_cpu_now_ns();
                    uint64_t sig = 0ull;
                    if (!cal_w && info == NULL) {
                        sig = ++ctx->signal;
                        [cb encodeSignalEvent:ctx->event value:sig];
                    }
                    [cb commit];
                    uint64_t step_cpu_ns = 0ull;
                    if (g_nb < nb) {
                        const uint64_t tc0 = bm_cpu_now_ns();
                        st = bm_cpu_qsim_exec_block_range(
                            sptr, out_ptr, params->n_qubits, step, g_nb, nb,
                            params->threads);
                        step_cpu_ns = bm_cpu_now_ns() - tc0;
                        cpu_ns_tot += step_cpu_ns;
                    }
                    if (cal_w || info != NULL) {
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            st = BM_ERR_GPU;
                        } else {
                            const uint64_t wall = bm_cpu_now_ns() - t_sub;
                            const double gd =
                                (cb.GPUEndTime > cb.GPUStartTime &&
                                 cb.GPUStartTime > 0.0)
                                    ? (cb.GPUEndTime - cb.GPUStartTime) * 1e9
                                    : (double)wall;
                            gpu_ns_tot += gd;
                            const uint64_t gns = gd > 1.0 ? (uint64_t)gd : 1ull;
                            launch_ns_tot += measure_gpu_launch_ns(
                                cb, wall, gns, step_cpu_ns);
                        }
                    } else {
                        bm_status wst = wait_event_spin(ctx, sig);
                        if (wst != BM_OK ||
                            cb.status == MTLCommandBufferStatusError) {
                            st = BM_ERR_GPU;
                        }
                    }
                    const double blk_amps = (double)(1ull << step->k);
                    gpu_work_tot += (double)g_nb * blk_amps;
                    cpu_work_tot += (double)(nb - g_nb) * blk_amps;
                } else {
                    const uint64_t align =
                        cacheline_step_u64(sizeof(bm_qsim_c32));
                    const uint64_t g_n =
                        (n_amps >= 2ull * align)
                            ? compute_aligned_gpu_count(n_amps, align, frac)
                            : n_amps;
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    if (cb == nil) {
                        st = BM_ERR_METAL;
                        break;
                    }
                    id<MTLComputeCommandEncoder> enc =
                        [cb computeCommandEncoder];
                    if (enc == nil) {
                        st = BM_ERR_METAL;
                        break;
                    }
                    encode_diag_batch_step(
                        enc, c, sb, 0u, out_b, 0u,
                        ctx->sync_scratch->_sh[QSIM_SC_SH_DIAG], step_do[s],
                        step->n_gates, 0ull, g_n);
                    [enc endEncoding];

                    const uint64_t t_sub = bm_cpu_now_ns();
                    uint64_t sig = 0ull;
                    if (!cal_w && info == NULL) {
                        sig = ++ctx->signal;
                        [cb encodeSignalEvent:ctx->event value:sig];
                    }
                    [cb commit];
                    uint64_t step_cpu_ns = 0ull;
                    if (g_n < n_amps) {
                        const uint64_t tc0 = bm_cpu_now_ns();
                        st = bm_cpu_qsim_exec_diag_batch_range(
                            sptr, out_ptr, params->n_qubits, step, g_n, n_amps,
                            params->threads);
                        step_cpu_ns = bm_cpu_now_ns() - tc0;
                        cpu_ns_tot += step_cpu_ns;
                    }
                    if (cal_w || info != NULL) {
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            st = BM_ERR_GPU;
                        } else {
                            const uint64_t wall = bm_cpu_now_ns() - t_sub;
                            const double gd =
                                (cb.GPUEndTime > cb.GPUStartTime &&
                                 cb.GPUStartTime > 0.0)
                                    ? (cb.GPUEndTime - cb.GPUStartTime) * 1e9
                                    : (double)wall;
                            gpu_ns_tot += gd;
                            const uint64_t gns = gd > 1.0 ? (uint64_t)gd : 1ull;
                            launch_ns_tot += measure_gpu_launch_ns(
                                cb, wall, gns, step_cpu_ns);
                        }
                    } else {
                        bm_status wst = wait_event_spin(ctx, sig);
                        if (wst != BM_OK ||
                            cb.status == MTLCommandBufferStatusError) {
                            st = BM_ERR_GPU;
                        }
                    }
                    gpu_work_tot += (double)g_n;
                    cpu_work_tot += (double)(n_amps - g_n);
                }
            }
            if (st == BM_OK && cal_w && gpu_work_tot > 0.0 &&
                cpu_work_tot > 0.0 && gpu_ns_tot > 1.0 && cpu_ns_tot > 0ull) {
                hetero_record(ctx, QSIM_OP_CIRCUIT, key, gpu_work_tot,
                              cpu_work_tot, (uint64_t)gpu_ns_tot, cpu_ns_tot,
                              launch_ns_tot / plan.n_steps);
            }
            if (st == BM_OK && info != NULL) {
                info->n_blocks = plan.n_steps;
                info->n_diag_batches = plan.n_diag_batches;
                info->gates_fused = plan.total_gates_fused;
                info->gpu_ns = gpu_ns_tot;
            }
            free(step_go);
            free(step_do);
            pthread_mutex_unlock(&ctx->lock);
            bm_qsim_plan_free(&plan);
            return st;
            }
        }

        // Pure GPU single-command-buffer path.
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            bm_qsim_plan_free(&plan);
            return BM_ERR_METAL;
        }
        st = encode_circuit_with_scratch(ctx, cb, ctx->sync_scratch, in_b, 0u,
                                         out_b, 0u, &plan, params->n_qubits);
        double gpu_ns = 0.0;
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        if (st == BM_OK && info != NULL) {
            info->n_blocks = plan.n_steps;
            info->n_diag_batches = plan.n_diag_batches;
            info->gates_fused = plan.total_gates_fused;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        bm_qsim_plan_free(&plan);
        return st;
    }
}

bm_status bm_gpu_qsim_pauli_expect_f32(bm_gpu_qsim *ctx, void *psi_buf,
                                       const bm_qsim_pauli_term *terms,
                                       const bm_qsim_pauli_params *params,
                                       float *expect_out, void *term_out_buf,
                                       bm_qsim_pauli_info *info)
{
    if (ctx == NULL || psi_buf == NULL || expect_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_qsim_pauli_check(terms, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> psi_b = (__bridge id<MTLBuffer>)psi_buf;
        id<MTLBuffer> term_b = (__bridge id<MTLBuffer>)term_out_buf;
        const uint64_t n_amps = 1ull << params->n_qubits;
        const size_t pbytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        const size_t tbytes = (size_t)params->n_terms * sizeof(float);
        if (!check_range(psi_b, 0u, pbytes, 8u)) return BM_ERR_ARG;
        if (term_b != nil) {
            if (!check_range(term_b, 0u, tbytes, 4u) || term_b == psi_b) {
                return BM_ERR_ARG;
            }
        }
        const int any_priv =
            is_private_buf(psi_b) || (term_b != nil && is_private_buf(term_b));
        const bm_qsim_mode eff = resolve_mode(ctx, any_priv, params->n_qubits);
        if ((eff == BM_QSIM_CPU || eff == BM_QSIM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_QSIM_CPU) {
            return bm_cpu_qsim_pauli_expect_f32(
                (const bm_qsim_c32 *)psi_b.contents, terms, params, expect_out,
                term_b != nil ? (float *)term_b.contents : NULL, info);
        }

        pthread_mutex_lock(&ctx->lock);
        const uint64_t align = 256ull;
        if (eff == BM_QSIM_HETERO &&
            (ctx->user_split_frac > 0.0f ||
             params->n_qubits >= QSIM_HETERO_MIN_QUBITS) &&
            n_amps >= 2ull * align) {
            const uint64_t key = shape_key_qsim(
                params->n_qubits, params->n_terms, term_b != nil ? 1u : 0u, 0u);
            const double frac = hetero_choose_frac(ctx, QSIM_OP_PAULI, key,
                                                   (double)n_amps, 0.78);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_qsim_pauli_expect_f32(
                    (const bm_qsim_c32 *)psi_b.contents, terms, params,
                    expect_out, term_b != nil ? (float *)term_b.contents : NULL,
                    info);
            }
            // Pre-allocate ALL hetero host & GPU scratch BEFORE creating CB!
            double *cpu_terms = NULL;
            if (term_b != nil) {
                cpu_terms =
                    (double *)malloc((size_t)params->n_terms * sizeof(double));
                if (cpu_terms == NULL) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
            }
            if (!ensure_sh(ctx->sync_scratch, ctx->dev, QSIM_SC_SH_STAT, 64u) ||
                (term_b != nil &&
                 !ensure_sh(ctx->sync_scratch, ctx->dev, QSIM_SC_SH_EXTRA,
                            tbytes))) {
                free(cpu_terms);
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            const uint64_t g_n = compute_aligned_gpu_count(n_amps, align, frac);
            const int cal_w = want_hetero_cal_wait(ctx, QSIM_OP_PAULI, key);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                free(cpu_terms);
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_pauli_with_scratch(
                ctx, cb, ctx->sync_scratch, psi_b, 0u, terms,
                ctx->sync_scratch->_sh[QSIM_SC_SH_STAT], 0u,
                term_b != nil ? ctx->sync_scratch->_sh[QSIM_SC_SH_EXTRA] : nil,
                0u, ctx->sync_scratch->_sh[QSIM_SC_SH_STAT], 16u,
                params->n_qubits, params->n_terms, 0ull, g_n);
            if (st != BM_OK) {
                free(cpu_terms);
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint64_t t_sub = bm_cpu_now_ns();
            uint64_t sig = 0ull;
            if (!cal_w && info == NULL) {
                sig = ++ctx->signal;
                [cb encodeSignalEvent:ctx->event value:sig];
            }
            [cb commit];

            double cpu_e = 0.0, cpu_n2 = 0.0;
            const uint64_t tc0 = bm_cpu_now_ns();
            st = bm_cpu_qsim_pauli_range((const bm_qsim_c32 *)psi_b.contents,
                                         terms, params, g_n, n_amps, &cpu_e,
                                         &cpu_n2, cpu_terms);
            const uint64_t cpu_ns = bm_cpu_now_ns() - tc0;

            double gpu_ns = 0.0;
            if (cal_w || info != NULL) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    st = BM_ERR_GPU;
                } else {
                    const uint64_t wall = bm_cpu_now_ns() - t_sub;
                    gpu_ns =
                        (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0)
                            ? (cb.GPUEndTime - cb.GPUStartTime) * 1e9
                            : (double)wall;
                    if (cal_w) {
                        const uint64_t gns =
                            gpu_ns > 1.0 ? (uint64_t)gpu_ns : 1ull;
                        const uint64_t lns =
                            measure_gpu_launch_ns(cb, wall, gns, cpu_ns);
                        hetero_record(ctx, QSIM_OP_PAULI, key, (double)g_n,
                                      (double)(n_amps - g_n), gns, cpu_ns, lns);
                    }
                }
            } else {
                bm_status wst = wait_event_spin(ctx, sig);
                if (wst != BM_OK || cb.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
            if (st == BM_OK) {
                const float *sm =
                    (const float *)((const uint8_t *)ctx->sync_scratch
                                        ->_sh[QSIM_SC_SH_STAT]
                                        .contents +
                                    16u);
                const double tot_e = (double)sm[0] + cpu_e;
                const double tot_n2 = (double)sm[1] + cpu_n2;
                if (sm[3] != 0.0f || !isfinite(tot_e) || !isfinite(tot_n2)) {
                    st = BM_ERR_NONFINITE;
                } else {
                    *expect_out = (float)tot_e;
                    if (term_b != nil) {
                        const float *gt =
                            (const float *)ctx->sync_scratch
                                ->_sh[QSIM_SC_SH_EXTRA]
                                .contents;
                        float *dst = (float *)term_b.contents;
                        for (uint32_t m = 0u; m < params->n_terms; m++) {
                            dst[m] = (float)((double)gt[m] + cpu_terms[m]);
                        }
                    }
                    if (info != NULL) {
                        info->expectation = tot_e;
                        info->state_norm2 = tot_n2;
                        info->gpu_ns = gpu_ns;
                    }
                }
            }
            free(cpu_terms);
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // Pure GPU path.
        if (!ensure_sh(ctx->sync_scratch, ctx->dev, QSIM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_pauli_with_scratch(
            ctx, cb, ctx->sync_scratch, psi_b, 0u, terms,
            ctx->sync_scratch->_sh[QSIM_SC_SH_STAT], 0u, term_b, 0u,
            ctx->sync_scratch->_sh[QSIM_SC_SH_STAT], 16u, params->n_qubits,
            params->n_terms, 0ull, n_amps);
        double gpu_ns = 0.0;
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        if (st == BM_OK) {
            const float *sm =
                (const float *)((const uint8_t *)ctx->sync_scratch
                                    ->_sh[QSIM_SC_SH_STAT]
                                    .contents +
                                16u);
            if (sm[3] != 0.0f || !isfinite(sm[0]) || !isfinite(sm[1])) {
                st = BM_ERR_NONFINITE;
            } else {
                *expect_out = sm[0];
                if (info != NULL) {
                    info->expectation = (double)sm[0];
                    info->state_norm2 = (double)sm[1];
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_qsim_sample_shots_f32(bm_gpu_qsim *ctx, void *psi_buf,
                                       void *shots_buf,
                                       const bm_qsim_sample_params *params,
                                       bm_qsim_sample_info *info)
{
    if (ctx == NULL || psi_buf == NULL || shots_buf == NULL) return BM_ERR_ARG;
    bm_status st = bm_qsim_sample_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> psi_b = (__bridge id<MTLBuffer>)psi_buf;
        id<MTLBuffer> shots_b = (__bridge id<MTLBuffer>)shots_buf;
        const uint64_t n_amps = 1ull << params->n_qubits;
        const size_t pbytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        const size_t shbytes = (size_t)params->n_shots * sizeof(uint32_t);
        if (!check_range(psi_b, 0u, pbytes, 8u) ||
            !check_range(shots_b, 0u, shbytes, 4u) || psi_b == shots_b) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(psi_b) || is_private_buf(shots_b);
        const bm_qsim_mode eff = resolve_mode(ctx, any_priv, params->n_qubits);
        if ((eff == BM_QSIM_CPU || eff == BM_QSIM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_QSIM_CPU) {
            return bm_cpu_qsim_sample_shots_f32(
                (const bm_qsim_c32 *)psi_b.contents,
                (uint32_t *)shots_b.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        const uint64_t shot_align = cacheline_step_u64(sizeof(uint32_t));
        if (eff == BM_QSIM_HETERO &&
            (ctx->user_split_frac > 0.0f ||
             params->n_qubits >= QSIM_HETERO_MIN_QUBITS) &&
            (uint64_t)params->n_shots >= 2ull * shot_align) {
            if (!check_tg_fit(lazy_cache_get(ctx)->zero_u32, 32u) ||
                !check_tg_fit(lazy_cache_get(ctx)->born_blocks, 256u) ||
                !check_tg_fit(lazy_cache_get(ctx)->born_shots, 256u)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_UNSUPPORTED;
            }
            const uint64_t key = shape_key_qsim(
                params->n_qubits, params->n_shots, 0u, 0u);
            const double frac = hetero_choose_frac(
                ctx, QSIM_OP_SAMPLE, key, (double)params->n_shots, 0.70);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_qsim_sample_shots_f32(
                    (const bm_qsim_c32 *)psi_b.contents,
                    (uint32_t *)shots_b.contents, params, info);
            }
            const uint64_t n_blocks =
                (n_amps + QSIM_BORN_BLOCK_SIZE - 1ull) / QSIM_BORN_BLOCK_SIZE;
            const size_t cdf_f2_b =
                (size_t)(n_blocks + 1ull) * sizeof(bm_qsim_c32);
            // Pre-allocate ALL host & GPU scratch BEFORE creating any CB!
            double *block_cdf_d =
                (double *)malloc((size_t)(n_blocks + 1ull) * sizeof(double));
            if (block_cdf_d == NULL ||
                !ensure_sh(ctx->sync_scratch, ctx->dev, QSIM_SC_SH_EXTRA,
                           cdf_f2_b) ||
                !ensure_sh(ctx->sync_scratch, ctx->dev, QSIM_SC_SH_STAT, 64u)) {
                free(block_cdf_d);
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }

            // Stage 1: Compute block sums (GPU+CPU split when n_blocks >= 32).
            double gpu_ns_tot = 0.0;
            if (n_blocks >= 32ull) {
                const uint64_t g_blk =
                    compute_aligned_gpu_count(n_blocks, 16ull, frac);
                id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                if (cb1 == nil) {
                    free(block_cdf_d);
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
                if (enc1 == nil) {
                    free(block_cdf_d);
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                const uint32_t one = 1u;
                [enc1 setComputePipelineState:lazy_cache_get(ctx)->zero_u32];
                [enc1 setBuffer:ctx->sync_scratch->_sh[QSIM_SC_SH_STAT]
                         offset:0u
                        atIndex:0];
                [enc1 setBytes:&one length:sizeof one atIndex:1];
                [enc1 dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                     threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                gpu_qsim_born_p bp1;
                memset(&bp1, 0, sizeof bp1);
                bp1.n_amps = n_amps;
                bp1.n_blocks = n_blocks;
                bp1.b_start = 0ull;
                bp1.b_count = g_blk;
                [enc1 setComputePipelineState:lazy_cache_get(ctx)->born_blocks];
                [enc1 setBytes:&bp1 length:sizeof bp1 atIndex:0];
                [enc1 setBuffer:psi_b offset:0u atIndex:1];
                [enc1 setBuffer:ctx->sync_scratch->_sh[QSIM_SC_SH_EXTRA]
                         offset:0u
                        atIndex:2];
                [enc1 setBuffer:ctx->sync_scratch->_sh[QSIM_SC_SH_STAT]
                         offset:0u
                        atIndex:3];
                [enc1 dispatchThreadgroups:MTLSizeMake((NSUInteger)g_blk, 1u, 1u)
                     threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                [enc1 endEncoding];

                uint64_t sig1 = 0ull;
                if (info == NULL) {
                    sig1 = ++ctx->signal;
                    [cb1 encodeSignalEvent:ctx->event value:sig1];
                }
                [cb1 commit];
                st = bm_cpu_qsim_born_blocks_range(
                    (const bm_qsim_c32 *)psi_b.contents, params->n_qubits,
                    g_blk, n_blocks, block_cdf_d, params->threads);
                if (info != NULL) {
                    [cb1 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted) {
                        st = BM_ERR_GPU;
                    } else if (cb1.GPUEndTime > cb1.GPUStartTime &&
                               cb1.GPUStartTime > 0.0) {
                        gpu_ns_tot +=
                            (cb1.GPUEndTime - cb1.GPUStartTime) * 1e9;
                    }
                } else {
                    bm_status wst1 = wait_event_spin(ctx, sig1);
                    if (wst1 != BM_OK ||
                        cb1.status == MTLCommandBufferStatusError) {
                        st = BM_ERR_GPU;
                    }
                }
                if (st == BM_OK) {
                    const uint32_t *nfp =
                        (const uint32_t *)ctx->sync_scratch->_sh[QSIM_SC_SH_STAT]
                            .contents;
                    if (nfp[0] != 0u) st = BM_ERR_NONFINITE;
                }
                if (st == BM_OK) {
                    const bm_qsim_c32 *gbs =
                        (const bm_qsim_c32 *)ctx->sync_scratch
                            ->_sh[QSIM_SC_SH_EXTRA]
                            .contents;
                    for (uint64_t b = 0ull; b < g_blk; b++) {
                        block_cdf_d[b] = (double)gbs[b].re + (double)gbs[b].im;
                    }
                }
            } else {
                st = bm_cpu_qsim_born_blocks_range(
                    (const bm_qsim_c32 *)psi_b.contents, params->n_qubits, 0ull,
                    n_blocks, block_cdf_d, params->threads);
            }
            if (st != BM_OK) {
                free(block_cdf_d);
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            // Host exact double exclusive prefix scan + pack float2 CDF for GPU.
            bm_qsim_c32 *cdf_f2 =
                (bm_qsim_c32 *)ctx->sync_scratch->_sh[QSIM_SC_SH_EXTRA].contents;
            double run = 0.0;
            for (uint64_t b = 0ull; b < n_blocks; b++) {
                const double v = block_cdf_d[b];
                block_cdf_d[b] = run;
                const float hi = (float)run;
                cdf_f2[b].re = hi;
                cdf_f2[b].im = (float)(run - (double)hi);
                run += v;
            }
            block_cdf_d[n_blocks] = run;
            const float tot_hi = (float)run;
            cdf_f2[n_blocks].re = tot_hi;
            cdf_f2[n_blocks].im = (float)(run - (double)tot_hi);
            if (!isfinite(run)) {
                free(block_cdf_d);
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_NONFINITE;
            }
            if (run <= 0.0) {
                free(block_cdf_d);
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_RANGE;
            }

            // Stage 2: Split n_shots across GPU [0, g_s) and CPU [g_s, n_shots).
            const uint32_t g_s = (uint32_t)compute_aligned_gpu_count(
                (uint64_t)params->n_shots, shot_align, frac);
            const int cal_w = want_hetero_cal_wait(ctx, QSIM_OP_SAMPLE, key);
            id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
            if (cb2 == nil) {
                free(block_cdf_d);
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            if (enc2 == nil) {
                free(block_cdf_d);
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            gpu_qsim_born_p bp2;
            memset(&bp2, 0, sizeof bp2);
            bp2.n_amps = n_amps;
            bp2.n_blocks = n_blocks;
            bp2.s_start = 0u;
            bp2.s_count = g_s;
            bp2.seed_lo = (uint32_t)(params->seed & 0xFFFFFFFFull);
            bp2.seed_hi = (uint32_t)(params->seed >> 32);
            [enc2 setComputePipelineState:lazy_cache_get(ctx)->born_shots];
            [enc2 setBytes:&bp2 length:sizeof bp2 atIndex:0];
            [enc2 setBuffer:psi_b offset:0u atIndex:1];
            [enc2 setBuffer:ctx->sync_scratch->_sh[QSIM_SC_SH_EXTRA]
                     offset:0u
                    atIndex:2];
            [enc2 setBuffer:shots_b offset:0u atIndex:3];
            const NSUInteger stg = g_s < 256u ? (NSUInteger)g_s : 256u;
            [enc2 dispatchThreadgroups:MTLSizeMake((g_s + (uint32_t)stg - 1u) / (uint32_t)stg, 1u, 1u)
                 threadsPerThreadgroup:MTLSizeMake(stg, 1u, 1u)];
            [enc2 endEncoding];

            const uint64_t t_sub = bm_cpu_now_ns();
            uint64_t sig2 = 0ull;
            if (!cal_w && info == NULL) {
                sig2 = ++ctx->signal;
                [cb2 encodeSignalEvent:ctx->event value:sig2];
            }
            [cb2 commit];
            const uint64_t tc0 = bm_cpu_now_ns();
            st = bm_cpu_qsim_born_shots_range(
                (const bm_qsim_c32 *)psi_b.contents, params->n_qubits,
                block_cdf_d, n_blocks, run, params->seed, g_s, params->n_shots,
                (uint32_t *)shots_b.contents, params->threads);
            const uint64_t cpu_ns = bm_cpu_now_ns() - tc0;
            if (cal_w || info != NULL) {
                [cb2 waitUntilCompleted];
                if (cb2.status != MTLCommandBufferStatusCompleted) {
                    st = BM_ERR_GPU;
                } else {
                    const uint64_t wall = bm_cpu_now_ns() - t_sub;
                    const double gd =
                        (cb2.GPUEndTime > cb2.GPUStartTime &&
                         cb2.GPUStartTime > 0.0)
                            ? (cb2.GPUEndTime - cb2.GPUStartTime) * 1e9
                            : (double)wall;
                    gpu_ns_tot += gd;
                    if (cal_w) {
                        const uint64_t gns = gd > 1.0 ? (uint64_t)gd : 1ull;
                        const uint64_t lns =
                            measure_gpu_launch_ns(cb2, wall, gns, cpu_ns);
                        hetero_record(ctx, QSIM_OP_SAMPLE, key, (double)g_s,
                                      (double)(params->n_shots - g_s), gns,
                                      cpu_ns, lns);
                    }
                }
            } else {
                bm_status wst2 = wait_event_spin(ctx, sig2);
                if (wst2 != BM_OK || cb2.status == MTLCommandBufferStatusError) {
                    st = BM_ERR_GPU;
                }
            }
            if (st == BM_OK && info != NULL) {
                info->total_prob = run;
                info->gpu_ns = gpu_ns_tot;
            }
            free(block_cdf_d);
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // Pure GPU single-CB Born sampler.
        if (!ensure_sh(ctx->sync_scratch, ctx->dev, QSIM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_born_with_scratch(
            ctx, cb, ctx->sync_scratch, psi_b, 0u, shots_b, 0u,
            ctx->sync_scratch->_sh[QSIM_SC_SH_STAT], 0u, params);
        double gpu_ns = 0.0;
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        if (st == BM_OK) {
            const float *sm =
                (const float *)ctx->sync_scratch->_sh[QSIM_SC_SH_STAT].contents;
            if (sm[3] != 0.0f) {
                st = (sm[3] == 1.0f || !isfinite(sm[0]) || sm[0] < 0.0f)
                         ? BM_ERR_NONFINITE
                         : BM_ERR_RANGE;
            } else if (info != NULL) {
                info->total_prob = (double)sm[0];
                info->gpu_ns = gpu_ns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_qsim_adjoint_grad_f32(bm_gpu_qsim *ctx, void *psi_in_buf,
                                       void *psi_out_buf,
                                       const bm_qsim_gate *gates,
                                       const bm_qsim_pauli_term *terms,
                                       float *expect_out, void *grad_buf,
                                       const bm_qsim_adjoint_params *params,
                                       bm_qsim_adjoint_info *info)
{
    if (ctx == NULL || grad_buf == NULL) return BM_ERR_ARG;
    bm_status st = bm_qsim_adjoint_params_check(gates, terms, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> grad_b = (__bridge id<MTLBuffer>)grad_buf;
        const uint64_t n_amps = 1ull << params->n_qubits;
        const size_t pbytes = (size_t)n_amps * sizeof(bm_qsim_c32);
        const size_t gbytes = (size_t)params->n_params * sizeof(float);
        if (!check_range(grad_b, 0u, gbytes, 4u)) return BM_ERR_ARG;
        if (in_b != nil && (!check_range(in_b, 0u, pbytes, 8u) ||
                            in_b == grad_b)) {
            return BM_ERR_ARG;
        }
        if (out_b != nil && (!check_range(out_b, 0u, pbytes, 8u) ||
                             out_b == grad_b)) {
            return BM_ERR_ARG;
        }
        const int any_priv =
            is_private_buf(grad_b) || (in_b != nil && is_private_buf(in_b)) ||
            (out_b != nil && is_private_buf(out_b));
        const bm_qsim_mode eff = resolve_mode(ctx, any_priv, params->n_qubits);
        if ((eff == BM_QSIM_CPU || eff == BM_QSIM_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (eff == BM_QSIM_CPU) {
            return bm_cpu_qsim_adjoint_grad_f32(
                in_b != nil ? (const bm_qsim_c32 *)in_b.contents : NULL,
                out_b != nil ? (bm_qsim_c32 *)out_b.contents : NULL, gates,
                terms, expect_out, (float *)grad_b.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (!ensure_sh(ctx->sync_scratch, ctx->dev, QSIM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        uint32_t fwd_b = 0u, bwd_b = 0u;
        st = encode_adjoint_with_scratch(
            ctx, cb, ctx->sync_scratch, in_b, 0u, out_b, 0u, gates, terms,
            ctx->sync_scratch->_sh[QSIM_SC_SH_STAT], 0u, grad_b, 0u,
            ctx->sync_scratch->_sh[QSIM_SC_SH_STAT], 16u, params, &fwd_b,
            &bwd_b);
        double gpu_ns = 0.0;
        if (st == BM_OK) {
            st = commit_and_wait_locked(ctx, cb, 0,
                                        info != NULL ? &gpu_ns : NULL);
        }
        if (st == BM_OK) {
            const float *sm =
                (const float *)((const uint8_t *)ctx->sync_scratch
                                    ->_sh[QSIM_SC_SH_STAT]
                                    .contents +
                                16u);
            if (sm[3] != 0.0f || !isfinite(sm[0])) {
                st = BM_ERR_NONFINITE;
            } else {
                if (expect_out != NULL) *expect_out = sm[0];
                if (info != NULL) {
                    info->expectation = (double)sm[0];
                    info->fwd_blocks = fwd_b;
                    info->bwd_blocks = bwd_b;
                    info->gpu_ns = gpu_ns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
