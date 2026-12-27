// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/timing.h>
#include <baremetal/tns.h>

// Hidden CPU workers from src/cpu_tns.c for BM_TNS_HETERO.
__attribute__((visibility("hidden"))) bm_status
bm_tns_stats_f32(const float *v, size_t count, int cpx, double *rms_out,
                 double *peak_out);
__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_expect_range(const bm_tns_expect_desc *d, const float *psi,
                        const float *phi, const float *mpo, const float *op1,
                        const float *op2, float *ov, float *ex, float *var,
                        float *loc, float *corr, uint32_t b0, uint32_t b1,
                        uint32_t req_threads);
__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_canon_range(const bm_tns_canon_desc *d, const float *psi_in,
                       float *psi_out, float *ent, float *disc, float *norm,
                       uint32_t b0, uint32_t b1, uint32_t req_threads);
__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_mpo_apply_range(const bm_tns_mpo_apply_desc *d, const float *psi_in,
                           const float *mpo, float *psi_out, float *disc,
                           uint32_t b0, uint32_t b1, uint32_t req_threads);
__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_tebd_range(const bm_tns_tebd_desc *d, const float *psi_in,
                      const float *gf, const float *gh, float *psi_out,
                      float *disc, float *ent, uint32_t b0, uint32_t b1,
                      uint32_t req_threads);
__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_heff_range(const bm_tns_heff_desc *d, const float *L_env,
                      const float *R_env, const float *W1, const float *W2,
                      const float *th_in, float *th_out, uint32_t b0,
                      uint32_t b1, uint32_t req_threads);
__attribute__((visibility("hidden"))) bm_status
bm_tns_cpu_dmrg_range(const bm_tns_dmrg_desc *d, const float *psi_in,
                      const float *mpo, float *psi_out, float *e_out,
                      float *sw_e, float *ent, uint32_t b0, uint32_t b1,
                      uint32_t req_threads);

#define TNS_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define TNS_HETERO_CAL_CALLS 3u
#define TNS_HETERO_RATE_WEIGHT 0.50
#define TNS_HETERO_SNAP_RATIO 1.15
#define TNS_HETERO_OH_CAP_NS 150000ull
#define TNS_HETERO_HYSTERESIS 0.015
#define TNS_HETERO_MIN_FRAC 0.08
#define TNS_HETERO_MAX_FRAC 0.96
#define TNS_TG 128u
#define TNS_HEFF_TG 256u
#define TNS_RED_TG 256u
#define TNS_RED_MAX_TGS 256u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_tns_mode m)
{
    return m >= BM_TNS_AUTO && m <= BM_TNS_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range4(id<MTLBuffer> buf, size_t off, size_t bytes)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || bytes > buf.length - off) return 0;
    return 1;
}

typedef struct tns_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} tns_mtl_range;

static inline int mtl_ranges_overlap(tns_mtl_range a, tns_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const tns_mtl_range *outs, size_t n_outs,
                              const tns_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline bm_status check_pso_tg(id<MTLComputePipelineState> pso,
                                     uint32_t want)
{
    if (pso == nil || (uint32_t)pso.maxTotalThreadsPerThreadgroup < want) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t mix_key(uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    uint64_t h = a * 0x9e3779b97f4a7c15ull;
    h ^= (b + 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2));
    h ^= (c + 0x94d049bb133111ebull + (h << 6) + (h >> 2));
    h ^= (d + 0x517cc1b727220a95ull + (h << 6) + (h >> 2));
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

// ---------------------------------------------------------------------------
// Host <-> MSL Layout-Matched State & Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_tns_state {
    uint32_t err; // bit0 = NONFINITE, bit1 = RANGE
    float nrm_scale;
    float nrm_hi;
    float nrm_lo;
    float nrm_pk;
    float aux_val;
    uint32_t pad0;
    uint32_t pad1;
} gpu_tns_state;
_Static_assert(sizeof(gpu_tns_state) == 32u, "gpu_tns_state size");

typedef struct gpu_sum_params {
    uint64_t count; // elements (complex pairs if cpx != 0)
    uint32_t cpx;
    uint32_t n_tgs;
    uint32_t has_summary;
    uint32_t aux_mode; // 0=none, 1=mean(aux), 2=max(aux)
    uint32_t aux_n;
    uint32_t aux_cpx;
} gpu_sum_params;
_Static_assert(sizeof(gpu_sum_params) == 32u, "gpu_sum_params size");

typedef struct gpu_expect_params {
    uint32_t batch;
    uint32_t L;
    uint32_t d;
    uint32_t chi;
    uint32_t dw;
    uint32_t corr_site_i;
    uint32_t flags;
    uint32_t has_phi;
    uint32_t has_mpo;
    uint32_t has_op2;
    uint32_t want_ov;
    uint32_t want_ex;
    uint32_t want_var;
    uint32_t want_loc;
    uint32_t want_corr;
    uint32_t mid_site;
    uint64_t scratch_stride;
} gpu_expect_params;
_Static_assert(sizeof(gpu_expect_params) == 72u, "gpu_expect_params size");

typedef struct gpu_canon_params {
    uint32_t batch;
    uint32_t L;
    uint32_t d;
    uint32_t chi_in;
    uint32_t chi_out;
    float cutoff;
    uint32_t flags;
    uint32_t want_ent;
    uint32_t want_disc;
    uint32_t want_norm;
    uint64_t scratch_stride;
} gpu_canon_params;
_Static_assert(sizeof(gpu_canon_params) == 48u, "gpu_canon_params size");

typedef struct gpu_mpo_apply_params {
    uint32_t batch;
    uint32_t L;
    uint32_t d;
    uint32_t chi_in;
    uint32_t chi_out;
    uint32_t dw;
    float cutoff;
    uint32_t flags;
    uint32_t want_disc;
    uint32_t pad0;
    uint64_t scratch_stride;
} gpu_mpo_apply_params;
_Static_assert(sizeof(gpu_mpo_apply_params) == 48u, "gpu_mpo_apply_params size");

typedef struct gpu_tebd_params {
    uint32_t batch;
    uint32_t L;
    uint32_t d;
    uint32_t chi;
    float cutoff;
    uint32_t flags;
    uint32_t parity;    // 0 = even bonds (0,2,...), 1 = odd bonds (1,3,...)
    uint32_t n_bonds;   // bonds active in this parity layer
    uint32_t save_ent;
    uint32_t save_disc;
    uint64_t scratch_stride;
} gpu_tebd_params;
_Static_assert(sizeof(gpu_tebd_params) == 48u, "gpu_tebd_params size");

typedef struct gpu_heff_params {
    uint32_t batch;
    uint32_t d;
    uint32_t chi;
    uint32_t dw;
    uint32_t flags;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t pad0;
} gpu_heff_params;
_Static_assert(sizeof(gpu_heff_params) == 32u, "gpu_heff_params size");

typedef struct gpu_dmrg_params {
    uint32_t batch;
    uint32_t L;
    uint32_t d;
    uint32_t chi;
    uint32_t dw;
    uint32_t n_sweeps;
    uint32_t lanczos_iters;
    float cutoff;
    uint32_t flags;
    uint32_t want_sw_e;
    uint32_t want_ent;
    uint32_t pad0;
    uint64_t scratch_stride;
} gpu_dmrg_params;
_Static_assert(sizeof(gpu_dmrg_params) == 56u, "gpu_dmrg_params size");

// ---------------------------------------------------------------------------
// Runtime-Compiled MSL Shaders (MTLMathModeSafe, Zero Apple Compute Deps)
// ---------------------------------------------------------------------------

static NSString *tns_msl_part1(void)
{
    return @
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "\n"
    "#define TNS_EPS 1.1920928955078125e-7f\n"
    "#define TNS_FLAG_COMPLEX     (1u << 0)\n"
    "#define TNS_FLAG_MPO_BATCHED (1u << 1)\n"
    "#define TNS_FLAG_NORMALIZE   (1u << 2)\n"
    "#define TNS_FLAG_RIGHT_CANON (1u << 3)\n"
    "#define TNS_FLAG_IMAG_TIME   (1u << 4)\n"
    "#define TNS_FLAG_ASYMM_SPLIT (1u << 5)\n"
    "\n"
    "struct TnsState {\n"
    "    atomic_uint err;\n"
    "    float nrm_scale;\n"
    "    float nrm_hi;\n"
    "    float nrm_lo;\n"
    "    float nrm_pk;\n"
    "    float aux_val;\n"
    "    uint pad0;\n"
    "    uint pad1;\n"
    "};\n"
    "\n"
    "struct SumParams {\n"
    "    ulong count;\n"
    "    uint cpx;\n"
    "    uint n_tgs;\n"
    "    uint has_summary;\n"
    "    uint aux_mode;\n"
    "    uint aux_n;\n"
    "    uint aux_cpx;\n"
    "};\n"
    "\n"
    "struct ExpectParams {\n"
    "    uint batch, L, d, chi, dw, corr_site_i, flags;\n"
    "    uint has_phi, has_mpo, has_op2;\n"
    "    uint want_ov, want_ex, want_var, want_loc, want_corr, mid_site;\n"
    "    ulong scratch_stride;\n"
    "};\n"
    "\n"
    "struct CanonParams {\n"
    "    uint batch, L, d, chi_in, chi_out;\n"
    "    float cutoff;\n"
    "    uint flags, want_ent, want_disc, want_norm;\n"
    "    ulong scratch_stride;\n"
    "};\n"
    "\n"
    "struct MpoApplyParams {\n"
    "    uint batch, L, d, chi_in, chi_out, dw;\n"
    "    float cutoff;\n"
    "    uint flags, want_disc, pad0;\n"
    "    ulong scratch_stride;\n"
    "};\n"
    "\n"
    "struct TebdParams {\n"
    "    uint batch, L, d, chi;\n"
    "    float cutoff;\n"
    "    uint flags, parity, n_bonds, save_ent, save_disc;\n"
    "    ulong scratch_stride;\n"
    "};\n"
    "\n"
    "struct HeffParams {\n"
    "    uint batch, d, chi, dw, flags, tiles_x, tiles_y, pad0;\n"
    "};\n"
    "\n"
    "struct DmrgParams {\n"
    "    uint batch, L, d, chi, dw, n_sweeps, lanczos_iters;\n"
    "    float cutoff;\n"
    "    uint flags, want_sw_e, want_ent, pad0;\n"
    "    ulong scratch_stride;\n"
    "};\n"
    "\n"
    "inline void flag_err(device TnsState *st, uint bits) {\n"
    "    atomic_fetch_or_explicit(&st->err, bits, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "inline float hypot_safe(float a, float b) {\n"
    "    float aa = fabs(a), bb = fabs(b);\n"
    "    float mx = max(aa, bb);\n"
    "    if (mx == 0.0f) return 0.0f;\n"
    "    float ra = aa / mx, rb = bb / mx;\n"
    "    return mx * sqrt(ra * ra + rb * rb);\n"
    "}\n"
    "\n"
    "inline float2 two_sum_add(float2 acc, float x) {\n"
    "    float s = acc.x + x;\n"
    "    float v = s - acc.x;\n"
    "    float e = (acc.x - (s - v)) + (x - v);\n"
    "    return float2(s, acc.y + e);\n"
    "}\n"
    "\n"
    "inline float2 two_sum_merge(float2 a, float2 b) {\n"
    "    float2 r = two_sum_add(a, b.x);\n"
    "    r.y += b.y;\n"
    "    return r;\n"
    "}\n"
    "\n"
    "inline void givens_dev(float a, float b, thread float &c, thread float &s, thread float &r) {\n"
    "    if (b == 0.0f) { c = 1.0f; s = 0.0f; r = a; return; }\n"
    "    if (a == 0.0f) { c = 0.0f; s = (b >= 0.0f) ? 1.0f : -1.0f; r = fabs(b); return; }\n"
    "    float rr = hypot_safe(a, b);\n"
    "    c = a / rr; s = b / rr; r = rr;\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Utility, Finiteness & Overflow-Proof [FLT_MIN, FLT_MAX] Summary Kernels\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void tns_zero_state(device TnsState *st [[buffer(0)]]) {\n"
    "    atomic_store_explicit(&st->err, 0u, memory_order_relaxed);\n"
    "    st->nrm_scale = 0.0f;\n"
    "    st->nrm_hi = 0.0f;\n"
    "    st->nrm_lo = 0.0f;\n"
    "    st->nrm_pk = 0.0f;\n"
    "    st->aux_val = 0.0f;\n"
    "    st->pad0 = 0u;\n"
    "    st->pad1 = 0u;\n"
    "}\n"
    "\n"
    "kernel void tns_copy_f32(\n"
    "    device const float *src [[buffer(0)]],\n"
    "    device float *dst [[buffer(1)]],\n"
    "    constant ulong &count [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint gsz [[threads_per_grid]])\n"
    "{\n"
    "    for (ulong i = gid; i < count; i += gsz) dst[i] = src[i];\n"
    "}\n"
    "\n"
    "kernel void tns_zero_f32(\n"
    "    device float *dst [[buffer(0)]],\n"
    "    constant ulong &count [[buffer(1)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint gsz [[threads_per_grid]])\n"
    "{\n"
    "    for (ulong i = gid; i < count; i += gsz) dst[i] = 0.0f;\n"
    "}\n"
    "\n"
    "kernel void tns_check_finite_f32(\n"
    "    device const float *buf [[buffer(0)]],\n"
    "    device TnsState *st [[buffer(1)]],\n"
    "    constant ulong &count [[buffer(2)]],\n"
    "    uint gid [[thread_position_in_grid]],\n"
    "    uint gsz [[threads_per_grid]])\n"
    "{\n"
    "    uint bad = 0u;\n"
    "    for (ulong i = gid; i < count; i += gsz) {\n"
    "        if (!isfinite(buf[i])) { bad = 1u; break; }\n"
    "    }\n"
    "    uint any_b = simd_or(bad);\n"
    "    if (any_b != 0u) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "kernel void tns_sum_pass1_f32(\n"
    "    device const float *data [[buffer(0)]],\n"
    "    device float *red_mx [[buffer(1)]],\n"
    "    device TnsState *st [[buffer(2)]],\n"
    "    constant SumParams &P [[buffer(3)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint ntgs [[threadgroups_per_grid]])\n"
    "{\n"
    "    threadgroup float sm[8];\n"
    "    threadgroup uint sb[8];\n"
    "    ulong nf = P.cpx != 0u ? (2ul * P.count) : P.count;\n"
    "    ulong gidx = (ulong)tgid * 256ul + (ulong)tid;\n"
    "    ulong gstr = (ulong)ntgs * 256ul;\n"
    "    float lm = 0.0f;\n"
    "    uint lb = 0u;\n"
    "    for (ulong i = gidx; i < nf; i += gstr) {\n"
    "        float x = data[i];\n"
    "        if (!isfinite(x)) lb = 1u;\n"
    "        else lm = max(lm, fabs(x));\n"
    "    }\n"
    "    float smx = simd_max(lm);\n"
    "    uint sbd = simd_or(lb);\n"
    "    if (sid == 0u) { sm[sg] = smx; sb[sg] = sbd; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float gm = 0.0f;\n"
    "        uint gb = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) { gm = max(gm, sm[k]); gb |= sb[k]; }\n"
    "        red_mx[tgid] = gm;\n"
    "        if (gb != 0u) flag_err(st, 1u);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void tns_sum_pass2_f32(\n"
    "    device const float *data [[buffer(0)]],\n"
    "    device const float *red_mx [[buffer(1)]],\n"
    "    device float4 *red_sq [[buffer(2)]],\n"
    "    device TnsState *st [[buffer(3)]],\n"
    "    constant SumParams &P [[buffer(4)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint tgid [[threadgroup_position_in_grid]],\n"
    "    uint ntgs [[threadgroups_per_grid]])\n"
    "{\n"
    "    threadgroup float sm[8];\n"
    "    threadgroup float2 ss[8];\n"
    "    threadgroup float sp[8];\n"
    "    float lmx = 0.0f;\n"
    "    for (uint i = tid; i < P.n_tgs; i += 256u) lmx = max(lmx, red_mx[i]);\n"
    "    float sgmx = simd_max(lmx);\n"
    "    if (sid == 0u) sm[sg] = sgmx;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float sc = 0.0f;\n"
    "    for (uint k = 0u; k < 8u; k++) sc = max(sc, sm[k]);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tgid == 0u && tid == 0u) st->nrm_scale = sc;\n"
    "    float2 acc = float2(0.0f, 0.0f);\n"
    "    float pk = 0.0f;\n"
    "    if (sc > 0.0f && isfinite(sc)) {\n"
    "        ulong gidx = (ulong)tgid * 256ul + (ulong)tid;\n"
    "        ulong gstr = (ulong)ntgs * 256ul;\n"
    "        if (P.cpx != 0u) {\n"
    "            for (ulong i = gidx; i < P.count; i += gstr) {\n"
    "                float xr = data[2ul * i] / sc;\n"
    "                float xi = data[2ul * i + 1ul] / sc;\n"
    "                float m2 = xr * xr + xi * xi;\n"
    "                acc = two_sum_add(acc, m2);\n"
    "                pk = max(pk, m2);\n"
    "            }\n"
    "        } else {\n"
    "            for (ulong i = gidx; i < P.count; i += gstr) {\n"
    "                float xr = data[i] / sc;\n"
    "                float m2 = xr * xr;\n"
    "                acc = two_sum_add(acc, m2);\n"
    "                pk = max(pk, m2);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    float hi = simd_sum(acc.x);\n"
    "    float lo = simd_sum(acc.y);\n"
    "    float spk = simd_max(pk);\n"
    "    if (sid == 0u) { ss[sg] = float2(hi, lo); sp[sg] = spk; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float2 tot = float2(0.0f, 0.0f);\n"
    "        float gpk = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            tot = two_sum_merge(tot, ss[k]);\n"
    "            gpk = max(gpk, sp[k]);\n"
    "        }\n"
    "        red_sq[tgid] = float4(tot.x, tot.y, gpk, 0.0f);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void tns_sum_finalize_f32(\n"
    "    device const float4 *red_sq [[buffer(0)]],\n"
    "    device const float *aux_buf [[buffer(1)]],\n"
    "    device TnsState *st [[buffer(2)]],\n"
    "    device float *summary_out [[buffer(3)]],\n"
    "    constant SumParams &P [[buffer(4)]],\n"
    "    uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (tid != 0u) return;\n"
    "    float2 tot = float2(0.0f, 0.0f);\n"
    "    float gpk = 0.0f;\n"
    "    for (uint i = 0u; i < P.n_tgs; i++) {\n"
    "        float4 v = red_sq[i];\n"
    "        tot = two_sum_merge(tot, float2(v.x, v.y));\n"
    "        gpk = max(gpk, v.z);\n"
    "    }\n"
    "    st->nrm_hi = tot.x;\n"
    "    st->nrm_lo = tot.y;\n"
    "    st->nrm_pk = gpk;\n"
    "    float aux_v = 0.0f;\n"
    "    if (P.aux_mode == 1u && P.aux_n > 0u) {\n"
    "        float2 as = float2(0.0f, 0.0f);\n"
    "        for (uint i = 0u; i < P.aux_n; i++) {\n"
    "            float v = aux_buf[P.aux_cpx != 0u ? (2u * i) : i];\n"
    "            if (!isfinite(v)) flag_err(st, 1u);\n"
    "            else as = two_sum_add(as, v);\n"
    "        }\n"
    "        aux_v = (as.x + as.y) / (float)P.aux_n;\n"
    "    } else if (P.aux_mode == 2u && P.aux_n > 0u) {\n"
    "        for (uint i = 0u; i < P.aux_n; i++) {\n"
    "            float v = aux_buf[i];\n"
    "            if (!isfinite(v)) flag_err(st, 1u);\n"
    "            else aux_v = max(aux_v, v);\n"
    "        }\n"
    "    }\n"
    "    st->aux_val = aux_v;\n"
    "    if (P.has_summary != 0u) {\n"
    "        uint eb = atomic_load_explicit(&st->err, memory_order_relaxed);\n"
    "        float sc = st->nrm_scale;\n"
    "        float sum_s = tot.x + tot.y;\n"
    "        float rms = (P.count > 0ul && sc > 0.0f && isfinite(sum_s) && sum_s >= 0.0f)\n"
    "                    ? (sc * sqrt(sum_s / (float)P.count)) : 0.0f;\n"
    "        float pk = (sc > 0.0f && isfinite(gpk) && gpk >= 0.0f) ? (sc * sqrt(gpk)) : 0.0f;\n"
    "        if (!isfinite(rms) || !isfinite(pk)) eb |= 1u;\n"
    "        summary_out[0] = rms;\n"
    "        summary_out[1] = pk;\n"
    "        summary_out[2] = aux_v;\n"
    "        summary_out[3] = ((eb & 1u) != 0u) ? 1.0f : (((eb & 2u) != 0u) ? 2.0f : 0.0f);\n"
    "    }\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Parallel 128-Thread Device Building Blocks (QR, Golub-Kahan SVD, TQL2)\n"
    "// Every loop-exit barrier is strictly uniform across all 4 simdgroups.\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "// 4-simdgroup reduction helpers using threadgroup float sh_r[8]\n"
    "inline float tg_sum4(float v, uint sid, uint sg, threadgroup float *sh_r) {\n"
    "    float s = simd_sum(v);\n"
    "    if (sid == 0u) sh_r[sg] = s;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float tot = sh_r[0] + sh_r[1] + sh_r[2] + sh_r[3];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return tot;\n"
    "}\n"
    "\n"
    "inline float tg_max4(float v, uint sid, uint sg, threadgroup float *sh_r) {\n"
    "    float m = simd_max(v);\n"
    "    if (sid == 0u) sh_r[sg] = m;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float tot = max(max(sh_r[0], sh_r[1]), max(sh_r[2], sh_r[3]));\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return tot;\n"
    "}\n"
    "\n"
    "inline uint tg_or4(uint v, uint sid, uint sg, threadgroup uint *sh_u) {\n"
    "    uint o = simd_or(v);\n"
    "    if (sid == 0u) sh_u[sg] = o;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint tot = sh_u[0] | sh_u[1] | sh_u[2] | sh_u[3];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return tot;\n"
    "}\n"
    "\n"
    "// Parallel 128-thread thin Householder QR on device A[m, n] (m >= n) -> Q in A, R[n, n].\n"
    "// smem[4608], sh_tau[256], sh_r[8], sh_u[8] in threadgroup memory.\n"
    "inline uint dev_qr_f32(\n"
    "    uint m, uint n, device float *A, device float *R,\n"
    "    threadgroup float *smem, threadgroup float *sh_tau,\n"
    "    threadgroup float *sh_r, threadgroup uint *sh_u,\n"
    "    uint tid, uint sid, uint sg)\n"
    "{\n"
    "    float lmx = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    ulong mn = (ulong)m * n;\n"
    "    uint ld = m | 1u;\n"
    "    bool use_sram = (m <= 256u && (ulong)ld * n <= 4352ul);\n"
    "    if (use_sram) {\n"
    "        threadgroup float *S = smem;\n"
    "        threadgroup float *sh_v = smem + ld * n;\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            float x = A[idx];\n"
    "            if (!isfinite(x)) bad = 1u;\n"
    "            else lmx = max(lmx, fabs(x));\n"
    "            uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "            S[c * ld + r] = x;\n"
    "        }\n"
    "        if (tg_or4(bad, sid, sg, sh_u) != 0u) return 1u;\n"
    "        float sc = tg_max4(lmx, sid, sg, sh_r);\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) R[idx] = 0.0f;\n"
    "        if (sc == 0.0f) {\n"
    "            for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "                uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "                A[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            return 0u;\n"
    "        }\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint c = (uint)(idx / m), r = (uint)(idx - (ulong)c * m);\n"
    "            S[c * ld + r] /= sc;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint k = 0u; k < n; k++) {\n"
    "            threadgroup float *Sk = S + k * ld;\n"
    "            float ln2 = 0.0f;\n"
    "            for (uint i = k + tid; i < m; i += 128u) { float x = Sk[i]; ln2 = fma(x, x, ln2); }\n"
    "            float nrm = sqrt(tg_sum4(ln2, sid, sg, sh_r));\n"
    "            if (nrm > 0.0f) {\n"
    "                float x0 = Sk[k];\n"
    "                float alpha = (x0 >= 0.0f) ? -nrm : nrm;\n"
    "                float v0 = x0 - alpha;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (tid == 0u) { Sk[k] = alpha; sh_v[k] = 1.0f; }\n"
    "                float lv2 = 0.0f;\n"
    "                for (uint i = k + 1u + tid; i < m; i += 128u) {\n"
    "                    float vi = Sk[i] / v0;\n"
    "                    Sk[i] = vi;\n"
    "                    sh_v[i] = vi;\n"
    "                    lv2 = fma(vi, vi, lv2);\n"
    "                }\n"
    "                float tk = 2.0f / (1.0f + tg_sum4(lv2, sid, sg, sh_r));\n"
    "                if (tid == 0u) sh_tau[k] = tk;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint n_cols = n - (k + 1u);\n"
    "                uint sub = tid & 3u;\n"
    "                for (uint cg = (tid >> 2); cg < n_cols; cg += 32u) {\n"
    "                    threadgroup float *Sj = S + (k + 1u + cg) * ld;\n"
    "                    float dot = 0.0f;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) dot = fma(sh_v[i], Sj[i], dot);\n"
    "                    dot += simd_shuffle_xor(dot, 1u);\n"
    "                    dot += simd_shuffle_xor(dot, 2u);\n"
    "                    float fac = tk * dot;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) Sj[i] = fma(-fac, sh_v[i], Sj[i]);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            } else {\n"
    "                if (tid == 0u) sh_tau[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        uint rbad = 0u;\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            float rv = (c >= r) ? (S[c * ld + r] * sc) : 0.0f;\n"
    "            if (!isfinite(rv)) rbad = 1u;\n"
    "            R[idx] = rv;\n"
    "        }\n"
    "        if (tg_or4(rbad, sid, sg, sh_u) != 0u) return 1u;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (int kk = (int)n - 1; kk >= 0; kk--) {\n"
    "            uint k = (uint)kk;\n"
    "            float tk = sh_tau[k];\n"
    "            threadgroup float *Sk = S + k * ld;\n"
    "            for (uint i = k + 1u + tid; i < m; i += 128u) sh_v[i] = Sk[i];\n"
    "            if (tid == 0u) sh_v[k] = 1.0f;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint i = tid; i < m; i += 128u) Sk[i] = (i == k) ? 1.0f : 0.0f;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tk != 0.0f) {\n"
    "                uint n_cols = n - k;\n"
    "                uint sub = tid & 3u;\n"
    "                for (uint cg = (tid >> 2); cg < n_cols; cg += 32u) {\n"
    "                    threadgroup float *Sj = S + (k + cg) * ld;\n"
    "                    float dot = 0.0f;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) dot = fma(sh_v[i], Sj[i], dot);\n"
    "                    dot += simd_shuffle_xor(dot, 1u);\n"
    "                    dot += simd_shuffle_xor(dot, 2u);\n"
    "                    float fac = tk * dot;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) Sj[i] = fma(-fac, sh_v[i], Sj[i]);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        for (uint k = tid; k < n; k += 128u) sh_v[k] = (R[(ulong)k * n + k] < 0.0f) ? -1.0f : 1.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) R[idx] *= sh_v[idx / n];\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "            A[idx] = S[c * ld + r] * sh_v[c];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        return 0u;\n"
    "    }\n"
    "    threadgroup float *sh_v = smem;\n"
    "    threadgroup float *sh_red = smem + 1024u;\n"
    "    for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "        float x = A[idx];\n"
    "        if (!isfinite(x)) bad = 1u;\n"
    "        else lmx = max(lmx, fabs(x));\n"
    "    }\n"
    "    if (tg_or4(bad, sid, sg, sh_u) != 0u) return 1u;\n"
    "    float sc = tg_max4(lmx, sid, sg, sh_r);\n"
    "    for (uint idx = tid; idx < n * n; idx += 128u) R[idx] = 0.0f;\n"
    "    if (sc == 0.0f) {\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "            A[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        return 0u;\n"
    "    }\n"
    "    for (ulong idx = tid; idx < mn; idx += 128ul) A[idx] /= sc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint k = 0u; k < n; k++) {\n"
    "        float ln2 = 0.0f;\n"
    "        for (uint i = k + tid; i < m; i += 128u) {\n"
    "            float x = A[(ulong)i * n + k];\n"
    "            ln2 = fma(x, x, ln2);\n"
    "        }\n"
    "        float nrm = sqrt(tg_sum4(ln2, sid, sg, sh_r));\n"
    "        if (nrm > 0.0f) {\n"
    "            float x0 = A[(ulong)k * n + k];\n"
    "            float alpha = (x0 >= 0.0f) ? -nrm : nrm;\n"
    "            float v0 = x0 - alpha;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) { A[(ulong)k * n + k] = alpha; sh_v[k] = 1.0f; }\n"
    "            float lv2 = 0.0f;\n"
    "            for (uint i = k + 1u + tid; i < m; i += 128u) {\n"
    "                float vi = A[(ulong)i * n + k] / v0;\n"
    "                A[(ulong)i * n + k] = vi;\n"
    "                sh_v[i] = vi;\n"
    "                lv2 = fma(vi, vi, lv2);\n"
    "            }\n"
    "            float tk = 2.0f / (1.0f + tg_sum4(lv2, sid, sg, sh_r));\n"
    "            if (tid == 0u) sh_tau[k] = tk;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint j0 = k + 1u; j0 < n; j0 += 32u) {\n"
    "                uint j = j0 + sid;\n"
    "                float dot = 0.0f;\n"
    "                if (j < n) {\n"
    "                    for (uint i = k + sg; i < m; i += 4u) dot = fma(sh_v[i], A[(ulong)i * n + j], dot);\n"
    "                }\n"
    "                sh_red[sg * 32u + sid] = dot;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                float fac = tk * (sh_red[sid] + sh_red[32u + sid] + sh_red[64u + sid] + sh_red[96u + sid]);\n"
    "                if (j < n) {\n"
    "                    for (uint i = k + sg; i < m; i += 4u) A[(ulong)i * n + j] = fma(-fac, sh_v[i], A[(ulong)i * n + j]);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        } else {\n"
    "            if (tid == 0u) sh_tau[k] = 0.0f;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    uint rbad = 0u;\n"
    "    for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "        uint r = idx / n, c = idx - r * n;\n"
    "        float rv = (c >= r) ? (A[(ulong)r * n + c] * sc) : 0.0f;\n"
    "        if (!isfinite(rv)) rbad = 1u;\n"
    "        R[idx] = rv;\n"
    "    }\n"
    "    if (tg_or4(rbad, sid, sg, sh_u) != 0u) return 1u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (int kk = (int)n - 1; kk >= 0; kk--) {\n"
    "        uint k = (uint)kk;\n"
    "        float tk = sh_tau[k];\n"
    "        for (uint i = k + 1u + tid; i < m; i += 128u) sh_v[i] = A[(ulong)i * n + k];\n"
    "        if (tid == 0u) sh_v[k] = 1.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint i = tid; i < m; i += 128u) A[(ulong)i * n + k] = (i == k) ? 1.0f : 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tk != 0.0f) {\n"
    "            for (uint j0 = k; j0 < n; j0 += 32u) {\n"
    "                uint j = j0 + sid;\n"
    "                float dot = 0.0f;\n"
    "                if (j < n) {\n"
    "                    for (uint i = k + sg; i < m; i += 4u) dot = fma(sh_v[i], A[(ulong)i * n + j], dot);\n"
    "                }\n"
    "                sh_red[sg * 32u + sid] = dot;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                float fac = tk * (sh_red[sid] + sh_red[32u + sid] + sh_red[64u + sid] + sh_red[96u + sid]);\n"
    "                if (j < n) {\n"
    "                    for (uint i = k + sg; i < m; i += 4u) A[(ulong)i * n + j] = fma(-fac, sh_v[i], A[(ulong)i * n + j]);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint k = tid; k < n; k += 128u) sh_v[k] = (R[(ulong)k * n + k] < 0.0f) ? -1.0f : 1.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint idx = tid; idx < n * n; idx += 128u) R[idx] *= sh_v[idx / n];\n"
    "    for (ulong idx = tid; idx < mn; idx += 128ul) A[idx] *= sh_v[(uint)(idx % n)];\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return 0u;\n"
    "}\n"
    "\n"
    "// Parallel 128-thread real thin SVD: M[m, n] (m >= n) -> U[m, n], sh_d[n], Vt[n, n].\n"
    "// smem[4608] provides 100% SRAM path for m,n<=32, SRAM bidiag+Ut for m,n<=64, and coalesced fallback.\n"
    "// sh_cl aliases sh_taul and sh_cr aliases sh_taur prior to Golub-Kahan QR.\n"
    "inline uint dev_svd_real_f32(\n"
    "    uint m, uint n, uint need_k, device const float *M, device float *A,\n"
    "    device float *U, device float *Vt,\n"
    "    threadgroup float *smem,\n"
    "    threadgroup float *sh_d, threadgroup float *sh_e,\n"
    "    threadgroup float *sh_cl, threadgroup float *sh_sl,\n"
    "    threadgroup float *sh_cr, threadgroup float *sh_sr,\n"
    "    threadgroup float *sh_r, threadgroup uint *sh_u,\n"
    "    uint tid, uint sid, uint sg)\n"
    "{\n"
    "    float lmx = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    ulong mn = (ulong)m * n;\n"
    "    for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "        float x = M[idx];\n"
    "        if (!isfinite(x)) bad = 1u;\n"
    "        else lmx = max(lmx, fabs(x));\n"
    "    }\n"
    "    if (tg_or4(bad, sid, sg, sh_u) != 0u) return 1u;\n"
    "    float sc = tg_max4(lmx, sid, sg, sh_r);\n"
    "    if (sc == 0.0f) {\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "            U[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "        }\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            Vt[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "        }\n"
    "        for (uint i = tid; i < n; i += 128u) sh_d[i] = 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        return 0u;\n"
    "    }\n"
    "    threadgroup float *sh_taul = sh_cl;\n"
    "    threadgroup float *sh_taur = sh_cr;\n"
    "    for (uint i = tid; i < n; i += 128u) { sh_e[i] = 0.0f; sh_taul[i] = 0.0f; sh_taur[i] = 0.0f; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    if (n == 1u) {\n"
    "        float ln2 = 0.0f;\n"
    "        for (uint i = tid; i < m; i += 128u) { float x = M[i] / sc; ln2 = fma(x, x, ln2); }\n"
    "        float nrm = sqrt(tg_sum4(ln2, sid, sg, sh_r));\n"
    "        float s0 = nrm * sc;\n"
    "        if (!isfinite(s0)) return 1u;\n"
    "        if (tid == 0u) { sh_d[0] = s0; }\n"
    "        float mx = 0.0f; uint mi = 0u;\n"
    "        if (tid == 0u) {\n"
    "            for (uint i = 0u; i < m; i++) { float av = fabs(M[i]); if (av > mx) { mx = av; mi = i; } }\n"
    "            sh_r[0] = (mx > 0.0f && M[mi] < 0.0f) ? -1.0f : 1.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        float sgn = sh_r[0];\n"
    "        if (tid == 0u) Vt[0] = sgn;\n"
    "        float inv_n = (nrm > 0.0f) ? (sgn / nrm) : 0.0f;\n"
    "        for (uint i = tid; i < m; i += 128u) U[i] = (nrm > 0.0f) ? ((M[i] / sc) * inv_n) : ((i == 0u) ? 1.0f : 0.0f);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        return 0u;\n"
    "    }\n"
    "\n"
    "    (void)need_k;\n"
    "    uint ldn = n | 1u;\n"
    "    bool tier1 = (m <= 32u && n <= 32u);\n"
    "    bool tier2 = (!tier1 && m <= 256u && (ulong)m * ldn <= 4608ul);\n"
    "\n"
    "    // 1+2. 3-tier Householder bidiagonalization + U/Vt accumulation.\n"
    "    // tier1 (m,n<=32): As, Ut_s, Vt_s all resident in smem[0..3455] (zero device traffic!).\n"
    "    // tier2 (m*(n|1)<=4608, covers 64x64): SRAM bidiag + SRAM Ut_s + coalesced L1 Vt.\n"
    "    if (tier1 || tier2) {\n"
    "        threadgroup float *As = smem;\n"
    "        threadgroup float *sh_v = sh_sl; // sh_sl unused until Golub-Kahan QR\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "            As[r * ldn + c] = M[idx] / sc;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint k = 0u; k < n; k++) {\n"
    "            float ln2 = 0.0f;\n"
    "            for (uint i = k + tid; i < m; i += 128u) { float x = As[i * ldn + k]; ln2 = fma(x, x, ln2); }\n"
    "            float nrm = sqrt(tg_sum4(ln2, sid, sg, sh_r));\n"
    "            if (nrm > 0.0f) {\n"
    "                float x0 = As[k * ldn + k];\n"
    "                float alpha = (x0 >= 0.0f) ? -nrm : nrm;\n"
    "                float v0 = x0 - alpha;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (tid == 0u) { sh_d[k] = alpha; sh_v[k] = 1.0f; }\n"
    "                float lv2 = 0.0f;\n"
    "                for (uint i = k + 1u + tid; i < m; i += 128u) {\n"
    "                    float vi = As[i * ldn + k] / v0;\n"
    "                    As[i * ldn + k] = vi; sh_v[i] = vi;\n"
    "                    lv2 = fma(vi, vi, lv2);\n"
    "                }\n"
    "                float tk = 2.0f / (1.0f + tg_sum4(lv2, sid, sg, sh_r));\n"
    "                if (tid == 0u) sh_taul[k] = tk;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint n_cols = n - (k + 1u), sub = tid & 3u;\n"
    "                for (uint cg = (tid >> 2); cg < n_cols; cg += 32u) {\n"
    "                    uint j = k + 1u + cg;\n"
    "                    float dot = 0.0f;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) dot = fma(sh_v[i], As[i * ldn + j], dot);\n"
    "                    dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);\n"
    "                    float fac = tk * dot;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) As[i * ldn + j] = fma(-fac, sh_v[i], As[i * ldn + j]);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            } else {\n"
    "                if (tid == 0u) { sh_d[k] = 0.0f; sh_taul[k] = 0.0f; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (k + 1u < n) {\n"
    "                threadgroup float *Ark = As + k * ldn;\n"
    "                float rn2 = 0.0f;\n"
    "                for (uint j = k + 1u + tid; j < n; j += 128u) { float x = Ark[j]; rn2 = fma(x, x, rn2); }\n"
    "                float rn = sqrt(tg_sum4(rn2, sid, sg, sh_r));\n"
    "                if (rn > 0.0f && k + 2u < n) {\n"
    "                    float x0 = Ark[k + 1u];\n"
    "                    float alpha = (x0 >= 0.0f) ? -rn : rn;\n"
    "                    float v0 = x0 - alpha;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (tid == 0u) { sh_e[k] = alpha; sh_v[k + 1u] = 1.0f; }\n"
    "                    float lv2 = 0.0f;\n"
    "                    for (uint j = k + 2u + tid; j < n; j += 128u) {\n"
    "                        float vj = Ark[j] / v0;\n"
    "                        Ark[j] = vj; sh_v[j] = vj;\n"
    "                        lv2 = fma(vj, vj, lv2);\n"
    "                    }\n"
    "                    float tk = 2.0f / (1.0f + tg_sum4(lv2, sid, sg, sh_r));\n"
    "                    if (tid == 0u) sh_taur[k] = tk;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    uint n_rows = m - (k + 1u), sub = tid & 3u;\n"
    "                    for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                        threadgroup float *Ai = As + (k + 1u + rg) * ldn;\n"
    "                        float dot = 0.0f;\n"
    "                        for (uint j = k + 1u + sub; j < n; j += 4u) dot = fma(Ai[j], sh_v[j], dot);\n"
    "                        dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);\n"
    "                        float fac = tk * dot;\n"
    "                        for (uint j = k + 1u + sub; j < n; j += 4u) Ai[j] = fma(-fac, sh_v[j], Ai[j]);\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                } else {\n"
    "                    if (tid == 0u) { sh_e[k] = Ark[k + 1u]; sh_taur[k] = 0.0f; }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (tier1) {\n"
    "            threadgroup float *Ut_s = smem + 1152u;\n"
    "            threadgroup float *Vt_s = smem + 2304u;\n"
    "            for (uint idx = tid; idx < m * n; idx += 128u) {\n"
    "                uint r = idx / m, c = idx - r * m;\n"
    "                Ut_s[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "            }\n"
    "            for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "                uint r = idx / n, c = idx - r * n;\n"
    "                Vt_s[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (int kk = (int)n - 1; kk >= 0; kk--) {\n"
    "                uint k = (uint)kk;\n"
    "                float tk = sh_taul[k];\n"
    "                if (tk != 0.0f) {\n"
    "                    for (uint i = k + 1u + tid; i < m; i += 128u) sh_v[i] = As[i * ldn + k];\n"
    "                    if (tid == 0u) sh_v[k] = 1.0f;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    uint n_rows = n - k, sub = tid & 3u;\n"
    "                    for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                        threadgroup float *Ur = Ut_s + (k + rg) * m;\n"
    "                        float dot = 0.0f;\n"
    "                        for (uint i = k + sub; i < m; i += 4u) dot = fma(Ur[i], sh_v[i], dot);\n"
    "                        dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);\n"
    "                        float fac = tk * dot;\n"
    "                        for (uint i = k + sub; i < m; i += 4u) Ur[i] = fma(-fac, sh_v[i], Ur[i]);\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "            for (int kk = (int)n - 3; kk >= 0; kk--) {\n"
    "                uint k = (uint)kk;\n"
    "                float tk = sh_taur[k];\n"
    "                if (tk != 0.0f) {\n"
    "                    for (uint j = k + 2u + tid; j < n; j += 128u) sh_v[j] = As[k * ldn + j];\n"
    "                    if (tid == 0u) sh_v[k + 1u] = 1.0f;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    uint n_rows = n - (k + 1u), sub = tid & 3u;\n"
    "                    for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                        threadgroup float *Vr = Vt_s + (k + 1u + rg) * n;\n"
    "                        float dot = 0.0f;\n"
    "                        for (uint j = k + 1u + sub; j < n; j += 4u) dot = fma(Vr[j], sh_v[j], dot);\n"
    "                        dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);\n"
    "                        float fac = tk * dot;\n"
    "                        for (uint j = k + 1u + sub; j < n; j += 4u) Vr[j] = fma(-fac, sh_v[j], Vr[j]);\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "        } else {\n"
    "            for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "                uint r = (uint)(idx / m), c = (uint)(idx - (ulong)r * m);\n"
    "                U[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "            }\n"
    "            for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "                uint r = idx / n, c = idx - r * n;\n"
    "                Vt[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (int kk = (int)n - 1; kk >= 0; kk--) {\n"
    "                uint k = (uint)kk;\n"
    "                float tk = sh_taul[k];\n"
    "                if (tk != 0.0f) {\n"
    "                    for (uint i = k + 1u + tid; i < m; i += 128u) sh_v[i] = As[i * ldn + k];\n"
    "                    if (tid == 0u) sh_v[k] = 1.0f;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    uint n_rows = n - k, sub = tid & 3u;\n"
    "                    for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                        device float *Ur = U + (ulong)(k + rg) * m;\n"
    "                        float dot = 0.0f;\n"
    "                        for (uint i = k + sub; i < m; i += 4u) dot = fma(Ur[i], sh_v[i], dot);\n"
    "                        dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);\n"
    "                        float fac = tk * dot;\n"
    "                        for (uint i = k + sub; i < m; i += 4u) Ur[i] = fma(-fac, sh_v[i], Ur[i]);\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "            for (int kk = (int)n - 3; kk >= 0; kk--) {\n"
    "                uint k = (uint)kk;\n"
    "                float tk = sh_taur[k];\n"
    "                if (tk != 0.0f) {\n"
    "                    for (uint j = k + 2u + tid; j < n; j += 128u) sh_v[j] = As[k * ldn + j];\n"
    "                    if (tid == 0u) sh_v[k + 1u] = 1.0f;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    uint n_rows = n - (k + 1u), sub = tid & 3u;\n"
    "                    for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                        device float *Vr = Vt + (ulong)(k + 1u + rg) * n;\n"
    "                        float dot = 0.0f;\n"
    "                        for (uint j = k + 1u + sub; j < n; j += 4u) dot = fma(Vr[j], sh_v[j], dot);\n"
    "                        dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);\n"
    "                        float fac = tk * dot;\n"
    "                        for (uint j = k + 1u + sub; j < n; j += 4u) Vr[j] = fma(-fac, sh_v[j], Vr[j]);\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "            for (ulong idx = tid; idx < mn; idx += 128ul) smem[idx] = U[idx];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    } else {\n"
    "        // Tier 3 (n > 64 or m*(n|1) > 4608): coalesced device bidiag + Golub-Kahan QR.\n"
    "        threadgroup float *sh_v = smem;\n"
    "        threadgroup float *sh_red = smem + 1024u;\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) A[idx] = M[idx] / sc;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint k = 0u; k < n; k++) {\n"
    "            float ln2 = 0.0f;\n"
    "            for (uint i = k + tid; i < m; i += 128u) { float x = A[(ulong)i * n + k]; ln2 = fma(x, x, ln2); }\n"
    "            float nrm = sqrt(tg_sum4(ln2, sid, sg, sh_r));\n"
    "            if (nrm > 0.0f) {\n"
    "                float x0 = A[(ulong)k * n + k];\n"
    "                float alpha = (x0 >= 0.0f) ? -nrm : nrm;\n"
    "                float v0 = x0 - alpha;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (tid == 0u) { sh_d[k] = alpha; sh_v[k] = 1.0f; }\n"
    "                float lv2 = 0.0f;\n"
    "                for (uint i = k + 1u + tid; i < m; i += 128u) {\n"
    "                    float vi = A[(ulong)i * n + k] / v0;\n"
    "                    A[(ulong)i * n + k] = vi; sh_v[i] = vi;\n"
    "                    lv2 = fma(vi, vi, lv2);\n"
    "                }\n"
    "                float tk = 2.0f / (1.0f + tg_sum4(lv2, sid, sg, sh_r));\n"
    "                if (tid == 0u) sh_taul[k] = tk;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint j0 = k + 1u; j0 < n; j0 += 32u) {\n"
    "                    uint j = j0 + sid;\n"
    "                    float dot = 0.0f;\n"
    "                    if (j < n) { for (uint i = k + sg; i < m; i += 4u) dot = fma(sh_v[i], A[(ulong)i * n + j], dot); }\n"
    "                    sh_red[sg * 32u + sid] = dot;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    float fac = tk * (sh_red[sid] + sh_red[32u + sid] + sh_red[64u + sid] + sh_red[96u + sid]);\n"
    "                    if (j < n) { for (uint i = k + sg; i < m; i += 4u) A[(ulong)i * n + j] = fma(-fac, sh_v[i], A[(ulong)i * n + j]); }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            } else {\n"
    "                if (tid == 0u) { sh_d[k] = 0.0f; sh_taul[k] = 0.0f; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (k + 1u < n) {\n"
    "                float rn2 = 0.0f;\n"
    "                for (uint j = k + 1u + tid; j < n; j += 128u) { float x = A[(ulong)k * n + j]; rn2 = fma(x, x, rn2); }\n"
    "                float rn = sqrt(tg_sum4(rn2, sid, sg, sh_r));\n"
    "                if (rn > 0.0f && k + 2u < n) {\n"
    "                    float x0 = A[(ulong)k * n + (k + 1u)];\n"
    "                    float alpha = (x0 >= 0.0f) ? -rn : rn;\n"
    "                    float v0 = x0 - alpha;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (tid == 0u) { sh_e[k] = alpha; sh_v[k + 1u] = 1.0f; }\n"
    "                    float lv2 = 0.0f;\n"
    "                    for (uint j = k + 2u + tid; j < n; j += 128u) {\n"
    "                        float vj = A[(ulong)k * n + j] / v0;\n"
    "                        A[(ulong)k * n + j] = vj; sh_v[j] = vj;\n"
    "                        lv2 = fma(vj, vj, lv2);\n"
    "                    }\n"
    "                    float tk = 2.0f / (1.0f + tg_sum4(lv2, sid, sg, sh_r));\n"
    "                    if (tid == 0u) sh_taur[k] = tk;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    uint n_rows = m - (k + 1u), sub = tid & 3u;\n"
    "                    for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                        device float *Ai = A + (ulong)(k + 1u + rg) * n;\n"
    "                        float dot = 0.0f;\n"
    "                        for (uint j = k + 1u + sub; j < n; j += 4u) dot = fma(Ai[j], sh_v[j], dot);\n"
    "                        dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);\n"
    "                        float fac = tk * dot;\n"
    "                        for (uint j = k + 1u + sub; j < n; j += 4u) Ai[j] = fma(-fac, sh_v[j], Ai[j]);\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                } else {\n"
    "                    if (tid == 0u) { sh_e[k] = A[(ulong)k * n + (k + 1u)]; sh_taur[k] = 0.0f; }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / m), c = (uint)(idx - (ulong)r * m);\n"
    "            U[idx] = (r == c) ? 1.0f : 0.0f; // U stores transposed Ut[n, m]\n"
    "        }\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            Vt[idx] = (r == c) ? 1.0f : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (int kk = (int)n - 1; kk >= 0; kk--) {\n"
    "            uint k = (uint)kk;\n"
    "            float tk = sh_taul[k];\n"
    "            if (tk != 0.0f) {\n"
    "                for (uint i = k + 1u + tid; i < m; i += 128u) sh_v[i] = A[(ulong)i * n + k];\n"
    "                if (tid == 0u) sh_v[k] = 1.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint n_rows = n - k, sub = tid & 3u;\n"
    "                for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                    device float *Ur = U + (ulong)(k + rg) * m;\n"
    "                    float dot = 0.0f;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) dot = fma(Ur[i], sh_v[i], dot);\n"
    "                    dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);\n"
    "                    float fac = tk * dot;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) Ur[i] = fma(-fac, sh_v[i], Ur[i]);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        for (int kk = (int)n - 3; kk >= 0; kk--) {\n"
    "            uint k = (uint)kk;\n"
    "            float tk = sh_taur[k];\n"
    "            if (tk != 0.0f) {\n"
    "                for (uint j = k + 2u + tid; j < n; j += 128u) sh_v[j] = A[(ulong)k * n + j];\n"
    "                if (tid == 0u) sh_v[k + 1u] = 1.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint n_rows = n - (k + 1u), sub = tid & 3u;\n"
    "                for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                    device float *Vr = Vt + (ulong)(k + 1u + rg) * n;\n"
    "                    float dot = 0.0f;\n"
    "                    for (uint j = k + 1u + sub; j < n; j += 4u) dot = fma(Vr[j], sh_v[j], dot);\n"
    "                    dot += simd_shuffle_xor(dot, 1u); dot += simd_shuffle_xor(dot, 2u);\n"
    "                    float fac = tk * dot;\n"
    "                    for (uint j = k + 1u + sub; j < n; j += 4u) Vr[j] = fma(-fac, sh_v[j], Vr[j]);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // 3. Implicit Golub-Kahan QR (strictly uniform loop-exit barriers!)\n"
    "    if (n > 1u) {\n"
    "        if (tid == 0u) {\n"
    "            float bmax = 0.0f;\n"
    "            for (uint i = 0u; i < n; i++) {\n"
    "                bmax = max(bmax, fabs(sh_d[i]));\n"
    "                if (i + 1u < n) bmax = max(bmax, fabs(sh_e[i]));\n"
    "            }\n"
    "            sh_r[4] = bmax;\n"
    "            sh_u[4] = n - 1u;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint max_it = 60u * n;\n"
    "        for (uint iter = 0u; iter < max_it; iter++) {\n"
    "            if (tid == 0u) {\n"
    "                float bmax = sh_r[4];\n"
    "                uint q = sh_u[4];\n"
    "                uint mode = 0u, p = 0u;\n"
    "                if (bmax > 0.0f && q > 0u) {\n"
    "                    for (uint i = 0u; i < q; i++) {\n"
    "                        float th = TNS_EPS * (fabs(sh_d[i]) + fabs(sh_d[i + 1u]));\n"
    "                        if (fabs(sh_e[i]) <= th || fabs(sh_e[i]) <= 1.17549435e-38f * 64.0f) sh_e[i] = 0.0f;\n"
    "                    }\n"
    "                    while (q > 0u && sh_e[q - 1u] == 0.0f) q--;\n"
    "                    sh_u[4] = q;\n"
    "                    if (q > 0u) {\n"
    "                        p = q;\n"
    "                        while (p > 0u && sh_e[p - 1u] != 0.0f) p--;\n"
    "                        uint z_k = q;\n"
    "                        for (uint k = p; k < q; k++) {\n"
    "                            if (fabs(sh_d[k]) <= TNS_EPS * bmax) { z_k = k; break; }\n"
    "                        }\n"
    "                        if (z_k < q) {\n"
    "                            mode = 2u; p = z_k;\n"
    "                            sh_d[z_k] = 0.0f;\n"
    "                            float f = sh_e[z_k]; sh_e[z_k] = 0.0f;\n"
    "                            for (uint j = z_k + 1u; j <= q; j++) {\n"
    "                                float c, s, r;\n"
    "                                givens_dev(sh_d[j], f, c, s, r);\n"
    "                                sh_d[j] = r;\n"
    "                                if (j < q) { f = -s * sh_e[j]; sh_e[j] = c * sh_e[j]; }\n"
    "                                sh_cl[j] = c; sh_sl[j] = s;\n"
    "                            }\n"
    "                        } else if (fabs(sh_d[q]) <= TNS_EPS * bmax) {\n"
    "                            mode = 3u;\n"
    "                            sh_d[q] = 0.0f;\n"
    "                            float f = sh_e[q - 1u]; sh_e[q - 1u] = 0.0f;\n"
    "                            for (int jj = (int)q - 1; jj >= (int)p; jj--) {\n"
    "                                uint j = (uint)jj;\n"
    "                                float c, s, r;\n"
    "                                givens_dev(sh_d[j], f, c, s, r);\n"
    "                                sh_d[j] = r;\n"
    "                                if (j > p) { f = -s * sh_e[j - 1u]; sh_e[j - 1u] = c * sh_e[j - 1u]; }\n"
    "                                sh_cr[j] = c; sh_sr[j] = s;\n"
    "                            }\n"
    "                        } else {\n"
    "                            mode = 1u;\n"
    "                            float dq = sh_d[q], dq1 = sh_d[q - 1u], eq1 = sh_e[q - 1u];\n"
    "                            float eq2 = (q >= p + 2u) ? sh_e[q - 2u] : 0.0f;\n"
    "                            float s2 = max(max(fabs(dq), fabs(dq1)), max(fabs(eq1), fabs(eq2)));\n"
    "                            float mu = 0.0f;\n"
    "                            if (s2 > 0.0f) {\n"
    "                                float adq = dq / s2, adq1 = dq1 / s2, aeq1 = eq1 / s2, aeq2 = eq2 / s2;\n"
    "                                float t11 = adq1 * adq1 + aeq2 * aeq2;\n"
    "                                float t22 = adq * adq + aeq1 * aeq1;\n"
    "                                float t12 = adq1 * aeq1;\n"
    "                                float del = 0.5f * (t11 - t22);\n"
    "                                float hr = hypot_safe(del, t12);\n"
    "                                float den = del + ((del >= 0.0f) ? hr : -hr);\n"
    "                                mu = t22 - ((den != 0.0f) ? ((t12 * t12) / den) : 0.0f);\n"
    "                            }\n"
    "                            float shift = (mu > 0.0f && s2 > 0.0f) ? (sqrt(mu) * s2) : 0.0f;\n"
    "                            float sp = max(max(fabs(sh_d[p]), fabs(sh_e[p])), shift);\n"
    "                            float dp_s = (sp > 0.0f) ? (sh_d[p] / sp) : 0.0f;\n"
    "                            float ep_s = (sp > 0.0f) ? (sh_e[p] / sp) : 0.0f;\n"
    "                            float sh_s = (sp > 0.0f) ? (shift / sp) : 0.0f;\n"
    "                            float y = (dp_s - sh_s) * (dp_s + sh_s), z = dp_s * ep_s;\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c, s, r;\n"
    "                                givens_dev(y, z, c, s, r);\n"
    "                                if (k > p) sh_e[k - 1u] = r;\n"
    "                                float dk = sh_d[k], ek = sh_e[k], dk1 = sh_d[k + 1u];\n"
    "                                float n_dk = c * dk + s * ek;\n"
    "                                float n_ek = -s * dk + c * ek;\n"
    "                                float bulge = s * dk1;\n"
    "                                float n_dk1 = c * dk1;\n"
    "                                sh_cr[k] = c; sh_sr[k] = s;\n"
    "                                givens_dev(n_dk, bulge, c, s, r);\n"
    "                                sh_d[k] = r;\n"
    "                                y = c * n_ek + s * n_dk1;\n"
    "                                sh_d[k + 1u] = -s * n_ek + c * n_dk1;\n"
    "                                if (k + 1u < q) { z = s * sh_e[k + 1u]; sh_e[k + 1u] = c * sh_e[k + 1u]; }\n"
    "                                else sh_e[k] = y;\n"
    "                                sh_cl[k] = c; sh_sl[k] = s;\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                sh_u[5] = mode; sh_u[6] = p; sh_u[7] = q;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint mode = sh_u[5], p = sh_u[6], q = sh_u[7];\n"
    "            if (mode == 0u) break;\n"
    "            if (tier1) {\n"
    "                threadgroup float *Ut_s = smem + 1152u;\n"
    "                threadgroup float *Vt_s = smem + 2304u;\n"
    "                if (mode == 1u) {\n"
    "                    if (tid < 64u) {\n"
    "                        for (uint col = tid; col < n; col += 64u) {\n"
    "                            float v0 = Vt_s[p * n + col];\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c = sh_cr[k], s = sh_sr[k];\n"
    "                                float v1 = Vt_s[(k + 1u) * n + col];\n"
    "                                Vt_s[k * n + col] = fma(c, v0, s * v1);\n"
    "                                v0 = fma(-s, v0, c * v1);\n"
    "                            }\n"
    "                            Vt_s[q * n + col] = v0;\n"
    "                        }\n"
    "                    } else {\n"
    "                        for (uint row = tid - 64u; row < m; row += 64u) {\n"
    "                            float u0 = Ut_s[p * m + row];\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c = sh_cl[k], s = sh_sl[k];\n"
    "                                float u1 = Ut_s[(k + 1u) * m + row];\n"
    "                                Ut_s[k * m + row] = fma(c, u0, s * u1);\n"
    "                                u0 = fma(-s, u0, c * u1);\n"
    "                            }\n"
    "                            Ut_s[q * m + row] = u0;\n"
    "                        }\n"
    "                    }\n"
    "                } else if (mode == 2u) {\n"
    "                    for (uint row = tid; row < m; row += 128u) {\n"
    "                        float uk = Ut_s[p * m + row];\n"
    "                        for (uint j = p + 1u; j <= q; j++) {\n"
    "                            float c = sh_cl[j], s = sh_sl[j];\n"
    "                            float uj = Ut_s[j * m + row];\n"
    "                            Ut_s[j * m + row] = fma(s, uk, c * uj);\n"
    "                            uk = fma(c, uk, -s * uj);\n"
    "                        }\n"
    "                        Ut_s[p * m + row] = uk;\n"
    "                    }\n"
    "                } else if (mode == 3u) {\n"
    "                    for (uint col = tid; col < n; col += 128u) {\n"
    "                        float vq = Vt_s[q * n + col];\n"
    "                        for (int jj = (int)q - 1; jj >= (int)p; jj--) {\n"
    "                            uint j = (uint)jj;\n"
    "                            float c = sh_cr[j], s = sh_sr[j];\n"
    "                            float vj = Vt_s[j * n + col];\n"
    "                            Vt_s[j * n + col] = fma(c, vj, s * vq);\n"
    "                            vq = fma(-s, vj, c * vq);\n"
    "                        }\n"
    "                        Vt_s[q * n + col] = vq;\n"
    "                    }\n"
    "                }\n"
    "            } else if (tier2) {\n"
    "                threadgroup float *Ut_s = smem;\n"
    "                if (mode == 1u) {\n"
    "                    if (tid < 64u) {\n"
    "                        for (uint col = tid; col < n; col += 64u) {\n"
    "                            float v0 = Vt[(ulong)p * n + col];\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c = sh_cr[k], s = sh_sr[k];\n"
    "                                float v1 = Vt[(ulong)(k + 1u) * n + col];\n"
    "                                Vt[(ulong)k * n + col] = fma(c, v0, s * v1);\n"
    "                                v0 = fma(-s, v0, c * v1);\n"
    "                            }\n"
    "                            Vt[(ulong)q * n + col] = v0;\n"
    "                        }\n"
    "                    } else {\n"
    "                        for (uint row = tid - 64u; row < m; row += 64u) {\n"
    "                            float u0 = Ut_s[p * m + row];\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c = sh_cl[k], s = sh_sl[k];\n"
    "                                float u1 = Ut_s[(k + 1u) * m + row];\n"
    "                                Ut_s[k * m + row] = fma(c, u0, s * u1);\n"
    "                                u0 = fma(-s, u0, c * u1);\n"
    "                            }\n"
    "                            Ut_s[q * m + row] = u0;\n"
    "                        }\n"
    "                    }\n"
    "                } else if (mode == 2u) {\n"
    "                    for (uint row = tid; row < m; row += 128u) {\n"
    "                        float uk = Ut_s[p * m + row];\n"
    "                        for (uint j = p + 1u; j <= q; j++) {\n"
    "                            float c = sh_cl[j], s = sh_sl[j];\n"
    "                            float uj = Ut_s[j * m + row];\n"
    "                            Ut_s[j * m + row] = fma(s, uk, c * uj);\n"
    "                            uk = fma(c, uk, -s * uj);\n"
    "                        }\n"
    "                        Ut_s[p * m + row] = uk;\n"
    "                    }\n"
    "                } else if (mode == 3u) {\n"
    "                    for (uint col = tid; col < n; col += 128u) {\n"
    "                        float vq = Vt[(ulong)q * n + col];\n"
    "                        for (int jj = (int)q - 1; jj >= (int)p; jj--) {\n"
    "                            uint j = (uint)jj;\n"
    "                            float c = sh_cr[j], s = sh_sr[j];\n"
    "                            float vj = Vt[(ulong)j * n + col];\n"
    "                            Vt[(ulong)j * n + col] = fma(c, vj, s * vq);\n"
    "                            vq = fma(-s, vj, c * vq);\n"
    "                        }\n"
    "                        Vt[(ulong)q * n + col] = vq;\n"
    "                    }\n"
    "                }\n"
    "            } else {\n"
    "                if (mode == 1u) {\n"
    "                    if (tid < 64u) {\n"
    "                        for (uint col = tid; col < n; col += 64u) {\n"
    "                            float v0 = Vt[(ulong)p * n + col];\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c = sh_cr[k], s = sh_sr[k];\n"
    "                                float v1 = Vt[(ulong)(k + 1u) * n + col];\n"
    "                                Vt[(ulong)k * n + col] = fma(c, v0, s * v1);\n"
    "                                v0 = fma(-s, v0, c * v1);\n"
    "                            }\n"
    "                            Vt[(ulong)q * n + col] = v0;\n"
    "                        }\n"
    "                    } else {\n"
    "                        for (uint row = tid - 64u; row < m; row += 64u) {\n"
    "                            float u0 = U[(ulong)p * m + row];\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c = sh_cl[k], s = sh_sl[k];\n"
    "                                float u1 = U[(ulong)(k + 1u) * m + row];\n"
    "                                U[(ulong)k * m + row] = fma(c, u0, s * u1);\n"
    "                                u0 = fma(-s, u0, c * u1);\n"
    "                            }\n"
    "                            U[(ulong)q * m + row] = u0;\n"
    "                        }\n"
    "                    }\n"
    "                } else if (mode == 2u) {\n"
    "                    for (uint row = tid; row < m; row += 128u) {\n"
    "                        float uk = U[(ulong)p * m + row];\n"
    "                        for (uint j = p + 1u; j <= q; j++) {\n"
    "                            float c = sh_cl[j], s = sh_sl[j];\n"
    "                            float uj = U[(ulong)j * m + row];\n"
    "                            U[(ulong)j * m + row] = fma(s, uk, c * uj);\n"
    "                            uk = fma(c, uk, -s * uj);\n"
    "                        }\n"
    "                        U[(ulong)p * m + row] = uk;\n"
    "                    }\n"
    "                } else if (mode == 3u) {\n"
    "                    for (uint col = tid; col < n; col += 128u) {\n"
    "                        float vq = Vt[(ulong)q * n + col];\n"
    "                        for (int jj = (int)q - 1; jj >= (int)p; jj--) {\n"
    "                            uint j = (uint)jj;\n"
    "                            float c = sh_cr[j], s = sh_sr[j];\n"
    "                            float vj = Vt[(ulong)j * n + col];\n"
    "                            Vt[(ulong)j * n + col] = fma(c, vj, s * vq);\n"
    "                            vq = fma(-s, vj, c * vq);\n"
    "                        }\n"
    "                        Vt[(ulong)q * n + col] = vq;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // 4. Non-negative sign fix, rescale by sc, sort descending, canonical sign, transpose Ut -> U\n"
    "    uint sbad = 0u;\n"
    "    for (uint k = tid; k < n; k += 128u) {\n"
    "        float dk = sh_d[k];\n"
    "        sh_sr[k] = (dk < 0.0f) ? -1.0f : 1.0f;\n"
    "        float sk = fabs(dk) * sc;\n"
    "        if (!isfinite(sk)) sbad = 1u;\n"
    "        sh_d[k] = sk;\n"
    "    }\n"
    "    if (tg_or4(sbad, sid, sg, sh_u) != 0u) return 1u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        for (uint i = 0u; i < n; i++) sh_cl[i] = (float)i;\n"
    "        for (uint i = 0u; i < n; i++) {\n"
    "            uint best = i;\n"
    "            for (uint j = i + 1u; j < n; j++) { if (sh_d[j] > sh_d[best]) best = j; }\n"
    "            if (best != i) {\n"
    "                float ts = sh_d[i]; sh_d[i] = sh_d[best]; sh_d[best] = ts;\n"
    "                float tp = sh_cl[i]; sh_cl[i] = sh_cl[best]; sh_cl[best] = tp;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint k = tid; k < n; k += 128u) {\n"
    "        uint src_k = (uint)sh_cl[k];\n"
    "        float dsgn = sh_sr[src_k];\n"
    "        float mx = 0.0f; float mv = 0.0f;\n"
    "        if (tier1 || tier2) {\n"
    "            threadgroup const float *Ur = (tier1 ? (smem + 1152u) : smem) + src_k * m;\n"
    "            for (uint r = 0u; r < m; r++) { float v = Ur[r] * dsgn; float av = fabs(v); if (av > mx) { mx = av; mv = v; } }\n"
    "        } else {\n"
    "            device const float *Ur = U + (ulong)src_k * m;\n"
    "            for (uint r = 0u; r < m; r++) { float v = Ur[r] * dsgn; float av = fabs(v); if (av > mx) { mx = av; mv = v; } }\n"
    "        }\n"
    "        float csgn = (mx > 0.0f && mv < 0.0f) ? -1.0f : 1.0f;\n"
    "        sh_sl[k] = dsgn * csgn;\n"
    "        sh_cr[k] = csgn;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tier1) {\n"
    "        threadgroup const float *Ut_s = smem + 1152u;\n"
    "        threadgroup const float *Vt_s = smem + 2304u;\n"
    "        for (uint idx = tid; idx < m * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            U[idx] = Ut_s[(uint)sh_cl[c] * m + r] * sh_sl[c];\n"
    "        }\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            Vt[idx] = Vt_s[(uint)sh_cl[r] * n + c] * sh_cr[r];\n"
    "        }\n"
    "    } else if (tier2) {\n"
    "        threadgroup const float *Ut_s = smem;\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "            U[idx] = Ut_s[(uint)sh_cl[c] * m + r] * sh_sl[c];\n"
    "        }\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            A[idx] = Vt[(ulong)(uint)sh_cl[r] * n + c] * sh_cr[r];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) Vt[idx] = A[idx];\n"
    "    } else {\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "            A[idx] = U[(ulong)(uint)sh_cl[c] * m + r] * sh_sl[c];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) U[idx] = A[idx];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            A[idx] = Vt[(ulong)(uint)sh_cl[r] * n + c] * sh_cr[r];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) Vt[idx] = A[idx];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return 0u;\n"
    "}\n"
    "\n"
    "// Parallel 128-thread complex thin SVD: M[m, n] (m >= n, float2) -> U[m, n], sh_d[n], Vh[n, n].\n"
    "// smem_c[2176] provides 100% SRAM path for m,n<=32 and coalesced transposed-Ut path for m,n>32.\n"
    "// sh_cl aliases sh_taul and sh_cr aliases sh_taur prior to Golub-Kahan QR.\n"
    "inline uint dev_svd_cpx_f32(\n"
    "    uint m, uint n, device const float2 *M, device float2 *A,\n"
    "    device float2 *U, device float2 *Vh,\n"
    "    threadgroup float2 *smem_c,\n"
    "    threadgroup float *sh_d, threadgroup float *sh_e,\n"
    "    threadgroup float2 *sh_v, threadgroup float2 *sh_phl,\n"
    "    threadgroup float2 *sh_phr, threadgroup float *sh_cl,\n"
    "    threadgroup float *sh_sl, threadgroup float *sh_cr,\n"
    "    threadgroup float *sh_sr, threadgroup float *sh_r,\n"
    "    threadgroup uint *sh_u, uint tid, uint sid, uint sg)\n"
    "{\n"
    "    float lmx = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    ulong mn = (ulong)m * n;\n"
    "    for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "        float2 z = M[idx];\n"
    "        if (!isfinite(z.x) || !isfinite(z.y)) bad = 1u;\n"
    "        else lmx = max(lmx, max(fabs(z.x), fabs(z.y)));\n"
    "    }\n"
    "    if (tg_or4(bad, sid, sg, sh_u) != 0u) return 1u;\n"
    "    float sc = tg_max4(lmx, sid, sg, sh_r);\n"
    "    if (sc == 0.0f) {\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "            U[idx] = (r == c) ? float2(1.0f, 0.0f) : float2(0.0f, 0.0f);\n"
    "        }\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            Vh[idx] = (r == c) ? float2(1.0f, 0.0f) : float2(0.0f, 0.0f);\n"
    "        }\n"
    "        for (uint i = tid; i < n; i += 128u) sh_d[i] = 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        return 0u;\n"
    "    }\n"
    "    threadgroup float *sh_taul = sh_cl;\n"
    "    threadgroup float *sh_taur = sh_cr;\n"
    "    for (uint i = tid; i < n; i += 128u) {\n"
    "        sh_e[i] = 0.0f; sh_taul[i] = 0.0f; sh_taur[i] = 0.0f;\n"
    "        sh_phl[i] = float2(1.0f, 0.0f); sh_phr[i] = float2(1.0f, 0.0f);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    bool tier1 = (m <= 32u && n <= 32u);\n"
    "    uint ldm = m | 1u;\n"
    "    uint ldn = n | 1u;\n"
    "    threadgroup float2 *Ut_sm = smem_c + 1088u;\n"
    "    threadgroup float2 *Vh_sm = smem_c;\n"
    "\n"
    "    // 1 & 2. Complex Householder bidiagonalization + accumulate transposed Ut[n, m] and Vh[n, n]\n"
    "    if (tier1) {\n"
    "        threadgroup float2 *As = smem_c;\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "            As[r * ldn + c] = M[idx] / sc;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint k = 0u; k < n; k++) {\n"
    "            float ln2 = 0.0f;\n"
    "            for (uint i = k + tid; i < m; i += 128u) {\n"
    "                float2 z = As[i * ldn + k];\n"
    "                ln2 += z.x * z.x + z.y * z.y;\n"
    "            }\n"
    "            float nrm = sqrt(tg_sum4(ln2, sid, sg, sh_r));\n"
    "            if (nrm > 1.0e-34f) {\n"
    "                float2 x0 = As[k * ldn + k];\n"
    "                float a0 = hypot_safe(x0.x, x0.y);\n"
    "                float2 p = (a0 > 0.0f) ? float2(x0.x / a0, x0.y / a0) : float2(1.0f, 0.0f);\n"
    "                float denom = a0 + nrm;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (tid == 0u) { sh_d[k] = nrm; sh_phl[k] = float2(-p.x, -p.y); sh_v[k] = float2(1.0f, 0.0f); }\n"
    "                float lv2 = 0.0f;\n"
    "                for (uint i = k + 1u + tid; i < m; i += 128u) {\n"
    "                    float2 x = As[i * ldn + k];\n"
    "                    float2 vi = float2((x.x * p.x + x.y * p.y) / denom, (x.y * p.x - x.x * p.y) / denom);\n"
    "                    As[i * ldn + k] = vi; sh_v[i] = vi;\n"
    "                    lv2 += vi.x * vi.x + vi.y * vi.y;\n"
    "                }\n"
    "                float tk = 2.0f / (1.0f + tg_sum4(lv2, sid, sg, sh_r));\n"
    "                if (tid == 0u) sh_taul[k] = tk;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint n_cols = n - (k + 1u), sub = tid & 3u;\n"
    "                for (uint cg = (tid >> 2); cg < n_cols; cg += 32u) {\n"
    "                    uint j = k + 1u + cg;\n"
    "                    float dr = 0.0f, di = 0.0f;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) {\n"
    "                        float2 vi = sh_v[i], a = As[i * ldn + j];\n"
    "                        dr += vi.x * a.x + vi.y * a.y;\n"
    "                        di += vi.x * a.y - vi.y * a.x;\n"
    "                    }\n"
    "                    dr += simd_shuffle_xor(dr, 1u); dr += simd_shuffle_xor(dr, 2u);\n"
    "                    di += simd_shuffle_xor(di, 1u); di += simd_shuffle_xor(di, 2u);\n"
    "                    float fr = tk * dr, fi = tk * di;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) {\n"
    "                        float2 vi = sh_v[i], a = As[i * ldn + j];\n"
    "                        a.x -= (vi.x * fr - vi.y * fi);\n"
    "                        a.y -= (vi.x * fi + vi.y * fr);\n"
    "                        if (i == k) a = float2((-p.x) * a.x - p.y * a.y, (-p.x) * a.y + p.y * a.x);\n"
    "                        As[i * ldn + j] = a;\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            } else {\n"
    "                if (tid == 0u) { sh_d[k] = 0.0f; sh_taul[k] = 0.0f; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (k + 1u < n) {\n"
    "                float rn2 = 0.0f;\n"
    "                for (uint j = k + 1u + tid; j < n; j += 128u) {\n"
    "                    float2 z = As[k * ldn + j];\n"
    "                    rn2 += z.x * z.x + z.y * z.y;\n"
    "                }\n"
    "                float rn = sqrt(tg_sum4(rn2, sid, sg, sh_r));\n"
    "                if (rn > 1.0e-34f) {\n"
    "                    float2 x0 = As[k * ldn + (k + 1u)];\n"
    "                    float a0 = hypot_safe(x0.x, x0.y);\n"
    "                    float2 p = (a0 > 0.0f) ? float2(x0.x / a0, x0.y / a0) : float2(1.0f, 0.0f);\n"
    "                    if (k + 2u < n) {\n"
    "                        float denom = a0 + rn;\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        if (tid == 0u) { sh_e[k] = rn; sh_phr[k] = float2(-p.x, -p.y); sh_v[k + 1u] = float2(1.0f, 0.0f); }\n"
    "                        float lv2 = 0.0f;\n"
    "                        for (uint j = k + 2u + tid; j < n; j += 128u) {\n"
    "                            float2 x = As[k * ldn + j];\n"
    "                            float2 vj = float2((x.x * p.x + x.y * p.y) / denom, (x.x * p.y - x.y * p.x) / denom);\n"
    "                            As[k * ldn + j] = vj; sh_v[j] = vj;\n"
    "                            lv2 += vj.x * vj.x + vj.y * vj.y;\n"
    "                        }\n"
    "                        float tk = 2.0f / (1.0f + tg_sum4(lv2, sid, sg, sh_r));\n"
    "                        if (tid == 0u) sh_taur[k] = tk;\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        float2 qr = float2(-p.x, p.y);\n"
    "                        uint n_rows = m - (k + 1u), sub = tid & 3u;\n"
    "                        for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                            threadgroup float2 *Ai = As + (k + 1u + rg) * ldn;\n"
    "                            float dr = 0.0f, di = 0.0f;\n"
    "                            for (uint j = k + 1u + sub; j < n; j += 4u) {\n"
    "                                float2 a = Ai[j], vj = sh_v[j];\n"
    "                                dr += a.x * vj.x - a.y * vj.y;\n"
    "                                di += a.x * vj.y + a.y * vj.x;\n"
    "                            }\n"
    "                            dr += simd_shuffle_xor(dr, 1u); dr += simd_shuffle_xor(dr, 2u);\n"
    "                            di += simd_shuffle_xor(di, 1u); di += simd_shuffle_xor(di, 2u);\n"
    "                            float fr = tk * dr, fi = tk * di;\n"
    "                            for (uint j = k + 1u + sub; j < n; j += 4u) {\n"
    "                                float2 a = Ai[j], vj = sh_v[j];\n"
    "                                a.x -= (fr * vj.x + fi * vj.y);\n"
    "                                a.y -= (fi * vj.x - fr * vj.y);\n"
    "                                if (j == k + 1u) a = float2(a.x * qr.x - a.y * qr.y, a.x * qr.y + a.y * qr.x);\n"
    "                                Ai[j] = a;\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    } else {\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        if (tid == 0u) { sh_e[k] = rn; sh_taur[k] = 0.0f; sh_phr[k] = p; }\n"
    "                        float2 qr = float2(p.x, -p.y);\n"
    "                        for (uint i = k + 1u + tid; i < m; i += 128u) {\n"
    "                            float2 a = As[i * ldn + (k + 1u)];\n"
    "                            As[i * ldn + (k + 1u)] = float2(a.x * qr.x - a.y * qr.y, a.x * qr.y + a.y * qr.x);\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                } else {\n"
    "                    if (tid == 0u) { sh_e[k] = 0.0f; sh_taur[k] = 0.0f; }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        // Accumulate Ut_sm directly from As in SRAM, copy upper rows of As to A, then Vh_sm in As!\n"
    "        for (uint idx = tid; idx < n * m; idx += 128u) {\n"
    "            uint r = idx / m, c = idx - r * m;\n"
    "            Ut_sm[r * ldm + c] = (r == c) ? sh_phl[r] : float2(0.0f, 0.0f);\n"
    "        }\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            A[idx] = As[r * ldn + c];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (int kk = (int)n - 1; kk >= 0; kk--) {\n"
    "            uint k = (uint)kk;\n"
    "            float tk = sh_taul[k];\n"
    "            if (tk != 0.0f) {\n"
    "                for (uint i = k + 1u + tid; i < m; i += 128u) sh_v[i] = As[i * ldn + k];\n"
    "                if (tid == 0u) sh_v[k] = float2(1.0f, 0.0f);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint n_rows = n - k, sub = tid & 3u;\n"
    "                for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                    threadgroup float2 *Ur = Ut_sm + (k + rg) * ldm;\n"
    "                    float dr = 0.0f, di = 0.0f;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) {\n"
    "                        float2 vi = sh_v[i], u = Ur[i];\n"
    "                        dr += vi.x * u.x + vi.y * u.y;\n"
    "                        di += vi.x * u.y - vi.y * u.x;\n"
    "                    }\n"
    "                    dr += simd_shuffle_xor(dr, 1u); dr += simd_shuffle_xor(dr, 2u);\n"
    "                    di += simd_shuffle_xor(di, 1u); di += simd_shuffle_xor(di, 2u);\n"
    "                    float fr = tk * dr, fi = tk * di;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) {\n"
    "                        float2 vi = sh_v[i], u = Ur[i];\n"
    "                        u.x -= (vi.x * fr - vi.y * fi);\n"
    "                        u.y -= (vi.x * fi + vi.y * fr);\n"
    "                        Ur[i] = u;\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            Vh_sm[r * ldn + c] = (r == c) ? ((r == 0u) ? float2(1.0f, 0.0f) : sh_phr[r - 1u]) : float2(0.0f, 0.0f);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (int kk = (int)n - 3; kk >= 0; kk--) {\n"
    "            uint k = (uint)kk;\n"
    "            float tk = sh_taur[k];\n"
    "            if (tk != 0.0f) {\n"
    "                for (uint j = k + 2u + tid; j < n; j += 128u) sh_v[j] = A[(ulong)k * n + j];\n"
    "                if (tid == 0u) sh_v[k + 1u] = float2(1.0f, 0.0f);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint n_rows = n - (k + 1u), sub = tid & 3u;\n"
    "                for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                    threadgroup float2 *Vr = Vh_sm + (k + 1u + rg) * ldn;\n"
    "                    float dr = 0.0f, di = 0.0f;\n"
    "                    for (uint j = k + 1u + sub; j < n; j += 4u) {\n"
    "                        float2 vh = Vr[j], vj = sh_v[j];\n"
    "                        dr += vh.x * vj.x - vh.y * vj.y;\n"
    "                        di += vh.x * vj.y + vh.y * vj.x;\n"
    "                    }\n"
    "                    dr += simd_shuffle_xor(dr, 1u); dr += simd_shuffle_xor(dr, 2u);\n"
    "                    di += simd_shuffle_xor(di, 1u); di += simd_shuffle_xor(di, 2u);\n"
    "                    float fr = tk * dr, fi = tk * di;\n"
    "                    for (uint j = k + 1u + sub; j < n; j += 4u) {\n"
    "                        float2 vh = Vr[j], vj = sh_v[j];\n"
    "                        vh.x -= (fr * vj.x + fi * vj.y);\n"
    "                        vh.y -= (fi * vj.x - fr * vj.y);\n"
    "                        Vr[j] = vh;\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        // Coalesced 4-simdgroup x 32-col device bidiag + transposed Ut in U!\n"
    "        threadgroup float2 *sh_red = smem_c;\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) A[idx] = M[idx] / sc;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint k = 0u; k < n; k++) {\n"
    "            float ln2 = 0.0f;\n"
    "            for (uint i = k + tid; i < m; i += 128u) {\n"
    "                float2 z = A[(ulong)i * n + k];\n"
    "                ln2 += z.x * z.x + z.y * z.y;\n"
    "            }\n"
    "            float nrm = sqrt(tg_sum4(ln2, sid, sg, sh_r));\n"
    "            if (nrm > 1.0e-34f) {\n"
    "                float2 x0 = A[(ulong)k * n + k];\n"
    "                float a0 = hypot_safe(x0.x, x0.y);\n"
    "                float2 p = (a0 > 0.0f) ? float2(x0.x / a0, x0.y / a0) : float2(1.0f, 0.0f);\n"
    "                float denom = a0 + nrm;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (tid == 0u) { sh_d[k] = nrm; sh_phl[k] = float2(-p.x, -p.y); sh_v[k] = float2(1.0f, 0.0f); }\n"
    "                float lv2 = 0.0f;\n"
    "                for (uint i = k + 1u + tid; i < m; i += 128u) {\n"
    "                    float2 x = A[(ulong)i * n + k];\n"
    "                    float2 vi = float2((x.x * p.x + x.y * p.y) / denom, (x.y * p.x - x.x * p.y) / denom);\n"
    "                    A[(ulong)i * n + k] = vi; sh_v[i] = vi;\n"
    "                    lv2 += vi.x * vi.x + vi.y * vi.y;\n"
    "                }\n"
    "                float tk = 2.0f / (1.0f + tg_sum4(lv2, sid, sg, sh_r));\n"
    "                if (tid == 0u) sh_taul[k] = tk;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint j0 = k + 1u; j0 < n; j0 += 32u) {\n"
    "                    uint j = j0 + sid;\n"
    "                    float dr = 0.0f, di = 0.0f;\n"
    "                    if (j < n) {\n"
    "                        for (uint i = k + sg; i < m; i += 4u) {\n"
    "                            float2 vi = sh_v[i], a = A[(ulong)i * n + j];\n"
    "                            dr += vi.x * a.x + vi.y * a.y;\n"
    "                            di += vi.x * a.y - vi.y * a.x;\n"
    "                        }\n"
    "                    }\n"
    "                    sh_red[sg * 32u + sid] = float2(dr, di);\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    float2 tot = sh_red[sid] + sh_red[32u + sid] + sh_red[64u + sid] + sh_red[96u + sid];\n"
    "                    float fr = tk * tot.x, fi = tk * tot.y;\n"
    "                    if (j < n) {\n"
    "                        for (uint i = k + sg; i < m; i += 4u) {\n"
    "                            float2 vi = sh_v[i], a = A[(ulong)i * n + j];\n"
    "                            a.x -= (vi.x * fr - vi.y * fi);\n"
    "                            a.y -= (vi.x * fi + vi.y * fr);\n"
    "                            if (i == k) a = float2((-p.x) * a.x - p.y * a.y, (-p.x) * a.y + p.y * a.x);\n"
    "                            A[(ulong)i * n + j] = a;\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            } else {\n"
    "                if (tid == 0u) { sh_d[k] = 0.0f; sh_taul[k] = 0.0f; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (k + 1u < n) {\n"
    "                float rn2 = 0.0f;\n"
    "                for (uint j = k + 1u + tid; j < n; j += 128u) {\n"
    "                    float2 z = A[(ulong)k * n + j];\n"
    "                    rn2 += z.x * z.x + z.y * z.y;\n"
    "                }\n"
    "                float rn = sqrt(tg_sum4(rn2, sid, sg, sh_r));\n"
    "                if (rn > 1.0e-34f) {\n"
    "                    float2 x0 = A[(ulong)k * n + (k + 1u)];\n"
    "                    float a0 = hypot_safe(x0.x, x0.y);\n"
    "                    float2 p = (a0 > 0.0f) ? float2(x0.x / a0, x0.y / a0) : float2(1.0f, 0.0f);\n"
    "                    if (k + 2u < n) {\n"
    "                        float denom = a0 + rn;\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        if (tid == 0u) { sh_e[k] = rn; sh_phr[k] = float2(-p.x, -p.y); sh_v[k + 1u] = float2(1.0f, 0.0f); }\n"
    "                        float lv2 = 0.0f;\n"
    "                        for (uint j = k + 2u + tid; j < n; j += 128u) {\n"
    "                            float2 x = A[(ulong)k * n + j];\n"
    "                            float2 vj = float2((x.x * p.x + x.y * p.y) / denom, (x.x * p.y - x.y * p.x) / denom);\n"
    "                            A[(ulong)k * n + j] = vj; sh_v[j] = vj;\n"
    "                            lv2 += vj.x * vj.x + vj.y * vj.y;\n"
    "                        }\n"
    "                        float tk = 2.0f / (1.0f + tg_sum4(lv2, sid, sg, sh_r));\n"
    "                        if (tid == 0u) sh_taur[k] = tk;\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        float2 qr = float2(-p.x, p.y);\n"
    "                        uint n_rows = m - (k + 1u), sub = tid & 3u;\n"
    "                        for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                            device float2 *Ai = A + (ulong)(k + 1u + rg) * n;\n"
    "                            float dr = 0.0f, di = 0.0f;\n"
    "                            for (uint j = k + 1u + sub; j < n; j += 4u) {\n"
    "                                float2 a = Ai[j], vj = sh_v[j];\n"
    "                                dr += a.x * vj.x - a.y * vj.y;\n"
    "                                di += a.x * vj.y + a.y * vj.x;\n"
    "                            }\n"
    "                            dr += simd_shuffle_xor(dr, 1u); dr += simd_shuffle_xor(dr, 2u);\n"
    "                            di += simd_shuffle_xor(di, 1u); di += simd_shuffle_xor(di, 2u);\n"
    "                            float fr = tk * dr, fi = tk * di;\n"
    "                            for (uint j = k + 1u + sub; j < n; j += 4u) {\n"
    "                                float2 a = Ai[j], vj = sh_v[j];\n"
    "                                a.x -= (fr * vj.x + fi * vj.y);\n"
    "                                a.y -= (fi * vj.x - fr * vj.y);\n"
    "                                if (j == k + 1u) a = float2(a.x * qr.x - a.y * qr.y, a.x * qr.y + a.y * qr.x);\n"
    "                                Ai[j] = a;\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    } else {\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        if (tid == 0u) { sh_e[k] = rn; sh_taur[k] = 0.0f; sh_phr[k] = p; }\n"
    "                        float2 qr = float2(p.x, -p.y);\n"
    "                        for (uint i = k + 1u + tid; i < m; i += 128u) {\n"
    "                            float2 a = A[(ulong)i * n + (k + 1u)];\n"
    "                            A[(ulong)i * n + (k + 1u)] = float2(a.x * qr.x - a.y * qr.y, a.x * qr.y + a.y * qr.x);\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                } else {\n"
    "                    if (tid == 0u) { sh_e[k] = 0.0f; sh_taur[k] = 0.0f; }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / m), c = (uint)(idx - (ulong)r * m);\n"
    "            U[idx] = (r == c) ? sh_phl[r] : float2(0.0f, 0.0f); // transposed Ut[n, m]\n"
    "        }\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            Vh[idx] = (r == c) ? ((r == 0u) ? float2(1.0f, 0.0f) : sh_phr[r - 1u]) : float2(0.0f, 0.0f);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (int kk = (int)n - 1; kk >= 0; kk--) {\n"
    "            uint k = (uint)kk;\n"
    "            float tk = sh_taul[k];\n"
    "            if (tk != 0.0f) {\n"
    "                for (uint i = k + 1u + tid; i < m; i += 128u) sh_v[i] = A[(ulong)i * n + k];\n"
    "                if (tid == 0u) sh_v[k] = float2(1.0f, 0.0f);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint n_rows = n - k, sub = tid & 3u;\n"
    "                for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                    device float2 *Ur = U + (ulong)(k + rg) * m;\n"
    "                    float dr = 0.0f, di = 0.0f;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) {\n"
    "                        float2 vi = sh_v[i], u = Ur[i];\n"
    "                        dr += vi.x * u.x + vi.y * u.y;\n"
    "                        di += vi.x * u.y - vi.y * u.x;\n"
    "                    }\n"
    "                    dr += simd_shuffle_xor(dr, 1u); dr += simd_shuffle_xor(dr, 2u);\n"
    "                    di += simd_shuffle_xor(di, 1u); di += simd_shuffle_xor(di, 2u);\n"
    "                    float fr = tk * dr, fi = tk * di;\n"
    "                    for (uint i = k + sub; i < m; i += 4u) {\n"
    "                        float2 vi = sh_v[i], u = Ur[i];\n"
    "                        u.x -= (vi.x * fr - vi.y * fi);\n"
    "                        u.y -= (vi.x * fi + vi.y * fr);\n"
    "                        Ur[i] = u;\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        for (int kk = (int)n - 3; kk >= 0; kk--) {\n"
    "            uint k = (uint)kk;\n"
    "            float tk = sh_taur[k];\n"
    "            if (tk != 0.0f) {\n"
    "                for (uint j = k + 2u + tid; j < n; j += 128u) sh_v[j] = A[(ulong)k * n + j];\n"
    "                if (tid == 0u) sh_v[k + 1u] = float2(1.0f, 0.0f);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint n_rows = n - (k + 1u), sub = tid & 3u;\n"
    "                for (uint rg = (tid >> 2); rg < n_rows; rg += 32u) {\n"
    "                    device float2 *Vr = Vh + (ulong)(k + 1u + rg) * n;\n"
    "                    float dr = 0.0f, di = 0.0f;\n"
    "                    for (uint j = k + 1u + sub; j < n; j += 4u) {\n"
    "                        float2 vh = Vr[j], vj = sh_v[j];\n"
    "                        dr += vh.x * vj.x - vh.y * vj.y;\n"
    "                        di += vh.x * vj.y + vh.y * vj.x;\n"
    "                    }\n"
    "                    dr += simd_shuffle_xor(dr, 1u); dr += simd_shuffle_xor(dr, 2u);\n"
    "                    di += simd_shuffle_xor(di, 1u); di += simd_shuffle_xor(di, 2u);\n"
    "                    float fr = tk * dr, fi = tk * di;\n"
    "                    for (uint j = k + 1u + sub; j < n; j += 4u) {\n"
    "                        float2 vh = Vr[j], vj = sh_v[j];\n"
    "                        vh.x -= (fr * vj.x + fi * vj.y);\n"
    "                        vh.y -= (fi * vj.x - fr * vj.y);\n"
    "                        Vr[j] = vh;\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // 3. Real Golub-Kahan QR applied to complex float2 transposed Ut and Vh\n"
    "    if (n > 1u) {\n"
    "        if (tid == 0u) {\n"
    "            float bmax = 0.0f;\n"
    "            for (uint i = 0u; i < n; i++) {\n"
    "                bmax = max(bmax, fabs(sh_d[i]));\n"
    "                if (i + 1u < n) bmax = max(bmax, fabs(sh_e[i]));\n"
    "            }\n"
    "            sh_r[4] = bmax; sh_u[4] = n - 1u;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint max_it = 60u * n;\n"
    "        for (uint iter = 0u; iter < max_it; iter++) {\n"
    "            if (tid == 0u) {\n"
    "                float bmax = sh_r[4]; uint q = sh_u[4];\n"
    "                uint mode = 0u, p = 0u;\n"
    "                if (bmax > 0.0f && q > 0u) {\n"
    "                    for (uint i = 0u; i < q; i++) {\n"
    "                        float th = TNS_EPS * (fabs(sh_d[i]) + fabs(sh_d[i + 1u]));\n"
    "                        if (fabs(sh_e[i]) <= th || fabs(sh_e[i]) <= 1.17549435e-38f * 64.0f) sh_e[i] = 0.0f;\n"
    "                    }\n"
    "                    while (q > 0u && sh_e[q - 1u] == 0.0f) q--;\n"
    "                    sh_u[4] = q;\n"
    "                    if (q > 0u) {\n"
    "                        p = q;\n"
    "                        while (p > 0u && sh_e[p - 1u] != 0.0f) p--;\n"
    "                        uint z_k = q;\n"
    "                        for (uint k = p; k < q; k++) {\n"
    "                            if (fabs(sh_d[k]) <= TNS_EPS * bmax) { z_k = k; break; }\n"
    "                        }\n"
    "                        if (z_k < q) {\n"
    "                            mode = 2u; p = z_k;\n"
    "                            sh_d[z_k] = 0.0f; float f = sh_e[z_k]; sh_e[z_k] = 0.0f;\n"
    "                            for (uint j = z_k + 1u; j <= q; j++) {\n"
    "                                float c, s, r;\n"
    "                                givens_dev(sh_d[j], f, c, s, r); sh_d[j] = r;\n"
    "                                if (j < q) { f = -s * sh_e[j]; sh_e[j] = c * sh_e[j]; }\n"
    "                                sh_cl[j] = c; sh_sl[j] = s;\n"
    "                            }\n"
    "                        } else if (fabs(sh_d[q]) <= TNS_EPS * bmax) {\n"
    "                            mode = 3u;\n"
    "                            sh_d[q] = 0.0f; float f = sh_e[q - 1u]; sh_e[q - 1u] = 0.0f;\n"
    "                            for (int jj = (int)q - 1; jj >= (int)p; jj--) {\n"
    "                                uint j = (uint)jj; float c, s, r;\n"
    "                                givens_dev(sh_d[j], f, c, s, r); sh_d[j] = r;\n"
    "                                if (j > p) { f = -s * sh_e[j - 1u]; sh_e[j - 1u] = c * sh_e[j - 1u]; }\n"
    "                                sh_cr[j] = c; sh_sr[j] = s;\n"
    "                            }\n"
    "                        } else {\n"
    "                            mode = 1u;\n"
    "                            float dq = sh_d[q], dq1 = sh_d[q - 1u], eq1 = sh_e[q - 1u];\n"
    "                            float eq2 = (q >= p + 2u) ? sh_e[q - 2u] : 0.0f;\n"
    "                            float s2 = max(max(fabs(dq), fabs(dq1)), max(fabs(eq1), fabs(eq2)));\n"
    "                            float mu = 0.0f;\n"
    "                            if (s2 > 0.0f) {\n"
    "                                float adq = dq / s2, adq1 = dq1 / s2, aeq1 = eq1 / s2, aeq2 = eq2 / s2;\n"
    "                                float t11 = adq1 * adq1 + aeq2 * aeq2;\n"
    "                                float t22 = adq * adq + aeq1 * aeq1;\n"
    "                                float t12 = adq1 * aeq1;\n"
    "                                float del = 0.5f * (t11 - t22);\n"
    "                                float hr = hypot_safe(del, t12);\n"
    "                                float den = del + ((del >= 0.0f) ? hr : -hr);\n"
    "                                mu = t22 - ((den != 0.0f) ? ((t12 * t12) / den) : 0.0f);\n"
    "                            }\n"
    "                            float shift = (mu > 0.0f && s2 > 0.0f) ? (sqrt(mu) * s2) : 0.0f;\n"
    "                            float sp = max(max(fabs(sh_d[p]), fabs(sh_e[p])), shift);\n"
    "                            float dp_s = (sp > 0.0f) ? (sh_d[p] / sp) : 0.0f;\n"
    "                            float ep_s = (sp > 0.0f) ? (sh_e[p] / sp) : 0.0f;\n"
    "                            float sh_s = (sp > 0.0f) ? (shift / sp) : 0.0f;\n"
    "                            float y = (dp_s - sh_s) * (dp_s + sh_s), z = dp_s * ep_s;\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c, s, r;\n"
    "                                givens_dev(y, z, c, s, r);\n"
    "                                if (k > p) sh_e[k - 1u] = r;\n"
    "                                float dk = sh_d[k], ek = sh_e[k], dk1 = sh_d[k + 1u];\n"
    "                                float n_dk = c * dk + s * ek, n_ek = -s * dk + c * ek;\n"
    "                                float bulge = s * dk1, n_dk1 = c * dk1;\n"
    "                                sh_cr[k] = c; sh_sr[k] = s;\n"
    "                                givens_dev(n_dk, bulge, c, s, r);\n"
    "                                sh_d[k] = r;\n"
    "                                y = c * n_ek + s * n_dk1;\n"
    "                                sh_d[k + 1u] = -s * n_ek + c * n_dk1;\n"
    "                                if (k + 1u < q) { z = s * sh_e[k + 1u]; sh_e[k + 1u] = c * sh_e[k + 1u]; }\n"
    "                                else sh_e[k] = y;\n"
    "                                sh_cl[k] = c; sh_sl[k] = s;\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                sh_u[5] = mode; sh_u[6] = p; sh_u[7] = q;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint mode = sh_u[5], p = sh_u[6], q = sh_u[7];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (mode == 0u) break;\n"
    "            if (mode == 1u) {\n"
    "                if (tid < 64u) {\n"
    "                    if (tier1) {\n"
    "                        for (uint col = tid; col < n; col += 64u) {\n"
    "                            float2 v0 = Vh_sm[p * ldn + col];\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c = sh_cr[k], s = sh_sr[k];\n"
    "                                float2 v1 = Vh_sm[(k + 1u) * ldn + col];\n"
    "                                Vh_sm[k * ldn + col] = c * v0 + s * v1;\n"
    "                                v0 = -s * v0 + c * v1;\n"
    "                            }\n"
    "                            Vh_sm[q * ldn + col] = v0;\n"
    "                        }\n"
    "                    } else {\n"
    "                        for (uint col = tid; col < n; col += 64u) {\n"
    "                            float2 v0 = Vh[(ulong)p * n + col];\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c = sh_cr[k], s = sh_sr[k];\n"
    "                                float2 v1 = Vh[(ulong)(k + 1u) * n + col];\n"
    "                                Vh[(ulong)k * n + col] = c * v0 + s * v1;\n"
    "                                v0 = -s * v0 + c * v1;\n"
    "                            }\n"
    "                            Vh[(ulong)q * n + col] = v0;\n"
    "                        }\n"
    "                    }\n"
    "                } else {\n"
    "                    if (tier1) {\n"
    "                        for (uint row = tid - 64u; row < m; row += 64u) {\n"
    "                            float2 u0 = Ut_sm[p * ldm + row];\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c = sh_cl[k], s = sh_sl[k];\n"
    "                                float2 u1 = Ut_sm[(k + 1u) * ldm + row];\n"
    "                                Ut_sm[k * ldm + row] = c * u0 + s * u1;\n"
    "                                u0 = -s * u0 + c * u1;\n"
    "                            }\n"
    "                            Ut_sm[q * ldm + row] = u0;\n"
    "                        }\n"
    "                    } else {\n"
    "                        for (uint row = tid - 64u; row < m; row += 64u) {\n"
    "                            float2 u0 = U[(ulong)p * m + row];\n"
    "                            for (uint k = p; k < q; k++) {\n"
    "                                float c = sh_cl[k], s = sh_sl[k];\n"
    "                                float2 u1 = U[(ulong)(k + 1u) * m + row];\n"
    "                                U[(ulong)k * m + row] = c * u0 + s * u1;\n"
    "                                u0 = -s * u0 + c * u1;\n"
    "                            }\n"
    "                            U[(ulong)q * m + row] = u0;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            } else if (mode == 2u) {\n"
    "                if (tier1) {\n"
    "                    for (uint row = tid; row < m; row += 128u) {\n"
    "                        float2 uk = Ut_sm[p * ldm + row];\n"
    "                        for (uint j = p + 1u; j <= q; j++) {\n"
    "                            float c = sh_cl[j], s = sh_sl[j];\n"
    "                            float2 uj = Ut_sm[j * ldm + row];\n"
    "                            Ut_sm[j * ldm + row] = s * uk + c * uj;\n"
    "                            uk = c * uk - s * uj;\n"
    "                        }\n"
    "                        Ut_sm[p * ldm + row] = uk;\n"
    "                    }\n"
    "                } else {\n"
    "                    for (uint row = tid; row < m; row += 128u) {\n"
    "                        float2 uk = U[(ulong)p * m + row];\n"
    "                        for (uint j = p + 1u; j <= q; j++) {\n"
    "                            float c = sh_cl[j], s = sh_sl[j];\n"
    "                            float2 uj = U[(ulong)j * m + row];\n"
    "                            U[(ulong)j * m + row] = s * uk + c * uj;\n"
    "                            uk = c * uk - s * uj;\n"
    "                        }\n"
    "                        U[(ulong)p * m + row] = uk;\n"
    "                    }\n"
    "                }\n"
    "            } else if (mode == 3u) {\n"
    "                if (tier1) {\n"
    "                    for (uint col = tid; col < n; col += 128u) {\n"
    "                        float2 vq = Vh_sm[q * ldn + col];\n"
    "                        for (int jj = (int)q - 1; jj >= (int)p; jj--) {\n"
    "                            uint j = (uint)jj;\n"
    "                            float c = sh_cr[j], s = sh_sr[j];\n"
    "                            float2 vj = Vh_sm[j * ldn + col];\n"
    "                            Vh_sm[j * ldn + col] = c * vj + s * vq;\n"
    "                            vq = -s * vj + c * vq;\n"
    "                        }\n"
    "                        Vh_sm[q * ldn + col] = vq;\n"
    "                    }\n"
    "                } else {\n"
    "                    for (uint col = tid; col < n; col += 128u) {\n"
    "                        float2 vq = Vh[(ulong)q * n + col];\n"
    "                        for (int jj = (int)q - 1; jj >= (int)p; jj--) {\n"
    "                            uint j = (uint)jj;\n"
    "                            float c = sh_cr[j], s = sh_sr[j];\n"
    "                            float2 vj = Vh[(ulong)j * n + col];\n"
    "                            Vh[(ulong)j * n + col] = c * vj + s * vq;\n"
    "                            vq = -s * vj + c * vq;\n"
    "                        }\n"
    "                        Vh[(ulong)q * n + col] = vq;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    uint sbad = 0u;\n"
    "    for (uint k = tid; k < n; k += 128u) {\n"
    "        float dk = sh_d[k];\n"
    "        sh_sr[k] = (dk < 0.0f) ? -1.0f : 1.0f;\n"
    "        float sk = fabs(dk) * sc;\n"
    "        if (!isfinite(sk)) sbad = 1u;\n"
    "        sh_d[k] = sk;\n"
    "    }\n"
    "    if (tg_or4(sbad, sid, sg, sh_u) != 0u) return 1u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        for (uint i = 0u; i < n; i++) sh_cl[i] = (float)i;\n"
    "        for (uint i = 0u; i < n; i++) {\n"
    "            uint best = i;\n"
    "            for (uint j = i + 1u; j < n; j++) { if (sh_d[j] > sh_d[best]) best = j; }\n"
    "            if (best != i) {\n"
    "                float ts = sh_d[i]; sh_d[i] = sh_d[best]; sh_d[best] = ts;\n"
    "                float tp = sh_cl[i]; sh_cl[i] = sh_cl[best]; sh_cl[best] = tp;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint k = tid; k < n; k += 128u) {\n"
    "        uint sk = (uint)sh_cl[k];\n"
    "        float dsgn = sh_sr[sk];\n"
    "        float mx = 0.0f; float2 mu = float2(1.0f, 0.0f);\n"
    "        if (tier1) {\n"
    "            threadgroup float2 *Ur = Ut_sm + sk * ldm;\n"
    "            for (uint r = 0u; r < m; r++) {\n"
    "                float2 u = Ur[r] * dsgn;\n"
    "                float a = hypot_safe(u.x, u.y);\n"
    "                if (a > mx) { mx = a; mu = u; }\n"
    "            }\n"
    "        } else {\n"
    "            device const float2 *Ur = U + (ulong)sk * m;\n"
    "            for (uint r = 0u; r < m; r++) {\n"
    "                float2 u = Ur[r] * dsgn;\n"
    "                float a = hypot_safe(u.x, u.y);\n"
    "                if (a > mx) { mx = a; mu = u; }\n"
    "            }\n"
    "        }\n"
    "        float2 p = (mx > 0.0f) ? (mu / mx) : float2(1.0f, 0.0f);\n"
    "        sh_v[k] = p;\n"
    "        sh_sl[k] = dsgn;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tier1) {\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "            float2 u = Ut_sm[(uint)sh_cl[c] * ldm + r] * sh_sl[c];\n"
    "            float2 p = sh_v[c];\n"
    "            U[idx] = float2(u.x * p.x + u.y * p.y, u.y * p.x - u.x * p.y);\n"
    "        }\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            float2 v = Vh_sm[(uint)sh_cl[r] * ldn + c];\n"
    "            float2 p = sh_v[r];\n"
    "            Vh[idx] = float2(v.x * p.x - v.y * p.y, v.x * p.y + v.y * p.x);\n"
    "        }\n"
    "    } else {\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "            float2 u = U[(ulong)(uint)sh_cl[c] * m + r] * sh_sl[c];\n"
    "            float2 p = sh_v[c];\n"
    "            A[idx] = float2(u.x * p.x + u.y * p.y, u.y * p.x - u.x * p.y);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) U[idx] = A[idx];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            float2 v = Vh[(ulong)(uint)sh_cl[r] * n + c];\n"
    "            float2 p = sh_v[r];\n"
    "            A[idx] = float2(v.x * p.x - v.y * p.y, v.x * p.y + v.y * p.x);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = tid; idx < n * n; idx += 128u) Vh[idx] = A[idx];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    return 0u;\n"
    "}\n"
    "\n"
    "// Register-accumulating device GEMM with hardware MMA (128 threads = 4 simdgroups, 8 KiB SRAM).\n"
    "// Uses 32x64 (bk=16, 8 acc/sg) when N > 32 and 32x32 (bk=32, 4 acc/sg) otherwise.\n"
    "// C[M, N] = (add_c ? C : 0) + op(A)[M, K] * op(B)[K, N]\n"
    "inline void dev_gemm_mma(\n"
    "    uint M, uint N, uint K,\n"
    "    device const float *A, uint lda, bool transA,\n"
    "    device const float *B, uint ldb, bool transB,\n"
    "    device float *C, uint ldc, bool add_c,\n"
    "    threadgroup float *sa, threadgroup float *sb,\n"
    "    uint tid, uint sg)\n"
    "{\n"
    "    if (M == 1u || N == 1u) {\n"
    "        uint tot = M * N;\n"
    "        for (uint idx = tid; idx < tot; idx += 128u) {\n"
    "            uint r = idx / N, c = idx - r * N;\n"
    "            float s = add_c ? C[(ulong)r * ldc + c] : 0.0f;\n"
    "            for (uint k = 0u; k < K; k++) {\n"
    "                float av = transA ? A[(ulong)k * lda + r] : A[(ulong)r * lda + k];\n"
    "                float bv = transB ? B[(ulong)c * ldb + k] : B[(ulong)k * ldb + c];\n"
    "                s = fma(av, bv, s);\n"
    "            }\n"
    "            C[(ulong)r * ldc + c] = s;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        return;\n"
    "    }\n"
    "    uint r0 = sg * 8u;\n"
    "    if (N > 32u) {\n"
    "        // 32x64 output tile, bk=32: sa[32*32]=1024, sb[32*64]=2048 (12 KiB -> half barriers!)\n"
    "        for (uint m0 = 0u; m0 < M; m0 += 32u) {\n"
    "            uint bm = min(32u, M - m0);\n"
    "            for (uint n0 = 0u; n0 < N; n0 += 64u) {\n"
    "                uint bn = min(64u, N - n0);\n"
    "                simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_float8x8 c4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_float8x8 c5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_float8x8 c6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_float8x8 c7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                bool full = (bm == 32u && bn == 64u);\n"
    "                if (add_c && full) {\n"
    "                    device const float *Cr = C + (ulong)(m0 + r0) * ldc + n0;\n"
    "                    simdgroup_load(c0, Cr + 0u, ldc);  simdgroup_load(c1, Cr + 8u, ldc);\n"
    "                    simdgroup_load(c2, Cr + 16u, ldc); simdgroup_load(c3, Cr + 24u, ldc);\n"
    "                    simdgroup_load(c4, Cr + 32u, ldc); simdgroup_load(c5, Cr + 40u, ldc);\n"
    "                    simdgroup_load(c6, Cr + 48u, ldc); simdgroup_load(c7, Cr + 56u, ldc);\n"
    "                }\n"
    "                for (uint k0 = 0u; k0 < K; k0 += 32u) {\n"
    "                    uint bk = min(32u, K - k0);\n"
    "                    if (transA) {\n"
    "                        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "                            uint r = idx >> 5, c = idx & 31u;\n"
    "                            sa[idx] = (r < bk && c < bm) ? A[(ulong)(k0 + r) * lda + (m0 + c)] : 0.0f;\n"
    "                        }\n"
    "                    } else {\n"
    "                        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "                            uint r = idx >> 5, c = idx & 31u;\n"
    "                            sa[idx] = (r < bm && c < bk) ? A[(ulong)(m0 + r) * lda + (k0 + c)] : 0.0f;\n"
    "                        }\n"
    "                    }\n"
    "                    if (transB) {\n"
    "                        for (uint idx = tid; idx < 2048u; idx += 128u) {\n"
    "                            uint r = idx >> 5, c = idx & 31u;\n"
    "                            sb[idx] = (r < bn && c < bk) ? B[(ulong)(n0 + r) * ldb + (k0 + c)] : 0.0f;\n"
    "                        }\n"
    "                    } else {\n"
    "                        for (uint idx = tid; idx < 2048u; idx += 128u) {\n"
    "                            uint r = idx >> 6, c = idx & 63u;\n"
    "                            sb[idx] = (r < bk && c < bn) ? B[(ulong)(k0 + r) * ldb + (n0 + c)] : 0.0f;\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint kk = 0u; kk < bk; kk += 8u) {\n"
    "                        simdgroup_float8x8 ma, mb;\n"
    "                        if (transA) simdgroup_load(ma, sa + kk * 32u + r0, 32u, ulong2(0, 0), true);\n"
    "                        else simdgroup_load(ma, sa + r0 * 32u + kk, 32u);\n"
    "                        if (transB) {\n"
    "                            simdgroup_load(mb, sb + 0u * 32u + kk, 32u, ulong2(0, 0), true);  simdgroup_multiply_accumulate(c0, ma, mb, c0);\n"
    "                            simdgroup_load(mb, sb + 8u * 32u + kk, 32u, ulong2(0, 0), true);  simdgroup_multiply_accumulate(c1, ma, mb, c1);\n"
    "                            simdgroup_load(mb, sb + 16u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(c2, ma, mb, c2);\n"
    "                            simdgroup_load(mb, sb + 24u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(c3, ma, mb, c3);\n"
    "                            simdgroup_load(mb, sb + 32u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(c4, ma, mb, c4);\n"
    "                            simdgroup_load(mb, sb + 40u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(c5, ma, mb, c5);\n"
    "                            simdgroup_load(mb, sb + 48u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(c6, ma, mb, c6);\n"
    "                            simdgroup_load(mb, sb + 56u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(c7, ma, mb, c7);\n"
    "                        } else {\n"
    "                            simdgroup_load(mb, sb + kk * 64u + 0u, 64u);  simdgroup_multiply_accumulate(c0, ma, mb, c0);\n"
    "                            simdgroup_load(mb, sb + kk * 64u + 8u, 64u);  simdgroup_multiply_accumulate(c1, ma, mb, c1);\n"
    "                            simdgroup_load(mb, sb + kk * 64u + 16u, 64u); simdgroup_multiply_accumulate(c2, ma, mb, c2);\n"
    "                            simdgroup_load(mb, sb + kk * 64u + 24u, 64u); simdgroup_multiply_accumulate(c3, ma, mb, c3);\n"
    "                            simdgroup_load(mb, sb + kk * 64u + 32u, 64u); simdgroup_multiply_accumulate(c4, ma, mb, c4);\n"
    "                            simdgroup_load(mb, sb + kk * 64u + 40u, 64u); simdgroup_multiply_accumulate(c5, ma, mb, c5);\n"
    "                            simdgroup_load(mb, sb + kk * 64u + 48u, 64u); simdgroup_multiply_accumulate(c6, ma, mb, c6);\n"
    "                            simdgroup_load(mb, sb + kk * 64u + 56u, 64u); simdgroup_multiply_accumulate(c7, ma, mb, c7);\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                if (full) {\n"
    "                    device float *Cr = C + (ulong)(m0 + r0) * ldc + n0;\n"
    "                    simdgroup_store(c0, Cr + 0u, ldc);  simdgroup_store(c1, Cr + 8u, ldc);\n"
    "                    simdgroup_store(c2, Cr + 16u, ldc); simdgroup_store(c3, Cr + 24u, ldc);\n"
    "                    simdgroup_store(c4, Cr + 32u, ldc); simdgroup_store(c5, Cr + 40u, ldc);\n"
    "                    simdgroup_store(c6, Cr + 48u, ldc); simdgroup_store(c7, Cr + 56u, ldc);\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                } else {\n"
    "                    simdgroup_store(c0, sa + r0 * 32u + 0u, 32u);  simdgroup_store(c1, sa + r0 * 32u + 8u, 32u);\n"
    "                    simdgroup_store(c2, sa + r0 * 32u + 16u, 32u); simdgroup_store(c3, sa + r0 * 32u + 24u, 32u);\n"
    "                    simdgroup_store(c4, sb + r0 * 32u + 0u, 32u);  simdgroup_store(c5, sb + r0 * 32u + 8u, 32u);\n"
    "                    simdgroup_store(c6, sb + r0 * 32u + 16u, 32u); simdgroup_store(c7, sb + r0 * 32u + 24u, 32u);\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "                        uint r = idx >> 5, c = idx & 31u;\n"
    "                        if (r < bm && c < bn) {\n"
    "                            ulong off = (ulong)(m0 + r) * ldc + (n0 + c);\n"
    "                            C[off] = add_c ? (C[off] + sa[idx]) : sa[idx];\n"
    "                        }\n"
    "                        if (r < bm && (c + 32u) < bn) {\n"
    "                            ulong off = (ulong)(m0 + r) * ldc + (n0 + c + 32u);\n"
    "                            C[off] = add_c ? (C[off] + sb[idx]) : sb[idx];\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        // 32x32 output tile, bk=32: sa[32*32]=1024, sb[32*32]=1024 (8 KiB)\n"
    "        for (uint m0 = 0u; m0 < M; m0 += 32u) {\n"
    "            uint bm = min(32u, M - m0);\n"
    "            for (uint n0 = 0u; n0 < N; n0 += 32u) {\n"
    "                uint bn = min(32u, N - n0);\n"
    "                simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                bool full = (bm == 32u && bn == 32u);\n"
    "                if (add_c && full) {\n"
    "                    device const float *Cr = C + (ulong)(m0 + r0) * ldc + n0;\n"
    "                    simdgroup_load(c0, Cr + 0u, ldc);  simdgroup_load(c1, Cr + 8u, ldc);\n"
    "                    simdgroup_load(c2, Cr + 16u, ldc); simdgroup_load(c3, Cr + 24u, ldc);\n"
    "                }\n"
    "                for (uint k0 = 0u; k0 < K; k0 += 32u) {\n"
    "                    uint bk = min(32u, K - k0);\n"
    "                    if (full && bk == 32u) {\n"
    "                        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "                            uint r = idx >> 5, c = idx & 31u;\n"
    "                            sa[idx] = transA ? A[(ulong)(k0 + r) * lda + (m0 + c)] : A[(ulong)(m0 + r) * lda + (k0 + c)];\n"
    "                            sb[idx] = transB ? B[(ulong)(n0 + r) * ldb + (k0 + c)] : B[(ulong)(k0 + r) * ldb + (n0 + c)];\n"
    "                        }\n"
    "                    } else {\n"
    "                        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "                            uint r = idx >> 5, c = idx & 31u;\n"
    "                            if (transA) sa[idx] = (r < bk && c < bm) ? A[(ulong)(k0 + r) * lda + (m0 + c)] : 0.0f;\n"
    "                            else sa[idx] = (r < bm && c < bk) ? A[(ulong)(m0 + r) * lda + (k0 + c)] : 0.0f;\n"
    "                            if (transB) sb[idx] = (r < bn && c < bk) ? B[(ulong)(n0 + r) * ldb + (k0 + c)] : 0.0f;\n"
    "                            else sb[idx] = (r < bk && c < bn) ? B[(ulong)(k0 + r) * ldb + (n0 + c)] : 0.0f;\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint kk = 0u; kk < bk; kk += 8u) {\n"
    "                        simdgroup_float8x8 ma, mb;\n"
    "                        if (transA) simdgroup_load(ma, sa + kk * 32u + r0, 32u, ulong2(0, 0), true);\n"
    "                        else simdgroup_load(ma, sa + r0 * 32u + kk, 32u);\n"
    "                        if (transB) {\n"
    "                            simdgroup_load(mb, sb + 0u * 32u + kk, 32u, ulong2(0, 0), true);  simdgroup_multiply_accumulate(c0, ma, mb, c0);\n"
    "                            simdgroup_load(mb, sb + 8u * 32u + kk, 32u, ulong2(0, 0), true);  simdgroup_multiply_accumulate(c1, ma, mb, c1);\n"
    "                            simdgroup_load(mb, sb + 16u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(c2, ma, mb, c2);\n"
    "                            simdgroup_load(mb, sb + 24u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(c3, ma, mb, c3);\n"
    "                        } else {\n"
    "                            simdgroup_load(mb, sb + kk * 32u + 0u, 32u);  simdgroup_multiply_accumulate(c0, ma, mb, c0);\n"
    "                            simdgroup_load(mb, sb + kk * 32u + 8u, 32u);  simdgroup_multiply_accumulate(c1, ma, mb, c1);\n"
    "                            simdgroup_load(mb, sb + kk * 32u + 16u, 32u); simdgroup_multiply_accumulate(c2, ma, mb, c2);\n"
    "                            simdgroup_load(mb, sb + kk * 32u + 24u, 32u); simdgroup_multiply_accumulate(c3, ma, mb, c3);\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                if (full) {\n"
    "                    device float *Cr = C + (ulong)(m0 + r0) * ldc + n0;\n"
    "                    simdgroup_store(c0, Cr + 0u, ldc);  simdgroup_store(c1, Cr + 8u, ldc);\n"
    "                    simdgroup_store(c2, Cr + 16u, ldc); simdgroup_store(c3, Cr + 24u, ldc);\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                } else {\n"
    "                    simdgroup_store(c0, sa + r0 * 32u + 0u, 32u);  simdgroup_store(c1, sa + r0 * 32u + 8u, 32u);\n"
    "                    simdgroup_store(c2, sa + r0 * 32u + 16u, 32u); simdgroup_store(c3, sa + r0 * 32u + 24u, 32u);\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "                        uint r = idx >> 5, c = idx & 31u;\n"
    "                        if (r < bm && c < bn) {\n"
    "                            ulong off = (ulong)(m0 + r) * ldc + (n0 + c);\n"
    "                            C[off] = add_c ? (C[off] + sa[idx]) : sa[idx];\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "inline float dev_vn_entropy(threadgroup const float *S, uint n) {\n"
    "    float mx = 0.0f;\n"
    "    for (uint k = 0u; k < n; k++) mx = max(mx, S[k]);\n"
    "    if (mx <= 0.0f) return 0.0f;\n"
    "    float sum2 = 0.0f;\n"
    "    for (uint k = 0u; k < n; k++) { float r = S[k] / mx; sum2 += r * r; }\n"
    "    if (sum2 <= 0.0f) return 0.0f;\n"
    "    float ent = 0.0f;\n"
    "    for (uint k = 0u; k < n; k++) {\n"
    "        float r = S[k] / mx;\n"
    "        float p = (r * r) / sum2;\n"
    "        if (p > 1e-30f) ent -= p * log(p);\n"
    "    }\n"
    "    return max(ent, 0.0f);\n"
    "}\n"
    "\n"
    "inline uint dev_trunc_rank(threadgroup const float *S, uint n, uint chi_max, float cutoff, thread float &disc_out) {\n"
    "    uint r = min(n, chi_max);\n"
    "    if (r == 0u) r = 1u;\n"
    "    if (cutoff > 0.0f && n > 0u && S[0] > 0.0f) {\n"
    "        float th = cutoff * S[0];\n"
    "        uint rc = 1u;\n"
    "        while (rc < r && S[rc] >= th) rc++;\n"
    "        r = rc;\n"
    "    }\n"
    "    float d = 0.0f;\n"
    "    for (uint k = r; k < n; k++) d = fma(S[k], S[k], d);\n"
    "    disc_out = d;\n"
    "    return r;\n"
    "}\n"
    "\n"
    "// Thread-0 implicit QL (tql2) for tiny Lanczos tridiagonal m <= 32.\n"
    "inline void dev_tql2_small(uint n, threadgroup float *d, threadgroup float *e, threadgroup float *Z) {\n"
    "    for (uint i = 0u; i < n; i++) {\n"
    "        for (uint j = 0u; j < n; j++) Z[i * n + j] = (i == j) ? 1.0f : 0.0f;\n"
    "    }\n"
    "    if (n <= 1u) return;\n"
    "    e[n - 1u] = 0.0f;\n"
    "    float tmax = 0.0f;\n"
    "    for (uint i = 0u; i < n; i++) {\n"
    "        tmax = max(tmax, fabs(d[i]));\n"
    "        if (i + 1u < n) tmax = max(tmax, fabs(e[i]));\n"
    "    }\n"
    "    if (tmax == 0.0f || !isfinite(tmax)) return;\n"
    "    for (uint i = 0u; i < n; i++) {\n"
    "        d[i] /= tmax;\n"
    "        if (i + 1u < n) e[i] /= tmax;\n"
    "    }\n"
    "    for (uint l = 0u; l < n; l++) {\n"
    "        for (uint iter = 0u; iter < 50u; iter++) {\n"
    "            uint m = l;\n"
    "            while (m + 1u < n) {\n"
    "                float dd = fabs(d[m]) + fabs(d[m + 1u]);\n"
    "                if (fabs(e[m]) <= TNS_EPS * dd) break;\n"
    "                m++;\n"
    "            }\n"
    "            if (m == l) break;\n"
    "            float g = (d[l + 1u] - d[l]) / (2.0f * e[l]);\n"
    "            float r = hypot_safe(g, 1.0f);\n"
    "            g = d[m] - d[l] + e[l] / (g + ((g >= 0.0f) ? r : -r));\n"
    "            float s = 1.0f, c = 1.0f, p = 0.0f;\n"
    "            bool broke = false;\n"
    "            for (int ii = (int)m - 1; ii >= (int)l; ii--) {\n"
    "                uint i = (uint)ii;\n"
    "                float f = s * e[i], b = c * e[i];\n"
    "                r = hypot_safe(f, g);\n"
    "                e[i + 1u] = r;\n"
    "                if (r == 0.0f) {\n"
    "                    d[i + 1u] -= p; e[m] = 0.0f; broke = true; break;\n"
    "                }\n"
    "                s = f / r; c = g / r;\n"
    "                g = d[i + 1u] - p;\n"
    "                r = (d[i] - g) * s + 2.0f * c * b;\n"
    "                p = s * r;\n"
    "                d[i + 1u] = g + p;\n"
    "                g = c * r - b;\n"
    "                for (uint k = 0u; k < n; k++) {\n"
    "                    float z0 = Z[k * n + i], z1 = Z[k * n + i + 1u];\n"
    "                    Z[k * n + i + 1u] = s * z0 + c * z1;\n"
    "                    Z[k * n + i] = c * z0 - s * z1;\n"
    "                }\n"
    "            }\n"
    "            if (!broke) { d[l] -= p; e[l] = g; e[m] = 0.0f; }\n"
    "        }\n"
    "    }\n"
    "    for (uint i = 0u; i < n; i++) d[i] *= tmax;\n"
    "}\n";
}

static NSString *tns_msl_part2(void)
{
    return @
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Operation 1: Batched MPS Overlap, MPO Expectation, Variance, Local & Corr\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "// Meet-in-the-middle fast MMA kernel for real overlap + MPO expectation.\n"
    "// Grid: 2 * B threadgroups (even = left 0..mid-1, odd = right L-1..mid), 128 threads/TG.\n"
    "kernel void tns_expect_real_half_f32(\n"
    "    device const float *psi [[buffer(0)]],\n"
    "    device const float *phi [[buffer(1)]],\n"
    "    device const float *mpo [[buffer(2)]],\n"
    "    device float *mid_ov [[buffer(3)]],\n"
    "    device float *mid_mpo [[buffer(4)]],\n"
    "    device float *scratch [[buffer(5)]],\n"
    "    device TnsState *st [[buffer(6)]],\n"
    "    constant ExpectParams &P [[buffer(7)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint tgid [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    (void)sid;\n"
    "    if (tgid >= 2u * P.batch) return;\n"
    "    threadgroup float sa[1024];\n"
    "    threadgroup float sb[2048];\n"
    "    uint b = tgid >> 1;\n"
    "    uint side = tgid & 1u; // 0 = left, 1 = right\n"
    "    uint L = P.L, D = P.d, chi = P.chi, dw = (P.has_mpo != 0u) ? P.dw : 1u;\n"
    "    uint mid = P.mid_site;\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    ulong site_sz = (ulong)D * c2;\n"
    "    ulong mpo_site = (ulong)dw * dw * D * D;\n"
    "    device const float *psi_b = psi + (ulong)b * L * site_sz;\n"
    "    device const float *phi_b = (P.has_phi != 0u) ? (phi + (ulong)b * L * site_sz) : psi_b;\n"
    "    device const float *mpo_b = (P.has_mpo != 0u)\n"
    "        ? (((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? (mpo + (ulong)b * L * mpo_site) : mpo)\n"
    "        : nullptr;\n"
    "    device float *wk = scratch + (ulong)tgid * P.scratch_stride;\n"
    "    device float *E0 = wk;\n"
    "    device float *E1 = E0 + (ulong)dw * c2;\n"
    "    device float *U = E1 + (ulong)dw * c2;\n"
    "    device float *tmp0 = U + (ulong)dw * D * c2;\n"
    "\n"
    "    if (P.want_ov != 0u) {\n"
    "        for (ulong i = tid; i < c2; i += 128ul) E0[i] = (i == 0ul) ? 1.0f : 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (side == 0u) {\n"
    "            for (uint i = 0u; i < mid; i++) {\n"
    "                device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "                device const float *Ph = phi_b + (ulong)i * site_sz;\n"
    "                uint dl = (i == 0u) ? 1u : chi;\n"
    "                uint dr = (i + 1u == L) ? 1u : chi;\n"
    "                for (ulong k = tid; k < c2; k += 128ul) E1[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    dev_gemm_mma(dl, dr, dl, E0, chi, false, Ps + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                    dev_gemm_mma(dr, dr, dl, Ph + (ulong)s * c2, chi, true, tmp0, chi, false, E1, chi, true, sa, sb, tid, sg);\n"
    "                }\n"
    "                device float *sw = E0; E0 = E1; E1 = sw;\n"
    "            }\n"
    "        } else {\n"
    "            for (int ii = (int)L - 1; ii >= (int)mid; ii--) {\n"
    "                uint i = (uint)ii;\n"
    "                device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "                device const float *Ph = phi_b + (ulong)i * site_sz;\n"
    "                uint dl = (i == 0u) ? 1u : chi;\n"
    "                uint dr = (i + 1u == L) ? 1u : chi;\n"
    "                for (ulong k = tid; k < c2; k += 128ul) E1[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    dev_gemm_mma(dl, dr, dr, Ps + (ulong)s * c2, chi, false, E0, chi, true, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                    dev_gemm_mma(dl, dl, dr, Ph + (ulong)s * c2, chi, false, tmp0, chi, true, E1, chi, true, sa, sb, tid, sg);\n"
    "                }\n"
    "                device float *sw = E0; E0 = E1; E1 = sw;\n"
    "            }\n"
    "        }\n"
    "        device float *dst = mid_ov + (ulong)tgid * c2;\n"
    "        for (ulong k = tid; k < c2; k += 128ul) dst[k] = E0[k];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    if (P.want_ex != 0u && P.has_mpo != 0u) {\n"
    "        E0 = wk; E1 = E0 + (ulong)dw * c2;\n"
    "        ulong ec = (ulong)dw * c2;\n"
    "        for (ulong i = tid; i < ec; i += 128ul) E0[i] = (i == 0ul) ? 1.0f : 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (side == 0u) {\n"
    "            for (uint i = 0u; i < mid; i++) {\n"
    "                device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "                device const float *Ph = phi_b + (ulong)i * site_sz;\n"
    "                device const float *Wi = mpo_b + (ulong)i * mpo_site;\n"
    "                uint dl = (i == 0u) ? 1u : chi;\n"
    "                uint dr = (i + 1u == L) ? 1u : chi;\n"
    "                uint wl_max = (i == 0u) ? 1u : dw;\n"
    "                uint wr_max = (i + 1u == L) ? 1u : dw;\n"
    "                ulong u_nz = 0ul;\n"
    "                for (uint wl = 0u; wl < wl_max; wl++) {\n"
    "                    for (uint s = 0u; s < D; s++) {\n"
    "                        bool nz = false;\n"
    "                        for (uint wr = 0u; wr < wr_max && !nz; wr++) {\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                if (Wi[(((ulong)wl * dw + wr) * D + sp) * D + s] != 0.0f) { nz = true; break; }\n"
    "                            }\n"
    "                        }\n"
    "                        if (!nz) continue;\n"
    "                        dev_gemm_mma(dl, dr, dl, E0 + (ulong)wl * c2, chi, false, Ps + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                        for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                float wv = Wi[(((ulong)wl * dw + wr) * D + sp) * D + s];\n"
    "                                if (wv == 0.0f) continue;\n"
    "                                uint sl = wr * D + sp;\n"
    "                                bool first = ((u_nz & (1ul << sl)) == 0ul);\n"
    "                                u_nz |= (1ul << sl);\n"
    "                                device float *dst = U + (ulong)sl * c2;\n"
    "                                if (dl == chi && dr == chi) {\n"
    "                                    if (first) { for (ulong idx = tid; idx < c2; idx += 128ul) dst[idx] = wv * tmp0[idx]; }\n"
    "                                    else { for (ulong idx = tid; idx < c2; idx += 128ul) dst[idx] = fma(wv, tmp0[idx], dst[idx]); }\n"
    "                                } else {\n"
    "                                    for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                                        uint r = idx / dr, c = idx - r * dr;\n"
    "                                        ulong off = (ulong)r * chi + c;\n"
    "                                        dst[off] = first ? (wv * tmp0[off]) : fma(wv, tmp0[off], dst[off]);\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                }\n"
    "                for (ulong k = tid; k < ec; k += 128ul) E1[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "                    for (uint sp = 0u; sp < D; sp++) {\n"
    "                        uint sl = wr * D + sp;\n"
    "                        if ((u_nz & (1ul << sl)) == 0ul) continue;\n"
    "                        dev_gemm_mma(dr, dr, dl, Ph + (ulong)sp * c2, chi, true, U + (ulong)sl * c2, chi, false, E1 + (ulong)wr * c2, chi, true, sa, sb, tid, sg);\n"
    "                    }\n"
    "                }\n"
    "                device float *sw = E0; E0 = E1; E1 = sw;\n"
    "            }\n"
    "        } else {\n"
    "            for (int ii = (int)L - 1; ii >= (int)mid; ii--) {\n"
    "                uint i = (uint)ii;\n"
    "                device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "                device const float *Ph = phi_b + (ulong)i * site_sz;\n"
    "                device const float *Wi = mpo_b + (ulong)i * mpo_site;\n"
    "                uint dl = (i == 0u) ? 1u : chi;\n"
    "                uint dr = (i + 1u == L) ? 1u : chi;\n"
    "                uint wl_max = (i == 0u) ? 1u : dw;\n"
    "                uint wr_max = (i + 1u == L) ? 1u : dw;\n"
    "                ulong u_nz = 0ul;\n"
    "                for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "                    for (uint s = 0u; s < D; s++) {\n"
    "                        bool nz = false;\n"
    "                        for (uint wl = 0u; wl < wl_max && !nz; wl++) {\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                if (Wi[(((ulong)wl * dw + wr) * D + sp) * D + s] != 0.0f) { nz = true; break; }\n"
    "                            }\n"
    "                        }\n"
    "                        if (!nz) continue;\n"
    "                        dev_gemm_mma(dl, dr, dr, Ps + (ulong)s * c2, chi, false, E0 + (ulong)wr * c2, chi, true, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                        for (uint wl = 0u; wl < wl_max; wl++) {\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                float wv = Wi[(((ulong)wl * dw + wr) * D + sp) * D + s];\n"
    "                                if (wv == 0.0f) continue;\n"
    "                                uint sl = wl * D + sp;\n"
    "                                bool first = ((u_nz & (1ul << sl)) == 0ul);\n"
    "                                u_nz |= (1ul << sl);\n"
    "                                device float *dst = U + (ulong)sl * c2;\n"
    "                                if (dl == chi && dr == chi) {\n"
    "                                    if (first) { for (ulong idx = tid; idx < c2; idx += 128ul) dst[idx] = wv * tmp0[idx]; }\n"
    "                                    else { for (ulong idx = tid; idx < c2; idx += 128ul) dst[idx] = fma(wv, tmp0[idx], dst[idx]); }\n"
    "                                } else {\n"
    "                                    for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                                        uint r = idx / dr, c = idx - r * dr;\n"
    "                                        ulong off = (ulong)r * chi + c;\n"
    "                                        dst[off] = first ? (wv * tmp0[off]) : fma(wv, tmp0[off], dst[off]);\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                }\n"
    "                for (ulong k = tid; k < ec; k += 128ul) E1[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint wl = 0u; wl < wl_max; wl++) {\n"
    "                    for (uint sp = 0u; sp < D; sp++) {\n"
    "                        uint sl = wl * D + sp;\n"
    "                        if ((u_nz & (1ul << sl)) == 0ul) continue;\n"
    "                        dev_gemm_mma(dl, dl, dr, Ph + (ulong)sp * c2, chi, false, U + (ulong)sl * c2, chi, true, E1 + (ulong)wl * c2, chi, true, sa, sb, tid, sg);\n"
    "                    }\n"
    "                }\n"
    "                device float *sw = E0; E0 = E1; E1 = sw;\n"
    "            }\n"
    "        }\n"
    "        device float *dst = mid_mpo + (ulong)tgid * ec;\n"
    "        for (ulong k = tid; k < ec; k += 128ul) dst[k] = E0[k];\n"
    "    }\n"
    "    (void)st;\n"
    "}\n"
    "\n"
    "// 256-thread (8 simdgroups) 64x64 bk=32 MMA for chi > 32: 4 barriers/GEMM, 16 KiB SRAM.\n"
    "inline void dev_gemm_mma64_tg256(\n"
    "    uint M, uint N, uint K,\n"
    "    device const float *A, uint lda, bool transA,\n"
    "    device const float *B, uint ldb, bool transB,\n"
    "    device float *C, uint ldc, bool add_c,\n"
    "    threadgroup float *sa, threadgroup float *sb,\n"
    "    uint tid, uint sg)\n"
    "{\n"
    "    uint sg_r = (sg >> 1) * 16u;\n"
    "    uint sg_c = (sg & 1u) * 32u;\n"
    "    for (uint m0 = 0u; m0 < M; m0 += 64u) {\n"
    "        uint bm = min(64u, M - m0);\n"
    "        for (uint n0 = 0u; n0 < N; n0 += 64u) {\n"
    "            uint bn = min(64u, N - n0);\n"
    "            bool full = (bm == 64u && bn == 64u);\n"
    "            simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            if (add_c && full) {\n"
    "                device const float *C0 = C + (ulong)(m0 + sg_r) * ldc + (n0 + sg_c);\n"
    "                device const float *C1 = C + (ulong)(m0 + sg_r + 8u) * ldc + (n0 + sg_c);\n"
    "                simdgroup_load(a00, C0 + 0u, ldc);  simdgroup_load(a01, C0 + 8u, ldc);\n"
    "                simdgroup_load(a02, C0 + 16u, ldc); simdgroup_load(a03, C0 + 24u, ldc);\n"
    "                simdgroup_load(a10, C1 + 0u, ldc);  simdgroup_load(a11, C1 + 8u, ldc);\n"
    "                simdgroup_load(a12, C1 + 16u, ldc); simdgroup_load(a13, C1 + 24u, ldc);\n"
    "            }\n"
    "            for (uint k0 = 0u; k0 < K; k0 += 32u) {\n"
    "                uint bk = min(32u, K - k0);\n"
    "                if (transA) {\n"
    "                    for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
    "                        uint r = idx >> 6, c = idx & 63u;\n"
    "                        sa[idx] = (r < bk && c < bm) ? A[(ulong)(k0 + r) * lda + (m0 + c)] : 0.0f;\n"
    "                    }\n"
    "                } else {\n"
    "                    for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
    "                        uint r = idx >> 5, c = idx & 31u;\n"
    "                        sa[idx] = (r < bm && c < bk) ? A[(ulong)(m0 + r) * lda + (k0 + c)] : 0.0f;\n"
    "                    }\n"
    "                }\n"
    "                if (transB) {\n"
    "                    for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
    "                        uint r = idx >> 5, c = idx & 31u;\n"
    "                        sb[idx] = (r < bn && c < bk) ? B[(ulong)(n0 + r) * ldb + (k0 + c)] : 0.0f;\n"
    "                    }\n"
    "                } else {\n"
    "                    for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
    "                        uint r = idx >> 6, c = idx & 63u;\n"
    "                        sb[idx] = (r < bk && c < bn) ? B[(ulong)(k0 + r) * ldb + (n0 + c)] : 0.0f;\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint kk = 0u; kk < bk; kk += 8u) {\n"
    "                    simdgroup_float8x8 ma0, ma1, mb;\n"
    "                    if (transA) {\n"
    "                        simdgroup_load(ma0, sa + kk * 64u + sg_r, 64u, ulong2(0, 0), true);\n"
    "                        simdgroup_load(ma1, sa + kk * 64u + sg_r + 8u, 64u, ulong2(0, 0), true);\n"
    "                    } else {\n"
    "                        simdgroup_load(ma0, sa + sg_r * 32u + kk, 32u);\n"
    "                        simdgroup_load(ma1, sa + (sg_r + 8u) * 32u + kk, 32u);\n"
    "                    }\n"
    "                    if (transB) {\n"
    "                        simdgroup_load(mb, sb + (sg_c + 0u) * 32u + kk, 32u, ulong2(0, 0), true);\n"
    "                        simdgroup_multiply_accumulate(a00, ma0, mb, a00); simdgroup_multiply_accumulate(a10, ma1, mb, a10);\n"
    "                        simdgroup_load(mb, sb + (sg_c + 8u) * 32u + kk, 32u, ulong2(0, 0), true);\n"
    "                        simdgroup_multiply_accumulate(a01, ma0, mb, a01); simdgroup_multiply_accumulate(a11, ma1, mb, a11);\n"
    "                        simdgroup_load(mb, sb + (sg_c + 16u) * 32u + kk, 32u, ulong2(0, 0), true);\n"
    "                        simdgroup_multiply_accumulate(a02, ma0, mb, a02); simdgroup_multiply_accumulate(a12, ma1, mb, a12);\n"
    "                        simdgroup_load(mb, sb + (sg_c + 24u) * 32u + kk, 32u, ulong2(0, 0), true);\n"
    "                        simdgroup_multiply_accumulate(a03, ma0, mb, a03); simdgroup_multiply_accumulate(a13, ma1, mb, a13);\n"
    "                    } else {\n"
    "                        simdgroup_load(mb, sb + kk * 64u + sg_c + 0u, 64u);\n"
    "                        simdgroup_multiply_accumulate(a00, ma0, mb, a00); simdgroup_multiply_accumulate(a10, ma1, mb, a10);\n"
    "                        simdgroup_load(mb, sb + kk * 64u + sg_c + 8u, 64u);\n"
    "                        simdgroup_multiply_accumulate(a01, ma0, mb, a01); simdgroup_multiply_accumulate(a11, ma1, mb, a11);\n"
    "                        simdgroup_load(mb, sb + kk * 64u + sg_c + 16u, 64u);\n"
    "                        simdgroup_multiply_accumulate(a02, ma0, mb, a02); simdgroup_multiply_accumulate(a12, ma1, mb, a12);\n"
    "                        simdgroup_load(mb, sb + kk * 64u + sg_c + 24u, 64u);\n"
    "                        simdgroup_multiply_accumulate(a03, ma0, mb, a03); simdgroup_multiply_accumulate(a13, ma1, mb, a13);\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (full) {\n"
    "                device float *C0 = C + (ulong)(m0 + sg_r) * ldc + (n0 + sg_c);\n"
    "                device float *C1 = C + (ulong)(m0 + sg_r + 8u) * ldc + (n0 + sg_c);\n"
    "                simdgroup_store(a00, C0 + 0u, ldc);  simdgroup_store(a01, C0 + 8u, ldc);\n"
    "                simdgroup_store(a02, C0 + 16u, ldc); simdgroup_store(a03, C0 + 24u, ldc);\n"
    "                simdgroup_store(a10, C1 + 0u, ldc);  simdgroup_store(a11, C1 + 8u, ldc);\n"
    "                simdgroup_store(a12, C1 + 16u, ldc); simdgroup_store(a13, C1 + 24u, ldc);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            } else {\n"
    "                for (uint hidx = 0u; hidx < 2u; hidx++) {\n"
    "                    uint row_base = hidx * 32u;\n"
    "                    if ((sg >> 2) == hidx) {\n"
    "                        uint lr = sg_r - row_base;\n"
    "                        threadgroup float *dst0 = sa + lr * 64u + sg_c;\n"
    "                        threadgroup float *dst1 = dst0 + 8u * 64u;\n"
    "                        simdgroup_store(a00, dst0 + 0u, 64u);  simdgroup_store(a01, dst0 + 8u, 64u);\n"
    "                        simdgroup_store(a02, dst0 + 16u, 64u); simdgroup_store(a03, dst0 + 24u, 64u);\n"
    "                        simdgroup_store(a10, dst1 + 0u, 64u);  simdgroup_store(a11, dst1 + 8u, 64u);\n"
    "                        simdgroup_store(a12, dst1 + 16u, 64u); simdgroup_store(a13, dst1 + 24u, 64u);\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
    "                        uint r = row_base + (idx >> 6), c = idx & 63u;\n"
    "                        if (r < bm && c < bn) {\n"
    "                            ulong off = (ulong)(m0 + r) * ldc + (n0 + c);\n"
    "                            C[off] = add_c ? (C[off] + sa[idx]) : sa[idx];\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// 256-thread fused single-pass half-chain contraction for chi > 32 (reads psi/phi ONCE!).\n"
    "kernel void tns_expect_real_half64_f32(\n"
    "    device const float *psi [[buffer(0)]],\n"
    "    device const float *phi [[buffer(1)]],\n"
    "    device const float *mpo [[buffer(2)]],\n"
    "    device float *mid_ov [[buffer(3)]],\n"
    "    device float *mid_mpo [[buffer(4)]],\n"
    "    device float *scratch [[buffer(5)]],\n"
    "    device TnsState *st [[buffer(6)]],\n"
    "    constant ExpectParams &P [[buffer(7)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint tgid [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    (void)sid;\n"
    "    if (tgid >= 2u * P.batch) return;\n"
    "    threadgroup float sa[2048];\n"
    "    threadgroup float sb[2048];\n"
    "    uint b = tgid >> 1;\n"
    "    uint side = tgid & 1u;\n"
    "    uint L = P.L, D = P.d, chi = P.chi, dw = (P.has_mpo != 0u) ? P.dw : 1u;\n"
    "    uint mid = P.mid_site;\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    ulong site_sz = (ulong)D * c2;\n"
    "    ulong mpo_site = (ulong)dw * dw * D * D;\n"
    "    device const float *psi_b = psi + (ulong)b * L * site_sz;\n"
    "    device const float *phi_b = (P.has_phi != 0u) ? (phi + (ulong)b * L * site_sz) : psi_b;\n"
    "    device const float *mpo_b = (P.has_mpo != 0u)\n"
    "        ? (((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? (mpo + (ulong)b * L * mpo_site) : mpo)\n"
    "        : nullptr;\n"
    "    device float *wk = scratch + (ulong)tgid * P.scratch_stride;\n"
    "    device float *E0 = wk;\n"
    "    device float *E1 = E0 + (ulong)dw * c2;\n"
    "    device float *U = E1 + (ulong)dw * c2;\n"
    "    device float *tmp0 = U + (ulong)dw * D * c2;\n"
    "    device float *ov0 = tmp0 + c2;\n"
    "    device float *ov1 = ov0 + c2;\n"
    "    ulong ec = (ulong)dw * c2;\n"
    "    bool do_ov = (P.want_ov != 0u);\n"
    "    bool do_ex = (P.want_ex != 0u && P.has_mpo != 0u);\n"
    "\n"
    "    if (do_ov) {\n"
    "        for (ulong i = tid; i < c2; i += 256ul) ov0[i] = (i == 0ul) ? 1.0f : 0.0f;\n"
    "    }\n"
    "    if (do_ex) {\n"
    "        for (ulong i = tid; i < ec; i += 256ul) E0[i] = (i == 0ul) ? 1.0f : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    if (side == 0u) {\n"
    "        for (uint i = 0u; i < mid; i++) {\n"
    "            device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "            device const float *Ph = phi_b + (ulong)i * site_sz;\n"
    "            uint dl = (i == 0u) ? 1u : chi;\n"
    "            uint dr = (i + 1u == L) ? 1u : chi;\n"
    "            if (do_ov) {\n"
    "                if (dr < chi) {\n"
    "                    for (ulong k = tid; k < c2; k += 256ul) ov1[k] = 0.0f;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    dev_gemm_mma64_tg256(dl, dr, dl, ov0, chi, false, Ps + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                    dev_gemm_mma64_tg256(dr, dr, dl, Ph + (ulong)s * c2, chi, true, tmp0, chi, false, ov1, chi, (s > 0u), sa, sb, tid, sg);\n"
    "                }\n"
    "                device float *sw = ov0; ov0 = ov1; ov1 = sw;\n"
    "            }\n"
    "            if (do_ex) {\n"
    "                device const float *Wi = mpo_b + (ulong)i * mpo_site;\n"
    "                uint wl_max = (i == 0u) ? 1u : dw;\n"
    "                uint wr_max = (i + 1u == L) ? 1u : dw;\n"
    "                ulong u_nz = 0ul;\n"
    "                for (uint wl = 0u; wl < wl_max; wl++) {\n"
    "                    for (uint s = 0u; s < D; s++) {\n"
    "                        bool nz = false;\n"
    "                        for (uint wr = 0u; wr < wr_max && !nz; wr++) {\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                if (Wi[(((ulong)wl * dw + wr) * D + sp) * D + s] != 0.0f) { nz = true; break; }\n"
    "                            }\n"
    "                        }\n"
    "                        if (!nz) continue;\n"
    "                        dev_gemm_mma64_tg256(dl, dr, dl, E0 + (ulong)wl * c2, chi, false, Ps + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                        for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                float wv = Wi[(((ulong)wl * dw + wr) * D + sp) * D + s];\n"
    "                                if (wv == 0.0f) continue;\n"
    "                                uint sl = wr * D + sp;\n"
    "                                bool first = ((u_nz & (1ul << sl)) == 0ul);\n"
    "                                u_nz |= (1ul << sl);\n"
    "                                device float *dst = U + (ulong)sl * c2;\n"
    "                                if (dl == chi && dr == chi) {\n"
    "                                    if (first) { for (ulong idx = tid; idx < c2; idx += 256ul) dst[idx] = wv * tmp0[idx]; }\n"
    "                                    else { for (ulong idx = tid; idx < c2; idx += 256ul) dst[idx] = fma(wv, tmp0[idx], dst[idx]); }\n"
    "                                } else {\n"
    "                                    for (uint idx = tid; idx < dl * dr; idx += 256u) {\n"
    "                                        uint r = idx / dr, c = idx - r * dr;\n"
    "                                        ulong off = (ulong)r * chi + c;\n"
    "                                        dst[off] = first ? (wv * tmp0[off]) : fma(wv, tmp0[off], dst[off]);\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                }\n"
    "                for (uint wr = 0u; wr < dw; wr++) {\n"
    "                    bool any_sp = false;\n"
    "                    if (wr < wr_max) {\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            if ((u_nz & (1ul << (wr * D + sp))) != 0ul) { any_sp = true; break; }\n"
    "                        }\n"
    "                    }\n"
    "                    if (!any_sp || dr < chi) {\n"
    "                        device float *Ez = E1 + (ulong)wr * c2;\n"
    "                        for (ulong k = tid; k < c2; k += 256ul) Ez[k] = 0.0f;\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                    if (!any_sp) continue;\n"
    "                    bool acc_wr = false;\n"
    "                    for (uint sp = 0u; sp < D; sp++) {\n"
    "                        uint sl = wr * D + sp;\n"
    "                        if ((u_nz & (1ul << sl)) == 0ul) continue;\n"
    "                        dev_gemm_mma64_tg256(dr, dr, dl, Ph + (ulong)sp * c2, chi, true, U + (ulong)sl * c2, chi, false, E1 + (ulong)wr * c2, chi, acc_wr, sa, sb, tid, sg);\n"
    "                        acc_wr = true;\n"
    "                    }\n"
    "                }\n"
    "                device float *sw = E0; E0 = E1; E1 = sw;\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        for (int ii = (int)L - 1; ii >= (int)mid; ii--) {\n"
    "            uint i = (uint)ii;\n"
    "            device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "            device const float *Ph = phi_b + (ulong)i * site_sz;\n"
    "            uint dl = (i == 0u) ? 1u : chi;\n"
    "            uint dr = (i + 1u == L) ? 1u : chi;\n"
    "            if (do_ov) {\n"
    "                if (dl < chi) {\n"
    "                    for (ulong k = tid; k < c2; k += 256ul) ov1[k] = 0.0f;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    dev_gemm_mma64_tg256(dl, dr, dr, Ps + (ulong)s * c2, chi, false, ov0, chi, true, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                    dev_gemm_mma64_tg256(dl, dl, dr, Ph + (ulong)s * c2, chi, false, tmp0, chi, true, ov1, chi, (s > 0u), sa, sb, tid, sg);\n"
    "                }\n"
    "                device float *sw = ov0; ov0 = ov1; ov1 = sw;\n"
    "            }\n"
    "            if (do_ex) {\n"
    "                device const float *Wi = mpo_b + (ulong)i * mpo_site;\n"
    "                uint wl_max = (i == 0u) ? 1u : dw;\n"
    "                uint wr_max = (i + 1u == L) ? 1u : dw;\n"
    "                ulong u_nz = 0ul;\n"
    "                for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "                    for (uint s = 0u; s < D; s++) {\n"
    "                        bool nz = false;\n"
    "                        for (uint wl = 0u; wl < wl_max && !nz; wl++) {\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                if (Wi[(((ulong)wl * dw + wr) * D + sp) * D + s] != 0.0f) { nz = true; break; }\n"
    "                            }\n"
    "                        }\n"
    "                        if (!nz) continue;\n"
    "                        dev_gemm_mma64_tg256(dl, dr, dr, Ps + (ulong)s * c2, chi, false, E0 + (ulong)wr * c2, chi, true, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                        for (uint wl = 0u; wl < wl_max; wl++) {\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                float wv = Wi[(((ulong)wl * dw + wr) * D + sp) * D + s];\n"
    "                                if (wv == 0.0f) continue;\n"
    "                                uint sl = wl * D + sp;\n"
    "                                bool first = ((u_nz & (1ul << sl)) == 0ul);\n"
    "                                u_nz |= (1ul << sl);\n"
    "                                device float *dst = U + (ulong)sl * c2;\n"
    "                                if (dl == chi && dr == chi) {\n"
    "                                    if (first) { for (ulong idx = tid; idx < c2; idx += 256ul) dst[idx] = wv * tmp0[idx]; }\n"
    "                                    else { for (ulong idx = tid; idx < c2; idx += 256ul) dst[idx] = fma(wv, tmp0[idx], dst[idx]); }\n"
    "                                } else {\n"
    "                                    for (uint idx = tid; idx < dl * dr; idx += 256u) {\n"
    "                                        uint r = idx / dr, c = idx - r * dr;\n"
    "                                        ulong off = (ulong)r * chi + c;\n"
    "                                        dst[off] = first ? (wv * tmp0[off]) : fma(wv, tmp0[off], dst[off]);\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                }\n"
    "                for (uint wl = 0u; wl < dw; wl++) {\n"
    "                    bool any_sp = false;\n"
    "                    if (wl < wl_max) {\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            if ((u_nz & (1ul << (wl * D + sp))) != 0ul) { any_sp = true; break; }\n"
    "                        }\n"
    "                    }\n"
    "                    if (!any_sp || dl < chi) {\n"
    "                        device float *Ez = E1 + (ulong)wl * c2;\n"
    "                        for (ulong k = tid; k < c2; k += 256ul) Ez[k] = 0.0f;\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                    if (!any_sp) continue;\n"
    "                    bool acc_wl = false;\n"
    "                    for (uint sp = 0u; sp < D; sp++) {\n"
    "                        uint sl = wl * D + sp;\n"
    "                        if ((u_nz & (1ul << sl)) == 0ul) continue;\n"
    "                        dev_gemm_mma64_tg256(dl, dl, dr, Ph + (ulong)sp * c2, chi, false, U + (ulong)sl * c2, chi, true, E1 + (ulong)wl * c2, chi, acc_wl, sa, sb, tid, sg);\n"
    "                        acc_wl = true;\n"
    "                    }\n"
    "                }\n"
    "                device float *sw = E0; E0 = E1; E1 = sw;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (do_ov) {\n"
    "        device float *dst = mid_ov + (ulong)tgid * c2;\n"
    "        for (ulong k = tid; k < c2; k += 256ul) dst[k] = ov0[k];\n"
    "    }\n"
    "    if (do_ex) {\n"
    "        device float *dst = mid_mpo + (ulong)tgid * ec;\n"
    "        for (ulong k = tid; k < ec; k += 256ul) dst[k] = E0[k];\n"
    "    }\n"
    "    (void)st;\n"
    "}\n"
    "\n"
    "kernel void tns_expect_real_join_f32(\n"
    "    device const float *mid_ov [[buffer(0)]],\n"
    "    device const float *mid_mpo [[buffer(1)]],\n"
    "    device float *ov_out [[buffer(2)]],\n"
    "    device float *ex_out [[buffer(3)]],\n"
    "    device TnsState *st [[buffer(4)]],\n"
    "    constant ExpectParams &P [[buffer(5)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint b [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    if (b >= P.batch) return;\n"
    "    threadgroup float sh_r[8];\n"
    "    ulong c2 = (ulong)P.chi * P.chi;\n"
    "    if (P.want_ov != 0u) {\n"
    "        device const float *L = mid_ov + (ulong)(2u * b) * c2;\n"
    "        device const float *R = mid_ov + (ulong)(2u * b + 1u) * c2;\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (ulong k = tid; k < c2; k += 128ul) acc = two_sum_add(acc, L[k] * R[k]);\n"
    "        float s = tg_sum4(acc.x + acc.y, sid, sg, sh_r);\n"
    "        if (tid == 0u) {\n"
    "            if (!isfinite(s)) flag_err(st, 1u);\n"
    "            ov_out[b] = s;\n"
    "        }\n"
    "    }\n"
    "    if (P.want_ex != 0u && P.has_mpo != 0u) {\n"
    "        ulong ec = (ulong)P.dw * c2;\n"
    "        device const float *L = mid_mpo + (ulong)(2u * b) * ec;\n"
    "        device const float *R = mid_mpo + (ulong)(2u * b + 1u) * ec;\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (ulong k = tid; k < ec; k += 128ul) acc = two_sum_add(acc, L[k] * R[k]);\n"
    "        float s = tg_sum4(acc.x + acc.y, sid, sg, sh_r);\n"
    "        if (tid == 0u) {\n"
    "            if (!isfinite(s)) flag_err(st, 1u);\n"
    "            ex_out[b] = s;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// General real expect kernel for local observables, correlators, and variance.\n"
    "kernel void tns_expect_real_full_f32(\n"
    "    device const float *psi [[buffer(0)]],\n"
    "    device const float *phi [[buffer(1)]],\n"
    "    device const float *mpo [[buffer(2)]],\n"
    "    device const float *op1 [[buffer(3)]],\n"
    "    device const float *op2 [[buffer(4)]],\n"
    "    device float *ov_out [[buffer(5)]],\n"
    "    device float *ex_out [[buffer(6)]],\n"
    "    device float *var_out [[buffer(7)]],\n"
    "    device float *loc_out [[buffer(8)]],\n"
    "    device float *corr_out [[buffer(9)]],\n"
    "    device float *scratch [[buffer(10)]],\n"
    "    device TnsState *st [[buffer(11)]],\n"
    "    constant ExpectParams &P [[buffer(12)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint b [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    if (b >= P.batch) return;\n"
    "    threadgroup float sa[1024];\n"
    "    threadgroup float sb[2048];\n"
    "    threadgroup float sh_r[8];\n"
    "    uint L = P.L, D = P.d, chi = P.chi, dw = (P.has_mpo != 0u) ? P.dw : 1u;\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    ulong site_sz = (ulong)D * c2;\n"
    "    ulong mpo_site = (ulong)dw * dw * D * D;\n"
    "    device const float *psi_b = psi + (ulong)b * L * site_sz;\n"
    "    device const float *phi_b = (P.has_phi != 0u) ? (phi + (ulong)b * L * site_sz) : psi_b;\n"
    "    device const float *mpo_b = (P.has_mpo != 0u)\n"
    "        ? (((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? (mpo + (ulong)b * L * mpo_site) : mpo)\n"
    "        : nullptr;\n"
    "    device const float *O2 = (P.has_op2 != 0u) ? op2 : op1;\n"
    "    device float *wk = scratch + (ulong)b * P.scratch_stride;\n"
    "    device float *tmp0 = wk;\n"
    "    device float *tmp1 = tmp0 + c2;\n"
    "    device float *ptr = tmp1 + c2;\n"
    "    float ov_val = 0.0f;\n"
    "\n"
    "    // 1. Overlap + EL/ER for local / corr\n"
    "    if (P.want_ov != 0u || P.want_var != 0u || P.want_loc != 0u || P.want_corr != 0u) {\n"
    "        device float *EL = ptr;\n"
    "        device float *ER = EL + (ulong)(L + 1u) * c2;\n"
    "        for (ulong k = tid; k < c2; k += 128ul) EL[k] = (k == 0ul) ? 1.0f : 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint i = 0u; i < L; i++) {\n"
    "            device const float *El = EL + (ulong)i * c2;\n"
    "            device float *En = EL + (ulong)(i + 1u) * c2;\n"
    "            device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "            device const float *Ph = phi_b + (ulong)i * site_sz;\n"
    "            uint dl = (i == 0u) ? 1u : chi;\n"
    "            uint dr = (i + 1u == L) ? 1u : chi;\n"
    "            for (ulong k = tid; k < c2; k += 128ul) En[k] = 0.0f;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint s = 0u; s < D; s++) {\n"
    "                dev_gemm_mma(dl, dr, dl, El, chi, false, Ps + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                dev_gemm_mma(dr, dr, dl, Ph + (ulong)s * c2, chi, true, tmp0, chi, false, En, chi, true, sa, sb, tid, sg);\n"
    "            }\n"
    "        }\n"
    "        ov_val = EL[(ulong)L * c2];\n"
    "        if (tid == 0u && !isfinite(ov_val)) flag_err(st, 1u);\n"
    "        if (P.want_ov != 0u && tid == 0u) ov_out[b] = ov_val;\n"
    "\n"
    "        if (P.want_loc != 0u || P.want_corr != 0u) {\n"
    "            for (ulong k = tid; k < c2; k += 128ul) ER[(ulong)L * c2 + k] = (k == 0ul) ? 1.0f : 0.0f;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (int ii = (int)L - 1; ii >= 0; ii--) {\n"
    "                uint i = (uint)ii;\n"
    "                device const float *Er = ER + (ulong)(i + 1u) * c2;\n"
    "                device float *En = ER + (ulong)i * c2;\n"
    "                device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "                device const float *Ph = phi_b + (ulong)i * site_sz;\n"
    "                uint dl = (i == 0u) ? 1u : chi;\n"
    "                uint dr = (i + 1u == L) ? 1u : chi;\n"
    "                for (ulong k = tid; k < c2; k += 128ul) En[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    dev_gemm_mma(dl, dr, dr, Ps + (ulong)s * c2, chi, false, Er, chi, true, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                    dev_gemm_mma(dl, dl, dr, Ph + (ulong)s * c2, chi, false, tmp0, chi, true, En, chi, true, sa, sb, tid, sg);\n"
    "                }\n"
    "            }\n"
    "            if (P.want_loc != 0u) {\n"
    "                for (uint i = 0u; i < L; i++) {\n"
    "                    device const float *El = EL + (ulong)i * c2;\n"
    "                    device const float *Er = ER + (ulong)(i + 1u) * c2;\n"
    "                    device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "                    device const float *Ph = phi_b + (ulong)i * site_sz;\n"
    "                    uint dl = (i == 0u) ? 1u : chi;\n"
    "                    uint dr = (i + 1u == L) ? 1u : chi;\n"
    "                    float acc = 0.0f;\n"
    "                    for (uint s = 0u; s < D; s++) {\n"
    "                        dev_gemm_mma(dl, dr, dl, El, chi, false, Ps + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            float o = op1[sp * D + s];\n"
    "                            if (o == 0.0f) continue;\n"
    "                            dev_gemm_mma(dr, dr, dl, Ph + (ulong)sp * c2, chi, true, tmp0, chi, false, tmp1, chi, false, sa, sb, tid, sg);\n"
    "                            float ls = 0.0f;\n"
    "                            for (uint idx = tid; idx < dr * dr; idx += 128u) {\n"
    "                                uint r = idx / dr, c = idx - r * dr;\n"
    "                                ls = fma(tmp1[(ulong)r * chi + c], Er[(ulong)r * chi + c], ls);\n"
    "                            }\n"
    "                            acc = fma(o, tg_sum4(ls, sid, sg, sh_r), acc);\n"
    "                        }\n"
    "                    }\n"
    "                    if (tid == 0u) {\n"
    "                        if (!isfinite(acc)) flag_err(st, 1u);\n"
    "                        loc_out[(ulong)b * L + i] = acc;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            if (P.want_corr != 0u) {\n"
    "                uint i0 = P.corr_site_i;\n"
    "                device float *Ccur = ER + (ulong)(L + 1u) * c2;\n"
    "                device float *Cnxt = Ccur + c2;\n"
    "                // j == i0\n"
    "                {\n"
    "                    device const float *El = EL + (ulong)i0 * c2;\n"
    "                    device const float *Er = ER + (ulong)(i0 + 1u) * c2;\n"
    "                    device const float *Ps = psi_b + (ulong)i0 * site_sz;\n"
    "                    device const float *Ph = phi_b + (ulong)i0 * site_sz;\n"
    "                    uint dl = (i0 == 0u) ? 1u : chi, dr = (i0 + 1u == L) ? 1u : chi;\n"
    "                    float acc = 0.0f;\n"
    "                    for (uint s = 0u; s < D; s++) {\n"
    "                        dev_gemm_mma(dl, dr, dl, El, chi, false, Ps + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            float o12 = 0.0f;\n"
    "                            for (uint sm = 0u; sm < D; sm++) o12 = fma(op1[sp * D + sm], O2[sm * D + s], o12);\n"
    "                            if (o12 == 0.0f) continue;\n"
    "                            dev_gemm_mma(dr, dr, dl, Ph + (ulong)sp * c2, chi, true, tmp0, chi, false, tmp1, chi, false, sa, sb, tid, sg);\n"
    "                            float ls = 0.0f;\n"
    "                            for (uint idx = tid; idx < dr * dr; idx += 128u) {\n"
    "                                uint r = idx / dr, c = idx - r * dr;\n"
    "                                ls = fma(tmp1[(ulong)r * chi + c], Er[(ulong)r * chi + c], ls);\n"
    "                            }\n"
    "                            acc = fma(o12, tg_sum4(ls, sid, sg, sh_r), acc);\n"
    "                        }\n"
    "                    }\n"
    "                    if (tid == 0u) {\n"
    "                        if (!isfinite(acc)) flag_err(st, 1u);\n"
    "                        corr_out[(ulong)b * L + i0] = acc;\n"
    "                    }\n"
    "                }\n"
    "                // j > i0\n"
    "                if (i0 + 1u < L) {\n"
    "                    device const float *El = EL + (ulong)i0 * c2;\n"
    "                    device const float *Ps = psi_b + (ulong)i0 * site_sz;\n"
    "                    device const float *Ph = phi_b + (ulong)i0 * site_sz;\n"
    "                    uint dl = (i0 == 0u) ? 1u : chi;\n"
    "                    for (ulong k = tid; k < c2; k += 128ul) Ccur[k] = 0.0f;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint s = 0u; s < D; s++) {\n"
    "                        dev_gemm_mma(dl, chi, dl, El, chi, false, Ps + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            float o = op1[sp * D + s];\n"
    "                            if (o == 0.0f) continue;\n"
    "                            dev_gemm_mma(chi, chi, dl, Ph + (ulong)sp * c2, chi, true, tmp0, chi, false, tmp1, chi, false, sa, sb, tid, sg);\n"
    "                            for (ulong k = tid; k < c2; k += 128ul) Ccur[k] = fma(o, tmp1[k], Ccur[k]);\n"
    "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        }\n"
    "                    }\n"
    "                    for (uint j = i0 + 1u; j < L; j++) {\n"
    "                        device const float *Er = ER + (ulong)(j + 1u) * c2;\n"
    "                        device const float *Pj = psi_b + (ulong)j * site_sz;\n"
    "                        device const float *Fj = phi_b + (ulong)j * site_sz;\n"
    "                        uint djr = (j + 1u == L) ? 1u : chi;\n"
    "                        float acc = 0.0f;\n"
    "                        for (ulong k = tid; k < c2; k += 128ul) Cnxt[k] = 0.0f;\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        for (uint s = 0u; s < D; s++) {\n"
    "                            dev_gemm_mma(chi, djr, chi, Ccur, chi, false, Pj + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                            if (j + 1u < L) {\n"
    "                                dev_gemm_mma(djr, djr, chi, Fj + (ulong)s * c2, chi, true, tmp0, chi, false, Cnxt, chi, true, sa, sb, tid, sg);\n"
    "                            }\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                float o = O2[sp * D + s];\n"
    "                                if (o == 0.0f) continue;\n"
    "                                dev_gemm_mma(djr, djr, chi, Fj + (ulong)sp * c2, chi, true, tmp0, chi, false, tmp1, chi, false, sa, sb, tid, sg);\n"
    "                                float ls = 0.0f;\n"
    "                                for (uint idx = tid; idx < djr * djr; idx += 128u) {\n"
    "                                    uint r = idx / djr, c = idx - r * djr;\n"
    "                                    ls = fma(tmp1[(ulong)r * chi + c], Er[(ulong)r * chi + c], ls);\n"
    "                                }\n"
    "                                acc = fma(o, tg_sum4(ls, sid, sg, sh_r), acc);\n"
    "                            }\n"
    "                        }\n"
    "                        if (tid == 0u) {\n"
    "                            if (!isfinite(acc)) flag_err(st, 1u);\n"
    "                            corr_out[(ulong)b * L + j] = acc;\n"
    "                        }\n"
    "                        device float *sw = Ccur; Ccur = Cnxt; Cnxt = sw;\n"
    "                    }\n"
    "                }\n"
    "                // j < i0\n"
    "                if (i0 > 0u) {\n"
    "                    device const float *Er = ER + (ulong)(i0 + 1u) * c2;\n"
    "                    device const float *Ps = psi_b + (ulong)i0 * site_sz;\n"
    "                    device const float *Ph = phi_b + (ulong)i0 * site_sz;\n"
    "                    uint dr = (i0 + 1u == L) ? 1u : chi;\n"
    "                    for (ulong k = tid; k < c2; k += 128ul) Ccur[k] = 0.0f;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint s = 0u; s < D; s++) {\n"
    "                        dev_gemm_mma(chi, dr, dr, Ps + (ulong)s * c2, chi, false, Er, chi, true, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            float o = op1[sp * D + s];\n"
    "                            if (o == 0.0f) continue;\n"
    "                            dev_gemm_mma(chi, chi, dr, Ph + (ulong)sp * c2, chi, false, tmp0, chi, true, tmp1, chi, false, sa, sb, tid, sg);\n"
    "                            for (ulong k = tid; k < c2; k += 128ul) Ccur[k] = fma(o, tmp1[k], Ccur[k]);\n"
    "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        }\n"
    "                    }\n"
    "                    for (int jj = (int)i0 - 1; jj >= 0; jj--) {\n"
    "                        uint j = (uint)jj;\n"
    "                        device const float *El = EL + (ulong)j * c2;\n"
    "                        device const float *Pj = psi_b + (ulong)j * site_sz;\n"
    "                        device const float *Fj = phi_b + (ulong)j * site_sz;\n"
    "                        uint djl = (j == 0u) ? 1u : chi;\n"
    "                        float acc = 0.0f;\n"
    "                        for (ulong k = tid; k < c2; k += 128ul) Cnxt[k] = 0.0f;\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        for (uint s = 0u; s < D; s++) {\n"
    "                            dev_gemm_mma(djl, chi, chi, Pj + (ulong)s * c2, chi, false, Ccur, chi, true, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                            if (j > 0u) {\n"
    "                                dev_gemm_mma(djl, djl, chi, Fj + (ulong)s * c2, chi, false, tmp0, chi, true, Cnxt, chi, true, sa, sb, tid, sg);\n"
    "                            }\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                float o = O2[sp * D + s];\n"
    "                                if (o == 0.0f) continue;\n"
    "                                dev_gemm_mma(djl, djl, chi, Fj + (ulong)sp * c2, chi, false, tmp0, chi, true, tmp1, chi, false, sa, sb, tid, sg);\n"
    "                                float ls = 0.0f;\n"
    "                                for (uint idx = tid; idx < djl * djl; idx += 128u) {\n"
    "                                    uint r = idx / djl, c = idx - r * djl;\n"
    "                                    ls = fma(El[(ulong)r * chi + c], tmp1[(ulong)r * chi + c], ls);\n"
    "                                }\n"
    "                                acc = fma(o, tg_sum4(ls, sid, sg, sh_r), acc);\n"
    "                            }\n"
    "                        }\n"
    "                        if (tid == 0u) {\n"
    "                            if (!isfinite(acc)) flag_err(st, 1u);\n"
    "                            corr_out[(ulong)b * L + j] = acc;\n"
    "                        }\n"
    "                        device float *sw = Ccur; Ccur = Cnxt; Cnxt = sw;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // 2. MPO expectation\n"
    "    float ex_val = 0.0f;\n"
    "    if (P.has_mpo != 0u && (P.want_ex != 0u || P.want_var != 0u)) {\n"
    "        device float *E0 = ptr;\n"
    "        device float *E1 = E0 + (ulong)dw * c2;\n"
    "        device float *U = E1 + (ulong)dw * c2;\n"
    "        ulong ec = (ulong)dw * c2;\n"
    "        for (ulong k = tid; k < ec; k += 128ul) E0[k] = (k == 0ul) ? 1.0f : 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint i = 0u; i < L; i++) {\n"
    "            device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "            device const float *Ph = phi_b + (ulong)i * site_sz;\n"
    "            device const float *Wi = mpo_b + (ulong)i * mpo_site;\n"
    "            uint dl = (i == 0u) ? 1u : chi, dr = (i + 1u == L) ? 1u : chi;\n"
    "            uint wl_max = (i == 0u) ? 1u : dw, wr_max = (i + 1u == L) ? 1u : dw;\n"
    "            ulong u_nz = 0ul;\n"
    "            for (uint wl = 0u; wl < wl_max; wl++) {\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    bool nz = false;\n"
    "                    for (uint wr = 0u; wr < wr_max && !nz; wr++) {\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            if (Wi[(((ulong)wl * dw + wr) * D + sp) * D + s] != 0.0f) { nz = true; break; }\n"
    "                        }\n"
    "                    }\n"
    "                    if (!nz) continue;\n"
    "                    dev_gemm_mma(dl, dr, dl, E0 + (ulong)wl * c2, chi, false, Ps + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                    for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            float wv = Wi[(((ulong)wl * dw + wr) * D + sp) * D + s];\n"
    "                            if (wv == 0.0f) continue;\n"
    "                            uint sl = wr * D + sp;\n"
    "                            bool first = ((u_nz & (1ul << sl)) == 0ul);\n"
    "                            u_nz |= (1ul << sl);\n"
    "                            device float *dst = U + (ulong)sl * c2;\n"
    "                            for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                                uint r = idx / dr, c = idx - r * dr;\n"
    "                                ulong off = (ulong)r * chi + c;\n"
    "                                dst[off] = first ? (wv * tmp0[off]) : fma(wv, tmp0[off], dst[off]);\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "            for (ulong k = tid; k < ec; k += 128ul) E1[k] = 0.0f;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "                for (uint sp = 0u; sp < D; sp++) {\n"
    "                    uint sl = wr * D + sp;\n"
    "                    if ((u_nz & (1ul << sl)) == 0ul) continue;\n"
    "                    dev_gemm_mma(dr, dr, dl, Ph + (ulong)sp * c2, chi, true, U + (ulong)sl * c2, chi, false, E1 + (ulong)wr * c2, chi, true, sa, sb, tid, sg);\n"
    "                }\n"
    "            }\n"
    "            device float *sw = E0; E0 = E1; E1 = sw;\n"
    "        }\n"
    "        ex_val = E0[0];\n"
    "        if (tid == 0u && !isfinite(ex_val)) flag_err(st, 1u);\n"
    "        if (P.want_ex != 0u && tid == 0u) ex_out[b] = ex_val;\n"
    "    }\n"
    "\n"
    "    // 3. Variance <psi|W^2|psi>/n2 - (<psi|W|psi>/n2)^2\n"
    "    if (P.want_var != 0u && P.has_mpo != 0u) {\n"
    "        if (ov_val <= 0.0f) {\n"
    "            if (tid == 0u) { flag_err(st, 2u); var_out[b] = 0.0f; }\n"
    "        } else {\n"
    "            ulong dw2 = (ulong)dw * dw;\n"
    "            device float *E0 = ptr;\n"
    "            device float *E1 = E0 + dw2 * c2;\n"
    "            device float *U1 = E1 + dw2 * c2;\n"
    "            device float *U2 = U1 + dw2 * D * c2;\n"
    "            for (ulong k = tid; k < dw2 * c2; k += 128ul) E0[k] = (k == 0ul) ? 1.0f : 0.0f;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint i = 0u; i < L; i++) {\n"
    "                device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "                device const float *Wi = mpo_b + (ulong)i * mpo_site;\n"
    "                uint dl = (i == 0u) ? 1u : chi, dr = (i + 1u == L) ? 1u : chi;\n"
    "                uint wl_max = (i == 0u) ? 1u : dw, wr_max = (i + 1u == L) ? 1u : dw;\n"
    "                for (ulong k = tid; k < (ulong)wl_max * wr_max * D * c2; k += 128ul) U1[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint w1 = 0u; w1 < wl_max; w1++) {\n"
    "                    for (uint w2 = 0u; w2 < wl_max; w2++) {\n"
    "                        for (uint s = 0u; s < D; s++) {\n"
    "                            bool nz = false;\n"
    "                            for (uint w2p = 0u; w2p < wr_max && !nz; w2p++) {\n"
    "                                for (uint sm = 0u; sm < D; sm++) {\n"
    "                                    if (Wi[(((ulong)w2 * dw + w2p) * D + sm) * D + s] != 0.0f) { nz = true; break; }\n"
    "                                }\n"
    "                            }\n"
    "                            if (!nz) continue;\n"
    "                            dev_gemm_mma(dl, dr, dl, E0 + ((ulong)w1 * dw + w2) * c2, chi, false, Ps + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "                            for (uint w2p = 0u; w2p < wr_max; w2p++) {\n"
    "                                for (uint sm = 0u; sm < D; sm++) {\n"
    "                                    float wv = Wi[(((ulong)w2 * dw + w2p) * D + sm) * D + s];\n"
    "                                    if (wv == 0.0f) continue;\n"
    "                                    device float *dst = U1 + (((ulong)w1 * wr_max + w2p) * D + sm) * c2;\n"
    "                                    for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                                        uint r = idx / dr, c = idx - r * dr;\n"
    "                                        dst[(ulong)r * chi + c] = fma(wv, tmp0[(ulong)r * chi + c], dst[(ulong)r * chi + c]);\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                for (ulong k = tid; k < (ulong)wr_max * wr_max * D * c2; k += 128ul) U2[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint w1 = 0u; w1 < wl_max; w1++) {\n"
    "                    for (uint w1p = 0u; w1p < wr_max; w1p++) {\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            for (uint sm = 0u; sm < D; sm++) {\n"
    "                                float wv = Wi[(((ulong)w1 * dw + w1p) * D + sp) * D + sm];\n"
    "                                if (wv == 0.0f) continue;\n"
    "                                for (uint w2p = 0u; w2p < wr_max; w2p++) {\n"
    "                                    device const float *src = U1 + (((ulong)w1 * wr_max + w2p) * D + sm) * c2;\n"
    "                                    device float *dst = U2 + (((ulong)w1p * wr_max + w2p) * D + sp) * c2;\n"
    "                                    for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                                        uint r = idx / dr, c = idx - r * dr;\n"
    "                                        dst[(ulong)r * chi + c] = fma(wv, src[(ulong)r * chi + c], dst[(ulong)r * chi + c]);\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (ulong k = tid; k < dw2 * c2; k += 128ul) E1[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint w1p = 0u; w1p < wr_max; w1p++) {\n"
    "                    for (uint w2p = 0u; w2p < wr_max; w2p++) {\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            dev_gemm_mma(dr, dr, dl, Ps + (ulong)sp * c2, chi, true, U2 + (((ulong)w1p * wr_max + w2p) * D + sp) * c2, chi, false, E1 + ((ulong)w1p * dw + w2p) * c2, chi, true, sa, sb, tid, sg);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                device float *sw = E0; E0 = E1; E1 = sw;\n"
    "            }\n"
    "            if (tid == 0u) {\n"
    "                float h2 = E0[0];\n"
    "                float mean = ex_val / ov_val;\n"
    "                float v = (h2 / ov_val) - mean * mean;\n"
    "                if (!isfinite(h2) || !isfinite(v)) flag_err(st, 1u);\n"
    "                var_out[b] = v;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Complex expect kernel (handles overlap, MPO expect, variance, local, correlators).\n"
    "inline float2 cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }\n"
    "inline float2 cconj(float2 a) { return float2(a.x, -a.y); }\n"
    "\n"
    "inline void dev_cgemm_nn(\n"
    "    uint M, uint N, uint K, device const float2 *A, uint lda,\n"
    "    device const float2 *B, uint ldb, device float2 *C, uint ldc,\n"
    "    bool add_c, uint tid)\n"
    "{\n"
    "    uint tot = M * N;\n"
    "    for (uint idx = tid; idx < tot; idx += 128u) {\n"
    "        uint r = idx / N, c = idx - r * N;\n"
    "        float2 s = add_c ? C[(ulong)r * ldc + c] : float2(0.0f, 0.0f);\n"
    "        for (uint k = 0u; k < K; k++) s += cmul(A[(ulong)r * lda + k], B[(ulong)k * ldb + c]);\n"
    "        C[(ulong)r * ldc + c] = s;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "inline void dev_cgemm_hn(\n"
    "    uint M, uint N, uint K, device const float2 *A, uint lda,\n"
    "    device const float2 *B, uint ldb, device float2 *C, uint ldc,\n"
    "    bool add_c, uint tid)\n"
    "{\n"
    "    uint tot = M * N;\n"
    "    for (uint idx = tid; idx < tot; idx += 128u) {\n"
    "        uint r = idx / N, c = idx - r * N;\n"
    "        float2 s = add_c ? C[(ulong)r * ldc + c] : float2(0.0f, 0.0f);\n"
    "        for (uint k = 0u; k < K; k++) s += cmul(cconj(A[(ulong)k * lda + r]), B[(ulong)k * ldb + c]);\n"
    "        C[(ulong)r * ldc + c] = s;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "kernel void tns_expect_cpx_f32(\n"
    "    device const float2 *psi [[buffer(0)]],\n"
    "    device const float2 *phi [[buffer(1)]],\n"
    "    device const float2 *mpo [[buffer(2)]],\n"
    "    device const float2 *op1 [[buffer(3)]],\n"
    "    device const float2 *op2 [[buffer(4)]],\n"
    "    device float2 *ov_out [[buffer(5)]],\n"
    "    device float2 *ex_out [[buffer(6)]],\n"
    "    device float *var_out [[buffer(7)]],\n"
    "    device float2 *loc_out [[buffer(8)]],\n"
    "    device float2 *corr_out [[buffer(9)]],\n"
    "    device float2 *scratch [[buffer(10)]],\n"
    "    device TnsState *st [[buffer(11)]],\n"
    "    constant ExpectParams &P [[buffer(12)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint b [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    if (b >= P.batch) return;\n"
    "    threadgroup float sh_r[8];\n"
    "    uint L = P.L, D = P.d, chi = P.chi, dw = (P.has_mpo != 0u) ? P.dw : 1u;\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    ulong site_sz = (ulong)D * c2;\n"
    "    ulong mpo_site = (ulong)dw * dw * D * D;\n"
    "    device const float2 *psi_b = psi + (ulong)b * L * site_sz;\n"
    "    device const float2 *phi_b = (P.has_phi != 0u) ? (phi + (ulong)b * L * site_sz) : psi_b;\n"
    "    device const float2 *mpo_b = (P.has_mpo != 0u)\n"
    "        ? (((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? (mpo + (ulong)b * L * mpo_site) : mpo)\n"
    "        : nullptr;\n"
    "    device const float2 *O2 = (P.has_op2 != 0u) ? op2 : op1;\n"
    "    device float2 *wk = scratch + (ulong)b * (P.scratch_stride >> 1);\n"
    "    device float2 *tmp0 = wk;\n"
    "    device float2 *tmp1 = tmp0 + c2;\n"
    "    device float2 *ptr = tmp1 + c2;\n"
    "    float2 ov_val = float2(0.0f, 0.0f);\n"
    "\n"
    "    if (P.want_ov != 0u || P.want_var != 0u || P.want_loc != 0u || P.want_corr != 0u) {\n"
    "        device float2 *EL = ptr;\n"
    "        device float2 *ER = EL + (ulong)(L + 1u) * c2;\n"
    "        for (ulong k = tid; k < c2; k += 128ul) EL[k] = (k == 0ul) ? float2(1.0f, 0.0f) : float2(0.0f, 0.0f);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint i = 0u; i < L; i++) {\n"
    "            device const float2 *El = EL + (ulong)i * c2;\n"
    "            device float2 *En = EL + (ulong)(i + 1u) * c2;\n"
    "            device const float2 *Ps = psi_b + (ulong)i * site_sz;\n"
    "            device const float2 *Ph = phi_b + (ulong)i * site_sz;\n"
    "            uint dl = (i == 0u) ? 1u : chi, dr = (i + 1u == L) ? 1u : chi;\n"
    "            for (ulong k = tid; k < c2; k += 128ul) En[k] = float2(0.0f, 0.0f);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint s = 0u; s < D; s++) {\n"
    "                dev_cgemm_nn(dl, dr, dl, El, chi, Ps + (ulong)s * c2, chi, tmp0, chi, false, tid);\n"
    "                dev_cgemm_hn(dr, dr, dl, Ph + (ulong)s * c2, chi, tmp0, chi, En, chi, true, tid);\n"
    "            }\n"
    "        }\n"
    "        ov_val = EL[(ulong)L * c2];\n"
    "        if (tid == 0u && (!isfinite(ov_val.x) || !isfinite(ov_val.y))) flag_err(st, 1u);\n"
    "        if (P.want_ov != 0u && tid == 0u) ov_out[b] = ov_val;\n"
    "\n"
    "        if (P.want_loc != 0u || P.want_corr != 0u) {\n"
    "            for (ulong k = tid; k < c2; k += 128ul) ER[(ulong)L * c2 + k] = (k == 0ul) ? float2(1.0f, 0.0f) : float2(0.0f, 0.0f);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (int ii = (int)L - 1; ii >= 0; ii--) {\n"
    "                uint i = (uint)ii;\n"
    "                device const float2 *Er = ER + (ulong)(i + 1u) * c2;\n"
    "                device float2 *En = ER + (ulong)i * c2;\n"
    "                device const float2 *Ps = psi_b + (ulong)i * site_sz;\n"
    "                device const float2 *Ph = phi_b + (ulong)i * site_sz;\n"
    "                uint dl = (i == 0u) ? 1u : chi, dr = (i + 1u == L) ? 1u : chi;\n"
    "                for (ulong k = tid; k < c2; k += 128ul) En[k] = float2(0.0f, 0.0f);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    device const float2 *ps = Ps + (ulong)s * c2;\n"
    "                    device const float2 *ph = Ph + (ulong)s * c2;\n"
    "                    for (uint idx = tid; idx < dr * dl; idx += 128u) {\n"
    "                        uint rb = idx / dl, lk = idx - rb * dl;\n"
    "                        float2 sv = float2(0.0f, 0.0f);\n"
    "                        for (uint rk = 0u; rk < dr; rk++) sv += cmul(Er[(ulong)rb * chi + rk], ps[(ulong)lk * chi + rk]);\n"
    "                        tmp0[(ulong)rb * chi + lk] = sv;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint idx = tid; idx < dl * dl; idx += 128u) {\n"
    "                        uint lb = idx / dl, lk = idx - lb * dl;\n"
    "                        float2 sv = En[(ulong)lb * chi + lk];\n"
    "                        for (uint rb = 0u; rb < dr; rb++) sv += cmul(cconj(ph[(ulong)lb * chi + rb]), tmp0[(ulong)rb * chi + lk]);\n"
    "                        En[(ulong)lb * chi + lk] = sv;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "            if (P.want_loc != 0u) {\n"
    "                for (uint i = 0u; i < L; i++) {\n"
    "                    device const float2 *El = EL + (ulong)i * c2;\n"
    "                    device const float2 *Er = ER + (ulong)(i + 1u) * c2;\n"
    "                    device const float2 *Ps = psi_b + (ulong)i * site_sz;\n"
    "                    device const float2 *Ph = phi_b + (ulong)i * site_sz;\n"
    "                    uint dl = (i == 0u) ? 1u : chi, dr = (i + 1u == L) ? 1u : chi;\n"
    "                    float2 acc = float2(0.0f, 0.0f);\n"
    "                    for (uint s = 0u; s < D; s++) {\n"
    "                        dev_cgemm_nn(dl, dr, dl, El, chi, Ps + (ulong)s * c2, chi, tmp0, chi, false, tid);\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            float2 o = op1[sp * D + s];\n"
    "                            if (o.x == 0.0f && o.y == 0.0f) continue;\n"
    "                            dev_cgemm_hn(dr, dr, dl, Ph + (ulong)sp * c2, chi, tmp0, chi, tmp1, chi, false, tid);\n"
    "                            float lr = 0.0f, li = 0.0f;\n"
    "                            for (uint idx = tid; idx < dr * dr; idx += 128u) {\n"
    "                                uint r = idx / dr, c = idx - r * dr;\n"
    "                                float2 pr = cmul(tmp1[(ulong)r * chi + c], Er[(ulong)r * chi + c]);\n"
    "                                lr += pr.x; li += pr.y;\n"
    "                            }\n"
    "                            float2 tr = float2(tg_sum4(lr, sid, sg, sh_r), tg_sum4(li, sid, sg, sh_r));\n"
    "                            acc += cmul(o, tr);\n"
    "                        }\n"
    "                    }\n"
    "                    if (tid == 0u) {\n"
    "                        if (!isfinite(acc.x) || !isfinite(acc.y)) flag_err(st, 1u);\n"
    "                        loc_out[(ulong)b * L + i] = acc;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            if (P.want_corr != 0u) {\n"
    "                uint i0 = P.corr_site_i;\n"
    "                device float2 *Ccur = ER + (ulong)(L + 1u) * c2;\n"
    "                device float2 *Cnxt = Ccur + c2;\n"
    "                for (uint j = 0u; j < L; j++) {\n"
    "                    if (j == i0) {\n"
    "                        device const float2 *El = EL + (ulong)i0 * c2;\n"
    "                        device const float2 *Er = ER + (ulong)(i0 + 1u) * c2;\n"
    "                        device const float2 *Ps = psi_b + (ulong)i0 * site_sz;\n"
    "                        device const float2 *Ph = phi_b + (ulong)i0 * site_sz;\n"
    "                        uint dl = (i0 == 0u) ? 1u : chi, dr = (i0 + 1u == L) ? 1u : chi;\n"
    "                        float2 acc = float2(0.0f, 0.0f);\n"
    "                        for (uint s = 0u; s < D; s++) {\n"
    "                            dev_cgemm_nn(dl, dr, dl, El, chi, Ps + (ulong)s * c2, chi, tmp0, chi, false, tid);\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                float2 o12 = float2(0.0f, 0.0f);\n"
    "                                for (uint sm = 0u; sm < D; sm++) o12 += cmul(op1[sp * D + sm], O2[sm * D + s]);\n"
    "                                if (o12.x == 0.0f && o12.y == 0.0f) continue;\n"
    "                                dev_cgemm_hn(dr, dr, dl, Ph + (ulong)sp * c2, chi, tmp0, chi, tmp1, chi, false, tid);\n"
    "                                float lr = 0.0f, li = 0.0f;\n"
    "                                for (uint idx = tid; idx < dr * dr; idx += 128u) {\n"
    "                                    uint r = idx / dr, c = idx - r * dr;\n"
    "                                    float2 pr = cmul(tmp1[(ulong)r * chi + c], Er[(ulong)r * chi + c]);\n"
    "                                    lr += pr.x; li += pr.y;\n"
    "                                }\n"
    "                                float2 tr = float2(tg_sum4(lr, sid, sg, sh_r), tg_sum4(li, sid, sg, sh_r));\n"
    "                                acc += cmul(o12, tr);\n"
    "                            }\n"
    "                        }\n"
    "                        if (tid == 0u) {\n"
    "                            if (!isfinite(acc.x) || !isfinite(acc.y)) flag_err(st, 1u);\n"
    "                            corr_out[(ulong)b * L + j] = acc;\n"
    "                        }\n"
    "                    } else {\n"
    "                        uint a = min(i0, j), z = max(i0, j);\n"
    "                        device const float2 *Oa = (i0 < j) ? op1 : O2;\n"
    "                        device const float2 *Oz = (i0 < j) ? O2 : op1;\n"
    "                        device const float2 *El = EL + (ulong)a * c2;\n"
    "                        device const float2 *Pa = psi_b + (ulong)a * site_sz;\n"
    "                        device const float2 *Fa = phi_b + (ulong)a * site_sz;\n"
    "                        uint da_l = (a == 0u) ? 1u : chi;\n"
    "                        for (ulong k = tid; k < c2; k += 128ul) Ccur[k] = float2(0.0f, 0.0f);\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        for (uint s = 0u; s < D; s++) {\n"
    "                            dev_cgemm_nn(da_l, chi, da_l, El, chi, Pa + (ulong)s * c2, chi, tmp0, chi, false, tid);\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                float2 o = Oa[sp * D + s];\n"
    "                                if (o.x == 0.0f && o.y == 0.0f) continue;\n"
    "                                dev_cgemm_hn(chi, chi, da_l, Fa + (ulong)sp * c2, chi, tmp0, chi, tmp1, chi, false, tid);\n"
    "                                for (ulong k = tid; k < c2; k += 128ul) Ccur[k] += cmul(o, tmp1[k]);\n"
    "                                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                            }\n"
    "                        }\n"
    "                        for (uint k = a + 1u; k < z; k++) {\n"
    "                            device const float2 *Pk = psi_b + (ulong)k * site_sz;\n"
    "                            device const float2 *Fk = phi_b + (ulong)k * site_sz;\n"
    "                            for (ulong idx = tid; idx < c2; idx += 128ul) Cnxt[idx] = float2(0.0f, 0.0f);\n"
    "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                            for (uint s = 0u; s < D; s++) {\n"
    "                                dev_cgemm_nn(chi, chi, chi, Ccur, chi, Pk + (ulong)s * c2, chi, tmp0, chi, false, tid);\n"
    "                                dev_cgemm_hn(chi, chi, chi, Fk + (ulong)s * c2, chi, tmp0, chi, Cnxt, chi, true, tid);\n"
    "                            }\n"
    "                            device float2 *sw = Ccur; Ccur = Cnxt; Cnxt = sw;\n"
    "                        }\n"
    "                        device const float2 *Er = ER + (ulong)(z + 1u) * c2;\n"
    "                        device const float2 *Pz = psi_b + (ulong)z * site_sz;\n"
    "                        device const float2 *Fz = phi_b + (ulong)z * site_sz;\n"
    "                        uint dz_r = (z + 1u == L) ? 1u : chi;\n"
    "                        float2 acc = float2(0.0f, 0.0f);\n"
    "                        for (uint s = 0u; s < D; s++) {\n"
    "                            dev_cgemm_nn(chi, dz_r, chi, Ccur, chi, Pz + (ulong)s * c2, chi, tmp0, chi, false, tid);\n"
    "                            for (uint sp = 0u; sp < D; sp++) {\n"
    "                                float2 o = Oz[sp * D + s];\n"
    "                                if (o.x == 0.0f && o.y == 0.0f) continue;\n"
    "                                dev_cgemm_hn(dz_r, dz_r, chi, Fz + (ulong)sp * c2, chi, tmp0, chi, tmp1, chi, false, tid);\n"
    "                                float lr = 0.0f, li = 0.0f;\n"
    "                                for (uint idx = tid; idx < dz_r * dz_r; idx += 128u) {\n"
    "                                    uint r = idx / dz_r, c = idx - r * dz_r;\n"
    "                                    float2 pr = cmul(tmp1[(ulong)r * chi + c], Er[(ulong)r * chi + c]);\n"
    "                                    lr += pr.x; li += pr.y;\n"
    "                                }\n"
    "                                float2 tr = float2(tg_sum4(lr, sid, sg, sh_r), tg_sum4(li, sid, sg, sh_r));\n"
    "                                acc += cmul(o, tr);\n"
    "                            }\n"
    "                        }\n"
    "                        if (tid == 0u) {\n"
    "                            if (!isfinite(acc.x) || !isfinite(acc.y)) flag_err(st, 1u);\n"
    "                            corr_out[(ulong)b * L + j] = acc;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    float2 ex_val = float2(0.0f, 0.0f);\n"
    "    if (P.has_mpo != 0u && (P.want_ex != 0u || P.want_var != 0u)) {\n"
    "        device float2 *E0 = ptr;\n"
    "        device float2 *E1 = E0 + (ulong)dw * c2;\n"
    "        device float2 *U = E1 + (ulong)dw * c2;\n"
    "        ulong ec = (ulong)dw * c2;\n"
    "        for (ulong k = tid; k < ec; k += 128ul) E0[k] = (k == 0ul) ? float2(1.0f, 0.0f) : float2(0.0f, 0.0f);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint i = 0u; i < L; i++) {\n"
    "            device const float2 *Ps = psi_b + (ulong)i * site_sz;\n"
    "            device const float2 *Ph = phi_b + (ulong)i * site_sz;\n"
    "            device const float2 *Wi = mpo_b + (ulong)i * mpo_site;\n"
    "            uint dl = (i == 0u) ? 1u : chi, dr = (i + 1u == L) ? 1u : chi;\n"
    "            uint wl_max = (i == 0u) ? 1u : dw, wr_max = (i + 1u == L) ? 1u : dw;\n"
    "            for (ulong k = tid; k < (ulong)wr_max * D * c2; k += 128ul) U[k] = float2(0.0f, 0.0f);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint wl = 0u; wl < wl_max; wl++) {\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    bool nz = false;\n"
    "                    for (uint wr = 0u; wr < wr_max && !nz; wr++) {\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            float2 wv = Wi[(((ulong)wl * dw + wr) * D + sp) * D + s];\n"
    "                            if (wv.x != 0.0f || wv.y != 0.0f) { nz = true; break; }\n"
    "                        }\n"
    "                    }\n"
    "                    if (!nz) continue;\n"
    "                    dev_cgemm_nn(dl, dr, dl, E0 + (ulong)wl * c2, chi, Ps + (ulong)s * c2, chi, tmp0, chi, false, tid);\n"
    "                    for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            float2 wv = Wi[(((ulong)wl * dw + wr) * D + sp) * D + s];\n"
    "                            if (wv.x == 0.0f && wv.y == 0.0f) continue;\n"
    "                            device float2 *dst = U + ((ulong)wr * D + sp) * c2;\n"
    "                            for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                                uint r = idx / dr, c = idx - r * dr;\n"
    "                                dst[(ulong)r * chi + c] += cmul(wv, tmp0[(ulong)r * chi + c]);\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            }\n"
    "            for (ulong k = tid; k < ec; k += 128ul) E1[k] = float2(0.0f, 0.0f);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "                for (uint sp = 0u; sp < D; sp++) {\n"
    "                    dev_cgemm_hn(dr, dr, dl, Ph + (ulong)sp * c2, chi, U + ((ulong)wr * D + sp) * c2, chi, E1 + (ulong)wr * c2, chi, true, tid);\n"
    "                }\n"
    "            }\n"
    "            device float2 *sw = E0; E0 = E1; E1 = sw;\n"
    "        }\n"
    "        ex_val = E0[0];\n"
    "        if (tid == 0u && (!isfinite(ex_val.x) || !isfinite(ex_val.y))) flag_err(st, 1u);\n"
    "        if (P.want_ex != 0u && tid == 0u) ex_out[b] = ex_val;\n"
    "    }\n"
    "\n"
    "    if (P.want_var != 0u && P.has_mpo != 0u) {\n"
    "        if (ov_val.x <= 0.0f) {\n"
    "            if (tid == 0u) { flag_err(st, 2u); var_out[b] = 0.0f; }\n"
    "        } else {\n"
    "            ulong dw2 = (ulong)dw * dw;\n"
    "            device float2 *E0 = ptr;\n"
    "            device float2 *E1 = E0 + dw2 * c2;\n"
    "            device float2 *U1 = E1 + dw2 * c2;\n"
    "            device float2 *U2 = U1 + dw2 * D * c2;\n"
    "            for (ulong k = tid; k < dw2 * c2; k += 128ul) E0[k] = (k == 0ul) ? float2(1.0f, 0.0f) : float2(0.0f, 0.0f);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint i = 0u; i < L; i++) {\n"
    "                device const float2 *Ps = psi_b + (ulong)i * site_sz;\n"
    "                device const float2 *Wi = mpo_b + (ulong)i * mpo_site;\n"
    "                uint dl = (i == 0u) ? 1u : chi, dr = (i + 1u == L) ? 1u : chi;\n"
    "                uint wl_max = (i == 0u) ? 1u : dw, wr_max = (i + 1u == L) ? 1u : dw;\n"
    "                for (ulong k = tid; k < (ulong)wl_max * wr_max * D * c2; k += 128ul) U1[k] = float2(0.0f, 0.0f);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint w1 = 0u; w1 < wl_max; w1++) {\n"
    "                    for (uint w2 = 0u; w2 < wl_max; w2++) {\n"
    "                        for (uint s = 0u; s < D; s++) {\n"
    "                            bool nz = false;\n"
    "                            for (uint w2p = 0u; w2p < wr_max && !nz; w2p++) {\n"
    "                                for (uint sm = 0u; sm < D; sm++) {\n"
    "                                    float2 wv = Wi[(((ulong)w2 * dw + w2p) * D + sm) * D + s];\n"
    "                                    if (wv.x != 0.0f || wv.y != 0.0f) { nz = true; break; }\n"
    "                                }\n"
    "                            }\n"
    "                            if (!nz) continue;\n"
    "                            dev_cgemm_nn(dl, dr, dl, E0 + ((ulong)w1 * dw + w2) * c2, chi, Ps + (ulong)s * c2, chi, tmp0, chi, false, tid);\n"
    "                            for (uint w2p = 0u; w2p < wr_max; w2p++) {\n"
    "                                for (uint sm = 0u; sm < D; sm++) {\n"
    "                                    float2 wv = Wi[(((ulong)w2 * dw + w2p) * D + sm) * D + s];\n"
    "                                    if (wv.x == 0.0f && wv.y == 0.0f) continue;\n"
    "                                    device float2 *dst = U1 + (((ulong)w1 * wr_max + w2p) * D + sm) * c2;\n"
    "                                    for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                                        uint r = idx / dr, c = idx - r * dr;\n"
    "                                        dst[(ulong)r * chi + c] += cmul(wv, tmp0[(ulong)r * chi + c]);\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                for (ulong k = tid; k < (ulong)wr_max * wr_max * D * c2; k += 128ul) U2[k] = float2(0.0f, 0.0f);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint w1 = 0u; w1 < wl_max; w1++) {\n"
    "                    for (uint w1p = 0u; w1p < wr_max; w1p++) {\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            for (uint sm = 0u; sm < D; sm++) {\n"
    "                                float2 wv = Wi[(((ulong)w1 * dw + w1p) * D + sp) * D + sm];\n"
    "                                if (wv.x == 0.0f && wv.y == 0.0f) continue;\n"
    "                                for (uint w2p = 0u; w2p < wr_max; w2p++) {\n"
    "                                    device const float2 *src = U1 + (((ulong)w1 * wr_max + w2p) * D + sm) * c2;\n"
    "                                    device float2 *dst = U2 + (((ulong)w1p * wr_max + w2p) * D + sp) * c2;\n"
    "                                    for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                                        uint r = idx / dr, c = idx - r * dr;\n"
    "                                        dst[(ulong)r * chi + c] += cmul(wv, src[(ulong)r * chi + c]);\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (ulong k = tid; k < dw2 * c2; k += 128ul) E1[k] = float2(0.0f, 0.0f);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint w1p = 0u; w1p < wr_max; w1p++) {\n"
    "                    for (uint w2p = 0u; w2p < wr_max; w2p++) {\n"
    "                        for (uint sp = 0u; sp < D; sp++) {\n"
    "                            dev_cgemm_hn(dr, dr, dl, Ps + (ulong)sp * c2, chi, U2 + (((ulong)w1p * wr_max + w2p) * D + sp) * c2, chi, E1 + ((ulong)w1p * dw + w2p) * c2, chi, true, tid);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                device float2 *sw = E0; E0 = E1; E1 = sw;\n"
    "            }\n"
    "            if (tid == 0u) {\n"
    "                float h2r = E0[0].x;\n"
    "                float mr = ex_val.x / ov_val.x, mi = ex_val.y / ov_val.x;\n"
    "                float v = (h2r / ov_val.x) - (mr * mr + mi * mi);\n"
    "                if (!isfinite(h2r) || !isfinite(v)) flag_err(st, 1u);\n"
    "                var_out[b] = v;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Operation 2: Batched MPS Canonicalization & TT-SVD Truncation\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void tns_canon_f32(\n"
    "    device const float *psi_in [[buffer(0)]],\n"
    "    device float *psi_out [[buffer(1)]],\n"
    "    device float *ent_out [[buffer(2)]],\n"
    "    device float *disc_out [[buffer(3)]],\n"
    "    device float *norm_out [[buffer(4)]],\n"
    "    device float *scratch [[buffer(5)]],\n"
    "    device TnsState *st [[buffer(6)]],\n"
    "    constant CanonParams &P [[buffer(7)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint b [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    if (b >= P.batch) return;\n"
    "    threadgroup float smem[4608];\n"
    "    threadgroup float sh_d[256];\n"
    "    threadgroup float sh_e[256];\n"
    "    threadgroup float sh_cl[256];\n"
    "    threadgroup float sh_sl[256];\n"
    "    threadgroup float sh_cr[256];\n"
    "    threadgroup float sh_sr[256];\n"
    "    threadgroup float sh_r[8];\n"
    "    threadgroup uint sh_u[8];\n"
    "    threadgroup uint r_dim[513];\n"
    "    threadgroup float *sa = smem;\n"
    "    threadgroup float *sb = smem + 1024u;\n"
    "    uint L = P.L, D = P.d, ci = P.chi_in, co = P.chi_out;\n"
    "    bool right_c = (P.flags & TNS_FLAG_RIGHT_CANON) != 0u;\n"
    "    bool norm_f = (P.flags & TNS_FLAG_NORMALIZE) != 0u;\n"
    "    ulong ci2 = (ulong)ci * ci, co2 = (ulong)co * co;\n"
    "    ulong site_in = (ulong)D * ci2, site_out = (ulong)D * co2;\n"
    "    ulong max_m = (ulong)D * ci;\n"
    "\n"
    "    device const float *pin = psi_in + (ulong)b * L * site_in;\n"
    "    device float *pout = psi_out + (ulong)b * L * site_out;\n"
    "    device float *wk = scratch + (ulong)b * P.scratch_stride;\n"
    "    device float *cur = wk;\n"
    "    device float *M = cur + (ulong)L * site_in;\n"
    "    device float *R = M + max_m * ci;\n"
    "    device float *U = R + ci2;\n"
    "    device float *Vt = U + max_m * ci;\n"
    "    device float *tmp = Vt + ci2;\n"
    "    device float *A_svd = tmp + max_m * ci;\n"
    "\n"
    "    for (ulong i = tid; i < (ulong)L * site_in; i += 128ul) cur[i] = pin[i];\n"
    "    for (ulong i = tid; i < (ulong)L * site_out; i += 128ul) pout[i] = 0.0f;\n"
    "    for (uint i = tid; i <= L; i += 128u) r_dim[i] = (i == 0u || i == L) ? 1u : ci;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float disc_total = 0.0f;\n"
    "    float final_norm = 0.0f;\n"
    "    uint eb = 0u;\n"
    "\n"
    "    if (!right_c) {\n"
    "        for (uint step = 0u; step + 1u < L; step++) {\n"
    "            uint i = L - 1u - step;\n"
    "            uint dl = r_dim[i], dr = r_dim[i + 1u], dl_prev = r_dim[i - 1u];\n"
    "            uint rows = D * dr, cols = dl;\n"
    "            device float *Ai = cur + (ulong)i * site_in;\n"
    "            device float *Ap = cur + (ulong)(i - 1u) * site_in;\n"
    "            if (rows >= cols) {\n"
    "                for (uint idx = tid; idx < rows * cols; idx += 128u) {\n"
    "                    uint r = idx / cols, a = idx - r * cols;\n"
    "                    uint s = r / dr, bt = r - s * dr;\n"
    "                    M[idx] = Ai[(ulong)s * ci2 + (ulong)a * ci + bt];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                eb |= dev_qr_f32(rows, cols, M, R, smem, sh_cl, sh_r, sh_u, tid, sid, sg);\n"
    "                for (ulong k = tid; k < site_in; k += 128ul) Ai[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint idx = tid; idx < rows * cols; idx += 128u) {\n"
    "                    uint r = idx / cols, a = idx - r * cols;\n"
    "                    uint s = r / dr, bt = r - s * dr;\n"
    "                    Ai[(ulong)s * ci2 + (ulong)a * ci + bt] = M[idx];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    dev_gemm_mma(dl_prev, cols, cols, Ap + (ulong)s * ci2, ci, false, R, cols, true, tmp, ci, false, sa, sb, tid, sg);\n"
    "                    for (ulong k = tid; k < ci2; k += 128ul) {\n"
    "                        uint a = (uint)(k / ci), bt = (uint)(k - (ulong)a * ci);\n"
    "                        Ap[(ulong)s * ci2 + k] = (a < dl_prev && bt < cols) ? tmp[k] : 0.0f;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            } else {\n"
    "                for (uint idx = tid; idx < dl * rows; idx += 128u) {\n"
    "                    uint a = idx / rows, r = idx - a * rows;\n"
    "                    uint s = r / dr, bt = r - s * dr;\n"
    "                    M[idx] = Ai[(ulong)s * ci2 + (ulong)a * ci + bt];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (ulong k = tid; k < site_in; k += 128ul) Ai[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint r = tid; r < rows; r += 128u) {\n"
    "                    uint s = r / dr, bt = r - s * dr;\n"
    "                    Ai[(ulong)s * ci2 + (ulong)r * ci + bt] = 1.0f;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    dev_gemm_mma(dl_prev, rows, dl, Ap + (ulong)s * ci2, ci, false, M, rows, false, tmp, ci, false, sa, sb, tid, sg);\n"
    "                    for (ulong k = tid; k < ci2; k += 128ul) {\n"
    "                        uint a = (uint)(k / ci), bt = (uint)(k - (ulong)a * ci);\n"
    "                        Ap[(ulong)s * ci2 + k] = (a < dl_prev && bt < rows) ? tmp[k] : 0.0f;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                if (tid == 0u) r_dim[i] = rows;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        uint cur_dl = 1u;\n"
    "        for (uint i = 0u; i + 1u < L; i++) {\n"
    "            uint dr = r_dim[i + 1u], m = D * cur_dl, n = dr;\n"
    "            uint k_svd = min(m, n);\n"
    "            device const float *Ai = cur + (ulong)i * site_in;\n"
    "            for (uint idx = tid; idx < m * n; idx += 128u) {\n"
    "                uint r = idx / n, bt = idx - r * n;\n"
    "                uint s = r / cur_dl, a = r - s * cur_dl;\n"
    "                M[idx] = Ai[(ulong)s * ci2 + (ulong)a * ci + bt];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (m >= n) {\n"
    "                eb |= dev_qr_f32(m, n, M, R, smem, sh_cl, sh_r, sh_u, tid, sid, sg);\n"
    "                eb |= dev_svd_real_f32(n, n, min(n, co), R, A_svd, tmp, Vt, smem, sh_d, sh_e, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "                dev_gemm_mma(m, n, n, M, n, false, tmp, n, false, U, n, false, sa, sb, tid, sg);\n"
    "            } else {\n"
    "                for (uint idx = tid; idx < m * n; idx += 128u) {\n"
    "                    uint r = idx / n, c = idx - r * n;\n"
    "                    tmp[(ulong)c * m + r] = M[idx];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                eb |= dev_qr_f32(n, m, tmp, R, smem, sh_cl, sh_r, sh_u, tid, sid, sg);\n"
    "                for (uint idx = tid; idx < m * m; idx += 128u) {\n"
    "                    uint r = idx / m, c = idx - r * m;\n"
    "                    M[idx] = R[(ulong)c * m + r];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                eb |= dev_svd_real_f32(m, m, min(m, co), M, A_svd, U, R, smem, sh_d, sh_e, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "                dev_gemm_mma(m, n, m, R, m, false, tmp, m, true, Vt, n, false, sa, sb, tid, sg);\n"
    "            }\n"
    "            float bdisc = 0.0f;\n"
    "            uint rk = dev_trunc_rank(sh_d, k_svd, co, P.cutoff, bdisc);\n"
    "            if (tid == 0u) {\n"
    "                disc_total += bdisc;\n"
    "                if (P.want_ent != 0u) ent_out[(ulong)b * (L - 1u) + i] = dev_vn_entropy(sh_d, k_svd);\n"
    "            }\n"
    "            device float *Ao = pout + (ulong)i * site_out;\n"
    "            for (uint idx = tid; idx < m * rk; idx += 128u) {\n"
    "                uint r = idx / rk, k = idx - r * rk;\n"
    "                uint s = r / cur_dl, a = r - s * cur_dl;\n"
    "                Ao[(ulong)s * co2 + (ulong)a * co + k] = U[(ulong)r * k_svd + k];\n"
    "            }\n"
    "            for (uint idx = tid; idx < rk * n; idx += 128u) {\n"
    "                uint k = idx / n, c = idx - k * n;\n"
    "                R[idx] = sh_d[k] * Vt[(ulong)k * n + c];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint dr_next = r_dim[i + 2u];\n"
    "            device float *An = cur + (ulong)(i + 1u) * site_in;\n"
    "            for (uint s = 0u; s < D; s++) {\n"
    "                dev_gemm_mma(rk, dr_next, n, R, n, false, An + (ulong)s * ci2, ci, false, tmp, ci, false, sa, sb, tid, sg);\n"
    "                for (ulong k = tid; k < ci2; k += 128ul) {\n"
    "                    uint a = (uint)(k / ci), bt = (uint)(k - (ulong)a * ci);\n"
    "                    An[(ulong)s * ci2 + k] = (a < rk && bt < dr_next) ? tmp[k] : 0.0f;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            cur_dl = rk;\n"
    "        }\n"
    "        device const float *Al = cur + (ulong)(L - 1u) * site_in;\n"
    "        device float *Aol = pout + (ulong)(L - 1u) * site_out;\n"
    "        float lmx = 0.0f; uint lb = 0u;\n"
    "        for (uint idx = tid; idx < D * cur_dl; idx += 128u) {\n"
    "            uint s = idx / cur_dl, a = idx - s * cur_dl;\n"
    "            float v = Al[(ulong)s * ci2 + (ulong)a * ci];\n"
    "            if (!isfinite(v)) lb = 1u; else lmx = max(lmx, fabs(v));\n"
    "        }\n"
    "        eb |= tg_or4(lb, sid, sg, sh_u);\n"
    "        float mx = tg_max4(lmx, sid, sg, sh_r);\n"
    "        float lss = 0.0f;\n"
    "        if (mx > 0.0f) {\n"
    "            for (uint idx = tid; idx < D * cur_dl; idx += 128u) {\n"
    "                uint s = idx / cur_dl, a = idx - s * cur_dl;\n"
    "                float r = Al[(ulong)s * ci2 + (ulong)a * ci] / mx;\n"
    "                lss += r * r;\n"
    "            }\n"
    "        }\n"
    "        final_norm = (mx > 0.0f) ? (mx * sqrt(tg_sum4(lss, sid, sg, sh_r))) : 0.0f;\n"
    "        if (!isfinite(final_norm)) eb |= 1u;\n"
    "        if (norm_f && final_norm == 0.0f) eb |= 2u;\n"
    "        for (uint idx = tid; idx < D * cur_dl; idx += 128u) {\n"
    "            uint s = idx / cur_dl, a = idx - s * cur_dl;\n"
    "            float v = Al[(ulong)s * ci2 + (ulong)a * ci];\n"
    "            if (norm_f && final_norm > 0.0f) v = v / final_norm;\n"
    "            Aol[(ulong)s * co2 + (ulong)a * co] = v;\n"
    "        }\n"
    "    } else {\n"
    "        // Right-canonical: Sweep 1 Left-to-Right QR, Sweep 2 Right-to-Left TT-SVD.\n"
    "        for (uint i = 0u; i + 1u < L; i++) {\n"
    "            uint dl = r_dim[i], dr = r_dim[i + 1u], dr_next = r_dim[i + 2u];\n"
    "            uint rows = D * dl, cols = dr;\n"
    "            device float *Ai = cur + (ulong)i * site_in;\n"
    "            device float *An = cur + (ulong)(i + 1u) * site_in;\n"
    "            if (rows >= cols) {\n"
    "                for (uint idx = tid; idx < rows * cols; idx += 128u) {\n"
    "                    uint r = idx / cols, bt = idx - r * cols;\n"
    "                    uint s = r / dl, a = r - s * dl;\n"
    "                    M[idx] = Ai[(ulong)s * ci2 + (ulong)a * ci + bt];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                eb |= dev_qr_f32(rows, cols, M, R, smem, sh_cl, sh_r, sh_u, tid, sid, sg);\n"
    "                for (ulong k = tid; k < site_in; k += 128ul) Ai[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint idx = tid; idx < rows * cols; idx += 128u) {\n"
    "                    uint r = idx / cols, bt = idx - r * cols;\n"
    "                    uint s = r / dl, a = r - s * dl;\n"
    "                    Ai[(ulong)s * ci2 + (ulong)a * ci + bt] = M[idx];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    dev_gemm_mma(cols, dr_next, cols, R, cols, false, An + (ulong)s * ci2, ci, false, tmp, ci, false, sa, sb, tid, sg);\n"
    "                    for (ulong k = tid; k < ci2; k += 128ul) {\n"
    "                        uint a = (uint)(k / ci), bt = (uint)(k - (ulong)a * ci);\n"
    "                        An[(ulong)s * ci2 + k] = (a < cols && bt < dr_next) ? tmp[k] : 0.0f;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "            } else {\n"
    "                for (uint idx = tid; idx < rows * cols; idx += 128u) {\n"
    "                    uint r = idx / cols, bt = idx - r * cols;\n"
    "                    uint s = r / dl, a = r - s * dl;\n"
    "                    M[idx] = Ai[(ulong)s * ci2 + (ulong)a * ci + bt];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (ulong k = tid; k < site_in; k += 128ul) Ai[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint r = tid; r < rows; r += 128u) {\n"
    "                    uint s = r / dl, a = r - s * dl;\n"
    "                    Ai[(ulong)s * ci2 + (ulong)a * ci + r] = 1.0f;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    dev_gemm_mma(rows, dr_next, cols, M, cols, false, An + (ulong)s * ci2, ci, false, tmp, ci, false, sa, sb, tid, sg);\n"
    "                    for (ulong k = tid; k < ci2; k += 128ul) {\n"
    "                        uint a = (uint)(k / ci), bt = (uint)(k - (ulong)a * ci);\n"
    "                        An[(ulong)s * ci2 + k] = (a < rows && bt < dr_next) ? tmp[k] : 0.0f;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                if (tid == 0u) r_dim[i + 1u] = rows;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        uint cur_dr = 1u;\n"
    "        for (uint step = 0u; step + 1u < L; step++) {\n"
    "            uint i = L - 1u - step;\n"
    "            uint dl = r_dim[i], m = dl, n = D * cur_dr;\n"
    "            uint k_svd = min(m, n);\n"
    "            device const float *Ai = cur + (ulong)i * site_in;\n"
    "            for (uint idx = tid; idx < n * m; idx += 128u) {\n"
    "                uint r = idx / m, a = idx - r * m;\n"
    "                uint s = r / cur_dr, bt = r - s * cur_dr;\n"
    "                M[idx] = Ai[(ulong)s * ci2 + (ulong)a * ci + bt];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (n >= m) {\n"
    "                eb |= dev_qr_f32(n, m, M, R, smem, sh_cl, sh_r, sh_u, tid, sid, sg);\n"
    "                eb |= dev_svd_real_f32(m, m, min(m, co), R, A_svd, tmp, Vt, smem, sh_d, sh_e, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "                dev_gemm_mma(n, m, m, M, m, false, tmp, m, false, U, m, false, sa, sb, tid, sg);\n"
    "            } else {\n"
    "                for (uint idx = tid; idx < m * n; idx += 128u) {\n"
    "                    uint r = idx / n, c = idx - r * n;\n"
    "                    tmp[idx] = M[(ulong)c * m + r];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                eb |= dev_qr_f32(m, n, tmp, R, smem, sh_cl, sh_r, sh_u, tid, sid, sg);\n"
    "                eb |= dev_svd_real_f32(n, n, min(n, co), R, A_svd, M, U, smem, sh_d, sh_e, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "                dev_gemm_mma(m, n, n, tmp, n, false, M, n, false, R, n, false, sa, sb, tid, sg);\n"
    "                for (uint idx = tid; idx < n * m; idx += 128u) {\n"
    "                    uint r = idx / m, c = idx - r * m;\n"
    "                    Vt[idx] = R[(ulong)c * n + r];\n"
    "                }\n"
    "                for (uint idx = tid; idx < n * n; idx += 128u) {\n"
    "                    uint r = idx / n, c = idx - r * n;\n"
    "                    M[idx] = U[(ulong)c * n + r];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint idx = tid; idx < n * n; idx += 128u) U[idx] = M[idx];\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            float bdisc = 0.0f;\n"
    "            uint rk = dev_trunc_rank(sh_d, k_svd, co, P.cutoff, bdisc);\n"
    "            if (tid == 0u) {\n"
    "                disc_total += bdisc;\n"
    "                if (P.want_ent != 0u) ent_out[(ulong)b * (L - 1u) + (i - 1u)] = dev_vn_entropy(sh_d, k_svd);\n"
    "            }\n"
    "            device float *Ao = pout + (ulong)i * site_out;\n"
    "            for (uint idx = tid; idx < n * rk; idx += 128u) {\n"
    "                uint r = idx / rk, k = idx - r * rk;\n"
    "                uint s = r / cur_dr, bt = r - s * cur_dr;\n"
    "                Ao[(ulong)s * co2 + (ulong)k * co + bt] = U[(ulong)r * k_svd + k];\n"
    "            }\n"
    "            for (uint idx = tid; idx < m * rk; idx += 128u) {\n"
    "                uint a = idx / rk, k = idx - a * rk;\n"
    "                R[idx] = Vt[(ulong)k * m + a] * sh_d[k];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint dl_prev = r_dim[i - 1u];\n"
    "            device float *Ap = cur + (ulong)(i - 1u) * site_in;\n"
    "            for (uint s = 0u; s < D; s++) {\n"
    "                dev_gemm_mma(dl_prev, rk, m, Ap + (ulong)s * ci2, ci, false, R, rk, false, tmp, ci, false, sa, sb, tid, sg);\n"
    "                for (ulong k = tid; k < ci2; k += 128ul) {\n"
    "                    uint a = (uint)(k / ci), bt = (uint)(k - (ulong)a * ci);\n"
    "                    Ap[(ulong)s * ci2 + k] = (a < dl_prev && bt < rk) ? tmp[k] : 0.0f;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            cur_dr = rk;\n"
    "        }\n"
    "        float lmx = 0.0f; uint lb = 0u;\n"
    "        for (uint idx = tid; idx < D * cur_dr; idx += 128u) {\n"
    "            uint s = idx / cur_dr, bt = idx - s * cur_dr;\n"
    "            float v = cur[(ulong)s * ci2 + bt];\n"
    "            if (!isfinite(v)) lb = 1u; else lmx = max(lmx, fabs(v));\n"
    "        }\n"
    "        eb |= tg_or4(lb, sid, sg, sh_u);\n"
    "        float mx = tg_max4(lmx, sid, sg, sh_r);\n"
    "        float lss = 0.0f;\n"
    "        if (mx > 0.0f) {\n"
    "            for (uint idx = tid; idx < D * cur_dr; idx += 128u) {\n"
    "                uint s = idx / cur_dr, bt = idx - s * cur_dr;\n"
    "                float r = cur[(ulong)s * ci2 + bt] / mx;\n"
    "                lss += r * r;\n"
    "            }\n"
    "        }\n"
    "        final_norm = (mx > 0.0f) ? (mx * sqrt(tg_sum4(lss, sid, sg, sh_r))) : 0.0f;\n"
    "        if (!isfinite(final_norm)) eb |= 1u;\n"
    "        if (norm_f && final_norm == 0.0f) eb |= 2u;\n"
    "        for (uint idx = tid; idx < D * cur_dr; idx += 128u) {\n"
    "            uint s = idx / cur_dr, bt = idx - s * cur_dr;\n"
    "            float v = cur[(ulong)s * ci2 + bt];\n"
    "            if (norm_f && final_norm > 0.0f) v = v / final_norm;\n"
    "            pout[(ulong)s * co2 + bt] = v;\n"
    "        }\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        if (!isfinite(final_norm) || !isfinite(disc_total)) eb |= 1u;\n"
    "        if (eb != 0u) flag_err(st, eb);\n"
    "        if (P.want_disc != 0u) disc_out[b] = disc_total;\n"
    "        if (P.want_norm != 0u) norm_out[b] = final_norm;\n"
    "    }\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Operation 3: Batched MPO-MPS Zip-Up Compression\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void tns_mpo_apply_f32(\n"
    "    device const float *psi_in [[buffer(0)]],\n"
    "    device const float *mpo [[buffer(1)]],\n"
    "    device float *psi_out [[buffer(2)]],\n"
    "    device float *disc_out [[buffer(3)]],\n"
    "    device float *scratch [[buffer(4)]],\n"
    "    device TnsState *st [[buffer(5)]],\n"
    "    constant MpoApplyParams &P [[buffer(6)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint b [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    if (b >= P.batch) return;\n"
    "    threadgroup float smem[4608];\n"
    "    threadgroup float sh_d[256];\n"
    "    threadgroup float sh_e[256];\n"
    "    threadgroup float sh_cl[256];\n"
    "    threadgroup float sh_sl[256];\n"
    "    threadgroup float sh_cr[256];\n"
    "    threadgroup float sh_sr[256];\n"
    "    threadgroup float sh_r[8];\n"
    "    threadgroup uint sh_u[8];\n"
    "    threadgroup float *sa = smem;\n"
    "    threadgroup float *sb = smem + 1024u;\n"
    "\n"
    "    uint L = P.L, D = P.d, ci = P.chi_in, co = P.chi_out, dw = P.dw;\n"
    "    bool norm_f = (P.flags & TNS_FLAG_NORMALIZE) != 0u;\n"
    "    ulong ci2 = (ulong)ci * ci, co2 = (ulong)co * co;\n"
    "    ulong site_in = (ulong)D * ci2, site_out = (ulong)D * co2;\n"
    "    ulong mpo_site = (ulong)dw * dw * D * D;\n"
    "    ulong max_m = (ulong)D * co, max_n = (ulong)dw * ci;\n"
    "    ulong max_k = min(max_m, max_n), max_dim = max(max_m, max_n);\n"
    "\n"
    "    device const float *pin = psi_in + (ulong)b * L * site_in;\n"
    "    device const float *mpo_b = ((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? (mpo + (ulong)b * L * mpo_site) : mpo;\n"
    "    device float *pout = psi_out + (ulong)b * L * site_out;\n"
    "    device float *wk = scratch + (ulong)b * P.scratch_stride;\n"
    "    device float *Ccur = wk;\n"
    "    device float *X = Ccur + (ulong)co * max_n;\n"
    "    device float *Y = X + (ulong)co * dw * D * ci;\n"
    "    device float *Q = Y + max_m * max_n;\n"
    "    device float *R = Q + max_dim * max_k;\n"
    "    device float *U = R + max_k * max_k;\n"
    "    device float *Vt = U + max_m * max_k;\n"
    "    device float *A_svd = Vt + max_k * max_n;\n"
    "\n"
    "    for (ulong i = tid; i < (ulong)L * site_out; i += 128ul) pout[i] = 0.0f;\n"
    "    if (tid == 0u) Ccur[0] = 1.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    uint r_prev = 1u, dw_prev = 1u;\n"
    "    float disc_total = 0.0f;\n"
    "    uint eb = 0u;\n"
    "\n"
    "    for (uint i = 0u; i < L; i++) {\n"
    "        uint chi_l = (i == 0u) ? 1u : ci;\n"
    "        uint chi_r = (i + 1u == L) ? 1u : ci;\n"
    "        uint dw_r = (i + 1u == L) ? 1u : dw;\n"
    "        device const float *Ps = pin + (ulong)i * site_in;\n"
    "        device const float *Wi = mpo_b + (ulong)i * mpo_site;\n"
    "        // Step 1: X[(g, wl), s, bt] = sum_al Ccur[g, wl, al] * Ps[s, al, bt]\n"
    "        uint rows_c = r_prev * dw_prev;\n"
    "        for (uint s = 0u; s < D; s++) {\n"
    "            dev_gemm_mma(rows_c, chi_r, chi_l, Ccur, chi_l, false, Ps + (ulong)s * ci2, ci, false, X + (ulong)s * rows_c * chi_r, chi_r, false, sa, sb, tid, sg);\n"
    "        }\n"
    "        // Step 2: Y[(sp, g), (wr, bt)] = sum_{wl, s} Wi[wl, wr, sp, s] * X[s, g, wl, bt]\n"
    "        uint m = D * r_prev, n = dw_r * chi_r;\n"
    "        ulong mn = (ulong)m * n;\n"
    "        for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "            uint row = (uint)(idx / n), col = (uint)(idx - (ulong)row * n);\n"
    "            uint sp = row / r_prev, g = row - sp * r_prev;\n"
    "            uint wr = col / chi_r, bt = col - wr * chi_r;\n"
    "            float acc = 0.0f;\n"
    "            for (uint wl = 0u; wl < dw_prev; wl++) {\n"
    "                uint gw = g * dw_prev + wl;\n"
    "                for (uint s = 0u; s < D; s++) {\n"
    "                    float wv = Wi[(((ulong)wl * dw + wr) * D + sp) * D + s];\n"
    "                    if (wv != 0.0f) acc = fma(wv, X[((ulong)s * rows_c + gw) * chi_r + bt], acc);\n"
    "                }\n"
    "            }\n"
    "            Y[idx] = acc;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (i + 1u == L) {\n"
    "            device float *Ao = pout + (ulong)i * site_out;\n"
    "            float lmx = 0.0f; uint lb = 0u;\n"
    "            for (uint idx = tid; idx < m; idx += 128u) {\n"
    "                float v = Y[idx];\n"
    "                if (!isfinite(v)) lb = 1u; else lmx = max(lmx, fabs(v));\n"
    "            }\n"
    "            eb |= tg_or4(lb, sid, sg, sh_u);\n"
    "            float mx = tg_max4(lmx, sid, sg, sh_r);\n"
    "            float lss = 0.0f;\n"
    "            if (mx > 0.0f) {\n"
    "                for (uint idx = tid; idx < m; idx += 128u) { float r = Y[idx] / mx; lss += r * r; }\n"
    "            }\n"
    "            float fnrm = (mx > 0.0f) ? (mx * sqrt(tg_sum4(lss, sid, sg, sh_r))) : 0.0f;\n"
    "            if (norm_f && fnrm == 0.0f) eb |= 2u;\n"
    "            for (uint idx = tid; idx < m; idx += 128u) {\n"
    "                uint sp = idx / r_prev, g = idx - sp * r_prev;\n"
    "                float v = Y[idx];\n"
    "                if (norm_f && fnrm > 0.0f) v = v / fnrm;\n"
    "                Ao[(ulong)sp * co2 + (ulong)g * co] = v;\n"
    "            }\n"
    "            break;\n"
    "        }\n"
    "\n"
    "        uint k_svd = min(m, n);\n"
    "        uint rk = 0u;\n"
    "        float bdisc = 0.0f;\n"
    "        if (m <= n) {\n"
    "            for (ulong idx = tid; idx < mn; idx += 128ul) {\n"
    "                uint r = (uint)(idx / n), c = (uint)(idx - (ulong)r * n);\n"
    "                Q[(ulong)c * m + r] = Y[idx];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            eb |= dev_qr_f32(n, m, Q, R, smem, sh_cl, sh_r, sh_u, tid, sid, sg);\n"
    "            for (uint idx = tid; idx < m * m; idx += 128u) {\n"
    "                uint r = idx / m, c = idx - r * m;\n"
    "                Y[idx] = R[(ulong)c * m + r];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            eb |= dev_svd_real_f32(m, m, min(m, co), Y, A_svd, U, R, smem, sh_d, sh_e, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "            rk = dev_trunc_rank(sh_d, k_svd, co, P.cutoff, bdisc);\n"
    "            for (uint idx = tid; idx < rk * m; idx += 128u) R[idx] *= sh_d[idx / m];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            dev_gemm_mma(rk, n, m, R, m, false, Q, m, true, Ccur, n, false, sa, sb, tid, sg);\n"
    "        } else {\n"
    "            for (ulong idx = tid; idx < mn; idx += 128ul) Q[idx] = Y[idx];\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            eb |= dev_qr_f32(m, n, Q, R, smem, sh_cl, sh_r, sh_u, tid, sid, sg);\n"
    "            eb |= dev_svd_real_f32(n, n, min(n, co), R, A_svd, Y, Vt, smem, sh_d, sh_e, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "            rk = dev_trunc_rank(sh_d, k_svd, co, P.cutoff, bdisc);\n"
    "            dev_gemm_mma(m, rk, n, Q, n, false, Y, n, false, U, k_svd, false, sa, sb, tid, sg);\n"
    "            for (ulong idx = tid; idx < (ulong)rk * n; idx += 128ul) {\n"
    "                uint k = (uint)(idx / n), c = (uint)(idx - (ulong)k * n);\n"
    "                Ccur[idx] = sh_d[k] * Vt[(ulong)k * n + c];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid == 0u) disc_total += bdisc;\n"
    "        device float *Ao = pout + (ulong)i * site_out;\n"
    "        for (uint idx = tid; idx < m * rk; idx += 128u) {\n"
    "            uint r = idx / rk, k = idx - r * rk;\n"
    "            uint sp = r / r_prev, g = r - sp * r_prev;\n"
    "            Ao[(ulong)sp * co2 + (ulong)g * co + k] = U[(ulong)r * k_svd + k];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        r_prev = rk; dw_prev = dw_r;\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        if (!isfinite(disc_total)) eb |= 1u;\n"
    "        if (eb != 0u) flag_err(st, eb);\n"
    "        if (P.want_disc != 0u) disc_out[b] = disc_total;\n"
    "    }\n"
    "}\n";
}

static NSString *tns_msl_part3(void)
{
    return @
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Operation 4: Batched Two-Site TEBD (Parallel Even-Odd Bond Sweeps)\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "kernel void tns_tebd_bond_real_f32(\n"
    "    device float *psi [[buffer(0)]],\n"
    "    device const float *gates [[buffer(1)]],\n"
    "    device float *bond_disc [[buffer(2)]],\n"
    "    device float *ent_out [[buffer(3)]],\n"
    "    device float *scratch [[buffer(4)]],\n"
    "    device TnsState *st [[buffer(5)]],\n"
    "    constant TebdParams &P [[buffer(6)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint tgid [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    uint total_jobs = P.batch * P.n_bonds;\n"
    "    if (tgid >= total_jobs) return;\n"
    "    threadgroup float smem[4608];\n"
    "    threadgroup float sh_d[256];\n"
    "    threadgroup float sh_e[256];\n"
    "    threadgroup float sh_cl[256];\n"
    "    threadgroup float sh_sl[256];\n"
    "    threadgroup float sh_cr[256];\n"
    "    threadgroup float sh_sr[256];\n"
    "    threadgroup float sh_r[8];\n"
    "    threadgroup uint sh_u[8];\n"
    "    threadgroup float *sa = smem;\n"
    "    threadgroup float *sb = smem + 1024u;\n"
    "\n"
    "    uint b = tgid / P.n_bonds;\n"
    "    uint bi = tgid - b * P.n_bonds;\n"
    "    uint site = P.parity + 2u * bi;\n"
    "    uint L = P.L, D = P.d, chi = P.chi, p2 = D * D;\n"
    "    bool imag_t = (P.flags & TNS_FLAG_IMAG_TIME) != 0u;\n"
    "    bool asymm = (P.flags & TNS_FLAG_ASYMM_SPLIT) != 0u;\n"
    "    ulong c2 = (ulong)chi * chi, site_sz = (ulong)D * c2;\n"
    "    uint dl = (site == 0u) ? 1u : chi;\n"
    "    uint dr = (site + 2u == L) ? 1u : chi;\n"
    "    uint m = D * dl, n = D * dr, k_svd = min(m, n);\n"
    "\n"
    "    device float *psi_b = psi + (ulong)b * L * site_sz;\n"
    "    device float *Ai = psi_b + (ulong)site * site_sz;\n"
    "    device float *Aj = psi_b + (ulong)(site + 1u) * site_sz;\n"
    "    ulong g_site = (ulong)p2 * p2;\n"
    "    device const float *G = gates +\n"
    "        (((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? ((ulong)b * (L - 1u) + site) : (ulong)site) * g_site;\n"
    "\n"
    "    ulong max_d = (ulong)D * chi;\n"
    "    device float *wk = scratch + (ulong)tgid * P.scratch_stride;\n"
    "    device float *Th = wk;\n"
    "    device float *ThG = Th + (ulong)p2 * c2;\n"
    "    device float *M = ThG + (ulong)p2 * c2;\n"
    "    device float *U = M + max_d * max_d;\n"
    "    device float *Vt = U + max_d * max_d;\n"
    "    device float *A_svd = Vt + max_d * max_d;\n"
    "\n"
    "    for (uint s1 = 0u; s1 < D; s1++) {\n"
    "        for (uint s2 = 0u; s2 < D; s2++) {\n"
    "            dev_gemm_mma(dl, dr, chi, Ai + (ulong)s1 * c2, chi, false, Aj + (ulong)s2 * c2, chi, false, Th + (ulong)(s1 * D + s2) * c2, chi, false, sa, sb, tid, sg);\n"
    "        }\n"
    "    }\n"
    "    for (uint idx = tid; idx < p2 * dl * dr; idx += 128u) {\n"
    "        uint o = idx / (dl * dr);\n"
    "        uint rem = idx - o * (dl * dr);\n"
    "        uint al = rem / dr, ar = rem - al * dr;\n"
    "        float acc = 0.0f;\n"
    "        for (uint q = 0u; q < p2; q++) {\n"
    "            float gv = G[o * p2 + q];\n"
    "            if (gv != 0.0f) acc = fma(gv, Th[(ulong)q * c2 + (ulong)al * chi + ar], acc);\n"
    "        }\n"
    "        ThG[(ulong)o * c2 + (ulong)al * chi + ar] = acc;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    uint eb = 0u;\n"
    "    if (m >= n) {\n"
    "        for (uint idx = tid; idx < m * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            uint s1 = r / dl, al = r - s1 * dl;\n"
    "            uint s2 = c / dr, ar = c - s2 * dr;\n"
    "            M[idx] = ThG[(ulong)(s1 * D + s2) * c2 + (ulong)al * chi + ar];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        eb |= dev_svd_real_f32(m, n, min(n, chi), M, A_svd, U, Vt, smem, sh_d, sh_e, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "    } else {\n"
    "        for (uint idx = tid; idx < n * m; idx += 128u) {\n"
    "            uint c = idx / m, r = idx - c * m;\n"
    "            uint s1 = r / dl, al = r - s1 * dl;\n"
    "            uint s2 = c / dr, ar = c - s2 * dr;\n"
    "            M[idx] = ThG[(ulong)(s1 * D + s2) * c2 + (ulong)al * chi + ar];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        eb |= dev_svd_real_f32(n, m, min(m, chi), M, A_svd, Th, ThG, smem, sh_d, sh_e, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "        for (uint idx = tid; idx < m * m; idx += 128u) {\n"
    "            uint r = idx / m, c = idx - r * m;\n"
    "            U[idx] = ThG[(ulong)c * m + r];\n"
    "        }\n"
    "        for (uint idx = tid; idx < m * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            Vt[idx] = Th[(ulong)c * m + r];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (eb != 0u) { if (tid == 0u) flag_err(st, eb); return; }\n"
    "\n"
    "    float bdisc = 0.0f;\n"
    "    uint rk = dev_trunc_rank(sh_d, k_svd, chi, P.cutoff, bdisc);\n"
    "    if (tid == 0u) {\n"
    "        if (P.save_disc != 0u) bond_disc[(ulong)b * (L - 1u) + site] += bdisc;\n"
    "        if (P.save_ent != 0u) ent_out[(ulong)b * (L - 1u) + site] = dev_vn_entropy(sh_d, k_svd);\n"
    "    }\n"
    "    float snrm = 1.0f;\n"
    "    if (imag_t) {\n"
    "        float mx = 0.0f;\n"
    "        for (uint k = 0u; k < rk; k++) mx = max(mx, sh_d[k]);\n"
    "        if (mx == 0.0f) { if (tid == 0u) flag_err(st, 2u); return; }\n"
    "        float ss = 0.0f;\n"
    "        for (uint k = 0u; k < rk; k++) { float r = sh_d[k] / mx; ss += r * r; }\n"
    "        snrm = mx * sqrt(ss);\n"
    "    }\n"
    "    for (ulong k = tid; k < site_sz; k += 128ul) { Ai[k] = 0.0f; Aj[k] = 0.0f; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint idx = tid; idx < m * rk; idx += 128u) {\n"
    "        uint r = idx / rk, k = idx - r * rk;\n"
    "        uint s1 = r / dl, al = r - s1 * dl;\n"
    "        float sk = imag_t ? (sh_d[k] / snrm) : sh_d[k];\n"
    "        float wl = asymm ? 1.0f : sqrt(max(sk, 0.0f));\n"
    "        Ai[(ulong)s1 * c2 + (ulong)al * chi + k] = U[(ulong)r * k_svd + k] * wl;\n"
    "    }\n"
    "    for (uint idx = tid; idx < rk * n; idx += 128u) {\n"
    "        uint k = idx / n, c = idx - k * n;\n"
    "        uint s2 = c / dr, ar = c - s2 * dr;\n"
    "        float sk = imag_t ? (sh_d[k] / snrm) : sh_d[k];\n"
    "        float wr = asymm ? sk : sqrt(max(sk, 0.0f));\n"
    "        Aj[(ulong)s2 * c2 + (ulong)k * chi + ar] = Vt[(ulong)k * n + c] * wr;\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void dev_cgemm_nn_sram(\n"
    "    uint M, uint N, uint K, device const float2 *A, uint lda,\n"
    "    device const float2 *B, uint ldb, device float2 *C, uint ldc,\n"
    "    threadgroup float2 *smem_c, uint tid)\n"
    "{\n"
    "    threadgroup float2 *sa = smem_c;\n"
    "    threadgroup float2 *sb = smem_c + 256u;\n"
    "    for (uint m0 = 0u; m0 < M; m0 += 16u) {\n"
    "        uint bm = min(16u, M - m0);\n"
    "        for (uint n0 = 0u; n0 < N; n0 += 16u) {\n"
    "            uint bn = min(16u, N - n0);\n"
    "            uint r0 = tid >> 4, c0 = tid & 15u;\n"
    "            uint r1 = r0 + 8u;\n"
    "            float2 a0 = float2(0.0f, 0.0f), a1 = float2(0.0f, 0.0f);\n"
    "            for (uint k0 = 0u; k0 < K; k0 += 16u) {\n"
    "                uint bk = min(16u, K - k0);\n"
    "                sa[r0 * 16u + c0] = (r0 < bm && c0 < bk) ? A[(ulong)(m0 + r0) * lda + (k0 + c0)] : float2(0.0f, 0.0f);\n"
    "                sa[r1 * 16u + c0] = (r1 < bm && c0 < bk) ? A[(ulong)(m0 + r1) * lda + (k0 + c0)] : float2(0.0f, 0.0f);\n"
    "                sb[r0 * 16u + c0] = (r0 < bk && c0 < bn) ? B[(ulong)(k0 + r0) * ldb + (n0 + c0)] : float2(0.0f, 0.0f);\n"
    "                sb[r1 * 16u + c0] = (r1 < bk && c0 < bn) ? B[(ulong)(k0 + r1) * ldb + (n0 + c0)] : float2(0.0f, 0.0f);\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint kk = 0u; kk < bk; kk++) {\n"
    "                    float2 bv = sb[kk * 16u + c0];\n"
    "                    float2 av0 = sa[r0 * 16u + kk];\n"
    "                    float2 av1 = sa[r1 * 16u + kk];\n"
    "                    a0 = float2(fma(av0.x, bv.x, fma(-av0.y, bv.y, a0.x)), fma(av0.x, bv.y, fma(av0.y, bv.x, a0.y)));\n"
    "                    a1 = float2(fma(av1.x, bv.x, fma(-av1.y, bv.y, a1.x)), fma(av1.x, bv.y, fma(av1.y, bv.x, a1.y)));\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (r0 < bm && c0 < bn) C[(ulong)(m0 + r0) * ldc + (n0 + c0)] = a0;\n"
    "            if (r1 < bm && c0 < bn) C[(ulong)(m0 + r1) * ldc + (n0 + c0)] = a1;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "kernel void tns_tebd_bond_cpx_f32(\n"
    "    device float2 *psi [[buffer(0)]],\n"
    "    device const float2 *gates [[buffer(1)]],\n"
    "    device float *bond_disc [[buffer(2)]],\n"
    "    device float *ent_out [[buffer(3)]],\n"
    "    device float2 *scratch [[buffer(4)]],\n"
    "    device TnsState *st [[buffer(5)]],\n"
    "    constant TebdParams &P [[buffer(6)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint tgid [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    uint total_jobs = P.batch * P.n_bonds;\n"
    "    if (tgid >= total_jobs) return;\n"
    "    threadgroup float2 smem_c[2176];\n"
    "    threadgroup float sh_d[256];\n"
    "    threadgroup float sh_e[256];\n"
    "    threadgroup float2 sh_v[256];\n"
    "    threadgroup float2 sh_phl[256];\n"
    "    threadgroup float2 sh_phr[256];\n"
    "    threadgroup float sh_cl[256];\n"
    "    threadgroup float sh_sl[256];\n"
    "    threadgroup float sh_cr[256];\n"
    "    threadgroup float sh_sr[256];\n"
    "    threadgroup float sh_r[8];\n"
    "    threadgroup uint sh_u[8];\n"
    "\n"
    "    uint b = tgid / P.n_bonds;\n"
    "    uint bi = tgid - b * P.n_bonds;\n"
    "    uint site = P.parity + 2u * bi;\n"
    "    uint L = P.L, D = P.d, chi = P.chi, p2 = D * D;\n"
    "    bool imag_t = (P.flags & TNS_FLAG_IMAG_TIME) != 0u;\n"
    "    bool asymm = (P.flags & TNS_FLAG_ASYMM_SPLIT) != 0u;\n"
    "    ulong c2 = (ulong)chi * chi, site_sz = (ulong)D * c2;\n"
    "    uint dl = (site == 0u) ? 1u : chi;\n"
    "    uint dr = (site + 2u == L) ? 1u : chi;\n"
    "    uint m = D * dl, n = D * dr, k_svd = min(m, n);\n"
    "\n"
    "    device float2 *psi_b = psi + (ulong)b * L * site_sz;\n"
    "    device float2 *Ai = psi_b + (ulong)site * site_sz;\n"
    "    device float2 *Aj = psi_b + (ulong)(site + 1u) * site_sz;\n"
    "    ulong g_site = (ulong)p2 * p2;\n"
    "    device const float2 *G = gates +\n"
    "        (((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? ((ulong)b * (L - 1u) + site) : (ulong)site) * g_site;\n"
    "\n"
    "    ulong max_d = (ulong)D * chi;\n"
    "    device float2 *wk = scratch + (ulong)tgid * (P.scratch_stride >> 1);\n"
    "    device float2 *Th = wk;\n"
    "    device float2 *ThG = Th + (ulong)p2 * c2;\n"
    "    device float2 *M = ThG + (ulong)p2 * c2;\n"
    "    device float2 *U = M + max_d * max_d;\n"
    "    device float2 *Vh = U + max_d * max_d;\n"
    "    device float2 *A_svd = Vh + max_d * max_d;\n"
    "\n"
    "    for (uint s1 = 0u; s1 < D; s1++) {\n"
    "        for (uint s2 = 0u; s2 < D; s2++) {\n"
    "            dev_cgemm_nn_sram(dl, dr, chi, Ai + (ulong)s1 * c2, chi, Aj + (ulong)s2 * c2, chi, Th + (ulong)(s1 * D + s2) * c2, chi, smem_c, tid);\n"
    "        }\n"
    "    }\n"
    "    for (uint idx = tid; idx < p2 * dl * dr; idx += 128u) {\n"
    "        uint o = idx / (dl * dr);\n"
    "        uint rem = idx - o * (dl * dr);\n"
    "        uint al = rem / dr, ar = rem - al * dr;\n"
    "        float2 acc = float2(0.0f, 0.0f);\n"
    "        for (uint q = 0u; q < p2; q++) {\n"
    "            float2 gv = G[o * p2 + q];\n"
    "            if (gv.x != 0.0f || gv.y != 0.0f) acc += cmul(gv, Th[(ulong)q * c2 + (ulong)al * chi + ar]);\n"
    "        }\n"
    "        ThG[(ulong)o * c2 + (ulong)al * chi + ar] = acc;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    uint eb = 0u;\n"
    "    if (m >= n) {\n"
    "        for (uint idx = tid; idx < m * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            uint s1 = r / dl, al = r - s1 * dl;\n"
    "            uint s2 = c / dr, ar = c - s2 * dr;\n"
    "            M[idx] = ThG[(ulong)(s1 * D + s2) * c2 + (ulong)al * chi + ar];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        eb |= dev_svd_cpx_f32(m, n, M, A_svd, U, Vh, smem_c, sh_d, sh_e, sh_v, sh_phl, sh_phr, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "    } else {\n"
    "        for (uint idx = tid; idx < n * m; idx += 128u) {\n"
    "            uint c = idx / m, r = idx - c * m;\n"
    "            uint s1 = r / dl, al = r - s1 * dl;\n"
    "            uint s2 = c / dr, ar = c - s2 * dr;\n"
    "            M[idx] = cconj(ThG[(ulong)(s1 * D + s2) * c2 + (ulong)al * chi + ar]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        eb |= dev_svd_cpx_f32(n, m, M, A_svd, Th, ThG, smem_c, sh_d, sh_e, sh_v, sh_phl, sh_phr, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "        for (uint idx = tid; idx < m * m; idx += 128u) {\n"
    "            uint r = idx / m, c = idx - r * m;\n"
    "            U[idx] = cconj(ThG[(ulong)c * m + r]);\n"
    "        }\n"
    "        for (uint idx = tid; idx < m * n; idx += 128u) {\n"
    "            uint r = idx / n, c = idx - r * n;\n"
    "            Vh[idx] = cconj(Th[(ulong)c * m + r]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (eb != 0u) { if (tid == 0u) flag_err(st, eb); return; }\n"
    "\n"
    "    float bdisc = 0.0f;\n"
    "    uint rk = dev_trunc_rank(sh_d, k_svd, chi, P.cutoff, bdisc);\n"
    "    if (tid == 0u) {\n"
    "        if (P.save_disc != 0u) bond_disc[(ulong)b * (L - 1u) + site] += bdisc;\n"
    "        if (P.save_ent != 0u) ent_out[(ulong)b * (L - 1u) + site] = dev_vn_entropy(sh_d, k_svd);\n"
    "    }\n"
    "    float snrm = 1.0f;\n"
    "    if (imag_t) {\n"
    "        float mx = 0.0f;\n"
    "        for (uint k = 0u; k < rk; k++) mx = max(mx, sh_d[k]);\n"
    "        if (mx == 0.0f) { if (tid == 0u) flag_err(st, 2u); return; }\n"
    "        float ss = 0.0f;\n"
    "        for (uint k = 0u; k < rk; k++) { float r = sh_d[k] / mx; ss += r * r; }\n"
    "        snrm = mx * sqrt(ss);\n"
    "    }\n"
    "    for (ulong k = tid; k < site_sz; k += 128ul) { Ai[k] = float2(0.0f, 0.0f); Aj[k] = float2(0.0f, 0.0f); }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint idx = tid; idx < m * rk; idx += 128u) {\n"
    "        uint r = idx / rk, k = idx - r * rk;\n"
    "        uint s1 = r / dl, al = r - s1 * dl;\n"
    "        float sk = imag_t ? (sh_d[k] / snrm) : sh_d[k];\n"
    "        float wl = asymm ? 1.0f : sqrt(max(sk, 0.0f));\n"
    "        Ai[(ulong)s1 * c2 + (ulong)al * chi + k] = U[(ulong)r * k_svd + k] * wl;\n"
    "    }\n"
    "    for (uint idx = tid; idx < rk * n; idx += 128u) {\n"
    "        uint k = idx / n, c = idx - k * n;\n"
    "        uint s2 = c / dr, ar = c - s2 * dr;\n"
    "        float sk = imag_t ? (sh_d[k] / snrm) : sh_d[k];\n"
    "        float wr = asymm ? sk : sqrt(max(sk, 0.0f));\n"
    "        Aj[(ulong)s2 * c2 + (ulong)k * chi + ar] = Vh[(ulong)k * n + c] * wr;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void tns_tebd_reduce_disc_f32(\n"
    "    device const float *bond_disc [[buffer(0)]],\n"
    "    device float *disc_out [[buffer(1)]],\n"
    "    device TnsState *st [[buffer(2)]],\n"
    "    constant TebdParams &P [[buffer(3)]],\n"
    "    uint b [[thread_position_in_grid]])\n"
    "{\n"
    "    if (b >= P.batch) return;\n"
    "    float s = 0.0f;\n"
    "    for (uint i = 0u; i + 1u < P.L; i++) s += bond_disc[(ulong)b * (P.L - 1u) + i];\n"
    "    if (!isfinite(s)) flag_err(st, 1u);\n"
    "    disc_out[b] = s;\n"
    "}\n"
    "\n"
    "kernel void tns_normalize_mps_real_f32(\n"
    "    device float *psi [[buffer(0)]],\n"
    "    device float *scratch [[buffer(1)]],\n"
    "    device TnsState *st [[buffer(2)]],\n"
    "    constant TebdParams &P [[buffer(3)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint b [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    (void)sid;\n"
    "    if (b >= P.batch) return;\n"
    "    threadgroup float sa[1024];\n"
    "    threadgroup float sb[2048];\n"
    "    uint L = P.L, D = P.d, chi = P.chi;\n"
    "    ulong c2 = (ulong)chi * chi, site_sz = (ulong)D * c2;\n"
    "    device float *psi_b = psi + (ulong)b * L * site_sz;\n"
    "    device float *E0 = scratch + (ulong)b * 3ul * c2;\n"
    "    device float *E1 = E0 + c2;\n"
    "    device float *tmp0 = E1 + c2;\n"
    "    for (ulong k = tid; k < c2; k += 128ul) E0[k] = (k == 0ul) ? 1.0f : 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint i = 0u; i < L; i++) {\n"
    "        device const float *Ps = psi_b + (ulong)i * site_sz;\n"
    "        uint dl = (i == 0u) ? 1u : chi, dr = (i + 1u == L) ? 1u : chi;\n"
    "        for (ulong k = tid; k < c2; k += 128ul) E1[k] = 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint s = 0u; s < D; s++) {\n"
    "            dev_gemm_mma(dl, dr, dl, E0, chi, false, Ps + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "            dev_gemm_mma(dr, dr, dl, Ps + (ulong)s * c2, chi, true, tmp0, chi, false, E1, chi, true, sa, sb, tid, sg);\n"
    "        }\n"
    "        device float *sw = E0; E0 = E1; E1 = sw;\n"
    "    }\n"
    "    float n2 = E0[0];\n"
    "    if (!isfinite(n2)) { if (tid == 0u) flag_err(st, 1u); return; }\n"
    "    if (n2 <= 0.0f) { if (tid == 0u) flag_err(st, 2u); return; }\n"
    "    float nrm = sqrt(n2);\n"
    "    for (ulong k = tid; k < site_sz; k += 128ul) psi_b[k] = psi_b[k] / nrm;\n"
    "}\n"
    "\n"
    "kernel void tns_normalize_mps_cpx_f32(\n"
    "    device float2 *psi [[buffer(0)]],\n"
    "    device float2 *scratch [[buffer(1)]],\n"
    "    device TnsState *st [[buffer(2)]],\n"
    "    constant TebdParams &P [[buffer(3)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint b [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    if (b >= P.batch) return;\n"
    "    uint L = P.L, D = P.d, chi = P.chi;\n"
    "    ulong c2 = (ulong)chi * chi, site_sz = (ulong)D * c2;\n"
    "    device float2 *psi_b = psi + (ulong)b * L * site_sz;\n"
    "    device float2 *E0 = scratch + (ulong)b * 3ul * c2;\n"
    "    device float2 *E1 = E0 + c2;\n"
    "    device float2 *tmp0 = E1 + c2;\n"
    "    for (ulong k = tid; k < c2; k += 128ul) E0[k] = (k == 0ul) ? float2(1.0f, 0.0f) : float2(0.0f, 0.0f);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint i = 0u; i < L; i++) {\n"
    "        device const float2 *Ps = psi_b + (ulong)i * site_sz;\n"
    "        uint dl = (i == 0u) ? 1u : chi, dr = (i + 1u == L) ? 1u : chi;\n"
    "        for (ulong k = tid; k < c2; k += 128ul) E1[k] = float2(0.0f, 0.0f);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint s = 0u; s < D; s++) {\n"
    "            dev_cgemm_nn(dl, dr, dl, E0, chi, Ps + (ulong)s * c2, chi, tmp0, chi, false, tid);\n"
    "            dev_cgemm_hn(dr, dr, dl, Ps + (ulong)s * c2, chi, tmp0, chi, E1, chi, true, tid);\n"
    "        }\n"
    "        device float2 *sw = E0; E0 = E1; E1 = sw;\n"
    "    }\n"
    "    float n2 = E0[0].x;\n"
    "    if (!isfinite(n2)) { if (tid == 0u) flag_err(st, 1u); return; }\n"
    "    if (n2 <= 0.0f) { if (tid == 0u) flag_err(st, 2u); return; }\n"
    "    float nrm = sqrt(n2);\n"
    "    for (ulong k = tid; k < site_sz; k += 128ul) psi_b[k] = psi_b[k] / nrm;\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Operation 5: Zero-Spill 3-Stage MMA Two-Site DMRG H_eff * Theta Contraction\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "// Stage 0: Pre-contract dense W12[bw, wr*p2 + s12', wl*p2 + s12] and validate W1/W2 finiteness.\n"
    "kernel void tns_heff_w12_f32(\n"
    "    device const float *W1 [[buffer(0)]],\n"
    "    device const float *W2 [[buffer(1)]],\n"
    "    device float *W12 [[buffer(2)]],\n"
    "    device TnsState *st [[buffer(3)]],\n"
    "    constant HeffParams &P [[buffer(4)]],\n"
    "    uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    uint D = P.d, p2 = D * D, dw = P.dw;\n"
    "    uint nb_w = ((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? P.batch : 1u;\n"
    "    uint K = dw * p2;\n"
    "    ulong total = (ulong)nb_w * K * K;\n"
    "    if ((ulong)gid >= total) return;\n"
    "    ulong k2 = (ulong)K * K;\n"
    "    uint bw = (uint)((ulong)gid / k2);\n"
    "    uint rem = (uint)((ulong)gid - (ulong)bw * k2);\n"
    "    uint row = rem / K, col = rem - row * K;\n"
    "    uint wr = row / p2, s12p = row - wr * p2;\n"
    "    uint wl = col / p2, s12 = col - wl * p2;\n"
    "    uint s1p = s12p / D, s2p = s12p - s1p * D;\n"
    "    uint s1 = s12 / D, s2 = s12 - s1 * D;\n"
    "    ulong w_sz = (ulong)dw * dw * p2;\n"
    "    device const float *w1 = W1 + (ulong)bw * w_sz;\n"
    "    device const float *w2 = W2 + (ulong)bw * w_sz;\n"
    "    float acc = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    for (uint wm = 0u; wm < dw; wm++) {\n"
    "        float a = w1[(((ulong)wl * dw + wm) * D + s1p) * D + s1];\n"
    "        float b = w2[(((ulong)wm * dw + wr) * D + s2p) * D + s2];\n"
    "        if (!isfinite(a) || !isfinite(b)) bad = 1u;\n"
    "        acc = fma(a, b, acc);\n"
    "    }\n"
    "    if (!isfinite(acc)) bad = 1u;\n"
    "    if (bad != 0u) flag_err(st, 1u);\n"
    "    W12[gid] = acc;\n"
    "}\n"
    "\n"
    "// Stage 0 (CSR path for K <= 64): Build sparse CSR W12 + col_act mask + validate W1/W2.\n"
    "// Grid: (nb_w, 1, 1), 64 threads, 16 KiB SRAM.\n"
    "kernel void tns_heff_w12_csr_f32(\n"
    "    device const float *W1 [[buffer(0)]],\n"
    "    device const float *W2 [[buffer(1)]],\n"
    "    device uint *csr_buf [[buffer(2)]],\n"
    "    device TnsState *st [[buffer(3)]],\n"
    "    constant HeffParams &P [[buffer(4)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint bw [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    uint D = P.d, p2 = D * D, dw = P.dw;\n"
    "    uint nb_w = ((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? P.batch : 1u;\n"
    "    if (bw >= nb_w) return;\n"
    "    uint K = dw * p2;\n"
    "    ulong w_sz = (ulong)dw * dw * p2;\n"
    "    device const float *w1 = W1 + (ulong)bw * w_sz;\n"
    "    device const float *w2 = W2 + (ulong)bw * w_sz;\n"
    "    threadgroup float sw[4096];\n"
    "    threadgroup uint sh_nnz[64];\n"
    "    threadgroup uint sh_off[65];\n"
    "    uint bad = 0u;\n"
    "    for (uint idx = tid; idx < K * K; idx += 64u) {\n"
    "        uint row = idx / K, col = idx - row * K;\n"
    "        uint wr = row / p2, s12p = row - wr * p2;\n"
    "        uint wl = col / p2, s12 = col - wl * p2;\n"
    "        uint s1p = s12p / D, s2p = s12p - s1p * D;\n"
    "        uint s1 = s12 / D, s2 = s12 - s1 * D;\n"
    "        float acc = 0.0f;\n"
    "        for (uint wm = 0u; wm < dw; wm++) {\n"
    "            float a = w1[(((ulong)wl * dw + wm) * D + s1p) * D + s1];\n"
    "            float bv = w2[(((ulong)wm * dw + wr) * D + s2p) * D + s2];\n"
    "            if (!isfinite(a) || !isfinite(bv)) bad = 1u;\n"
    "            acc = fma(a, bv, acc);\n"
    "        }\n"
    "        if (!isfinite(acc)) bad = 1u;\n"
    "        sw[idx] = acc;\n"
    "    }\n"
    "    if (simd_or(bad) != 0u) flag_err(st, 1u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    ulong stride = (ulong)(2u * K + 2u + 3u * K * K);\n"
    "    device uint *cb = csr_buf + (ulong)bw * stride;\n"
    "    device uint *row_off = cb + 1u;\n"
    "    device uint *col_act = cb + (K + 2u);\n"
    "    device uint *row_idx = cb + (2u * K + 2u);\n"
    "    device uint *row_val = row_idx + (ulong)K * K;\n"
    "    device uint *w12_d = row_val + (ulong)K * K;\n"
    "    for (uint idx = tid; idx < K * K; idx += 64u) w12_d[idx] = as_type<uint>(sw[idx]);\n"
    "    if (tid < K) {\n"
    "        uint rcnt = 0u, cact = 0u;\n"
    "        for (uint c = 0u; c < K; c++) { if (sw[tid * K + c] != 0.0f) rcnt++; }\n"
    "        for (uint r = 0u; r < K; r++) { if (sw[r * K + tid] != 0.0f) { cact = 1u; break; } }\n"
    "        sh_nnz[tid] = rcnt;\n"
    "        col_act[tid] = cact;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint acc = 0u;\n"
    "        for (uint r = 0u; r < K; r++) {\n"
    "            sh_off[r] = acc;\n"
    "            row_off[r] = acc;\n"
    "            acc += sh_nnz[r];\n"
    "        }\n"
    "        sh_off[K] = acc;\n"
    "        row_off[K] = acc;\n"
    "        cb[0] = (acc <= K * 8u) ? 1u : 0u;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid < K) {\n"
    "        uint pos = sh_off[tid];\n"
    "        for (uint c = 0u; c < K; c++) {\n"
    "            float v = sw[tid * K + c];\n"
    "            if (v != 0.0f) {\n"
    "                row_idx[pos] = c;\n"
    "                row_val[pos] = as_type<uint>(v);\n"
    "                pos++;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Single-dispatch L1-cached fused 32x32 MMA H_eff * Theta (chi <= 32, p2 <= 4, K <= 64).\n"
    "// Grid: (batch, p2, 1), 128 threads, 8.25 KiB SRAM -> 3 TGs/core occupancy, ZERO T1/T2 traffic!\n"
    "kernel void tns_heff_fused32_f32(\n"
    "    device const float *L_env [[buffer(0)]],\n"
    "    device const float *R_env [[buffer(1)]],\n"
    "    device const float *W1 [[buffer(2)]],\n"
    "    device const float *W2 [[buffer(3)]],\n"
    "    device const float *theta [[buffer(4)]],\n"
    "    device float *theta_out [[buffer(5)]],\n"
    "    device TnsState *st [[buffer(6)]],\n"
    "    constant HeffParams &P [[buffer(7)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    uint D = P.d, p2 = D * D, chi = P.chi, dw = P.dw;\n"
    "    uint b = tgid.x, s12p = tgid.y;\n"
    "    if (b >= P.batch || s12p >= p2) return;\n"
    "    threadgroup float sa[1024];\n"
    "    threadgroup float sb[1024];\n"
    "    threadgroup float sh_row[64];\n"
    "    uint K = dw * p2;\n"
    "    uint s1p = s12p / D, s2p = s12p - s1p * D;\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    uint bw = ((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? b : 0u;\n"
    "    ulong w_sz = (ulong)dw * dw * p2;\n"
    "    device const float *w1 = W1 + (ulong)bw * w_sz;\n"
    "    device const float *w2 = W2 + (ulong)bw * w_sz;\n"
    "    device const float *Lb = L_env + (ulong)b * dw * c2;\n"
    "    device const float *Rb = R_env + (ulong)b * dw * c2;\n"
    "    device const float *Tb = theta + (ulong)b * p2 * c2;\n"
    "    device float *Yo = theta_out + ((ulong)b * p2 + s12p) * c2;\n"
    "    uint r0 = sg * 8u;\n"
    "    uint bad = 0u;\n"
    "\n"
    "    // Validate slice s12p of Theta[b] (warms L1 across all p2 TGs of batch b!)\n"
    "    {\n"
    "        device const float *Ts = Tb + (ulong)s12p * c2;\n"
    "        for (ulong k = tid; k < c2; k += 128ul) { if (!isfinite(Ts[k])) bad = 1u; }\n"
    "    }\n"
    "\n"
    "    simdgroup_float8x8 y0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 y1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 y2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 y3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    uint l_checked = 0u;\n"
    "\n"
    "    for (uint wr = 0u; wr < dw; wr++) {\n"
    "        if (tid < K) {\n"
    "            uint wl = tid / p2, s12 = tid - wl * p2;\n"
    "            uint s1 = s12 / D, s2 = s12 - s1 * D;\n"
    "            float acc = 0.0f;\n"
    "            for (uint wm = 0u; wm < dw; wm++) {\n"
    "                float a = w1[(((ulong)wl * dw + wm) * D + s1p) * D + s1];\n"
    "                float bv = w2[(((ulong)wm * dw + wr) * D + s2p) * D + s2];\n"
    "                if (!isfinite(a) || !isfinite(bv)) bad = 1u;\n"
    "                acc = fma(a, bv, acc);\n"
    "            }\n"
    "            if (!isfinite(acc)) bad = 1u;\n"
    "            sh_row[tid] = acc;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        bool any_wr = false;\n"
    "        for (uint k = 0u; k < K; k++) { if (sh_row[k] != 0.0f) { any_wr = true; break; } }\n"
    "        if (!any_wr) {\n"
    "            if (s12p == 0u) {\n"
    "                device const float *Rw = Rb + (ulong)wr * c2;\n"
    "                for (ulong k = tid; k < c2; k += 128ul) { if (!isfinite(Rw[k])) bad = 1u; }\n"
    "            }\n"
    "            continue;\n"
    "        }\n"
    "        simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 t2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 t3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        for (uint wl = 0u; wl < dw; wl++) {\n"
    "            uint base = wl * p2;\n"
    "            float w0 = sh_row[base + 0u];\n"
    "            float w1v = (p2 > 1u) ? sh_row[base + 1u] : 0.0f;\n"
    "            float w2v = (p2 > 2u) ? sh_row[base + 2u] : 0.0f;\n"
    "            float w3v = (p2 > 3u) ? sh_row[base + 3u] : 0.0f;\n"
    "            if (w0 == 0.0f && w1v == 0.0f && w2v == 0.0f && w3v == 0.0f) continue;\n"
    "            l_checked |= (1u << wl);\n"
    "            device const float *Lw = Lb + (ulong)wl * c2;\n"
    "            for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "                uint r = idx >> 5, c = idx & 31u;\n"
    "                float lv = 0.0f, mv = 0.0f;\n"
    "                if (r < chi && c < chi) {\n"
    "                    ulong off = (ulong)r * chi + c;\n"
    "                    lv = Lw[off];\n"
    "                    if (!isfinite(lv)) bad = 1u;\n"
    "                    if (w0 != 0.0f) mv = fma(w0, Tb[off], mv);\n"
    "                    if (w1v != 0.0f) mv = fma(w1v, Tb[c2 + off], mv);\n"
    "                    if (w2v != 0.0f) mv = fma(w2v, Tb[2ul * c2 + off], mv);\n"
    "                    if (w3v != 0.0f) mv = fma(w3v, Tb[3ul * c2 + off], mv);\n"
    "                }\n"
    "                sa[idx] = lv;\n"
    "                sb[idx] = mv;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint kk = 0u; kk < chi; kk += 8u) {\n"
    "                simdgroup_float8x8 ma, mb;\n"
    "                simdgroup_load(ma, sa + r0 * 32u + kk, 32u);\n"
    "                simdgroup_load(mb, sb + kk * 32u + 0u, 32u);  simdgroup_multiply_accumulate(t0, ma, mb, t0);\n"
    "                simdgroup_load(mb, sb + kk * 32u + 8u, 32u);  simdgroup_multiply_accumulate(t1, ma, mb, t1);\n"
    "                simdgroup_load(mb, sb + kk * 32u + 16u, 32u); simdgroup_multiply_accumulate(t2, ma, mb, t2);\n"
    "                simdgroup_load(mb, sb + kk * 32u + 24u, 32u); simdgroup_multiply_accumulate(t3, ma, mb, t3);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        simdgroup_store(t0, sa + r0 * 32u + 0u, 32u);  simdgroup_store(t1, sa + r0 * 32u + 8u, 32u);\n"
    "        simdgroup_store(t2, sa + r0 * 32u + 16u, 32u); simdgroup_store(t3, sa + r0 * 32u + 24u, 32u);\n"
    "        device const float *Rw = Rb + (ulong)wr * c2;\n"
    "        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "            uint r = idx >> 5, c = idx & 31u;\n"
    "            float rv = (r < chi && c < chi) ? Rw[(ulong)r * chi + c] : 0.0f;\n"
    "            if (!isfinite(rv)) bad = 1u;\n"
    "            sb[idx] = rv;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0u; kk < chi; kk += 8u) {\n"
    "            simdgroup_float8x8 ma, mb;\n"
    "            simdgroup_load(ma, sa + r0 * 32u + kk, 32u);\n"
    "            simdgroup_load(mb, sb + 0u * 32u + kk, 32u, ulong2(0, 0), true);  simdgroup_multiply_accumulate(y0, ma, mb, y0);\n"
    "            simdgroup_load(mb, sb + 8u * 32u + kk, 32u, ulong2(0, 0), true);  simdgroup_multiply_accumulate(y1, ma, mb, y1);\n"
    "            simdgroup_load(mb, sb + 16u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(y2, ma, mb, y2);\n"
    "            simdgroup_load(mb, sb + 24u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(y3, ma, mb, y3);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (s12p == 0u) {\n"
    "        for (uint wl = 0u; wl < dw; wl++) {\n"
    "            if ((l_checked & (1u << wl)) == 0u) {\n"
    "                device const float *Lw = Lb + (ulong)wl * c2;\n"
    "                for (ulong k = tid; k < c2; k += 128ul) { if (!isfinite(Lw[k])) bad = 1u; }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    simdgroup_store(y0, sa + r0 * 32u + 0u, 32u);  simdgroup_store(y1, sa + r0 * 32u + 8u, 32u);\n"
    "    simdgroup_store(y2, sa + r0 * 32u + 16u, 32u); simdgroup_store(y3, sa + r0 * 32u + 24u, 32u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "        uint r = idx >> 5, c = idx & 31u;\n"
    "        if (r < chi && c < chi) {\n"
    "            float v = sa[idx];\n"
    "            if (!isfinite(v)) bad = 1u;\n"
    "            Yo[(ulong)r * chi + c] = v;\n"
    "        }\n"
    "    }\n"
    "    if (simd_or(bad) != 0u) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "// Stage 1 (64x64 bk=32 tiles, 256 threads, 16 KiB SRAM, optional CSR col_act skip!):\n"
    "// T1[b, wl, s12, al', ar] = L[b, wl, al', al] * Theta[b, s12, al, ar]\n"
    "kernel void tns_heff_stage1_f32(\n"
    "    device const float *L_env [[buffer(0)]],\n"
    "    device const float *theta [[buffer(1)]],\n"
    "    device float *T1 [[buffer(2)]],\n"
    "    device const uint *csr_buf [[buffer(3)]],\n"
    "    device TnsState *st [[buffer(4)]],\n"
    "    constant HeffParams &P [[buffer(5)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    uint chi = P.chi, dw = P.dw, p2 = P.d * P.d;\n"
    "    uint ty = P.tiles_y;\n"
    "    uint n0 = tgid.x * 64u;\n"
    "    uint ty_idx = tgid.y % ty;\n"
    "    uint ws = tgid.y / ty;\n"
    "    uint wl = ws / p2, s12 = ws - wl * p2;\n"
    "    uint m0 = ty_idx * 64u;\n"
    "    uint b = tgid.z;\n"
    "    if (b >= P.batch || wl >= dw || m0 >= chi || n0 >= chi) return;\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    device const float *Lw = L_env + ((ulong)b * dw + wl) * c2;\n"
    "    device const float *Ts = theta + ((ulong)b * p2 + s12) * c2;\n"
    "    uint bm = min(64u, chi - m0), bn = min(64u, chi - n0);\n"
    "    uint bad = 0u;\n"
    "    if (P.pad0 != 0u) {\n"
    "        uint K = dw * p2;\n"
    "        uint bw = ((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? b : 0u;\n"
    "        ulong stride = (ulong)(2u * K + 2u + 3u * K * K);\n"
    "        device const uint *col_act = csr_buf + (ulong)bw * stride + (K + 2u);\n"
    "        if (col_act[ws] == 0u) {\n"
    "            if (s12 == 0u && tgid.x == 0u) {\n"
    "                for (uint idx = tid; idx < bm * chi; idx += 256u) {\n"
    "                    uint r = idx / chi, c = idx - r * chi;\n"
    "                    if (!isfinite(Lw[(ulong)(m0 + r) * chi + c])) bad = 1u;\n"
    "                }\n"
    "            }\n"
    "            if (wl == 0u && ty_idx == 0u) {\n"
    "                for (uint idx = tid; idx < chi * bn; idx += 256u) {\n"
    "                    uint r = idx / bn, c = idx - r * bn;\n"
    "                    if (!isfinite(Ts[(ulong)r * chi + (n0 + c)])) bad = 1u;\n"
    "                }\n"
    "            }\n"
    "            if (simd_or(bad) != 0u) flag_err(st, 1u);\n"
    "            return;\n"
    "        }\n"
    "    }\n"
    "    threadgroup float sa[2048]; // 64x32\n"
    "    threadgroup float sb[2048]; // 32x64\n"
    "    device float *Os = T1 + (((ulong)b * dw + wl) * p2 + s12) * c2;\n"
    "    uint sg_r = (sg >> 1) * 16u;\n"
    "    uint sg_c = (sg & 1u) * 32u;\n"
    "\n"
    "    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    for (uint k0 = 0u; k0 < chi; k0 += 32u) {\n"
    "        uint bk = min(32u, chi - k0);\n"
    "        for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
    "            uint r = idx >> 5, c = idx & 31u;\n"
    "            float lv = (r < bm && c < bk) ? Lw[(ulong)(m0 + r) * chi + (k0 + c)] : 0.0f;\n"
    "            uint br = idx >> 6, bc = idx & 63u;\n"
    "            float tv = (br < bk && bc < bn) ? Ts[(ulong)(k0 + br) * chi + (n0 + bc)] : 0.0f;\n"
    "            if (!isfinite(lv) || !isfinite(tv)) bad = 1u;\n"
    "            sa[idx] = lv;\n"
    "            sb[idx] = tv;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0u; kk < bk; kk += 8u) {\n"
    "            simdgroup_float8x8 ma0, ma1, mb;\n"
    "            simdgroup_load(ma0, sa + sg_r * 32u + kk, 32u);\n"
    "            simdgroup_load(ma1, sa + (sg_r + 8u) * 32u + kk, 32u);\n"
    "            simdgroup_load(mb, sb + kk * 64u + sg_c + 0u, 64u);\n"
    "            simdgroup_multiply_accumulate(a00, ma0, mb, a00); simdgroup_multiply_accumulate(a10, ma1, mb, a10);\n"
    "            simdgroup_load(mb, sb + kk * 64u + sg_c + 8u, 64u);\n"
    "            simdgroup_multiply_accumulate(a01, ma0, mb, a01); simdgroup_multiply_accumulate(a11, ma1, mb, a11);\n"
    "            simdgroup_load(mb, sb + kk * 64u + sg_c + 16u, 64u);\n"
    "            simdgroup_multiply_accumulate(a02, ma0, mb, a02); simdgroup_multiply_accumulate(a12, ma1, mb, a12);\n"
    "            simdgroup_load(mb, sb + kk * 64u + sg_c + 24u, 64u);\n"
    "            simdgroup_multiply_accumulate(a03, ma0, mb, a03); simdgroup_multiply_accumulate(a13, ma1, mb, a13);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (bm == 64u && bn == 64u) {\n"
    "        device float *O0 = Os + (ulong)(m0 + sg_r) * chi + (n0 + sg_c);\n"
    "        device float *O1 = Os + (ulong)(m0 + sg_r + 8u) * chi + (n0 + sg_c);\n"
    "        simdgroup_store(a00, O0 + 0u, chi);  simdgroup_store(a01, O0 + 8u, chi);\n"
    "        simdgroup_store(a02, O0 + 16u, chi); simdgroup_store(a03, O0 + 24u, chi);\n"
    "        simdgroup_store(a10, O1 + 0u, chi);  simdgroup_store(a11, O1 + 8u, chi);\n"
    "        simdgroup_store(a12, O1 + 16u, chi); simdgroup_store(a13, O1 + 24u, chi);\n"
    "    } else {\n"
    "        for (uint hidx = 0u; hidx < 2u; hidx++) {\n"
    "            uint row_base = hidx * 32u;\n"
    "            if ((sg >> 2) == hidx) {\n"
    "                uint lr = sg_r - row_base;\n"
    "                threadgroup float *dst0 = sa + lr * 64u + sg_c;\n"
    "                threadgroup float *dst1 = dst0 + 8u * 64u;\n"
    "                simdgroup_store(a00, dst0 + 0u, 64u);  simdgroup_store(a01, dst0 + 8u, 64u);\n"
    "                simdgroup_store(a02, dst0 + 16u, 64u); simdgroup_store(a03, dst0 + 24u, 64u);\n"
    "                simdgroup_store(a10, dst1 + 0u, 64u);  simdgroup_store(a11, dst1 + 8u, 64u);\n"
    "                simdgroup_store(a12, dst1 + 16u, 64u); simdgroup_store(a13, dst1 + 24u, 64u);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
    "                uint r = row_base + (idx >> 6), c = idx & 63u;\n"
    "                if (r < bm && c < bn) Os[(ulong)(m0 + r) * chi + (n0 + c)] = sa[idx];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    if (simd_or(bad) != 0u) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "// Stage 2: T2[b, M_w, c2] = W12[bw, M_w, K_w] * T1[b, K_w, c2] via 32x64 bk=32 MMA (reads T1 ONCE!).\n"
    "// Grid: ((c2 + 63) / 64, (K_w + 31) / 32, batch), 128 threads, 12 KiB SRAM, 8 acc/sg.\n"
    "kernel void tns_heff_stage2_f32(\n"
    "    device const float *W12 [[buffer(0)]],\n"
    "    device const float *T1 [[buffer(1)]],\n"
    "    device float *T2 [[buffer(2)]],\n"
    "    device const uint *csr_buf [[buffer(3)]],\n"
    "    constant HeffParams &P [[buffer(4)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    uint chi = P.chi, dw = P.dw, p2 = P.d * P.d;\n"
    "    uint K = dw * p2;\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    uint m0 = tgid.y * 32u;\n"
    "    ulong n0 = (ulong)tgid.x * 64ul;\n"
    "    uint b = tgid.z;\n"
    "    if (b >= P.batch || m0 >= K || n0 >= c2) return;\n"
    "    uint bw = ((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? b : 0u;\n"
    "    device const float *Wb = W12 + (ulong)bw * K * K;\n"
    "    if (P.pad0 != 0u) {\n"
    "        ulong stride = (ulong)(2u * K + 2u + 3u * K * K);\n"
    "        device const uint *cb = csr_buf + (ulong)bw * stride;\n"
    "        if (cb[0] != 0u) return; // Sparse MPO: Stage 3 fuses W12 CSR directly, zero T2!\n"
    "        Wb = (device const float *)(cb + (2u * K + 2u + 2u * K * K));\n"
    "    }\n"
    "    threadgroup float sa[1024]; // 32x32\n"
    "    threadgroup float sb[2048]; // 32x64\n"
    "    device const float *T1b = T1 + (ulong)b * K * c2;\n"
    "    device float *T2b = T2 + (ulong)b * K * c2;\n"
    "    uint bm = min(32u, K - m0);\n"
    "    uint bn = (uint)min(64ul, c2 - n0);\n"
    "    uint r0 = sg * 8u;\n"
    "\n"
    "    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c2m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    for (uint k0 = 0u; k0 < K; k0 += 32u) {\n"
    "        uint bk = min(32u, K - k0);\n"
    "        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "            uint r = idx >> 5, c = idx & 31u;\n"
    "            sa[idx] = (r < bm && c < bk) ? Wb[(ulong)(m0 + r) * K + (k0 + c)] : 0.0f;\n"
    "        }\n"
    "        if (bn == 64u) {\n"
    "            for (uint idx = tid; idx < 2048u; idx += 128u) {\n"
    "                uint r = idx >> 6, c = idx & 63u;\n"
    "                sb[idx] = (r < bk) ? T1b[(ulong)(k0 + r) * c2 + (n0 + c)] : 0.0f;\n"
    "            }\n"
    "        } else {\n"
    "            for (uint idx = tid; idx < 2048u; idx += 128u) {\n"
    "                uint r = idx >> 6, c = idx & 63u;\n"
    "                sb[idx] = (r < bk && c < bn) ? T1b[(ulong)(k0 + r) * c2 + (n0 + c)] : 0.0f;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0u; kk < bk; kk += 8u) {\n"
    "            simdgroup_float8x8 ma, mb;\n"
    "            simdgroup_load(ma, sa + r0 * 32u + kk, 32u);\n"
    "            simdgroup_load(mb, sb + kk * 64u + 0u, 64u);  simdgroup_multiply_accumulate(c0, ma, mb, c0);\n"
    "            simdgroup_load(mb, sb + kk * 64u + 8u, 64u);  simdgroup_multiply_accumulate(c1, ma, mb, c1);\n"
    "            simdgroup_load(mb, sb + kk * 64u + 16u, 64u); simdgroup_multiply_accumulate(c2m, ma, mb, c2m);\n"
    "            simdgroup_load(mb, sb + kk * 64u + 24u, 64u); simdgroup_multiply_accumulate(c3, ma, mb, c3);\n"
    "            simdgroup_load(mb, sb + kk * 64u + 32u, 64u); simdgroup_multiply_accumulate(c4, ma, mb, c4);\n"
    "            simdgroup_load(mb, sb + kk * 64u + 40u, 64u); simdgroup_multiply_accumulate(c5, ma, mb, c5);\n"
    "            simdgroup_load(mb, sb + kk * 64u + 48u, 64u); simdgroup_multiply_accumulate(c6, ma, mb, c6);\n"
    "            simdgroup_load(mb, sb + kk * 64u + 56u, 64u); simdgroup_multiply_accumulate(c7, ma, mb, c7);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (bm == 32u && bn == 64u) {\n"
    "        device float *Dst = T2b + (ulong)(m0 + r0) * c2 + n0;\n"
    "        simdgroup_store(c0, Dst + 0u, c2);   simdgroup_store(c1, Dst + 8u, c2);\n"
    "        simdgroup_store(c2m, Dst + 16u, c2); simdgroup_store(c3, Dst + 24u, c2);\n"
    "        simdgroup_store(c4, Dst + 32u, c2);  simdgroup_store(c5, Dst + 40u, c2);\n"
    "        simdgroup_store(c6, Dst + 48u, c2);  simdgroup_store(c7, Dst + 56u, c2);\n"
    "    } else {\n"
    "        simdgroup_store(c0, sb + r0 * 64u + 0u, 64u);   simdgroup_store(c1, sb + r0 * 64u + 8u, 64u);\n"
    "        simdgroup_store(c2m, sb + r0 * 64u + 16u, 64u); simdgroup_store(c3, sb + r0 * 64u + 24u, 64u);\n"
    "        simdgroup_store(c4, sb + r0 * 64u + 32u, 64u);  simdgroup_store(c5, sb + r0 * 64u + 40u, 64u);\n"
    "        simdgroup_store(c6, sb + r0 * 64u + 48u, 64u);  simdgroup_store(c7, sb + r0 * 64u + 56u, 64u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = tid; idx < 2048u; idx += 128u) {\n"
    "            uint r = idx >> 6, c = idx & 63u;\n"
    "            if (r < bm && c < bn) T2b[(ulong)(m0 + r) * c2 + (n0 + c)] = sb[idx];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Stage 3 (64x64 tiles, 256 threads = 8 simdgroups, 8 KiB SRAM, 8 acc/sg = zero spill!):\n"
    "// Y[b, s12', al', ar'] = sum_wr T2[b, wr, s12', al', ar] * R[b, wr, ar', ar]^T\n"
    "// Grid: (tx64, ty64 * p2, batch), validates R_env & theta_out finiteness in-flight.\n"
    "kernel void tns_heff_stage3_f32(\n"
    "    device const float *T2 [[buffer(0)]],\n"
    "    device const float *R_env [[buffer(1)]],\n"
    "    device float *theta_out [[buffer(2)]],\n"
    "    device TnsState *st [[buffer(3)]],\n"
    "    constant HeffParams &P [[buffer(4)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    uint chi = P.chi, dw = P.dw, p2 = P.d * P.d;\n"
    "    uint ty = P.tiles_y;\n"
    "    uint n0 = tgid.x * 64u;\n"
    "    uint ty_idx = tgid.y % ty;\n"
    "    uint s12p = tgid.y / ty;\n"
    "    uint m0 = ty_idx * 64u;\n"
    "    uint b = tgid.z;\n"
    "    if (b >= P.batch || s12p >= p2 || m0 >= chi || n0 >= chi) return;\n"
    "    threadgroup float sa[1024]; // 64x16 (T2)\n"
    "    threadgroup float sb[1024]; // 64x16 (R, loaded transposed)\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    device const float *T2b = T2 + (ulong)b * dw * p2 * c2;\n"
    "    device const float *Rb = R_env + (ulong)b * dw * c2;\n"
    "    device float *Yo = theta_out + ((ulong)b * p2 + s12p) * c2;\n"
    "    uint sg_r = (sg >> 1) * 16u;\n"
    "    uint sg_c = (sg & 1u) * 32u;\n"
    "    uint bm = min(64u, chi - m0), bn = min(64u, chi - n0);\n"
    "    uint bad = 0u;\n"
    "\n"
    "    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    for (uint wr = 0u; wr < dw; wr++) {\n"
    "        device const float *Rw = Rb + (ulong)wr * c2;\n"
    "        device const float *Xw = T2b + ((ulong)wr * p2 + s12p) * c2;\n"
    "        for (uint k0 = 0u; k0 < chi; k0 += 16u) {\n"
    "            uint bk = min(16u, chi - k0);\n"
    "            for (uint idx = tid; idx < 1024u; idx += 256u) {\n"
    "                uint r = idx >> 4, c = idx & 15u;\n"
    "                float xv = (r < bm && c < bk) ? Xw[(ulong)(m0 + r) * chi + (k0 + c)] : 0.0f;\n"
    "                float rv = (r < bn && c < bk) ? Rw[(ulong)(n0 + r) * chi + (k0 + c)] : 0.0f;\n"
    "                if (!isfinite(rv)) bad = 1u;\n"
    "                sa[idx] = xv;\n"
    "                sb[idx] = rv;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint kk = 0u; kk < bk; kk += 8u) {\n"
    "                simdgroup_float8x8 ma0, ma1, mb;\n"
    "                simdgroup_load(ma0, sa + sg_r * 16u + kk, 16u);\n"
    "                simdgroup_load(ma1, sa + (sg_r + 8u) * 16u + kk, 16u);\n"
    "                simdgroup_load(mb, sb + (sg_c + 0u) * 16u + kk, 16u, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(a00, ma0, mb, a00); simdgroup_multiply_accumulate(a10, ma1, mb, a10);\n"
    "                simdgroup_load(mb, sb + (sg_c + 8u) * 16u + kk, 16u, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(a01, ma0, mb, a01); simdgroup_multiply_accumulate(a11, ma1, mb, a11);\n"
    "                simdgroup_load(mb, sb + (sg_c + 16u) * 16u + kk, 16u, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(a02, ma0, mb, a02); simdgroup_multiply_accumulate(a12, ma1, mb, a12);\n"
    "                simdgroup_load(mb, sb + (sg_c + 24u) * 16u + kk, 16u, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(a03, ma0, mb, a03); simdgroup_multiply_accumulate(a13, ma1, mb, a13);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    // Stage through sa+sb in two 32x64 halves for coalesced stores and in-flight finiteness check.\n"
    "    for (uint hidx = 0u; hidx < 2u; hidx++) {\n"
    "        uint row_base = hidx * 32u;\n"
    "        if ((sg >> 2) == hidx) {\n"
    "            uint lr = sg_r - row_base;\n"
    "            threadgroup float *dst0 = (lr < 16u) ? (sa + lr * 64u + sg_c) : (sb + (lr - 16u) * 64u + sg_c);\n"
    "            threadgroup float *dst1 = dst0 + 8u * 64u;\n"
    "            simdgroup_store(a00, dst0 + 0u, 64u);  simdgroup_store(a01, dst0 + 8u, 64u);\n"
    "            simdgroup_store(a02, dst0 + 16u, 64u); simdgroup_store(a03, dst0 + 24u, 64u);\n"
    "            simdgroup_store(a10, dst1 + 0u, 64u);  simdgroup_store(a11, dst1 + 8u, 64u);\n"
    "            simdgroup_store(a12, dst1 + 16u, 64u); simdgroup_store(a13, dst1 + 24u, 64u);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
    "            uint r = row_base + (idx >> 6), c = idx & 63u;\n"
    "            if (r < bm && c < bn) {\n"
    "                float v = (idx < 1024u) ? sa[idx] : sb[idx - 1024u];\n"
    "                if (!isfinite(v)) bad = 1u;\n"
    "                Yo[(ulong)(m0 + r) * chi + (n0 + c)] = v;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (simd_or(bad) != 0u) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "// Stage 2+3 adaptive CSR/dense (64x64 bk=32 tiles, 256 threads, 16.5 KiB SRAM):\n"
    "// Sparse MPO: SRAM-cached CSR fuses W12*T1 (ZERO T2 traffic!). Dense MPO: reads T2 directly!\n"
    "kernel void tns_heff_stage3_csr_f32(\n"
    "    device const float *T1 [[buffer(0)]],\n"
    "    device const float *T2 [[buffer(1)]],\n"
    "    device const float *R_env [[buffer(2)]],\n"
    "    device const uint *csr_buf [[buffer(3)]],\n"
    "    device float *theta_out [[buffer(4)]],\n"
    "    device TnsState *st [[buffer(5)]],\n"
    "    constant HeffParams &P [[buffer(6)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint3 tgid [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    uint chi = P.chi, dw = P.dw, p2 = P.d * P.d;\n"
    "    uint ty = P.tiles_y;\n"
    "    uint n0 = tgid.x * 64u;\n"
    "    uint ty_idx = tgid.y % ty;\n"
    "    uint s12p = tgid.y / ty;\n"
    "    uint m0 = ty_idx * 64u;\n"
    "    uint b = tgid.z;\n"
    "    if (b >= P.batch || s12p >= p2 || m0 >= chi || n0 >= chi) return;\n"
    "    threadgroup float sa[2048]; // 64x32 (T2)\n"
    "    threadgroup float sb[2048]; // 64x32 (R, loaded transposed)\n"
    "    threadgroup float s_val[64];\n"
    "    threadgroup uint s_idx[64];\n"
    "    uint K = dw * p2;\n"
    "    uint bw = ((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? b : 0u;\n"
    "    ulong stride = (ulong)(2u * K + 2u + 3u * K * K);\n"
    "    device const uint *cb = csr_buf + (ulong)bw * stride;\n"
    "    bool is_sp = (cb[0] != 0u);\n"
    "    device const uint *row_off = cb + 1u;\n"
    "    device const uint *row_idx = cb + (2u * K + 2u);\n"
    "    device const uint *row_val = row_idx + (ulong)K * K;\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    device const float *T1b = T1 + (ulong)b * K * c2;\n"
    "    device const float *T2b = T2 + (ulong)b * K * c2;\n"
    "    device const float *Rb = R_env + (ulong)b * dw * c2;\n"
    "    device float *Yo = theta_out + ((ulong)b * p2 + s12p) * c2;\n"
    "    uint sg_r = (sg >> 1) * 16u;\n"
    "    uint sg_c = (sg & 1u) * 32u;\n"
    "    uint bm = min(64u, chi - m0), bn = min(64u, chi - n0);\n"
    "    uint bad = 0u;\n"
    "\n"
    "    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    for (uint wr = 0u; wr < dw; wr++) {\n"
    "        uint rid = wr * p2 + s12p;\n"
    "        uint beg = row_off[rid], end = row_off[rid + 1u];\n"
    "        uint rlen = end - beg;\n"
    "        device const float *Rw = Rb + (ulong)wr * c2;\n"
    "        if (rlen == 0u) {\n"
    "            if (s12p == 0u && ty_idx == 0u) {\n"
    "                for (uint idx = tid; idx < bn * chi; idx += 256u) {\n"
    "                    uint r = idx / chi, c = idx - r * chi;\n"
    "                    if (!isfinite(Rw[(ulong)(n0 + r) * chi + c])) bad = 1u;\n"
    "                }\n"
    "            }\n"
    "            continue;\n"
    "        }\n"
    "        if (is_sp) {\n"
    "            if (tid < rlen) {\n"
    "                s_idx[tid] = row_idx[beg + tid];\n"
    "                s_val[tid] = as_type<float>(row_val[beg + tid]);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        device const float *X2 = T2b + (ulong)rid * c2;\n"
    "        for (uint k0 = 0u; k0 < chi; k0 += 32u) {\n"
    "            uint bk = min(32u, chi - k0);\n"
    "            if (is_sp) {\n"
    "                for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
    "                    uint r = idx >> 5, c = idx & 31u;\n"
    "                    float rv = (r < bn && c < bk) ? Rw[(ulong)(n0 + r) * chi + (k0 + c)] : 0.0f;\n"
    "                    if (!isfinite(rv)) bad = 1u;\n"
    "                    sb[idx] = rv;\n"
    "                    float xv = 0.0f;\n"
    "                    if (r < bm && c < bk) {\n"
    "                        ulong off = (ulong)(m0 + r) * chi + (k0 + c);\n"
    "                        for (uint e = 0u; e < rlen; e++) {\n"
    "                            xv = fma(s_val[e], T1b[(ulong)s_idx[e] * c2 + off], xv);\n"
    "                        }\n"
    "                    }\n"
    "                    sa[idx] = xv;\n"
    "                }\n"
    "            } else {\n"
    "                for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
    "                    uint r = idx >> 5, c = idx & 31u;\n"
    "                    float rv = (r < bn && c < bk) ? Rw[(ulong)(n0 + r) * chi + (k0 + c)] : 0.0f;\n"
    "                    if (!isfinite(rv)) bad = 1u;\n"
    "                    sb[idx] = rv;\n"
    "                    sa[idx] = (r < bm && c < bk) ? X2[(ulong)(m0 + r) * chi + (k0 + c)] : 0.0f;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint kk = 0u; kk < bk; kk += 8u) {\n"
    "                simdgroup_float8x8 ma0, ma1, mb;\n"
    "                simdgroup_load(ma0, sa + sg_r * 32u + kk, 32u);\n"
    "                simdgroup_load(ma1, sa + (sg_r + 8u) * 32u + kk, 32u);\n"
    "                simdgroup_load(mb, sb + (sg_c + 0u) * 32u + kk, 32u, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(a00, ma0, mb, a00); simdgroup_multiply_accumulate(a10, ma1, mb, a10);\n"
    "                simdgroup_load(mb, sb + (sg_c + 8u) * 32u + kk, 32u, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(a01, ma0, mb, a01); simdgroup_multiply_accumulate(a11, ma1, mb, a11);\n"
    "                simdgroup_load(mb, sb + (sg_c + 16u) * 32u + kk, 32u, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(a02, ma0, mb, a02); simdgroup_multiply_accumulate(a12, ma1, mb, a12);\n"
    "                simdgroup_load(mb, sb + (sg_c + 24u) * 32u + kk, 32u, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(a03, ma0, mb, a03); simdgroup_multiply_accumulate(a13, ma1, mb, a13);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    for (uint hidx = 0u; hidx < 2u; hidx++) {\n"
    "        uint row_base = hidx * 32u;\n"
    "        if ((sg >> 2) == hidx) {\n"
    "            uint lr = sg_r - row_base;\n"
    "            threadgroup float *dst0 = sa + lr * 64u + sg_c;\n"
    "            threadgroup float *dst1 = dst0 + 8u * 64u;\n"
    "            simdgroup_store(a00, dst0 + 0u, 64u);  simdgroup_store(a01, dst0 + 8u, 64u);\n"
    "            simdgroup_store(a02, dst0 + 16u, 64u); simdgroup_store(a03, dst0 + 24u, 64u);\n"
    "            simdgroup_store(a10, dst1 + 0u, 64u);  simdgroup_store(a11, dst1 + 8u, 64u);\n"
    "            simdgroup_store(a12, dst1 + 16u, 64u); simdgroup_store(a13, dst1 + 24u, 64u);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint idx = tid; idx < 2048u; idx += 256u) {\n"
    "            uint r = row_base + (idx >> 6), c = idx & 63u;\n"
    "            if (r < bm && c < bn) {\n"
    "                float v = sa[idx];\n"
    "                if (!isfinite(v)) bad = 1u;\n"
    "                Yo[(ulong)(m0 + r) * chi + (n0 + c)] = v;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (simd_or(bad) != 0u) flag_err(st, 1u);\n"
    "}\n"
    "\n"
    "// -----------------------------------------------------------------------\n"
    "// Operation 6: Single-Dispatch Persistent Two-Site DMRG Lanczos Sweep\n"
    "// -----------------------------------------------------------------------\n"
    "\n"
    "inline float dmrg_dot_dev(\n"
    "    uint p2, uint chi, uint dl, uint dr,\n"
    "    device const float *a, device const float *b,\n"
    "    threadgroup float *sh_r, uint tid, uint sid, uint sg)\n"
    "{\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    float2 acc = float2(0.0f, 0.0f);\n"
    "    if (dl == chi && dr == chi) {\n"
    "        ulong tot = (ulong)p2 * c2;\n"
    "        for (ulong idx = tid; idx < tot; idx += 128ul) acc = two_sum_add(acc, a[idx] * b[idx]);\n"
    "    } else {\n"
    "        uint tot = p2 * dl * dr;\n"
    "        for (uint idx = tid; idx < tot; idx += 128u) {\n"
    "            uint s = idx / (dl * dr);\n"
    "            uint rem = idx - s * (dl * dr);\n"
    "            uint r = rem / dr, c = rem - r * dr;\n"
    "            ulong off = (ulong)s * c2 + (ulong)r * chi + c;\n"
    "            acc = two_sum_add(acc, a[off] * b[off]);\n"
    "        }\n"
    "    }\n"
    "    return tg_sum4(acc.x + acc.y, sid, sg, sh_r);\n"
    "}\n"
    "\n"
    "// 100% SRAM-resident H_eff * q for dl,dr <= 16, dw <= 5, p2 <= 4 (wl-grouped MMA!).\n"
    "// L_s[dw*256] at smem+0, R_s[dw*256] at smem+1280 (preloaded once per bond!),\n"
    "// Q_s[4*256] at smem+2560, W_s[4*256] at smem+3584, T_tmp[4*256] at smem+4608.\n"
    "inline void dmrg_heff_sram16_dev(\n"
    "    uint chi, uint dw, uint p2, uint dl, uint dr,\n"
    "    device const float *th_in, device float *th_out,\n"
    "    threadgroup float *smem, threadgroup float *T_tmp,\n"
    "    threadgroup const float *w12_val, threadgroup const ushort *w12_idx,\n"
    "    threadgroup const ushort *w12_off, uint tid, uint sid, uint sg)\n"
    "{\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    threadgroup const float *L_s = smem;\n"
    "    threadgroup const float *R_s = smem + 1280u;\n"
    "    threadgroup float *Q_s = smem + 2560u;\n"
    "    threadgroup float *W_s = smem + 3584u;\n"
    "    for (uint idx = tid; idx < p2 * 256u; idx += 128u) {\n"
    "        uint s = idx >> 8, rem = idx & 255u;\n"
    "        uint r = rem >> 4, c = rem & 15u;\n"
    "        Q_s[idx] = (r < dl && c < dr) ? th_in[(ulong)s * c2 + (ulong)r * chi + c] : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg < p2) {\n"
    "        simdgroup_float8x8 y00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 y01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 y10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 y11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        threadgroup float *Ws = W_s + sg * 256u;\n"
    "        threadgroup float *Ts = T_tmp + sg * 256u;\n"
    "        for (uint wr = 0u; wr < dw; wr++) {\n"
    "            uint rid = wr * p2 + sg;\n"
    "            uint beg = (uint)w12_off[rid], end = (uint)w12_off[rid + 1u];\n"
    "            if (beg == end) continue;\n"
    "            simdgroup_float8x8 t00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 t01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 t10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 t11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            uint e = beg;\n"
    "            while (e < end) {\n"
    "                uint wl = ((uint)w12_idx[e]) >> 8;\n"
    "                uint e_end = e + 1u;\n"
    "                while (e_end < end && (((uint)w12_idx[e_end]) >> 8) == wl) e_end++;\n"
    "                for (uint i = sid; i < 256u; i += 32u) {\n"
    "                    float acc = 0.0f;\n"
    "                    for (uint ee = e; ee < e_end; ee++) {\n"
    "                        uint s12 = ((uint)w12_idx[ee]) & 255u;\n"
    "                        acc = fma(w12_val[ee], Q_s[s12 * 256u + i], acc);\n"
    "                    }\n"
    "                    Ts[i] = acc;\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                threadgroup const float *Lw = L_s + wl * 256u;\n"
    "                simdgroup_float8x8 ma, mb;\n"
    "                simdgroup_load(ma, Lw + 0u, 16u);\n"
    "                simdgroup_load(mb, Ts + 0u, 16u);        simdgroup_multiply_accumulate(t00, ma, mb, t00);\n"
    "                simdgroup_load(mb, Ts + 8u, 16u);        simdgroup_multiply_accumulate(t01, ma, mb, t01);\n"
    "                simdgroup_load(ma, Lw + 8u, 16u);\n"
    "                simdgroup_load(mb, Ts + 8u * 16u, 16u);  simdgroup_multiply_accumulate(t00, ma, mb, t00);\n"
    "                simdgroup_load(mb, Ts + 8u * 16u + 8u, 16u); simdgroup_multiply_accumulate(t01, ma, mb, t01);\n"
    "                simdgroup_load(ma, Lw + 8u * 16u, 16u);\n"
    "                simdgroup_load(mb, Ts + 0u, 16u);        simdgroup_multiply_accumulate(t10, ma, mb, t10);\n"
    "                simdgroup_load(mb, Ts + 8u, 16u);        simdgroup_multiply_accumulate(t11, ma, mb, t11);\n"
    "                simdgroup_load(ma, Lw + 8u * 16u + 8u, 16u);\n"
    "                simdgroup_load(mb, Ts + 8u * 16u, 16u);  simdgroup_multiply_accumulate(t10, ma, mb, t10);\n"
    "                simdgroup_load(mb, Ts + 8u * 16u + 8u, 16u); simdgroup_multiply_accumulate(t11, ma, mb, t11);\n"
    "                e = e_end;\n"
    "            }\n"
    "            simdgroup_store(t00, Ws + 0u, 16u);        simdgroup_store(t01, Ws + 8u, 16u);\n"
    "            simdgroup_store(t10, Ws + 8u * 16u, 16u);  simdgroup_store(t11, Ws + 8u * 16u + 8u, 16u);\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            threadgroup const float *Rw = R_s + wr * 256u;\n"
    "            simdgroup_float8x8 ma, mb;\n"
    "            simdgroup_load(ma, Ws + 0u, 16u);\n"
    "            simdgroup_load(mb, Rw + 0u, 16u, ulong2(0, 0), true);        simdgroup_multiply_accumulate(y00, ma, mb, y00);\n"
    "            simdgroup_load(mb, Rw + 8u * 16u, 16u, ulong2(0, 0), true);  simdgroup_multiply_accumulate(y01, ma, mb, y01);\n"
    "            simdgroup_load(ma, Ws + 8u, 16u);\n"
    "            simdgroup_load(mb, Rw + 8u, 16u, ulong2(0, 0), true);        simdgroup_multiply_accumulate(y00, ma, mb, y00);\n"
    "            simdgroup_load(mb, Rw + 8u * 16u + 8u, 16u, ulong2(0, 0), true); simdgroup_multiply_accumulate(y01, ma, mb, y01);\n"
    "            simdgroup_load(ma, Ws + 8u * 16u, 16u);\n"
    "            simdgroup_load(mb, Rw + 0u, 16u, ulong2(0, 0), true);        simdgroup_multiply_accumulate(y10, ma, mb, y10);\n"
    "            simdgroup_load(mb, Rw + 8u * 16u, 16u, ulong2(0, 0), true);  simdgroup_multiply_accumulate(y11, ma, mb, y11);\n"
    "            simdgroup_load(ma, Ws + 8u * 16u + 8u, 16u);\n"
    "            simdgroup_load(mb, Rw + 8u, 16u, ulong2(0, 0), true);        simdgroup_multiply_accumulate(y10, ma, mb, y10);\n"
    "            simdgroup_load(mb, Rw + 8u * 16u + 8u, 16u, ulong2(0, 0), true); simdgroup_multiply_accumulate(y11, ma, mb, y11);\n"
    "        }\n"
    "        simdgroup_store(y00, Ws + 0u, 16u);        simdgroup_store(y01, Ws + 8u, 16u);\n"
    "        simdgroup_store(y10, Ws + 8u * 16u, 16u);  simdgroup_store(y11, Ws + 8u * 16u + 8u, 16u);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint idx = tid; idx < p2 * 256u; idx += 128u) {\n"
    "        uint s = idx >> 8, rem = idx & 255u;\n"
    "        uint r = rem >> 4, c = rem & 15u;\n"
    "        if (r < dl && c < dr) th_out[(ulong)s * c2 + (ulong)r * chi + c] = W_s[idx];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "}\n"
    "\n"
    "// 100% SRAM-staged zero-T1/zero-T2 32x32 MMA H_eff * q for dl,dr <= 32, p2 <= 4!\n"
    "// smem[0..4095] = th_s[p2*1024], smem[4096..5119] = sa, smem[5120..6143] = sb.\n"
    "inline void dmrg_heff_sram32_dev(\n"
    "    uint chi, uint dw, uint p2, uint dl, uint dr,\n"
    "    device const float *L_env, device const float *R_env,\n"
    "    device const float *th_in, device float *th_out,\n"
    "    threadgroup float *smem,\n"
    "    threadgroup const float *w12_val, threadgroup const ushort *w12_idx,\n"
    "    threadgroup const ushort *w12_off, uint tid, uint sg)\n"
    "{\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    uint r0 = sg * 8u;\n"
    "    threadgroup float *th_s = smem;\n"
    "    threadgroup float *sa = smem + 4096u;\n"
    "    threadgroup float *sb = smem + 5120u;\n"
    "    for (uint s12 = 0u; s12 < p2; s12++) {\n"
    "        device const float *Ts = th_in + (ulong)s12 * c2;\n"
    "        threadgroup float *Td = th_s + s12 * 1024u;\n"
    "        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "            uint r = idx >> 5, c = idx & 31u;\n"
    "            Td[idx] = (r < dl && c < dr) ? Ts[(ulong)r * chi + c] : 0.0f;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s12p = 0u; s12p < p2; s12p++) {\n"
    "        simdgroup_float8x8 y0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 y1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 y2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        simdgroup_float8x8 y3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        for (uint wr = 0u; wr < dw; wr++) {\n"
    "            uint rid = wr * p2 + s12p;\n"
    "            uint beg = (uint)w12_off[rid], end = (uint)w12_off[rid + 1u];\n"
    "            if (beg == end) continue;\n"
    "            simdgroup_float8x8 t0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 t1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 t2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            simdgroup_float8x8 t3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "            uint e = beg;\n"
    "            while (e < end) {\n"
    "                uint wl = ((uint)w12_idx[e]) >> 8;\n"
    "                uint e_end = e + 1u;\n"
    "                while (e_end < end && (((uint)w12_idx[e_end]) >> 8) == wl) e_end++;\n"
    "                device const float *Lw = L_env + (ulong)wl * c2;\n"
    "                for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "                    uint r = idx >> 5, c = idx & 31u;\n"
    "                    sa[idx] = (r < dl && c < dl) ? Lw[(ulong)r * chi + c] : 0.0f;\n"
    "                    float acc = 0.0f;\n"
    "                    for (uint ee = e; ee < e_end; ee++) {\n"
    "                        uint s12 = ((uint)w12_idx[ee]) & 255u;\n"
    "                        acc = fma(w12_val[ee], th_s[s12 * 1024u + idx], acc);\n"
    "                    }\n"
    "                    sb[idx] = acc;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint kk = 0u; kk < dl; kk += 8u) {\n"
    "                    simdgroup_float8x8 ma, mb;\n"
    "                    simdgroup_load(ma, sa + r0 * 32u + kk, 32u);\n"
    "                    simdgroup_load(mb, sb + kk * 32u + 0u, 32u);  simdgroup_multiply_accumulate(t0, ma, mb, t0);\n"
    "                    simdgroup_load(mb, sb + kk * 32u + 8u, 32u);  simdgroup_multiply_accumulate(t1, ma, mb, t1);\n"
    "                    simdgroup_load(mb, sb + kk * 32u + 16u, 32u); simdgroup_multiply_accumulate(t2, ma, mb, t2);\n"
    "                    simdgroup_load(mb, sb + kk * 32u + 24u, 32u); simdgroup_multiply_accumulate(t3, ma, mb, t3);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                e = e_end;\n"
    "            }\n"
    "            simdgroup_store(t0, sa + r0 * 32u + 0u, 32u);  simdgroup_store(t1, sa + r0 * 32u + 8u, 32u);\n"
    "            simdgroup_store(t2, sa + r0 * 32u + 16u, 32u); simdgroup_store(t3, sa + r0 * 32u + 24u, 32u);\n"
    "            device const float *Rw = R_env + (ulong)wr * c2;\n"
    "            for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "                uint r = idx >> 5, c = idx & 31u;\n"
    "                sb[idx] = (r < dr && c < dr) ? Rw[(ulong)r * chi + c] : 0.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint kk = 0u; kk < dr; kk += 8u) {\n"
    "                simdgroup_float8x8 ma, mb;\n"
    "                simdgroup_load(ma, sa + r0 * 32u + kk, 32u);\n"
    "                simdgroup_load(mb, sb + 0u * 32u + kk, 32u, ulong2(0, 0), true);  simdgroup_multiply_accumulate(y0, ma, mb, y0);\n"
    "                simdgroup_load(mb, sb + 8u * 32u + kk, 32u, ulong2(0, 0), true);  simdgroup_multiply_accumulate(y1, ma, mb, y1);\n"
    "                simdgroup_load(mb, sb + 16u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(y2, ma, mb, y2);\n"
    "                simdgroup_load(mb, sb + 24u * 32u + kk, 32u, ulong2(0, 0), true); simdgroup_multiply_accumulate(y3, ma, mb, y3);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        simdgroup_store(y0, sa + r0 * 32u + 0u, 32u);  simdgroup_store(y1, sa + r0 * 32u + 8u, 32u);\n"
    "        simdgroup_store(y2, sa + r0 * 32u + 16u, 32u); simdgroup_store(y3, sa + r0 * 32u + 24u, 32u);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        device float *Yo = th_out + (ulong)s12p * c2;\n"
    "        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
    "            uint r = idx >> 5, c = idx & 31u;\n"
    "            if (r < dl && c < dr) Yo[(ulong)r * chi + c] = sa[idx];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void dmrg_heff_dev(\n"
    "    uint D, uint chi, uint dw, uint dl, uint dr,\n"
    "    device const float *L_env, device const float *R_env,\n"
    "    device const float *W1, device const float *W2,\n"
    "    device const float *th_in, device float *th_out,\n"
    "    device float *T1, device float *T2,\n"
    "    threadgroup float *sa, threadgroup float *sb,\n"
    "    bool use_w12, threadgroup const float *w12_val,\n"
    "    threadgroup const ushort *w12_idx, threadgroup const ushort *w12_off,\n"
    "    uint tid, uint sg)\n"
    "{\n"
    "    uint p2 = D * D;\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    for (uint wl = 0u; wl < dw; wl++) {\n"
    "        for (uint s12 = 0u; s12 < p2; s12++) {\n"
    "            dev_gemm_mma(dl, dr, dl, L_env + (ulong)wl * c2, chi, false, th_in + (ulong)s12 * c2, chi, false, T1 + ((ulong)wl * p2 + s12) * c2, chi, false, sa, sb, tid, sg);\n"
    "        }\n"
    "    }\n"
    "    if (use_w12) {\n"
    "        for (ulong k = tid; k < (ulong)p2 * c2; k += 128ul) th_out[k] = 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint wr = 0u; wr < dw; wr++) {\n"
    "            for (uint s12p = 0u; s12p < p2; s12p++) {\n"
    "                uint rid = wr * p2 + s12p;\n"
    "                uint beg = (uint)w12_off[rid], end = (uint)w12_off[rid + 1u];\n"
    "                if (beg == end) continue;\n"
    "                device float *dst = T2;\n"
    "                for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                    uint r = idx / dr, c = idx - r * dr;\n"
    "                    ulong off = (ulong)r * chi + c;\n"
    "                    float acc = 0.0f;\n"
    "                    for (uint e = beg; e < end; e++) {\n"
    "                        uint ws = (uint)w12_idx[e];\n"
    "                        uint wl = ws >> 8, s12 = ws & 255u;\n"
    "                        acc = fma(w12_val[e], T1[((ulong)wl * p2 + s12) * c2 + off], acc);\n"
    "                    }\n"
    "                    dst[off] = acc;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                dev_gemm_mma(dl, dr, dr, dst, chi, false, R_env + (ulong)wr * c2, chi, true, th_out + (ulong)s12p * c2, chi, true, sa, sb, tid, sg);\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    ulong bsz = (ulong)dw * p2 * c2;\n"
    "    for (ulong k = tid; k < bsz; k += 128ul) T2[k] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint wl = 0u; wl < dw; wl++) {\n"
    "        for (uint wm = 0u; wm < dw; wm++) {\n"
    "            for (uint s1p = 0u; s1p < D; s1p++) {\n"
    "                for (uint s1 = 0u; s1 < D; s1++) {\n"
    "                    float wv = W1[(((ulong)wl * dw + wm) * D + s1p) * D + s1];\n"
    "                    if (wv == 0.0f) continue;\n"
    "                    for (uint s2 = 0u; s2 < D; s2++) {\n"
    "                        device const float *src = T1 + ((ulong)wl * p2 + s1 * D + s2) * c2;\n"
    "                        device float *dst = T2 + ((ulong)wm * p2 + s1p * D + s2) * c2;\n"
    "                        for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                            uint r = idx / dr, c = idx - r * dr;\n"
    "                            dst[(ulong)r * chi + c] = fma(wv, src[(ulong)r * chi + c], dst[(ulong)r * chi + c]);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (ulong k = tid; k < bsz; k += 128ul) T1[k] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint wm = 0u; wm < dw; wm++) {\n"
    "        for (uint wr = 0u; wr < dw; wr++) {\n"
    "            for (uint s2p = 0u; s2p < D; s2p++) {\n"
    "                for (uint s2 = 0u; s2 < D; s2++) {\n"
    "                    float wv = W2[(((ulong)wm * dw + wr) * D + s2p) * D + s2];\n"
    "                    if (wv == 0.0f) continue;\n"
    "                    for (uint s1p = 0u; s1p < D; s1p++) {\n"
    "                        device const float *src = T2 + ((ulong)wm * p2 + s1p * D + s2) * c2;\n"
    "                        device float *dst = T1 + ((ulong)wr * p2 + s1p * D + s2p) * c2;\n"
    "                        for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                            uint r = idx / dr, c = idx - r * dr;\n"
    "                            dst[(ulong)r * chi + c] = fma(wv, src[(ulong)r * chi + c], dst[(ulong)r * chi + c]);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (ulong k = tid; k < (ulong)p2 * c2; k += 128ul) th_out[k] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint wr = 0u; wr < dw; wr++) {\n"
    "        for (uint s12 = 0u; s12 < p2; s12++) {\n"
    "            dev_gemm_mma(dl, dr, dr, T1 + ((ulong)wr * p2 + s12) * c2, chi, false, R_env + (ulong)wr * c2, chi, true, th_out + (ulong)s12 * c2, chi, true, sa, sb, tid, sg);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void dmrg_upd_L_dev(\n"
    "    uint D, uint chi, uint dw, uint dl, uint dr, uint wl_max, uint wr_max,\n"
    "    device const float *Lp, device const float *Wi, device const float *Ai,\n"
    "    device float *Ln, device float *tmp0, device float *U,\n"
    "    threadgroup float *sa, threadgroup float *sb,\n"
    "    uint tid, uint sg)\n"
    "{\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    ulong u_nz = 0ul;\n"
    "    for (uint wl = 0u; wl < wl_max; wl++) {\n"
    "        for (uint s = 0u; s < D; s++) {\n"
    "            bool nz = false;\n"
    "            for (uint wr = 0u; wr < wr_max && !nz; wr++) {\n"
    "                for (uint sp = 0u; sp < D; sp++) {\n"
    "                    if (Wi[(((ulong)wl * dw + wr) * D + sp) * D + s] != 0.0f) { nz = true; break; }\n"
    "                }\n"
    "            }\n"
    "            if (!nz) continue;\n"
    "            dev_gemm_mma(dl, dr, dl, Lp + (ulong)wl * c2, chi, false, Ai + (ulong)s * c2, chi, false, tmp0, chi, false, sa, sb, tid, sg);\n"
    "            for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "                for (uint sp = 0u; sp < D; sp++) {\n"
    "                    float wv = Wi[(((ulong)wl * dw + wr) * D + sp) * D + s];\n"
    "                    if (wv == 0.0f) continue;\n"
    "                    uint sl = wr * D + sp;\n"
    "                    bool first = ((u_nz & (1ul << sl)) == 0ul);\n"
    "                    u_nz |= (1ul << sl);\n"
    "                    device float *dst = U + (ulong)sl * c2;\n"
    "                    for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                        uint r = idx / dr, c = idx - r * dr;\n"
    "                        ulong off = (ulong)r * chi + c;\n"
    "                        dst[off] = first ? (wv * tmp0[off]) : fma(wv, tmp0[off], dst[off]);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    for (ulong k = tid; k < (ulong)dw * c2; k += 128ul) Ln[k] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "        for (uint sp = 0u; sp < D; sp++) {\n"
    "            uint sl = wr * D + sp;\n"
    "            if ((u_nz & (1ul << sl)) == 0ul) continue;\n"
    "            dev_gemm_mma(dr, dr, dl, Ai + (ulong)sp * c2, chi, true, U + (ulong)sl * c2, chi, false, Ln + (ulong)wr * c2, chi, true, sa, sb, tid, sg);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "inline void dmrg_upd_R_dev(\n"
    "    uint D, uint chi, uint dw, uint dl, uint dr, uint wl_max, uint wr_max,\n"
    "    device const float *Rn, device const float *Wi, device const float *Bi,\n"
    "    device float *Rp, device float *tmp0, device float *U,\n"
    "    threadgroup float *sa, threadgroup float *sb,\n"
    "    uint tid, uint sg)\n"
    "{\n"
    "    ulong c2 = (ulong)chi * chi;\n"
    "    ulong u_nz = 0ul;\n"
    "    for (uint wr = 0u; wr < wr_max; wr++) {\n"
    "        for (uint s = 0u; s < D; s++) {\n"
    "            bool nz = false;\n"
    "            for (uint wl = 0u; wl < wl_max && !nz; wl++) {\n"
    "                for (uint sp = 0u; sp < D; sp++) {\n"
    "                    if (Wi[(((ulong)wl * dw + wr) * D + sp) * D + s] != 0.0f) { nz = true; break; }\n"
    "                }\n"
    "            }\n"
    "            if (!nz) continue;\n"
    "            dev_gemm_mma(dl, dr, dr, Bi + (ulong)s * c2, chi, false, Rn + (ulong)wr * c2, chi, true, tmp0, chi, false, sa, sb, tid, sg);\n"
    "            for (uint wl = 0u; wl < wl_max; wl++) {\n"
    "                for (uint sp = 0u; sp < D; sp++) {\n"
    "                    float wv = Wi[(((ulong)wl * dw + wr) * D + sp) * D + s];\n"
    "                    if (wv == 0.0f) continue;\n"
    "                    uint sl = wl * D + sp;\n"
    "                    bool first = ((u_nz & (1ul << sl)) == 0ul);\n"
    "                    u_nz |= (1ul << sl);\n"
    "                    device float *dst = U + (ulong)sl * c2;\n"
    "                    for (uint idx = tid; idx < dl * dr; idx += 128u) {\n"
    "                        uint r = idx / dr, c = idx - r * dr;\n"
    "                        ulong off = (ulong)r * chi + c;\n"
    "                        dst[off] = first ? (wv * tmp0[off]) : fma(wv, tmp0[off], dst[off]);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    for (ulong k = tid; k < (ulong)dw * c2; k += 128ul) Rp[k] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint wl = 0u; wl < wl_max; wl++) {\n"
    "        for (uint sp = 0u; sp < D; sp++) {\n"
    "            uint sl = wl * D + sp;\n"
    "            if ((u_nz & (1ul << sl)) == 0ul) continue;\n"
    "            dev_gemm_mma(dl, dl, dr, Bi + (ulong)sp * c2, chi, false, U + (ulong)sl * c2, chi, true, Rp + (ulong)wl * c2, chi, true, sa, sb, tid, sg);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void tns_dmrg_sweep_f32(\n"
    "    device const float *psi_in [[buffer(0)]],\n"
    "    device const float *mpo [[buffer(1)]],\n"
    "    device float *psi_out [[buffer(2)]],\n"
    "    device float *energy_out [[buffer(3)]],\n"
    "    device float *sweep_e_out [[buffer(4)]],\n"
    "    device float *ent_out [[buffer(5)]],\n"
    "    device float *scratch [[buffer(6)]],\n"
    "    device TnsState *st [[buffer(7)]],\n"
    "    constant DmrgParams &P [[buffer(8)]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint sid [[thread_index_in_simdgroup]],\n"
    "    uint sg [[simdgroup_index_in_threadgroup]],\n"
    "    uint b [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    if (b >= P.batch) return;\n"
    "    threadgroup float smem[6144]; // 0..4607: QR/SVD/sram16; 4608..5631: sh_svd/T_tmp; 0..6143: sram32\n"
    "    threadgroup float sh_d[256];\n"
    "    threadgroup float sh_e[256];\n"
    "    threadgroup float sh_r[8];\n"
    "    threadgroup uint sh_u[8];\n"
    "    threadgroup float sh_alpha[32];\n"
    "    threadgroup float sh_beta[32];\n"
    "    threadgroup uint r_dim[513];\n"
    "    threadgroup float sh_w12_val[256];\n"
    "    threadgroup ushort sh_w12_idx[256];\n"
    "    threadgroup ushort sh_w12_off[65];\n"
    "    threadgroup float *sa = smem;\n"
    "    threadgroup float *sb = smem + 1024u;\n"
    "    threadgroup float *sh_svd = smem + 4608u;\n"
    "    threadgroup float *sh_cl = sh_svd;\n"
    "    threadgroup float *sh_sl = sh_svd + 256u;\n"
    "    threadgroup float *sh_cr = sh_svd + 512u;\n"
    "    threadgroup float *sh_sr = sh_svd + 768u;\n"
    "\n"
    "    uint L = P.L, D = P.d, chi = P.chi, dw = P.dw, p2 = D * D;\n"
    "    uint lanc_k = P.lanczos_iters;\n"
    "    ulong c2 = (ulong)chi * chi, site_sz = (ulong)D * c2;\n"
    "    ulong env_sz = (ulong)dw * c2, mpo_site = (ulong)dw * dw * p2;\n"
    "    ulong th_sz = (ulong)p2 * c2, max_d = (ulong)D * chi;\n"
    "\n"
    "    device const float *pin = psi_in + (ulong)b * L * site_sz;\n"
    "    device const float *mpo_b = ((P.flags & TNS_FLAG_MPO_BATCHED) != 0u) ? (mpo + (ulong)b * L * mpo_site) : mpo;\n"
    "    device float *pout = psi_out + (ulong)b * L * site_sz;\n"
    "    device float *wk = scratch + (ulong)b * P.scratch_stride;\n"
    "    device float *Lenv = wk;\n"
    "    device float *Renv = Lenv + (ulong)(L + 1u) * env_sz;\n"
    "    device float *Q_buf = Renv + (ulong)(L + 1u) * env_sz;\n"
    "    device float *w_buf = Q_buf + (ulong)lanc_k * th_sz;\n"
    "    device float *theta = w_buf + th_sz;\n"
    "    device float *T1 = theta + th_sz;\n"
    "    device float *T2 = T1 + (ulong)dw * th_sz;\n"
    "    device float *M = T2 + (ulong)dw * th_sz;\n"
    "    device float *U = M + max_d * max_d;\n"
    "    device float *Vt = U + max_d * max_d;\n"
    "    device float *A_svd = Vt + max_d * max_d;\n"
    "\n"
    "    for (ulong k = tid; k < (ulong)L * site_sz; k += 128ul) pout[k] = pin[k];\n"
    "    for (uint i = tid; i <= L; i += 128u) r_dim[i] = (i == 0u || i == L) ? 1u : chi;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // 1. Right-canonicalize pout & normalize site 0\n"
    "    uint eb = 0u;\n"
    "    for (uint step = 0u; step + 1u < L; step++) {\n"
    "        uint i = L - 1u - step;\n"
    "        uint dl = r_dim[i], dr = r_dim[i + 1u], dl_prev = r_dim[i - 1u];\n"
    "        uint rows = D * dr, cols = dl;\n"
    "        device float *Ai = pout + (ulong)i * site_sz;\n"
    "        device float *Ap = pout + (ulong)(i - 1u) * site_sz;\n"
    "        if (rows >= cols) {\n"
    "            for (uint idx = tid; idx < rows * cols; idx += 128u) {\n"
    "                uint r = idx / cols, a = idx - r * cols;\n"
    "                uint s = r / dr, bt = r - s * dr;\n"
    "                M[idx] = Ai[(ulong)s * c2 + (ulong)a * chi + bt];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            eb |= dev_qr_f32(rows, cols, M, U, smem, sh_cl, sh_r, sh_u, tid, sid, sg);\n"
    "            for (ulong k = tid; k < site_sz; k += 128ul) Ai[k] = 0.0f;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint idx = tid; idx < rows * cols; idx += 128u) {\n"
    "                uint r = idx / cols, a = idx - r * cols;\n"
    "                uint s = r / dr, bt = r - s * dr;\n"
    "                Ai[(ulong)s * c2 + (ulong)a * chi + bt] = M[idx];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint s = 0u; s < D; s++) {\n"
    "                dev_gemm_mma(dl_prev, cols, cols, Ap + (ulong)s * c2, chi, false, U, cols, true, Vt, chi, false, sa, sb, tid, sg);\n"
    "                for (ulong k = tid; k < c2; k += 128ul) {\n"
    "                    uint a = (uint)(k / chi), bt = (uint)(k - (ulong)a * chi);\n"
    "                    Ap[(ulong)s * c2 + k] = (a < dl_prev && bt < cols) ? Vt[k] : 0.0f;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        } else {\n"
    "            for (uint idx = tid; idx < dl * rows; idx += 128u) {\n"
    "                uint a = idx / rows, r = idx - a * rows;\n"
    "                uint s = r / dr, bt = r - s * dr;\n"
    "                M[idx] = Ai[(ulong)s * c2 + (ulong)a * chi + bt];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (ulong k = tid; k < site_sz; k += 128ul) Ai[k] = 0.0f;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint r = tid; r < rows; r += 128u) {\n"
    "                uint s = r / dr, bt = r - s * dr;\n"
    "                Ai[(ulong)s * c2 + (ulong)r * chi + bt] = 1.0f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint s = 0u; s < D; s++) {\n"
    "                dev_gemm_mma(dl_prev, rows, dl, Ap + (ulong)s * c2, chi, false, M, rows, false, Vt, chi, false, sa, sb, tid, sg);\n"
    "                for (ulong k = tid; k < c2; k += 128ul) {\n"
    "                    uint a = (uint)(k / chi), bt = (uint)(k - (ulong)a * chi);\n"
    "                    Ap[(ulong)s * c2 + k] = (a < dl_prev && bt < rows) ? Vt[k] : 0.0f;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            if (tid == 0u) r_dim[i] = rows;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    if (eb != 0u) { if (tid == 0u) flag_err(st, eb); return; }\n"
    "    {\n"
    "        uint dr0 = r_dim[1];\n"
    "        float lmx = 0.0f; uint lb = 0u;\n"
    "        for (uint idx = tid; idx < D * dr0; idx += 128u) {\n"
    "            uint s = idx / dr0, bt = idx - s * dr0;\n"
    "            float v = pout[(ulong)s * c2 + bt];\n"
    "            if (!isfinite(v)) lb = 1u; else lmx = max(lmx, fabs(v));\n"
    "        }\n"
    "        if (tg_or4(lb, sid, sg, sh_u) != 0u) { if (tid == 0u) flag_err(st, 1u); return; }\n"
    "        float mx = tg_max4(lmx, sid, sg, sh_r);\n"
    "        if (mx == 0.0f) { if (tid == 0u) { flag_err(st, 2u); energy_out[b] = 0.0f; } return; }\n"
    "        float lss = 0.0f;\n"
    "        for (uint idx = tid; idx < D * dr0; idx += 128u) {\n"
    "            uint s = idx / dr0, bt = idx - s * dr0;\n"
    "            float r = pout[(ulong)s * c2 + bt] / mx;\n"
    "            lss += r * r;\n"
    "        }\n"
    "        float nrm = mx * sqrt(tg_sum4(lss, sid, sg, sh_r));\n"
    "        for (uint idx = tid; idx < D * dr0; idx += 128u) {\n"
    "            uint s = idx / dr0, bt = idx - s * dr0;\n"
    "            pout[(ulong)s * c2 + bt] = pout[(ulong)s * c2 + bt] / nrm;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    // 2. Boundary & initial right environments R[L-1 .. 2]\n"
    "    for (ulong k = tid; k < env_sz; k += 128ul) {\n"
    "        Lenv[k] = (k == 0ul) ? 1.0f : 0.0f;\n"
    "        Renv[(ulong)L * env_sz + k] = (k == 0ul) ? 1.0f : 0.0f;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (int ii = (int)L - 1; ii >= 2; ii--) {\n"
    "        uint i = (uint)ii;\n"
    "        dmrg_upd_R_dev(D, chi, dw, r_dim[i], r_dim[i + 1u], dw, (i + 1u == L) ? 1u : dw,\n"
    "                       Renv + (ulong)(i + 1u) * env_sz, mpo_b + (ulong)i * mpo_site,\n"
    "                       pout + (ulong)i * site_sz, Renv + (ulong)i * env_sz, M, T1,\n"
    "                       sa, sb, tid, sg);\n"
    "    }\n"
    "\n"
    "    // 3. Full two-site DMRG sweeps (rightward + leftward)\n"
    "    float last_energy = 0.0f;\n"
    "    for (uint sw = 0u; sw < P.n_sweeps; sw++) {\n"
    "        for (uint dir = 0u; dir < 2u; dir++) {\n"
    "            for (uint step = 0u; step + 1u < L; step++) {\n"
    "                uint i = (dir == 0u) ? step : (L - 2u - step);\n"
    "                uint dl = r_dim[i], dm = r_dim[i + 1u], dr = r_dim[i + 2u];\n"
    "                device float *Ai = pout + (ulong)i * site_sz;\n"
    "                device float *Aj = pout + (ulong)(i + 1u) * site_sz;\n"
    "                for (ulong k = tid; k < th_sz; k += 128ul) theta[k] = 0.0f;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint s1 = 0u; s1 < D; s1++) {\n"
    "                    for (uint s2 = 0u; s2 < D; s2++) {\n"
    "                        dev_gemm_mma(dl, dr, dm, Ai + (ulong)s1 * c2, chi, false, Aj + (ulong)s2 * c2, chi, false, theta + (ulong)(s1 * D + s2) * c2, chi, false, sa, sb, tid, sg);\n"
    "                    }\n"
    "                }\n"
    "                // Pre-contract sparse W12 ONCE per bond into SRAM (parallel 128-thread contraction + CSR compact)!\n"
    "                device const float *W1 = mpo_b + (ulong)i * mpo_site;\n"
    "                device const float *W2 = mpo_b + (ulong)(i + 1u) * mpo_site;\n"
    "                uint K_w12 = dw * p2;\n"
    "                if (K_w12 <= 64u) {\n"
    "                    uint w12_tot = K_w12 * K_w12;\n"
    "                    for (uint idx = tid; idx < w12_tot; idx += 128u) {\n"
    "                        uint rid = idx / K_w12, cid = idx - rid * K_w12;\n"
    "                        uint wr = rid / p2, s12p = rid - wr * p2;\n"
    "                        uint wl = cid / p2, s12 = cid - wl * p2;\n"
    "                        uint s1p = s12p / D, s2p = s12p - s1p * D;\n"
    "                        uint s1 = s12 / D, s2 = s12 - s1 * D;\n"
    "                        float s = 0.0f;\n"
    "                        for (uint wm = 0u; wm < dw; wm++) {\n"
    "                            s = fma(W1[(((ulong)wl * dw + wm) * D + s1p) * D + s1],\n"
    "                                    W2[(((ulong)wm * dw + wr) * D + s2p) * D + s2], s);\n"
    "                        }\n"
    "                        smem[idx] = s;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                if (tid == 0u) {\n"
    "                    uint use_w12 = 0u;\n"
    "                    if (K_w12 <= 64u) {\n"
    "                        uint cnt = 0u;\n"
    "                        bool fits = true;\n"
    "                        for (uint rid = 0u; rid < K_w12 && fits; rid++) {\n"
    "                            sh_w12_off[rid] = (ushort)cnt;\n"
    "                            threadgroup float *row = smem + rid * K_w12;\n"
    "                            for (uint cid = 0u; cid < K_w12; cid++) {\n"
    "                                float s = row[cid];\n"
    "                                if (s != 0.0f) {\n"
    "                                    if (cnt >= 256u) { fits = false; break; }\n"
    "                                    uint wl = cid / p2, s12 = cid - wl * p2;\n"
    "                                    sh_w12_val[cnt] = s;\n"
    "                                    sh_w12_idx[cnt] = (ushort)((wl << 8) | s12);\n"
    "                                    cnt++;\n"
    "                                }\n"
    "                            }\n"
    "                        }\n"
    "                        if (fits) {\n"
    "                            sh_w12_off[K_w12] = (ushort)cnt;\n"
    "                            use_w12 = 1u;\n"
    "                        }\n"
    "                    }\n"
    "                    sh_u[1] = use_w12;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                bool use_w12 = (sh_u[1] != 0u);\n"
    "                bool use_sram16 = (use_w12 && dl <= 16u && dr <= 16u && dw <= 5u && p2 <= 4u);\n"
    "                bool use_sram32 = (!use_sram16 && use_w12 && p2 <= 4u && dl <= 32u && dr <= 32u);\n"
    "                device const float *Lb = Lenv + (ulong)i * env_sz;\n"
    "                device const float *Rb = Renv + (ulong)(i + 2u) * env_sz;\n"
    "                if (use_sram16) {\n"
    "                    // Preload L_env and R_env ONCE into smem[0..2559] for the entire Lanczos loop!\n"
    "                    for (uint idx = tid; idx < dw * 256u; idx += 128u) {\n"
    "                        uint w = idx >> 8, rem = idx & 255u;\n"
    "                        uint r = rem >> 4, c = rem & 15u;\n"
    "                        smem[idx] = (r < dl && c < dl) ? Lb[(ulong)w * c2 + (ulong)r * chi + c] : 0.0f;\n"
    "                        smem[1280u + idx] = (r < dr && c < dr) ? Rb[(ulong)w * c2 + (ulong)r * chi + c] : 0.0f;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "\n"
    "                // Lanczos lowest eigenpair with fused single-pass CGS2 full reorthogonalization\n"
    "                uint act_dim = p2 * dl * dr;\n"
    "                uint k_lim = min(lanc_k, act_dim);\n"
    "                float n0_sq = dmrg_dot_dev(p2, chi, dl, dr, theta, theta, sh_r, tid, sid, sg);\n"
    "                if (!isfinite(n0_sq)) { if (tid == 0u) flag_err(st, 1u); return; }\n"
    "                if (n0_sq <= 0.0f) { if (tid == 0u) flag_err(st, 2u); return; }\n"
    "                float n0 = sqrt(n0_sq);\n"
    "                for (ulong k = tid; k < th_sz; k += 128ul) Q_buf[k] = theta[k] / n0;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint m_used = 0u;\n"
    "                for (uint k = 0u; k < k_lim; k++) {\n"
    "                    device const float *qk = Q_buf + (ulong)k * th_sz;\n"
    "                    if (use_sram16) {\n"
    "                        dmrg_heff_sram16_dev(chi, dw, p2, dl, dr, qk, w_buf, smem, sh_svd,\n"
    "                                             sh_w12_val, sh_w12_idx, sh_w12_off, tid, sid, sg);\n"
    "                    } else if (use_sram32) {\n"
    "                        dmrg_heff_sram32_dev(chi, dw, p2, dl, dr, Lb, Rb, qk, w_buf,\n"
    "                                             smem, sh_w12_val, sh_w12_idx, sh_w12_off, tid, sg);\n"
    "                    } else {\n"
    "                        dmrg_heff_dev(D, chi, dw, dl, dr, Lb, Rb, W1, W2, qk, w_buf, T1, T2,\n"
    "                                      sa, sb, use_w12, sh_w12_val, sh_w12_idx, sh_w12_off, tid, sg);\n"
    "                    }\n"
    "                    float ak = 0.0f;\n"
    "                    float bk_sq = 0.0f;\n"
    "                    m_used = k + 1u;\n"
    "                    // 4-way register-unrolled CGS2 (zero local stack spill!): computes ak + all (k+1) dots, bk_sq on pass 1.\n"
    "                    for (uint pass = 0u; pass < 2u; pass++) {\n"
    "                        for (uint j0 = 0u; j0 <= k; j0 += 4u) {\n"
    "                            uint rem_j = k + 1u - j0;\n"
    "                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
    "                            device const float *q0 = Q_buf + (ulong)(j0 + 0u) * th_sz;\n"
    "                            device const float *q1 = (rem_j > 1u) ? (Q_buf + (ulong)(j0 + 1u) * th_sz) : q0;\n"
    "                            device const float *q2 = (rem_j > 2u) ? (Q_buf + (ulong)(j0 + 2u) * th_sz) : q0;\n"
    "                            device const float *q3 = (rem_j > 3u) ? (Q_buf + (ulong)(j0 + 3u) * th_sz) : q0;\n"
    "                            if (dl == chi && dr == chi) {\n"
    "                                for (ulong idx = tid; idx < th_sz; idx += 128ul) {\n"
    "                                    float wv = w_buf[idx];\n"
    "                                    d0 = fma(q0[idx], wv, d0);\n"
    "                                    if (rem_j > 1u) d1 = fma(q1[idx], wv, d1);\n"
    "                                    if (rem_j > 2u) d2 = fma(q2[idx], wv, d2);\n"
    "                                    if (rem_j > 3u) d3 = fma(q3[idx], wv, d3);\n"
    "                                }\n"
    "                            } else {\n"
    "                                for (uint idx = tid; idx < act_dim; idx += 128u) {\n"
    "                                    uint s = idx / (dl * dr), rem = idx - s * (dl * dr);\n"
    "                                    uint r = rem / dr, c = rem - r * dr;\n"
    "                                    ulong off = (ulong)s * c2 + (ulong)r * chi + c;\n"
    "                                    float wv = w_buf[off];\n"
    "                                    d0 = fma(q0[off], wv, d0);\n"
    "                                    if (rem_j > 1u) d1 = fma(q1[off], wv, d1);\n"
    "                                    if (rem_j > 2u) d2 = fma(q2[off], wv, d2);\n"
    "                                    if (rem_j > 3u) d3 = fma(q3[off], wv, d3);\n"
    "                                }\n"
    "                            }\n"
    "                            float s0 = simd_sum(d0);\n"
    "                            float s1 = (rem_j > 1u) ? simd_sum(d1) : 0.0f;\n"
    "                            float s2 = (rem_j > 2u) ? simd_sum(d2) : 0.0f;\n"
    "                            float s3 = (rem_j > 3u) ? simd_sum(d3) : 0.0f;\n"
    "                            if (sid == 0u) {\n"
    "                                sh_svd[(j0 + 0u) * 4u + sg] = s0;\n"
    "                                if (rem_j > 1u) sh_svd[(j0 + 1u) * 4u + sg] = s1;\n"
    "                                if (rem_j > 2u) sh_svd[(j0 + 2u) * 4u + sg] = s2;\n"
    "                                if (rem_j > 3u) sh_svd[(j0 + 3u) * 4u + sg] = s3;\n"
    "                            }\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        if (tid <= k) {\n"
    "                            sh_e[tid] = sh_svd[tid * 4u + 0u] + sh_svd[tid * 4u + 1u] +\n"
    "                                        sh_svd[tid * 4u + 2u] + sh_svd[tid * 4u + 3u];\n"
    "                        }\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        if (pass == 0u) {\n"
    "                            ak = sh_e[k];\n"
    "                            if (!isfinite(ak)) { if (tid == 0u) flag_err(st, 1u); return; }\n"
    "                            if (tid == 0u) sh_alpha[k] = ak;\n"
    "                        }\n"
    "                        float l_bk2 = 0.0f;\n"
    "                        if (dl == chi && dr == chi) {\n"
    "                            for (ulong idx = tid; idx < th_sz; idx += 128ul) {\n"
    "                                float wv = w_buf[idx];\n"
    "                                for (uint j = 0u; j <= k; j++) wv = fma(-sh_e[j], Q_buf[(ulong)j * th_sz + idx], wv);\n"
    "                                w_buf[idx] = wv;\n"
    "                                if (pass == 1u) l_bk2 = fma(wv, wv, l_bk2);\n"
    "                            }\n"
    "                        } else {\n"
    "                            for (uint idx = tid; idx < act_dim; idx += 128u) {\n"
    "                                uint s = idx / (dl * dr), rem = idx - s * (dl * dr);\n"
    "                                uint r = rem / dr, c = rem - r * dr;\n"
    "                                ulong off = (ulong)s * c2 + (ulong)r * chi + c;\n"
    "                                float wv = w_buf[off];\n"
    "                                for (uint j = 0u; j <= k; j++) wv = fma(-sh_e[j], Q_buf[(ulong)j * th_sz + off], wv);\n"
    "                                w_buf[off] = wv;\n"
    "                                if (pass == 1u) l_bk2 = fma(wv, wv, l_bk2);\n"
    "                            }\n"
    "                        }\n"
    "                        if (pass == 1u) bk_sq = tg_sum4(l_bk2, sid, sg, sh_r);\n"
    "                        else threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    }\n"
    "                    if (!isfinite(bk_sq)) { if (tid == 0u) flag_err(st, 1u); return; }\n"
    "                    float bk = sqrt(max(bk_sq, 0.0f));\n"
    "                    if (tid == 0u) sh_beta[k] = bk;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    bool stop_k = (bk <= 1.0e-6f * (fabs(ak) + 1.0f) || k + 1u == k_lim);\n"
    "                    if (stop_k) break;\n"
    "                    device float *qn = Q_buf + (ulong)(k + 1u) * th_sz;\n"
    "                    if (dl == chi && dr == chi) {\n"
    "                        for (ulong idx = tid; idx < th_sz; idx += 128ul) qn[idx] = w_buf[idx] / bk;\n"
    "                    } else {\n"
    "                        for (ulong idx = tid; idx < th_sz; idx += 128ul) qn[idx] = 0.0f;\n"
    "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                        for (uint idx = tid; idx < act_dim; idx += 128u) {\n"
    "                            uint s = idx / (dl * dr), rem = idx - s * (dl * dr);\n"
    "                            uint r = rem / dr, c = rem - r * dr;\n"
    "                            ulong off = (ulong)s * c2 + (ulong)r * chi + c;\n"
    "                            qn[off] = w_buf[off] / bk;\n"
    "                        }\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                // Diagonalize m_used x m_used tridiagonal in sa[0..1023] on thread 0\n"
    "                if (tid == 0u) {\n"
    "                    for (uint j = 0u; j < m_used; j++) {\n"
    "                        sh_d[j] = sh_alpha[j];\n"
    "                        sh_e[j] = (j + 1u < m_used) ? sh_beta[j] : 0.0f;\n"
    "                    }\n"
    "                    dev_tql2_small(m_used, sh_d, sh_e, sa);\n"
    "                    uint best = 0u;\n"
    "                    for (uint j = 1u; j < m_used; j++) { if (sh_d[j] < sh_d[best]) best = j; }\n"
    "                    sh_u[0] = best;\n"
    "                    sh_r[0] = sh_d[best];\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                uint best = sh_u[0];\n"
    "                float e_opt = sh_r[0];\n"
    "                float a0 = sh_alpha[0];\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (!isfinite(e_opt)) { if (tid == 0u) flag_err(st, 1u); return; }\n"
    "                if (e_opt > a0) {\n"
    "                    last_energy = a0;\n"
    "                    for (ulong k = tid; k < th_sz; k += 128ul) theta[k] = Q_buf[k];\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                } else {\n"
    "                    last_energy = e_opt;\n"
    "                    for (ulong k = tid; k < th_sz; k += 128ul) theta[k] = 0.0f;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    for (uint idx = tid; idx < act_dim; idx += 128u) {\n"
    "                        uint s = idx / (dl * dr), rem = idx - s * (dl * dr);\n"
    "                        uint r = rem / dr, c = rem - r * dr;\n"
    "                        ulong off = (ulong)s * c2 + (ulong)r * chi + c;\n"
    "                        float acc = 0.0f;\n"
    "                        for (uint j = 0u; j < m_used; j++) acc = fma(sa[j * m_used + best], Q_buf[(ulong)j * th_sz + off], acc);\n"
    "                        theta[off] = acc;\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    float tn2 = dmrg_dot_dev(p2, chi, dl, dr, theta, theta, sh_r, tid, sid, sg);\n"
    "                    if (!isfinite(tn2) || tn2 <= 0.0f) { if (tid == 0u) flag_err(st, 1u); return; }\n"
    "                    float tn = sqrt(tn2);\n"
    "                    for (ulong k = tid; k < th_sz; k += 128ul) theta[k] = theta[k] / tn;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "\n"
    "                // Two-site SVD split\n"
    "                uint m = D * dl, n = D * dr, k_svd = min(m, n);\n"
    "                if (m >= n) {\n"
    "                    for (uint idx = tid; idx < m * n; idx += 128u) {\n"
    "                        uint r = idx / n, c = idx - r * n;\n"
    "                        uint s1 = r / dl, al = r - s1 * dl;\n"
    "                        uint s2 = c / dr, ar = c - s2 * dr;\n"
    "                        M[idx] = theta[(ulong)(s1 * D + s2) * c2 + (ulong)al * chi + ar];\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    eb |= dev_svd_real_f32(m, n, min(n, chi), M, A_svd, U, Vt, smem, sh_d, sh_e, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "                } else {\n"
    "                    for (uint idx = tid; idx < n * m; idx += 128u) {\n"
    "                        uint c = idx / m, r = idx - c * m;\n"
    "                        uint s1 = r / dl, al = r - s1 * dl;\n"
    "                        uint s2 = c / dr, ar = c - s2 * dr;\n"
    "                        M[idx] = theta[(ulong)(s1 * D + s2) * c2 + (ulong)al * chi + ar];\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    eb |= dev_svd_real_f32(n, m, min(m, chi), M, A_svd, T1, w_buf, smem, sh_d, sh_e, sh_cl, sh_sl, sh_cr, sh_sr, sh_r, sh_u, tid, sid, sg);\n"
    "                    for (uint idx = tid; idx < m * m; idx += 128u) {\n"
    "                        uint r = idx / m, c = idx - r * m;\n"
    "                        U[idx] = w_buf[(ulong)c * m + r];\n"
    "                    }\n"
    "                    for (uint idx = tid; idx < m * n; idx += 128u) {\n"
    "                        uint r = idx / n, c = idx - r * n;\n"
    "                        Vt[idx] = T1[(ulong)c * m + r];\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                }\n"
    "                if (eb != 0u) { if (tid == 0u) flag_err(st, eb); return; }\n"
    "\n"
    "                float disc_tmp = 0.0f;\n"
    "                uint rk = dev_trunc_rank(sh_d, k_svd, chi, P.cutoff, disc_tmp);\n"
    "                if (tid == 0u && P.want_ent != 0u) ent_out[(ulong)b * (L - 1u) + i] = dev_vn_entropy(sh_d, k_svd);\n"
    "                float ss = 0.0f;\n"
    "                for (uint k = 0u; k < rk; k++) ss = fma(sh_d[k], sh_d[k], ss);\n"
    "                float sn = (ss > 0.0f) ? sqrt(ss) : 1.0f;\n"
    "                for (ulong k = tid; k < site_sz; k += 128ul) { Ai[k] = 0.0f; Aj[k] = 0.0f; }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (dir == 0u) {\n"
    "                    for (uint idx = tid; idx < m * rk; idx += 128u) {\n"
    "                        uint r = idx / rk, k = idx - r * rk;\n"
    "                        uint s1 = r / dl, al = r - s1 * dl;\n"
    "                        Ai[(ulong)s1 * c2 + (ulong)al * chi + k] = U[(ulong)r * k_svd + k];\n"
    "                    }\n"
    "                    for (uint idx = tid; idx < rk * n; idx += 128u) {\n"
    "                        uint k = idx / n, c = idx - k * n;\n"
    "                        uint s2 = c / dr, ar = c - s2 * dr;\n"
    "                        Aj[(ulong)s2 * c2 + (ulong)k * chi + ar] = (sh_d[k] / sn) * Vt[(ulong)k * n + c];\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (tid == 0u) r_dim[i + 1u] = rk;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (i + 2u < L) {\n"
    "                        dmrg_upd_L_dev(D, chi, dw, dl, rk, (i == 0u) ? 1u : dw, dw,\n"
    "                                       Lenv + (ulong)i * env_sz, mpo_b + (ulong)i * mpo_site,\n"
    "                                       Ai, Lenv + (ulong)(i + 1u) * env_sz, M, T1,\n"
    "                                       sa, sb, tid, sg);\n"
    "                    }\n"
    "                } else {\n"
    "                    for (uint idx = tid; idx < m * rk; idx += 128u) {\n"
    "                        uint r = idx / rk, k = idx - r * rk;\n"
    "                        uint s1 = r / dl, al = r - s1 * dl;\n"
    "                        Ai[(ulong)s1 * c2 + (ulong)al * chi + k] = U[(ulong)r * k_svd + k] * (sh_d[k] / sn);\n"
    "                    }\n"
    "                    for (uint idx = tid; idx < rk * n; idx += 128u) {\n"
    "                        uint k = idx / n, c = idx - k * n;\n"
    "                        uint s2 = c / dr, ar = c - s2 * dr;\n"
    "                        Aj[(ulong)s2 * c2 + (ulong)k * chi + ar] = Vt[(ulong)k * n + c];\n"
    "                    }\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (tid == 0u) r_dim[i + 1u] = rk;\n"
    "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                    if (i > 0u) {\n"
    "                        dmrg_upd_R_dev(D, chi, dw, rk, dr, dw, (i + 2u == L) ? 1u : dw,\n"
    "                                       Renv + (ulong)(i + 2u) * env_sz, mpo_b + (ulong)(i + 1u) * mpo_site,\n"
    "                                       Aj, Renv + (ulong)(i + 1u) * env_sz, M, T1,\n"
    "                                       sa, sb, tid, sg);\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (tid == 0u && P.want_sw_e != 0u) sweep_e_out[(ulong)b * P.n_sweeps + sw] = last_energy;\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        if (!isfinite(last_energy)) flag_err(st, 1u);\n"
    "        energy_out[b] = last_energy;\n"
    "    }\n"
    "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device Runtime Shader Cache (MTLMathModeSafe, ARC-Safe Cleanup)
// ---------------------------------------------------------------------------

enum {
    PSO_ZERO_STATE = 0,
    PSO_COPY,
    PSO_ZERO,
    PSO_CHECK_FINITE,
    PSO_SUM_P1,
    PSO_SUM_P2,
    PSO_SUM_FIN,
    PSO_EXPECT_HALF,
    PSO_EXPECT_HALF64,
    PSO_EXPECT_JOIN,
    PSO_EXPECT_FULL,
    PSO_EXPECT_CPX,
    PSO_CANON,
    PSO_MPO_APPLY,
    PSO_TEBD_REAL,
    PSO_TEBD_CPX,
    PSO_TEBD_RED_DISC,
    PSO_NORM_REAL,
    PSO_NORM_CPX,
    PSO_HEFF_W12,
    PSO_HEFF_W12_CSR,
    PSO_HEFF_F32,
    PSO_HEFF_S1,
    PSO_HEFF_S2,
    PSO_HEFF_S3,
    PSO_HEFF_S3_CSR,
    PSO_DMRG,
    PSO_COUNT
};

static const char *const k_pso_names[PSO_COUNT] = {
    "tns_zero_state",
    "tns_copy_f32",
    "tns_zero_f32",
    "tns_check_finite_f32",
    "tns_sum_pass1_f32",
    "tns_sum_pass2_f32",
    "tns_sum_finalize_f32",
    "tns_expect_real_half_f32",
    "tns_expect_real_half64_f32",
    "tns_expect_real_join_f32",
    "tns_expect_real_full_f32",
    "tns_expect_cpx_f32",
    "tns_canon_f32",
    "tns_mpo_apply_f32",
    "tns_tebd_bond_real_f32",
    "tns_tebd_bond_cpx_f32",
    "tns_tebd_reduce_disc_f32",
    "tns_normalize_mps_real_f32",
    "tns_normalize_mps_cpx_f32",
    "tns_heff_w12_f32",
    "tns_heff_w12_csr_f32",
    "tns_heff_fused32_f32",
    "tns_heff_stage1_f32",
    "tns_heff_stage2_f32",
    "tns_heff_stage3_f32",
    "tns_heff_stage3_csr_f32",
    "tns_dmrg_sweep_f32",
};

typedef struct tns_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[PSO_COUNT];
} tns_gpu_cache;

static pthread_mutex_t g_tns_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static tns_gpu_cache *g_tns_caches[8];
static size_t g_tns_cache_count = 0u;

static void free_tns_cache(tns_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < PSO_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
    free(c);
}

static __attribute__((destructor)) void gpu_tns_cache_cleanup(void)
{
    pthread_mutex_lock(&g_tns_cache_lock);
    for (size_t i = 0u; i < g_tns_cache_count; i++) {
        free_tns_cache(g_tns_caches[i]);
        g_tns_caches[i] = NULL;
    }
    g_tns_cache_count = 0u;
    pthread_mutex_unlock(&g_tns_cache_lock);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "missing Metal function %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg && msz > 0u) {
        snprintf(msg, msz, "pipeline %s failed: %s", name.UTF8String,
                 err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static tns_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                         size_t msz)
{
    pthread_mutex_lock(&g_tns_cache_lock);
    for (size_t i = 0u; i < g_tns_cache_count; i++) {
        if (g_tns_caches[i] != NULL && g_tns_caches[i]->dev == dev) {
            tns_gpu_cache *hit = g_tns_caches[i];
            pthread_mutex_unlock(&g_tns_cache_lock);
            return hit;
        }
    }
    if (g_tns_cache_count >= 8u) {
        set_msg(msg, msz, "too many Metal devices for tensor network cache");
        pthread_mutex_unlock(&g_tns_cache_lock);
        return NULL;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSString *src = [NSString stringWithFormat:@"%@%@%@", tns_msl_part1(),
                                               tns_msl_part2(), tns_msl_part3()];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_tns_cache_lock);
        return NULL;
    }
    tns_gpu_cache *c = (tns_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for tensor network GPU cache");
        pthread_mutex_unlock(&g_tns_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    for (int i = 0; i < PSO_COUNT; i++) {
        c->pso[i] = make_pso(dev, lib, @(k_pso_names[i]), msg, msz);
        if (c->pso[i] == nil) {
            free_tns_cache(c);
            pthread_mutex_unlock(&g_tns_cache_lock);
            return NULL;
        }
    }
    g_tns_caches[g_tns_cache_count++] = c;
    pthread_mutex_unlock(&g_tns_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent-Gated Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

enum {
    SC_RED_MX = 0,
    SC_RED_SQ,
    SC_DUMMY,
    SC_WORK0,
    SC_WORK1,
    SC_WORK2,
    SC_PRIV_CNT
};

enum {
    SC_SH_STATE = 0,
    SC_SH_CNT
};

@interface BmTnsScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_PRIV_CNT];
    id<MTLBuffer> _sh[SC_SH_CNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmTnsScratch
@end

static int ensure_priv(BmTnsScratch *sc, id<MTLDevice> dev, int idx,
                       size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) return 1;
    sc->_priv[idx] = nil;
    sc->_priv[idx] = [dev newBufferWithLength:bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx] != nil;
}

static int ensure_sh(BmTnsScratch *sc, id<MTLDevice> dev, int idx, size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_sh[idx] != nil && sc->_sh[idx].length >= bytes) return 1;
    sc->_sh[idx] = nil;
    sc->_sh[idx] = [dev newBufferWithLength:bytes
                                    options:MTLResourceStorageModeShared];
    return sc->_sh[idx] != nil;
}

@interface BmTnsScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmTnsScratch *> *_slots;
}
- (BmTnsScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmTnsScratch *)sc;
@end

@implementation BmTnsScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:8u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmTnsScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmTnsScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmTnsScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmTnsScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmTnsScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle & Adaptive Shape-Key-Aware Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    TNS_OP_EXPECT = 0,
    TNS_OP_CANON = 1,
    TNS_OP_MPO_APPLY = 2,
    TNS_OP_TEBD = 3,
    TNS_OP_HEFF = 4,
    TNS_OP_DMRG = 5,
    TNS_OP_COUNT = 6
};

typedef struct tns_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    uint32_t gpu_wave_slow;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} tns_hetero_state;

struct bm_gpu_tns {
    bm_tns_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    tns_gpu_cache *cache;
    BmTnsScratch *sync_scratch;
    BmTnsScratchPool *encode_pool;
    float user_split_frac;
    tns_hetero_state hetero[TNS_OP_COUNT];
    float *hetero_stage;
    size_t hetero_stage_cap;
    pthread_mutex_t lock;
};

static pthread_mutex_t g_tns_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static tns_gpu_cache *lazy_cache_build(bm_gpu_tns *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    tns_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_tns_build_lock);
    if (c->cache == NULL) {
        tns_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    tns_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_tns_build_lock);
    return out;
}

static tns_gpu_cache *lazy_cache_get(const bm_gpu_tns *ctx_in)
{
    return lazy_cache_build((bm_gpu_tns *)ctx_in, NULL, 0u);
}

bm_status bm_gpu_tns_create(void *device, void *queue, bm_tns_mode mode,
                            bm_gpu_tns **out, char *message,
                            size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_tns_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "command queue device mismatch");
            return BM_ERR_ARG;
        }
        if (dev == nil) {
            dev = (q != nil) ? q.device : MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "Metal refused command queue");
            return BM_ERR_METAL;
        }

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmTnsScratch *sc = [[BmTnsScratch alloc] init];
        BmTnsScratchPool *pool = [[BmTnsScratchPool alloc] init];
        if (ev == nil || sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal scratch");
            return BM_ERR_METAL;
        }
        sc.doneEvent = [dev newSharedEvent];
        if (sc.doneEvent == nil) {
            set_msg(message, message_size, "failed to allocate scratch event");
            return BM_ERR_METAL;
        }
        bm_gpu_tns *ctx = (bm_gpu_tns *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->event = ev;
        ctx->sync_scratch = sc;
        ctx->encode_pool = pool;
        pthread_mutex_init(&ctx->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_TNS_CPU && mode != BM_TNS_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_tns_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_tns_free(bm_gpu_tns *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        free(ctx->hetero_stage);
        ctx->hetero_stage = NULL;
        ctx->hetero_stage_cap = 0u;
        ctx->encode_pool = nil;
        ctx->sync_scratch = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_tns_set_split(bm_gpu_tns *ctx, float gpu_frac)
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

static bm_status wait_event_spin(bm_gpu_tns *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + TNS_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_tns *eng,
                                        id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        const CFTimeInterval gs = cb.GPUStartTime;
        const CFTimeInterval ge = cb.GPUEndTime;
        *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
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

static inline bm_status state_to_status(const gpu_tns_state *s)
{
    if ((s->err & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((s->err & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline bm_status state_extract_stats(const gpu_tns_state *s,
                                            size_t count, double *rms_out,
                                            double *pk_out)
{
    const double sc = (double)s->nrm_scale;
    if (!isfinite(sc)) return BM_ERR_NONFINITE;
    if (count == 0u || sc == 0.0) {
        if (rms_out != NULL) *rms_out = 0.0;
        if (pk_out != NULL) *pk_out = 0.0;
        return BM_OK;
    }
    const double sum_s = (double)s->nrm_hi + (double)s->nrm_lo;
    const double pk_s = (double)s->nrm_pk;
    if (!isfinite(sum_s) || !isfinite(pk_s) || sum_s < 0.0 || pk_s < 0.0) {
        return BM_ERR_NONFINITE;
    }
    const double rms = sc * sqrt(sum_s / (double)count);
    const double pk = sc * sqrt(pk_s);
    if (!isfinite(rms) || !isfinite(pk)) return BM_ERR_NONFINITE;
    if (rms_out != NULL) *rms_out = rms;
    if (pk_out != NULL) *pk_out = pk;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * TNS_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = TNS_HETERO_RATE_WEIGHT * cur +
                (1.0 - TNS_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > TNS_HETERO_OH_CAP_NS) ns = TNS_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_tns *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    tns_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < TNS_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_tns *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    tns_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_wave_slow != 0u) {
        if (tr->recal != 0u) {
            tr->gpu_frac = TNS_HETERO_MIN_FRAC;
            return TNS_HETERO_MIN_FRAC;
        }
        tr->gpu_frac = 0.0;
        return 0.0;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0 && total_work > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) {
                tr->gpu_frac = TNS_HETERO_MIN_FRAC;
                return TNS_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < TNS_HETERO_MIN_FRAC) f = TNS_HETERO_MIN_FRAC;
        if (f > TNS_HETERO_MAX_FRAC) f = TNS_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= TNS_HETERO_HYSTERESIS) tr->gpu_frac = f;
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb, uint64_t wall,
                                      uint64_t gns, uint64_t cpu_ns)
{
    if (wall > cpu_ns + 5000ull && wall > gns) return wall - gns;
    if (cb.GPUStartTime > cb.kernelStartTime && cb.kernelStartTime > 0.0) {
        const double d = (cb.GPUStartTime - cb.kernelStartTime) * 1e9;
        if (d > 0.0 && d < (double)TNS_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 25000ull;
}

static void hetero_record(bm_gpu_tns *eng, int op, uint64_t key,
                          uint32_t gpu_items, double gpu_work, double cpu_work,
                          uint64_t gpu_ns, uint64_t cpu_ns, uint64_t launch_ns,
                          int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    tns_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
        const int one_tg_op =
            (op == TNS_OP_CANON || op == TNS_OP_MPO_APPLY || op == TNS_OP_DMRG);
        if (one_tg_op && gpu_items > 0u && gpu_items <= 20u && cpu_work > 0.0 &&
            cpu_ns > 0ull) {
            const double est_full_cpu =
                (double)cpu_ns * (gpu_work + cpu_work) / cpu_work;
            tr->gpu_wave_slow =
                ((double)(gpu_ns + launch_ns) >= est_full_cpu * 0.98) ? 1u : 0u;
        } else {
            tr->gpu_wave_slow = 0u;
        }
    }
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static void hetero_record_cpu_fallback(bm_gpu_tns *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return;
    tns_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static uint32_t tns_gpu_pcores(void)
{
    static uint32_t cached = 0u;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        int cores = 0;
        size_t sz = sizeof cores;
        if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
            cores <= 0) {
            sz = sizeof cores;
            if (sysctlbyname("hw.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
                cores <= 0) {
                cores = 8;
            }
        }
        cached = (uint32_t)cores;
    });
    return cached;
}

static uint32_t choose_hetero_gpu_items(const bm_gpu_tns *eng, uint32_t total,
                                        double frac, uint64_t step,
                                        uint32_t min_cpu)
{
    if (step == 0ull) step = 1ull;
    if (frac <= 0.0 || (uint64_t)total < step + (uint64_t)min_cpu) return 0u;
    uint64_t max_gpu = ((uint64_t)total - (uint64_t)min_cpu) / step * step;
    if (max_gpu < step) return 0u;
    uint64_t raw = (uint64_t)llround((double)total * frac);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > max_gpu) g = max_gpu;
    // Eliminate small spillover into an extra CPU wave (e.g. 11-13 items on 10 P-cores).
    if (eng == NULL || eng->user_split_frac <= 0.0f) {
        const uint64_t nt = (uint64_t)tns_gpu_pcores();
        const uint64_t cpu_b = (uint64_t)total - g;
        if (nt > 1ull && cpu_b > nt) {
            const uint64_t rem = cpu_b % nt;
            if (rem > 0ull && rem * 2ull <= nt) {
                const uint64_t bump = ((rem + step - 1ull) / step) * step;
                if (g + bump <= max_gpu && (uint64_t)total - (g + bump) >= nt) {
                    g += bump;
                }
            }
        }
    }
    return (uint32_t)g;
}

static bm_tns_mode resolve_sync_mode(bm_tns_mode req, int any_priv,
                                     uint32_t batch, uint64_t work,
                                     uint64_t min_gpu_work,
                                     uint64_t min_hetero_work)
{
    if (req == BM_TNS_GPU) return BM_TNS_GPU;
    if (req == BM_TNS_CPU) return BM_TNS_CPU;
    if (req == BM_TNS_HETERO) return BM_TNS_HETERO;
    // BM_TNS_AUTO: never shortcut private buffers to CPU!
    if (any_priv) return BM_TNS_GPU;
    if (batch >= 4u && work >= min_hetero_work) return BM_TNS_HETERO;
    if (work >= min_gpu_work) return BM_TNS_GPU;
    return BM_TNS_CPU;
}

// ---------------------------------------------------------------------------
// Internal Single-CB Encoding Helpers
// ---------------------------------------------------------------------------

static void enc_zero_state(id<MTLComputeCommandEncoder> enc, tns_gpu_cache *c,
                           id<MTLBuffer> st_buf)
{
    [enc setComputePipelineState:c->pso[PSO_ZERO_STATE]];
    [enc setBuffer:st_buf offset:0u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void enc_check_finite(id<MTLComputeCommandEncoder> enc, tns_gpu_cache *c,
                             id<MTLBuffer> buf, size_t off, uint64_t count,
                             id<MTLBuffer> st_buf)
{
    if (buf == nil || count == 0ull) return;
    uint32_t ntgs = (uint32_t)((count + 255ull) / 256ull);
    if (ntgs > 1024u) ntgs = 1024u;
    [enc setComputePipelineState:c->pso[PSO_CHECK_FINITE]];
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBuffer:st_buf offset:0u atIndex:1u];
    [enc setBytes:&count length:sizeof count atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_summary(id<MTLComputeCommandEncoder> enc, tns_gpu_cache *c,
                        BmTnsScratch *sc, id<MTLBuffer> data_buf,
                        size_t data_off, uint64_t elem_count, uint32_t cpx,
                        id<MTLBuffer> aux_buf, size_t aux_off,
                        uint32_t aux_mode, uint32_t aux_n, uint32_t aux_cpx,
                        id<MTLBuffer> sum_buf, size_t sum_off)
{
    const uint64_t nf = cpx ? 2ull * elem_count : elem_count;
    uint32_t ntgs = (uint32_t)((nf + TNS_RED_TG - 1ull) / TNS_RED_TG);
    if (ntgs < 1u) ntgs = 1u;
    if (ntgs > TNS_RED_MAX_TGS) ntgs = TNS_RED_MAX_TGS;
    const gpu_sum_params sp = {.count = elem_count,
                               .cpx = cpx,
                               .n_tgs = ntgs,
                               .has_summary = sum_buf != nil ? 1u : 0u,
                               .aux_mode = aux_mode,
                               .aux_n = aux_n,
                               .aux_cpx = aux_cpx};
    [enc setComputePipelineState:c->pso[PSO_SUM_P1]];
    [enc setBuffer:data_buf offset:data_off atIndex:0u];
    [enc setBuffer:sc->_priv[SC_RED_MX] offset:0u atIndex:1u];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:2u];
    [enc setBytes:&sp length:sizeof sp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TNS_RED_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[PSO_SUM_P2]];
    [enc setBuffer:data_buf offset:data_off atIndex:0u];
    [enc setBuffer:sc->_priv[SC_RED_MX] offset:0u atIndex:1u];
    [enc setBuffer:sc->_priv[SC_RED_SQ] offset:0u atIndex:2u];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:3u];
    [enc setBytes:&sp length:sizeof sp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TNS_RED_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[PSO_SUM_FIN]];
    [enc setBuffer:sc->_priv[SC_RED_SQ] offset:0u atIndex:0u];
    [enc setBuffer:(aux_buf != nil ? aux_buf : sc->_priv[SC_DUMMY])
            offset:(aux_buf != nil ? aux_off : 0u)
           atIndex:1u];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:2u];
    [enc setBuffer:(sum_buf != nil ? sum_buf : sc->_priv[SC_DUMMY])
            offset:(sum_buf != nil ? sum_off : 0u)
           atIndex:3u];
    [enc setBytes:&sp length:sizeof sp atIndex:4u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static int ensure_base_scratch(BmTnsScratch *sc, id<MTLDevice> dev)
{
    return ensure_priv(sc, dev, SC_RED_MX, TNS_RED_MAX_TGS * sizeof(float)) &&
           ensure_priv(sc, dev, SC_RED_SQ, TNS_RED_MAX_TGS * 16u) &&
           ensure_priv(sc, dev, SC_DUMMY, 64u) &&
           ensure_sh(sc, dev, SC_SH_STATE, sizeof(gpu_tns_state));
}

// ---------------------------------------------------------------------------
// Internal Single-CB Encoders (Shared by Public _encode and Sync APIs)
// ---------------------------------------------------------------------------

static bm_status encode_expect_impl(
    bm_gpu_tns *ctx, id<MTLCommandBuffer> cb, BmTnsScratch *sc,
    const bm_tns_expect_desc *desc, id<MTLBuffer> psi, size_t psi_off,
    id<MTLBuffer> phi, size_t phi_off, id<MTLBuffer> mpo, size_t mpo_off,
    id<MTLBuffer> op1, size_t op1_off, id<MTLBuffer> op2, size_t op2_off,
    id<MTLBuffer> ov_out, size_t ov_off, id<MTLBuffer> ex_out, size_t ex_off,
    id<MTLBuffer> var_out, size_t var_off, id<MTLBuffer> loc_out,
    size_t loc_off, id<MTLBuffer> corr_out, size_t corr_off,
    id<MTLBuffer> sum_buf, size_t sum_off, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    tns_gpu_cache *c = lazy_cache_get(ctx);
    const int cpx = (desc->flags & BM_TNS_FLAG_COMPLEX) != 0u;
    const size_t el = cpx ? 2u : 1u;
    const size_t c2 = (size_t)desc->chi * desc->chi;
    const size_t dw = (mpo != nil) ? (size_t)desc->dw : 1u;
    const int use_fast = !cpx && var_out == nil && loc_out == nil &&
                         corr_out == nil;

    if (check_pso_tg(c->pso[PSO_SUM_P1], TNS_RED_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_EXPECT_HALF], TNS_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_EXPECT_HALF64], TNS_HEFF_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_EXPECT_FULL], TNS_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_EXPECT_CPX], TNS_TG) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }

    size_t per_tg = 0u;
    if (use_fast) {
        per_tg = (2u * dw + dw * desc->d + 3u) * c2;
        const size_t w0_b = (size_t)(2u * desc->batch) * per_tg * sizeof(float);
        const size_t w1_b = (size_t)(2u * desc->batch) * c2 * sizeof(float);
        const size_t w2_b = (size_t)(2u * desc->batch) * dw * c2 * sizeof(float);
        if (!ensure_base_scratch(sc, ctx->dev) ||
            !ensure_priv(sc, ctx->dev, SC_WORK0, w0_b) ||
            !ensure_priv(sc, ctx->dev, SC_WORK1, w1_b) ||
            !ensure_priv(sc, ctx->dev, SC_WORK2, w2_b)) {
            return BM_ERR_MEMORY;
        }
    } else {
        size_t branch = 2u * c2;
        if (loc_out != nil || corr_out != nil) {
            const size_t need = (2u * ((size_t)desc->L + 1u) + 2u) * c2;
            if (need > branch) branch = need;
        }
        if (mpo != nil && (ex_out != nil || var_out != nil)) {
            const size_t need = (2u * dw + dw * desc->d) * c2;
            if (need > branch) branch = need;
        }
        if (var_out != nil && mpo != nil) {
            const size_t need = (2u * dw * dw + 2u * dw * dw * desc->d) * c2;
            if (need > branch) branch = need;
        }
        per_tg = (2u * c2 + branch) * el;
        const size_t w0_b = (size_t)desc->batch * per_tg * sizeof(float);
        if (!ensure_base_scratch(sc, ctx->dev) ||
            !ensure_priv(sc, ctx->dev, SC_WORK0, w0_b)) {
            return BM_ERR_MEMORY;
        }
    }

    const gpu_expect_params ep = {
        .batch = desc->batch,
        .L = desc->L,
        .d = desc->d,
        .chi = desc->chi,
        .dw = (uint32_t)dw,
        .corr_site_i = desc->corr_site_i,
        .flags = desc->flags,
        .has_phi = phi != nil ? 1u : 0u,
        .has_mpo = mpo != nil ? 1u : 0u,
        .has_op2 = op2 != nil ? 1u : 0u,
        .want_ov = ov_out != nil ? 1u : 0u,
        .want_ex = ex_out != nil ? 1u : 0u,
        .want_var = var_out != nil ? 1u : 0u,
        .want_loc = loc_out != nil ? 1u : 0u,
        .want_corr = corr_out != nil ? 1u : 0u,
        .mid_site = desc->L / 2u,
        .scratch_stride = (uint64_t)per_tg,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_state(enc, c, sc->_sh[SC_SH_STATE]);
    const uint64_t mps_f =
        (uint64_t)desc->batch * desc->L * desc->d * c2 * el;
    enc_check_finite(enc, c, psi, psi_off, mps_f, sc->_sh[SC_SH_STATE]);
    if (phi != nil) {
        enc_check_finite(enc, c, phi, phi_off, mps_f, sc->_sh[SC_SH_STATE]);
    }
    if (mpo != nil) {
        const uint64_t mpo_f =
            ((desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (uint64_t)desc->batch : 1ull) *
            desc->L * dw * dw * desc->d * desc->d * el;
        enc_check_finite(enc, c, mpo, mpo_off, mpo_f, sc->_sh[SC_SH_STATE]);
    }
    if (op1 != nil) {
        enc_check_finite(enc, c, op1, op1_off, (uint64_t)desc->d * desc->d * el,
                         sc->_sh[SC_SH_STATE]);
    }
    if (op2 != nil) {
        enc_check_finite(enc, c, op2, op2_off, (uint64_t)desc->d * desc->d * el,
                         sc->_sh[SC_SH_STATE]);
    }

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    if (use_fast) {
        const int use_h64 = (desc->chi > 32u) ? 1 : 0;
        [enc setComputePipelineState:c->pso[use_h64 ? PSO_EXPECT_HALF64
                                                    : PSO_EXPECT_HALF]];
        [enc setBuffer:psi offset:psi_off atIndex:0u];
        [enc setBuffer:(phi != nil ? phi : dum) offset:(phi != nil ? phi_off : 0u) atIndex:1u];
        [enc setBuffer:(mpo != nil ? mpo : dum) offset:(mpo != nil ? mpo_off : 0u) atIndex:2u];
        [enc setBuffer:sc->_priv[SC_WORK1] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[SC_WORK2] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:5u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:6u];
        [enc setBytes:&ep length:sizeof ep atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(2u * desc->batch, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(use_h64 ? TNS_HEFF_TG : TNS_TG,
                                              1u, 1u)];

        [enc setComputePipelineState:c->pso[PSO_EXPECT_JOIN]];
        [enc setBuffer:sc->_priv[SC_WORK1] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SC_WORK2] offset:0u atIndex:1u];
        [enc setBuffer:(ov_out != nil ? ov_out : dum) offset:(ov_out != nil ? ov_off : 0u) atIndex:2u];
        [enc setBuffer:(ex_out != nil ? ex_out : dum) offset:(ex_out != nil ? ex_off : 0u) atIndex:3u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:4u];
        [enc setBytes:&ep length:sizeof ep atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(desc->batch, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TNS_TG, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[cpx ? PSO_EXPECT_CPX : PSO_EXPECT_FULL]];
        [enc setBuffer:psi offset:psi_off atIndex:0u];
        [enc setBuffer:(phi != nil ? phi : dum) offset:(phi != nil ? phi_off : 0u) atIndex:1u];
        [enc setBuffer:(mpo != nil ? mpo : dum) offset:(mpo != nil ? mpo_off : 0u) atIndex:2u];
        [enc setBuffer:(op1 != nil ? op1 : dum) offset:(op1 != nil ? op1_off : 0u) atIndex:3u];
        [enc setBuffer:(op2 != nil ? op2 : dum) offset:(op2 != nil ? op2_off : 0u) atIndex:4u];
        [enc setBuffer:(ov_out != nil ? ov_out : dum) offset:(ov_out != nil ? ov_off : 0u) atIndex:5u];
        [enc setBuffer:(ex_out != nil ? ex_out : dum) offset:(ex_out != nil ? ex_off : 0u) atIndex:6u];
        [enc setBuffer:(var_out != nil ? var_out : dum) offset:(var_out != nil ? var_off : 0u) atIndex:7u];
        [enc setBuffer:(loc_out != nil ? loc_out : dum) offset:(loc_out != nil ? loc_off : 0u) atIndex:8u];
        [enc setBuffer:(corr_out != nil ? corr_out : dum) offset:(corr_out != nil ? corr_off : 0u) atIndex:9u];
        [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:10u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:11u];
        [enc setBytes:&ep length:sizeof ep atIndex:12u];
        [enc dispatchThreadgroups:MTLSizeMake(desc->batch, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TNS_TG, 1u, 1u)];
    }

    if (want_stats || sum_buf != nil) {
        id<MTLBuffer> pb = ex_out != nil ? ex_out
                           : ov_out != nil ? ov_out
                           : loc_out != nil ? loc_out
                           : corr_out != nil ? corr_out
                                             : var_out;
        const size_t po = ex_out != nil ? ex_off
                          : ov_out != nil ? ov_off
                          : loc_out != nil ? loc_off
                          : corr_out != nil ? corr_off
                                            : var_off;
        const uint64_t pcnt =
            (pb == ex_out || pb == ov_out || pb == var_out)
                ? (uint64_t)desc->batch
                : (uint64_t)desc->batch * desc->L;
        const uint32_t pcpx = (pb == var_out) ? 0u : (uint32_t)cpx;
        enc_summary(enc, c, sc, pb, po, pcnt, pcpx,
                    ex_out != nil ? ex_out : nil, ex_off,
                    ex_out != nil ? 1u : 0u, desc->batch, (uint32_t)cpx,
                    sum_buf, sum_off);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_canon_impl(
    bm_gpu_tns *ctx, id<MTLCommandBuffer> cb, BmTnsScratch *sc,
    const bm_tns_canon_desc *desc, id<MTLBuffer> psi_in, size_t psi_in_off,
    id<MTLBuffer> psi_out, size_t psi_out_off, id<MTLBuffer> ent_out,
    size_t ent_off, id<MTLBuffer> disc_out, size_t disc_off,
    id<MTLBuffer> norm_out, size_t norm_off, id<MTLBuffer> sum_buf,
    size_t sum_off, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    tns_gpu_cache *c = lazy_cache_get(ctx);
    if (check_pso_tg(c->pso[PSO_CANON], TNS_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_SUM_P1], TNS_RED_TG) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    const size_t ci = desc->chi_in, max_m = (size_t)desc->d * ci;
    const size_t per_tg =
        (size_t)desc->L * max_m * ci + 3u * max_m * ci + 3u * ci * ci;
    const size_t w0_b = (size_t)desc->batch * per_tg * sizeof(float);
    if (!ensure_base_scratch(sc, ctx->dev) ||
        !ensure_priv(sc, ctx->dev, SC_WORK0, w0_b)) {
        return BM_ERR_MEMORY;
    }

    const gpu_canon_params cp = {.batch = desc->batch,
                                 .L = desc->L,
                                 .d = desc->d,
                                 .chi_in = desc->chi_in,
                                 .chi_out = desc->chi_out,
                                 .cutoff = desc->cutoff,
                                 .flags = desc->flags,
                                 .want_ent = ent_out != nil ? 1u : 0u,
                                 .want_disc = disc_out != nil ? 1u : 0u,
                                 .want_norm = norm_out != nil ? 1u : 0u,
                                 .scratch_stride = (uint64_t)per_tg};

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_state(enc, c, sc->_sh[SC_SH_STATE]);
    enc_check_finite(enc, c, psi_in, psi_in_off,
                     (uint64_t)desc->batch * desc->L * desc->d * ci * ci,
                     sc->_sh[SC_SH_STATE]);

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    [enc setComputePipelineState:c->pso[PSO_CANON]];
    [enc setBuffer:psi_in offset:psi_in_off atIndex:0u];
    [enc setBuffer:psi_out offset:psi_out_off atIndex:1u];
    [enc setBuffer:(ent_out != nil ? ent_out : dum) offset:(ent_out != nil ? ent_off : 0u) atIndex:2u];
    [enc setBuffer:(disc_out != nil ? disc_out : dum) offset:(disc_out != nil ? disc_off : 0u) atIndex:3u];
    [enc setBuffer:(norm_out != nil ? norm_out : dum) offset:(norm_out != nil ? norm_off : 0u) atIndex:4u];
    [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:5u];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:6u];
    [enc setBytes:&cp length:sizeof cp atIndex:7u];
    [enc dispatchThreadgroups:MTLSizeMake(desc->batch, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TNS_TG, 1u, 1u)];

    if (want_stats || sum_buf != nil) {
        const uint64_t out_n =
            (uint64_t)desc->batch * desc->L * desc->d * desc->chi_out * desc->chi_out;
        enc_summary(enc, c, sc, psi_out, psi_out_off, out_n, 0u,
                    disc_out != nil ? disc_out : nil, disc_off,
                    disc_out != nil ? 2u : 0u, desc->batch, 0u, sum_buf,
                    sum_off);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_mpo_apply_impl(
    bm_gpu_tns *ctx, id<MTLCommandBuffer> cb, BmTnsScratch *sc,
    const bm_tns_mpo_apply_desc *desc, id<MTLBuffer> psi_in, size_t psi_in_off,
    id<MTLBuffer> mpo, size_t mpo_off, id<MTLBuffer> psi_out,
    size_t psi_out_off, id<MTLBuffer> disc_out, size_t disc_off,
    id<MTLBuffer> sum_buf, size_t sum_off, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    tns_gpu_cache *c = lazy_cache_get(ctx);
    if (check_pso_tg(c->pso[PSO_MPO_APPLY], TNS_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_SUM_P1], TNS_RED_TG) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    const size_t max_m = (size_t)desc->d * desc->chi_out;
    const size_t max_n = (size_t)desc->dw * desc->chi_in;
    const size_t max_k = max_m < max_n ? max_m : max_n;
    const size_t max_dim = max_m > max_n ? max_m : max_n;
    const size_t per_tg = (size_t)desc->chi_out * max_n +
                          (size_t)desc->chi_out * desc->dw * desc->d * desc->chi_in +
                          max_m * max_n + max_dim * max_k + 2u * max_k * max_k +
                          max_m * max_k + max_k * max_n;
    const size_t w0_b = (size_t)desc->batch * per_tg * sizeof(float);
    if (!ensure_base_scratch(sc, ctx->dev) ||
        !ensure_priv(sc, ctx->dev, SC_WORK0, w0_b)) {
        return BM_ERR_MEMORY;
    }

    const gpu_mpo_apply_params mp = {.batch = desc->batch,
                                     .L = desc->L,
                                     .d = desc->d,
                                     .chi_in = desc->chi_in,
                                     .chi_out = desc->chi_out,
                                     .dw = desc->dw,
                                     .cutoff = desc->cutoff,
                                     .flags = desc->flags,
                                     .want_disc = disc_out != nil ? 1u : 0u,
                                     .pad0 = 0u,
                                     .scratch_stride = (uint64_t)per_tg};

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_state(enc, c, sc->_sh[SC_SH_STATE]);
    enc_check_finite(
        enc, c, psi_in, psi_in_off,
        (uint64_t)desc->batch * desc->L * desc->d * desc->chi_in * desc->chi_in,
        sc->_sh[SC_SH_STATE]);
    const uint64_t mpo_f =
        ((desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (uint64_t)desc->batch : 1ull) *
        desc->L * desc->dw * desc->dw * desc->d * desc->d;
    enc_check_finite(enc, c, mpo, mpo_off, mpo_f, sc->_sh[SC_SH_STATE]);

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    [enc setComputePipelineState:c->pso[PSO_MPO_APPLY]];
    [enc setBuffer:psi_in offset:psi_in_off atIndex:0u];
    [enc setBuffer:mpo offset:mpo_off atIndex:1u];
    [enc setBuffer:psi_out offset:psi_out_off atIndex:2u];
    [enc setBuffer:(disc_out != nil ? disc_out : dum) offset:(disc_out != nil ? disc_off : 0u) atIndex:3u];
    [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:4u];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:5u];
    [enc setBytes:&mp length:sizeof mp atIndex:6u];
    [enc dispatchThreadgroups:MTLSizeMake(desc->batch, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TNS_TG, 1u, 1u)];

    if (want_stats || sum_buf != nil) {
        const uint64_t out_n = (uint64_t)desc->batch * desc->L * desc->d *
                               desc->chi_out * desc->chi_out;
        enc_summary(enc, c, sc, psi_out, psi_out_off, out_n, 0u,
                    disc_out != nil ? disc_out : nil, disc_off,
                    disc_out != nil ? 2u : 0u, desc->batch, 0u, sum_buf,
                    sum_off);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_tebd_impl(
    bm_gpu_tns *ctx, id<MTLCommandBuffer> cb, BmTnsScratch *sc,
    const bm_tns_tebd_desc *desc, id<MTLBuffer> psi_in, size_t psi_in_off,
    id<MTLBuffer> gf, size_t gf_off, id<MTLBuffer> gh, size_t gh_off,
    id<MTLBuffer> psi_out, size_t psi_out_off, id<MTLBuffer> disc_out,
    size_t disc_off, id<MTLBuffer> ent_out, size_t ent_off,
    id<MTLBuffer> sum_buf, size_t sum_off, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    tns_gpu_cache *c = lazy_cache_get(ctx);
    const int cpx = (desc->flags & BM_TNS_FLAG_COMPLEX) != 0u;
    if (check_pso_tg(c->pso[cpx ? PSO_TEBD_CPX : PSO_TEBD_REAL], TNS_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_SUM_P1], TNS_RED_TG) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    const size_t el = cpx ? 2u : 1u;
    const uint32_t n_even = desc->L / 2u;
    const uint32_t n_odd = (desc->L > 2u) ? ((desc->L - 1u) / 2u) : 0u;
    const uint32_t max_b = n_even > n_odd ? n_even : n_odd;
    const size_t max_d = (size_t)desc->d * desc->chi;
    const size_t per_tg = 6u * max_d * max_d * el;
    const size_t w0_b = (size_t)desc->batch * max_b * per_tg * sizeof(float);
    const size_t norm_b =
        (size_t)desc->batch * 3u * desc->chi * desc->chi * el * sizeof(float);
    const size_t w0_need = w0_b > norm_b ? w0_b : norm_b;
    const size_t disc_b = (size_t)desc->batch * (desc->L - 1u) * sizeof(float);
    if (!ensure_base_scratch(sc, ctx->dev) ||
        !ensure_priv(sc, ctx->dev, SC_WORK0, w0_need) ||
        !ensure_priv(sc, ctx->dev, SC_WORK1, disc_b)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_state(enc, c, sc->_sh[SC_SH_STATE]);
    const uint64_t mps_f =
        (uint64_t)desc->batch * desc->L * desc->d * desc->chi * desc->chi * el;
    const uint64_t g_f =
        ((desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (uint64_t)desc->batch : 1ull) *
        (desc->L - 1u) * desc->d * desc->d * desc->d * desc->d * el;
    enc_check_finite(enc, c, psi_in, psi_in_off, mps_f, sc->_sh[SC_SH_STATE]);
    enc_check_finite(enc, c, gf, gf_off, g_f, sc->_sh[SC_SH_STATE]);
    if (gh != nil) {
        enc_check_finite(enc, c, gh, gh_off, g_f, sc->_sh[SC_SH_STATE]);
    }

    // Copy psi_in -> psi_out
    {
        uint32_t ntgs = (uint32_t)((mps_f + 255ull) / 256ull);
        if (ntgs > 2048u) ntgs = 2048u;
        [enc setComputePipelineState:c->pso[PSO_COPY]];
        [enc setBuffer:psi_in offset:psi_in_off atIndex:0u];
        [enc setBuffer:psi_out offset:psi_out_off atIndex:1u];
        [enc setBytes:&mps_f length:sizeof mps_f atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    if (disc_out != nil) {
        const uint64_t bd_n = (uint64_t)desc->batch * (desc->L - 1u);
        uint32_t ntgs = (uint32_t)((bd_n + 255ull) / 256ull);
        if (ntgs < 1u) ntgs = 1u;
        [enc setComputePipelineState:c->pso[PSO_ZERO]];
        [enc setBuffer:sc->_priv[SC_WORK1] offset:0u atIndex:0u];
        [enc setBytes:&bd_n length:sizeof bd_n atIndex:1u];
        [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    id<MTLComputePipelineState> pso_b = c->pso[cpx ? PSO_TEBD_CPX : PSO_TEBD_REAL];
    void (^dispatch_layer)(id<MTLBuffer>, size_t, uint32_t, uint32_t, uint32_t) =
        ^(id<MTLBuffer> gbuf, size_t goff, uint32_t par, uint32_t nb, uint32_t sv_e) {
            if (nb == 0u) return;
            const gpu_tebd_params tp = {.batch = desc->batch,
                                        .L = desc->L,
                                        .d = desc->d,
                                        .chi = desc->chi,
                                        .cutoff = desc->cutoff,
                                        .flags = desc->flags,
                                        .parity = par,
                                        .n_bonds = nb,
                                        .save_ent = (sv_e && ent_out != nil) ? 1u : 0u,
                                        .save_disc = disc_out != nil ? 1u : 0u,
                                        .scratch_stride = (uint64_t)per_tg};
            [enc setComputePipelineState:pso_b];
            [enc setBuffer:psi_out offset:psi_out_off atIndex:0u];
            [enc setBuffer:gbuf offset:goff atIndex:1u];
            [enc setBuffer:sc->_priv[SC_WORK1] offset:0u atIndex:2u];
            [enc setBuffer:(ent_out != nil ? ent_out : dum) offset:(ent_out != nil ? ent_off : 0u) atIndex:3u];
            [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:4u];
            [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:5u];
            [enc setBytes:&tp length:sizeof tp atIndex:6u];
            [enc dispatchThreadgroups:MTLSizeMake(desc->batch * nb, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(TNS_TG, 1u, 1u)];
        };

    if (gh != nil) {
        dispatch_layer(gh, gh_off, 0u, n_even, 0u);
        for (uint32_t st = 0u; st < desc->n_steps; st++) {
            const uint32_t last = (st + 1u == desc->n_steps) ? 1u : 0u;
            dispatch_layer(gf, gf_off, 1u, n_odd, last);
            dispatch_layer(last ? gh : gf, last ? gh_off : gf_off, 0u, n_even,
                           last);
        }
    } else {
        for (uint32_t st = 0u; st < desc->n_steps; st++) {
            const uint32_t last = (st + 1u == desc->n_steps) ? 1u : 0u;
            dispatch_layer(gf, gf_off, 0u, n_even, last);
            dispatch_layer(gf, gf_off, 1u, n_odd, last);
        }
    }

    if (disc_out != nil) {
        const gpu_tebd_params tp = {.batch = desc->batch, .L = desc->L};
        uint32_t ntgs = (desc->batch + 63u) / 64u;
        [enc setComputePipelineState:c->pso[PSO_TEBD_RED_DISC]];
        [enc setBuffer:sc->_priv[SC_WORK1] offset:0u atIndex:0u];
        [enc setBuffer:disc_out offset:disc_off atIndex:1u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:2u];
        [enc setBytes:&tp length:sizeof tp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if ((desc->flags & (BM_TNS_FLAG_NORMALIZE | BM_TNS_FLAG_IMAG_TIME)) != 0u) {
        const gpu_tebd_params tp = {
            .batch = desc->batch, .L = desc->L, .d = desc->d, .chi = desc->chi};
        [enc setComputePipelineState:c->pso[cpx ? PSO_NORM_CPX : PSO_NORM_REAL]];
        [enc setBuffer:psi_out offset:psi_out_off atIndex:0u];
        [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:2u];
        [enc setBytes:&tp length:sizeof tp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(desc->batch, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(TNS_TG, 1u, 1u)];
    }

    if (want_stats || sum_buf != nil) {
        enc_summary(enc, c, sc, psi_out, psi_out_off, mps_f / el, (uint32_t)cpx,
                    disc_out != nil ? disc_out : nil, disc_off,
                    disc_out != nil ? 2u : 0u, desc->batch, 0u, sum_buf,
                    sum_off);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_heff_impl(
    bm_gpu_tns *ctx, id<MTLCommandBuffer> cb, BmTnsScratch *sc,
    const bm_tns_heff_desc *desc, id<MTLBuffer> L_env, size_t L_off,
    id<MTLBuffer> R_env, size_t R_off, id<MTLBuffer> W1, size_t W1_off,
    id<MTLBuffer> W2, size_t W2_off, id<MTLBuffer> th_in, size_t th_in_off,
    id<MTLBuffer> th_out, size_t th_out_off, id<MTLBuffer> sum_buf,
    size_t sum_off, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    tns_gpu_cache *c = lazy_cache_get(ctx);
    if (check_pso_tg(c->pso[PSO_HEFF_F32], TNS_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_HEFF_S1], TNS_HEFF_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_HEFF_S2], TNS_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_HEFF_S3], TNS_HEFF_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_HEFF_S3_CSR], TNS_HEFF_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_SUM_P1], TNS_RED_TG) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t p2 = desc->d * desc->d;
    const uint32_t K_w = desc->dw * p2;
    const uint32_t nb_w =
        (desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? desc->batch : 1u;
    const size_t c2 = (size_t)desc->chi * desc->chi;
    const uint64_t th_f = (uint64_t)desc->batch * p2 * c2;

    if (desc->chi <= 32u && p2 <= 4u && K_w <= 64u) {
        if (!ensure_base_scratch(sc, ctx->dev)) return BM_ERR_MEMORY;
        const gpu_heff_params hp = {.batch = desc->batch,
                                    .d = desc->d,
                                    .chi = desc->chi,
                                    .dw = desc->dw,
                                    .flags = desc->flags,
                                    .tiles_x = 1u,
                                    .tiles_y = 1u,
                                    .pad0 = 0u};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;

        enc_zero_state(enc, c, sc->_sh[SC_SH_STATE]);
        [enc setComputePipelineState:c->pso[PSO_HEFF_F32]];
        [enc setBuffer:L_env offset:L_off atIndex:0u];
        [enc setBuffer:R_env offset:R_off atIndex:1u];
        [enc setBuffer:W1 offset:W1_off atIndex:2u];
        [enc setBuffer:W2 offset:W2_off atIndex:3u];
        [enc setBuffer:th_in offset:th_in_off atIndex:4u];
        [enc setBuffer:th_out offset:th_out_off atIndex:5u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:6u];
        [enc setBytes:&hp length:sizeof hp atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(desc->batch, p2, 1u)
            threadsPerThreadgroup:MTLSizeMake(TNS_TG, 1u, 1u)];

        if (want_stats || sum_buf != nil) {
            enc_summary(enc, c, sc, th_out, th_out_off, th_f, 0u, nil, 0u, 0u,
                        0u, 0u, sum_buf, sum_off);
        }
        [enc endEncoding];
        return BM_OK;
    }

    const int use_csr = (K_w <= 64u) ? 1 : 0;
    const size_t t_b = (size_t)desc->batch * K_w * c2 * sizeof(float);
    const size_t w12_b =
        use_csr ? ((size_t)nb_w * (2u * K_w + 2u + 3u * (size_t)K_w * K_w) *
                   sizeof(uint32_t))
                : ((size_t)nb_w * K_w * K_w * sizeof(float));
    if (!ensure_base_scratch(sc, ctx->dev) ||
        !ensure_priv(sc, ctx->dev, SC_WORK0, t_b) ||
        !ensure_priv(sc, ctx->dev, SC_WORK1, w12_b) ||
        !ensure_priv(sc, ctx->dev, SC_WORK2, t_b)) {
        return BM_ERR_MEMORY;
    }

    const uint32_t tx64 = (desc->chi + 63u) / 64u;
    const gpu_heff_params hp = {.batch = desc->batch,
                                .d = desc->d,
                                .chi = desc->chi,
                                .dw = desc->dw,
                                .flags = desc->flags,
                                .tiles_x = tx64,
                                .tiles_y = tx64,
                                .pad0 = (uint32_t)use_csr};

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_state(enc, c, sc->_sh[SC_SH_STATE]);

    if (use_csr) {
        // Stage 0 (CSR): build sparse W12 CSR + dense W12 + is_sparse flag + validate W1/W2.
        [enc setComputePipelineState:c->pso[PSO_HEFF_W12_CSR]];
        [enc setBuffer:W1 offset:W1_off atIndex:0u];
        [enc setBuffer:W2 offset:W2_off atIndex:1u];
        [enc setBuffer:sc->_priv[SC_WORK1] offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:3u];
        [enc setBytes:&hp length:sizeof hp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(nb_w, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        // Stage 1 (64x64 bk=32, col_act skip): T1 = L * Theta.
        [enc setComputePipelineState:c->pso[PSO_HEFF_S1]];
        [enc setBuffer:L_env offset:L_off atIndex:0u];
        [enc setBuffer:th_in offset:th_in_off atIndex:1u];
        [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SC_WORK1] offset:0u atIndex:3u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:4u];
        [enc setBytes:&hp length:sizeof hp atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(tx64, tx64 * desc->dw * p2, desc->batch)
            threadsPerThreadgroup:MTLSizeMake(TNS_HEFF_TG, 1u, 1u)];

        // Stage 2 (instant no-op for sparse MPOs; 32x64 MMA T2 = W12 * T1 for dense MPOs).
        const uint32_t gx = (uint32_t)((c2 + 63u) / 64u);
        const uint32_t gy = (K_w + 31u) / 32u;
        [enc setComputePipelineState:c->pso[PSO_HEFF_S2]];
        [enc setBuffer:sc->_priv[SC_DUMMY] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SC_WORK2] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SC_WORK1] offset:0u atIndex:3u];
        [enc setBytes:&hp length:sizeof hp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, desc->batch)
            threadsPerThreadgroup:MTLSizeMake(TNS_TG, 1u, 1u)];

        // Stage 3 (adaptive): SRAM-cached CSR for sparse MPOs, direct T2 read for dense MPOs.
        [enc setComputePipelineState:c->pso[PSO_HEFF_S3_CSR]];
        [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SC_WORK2] offset:0u atIndex:1u];
        [enc setBuffer:R_env offset:R_off atIndex:2u];
        [enc setBuffer:sc->_priv[SC_WORK1] offset:0u atIndex:3u];
        [enc setBuffer:th_out offset:th_out_off atIndex:4u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:5u];
        [enc setBytes:&hp length:sizeof hp atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(tx64, tx64 * p2, desc->batch)
            threadsPerThreadgroup:MTLSizeMake(TNS_HEFF_TG, 1u, 1u)];
    } else {
        // Dense 3-stage path for K_w > 64
        const uint64_t total_w = (uint64_t)nb_w * K_w * K_w;
        const uint32_t tgs = (uint32_t)((total_w + 63ull) / 64ull);
        [enc setComputePipelineState:c->pso[PSO_HEFF_W12]];
        [enc setBuffer:W1 offset:W1_off atIndex:0u];
        [enc setBuffer:W2 offset:W2_off atIndex:1u];
        [enc setBuffer:sc->_priv[SC_WORK1] offset:0u atIndex:2u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:3u];
        [enc setBytes:&hp length:sizeof hp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        [enc setComputePipelineState:c->pso[PSO_HEFF_S1]];
        [enc setBuffer:L_env offset:L_off atIndex:0u];
        [enc setBuffer:th_in offset:th_in_off atIndex:1u];
        [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SC_DUMMY] offset:0u atIndex:3u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:4u];
        [enc setBytes:&hp length:sizeof hp atIndex:5u];
        [enc dispatchThreadgroups:MTLSizeMake(tx64, tx64 * desc->dw * p2, desc->batch)
            threadsPerThreadgroup:MTLSizeMake(TNS_HEFF_TG, 1u, 1u)];

        const uint32_t gx = (uint32_t)((c2 + 63u) / 64u);
        const uint32_t gy = (K_w + 31u) / 32u;
        [enc setComputePipelineState:c->pso[PSO_HEFF_S2]];
        [enc setBuffer:sc->_priv[SC_WORK1] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[SC_WORK2] offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[SC_DUMMY] offset:0u atIndex:3u];
        [enc setBytes:&hp length:sizeof hp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, desc->batch)
            threadsPerThreadgroup:MTLSizeMake(TNS_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[PSO_HEFF_S3]];
        [enc setBuffer:sc->_priv[SC_WORK2] offset:0u atIndex:0u];
        [enc setBuffer:R_env offset:R_off atIndex:1u];
        [enc setBuffer:th_out offset:th_out_off atIndex:2u];
        [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:3u];
        [enc setBytes:&hp length:sizeof hp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(tx64, tx64 * p2, desc->batch)
            threadsPerThreadgroup:MTLSizeMake(TNS_HEFF_TG, 1u, 1u)];
    }

    if (want_stats || sum_buf != nil) {
        enc_summary(enc, c, sc, th_out, th_out_off, th_f, 0u, nil, 0u, 0u, 0u,
                    0u, sum_buf, sum_off);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_dmrg_impl(
    bm_gpu_tns *ctx, id<MTLCommandBuffer> cb, BmTnsScratch *sc,
    const bm_tns_dmrg_desc *desc, id<MTLBuffer> psi_in, size_t psi_in_off,
    id<MTLBuffer> mpo, size_t mpo_off, id<MTLBuffer> psi_out,
    size_t psi_out_off, id<MTLBuffer> energy_out, size_t energy_off,
    id<MTLBuffer> sw_e_out, size_t sw_e_off, id<MTLBuffer> ent_out,
    size_t ent_off, id<MTLBuffer> sum_buf, size_t sum_off, int want_stats)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    tns_gpu_cache *c = lazy_cache_get(ctx);
    if (check_pso_tg(c->pso[PSO_DMRG], TNS_TG) != BM_OK ||
        check_pso_tg(c->pso[PSO_SUM_P1], TNS_RED_TG) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t lanc_k = desc->lanczos_iters ? desc->lanczos_iters
                                                : BM_TNS_DEFAULT_LANCZOS;
    const size_t c2 = (size_t)desc->chi * desc->chi;
    const size_t env_sz = (size_t)desc->dw * c2;
    const size_t th_sz = (size_t)desc->d * desc->d * c2;
    const size_t max_d = (size_t)desc->d * desc->chi;
    const size_t per_tg = 2u * ((size_t)desc->L + 1u) * env_sz +
                          ((size_t)lanc_k + 2u) * th_sz +
                          2u * (size_t)desc->dw * th_sz + 4u * max_d * max_d;
    const size_t w0_b = (size_t)desc->batch * per_tg * sizeof(float);
    if (!ensure_base_scratch(sc, ctx->dev) ||
        !ensure_priv(sc, ctx->dev, SC_WORK0, w0_b)) {
        return BM_ERR_MEMORY;
    }

    const gpu_dmrg_params dp = {.batch = desc->batch,
                                .L = desc->L,
                                .d = desc->d,
                                .chi = desc->chi,
                                .dw = desc->dw,
                                .n_sweeps = desc->n_sweeps,
                                .lanczos_iters = lanc_k,
                                .cutoff = desc->cutoff,
                                .flags = desc->flags,
                                .want_sw_e = sw_e_out != nil ? 1u : 0u,
                                .want_ent = ent_out != nil ? 1u : 0u,
                                .pad0 = 0u,
                                .scratch_stride = (uint64_t)per_tg};

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_state(enc, c, sc->_sh[SC_SH_STATE]);
    const uint64_t mps_f = (uint64_t)desc->batch * desc->L * desc->d * c2;
    const uint64_t mpo_f =
        ((desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (uint64_t)desc->batch : 1ull) *
        desc->L * desc->dw * desc->dw * desc->d * desc->d;
    enc_check_finite(enc, c, psi_in, psi_in_off, mps_f, sc->_sh[SC_SH_STATE]);
    enc_check_finite(enc, c, mpo, mpo_off, mpo_f, sc->_sh[SC_SH_STATE]);

    id<MTLBuffer> dum = sc->_priv[SC_DUMMY];
    [enc setComputePipelineState:c->pso[PSO_DMRG]];
    [enc setBuffer:psi_in offset:psi_in_off atIndex:0u];
    [enc setBuffer:mpo offset:mpo_off atIndex:1u];
    [enc setBuffer:psi_out offset:psi_out_off atIndex:2u];
    [enc setBuffer:energy_out offset:energy_off atIndex:3u];
    [enc setBuffer:(sw_e_out != nil ? sw_e_out : dum) offset:(sw_e_out != nil ? sw_e_off : 0u) atIndex:4u];
    [enc setBuffer:(ent_out != nil ? ent_out : dum) offset:(ent_out != nil ? ent_off : 0u) atIndex:5u];
    [enc setBuffer:sc->_priv[SC_WORK0] offset:0u atIndex:6u];
    [enc setBuffer:sc->_sh[SC_SH_STATE] offset:0u atIndex:7u];
    [enc setBytes:&dp length:sizeof dp atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake(desc->batch, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(TNS_TG, 1u, 1u)];

    if (want_stats || sum_buf != nil) {
        enc_summary(enc, c, sc, psi_out, psi_out_off, mps_f, 0u, energy_out,
                    energy_off, 1u, desc->batch, 0u, sum_buf, sum_off);
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB Metal Encoders (Zero Completion Handlers)
// ---------------------------------------------------------------------------

static void finish_encode_scratch(bm_gpu_tns *ctx, id<MTLCommandBuffer> cb,
                                  BmTnsScratch *sc, bm_status st)
{
    if (st == BM_OK) {
        const uint64_t sig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        sc.doneSig = sig;
    }
    [ctx->encode_pool recycle:sc];
}

static bm_status check_cb_ctx(bm_gpu_tns *ctx, void *cb_ptr,
                              id<MTLCommandBuffer> *out_cb)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    if (cb == nil || cb.device != ctx->dev) return BM_ERR_ARG;
    *out_cb = cb;
    return BM_OK;
}

bm_status bm_gpu_tns_expect_f32_encode(
    bm_gpu_tns *ctx, void *cb_ptr, const bm_tns_expect_desc *desc,
    void *psi_buf, size_t psi_off, void *phi_buf, size_t phi_off, void *mpo_buf,
    size_t mpo_off, void *op1_buf, size_t op1_off, void *op2_buf,
    size_t op2_off, void *overlap_out_buf, size_t overlap_out_off,
    void *expect_out_buf, size_t expect_out_off, void *var_out_buf,
    size_t var_out_off, void *local_out_buf, size_t local_out_off,
    void *corr_out_buf, size_t corr_out_off, void *summary_buf,
    size_t summary_off, const bm_tns_params *params)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        bm_status st = check_cb_ctx(ctx, cb_ptr, &cb);
        if (st != BM_OK) return st;
        st = bm_tns_expect_desc_check(desc);
        if (st != BM_OK) return st;
        st = bm_tns_params_check(params);
        if (st != BM_OK) return st;

        id<MTLBuffer> psi = (__bridge id<MTLBuffer>)psi_buf;
        id<MTLBuffer> phi = (__bridge id<MTLBuffer>)phi_buf;
        id<MTLBuffer> mpo = (__bridge id<MTLBuffer>)mpo_buf;
        id<MTLBuffer> op1 = (__bridge id<MTLBuffer>)op1_buf;
        id<MTLBuffer> op2 = (__bridge id<MTLBuffer>)op2_buf;
        id<MTLBuffer> ov = (__bridge id<MTLBuffer>)overlap_out_buf;
        id<MTLBuffer> ex = (__bridge id<MTLBuffer>)expect_out_buf;
        id<MTLBuffer> vr = (__bridge id<MTLBuffer>)var_out_buf;
        id<MTLBuffer> lc = (__bridge id<MTLBuffer>)local_out_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)corr_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        if (psi == nil) return BM_ERR_ARG;
        if (ov == nil && ex == nil && vr == nil && lc == nil && cr == nil) {
            return BM_ERR_ARG;
        }
        if ((ex != nil || vr != nil) && (mpo == nil || desc->dw == 0u)) {
            return BM_ERR_ARG;
        }
        if (mpo != nil && desc->dw == 0u) return BM_ERR_ARG;
        if (vr != nil && phi != nil) return BM_ERR_ARG;
        if ((lc != nil || cr != nil) && op1 == nil) return BM_ERR_ARG;

        const size_t el = (desc->flags & BM_TNS_FLAG_COMPLEX) ? 8u : 4u;
        const size_t mps_b =
            (size_t)desc->batch * desc->L * desc->d * desc->chi * desc->chi * el;
        const size_t nb_w =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u;
        const size_t mpo_b =
            (mpo != nil)
                ? nb_w * desc->L * desc->dw * desc->dw * desc->d * desc->d * el
                : 0u;
        const size_t op_b = (size_t)desc->d * desc->d * el;
        const size_t b_el = (size_t)desc->batch * el;
        const size_t b_r = (size_t)desc->batch * 4u;
        const size_t bl_el = (size_t)desc->batch * desc->L * el;

        if (!check_range4(psi, psi_off, mps_b)) return BM_ERR_ARG;
        if (phi != nil && !check_range4(phi, phi_off, mps_b)) return BM_ERR_ARG;
        if (mpo != nil && !check_range4(mpo, mpo_off, mpo_b)) return BM_ERR_ARG;
        if (op1 != nil && !check_range4(op1, op1_off, op_b)) return BM_ERR_ARG;
        if (op2 != nil && !check_range4(op2, op2_off, op_b)) return BM_ERR_ARG;
        if (ov != nil && !check_range4(ov, overlap_out_off, b_el)) return BM_ERR_ARG;
        if (ex != nil && !check_range4(ex, expect_out_off, b_el)) return BM_ERR_ARG;
        if (vr != nil && !check_range4(vr, var_out_off, b_r)) return BM_ERR_ARG;
        if (lc != nil && !check_range4(lc, local_out_off, bl_el)) return BM_ERR_ARG;
        if (cr != nil && !check_range4(cr, corr_out_off, bl_el)) return BM_ERR_ARG;
        if (sm != nil && !check_range4(sm, summary_off, 16u)) return BM_ERR_ARG;

        const tns_mtl_range outs[6] = {
            {ov, overlap_out_off, ov != nil ? b_el : 0u},
            {ex, expect_out_off, ex != nil ? b_el : 0u},
            {vr, var_out_off, vr != nil ? b_r : 0u},
            {lc, local_out_off, lc != nil ? bl_el : 0u},
            {cr, corr_out_off, cr != nil ? bl_el : 0u},
            {sm, summary_off, sm != nil ? 16u : 0u}};
        const tns_mtl_range ins[5] = {
            {psi, psi_off, mps_b},
            {phi, phi_off, phi != nil ? mps_b : 0u},
            {mpo, mpo_off, mpo_b},
            {op1, op1_off, op1 != nil ? op_b : 0u},
            {op2, op2_off, op2 != nil ? op_b : 0u}};
        if (check_mtl_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;

        BmTnsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_expect_impl(ctx, cb, sc, desc, psi, psi_off, phi, phi_off,
                                mpo, mpo_off, op1, op1_off, op2, op2_off, ov,
                                overlap_out_off, ex, expect_out_off, vr,
                                var_out_off, lc, local_out_off, cr,
                                corr_out_off, sm, summary_off, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_tns_canonicalize_f32_encode(
    bm_gpu_tns *ctx, void *cb_ptr, const bm_tns_canon_desc *desc,
    void *psi_in_buf, size_t psi_in_off, void *psi_out_buf, size_t psi_out_off,
    void *entropy_out_buf, size_t entropy_out_off, void *disc_weight_out_buf,
    size_t disc_weight_out_off, void *norm_out_buf, size_t norm_out_off,
    void *summary_buf, size_t summary_off, const bm_tns_params *params)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        bm_status st = check_cb_ctx(ctx, cb_ptr, &cb);
        if (st != BM_OK) return st;
        st = bm_tns_canon_desc_check(desc);
        if (st != BM_OK) return st;
        st = bm_tns_params_check(params);
        if (st != BM_OK) return st;

        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> ent = (__bridge id<MTLBuffer>)entropy_out_buf;
        id<MTLBuffer> dsc = (__bridge id<MTLBuffer>)disc_weight_out_buf;
        id<MTLBuffer> nrm = (__bridge id<MTLBuffer>)norm_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t in_b = (size_t)desc->batch * desc->L * desc->d *
                            desc->chi_in * desc->chi_in * 4u;
        const size_t out_b = (size_t)desc->batch * desc->L * desc->d *
                             desc->chi_out * desc->chi_out * 4u;
        const size_t ent_b = (size_t)desc->batch * (desc->L - 1u) * 4u;
        const size_t b_r = (size_t)desc->batch * 4u;

        if (!check_range4(pin, psi_in_off, in_b) ||
            !check_range4(pout, psi_out_off, out_b)) {
            return BM_ERR_ARG;
        }
        if (ent != nil && !check_range4(ent, entropy_out_off, ent_b)) {
            return BM_ERR_ARG;
        }
        if (dsc != nil && !check_range4(dsc, disc_weight_out_off, b_r)) {
            return BM_ERR_ARG;
        }
        if (nrm != nil && !check_range4(nrm, norm_out_off, b_r)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range4(sm, summary_off, 16u)) {
            return BM_ERR_ARG;
        }

        const tns_mtl_range outs[5] = {
            {pout, psi_out_off, out_b},
            {ent, entropy_out_off, ent != nil ? ent_b : 0u},
            {dsc, disc_weight_out_off, dsc != nil ? b_r : 0u},
            {nrm, norm_out_off, nrm != nil ? b_r : 0u},
            {sm, summary_off, sm != nil ? 16u : 0u}};
        const tns_mtl_range ins[1] = {{pin, psi_in_off, in_b}};
        if (check_mtl_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;

        BmTnsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_canon_impl(ctx, cb, sc, desc, pin, psi_in_off, pout,
                               psi_out_off, ent, entropy_out_off, dsc,
                               disc_weight_out_off, nrm, norm_out_off, sm,
                               summary_off, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_tns_mpo_apply_f32_encode(
    bm_gpu_tns *ctx, void *cb_ptr, const bm_tns_mpo_apply_desc *desc,
    void *psi_in_buf, size_t psi_in_off, void *mpo_buf, size_t mpo_off,
    void *psi_out_buf, size_t psi_out_off, void *disc_weight_out_buf,
    size_t disc_weight_out_off, void *summary_buf, size_t summary_off,
    const bm_tns_params *params)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        bm_status st = check_cb_ctx(ctx, cb_ptr, &cb);
        if (st != BM_OK) return st;
        st = bm_tns_mpo_apply_desc_check(desc);
        if (st != BM_OK) return st;
        st = bm_tns_params_check(params);
        if (st != BM_OK) return st;

        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> mpo = (__bridge id<MTLBuffer>)mpo_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> dsc = (__bridge id<MTLBuffer>)disc_weight_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t in_b = (size_t)desc->batch * desc->L * desc->d *
                            desc->chi_in * desc->chi_in * 4u;
        const size_t nb_w =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u;
        const size_t mpo_b =
            nb_w * desc->L * desc->dw * desc->dw * desc->d * desc->d * 4u;
        const size_t out_b = (size_t)desc->batch * desc->L * desc->d *
                             desc->chi_out * desc->chi_out * 4u;
        const size_t b_r = (size_t)desc->batch * 4u;

        if (!check_range4(pin, psi_in_off, in_b) ||
            !check_range4(mpo, mpo_off, mpo_b) ||
            !check_range4(pout, psi_out_off, out_b)) {
            return BM_ERR_ARG;
        }
        if (dsc != nil && !check_range4(dsc, disc_weight_out_off, b_r)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range4(sm, summary_off, 16u)) {
            return BM_ERR_ARG;
        }

        const tns_mtl_range outs[3] = {
            {pout, psi_out_off, out_b},
            {dsc, disc_weight_out_off, dsc != nil ? b_r : 0u},
            {sm, summary_off, sm != nil ? 16u : 0u}};
        const tns_mtl_range ins[2] = {{pin, psi_in_off, in_b},
                                      {mpo, mpo_off, mpo_b}};
        if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

        BmTnsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_mpo_apply_impl(ctx, cb, sc, desc, pin, psi_in_off, mpo,
                                   mpo_off, pout, psi_out_off, dsc,
                                   disc_weight_out_off, sm, summary_off, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_tns_tebd_f32_encode(
    bm_gpu_tns *ctx, void *cb_ptr, const bm_tns_tebd_desc *desc,
    void *psi_in_buf, size_t psi_in_off, void *gates_full_buf,
    size_t gates_full_off, void *gates_half_buf, size_t gates_half_off,
    void *psi_out_buf, size_t psi_out_off, void *disc_weight_out_buf,
    size_t disc_weight_out_off, void *entropy_out_buf, size_t entropy_out_off,
    void *summary_buf, size_t summary_off, const bm_tns_params *params)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        bm_status st = check_cb_ctx(ctx, cb_ptr, &cb);
        if (st != BM_OK) return st;
        st = bm_tns_tebd_desc_check(desc);
        if (st != BM_OK) return st;
        st = bm_tns_params_check(params);
        if (st != BM_OK) return st;

        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> gf = (__bridge id<MTLBuffer>)gates_full_buf;
        id<MTLBuffer> gh = (__bridge id<MTLBuffer>)gates_half_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> dsc = (__bridge id<MTLBuffer>)disc_weight_out_buf;
        id<MTLBuffer> ent = (__bridge id<MTLBuffer>)entropy_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t el = (desc->flags & BM_TNS_FLAG_COMPLEX) ? 8u : 4u;
        const size_t mps_b =
            (size_t)desc->batch * desc->L * desc->d * desc->chi * desc->chi * el;
        const size_t nb_w =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u;
        const size_t g_b = nb_w * (desc->L - 1u) * desc->d * desc->d * desc->d *
                           desc->d * el;
        const size_t b_r = (size_t)desc->batch * 4u;
        const size_t ent_b = (size_t)desc->batch * (desc->L - 1u) * 4u;

        if (!check_range4(pin, psi_in_off, mps_b) ||
            !check_range4(gf, gates_full_off, g_b) ||
            !check_range4(pout, psi_out_off, mps_b)) {
            return BM_ERR_ARG;
        }
        if (gh != nil && !check_range4(gh, gates_half_off, g_b)) {
            return BM_ERR_ARG;
        }
        if (dsc != nil && !check_range4(dsc, disc_weight_out_off, b_r)) {
            return BM_ERR_ARG;
        }
        if (ent != nil && !check_range4(ent, entropy_out_off, ent_b)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range4(sm, summary_off, 16u)) {
            return BM_ERR_ARG;
        }

        const tns_mtl_range outs[4] = {
            {pout, psi_out_off, mps_b},
            {dsc, disc_weight_out_off, dsc != nil ? b_r : 0u},
            {ent, entropy_out_off, ent != nil ? ent_b : 0u},
            {sm, summary_off, sm != nil ? 16u : 0u}};
        const tns_mtl_range ins[3] = {{pin, psi_in_off, mps_b},
                                      {gf, gates_full_off, g_b},
                                      {gh, gates_half_off, gh != nil ? g_b : 0u}};
        if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

        BmTnsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_tebd_impl(ctx, cb, sc, desc, pin, psi_in_off, gf,
                              gates_full_off, gh, gates_half_off, pout,
                              psi_out_off, dsc, disc_weight_out_off, ent,
                              entropy_out_off, sm, summary_off, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_tns_heff_matvec_f32_encode(
    bm_gpu_tns *ctx, void *cb_ptr, const bm_tns_heff_desc *desc,
    void *L_env_buf, size_t L_env_off, void *R_env_buf, size_t R_env_off,
    void *W1_buf, size_t W1_off, void *W2_buf, size_t W2_off,
    void *theta_in_buf, size_t theta_in_off, void *theta_out_buf,
    size_t theta_out_off, void *summary_buf, size_t summary_off,
    const bm_tns_params *params)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        bm_status st = check_cb_ctx(ctx, cb_ptr, &cb);
        if (st != BM_OK) return st;
        st = bm_tns_heff_desc_check(desc);
        if (st != BM_OK) return st;
        st = bm_tns_params_check(params);
        if (st != BM_OK) return st;

        id<MTLBuffer> Le = (__bridge id<MTLBuffer>)L_env_buf;
        id<MTLBuffer> Re = (__bridge id<MTLBuffer>)R_env_buf;
        id<MTLBuffer> w1 = (__bridge id<MTLBuffer>)W1_buf;
        id<MTLBuffer> w2 = (__bridge id<MTLBuffer>)W2_buf;
        id<MTLBuffer> ti = (__bridge id<MTLBuffer>)theta_in_buf;
        id<MTLBuffer> to = (__bridge id<MTLBuffer>)theta_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t env_b =
            (size_t)desc->batch * desc->dw * desc->chi * desc->chi * 4u;
        const size_t nb_w =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u;
        const size_t w_b = nb_w * desc->dw * desc->dw * desc->d * desc->d * 4u;
        const size_t th_b =
            (size_t)desc->batch * desc->d * desc->d * desc->chi * desc->chi * 4u;

        if (!check_range4(Le, L_env_off, env_b) ||
            !check_range4(Re, R_env_off, env_b) ||
            !check_range4(w1, W1_off, w_b) || !check_range4(w2, W2_off, w_b) ||
            !check_range4(ti, theta_in_off, th_b) ||
            !check_range4(to, theta_out_off, th_b)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range4(sm, summary_off, 16u)) {
            return BM_ERR_ARG;
        }

        const tns_mtl_range outs[2] = {{to, theta_out_off, th_b},
                                       {sm, summary_off, sm != nil ? 16u : 0u}};
        const tns_mtl_range ins[5] = {{Le, L_env_off, env_b},
                                      {Re, R_env_off, env_b},
                                      {w1, W1_off, w_b},
                                      {w2, W2_off, w_b},
                                      {ti, theta_in_off, th_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 5u)) return BM_ERR_ARG;

        BmTnsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_heff_impl(ctx, cb, sc, desc, Le, L_env_off, Re, R_env_off,
                              w1, W1_off, w2, W2_off, ti, theta_in_off, to,
                              theta_out_off, sm, summary_off, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_tns_dmrg_sweep_f32_encode(
    bm_gpu_tns *ctx, void *cb_ptr, const bm_tns_dmrg_desc *desc,
    void *psi_in_buf, size_t psi_in_off, void *mpo_buf, size_t mpo_off,
    void *psi_out_buf, size_t psi_out_off, void *energy_out_buf,
    size_t energy_out_off, void *sweep_energies_out_buf,
    size_t sweep_energies_out_off, void *entropy_out_buf,
    size_t entropy_out_off, void *summary_buf, size_t summary_off,
    const bm_tns_params *params)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        bm_status st = check_cb_ctx(ctx, cb_ptr, &cb);
        if (st != BM_OK) return st;
        st = bm_tns_dmrg_desc_check(desc);
        if (st != BM_OK) return st;
        st = bm_tns_params_check(params);
        if (st != BM_OK) return st;

        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> mpo = (__bridge id<MTLBuffer>)mpo_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> eout = (__bridge id<MTLBuffer>)energy_out_buf;
        id<MTLBuffer> swe = (__bridge id<MTLBuffer>)sweep_energies_out_buf;
        id<MTLBuffer> ent = (__bridge id<MTLBuffer>)entropy_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t mps_b =
            (size_t)desc->batch * desc->L * desc->d * desc->chi * desc->chi * 4u;
        const size_t nb_w =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u;
        const size_t mpo_b =
            nb_w * desc->L * desc->dw * desc->dw * desc->d * desc->d * 4u;
        const size_t e_b = (size_t)desc->batch * 4u;
        const size_t sw_b = (size_t)desc->batch * desc->n_sweeps * 4u;
        const size_t ent_b = (size_t)desc->batch * (desc->L - 1u) * 4u;

        if (!check_range4(pin, psi_in_off, mps_b) ||
            !check_range4(mpo, mpo_off, mpo_b) ||
            !check_range4(pout, psi_out_off, mps_b) ||
            !check_range4(eout, energy_out_off, e_b)) {
            return BM_ERR_ARG;
        }
        if (swe != nil && !check_range4(swe, sweep_energies_out_off, sw_b)) {
            return BM_ERR_ARG;
        }
        if (ent != nil && !check_range4(ent, entropy_out_off, ent_b)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range4(sm, summary_off, 16u)) {
            return BM_ERR_ARG;
        }

        const tns_mtl_range outs[5] = {
            {pout, psi_out_off, mps_b},
            {eout, energy_out_off, e_b},
            {swe, sweep_energies_out_off, swe != nil ? sw_b : 0u},
            {ent, entropy_out_off, ent != nil ? ent_b : 0u},
            {sm, summary_off, sm != nil ? 16u : 0u}};
        const tns_mtl_range ins[2] = {{pin, psi_in_off, mps_b},
                                      {mpo, mpo_off, mpo_b}};
        if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

        BmTnsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = encode_dmrg_impl(ctx, cb, sc, desc, pin, psi_in_off, mpo, mpo_off,
                              pout, psi_out_off, eout, energy_out_off, swe,
                              sweep_energies_out_off, ent, entropy_out_off, sm,
                              summary_off, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous GPU / CPU / HETERO / AUTO Engine
// ---------------------------------------------------------------------------

static float *ensure_hetero_stage(bm_gpu_tns *ctx, size_t n_floats)
{
    if (n_floats == 0u) return NULL;
    if (n_floats <= ctx->hetero_stage_cap && ctx->hetero_stage != NULL) {
        return ctx->hetero_stage;
    }
    size_t cap = ctx->hetero_stage_cap ? ctx->hetero_stage_cap : 1024u;
    while (cap < n_floats) cap *= 2u;
    float *p = (float *)realloc(ctx->hetero_stage, cap * sizeof(float));
    if (p == NULL) return NULL;
    ctx->hetero_stage = p;
    ctx->hetero_stage_cap = cap;
    return p;
}

static bm_status finish_gpu_sync_locked(bm_gpu_tns *ctx,
                                        id<MTLCommandBuffer> cb,
                                        BmTnsScratch *sc, uint32_t batch,
                                        size_t stat_count, int has_aux,
                                        bm_tns_info *info)
{
    double gpu_ns = 0.0;
    bm_status st = commit_and_wait_locked(ctx, cb, info != NULL ? &gpu_ns : NULL);
    if (st != BM_OK) return st;
    const gpu_tns_state s =
        *(const gpu_tns_state *)sc->_sh[SC_SH_STATE].contents;
    st = state_to_status(&s);
    if (st != BM_OK) return st;
    if (info != NULL) {
        double rms = 0.0, pk = 0.0;
        st = state_extract_stats(&s, stat_count, &rms, &pk);
        if (st != BM_OK) return st;
        if (has_aux && !isfinite(s.aux_val)) return BM_ERR_NONFINITE;
        info->gpu_items = batch;
        info->cpu_items = 0u;
        info->output_rms = rms;
        info->output_peak = pk;
        info->aux_value = has_aux ? (double)s.aux_val : 0.0;
        info->gpu_ns = gpu_ns;
    }
    return BM_OK;
}

static bm_status wait_hetero_gpu_locked(bm_gpu_tns *ctx,
                                        id<MTLCommandBuffer> cb, uint64_t sig,
                                        int use_wait_ts, uint64_t *gns_out)
{
    *gns_out = 0ull;
    if (use_wait_ts) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        const CFTimeInterval gs = cb.GPUStartTime;
        const CFTimeInterval ge = cb.GPUEndTime;
        if (ge > gs && gs > 0.0) *gns_out = (uint64_t)((ge - gs) * 1e9);
        return BM_OK;
    }
    bm_status st = wait_event_spin(ctx, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static bm_status aux_mean_f32(const float *v, uint32_t n, int cpx, double *out)
{
    if (v == NULL || n == 0u) {
        *out = 0.0;
        return BM_OK;
    }
    double sum = 0.0;
    const size_t stride = cpx ? 2u : 1u;
    for (uint32_t i = 0u; i < n; i++) {
        const float x = v[(size_t)i * stride];
        if (!isfinite(x)) return BM_ERR_NONFINITE;
        sum += (double)x;
    }
    const double m = sum / (double)n;
    if (!isfinite(m)) return BM_ERR_NONFINITE;
    *out = m;
    return BM_OK;
}

static bm_status aux_max_f32(const float *v, uint32_t n, double *out)
{
    if (v == NULL || n == 0u) {
        *out = 0.0;
        return BM_OK;
    }
    double mx = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        const float x = v[i];
        if (!isfinite(x)) return BM_ERR_NONFINITE;
        if ((double)x > mx) mx = (double)x;
    }
    *out = mx;
    return BM_OK;
}

bm_status bm_gpu_tns_expect_f32(
    bm_gpu_tns *ctx, const bm_tns_expect_desc *desc, void *psi_buf,
    void *phi_buf, void *mpo_buf, void *op1_buf, void *op2_buf,
    void *overlap_out_buf, void *expect_out_buf, void *var_out_buf,
    void *local_out_buf, void *corr_out_buf, const bm_tns_params *params,
    bm_tns_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tns_expect_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_tns_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> psi = (__bridge id<MTLBuffer>)psi_buf;
        id<MTLBuffer> phi = (__bridge id<MTLBuffer>)phi_buf;
        id<MTLBuffer> mpo = (__bridge id<MTLBuffer>)mpo_buf;
        id<MTLBuffer> op1 = (__bridge id<MTLBuffer>)op1_buf;
        id<MTLBuffer> op2 = (__bridge id<MTLBuffer>)op2_buf;
        id<MTLBuffer> ov = (__bridge id<MTLBuffer>)overlap_out_buf;
        id<MTLBuffer> ex = (__bridge id<MTLBuffer>)expect_out_buf;
        id<MTLBuffer> vr = (__bridge id<MTLBuffer>)var_out_buf;
        id<MTLBuffer> lc = (__bridge id<MTLBuffer>)local_out_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)corr_out_buf;

        if (psi == nil) return BM_ERR_ARG;
        if (ov == nil && ex == nil && vr == nil && lc == nil && cr == nil) {
            return BM_ERR_ARG;
        }
        if ((ex != nil || vr != nil) && (mpo == nil || desc->dw == 0u)) {
            return BM_ERR_ARG;
        }
        if (mpo != nil && desc->dw == 0u) return BM_ERR_ARG;
        if (vr != nil && phi != nil) return BM_ERR_ARG;
        if ((lc != nil || cr != nil) && op1 == nil) return BM_ERR_ARG;

        const int cpx = (desc->flags & BM_TNS_FLAG_COMPLEX) != 0u;
        const size_t el_f = cpx ? 2u : 1u;
        const size_t el_b = el_f * 4u;
        const size_t mps_chain_f =
            (size_t)desc->L * desc->d * desc->chi * desc->chi * el_f;
        const size_t mps_b = (size_t)desc->batch * mps_chain_f * 4u;
        const size_t nb_w =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u;
        const size_t mpo_chain_f =
            (mpo != nil)
                ? (size_t)desc->L * desc->dw * desc->dw * desc->d * desc->d * el_f
                : 0u;
        const size_t mpo_b = nb_w * mpo_chain_f * 4u;
        const size_t op_b = (size_t)desc->d * desc->d * el_b;
        const size_t b_el = (size_t)desc->batch * el_b;
        const size_t b_r = (size_t)desc->batch * 4u;
        const size_t bl_el = (size_t)desc->batch * desc->L * el_b;

        if (!check_range4(psi, 0u, mps_b)) return BM_ERR_ARG;
        if (phi != nil && !check_range4(phi, 0u, mps_b)) return BM_ERR_ARG;
        if (mpo != nil && !check_range4(mpo, 0u, mpo_b)) return BM_ERR_ARG;
        if (op1 != nil && !check_range4(op1, 0u, op_b)) return BM_ERR_ARG;
        if (op2 != nil && !check_range4(op2, 0u, op_b)) return BM_ERR_ARG;
        if (ov != nil && !check_range4(ov, 0u, b_el)) return BM_ERR_ARG;
        if (ex != nil && !check_range4(ex, 0u, b_el)) return BM_ERR_ARG;
        if (vr != nil && !check_range4(vr, 0u, b_r)) return BM_ERR_ARG;
        if (lc != nil && !check_range4(lc, 0u, bl_el)) return BM_ERR_ARG;
        if (cr != nil && !check_range4(cr, 0u, bl_el)) return BM_ERR_ARG;

        const tns_mtl_range outs[5] = {
            {ov, 0u, ov != nil ? b_el : 0u},
            {ex, 0u, ex != nil ? b_el : 0u},
            {vr, 0u, vr != nil ? b_r : 0u},
            {lc, 0u, lc != nil ? bl_el : 0u},
            {cr, 0u, cr != nil ? bl_el : 0u}};
        const tns_mtl_range ins[5] = {
            {psi, 0u, mps_b},
            {phi, 0u, phi != nil ? mps_b : 0u},
            {mpo, 0u, mpo_b},
            {op1, 0u, op1 != nil ? op_b : 0u},
            {op2, 0u, op2 != nil ? op_b : 0u}};
        if (check_mtl_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

        const int any_priv =
            is_private_buf(psi) || is_private_buf(phi) || is_private_buf(mpo) ||
            is_private_buf(op1) || is_private_buf(op2) || is_private_buf(ov) ||
            is_private_buf(ex) || is_private_buf(vr) || is_private_buf(lc) ||
            is_private_buf(cr);
        if ((ctx->mode == BM_TNS_CPU || ctx->mode == BM_TNS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t dw_w = (mpo != nil) ? (uint64_t)desc->dw : 1ull;
        const uint64_t work = (uint64_t)desc->batch * desc->L * desc->d *
                              desc->chi * desc->chi * desc->chi * dw_w;
        const bm_tns_mode exec = resolve_sync_mode(
            ctx->mode, any_priv, desc->batch, work, 2000000ull, 8000000ull);

        if (exec == BM_TNS_CPU) {
            return bm_cpu_tns_expect_f32(
                desc, (const float *)psi.contents,
                phi != nil ? (const float *)phi.contents : NULL,
                mpo != nil ? (const float *)mpo.contents : NULL,
                op1 != nil ? (const float *)op1.contents : NULL,
                op2 != nil ? (const float *)op2.contents : NULL,
                ov != nil ? (float *)ov.contents : NULL,
                ex != nil ? (float *)ex.contents : NULL,
                vr != nil ? (float *)vr.contents : NULL,
                lc != nil ? (float *)lc.contents : NULL,
                cr != nil ? (float *)cr.contents : NULL, params, info);
        }

        const size_t stat_cnt =
            (ex != nil || ov != nil || (lc == nil && cr == nil))
                ? (size_t)desc->batch
                : (size_t)desc->batch * desc->L;

        if (exec == BM_TNS_GPU) {
            pthread_mutex_lock(&ctx->lock);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_expect_impl(ctx, cb, ctx->sync_scratch, desc, psi, 0u,
                                    phi, 0u, mpo, 0u, op1, 0u, op2, 0u, ov, 0u,
                                    ex, 0u, vr, 0u, lc, 0u, cr, 0u, nil, 0u,
                                    info != NULL ? 1 : 0);
            if (st == BM_OK) {
                st = finish_gpu_sync_locked(ctx, cb, ctx->sync_scratch,
                                            desc->batch, stat_cnt,
                                            ex != nil ? 1 : 0, info);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // BM_TNS_HETERO
        const uint64_t key = mix_key(
            ((uint64_t)desc->batch << 32) | desc->L,
            ((uint64_t)desc->d << 32) | desc->chi,
            ((uint64_t)desc->dw << 32) | desc->flags,
            ((uint64_t)(ex != nil) << 4) | ((uint64_t)(vr != nil) << 3) |
                ((uint64_t)(lc != nil) << 2) | ((uint64_t)(cr != nil) << 1) |
                (uint64_t)(ov != nil));

        pthread_mutex_lock(&ctx->lock);
        const double init_f = (desc->chi >= 64u) ? 0.69 : 0.60;
        const double frac =
            hetero_choose_frac(ctx, TNS_OP_EXPECT, key, (double)work, init_f);
        const uint32_t gpu_b =
            choose_hetero_gpu_items(ctx, desc->batch, frac, 1ull, 1u);
        if (gpu_b == 0u) {
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, TNS_OP_EXPECT, key);
            }
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_tns_expect_f32(
                desc, (const float *)psi.contents,
                phi != nil ? (const float *)phi.contents : NULL,
                mpo != nil ? (const float *)mpo.contents : NULL,
                op1 != nil ? (const float *)op1.contents : NULL,
                op2 != nil ? (const float *)op2.contents : NULL,
                ov != nil ? (float *)ov.contents : NULL,
                ex != nil ? (float *)ex.contents : NULL,
                vr != nil ? (float *)vr.contents : NULL,
                lc != nil ? (float *)lc.contents : NULL,
                cr != nil ? (float *)cr.contents : NULL, params, info);
        }

        const uint32_t cpu_b = desc->batch - gpu_b;
        const size_t st_ov = ov != nil ? (size_t)cpu_b * el_f : 0u;
        const size_t st_ex = ex != nil ? (size_t)cpu_b * el_f : 0u;
        const size_t st_vr = vr != nil ? (size_t)cpu_b : 0u;
        const size_t st_lc = lc != nil ? (size_t)cpu_b * desc->L * el_f : 0u;
        const size_t st_cr = cr != nil ? (size_t)cpu_b * desc->L * el_f : 0u;
        float *stage =
            ensure_hetero_stage(ctx, st_ov + st_ex + st_vr + st_lc + st_cr);
        if (stage == NULL) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        size_t off = 0u;
        float *c_ov = ov != nil ? stage + off : NULL;
        off += st_ov;
        float *c_ex = ex != nil ? stage + off : NULL;
        off += st_ex;
        float *c_vr = vr != nil ? stage + off : NULL;
        off += st_vr;
        float *c_lc = lc != nil ? stage + off : NULL;
        off += st_lc;
        float *c_cr = cr != nil ? stage + off : NULL;

        const int cal_wait = want_hetero_cal_wait(ctx, TNS_OP_EXPECT, key);
        const int use_wait_ts = (info != NULL || cal_wait) ? 1 : 0;

        bm_tns_expect_desc gpu_d = *desc;
        gpu_d.batch = gpu_b;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_expect_impl(ctx, cb, ctx->sync_scratch, &gpu_d, psi, 0u,
                                phi, 0u, mpo, 0u, op1, 0u, op2, 0u, ov, 0u, ex,
                                0u, vr, 0u, lc, 0u, cr, 0u, nil, 0u, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        uint64_t sig = 0ull;
        if (!use_wait_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        [cb commit];

        const uint64_t t0 = bm_cpu_now_ns();
        bm_tns_expect_desc cpu_d = *desc;
        cpu_d.batch = cpu_b;
        const float *p_psi = (const float *)psi.contents + (size_t)gpu_b * mps_chain_f;
        const float *p_phi =
            phi != nil ? (const float *)phi.contents + (size_t)gpu_b * mps_chain_f
                       : NULL;
        const float *p_mpo =
            mpo != nil
                ? ((desc->flags & BM_TNS_FLAG_MPO_BATCHED)
                       ? (const float *)mpo.contents + (size_t)gpu_b * mpo_chain_f
                       : (const float *)mpo.contents)
                : NULL;
        const bm_status cpu_err = bm_tns_cpu_expect_range(
            &cpu_d, p_psi, p_phi, p_mpo,
            op1 != nil ? (const float *)op1.contents : NULL,
            op2 != nil ? (const float *)op2.contents : NULL, c_ov, c_ex, c_vr,
            c_lc, c_cr, 0u, cpu_b, params ? params->threads : 0u);
        const uint64_t t_cpu = bm_cpu_now_ns() - t0;

        uint64_t gns = 0ull;
        bm_status wait_st =
            wait_hetero_gpu_locked(ctx, cb, sig, use_wait_ts, &gns);
        const uint64_t t_wall = bm_cpu_now_ns() - t0;

        if (wait_st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return wait_st;
        }

        // Copy tiny CPU scalar staging buffers into [gpu_b .. B) after GPU wait.
        if (ov != nil) {
            memcpy((float *)ov.contents + (size_t)gpu_b * el_f, c_ov,
                   st_ov * sizeof(float));
        }
        if (ex != nil) {
            memcpy((float *)ex.contents + (size_t)gpu_b * el_f, c_ex,
                   st_ex * sizeof(float));
        }
        if (vr != nil) {
            memcpy((float *)vr.contents + (size_t)gpu_b, c_vr,
                   st_vr * sizeof(float));
        }
        if (lc != nil) {
            memcpy((float *)lc.contents + (size_t)gpu_b * desc->L * el_f, c_lc,
                   st_lc * sizeof(float));
        }
        if (cr != nil) {
            memcpy((float *)cr.contents + (size_t)gpu_b * desc->L * el_f, c_cr,
                   st_cr * sizeof(float));
        }

        const gpu_tns_state s =
            *(const gpu_tns_state *)ctx->sync_scratch->_sh[SC_SH_STATE].contents;
        bm_status err = merge_err(state_to_status(&s), cpu_err);
        if (err == BM_OK) {
            const uint64_t lns =
                use_wait_ts ? measure_gpu_launch_ns(cb, t_wall, gns, t_cpu) : 0ull;
            hetero_record(ctx, TNS_OP_EXPECT, key, gpu_b,
                          (double)work * (double)gpu_b / (double)desc->batch,
                          (double)work * (double)cpu_b / (double)desc->batch,
                          gns, t_cpu, lns, use_wait_ts);
            if (info != NULL) {
                const float *pb = ex != nil ? (const float *)ex.contents
                                  : ov != nil ? (const float *)ov.contents
                                  : lc != nil ? (const float *)lc.contents
                                  : cr != nil ? (const float *)cr.contents
                                              : (const float *)vr.contents;
                const int pcpx =
                    (ex == nil && ov == nil && lc == nil && cr == nil) ? 0 : cpx;
                double rms = 0.0, pk = 0.0, aux = 0.0;
                err = bm_tns_stats_f32(pb, stat_cnt, pcpx, &rms, &pk);
                if (err == BM_OK && ex != nil) {
                    err = aux_mean_f32((const float *)ex.contents, desc->batch,
                                       cpx, &aux);
                }
                if (err == BM_OK) {
                    info->gpu_items = gpu_b;
                    info->cpu_items = cpu_b;
                    info->output_rms = rms;
                    info->output_peak = pk;
                    info->aux_value = aux;
                    info->gpu_ns = (double)gns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return err;
    }
}

bm_status bm_gpu_tns_canonicalize_f32(
    bm_gpu_tns *ctx, const bm_tns_canon_desc *desc, void *psi_in_buf,
    void *psi_out_buf, void *entropy_out_buf, void *disc_weight_out_buf,
    void *norm_out_buf, const bm_tns_params *params, bm_tns_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tns_canon_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_tns_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> ent = (__bridge id<MTLBuffer>)entropy_out_buf;
        id<MTLBuffer> dsc = (__bridge id<MTLBuffer>)disc_weight_out_buf;
        id<MTLBuffer> nrm = (__bridge id<MTLBuffer>)norm_out_buf;

        const size_t in_chain_f =
            (size_t)desc->L * desc->d * desc->chi_in * desc->chi_in;
        const size_t out_chain_f =
            (size_t)desc->L * desc->d * desc->chi_out * desc->chi_out;
        const size_t in_b = (size_t)desc->batch * in_chain_f * 4u;
        const size_t out_b = (size_t)desc->batch * out_chain_f * 4u;
        const size_t ent_b = (size_t)desc->batch * (desc->L - 1u) * 4u;
        const size_t b_r = (size_t)desc->batch * 4u;

        if (!check_range4(pin, 0u, in_b) || !check_range4(pout, 0u, out_b)) {
            return BM_ERR_ARG;
        }
        if (ent != nil && !check_range4(ent, 0u, ent_b)) return BM_ERR_ARG;
        if (dsc != nil && !check_range4(dsc, 0u, b_r)) return BM_ERR_ARG;
        if (nrm != nil && !check_range4(nrm, 0u, b_r)) return BM_ERR_ARG;

        const tns_mtl_range outs[4] = {
            {pout, 0u, out_b},
            {ent, 0u, ent != nil ? ent_b : 0u},
            {dsc, 0u, dsc != nil ? b_r : 0u},
            {nrm, 0u, nrm != nil ? b_r : 0u}};
        const tns_mtl_range ins[1] = {{pin, 0u, in_b}};
        if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(pin) || is_private_buf(pout) ||
                             is_private_buf(ent) || is_private_buf(dsc) ||
                             is_private_buf(nrm);
        if ((ctx->mode == BM_TNS_CPU || ctx->mode == BM_TNS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t ci = desc->chi_in;
        const uint64_t work =
            (uint64_t)desc->batch * desc->L * desc->d * ci * ci * ci;
        const bm_tns_mode exec = resolve_sync_mode(
            ctx->mode, any_priv, desc->batch, work, 2000000ull, 6000000ull);

        if (exec == BM_TNS_CPU) {
            return bm_cpu_tns_canonicalize_f32(
                desc, (const float *)pin.contents, (float *)pout.contents,
                ent != nil ? (float *)ent.contents : NULL,
                dsc != nil ? (float *)dsc.contents : NULL,
                nrm != nil ? (float *)nrm.contents : NULL, params, info);
        }

        if (exec == BM_TNS_GPU) {
            pthread_mutex_lock(&ctx->lock);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_canon_impl(ctx, cb, ctx->sync_scratch, desc, pin, 0u,
                                   pout, 0u, ent, 0u, dsc, 0u, nrm, 0u, nil,
                                   0u, info != NULL ? 1 : 0);
            if (st == BM_OK) {
                st = finish_gpu_sync_locked(ctx, cb, ctx->sync_scratch,
                                            desc->batch,
                                            (size_t)desc->batch * out_chain_f,
                                            dsc != nil ? 1 : 0, info);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // BM_TNS_HETERO (128B cache-line-disjoint on psi_out, private staging on scalar outputs)
        const uint64_t key =
            mix_key(((uint64_t)desc->batch << 32) | desc->L,
                    ((uint64_t)desc->d << 32) | desc->chi_in,
                    ((uint64_t)desc->chi_out << 32) | desc->flags,
                    ((uint64_t)(ent != nil) << 2) |
                        ((uint64_t)(dsc != nil) << 1) | (uint64_t)(nrm != nil));

        pthread_mutex_lock(&ctx->lock);
        const double frac =
            hetero_choose_frac(ctx, TNS_OP_CANON, key, (double)work, 0.35);
        const uint64_t step =
            (((uintptr_t)pout.contents & 127u) == 0u)
                ? cacheline_step_u64((uint64_t)out_chain_f * 4ull)
                : ((uint64_t)desc->batch + 1ull);
        const uint32_t gpu_b =
            choose_hetero_gpu_items(ctx, desc->batch, frac, step, 1u);
        if (gpu_b == 0u) {
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, TNS_OP_CANON, key);
            }
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_tns_canonicalize_f32(
                desc, (const float *)pin.contents, (float *)pout.contents,
                ent != nil ? (float *)ent.contents : NULL,
                dsc != nil ? (float *)dsc.contents : NULL,
                nrm != nil ? (float *)nrm.contents : NULL, params, info);
        }

        const uint32_t cpu_b = desc->batch - gpu_b;
        const size_t st_ent = ent != nil ? (size_t)cpu_b * (desc->L - 1u) : 0u;
        const size_t st_dsc = dsc != nil ? (size_t)cpu_b : 0u;
        const size_t st_nrm = nrm != nil ? (size_t)cpu_b : 0u;
        float *stage = NULL;
        if (st_ent + st_dsc + st_nrm > 0u) {
            stage = ensure_hetero_stage(ctx, st_ent + st_dsc + st_nrm);
            if (stage == NULL) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
        }
        size_t off = 0u;
        float *c_ent = ent != nil ? stage + off : NULL;
        off += st_ent;
        float *c_dsc = dsc != nil ? stage + off : NULL;
        off += st_dsc;
        float *c_nrm = nrm != nil ? stage + off : NULL;

        const int cal_wait = want_hetero_cal_wait(ctx, TNS_OP_CANON, key);
        const int use_wait_ts = (info != NULL || cal_wait) ? 1 : 0;

        bm_tns_canon_desc gpu_d = *desc;
        gpu_d.batch = gpu_b;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_canon_impl(ctx, cb, ctx->sync_scratch, &gpu_d, pin, 0u,
                               pout, 0u, ent, 0u, dsc, 0u, nrm, 0u, nil, 0u, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        uint64_t sig = 0ull;
        if (!use_wait_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        [cb commit];

        const uint64_t t0 = bm_cpu_now_ns();
        bm_tns_canon_desc cpu_d = *desc;
        cpu_d.batch = cpu_b;
        const bm_status cpu_err = bm_tns_cpu_canon_range(
            &cpu_d, (const float *)pin.contents + (size_t)gpu_b * in_chain_f,
            (float *)pout.contents + (size_t)gpu_b * out_chain_f, c_ent, c_dsc,
            c_nrm, 0u, cpu_b, params ? params->threads : 0u);
        const uint64_t t_cpu = bm_cpu_now_ns() - t0;

        uint64_t gns = 0ull;
        bm_status wait_st =
            wait_hetero_gpu_locked(ctx, cb, sig, use_wait_ts, &gns);
        const uint64_t t_wall = bm_cpu_now_ns() - t0;
        if (wait_st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return wait_st;
        }

        if (ent != nil) {
            memcpy((float *)ent.contents + (size_t)gpu_b * (desc->L - 1u),
                   c_ent, st_ent * sizeof(float));
        }
        if (dsc != nil) {
            memcpy((float *)dsc.contents + (size_t)gpu_b, c_dsc,
                   st_dsc * sizeof(float));
        }
        if (nrm != nil) {
            memcpy((float *)nrm.contents + (size_t)gpu_b, c_nrm,
                   st_nrm * sizeof(float));
        }

        const gpu_tns_state s =
            *(const gpu_tns_state *)ctx->sync_scratch->_sh[SC_SH_STATE].contents;
        bm_status err = merge_err(state_to_status(&s), cpu_err);
        if (err == BM_OK) {
            const uint64_t lns =
                use_wait_ts ? measure_gpu_launch_ns(cb, t_wall, gns, t_cpu) : 0ull;
            hetero_record(ctx, TNS_OP_CANON, key, gpu_b,
                          (double)work * (double)gpu_b / (double)desc->batch,
                          (double)work * (double)cpu_b / (double)desc->batch,
                          gns, t_cpu, lns, use_wait_ts);
            if (info != NULL) {
                double rms = 0.0, pk = 0.0, aux = 0.0;
                err = bm_tns_stats_f32((const float *)pout.contents,
                                       (size_t)desc->batch * out_chain_f, 0,
                                       &rms, &pk);
                if (err == BM_OK && dsc != nil) {
                    err = aux_max_f32((const float *)dsc.contents, desc->batch,
                                      &aux);
                }
                if (err == BM_OK) {
                    info->gpu_items = gpu_b;
                    info->cpu_items = cpu_b;
                    info->output_rms = rms;
                    info->output_peak = pk;
                    info->aux_value = aux;
                    info->gpu_ns = (double)gns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return err;
    }
}

bm_status bm_gpu_tns_mpo_apply_f32(
    bm_gpu_tns *ctx, const bm_tns_mpo_apply_desc *desc, void *psi_in_buf,
    void *mpo_buf, void *psi_out_buf, void *disc_weight_out_buf,
    const bm_tns_params *params, bm_tns_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tns_mpo_apply_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_tns_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> mpo = (__bridge id<MTLBuffer>)mpo_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> dsc = (__bridge id<MTLBuffer>)disc_weight_out_buf;

        const size_t in_chain_f =
            (size_t)desc->L * desc->d * desc->chi_in * desc->chi_in;
        const size_t out_chain_f =
            (size_t)desc->L * desc->d * desc->chi_out * desc->chi_out;
        const size_t nb_w =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u;
        const size_t mpo_chain_f =
            (size_t)desc->L * desc->dw * desc->dw * desc->d * desc->d;
        const size_t in_b = (size_t)desc->batch * in_chain_f * 4u;
        const size_t mpo_b = nb_w * mpo_chain_f * 4u;
        const size_t out_b = (size_t)desc->batch * out_chain_f * 4u;
        const size_t b_r = (size_t)desc->batch * 4u;

        if (!check_range4(pin, 0u, in_b) || !check_range4(mpo, 0u, mpo_b) ||
            !check_range4(pout, 0u, out_b)) {
            return BM_ERR_ARG;
        }
        if (dsc != nil && !check_range4(dsc, 0u, b_r)) return BM_ERR_ARG;

        const tns_mtl_range outs[2] = {{pout, 0u, out_b},
                                       {dsc, 0u, dsc != nil ? b_r : 0u}};
        const tns_mtl_range ins[2] = {{pin, 0u, in_b}, {mpo, 0u, mpo_b}};
        if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(pin) || is_private_buf(mpo) ||
                             is_private_buf(pout) || is_private_buf(dsc);
        if ((ctx->mode == BM_TNS_CPU || ctx->mode == BM_TNS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)desc->batch * desc->L * desc->dw *
                              desc->d * desc->chi_out * desc->chi_in *
                              desc->chi_in;
        const bm_tns_mode exec = resolve_sync_mode(
            ctx->mode, any_priv, desc->batch, work, 2000000ull, 6000000ull);

        if (exec == BM_TNS_CPU) {
            return bm_cpu_tns_mpo_apply_f32(
                desc, (const float *)pin.contents, (const float *)mpo.contents,
                (float *)pout.contents,
                dsc != nil ? (float *)dsc.contents : NULL, params, info);
        }

        if (exec == BM_TNS_GPU) {
            pthread_mutex_lock(&ctx->lock);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_mpo_apply_impl(ctx, cb, ctx->sync_scratch, desc, pin,
                                       0u, mpo, 0u, pout, 0u, dsc, 0u, nil, 0u,
                                       info != NULL ? 1 : 0);
            if (st == BM_OK) {
                st = finish_gpu_sync_locked(ctx, cb, ctx->sync_scratch,
                                            desc->batch,
                                            (size_t)desc->batch * out_chain_f,
                                            dsc != nil ? 1 : 0, info);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // BM_TNS_HETERO
        const uint64_t key =
            mix_key(((uint64_t)desc->batch << 32) | desc->L,
                    ((uint64_t)desc->d << 32) | desc->chi_in,
                    ((uint64_t)desc->chi_out << 32) | desc->dw,
                    ((uint64_t)desc->flags << 1) | (uint64_t)(dsc != nil));

        pthread_mutex_lock(&ctx->lock);
        const double frac =
            hetero_choose_frac(ctx, TNS_OP_MPO_APPLY, key, (double)work, 0.35);
        const uint64_t step =
            (((uintptr_t)pout.contents & 127u) == 0u)
                ? cacheline_step_u64((uint64_t)out_chain_f * 4ull)
                : ((uint64_t)desc->batch + 1ull);
        const uint32_t gpu_b =
            choose_hetero_gpu_items(ctx, desc->batch, frac, step, 1u);
        if (gpu_b == 0u) {
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, TNS_OP_MPO_APPLY, key);
            }
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_tns_mpo_apply_f32(
                desc, (const float *)pin.contents, (const float *)mpo.contents,
                (float *)pout.contents,
                dsc != nil ? (float *)dsc.contents : NULL, params, info);
        }

        const uint32_t cpu_b = desc->batch - gpu_b;
        float *c_dsc = NULL;
        if (dsc != nil) {
            c_dsc = ensure_hetero_stage(ctx, (size_t)cpu_b);
            if (c_dsc == NULL) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
        }

        const int cal_wait = want_hetero_cal_wait(ctx, TNS_OP_MPO_APPLY, key);
        const int use_wait_ts = (info != NULL || cal_wait) ? 1 : 0;

        bm_tns_mpo_apply_desc gpu_d = *desc;
        gpu_d.batch = gpu_b;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_mpo_apply_impl(ctx, cb, ctx->sync_scratch, &gpu_d, pin, 0u,
                                   mpo, 0u, pout, 0u, dsc, 0u, nil, 0u, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        uint64_t sig = 0ull;
        if (!use_wait_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        [cb commit];

        const uint64_t t0 = bm_cpu_now_ns();
        bm_tns_mpo_apply_desc cpu_d = *desc;
        cpu_d.batch = cpu_b;
        const float *p_mpo =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED)
                ? (const float *)mpo.contents + (size_t)gpu_b * mpo_chain_f
                : (const float *)mpo.contents;
        const bm_status cpu_err = bm_tns_cpu_mpo_apply_range(
            &cpu_d, (const float *)pin.contents + (size_t)gpu_b * in_chain_f,
            p_mpo, (float *)pout.contents + (size_t)gpu_b * out_chain_f, c_dsc,
            0u, cpu_b, params ? params->threads : 0u);
        const uint64_t t_cpu = bm_cpu_now_ns() - t0;

        uint64_t gns = 0ull;
        bm_status wait_st =
            wait_hetero_gpu_locked(ctx, cb, sig, use_wait_ts, &gns);
        const uint64_t t_wall = bm_cpu_now_ns() - t0;
        if (wait_st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return wait_st;
        }

        if (dsc != nil) {
            memcpy((float *)dsc.contents + (size_t)gpu_b, c_dsc,
                   (size_t)cpu_b * sizeof(float));
        }

        const gpu_tns_state s =
            *(const gpu_tns_state *)ctx->sync_scratch->_sh[SC_SH_STATE].contents;
        bm_status err = merge_err(state_to_status(&s), cpu_err);
        if (err == BM_OK) {
            const uint64_t lns =
                use_wait_ts ? measure_gpu_launch_ns(cb, t_wall, gns, t_cpu) : 0ull;
            hetero_record(ctx, TNS_OP_MPO_APPLY, key, gpu_b,
                          (double)work * (double)gpu_b / (double)desc->batch,
                          (double)work * (double)cpu_b / (double)desc->batch,
                          gns, t_cpu, lns, use_wait_ts);
            if (info != NULL) {
                double rms = 0.0, pk = 0.0, aux = 0.0;
                err = bm_tns_stats_f32((const float *)pout.contents,
                                       (size_t)desc->batch * out_chain_f, 0,
                                       &rms, &pk);
                if (err == BM_OK && dsc != nil) {
                    err = aux_max_f32((const float *)dsc.contents, desc->batch,
                                      &aux);
                }
                if (err == BM_OK) {
                    info->gpu_items = gpu_b;
                    info->cpu_items = cpu_b;
                    info->output_rms = rms;
                    info->output_peak = pk;
                    info->aux_value = aux;
                    info->gpu_ns = (double)gns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return err;
    }
}

bm_status bm_gpu_tns_tebd_f32(
    bm_gpu_tns *ctx, const bm_tns_tebd_desc *desc, void *psi_in_buf,
    void *gates_full_buf, void *gates_half_buf, void *psi_out_buf,
    void *disc_weight_out_buf, void *entropy_out_buf,
    const bm_tns_params *params, bm_tns_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tns_tebd_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_tns_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> gf = (__bridge id<MTLBuffer>)gates_full_buf;
        id<MTLBuffer> gh = (__bridge id<MTLBuffer>)gates_half_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> dsc = (__bridge id<MTLBuffer>)disc_weight_out_buf;
        id<MTLBuffer> ent = (__bridge id<MTLBuffer>)entropy_out_buf;

        const int cpx = (desc->flags & BM_TNS_FLAG_COMPLEX) != 0u;
        const size_t el_f = cpx ? 2u : 1u;
        const size_t mps_chain_f =
            (size_t)desc->L * desc->d * desc->chi * desc->chi * el_f;
        const size_t mps_b = (size_t)desc->batch * mps_chain_f * 4u;
        const size_t nb_w =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u;
        const size_t g_chain_f =
            (size_t)(desc->L - 1u) * desc->d * desc->d * desc->d * desc->d * el_f;
        const size_t g_b = nb_w * g_chain_f * 4u;
        const size_t b_r = (size_t)desc->batch * 4u;
        const size_t ent_b = (size_t)desc->batch * (desc->L - 1u) * 4u;

        if (!check_range4(pin, 0u, mps_b) || !check_range4(gf, 0u, g_b) ||
            !check_range4(pout, 0u, mps_b)) {
            return BM_ERR_ARG;
        }
        if (gh != nil && !check_range4(gh, 0u, g_b)) return BM_ERR_ARG;
        if (dsc != nil && !check_range4(dsc, 0u, b_r)) return BM_ERR_ARG;
        if (ent != nil && !check_range4(ent, 0u, ent_b)) return BM_ERR_ARG;

        const tns_mtl_range outs[3] = {
            {pout, 0u, mps_b},
            {dsc, 0u, dsc != nil ? b_r : 0u},
            {ent, 0u, ent != nil ? ent_b : 0u}};
        const tns_mtl_range ins[3] = {{pin, 0u, mps_b},
                                      {gf, 0u, g_b},
                                      {gh, 0u, gh != nil ? g_b : 0u}};
        if (check_mtl_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(pin) || is_private_buf(gf) ||
                             is_private_buf(gh) || is_private_buf(pout) ||
                             is_private_buf(dsc) || is_private_buf(ent);
        if ((ctx->mode == BM_TNS_CPU || ctx->mode == BM_TNS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t dc = (uint64_t)desc->d * desc->chi;
        const uint64_t work =
            (uint64_t)desc->batch * (desc->L - 1u) * desc->n_steps * dc * dc * dc;
        const bm_tns_mode exec = resolve_sync_mode(
            ctx->mode, any_priv, desc->batch, work, 2000000ull, 6000000ull);

        if (exec == BM_TNS_CPU) {
            return bm_cpu_tns_tebd_f32(
                desc, (const float *)pin.contents, (const float *)gf.contents,
                gh != nil ? (const float *)gh.contents : NULL,
                (float *)pout.contents,
                dsc != nil ? (float *)dsc.contents : NULL,
                ent != nil ? (float *)ent.contents : NULL, params, info);
        }

        if (exec == BM_TNS_GPU) {
            pthread_mutex_lock(&ctx->lock);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_tebd_impl(ctx, cb, ctx->sync_scratch, desc, pin, 0u, gf,
                                  0u, gh, 0u, pout, 0u, dsc, 0u, ent, 0u, nil,
                                  0u, info != NULL ? 1 : 0);
            if (st == BM_OK) {
                st = finish_gpu_sync_locked(
                    ctx, cb, ctx->sync_scratch, desc->batch,
                    (size_t)desc->batch * (mps_chain_f / el_f),
                    dsc != nil ? 1 : 0, info);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // BM_TNS_HETERO
        const uint64_t key = mix_key(
            ((uint64_t)desc->batch << 32) | desc->L,
            ((uint64_t)desc->d << 32) | desc->chi,
            ((uint64_t)desc->n_steps << 32) | desc->flags,
            ((uint64_t)(gh != nil) << 2) | ((uint64_t)(dsc != nil) << 1) |
                (uint64_t)(ent != nil));

        pthread_mutex_lock(&ctx->lock);
        const double frac =
            hetero_choose_frac(ctx, TNS_OP_TEBD, key, (double)work, 0.75);
        const uint64_t step =
            (((uintptr_t)pout.contents & 127u) == 0u)
                ? cacheline_step_u64((uint64_t)mps_chain_f * 4ull)
                : ((uint64_t)desc->batch + 1ull);
        const uint32_t gpu_b =
            choose_hetero_gpu_items(ctx, desc->batch, frac, step, 1u);
        if (gpu_b == 0u) {
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, TNS_OP_TEBD, key);
            }
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_tns_tebd_f32(
                desc, (const float *)pin.contents, (const float *)gf.contents,
                gh != nil ? (const float *)gh.contents : NULL,
                (float *)pout.contents,
                dsc != nil ? (float *)dsc.contents : NULL,
                ent != nil ? (float *)ent.contents : NULL, params, info);
        }

        const uint32_t cpu_b = desc->batch - gpu_b;
        const size_t st_dsc = dsc != nil ? (size_t)cpu_b : 0u;
        const size_t st_ent = ent != nil ? (size_t)cpu_b * (desc->L - 1u) : 0u;
        float *stage = NULL;
        if (st_dsc + st_ent > 0u) {
            stage = ensure_hetero_stage(ctx, st_dsc + st_ent);
            if (stage == NULL) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
        }
        float *c_dsc = dsc != nil ? stage : NULL;
        float *c_ent = ent != nil ? stage + st_dsc : NULL;

        const int cal_wait = want_hetero_cal_wait(ctx, TNS_OP_TEBD, key);
        const int use_wait_ts = (info != NULL || cal_wait) ? 1 : 0;

        bm_tns_tebd_desc gpu_d = *desc;
        gpu_d.batch = gpu_b;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_tebd_impl(ctx, cb, ctx->sync_scratch, &gpu_d, pin, 0u, gf,
                              0u, gh, 0u, pout, 0u, dsc, 0u, ent, 0u, nil, 0u,
                              0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        uint64_t sig = 0ull;
        if (!use_wait_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        [cb commit];

        const uint64_t t0 = bm_cpu_now_ns();
        bm_tns_tebd_desc cpu_d = *desc;
        cpu_d.batch = cpu_b;
        const float *p_gf =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED)
                ? (const float *)gf.contents + (size_t)gpu_b * g_chain_f
                : (const float *)gf.contents;
        const float *p_gh =
            gh != nil
                ? ((desc->flags & BM_TNS_FLAG_MPO_BATCHED)
                       ? (const float *)gh.contents + (size_t)gpu_b * g_chain_f
                       : (const float *)gh.contents)
                : NULL;
        const bm_status cpu_err = bm_tns_cpu_tebd_range(
            &cpu_d, (const float *)pin.contents + (size_t)gpu_b * mps_chain_f,
            p_gf, p_gh, (float *)pout.contents + (size_t)gpu_b * mps_chain_f,
            c_dsc, c_ent, 0u, cpu_b, params ? params->threads : 0u);
        const uint64_t t_cpu = bm_cpu_now_ns() - t0;

        uint64_t gns = 0ull;
        bm_status wait_st =
            wait_hetero_gpu_locked(ctx, cb, sig, use_wait_ts, &gns);
        const uint64_t t_wall = bm_cpu_now_ns() - t0;
        if (wait_st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return wait_st;
        }

        if (dsc != nil) {
            memcpy((float *)dsc.contents + (size_t)gpu_b, c_dsc,
                   st_dsc * sizeof(float));
        }
        if (ent != nil) {
            memcpy((float *)ent.contents + (size_t)gpu_b * (desc->L - 1u),
                   c_ent, st_ent * sizeof(float));
        }

        const gpu_tns_state s =
            *(const gpu_tns_state *)ctx->sync_scratch->_sh[SC_SH_STATE].contents;
        bm_status err = merge_err(state_to_status(&s), cpu_err);
        if (err == BM_OK) {
            const uint64_t lns =
                use_wait_ts ? measure_gpu_launch_ns(cb, t_wall, gns, t_cpu) : 0ull;
            hetero_record(ctx, TNS_OP_TEBD, key, gpu_b,
                          (double)work * (double)gpu_b / (double)desc->batch,
                          (double)work * (double)cpu_b / (double)desc->batch,
                          gns, t_cpu, lns, use_wait_ts);
            if (info != NULL) {
                double rms = 0.0, pk = 0.0, aux = 0.0;
                err = bm_tns_stats_f32(
                    (const float *)pout.contents,
                    (size_t)desc->batch * (mps_chain_f / el_f), cpx, &rms, &pk);
                if (err == BM_OK && dsc != nil) {
                    err = aux_max_f32((const float *)dsc.contents, desc->batch,
                                      &aux);
                }
                if (err == BM_OK) {
                    info->gpu_items = gpu_b;
                    info->cpu_items = cpu_b;
                    info->output_rms = rms;
                    info->output_peak = pk;
                    info->aux_value = aux;
                    info->gpu_ns = (double)gns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return err;
    }
}

bm_status bm_gpu_tns_heff_matvec_f32(
    bm_gpu_tns *ctx, const bm_tns_heff_desc *desc, void *L_env_buf,
    void *R_env_buf, void *W1_buf, void *W2_buf, void *theta_in_buf,
    void *theta_out_buf, const bm_tns_params *params, bm_tns_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tns_heff_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_tns_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> Le = (__bridge id<MTLBuffer>)L_env_buf;
        id<MTLBuffer> Re = (__bridge id<MTLBuffer>)R_env_buf;
        id<MTLBuffer> w1 = (__bridge id<MTLBuffer>)W1_buf;
        id<MTLBuffer> w2 = (__bridge id<MTLBuffer>)W2_buf;
        id<MTLBuffer> ti = (__bridge id<MTLBuffer>)theta_in_buf;
        id<MTLBuffer> to = (__bridge id<MTLBuffer>)theta_out_buf;

        const size_t env_chain_f = (size_t)desc->dw * desc->chi * desc->chi;
        const size_t env_b = (size_t)desc->batch * env_chain_f * 4u;
        const size_t nb_w =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u;
        const size_t w_chain_f =
            (size_t)desc->dw * desc->dw * desc->d * desc->d;
        const size_t w_b = nb_w * w_chain_f * 4u;
        const size_t th_chain_f =
            (size_t)desc->d * desc->d * desc->chi * desc->chi;
        const size_t th_b = (size_t)desc->batch * th_chain_f * 4u;

        if (!check_range4(Le, 0u, env_b) || !check_range4(Re, 0u, env_b) ||
            !check_range4(w1, 0u, w_b) || !check_range4(w2, 0u, w_b) ||
            !check_range4(ti, 0u, th_b) || !check_range4(to, 0u, th_b)) {
            return BM_ERR_ARG;
        }
        const tns_mtl_range outs[1] = {{to, 0u, th_b}};
        const tns_mtl_range ins[5] = {{Le, 0u, env_b},
                                      {Re, 0u, env_b},
                                      {w1, 0u, w_b},
                                      {w2, 0u, w_b},
                                      {ti, 0u, th_b}};
        if (check_mtl_overlaps(outs, 1u, ins, 5u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(Le) || is_private_buf(Re) ||
                             is_private_buf(w1) || is_private_buf(w2) ||
                             is_private_buf(ti) || is_private_buf(to);
        if ((ctx->mode == BM_TNS_CPU || ctx->mode == BM_TNS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)desc->batch * desc->dw * desc->d *
                              desc->d * desc->chi * desc->chi * desc->chi;
        const bm_tns_mode exec = resolve_sync_mode(
            ctx->mode, any_priv, desc->batch, work, 1500000ull, 12000000ull);

        if (exec == BM_TNS_CPU) {
            return bm_cpu_tns_heff_matvec_f32(
                desc, (const float *)Le.contents, (const float *)Re.contents,
                (const float *)w1.contents, (const float *)w2.contents,
                (const float *)ti.contents, (float *)to.contents, params, info);
        }

        if (exec == BM_TNS_GPU) {
            pthread_mutex_lock(&ctx->lock);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_heff_impl(ctx, cb, ctx->sync_scratch, desc, Le, 0u, Re,
                                  0u, w1, 0u, w2, 0u, ti, 0u, to, 0u, nil, 0u,
                                  info != NULL ? 1 : 0);
            if (st == BM_OK) {
                st = finish_gpu_sync_locked(ctx, cb, ctx->sync_scratch,
                                            desc->batch,
                                            (size_t)desc->batch * th_chain_f, 0,
                                            info);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // BM_TNS_HETERO
        const uint64_t key =
            mix_key(((uint64_t)desc->batch << 32) | desc->d,
                    ((uint64_t)desc->chi << 32) | desc->dw, desc->flags, 5ull);

        pthread_mutex_lock(&ctx->lock);
        const double frac =
            hetero_choose_frac(ctx, TNS_OP_HEFF, key, (double)work, 0.80);
        const uint64_t step =
            (((uintptr_t)to.contents & 127u) == 0u)
                ? cacheline_step_u64((uint64_t)th_chain_f * 4ull)
                : ((uint64_t)desc->batch + 1ull);
        const uint32_t gpu_b =
            choose_hetero_gpu_items(ctx, desc->batch, frac, step, 1u);
        if (gpu_b == 0u) {
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, TNS_OP_HEFF, key);
            }
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_tns_heff_matvec_f32(
                desc, (const float *)Le.contents, (const float *)Re.contents,
                (const float *)w1.contents, (const float *)w2.contents,
                (const float *)ti.contents, (float *)to.contents, params, info);
        }

        const uint32_t cpu_b = desc->batch - gpu_b;
        const int cal_wait = want_hetero_cal_wait(ctx, TNS_OP_HEFF, key);
        const int use_wait_ts = (info != NULL || cal_wait) ? 1 : 0;

        bm_tns_heff_desc gpu_d = *desc;
        gpu_d.batch = gpu_b;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_heff_impl(ctx, cb, ctx->sync_scratch, &gpu_d, Le, 0u, Re,
                              0u, w1, 0u, w2, 0u, ti, 0u, to, 0u, nil, 0u, 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        uint64_t sig = 0ull;
        if (!use_wait_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        [cb commit];

        const uint64_t t0 = bm_cpu_now_ns();
        bm_tns_heff_desc cpu_d = *desc;
        cpu_d.batch = cpu_b;
        const float *p_w1 =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED)
                ? (const float *)w1.contents + (size_t)gpu_b * w_chain_f
                : (const float *)w1.contents;
        const float *p_w2 =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED)
                ? (const float *)w2.contents + (size_t)gpu_b * w_chain_f
                : (const float *)w2.contents;
        const bm_status cpu_err = bm_tns_cpu_heff_range(
            &cpu_d, (const float *)Le.contents + (size_t)gpu_b * env_chain_f,
            (const float *)Re.contents + (size_t)gpu_b * env_chain_f, p_w1,
            p_w2, (const float *)ti.contents + (size_t)gpu_b * th_chain_f,
            (float *)to.contents + (size_t)gpu_b * th_chain_f, 0u, cpu_b,
            params ? params->threads : 0u);
        const uint64_t t_cpu = bm_cpu_now_ns() - t0;

        uint64_t gns = 0ull;
        bm_status wait_st =
            wait_hetero_gpu_locked(ctx, cb, sig, use_wait_ts, &gns);
        const uint64_t t_wall = bm_cpu_now_ns() - t0;
        if (wait_st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return wait_st;
        }

        const gpu_tns_state s =
            *(const gpu_tns_state *)ctx->sync_scratch->_sh[SC_SH_STATE].contents;
        bm_status err = merge_err(state_to_status(&s), cpu_err);
        if (err == BM_OK) {
            const uint64_t lns =
                use_wait_ts ? measure_gpu_launch_ns(cb, t_wall, gns, t_cpu) : 0ull;
            hetero_record(ctx, TNS_OP_HEFF, key, gpu_b,
                          (double)work * (double)gpu_b / (double)desc->batch,
                          (double)work * (double)cpu_b / (double)desc->batch,
                          gns, t_cpu, lns, use_wait_ts);
            if (info != NULL) {
                double rms = 0.0, pk = 0.0;
                err = bm_tns_stats_f32((const float *)to.contents,
                                       (size_t)desc->batch * th_chain_f, 0,
                                       &rms, &pk);
                if (err == BM_OK) {
                    info->gpu_items = gpu_b;
                    info->cpu_items = cpu_b;
                    info->output_rms = rms;
                    info->output_peak = pk;
                    info->aux_value = 0.0;
                    info->gpu_ns = (double)gns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return err;
    }
}

bm_status bm_gpu_tns_dmrg_sweep_f32(
    bm_gpu_tns *ctx, const bm_tns_dmrg_desc *desc, void *psi_in_buf,
    void *mpo_buf, void *psi_out_buf, void *energy_out_buf,
    void *sweep_energies_out_buf, void *entropy_out_buf,
    const bm_tns_params *params, bm_tns_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_tns_dmrg_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_tns_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> pin = (__bridge id<MTLBuffer>)psi_in_buf;
        id<MTLBuffer> mpo = (__bridge id<MTLBuffer>)mpo_buf;
        id<MTLBuffer> pout = (__bridge id<MTLBuffer>)psi_out_buf;
        id<MTLBuffer> eout = (__bridge id<MTLBuffer>)energy_out_buf;
        id<MTLBuffer> swe = (__bridge id<MTLBuffer>)sweep_energies_out_buf;
        id<MTLBuffer> ent = (__bridge id<MTLBuffer>)entropy_out_buf;

        const size_t mps_chain_f =
            (size_t)desc->L * desc->d * desc->chi * desc->chi;
        const size_t mps_b = (size_t)desc->batch * mps_chain_f * 4u;
        const size_t nb_w =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED) ? (size_t)desc->batch : 1u;
        const size_t mpo_chain_f =
            (size_t)desc->L * desc->dw * desc->dw * desc->d * desc->d;
        const size_t mpo_b = nb_w * mpo_chain_f * 4u;
        const size_t e_b = (size_t)desc->batch * 4u;
        const size_t sw_b = (size_t)desc->batch * desc->n_sweeps * 4u;
        const size_t ent_b = (size_t)desc->batch * (desc->L - 1u) * 4u;

        if (!check_range4(pin, 0u, mps_b) || !check_range4(mpo, 0u, mpo_b) ||
            !check_range4(pout, 0u, mps_b) || !check_range4(eout, 0u, e_b)) {
            return BM_ERR_ARG;
        }
        if (swe != nil && !check_range4(swe, 0u, sw_b)) return BM_ERR_ARG;
        if (ent != nil && !check_range4(ent, 0u, ent_b)) return BM_ERR_ARG;

        const tns_mtl_range outs[4] = {
            {pout, 0u, mps_b},
            {eout, 0u, e_b},
            {swe, 0u, swe != nil ? sw_b : 0u},
            {ent, 0u, ent != nil ? ent_b : 0u}};
        const tns_mtl_range ins[2] = {{pin, 0u, mps_b}, {mpo, 0u, mpo_b}};
        if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(pin) || is_private_buf(mpo) ||
                             is_private_buf(pout) || is_private_buf(eout) ||
                             is_private_buf(swe) || is_private_buf(ent);
        if ((ctx->mode == BM_TNS_CPU || ctx->mode == BM_TNS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t lk = desc->lanczos_iters ? desc->lanczos_iters
                                                : BM_TNS_DEFAULT_LANCZOS;
        const uint64_t work = (uint64_t)desc->batch * desc->L * desc->n_sweeps *
                              lk * desc->dw * desc->d * desc->d * desc->chi *
                              desc->chi * desc->chi;
        const bm_tns_mode exec = resolve_sync_mode(
            ctx->mode, any_priv, desc->batch, work, 3000000ull, 20000000ull);

        if (exec == BM_TNS_CPU) {
            return bm_cpu_tns_dmrg_sweep_f32(
                desc, (const float *)pin.contents, (const float *)mpo.contents,
                (float *)pout.contents, (float *)eout.contents,
                swe != nil ? (float *)swe.contents : NULL,
                ent != nil ? (float *)ent.contents : NULL, params, info);
        }

        if (exec == BM_TNS_GPU) {
            pthread_mutex_lock(&ctx->lock);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_dmrg_impl(ctx, cb, ctx->sync_scratch, desc, pin, 0u,
                                  mpo, 0u, pout, 0u, eout, 0u, swe, 0u, ent, 0u,
                                  nil, 0u, info != NULL ? 1 : 0);
            if (st == BM_OK) {
                st = finish_gpu_sync_locked(ctx, cb, ctx->sync_scratch,
                                            desc->batch,
                                            (size_t)desc->batch * mps_chain_f,
                                            1, info);
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // BM_TNS_HETERO
        const uint64_t key = mix_key(
            ((uint64_t)desc->batch << 32) | desc->L,
            ((uint64_t)desc->d << 32) | desc->chi,
            ((uint64_t)desc->dw << 32) | desc->n_sweeps,
            ((uint64_t)lk << 16) | ((uint64_t)desc->flags << 2) |
                ((uint64_t)(swe != nil) << 1) | (uint64_t)(ent != nil));

        pthread_mutex_lock(&ctx->lock);
        const double frac =
            hetero_choose_frac(ctx, TNS_OP_DMRG, key, (double)work, 0.55);
        const uint64_t step =
            (((uintptr_t)pout.contents & 127u) == 0u)
                ? cacheline_step_u64((uint64_t)mps_chain_f * 4ull)
                : ((uint64_t)desc->batch + 1ull);
        const uint32_t gpu_b =
            choose_hetero_gpu_items(ctx, desc->batch, frac, step, 1u);
        if (gpu_b == 0u) {
            if (frac <= 0.0) {
                hetero_record_cpu_fallback(ctx, TNS_OP_DMRG, key);
            }
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_tns_dmrg_sweep_f32(
                desc, (const float *)pin.contents, (const float *)mpo.contents,
                (float *)pout.contents, (float *)eout.contents,
                swe != nil ? (float *)swe.contents : NULL,
                ent != nil ? (float *)ent.contents : NULL, params, info);
        }

        const uint32_t cpu_b = desc->batch - gpu_b;
        const size_t st_e = (size_t)cpu_b;
        const size_t st_sw = swe != nil ? (size_t)cpu_b * desc->n_sweeps : 0u;
        const size_t st_ent = ent != nil ? (size_t)cpu_b * (desc->L - 1u) : 0u;
        float *stage = ensure_hetero_stage(ctx, st_e + st_sw + st_ent);
        if (stage == NULL) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        size_t off = 0u;
        float *c_e = stage + off;
        off += st_e;
        float *c_sw = swe != nil ? stage + off : NULL;
        off += st_sw;
        float *c_ent = ent != nil ? stage + off : NULL;

        const int cal_wait = want_hetero_cal_wait(ctx, TNS_OP_DMRG, key);
        const int use_wait_ts = (info != NULL || cal_wait) ? 1 : 0;

        bm_tns_dmrg_desc gpu_d = *desc;
        gpu_d.batch = gpu_b;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_dmrg_impl(ctx, cb, ctx->sync_scratch, &gpu_d, pin, 0u, mpo,
                              0u, pout, 0u, eout, 0u, swe, 0u, ent, 0u, nil, 0u,
                              0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        uint64_t sig = 0ull;
        if (!use_wait_ts) {
            sig = ++ctx->signal;
            [cb encodeSignalEvent:ctx->event value:sig];
        }
        [cb commit];

        const uint64_t t0 = bm_cpu_now_ns();
        bm_tns_dmrg_desc cpu_d = *desc;
        cpu_d.batch = cpu_b;
        const float *p_mpo =
            (desc->flags & BM_TNS_FLAG_MPO_BATCHED)
                ? (const float *)mpo.contents + (size_t)gpu_b * mpo_chain_f
                : (const float *)mpo.contents;
        const bm_status cpu_err = bm_tns_cpu_dmrg_range(
            &cpu_d, (const float *)pin.contents + (size_t)gpu_b * mps_chain_f,
            p_mpo, (float *)pout.contents + (size_t)gpu_b * mps_chain_f, c_e,
            c_sw, c_ent, 0u, cpu_b, params ? params->threads : 0u);
        const uint64_t t_cpu = bm_cpu_now_ns() - t0;

        uint64_t gns = 0ull;
        bm_status wait_st =
            wait_hetero_gpu_locked(ctx, cb, sig, use_wait_ts, &gns);
        const uint64_t t_wall = bm_cpu_now_ns() - t0;
        if (wait_st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return wait_st;
        }

        memcpy((float *)eout.contents + (size_t)gpu_b, c_e,
               st_e * sizeof(float));
        if (swe != nil) {
            memcpy((float *)swe.contents + (size_t)gpu_b * desc->n_sweeps, c_sw,
                   st_sw * sizeof(float));
        }
        if (ent != nil) {
            memcpy((float *)ent.contents + (size_t)gpu_b * (desc->L - 1u),
                   c_ent, st_ent * sizeof(float));
        }

        const gpu_tns_state s =
            *(const gpu_tns_state *)ctx->sync_scratch->_sh[SC_SH_STATE].contents;
        bm_status err = merge_err(state_to_status(&s), cpu_err);
        if (err == BM_OK) {
            const uint64_t lns =
                use_wait_ts ? measure_gpu_launch_ns(cb, t_wall, gns, t_cpu) : 0ull;
            hetero_record(ctx, TNS_OP_DMRG, key, gpu_b,
                          (double)work * (double)gpu_b / (double)desc->batch,
                          (double)work * (double)cpu_b / (double)desc->batch,
                          gns, t_cpu, lns, use_wait_ts);
            if (info != NULL) {
                double rms = 0.0, pk = 0.0, aux = 0.0;
                err = bm_tns_stats_f32((const float *)pout.contents,
                                       (size_t)desc->batch * mps_chain_f, 0,
                                       &rms, &pk);
                if (err == BM_OK) {
                    err = aux_mean_f32((const float *)eout.contents,
                                       desc->batch, 0, &aux);
                }
                if (err == BM_OK) {
                    info->gpu_items = gpu_b;
                    info->cpu_items = cpu_b;
                    info->output_rms = rms;
                    info->output_peak = pk;
                    info->aux_value = aux;
                    info->gpu_ns = (double)gns;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return err;
    }
}
