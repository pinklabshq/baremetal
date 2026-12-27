// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/fem.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice helpers defined in src/cpu_fem.c for whole-machine
// unified-memory execution.
__attribute__((visibility("hidden"))) void
bm_cpu_fem_vec_add_neon(float *dst, const float *src, size_t count,
                        uint32_t threads);

__attribute__((visibility("hidden"))) void
bm_cpu_fem_mass_add_neon(float *y, const float *u, const float *mass,
                         float alpha_m, uint32_t n_verts, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fem_tet_prep_range(uint32_t n_verts, const float *x0,
                          const uint32_t *tets, float rho, float *dm_inv_out,
                          float *vol_out, float *mass_out, int overwrite_mass,
                          uint32_t t_start, uint32_t t_end, uint32_t threads,
                          uint32_t *deg_out, uint32_t *oob_out,
                          double *vol_sum_out, uint32_t *vmin_out,
                          uint32_t *vmax_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fem_tet_neohookean_range(uint32_t n_verts, const float *x,
                                const uint32_t *tets, const float *dm_inv,
                                const float *vol, float mu, float lam,
                                const float *tet_lame, float *f_out,
                                int accumulate, uint32_t t_start,
                                uint32_t t_end, uint32_t threads,
                                int want_energy, double *energy_out,
                                uint32_t *vmin_out, uint32_t *vmax_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fem_tet_stiffness_range(uint32_t n_verts, const float *u,
                               const uint32_t *tets, const float *dm_inv,
                               const float *vol, float mu, float lam,
                               const float *tet_lame, float *y_out,
                               int accumulate, uint32_t t_start, uint32_t t_end,
                               uint32_t threads, uint32_t *vmin_out,
                               uint32_t *vmax_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fem_tet_diag_sym6_range(uint32_t n_verts, const uint32_t *tets,
                               const float *dm_inv, const float *vol, float mu,
                               float lam, const float *tet_lame,
                               float *sym6_out, int accumulate,
                               uint32_t t_start, uint32_t t_end,
                               uint32_t threads, uint32_t *vmin_out,
                               uint32_t *vmax_out);

__attribute__((visibility("hidden"))) void
bm_cpu_fem_diag_invert_sym6(uint32_t n_verts, const float *sym6,
                            const float *mass, float alpha_m,
                            float *diag_inv_out, uint32_t threads);

typedef struct bm_fem_cpu_bbox_plan {
    uint32_t n_parts;
    uint32_t t_lo[BM_FEM_MAX_THREADS];
    uint32_t t_hi[BM_FEM_MAX_THREADS];
    uint32_t v_lo[BM_FEM_MAX_THREADS];
    uint32_t v_hi[BM_FEM_MAX_THREADS];
    size_t buf_off[BM_FEM_MAX_THREADS];
    size_t total_floats;
    uint32_t oob_found;
} bm_fem_cpu_bbox_plan;

typedef struct bm_fem_cpu_staged {
    bm_fem_cpu_bbox_plan plan;
    float *sc;
    int sc_slot;
    uint32_t g_vlo;
    uint32_t g_vhi;
    uint32_t fpv;
} bm_fem_cpu_staged;

__attribute__((visibility("hidden"))) void
bm_cpu_fem_staged_release(bm_fem_cpu_staged *st);

__attribute__((visibility("hidden"))) void
bm_cpu_fem_staged_merge_release(bm_fem_cpu_staged *st, float *dst,
                                uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fem_tet_neohookean_stage(uint32_t n_verts, const float *x,
                                const uint32_t *tets, const float *dm_inv,
                                const float *vol, float mu, float lam,
                                const float *tet_lame, uint32_t t_start,
                                uint32_t t_end, uint32_t threads,
                                int want_energy, double *energy_out,
                                bm_fem_cpu_staged *staged_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fem_tet_stiffness_stage(uint32_t n_verts, const float *u,
                               const uint32_t *tets, const float *dm_inv,
                               const float *vol, float mu, float lam,
                               const float *tet_lame, uint32_t t_start,
                               uint32_t t_end, uint32_t threads,
                               bm_fem_cpu_staged *staged_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_fem_tet_diag_sym6_stage(uint32_t n_verts, const uint32_t *tets,
                               const float *dm_inv, const float *vol, float mu,
                               float lam, const float *tet_lame,
                               uint32_t t_start, uint32_t t_end,
                               uint32_t threads, bm_fem_cpu_staged *staged_out);

#define FEM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define FEM_HETERO_CAL_CALLS 6u
#define FEM_HETERO_RATE_WEIGHT 0.5
#define FEM_HETERO_SNAP_RATIO 1.10
#define FEM_HETERO_OH_CAP_NS 80000ull
#define FEM_HETERO_HYSTERESIS 0.02
#define FEM_HETERO_MIN_FRAC 0.50
#define FEM_HETERO_MAX_FRAC 0.98
#define FEM_MAX_ELEMS ((size_t)1u << 30)
#define FEM_RED_TG 256u
#define FEM_TET_TG 256u
#define FEM_KPT 5u
#define FEM_MAX_RED_GROUPS 1024u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_fem_mode m)
{
    return m >= BM_FEM_AUTO && m <= BM_FEM_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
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

static inline int check_mesh_dims(uint32_t n_verts, uint32_t n_tets)
{
    if (n_verts < 4u || n_tets < 1u) {
        return 0;
    }
    if ((size_t)n_verts > FEM_MAX_ELEMS / 9u ||
        (size_t)n_tets > FEM_MAX_ELEMS / 9u) {
        return 0;
    }
    return 1;
}

static int check_coloring_host(const bm_fem_tet_coloring *c, uint32_t n_verts,
                               uint32_t n_tets)
{
    if (c == NULL) {
        return 1;
    }
    if (c->n_verts != n_verts || c->n_tets != n_tets || c->n_colors == 0u ||
        c->n_colors > n_tets || c->color_offsets == NULL) {
        return 0;
    }
    if (c->color_offsets[0] != 0u || c->color_offsets[c->n_colors] != n_tets) {
        return 0;
    }
    for (uint32_t i = 0u; i < c->n_colors; i++) {
        if (c->color_offsets[i] > c->color_offsets[i + 1u]) {
            return 0;
        }
    }
    if (c->tet_order != NULL) {
        for (uint32_t k = 0u; k < n_tets; k++) {
            if (c->tet_order[k] >= n_tets) {
                return 0;
            }
        }
    }
    return 1;
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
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

static inline uint64_t shape_key_fem(uint32_t n_verts, uint32_t n_tets,
                                     uint32_t extra)
{
    uint64_t h = (uint64_t)n_verts * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)n_tets * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)extra * 0x94D049BB133111EBull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static inline uint32_t red_groups_for(uint32_t n_items)
{
    uint32_t g = (n_items + FEM_RED_TG * 4u - 1u) / (FEM_RED_TG * 4u);
    if (g < 1u) g = 1u;
    if (g > FEM_MAX_RED_GROUPS) g = FEM_MAX_RED_GROUPS;
    return g;
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs (100% Layout-Matched)
// ---------------------------------------------------------------------------

typedef struct gpu_fem_vec_p {
    uint32_t n;
    uint32_t pad0;
} gpu_fem_vec_p;

typedef struct gpu_fem_prep_p {
    uint32_t n_verts;
    uint32_t t_start;
    uint32_t t_end;
    float rho;
} gpu_fem_prep_p;

typedef struct gpu_fem_prep_state {
    uint32_t deg_tets;
    uint32_t oob_tets;
    float vol_hi;
    float vol_lo;
} gpu_fem_prep_state;

typedef struct gpu_fem_nh_p {
    uint32_t n_verts;
    uint32_t t_start;
    uint32_t t_end;
    uint32_t flags; // bit0=per_tet_lame, bit1=want_energy, bit2=use_order
    float mu;
    float lambda;
    uint32_t n_groups;
    uint32_t pad0;
} gpu_fem_nh_p;

typedef struct gpu_fem_stiff_p {
    uint32_t n_verts;
    uint32_t t_start;
    uint32_t t_end;
    uint32_t flags; // bit0=per_tet_lame, bit1=use_order, bit2=check_pcg_conv
    float mu;
    float lambda;
    float alpha_m;
    uint32_t pad0;
} gpu_fem_stiff_p;

typedef struct gpu_fem_diag_inv_p {
    uint32_t n_verts;
    uint32_t has_mass;
    float alpha_m;
    uint32_t pad0;
} gpu_fem_diag_inv_p;

typedef struct gpu_fem_pcg_state {
    float rz_hi;
    float rz_lo;
    float pq_hi;
    float pq_lo;
    float r_hi;
    float r_lo;
    float r0_hi;
    float r0_lo;
    float tol2;
    float alpha;
    float beta;
    uint32_t converged;
    uint32_t iters_done;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
    uint32_t ind_t[4];  // offset 64: indirect args for stiff_atomic
    uint32_t ind_v[4];  // offset 80: indirect args for mask_pq / update_urz
    uint32_t ind_vf[4]; // offset 96: indirect args for update_p_zero_q
    uint32_t ind_1[4];  // offset 112: indirect args for alpha / beta
} gpu_fem_pcg_state;

typedef struct gpu_fem_pcg_p {
    uint32_t n_verts;
    uint32_t flags; // bit0=has_fixed, bit1=has_ubc, bit2=has_mass, bit3=fixed_iters, bit4=has_q
    float alpha_m;
    float rtol2;
    uint32_t n_groups;
    uint32_t tet_groups;
    uint32_t vec_groups;
    uint32_t pad0;
} gpu_fem_pcg_p;

typedef struct gpu_fem_exp_p {
    uint32_t n_verts;
    uint32_t flags; // bit0=has_fixed, bit1=has_fext, bit2=zero_f, bit3=want_ke
    float dt;
    float damp;
    float gx;
    float gy;
    float gz;
    uint32_t n_groups;
} gpu_fem_exp_p;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal 3.1 Shaders (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *fem_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct VecP { uint n; uint pad0; };\n"
        "struct PrepP { uint n_verts; uint t_start; uint t_end; float rho; };\n"
        "struct PrepState { atomic_uint deg_tets; atomic_uint oob_tets; float vol_hi; float vol_lo; };\n"
        "struct NhP {\n"
        "    uint n_verts; uint t_start; uint t_end; uint flags;\n"
        "    float mu; float lambda; uint n_groups; uint pad0;\n"
        "};\n"
        "struct StiffP {\n"
        "    uint n_verts; uint t_start; uint t_end; uint flags;\n"
        "    float mu; float lambda; float alpha_m; uint pad0;\n"
        "};\n"
        "struct DiagInvP { uint n_verts; uint has_mass; float alpha_m; uint pad0; };\n"
        "struct PcgState {\n"
        "    float rz_hi, rz_lo, pq_hi, pq_lo;\n"
        "    float r_hi, r_lo, r0_hi, r0_lo;\n"
        "    float tol2, alpha, beta;\n"
        "    uint converged, iters_done, pad0, pad1, pad2;\n"
        "    uint ind_t[4];\n"
        "    uint ind_v[4];\n"
        "    uint ind_vf[4];\n"
        "    uint ind_1[4];\n"
        "};\n"
        "struct PcgP {\n"
        "    uint n_verts; uint flags; float alpha_m; float rtol2;\n"
        "    uint n_groups; uint tet_groups; uint vec_groups; uint pad0;\n"
        "};\n"
        "struct ExpP {\n"
        "    uint n_verts; uint flags; float dt; float damp;\n"
        "    float gx; float gy; float gz; uint n_groups;\n"
        "};\n"
        "\n"
        "static inline float2 two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float bb = s - a;\n"
        "    float e = (a - (s - bb)) + (b - bb);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 dd_add(float2 a, float b) {\n"
        "    float2 s = two_sum(a.x, b);\n"
        "    return two_sum(s.x, a.y + s.y);\n"
        "}\n"
        "static inline float2 dd_add2(float2 a, float2 b) {\n"
        "    float2 s = two_sum(a.x, b.x);\n"
        "    return two_sum(s.x, (a.y + b.y) + s.y);\n"
        "}\n"
        "static inline float2 simd_dd_sum(float2 v) {\n"
        "    for (ushort d = 16; d > 0; d >>= 1) {\n"
        "        float2 o = float2(simd_shuffle_down(v.x, d), simd_shuffle_down(v.y, d));\n"
        "        v = dd_add2(v, o);\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "static inline void atomic_add_f32(device atomic<float> *dst, float val) {\n"
        "    atomic_fetch_add_explicit(dst, val, memory_order_relaxed);\n"
        "}\n"
        "static inline void atomic_add3_f32(device atomic<float> *dst, uint v, float3 f) {\n"
        "    ulong b = ulong(v) * 3ul;\n"
        "    atomic_add_f32(&dst[b + 0ul], f.x);\n"
        "    atomic_add_f32(&dst[b + 1ul], f.y);\n"
        "    atomic_add_f32(&dst[b + 2ul], f.z);\n"
        "}\n"
        "static inline void ring8_add3(uint v, float3 f, thread uint *cv, thread float3 *cf,\n"
        "                              thread uint &n_used, thread uint &evict,\n"
        "                              device atomic<float> *dst) {\n"
        "    for (uint i = 0u; i < 8u; i++) {\n"
        "        if (cv[i] == v) { cf[i] += f; return; }\n"
        "    }\n"
        "    if (n_used < 8u) {\n"
        "        cv[n_used] = v; cf[n_used] = f; n_used++; return;\n"
        "    }\n"
        "    uint s = evict & 7u; evict++;\n"
        "    atomic_add3_f32(dst, cv[s], cf[s]);\n"
        "    cv[s] = v; cf[s] = f;\n"
        "}\n"
        "\n"
        "kernel void fem_zero_f32(device float *buf [[buffer(0)]],\n"
        "                         constant VecP &P [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < P.n) buf[gid] = 0.0f;\n"
        "}\n"
        "kernel void fem_add_f32(device float *dst [[buffer(0)]],\n"
        "                        device const float *src [[buffer(1)]],\n"
        "                        constant VecP &P [[buffer(2)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < P.n) dst[gid] += src[gid];\n"
        "}\n"
        "\n"
        "kernel void fem_prep_clear(device PrepState *st [[buffer(0)]],\n"
        "                           uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid == 0u) {\n"
        "        atomic_store_explicit(&st->deg_tets, 0u, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->oob_tets, 0u, memory_order_relaxed);\n"
        "        st->vol_hi = 0.0f;\n"
        "        st->vol_lo = 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_tet_prep_f32(\n"
        "    device const float *x0 [[buffer(0)]],\n"
        "    device const uint *tets [[buffer(1)]],\n"
        "    device float *dm_inv [[buffer(2)]],\n"
        "    device float *vol [[buffer(3)]],\n"
        "    device atomic<float> *mass [[buffer(4)]],\n"
        "    device PrepState *st [[buffer(5)]],\n"
        "    device float2 *vol_part [[buffer(6)]],\n"
        "    constant PrepP &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint tid_g [[threadgroup_position_in_grid]],\n"
        "    uint n_g [[threadgroups_per_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg_sum[8];\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    uint deg = 0u, oob = 0u;\n"
        "    uint cnt = P.t_end - P.t_start;\n"
        "    uint stride = n_g * 256u;\n"
        "    float rho_q = 0.25f * P.rho;\n"
        "    for (uint off = gid; off < cnt; off += stride) {\n"
        "        uint e = P.t_start + off;\n"
        "        uint i0 = tets[4u * e + 0u];\n"
        "        uint i1 = tets[4u * e + 1u];\n"
        "        uint i2 = tets[4u * e + 2u];\n"
        "        uint i3 = tets[4u * e + 3u];\n"
        "        device float *dm = dm_inv + ulong(e) * 9ul;\n"
        "        if (i0 >= P.n_verts || i1 >= P.n_verts || i2 >= P.n_verts || i3 >= P.n_verts) {\n"
        "            oob++;\n"
        "            vol[e] = 0.0f;\n"
        "            for (uint k = 0u; k < 9u; k++) dm[k] = 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        float3 p0 = float3(x0[3ul*i0], x0[3ul*i0+1ul], x0[3ul*i0+2ul]);\n"
        "        float3 e1 = float3(x0[3ul*i1], x0[3ul*i1+1ul], x0[3ul*i1+2ul]) - p0;\n"
        "        float3 e2 = float3(x0[3ul*i2], x0[3ul*i2+1ul], x0[3ul*i2+2ul]) - p0;\n"
        "        float3 e3 = float3(x0[3ul*i3], x0[3ul*i3+1ul], x0[3ul*i3+2ul]) - p0;\n"
        "        float3 c0 = cross(e2, e3);\n"
        "        float det = dot(e1, c0);\n"
        "        float ve = det * (1.0f / 6.0f);\n"
        "        if (!isfinite(det) || !(ve > 0.0f) || !isfinite(ve)) {\n"
        "            deg++;\n"
        "            vol[e] = isfinite(ve) ? ve : 0.0f;\n"
        "            for (uint k = 0u; k < 9u; k++) dm[k] = 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        float inv_det = 1.0f / det;\n"
        "        float3 c1 = cross(e3, e1);\n"
        "        float3 c2 = cross(e1, e2);\n"
        "        dm[0] = c0.x * inv_det; dm[1] = c0.y * inv_det; dm[2] = c0.z * inv_det;\n"
        "        dm[3] = c1.x * inv_det; dm[4] = c1.y * inv_det; dm[5] = c1.z * inv_det;\n"
        "        dm[6] = c2.x * inv_det; dm[7] = c2.y * inv_det; dm[8] = c2.z * inv_det;\n"
        "        vol[e] = ve;\n"
        "        acc = dd_add(acc, ve);\n"
        "        float mq = rho_q * ve;\n"
        "        atomic_add_f32(&mass[i0], mq);\n"
        "        atomic_add_f32(&mass[i1], mq);\n"
        "        atomic_add_f32(&mass[i2], mq);\n"
        "        atomic_add_f32(&mass[i3], mq);\n"
        "    }\n"
        "    uint dg = simd_sum(deg);\n"
        "    uint ob = simd_sum(oob);\n"
        "    if (sgl == 0u) {\n"
        "        if (dg > 0u) atomic_fetch_add_explicit(&st->deg_tets, dg, memory_order_relaxed);\n"
        "        if (ob > 0u) atomic_fetch_add_explicit(&st->oob_tets, ob, memory_order_relaxed);\n"
        "    }\n"
        "    acc = simd_dd_sum(acc);\n"
        "    if (sgl == 0u) tg_sum[sg] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f, 0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, tg_sum[s]);\n"
        "        vol_part[tid_g] = tot;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_prep_finalize_f32(\n"
        "    device PrepState *st [[buffer(0)]],\n"
        "    device const float2 *vol_part [[buffer(1)]],\n"
        "    device uint *summary_out [[buffer(2)]],\n"
        "    constant uint2 &info [[buffer(3)]], // x=n_groups, y=write_summary\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg[8];\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint i = lid; i < info.x; i += 256u) acc = dd_add2(acc, vol_part[i]);\n"
        "    acc = simd_dd_sum(acc);\n"
        "    if (sgl == 0u) tg[sg] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f, 0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, tg[s]);\n"
        "        st->vol_hi = tot.x;\n"
        "        st->vol_lo = tot.y;\n"
        "        if (info.y != 0u) {\n"
        "            summary_out[0] = atomic_load_explicit(&st->deg_tets, memory_order_relaxed);\n"
        "            summary_out[1] = atomic_load_explicit(&st->oob_tets, memory_order_relaxed);\n"
        "            summary_out[2] = 0u;\n"
        "            summary_out[3] = 0u;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float eval_nh_tet(\n"
        "    uint e, uint n_verts, device const float *x, device const uint *tets,\n"
        "    device const float *dm_inv, device const float *vol,\n"
        "    device const float *tet_lame, float mu_g, float lam_g, bool per_lame,\n"
        "    thread uint4 &vi, thread float3 &f1, thread float3 &f2, thread float3 &f3) {\n"
        "    uint i0 = tets[4u * e + 0u];\n"
        "    uint i1 = tets[4u * e + 1u];\n"
        "    uint i2 = tets[4u * e + 2u];\n"
        "    uint i3 = tets[4u * e + 3u];\n"
        "    vi = uint4(i0, i1, i2, i3);\n"
        "    if (i0 >= n_verts || i1 >= n_verts || i2 >= n_verts || i3 >= n_verts) {\n"
        "        f1 = f2 = f3 = float3(0.0f);\n"
        "        return 0.0f;\n"
        "    }\n"
        "    float3 p0 = float3(x[3ul*i0], x[3ul*i0+1ul], x[3ul*i0+2ul]);\n"
        "    float3 d0 = float3(x[3ul*i1], x[3ul*i1+1ul], x[3ul*i1+2ul]) - p0;\n"
        "    float3 d1 = float3(x[3ul*i2], x[3ul*i2+1ul], x[3ul*i2+2ul]) - p0;\n"
        "    float3 d2 = float3(x[3ul*i3], x[3ul*i3+1ul], x[3ul*i3+2ul]) - p0;\n"
        "    device const float *m = dm_inv + ulong(e) * 9ul;\n"
        "    float m00 = m[0], m01 = m[1], m02 = m[2];\n"
        "    float m10 = m[3], m11 = m[4], m12 = m[5];\n"
        "    float m20 = m[6], m21 = m[7], m22 = m[8];\n"
        "    float3 fc0 = fma(d0, m00, fma(d1, m10, d2 * m20));\n"
        "    float3 fc1 = fma(d0, m01, fma(d1, m11, d2 * m21));\n"
        "    float3 fc2 = fma(d0, m02, fma(d1, m12, d2 * m22));\n"
        "    float3 cof0 = cross(fc1, fc2);\n"
        "    float3 cof1 = cross(fc2, fc0);\n"
        "    float3 cof2 = cross(fc0, fc1);\n"
        "    float J = dot(fc0, cof0);\n"
        "    float jm1 = J - 1.0f;\n"
        "    float mu = per_lame ? tet_lame[2ul * e] : mu_g;\n"
        "    float lam = per_lame ? tet_lame[2ul * e + 1ul] : lam_g;\n"
        "    float lamt = lam + mu;\n"
        "    float sc = fma(lamt, jm1, -mu);\n"
        "    float3 P0 = fma(mu, fc0, sc * cof0);\n"
        "    float3 P1 = fma(mu, fc1, sc * cof1);\n"
        "    float3 P2 = fma(mu, fc2, sc * cof2);\n"
        "    float ve = vol[e];\n"
        "    float nv = -ve;\n"
        "    f1 = nv * fma(P0, m00, fma(P1, m01, P2 * m02));\n"
        "    f2 = nv * fma(P0, m10, fma(P1, m11, P2 * m12));\n"
        "    f3 = nv * fma(P0, m20, fma(P1, m21, P2 * m22));\n"
        "    float ic = dot(fc0, fc0) + dot(fc1, fc1) + dot(fc2, fc2);\n"
        "    float psi = 0.5f * mu * (ic - 3.0f) - mu * jm1 + 0.5f * lamt * jm1 * jm1;\n"
        "    return ve * psi;\n"
        "}\n"
        "\n"
        "kernel void fem_nh_atomic_f32(\n"
        "    device const float *x [[buffer(0)]],\n"
        "    device const uint *tets [[buffer(1)]],\n"
        "    device const float *dm_inv [[buffer(2)]],\n"
        "    device const float *vol [[buffer(3)]],\n"
        "    device const float *tet_lame [[buffer(4)]],\n"
        "    device atomic<float> *f_out [[buffer(5)]],\n"
        "    device float2 *e_part [[buffer(6)]],\n"
        "    constant NhP &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint tid_g [[threadgroup_position_in_grid]],\n"
        "    uint n_g [[threadgroups_per_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg[8];\n"
        "    bool per_lame = (P.flags & 1u) != 0u;\n"
        "    bool want_e = (P.flags & 2u) != 0u;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    uint cnt = P.t_end - P.t_start;\n"
        "    uint n_chunks = (cnt + 4u) / 5u;\n"
        "    uint stride = n_g * 256u;\n"
        "    for (uint ch = gid; ch < n_chunks; ch += stride) {\n"
        "        uint base = P.t_start + ch * 5u;\n"
        "        uint end = min(base + 5u, P.t_end);\n"
        "        uint cv[8] = {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,\n"
        "                      0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu};\n"
        "        float3 cf[8];\n"
        "        uint n_used = 0u, evict = 0u;\n"
        "        for (uint e = base; e < end; e++) {\n"
        "            uint4 vi; float3 f1, f2, f3;\n"
        "            float en = eval_nh_tet(e, P.n_verts, x, tets, dm_inv, vol, tet_lame,\n"
        "                                   P.mu, P.lambda, per_lame, vi, f1, f2, f3);\n"
        "            if (vi.x < P.n_verts && vi.y < P.n_verts && vi.z < P.n_verts && vi.w < P.n_verts) {\n"
        "                float3 f0 = -(f1 + f2 + f3);\n"
        "                ring8_add3(vi.x, f0, cv, cf, n_used, evict, f_out);\n"
        "                ring8_add3(vi.y, f1, cv, cf, n_used, evict, f_out);\n"
        "                ring8_add3(vi.z, f2, cv, cf, n_used, evict, f_out);\n"
        "                ring8_add3(vi.w, f3, cv, cf, n_used, evict, f_out);\n"
        "                if (want_e) acc = dd_add(acc, en);\n"
        "            }\n"
        "        }\n"
        "        for (uint i = 0u; i < n_used; i++) atomic_add3_f32(f_out, cv[i], cf[i]);\n"
        "    }\n"
        "    if (want_e) {\n"
        "        acc = simd_dd_sum(acc);\n"
        "        if (sgl == 0u) tg[sg] = acc;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            float2 tot = float2(0.0f, 0.0f);\n"
        "            for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, tg[s]);\n"
        "            e_part[tid_g] = tot;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_nh_atomic_noe_f32(\n"
        "    device const float *x [[buffer(0)]],\n"
        "    device const uint *tets [[buffer(1)]],\n"
        "    device const float *dm_inv [[buffer(2)]],\n"
        "    device const float *vol [[buffer(3)]],\n"
        "    device const float *tet_lame [[buffer(4)]],\n"
        "    device atomic<float> *f_out [[buffer(5)]],\n"
        "    constant NhP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint base = P.t_start + gid * 5u;\n"
        "    if (base >= P.t_end) return;\n"
        "    uint end = min(base + 5u, P.t_end);\n"
        "    bool per_lame = (P.flags & 1u) != 0u;\n"
        "    uint cv[8] = {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,\n"
        "                  0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu};\n"
        "    float3 cf[8];\n"
        "    uint n_used = 0u, evict = 0u;\n"
        "    for (uint e = base; e < end; e++) {\n"
        "        uint4 vi; float3 f1, f2, f3;\n"
        "        (void)eval_nh_tet(e, P.n_verts, x, tets, dm_inv, vol, tet_lame,\n"
        "                          P.mu, P.lambda, per_lame, vi, f1, f2, f3);\n"
        "        if (vi.x < P.n_verts && vi.y < P.n_verts && vi.z < P.n_verts && vi.w < P.n_verts) {\n"
        "            float3 f0 = -(f1 + f2 + f3);\n"
        "            ring8_add3(vi.x, f0, cv, cf, n_used, evict, f_out);\n"
        "            ring8_add3(vi.y, f1, cv, cf, n_used, evict, f_out);\n"
        "            ring8_add3(vi.z, f2, cv, cf, n_used, evict, f_out);\n"
        "            ring8_add3(vi.w, f3, cv, cf, n_used, evict, f_out);\n"
        "        }\n"
        "    }\n"
        "    for (uint i = 0u; i < n_used; i++) atomic_add3_f32(f_out, cv[i], cf[i]);\n"
        "}\n"
        "\n"
        "kernel void fem_nh_colored_f32(\n"
        "    device const float *x [[buffer(0)]],\n"
        "    device const uint *tets [[buffer(1)]],\n"
        "    device const float *dm_inv [[buffer(2)]],\n"
        "    device const float *vol [[buffer(3)]],\n"
        "    device const float *tet_lame [[buffer(4)]],\n"
        "    device const uint *tet_order [[buffer(5)]],\n"
        "    device float *f_out [[buffer(6)]],\n"
        "    device float2 *e_part [[buffer(7)]],\n"
        "    constant NhP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint tid_g [[threadgroup_position_in_grid]],\n"
        "    uint n_g [[threadgroups_per_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg[8];\n"
        "    bool per_lame = (P.flags & 1u) != 0u;\n"
        "    bool want_e = (P.flags & 2u) != 0u;\n"
        "    bool use_order = (P.flags & 4u) != 0u;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    uint cnt = P.t_end - P.t_start;\n"
        "    uint stride = n_g * 256u;\n"
        "    for (uint off = gid; off < cnt; off += stride) {\n"
        "        uint k = P.t_start + off;\n"
        "        uint e = use_order ? tet_order[k] : k;\n"
        "        uint4 vi; float3 f1, f2, f3;\n"
        "        float en = eval_nh_tet(e, P.n_verts, x, tets, dm_inv, vol, tet_lame,\n"
        "                               P.mu, P.lambda, per_lame, vi, f1, f2, f3);\n"
        "        if (vi.x < P.n_verts && vi.y < P.n_verts && vi.z < P.n_verts && vi.w < P.n_verts) {\n"
        "            float3 f0 = -(f1 + f2 + f3);\n"
        "            f_out[3ul*vi.x + 0ul] += f0.x; f_out[3ul*vi.x + 1ul] += f0.y; f_out[3ul*vi.x + 2ul] += f0.z;\n"
        "            f_out[3ul*vi.y + 0ul] += f1.x; f_out[3ul*vi.y + 1ul] += f1.y; f_out[3ul*vi.y + 2ul] += f1.z;\n"
        "            f_out[3ul*vi.z + 0ul] += f2.x; f_out[3ul*vi.z + 1ul] += f2.y; f_out[3ul*vi.z + 2ul] += f2.z;\n"
        "            f_out[3ul*vi.w + 0ul] += f3.x; f_out[3ul*vi.w + 1ul] += f3.y; f_out[3ul*vi.w + 2ul] += f3.z;\n"
        "            if (want_e) acc = dd_add(acc, en);\n"
        "        }\n"
        "    }\n"
        "    if (want_e) {\n"
        "        acc = simd_dd_sum(acc);\n"
        "        if (sgl == 0u) tg[sg] = acc;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            float2 tot = e_part[tid_g];\n"
        "            for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, tg[s]);\n"
        "            e_part[tid_g] = tot;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_reduce_dd_f32(\n"
        "    device const float2 *part [[buffer(0)]],\n"
        "    device float *out_f [[buffer(1)]],\n"
        "    device float2 *out_dd [[buffer(2)]],\n"
        "    constant uint2 &info [[buffer(3)]], // x=n_groups, y=write_f\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg[8];\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint i = lid; i < info.x; i += 256u) acc = dd_add2(acc, part[i]);\n"
        "    acc = simd_dd_sum(acc);\n"
        "    if (sgl == 0u) tg[sg] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f, 0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, tg[s]);\n"
        "        out_dd[0] = tot;\n"
        "        if (info.y != 0u) out_f[0] = tot.x + tot.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void eval_stiff_tet(\n"
        "    uint e, uint n_verts, device const float *u, device const uint *tets,\n"
        "    device const float *dm_inv, device const float *vol,\n"
        "    device const float *tet_lame, float mu_g, float lam_g, bool per_lame,\n"
        "    thread uint4 &vi, thread float3 &y1, thread float3 &y2, thread float3 &y3) {\n"
        "    uint i0 = tets[4u * e + 0u];\n"
        "    uint i1 = tets[4u * e + 1u];\n"
        "    uint i2 = tets[4u * e + 2u];\n"
        "    uint i3 = tets[4u * e + 3u];\n"
        "    vi = uint4(i0, i1, i2, i3);\n"
        "    if (i0 >= n_verts || i1 >= n_verts || i2 >= n_verts || i3 >= n_verts) {\n"
        "        y1 = y2 = y3 = float3(0.0f);\n"
        "        return;\n"
        "    }\n"
        "    float3 u0 = float3(u[3ul*i0], u[3ul*i0+1ul], u[3ul*i0+2ul]);\n"
        "    float3 d0 = float3(u[3ul*i1], u[3ul*i1+1ul], u[3ul*i1+2ul]) - u0;\n"
        "    float3 d1 = float3(u[3ul*i2], u[3ul*i2+1ul], u[3ul*i2+2ul]) - u0;\n"
        "    float3 d2 = float3(u[3ul*i3], u[3ul*i3+1ul], u[3ul*i3+2ul]) - u0;\n"
        "    device const float *m = dm_inv + ulong(e) * 9ul;\n"
        "    float m00 = m[0], m01 = m[1], m02 = m[2];\n"
        "    float m10 = m[3], m11 = m[4], m12 = m[5];\n"
        "    float m20 = m[6], m21 = m[7], m22 = m[8];\n"
        "    float3 gc0 = fma(d0, m00, fma(d1, m10, d2 * m20));\n"
        "    float3 gc1 = fma(d0, m01, fma(d1, m11, d2 * m21));\n"
        "    float3 gc2 = fma(d0, m02, fma(d1, m12, d2 * m22));\n"
        "    float mu = per_lame ? tet_lame[2ul * e] : mu_g;\n"
        "    float lam = per_lame ? tet_lame[2ul * e + 1ul] : lam_g;\n"
        "    float ltr = lam * (gc0.x + gc1.y + gc2.z);\n"
        "    float s00 = fma(2.0f * mu, gc0.x, ltr);\n"
        "    float s11 = fma(2.0f * mu, gc1.y, ltr);\n"
        "    float s22 = fma(2.0f * mu, gc2.z, ltr);\n"
        "    float s01 = mu * (gc1.x + gc0.y);\n"
        "    float s02 = mu * (gc2.x + gc0.z);\n"
        "    float s12 = mu * (gc2.y + gc1.z);\n"
        "    float ve = vol[e];\n"
        "    float3 sc0 = float3(s00, s01, s02);\n"
        "    float3 sc1 = float3(s01, s11, s12);\n"
        "    float3 sc2 = float3(s02, s12, s22);\n"
        "    y1 = ve * fma(sc0, m00, fma(sc1, m01, sc2 * m02));\n"
        "    y2 = ve * fma(sc0, m10, fma(sc1, m11, sc2 * m12));\n"
        "    y3 = ve * fma(sc0, m20, fma(sc1, m21, sc2 * m22));\n"
        "}\n"
        "\n"
        "kernel void fem_stiff_atomic_f32(\n"
        "    device const float *u [[buffer(0)]],\n"
        "    device const uint *tets [[buffer(1)]],\n"
        "    device const float *dm_inv [[buffer(2)]],\n"
        "    device const float *vol [[buffer(3)]],\n"
        "    device const float *tet_lame [[buffer(4)]],\n"
        "    device atomic<float> *y_out [[buffer(5)]],\n"
        "    device const PcgState *pcg_st [[buffer(6)]],\n"
        "    constant StiffP &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if ((P.flags & 4u) != 0u && pcg_st->converged != 0u) return;\n"
        "    uint base = P.t_start + gid * 5u;\n"
        "    if (base >= P.t_end) return;\n"
        "    uint end = min(base + 5u, P.t_end);\n"
        "    bool per_lame = (P.flags & 1u) != 0u;\n"
        "    uint cv[8] = {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,\n"
        "                  0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu};\n"
        "    float3 cf[8];\n"
        "    uint n_used = 0u, evict = 0u;\n"
        "    for (uint e = base; e < end; e++) {\n"
        "        uint4 vi; float3 y1, y2, y3;\n"
        "        eval_stiff_tet(e, P.n_verts, u, tets, dm_inv, vol, tet_lame,\n"
        "                       P.mu, P.lambda, per_lame, vi, y1, y2, y3);\n"
        "        if (vi.x < P.n_verts && vi.y < P.n_verts && vi.z < P.n_verts && vi.w < P.n_verts) {\n"
        "            float3 y0 = -(y1 + y2 + y3);\n"
        "            ring8_add3(vi.x, y0, cv, cf, n_used, evict, y_out);\n"
        "            ring8_add3(vi.y, y1, cv, cf, n_used, evict, y_out);\n"
        "            ring8_add3(vi.z, y2, cv, cf, n_used, evict, y_out);\n"
        "            ring8_add3(vi.w, y3, cv, cf, n_used, evict, y_out);\n"
        "        }\n"
        "    }\n"
        "    for (uint i = 0u; i < n_used; i++) atomic_add3_f32(y_out, cv[i], cf[i]);\n"
        "}\n"
        "\n"
        "kernel void fem_stiff_colored_f32(\n"
        "    device const float *u [[buffer(0)]],\n"
        "    device const uint *tets [[buffer(1)]],\n"
        "    device const float *dm_inv [[buffer(2)]],\n"
        "    device const float *vol [[buffer(3)]],\n"
        "    device const float *tet_lame [[buffer(4)]],\n"
        "    device const uint *tet_order [[buffer(5)]],\n"
        "    device float *y_out [[buffer(6)]],\n"
        "    device const PcgState *pcg_st [[buffer(7)]],\n"
        "    constant StiffP &P [[buffer(8)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if ((P.flags & 4u) != 0u && pcg_st->converged != 0u) return;\n"
        "    uint k = P.t_start + gid;\n"
        "    if (k >= P.t_end) return;\n"
        "    uint e = ((P.flags & 2u) != 0u) ? tet_order[k] : k;\n"
        "    uint4 vi; float3 y1, y2, y3;\n"
        "    eval_stiff_tet(e, P.n_verts, u, tets, dm_inv, vol, tet_lame,\n"
        "                   P.mu, P.lambda, (P.flags & 1u) != 0u, vi, y1, y2, y3);\n"
        "    if (vi.x < P.n_verts && vi.y < P.n_verts && vi.z < P.n_verts && vi.w < P.n_verts) {\n"
        "        float3 y0 = -(y1 + y2 + y3);\n"
        "        y_out[3ul*vi.x + 0ul] += y0.x; y_out[3ul*vi.x + 1ul] += y0.y; y_out[3ul*vi.x + 2ul] += y0.z;\n"
        "        y_out[3ul*vi.y + 0ul] += y1.x; y_out[3ul*vi.y + 1ul] += y1.y; y_out[3ul*vi.y + 2ul] += y1.z;\n"
        "        y_out[3ul*vi.z + 0ul] += y2.x; y_out[3ul*vi.z + 1ul] += y2.y; y_out[3ul*vi.z + 2ul] += y2.z;\n"
        "        y_out[3ul*vi.w + 0ul] += y3.x; y_out[3ul*vi.w + 1ul] += y3.y; y_out[3ul*vi.w + 2ul] += y3.z;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_mass_add_f32(\n"
        "    device float *y [[buffer(0)]],\n"
        "    device const float *u [[buffer(1)]],\n"
        "    device const float *mass [[buffer(2)]],\n"
        "    constant StiffP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_verts) return;\n"
        "    float w = P.alpha_m * mass[gid];\n"
        "    ulong b = ulong(gid) * 3ul;\n"
        "    y[b + 0ul] = fma(w, u[b + 0ul], y[b + 0ul]);\n"
        "    y[b + 1ul] = fma(w, u[b + 1ul], y[b + 1ul]);\n"
        "    y[b + 2ul] = fma(w, u[b + 2ul], y[b + 2ul]);\n"
        "}\n"
        "\n"
        "static inline void atomic_add6_f32(device atomic<float> *s6, uint v,\n"
        "                                   float3 lo, float3 hi) {\n"
        "    ulong b = ulong(v) * 6ul;\n"
        "    atomic_add_f32(&s6[b + 0ul], lo.x);\n"
        "    atomic_add_f32(&s6[b + 1ul], lo.y);\n"
        "    atomic_add_f32(&s6[b + 2ul], lo.z);\n"
        "    atomic_add_f32(&s6[b + 3ul], hi.x);\n"
        "    atomic_add_f32(&s6[b + 4ul], hi.y);\n"
        "    atomic_add_f32(&s6[b + 5ul], hi.z);\n"
        "}\n"
        "static inline void ring8_add_diag(uint v, float vmu, float vlm, float3 g,\n"
        "                                  thread uint *cv, thread float3 *clo,\n"
        "                                  thread float3 *chi, thread uint &n_used,\n"
        "                                  thread uint &evict, device atomic<float> *s6) {\n"
        "    float sm = vmu * dot(g, g);\n"
        "    float3 lo = float3(fma(vlm * g.x, g.x, sm), vlm * g.x * g.y, vlm * g.x * g.z);\n"
        "    float3 hi = float3(fma(vlm * g.y, g.y, sm), vlm * g.y * g.z, fma(vlm * g.z, g.z, sm));\n"
        "    for (uint i = 0u; i < 8u; i++) {\n"
        "        if (cv[i] == v) { clo[i] += lo; chi[i] += hi; return; }\n"
        "    }\n"
        "    if (n_used < 8u) {\n"
        "        cv[n_used] = v; clo[n_used] = lo; chi[n_used] = hi; n_used++; return;\n"
        "    }\n"
        "    uint s = evict & 7u; evict++;\n"
        "    atomic_add6_f32(s6, cv[s], clo[s], chi[s]);\n"
        "    cv[s] = v; clo[s] = lo; chi[s] = hi;\n"
        "}\n"
        "\n"
        "kernel void fem_diag_atomic_f32(\n"
        "    device const uint *tets [[buffer(0)]],\n"
        "    device const float *dm_inv [[buffer(1)]],\n"
        "    device const float *vol [[buffer(2)]],\n"
        "    device const float *tet_lame [[buffer(3)]],\n"
        "    device atomic<float> *sym6 [[buffer(4)]],\n"
        "    constant StiffP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint base = P.t_start + gid * 5u;\n"
        "    if (base >= P.t_end) return;\n"
        "    uint end = min(base + 5u, P.t_end);\n"
        "    bool per_lame = (P.flags & 1u) != 0u;\n"
        "    uint cv[8] = {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,\n"
        "                  0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu};\n"
        "    float3 clo[8], chi[8];\n"
        "    uint n_used = 0u, evict = 0u;\n"
        "    for (uint e = base; e < end; e++) {\n"
        "        uint i0 = tets[4u * e + 0u], i1 = tets[4u * e + 1u];\n"
        "        uint i2 = tets[4u * e + 2u], i3 = tets[4u * e + 3u];\n"
        "        if (i0 >= P.n_verts || i1 >= P.n_verts || i2 >= P.n_verts || i3 >= P.n_verts) continue;\n"
        "        device const float *m = dm_inv + ulong(e) * 9ul;\n"
        "        float3 g1 = float3(m[0], m[1], m[2]);\n"
        "        float3 g2 = float3(m[3], m[4], m[5]);\n"
        "        float3 g3 = float3(m[6], m[7], m[8]);\n"
        "        float3 g0 = -(g1 + g2 + g3);\n"
        "        float mu = per_lame ? tet_lame[2ul * e] : P.mu;\n"
        "        float lam = per_lame ? tet_lame[2ul * e + 1ul] : P.lambda;\n"
        "        float ve = vol[e];\n"
        "        float vmu = ve * mu, vlm = ve * (lam + mu);\n"
        "        ring8_add_diag(i0, vmu, vlm, g0, cv, clo, chi, n_used, evict, sym6);\n"
        "        ring8_add_diag(i1, vmu, vlm, g1, cv, clo, chi, n_used, evict, sym6);\n"
        "        ring8_add_diag(i2, vmu, vlm, g2, cv, clo, chi, n_used, evict, sym6);\n"
        "        ring8_add_diag(i3, vmu, vlm, g3, cv, clo, chi, n_used, evict, sym6);\n"
        "    }\n"
        "    for (uint i = 0u; i < n_used; i++) atomic_add6_f32(sym6, cv[i], clo[i], chi[i]);\n"
        "}\n"
        "\n"
        "kernel void fem_diag_invert_f32(\n"
        "    device const float *sym6 [[buffer(0)]],\n"
        "    device const float *mass [[buffer(1)]],\n"
        "    device float *diag_inv [[buffer(2)]],\n"
        "    constant DiagInvP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_verts) return;\n"
        "    ulong sb = ulong(gid) * 6ul;\n"
        "    float ms = (P.has_mass != 0u && P.alpha_m > 0.0f) ? (P.alpha_m * mass[gid]) : 0.0f;\n"
        "    float a = sym6[sb + 0ul] + ms;\n"
        "    float d = sym6[sb + 1ul];\n"
        "    float e = sym6[sb + 2ul];\n"
        "    float b = sym6[sb + 3ul] + ms;\n"
        "    float f = sym6[sb + 4ul];\n"
        "    float g = sym6[sb + 5ul] + ms;\n"
        "    float c00 = fma(b, g, -f * f);\n"
        "    float c11 = fma(a, g, -e * e);\n"
        "    float c22 = fma(a, b, -d * d);\n"
        "    float c01 = fma(e, f, -d * g);\n"
        "    float c02 = fma(d, f, -b * e);\n"
        "    float c12 = fma(d, e, -a * f);\n"
        "    float det = fma(a, c00, fma(d, c01, e * c02));\n"
        "    float tr = fabs(a) + fabs(b) + fabs(g);\n"
        "    float scale = tr * tr * tr;\n"
        "    ulong ob = ulong(gid) * 9ul;\n"
        "    if (isfinite(det) && det > 1e-24f * scale && det > 0.0f) {\n"
        "        float inv = 1.0f / det;\n"
        "        float v01 = c01 * inv, v02 = c02 * inv, v12 = c12 * inv;\n"
        "        diag_inv[ob + 0ul] = c00 * inv; diag_inv[ob + 1ul] = v01; diag_inv[ob + 2ul] = v02;\n"
        "        diag_inv[ob + 3ul] = v01; diag_inv[ob + 4ul] = c11 * inv; diag_inv[ob + 5ul] = v12;\n"
        "        diag_inv[ob + 6ul] = v02; diag_inv[ob + 7ul] = v12; diag_inv[ob + 8ul] = c22 * inv;\n"
        "    } else {\n"
        "        diag_inv[ob + 0ul] = (a > 1e-24f) ? (1.0f / a) : 1.0f;\n"
        "        diag_inv[ob + 1ul] = 0.0f; diag_inv[ob + 2ul] = 0.0f;\n"
        "        diag_inv[ob + 3ul] = 0.0f;\n"
        "        diag_inv[ob + 4ul] = (b > 1e-24f) ? (1.0f / b) : 1.0f;\n"
        "        diag_inv[ob + 5ul] = 0.0f;\n"
        "        diag_inv[ob + 6ul] = 0.0f; diag_inv[ob + 7ul] = 0.0f;\n"
        "        diag_inv[ob + 8ul] = (g > 1e-24f) ? (1.0f / g) : 1.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_pcg_init_u_f32(\n"
        "    device const uchar *fixed [[buffer(0)]],\n"
        "    device const float *u_bc [[buffer(1)]],\n"
        "    device float *u_out [[buffer(2)]],\n"
        "    device float *q_buf [[buffer(3)]],\n"
        "    device PcgState *st [[buffer(4)]],\n"
        "    constant PcgP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid == 0u) {\n"
        "        st->rz_hi = st->rz_lo = st->pq_hi = st->pq_lo = 0.0f;\n"
        "        st->r_hi = st->r_lo = st->r0_hi = st->r0_lo = 0.0f;\n"
        "        st->tol2 = st->alpha = st->beta = 0.0f;\n"
        "        st->converged = 0u; st->iters_done = 0u;\n"
        "    }\n"
        "    if (gid >= P.n_verts) return;\n"
        "    ulong b = ulong(gid) * 3ul;\n"
        "    bool is_fix = ((P.flags & 1u) != 0u) && (fixed[gid] != 0u);\n"
        "    bool has_bc = (P.flags & 2u) != 0u;\n"
        "    if (is_fix && has_bc) {\n"
        "        u_out[b] = u_bc[b]; u_out[b + 1ul] = u_bc[b + 1ul]; u_out[b + 2ul] = u_bc[b + 2ul];\n"
        "    } else {\n"
        "        u_out[b] = 0.0f; u_out[b + 1ul] = 0.0f; u_out[b + 2ul] = 0.0f;\n"
        "    }\n"
        "    q_buf[b] = 0.0f; q_buf[b + 1ul] = 0.0f; q_buf[b + 2ul] = 0.0f;\n"
        "}\n"
        "\n"
        "kernel void fem_pcg_init_vecs_f32(\n"
        "    device const uchar *fixed [[buffer(0)]],\n"
        "    device const float *rhs [[buffer(1)]],\n"
        "    device const float *diag_inv [[buffer(2)]],\n"
        "    device float *q_buf [[buffer(3)]],\n"
        "    device float *r_buf [[buffer(4)]],\n"
        "    device float *z_buf [[buffer(5)]],\n"
        "    device float *p_buf [[buffer(6)]],\n"
        "    device float2 *part_a [[buffer(7)]],\n"
        "    device float2 *part_b [[buffer(8)]],\n"
        "    constant PcgP &P [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint tid_g [[threadgroup_position_in_grid]],\n"
        "    uint n_g [[threadgroups_per_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tga[8], tgb[8];\n"
        "    float2 ar2 = float2(0.0f), arz = float2(0.0f);\n"
        "    bool has_fix = (P.flags & 1u) != 0u;\n"
        "    bool has_q = (P.flags & 16u) != 0u;\n"
        "    uint stride = n_g * 256u;\n"
        "    for (uint v = gid; v < P.n_verts; v += stride) {\n"
        "        ulong b = ulong(v) * 3ul;\n"
        "        if (has_fix && fixed[v] != 0u) {\n"
        "            r_buf[b] = r_buf[b+1ul] = r_buf[b+2ul] = 0.0f;\n"
        "            z_buf[b] = z_buf[b+1ul] = z_buf[b+2ul] = 0.0f;\n"
        "            p_buf[b] = p_buf[b+1ul] = p_buf[b+2ul] = 0.0f;\n"
        "            q_buf[b] = q_buf[b+1ul] = q_buf[b+2ul] = 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        float3 rv = float3(rhs[b], rhs[b+1ul], rhs[b+2ul]);\n"
        "        if (has_q) rv -= float3(q_buf[b], q_buf[b+1ul], q_buf[b+2ul]);\n"
        "        q_buf[b] = q_buf[b+1ul] = q_buf[b+2ul] = 0.0f;\n"
        "        r_buf[b] = rv.x; r_buf[b+1ul] = rv.y; r_buf[b+2ul] = rv.z;\n"
        "        device const float *D = diag_inv + ulong(v) * 9ul;\n"
        "        float3 zv = float3(\n"
        "            fma(D[0], rv.x, fma(D[1], rv.y, D[2] * rv.z)),\n"
        "            fma(D[3], rv.x, fma(D[4], rv.y, D[5] * rv.z)),\n"
        "            fma(D[6], rv.x, fma(D[7], rv.y, D[8] * rv.z)));\n"
        "        z_buf[b] = zv.x; z_buf[b+1ul] = zv.y; z_buf[b+2ul] = zv.z;\n"
        "        p_buf[b] = zv.x; p_buf[b+1ul] = zv.y; p_buf[b+2ul] = zv.z;\n"
        "        ar2 = dd_add(ar2, dot(rv, rv));\n"
        "        arz = dd_add(arz, dot(rv, zv));\n"
        "    }\n"
        "    ar2 = simd_dd_sum(ar2); arz = simd_dd_sum(arz);\n"
        "    if (sgl == 0u) { tga[sg] = ar2; tgb[sg] = arz; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 ta = float2(0.0f), tb = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) { ta = dd_add2(ta, tga[s]); tb = dd_add2(tb, tgb[s]); }\n"
        "        part_a[tid_g] = ta; part_b[tid_g] = tb;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_pcg_init_scalar_f32(\n"
        "    device const float2 *part_a [[buffer(0)]],\n"
        "    device const float2 *part_b [[buffer(1)]],\n"
        "    device PcgState *st [[buffer(2)]],\n"
        "    constant PcgP &P [[buffer(3)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tga[8], tgb[8];\n"
        "    float2 a = float2(0.0f), b = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_groups; i += 256u) {\n"
        "        a = dd_add2(a, part_a[i]); b = dd_add2(b, part_b[i]);\n"
        "    }\n"
        "    a = simd_dd_sum(a); b = simd_dd_sum(b);\n"
        "    if (sgl == 0u) { tga[sg] = a; tgb[sg] = b; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 ta = float2(0.0f), tb = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) { ta = dd_add2(ta, tga[s]); tb = dd_add2(tb, tgb[s]); }\n"
        "        st->r0_hi = ta.x; st->r0_lo = ta.y;\n"
        "        st->r_hi = ta.x; st->r_lo = ta.y;\n"
        "        st->rz_hi = tb.x; st->rz_lo = tb.y;\n"
        "        float r0_2 = ta.x + ta.y;\n"
        "        float tol2 = P.rtol2 * r0_2;\n"
        "        st->tol2 = tol2;\n"
        "        bool fixed_it = (P.flags & 8u) != 0u;\n"
        "        uint conv = (r0_2 == 0.0f || (!fixed_it && r0_2 <= tol2)) ? 1u : 0u;\n"
        "        st->converged = conv;\n"
        "        st->iters_done = 0u;\n"
        "        st->ind_t[0] = (conv == 0u) ? P.tet_groups : 0u; st->ind_t[1] = 1u; st->ind_t[2] = 1u; st->ind_t[3] = 0u;\n"
        "        st->ind_v[0] = (conv == 0u) ? P.n_groups : 0u;   st->ind_v[1] = 1u; st->ind_v[2] = 1u; st->ind_v[3] = 0u;\n"
        "        st->ind_vf[0] = (conv == 0u) ? P.vec_groups : 0u; st->ind_vf[1] = 1u; st->ind_vf[2] = 1u; st->ind_vf[3] = 0u;\n"
        "        st->ind_1[0] = (conv == 0u) ? 1u : 0u;           st->ind_1[1] = 1u; st->ind_1[2] = 1u; st->ind_1[3] = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_pcg_mask_pq_f32(\n"
        "    device const uchar *fixed [[buffer(0)]],\n"
        "    device const float *mass [[buffer(1)]],\n"
        "    device const float *p_buf [[buffer(2)]],\n"
        "    device float *q_buf [[buffer(3)]],\n"
        "    device float2 *part_a [[buffer(4)]],\n"
        "    device const PcgState *st [[buffer(5)]],\n"
        "    constant PcgP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint tid_g [[threadgroup_position_in_grid]],\n"
        "    uint n_g [[threadgroups_per_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (st->converged != 0u) return;\n"
        "    threadgroup float2 tga[8];\n"
        "    float2 apq = float2(0.0f);\n"
        "    bool has_fix = (P.flags & 1u) != 0u;\n"
        "    bool has_mass = (P.flags & 4u) != 0u && P.alpha_m > 0.0f;\n"
        "    uint stride = n_g * 256u;\n"
        "    for (uint v = gid; v < P.n_verts; v += stride) {\n"
        "        ulong b = ulong(v) * 3ul;\n"
        "        if (has_fix && fixed[v] != 0u) {\n"
        "            q_buf[b] = q_buf[b+1ul] = q_buf[b+2ul] = 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        float3 pv = float3(p_buf[b], p_buf[b+1ul], p_buf[b+2ul]);\n"
        "        float3 qv = float3(q_buf[b], q_buf[b+1ul], q_buf[b+2ul]);\n"
        "        if (has_mass) {\n"
        "            float w = P.alpha_m * mass[v];\n"
        "            qv = fma(w, pv, qv);\n"
        "            q_buf[b] = qv.x; q_buf[b+1ul] = qv.y; q_buf[b+2ul] = qv.z;\n"
        "        }\n"
        "        apq = dd_add(apq, dot(pv, qv));\n"
        "    }\n"
        "    apq = simd_dd_sum(apq);\n"
        "    if (sgl == 0u) tga[sg] = apq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, tga[s]);\n"
        "        part_a[tid_g] = tot;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_pcg_alpha_f32(\n"
        "    device const float2 *part_a [[buffer(0)]],\n"
        "    device PcgState *st [[buffer(1)]],\n"
        "    constant PcgP &P [[buffer(2)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (st->converged != 0u) return;\n"
        "    threadgroup float2 tga[8];\n"
        "    float2 a = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_groups; i += 256u) a = dd_add2(a, part_a[i]);\n"
        "    a = simd_dd_sum(a);\n"
        "    if (sgl == 0u) tga[sg] = a;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tot = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, tga[s]);\n"
        "        st->pq_hi = tot.x; st->pq_lo = tot.y;\n"
        "        float pq = tot.x + tot.y;\n"
        "        float rz = st->rz_hi + st->rz_lo;\n"
        "        if (pq > 0.0f && isfinite(pq) && isfinite(rz)) {\n"
        "            st->alpha = rz / pq;\n"
        "        } else {\n"
        "            st->alpha = 0.0f;\n"
        "            st->converged = 2u;\n"
        "            st->ind_t[0] = 0u; st->ind_v[0] = 0u; st->ind_vf[0] = 0u; st->ind_1[0] = 0u;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_pcg_update_urz_f32(\n"
        "    device const uchar *fixed [[buffer(0)]],\n"
        "    device const float *diag_inv [[buffer(1)]],\n"
        "    device const float *p_buf [[buffer(2)]],\n"
        "    device const float *q_buf [[buffer(3)]],\n"
        "    device float *u_out [[buffer(4)]],\n"
        "    device float *r_buf [[buffer(5)]],\n"
        "    device float *z_buf [[buffer(6)]],\n"
        "    device float2 *part_a [[buffer(7)]],\n"
        "    device float2 *part_b [[buffer(8)]],\n"
        "    device const PcgState *st [[buffer(9)]],\n"
        "    constant PcgP &P [[buffer(10)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint tid_g [[threadgroup_position_in_grid]],\n"
        "    uint n_g [[threadgroups_per_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (st->converged != 0u) return;\n"
        "    threadgroup float2 tga[8], tgb[8];\n"
        "    float2 ar2 = float2(0.0f), arz = float2(0.0f);\n"
        "    float a = st->alpha;\n"
        "    bool has_fix = (P.flags & 1u) != 0u;\n"
        "    uint stride = n_g * 256u;\n"
        "    for (uint v = gid; v < P.n_verts; v += stride) {\n"
        "        if (has_fix && fixed[v] != 0u) continue;\n"
        "        ulong b = ulong(v) * 3ul;\n"
        "        float3 pv = float3(p_buf[b], p_buf[b+1ul], p_buf[b+2ul]);\n"
        "        float3 qv = float3(q_buf[b], q_buf[b+1ul], q_buf[b+2ul]);\n"
        "        u_out[b] = fma(a, pv.x, u_out[b]);\n"
        "        u_out[b+1ul] = fma(a, pv.y, u_out[b+1ul]);\n"
        "        u_out[b+2ul] = fma(a, pv.z, u_out[b+2ul]);\n"
        "        float3 rv = float3(\n"
        "            fma(-a, qv.x, r_buf[b]),\n"
        "            fma(-a, qv.y, r_buf[b+1ul]),\n"
        "            fma(-a, qv.z, r_buf[b+2ul]));\n"
        "        r_buf[b] = rv.x; r_buf[b+1ul] = rv.y; r_buf[b+2ul] = rv.z;\n"
        "        device const float *D = diag_inv + ulong(v) * 9ul;\n"
        "        float3 zv = float3(\n"
        "            fma(D[0], rv.x, fma(D[1], rv.y, D[2] * rv.z)),\n"
        "            fma(D[3], rv.x, fma(D[4], rv.y, D[5] * rv.z)),\n"
        "            fma(D[6], rv.x, fma(D[7], rv.y, D[8] * rv.z)));\n"
        "        z_buf[b] = zv.x; z_buf[b+1ul] = zv.y; z_buf[b+2ul] = zv.z;\n"
        "        ar2 = dd_add(ar2, dot(rv, rv));\n"
        "        arz = dd_add(arz, dot(rv, zv));\n"
        "    }\n"
        "    ar2 = simd_dd_sum(ar2); arz = simd_dd_sum(arz);\n"
        "    if (sgl == 0u) { tga[sg] = ar2; tgb[sg] = arz; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 ta = float2(0.0f), tb = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) { ta = dd_add2(ta, tga[s]); tb = dd_add2(tb, tgb[s]); }\n"
        "        part_a[tid_g] = ta; part_b[tid_g] = tb;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_pcg_beta_f32(\n"
        "    device const float2 *part_a [[buffer(0)]],\n"
        "    device const float2 *part_b [[buffer(1)]],\n"
        "    device PcgState *st [[buffer(2)]],\n"
        "    constant PcgP &P [[buffer(3)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (st->converged != 0u) return;\n"
        "    threadgroup float2 tga[8], tgb[8];\n"
        "    float2 a = float2(0.0f), b = float2(0.0f);\n"
        "    for (uint i = lid; i < P.n_groups; i += 256u) {\n"
        "        a = dd_add2(a, part_a[i]); b = dd_add2(b, part_b[i]);\n"
        "    }\n"
        "    a = simd_dd_sum(a); b = simd_dd_sum(b);\n"
        "    if (sgl == 0u) { tga[sg] = a; tgb[sg] = b; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 ta = float2(0.0f), tb = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) { ta = dd_add2(ta, tga[s]); tb = dd_add2(tb, tgb[s]); }\n"
        "        st->r_hi = ta.x; st->r_lo = ta.y;\n"
        "        st->iters_done += 1u;\n"
        "        float r2 = ta.x + ta.y;\n"
        "        float rz_old = st->rz_hi + st->rz_lo;\n"
        "        float rz_new = tb.x + tb.y;\n"
        "        st->rz_hi = tb.x; st->rz_lo = tb.y;\n"
        "        bool fixed_it = (P.flags & 8u) != 0u;\n"
        "        if (!fixed_it && r2 <= st->tol2) {\n"
        "            st->converged = 1u;\n"
        "            st->beta = 0.0f;\n"
        "            st->ind_t[0] = 0u; st->ind_v[0] = 0u; st->ind_vf[0] = 0u; st->ind_1[0] = 0u;\n"
        "        } else {\n"
        "            st->beta = (rz_old > 0.0f && isfinite(rz_new)) ? (rz_new / rz_old) : 0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_pcg_update_p_zero_q_f32(\n"
        "    device const float *z_buf [[buffer(0)]],\n"
        "    device float *p_buf [[buffer(1)]],\n"
        "    device float *q_buf [[buffer(2)]],\n"
        "    device const PcgState *st [[buffer(3)]],\n"
        "    constant VecP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (st->converged != 0u || gid >= P.n) return;\n"
        "    p_buf[gid] = fma(st->beta, p_buf[gid], z_buf[gid]);\n"
        "    q_buf[gid] = 0.0f;\n"
        "}\n"
        "\n"
        "kernel void fem_pcg_write_summary_f32(\n"
        "    device const PcgState *st [[buffer(0)]],\n"
        "    device float *summary_out [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    float r0 = sqrt(max(0.0f, st->r0_hi + st->r0_lo));\n"
        "    float rn = sqrt(max(0.0f, st->r_hi + st->r_lo));\n"
        "    summary_out[0] = (r0 > 0.0f) ? (rn / r0) : 0.0f;\n"
        "    summary_out[1] = float(st->iters_done);\n"
        "    summary_out[2] = (st->converged == 1u) ? 1.0f : 0.0f;\n"
        "    summary_out[3] = r0;\n"
        "}\n"
        "\n"
        "kernel void fem_exp_euler_f32(\n"
        "    device float *f_int [[buffer(0)]],\n"
        "    device const float *f_ext [[buffer(1)]],\n"
        "    device const float *mass [[buffer(2)]],\n"
        "    device const uchar *fixed [[buffer(3)]],\n"
        "    device float *x_io [[buffer(4)]],\n"
        "    device float *v_io [[buffer(5)]],\n"
        "    device float2 *ke_part [[buffer(6)]],\n"
        "    constant ExpP &P [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint tid_g [[threadgroup_position_in_grid]],\n"
        "    uint n_g [[threadgroups_per_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg[8];\n"
        "    bool has_fix = (P.flags & 1u) != 0u;\n"
        "    bool has_ext = (P.flags & 2u) != 0u;\n"
        "    bool zero_f = (P.flags & 4u) != 0u;\n"
        "    bool want_ke = (P.flags & 8u) != 0u;\n"
        "    float2 ake = float2(0.0f);\n"
        "    float3 g = float3(P.gx, P.gy, P.gz);\n"
        "    uint stride = n_g * 256u;\n"
        "    for (uint i = gid; i < P.n_verts; i += stride) {\n"
        "        ulong b = ulong(i) * 3ul;\n"
        "        float3 fi = float3(f_int[b], f_int[b+1ul], f_int[b+2ul]);\n"
        "        if (zero_f) { f_int[b] = 0.0f; f_int[b+1ul] = 0.0f; f_int[b+2ul] = 0.0f; }\n"
        "        if (has_fix && fixed[i] != 0u) {\n"
        "            v_io[b] = 0.0f; v_io[b+1ul] = 0.0f; v_io[b+2ul] = 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        float m = mass[i];\n"
        "        float inv_m = (m > 0.0f) ? (1.0f / m) : 0.0f;\n"
        "        if (has_ext) fi += float3(f_ext[b], f_ext[b+1ul], f_ext[b+2ul]);\n"
        "        float3 acc = fma(inv_m, fi, g);\n"
        "        float3 vn = P.damp * fma(P.dt, acc, float3(v_io[b], v_io[b+1ul], v_io[b+2ul]));\n"
        "        v_io[b] = vn.x; v_io[b+1ul] = vn.y; v_io[b+2ul] = vn.z;\n"
        "        x_io[b] = fma(P.dt, vn.x, x_io[b]);\n"
        "        x_io[b+1ul] = fma(P.dt, vn.y, x_io[b+1ul]);\n"
        "        x_io[b+2ul] = fma(P.dt, vn.z, x_io[b+2ul]);\n"
        "        if (want_ke) ake = dd_add(ake, 0.5f * m * dot(vn, vn));\n"
        "    }\n"
        "    if (want_ke) {\n"
        "        ake = simd_dd_sum(ake);\n"
        "        if (sgl == 0u) tg[sg] = ake;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            float2 tot = float2(0.0f);\n"
        "            for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, tg[s]);\n"
        "            ke_part[tid_g] = tot;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_exp_verlet_half1_f32(\n"
        "    device float *f_int [[buffer(0)]],\n"
        "    device const float *f_ext [[buffer(1)]],\n"
        "    device const float *mass [[buffer(2)]],\n"
        "    device const uchar *fixed [[buffer(3)]],\n"
        "    device float *x_io [[buffer(4)]],\n"
        "    device float *v_io [[buffer(5)]],\n"
        "    constant ExpP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_verts) return;\n"
        "    ulong b = ulong(gid) * 3ul;\n"
        "    float3 fi = float3(f_int[b], f_int[b+1ul], f_int[b+2ul]);\n"
        "    f_int[b] = 0.0f; f_int[b+1ul] = 0.0f; f_int[b+2ul] = 0.0f;\n"
        "    if (((P.flags & 1u) != 0u) && fixed[gid] != 0u) {\n"
        "        v_io[b] = 0.0f; v_io[b+1ul] = 0.0f; v_io[b+2ul] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    float m = mass[gid];\n"
        "    float inv_m = (m > 0.0f) ? (1.0f / m) : 0.0f;\n"
        "    if ((P.flags & 2u) != 0u) fi += float3(f_ext[b], f_ext[b+1ul], f_ext[b+2ul]);\n"
        "    float3 acc = fma(inv_m, fi, float3(P.gx, P.gy, P.gz));\n"
        "    float3 vh = fma(0.5f * P.dt, acc, float3(v_io[b], v_io[b+1ul], v_io[b+2ul]));\n"
        "    v_io[b] = vh.x; v_io[b+1ul] = vh.y; v_io[b+2ul] = vh.z;\n"
        "    x_io[b] = fma(P.dt, vh.x, x_io[b]);\n"
        "    x_io[b+1ul] = fma(P.dt, vh.y, x_io[b+1ul]);\n"
        "    x_io[b+2ul] = fma(P.dt, vh.z, x_io[b+2ul]);\n"
        "}\n"
        "\n"
        "kernel void fem_exp_verlet_half2_f32(\n"
        "    device const float *f_int [[buffer(0)]],\n"
        "    device const float *f_ext [[buffer(1)]],\n"
        "    device const float *mass [[buffer(2)]],\n"
        "    device const uchar *fixed [[buffer(3)]],\n"
        "    device float *v_io [[buffer(4)]],\n"
        "    device float2 *ke_part [[buffer(5)]],\n"
        "    constant ExpP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint tid_g [[threadgroup_position_in_grid]],\n"
        "    uint n_g [[threadgroups_per_grid]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tg[8];\n"
        "    bool has_fix = (P.flags & 1u) != 0u;\n"
        "    bool has_ext = (P.flags & 2u) != 0u;\n"
        "    bool want_ke = (P.flags & 8u) != 0u;\n"
        "    float2 ake = float2(0.0f);\n"
        "    float3 g = float3(P.gx, P.gy, P.gz);\n"
        "    uint stride = n_g * 256u;\n"
        "    for (uint i = gid; i < P.n_verts; i += stride) {\n"
        "        ulong b = ulong(i) * 3ul;\n"
        "        if (has_fix && fixed[i] != 0u) {\n"
        "            v_io[b] = 0.0f; v_io[b+1ul] = 0.0f; v_io[b+2ul] = 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        float m = mass[i];\n"
        "        float inv_m = (m > 0.0f) ? (1.0f / m) : 0.0f;\n"
        "        float3 fi = float3(f_int[b], f_int[b+1ul], f_int[b+2ul]);\n"
        "        if (has_ext) fi += float3(f_ext[b], f_ext[b+1ul], f_ext[b+2ul]);\n"
        "        float3 acc = fma(inv_m, fi, g);\n"
        "        float3 vn = P.damp * fma(0.5f * P.dt, acc, float3(v_io[b], v_io[b+1ul], v_io[b+2ul]));\n"
        "        v_io[b] = vn.x; v_io[b+1ul] = vn.y; v_io[b+2ul] = vn.z;\n"
        "        if (want_ke) ake = dd_add(ake, 0.5f * m * dot(vn, vn));\n"
        "    }\n"
        "    if (want_ke) {\n"
        "        ake = simd_dd_sum(ake);\n"
        "        if (sgl == 0u) tg[sg] = ake;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (lid == 0u) {\n"
        "            float2 tot = float2(0.0f);\n"
        "            for (uint s = 0u; s < 8u; s++) tot = dd_add2(tot, tg[s]);\n"
        "            ke_part[tid_g] = tot;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void fem_exp_write_summary_f32(\n"
        "    device const float2 *ke_part [[buffer(0)]],\n"
        "    device const float2 *pe_part [[buffer(1)]],\n"
        "    device float *summary_out [[buffer(2)]],\n"
        "    device float4 *host_dd [[buffer(3)]],\n"
        "    constant uint3 &info [[buffer(4)]], // x=ke_g, y=pe_g, z=write_summary\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    threadgroup float2 tgk[8], tgp[8];\n"
        "    float2 ak = float2(0.0f), ap = float2(0.0f);\n"
        "    for (uint i = lid; i < info.x; i += 256u) ak = dd_add2(ak, ke_part[i]);\n"
        "    for (uint i = lid; i < info.y; i += 256u) ap = dd_add2(ap, pe_part[i]);\n"
        "    ak = simd_dd_sum(ak); ap = simd_dd_sum(ap);\n"
        "    if (sgl == 0u) { tgk[sg] = ak; tgp[sg] = ap; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float2 tk = float2(0.0f), tp = float2(0.0f);\n"
        "        for (uint s = 0u; s < 8u; s++) { tk = dd_add2(tk, tgk[s]); tp = dd_add2(tp, tgp[s]); }\n"
        "        host_dd[0] = float4(tk.x, tk.y, tp.x, tp.y);\n"
        "        if (info.z != 0u) {\n"
        "            summary_out[0] = tk.x + tk.y;\n"
        "            summary_out[1] = tp.x + tp.y;\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Metal Pipeline Cache (MTLMathModeSafe + ARC Cleanup)
// ---------------------------------------------------------------------------

typedef struct fem_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> zero_f32;
    id<MTLComputePipelineState> add_f32;
    id<MTLComputePipelineState> prep_clear;
    id<MTLComputePipelineState> tet_prep;
    id<MTLComputePipelineState> prep_finalize;
    id<MTLComputePipelineState> nh_atomic;
    id<MTLComputePipelineState> nh_atomic_noe;
    id<MTLComputePipelineState> nh_colored;
    id<MTLComputePipelineState> reduce_dd;
    id<MTLComputePipelineState> stiff_atomic;
    id<MTLComputePipelineState> stiff_colored;
    id<MTLComputePipelineState> mass_add;
    id<MTLComputePipelineState> diag_atomic;
    id<MTLComputePipelineState> diag_invert;
    id<MTLComputePipelineState> pcg_init_u;
    id<MTLComputePipelineState> pcg_init_vecs;
    id<MTLComputePipelineState> pcg_init_scalar;
    id<MTLComputePipelineState> pcg_mask_pq;
    id<MTLComputePipelineState> pcg_alpha;
    id<MTLComputePipelineState> pcg_update_urz;
    id<MTLComputePipelineState> pcg_beta;
    id<MTLComputePipelineState> pcg_update_p_zero_q;
    id<MTLComputePipelineState> pcg_write_summary;
    id<MTLComputePipelineState> exp_euler;
    id<MTLComputePipelineState> exp_verlet_half1;
    id<MTLComputePipelineState> exp_verlet_half2;
    id<MTLComputePipelineState> exp_write_summary;
    struct fem_gpu_cache *next;
} fem_gpu_cache;

static pthread_mutex_t g_fem_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static fem_gpu_cache *g_fem_cache_head = NULL;

static void clear_fem_cache(fem_gpu_cache *c)
{
    c->dev = nil;
    c->lib = nil;
    c->ro_dummy = nil;
    c->zero_f32 = nil;
    c->add_f32 = nil;
    c->prep_clear = nil;
    c->tet_prep = nil;
    c->prep_finalize = nil;
    c->nh_atomic = nil;
    c->nh_atomic_noe = nil;
    c->nh_colored = nil;
    c->reduce_dd = nil;
    c->stiff_atomic = nil;
    c->stiff_colored = nil;
    c->mass_add = nil;
    c->diag_atomic = nil;
    c->diag_invert = nil;
    c->pcg_init_u = nil;
    c->pcg_init_vecs = nil;
    c->pcg_init_scalar = nil;
    c->pcg_mask_pq = nil;
    c->pcg_alpha = nil;
    c->pcg_update_urz = nil;
    c->pcg_beta = nil;
    c->pcg_update_p_zero_q = nil;
    c->pcg_write_summary = nil;
    c->exp_euler = nil;
    c->exp_verlet_half1 = nil;
    c->exp_verlet_half2 = nil;
    c->exp_write_summary = nil;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        set_msg(msg, msz, "missing Metal FEM kernel function");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to build Metal FEM compute pipeline");
    }
    return pso;
}

static fem_gpu_cache *get_fem_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_fem_cache_lock);
    for (fem_gpu_cache *p = g_fem_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_fem_cache_lock);
            return p;
        }
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_1;
    NSError *err = nil;
    id<MTLLibrary> lib =
        [dev newLibraryWithSource:fem_metal_source() options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile FEM Metal library");
        pthread_mutex_unlock(&g_fem_cache_lock);
        return NULL;
    }

    fem_gpu_cache *n = (fem_gpu_cache *)calloc(1u, sizeof(fem_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating FEM GPU cache");
        pthread_mutex_unlock(&g_fem_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) {
        memset(n->ro_dummy.contents, 0, 256u);
    }
    n->zero_f32 = make_pso(dev, lib, @"fem_zero_f32", msg, msz);
    n->add_f32 = make_pso(dev, lib, @"fem_add_f32", msg, msz);
    n->prep_clear = make_pso(dev, lib, @"fem_prep_clear", msg, msz);
    n->tet_prep = make_pso(dev, lib, @"fem_tet_prep_f32", msg, msz);
    n->prep_finalize = make_pso(dev, lib, @"fem_prep_finalize_f32", msg, msz);
    n->nh_atomic = make_pso(dev, lib, @"fem_nh_atomic_f32", msg, msz);
    n->nh_atomic_noe = make_pso(dev, lib, @"fem_nh_atomic_noe_f32", msg, msz);
    n->nh_colored = make_pso(dev, lib, @"fem_nh_colored_f32", msg, msz);
    n->reduce_dd = make_pso(dev, lib, @"fem_reduce_dd_f32", msg, msz);
    n->stiff_atomic = make_pso(dev, lib, @"fem_stiff_atomic_f32", msg, msz);
    n->stiff_colored = make_pso(dev, lib, @"fem_stiff_colored_f32", msg, msz);
    n->mass_add = make_pso(dev, lib, @"fem_mass_add_f32", msg, msz);
    n->diag_atomic = make_pso(dev, lib, @"fem_diag_atomic_f32", msg, msz);
    n->diag_invert = make_pso(dev, lib, @"fem_diag_invert_f32", msg, msz);
    n->pcg_init_u = make_pso(dev, lib, @"fem_pcg_init_u_f32", msg, msz);
    n->pcg_init_vecs = make_pso(dev, lib, @"fem_pcg_init_vecs_f32", msg, msz);
    n->pcg_init_scalar =
        make_pso(dev, lib, @"fem_pcg_init_scalar_f32", msg, msz);
    n->pcg_mask_pq = make_pso(dev, lib, @"fem_pcg_mask_pq_f32", msg, msz);
    n->pcg_alpha = make_pso(dev, lib, @"fem_pcg_alpha_f32", msg, msz);
    n->pcg_update_urz = make_pso(dev, lib, @"fem_pcg_update_urz_f32", msg, msz);
    n->pcg_beta = make_pso(dev, lib, @"fem_pcg_beta_f32", msg, msz);
    n->pcg_update_p_zero_q =
        make_pso(dev, lib, @"fem_pcg_update_p_zero_q_f32", msg, msz);
    n->pcg_write_summary =
        make_pso(dev, lib, @"fem_pcg_write_summary_f32", msg, msz);
    n->exp_euler = make_pso(dev, lib, @"fem_exp_euler_f32", msg, msz);
    n->exp_verlet_half1 =
        make_pso(dev, lib, @"fem_exp_verlet_half1_f32", msg, msz);
    n->exp_verlet_half2 =
        make_pso(dev, lib, @"fem_exp_verlet_half2_f32", msg, msz);
    n->exp_write_summary =
        make_pso(dev, lib, @"fem_exp_write_summary_f32", msg, msz);

    const int ok =
        (n->ro_dummy != nil && n->zero_f32 != nil && n->add_f32 != nil &&
         n->prep_clear != nil && n->tet_prep != nil &&
         n->prep_finalize != nil && n->nh_atomic != nil &&
         n->nh_atomic_noe != nil && n->nh_colored != nil &&
         n->reduce_dd != nil &&
         n->stiff_atomic != nil && n->stiff_colored != nil &&
         n->mass_add != nil && n->diag_atomic != nil &&
         n->diag_invert != nil && n->pcg_init_u != nil &&
         n->pcg_init_vecs != nil && n->pcg_init_scalar != nil &&
         n->pcg_mask_pq != nil && n->pcg_alpha != nil &&
         n->pcg_update_urz != nil && n->pcg_beta != nil &&
         n->pcg_update_p_zero_q != nil && n->pcg_write_summary != nil &&
         n->exp_euler != nil && n->exp_verlet_half1 != nil &&
         n->exp_verlet_half2 != nil && n->exp_write_summary != nil);
    if (!ok) {
        clear_fem_cache(n);
        free(n);
        pthread_mutex_unlock(&g_fem_cache_lock);
        return NULL;
    }

    n->next = g_fem_cache_head;
    g_fem_cache_head = n;
    pthread_mutex_unlock(&g_fem_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    FEM_SC_PRIV_A = 0,     // sym6 / r_buf / f_tmp
    FEM_SC_PRIV_B = 1,     // z_buf / diag_tmp
    FEM_SC_PRIV_C = 2,     // p_buf
    FEM_SC_PRIV_D = 3,     // q_buf
    FEM_SC_PRIV_PARTA = 4, // float2 partial reduction A
    FEM_SC_PRIV_PARTB = 5, // float2 partial reduction B
    FEM_SC_PRIV_COUNT = 6
};

enum {
    FEM_SC_SH_STATE = 0, // PrepState / PcgState / dd scalar readback
    FEM_SC_SH_ORDER = 1, // optional tet_order upload for indirect coloring
    FEM_SC_SH_CPU = 2,   // CPU-only disjoint force/mass/sym6 merge buffer
    FEM_SC_SH_COUNT = 3
};

@interface BmFemScratch : NSObject {
  @public
    id<MTLBuffer> _priv[FEM_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[FEM_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmFemScratch
- (void)dealloc
{
    for (int i = 0; i < FEM_SC_PRIV_COUNT; i++) {
        _priv[i] = nil;
    }
    for (int i = 0; i < FEM_SC_SH_COUNT; i++) {
        _sh[i] = nil;
    }
}
@end

static int ensure_priv(BmFemScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmFemScratch *sc, id<MTLDevice> dev, int slot,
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

@interface BmFemScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmFemScratch *> *_slots;
}
- (BmFemScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmFemScratch *)sc;
@end

@implementation BmFemScratchPool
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
- (BmFemScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmFemScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmFemScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmFemScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmFemScratch *)sc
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
// Engine Handle, Sync, & Shape-Key-Aware Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    FEM_OP_PREP = 0,
    FEM_OP_NEOHOOKEAN = 1,
    FEM_OP_STIFFNESS = 2,
    FEM_OP_DIAG = 3,
    FEM_OP_COUNT = 4
};

typedef struct fem_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t early_streak;
    uint32_t recal;
    uint32_t recal_done;
    uint32_t analytical_pending;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} fem_hetero_state;

struct bm_gpu_fem {
    bm_fem_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    fem_gpu_cache *cache;
    BmFemScratch *sync_scratch;
    BmFemScratchPool *encode_pool;
    float user_split_frac;
    fem_hetero_state hetero[FEM_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_fem_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static fem_gpu_cache *lazy_cache_build(bm_gpu_fem *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    fem_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_fem_build_lock);
    if (c->cache == NULL) {
        fem_gpu_cache *built = get_fem_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    fem_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_fem_build_lock);
    return out;
}

static fem_gpu_cache *lazy_cache_get(const bm_gpu_fem *ctx_in)
{
    return lazy_cache_build((bm_gpu_fem *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_fem *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + FEM_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_fem *eng,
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
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * FEM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = FEM_HETERO_RATE_WEIGHT * cur +
                (1.0 - FEM_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > FEM_HETERO_OH_CAP_NS) {
        ns = FEM_HETERO_OH_CAP_NS;
    }
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_fem *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) {
        return 0;
    }
    fem_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < FEM_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_fem *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    fem_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->early_streak = 0u;
        tr->recal = 0u;
        tr->recal_done = 0u;
        tr->analytical_pending = 0u;
        tr->gpu_frac = init_frac;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_launch_ns = 0.0;
    }
    if (tr->analytical_pending != 0u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0 && total_work > 0.0) {
        tr->analytical_pending = 0u;
        const double denom = tr->gpu_rate + tr->cpu_rate;
        double f = (tr->gpu_rate / denom) *
                   (1.0 - (tr->cpu_rate * tr->gpu_launch_ns) / total_work);
        if (f <= 0.0) {
            if (total_work >= 32768.0) {
                f = FEM_HETERO_MIN_FRAC;
            } else {
                tr->gpu_frac = 0.0;
                return 0.0;
            }
        }
        if (f < FEM_HETERO_MIN_FRAC) f = FEM_HETERO_MIN_FRAC;
        if (f > FEM_HETERO_MAX_FRAC) f = FEM_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > FEM_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_fem *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) {
        return;
    }
    fem_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        return;
    }
    const uint32_t prev_calls = tr->calls++;
    if (prev_calls == 0u) {
        return;
    }
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    const double total_work = gpu_work + cpu_work;
    if (used_wait_ts) {
        tr->recal = 0u;
        tr->early_streak = 0u;
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull) {
            const uint64_t gpu_exec_ns = ge - gs;
            update_rate(&tr->gpu_rate, gpu_work, gpu_exec_ns);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) {
                update_latency(&tr->gpu_launch_ns, launch_ns);
            }
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < FEM_HETERO_MAX_FRAC - 0.005) {
            if (tr->recal_done == 0u && tr->early_streak >= 2u) {
                tr->recal = 1u;
                tr->recal_done = 1u;
                tr->early_streak = 0u;
                double nf = tr->gpu_frac + 0.08;
                if (nf > FEM_HETERO_MAX_FRAC) nf = FEM_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
            } else if (tr->early_streak >= 2u) {
                double nf = tr->gpu_frac + 0.04;
                if (nf > FEM_HETERO_MAX_FRAC) nf = FEM_HETERO_MAX_FRAC;
                tr->gpu_frac = nf;
                tr->early_streak = 0u;
            }
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        tr->recal_done = 1u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= FEM_HETERO_MIN_FRAC + 1e-6 && tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double step = -0.20 * (diff / scale);
            if (step < -0.08) step = -0.08;
            double nf = tr->gpu_frac + step;
            if (nf < FEM_HETERO_MIN_FRAC) nf = FEM_HETERO_MIN_FRAC;
            tr->gpu_frac = nf;
        }
    }
}

// Computes strictly 128B cache-line-disjoint tetrahedron split index gpu_tets:
// 32 tets is an exact multiple of 128 B for vol (4B), tets (16B), tet_lame
// (8B), and Dm_inv (36B -> 32*36 = 1152 = 9*128 B).
static uint32_t plan_hetero_tet_split(uint32_t n_tets, double frac)
{
    if (frac <= 0.0 || frac >= 1.0) {
        return 0u;
    }
    const uint64_t step_vol = cacheline_step_u64(sizeof(float));       // 32
    const uint64_t step_dm = cacheline_step_u64(9u * sizeof(float));   // 32
    const uint64_t step = step_vol > step_dm ? step_vol : step_dm;
    if ((uint64_t)n_tets < 2ull * step) {
        return 0u;
    }
    const uint64_t max_gpu = (((uint64_t)n_tets - step) / step) * step;
    if (max_gpu < step) {
        return 0u;
    }
    uint64_t raw = (uint64_t)llround(frac * (double)n_tets);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

bm_status bm_gpu_fem_create(void *device, void *queue, bm_fem_mode mode,
                            bm_gpu_fem **out, char *message,
                            size_t message_size)
{
    if (message != NULL && message_size > 0u) {
        message[0] = '\0';
    }
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_fem_create");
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
        if (dev == nil && q != nil) {
            dev = q.device;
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
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmFemScratch *sync_sc = [[BmFemScratch alloc] init];
        BmFemScratchPool *pool = [[BmFemScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal synchronization resources");
            return BM_ERR_METAL;
        }
        bm_gpu_fem *eng = (bm_gpu_fem *)calloc(1u, sizeof(bm_gpu_fem));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory allocating handle");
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
    if (mode != BM_FEM_CPU && mode != BM_FEM_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_fem_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_fem_free(bm_gpu_fem *ctx)
{
    if (ctx == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->encode_pool = nil;
        ctx->sync_scratch = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
    }
    free(ctx);
}

bm_status bm_gpu_fem_set_split(bm_gpu_fem *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Dispatch & Encoder Primitives (Strict Pre-Encoder Validation)
// ---------------------------------------------------------------------------

static bm_status check_pso_tg(id<MTLComputePipelineState> pso, NSUInteger need)
{
    if (pso == nil || pso.maxTotalThreadsPerThreadgroup < need) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static void encode_zero_f32(id<MTLComputeCommandEncoder> enc,
                            fem_gpu_cache *c, id<MTLBuffer> buf, size_t off,
                            uint32_t n)
{
    if (n == 0u) return;
    gpu_fem_vec_p vp = {n, 0u};
    [enc setComputePipelineState:c->zero_f32];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&vp length:sizeof vp atIndex:1];
    NSUInteger tg = 256u;
    if (tg > c->zero_f32.maxTotalThreadsPerThreadgroup) {
        tg = c->zero_f32.maxTotalThreadsPerThreadgroup;
    }
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_prep_core(id<MTLComputeCommandEncoder> enc, fem_gpu_cache *c,
                             uint32_t n_verts, uint32_t t_start, uint32_t t_end,
                             float rho, id<MTLBuffer> x0_b, size_t x0_off,
                             id<MTLBuffer> tets_b, size_t tets_off,
                             id<MTLBuffer> dm_b, size_t dm_off,
                             id<MTLBuffer> vol_b, size_t vol_off,
                             id<MTLBuffer> mass_b, size_t mass_off,
                             id<MTLBuffer> st_b, id<MTLBuffer> part_b,
                             id<MTLBuffer> sum_b, size_t sum_off,
                             int write_summary)
{
    encode_zero_f32(enc, c, mass_b, mass_off, n_verts);
    [enc setComputePipelineState:c->prep_clear];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    const uint32_t cnt = t_end - t_start;
    const uint32_t ng = red_groups_for(cnt);
    gpu_fem_prep_p pp = {n_verts, t_start, t_end, rho};
    [enc setComputePipelineState:c->tet_prep];
    [enc setBuffer:x0_b offset:x0_off atIndex:0];
    [enc setBuffer:tets_b offset:tets_off atIndex:1];
    [enc setBuffer:dm_b offset:dm_off atIndex:2];
    [enc setBuffer:vol_b offset:vol_off atIndex:3];
    [enc setBuffer:mass_b offset:mass_off atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBuffer:part_b offset:0u atIndex:6];
    [enc setBytes:&pp length:sizeof pp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u, 1u)];

    uint32_t fin_info[2] = {ng, write_summary ? 1u : 0u};
    [enc setComputePipelineState:c->prep_finalize];
    [enc setBuffer:st_b offset:0u atIndex:0];
    [enc setBuffer:part_b offset:0u atIndex:1];
    [enc setBuffer:(write_summary ? sum_b : st_b)
            offset:(write_summary ? sum_off : 0u)
           atIndex:2];
    [enc setBytes:fin_info length:sizeof fin_info atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u, 1u)];
}

static void encode_nh_core(id<MTLComputeCommandEncoder> enc, fem_gpu_cache *c,
                           uint32_t n_verts, uint32_t t_start, uint32_t t_end,
                           float mu, float lam, id<MTLBuffer> x_b, size_t x_off,
                           id<MTLBuffer> tets_b, size_t tets_off,
                           id<MTLBuffer> dm_b, size_t dm_off,
                           id<MTLBuffer> vol_b, size_t vol_off,
                           id<MTLBuffer> lame_b, size_t lame_off,
                           const bm_fem_tet_coloring *coloring,
                           id<MTLBuffer> order_b, id<MTLBuffer> f_b,
                           size_t f_off, int accumulate, int want_energy,
                           id<MTLBuffer> e_part_b, id<MTLBuffer> e_out_b,
                           size_t e_out_off, id<MTLBuffer> e_dd_b)
{
    if (!accumulate) {
        encode_zero_f32(enc, c, f_b, f_off, n_verts * 3u);
    }
    const uint32_t per_lame = lame_b != nil ? 1u : 0u;
    const uint32_t cnt = t_end - t_start;
    if (coloring == NULL) {
        const uint32_t n_chunks = (cnt + FEM_KPT - 1u) / FEM_KPT;
        if (!want_energy) {
            gpu_fem_nh_p p = {n_verts, t_start, t_end, per_lame,
                              mu,      lam,     0u,    0u};
            [enc setComputePipelineState:c->nh_atomic_noe];
            [enc setBuffer:x_b offset:x_off atIndex:0];
            [enc setBuffer:tets_b offset:tets_off atIndex:1];
            [enc setBuffer:dm_b offset:dm_off atIndex:2];
            [enc setBuffer:vol_b offset:vol_off atIndex:3];
            [enc setBuffer:(lame_b != nil ? lame_b : c->ro_dummy)
                    offset:(lame_b != nil ? lame_off : 0u)
                   atIndex:4];
            [enc setBuffer:f_b offset:f_off atIndex:5];
            [enc setBytes:&p length:sizeof p atIndex:6];
            NSUInteger tg = FEM_TET_TG;
            if (tg > c->nh_atomic_noe.maxTotalThreadsPerThreadgroup) {
                tg = c->nh_atomic_noe.maxTotalThreadsPerThreadgroup;
            }
            [enc dispatchThreads:MTLSizeMake(n_chunks, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        } else {
            const uint32_t ng = red_groups_for(n_chunks);
            gpu_fem_nh_p p = {n_verts, t_start, t_end, per_lame | 2u,
                              mu,      lam,     ng,    0u};
            [enc setComputePipelineState:c->nh_atomic];
            [enc setBuffer:x_b offset:x_off atIndex:0];
            [enc setBuffer:tets_b offset:tets_off atIndex:1];
            [enc setBuffer:dm_b offset:dm_off atIndex:2];
            [enc setBuffer:vol_b offset:vol_off atIndex:3];
            [enc setBuffer:(lame_b != nil ? lame_b : c->ro_dummy)
                    offset:(lame_b != nil ? lame_off : 0u)
                   atIndex:4];
            [enc setBuffer:f_b offset:f_off atIndex:5];
            [enc setBuffer:e_part_b offset:0u atIndex:6];
            [enc setBytes:&p length:sizeof p atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u, 1u)];
            uint32_t rinfo[2] = {ng, e_out_b != nil ? 1u : 0u};
            [enc setComputePipelineState:c->reduce_dd];
            [enc setBuffer:e_part_b offset:0u atIndex:0];
            [enc setBuffer:(e_out_b != nil ? e_out_b : e_dd_b)
                    offset:(e_out_b != nil ? e_out_off : 0u)
                   atIndex:1];
            [enc setBuffer:e_dd_b offset:0u atIndex:2];
            [enc setBytes:rinfo length:sizeof rinfo atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u, 1u)];
        }
    } else {
        uint32_t max_col = 0u;
        for (uint32_t col = 0u; col < coloring->n_colors; col++) {
            uint32_t d =
                coloring->color_offsets[col + 1u] - coloring->color_offsets[col];
            if (d > max_col) max_col = d;
        }
        const uint32_t ng = red_groups_for(max_col > 0u ? max_col : 1u);
        if (want_energy) {
            encode_zero_f32(enc, c, e_part_b, 0u, ng * 2u);
        }
        const uint32_t use_ord = (coloring->tet_order != NULL) ? 4u : 0u;
        for (uint32_t col = 0u; col < coloring->n_colors; col++) {
            const uint32_t clo = coloring->color_offsets[col];
            const uint32_t chi = coloring->color_offsets[col + 1u];
            if (clo >= chi) continue;
            gpu_fem_nh_p p = {n_verts,
                              clo,
                              chi,
                              per_lame | (want_energy ? 2u : 0u) | use_ord,
                              mu,
                              lam,
                              ng,
                              0u};
            [enc setComputePipelineState:c->nh_colored];
            [enc setBuffer:x_b offset:x_off atIndex:0];
            [enc setBuffer:tets_b offset:tets_off atIndex:1];
            [enc setBuffer:dm_b offset:dm_off atIndex:2];
            [enc setBuffer:vol_b offset:vol_off atIndex:3];
            [enc setBuffer:(lame_b != nil ? lame_b : c->ro_dummy)
                    offset:(lame_b != nil ? lame_off : 0u)
                   atIndex:4];
            [enc setBuffer:(order_b != nil ? order_b : c->ro_dummy)
                    offset:0u
                   atIndex:5];
            [enc setBuffer:f_b offset:f_off atIndex:6];
            [enc setBuffer:e_part_b offset:0u atIndex:7];
            [enc setBytes:&p length:sizeof p atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u, 1u)];
        }
        if (want_energy) {
            uint32_t rinfo[2] = {ng, e_out_b != nil ? 1u : 0u};
            [enc setComputePipelineState:c->reduce_dd];
            [enc setBuffer:e_part_b offset:0u atIndex:0];
            [enc setBuffer:(e_out_b != nil ? e_out_b : e_dd_b)
                    offset:(e_out_b != nil ? e_out_off : 0u)
                   atIndex:1];
            [enc setBuffer:e_dd_b offset:0u atIndex:2];
            [enc setBytes:rinfo length:sizeof rinfo atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u, 1u)];
        }
    }
}

static void encode_stiff_tet_only(
    id<MTLComputeCommandEncoder> enc, fem_gpu_cache *c, uint32_t n_verts,
    uint32_t t_start, uint32_t t_end, float mu, float lam, id<MTLBuffer> u_b,
    size_t u_off, id<MTLBuffer> tets_b, size_t tets_off, id<MTLBuffer> dm_b,
    size_t dm_off, id<MTLBuffer> vol_b, size_t vol_off, id<MTLBuffer> lame_b,
    size_t lame_off, const bm_fem_tet_coloring *coloring, id<MTLBuffer> order_b,
    id<MTLBuffer> y_b, size_t y_off, id<MTLBuffer> pcg_st_b, int check_pcg)
{
    const uint32_t per_lame = lame_b != nil ? 1u : 0u;
    const uint32_t chk = check_pcg ? 4u : 0u;
    if (coloring == NULL) {
        const uint32_t cnt = t_end - t_start;
        if (cnt == 0u) return;
        const uint32_t n_chunks = (cnt + FEM_KPT - 1u) / FEM_KPT;
        gpu_fem_stiff_p sp = {n_verts, t_start, t_end, per_lame | chk,
                              mu,      lam,     0.0f,  0u};
        [enc setComputePipelineState:c->stiff_atomic];
        [enc setBuffer:u_b offset:u_off atIndex:0];
        [enc setBuffer:tets_b offset:tets_off atIndex:1];
        [enc setBuffer:dm_b offset:dm_off atIndex:2];
        [enc setBuffer:vol_b offset:vol_off atIndex:3];
        [enc setBuffer:(lame_b != nil ? lame_b : c->ro_dummy)
                offset:(lame_b != nil ? lame_off : 0u)
               atIndex:4];
        [enc setBuffer:y_b offset:y_off atIndex:5];
        [enc setBuffer:(pcg_st_b != nil ? pcg_st_b : c->ro_dummy)
                offset:0u
               atIndex:6];
        [enc setBytes:&sp length:sizeof sp atIndex:7];
        NSUInteger tg = FEM_TET_TG;
        if (tg > c->stiff_atomic.maxTotalThreadsPerThreadgroup) {
            tg = c->stiff_atomic.maxTotalThreadsPerThreadgroup;
        }
        if (check_pcg && pcg_st_b != nil) {
            [enc dispatchThreadgroupsWithIndirectBuffer:pcg_st_b
                                   indirectBufferOffset:64u
                                  threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        } else {
            [enc dispatchThreads:MTLSizeMake(n_chunks, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        }
    } else {
        const uint32_t use_ord = (coloring->tet_order != NULL) ? 2u : 0u;
        NSUInteger tg = FEM_TET_TG;
        if (tg > c->stiff_colored.maxTotalThreadsPerThreadgroup) {
            tg = c->stiff_colored.maxTotalThreadsPerThreadgroup;
        }
        for (uint32_t col = 0u; col < coloring->n_colors; col++) {
            const uint32_t clo = coloring->color_offsets[col];
            const uint32_t chi = coloring->color_offsets[col + 1u];
            if (clo >= chi) continue;
            gpu_fem_stiff_p sp = {n_verts, clo,  chi,  per_lame | use_ord | chk,
                                  mu,      lam,  0.0f, 0u};
            [enc setComputePipelineState:c->stiff_colored];
            [enc setBuffer:u_b offset:u_off atIndex:0];
            [enc setBuffer:tets_b offset:tets_off atIndex:1];
            [enc setBuffer:dm_b offset:dm_off atIndex:2];
            [enc setBuffer:vol_b offset:vol_off atIndex:3];
            [enc setBuffer:(lame_b != nil ? lame_b : c->ro_dummy)
                    offset:(lame_b != nil ? lame_off : 0u)
                   atIndex:4];
            [enc setBuffer:(order_b != nil ? order_b : c->ro_dummy)
                    offset:0u
                   atIndex:5];
            [enc setBuffer:y_b offset:y_off atIndex:6];
            [enc setBuffer:(pcg_st_b != nil ? pcg_st_b : c->ro_dummy)
                    offset:0u
                   atIndex:7];
            [enc setBytes:&sp length:sizeof sp atIndex:8];
            [enc dispatchThreads:MTLSizeMake(chi - clo, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        }
    }
}

static void encode_mass_add(id<MTLComputeCommandEncoder> enc, fem_gpu_cache *c,
                            uint32_t n_verts, float alpha_m, id<MTLBuffer> y_b,
                            size_t y_off, id<MTLBuffer> u_b, size_t u_off,
                            id<MTLBuffer> mass_b, size_t mass_off)
{
    if (alpha_m <= 0.0f || mass_b == nil) return;
    gpu_fem_stiff_p sp = {n_verts, 0u, 0u, 0u, 0.0f, 0.0f, alpha_m, 0u};
    [enc setComputePipelineState:c->mass_add];
    [enc setBuffer:y_b offset:y_off atIndex:0];
    [enc setBuffer:u_b offset:u_off atIndex:1];
    [enc setBuffer:mass_b offset:mass_off atIndex:2];
    [enc setBytes:&sp length:sizeof sp atIndex:3];
    NSUInteger tg = 256u;
    if (tg > c->mass_add.maxTotalThreadsPerThreadgroup) {
        tg = c->mass_add.maxTotalThreadsPerThreadgroup;
    }
    [enc dispatchThreads:MTLSizeMake(n_verts, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_diag_core(id<MTLComputeCommandEncoder> enc, fem_gpu_cache *c,
                             uint32_t n_verts, uint32_t t_start, uint32_t t_end,
                             float mu, float lam, float alpha_m,
                             id<MTLBuffer> tets_b, size_t tets_off,
                             id<MTLBuffer> dm_b, size_t dm_off,
                             id<MTLBuffer> vol_b, size_t vol_off,
                             id<MTLBuffer> mass_b, size_t mass_off,
                             id<MTLBuffer> lame_b, size_t lame_off,
                             id<MTLBuffer> sym6_b, id<MTLBuffer> diag_b,
                             size_t diag_off, int do_invert)
{
    encode_zero_f32(enc, c, sym6_b, 0u, n_verts * 6u);
    const uint32_t cnt = t_end - t_start;
    if (cnt > 0u) {
        gpu_fem_stiff_p sp = {n_verts, t_start, t_end, lame_b != nil ? 1u : 0u,
                              mu,      lam,     alpha_m, 0u};
        [enc setComputePipelineState:c->diag_atomic];
        [enc setBuffer:tets_b offset:tets_off atIndex:0];
        [enc setBuffer:dm_b offset:dm_off atIndex:1];
        [enc setBuffer:vol_b offset:vol_off atIndex:2];
        [enc setBuffer:(lame_b != nil ? lame_b : c->ro_dummy)
                offset:(lame_b != nil ? lame_off : 0u)
               atIndex:3];
        [enc setBuffer:sym6_b offset:0u atIndex:4];
        [enc setBytes:&sp length:sizeof sp atIndex:5];
        NSUInteger tg = FEM_TET_TG;
        if (tg > c->diag_atomic.maxTotalThreadsPerThreadgroup) {
            tg = c->diag_atomic.maxTotalThreadsPerThreadgroup;
        }
        const uint32_t n_chunks = (cnt + FEM_KPT - 1u) / FEM_KPT;
        [enc dispatchThreads:MTLSizeMake(n_chunks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }
    if (do_invert) {
        gpu_fem_diag_inv_p dip = {n_verts, mass_b != nil ? 1u : 0u, alpha_m, 0u};
        [enc setComputePipelineState:c->diag_invert];
        [enc setBuffer:sym6_b offset:0u atIndex:0];
        [enc setBuffer:(mass_b != nil ? mass_b : c->ro_dummy)
                offset:(mass_b != nil ? mass_off : 0u)
               atIndex:1];
        [enc setBuffer:diag_b offset:diag_off atIndex:2];
        [enc setBytes:&dip length:sizeof dip atIndex:3];
        NSUInteger tg = 256u;
        if (tg > c->diag_invert.maxTotalThreadsPerThreadgroup) {
            tg = c->diag_invert.maxTotalThreadsPerThreadgroup;
        }
        [enc dispatchThreads:MTLSizeMake(n_verts, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }
}

static void encode_pcg_core(
    id<MTLComputeCommandEncoder> enc, fem_gpu_cache *c, uint32_t n_verts,
    uint32_t n_tets, float mu, float lam, float alpha_m, uint32_t max_iters,
    double rtol, int fixed_iters, id<MTLBuffer> tets_b, size_t tets_off,
    id<MTLBuffer> dm_b, size_t dm_off, id<MTLBuffer> vol_b, size_t vol_off,
    id<MTLBuffer> mass_b, size_t mass_off, id<MTLBuffer> lame_b,
    size_t lame_off, id<MTLBuffer> fixed_b, size_t fixed_off,
    id<MTLBuffer> ubc_b, size_t ubc_off, id<MTLBuffer> rhs_b, size_t rhs_off,
    id<MTLBuffer> diag_b, size_t diag_off, const bm_fem_tet_coloring *coloring,
    id<MTLBuffer> order_b, id<MTLBuffer> u_b, size_t u_off, id<MTLBuffer> sum_b,
    size_t sum_off, BmFemScratch *sc)
{
    id<MTLBuffer> r_b = sc->_priv[FEM_SC_PRIV_A];
    id<MTLBuffer> z_b = sc->_priv[FEM_SC_PRIV_B];
    id<MTLBuffer> p_b = sc->_priv[FEM_SC_PRIV_C];
    id<MTLBuffer> q_b = sc->_priv[FEM_SC_PRIV_D];
    id<MTLBuffer> pa_b = sc->_priv[FEM_SC_PRIV_PARTA];
    id<MTLBuffer> pb_b = sc->_priv[FEM_SC_PRIV_PARTB];
    id<MTLBuffer> st_b = sc->_sh[FEM_SC_SH_STATE];

    const int need_diag = (diag_b == nil);
    id<MTLBuffer> d_eff_b = diag_b;
    size_t d_eff_off = diag_off;
    if (need_diag) {
        // Compute exact 3x3 diag_inv into sc->_priv[FEM_SC_PRIV_B] (offset 0)
        // using sc->_priv[FEM_SC_PRIV_A] temporarily for sym6, then shift z_b
        // to follow diag_inv inside PRIV_B!
        encode_diag_core(enc, c, n_verts, 0u, n_tets, mu, lam, alpha_m, tets_b,
                         tets_off, dm_b, dm_off, vol_b, vol_off, mass_b,
                         mass_off, lame_b, lame_off, r_b, z_b, 0u, 1);
        d_eff_b = z_b;
        d_eff_off = 0u;
    }
    const size_t z_off =
        need_diag ? (((size_t)n_verts * 9u * sizeof(float) + 255u) & ~(size_t)255u)
                  : 0u;

    const uint32_t has_fix = fixed_b != nil ? 1u : 0u;
    const uint32_t has_bc = (fixed_b != nil && ubc_b != nil) ? 2u : 0u;
    const uint32_t has_mass = (mass_b != nil && alpha_m > 0.0f) ? 4u : 0u;
    const uint32_t f_it = fixed_iters ? 8u : 0u;
    const uint32_t ng = red_groups_for(n_verts);
    const uint32_t n_chunks = (n_tets + FEM_KPT - 1u) / FEM_KPT;
    NSUInteger stiff_tg = FEM_TET_TG;
    if (stiff_tg > c->stiff_atomic.maxTotalThreadsPerThreadgroup) {
        stiff_tg = c->stiff_atomic.maxTotalThreadsPerThreadgroup;
    }
    const uint32_t tet_groups =
        (n_chunks + (uint32_t)stiff_tg - 1u) / (uint32_t)stiff_tg;
    const uint32_t vec_groups = (n_verts * 3u + 255u) / 256u;
    const float rtol2 = (float)(rtol * rtol);

    gpu_fem_pcg_p pp = {n_verts,    has_fix | has_bc | has_mass | f_it,
                        alpha_m,    rtol2,
                        ng,         tet_groups,
                        vec_groups, 0u};
    [enc setComputePipelineState:c->pcg_init_u];
    [enc setBuffer:(fixed_b != nil ? fixed_b : c->ro_dummy)
            offset:(fixed_b != nil ? fixed_off : 0u)
           atIndex:0];
    [enc setBuffer:(ubc_b != nil ? ubc_b : c->ro_dummy)
            offset:(ubc_b != nil ? ubc_off : 0u)
           atIndex:1];
    [enc setBuffer:u_b offset:u_off atIndex:2];
    [enc setBuffer:q_b offset:0u atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:&pp length:sizeof pp atIndex:5];
    [enc dispatchThreads:MTLSizeMake(n_verts, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (has_bc != 0u) {
        encode_stiff_tet_only(enc, c, n_verts, 0u, n_tets, mu, lam, u_b, u_off,
                              tets_b, tets_off, dm_b, dm_off, vol_b, vol_off,
                              lame_b, lame_off, coloring, order_b, q_b, 0u, nil,
                              0);
        if (has_mass != 0u) {
            encode_mass_add(enc, c, n_verts, alpha_m, q_b, 0u, u_b, u_off,
                            mass_b, mass_off);
        }
        pp.flags |= 16u; // has_q
    }

    [enc setComputePipelineState:c->pcg_init_vecs];
    [enc setBuffer:(fixed_b != nil ? fixed_b : c->ro_dummy)
            offset:(fixed_b != nil ? fixed_off : 0u)
           atIndex:0];
    [enc setBuffer:rhs_b offset:rhs_off atIndex:1];
    [enc setBuffer:d_eff_b offset:d_eff_off atIndex:2];
    [enc setBuffer:q_b offset:0u atIndex:3];
    [enc setBuffer:r_b offset:0u atIndex:4];
    [enc setBuffer:z_b offset:z_off atIndex:5];
    [enc setBuffer:p_b offset:0u atIndex:6];
    [enc setBuffer:pa_b offset:0u atIndex:7];
    [enc setBuffer:pb_b offset:0u atIndex:8];
    [enc setBytes:&pp length:sizeof pp atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pcg_init_scalar];
    [enc setBuffer:pa_b offset:0u atIndex:0];
    [enc setBuffer:pb_b offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&pp length:sizeof pp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u, 1u)];

    const gpu_fem_vec_p vp3 = {n_verts * 3u, 0u};
    for (uint32_t it = 0u; it < max_iters; it++) {
        encode_stiff_tet_only(enc, c, n_verts, 0u, n_tets, mu, lam, p_b, 0u,
                              tets_b, tets_off, dm_b, dm_off, vol_b, vol_off,
                              lame_b, lame_off, coloring, order_b, q_b, 0u,
                              st_b, 1);

        [enc setComputePipelineState:c->pcg_mask_pq];
        [enc setBuffer:(fixed_b != nil ? fixed_b : c->ro_dummy)
                offset:(fixed_b != nil ? fixed_off : 0u)
               atIndex:0];
        [enc setBuffer:(mass_b != nil ? mass_b : c->ro_dummy)
                offset:(mass_b != nil ? mass_off : 0u)
               atIndex:1];
        [enc setBuffer:p_b offset:0u atIndex:2];
        [enc setBuffer:q_b offset:0u atIndex:3];
        [enc setBuffer:pa_b offset:0u atIndex:4];
        [enc setBuffer:st_b offset:0u atIndex:5];
        [enc setBytes:&pp length:sizeof pp atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:80u
                              threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u,
                                                                1u)];

        [enc setComputePipelineState:c->pcg_alpha];
        [enc setBuffer:pa_b offset:0u atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBytes:&pp length:sizeof pp atIndex:2];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:112u
                              threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u,
                                                                1u)];

        [enc setComputePipelineState:c->pcg_update_urz];
        [enc setBuffer:(fixed_b != nil ? fixed_b : c->ro_dummy)
                offset:(fixed_b != nil ? fixed_off : 0u)
               atIndex:0];
        [enc setBuffer:d_eff_b offset:d_eff_off atIndex:1];
        [enc setBuffer:p_b offset:0u atIndex:2];
        [enc setBuffer:q_b offset:0u atIndex:3];
        [enc setBuffer:u_b offset:u_off atIndex:4];
        [enc setBuffer:r_b offset:0u atIndex:5];
        [enc setBuffer:z_b offset:z_off atIndex:6];
        [enc setBuffer:pa_b offset:0u atIndex:7];
        [enc setBuffer:pb_b offset:0u atIndex:8];
        [enc setBuffer:st_b offset:0u atIndex:9];
        [enc setBytes:&pp length:sizeof pp atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:80u
                              threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u,
                                                                1u)];

        [enc setComputePipelineState:c->pcg_beta];
        [enc setBuffer:pa_b offset:0u atIndex:0];
        [enc setBuffer:pb_b offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                               indirectBufferOffset:112u
                              threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u,
                                                                1u)];

        if (it + 1u < max_iters) {
            [enc setComputePipelineState:c->pcg_update_p_zero_q];
            [enc setBuffer:z_b offset:z_off atIndex:0];
            [enc setBuffer:p_b offset:0u atIndex:1];
            [enc setBuffer:q_b offset:0u atIndex:2];
            [enc setBuffer:st_b offset:0u atIndex:3];
            [enc setBytes:&vp3 length:sizeof vp3 atIndex:4];
            [enc dispatchThreadgroupsWithIndirectBuffer:st_b
                                   indirectBufferOffset:96u
                                  threadsPerThreadgroup:MTLSizeMake(256u, 1u,
                                                                    1u)];
        }
    }

    if (sum_b != nil) {
        [enc setComputePipelineState:c->pcg_write_summary];
        [enc setBuffer:st_b offset:0u atIndex:0];
        [enc setBuffer:sum_b offset:sum_off atIndex:1];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }
}

static void encode_explicit_core(
    id<MTLComputeCommandEncoder> enc, fem_gpu_cache *c, uint32_t n_verts,
    uint32_t n_tets, float mu, float lam, float dt, float damp, float gx,
    float gy, float gz, uint32_t n_steps, int is_verlet, id<MTLBuffer> tets_b,
    size_t tets_off, id<MTLBuffer> dm_b, size_t dm_off, id<MTLBuffer> vol_b,
    size_t vol_off, id<MTLBuffer> mass_b, size_t mass_off, id<MTLBuffer> lame_b,
    size_t lame_off, id<MTLBuffer> fixed_b, size_t fixed_off,
    id<MTLBuffer> fext_b, size_t fext_off, const bm_fem_tet_coloring *coloring,
    id<MTLBuffer> order_b, id<MTLBuffer> x_b, size_t x_off, id<MTLBuffer> v_b,
    size_t v_off, id<MTLBuffer> f_out_b, size_t f_out_off, id<MTLBuffer> sum_b,
    size_t sum_off, int want_energies, BmFemScratch *sc)
{
    id<MTLBuffer> f_b = f_out_b != nil ? f_out_b : sc->_priv[FEM_SC_PRIV_A];
    const size_t f_off = f_out_b != nil ? f_out_off : 0u;
    id<MTLBuffer> pe_part_b = sc->_priv[FEM_SC_PRIV_PARTA];
    id<MTLBuffer> ke_part_b = sc->_priv[FEM_SC_PRIV_PARTB];
    id<MTLBuffer> dd_b = sc->_sh[FEM_SC_SH_STATE];

    const uint32_t has_fix = fixed_b != nil ? 1u : 0u;
    const uint32_t has_ext = fext_b != nil ? 2u : 0u;
    const uint32_t v_ng = red_groups_for(n_verts);
    uint32_t pe_ng = red_groups_for((n_tets + FEM_KPT - 1u) / FEM_KPT);
    if (coloring != NULL) {
        uint32_t max_col = 0u;
        for (uint32_t col = 0u; col < coloring->n_colors; col++) {
            uint32_t d =
                coloring->color_offsets[col + 1u] - coloring->color_offsets[col];
            if (d > max_col) max_col = d;
        }
        pe_ng = red_groups_for(max_col > 0u ? max_col : 1u);
    }

    encode_zero_f32(enc, c, f_b, f_off, n_verts * 3u);

    if (!is_verlet) {
        for (uint32_t s = 0u; s < n_steps; s++) {
            const int last = (s + 1u == n_steps);
            const int do_e = (want_energies && last);
            encode_nh_core(enc, c, n_verts, 0u, n_tets, mu, lam, x_b, x_off,
                           tets_b, tets_off, dm_b, dm_off, vol_b, vol_off,
                           lame_b, lame_off, coloring, order_b, f_b, f_off, 1,
                           do_e, pe_part_b, nil, 0u, dd_b);
            const uint32_t zf = (!last) ? 4u : 0u;
            const uint32_t wk = do_e ? 8u : 0u;
            gpu_fem_exp_p ep = {n_verts, has_fix | has_ext | zf | wk,
                                dt,      damp,
                                gx,      gy,
                                gz,      v_ng};
            [enc setComputePipelineState:c->exp_euler];
            [enc setBuffer:f_b offset:f_off atIndex:0];
            [enc setBuffer:(fext_b != nil ? fext_b : c->ro_dummy)
                    offset:(fext_b != nil ? fext_off : 0u)
                   atIndex:1];
            [enc setBuffer:mass_b offset:mass_off atIndex:2];
            [enc setBuffer:(fixed_b != nil ? fixed_b : c->ro_dummy)
                    offset:(fixed_b != nil ? fixed_off : 0u)
                   atIndex:3];
            [enc setBuffer:x_b offset:x_off atIndex:4];
            [enc setBuffer:v_b offset:v_off atIndex:5];
            [enc setBuffer:ke_part_b offset:0u atIndex:6];
            [enc setBytes:&ep length:sizeof ep atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(v_ng, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u, 1u)];
        }
    } else {
        encode_nh_core(enc, c, n_verts, 0u, n_tets, mu, lam, x_b, x_off, tets_b,
                       tets_off, dm_b, dm_off, vol_b, vol_off, lame_b, lame_off,
                       coloring, order_b, f_b, f_off, 1, 0, pe_part_b, nil, 0u,
                       dd_b);
        for (uint32_t s = 0u; s < n_steps; s++) {
            const int last = (s + 1u == n_steps);
            const int do_e = (want_energies && last);
            gpu_fem_exp_p ep1 = {n_verts, has_fix | has_ext, dt, damp,
                                 gx,      gy,                gz, v_ng};
            [enc setComputePipelineState:c->exp_verlet_half1];
            [enc setBuffer:f_b offset:f_off atIndex:0];
            [enc setBuffer:(fext_b != nil ? fext_b : c->ro_dummy)
                    offset:(fext_b != nil ? fext_off : 0u)
                   atIndex:1];
            [enc setBuffer:mass_b offset:mass_off atIndex:2];
            [enc setBuffer:(fixed_b != nil ? fixed_b : c->ro_dummy)
                    offset:(fixed_b != nil ? fixed_off : 0u)
                   atIndex:3];
            [enc setBuffer:x_b offset:x_off atIndex:4];
            [enc setBuffer:v_b offset:v_off atIndex:5];
            [enc setBytes:&ep1 length:sizeof ep1 atIndex:6];
            [enc dispatchThreads:MTLSizeMake(n_verts, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            encode_nh_core(enc, c, n_verts, 0u, n_tets, mu, lam, x_b, x_off,
                           tets_b, tets_off, dm_b, dm_off, vol_b, vol_off,
                           lame_b, lame_off, coloring, order_b, f_b, f_off, 1,
                           do_e, pe_part_b, nil, 0u, dd_b);

            gpu_fem_exp_p ep2 = {n_verts, has_fix | has_ext | (do_e ? 8u : 0u),
                                 dt,      damp,
                                 gx,      gy,
                                 gz,      v_ng};
            [enc setComputePipelineState:c->exp_verlet_half2];
            [enc setBuffer:f_b offset:f_off atIndex:0];
            [enc setBuffer:(fext_b != nil ? fext_b : c->ro_dummy)
                    offset:(fext_b != nil ? fext_off : 0u)
                   atIndex:1];
            [enc setBuffer:mass_b offset:mass_off atIndex:2];
            [enc setBuffer:(fixed_b != nil ? fixed_b : c->ro_dummy)
                    offset:(fixed_b != nil ? fixed_off : 0u)
                   atIndex:3];
            [enc setBuffer:v_b offset:v_off atIndex:4];
            [enc setBuffer:ke_part_b offset:0u atIndex:5];
            [enc setBytes:&ep2 length:sizeof ep2 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(v_ng, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u, 1u)];
        }
    }

    if (want_energies) {
        uint32_t sinfo[3] = {v_ng, pe_ng, sum_b != nil ? 1u : 0u};
        [enc setComputePipelineState:c->exp_write_summary];
        [enc setBuffer:ke_part_b offset:0u atIndex:0];
        [enc setBuffer:pe_part_b offset:0u atIndex:1];
        [enc setBuffer:(sum_b != nil ? sum_b : dd_b)
                offset:(sum_b != nil ? sum_off : 0u)
               atIndex:2];
        [enc setBuffer:dd_b offset:0u atIndex:3];
        [enc setBytes:sinfo length:sizeof sinfo atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(FEM_RED_TG, 1u, 1u)];
    }
}

// ---------------------------------------------------------------------------
// Composable Single-Command-Buffer Metal Encoders (_encode)
// ---------------------------------------------------------------------------

static bm_status check_prep_psos(fem_gpu_cache *c)
{
    if (check_pso_tg(c->zero_f32, 1u) != BM_OK ||
        check_pso_tg(c->prep_clear, 1u) != BM_OK ||
        check_pso_tg(c->tet_prep, FEM_RED_TG) != BM_OK ||
        check_pso_tg(c->prep_finalize, FEM_RED_TG) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static bm_status check_nh_psos(fem_gpu_cache *c, int colored)
{
    if (check_pso_tg(c->zero_f32, 1u) != BM_OK ||
        check_pso_tg(colored ? c->nh_colored : c->nh_atomic, FEM_RED_TG) !=
            BM_OK ||
        (!colored && check_pso_tg(c->nh_atomic_noe, 1u) != BM_OK) ||
        check_pso_tg(c->reduce_dd, FEM_RED_TG) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static bm_status check_stiff_psos(fem_gpu_cache *c, int colored)
{
    if (check_pso_tg(c->zero_f32, 1u) != BM_OK ||
        check_pso_tg(colored ? c->stiff_colored : c->stiff_atomic, 1u) !=
            BM_OK ||
        check_pso_tg(c->mass_add, 1u) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static bm_status check_diag_psos(fem_gpu_cache *c)
{
    if (check_pso_tg(c->zero_f32, 1u) != BM_OK ||
        check_pso_tg(c->diag_atomic, 1u) != BM_OK ||
        check_pso_tg(c->diag_invert, 1u) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static bm_status check_pcg_psos(fem_gpu_cache *c, int colored)
{
    if (check_stiff_psos(c, colored) != BM_OK ||
        check_diag_psos(c) != BM_OK ||
        check_pso_tg(c->pcg_init_u, 256u) != BM_OK ||
        check_pso_tg(c->pcg_init_vecs, FEM_RED_TG) != BM_OK ||
        check_pso_tg(c->pcg_init_scalar, FEM_RED_TG) != BM_OK ||
        check_pso_tg(c->pcg_mask_pq, FEM_RED_TG) != BM_OK ||
        check_pso_tg(c->pcg_alpha, FEM_RED_TG) != BM_OK ||
        check_pso_tg(c->pcg_update_urz, FEM_RED_TG) != BM_OK ||
        check_pso_tg(c->pcg_beta, FEM_RED_TG) != BM_OK ||
        check_pso_tg(c->pcg_update_p_zero_q, 256u) != BM_OK ||
        check_pso_tg(c->pcg_write_summary, 1u) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static bm_status check_exp_psos(fem_gpu_cache *c, int colored)
{
    if (check_nh_psos(c, colored) != BM_OK ||
        check_pso_tg(c->exp_euler, FEM_RED_TG) != BM_OK ||
        check_pso_tg(c->exp_verlet_half1, 256u) != BM_OK ||
        check_pso_tg(c->exp_verlet_half2, FEM_RED_TG) != BM_OK ||
        check_pso_tg(c->exp_write_summary, FEM_RED_TG) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static bm_status upload_order_if_needed(BmFemScratch *sc, id<MTLDevice> dev,
                                        const bm_fem_tet_coloring *coloring,
                                        id<MTLBuffer> *order_out)
{
    *order_out = nil;
    if (coloring == NULL || coloring->tet_order == NULL) {
        return BM_OK;
    }
    const size_t bytes = (size_t)coloring->n_tets * sizeof(uint32_t);
    if (!ensure_sh(sc, dev, FEM_SC_SH_ORDER, bytes)) {
        return BM_ERR_MEMORY;
    }
    memcpy(sc->_sh[FEM_SC_SH_ORDER].contents, coloring->tet_order, bytes);
    *order_out = sc->_sh[FEM_SC_SH_ORDER];
    return BM_OK;
}

bm_status bm_gpu_fem_tet_prep_f32_encode(
    bm_gpu_fem *ctx, void *cb_ptr, uint32_t n_verts, uint32_t n_tets,
    void *x0_buf, size_t x0_off, void *tets_buf, size_t tets_off, float rho,
    void *dm_inv_buf, size_t dm_inv_off, void *vol_buf, size_t vol_off,
    void *mass_buf, size_t mass_off, void *summary_buf, size_t summary_off,
    const bm_fem_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_fem_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (ctx == NULL || cb_ptr == NULL || !check_mesh_dims(n_verts, n_tets) ||
        !isfinite(rho) || rho <= 0.0f) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> x0b = (__bridge id<MTLBuffer>)x0_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mass_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t m_b = (size_t)n_verts * sizeof(float);
        const size_t s_b = BM_FEM_PREP_SUMMARY_U32 * sizeof(uint32_t);

        if (!check_range(x0b, x0_off, x_b, 4u) ||
            !check_range(tb, tets_off, t_b, 4u) ||
            !check_range(dmb, dm_inv_off, d_b, 4u) ||
            !check_range(vb, vol_off, v_b, 4u) ||
            !check_range(mb, mass_off, m_b, 4u) ||
            (sb != nil && !check_range(sb, summary_off, s_b, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(dmb, dm_inv_off, d_b, x0b, x0_off, x_b) ||
            bufs_overlap(dmb, dm_inv_off, d_b, tb, tets_off, t_b) ||
            bufs_overlap(vb, vol_off, v_b, x0b, x0_off, x_b) ||
            bufs_overlap(vb, vol_off, v_b, tb, tets_off, t_b) ||
            bufs_overlap(mb, mass_off, m_b, x0b, x0_off, x_b) ||
            bufs_overlap(mb, mass_off, m_b, tb, tets_off, t_b) ||
            bufs_overlap(dmb, dm_inv_off, d_b, vb, vol_off, v_b) ||
            bufs_overlap(dmb, dm_inv_off, d_b, mb, mass_off, m_b) ||
            bufs_overlap(vb, vol_off, v_b, mb, mass_off, m_b) ||
            (sb != nil &&
             (bufs_overlap(sb, summary_off, s_b, x0b, x0_off, x_b) ||
              bufs_overlap(sb, summary_off, s_b, tb, tets_off, t_b) ||
              bufs_overlap(sb, summary_off, s_b, dmb, dm_inv_off, d_b) ||
              bufs_overlap(sb, summary_off, s_b, vb, vol_off, v_b) ||
              bufs_overlap(sb, summary_off, s_b, mb, mass_off, m_b)))) {
            return BM_ERR_ARG;
        }
        st = check_prep_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmFemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        const size_t part_b = FEM_MAX_RED_GROUPS * 2u * sizeof(float);
        if (!ensure_sh(sc, ctx->dev, FEM_SC_SH_STATE, 256u) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTA, part_b)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_prep_core(enc, lazy_cache_get(ctx), n_verts, 0u, n_tets, rho, x0b, x0_off,
                         tb, tets_off, dmb, dm_inv_off, vb, vol_off, mb,
                         mass_off, sc->_sh[FEM_SC_SH_STATE],
                         sc->_priv[FEM_SC_PRIV_PARTA], sb, summary_off,
                         sb != nil);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_fem_tet_neohookean_f32_encode(
    bm_gpu_fem *ctx, void *cb_ptr, uint32_t n_verts, uint32_t n_tets,
    void *x_buf, size_t x_off, void *tets_buf, size_t tets_off,
    void *dm_inv_buf, size_t dm_inv_off, void *vol_buf, size_t vol_off,
    const bm_fem_material *mat, void *tet_lame_buf, size_t tet_lame_off,
    const bm_fem_tet_coloring *coloring, void *f_out_buf, size_t f_out_off,
    void *energy_buf, size_t energy_off, const bm_fem_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_fem_params_check(params, BM_FEM_FORCE_ACCUMULATE);
    if (st != BM_OK) return st;
    if (tet_lame_buf == NULL) {
        st = bm_fem_material_check(mat);
        if (st != BM_OK) return st;
    }
    if (ctx == NULL || cb_ptr == NULL || !check_mesh_dims(n_verts, n_tets) ||
        !check_coloring_host(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)tet_lame_buf;
        id<MTLBuffer> fb = (__bridge id<MTLBuffer>)f_out_buf;
        id<MTLBuffer> eb = (__bridge id<MTLBuffer>)energy_buf;

        const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
        const size_t e_b = BM_FEM_ENERGY_FLOATS * sizeof(float);

        if (!check_range(xb, x_off, x_b, 4u) ||
            !check_range(tb, tets_off, t_b, 4u) ||
            !check_range(dmb, dm_inv_off, d_b, 4u) ||
            !check_range(vb, vol_off, v_b, 4u) ||
            (lb != nil && !check_range(lb, tet_lame_off, l_b, 4u)) ||
            !check_range(fb, f_out_off, x_b, 4u) ||
            (eb != nil && !check_range(eb, energy_off, e_b, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(fb, f_out_off, x_b, xb, x_off, x_b) ||
            bufs_overlap(fb, f_out_off, x_b, tb, tets_off, t_b) ||
            bufs_overlap(fb, f_out_off, x_b, dmb, dm_inv_off, d_b) ||
            bufs_overlap(fb, f_out_off, x_b, vb, vol_off, v_b) ||
            (lb != nil && bufs_overlap(fb, f_out_off, x_b, lb, tet_lame_off, l_b)) ||
            (eb != nil &&
             (bufs_overlap(eb, energy_off, e_b, xb, x_off, x_b) ||
              bufs_overlap(eb, energy_off, e_b, tb, tets_off, t_b) ||
              bufs_overlap(eb, energy_off, e_b, dmb, dm_inv_off, d_b) ||
              bufs_overlap(eb, energy_off, e_b, vb, vol_off, v_b) ||
              (lb != nil &&
               bufs_overlap(eb, energy_off, e_b, lb, tet_lame_off, l_b)) ||
              bufs_overlap(eb, energy_off, e_b, fb, f_out_off, x_b)))) {
            return BM_ERR_ARG;
        }
        st = check_nh_psos(lazy_cache_get(ctx), coloring != NULL);
        if (st != BM_OK) return st;

        BmFemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        const size_t part_b = FEM_MAX_RED_GROUPS * 2u * sizeof(float);
        id<MTLBuffer> order_b = nil;
        if (!ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTA, part_b) ||
            !ensure_sh(sc, ctx->dev, FEM_SC_SH_STATE, 256u) ||
            upload_order_if_needed(sc, ctx->dev, coloring, &order_b) != BM_OK) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        const int acc = (params != NULL &&
                         (params->flags & BM_FEM_FORCE_ACCUMULATE) != 0u);
        const float mu = mat != NULL ? mat->mu : 1.0f;
        const float lam = mat != NULL ? mat->lambda : 1.0f;
        encode_nh_core(enc, lazy_cache_get(ctx), n_verts, 0u, n_tets, mu, lam, xb, x_off,
                       tb, tets_off, dmb, dm_inv_off, vb, vol_off, lb,
                       tet_lame_off, coloring, order_b, fb, f_out_off, acc,
                       eb != nil, sc->_priv[FEM_SC_PRIV_PARTA], eb, energy_off,
                       sc->_sh[FEM_SC_SH_STATE]);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_fem_tet_stiffness_f32_encode(
    bm_gpu_fem *ctx, void *cb_ptr, uint32_t n_verts, uint32_t n_tets,
    void *u_buf, size_t u_off, void *tets_buf, size_t tets_off,
    void *dm_inv_buf, size_t dm_inv_off, void *vol_buf, size_t vol_off,
    void *mass_buf, size_t mass_off, float alpha_m, const bm_fem_material *mat,
    void *tet_lame_buf, size_t tet_lame_off,
    const bm_fem_tet_coloring *coloring, void *y_out_buf, size_t y_out_off,
    const bm_fem_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_fem_params_check(params, BM_FEM_FORCE_ACCUMULATE);
    if (st != BM_OK) return st;
    if (tet_lame_buf == NULL) {
        st = bm_fem_material_check(mat);
        if (st != BM_OK) return st;
    }
    if (ctx == NULL || cb_ptr == NULL || !check_mesh_dims(n_verts, n_tets) ||
        !isfinite(alpha_m) || alpha_m < 0.0f ||
        (alpha_m > 0.0f && mass_buf == NULL) ||
        !check_coloring_host(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> ub = (__bridge id<MTLBuffer>)u_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mass_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)tet_lame_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_out_buf;

        const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t m_b = (size_t)n_verts * sizeof(float);
        const size_t l_b = (size_t)n_tets * 2u * sizeof(float);

        if (!check_range(ub, u_off, x_b, 4u) ||
            !check_range(tb, tets_off, t_b, 4u) ||
            !check_range(dmb, dm_inv_off, d_b, 4u) ||
            !check_range(vb, vol_off, v_b, 4u) ||
            (mb != nil && !check_range(mb, mass_off, m_b, 4u)) ||
            (lb != nil && !check_range(lb, tet_lame_off, l_b, 4u)) ||
            !check_range(yb, y_out_off, x_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(yb, y_out_off, x_b, ub, u_off, x_b) ||
            bufs_overlap(yb, y_out_off, x_b, tb, tets_off, t_b) ||
            bufs_overlap(yb, y_out_off, x_b, dmb, dm_inv_off, d_b) ||
            bufs_overlap(yb, y_out_off, x_b, vb, vol_off, v_b) ||
            (mb != nil && bufs_overlap(yb, y_out_off, x_b, mb, mass_off, m_b)) ||
            (lb != nil &&
             bufs_overlap(yb, y_out_off, x_b, lb, tet_lame_off, l_b))) {
            return BM_ERR_ARG;
        }
        st = check_stiff_psos(lazy_cache_get(ctx), coloring != NULL);
        if (st != BM_OK) return st;

        BmFemScratch *sc = nil;
        id<MTLBuffer> order_b = nil;
        if (coloring != NULL && coloring->tet_order != NULL) {
            sc = [ctx->encode_pool borrowForDevice:ctx->dev];
            if (sc == nil) return BM_ERR_MEMORY;
            if (upload_order_if_needed(sc, ctx->dev, coloring, &order_b) !=
                BM_OK) {
                [ctx->encode_pool recycle:sc];
                return BM_ERR_MEMORY;
            }
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            if (sc != nil) [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        const int acc = (params != NULL &&
                         (params->flags & BM_FEM_FORCE_ACCUMULATE) != 0u);
        const float mu = mat != NULL ? mat->mu : 1.0f;
        const float lam = mat != NULL ? mat->lambda : 1.0f;
        if (!acc) {
            encode_zero_f32(enc, lazy_cache_get(ctx), yb, y_out_off, n_verts * 3u);
        }
        encode_stiff_tet_only(enc, lazy_cache_get(ctx), n_verts, 0u, n_tets, mu, lam, ub,
                              u_off, tb, tets_off, dmb, dm_inv_off, vb, vol_off,
                              lb, tet_lame_off, coloring, order_b, yb,
                              y_out_off, nil, 0);
        if (alpha_m > 0.0f) {
            encode_mass_add(enc, lazy_cache_get(ctx), n_verts, alpha_m, yb, y_out_off,
                            ub, u_off, mb, mass_off);
        }
        [enc endEncoding];
        if (sc != nil) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
            [ctx->encode_pool recycle:sc];
        }
        return BM_OK;
    }
}

bm_status bm_gpu_fem_tet_diag_f32_encode(
    bm_gpu_fem *ctx, void *cb_ptr, uint32_t n_verts, uint32_t n_tets,
    void *tets_buf, size_t tets_off, void *dm_inv_buf, size_t dm_inv_off,
    void *vol_buf, size_t vol_off, void *mass_buf, size_t mass_off,
    float alpha_m, const bm_fem_material *mat, void *tet_lame_buf,
    size_t tet_lame_off, const bm_fem_tet_coloring *coloring,
    void *diag_inv_buf, size_t diag_inv_off, const bm_fem_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_fem_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (tet_lame_buf == NULL) {
        st = bm_fem_material_check(mat);
        if (st != BM_OK) return st;
    }
    if (ctx == NULL || cb_ptr == NULL || !check_mesh_dims(n_verts, n_tets) ||
        !isfinite(alpha_m) || alpha_m < 0.0f ||
        (alpha_m > 0.0f && mass_buf == NULL) ||
        !check_coloring_host(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mass_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)tet_lame_buf;
        id<MTLBuffer> outb = (__bridge id<MTLBuffer>)diag_inv_buf;

        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t m_b = (size_t)n_verts * sizeof(float);
        const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
        const size_t o_b = (size_t)n_verts * 9u * sizeof(float);

        if (!check_range(tb, tets_off, t_b, 4u) ||
            !check_range(dmb, dm_inv_off, d_b, 4u) ||
            !check_range(vb, vol_off, v_b, 4u) ||
            (mb != nil && !check_range(mb, mass_off, m_b, 4u)) ||
            (lb != nil && !check_range(lb, tet_lame_off, l_b, 4u)) ||
            !check_range(outb, diag_inv_off, o_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(outb, diag_inv_off, o_b, tb, tets_off, t_b) ||
            bufs_overlap(outb, diag_inv_off, o_b, dmb, dm_inv_off, d_b) ||
            bufs_overlap(outb, diag_inv_off, o_b, vb, vol_off, v_b) ||
            (mb != nil &&
             bufs_overlap(outb, diag_inv_off, o_b, mb, mass_off, m_b)) ||
            (lb != nil &&
             bufs_overlap(outb, diag_inv_off, o_b, lb, tet_lame_off, l_b))) {
            return BM_ERR_ARG;
        }
        st = check_diag_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        BmFemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        const size_t s6_b = (size_t)n_verts * 6u * sizeof(float);
        if (!ensure_priv(sc, ctx->dev, FEM_SC_PRIV_A, s6_b)) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        const float mu = mat != NULL ? mat->mu : 1.0f;
        const float lam = mat != NULL ? mat->lambda : 1.0f;
        encode_diag_core(enc, lazy_cache_get(ctx), n_verts, 0u, n_tets, mu, lam, alpha_m,
                         tb, tets_off, dmb, dm_inv_off, vb, vol_off, mb,
                         mass_off, lb, tet_lame_off, sc->_priv[FEM_SC_PRIV_A],
                         outb, diag_inv_off, 1);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_fem_tet_pcg_solve_f32_encode(
    bm_gpu_fem *ctx, void *cb_ptr, uint32_t n_verts, uint32_t n_tets,
    void *tets_buf, size_t tets_off, void *dm_inv_buf, size_t dm_inv_off,
    void *vol_buf, size_t vol_off, void *mass_buf, size_t mass_off,
    void *tet_lame_buf, size_t tet_lame_off, void *fixed_buf, size_t fixed_off,
    void *u_bc_buf, size_t u_bc_off, void *rhs_buf, size_t rhs_off,
    void *diag_inv_buf, size_t diag_inv_off,
    const bm_fem_tet_coloring *coloring, void *u_out_buf, size_t u_out_off,
    void *summary_buf, size_t summary_off, const bm_fem_pcg_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_fem_pcg_params_check(params);
    if (st != BM_OK) return st;
    const float mu = params != NULL ? params->mu : 1.0f;
    const float lam = params != NULL ? params->lambda : 1.0f;
    const float alpha_m = params != NULL ? params->alpha_m : 0.0f;
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 200u;
    const double rtol =
        (params != NULL && params->rtol > 0.0) ? params->rtol : 1e-5;
    const int fixed_iters =
        (params != NULL && (params->flags & BM_FEM_PCG_FIXED_ITERS) != 0u);

    if (ctx == NULL || cb_ptr == NULL || !check_mesh_dims(n_verts, n_tets) ||
        (alpha_m > 0.0f && mass_buf == NULL) ||
        !check_coloring_host(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mass_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)tet_lame_buf;
        id<MTLBuffer> fxb = (__bridge id<MTLBuffer>)fixed_buf;
        id<MTLBuffer> ubc = (__bridge id<MTLBuffer>)u_bc_buf;
        id<MTLBuffer> rhs = (__bridge id<MTLBuffer>)rhs_buf;
        id<MTLBuffer> dib = (__bridge id<MTLBuffer>)diag_inv_buf;
        id<MTLBuffer> uob = (__bridge id<MTLBuffer>)u_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t m_b = (size_t)n_verts * sizeof(float);
        const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
        const size_t fx_b = (size_t)n_verts;
        const size_t di_b = (size_t)n_verts * 9u * sizeof(float);
        const size_t s_b = BM_FEM_PCG_SUMMARY_FLOATS * sizeof(float);

        if (!check_range(tb, tets_off, t_b, 4u) ||
            !check_range(dmb, dm_inv_off, d_b, 4u) ||
            !check_range(vb, vol_off, v_b, 4u) ||
            (mb != nil && !check_range(mb, mass_off, m_b, 4u)) ||
            (lb != nil && !check_range(lb, tet_lame_off, l_b, 4u)) ||
            (fxb != nil && !check_range(fxb, fixed_off, fx_b, 1u)) ||
            (ubc != nil && !check_range(ubc, u_bc_off, x_b, 4u)) ||
            !check_range(rhs, rhs_off, x_b, 4u) ||
            (dib != nil && !check_range(dib, diag_inv_off, di_b, 4u)) ||
            !check_range(uob, u_out_off, x_b, 4u) ||
            (sb != nil && !check_range(sb, summary_off, s_b, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(uob, u_out_off, x_b, tb, tets_off, t_b) ||
            bufs_overlap(uob, u_out_off, x_b, dmb, dm_inv_off, d_b) ||
            bufs_overlap(uob, u_out_off, x_b, vb, vol_off, v_b) ||
            (mb != nil && bufs_overlap(uob, u_out_off, x_b, mb, mass_off, m_b)) ||
            (lb != nil && bufs_overlap(uob, u_out_off, x_b, lb, tet_lame_off, l_b)) ||
            (fxb != nil && bufs_overlap(uob, u_out_off, x_b, fxb, fixed_off, fx_b)) ||
            (ubc != nil && bufs_overlap(uob, u_out_off, x_b, ubc, u_bc_off, x_b)) ||
            bufs_overlap(uob, u_out_off, x_b, rhs, rhs_off, x_b) ||
            (dib != nil && bufs_overlap(uob, u_out_off, x_b, dib, diag_inv_off, di_b)) ||
            (sb != nil &&
             (bufs_overlap(sb, summary_off, s_b, uob, u_out_off, x_b) ||
              bufs_overlap(sb, summary_off, s_b, tb, tets_off, t_b) ||
              bufs_overlap(sb, summary_off, s_b, dmb, dm_inv_off, d_b) ||
              bufs_overlap(sb, summary_off, s_b, vb, vol_off, v_b) ||
              (mb != nil && bufs_overlap(sb, summary_off, s_b, mb, mass_off, m_b)) ||
              (lb != nil && bufs_overlap(sb, summary_off, s_b, lb, tet_lame_off, l_b)) ||
              (fxb != nil && bufs_overlap(sb, summary_off, s_b, fxb, fixed_off, fx_b)) ||
              (ubc != nil && bufs_overlap(sb, summary_off, s_b, ubc, u_bc_off, x_b)) ||
              bufs_overlap(sb, summary_off, s_b, rhs, rhs_off, x_b) ||
              (dib != nil &&
               bufs_overlap(sb, summary_off, s_b, dib, diag_inv_off, di_b))))) {
            return BM_ERR_ARG;
        }
        st = check_pcg_psos(lazy_cache_get(ctx), coloring != NULL);
        if (st != BM_OK) return st;

        BmFemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        const size_t need_a = dib == nil ? ((size_t)n_verts * 6u * sizeof(float))
                                         : x_b;
        const size_t need_b =
            dib == nil ? (((di_b + 255u) & ~(size_t)255u) + x_b) : x_b;
        const size_t part_b = FEM_MAX_RED_GROUPS * 2u * sizeof(float);
        id<MTLBuffer> order_b = nil;
        if (!ensure_priv(sc, ctx->dev, FEM_SC_PRIV_A, need_a) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_B, need_b) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_C, x_b) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_D, x_b) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTA, part_b) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTB, part_b) ||
            !ensure_sh(sc, ctx->dev, FEM_SC_SH_STATE, 256u) ||
            upload_order_if_needed(sc, ctx->dev, coloring, &order_b) != BM_OK) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_pcg_core(enc, lazy_cache_get(ctx), n_verts, n_tets, mu, lam, alpha_m,
                        max_iters, rtol, fixed_iters, tb, tets_off, dmb,
                        dm_inv_off, vb, vol_off, mb, mass_off, lb, tet_lame_off,
                        fxb, fixed_off, ubc, u_bc_off, rhs, rhs_off, dib,
                        diag_inv_off, coloring, order_b, uob, u_out_off, sb,
                        summary_off, sc);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_fem_tet_explicit_steps_f32_encode(
    bm_gpu_fem *ctx, void *cb_ptr, uint32_t n_verts, uint32_t n_tets,
    void *tets_buf, size_t tets_off, void *dm_inv_buf, size_t dm_inv_off,
    void *vol_buf, size_t vol_off, void *mass_buf, size_t mass_off,
    void *tet_lame_buf, size_t tet_lame_off, void *fixed_buf, size_t fixed_off,
    void *f_ext_buf, size_t f_ext_off, const bm_fem_tet_coloring *coloring,
    void *x_io_buf, size_t x_io_off, void *v_io_buf, size_t v_io_off,
    void *f_out_buf, size_t f_out_off, void *summary_buf, size_t summary_off,
    const bm_fem_explicit_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    bm_status st = bm_fem_explicit_params_check(params);
    if (st != BM_OK) return st;
    const float mu = params != NULL ? params->mu : 1.0f;
    const float lam = params != NULL ? params->lambda : 1.0f;
    const float dt = params != NULL ? params->dt : 1e-3f;
    const float damping = params != NULL ? params->damping : 0.0f;
    const float gx = params != NULL ? params->gx : 0.0f;
    const float gy = params != NULL ? params->gy : 0.0f;
    const float gz = params != NULL ? params->gz : 0.0f;
    const uint32_t n_steps = params != NULL ? params->n_steps : 1u;
    const int is_verlet =
        (params != NULL && (params->flags & BM_FEM_EXPLICIT_VERLET) != 0u);
    const float damp =
        damping == 0.0f ? 1.0f : (float)exp(-(double)damping * (double)dt);

    if (ctx == NULL || cb_ptr == NULL || !check_mesh_dims(n_verts, n_tets) ||
        !check_coloring_host(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mass_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)tet_lame_buf;
        id<MTLBuffer> fxb = (__bridge id<MTLBuffer>)fixed_buf;
        id<MTLBuffer> feb = (__bridge id<MTLBuffer>)f_ext_buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_io_buf;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)v_io_buf;
        id<MTLBuffer> fob = (__bridge id<MTLBuffer>)f_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)summary_buf;

        const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t m_b = (size_t)n_verts * sizeof(float);
        const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
        const size_t fx_b = (size_t)n_verts;
        const size_t s_b = BM_FEM_EXPLICIT_SUMMARY_FLOATS * sizeof(float);

        if (!check_range(tb, tets_off, t_b, 4u) ||
            !check_range(dmb, dm_inv_off, d_b, 4u) ||
            !check_range(vb, vol_off, v_b, 4u) ||
            !check_range(mb, mass_off, m_b, 4u) ||
            (lb != nil && !check_range(lb, tet_lame_off, l_b, 4u)) ||
            (fxb != nil && !check_range(fxb, fixed_off, fx_b, 1u)) ||
            (feb != nil && !check_range(feb, f_ext_off, x_b, 4u)) ||
            !check_range(xb, x_io_off, x_b, 4u) ||
            !check_range(vob, v_io_off, x_b, 4u) ||
            (fob != nil && !check_range(fob, f_out_off, x_b, 4u)) ||
            (sb != nil && !check_range(sb, summary_off, s_b, 4u))) {
            return BM_ERR_ARG;
        }
        // Check all mutable outputs against each other and every read input.
        id<MTLBuffer> r_bufs[7] = {tb, dmb, vb, mb, lb, fxb, feb};
        size_t r_offs[7] = {tets_off, dm_inv_off, vol_off,  mass_off,
                            tet_lame_off, fixed_off, f_ext_off};
        size_t r_lens[7] = {t_b, d_b, v_b, m_b, l_b, fx_b, x_b};
        id<MTLBuffer> w_bufs[4] = {xb, vob, fob, sb};
        size_t w_offs[4] = {x_io_off, v_io_off, f_out_off, summary_off};
        size_t w_lens[4] = {x_b, x_b, x_b, s_b};
        for (int wi = 0; wi < 4; wi++) {
            if (w_bufs[wi] == nil) continue;
            for (int wj = wi + 1; wj < 4; wj++) {
                if (w_bufs[wj] != nil &&
                    bufs_overlap(w_bufs[wi], w_offs[wi], w_lens[wi], w_bufs[wj],
                                 w_offs[wj], w_lens[wj])) {
                    return BM_ERR_ARG;
                }
            }
            for (int ri = 0; ri < 7; ri++) {
                if (r_bufs[ri] != nil &&
                    bufs_overlap(w_bufs[wi], w_offs[wi], w_lens[wi], r_bufs[ri],
                                 r_offs[ri], r_lens[ri])) {
                    return BM_ERR_ARG;
                }
            }
        }
        st = check_exp_psos(lazy_cache_get(ctx), coloring != NULL);
        if (st != BM_OK) return st;

        BmFemScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        const size_t part_b = FEM_MAX_RED_GROUPS * 2u * sizeof(float);
        id<MTLBuffer> order_b = nil;
        if ((fob == nil && !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_A, x_b)) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTA, part_b) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTB, part_b) ||
            !ensure_sh(sc, ctx->dev, FEM_SC_SH_STATE, 256u) ||
            upload_order_if_needed(sc, ctx->dev, coloring, &order_b) != BM_OK) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_MEMORY;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->encode_pool recycle:sc];
            return BM_ERR_METAL;
        }
        encode_explicit_core(enc, lazy_cache_get(ctx), n_verts, n_tets, mu, lam, dt,
                             damp, gx, gy, gz, n_steps, is_verlet, tb, tets_off,
                             dmb, dm_inv_off, vb, vol_off, mb, mass_off, lb,
                             tet_lame_off, fxb, fixed_off, feb, f_ext_off,
                             coloring, order_b, xb, x_io_off, vob, v_io_off,
                             fob, f_out_off, sb, summary_off, sb != nil, sc);
        [enc endEncoding];
        const uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        [ctx->encode_pool recycle:sc];
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Synchronous GPU / CPU / Whole-Machine Unified-Memory FEM APIs
// ---------------------------------------------------------------------------

static bm_status check_sync_buffers_priv(bm_fem_mode mode,
                                         id<MTLBuffer> const *bufs, int count,
                                         int *any_priv_out)
{
    int any_priv = 0;
    for (int i = 0; i < count; i++) {
        if (is_private_buf(bufs[i])) {
            any_priv = 1;
            break;
        }
    }
    if (any_priv_out != NULL) {
        *any_priv_out = any_priv;
    }
    if (any_priv && (mode == BM_FEM_CPU || mode == BM_FEM_HETERO)) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_gpu_fem_tet_prep_f32(bm_gpu_fem *ctx, uint32_t n_verts,
                                  uint32_t n_tets, void *x0_buf, void *tets_buf,
                                  float rho, void *dm_inv_buf, void *vol_buf,
                                  void *mass_buf, const bm_fem_params *params,
                                  bm_fem_prep_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    bm_status st = bm_fem_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (ctx == NULL || !check_mesh_dims(n_verts, n_tets) || !isfinite(rho) ||
        rho <= 0.0f) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> x0b = (__bridge id<MTLBuffer>)x0_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mass_buf;

        const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t m_b = (size_t)n_verts * sizeof(float);

        if (!check_range(x0b, 0u, x_b, 4u) || !check_range(tb, 0u, t_b, 4u) ||
            !check_range(dmb, 0u, d_b, 4u) || !check_range(vb, 0u, v_b, 4u) ||
            !check_range(mb, 0u, m_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(dmb, 0u, d_b, x0b, 0u, x_b) ||
            bufs_overlap(dmb, 0u, d_b, tb, 0u, t_b) ||
            bufs_overlap(vb, 0u, v_b, x0b, 0u, x_b) ||
            bufs_overlap(vb, 0u, v_b, tb, 0u, t_b) ||
            bufs_overlap(mb, 0u, m_b, x0b, 0u, x_b) ||
            bufs_overlap(mb, 0u, m_b, tb, 0u, t_b) ||
            bufs_overlap(dmb, 0u, d_b, vb, 0u, v_b) ||
            bufs_overlap(dmb, 0u, d_b, mb, 0u, m_b) ||
            bufs_overlap(vb, 0u, v_b, mb, 0u, m_b)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> active[5] = {x0b, tb, dmb, vb, mb};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 5, &any_priv);
        if (st != BM_OK) return st;

        const uint32_t req_t = params != NULL ? params->threads : 0u;
        const int use_cpu =
            (ctx->mode == BM_FEM_CPU) ||
            (ctx->mode == BM_FEM_AUTO && !any_priv && n_tets < 4096u);
        if (use_cpu) {
            return bm_cpu_fem_tet_prep_f32(
                n_verts, n_tets, (const float *)x0b.contents,
                (const uint32_t *)tb.contents, rho, (float *)dmb.contents,
                (float *)vb.contents, (float *)mb.contents, params, info);
        }

        st = check_prep_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        BmFemScratch *sc = ctx->sync_scratch;
        const size_t part_b = FEM_MAX_RED_GROUPS * 2u * sizeof(float);
        if (!ensure_sh(sc, ctx->dev, FEM_SC_SH_STATE, 256u) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTA, part_b)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        const int try_hetero = (ctx->mode == BM_FEM_HETERO && !any_priv);
        if (try_hetero) {
            const uint64_t key = shape_key_fem(n_verts, n_tets, 1u);
            const double frac = hetero_choose_frac(ctx, FEM_OP_PREP, key,
                                                   (double)n_tets, 0.72);
            const uint32_t gpu_tets = plan_hetero_tet_split(n_tets, frac);
            if (gpu_tets > 0u && gpu_tets < n_tets &&
                ensure_sh(sc, ctx->dev, FEM_SC_SH_CPU, m_b)) {
                const int cal_wait =
                    want_hetero_cal_wait(ctx, FEM_OP_PREP, key) ||
                    (info != NULL);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                encode_prep_core(enc, lazy_cache_get(ctx), n_verts, 0u, gpu_tets, rho,
                                 x0b, 0u, tb, 0u, dmb, 0u, vb, 0u, mb, 0u,
                                 sc->_sh[FEM_SC_SH_STATE],
                                 sc->_priv[FEM_SC_PRIV_PARTA], nil, 0u, 0);
                [enc endEncoding];
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                const uint64_t t_commit = bm_cpu_now_ns();
                [cb commit];

                uint32_t c_deg = 0u, c_oob = 0u, vmin = 0u, vmax = 0u;
                double c_vol = 0.0;
                float *m_cpu = (float *)sc->_sh[FEM_SC_SH_CPU].contents;
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_fem_tet_prep_range(
                    n_verts, (const float *)x0b.contents,
                    (const uint32_t *)tb.contents, rho, (float *)dmb.contents,
                    (float *)vb.contents, m_cpu, 1, gpu_tets, n_tets, req_t,
                    &c_deg, &c_oob, &c_vol, &vmin, &vmax);
                const uint64_t tc1 = bm_cpu_now_ns();

                int gpu_early = 0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (info != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_join = bm_cpu_now_ns();
                if (gst != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return gst;
                }
                hetero_record(ctx, FEM_OP_PREP, key, (double)gpu_tets,
                              (double)(n_tets - gpu_tets), t_commit, cb,
                              tc1 - tc0, t_join - t_commit, cal_wait,
                              gpu_early);

                if (vmax > vmin) {
                    bm_cpu_fem_vec_add_neon((float *)mb.contents + vmin,
                                            m_cpu + vmin,
                                            (size_t)(vmax - vmin), req_t);
                }
                const gpu_fem_prep_state *pst =
                    (const gpu_fem_prep_state *)sc->_sh[FEM_SC_SH_STATE]
                        .contents;
                const uint32_t tot_deg = pst->deg_tets + c_deg;
                const uint32_t tot_oob = pst->oob_tets + c_oob;
                const double tot_vol =
                    (double)pst->vol_hi + (double)pst->vol_lo + c_vol;
                if (info != NULL) {
                    info->degenerate_tets = tot_deg;
                    info->oob_tets = tot_oob;
                    info->total_volume = tot_vol;
                    info->total_mass = tot_vol * (double)rho;
                    info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                if (tot_oob > 0u || cst == BM_ERR_RANGE) return BM_ERR_RANGE;
                if (tot_deg > 0u || cst == BM_ERR_FORMAT) return BM_ERR_FORMAT;
                return cst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        encode_prep_core(enc, lazy_cache_get(ctx), n_verts, 0u, n_tets, rho, x0b, 0u, tb,
                         0u, dmb, 0u, vb, 0u, mb, 0u, sc->_sh[FEM_SC_SH_STATE],
                         sc->_priv[FEM_SC_PRIV_PARTA], nil, 0u, 0);
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gpu_ns : NULL);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        const gpu_fem_prep_state *pst =
            (const gpu_fem_prep_state *)sc->_sh[FEM_SC_SH_STATE].contents;
        const uint32_t deg = pst->deg_tets;
        const uint32_t oob = pst->oob_tets;
        const double vsum = (double)pst->vol_hi + (double)pst->vol_lo;
        if (info != NULL) {
            info->degenerate_tets = deg;
            info->oob_tets = oob;
            info->total_volume = vsum;
            info->total_mass = vsum * (double)rho;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        if (oob > 0u) return BM_ERR_RANGE;
        if (deg > 0u) return BM_ERR_FORMAT;
        return BM_OK;
    }
}

bm_status bm_gpu_fem_tet_neohookean_f32(
    bm_gpu_fem *ctx, uint32_t n_verts, uint32_t n_tets, void *x_buf,
    void *tets_buf, void *dm_inv_buf, void *vol_buf, const bm_fem_material *mat,
    void *tet_lame_buf, const bm_fem_tet_coloring *coloring, void *f_out_buf,
    double *energy_out, const bm_fem_params *params,
    bm_fem_neohookean_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (energy_out != NULL) *energy_out = 0.0;
    bm_status st = bm_fem_params_check(params, BM_FEM_FORCE_ACCUMULATE);
    if (st != BM_OK) return st;
    if (tet_lame_buf == NULL) {
        st = bm_fem_material_check(mat);
        if (st != BM_OK) return st;
    }
    if (ctx == NULL || !check_mesh_dims(n_verts, n_tets) ||
        !check_coloring_host(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)tet_lame_buf;
        id<MTLBuffer> fb = (__bridge id<MTLBuffer>)f_out_buf;

        const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t l_b = (size_t)n_tets * 2u * sizeof(float);

        if (!check_range(xb, 0u, x_b, 4u) || !check_range(tb, 0u, t_b, 4u) ||
            !check_range(dmb, 0u, d_b, 4u) || !check_range(vb, 0u, v_b, 4u) ||
            (lb != nil && !check_range(lb, 0u, l_b, 4u)) ||
            !check_range(fb, 0u, x_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(fb, 0u, x_b, xb, 0u, x_b) ||
            bufs_overlap(fb, 0u, x_b, tb, 0u, t_b) ||
            bufs_overlap(fb, 0u, x_b, dmb, 0u, d_b) ||
            bufs_overlap(fb, 0u, x_b, vb, 0u, v_b) ||
            (lb != nil && bufs_overlap(fb, 0u, x_b, lb, 0u, l_b))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> active[6] = {xb, tb, dmb, vb, lb, fb};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 6, &any_priv);
        if (st != BM_OK) return st;

        const int acc =
            (params != NULL && (params->flags & BM_FEM_FORCE_ACCUMULATE) != 0u);
        const uint32_t req_t = params != NULL ? params->threads : 0u;
        const int want_e = (energy_out != NULL || info != NULL);
        const float mu = mat != NULL ? mat->mu : 1.0f;
        const float lam = mat != NULL ? mat->lambda : 1.0f;

        const int use_cpu =
            (ctx->mode == BM_FEM_CPU) ||
            (ctx->mode == BM_FEM_AUTO && !any_priv && n_tets < 4096u);
        if (use_cpu) {
            return bm_cpu_fem_tet_neohookean_f32(
                n_verts, n_tets, (const float *)xb.contents,
                (const uint32_t *)tb.contents, (const float *)dmb.contents,
                (const float *)vb.contents, mat,
                lb != nil ? (const float *)lb.contents : NULL, coloring,
                (float *)fb.contents, energy_out, params, info);
        }

        st = check_nh_psos(lazy_cache_get(ctx), coloring != NULL);
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        BmFemScratch *sc = ctx->sync_scratch;
        const size_t part_b = FEM_MAX_RED_GROUPS * 2u * sizeof(float);
        id<MTLBuffer> order_b = nil;
        if (!ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTA, part_b) ||
            !ensure_sh(sc, ctx->dev, FEM_SC_SH_STATE, 256u) ||
            upload_order_if_needed(sc, ctx->dev, coloring, &order_b) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        const int try_hetero =
            (ctx->mode == BM_FEM_HETERO && !any_priv && coloring == NULL);
        if (try_hetero) {
            const uint64_t key =
                shape_key_fem(n_verts, n_tets, (lb != nil ? 2u : 0u) | (want_e ? 1u : 0u));
            const double frac = hetero_choose_frac(ctx, FEM_OP_NEOHOOKEAN, key,
                                                   (double)n_tets, 0.78);
            const uint32_t gpu_tets = plan_hetero_tet_split(n_tets, frac);
            if (gpu_tets > 0u && gpu_tets < n_tets) {
                const int cal_wait =
                    want_hetero_cal_wait(ctx, FEM_OP_NEOHOOKEAN, key) ||
                    (info != NULL);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                encode_nh_core(enc, lazy_cache_get(ctx), n_verts, 0u, gpu_tets, mu, lam,
                               xb, 0u, tb, 0u, dmb, 0u, vb, 0u, lb, 0u, NULL,
                               nil, fb, 0u, acc, want_e,
                               sc->_priv[FEM_SC_PRIV_PARTA], nil, 0u,
                               sc->_sh[FEM_SC_SH_STATE]);
                [enc endEncoding];
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                const uint64_t t_commit = bm_cpu_now_ns();
                [cb commit];

                double cpu_e = 0.0;
                uint32_t vmin = 0u, vmax = 0u;
                bm_fem_cpu_staged staged;
                memset(&staged, 0, sizeof staged);
                staged.sc_slot = -1;
                int used_staged = 1;
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_fem_tet_neohookean_stage(
                    n_verts, (const float *)xb.contents,
                    (const uint32_t *)tb.contents, (const float *)dmb.contents,
                    (const float *)vb.contents, mu, lam,
                    lb != nil ? (const float *)lb.contents : NULL, gpu_tets,
                    n_tets, req_t, want_e, &cpu_e, &staged);
                if (cst == BM_ERR_MEMORY) {
                    used_staged = 0;
                    if (ensure_sh(sc, ctx->dev, FEM_SC_SH_CPU, x_b)) {
                        float *f_cpu = (float *)sc->_sh[FEM_SC_SH_CPU].contents;
                        cst = bm_cpu_fem_tet_neohookean_range(
                            n_verts, (const float *)xb.contents,
                            (const uint32_t *)tb.contents,
                            (const float *)dmb.contents,
                            (const float *)vb.contents, mu, lam,
                            lb != nil ? (const float *)lb.contents : NULL,
                            f_cpu, 0, gpu_tets, n_tets, req_t, want_e, &cpu_e,
                            &vmin, &vmax);
                    }
                }
                const uint64_t tc1 = bm_cpu_now_ns();

                int gpu_early = 0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (info != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_join = bm_cpu_now_ns();
                if (gst != BM_OK || cst != BM_OK) {
                    if (used_staged) bm_cpu_fem_staged_release(&staged);
                    pthread_mutex_unlock(&ctx->lock);
                    return gst != BM_OK ? gst : cst;
                }
                hetero_record(ctx, FEM_OP_NEOHOOKEAN, key, (double)gpu_tets,
                              (double)(n_tets - gpu_tets), t_commit, cb,
                              tc1 - tc0, t_join - t_commit, cal_wait,
                              gpu_early);

                if (used_staged) {
                    bm_cpu_fem_staged_merge_release(
                        &staged, (float *)fb.contents, req_t);
                } else if (vmax > vmin) {
                    float *f_cpu = (float *)sc->_sh[FEM_SC_SH_CPU].contents;
                    bm_cpu_fem_vec_add_neon((float *)fb.contents +
                                                (size_t)vmin * 3u,
                                            f_cpu + (size_t)vmin * 3u,
                                            (size_t)(vmax - vmin) * 3u, req_t);
                }
                double tot_e = cpu_e;
                if (want_e) {
                    const float *dd =
                        (const float *)sc->_sh[FEM_SC_SH_STATE].contents;
                    tot_e += (double)dd[0] + (double)dd[1];
                }
                if (energy_out != NULL) *energy_out = tot_e;
                if (info != NULL) {
                    info->elastic_energy = tot_e;
                    info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                return BM_OK;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        encode_nh_core(enc, lazy_cache_get(ctx), n_verts, 0u, n_tets, mu, lam, xb, 0u,
                       tb, 0u, dmb, 0u, vb, 0u, lb, 0u, coloring, order_b, fb,
                       0u, acc, want_e, sc->_priv[FEM_SC_PRIV_PARTA], nil, 0u,
                       sc->_sh[FEM_SC_SH_STATE]);
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            double tot_e = 0.0;
            if (want_e) {
                const float *dd =
                    (const float *)sc->_sh[FEM_SC_SH_STATE].contents;
                tot_e = (double)dd[0] + (double)dd[1];
            }
            if (energy_out != NULL) *energy_out = tot_e;
            if (info != NULL) {
                info->elastic_energy = tot_e;
                info->gpu_ns = gpu_ns;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_fem_tet_stiffness_f32(
    bm_gpu_fem *ctx, uint32_t n_verts, uint32_t n_tets, void *u_buf,
    void *tets_buf, void *dm_inv_buf, void *vol_buf, void *mass_buf,
    float alpha_m, const bm_fem_material *mat, void *tet_lame_buf,
    const bm_fem_tet_coloring *coloring, void *y_out_buf,
    const bm_fem_params *params, bm_fem_stiffness_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_fem_params_check(params, BM_FEM_FORCE_ACCUMULATE);
    if (st != BM_OK) return st;
    if (tet_lame_buf == NULL) {
        st = bm_fem_material_check(mat);
        if (st != BM_OK) return st;
    }
    if (ctx == NULL || !check_mesh_dims(n_verts, n_tets) ||
        !isfinite(alpha_m) || alpha_m < 0.0f ||
        (alpha_m > 0.0f && mass_buf == NULL) ||
        !check_coloring_host(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> ub = (__bridge id<MTLBuffer>)u_buf;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mass_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)tet_lame_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_out_buf;

        const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t m_b = (size_t)n_verts * sizeof(float);
        const size_t l_b = (size_t)n_tets * 2u * sizeof(float);

        if (!check_range(ub, 0u, x_b, 4u) || !check_range(tb, 0u, t_b, 4u) ||
            !check_range(dmb, 0u, d_b, 4u) || !check_range(vb, 0u, v_b, 4u) ||
            (mb != nil && !check_range(mb, 0u, m_b, 4u)) ||
            (lb != nil && !check_range(lb, 0u, l_b, 4u)) ||
            !check_range(yb, 0u, x_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(yb, 0u, x_b, ub, 0u, x_b) ||
            bufs_overlap(yb, 0u, x_b, tb, 0u, t_b) ||
            bufs_overlap(yb, 0u, x_b, dmb, 0u, d_b) ||
            bufs_overlap(yb, 0u, x_b, vb, 0u, v_b) ||
            (mb != nil && bufs_overlap(yb, 0u, x_b, mb, 0u, m_b)) ||
            (lb != nil && bufs_overlap(yb, 0u, x_b, lb, 0u, l_b))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> active[7] = {ub, tb, dmb, vb, mb, lb, yb};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 7, &any_priv);
        if (st != BM_OK) return st;

        const int acc =
            (params != NULL && (params->flags & BM_FEM_FORCE_ACCUMULATE) != 0u);
        const uint32_t req_t = params != NULL ? params->threads : 0u;
        const float mu = mat != NULL ? mat->mu : 1.0f;
        const float lam = mat != NULL ? mat->lambda : 1.0f;

        const int use_cpu =
            (ctx->mode == BM_FEM_CPU) ||
            (ctx->mode == BM_FEM_AUTO && !any_priv && n_tets < 4096u);
        if (use_cpu) {
            return bm_cpu_fem_tet_stiffness_f32(
                n_verts, n_tets, (const float *)ub.contents,
                (const uint32_t *)tb.contents, (const float *)dmb.contents,
                (const float *)vb.contents,
                mb != nil ? (const float *)mb.contents : NULL, alpha_m, mat,
                lb != nil ? (const float *)lb.contents : NULL, coloring,
                (float *)yb.contents, params, info);
        }

        st = check_stiff_psos(lazy_cache_get(ctx), coloring != NULL);
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        BmFemScratch *sc = ctx->sync_scratch;
        id<MTLBuffer> order_b = nil;
        if (upload_order_if_needed(sc, ctx->dev, coloring, &order_b) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        const int try_hetero =
            (ctx->mode == BM_FEM_HETERO && !any_priv && coloring == NULL);
        if (try_hetero) {
            const uint64_t key =
                shape_key_fem(n_verts, n_tets, (lb != nil ? 2u : 0u) | (alpha_m > 0.0f ? 1u : 0u));
            const double frac = hetero_choose_frac(ctx, FEM_OP_STIFFNESS, key,
                                                   (double)n_tets, 0.72);
            const uint32_t gpu_tets = plan_hetero_tet_split(n_tets, frac);
            if (gpu_tets > 0u && gpu_tets < n_tets) {
                const int cal_wait =
                    want_hetero_cal_wait(ctx, FEM_OP_STIFFNESS, key) ||
                    (info != NULL);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                if (!acc) {
                    encode_zero_f32(enc, lazy_cache_get(ctx), yb, 0u, n_verts * 3u);
                }
                encode_stiff_tet_only(enc, lazy_cache_get(ctx), n_verts, 0u, gpu_tets,
                                      mu, lam, ub, 0u, tb, 0u, dmb, 0u, vb, 0u,
                                      lb, 0u, NULL, nil, yb, 0u, nil, 0);
                if (alpha_m > 0.0f) {
                    encode_mass_add(enc, lazy_cache_get(ctx), n_verts, alpha_m, yb, 0u,
                                    ub, 0u, mb, 0u);
                }
                [enc endEncoding];
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                const uint64_t t_commit = bm_cpu_now_ns();
                [cb commit];

                uint32_t vmin = 0u, vmax = 0u;
                bm_fem_cpu_staged staged;
                memset(&staged, 0, sizeof staged);
                staged.sc_slot = -1;
                int used_staged = 1;
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_fem_tet_stiffness_stage(
                    n_verts, (const float *)ub.contents,
                    (const uint32_t *)tb.contents, (const float *)dmb.contents,
                    (const float *)vb.contents, mu, lam,
                    lb != nil ? (const float *)lb.contents : NULL, gpu_tets,
                    n_tets, req_t, &staged);
                if (cst == BM_ERR_MEMORY) {
                    used_staged = 0;
                    if (ensure_sh(sc, ctx->dev, FEM_SC_SH_CPU, x_b)) {
                        float *y_cpu = (float *)sc->_sh[FEM_SC_SH_CPU].contents;
                        cst = bm_cpu_fem_tet_stiffness_range(
                            n_verts, (const float *)ub.contents,
                            (const uint32_t *)tb.contents,
                            (const float *)dmb.contents,
                            (const float *)vb.contents, mu, lam,
                            lb != nil ? (const float *)lb.contents : NULL,
                            y_cpu, 0, gpu_tets, n_tets, req_t, &vmin, &vmax);
                    }
                }
                const uint64_t tc1 = bm_cpu_now_ns();

                int gpu_early = 0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (info != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_join = bm_cpu_now_ns();
                if (gst != BM_OK || cst != BM_OK) {
                    if (used_staged) bm_cpu_fem_staged_release(&staged);
                    pthread_mutex_unlock(&ctx->lock);
                    return gst != BM_OK ? gst : cst;
                }
                hetero_record(ctx, FEM_OP_STIFFNESS, key, (double)gpu_tets,
                              (double)(n_tets - gpu_tets), t_commit, cb,
                              tc1 - tc0, t_join - t_commit, cal_wait,
                              gpu_early);

                if (used_staged) {
                    bm_cpu_fem_staged_merge_release(
                        &staged, (float *)yb.contents, req_t);
                } else if (vmax > vmin) {
                    float *y_cpu = (float *)sc->_sh[FEM_SC_SH_CPU].contents;
                    bm_cpu_fem_vec_add_neon((float *)yb.contents +
                                                (size_t)vmin * 3u,
                                            y_cpu + (size_t)vmin * 3u,
                                            (size_t)(vmax - vmin) * 3u, req_t);
                }
                if (info != NULL) info->gpu_ns = gpu_ns;
                pthread_mutex_unlock(&ctx->lock);
                return BM_OK;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        if (!acc) {
            encode_zero_f32(enc, lazy_cache_get(ctx), yb, 0u, n_verts * 3u);
        }
        encode_stiff_tet_only(enc, lazy_cache_get(ctx), n_verts, 0u, n_tets, mu, lam, ub,
                              0u, tb, 0u, dmb, 0u, vb, 0u, lb, 0u, coloring,
                              order_b, yb, 0u, nil, 0);
        if (alpha_m > 0.0f) {
            encode_mass_add(enc, lazy_cache_get(ctx), n_verts, alpha_m, yb, 0u, ub, 0u,
                            mb, 0u);
        }
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK && info != NULL) info->gpu_ns = gpu_ns;
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_fem_tet_diag_f32(
    bm_gpu_fem *ctx, uint32_t n_verts, uint32_t n_tets, void *tets_buf,
    void *dm_inv_buf, void *vol_buf, void *mass_buf, float alpha_m,
    const bm_fem_material *mat, void *tet_lame_buf,
    const bm_fem_tet_coloring *coloring, void *diag_inv_buf,
    const bm_fem_params *params)
{
    bm_status st = bm_fem_params_check(params, 0u);
    if (st != BM_OK) return st;
    if (tet_lame_buf == NULL) {
        st = bm_fem_material_check(mat);
        if (st != BM_OK) return st;
    }
    if (ctx == NULL || !check_mesh_dims(n_verts, n_tets) ||
        !isfinite(alpha_m) || alpha_m < 0.0f ||
        (alpha_m > 0.0f && mass_buf == NULL) ||
        !check_coloring_host(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mass_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)tet_lame_buf;
        id<MTLBuffer> outb = (__bridge id<MTLBuffer>)diag_inv_buf;

        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t m_b = (size_t)n_verts * sizeof(float);
        const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
        const size_t o_b = (size_t)n_verts * 9u * sizeof(float);

        if (!check_range(tb, 0u, t_b, 4u) || !check_range(dmb, 0u, d_b, 4u) ||
            !check_range(vb, 0u, v_b, 4u) ||
            (mb != nil && !check_range(mb, 0u, m_b, 4u)) ||
            (lb != nil && !check_range(lb, 0u, l_b, 4u)) ||
            !check_range(outb, 0u, o_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(outb, 0u, o_b, tb, 0u, t_b) ||
            bufs_overlap(outb, 0u, o_b, dmb, 0u, d_b) ||
            bufs_overlap(outb, 0u, o_b, vb, 0u, v_b) ||
            (mb != nil && bufs_overlap(outb, 0u, o_b, mb, 0u, m_b)) ||
            (lb != nil && bufs_overlap(outb, 0u, o_b, lb, 0u, l_b))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> active[6] = {tb, dmb, vb, mb, lb, outb};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 6, &any_priv);
        if (st != BM_OK) return st;

        const uint32_t req_t = params != NULL ? params->threads : 0u;
        const float mu = mat != NULL ? mat->mu : 1.0f;
        const float lam = mat != NULL ? mat->lambda : 1.0f;

        const int use_cpu =
            (ctx->mode == BM_FEM_CPU) ||
            (ctx->mode == BM_FEM_AUTO && !any_priv && n_tets < 4096u);
        if (use_cpu) {
            return bm_cpu_fem_tet_diag_f32(
                n_verts, n_tets, (const uint32_t *)tb.contents,
                (const float *)dmb.contents, (const float *)vb.contents,
                mb != nil ? (const float *)mb.contents : NULL, alpha_m, mat,
                lb != nil ? (const float *)lb.contents : NULL, coloring,
                (float *)outb.contents, params);
        }

        st = check_diag_psos(lazy_cache_get(ctx));
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        BmFemScratch *sc = ctx->sync_scratch;
        const size_t s6_b = (size_t)n_verts * 6u * sizeof(float);

        const int try_hetero = (ctx->mode == BM_FEM_HETERO && !any_priv);
        if (try_hetero) {
            const uint64_t key =
                shape_key_fem(n_verts, n_tets, lb != nil ? 1u : 0u);
            const double frac =
                hetero_choose_frac(ctx, FEM_OP_DIAG, key, (double)n_tets, 0.75);
            const uint32_t gpu_tets = plan_hetero_tet_split(n_tets, frac);
            if (gpu_tets > 0u && gpu_tets < n_tets &&
                ensure_sh(sc, ctx->dev, FEM_SC_SH_ORDER, s6_b)) {
                const int cal_wait = want_hetero_cal_wait(ctx, FEM_OP_DIAG, key);
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (cb == nil || enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                encode_diag_core(enc, lazy_cache_get(ctx), n_verts, 0u, gpu_tets, mu,
                                 lam, alpha_m, tb, 0u, dmb, 0u, vb, 0u, mb, 0u,
                                 lb, 0u, sc->_sh[FEM_SC_SH_ORDER], outb, 0u, 0);
                [enc endEncoding];
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                const uint64_t t_commit = bm_cpu_now_ns();
                [cb commit];

                uint32_t vmin = 0u, vmax = 0u;
                bm_fem_cpu_staged staged;
                memset(&staged, 0, sizeof staged);
                staged.sc_slot = -1;
                int used_staged = 1;
                const uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_fem_tet_diag_sym6_stage(
                    n_verts, (const uint32_t *)tb.contents,
                    (const float *)dmb.contents, (const float *)vb.contents, mu,
                    lam, lb != nil ? (const float *)lb.contents : NULL,
                    gpu_tets, n_tets, req_t, &staged);
                if (cst == BM_ERR_MEMORY) {
                    used_staged = 0;
                    if (ensure_sh(sc, ctx->dev, FEM_SC_SH_CPU, s6_b)) {
                        float *s6_cpu =
                            (float *)sc->_sh[FEM_SC_SH_CPU].contents;
                        cst = bm_cpu_fem_tet_diag_sym6_range(
                            n_verts, (const uint32_t *)tb.contents,
                            (const float *)dmb.contents,
                            (const float *)vb.contents, mu, lam,
                            lb != nil ? (const float *)lb.contents : NULL,
                            s6_cpu, 0, gpu_tets, n_tets, req_t, &vmin, &vmax);
                    }
                }
                const uint64_t tc1 = bm_cpu_now_ns();

                int gpu_early = 0;
                bm_status gst = BM_OK;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    }
                } else {
                    gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_join = bm_cpu_now_ns();
                if (gst != BM_OK || cst != BM_OK) {
                    if (used_staged) bm_cpu_fem_staged_release(&staged);
                    pthread_mutex_unlock(&ctx->lock);
                    return gst != BM_OK ? gst : cst;
                }
                hetero_record(ctx, FEM_OP_DIAG, key, (double)gpu_tets,
                              (double)(n_tets - gpu_tets), t_commit, cb,
                              tc1 - tc0, t_join - t_commit, cal_wait,
                              gpu_early);

                float *s6_gpu = (float *)sc->_sh[FEM_SC_SH_ORDER].contents;
                if (used_staged) {
                    bm_cpu_fem_staged_merge_release(&staged, s6_gpu, req_t);
                } else if (vmax > vmin) {
                    float *s6_cpu = (float *)sc->_sh[FEM_SC_SH_CPU].contents;
                    bm_cpu_fem_vec_add_neon(s6_gpu + (size_t)vmin * 6u,
                                            s6_cpu + (size_t)vmin * 6u,
                                            (size_t)(vmax - vmin) * 6u, req_t);
                }
                bm_cpu_fem_diag_invert_sym6(
                    n_verts, s6_gpu,
                    mb != nil ? (const float *)mb.contents : NULL, alpha_m,
                    (float *)outb.contents, req_t);
                pthread_mutex_unlock(&ctx->lock);
                return BM_OK;
            }
        }

        if (!ensure_priv(sc, ctx->dev, FEM_SC_PRIV_A, s6_b)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        encode_diag_core(enc, lazy_cache_get(ctx), n_verts, 0u, n_tets, mu, lam, alpha_m,
                         tb, 0u, dmb, 0u, vb, 0u, mb, 0u, lb, 0u,
                         sc->_priv[FEM_SC_PRIV_A], outb, 0u, 1);
        [enc endEncoding];
        st = commit_and_wait_locked(ctx, cb, 0, NULL);
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_fem_tet_pcg_solve_f32(
    bm_gpu_fem *ctx, uint32_t n_verts, uint32_t n_tets, void *tets_buf,
    void *dm_inv_buf, void *vol_buf, void *mass_buf, void *tet_lame_buf,
    void *fixed_buf, void *u_bc_buf, void *rhs_buf, void *diag_inv_buf,
    const bm_fem_tet_coloring *coloring, void *u_out_buf,
    const bm_fem_pcg_params *params, bm_fem_pcg_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_fem_pcg_params_check(params);
    if (st != BM_OK) return st;
    const float mu = params != NULL ? params->mu : 1.0f;
    const float lam = params != NULL ? params->lambda : 1.0f;
    const float alpha_m = params != NULL ? params->alpha_m : 0.0f;
    const uint32_t max_iters =
        (params != NULL && params->max_iters > 0u) ? params->max_iters : 200u;
    const double rtol =
        (params != NULL && params->rtol > 0.0) ? params->rtol : 1e-5;
    const int fixed_iters =
        (params != NULL && (params->flags & BM_FEM_PCG_FIXED_ITERS) != 0u);

    if (ctx == NULL || !check_mesh_dims(n_verts, n_tets) ||
        (alpha_m > 0.0f && mass_buf == NULL) ||
        !check_coloring_host(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mass_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)tet_lame_buf;
        id<MTLBuffer> fxb = (__bridge id<MTLBuffer>)fixed_buf;
        id<MTLBuffer> ubc = (__bridge id<MTLBuffer>)u_bc_buf;
        id<MTLBuffer> rhs = (__bridge id<MTLBuffer>)rhs_buf;
        id<MTLBuffer> dib = (__bridge id<MTLBuffer>)diag_inv_buf;
        id<MTLBuffer> uob = (__bridge id<MTLBuffer>)u_out_buf;

        const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t m_b = (size_t)n_verts * sizeof(float);
        const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
        const size_t fx_b = (size_t)n_verts;
        const size_t di_b = (size_t)n_verts * 9u * sizeof(float);

        if (!check_range(tb, 0u, t_b, 4u) || !check_range(dmb, 0u, d_b, 4u) ||
            !check_range(vb, 0u, v_b, 4u) ||
            (mb != nil && !check_range(mb, 0u, m_b, 4u)) ||
            (lb != nil && !check_range(lb, 0u, l_b, 4u)) ||
            (fxb != nil && !check_range(fxb, 0u, fx_b, 1u)) ||
            (ubc != nil && !check_range(ubc, 0u, x_b, 4u)) ||
            !check_range(rhs, 0u, x_b, 4u) ||
            (dib != nil && !check_range(dib, 0u, di_b, 4u)) ||
            !check_range(uob, 0u, x_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(uob, 0u, x_b, tb, 0u, t_b) ||
            bufs_overlap(uob, 0u, x_b, dmb, 0u, d_b) ||
            bufs_overlap(uob, 0u, x_b, vb, 0u, v_b) ||
            (mb != nil && bufs_overlap(uob, 0u, x_b, mb, 0u, m_b)) ||
            (lb != nil && bufs_overlap(uob, 0u, x_b, lb, 0u, l_b)) ||
            (fxb != nil && bufs_overlap(uob, 0u, x_b, fxb, 0u, fx_b)) ||
            (ubc != nil && bufs_overlap(uob, 0u, x_b, ubc, 0u, x_b)) ||
            bufs_overlap(uob, 0u, x_b, rhs, 0u, x_b) ||
            (dib != nil && bufs_overlap(uob, 0u, x_b, dib, 0u, di_b))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> active[10] = {tb, dmb, vb, mb, lb, fxb, ubc, rhs, dib, uob};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 10, &any_priv);
        if (st != BM_OK) return st;

        const int use_cpu =
            (ctx->mode == BM_FEM_CPU) ||
            (ctx->mode == BM_FEM_AUTO && !any_priv && n_tets < 4096u);
        if (use_cpu) {
            return bm_cpu_fem_tet_pcg_solve_f32(
                n_verts, n_tets, (const uint32_t *)tb.contents,
                (const float *)dmb.contents, (const float *)vb.contents,
                mb != nil ? (const float *)mb.contents : NULL,
                lb != nil ? (const float *)lb.contents : NULL,
                fxb != nil ? (const uint8_t *)fxb.contents : NULL,
                ubc != nil ? (const float *)ubc.contents : NULL,
                (const float *)rhs.contents,
                dib != nil ? (const float *)dib.contents : NULL, coloring,
                (float *)uob.contents, params, info);
        }

        st = check_pcg_psos(lazy_cache_get(ctx), coloring != NULL);
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        BmFemScratch *sc = ctx->sync_scratch;

        const uint32_t req_t = params != NULL ? params->threads : 0u;
        const int try_hetero_pcg =
            (ctx->mode == BM_FEM_HETERO && !any_priv && coloring == NULL &&
             (n_tets >= 65536u || ctx->user_split_frac > 0.0f));
        if (try_hetero_pcg) {
            const uint64_t key =
                shape_key_fem(n_verts, n_tets,
                              (lb != nil ? 2u : 0u) | (alpha_m > 0.0f ? 1u : 0u));
            const double frac0 = hetero_choose_frac(ctx, FEM_OP_STIFFNESS, key,
                                                    (double)n_tets, 0.72);
            const uint32_t g0 = plan_hetero_tet_split(n_tets, frac0);
            const size_t n3 = (size_t)n_verts * 3u;
            const size_t stride_v = (x_b + 255u) & ~(size_t)255u;
            const size_t di_pad = (di_b + 255u) & ~(size_t)255u;
            const size_t ws_bytes =
                5u * stride_v + (dib == nil ? (di_pad + ((size_t)n_verts * 6u * sizeof(float) + 255u)) : 0u);
            if (g0 > 0u && g0 < n_tets &&
                ensure_sh(sc, ctx->dev, FEM_SC_SH_CPU, ws_bytes)) {
                id<MTLBuffer> wsb = sc->_sh[FEM_SC_SH_CPU];
                uint8_t *base = (uint8_t *)wsb.contents;
                const size_t r_off = 0u;
                const size_t z_off = stride_v;
                const size_t p_off = 2u * stride_v;
                const size_t q_off = 3u * stride_v;
                const size_t qc_off = 4u * stride_v;
                float *r_buf = (float *)(base + r_off);
                float *z_buf = (float *)(base + z_off);
                float *p_buf = (float *)(base + p_off);
                float *q_buf = (float *)(base + q_off);
                float *qc_buf = (float *)(base + qc_off);
                const float *d_inv =
                    dib != nil ? (const float *)dib.contents : NULL;
                if (d_inv == NULL) {
                    float *d_tmp = (float *)(base + 5u * stride_v);
                    float *s6_tmp = (float *)(base + 5u * stride_v + di_pad);
                    bm_status dst = bm_cpu_fem_tet_diag_sym6_range(
                        n_verts, (const uint32_t *)tb.contents,
                        (const float *)dmb.contents, (const float *)vb.contents,
                        mu, lam,
                        lb != nil ? (const float *)lb.contents : NULL, s6_tmp,
                        0, 0u, n_tets, req_t, NULL, NULL);
                    if (dst != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return dst;
                    }
                    bm_cpu_fem_diag_invert_sym6(
                        n_verts, s6_tmp,
                        mb != nil ? (const float *)mb.contents : NULL, alpha_m,
                        d_tmp, req_t);
                    d_inv = d_tmp;
                }

                float *u_h = (float *)uob.contents;
                const uint8_t *fx_h =
                    fxb != nil ? (const uint8_t *)fxb.contents : NULL;
                const float *ubc_h =
                    ubc != nil ? (const float *)ubc.contents : NULL;
                const float *rhs_h = (const float *)rhs.contents;
                const float *m_h = mb != nil ? (const float *)mb.contents : NULL;

                int has_nz_bc = 0;
                if (fx_h != NULL && ubc_h != NULL) {
                    for (uint32_t v = 0u; v < n_verts; v++) {
                        float *uv = u_h + (size_t)v * 3u;
                        if (fx_h[v] != 0u) {
                            const float *bv = ubc_h + (size_t)v * 3u;
                            uv[0] = bv[0];
                            uv[1] = bv[1];
                            uv[2] = bv[2];
                            if (bv[0] != 0.0f || bv[1] != 0.0f || bv[2] != 0.0f) {
                                has_nz_bc = 1;
                            }
                        } else {
                            uv[0] = uv[1] = uv[2] = 0.0f;
                        }
                    }
                } else {
                    memset(u_h, 0, x_b);
                }

                if (has_nz_bc) {
                    bm_status lst = bm_cpu_fem_tet_stiffness_range(
                        n_verts, u_h, (const uint32_t *)tb.contents,
                        (const float *)dmb.contents, (const float *)vb.contents,
                        mu, lam,
                        lb != nil ? (const float *)lb.contents : NULL, q_buf, 0,
                        0u, n_tets, req_t, NULL, NULL);
                    if (lst != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return lst;
                    }
                    if (alpha_m > 0.0f && m_h != NULL) {
                        bm_cpu_fem_mass_add_neon(q_buf, u_h, m_h, alpha_m,
                                                 n_verts, req_t);
                    }
                }

                double r2 = 0.0, rz = 0.0;
                for (uint32_t v = 0u; v < n_verts; v++) {
                    const size_t b3 = (size_t)v * 3u;
                    if (fx_h != NULL && fx_h[v] != 0u) {
                        r_buf[b3] = r_buf[b3 + 1u] = r_buf[b3 + 2u] = 0.0f;
                        z_buf[b3] = z_buf[b3 + 1u] = z_buf[b3 + 2u] = 0.0f;
                        p_buf[b3] = p_buf[b3 + 1u] = p_buf[b3 + 2u] = 0.0f;
                        continue;
                    }
                    const float r0 =
                        has_nz_bc ? (rhs_h[b3] - q_buf[b3]) : rhs_h[b3];
                    const float r1 = has_nz_bc ? (rhs_h[b3 + 1u] - q_buf[b3 + 1u])
                                               : rhs_h[b3 + 1u];
                    const float r2v =
                        has_nz_bc ? (rhs_h[b3 + 2u] - q_buf[b3 + 2u])
                                  : rhs_h[b3 + 2u];
                    r_buf[b3] = r0;
                    r_buf[b3 + 1u] = r1;
                    r_buf[b3 + 2u] = r2v;
                    const float *D = d_inv + (size_t)v * 9u;
                    const float z0 = fmaf(D[0], r0, fmaf(D[1], r1, D[2] * r2v));
                    const float z1 = fmaf(D[3], r0, fmaf(D[4], r1, D[5] * r2v));
                    const float z2 = fmaf(D[6], r0, fmaf(D[7], r1, D[8] * r2v));
                    z_buf[b3] = z0;
                    z_buf[b3 + 1u] = z1;
                    z_buf[b3 + 2u] = z2;
                    p_buf[b3] = z0;
                    p_buf[b3 + 1u] = z1;
                    p_buf[b3 + 2u] = z2;
                    r2 += (double)r0 * r0 + (double)r1 * r1 + (double)r2v * r2v;
                    rz += (double)r0 * z0 + (double)r1 * z1 + (double)r2v * z2;
                }
                const double r0_norm = sqrt(r2);
                const double tol_abs2 = rtol * rtol * r2;
                uint32_t iters = 0u;
                int converged =
                    (r0_norm == 0.0 || (!fixed_iters && r2 <= tol_abs2)) ? 1
                                                                         : 0;
                double gpu_ns_tot = 0.0;

                for (uint32_t it = 0u; !converged && it < max_iters; it++) {
                    const double frac = hetero_choose_frac(
                        ctx, FEM_OP_STIFFNESS, key, (double)n_tets, 0.72);
                    uint32_t gt = plan_hetero_tet_split(n_tets, frac);
                    if (gt == 0u || gt >= n_tets) gt = g0;
                    const int cal_wait =
                        want_hetero_cal_wait(ctx, FEM_OP_STIFFNESS, key) ||
                        (info != NULL);
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc =
                        cb != nil ? [cb computeCommandEncoder] : nil;
                    if (cb == nil || enc == nil) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_METAL;
                    }
                    encode_zero_f32(enc, lazy_cache_get(ctx), wsb, q_off, (uint32_t)n3);
                    encode_stiff_tet_only(enc, lazy_cache_get(ctx), n_verts, 0u, gt, mu,
                                          lam, wsb, p_off, tb, 0u, dmb, 0u, vb,
                                          0u, lb, 0u, NULL, nil, wsb, q_off,
                                          nil, 0);
                    [enc endEncoding];
                    uint64_t sig = 0ull;
                    if (!cal_wait) {
                        sig = ++ctx->signal;
                        [cb encodeSignalEvent:ctx->event value:sig];
                    }
                    const uint64_t t_commit = bm_cpu_now_ns();
                    [cb commit];

                    uint32_t vmin = 0u, vmax = 0u;
                    const uint64_t tc0 = bm_cpu_now_ns();
                    bm_status cst = bm_cpu_fem_tet_stiffness_range(
                        n_verts, p_buf, (const uint32_t *)tb.contents,
                        (const float *)dmb.contents, (const float *)vb.contents,
                        mu, lam,
                        lb != nil ? (const float *)lb.contents : NULL, qc_buf,
                        0, gt, n_tets, req_t, &vmin, &vmax);
                    const uint64_t tc1 = bm_cpu_now_ns();

                    int gpu_early = 0;
                    bm_status gst = BM_OK;
                    if (cal_wait) {
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            gst = BM_ERR_GPU;
                        } else if (info != NULL) {
                            CFTimeInterval gs = cb.GPUStartTime,
                                           ge = cb.GPUEndTime;
                            if (ge > gs && gs > 0.0) {
                                gpu_ns_tot += (ge - gs) * 1e9;
                            }
                        }
                    } else {
                        gpu_early = (ctx->event.signaledValue >= sig) ? 1 : 0;
                        gst = wait_event_spin(ctx, sig);
                        if (gst == BM_OK &&
                            cb.status == MTLCommandBufferStatusError) {
                            gst = BM_ERR_GPU;
                        }
                    }
                    const uint64_t t_join = bm_cpu_now_ns();
                    if (gst != BM_OK || cst != BM_OK) {
                        pthread_mutex_unlock(&ctx->lock);
                        return gst != BM_OK ? gst : cst;
                    }
                    hetero_record(ctx, FEM_OP_STIFFNESS, key, (double)gt,
                                  (double)(n_tets - gt), t_commit, cb,
                                  tc1 - tc0, t_join - t_commit, cal_wait,
                                  gpu_early);

                    if (vmax > vmin) {
                        bm_cpu_fem_vec_add_neon(q_buf + (size_t)vmin * 3u,
                                                qc_buf + (size_t)vmin * 3u,
                                                (size_t)(vmax - vmin) * 3u,
                                                req_t);
                    }
                    double pq = 0.0;
                    for (uint32_t v = 0u; v < n_verts; v++) {
                        const size_t b3 = (size_t)v * 3u;
                        if (fx_h != NULL && fx_h[v] != 0u) {
                            q_buf[b3] = q_buf[b3 + 1u] = q_buf[b3 + 2u] = 0.0f;
                            continue;
                        }
                        if (alpha_m > 0.0f && m_h != NULL) {
                            const float w = alpha_m * m_h[v];
                            q_buf[b3] = fmaf(w, p_buf[b3], q_buf[b3]);
                            q_buf[b3 + 1u] =
                                fmaf(w, p_buf[b3 + 1u], q_buf[b3 + 1u]);
                            q_buf[b3 + 2u] =
                                fmaf(w, p_buf[b3 + 2u], q_buf[b3 + 2u]);
                        }
                        pq += (double)p_buf[b3] * q_buf[b3] +
                              (double)p_buf[b3 + 1u] * q_buf[b3 + 1u] +
                              (double)p_buf[b3 + 2u] * q_buf[b3 + 2u];
                    }
                    if (!(pq > 0.0) || !isfinite(pq) || !isfinite(rz)) {
                        break;
                    }
                    const float alpha = (float)(rz / pq);
                    double r2_new = 0.0, rz_new = 0.0;
                    for (uint32_t v = 0u; v < n_verts; v++) {
                        if (fx_h != NULL && fx_h[v] != 0u) continue;
                        const size_t b3 = (size_t)v * 3u;
                        u_h[b3] = fmaf(alpha, p_buf[b3], u_h[b3]);
                        u_h[b3 + 1u] = fmaf(alpha, p_buf[b3 + 1u], u_h[b3 + 1u]);
                        u_h[b3 + 2u] = fmaf(alpha, p_buf[b3 + 2u], u_h[b3 + 2u]);
                        const float r0 = fmaf(-alpha, q_buf[b3], r_buf[b3]);
                        const float r1 =
                            fmaf(-alpha, q_buf[b3 + 1u], r_buf[b3 + 1u]);
                        const float r2v =
                            fmaf(-alpha, q_buf[b3 + 2u], r_buf[b3 + 2u]);
                        r_buf[b3] = r0;
                        r_buf[b3 + 1u] = r1;
                        r_buf[b3 + 2u] = r2v;
                        const float *D = d_inv + (size_t)v * 9u;
                        const float z0 =
                            fmaf(D[0], r0, fmaf(D[1], r1, D[2] * r2v));
                        const float z1 =
                            fmaf(D[3], r0, fmaf(D[4], r1, D[5] * r2v));
                        const float z2 =
                            fmaf(D[6], r0, fmaf(D[7], r1, D[8] * r2v));
                        z_buf[b3] = z0;
                        z_buf[b3 + 1u] = z1;
                        z_buf[b3 + 2u] = z2;
                        r2_new +=
                            (double)r0 * r0 + (double)r1 * r1 + (double)r2v * r2v;
                        rz_new +=
                            (double)r0 * z0 + (double)r1 * z1 + (double)r2v * z2;
                    }
                    iters = it + 1u;
                    r2 = r2_new;
                    if (!fixed_iters && r2 <= tol_abs2) {
                        converged = 1;
                        break;
                    }
                    if (it + 1u < max_iters) {
                        const float beta =
                            (rz > 0.0) ? (float)(rz_new / rz) : 0.0f;
                        rz = rz_new;
                        for (size_t i = 0u; i < n3; i++) {
                            p_buf[i] = fmaf(beta, p_buf[i], z_buf[i]);
                        }
                    }
                }
                if (info != NULL) {
                    info->iters = iters;
                    info->converged = converged;
                    info->rhs_norm = r0_norm;
                    info->rel_residual = r0_norm > 0.0 ? (sqrt(r2) / r0_norm) : 0.0;
                    info->gpu_ns = gpu_ns_tot;
                }
                pthread_mutex_unlock(&ctx->lock);
                return BM_OK;
            }
        }
        const size_t need_a = dib == nil ? ((size_t)n_verts * 6u * sizeof(float))
                                         : x_b;
        const size_t need_b =
            dib == nil ? (((di_b + 255u) & ~(size_t)255u) + x_b) : x_b;
        const size_t part_b = FEM_MAX_RED_GROUPS * 2u * sizeof(float);
        id<MTLBuffer> order_b = nil;
        if (!ensure_priv(sc, ctx->dev, FEM_SC_PRIV_A, need_a) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_B, need_b) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_C, x_b) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_D, x_b) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTA, part_b) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTB, part_b) ||
            !ensure_sh(sc, ctx->dev, FEM_SC_SH_STATE, 256u) ||
            upload_order_if_needed(sc, ctx->dev, coloring, &order_b) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        encode_pcg_core(enc, lazy_cache_get(ctx), n_verts, n_tets, mu, lam, alpha_m,
                        max_iters, rtol, fixed_iters, tb, 0u, dmb, 0u, vb, 0u,
                        mb, 0u, lb, 0u, fxb, 0u, ubc, 0u, rhs, 0u, dib, 0u,
                        coloring, order_b, uob, 0u, nil, 0u, sc);
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK && info != NULL) {
            const gpu_fem_pcg_state *ps =
                (const gpu_fem_pcg_state *)sc->_sh[FEM_SC_SH_STATE].contents;
            const double r0_2 = (double)ps->r0_hi + (double)ps->r0_lo;
            const double r_2 = (double)ps->r_hi + (double)ps->r_lo;
            const double r0 = r0_2 > 0.0 ? sqrt(r0_2) : 0.0;
            const double rn = r_2 > 0.0 ? sqrt(r_2) : 0.0;
            info->iters = ps->iters_done;
            info->converged = ps->converged == 1u ? 1 : 0;
            info->rhs_norm = r0;
            info->rel_residual = r0 > 0.0 ? (rn / r0) : 0.0;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_fem_tet_explicit_steps_f32(
    bm_gpu_fem *ctx, uint32_t n_verts, uint32_t n_tets, void *tets_buf,
    void *dm_inv_buf, void *vol_buf, void *mass_buf, void *tet_lame_buf,
    void *fixed_buf, void *f_ext_buf, const bm_fem_tet_coloring *coloring,
    void *x_io_buf, void *v_io_buf, void *f_out_buf,
    const bm_fem_explicit_params *params, bm_fem_explicit_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    bm_status st = bm_fem_explicit_params_check(params);
    if (st != BM_OK) return st;
    const float mu = params != NULL ? params->mu : 1.0f;
    const float lam = params != NULL ? params->lambda : 1.0f;
    const float dt = params != NULL ? params->dt : 1e-3f;
    const float damping = params != NULL ? params->damping : 0.0f;
    const float gx = params != NULL ? params->gx : 0.0f;
    const float gy = params != NULL ? params->gy : 0.0f;
    const float gz = params != NULL ? params->gz : 0.0f;
    const uint32_t n_steps = params != NULL ? params->n_steps : 1u;
    const int is_verlet =
        (params != NULL && (params->flags & BM_FEM_EXPLICIT_VERLET) != 0u);
    const float damp =
        damping == 0.0f ? 1.0f : (float)exp(-(double)damping * (double)dt);

    if (ctx == NULL || !check_mesh_dims(n_verts, n_tets) ||
        !check_coloring_host(coloring, n_verts, n_tets)) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)tets_buf;
        id<MTLBuffer> dmb = (__bridge id<MTLBuffer>)dm_inv_buf;
        id<MTLBuffer> vb = (__bridge id<MTLBuffer>)vol_buf;
        id<MTLBuffer> mb = (__bridge id<MTLBuffer>)mass_buf;
        id<MTLBuffer> lb = (__bridge id<MTLBuffer>)tet_lame_buf;
        id<MTLBuffer> fxb = (__bridge id<MTLBuffer>)fixed_buf;
        id<MTLBuffer> feb = (__bridge id<MTLBuffer>)f_ext_buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_io_buf;
        id<MTLBuffer> vob = (__bridge id<MTLBuffer>)v_io_buf;
        id<MTLBuffer> fob = (__bridge id<MTLBuffer>)f_out_buf;

        const size_t x_b = (size_t)n_verts * 3u * sizeof(float);
        const size_t t_b = (size_t)n_tets * 4u * sizeof(uint32_t);
        const size_t d_b = (size_t)n_tets * 9u * sizeof(float);
        const size_t v_b = (size_t)n_tets * sizeof(float);
        const size_t m_b = (size_t)n_verts * sizeof(float);
        const size_t l_b = (size_t)n_tets * 2u * sizeof(float);
        const size_t fx_b = (size_t)n_verts;

        if (!check_range(tb, 0u, t_b, 4u) || !check_range(dmb, 0u, d_b, 4u) ||
            !check_range(vb, 0u, v_b, 4u) || !check_range(mb, 0u, m_b, 4u) ||
            (lb != nil && !check_range(lb, 0u, l_b, 4u)) ||
            (fxb != nil && !check_range(fxb, 0u, fx_b, 1u)) ||
            (feb != nil && !check_range(feb, 0u, x_b, 4u)) ||
            !check_range(xb, 0u, x_b, 4u) || !check_range(vob, 0u, x_b, 4u) ||
            (fob != nil && !check_range(fob, 0u, x_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> r_bufs[7] = {tb, dmb, vb, mb, lb, fxb, feb};
        size_t r_lens[7] = {t_b, d_b, v_b, m_b, l_b, fx_b, x_b};
        id<MTLBuffer> w_bufs[3] = {xb, vob, fob};
        for (int wi = 0; wi < 3; wi++) {
            if (w_bufs[wi] == nil) continue;
            for (int wj = wi + 1; wj < 3; wj++) {
                if (w_bufs[wj] != nil &&
                    bufs_overlap(w_bufs[wi], 0u, x_b, w_bufs[wj], 0u, x_b)) {
                    return BM_ERR_ARG;
                }
            }
            for (int ri = 0; ri < 7; ri++) {
                if (r_bufs[ri] != nil &&
                    bufs_overlap(w_bufs[wi], 0u, x_b, r_bufs[ri], 0u,
                                 r_lens[ri])) {
                    return BM_ERR_ARG;
                }
            }
        }
        id<MTLBuffer> active[10] = {tb,  dmb, vb,  mb,  lb,
                                    fxb, feb, xb, vob, fob};
        int any_priv = 0;
        st = check_sync_buffers_priv(ctx->mode, active, 10, &any_priv);
        if (st != BM_OK) return st;

        const int use_cpu =
            (ctx->mode == BM_FEM_CPU) ||
            (ctx->mode == BM_FEM_AUTO && !any_priv && n_tets < 4096u);
        if (use_cpu) {
            return bm_cpu_fem_tet_explicit_steps_f32(
                n_verts, n_tets, (const uint32_t *)tb.contents,
                (const float *)dmb.contents, (const float *)vb.contents,
                (const float *)mb.contents,
                lb != nil ? (const float *)lb.contents : NULL,
                fxb != nil ? (const uint8_t *)fxb.contents : NULL,
                feb != nil ? (const float *)feb.contents : NULL, coloring,
                (float *)xb.contents, (float *)vob.contents,
                fob != nil ? (float *)fob.contents : NULL, params, info);
        }

        st = check_exp_psos(lazy_cache_get(ctx), coloring != NULL);
        if (st != BM_OK) return st;

        pthread_mutex_lock(&ctx->lock);
        BmFemScratch *sc = ctx->sync_scratch;
        const size_t part_b = FEM_MAX_RED_GROUPS * 2u * sizeof(float);
        id<MTLBuffer> order_b = nil;
        if ((fob == nil && !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_A, x_b)) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTA, part_b) ||
            !ensure_priv(sc, ctx->dev, FEM_SC_PRIV_PARTB, part_b) ||
            !ensure_sh(sc, ctx->dev, FEM_SC_SH_STATE, 256u) ||
            upload_order_if_needed(sc, ctx->dev, coloring, &order_b) != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (cb == nil || enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        encode_explicit_core(enc, lazy_cache_get(ctx), n_verts, n_tets, mu, lam, dt,
                             damp, gx, gy, gz, n_steps, is_verlet, tb, 0u, dmb,
                             0u, vb, 0u, mb, 0u, lb, 0u, fxb, 0u, feb, 0u,
                             coloring, order_b, xb, 0u, vob, 0u, fob, 0u, nil,
                             0u, info != NULL, sc);
        [enc endEncoding];
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL,
                                    info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK && info != NULL) {
            const float *dd = (const float *)sc->_sh[FEM_SC_SH_STATE].contents;
            info->kinetic_energy = (double)dd[0] + (double)dd[1];
            info->elastic_energy = (double)dd[2] + (double)dd[3];
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
