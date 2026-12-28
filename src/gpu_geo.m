// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/geo.h>
#include <baremetal/timing.h>

// Hidden shared layout and range helpers from src/cpu_geo.c.
typedef struct bm_geo_cpml_layout {
    size_t x_off;
    size_t y_off;
    size_t z_off;
    size_t x_plane;
    size_t y_plane;
    size_t z_plane;
    uint32_t planes_per_face;
    size_t shot_floats;
    size_t total_bytes;
} bm_geo_cpml_layout;

typedef struct bm_geo_cpml_1d {
    uint32_t pml_x;
    uint32_t pml_y;
    uint32_t pml_z;
    float *cx;
    float *cy;
    float *cz;
    float *storage;
    size_t total_floats;
} bm_geo_cpml_1d;

typedef struct bm_geo_rtm_bnd_layout {
    uint32_t px, py, pz;
    uint32_t nx_i, ny_i, nz_i;
    uint32_t hx, hy, hz;
    size_t x_off, y_off, z_off;
    size_t x_face, y_face, z_face;
    size_t step_floats;
    size_t total_bytes;
} bm_geo_rtm_bnd_layout;

__attribute__((visibility("hidden"))) int
bm_geo_cpml_compute_layout(uint32_t nx, uint32_t ny, uint32_t nz,
                           uint32_t pml_x, uint32_t pml_y, uint32_t pml_z,
                           uint32_t planes_per_face, uint32_t n_shots,
                           bm_geo_cpml_layout *L);

__attribute__((visibility("hidden"))) int
bm_geo_cpml_build_1d(uint32_t pml_x, uint32_t pml_y, uint32_t pml_z, float dx,
                     float dy, float dz, float dt, float vp_ref, float r0,
                     float alpha_max, float poly_m, int acoustic_zero_edge,
                     bm_geo_cpml_1d *C);

__attribute__((visibility("hidden"))) void
bm_geo_cpml_free_1d(bm_geo_cpml_1d *C);

__attribute__((visibility("hidden"))) int
bm_geo_rtm_compute_bnd_layout(const bm_geo_rtm_desc *desc,
                              bm_geo_rtm_bnd_layout *B);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_geo_acoustic_shots_range_f32(
    const bm_geo_acoustic_desc *desc, const float *vp, float *u_prev_io,
    float *u_curr_io, const uint32_t *src_xyz, const float *src_wavelet,
    const uint32_t *rec_xyz, float *traces_out, float *cpml_state_io,
    uint32_t s_start, uint32_t s_end, uint32_t threads, int validate_vp_flag,
    double *max_abs_out, double *l2_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_geo_kirchhoff_zrange_f32(const bm_geo_kirchhoff_desc *desc,
                                const float *traces, const float *src_pos,
                                const float *rec_pos, const float *v_rms,
                                const float *tt_tables,
                                const uint32_t *trace_tt_idx, float *image_out,
                                uint32_t z_start, uint32_t z_end,
                                uint32_t threads, int validate_shared,
                                double *max_abs_out, double *l2_out);

#define GEO_SPIN_TIMEOUT_NS 60000000000ull
#define GEO_AUTO_MIN_GPU_WORK 250000.0
// The sweep loop is encoded in segments so the host can read the converged
// flag back between them and stop encoding the rest of max_iters. A converged
// sweep still costs three empty grid launches, so the cap on the segment size
// bounds how many no-ops a late convergence can pay for.
#define GEO_EIK_SEG_FIRST 8u
#define GEO_EIK_SEG_MAX 512u
#define GEO_HETERO_CAL_CALLS 4u
#define GEO_HETERO_RATE_WEIGHT 0.5
#define GEO_HETERO_SNAP_RATIO 1.35
#define GEO_HETERO_OH_CAP_NS 2000000ull
#define GEO_HETERO_HYSTERESIS 0.015
#define GEO_HETERO_MIN_FRAC 0.15
#define GEO_HETERO_MAX_FRAC 0.96
#define GEO_Z_CHUNK 8u
#define GEO_MAX_SCRATCH_BYTES ((size_t)2u << 30)

enum {
    GEO_OP_ACOUSTIC = 0,
    GEO_OP_ELASTIC = 1,
    GEO_OP_RTM = 2,
    GEO_OP_EIKONAL = 3,
    GEO_OP_KIRCHHOFF = 4,
    GEO_OP_COUNT = 5
};

enum { GEO_PATH_CPU = 0, GEO_PATH_GPU = 1, GEO_PATH_SPLIT = 2 };

// Shared 64-byte GPU state block (mirrors MSL GeoState).
typedef struct gpu_geo_state {
    uint32_t err;
    uint32_t any_active;
    uint32_t iters;
    uint32_t converged;
    uint32_t max_bits[3];
    uint32_t sum_bits;
    uint32_t scale_bits;
    uint32_t delta_bits;
    uint32_t pad[6];
} gpu_geo_state;

// Host / MSL parameter structs (exact layout match).
typedef struct p_val_f32 {
    uint64_t n;
    uint32_t mode; // 0: finite, 1: vp>0 & vp^2*dt2 finite, 2: slow>0 & s^2 finite,
                   // 3: t0>=0, 4: v_rms>0 & 1/v finite, 5: tt>=0
    uint32_t pad0;
    float p0; // dt2 for mode 1
    float p1;
    uint32_t pad1, pad2;
} p_val_f32;

typedef struct p_val_xyz {
    uint32_t count;
    uint32_t nx, ny, nz;
} p_val_xyz;

typedef struct p_val_tti {
    uint32_t n_traces;
    uint32_t n_tables;
    uint32_t pad0, pad1;
} p_val_tti;

typedef struct p_val_media {
    uint64_t ncells;
} p_val_media;

typedef struct p_scan {
    uint64_t n;
    uint32_t slot;
    uint32_t reset_sum;
} p_scan;

typedef struct p_sum_out {
    uint32_t op;
    uint32_t pad0, pad1, pad2;
} p_sum_out;

typedef struct p_ac_step {
    uint32_t nx, ny, nz;
    uint32_t n_shots;
    uint32_t pml_x, pml_y, pml_z;
    uint32_t flags; // bit 0: has_cpml, bit 1: check_last_nf
    float inv_dx, inv_dy, inv_dz, dt2;
    uint64_t x_off, y_off, z_off;
    uint64_t x_plane, y_plane, z_plane;
    uint64_t shot_floats;
    uint32_t cx_off, cy_off, cz_off, pad0;
} p_ac_step;

typedef struct p_ac_sr {
    uint32_t nx, ny, nz;
    uint32_t n_shots, n_rec, n_steps, step;
    uint32_t has_src;
    float src_scale;
    uint32_t pad0, pad1, pad2;
} p_ac_sr;

typedef struct p_el_step {
    uint32_t nx, ny, nz;
    uint32_t pml_x, pml_y, pml_z;
    uint32_t flags; // bit 0: has_cpml, bit 1: fs_top, bit 2: check_last_nf
    uint32_t pad0;
    float inv_dx, inv_dy, inv_dz, dt;
    uint64_t x_off, y_off, z_off;
    uint64_t x_plane, y_plane, z_plane;
    uint32_t cx_off, cy_off, cz_off, pad1;
} p_el_step;

typedef struct p_el_sr {
    uint32_t nx, ny, nz;
    uint32_t n_rec, n_steps, step;
    uint32_t src_kind;
    uint32_t src_x, src_y, src_z;
    uint32_t flags; // bit 0: has_src, bit 1: fs_top, bit 2: is_stress_src
    float src_scale;
} p_el_sr;

typedef struct p_rtm_bnd {
    uint32_t nx, ny, nz;
    uint32_t px, py, pz;
    uint32_t nx_i, ny_i, nz_i;
    uint32_t hx, hy, hz;
    uint64_t x_off, y_off, z_off;
    uint64_t step_off;
    uint32_t is_restore;
    uint32_t pad0, pad1, pad2;
} p_rtm_bnd;

typedef struct p_rtm_rec {
    uint32_t nx, ny, nz;
    uint32_t n_rec, n_steps, step;
    float dt2;
    uint32_t pad0;
} p_rtm_rec;

typedef struct p_rtm_corr {
    uint32_t nx, ny, nz;
    uint32_t px, py, pz;
    uint32_t src_x, src_y, src_z;
    uint32_t step;
    uint32_t flags; // bit 0: do_reconstruct, bit 1: fwi_grad, bit 2: has_illum
    float inv_dx2, inv_dy2, inv_dz2, dt2, inv_dt2, src_scale;
    uint32_t pad0;
} p_rtm_corr;

typedef struct p_rtm_norm {
    uint32_t nx, ny, nz;
    uint32_t px, py, pz;
    float eps;
    uint32_t unnorm;
} p_rtm_norm;

typedef struct p_eik {
    uint32_t nx, ny, nz;
    uint32_t nbx, nby, nbz;
    uint32_t n_src;
    uint32_t color;
    uint32_t flags; // bit 0: init_nb, bit 1: is_last_iter
    float dx, dy, dz;
    float wx, wy, wz;
    float tol;
} p_eik;

typedef struct p_kirch {
    uint32_t nx, ny, nz;
    uint32_t z_start, z_end;
    uint32_t n_traces, n_samples, n_tt_tables;
    uint32_t tt_mode, interp, flags, has_vrms;
    float ox, oy, oz;
    float dx, dy, dz;
    float t0, inv_dt, v_const, r_min;
    float ap_max, ap_max2, ap_tap, ap_tap2, inv_ap_span;
    uint32_t pad0;
} p_kirch;

// ---------------------------------------------------------------------------
// Runtime-compiled Metal Shading Language source (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static const char k_geo_msl_part1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant float FD8_C0 = -205.0f / 72.0f;\n"
    "constant float FD8_C1 = 8.0f / 5.0f;\n"
    "constant float FD8_C2 = -1.0f / 5.0f;\n"
    "constant float FD8_C3 = 8.0f / 315.0f;\n"
    "constant float FD8_C4 = -1.0f / 560.0f;\n"
    "constant float STAG4_D1 = 9.0f / 8.0f;\n"
    "constant float STAG4_D2 = -1.0f / 24.0f;\n"
    "constant float GEO_EIK_INF = 1.0e30f;\n"
    "\n"
    "struct GeoState {\n"
    "    atomic_uint err;\n"
    "    atomic_uint any_active;\n"
    "    uint iters;\n"
    "    uint converged;\n"
    "    atomic_uint max_bits[3];\n"
    "    atomic_uint sum_bits;\n"
    "    uint scale_bits;\n"
    "    atomic_uint delta_bits;\n"
    "    uint pad[6];\n"
    "};\n"
    "\n"
    "static inline void atomic_add_f32(device atomic_uint *dst, float val) {\n"
    "    if (val == 0.0f) return;\n"
    "    uint cur = atomic_load_explicit(dst, memory_order_relaxed);\n"
    "    for (;;) {\n"
    "        float next = as_type<float>(cur) + val;\n"
    "        uint nb = as_type<uint>(next);\n"
    "        if (atomic_compare_exchange_weak_explicit(\n"
    "                dst, &cur, nb, memory_order_relaxed,\n"
    "                memory_order_relaxed)) {\n"
    "            break;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void atomic_min_nonneg_f32(device atomic_uint *dst,\n"
    "                                         float val) {\n"
    "    uint vb = (val == 0.0f) ? 0u : as_type<uint>(val);\n"
    "    atomic_fetch_min_explicit(dst, vb, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "static inline void atomic_max_nonneg_f32(device atomic_uint *dst,\n"
    "                                         float val) {\n"
    "    uint vb = (val == 0.0f) ? 0u : as_type<uint>(val);\n"
    "    atomic_fetch_max_explicit(dst, vb, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void geo_init_state(device GeoState *st [[buffer(0)]],\n"
    "                           uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    atomic_store_explicit(&st->err, 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&st->any_active, 0u, memory_order_relaxed);\n"
    "    st->iters = 0u;\n"
    "    st->converged = 0u;\n"
    "    atomic_store_explicit(&st->max_bits[0], 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&st->max_bits[1], 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&st->max_bits[2], 0u, memory_order_relaxed);\n"
    "    atomic_store_explicit(&st->sum_bits, 0u, memory_order_relaxed);\n"
    "    st->scale_bits = as_type<uint>(1.0f);\n"
    "    atomic_store_explicit(&st->delta_bits, 0u, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void geo_zero_f32(device float *buf [[buffer(0)]],\n"
    "                         constant ulong &n [[buffer(1)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    ulong i = (ulong)gid;\n"
    "    if (i < n) buf[i] = 0.0f;\n"
    "}\n"
    "\n"
    "kernel void geo_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                         constant ulong &n [[buffer(1)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    ulong i = (ulong)gid;\n"
    "    if (i < n) buf[i] = 0u;\n"
    "}\n"
    "\n"
    "kernel void geo_swap_f32(device float *a [[buffer(0)]],\n"
    "                         device float *b [[buffer(1)]],\n"
    "                         device GeoState *st [[buffer(2)]],\n"
    "                         constant ulong &n [[buffer(3)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    ulong i = (ulong)gid;\n"
    "    if (i < n) {\n"
    "        float t = a[i];\n"
    "        a[i] = b[i];\n"
    "        b[i] = t;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct ValF32P { ulong n; uint mode, pad0; float p0, p1; uint pad1, pad2; };\n"
    "kernel void geo_val_f32(device const float *arr [[buffer(0)]],\n"
    "                        device GeoState *st [[buffer(1)]],\n"
    "                        constant ValF32P &P [[buffer(2)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint gsz [[threads_per_grid]]) {\n"
    "    uint e = 0u;\n"
    "    for (ulong i = (ulong)gid; i < P.n; i += (ulong)gsz) {\n"
    "        float v = arr[i];\n"
    "        if (!isfinite(v)) {\n"
    "            e |= 1u;\n"
    "            break;\n"
    "        }\n"
    "        if (P.mode == 1u) {\n"
    "            if (v <= 0.0f || !isfinite(v * v * P.p0)) e |= 2u;\n"
    "        } else if (P.mode == 2u) {\n"
    "            if (v <= 0.0f || !isfinite(v * v)) e |= 2u;\n"
    "        } else if (P.mode == 3u || P.mode == 5u) {\n"
    "            if (v < 0.0f) e |= 2u;\n"
    "        } else if (P.mode == 4u) {\n"
    "            if (v <= 0.0f || !isfinite(1.0f / v)) e |= 2u;\n"
    "        }\n"
    "    }\n"
    "    uint se = simd_or(e);\n"
    "    if (simd_is_first() && se != 0u) {\n"
    "        atomic_fetch_or_explicit(&st->err, se, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct ValXyzP { uint count, nx, ny, nz; };\n"
    "kernel void geo_val_xyz(device const uint *xyz [[buffer(0)]],\n"
    "                        device GeoState *st [[buffer(1)]],\n"
    "                        constant ValXyzP &P [[buffer(2)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.count) return;\n"
    "    uint x = xyz[3u * gid], y = xyz[3u * gid + 1u], z = xyz[3u * gid + 2u];\n"
    "    if (x >= P.nx || y >= P.ny || z >= P.nz) {\n"
    "        atomic_fetch_or_explicit(&st->err, 2u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct ValTtiP { uint n_traces, n_tables, pad0, pad1; };\n"
    "kernel void geo_val_tti(device const uint *tti [[buffer(0)]],\n"
    "                        device GeoState *st [[buffer(1)]],\n"
    "                        constant ValTtiP &P [[buffer(2)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.n_traces) return;\n"
    "    if (tti[2u * gid] >= P.n_tables || tti[2u * gid + 1u] >= P.n_tables) {\n"
    "        atomic_fetch_or_explicit(&st->err, 2u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct ValMediaP { ulong ncells; };\n"
    "kernel void geo_val_media(device const float *media [[buffer(0)]],\n"
    "                          device GeoState *st [[buffer(1)]],\n"
    "                          constant ValMediaP &P [[buffer(2)]],\n"
    "                          uint gid [[thread_position_in_grid]],\n"
    "                          uint gsz [[threads_per_grid]]) {\n"
    "    uint e = 0u;\n"
    "    for (ulong i = (ulong)gid; i < P.ncells; i += (ulong)gsz) {\n"
    "        float l = media[i];\n"
    "        float m = media[P.ncells + i];\n"
    "        float b = media[2ul * P.ncells + i];\n"
    "        if (!isfinite(l) || !isfinite(m) || !isfinite(b)) {\n"
    "            e |= 1u;\n"
    "            break;\n"
    "        }\n"
    "        float l2m = l + 2.0f * m;\n"
    "        if (l < 0.0f || m < 0.0f || b <= 0.0f || l2m <= 0.0f ||\n"
    "            !isfinite(l2m)) {\n"
    "            e |= 2u;\n"
    "        }\n"
    "    }\n"
    "    uint se = simd_or(e);\n"
    "    if (simd_is_first() && se != 0u) {\n"
    "        atomic_fetch_or_explicit(&st->err, se, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct ScanP { ulong n; uint slot, reset_sum; };\n"
    "kernel void geo_scan_max(device const float *arr [[buffer(0)]],\n"
    "                         device GeoState *st [[buffer(1)]],\n"
    "                         constant ScanP &P [[buffer(2)]],\n"
    "                         uint gid [[thread_position_in_grid]],\n"
    "                         uint gsz [[threads_per_grid]],\n"
    "                         uint lid [[thread_index_in_threadgroup]],\n"
    "                         uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                         uint sg_idx [[thread_index_in_simdgroup]]) {\n"
    "    float mx = 0.0f;\n"
    "    uint nf = 0u;\n"
    "    for (ulong i = (ulong)gid; i < P.n; i += (ulong)gsz) {\n"
    "        float v = arr[i];\n"
    "        if (!isfinite(v)) {\n"
    "            nf = 1u;\n"
    "        } else {\n"
    "            float av = fabs(v);\n"
    "            if (av > mx) mx = av;\n"
    "        }\n"
    "    }\n"
    "    mx = simd_max(mx);\n"
    "    nf = simd_or(nf);\n"
    "    threadgroup float tg_mx[8];\n"
    "    threadgroup uint tg_nf[8];\n"
    "    if (lid < 8u) { tg_mx[lid] = 0.0f; tg_nf[lid] = 0u; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_idx == 0u) { tg_mx[sg_id] = mx; tg_nf[sg_id] = nf; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float bmx = 0.0f; uint bnf = 0u;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            if (tg_mx[k] > bmx) bmx = tg_mx[k];\n"
    "            bnf |= tg_nf[k];\n"
    "        }\n"
    "        if (bnf != 0u) {\n"
    "            atomic_fetch_or_explicit(&st->err, 1u, memory_order_relaxed);\n"
    "        }\n"
    "        if (bmx > 0.0f) atomic_max_nonneg_f32(&st->max_bits[P.slot], bmx);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void geo_set_l2_scale(device GeoState *st [[buffer(0)]],\n"
    "                             constant uint &n_slots [[buffer(1)]],\n"
    "                             uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    float mx = 0.0f;\n"
    "    for (uint s = 0u; s < n_slots; s++) {\n"
    "        float v = as_type<float>(atomic_load_explicit(\n"
    "            &st->max_bits[s], memory_order_relaxed));\n"
    "        if (v > mx) mx = v;\n"
    "    }\n"
    "    float sc = (mx > 1.0e15f || (mx > 0.0f && mx < 1.0e-15f)) ? mx : 1.0f;\n"
    "    st->scale_bits = as_type<uint>(sc);\n"
    "    atomic_store_explicit(&st->sum_bits, 0u, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "kernel void geo_scan_l2(device const float *arr [[buffer(0)]],\n"
    "                        device GeoState *st [[buffer(1)]],\n"
    "                        constant ScanP &P [[buffer(2)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint gsz [[threads_per_grid]],\n"
    "                        uint lid [[thread_index_in_threadgroup]],\n"
    "                        uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sg_idx [[thread_index_in_simdgroup]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    float sc = as_type<float>(st->scale_bits);\n"
    "    float acc = 0.0f;\n"
    "    for (ulong i = (ulong)gid; i < P.n; i += (ulong)gsz) {\n"
    "        float q = (sc == 1.0f) ? arr[i] : (arr[i] / sc);\n"
    "        acc = fma(q, q, acc);\n"
    "    }\n"
    "    acc = simd_sum(acc);\n"
    "    threadgroup float tg_s[8];\n"
    "    if (lid < 8u) tg_s[lid] = 0.0f;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_idx == 0u) tg_s[sg_id] = acc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lid == 0u) {\n"
    "        float bs = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) bs += tg_s[k];\n"
    "        atomic_add_f32(&st->sum_bits, bs);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct SumOutP { uint op, pad0, pad1, pad2; };\n"
    "kernel void geo_write_summary(device const GeoState *st [[buffer(0)]],\n"
    "                              device float *out [[buffer(1)]],\n"
    "                              constant SumOutP &P [[buffer(2)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint e = atomic_load_explicit(\n"
    "        (device atomic_uint *)&st->err, memory_order_relaxed);\n"
    "    float code = ((e & 1u) != 0u) ? 1.0f : (((e & 2u) != 0u) ? 2.0f : 0.0f);\n"
    "    float m0 = as_type<float>(atomic_load_explicit(\n"
    "        (device atomic_uint *)&st->max_bits[0], memory_order_relaxed));\n"
    "    float m1 = as_type<float>(atomic_load_explicit(\n"
    "        (device atomic_uint *)&st->max_bits[1], memory_order_relaxed));\n"
    "    float sc = as_type<float>(st->scale_bits);\n"
    "    float sq = as_type<float>(atomic_load_explicit(\n"
    "        (device atomic_uint *)&st->sum_bits, memory_order_relaxed));\n"
    "    float l2 = (sc > 0.0f && sq >= 0.0f) ? (sc * sqrt(sq)) : 0.0f;\n"
    "    if (P.op == 0u || P.op == 4u) {\n"
    "        out[0] = m0; out[1] = l2; out[2] = 0.0f;\n"
    "    } else if (P.op == 1u) {\n"
    "        out[0] = m0; out[1] = m1; out[2] = l2;\n"
    "    } else if (P.op == 2u) {\n"
    "        out[0] = m0; out[1] = l2; out[2] = m1;\n"
    "    } else {\n"
    "        float fd = as_type<float>(atomic_load_explicit(\n"
    "            (device atomic_uint *)&st->delta_bits, memory_order_relaxed));\n"
    "        out[0] = m0; out[1] = fd; out[2] = (float)st->iters;\n"
    "    }\n"
    "    if (code == 0.0f &&\n"
    "        (!isfinite(out[0]) || !isfinite(out[1]) || !isfinite(out[2]))) {\n"
    "        code = 1.0f;\n"
    "    }\n"
    "    out[3] = code;\n"
    "}\n"
    "\n"
    "// ---- Pillar 1: 8th-Order 3D Acoustic FDTD with CFS-CPML ----\n"
    "struct AcStepP {\n"
    "    uint nx, ny, nz, n_shots;\n"
    "    uint pml_x, pml_y, pml_z, flags;\n"
    "    float inv_dx, inv_dy, inv_dz, dt2;\n"
    "    ulong x_off, y_off, z_off;\n"
    "    ulong x_plane, y_plane, z_plane;\n"
    "    ulong shot_floats;\n"
    "    uint cx_off, cy_off, cz_off, pad0;\n"
    "};\n"
    "\n"
    "kernel void geo_ac_cpml_psi(device const float *u_curr [[buffer(0)]],\n"
    "                            device float *cpml [[buffer(1)]],\n"
    "                            device const float *c1d [[buffer(2)]],\n"
    "                            device GeoState *st [[buffer(3)]],\n"
    "                            constant AcStepP &P [[buffer(4)]],\n"
    "                            uint3 gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    ulong sy = (ulong)P.nx;\n"
    "    ulong sz = (ulong)P.nx * P.ny;\n"
    "    ulong ncells = sz * P.nz;\n"
    "    uint s = gid.z;\n"
    "    if (s >= P.n_shots) return;\n"
    "    device const float *u = u_curr + (ulong)s * ncells;\n"
    "    device float *cs = cpml + (ulong)s * P.shot_floats;\n"
    "    uint face = gid.y;\n"
    "    ulong idx = (ulong)gid.x;\n"
    "    if (face == 0u && P.pml_x > 0u) {\n"
    "        uint px = P.pml_x;\n"
    "        ulong w = (ulong)(2u * px);\n"
    "        ulong tot = w * (ulong)P.ny * P.nz;\n"
    "        if (idx >= tot) return;\n"
    "        uint slot = (uint)(idx % w);\n"
    "        ulong yz = idx / w;\n"
    "        uint y = (uint)(yz % P.ny);\n"
    "        uint z = (uint)(yz / P.ny);\n"
    "        device const float *bh = c1d + P.cx_off;\n"
    "        device const float *ch = bh + w;\n"
    "        uint i = (slot < px) ? slot : (P.nx - px + (slot - px));\n"
    "        ulong row = (ulong)z * sz + (ulong)y * sy;\n"
    "        float du = (slot < px) ? (u[row + i + 1u] - u[row + i]) * P.inv_dx\n"
    "                               : (u[row + i] - u[row + i - 1u]) * P.inv_dx;\n"
    "        ulong poff = P.x_off + idx;\n"
    "        cs[poff] = bh[slot] * cs[poff] + ch[slot] * du;\n"
    "    } else if (face == 1u && P.pml_y > 0u) {\n"
    "        uint py = P.pml_y;\n"
    "        ulong h2 = (ulong)(2u * py);\n"
    "        ulong tot = (ulong)P.nx * h2 * P.nz;\n"
    "        if (idx >= tot) return;\n"
    "        uint x = (uint)(idx % P.nx);\n"
    "        ulong sz_i = idx / P.nx;\n"
    "        uint slot = (uint)(sz_i % h2);\n"
    "        uint z = (uint)(sz_i / h2);\n"
    "        device const float *bh = c1d + P.cy_off;\n"
    "        device const float *ch = bh + h2;\n"
    "        uint y = (slot < py) ? slot : (P.ny - py + (slot - py));\n"
    "        ulong base = (ulong)z * sz + x;\n"
    "        float du = (slot < py)\n"
    "                       ? (u[base + (ulong)(y + 1u) * sy] -\n"
    "                          u[base + (ulong)y * sy]) *\n"
    "                             P.inv_dy\n"
    "                       : (u[base + (ulong)y * sy] -\n"
    "                          u[base + (ulong)(y - 1u) * sy]) *\n"
    "                             P.inv_dy;\n"
    "        ulong poff = P.y_off + idx;\n"
    "        cs[poff] = bh[slot] * cs[poff] + ch[slot] * du;\n"
    "    } else if (face == 2u && P.pml_z > 0u) {\n"
    "        uint pz = P.pml_z;\n"
    "        ulong d2 = (ulong)(2u * pz);\n"
    "        ulong tot = sz * d2;\n"
    "        if (idx >= tot) return;\n"
    "        ulong xy = idx % sz;\n"
    "        uint slot = (uint)(idx / sz);\n"
    "        device const float *bh = c1d + P.cz_off;\n"
    "        device const float *ch = bh + d2;\n"
    "        uint z = (slot < pz) ? slot : (P.nz - pz + (slot - pz));\n"
    "        float du = (slot < pz)\n"
    "                       ? (u[(ulong)(z + 1u) * sz + xy] -\n"
    "                          u[(ulong)z * sz + xy]) *\n"
    "                             P.inv_dz\n"
    "                       : (u[(ulong)z * sz + xy] -\n"
    "                          u[(ulong)(z - 1u) * sz + xy]) *\n"
    "                             P.inv_dz;\n"
    "        ulong poff = P.z_off + idx;\n"
    "        cs[poff] = bh[slot] * cs[poff] + ch[slot] * du;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void geo_ac_step_25d(device const float *vp [[buffer(0)]],\n"
    "                            device const float *u_curr [[buffer(1)]],\n"
    "                            device float *u_prev_dst [[buffer(2)]],\n"
    "                            device float *cpml [[buffer(3)]],\n"
    "                            device const float *c1d [[buffer(4)]],\n"
    "                            device GeoState *st [[buffer(5)]],\n"
    "                            constant AcStepP &P [[buffer(6)]],\n"
    "                            uint3 tg_id [[threadgroup_position_in_grid]],\n"
    "                            uint3 l_id [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    uint nz_chunks = (P.nz + 7u) >> 3;\n"
    "    uint s = tg_id.z / nz_chunks;\n"
    "    uint z_base = (tg_id.z % nz_chunks) << 3;\n"
    "    if (s >= P.n_shots || z_base >= P.nz) return;\n"
    "    uint z_end = min(z_base + 8u, P.nz);\n"
    "    int gx0 = (int)(tg_id.x << 4);\n"
    "    int gy0 = (int)(tg_id.y << 4);\n"
    "    int gx = gx0 + (int)l_id.x;\n"
    "    int gy = gy0 + (int)l_id.y;\n"
    "    bool in_xy = (gx < (int)P.nx && gy < (int)P.ny);\n"
    "    ulong sy = (ulong)P.nx;\n"
    "    ulong sz = (ulong)P.nx * P.ny;\n"
    "    ulong ncells = sz * P.nz;\n"
    "    device const float *uc = u_curr + (ulong)s * ncells;\n"
    "    device float *up = u_prev_dst + (ulong)s * ncells;\n"
    "    device float *cs = cpml + (ulong)s * P.shot_floats;\n"
    "    ulong xy = in_xy ? ((ulong)gy * sy + (ulong)gx) : 0ul;\n"
    "\n"
    "    float zm4 = 0.0f, zm3 = 0.0f, zm2 = 0.0f, zm1 = 0.0f;\n"
    "    float z0 = 0.0f, zp1 = 0.0f, zp2 = 0.0f, zp3 = 0.0f, zp4 = 0.0f;\n"
    "    if (in_xy) {\n"
    "        int zb = (int)z_base;\n"
    "        zm4 = (zb >= 4) ? uc[(ulong)(zb - 4) * sz + xy] : 0.0f;\n"
    "        zm3 = (zb >= 3) ? uc[(ulong)(zb - 3) * sz + xy] : 0.0f;\n"
    "        zm2 = (zb >= 2) ? uc[(ulong)(zb - 2) * sz + xy] : 0.0f;\n"
    "        zm1 = (zb >= 1) ? uc[(ulong)(zb - 1) * sz + xy] : 0.0f;\n"
    "        z0  = uc[(ulong)zb * sz + xy];\n"
    "        zp1 = (zb + 1 < (int)P.nz) ? uc[(ulong)(zb + 1) * sz + xy] : 0.0f;\n"
    "        zp2 = (zb + 2 < (int)P.nz) ? uc[(ulong)(zb + 2) * sz + xy] : 0.0f;\n"
    "        zp3 = (zb + 3 < (int)P.nz) ? uc[(ulong)(zb + 3) * sz + xy] : 0.0f;\n"
    "        zp4 = (zb + 4 < (int)P.nz) ? uc[(ulong)(zb + 4) * sz + xy] : 0.0f;\n"
    "    }\n"
    "\n"
    "    // Halo assignment: 1 load per thread across all 256 threads (no corners).\n"
    "    uint h_tg_x = 0u, h_tg_y = 0u;\n"
    "    int h_gx = 0, h_gy = 0;\n"
    "    if (l_id.y < 4u) {\n"
    "        h_tg_x = l_id.x + 4u; h_tg_y = l_id.y;\n"
    "        h_gx = gx0 + (int)l_id.x; h_gy = gy0 + (int)l_id.y - 4;\n"
    "    } else if (l_id.y < 8u) {\n"
    "        h_tg_x = l_id.x + 4u; h_tg_y = l_id.y + 16u;\n"
    "        h_gx = gx0 + (int)l_id.x; h_gy = gy0 + (int)l_id.y + 12;\n"
    "    } else if (l_id.y < 12u) {\n"
    "        uint idx = (l_id.y - 8u) * 16u + l_id.x;\n"
    "        uint r = idx >> 2, c = idx & 3u;\n"
    "        h_tg_x = c; h_tg_y = r + 4u;\n"
    "        h_gx = gx0 - 4 + (int)c; h_gy = gy0 + (int)r;\n"
    "    } else {\n"
    "        uint idx = (l_id.y - 12u) * 16u + l_id.x;\n"
    "        uint r = idx >> 2, c = idx & 3u;\n"
    "        h_tg_x = c + 20u; h_tg_y = r + 4u;\n"
    "        h_gx = gx0 + 16 + (int)c; h_gy = gy0 + (int)r;\n"
    "    }\n"
    "    bool h_in = (h_gx >= 0 && h_gx < (int)P.nx && h_gy >= 0 && h_gy < (int)P.ny);\n"
    "    ulong h_xy = h_in ? ((ulong)h_gy * sy + (ulong)h_gx) : 0ul;\n"
    "\n"
    "    float inv_dx2 = P.inv_dx * P.inv_dx;\n"
    "    float inv_dy2 = P.inv_dy * P.inv_dy;\n"
    "    float inv_dz2 = P.inv_dz * P.inv_dz;\n"
    "    bool has_cpml = (P.flags & 1u) != 0u;\n"
    "    bool check_nf = (P.flags & 2u) != 0u;\n"
    "    uint tx = l_id.x + 4u, ty = l_id.y + 4u;\n"
    "    threadgroup float tg[24u * 24u];\n"
    "\n"
    "    for (uint z = z_base; z < z_end; z++) {\n"
    "        tg[ty * 24u + tx] = z0;\n"
    "        tg[h_tg_y * 24u + h_tg_x] = h_in ? uc[(ulong)z * sz + h_xy] : 0.0f;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (in_xy) {\n"
    "            uint tc = ty * 24u + tx;\n"
    "            float dxx = (FD8_C0 * z0 +\n"
    "                         FD8_C1 * (tg[tc - 1u] + tg[tc + 1u]) +\n"
    "                         FD8_C2 * (tg[tc - 2u] + tg[tc + 2u]) +\n"
    "                         FD8_C3 * (tg[tc - 3u] + tg[tc + 3u]) +\n"
    "                         FD8_C4 * (tg[tc - 4u] + tg[tc + 4u])) * inv_dx2;\n"
    "            float dyy = (FD8_C0 * z0 +\n"
    "                         FD8_C1 * (tg[tc - 24u] + tg[tc + 24u]) +\n"
    "                         FD8_C2 * (tg[tc - 48u] + tg[tc + 48u]) +\n"
    "                         FD8_C3 * (tg[tc - 72u] + tg[tc + 72u]) +\n"
    "                         FD8_C4 * (tg[tc - 96u] + tg[tc + 96u])) * inv_dy2;\n"
    "            float dzz = (FD8_C0 * z0 +\n"
    "                         FD8_C1 * (zm1 + zp1) + FD8_C2 * (zm2 + zp2) +\n"
    "                         FD8_C3 * (zm3 + zp3) + FD8_C4 * (zm4 + zp4)) * inv_dz2;\n"
    "            if (has_cpml) {\n"
    "                uint ux = (uint)gx, uy = (uint)gy;\n"
    "                if (P.pml_x > 0u && (ux < P.pml_x || ux >= P.nx - P.pml_x)) {\n"
    "                    uint px = P.pml_x;\n"
    "                    ulong w = (ulong)(2u * px);\n"
    "                    ulong base = ((ulong)z * P.ny + uy) * w;\n"
    "                    device const float *be = c1d + P.cx_off + 2ul * w;\n"
    "                    device const float *ce = be + w;\n"
    "                    uint slot = 0u; float dpsi = 0.0f;\n"
    "                    if (ux < px) {\n"
    "                        slot = ux;\n"
    "                        float pr = cs[P.x_off + base + ux];\n"
    "                        float pl = (ux > 0u) ? cs[P.x_off + base + ux - 1u] : 0.0f;\n"
    "                        dpsi = (pr - pl) * P.inv_dx;\n"
    "                    } else {\n"
    "                        uint k = ux - (P.nx - px); slot = px + k;\n"
    "                        float pl = cs[P.x_off + base + slot];\n"
    "                        float pr = (k + 1u < px) ? cs[P.x_off + base + slot + 1u] : 0.0f;\n"
    "                        dpsi = (pr - pl) * P.inv_dx;\n"
    "                    }\n"
    "                    ulong zoff = P.x_off + P.x_plane + base + slot;\n"
    "                    float wx = dxx + dpsi;\n"
    "                    float zt = be[slot] * cs[zoff] + ce[slot] * wx;\n"
    "                    cs[zoff] = zt; dxx = wx + zt;\n"
    "                }\n"
    "                if (P.pml_y > 0u && (uy < P.pml_y || uy >= P.ny - P.pml_y)) {\n"
    "                    uint py = P.pml_y;\n"
    "                    ulong h2 = (ulong)(2u * py);\n"
    "                    ulong base = (ulong)z * h2 * sy;\n"
    "                    device const float *be = c1d + P.cy_off + 2ul * h2;\n"
    "                    device const float *ce = be + h2;\n"
    "                    uint slot = 0u; float dpsi = 0.0f;\n"
    "                    if (uy < py) {\n"
    "                        slot = uy;\n"
    "                        float pr = cs[P.y_off + base + (ulong)uy * sy + ux];\n"
    "                        float pl = (uy > 0u) ? cs[P.y_off + base + (ulong)(uy - 1u) * sy + ux] : 0.0f;\n"
    "                        dpsi = (pr - pl) * P.inv_dy;\n"
    "                    } else {\n"
    "                        uint k = uy - (P.ny - py); slot = py + k;\n"
    "                        float pl = cs[P.y_off + base + (ulong)slot * sy + ux];\n"
    "                        float pr = (k + 1u < py) ? cs[P.y_off + base + (ulong)(slot + 1u) * sy + ux] : 0.0f;\n"
    "                        dpsi = (pr - pl) * P.inv_dy;\n"
    "                    }\n"
    "                    ulong zoff = P.y_off + P.y_plane + base + (ulong)slot * sy + ux;\n"
    "                    float wy = dyy + dpsi;\n"
    "                    float zt = be[slot] * cs[zoff] + ce[slot] * wy;\n"
    "                    cs[zoff] = zt; dyy = wy + zt;\n"
    "                }\n"
    "                if (P.pml_z > 0u && (z < P.pml_z || z >= P.nz - P.pml_z)) {\n"
    "                    uint pz = P.pml_z;\n"
    "                    ulong d2 = (ulong)(2u * pz);\n"
    "                    device const float *be = c1d + P.cz_off + 2ul * d2;\n"
    "                    device const float *ce = be + d2;\n"
    "                    uint slot = 0u; float dpsi = 0.0f;\n"
    "                    if (z < pz) {\n"
    "                        slot = z;\n"
    "                        float pr = cs[P.z_off + (ulong)z * sz + xy];\n"
    "                        float pl = (z > 0u) ? cs[P.z_off + (ulong)(z - 1u) * sz + xy] : 0.0f;\n"
    "                        dpsi = (pr - pl) * P.inv_dz;\n"
    "                    } else {\n"
    "                        uint k = z - (P.nz - pz); slot = pz + k;\n"
    "                        float pl = cs[P.z_off + (ulong)slot * sz + xy];\n"
    "                        float pr = (k + 1u < pz) ? cs[P.z_off + (ulong)(slot + 1u) * sz + xy] : 0.0f;\n"
    "                        dpsi = (pr - pl) * P.inv_dz;\n"
    "                    }\n"
    "                    ulong zoff = P.z_off + P.z_plane + (ulong)slot * sz + xy;\n"
    "                    float wz = dzz + dpsi;\n"
    "                    float zt = be[slot] * cs[zoff] + ce[slot] * wz;\n"
    "                    cs[zoff] = zt; dzz = wz + zt;\n"
    "                }\n"
    "            }\n"
    "            ulong id = (ulong)z * sz + xy;\n"
    "            float v = vp[id];\n"
    "            float un = fma(P.dt2 * v * v, dxx + dyy + dzz,\n"
    "                           2.0f * z0 - up[id]);\n"
    "            up[id] = un;\n"
    "            if (check_nf && !isfinite(un)) {\n"
    "                atomic_fetch_or_explicit(&st->err, 1u, memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "        zm4 = zm3; zm3 = zm2; zm2 = zm1; zm1 = z0;\n"
    "        z0 = zp1; zp1 = zp2; zp2 = zp3; zp3 = zp4;\n"
    "        if (in_xy) {\n"
    "            uint zn = z + 5u;\n"
    "            zp4 = (zn < P.nz) ? uc[(ulong)zn * sz + xy] : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct AcSrP {\n"
    "    uint nx, ny, nz, n_shots, n_rec, n_steps, step, has_src;\n"
    "    float src_scale;\n"
    "    uint pad0, pad1, pad2;\n"
    "};\n"
    "\n"
    "kernel void geo_ac_src_rec(device float *u_next [[buffer(0)]],\n"
    "                           device const uint *src_xyz [[buffer(1)]],\n"
    "                           device const float *src_wav [[buffer(2)]],\n"
    "                           device const uint *rec_xyz [[buffer(3)]],\n"
    "                           device float *traces [[buffer(4)]],\n"
    "                           device GeoState *st [[buffer(5)]],\n"
    "                           constant AcSrP &P [[buffer(6)]],\n"
    "                           uint tg_id [[threadgroup_position_in_grid]],\n"
    "                           uint lid [[thread_index_in_threadgroup]],\n"
    "                           uint tgsz [[threads_per_threadgroup]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    uint s = tg_id;\n"
    "    if (s >= P.n_shots) return;\n"
    "    ulong sy = (ulong)P.nx;\n"
    "    ulong sz = (ulong)P.nx * P.ny;\n"
    "    ulong ncells = sz * P.nz;\n"
    "    device float *un = u_next + (ulong)s * ncells;\n"
    "    if (P.has_src != 0u && lid == 0u) {\n"
    "        uint sx = src_xyz[3u * s];\n"
    "        uint sy_c = src_xyz[3u * s + 1u];\n"
    "        uint sz_c = src_xyz[3u * s + 2u];\n"
    "        ulong sid = (ulong)sz_c * sz + (ulong)sy_c * sy + sx;\n"
    "        float val = un[sid] + P.src_scale * src_wav[(ulong)s * P.n_steps + P.step];\n"
    "        un[sid] = val;\n"
    "        if (!isfinite(val)) {\n"
    "            atomic_fetch_or_explicit(&st->err, 1u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    if (P.n_rec > 0u) {\n"
    "        device float *tr = traces + (ulong)s * P.n_rec * P.n_steps;\n"
    "        for (uint r = lid; r < P.n_rec; r += tgsz) {\n"
    "            uint rx = rec_xyz[3u * r], ry = rec_xyz[3u * r + 1u],\n"
    "                 rz = rec_xyz[3u * r + 2u];\n"
    "            float v = un[(ulong)rz * sz + (ulong)ry * sy + rx];\n"
    "            tr[(ulong)r * P.n_steps + P.step] = v;\n"
    "            if (!isfinite(v)) {\n"
    "                atomic_fetch_or_explicit(&st->err, 1u, memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n";

static const char k_geo_msl_part2[] =
    "\n"
    "// ---- Pillar 2: 3D Virieux Staggered-Grid Elastic FDTD ----\n"
    "struct ElStepP {\n"
    "    uint nx, ny, nz;\n"
    "    uint pml_x, pml_y, pml_z, flags, pad0;\n"
    "    float inv_dx, inv_dy, inv_dz, dt;\n"
    "    ulong x_off, y_off, z_off;\n"
    "    ulong x_plane, y_plane, z_plane;\n"
    "    uint cx_off, cy_off, cz_off, pad1;\n"
    "};\n"
    "\n"
    "static inline float harmonic4_safe(float a, float b, float c, float d) {\n"
    "    float mn = min(min(a, b), min(c, d));\n"
    "    if (mn <= 0.0f) return 0.0f;\n"
    "    float denom = (mn / a) + (mn / b) + (mn / c) + (mn / d);\n"
    "    return (4.0f * mn) / denom;\n"
    "}\n"
    "\n"
    "kernel void geo_el_vel_25d(device const float *media [[buffer(0)]],\n"
    "                           device float *vel [[buffer(1)]],\n"
    "                           device const float *stress [[buffer(2)]],\n"
    "                           device float *cpml [[buffer(3)]],\n"
    "                           device const float *c1d [[buffer(4)]],\n"
    "                           device GeoState *st [[buffer(5)]],\n"
    "                           constant ElStepP &P [[buffer(6)]],\n"
    "                           uint3 tg_id [[threadgroup_position_in_grid]],\n"
    "                           uint3 l_id [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    uint z_base = tg_id.z << 3;\n"
    "    if (z_base >= P.nz) return;\n"
    "    uint z_end = min(z_base + 8u, P.nz);\n"
    "    int gx0 = (int)(tg_id.x << 4);\n"
    "    int gy0 = (int)(tg_id.y << 4);\n"
    "    int gx = gx0 + (int)l_id.x;\n"
    "    int gy = gy0 + (int)l_id.y;\n"
    "    bool in_xy = (gx < (int)P.nx && gy < (int)P.ny);\n"
    "    ulong sy = (ulong)P.nx;\n"
    "    ulong sz = (ulong)P.nx * P.ny;\n"
    "    ulong ncells = sz * P.nz;\n"
    "    device const float *buoy = media + 2ul * ncells;\n"
    "    device float *vx = vel;\n"
    "    device float *vy = vel + ncells;\n"
    "    device float *vz = vel + 2ul * ncells;\n"
    "    device const float *sxx = stress;\n"
    "    device const float *syy = stress + ncells;\n"
    "    device const float *szz = stress + 2ul * ncells;\n"
    "    device const float *sxy = stress + 3ul * ncells;\n"
    "    device const float *sxz = stress + 4ul * ncells;\n"
    "    device const float *syz = stress + 5ul * ncells;\n"
    "    ulong xy = in_xy ? ((ulong)gy * sy + (ulong)gx) : 0ul;\n"
    "    bool has_cpml = (P.flags & 1u) != 0u;\n"
    "    bool fs_top = (P.flags & 2u) != 0u;\n"
    "    bool check_nf = (P.flags & 4u) != 0u;\n"
    "\n"
    "    // Z register queues for sxz, syz, szz.\n"
    "    float sxz_m2 = 0.0f, sxz_m1 = 0.0f, sxz_0 = 0.0f, sxz_p1 = 0.0f;\n"
    "    float syz_m2 = 0.0f, syz_m1 = 0.0f, syz_0 = 0.0f, syz_p1 = 0.0f;\n"
    "    float szz_m1 = 0.0f, szz_0 = 0.0f, szz_p1 = 0.0f, szz_p2 = 0.0f;\n"
    "    if (in_xy) {\n"
    "        int zb = (int)z_base;\n"
    "        sxz_m2 = (zb >= 2) ? sxz[(ulong)(zb - 2) * sz + xy] : 0.0f;\n"
    "        sxz_m1 = (zb >= 1) ? sxz[(ulong)(zb - 1) * sz + xy] : 0.0f;\n"
    "        sxz_0  = sxz[(ulong)zb * sz + xy];\n"
    "        sxz_p1 = (zb + 1 < (int)P.nz) ? sxz[(ulong)(zb + 1) * sz + xy] : 0.0f;\n"
    "        syz_m2 = (zb >= 2) ? syz[(ulong)(zb - 2) * sz + xy] : 0.0f;\n"
    "        syz_m1 = (zb >= 1) ? syz[(ulong)(zb - 1) * sz + xy] : 0.0f;\n"
    "        syz_0  = syz[(ulong)zb * sz + xy];\n"
    "        syz_p1 = (zb + 1 < (int)P.nz) ? syz[(ulong)(zb + 1) * sz + xy] : 0.0f;\n"
    "        szz_m1 = (zb >= 1) ? szz[(ulong)(zb - 1) * sz + xy] : 0.0f;\n"
    "        szz_0  = szz[(ulong)zb * sz + xy];\n"
    "        szz_p1 = (zb + 1 < (int)P.nz) ? szz[(ulong)(zb + 1) * sz + xy] : 0.0f;\n"
    "        szz_p2 = (zb + 2 < (int)P.nz) ? szz[(ulong)(zb + 2) * sz + xy] : 0.0f;\n"
    "    }\n"
    "\n"
    "    threadgroup float tg_sxx[16u * 20u];\n"
    "    threadgroup float tg_sxz[16u * 20u];\n"
    "    threadgroup float tg_syy[20u * 16u];\n"
    "    threadgroup float tg_syz[20u * 16u];\n"
    "    threadgroup float tg_sxy[20u * 20u];\n"
    "    uint lid = l_id.y * 16u + l_id.x;\n"
    "\n"
    "    for (uint z = z_base; z < z_end; z++) {\n"
    "        ulong zoff = (ulong)z * sz;\n"
    "        // Load 16x20 X-padded sxx (off +1) and sxz (off +2).\n"
    "        for (uint k = lid; k < 320u; k += 256u) {\n"
    "            uint r = k / 20u, c = k % 20u;\n"
    "            int yy = gy0 + (int)r;\n"
    "            int xx1 = gx0 + (int)c - 1;\n"
    "            int xx2 = gx0 + (int)c - 2;\n"
    "            tg_sxx[k] = (yy >= 0 && yy < (int)P.ny && xx1 >= 0 && xx1 < (int)P.nx)\n"
    "                            ? sxx[zoff + (ulong)yy * sy + (ulong)xx1] : 0.0f;\n"
    "            tg_sxz[k] = (yy >= 0 && yy < (int)P.ny && xx2 >= 0 && xx2 < (int)P.nx)\n"
    "                            ? sxz[zoff + (ulong)yy * sy + (ulong)xx2] : 0.0f;\n"
    "        }\n"
    "        // Load 20x16 Y-padded syy (off +1) and syz (off +2).\n"
    "        for (uint k = lid; k < 320u; k += 256u) {\n"
    "            uint r = k >> 4, c = k & 15u;\n"
    "            int xx = gx0 + (int)c;\n"
    "            int yy1 = gy0 + (int)r - 1;\n"
    "            int yy2 = gy0 + (int)r - 2;\n"
    "            tg_syy[k] = (xx >= 0 && xx < (int)P.nx && yy1 >= 0 && yy1 < (int)P.ny)\n"
    "                            ? syy[zoff + (ulong)yy1 * sy + (ulong)xx] : 0.0f;\n"
    "            tg_syz[k] = (xx >= 0 && xx < (int)P.nx && yy2 >= 0 && yy2 < (int)P.ny)\n"
    "                            ? syz[zoff + (ulong)yy2 * sy + (ulong)xx] : 0.0f;\n"
    "        }\n"
    "        // Load 20x20 XY-padded sxy (off +2, +2).\n"
    "        for (uint k = lid; k < 400u; k += 256u) {\n"
    "            uint r = k / 20u, c = k % 20u;\n"
    "            int yy = gy0 + (int)r - 2;\n"
    "            int xx = gx0 + (int)c - 2;\n"
    "            tg_sxy[k] = (xx >= 0 && xx < (int)P.nx && yy >= 0 && yy < (int)P.ny)\n"
    "                            ? sxy[zoff + (ulong)yy * sy + (ulong)xx] : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (in_xy) {\n"
    "            uint rx1 = l_id.y * 20u + (l_id.x + 1u);\n"
    "            uint rx2 = l_id.y * 20u + (l_id.x + 2u);\n"
    "            uint ry1 = (l_id.y + 1u) * 16u + l_id.x;\n"
    "            uint ry2 = (l_id.y + 2u) * 16u + l_id.x;\n"
    "            uint rxy = (l_id.y + 2u) * 20u + (l_id.x + 2u);\n"
    "\n"
    "            float dsxx_dx = (STAG4_D1 * (tg_sxx[rx1 + 1u] - tg_sxx[rx1]) +\n"
    "                             STAG4_D2 * (tg_sxx[rx1 + 2u] - tg_sxx[rx1 - 1u])) * P.inv_dx;\n"
    "            float dsxy_dx = (STAG4_D1 * (tg_sxy[rxy] - tg_sxy[rxy - 1u]) +\n"
    "                             STAG4_D2 * (tg_sxy[rxy + 1u] - tg_sxy[rxy - 2u])) * P.inv_dx;\n"
    "            float dsxz_dx = (STAG4_D1 * (tg_sxz[rx2] - tg_sxz[rx2 - 1u]) +\n"
    "                             STAG4_D2 * (tg_sxz[rx2 + 1u] - tg_sxz[rx2 - 2u])) * P.inv_dx;\n"
    "\n"
    "            float dsxy_dy = (STAG4_D1 * (tg_sxy[rxy] - tg_sxy[rxy - 20u]) +\n"
    "                             STAG4_D2 * (tg_sxy[rxy + 20u] - tg_sxy[rxy - 40u])) * P.inv_dy;\n"
    "            float dsyy_dy = (STAG4_D1 * (tg_syy[ry1 + 16u] - tg_syy[ry1]) +\n"
    "                             STAG4_D2 * (tg_syy[ry1 + 32u] - tg_syy[ry1 - 16u])) * P.inv_dy;\n"
    "            float dsyz_dy = (STAG4_D1 * (tg_syz[ry2] - tg_syz[ry2 - 16u]) +\n"
    "                             STAG4_D2 * (tg_syz[ry2 + 16u] - tg_syz[ry2 - 32u])) * P.inv_dy;\n"
    "\n"
    "            float ez_m1 = sxz_m1, ez_m2 = sxz_m2;\n"
    "            float yz_m1 = syz_m1, yz_m2 = syz_m2;\n"
    "            float zz_m1 = szz_m1;\n"
    "            if (fs_top && z == 0u) {\n"
    "                ez_m1 = -sxz_0; ez_m2 = -sxz_p1;\n"
    "                yz_m1 = -syz_0; yz_m2 = -syz_p1;\n"
    "                zz_m1 = (P.nz > 1u) ? -szz_p1 : 0.0f;\n"
    "            } else if (fs_top && z == 1u) {\n"
    "                ez_m2 = -sxz_m1;\n"
    "                yz_m2 = -syz_m1;\n"
    "            }\n"
    "            float dsxz_dz = (STAG4_D1 * (sxz_0 - ez_m1) +\n"
    "                             STAG4_D2 * (sxz_p1 - ez_m2)) * P.inv_dz;\n"
    "            float dsyz_dz = (STAG4_D1 * (syz_0 - yz_m1) +\n"
    "                             STAG4_D2 * (syz_p1 - yz_m2)) * P.inv_dz;\n"
    "            float dszz_dz = (STAG4_D1 * (szz_p1 - szz_0) +\n"
    "                             STAG4_D2 * (szz_p2 - zz_m1)) * P.inv_dz;\n"
    "\n"
    "            if (has_cpml) {\n"
    "                uint ux = (uint)gx, uy = (uint)gy;\n"
    "                if (P.pml_x > 0u && (ux < P.pml_x || ux >= P.nx - P.pml_x)) {\n"
    "                    uint px = P.pml_x; ulong w = (ulong)(2u * px);\n"
    "                    uint slot = (ux < px) ? ux : (px + (ux - (P.nx - px)));\n"
    "                    ulong off = ((ulong)z * P.ny + uy) * w + slot;\n"
    "                    device const float *bh = c1d + P.cx_off, *ch = bh + w;\n"
    "                    device const float *be = bh + 2ul * w, *ce = be + w;\n"
    "                    ulong o0 = P.x_off + off, o1 = o0 + P.x_plane, o2 = o1 + P.x_plane;\n"
    "                    cpml[o0] = bh[slot] * cpml[o0] + ch[slot] * dsxx_dx;\n"
    "                    cpml[o1] = be[slot] * cpml[o1] + ce[slot] * dsxy_dx;\n"
    "                    cpml[o2] = be[slot] * cpml[o2] + ce[slot] * dsxz_dx;\n"
    "                    dsxx_dx += cpml[o0]; dsxy_dx += cpml[o1]; dsxz_dx += cpml[o2];\n"
    "                }\n"
    "                if (P.pml_y > 0u && (uy < P.pml_y || uy >= P.ny - P.pml_y)) {\n"
    "                    uint py = P.pml_y; ulong h2 = (ulong)(2u * py);\n"
    "                    uint slot = (uy < py) ? uy : (py + (uy - (P.ny - py)));\n"
    "                    ulong off = ((ulong)z * h2 + slot) * sy + ux;\n"
    "                    device const float *bh = c1d + P.cy_off, *ch = bh + h2;\n"
    "                    device const float *be = bh + 2ul * h2, *ce = be + h2;\n"
    "                    ulong o0 = P.y_off + off, o1 = o0 + P.y_plane, o2 = o1 + P.y_plane;\n"
    "                    cpml[o0] = be[slot] * cpml[o0] + ce[slot] * dsxy_dy;\n"
    "                    cpml[o1] = bh[slot] * cpml[o1] + ch[slot] * dsyy_dy;\n"
    "                    cpml[o2] = be[slot] * cpml[o2] + ce[slot] * dsyz_dy;\n"
    "                    dsxy_dy += cpml[o0]; dsyy_dy += cpml[o1]; dsyz_dy += cpml[o2];\n"
    "                }\n"
    "                if (P.pml_z > 0u && ((!fs_top && z < P.pml_z) || z >= P.nz - P.pml_z)) {\n"
    "                    uint pz = P.pml_z; ulong d2 = (ulong)(2u * pz);\n"
    "                    uint slot = (z < pz) ? z : (pz + (z - (P.nz - pz)));\n"
    "                    ulong off = (ulong)slot * sz + xy;\n"
    "                    device const float *bh = c1d + P.cz_off, *ch = bh + d2;\n"
    "                    device const float *be = bh + 2ul * d2, *ce = be + d2;\n"
    "                    ulong o0 = P.z_off + off, o1 = o0 + P.z_plane, o2 = o1 + P.z_plane;\n"
    "                    cpml[o0] = be[slot] * cpml[o0] + ce[slot] * dsxz_dz;\n"
    "                    cpml[o1] = be[slot] * cpml[o1] + ce[slot] * dsyz_dz;\n"
    "                    cpml[o2] = bh[slot] * cpml[o2] + ch[slot] * dszz_dz;\n"
    "                    dsxz_dz += cpml[o0]; dsyz_dz += cpml[o1]; dszz_dz += cpml[o2];\n"
    "                }\n"
    "            }\n"
    "            ulong id = zoff + xy;\n"
    "            float b0 = buoy[id];\n"
    "            float bx = 0.5f * (b0 + (((uint)gx + 1u < P.nx) ? buoy[id + 1u] : b0));\n"
    "            float by = 0.5f * (b0 + (((uint)gy + 1u < P.ny) ? buoy[id + sy] : b0));\n"
    "            float bz = 0.5f * (b0 + ((z + 1u < P.nz) ? buoy[id + sz] : b0));\n"
    "            float nvx = fma(P.dt * bx, dsxx_dx + dsxy_dy + dsxz_dz, vx[id]);\n"
    "            float nvy = fma(P.dt * by, dsxy_dx + dsyy_dy + dsyz_dz, vy[id]);\n"
    "            float nvz = fma(P.dt * bz, dsxz_dx + dsyz_dy + dszz_dz, vz[id]);\n"
    "            vx[id] = nvx; vy[id] = nvy; vz[id] = nvz;\n"
    "            if (check_nf && (!isfinite(nvx) || !isfinite(nvy) || !isfinite(nvz))) {\n"
    "                atomic_fetch_or_explicit(&st->err, 1u, memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "        sxz_m2 = sxz_m1; sxz_m1 = sxz_0; sxz_0 = sxz_p1;\n"
    "        syz_m2 = syz_m1; syz_m1 = syz_0; syz_0 = syz_p1;\n"
    "        szz_m1 = szz_0;  szz_0  = szz_p1; szz_p1 = szz_p2;\n"
    "        if (in_xy) {\n"
    "            uint z2 = z + 2u, z3 = z + 3u;\n"
    "            sxz_p1 = (z2 < P.nz) ? sxz[(ulong)z2 * sz + xy] : 0.0f;\n"
    "            syz_p1 = (z2 < P.nz) ? syz[(ulong)z2 * sz + xy] : 0.0f;\n"
    "            szz_p2 = (z3 < P.nz) ? szz[(ulong)z3 * sz + xy] : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void geo_el_stress_25d(device const float *media [[buffer(0)]],\n"
    "                              device const float *vel [[buffer(1)]],\n"
    "                              device float *stress [[buffer(2)]],\n"
    "                              device float *cpml [[buffer(3)]],\n"
    "                              device const float *c1d [[buffer(4)]],\n"
    "                              device GeoState *st [[buffer(5)]],\n"
    "                              constant ElStepP &P [[buffer(6)]],\n"
    "                              uint3 tg_id [[threadgroup_position_in_grid]],\n"
    "                              uint3 l_id [[thread_position_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    uint z_base = tg_id.z << 3;\n"
    "    if (z_base >= P.nz) return;\n"
    "    uint z_end = min(z_base + 8u, P.nz);\n"
    "    int gx0 = (int)(tg_id.x << 4);\n"
    "    int gy0 = (int)(tg_id.y << 4);\n"
    "    int gx = gx0 + (int)l_id.x;\n"
    "    int gy = gy0 + (int)l_id.y;\n"
    "    bool in_xy = (gx < (int)P.nx && gy < (int)P.ny);\n"
    "    ulong sy = (ulong)P.nx;\n"
    "    ulong sz = (ulong)P.nx * P.ny;\n"
    "    ulong ncells = sz * P.nz;\n"
    "    device const float *lam = media;\n"
    "    device const float *mu = media + ncells;\n"
    "    device const float *vx = vel;\n"
    "    device const float *vy = vel + ncells;\n"
    "    device const float *vz = vel + 2ul * ncells;\n"
    "    device float *sxx = stress;\n"
    "    device float *syy = stress + ncells;\n"
    "    device float *szz = stress + 2ul * ncells;\n"
    "    device float *sxy = stress + 3ul * ncells;\n"
    "    device float *sxz = stress + 4ul * ncells;\n"
    "    device float *syz = stress + 5ul * ncells;\n"
    "    ulong xy = in_xy ? ((ulong)gy * sy + (ulong)gx) : 0ul;\n"
    "    bool has_cpml = (P.flags & 1u) != 0u;\n"
    "    bool fs_top = (P.flags & 2u) != 0u;\n"
    "    bool check_nf = (P.flags & 4u) != 0u;\n"
    "\n"
    "    float vx_m1 = 0.0f, vx_0 = 0.0f, vx_p1 = 0.0f, vx_p2 = 0.0f;\n"
    "    float vy_m1 = 0.0f, vy_0 = 0.0f, vy_p1 = 0.0f, vy_p2 = 0.0f;\n"
    "    float vz_m2 = 0.0f, vz_m1 = 0.0f, vz_0 = 0.0f, vz_p1 = 0.0f;\n"
    "    if (in_xy) {\n"
    "        int zb = (int)z_base;\n"
    "        vx_m1 = (zb >= 1) ? vx[(ulong)(zb - 1) * sz + xy] : 0.0f;\n"
    "        vx_0  = vx[(ulong)zb * sz + xy];\n"
    "        vx_p1 = (zb + 1 < (int)P.nz) ? vx[(ulong)(zb + 1) * sz + xy] : 0.0f;\n"
    "        vx_p2 = (zb + 2 < (int)P.nz) ? vx[(ulong)(zb + 2) * sz + xy] : 0.0f;\n"
    "        vy_m1 = (zb >= 1) ? vy[(ulong)(zb - 1) * sz + xy] : 0.0f;\n"
    "        vy_0  = vy[(ulong)zb * sz + xy];\n"
    "        vy_p1 = (zb + 1 < (int)P.nz) ? vy[(ulong)(zb + 1) * sz + xy] : 0.0f;\n"
    "        vy_p2 = (zb + 2 < (int)P.nz) ? vy[(ulong)(zb + 2) * sz + xy] : 0.0f;\n"
    "        vz_m2 = (zb >= 2) ? vz[(ulong)(zb - 2) * sz + xy] : 0.0f;\n"
    "        vz_m1 = (zb >= 1) ? vz[(ulong)(zb - 1) * sz + xy] : 0.0f;\n"
    "        vz_0  = vz[(ulong)zb * sz + xy];\n"
    "        vz_p1 = (zb + 1 < (int)P.nz) ? vz[(ulong)(zb + 1) * sz + xy] : 0.0f;\n"
    "    }\n"
    "\n"
    "    threadgroup float tg_vx[20u * 20u];\n"
    "    threadgroup float tg_vy[20u * 20u];\n"
    "    threadgroup float tg_vz[20u * 20u];\n"
    "    uint lid = l_id.y * 16u + l_id.x;\n"
    "\n"
    "    for (uint z = z_base; z < z_end; z++) {\n"
    "        ulong zoff = (ulong)z * sz;\n"
    "        for (uint k = lid; k < 400u; k += 256u) {\n"
    "            uint r = k / 20u, c = k % 20u;\n"
    "            int yy = gy0 + (int)r - 2;\n"
    "            int xx = gx0 + (int)c - 2;\n"
    "            if (xx >= 0 && xx < (int)P.nx && yy >= 0 && yy < (int)P.ny) {\n"
    "                ulong o = zoff + (ulong)yy * sy + (ulong)xx;\n"
    "                tg_vx[k] = vx[o]; tg_vy[k] = vy[o]; tg_vz[k] = vz[o];\n"
    "            } else {\n"
    "                tg_vx[k] = 0.0f; tg_vy[k] = 0.0f; tg_vz[k] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (in_xy) {\n"
    "            uint rc = (l_id.y + 2u) * 20u + (l_id.x + 2u);\n"
    "            float dvx_dx = (STAG4_D1 * (tg_vx[rc] - tg_vx[rc - 1u]) +\n"
    "                            STAG4_D2 * (tg_vx[rc + 1u] - tg_vx[rc - 2u])) * P.inv_dx;\n"
    "            float dvy_dx = (STAG4_D1 * (tg_vy[rc + 1u] - tg_vy[rc]) +\n"
    "                            STAG4_D2 * (tg_vy[rc + 2u] - tg_vy[rc - 1u])) * P.inv_dx;\n"
    "            float dvz_dx = (STAG4_D1 * (tg_vz[rc + 1u] - tg_vz[rc]) +\n"
    "                            STAG4_D2 * (tg_vz[rc + 2u] - tg_vz[rc - 1u])) * P.inv_dx;\n"
    "\n"
    "            float dvx_dy = (STAG4_D1 * (tg_vx[rc + 20u] - tg_vx[rc]) +\n"
    "                            STAG4_D2 * (tg_vx[rc + 40u] - tg_vx[rc - 20u])) * P.inv_dy;\n"
    "            float dvy_dy = (STAG4_D1 * (tg_vy[rc] - tg_vy[rc - 20u]) +\n"
    "                            STAG4_D2 * (tg_vy[rc + 20u] - tg_vy[rc - 40u])) * P.inv_dy;\n"
    "            float dvz_dy = (STAG4_D1 * (tg_vz[rc + 20u] - tg_vz[rc]) +\n"
    "                            STAG4_D2 * (tg_vz[rc + 40u] - tg_vz[rc - 20u])) * P.inv_dy;\n"
    "\n"
    "            float dvx_dz = (STAG4_D1 * (vx_p1 - vx_0) +\n"
    "                            STAG4_D2 * (vx_p2 - vx_m1)) * P.inv_dz;\n"
    "            float dvy_dz = (STAG4_D1 * (vy_p1 - vy_0) +\n"
    "                            STAG4_D2 * (vy_p2 - vy_m1)) * P.inv_dz;\n"
    "            float dvz_dz = (STAG4_D1 * (vz_0 - vz_m1) +\n"
    "                            STAG4_D2 * (vz_p1 - vz_m2)) * P.inv_dz;\n"
    "\n"
    "            if (has_cpml) {\n"
    "                uint ux = (uint)gx, uy = (uint)gy;\n"
    "                if (P.pml_x > 0u && (ux < P.pml_x || ux >= P.nx - P.pml_x)) {\n"
    "                    uint px = P.pml_x; ulong w = (ulong)(2u * px);\n"
    "                    uint slot = (ux < px) ? ux : (px + (ux - (P.nx - px)));\n"
    "                    ulong off = ((ulong)z * P.ny + uy) * w + slot;\n"
    "                    device const float *bh = c1d + P.cx_off, *ch = bh + w;\n"
    "                    device const float *be = bh + 2ul * w, *ce = be + w;\n"
    "                    ulong o3 = P.x_off + 3ul * P.x_plane + off;\n"
    "                    ulong o4 = o3 + P.x_plane, o5 = o4 + P.x_plane;\n"
    "                    cpml[o3] = be[slot] * cpml[o3] + ce[slot] * dvx_dx;\n"
    "                    cpml[o4] = bh[slot] * cpml[o4] + ch[slot] * dvy_dx;\n"
    "                    cpml[o5] = bh[slot] * cpml[o5] + ch[slot] * dvz_dx;\n"
    "                    dvx_dx += cpml[o3]; dvy_dx += cpml[o4]; dvz_dx += cpml[o5];\n"
    "                }\n"
    "                if (P.pml_y > 0u && (uy < P.pml_y || uy >= P.ny - P.pml_y)) {\n"
    "                    uint py = P.pml_y; ulong h2 = (ulong)(2u * py);\n"
    "                    uint slot = (uy < py) ? uy : (py + (uy - (P.ny - py)));\n"
    "                    ulong off = ((ulong)z * h2 + slot) * sy + ux;\n"
    "                    device const float *bh = c1d + P.cy_off, *ch = bh + h2;\n"
    "                    device const float *be = bh + 2ul * h2, *ce = be + h2;\n"
    "                    ulong o3 = P.y_off + 3ul * P.y_plane + off;\n"
    "                    ulong o4 = o3 + P.y_plane, o5 = o4 + P.y_plane;\n"
    "                    cpml[o3] = bh[slot] * cpml[o3] + ch[slot] * dvx_dy;\n"
    "                    cpml[o4] = be[slot] * cpml[o4] + ce[slot] * dvy_dy;\n"
    "                    cpml[o5] = bh[slot] * cpml[o5] + ch[slot] * dvz_dy;\n"
    "                    dvx_dy += cpml[o3]; dvy_dy += cpml[o4]; dvz_dy += cpml[o5];\n"
    "                }\n"
    "                if (P.pml_z > 0u && ((!fs_top && z < P.pml_z) || z >= P.nz - P.pml_z)) {\n"
    "                    uint pz = P.pml_z; ulong d2 = (ulong)(2u * pz);\n"
    "                    uint slot = (z < pz) ? z : (pz + (z - (P.nz - pz)));\n"
    "                    ulong off = (ulong)slot * sz + xy;\n"
    "                    device const float *bh = c1d + P.cz_off, *ch = bh + d2;\n"
    "                    device const float *be = bh + 2ul * d2, *ce = be + d2;\n"
    "                    ulong o3 = P.z_off + 3ul * P.z_plane + off;\n"
    "                    ulong o4 = o3 + P.z_plane, o5 = o4 + P.z_plane;\n"
    "                    cpml[o3] = bh[slot] * cpml[o3] + ch[slot] * dvx_dz;\n"
    "                    cpml[o4] = bh[slot] * cpml[o4] + ch[slot] * dvy_dz;\n"
    "                    cpml[o5] = be[slot] * cpml[o5] + ce[slot] * dvz_dz;\n"
    "                    dvx_dz += cpml[o3]; dvy_dz += cpml[o4]; dvz_dz += cpml[o5];\n"
    "                }\n"
    "            }\n"
    "            ulong id = zoff + xy;\n"
    "            float l0 = lam[id], m0 = mu[id], l2m = l0 + 2.0f * m0;\n"
    "            float nsxx, nsyy, nszz;\n"
    "            if (fs_top && z == 0u) {\n"
    "                float cs = (l2m > 0.0f) ? (l0 / l2m) : 0.0f;\n"
    "                dvz_dz = -cs * (dvx_dx + dvy_dy);\n"
    "                nsxx = fma(P.dt, l2m * dvx_dx + l0 * (dvy_dy + dvz_dz), sxx[id]);\n"
    "                nsyy = fma(P.dt, l2m * dvy_dy + l0 * (dvx_dx + dvz_dz), syy[id]);\n"
    "                nszz = 0.0f;\n"
    "            } else {\n"
    "                nsxx = fma(P.dt, l2m * dvx_dx + l0 * (dvy_dy + dvz_dz), sxx[id]);\n"
    "                nsyy = fma(P.dt, l2m * dvy_dy + l0 * (dvx_dx + dvz_dz), syy[id]);\n"
    "                nszz = fma(P.dt, l2m * dvz_dz + l0 * (dvx_dx + dvy_dy), szz[id]);\n"
    "            }\n"
    "            uint xp = ((uint)gx + 1u < P.nx) ? ((uint)gx + 1u) : (uint)gx;\n"
    "            uint yp = ((uint)gy + 1u < P.ny) ? ((uint)gy + 1u) : (uint)gy;\n"
    "            uint zp = (z + 1u < P.nz) ? (z + 1u) : z;\n"
    "            float mx = mu[zoff + (ulong)gy * sy + xp];\n"
    "            float my = mu[zoff + (ulong)yp * sy + (uint)gx];\n"
    "            float mxy = mu[zoff + (ulong)yp * sy + xp];\n"
    "            float mz = mu[(ulong)zp * sz + (ulong)gy * sy + (uint)gx];\n"
    "            float mxz = mu[(ulong)zp * sz + (ulong)gy * sy + xp];\n"
    "            float myz = mu[(ulong)zp * sz + (ulong)yp * sy + (uint)gx];\n"
    "            float nsxy = fma(P.dt * harmonic4_safe(m0, mx, my, mxy),\n"
    "                             dvx_dy + dvy_dx, sxy[id]);\n"
    "            float nsxz = fma(P.dt * harmonic4_safe(m0, mx, mz, mxz),\n"
    "                             dvx_dz + dvz_dx, sxz[id]);\n"
    "            float nsyz = fma(P.dt * harmonic4_safe(m0, my, mz, myz),\n"
    "                             dvy_dz + dvz_dy, syz[id]);\n"
    "            sxx[id] = nsxx; syy[id] = nsyy; szz[id] = nszz;\n"
    "            sxy[id] = nsxy; sxz[id] = nsxz; syz[id] = nsyz;\n"
    "            if (check_nf && (!isfinite(nsxx) || !isfinite(nsyy) ||\n"
    "                             !isfinite(nszz) || !isfinite(nsxy) ||\n"
    "                             !isfinite(nsxz) || !isfinite(nsyz))) {\n"
    "                atomic_fetch_or_explicit(&st->err, 1u, memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "        vx_m1 = vx_0; vx_0 = vx_p1; vx_p1 = vx_p2;\n"
    "        vy_m1 = vy_0; vy_0 = vy_p1; vy_p1 = vy_p2;\n"
    "        vz_m2 = vz_m1; vz_m1 = vz_0; vz_0 = vz_p1;\n"
    "        if (in_xy) {\n"
    "            uint z2 = z + 2u, z3 = z + 3u;\n"
    "            vx_p2 = (z3 < P.nz) ? vx[(ulong)z3 * sz + xy] : 0.0f;\n"
    "            vy_p2 = (z3 < P.nz) ? vy[(ulong)z3 * sz + xy] : 0.0f;\n"
    "            vz_p1 = (z2 < P.nz) ? vz[(ulong)z2 * sz + xy] : 0.0f;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "}\n"
    "\n"
    "struct ElSrP {\n"
    "    uint nx, ny, nz, n_rec, n_steps, step;\n"
    "    uint src_kind, src_x, src_y, src_z, flags;\n"
    "    float src_scale;\n"
    "};\n"
    "\n"
    "kernel void geo_el_src_rec(device const float *media [[buffer(0)]],\n"
    "                           device float *vel [[buffer(1)]],\n"
    "                           device float *stress [[buffer(2)]],\n"
    "                           device const float *src_wav [[buffer(3)]],\n"
    "                           device const uint *rec_xyz [[buffer(4)]],\n"
    "                           device float *traces [[buffer(5)]],\n"
    "                           device GeoState *st [[buffer(6)]],\n"
    "                           constant ElSrP &P [[buffer(7)]],\n"
    "                           uint lid [[thread_index_in_threadgroup]],\n"
    "                           uint tgsz [[threads_per_threadgroup]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    ulong sy = (ulong)P.nx;\n"
    "    ulong sz = (ulong)P.nx * P.ny;\n"
    "    ulong ncells = sz * P.nz;\n"
    "    bool has_src = (P.flags & 1u) != 0u;\n"
    "    bool fs_top = (P.flags & 2u) != 0u;\n"
    "    bool is_stress = (P.flags & 4u) != 0u;\n"
    "    if (is_stress) {\n"
    "        if (has_src && P.src_kind == 0u && lid == 0u) {\n"
    "            ulong sid = (ulong)P.src_z * sz + (ulong)P.src_y * sy + P.src_x;\n"
    "            float m = P.src_scale * src_wav[P.step];\n"
    "            float n0 = stress[sid] + m;\n"
    "            float n1 = stress[ncells + sid] + m;\n"
    "            stress[sid] = n0;\n"
    "            stress[ncells + sid] = n1;\n"
    "            float n2 = 0.0f;\n"
    "            if (!(fs_top && P.src_z == 0u)) {\n"
    "                n2 = stress[2ul * ncells + sid] + m;\n"
    "                stress[2ul * ncells + sid] = n2;\n"
    "            }\n"
    "            if (!isfinite(n0) || !isfinite(n1) || !isfinite(n2)) {\n"
    "                atomic_fetch_or_explicit(&st->err, 1u, memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    if (has_src && P.src_kind != 0u && lid == 0u) {\n"
    "        ulong sid = (ulong)P.src_z * sz + (ulong)P.src_y * sy + P.src_x;\n"
    "        device const float *buoy = media + 2ul * ncells;\n"
    "        float b0 = buoy[sid];\n"
    "        float f = P.src_scale * src_wav[P.step];\n"
    "        float nv;\n"
    "        if (P.src_kind == 1u) {\n"
    "            float bx = 0.5f * (b0 + ((P.src_x + 1u < P.nx) ? buoy[sid + 1u] : b0));\n"
    "            nv = vel[sid] + bx * f;\n"
    "            vel[sid] = nv;\n"
    "        } else if (P.src_kind == 2u) {\n"
    "            float by = 0.5f * (b0 + ((P.src_y + 1u < P.ny) ? buoy[sid + sy] : b0));\n"
    "            nv = vel[ncells + sid] + by * f;\n"
    "            vel[ncells + sid] = nv;\n"
    "        } else {\n"
    "            float bz = 0.5f * (b0 + ((P.src_z + 1u < P.nz) ? buoy[sid + sz] : b0));\n"
    "            nv = vel[2ul * ncells + sid] + bz * f;\n"
    "            vel[2ul * ncells + sid] = nv;\n"
    "        }\n"
    "        if (!isfinite(nv)) {\n"
    "            atomic_fetch_or_explicit(&st->err, 1u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    if (P.n_rec > 0u) {\n"
    "        ulong tp = (ulong)P.n_rec * P.n_steps;\n"
    "        for (uint r = lid; r < P.n_rec; r += tgsz) {\n"
    "            ulong ri = (ulong)rec_xyz[3u * r + 2u] * sz +\n"
    "                       (ulong)rec_xyz[3u * r + 1u] * sy + rec_xyz[3u * r];\n"
    "            float v0 = vel[ri], v1 = vel[ncells + ri], v2 = vel[2ul * ncells + ri];\n"
    "            ulong ti = (ulong)r * P.n_steps + P.step;\n"
    "            traces[ti] = v0;\n"
    "            traces[tp + ti] = v1;\n"
    "            traces[2ul * tp + ti] = v2;\n"
    "            if (!isfinite(v0) || !isfinite(v1) || !isfinite(v2)) {\n"
    "                atomic_fetch_or_explicit(&st->err, 1u, memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---- Pillar 3: Single-CB Boundary-Reconstructed RTM ----\n"
    "struct RtmBndP {\n"
    "    uint nx, ny, nz, px, py, pz, nx_i, ny_i, nz_i, hx, hy, hz;\n"
    "    ulong x_off, y_off, z_off, step_off;\n"
    "    uint is_restore, pad0, pad1, pad2;\n"
    "};\n"
    "\n"
    "kernel void geo_rtm_bnd_io(device float *u [[buffer(0)]],\n"
    "                           device float *bnd [[buffer(1)]],\n"
    "                           device GeoState *st [[buffer(2)]],\n"
    "                           constant RtmBndP &P [[buffer(3)]],\n"
    "                           uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    ulong sy = (ulong)P.nx, sz = (ulong)P.nx * P.ny;\n"
    "    device float *bs = bnd + P.step_off;\n"
    "    uint face = gid.y;\n"
    "    ulong idx = (ulong)gid.x;\n"
    "    if (face == 0u && P.hx > 0u) {\n"
    "        ulong w = (ulong)(2u * P.hx);\n"
    "        ulong tot = w * (ulong)P.ny_i * P.nz_i;\n"
    "        if (idx >= tot) return;\n"
    "        uint s = (uint)(idx % w);\n"
    "        ulong yz = idx / w;\n"
    "        uint yi = (uint)(yz % P.ny_i);\n"
    "        uint zi = (uint)(yz / P.ny_i);\n"
    "        uint x = (s < P.hx) ? (P.px - P.hx + s) : (P.nx - P.px + (s - P.hx));\n"
    "        ulong uid = (ulong)(P.pz + zi) * sz + (ulong)(P.py + yi) * sy + x;\n"
    "        ulong bid = P.x_off + idx;\n"
    "        if (P.is_restore != 0u) u[uid] = bs[bid]; else bs[bid] = u[uid];\n"
    "    } else if (face == 1u && P.hy > 0u) {\n"
    "        ulong h2 = (ulong)(2u * P.hy);\n"
    "        ulong tot = (ulong)P.nx_i * h2 * P.nz_i;\n"
    "        if (idx >= tot) return;\n"
    "        uint xi = (uint)(idx % P.nx_i);\n"
    "        ulong sz_i = idx / P.nx_i;\n"
    "        uint s = (uint)(sz_i % h2);\n"
    "        uint zi = (uint)(sz_i / h2);\n"
    "        uint y = (s < P.hy) ? (P.py - P.hy + s) : (P.ny - P.py + (s - P.hy));\n"
    "        ulong uid = (ulong)(P.pz + zi) * sz + (ulong)y * sy + (P.px + xi);\n"
    "        ulong bid = P.y_off + idx;\n"
    "        if (P.is_restore != 0u) u[uid] = bs[bid]; else bs[bid] = u[uid];\n"
    "    } else if (face == 2u && P.hz > 0u) {\n"
    "        ulong plane = (ulong)P.nx_i * P.ny_i;\n"
    "        ulong tot = plane * (ulong)(2u * P.hz);\n"
    "        if (idx >= tot) return;\n"
    "        ulong xy = idx % plane;\n"
    "        uint s = (uint)(idx / plane);\n"
    "        uint xi = (uint)(xy % P.nx_i);\n"
    "        uint yi = (uint)(xy / P.nx_i);\n"
    "        uint z = (s < P.hz) ? (P.pz - P.hz + s) : (P.nz - P.pz + (s - P.hz));\n"
    "        ulong uid = (ulong)z * sz + (ulong)(P.py + yi) * sy + (P.px + xi);\n"
    "        ulong bid = P.z_off + idx;\n"
    "        if (P.is_restore != 0u) u[uid] = bs[bid]; else bs[bid] = u[uid];\n"
    "    }\n"
    "}\n"
    "\n"
    "struct RtmRecP { uint nx, ny, nz, n_rec, n_steps, step; float dt2; uint pad0; };\n"
    "kernel void geo_rtm_rec_inject(device const float *vp [[buffer(0)]],\n"
    "                               device atomic_uint *r_next [[buffer(1)]],\n"
    "                               device const uint *rec_xyz [[buffer(2)]],\n"
    "                               device const float *rec_data [[buffer(3)]],\n"
    "                               device GeoState *st [[buffer(4)]],\n"
    "                               constant RtmRecP &P [[buffer(5)]],\n"
    "                               uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    if (gid >= P.n_rec) return;\n"
    "    ulong sy = (ulong)P.nx, sz = (ulong)P.nx * P.ny;\n"
    "    ulong ri = (ulong)rec_xyz[3u * gid + 2u] * sz +\n"
    "               (ulong)rec_xyz[3u * gid + 1u] * sy + rec_xyz[3u * gid];\n"
    "    float v = vp[ri];\n"
    "    float add = (P.dt2 * v * v) * rec_data[(ulong)gid * P.n_steps + P.step];\n"
    "    atomic_add_f32(&r_next[ri], add);\n"
    "}\n"
    "\n"
    "struct RtmCorrP {\n"
    "    uint nx, ny, nz, px, py, pz, src_x, src_y, src_z, step, flags;\n"
    "    float inv_dx2, inv_dy2, inv_dz2, dt2, inv_dt2, src_scale;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "kernel void geo_rtm_corr_reconstruct(device const float *vp [[buffer(0)]],\n"
    "                                     device float *s_hi [[buffer(1)]],\n"
    "                                     device const float *s_mid [[buffer(2)]],\n"
    "                                     device const float *rec [[buffer(3)]],\n"
    "                                     device const float *src_wav [[buffer(4)]],\n"
    "                                     device float *img [[buffer(5)]],\n"
    "                                     device float *illum [[buffer(6)]],\n"
    "                                     device GeoState *st [[buffer(7)]],\n"
    "                                     constant RtmCorrP &P [[buffer(8)]],\n"
    "                                     uint3 gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    uint nx_i = P.nx - 2u * P.px;\n"
    "    uint ny_i = P.ny - 2u * P.py;\n"
    "    uint nz_i = P.nz - 2u * P.pz;\n"
    "    if (gid.x >= nx_i || gid.y >= ny_i || gid.z >= nz_i) return;\n"
    "    int x = (int)(P.px + gid.x);\n"
    "    int y = (int)(P.py + gid.y);\n"
    "    int z = (int)(P.pz + gid.z);\n"
    "    ulong sy = (ulong)P.nx, sz = (ulong)P.nx * P.ny;\n"
    "    ulong id = (ulong)z * sz + (ulong)y * sy + (ulong)x;\n"
    "    float sh = s_hi[id];\n"
    "    float sm = s_mid[id];\n"
    "    float rv = rec[id];\n"
    "    float sl = 0.0f;\n"
    "    bool do_rec = (P.flags & 1u) != 0u;\n"
    "    bool fwi = (P.flags & 2u) != 0u;\n"
    "    bool has_il = (P.flags & 4u) != 0u;\n"
    "    if (do_rec) {\n"
    "        ulong row = (ulong)z * sz + (ulong)y * sy;\n"
    "        float xm1 = (x >= 1) ? s_mid[row + (uint)(x - 1)] : 0.0f;\n"
    "        float xp1 = (x + 1 < (int)P.nx) ? s_mid[row + (uint)(x + 1)] : 0.0f;\n"
    "        float xm2 = (x >= 2) ? s_mid[row + (uint)(x - 2)] : 0.0f;\n"
    "        float xp2 = (x + 2 < (int)P.nx) ? s_mid[row + (uint)(x + 2)] : 0.0f;\n"
    "        float xm3 = (x >= 3) ? s_mid[row + (uint)(x - 3)] : 0.0f;\n"
    "        float xp3 = (x + 3 < (int)P.nx) ? s_mid[row + (uint)(x + 3)] : 0.0f;\n"
    "        float xm4 = (x >= 4) ? s_mid[row + (uint)(x - 4)] : 0.0f;\n"
    "        float xp4 = (x + 4 < (int)P.nx) ? s_mid[row + (uint)(x + 4)] : 0.0f;\n"
    "        float dxx = (FD8_C0 * sm + FD8_C1 * (xm1 + xp1) + FD8_C2 * (xm2 + xp2) +\n"
    "                     FD8_C3 * (xm3 + xp3) + FD8_C4 * (xm4 + xp4)) * P.inv_dx2;\n"
    "        ulong col = (ulong)z * sz + (ulong)x;\n"
    "        float ym1 = (y >= 1) ? s_mid[col + (ulong)(y - 1) * sy] : 0.0f;\n"
    "        float yp1 = (y + 1 < (int)P.ny) ? s_mid[col + (ulong)(y + 1) * sy] : 0.0f;\n"
    "        float ym2 = (y >= 2) ? s_mid[col + (ulong)(y - 2) * sy] : 0.0f;\n"
    "        float yp2 = (y + 2 < (int)P.ny) ? s_mid[col + (ulong)(y + 2) * sy] : 0.0f;\n"
    "        float ym3 = (y >= 3) ? s_mid[col + (ulong)(y - 3) * sy] : 0.0f;\n"
    "        float yp3 = (y + 3 < (int)P.ny) ? s_mid[col + (ulong)(y + 3) * sy] : 0.0f;\n"
    "        float ym4 = (y >= 4) ? s_mid[col + (ulong)(y - 4) * sy] : 0.0f;\n"
    "        float yp4 = (y + 4 < (int)P.ny) ? s_mid[col + (ulong)(y + 4) * sy] : 0.0f;\n"
    "        float dyy = (FD8_C0 * sm + FD8_C1 * (ym1 + yp1) + FD8_C2 * (ym2 + yp2) +\n"
    "                     FD8_C3 * (ym3 + yp3) + FD8_C4 * (ym4 + yp4)) * P.inv_dy2;\n"
    "        ulong xy = (ulong)y * sy + (ulong)x;\n"
    "        float zm1 = (z >= 1) ? s_mid[(ulong)(z - 1) * sz + xy] : 0.0f;\n"
    "        float zp1 = (z + 1 < (int)P.nz) ? s_mid[(ulong)(z + 1) * sz + xy] : 0.0f;\n"
    "        float zm2 = (z >= 2) ? s_mid[(ulong)(z - 2) * sz + xy] : 0.0f;\n"
    "        float zp2 = (z + 2 < (int)P.nz) ? s_mid[(ulong)(z + 2) * sz + xy] : 0.0f;\n"
    "        float zm3 = (z >= 3) ? s_mid[(ulong)(z - 3) * sz + xy] : 0.0f;\n"
    "        float zp3 = (z + 3 < (int)P.nz) ? s_mid[(ulong)(z + 3) * sz + xy] : 0.0f;\n"
    "        float zm4 = (z >= 4) ? s_mid[(ulong)(z - 4) * sz + xy] : 0.0f;\n"
    "        float zp4 = (z + 4 < (int)P.nz) ? s_mid[(ulong)(z + 4) * sz + xy] : 0.0f;\n"
    "        float dzz = (FD8_C0 * sm + FD8_C1 * (zm1 + zp1) + FD8_C2 * (zm2 + zp2) +\n"
    "                     FD8_C3 * (zm3 + zp3) + FD8_C4 * (zm4 + zp4)) * P.inv_dz2;\n"
    "        float v = vp[id];\n"
    "        sl = fma(P.dt2 * v * v, dxx + dyy + dzz, 2.0f * sm - sh);\n"
    "        if ((uint)x == P.src_x && (uint)y == P.src_y && (uint)z == P.src_z) {\n"
    "            sl += P.src_scale * src_wav[P.step];\n"
    "        }\n"
    "    }\n"
    "    if (fwi) {\n"
    "        float d2s = (sh - 2.0f * sm + sl) * P.inv_dt2;\n"
    "        img[id] -= d2s * rv;\n"
    "        if (has_il) illum[id] += d2s * d2s;\n"
    "    } else {\n"
    "        img[id] += sh * rv;\n"
    "        if (has_il) illum[id] += sh * sh;\n"
    "    }\n"
    "    if (do_rec) s_hi[id] = sl;\n"
    "}\n"
    "\n"
    "struct RtmNormP { uint nx, ny, nz, px, py, pz; float eps; uint unnorm; };\n"
    "kernel void geo_rtm_norm(device float *img [[buffer(0)]],\n"
    "                         device const float *illum [[buffer(1)]],\n"
    "                         device GeoState *st [[buffer(2)]],\n"
    "                         constant RtmNormP &P [[buffer(3)]],\n"
    "                         uint3 gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    if (gid.x >= P.nx || gid.y >= P.ny || gid.z >= P.nz) return;\n"
    "    ulong id = ((ulong)gid.z * P.ny + gid.y) * P.nx + gid.x;\n"
    "    float v = img[id];\n"
    "    bool check_il = (P.unnorm & 2u) != 0u;\n"
    "    if ((P.unnorm & 1u) == 0u && gid.x >= P.px && gid.x < P.nx - P.px &&\n"
    "        gid.y >= P.py && gid.y < P.ny - P.py && gid.z >= P.pz &&\n"
    "        gid.z < P.nz - P.pz) {\n"
    "        v = v / (illum[id] + P.eps);\n"
    "        img[id] = v;\n"
    "    }\n"
    "    if (!isfinite(v) || (check_il && !isfinite(illum[id]))) {\n"
    "        atomic_fetch_or_explicit(&st->err, 1u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---- Pillar 4: Single-CB 3D Brick-Active Block-FIM Eikonal ----\n"
    "struct EikP {\n"
    "    uint nx, ny, nz, nbx, nby, nbz, n_src, color, flags;\n"
    "    float dx, dy, dz, wx, wy, wz, tol;\n"
    "};\n"
    "\n"
    "static inline float eik_godunov(float ax, float ay, float az,\n"
    "                                float dx, float dy, float dz,\n"
    "                                float wx, float wy, float wz, float s) {\n"
    "    float a0 = ax, a1 = ay, a2 = az;\n"
    "    float h0 = dx, h1 = dy, h2 = dz;\n"
    "    float w0 = wx, w1 = wy, w2 = wz;\n"
    "    if (a0 > a1) { float t = a0; a0 = a1; a1 = t; t = h0; h0 = h1; h1 = t; t = w0; w0 = w1; w1 = t; }\n"
    "    if (a1 > a2) { float t = a1; a1 = a2; a2 = t; t = h1; h1 = h2; h2 = t; t = w1; w1 = w2; w2 = t; }\n"
    "    if (a0 > a1) { float t = a0; a0 = a1; a1 = t; t = h0; h0 = h1; h1 = t; t = w0; w0 = w1; w1 = t; }\n"
    "    if (a0 >= GEO_EIK_INF * 0.5f) return GEO_EIK_INF;\n"
    "    float tb = a0 + s * h0;\n"
    "    if (tb <= a1) return tb;\n"
    "    float d1 = a1 - a0;\n"
    "    float s2 = s * s;\n"
    "    float A2 = w0 + w1;\n"
    "    float disc2 = max(A2 * s2 - w0 * w1 * d1 * d1, 0.0f);\n"
    "    tb = a0 + (w1 * d1 + sqrt(disc2)) / A2;\n"
    "    if (tb <= a2) return tb;\n"
    "    float d2 = a2 - a0;\n"
    "    float d21 = d2 - d1;\n"
    "    float A3 = A2 + w2;\n"
    "    float B3 = w1 * d1 + w2 * d2;\n"
    "    float disc3 = max(A3 * s2 - w0 * w1 * d1 * d1 - w0 * w2 * d2 * d2 -\n"
    "                      w1 * w2 * d21 * d21, 0.0f);\n"
    "    return a0 + (B3 + sqrt(disc3)) / A3;\n"
    "}\n"
    "\n"
    "kernel void geo_eik_init_vol(device float *T [[buffer(0)]],\n"
    "                             device uchar *pinned [[buffer(1)]],\n"
    "                             device GeoState *st [[buffer(2)]],\n"
    "                             constant ulong &n [[buffer(3)]],\n"
    "                             uint gid [[thread_position_in_grid]],\n"
    "                             uint gsz [[threads_per_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    for (ulong i = (ulong)gid; i < n; i += (ulong)gsz) {\n"
    "        T[i] = GEO_EIK_INF;\n"
    "        pinned[i] = 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void geo_eik_init_src(device const float *slow [[buffer(0)]],\n"
    "                             device const uint *src_xyz [[buffer(1)]],\n"
    "                             device const float *src_t0 [[buffer(2)]],\n"
    "                             device atomic_uint *T_u32 [[buffer(3)]],\n"
    "                             device uchar *pinned [[buffer(4)]],\n"
    "                             device atomic_uint *brick_act [[buffer(5)]],\n"
    "                             device GeoState *st [[buffer(6)]],\n"
    "                             constant EikP &P [[buffer(7)]],\n"
    "                             uint gid [[thread_position_in_grid]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    if (gid >= P.n_src) return;\n"
    "    uint sx = src_xyz[3u * gid], sy_c = src_xyz[3u * gid + 1u],\n"
    "         sz_c = src_xyz[3u * gid + 2u];\n"
    "    float t0 = ((P.flags & 4u) != 0u) ? src_t0[gid] : 0.0f;\n"
    "    ulong sy = (ulong)P.nx, sz = (ulong)P.nx * P.ny;\n"
    "    ulong sid = (ulong)sz_c * sz + (ulong)sy_c * sy + sx;\n"
    "    atomic_min_nonneg_f32(&T_u32[sid], t0);\n"
    "    pinned[sid] = 1u;\n"
    "    uint bx = sx >> 3, by = sy_c >> 3, bz = sz_c >> 3;\n"
    "    uint b0 = (bz * P.nby + by) * P.nbx + bx;\n"
    "    atomic_store_explicit(&brick_act[b0], 1u, memory_order_relaxed);\n"
    "    if (bx > 0u) atomic_store_explicit(&brick_act[b0 - 1u], 1u, memory_order_relaxed);\n"
    "    if (bx + 1u < P.nbx) atomic_store_explicit(&brick_act[b0 + 1u], 1u, memory_order_relaxed);\n"
    "    if (by > 0u) atomic_store_explicit(&brick_act[b0 - P.nbx], 1u, memory_order_relaxed);\n"
    "    if (by + 1u < P.nby) atomic_store_explicit(&brick_act[b0 + P.nbx], 1u, memory_order_relaxed);\n"
    "    if (bz > 0u) atomic_store_explicit(&brick_act[b0 - P.nbx * P.nby], 1u, memory_order_relaxed);\n"
    "    if (bz + 1u < P.nbz) atomic_store_explicit(&brick_act[b0 + P.nbx * P.nby], 1u, memory_order_relaxed);\n"
    "    if ((P.flags & 1u) != 0u) {\n"
    "        float s_src = slow[sid];\n"
    "        int z0 = (sz_c > 0u) ? (int)sz_c - 1 : 0;\n"
    "        int z1 = (sz_c + 1u < P.nz) ? (int)sz_c + 1 : (int)sz_c;\n"
    "        int y0 = (sy_c > 0u) ? (int)sy_c - 1 : 0;\n"
    "        int y1 = (sy_c + 1u < P.ny) ? (int)sy_c + 1 : (int)sy_c;\n"
    "        int x0 = (sx > 0u) ? (int)sx - 1 : 0;\n"
    "        int x1 = (sx + 1u < P.nx) ? (int)sx + 1 : (int)sx;\n"
    "        for (int z = z0; z <= z1; z++) {\n"
    "            float dzv = (float)(z - (int)sz_c) * P.dz;\n"
    "            for (int y = y0; y <= y1; y++) {\n"
    "                float dyv = (float)(y - (int)sy_c) * P.dy;\n"
    "                for (int x = x0; x <= x1; x++) {\n"
    "                    if (x == (int)sx && y == (int)sy_c && z == (int)sz_c) continue;\n"
    "                    float dxv = (float)(x - (int)sx) * P.dx;\n"
    "                    float r = sqrt(dxv * dxv + dyv * dyv + dzv * dzv);\n"
    "                    ulong nid = (ulong)z * sz + (ulong)y * sy + (ulong)x;\n"
    "                    float tn = t0 + r * 0.5f * (s_src + slow[nid]);\n"
    "                    atomic_min_nonneg_f32(&T_u32[nid], tn);\n"
    "                    pinned[nid] = 1u;\n"
    "                    uint nbx_i = (uint)x >> 3, nby_i = (uint)y >> 3, nbz_i = (uint)z >> 3;\n"
    "                    uint nb0 = (nbz_i * P.nby + nby_i) * P.nbx + nbx_i;\n"
    "                    atomic_store_explicit(&brick_act[nb0], 1u, memory_order_relaxed);\n"
    "                    if (nbx_i > 0u) atomic_store_explicit(&brick_act[nb0 - 1u], 1u, memory_order_relaxed);\n"
    "                    if (nbx_i + 1u < P.nbx) atomic_store_explicit(&brick_act[nb0 + 1u], 1u, memory_order_relaxed);\n"
    "                    if (nby_i > 0u) atomic_store_explicit(&brick_act[nb0 - P.nbx], 1u, memory_order_relaxed);\n"
    "                    if (nby_i + 1u < P.nby) atomic_store_explicit(&brick_act[nb0 + P.nbx], 1u, memory_order_relaxed);\n"
    "                    if (nbz_i > 0u) atomic_store_explicit(&brick_act[nb0 - P.nbx * P.nby], 1u, memory_order_relaxed);\n"
    "                    if (nbz_i + 1u < P.nbz) atomic_store_explicit(&brick_act[nb0 + P.nbx * P.nby], 1u, memory_order_relaxed);\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void geo_eik_arm(device GeoState *st [[buffer(0)]],\n"
    "                        device uint *ind_args [[buffer(1)]],\n"
    "                        constant EikP &P [[buffer(2)]],\n"
    "                        uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) {\n"
    "        st->converged = 2u;\n"
    "        ind_args[0] = 0u; ind_args[1] = 0u; ind_args[2] = 0u;\n"
    "    } else {\n"
    "        st->converged = 0u;\n"
    "        st->iters = 0u;\n"
    "        ind_args[0] = (P.nbx + 1u) >> 1;\n"
    "        ind_args[1] = P.nby;\n"
    "        ind_args[2] = P.nbz;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void geo_eik_brick_pass(device const float *slow [[buffer(0)]],\n"
    "                               device float *T [[buffer(1)]],\n"
    "                               device const uchar *pinned [[buffer(2)]],\n"
    "                               device atomic_uint *brick_act [[buffer(3)]],\n"
    "                               device GeoState *st [[buffer(4)]],\n"
    "                               constant EikP &P [[buffer(5)]],\n"
    "                               uint3 tg_id [[threadgroup_position_in_grid]],\n"
    "                               uint3 l_id [[thread_position_in_threadgroup]],\n"
    "                               uint lid [[thread_index_in_threadgroup]],\n"
    "                               uint sg_id [[simdgroup_index_in_threadgroup]],\n"
    "                               uint sg_idx [[thread_index_in_simdgroup]]) {\n"
    "    if (st->converged != 0u ||\n"
    "        atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    uint by = tg_id.y, bz = tg_id.z;\n"
    "    uint bx = (tg_id.x << 1) + ((by + bz + P.color) & 1u);\n"
    "    if (bx >= P.nbx || by >= P.nby || bz >= P.nbz) return;\n"
    "    uint b_idx = (bz * P.nby + by) * P.nbx + bx;\n"
    "    threadgroup uint tg_act;\n"
    "    if (lid == 0u) {\n"
    "        tg_act = atomic_load_explicit(&brick_act[b_idx], memory_order_relaxed);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_act == 0u) return;\n"
    "\n"
    "    ulong sy = (ulong)P.nx, sz = (ulong)P.nx * P.ny;\n"
    "    int x0 = (int)(bx << 3), y0 = (int)(by << 3), z0 = (int)(bz << 3);\n"
    "    threadgroup float tg_T[1000];\n"
    "    threadgroup float tg_s[512];\n"
    "    threadgroup uchar tg_p[512];\n"
    "    for (uint k = lid; k < 1000u; k += 256u) {\n"
    "        uint lz = k / 100u;\n"
    "        uint rem = k - lz * 100u;\n"
    "        uint ly = rem / 10u;\n"
    "        uint lx = rem - ly * 10u;\n"
    "        int gx = x0 + (int)lx - 1, gy = y0 + (int)ly - 1, gz = z0 + (int)lz - 1;\n"
    "        tg_T[k] = (gx >= 0 && gx < (int)P.nx && gy >= 0 && gy < (int)P.ny &&\n"
    "                   gz >= 0 && gz < (int)P.nz)\n"
    "                      ? T[(ulong)gz * sz + (ulong)gy * sy + (ulong)gx]\n"
    "                      : GEO_EIK_INF;\n"
    "    }\n"
    "    for (uint k = lid; k < 512u; k += 256u) {\n"
    "        uint lx = k & 7u, ly = (k >> 3) & 7u, lz = k >> 6;\n"
    "        int gx = x0 + (int)lx, gy = y0 + (int)ly, gz = z0 + (int)lz;\n"
    "        if (gx < (int)P.nx && gy < (int)P.ny && gz < (int)P.nz) {\n"
    "            ulong id = (ulong)gz * sz + (ulong)gy * sy + (ulong)gx;\n"
    "            tg_s[k] = slow[id]; tg_p[k] = pinned[id];\n"
    "        } else {\n"
    "            tg_s[k] = 1.0f; tg_p[k] = 1u;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    // Each thread owns one RED cell (za) and one BLACK cell (zb) -> 100% SIMD.\n"
    "    uint lx = l_id.x, ly = l_id.y, lt = l_id.z;\n"
    "    uint par = (lx + ly) & 1u;\n"
    "    uint za = (lt << 1) + par;\n"
    "    uint zb = (lt << 1) + (1u - par);\n"
    "    uint ia_t = (za + 1u) * 100u + (ly + 1u) * 10u + (lx + 1u);\n"
    "    uint ib_t = (zb + 1u) * 100u + (ly + 1u) * 10u + (lx + 1u);\n"
    "    uint ia_s = (za << 6) | (ly << 3) | lx;\n"
    "    uint ib_s = (zb << 6) | (ly << 3) | lx;\n"
    "    float init_a = tg_T[ia_t], init_b = tg_T[ib_t];\n"
    "    float sa = tg_s[ia_s], sb = tg_s[ib_s];\n"
    "    bool pa = (tg_p[ia_s] != 0u), pb = (tg_p[ib_s] != 0u);\n"
    "    float last_d = 0.0f;\n"
    "\n"
    "    for (uint sw = 0u; sw < 12u; sw++) {\n"
    "        if (!pa) {\n"
    "            float ax = min(tg_T[ia_t - 1u], tg_T[ia_t + 1u]);\n"
    "            float ay = min(tg_T[ia_t - 10u], tg_T[ia_t + 10u]);\n"
    "            float az = min(tg_T[ia_t - 100u], tg_T[ia_t + 100u]);\n"
    "            float tn = eik_godunov(ax, ay, az, P.dx, P.dy, P.dz, P.wx, P.wy, P.wz, sa);\n"
    "            float to = tg_T[ia_t];\n"
    "            if (tn < to) {\n"
    "                tg_T[ia_t] = tn;\n"
    "                if (sw == 11u) {\n"
    "                    float df = (to < GEO_EIK_INF * 0.5f) ? (to - tn) : GEO_EIK_INF;\n"
    "                    if (df > last_d) last_d = df;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (!pb) {\n"
    "            float ax = min(tg_T[ib_t - 1u], tg_T[ib_t + 1u]);\n"
    "            float ay = min(tg_T[ib_t - 10u], tg_T[ib_t + 10u]);\n"
    "            float az = min(tg_T[ib_t - 100u], tg_T[ib_t + 100u]);\n"
    "            float tn = eik_godunov(ax, ay, az, P.dx, P.dy, P.dz, P.wx, P.wy, P.wz, sb);\n"
    "            float to = tg_T[ib_t];\n"
    "            if (tn < to) {\n"
    "                tg_T[ib_t] = tn;\n"
    "                if (sw == 11u) {\n"
    "                    float df = (to < GEO_EIK_INF * 0.5f) ? (to - tn) : GEO_EIK_INF;\n"
    "                    if (df > last_d) last_d = df;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    float fin_a = tg_T[ia_t], fin_b = tg_T[ib_t];\n"
    "    float da = (!pa && fin_a < init_a)\n"
    "                   ? ((init_a < GEO_EIK_INF * 0.5f) ? (init_a - fin_a) : GEO_EIK_INF)\n"
    "                   : 0.0f;\n"
    "    float db = (!pb && fin_b < init_b)\n"
    "                   ? ((init_b < GEO_EIK_INF * 0.5f) ? (init_b - fin_b) : GEO_EIK_INF)\n"
    "                   : 0.0f;\n"
    "    float tot_d = max(da, db);\n"
    "    tot_d = simd_max(tot_d);\n"
    "    last_d = simd_max(last_d);\n"
    "    threadgroup float tg_td[8], tg_ld[8];\n"
    "    if (lid < 8u) { tg_td[lid] = 0.0f; tg_ld[lid] = 0.0f; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg_idx == 0u) { tg_td[sg_id] = tot_d; tg_ld[sg_id] = last_d; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup uint tg_write;\n"
    "    if (lid == 0u) {\n"
    "        float btd = 0.0f, bld = 0.0f;\n"
    "        for (uint k = 0u; k < 8u; k++) {\n"
    "            btd = max(btd, tg_td[k]);\n"
    "            bld = max(bld, tg_ld[k]);\n"
    "        }\n"
    "        tg_write = (btd > 0.0f) ? 1u : 0u;\n"
    "        if (btd > P.tol) {\n"
    "            atomic_store_explicit(&brick_act[b_idx], (bld > P.tol) ? 1u : 0u,\n"
    "                                  memory_order_relaxed);\n"
    "            if (bx > 0u) atomic_store_explicit(&brick_act[b_idx - 1u], 1u, memory_order_relaxed);\n"
    "            if (bx + 1u < P.nbx) atomic_store_explicit(&brick_act[b_idx + 1u], 1u, memory_order_relaxed);\n"
    "            if (by > 0u) atomic_store_explicit(&brick_act[b_idx - P.nbx], 1u, memory_order_relaxed);\n"
    "            if (by + 1u < P.nby) atomic_store_explicit(&brick_act[b_idx + P.nbx], 1u, memory_order_relaxed);\n"
    "            if (bz > 0u) atomic_store_explicit(&brick_act[b_idx - P.nbx * P.nby], 1u, memory_order_relaxed);\n"
    "            if (bz + 1u < P.nbz) atomic_store_explicit(&brick_act[b_idx + P.nbx * P.nby], 1u, memory_order_relaxed);\n"
    "            atomic_store_explicit(&st->any_active, 1u, memory_order_relaxed);\n"
    "            atomic_max_nonneg_f32(&st->delta_bits, btd);\n"
    "        } else {\n"
    "            atomic_store_explicit(&brick_act[b_idx], 0u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tg_write != 0u) {\n"
    "        int gx = x0 + (int)lx, gy = y0 + (int)ly;\n"
    "        if (!pa && fin_a < init_a) {\n"
    "            T[(ulong)(z0 + (int)za) * sz + (ulong)gy * sy + (ulong)gx] = fin_a;\n"
    "        }\n"
    "        if (!pb && fin_b < init_b) {\n"
    "            T[(ulong)(z0 + (int)zb) * sz + (ulong)gy * sy + (ulong)gx] = fin_b;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void geo_eik_check(device GeoState *st [[buffer(0)]],\n"
    "                          device uint *ind_args [[buffer(1)]],\n"
    "                          constant EikP &P [[buffer(2)]],\n"
    "                          uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    if (st->converged != 0u ||\n"
    "        atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    uint act = atomic_exchange_explicit(&st->any_active, 0u, memory_order_relaxed);\n"
    "    st->iters += 1u;\n"
    "    if (act == 0u) {\n"
    "        st->converged = 1u;\n"
    "        ind_args[0] = 0u; ind_args[1] = 0u; ind_args[2] = 0u;\n"
    "    } else if ((P.flags & 2u) == 0u) {\n"
    "        atomic_store_explicit(&st->delta_bits, 0u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---- Pillar 5: 3D Kirchhoff Pre-Stack Depth Migration ----\n"
    "struct KirchP {\n"
    "    uint nx, ny, nz, z_start, z_end;\n"
    "    uint n_traces, n_samples, n_tt_tables;\n"
    "    uint tt_mode, interp, flags, has_vrms;\n"
    "    float ox, oy, oz, dx, dy, dz;\n"
    "    float t0, inv_dt, v_const, r_min;\n"
    "    float ap_max, ap_max2, ap_tap, ap_tap2, inv_ap_span;\n"
    "    uint pad0;\n"
    "};\n"
    "\n"
    "kernel void geo_kirch_zrange(device const float *traces [[buffer(0)]],\n"
    "                             device const float *src_pos [[buffer(1)]],\n"
    "                             device const float *rec_pos [[buffer(2)]],\n"
    "                             device const float *v_rms [[buffer(3)]],\n"
    "                             device const float *tt_tables [[buffer(4)]],\n"
    "                             device const uint *trace_tt_idx [[buffer(5)]],\n"
    "                             device float *image_out [[buffer(6)]],\n"
    "                             device GeoState *st [[buffer(7)]],\n"
    "                             constant KirchP &P [[buffer(8)]],\n"
    "                             uint3 gid [[thread_position_in_grid]],\n"
    "                             uint lid [[thread_index_in_threadgroup]]) {\n"
    "    if (atomic_load_explicit(&st->err, memory_order_relaxed) != 0u) return;\n"
    "    uint x = gid.x, y = gid.y, z = P.z_start + gid.z;\n"
    "    bool active = (x < P.nx && y < P.ny && z < P.z_end);\n"
    "    ulong sy = (ulong)P.nx, sz = (ulong)P.nx * P.ny, ncells = sz * P.nz;\n"
    "    ulong id = active ? ((ulong)z * sz + (ulong)y * sy + x) : 0ul;\n"
    "    float px = P.ox + (float)x * P.dx;\n"
    "    float py = P.oy + (float)y * P.dy;\n"
    "    float pz = P.oz + (float)z * P.dz;\n"
    "    bool use_tables = (P.tt_mode == 1u);\n"
    "    bool no_w = (P.flags & 1u) != 0u;\n"
    "    float inv_v = 0.0f;\n"
    "    if (active && !use_tables) {\n"
    "        inv_v = (P.has_vrms != 0u) ? (1.0f / v_rms[id]) : (1.0f / P.v_const);\n"
    "    }\n"
    "    float u_max = (float)(P.n_samples - 1u);\n"
    "    float acc = 0.0f;\n"
    "\n"
    "    threadgroup float tg_src[64u * 3u];\n"
    "    threadgroup float tg_rec[64u * 3u];\n"
    "    threadgroup uint tg_tti[64u * 2u];\n"
    "\n"
    "    for (uint tb = 0u; tb < P.n_traces; tb += 64u) {\n"
    "        uint tn = min(64u, P.n_traces - tb);\n"
    "        if (lid < tn * 3u) {\n"
    "            tg_src[lid] = src_pos[(ulong)tb * 3ul + lid];\n"
    "            tg_rec[lid] = rec_pos[(ulong)tb * 3ul + lid];\n"
    "        }\n"
    "        if (use_tables && lid < tn * 2u) {\n"
    "            tg_tti[lid] = trace_tt_idx[(ulong)tb * 2ul + lid];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (active) {\n"
    "            for (uint j = 0u; j < tn; j++) {\n"
    "                float sx = tg_src[3u * j], sy_p = tg_src[3u * j + 1u], sz_p = tg_src[3u * j + 2u];\n"
    "                float rx = tg_rec[3u * j], ry = tg_rec[3u * j + 1u], rz = tg_rec[3u * j + 2u];\n"
    "                float taper = 1.0f;\n"
    "                if (P.ap_max > 0.0f) {\n"
    "                    float dmx = px - 0.5f * (sx + rx);\n"
    "                    float dmy = py - 0.5f * (sy_p + ry);\n"
    "                    float h2 = dmx * dmx + dmy * dmy;\n"
    "                    if (!(h2 < P.ap_max2)) continue;\n"
    "                    if (h2 > P.ap_tap2) {\n"
    "                        float hm = sqrt(h2);\n"
    "                        taper = 0.5f * (1.0f + cos((hm - P.ap_tap) * P.inv_ap_span));\n"
    "                    }\n"
    "                }\n"
    "                float dxs = px - sx, dys = py - sy_p, dzs = pz - sz_p;\n"
    "                float dxr = px - rx, dyr = py - ry, dzr = pz - rz;\n"
    "                float rs = sqrt(dxs * dxs + dys * dys + dzs * dzs);\n"
    "                float rr = sqrt(dxr * dxr + dyr * dyr + dzr * dzr);\n"
    "                float t_tot;\n"
    "                if (use_tables) {\n"
    "                    ulong si = (ulong)tg_tti[2u * j];\n"
    "                    ulong ri = (ulong)tg_tti[2u * j + 1u];\n"
    "                    t_tot = tt_tables[si * ncells + id] + tt_tables[ri * ncells + id];\n"
    "                } else {\n"
    "                    t_tot = (rs + rr) * inv_v;\n"
    "                }\n"
    "                float u = (t_tot - P.t0) * P.inv_dt;\n"
    "                if (!(u >= 0.0f && u <= u_max)) continue;\n"
    "                float w = taper;\n"
    "                if (!no_w) {\n"
    "                    float rsc = max(rs, P.r_min), rrc = max(rr, P.r_min);\n"
    "                    float obliq = 0.5f * (max(dzs, 0.0f) / rsc + max(dzr, 0.0f) / rrc);\n"
    "                    w = taper * obliq / (rsc * rrc);\n"
    "                }\n"
    "                uint k = (uint)floor(u);\n"
    "                if (k >= P.n_samples - 1u) k = P.n_samples - 2u;\n"
    "                float f = u - (float)k;\n"
    "                device const float *tr = traces + (ulong)(tb + j) * P.n_samples;\n"
    "                float val;\n"
    "                if (P.interp == 0u) {\n"
    "                    val = fma(f, tr[k + 1u], (1.0f - f) * tr[k]);\n"
    "                } else {\n"
    "                    uint km1 = (k > 0u) ? (k - 1u) : 0u;\n"
    "                    uint kp1 = k + 1u;\n"
    "                    uint kp2 = (k + 2u < P.n_samples) ? (k + 2u) : (P.n_samples - 1u);\n"
    "                    float f2 = f * f, f3 = f2 * f;\n"
    "                    float w0 = -0.5f * f + f2 - 0.5f * f3;\n"
    "                    float w1 = 1.0f - 2.5f * f2 + 1.5f * f3;\n"
    "                    float w2 = 0.5f * f + 2.0f * f2 - 1.5f * f3;\n"
    "                    float w3 = -0.5f * f2 + 0.5f * f3;\n"
    "                    val = w0 * tr[km1] + w1 * tr[k] + w2 * tr[kp1] + w3 * tr[kp2];\n"
    "                }\n"
    "                acc = fma(w, val, acc);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (active) {\n"
    "        image_out[id] = acc;\n"
    "        if (!isfinite(acc)) {\n"
    "            atomic_fetch_or_explicit(&st->err, 1u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// Host helpers, overlap/range checks, and cache-line math
// ---------------------------------------------------------------------------

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_geo_mode m)
{
    return m >= BM_GEO_AUTO && m <= BM_GEO_HETERO;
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

typedef struct mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} mtl_range;

static inline int mtl_ranges_overlap(mtl_range a, mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const mtl_range *outs, size_t n_outs,
                              const mtl_range *ins, size_t n_ins)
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
                                     NSUInteger want)
{
    if (pso == nil || pso.maxTotalThreadsPerThreadgroup < want) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static inline bm_status err_to_status(uint32_t e)
{
    if ((e & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((e & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline bm_status merge_status(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    if (a != BM_OK) return a;
    return b;
}

static inline float state_f32(uint32_t bits)
{
    float v = 0.0f;
    memcpy(&v, &bits, sizeof v);
    return v;
}

static inline uint64_t f32_bits(float v)
{
    uint32_t b = 0u;
    memcpy(&b, &v, sizeof b);
    return b;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0ull ? 1ull : a;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return 1ull;
    uint64_t g = gcd_u64(a, b);
    uint64_t q = a / g;
    if (b > UINT64_MAX / q) return UINT64_MAX;
    return q * b;
}

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t r = stride_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t mix_key(uint64_t h, uint64_t v)
{
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

static uint64_t finish_key(uint64_t h)
{
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

// ---------------------------------------------------------------------------
// Per-device pipeline cache (ARC-safe cleanup on every error/race path)
// ---------------------------------------------------------------------------

typedef struct geo_gpu_cache {
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> init_state;
    id<MTLComputePipelineState> zero_f32;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> swap_f32;
    id<MTLComputePipelineState> val_f32;
    id<MTLComputePipelineState> val_xyz;
    id<MTLComputePipelineState> val_tti;
    id<MTLComputePipelineState> val_media;
    id<MTLComputePipelineState> scan_max;
    id<MTLComputePipelineState> set_l2_scale;
    id<MTLComputePipelineState> scan_l2;
    id<MTLComputePipelineState> write_summary;
    id<MTLComputePipelineState> ac_cpml_psi;
    id<MTLComputePipelineState> ac_step_25d;
    id<MTLComputePipelineState> ac_src_rec;
    id<MTLComputePipelineState> el_vel_25d;
    id<MTLComputePipelineState> el_stress_25d;
    id<MTLComputePipelineState> el_src_rec;
    id<MTLComputePipelineState> rtm_bnd_io;
    id<MTLComputePipelineState> rtm_rec_inject;
    id<MTLComputePipelineState> rtm_corr_rec;
    id<MTLComputePipelineState> rtm_norm;
    id<MTLComputePipelineState> eik_init_vol;
    id<MTLComputePipelineState> eik_init_src;
    id<MTLComputePipelineState> eik_arm;
    id<MTLComputePipelineState> eik_brick_pass;
    id<MTLComputePipelineState> eik_check;
    id<MTLComputePipelineState> kirch_zrange;
} geo_gpu_cache;

static pthread_mutex_t g_geo_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static geo_gpu_cache *g_geo_caches[8];
static size_t g_geo_cache_count = 0u;

static void free_geo_cache(geo_gpu_cache *c)
{
    if (c == NULL) return;
    c->lib = nil;
    c->ro_dummy = nil;
    c->init_state = nil;
    c->zero_f32 = nil;
    c->zero_u32 = nil;
    c->swap_f32 = nil;
    c->val_f32 = nil;
    c->val_xyz = nil;
    c->val_tti = nil;
    c->val_media = nil;
    c->scan_max = nil;
    c->set_l2_scale = nil;
    c->scan_l2 = nil;
    c->write_summary = nil;
    c->ac_cpml_psi = nil;
    c->ac_step_25d = nil;
    c->ac_src_rec = nil;
    c->el_vel_25d = nil;
    c->el_stress_25d = nil;
    c->el_src_rec = nil;
    c->rtm_bnd_io = nil;
    c->rtm_rec_inject = nil;
    c->rtm_corr_rec = nil;
    c->rtm_norm = nil;
    c->eik_init_vol = nil;
    c->eik_init_src = nil;
    c->eik_arm = nil;
    c->eik_brick_pass = nil;
    c->eik_check = nil;
    c->kirch_zrange = nil;
    free(c);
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

static geo_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                         size_t msz)
{
    pthread_mutex_lock(&g_geo_cache_lock);
    for (size_t i = 0u; i < g_geo_cache_count; i++) {
        if (g_geo_caches[i] != NULL && g_geo_caches[i]->dev == dev) {
            geo_gpu_cache *hit = g_geo_caches[i];
            pthread_mutex_unlock(&g_geo_cache_lock);
            return hit;
        }
    }
    pthread_mutex_unlock(&g_geo_cache_lock);

    NSString *src = [NSString stringWithFormat:@"%s%s", k_geo_msl_part1,
                                               k_geo_msl_part2];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        return NULL;
    }
    geo_gpu_cache *c = (geo_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for geo GPU cache");
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    c->ro_dummy = [dev newBufferWithLength:64u
                                   options:MTLResourceStorageModeShared];
    if (c->ro_dummy == nil) {
        free_geo_cache(c);
        set_msg(msg, msz, "failed to allocate geo dummy buffer");
        return NULL;
    }
    memset(c->ro_dummy.contents, 0, 64u);
    c->init_state = make_pso(dev, lib, @"geo_init_state", msg, msz);
    c->zero_f32 = make_pso(dev, lib, @"geo_zero_f32", msg, msz);
    c->zero_u32 = make_pso(dev, lib, @"geo_zero_u32", msg, msz);
    c->swap_f32 = make_pso(dev, lib, @"geo_swap_f32", msg, msz);
    c->val_f32 = make_pso(dev, lib, @"geo_val_f32", msg, msz);
    c->val_xyz = make_pso(dev, lib, @"geo_val_xyz", msg, msz);
    c->val_tti = make_pso(dev, lib, @"geo_val_tti", msg, msz);
    c->val_media = make_pso(dev, lib, @"geo_val_media", msg, msz);
    c->scan_max = make_pso(dev, lib, @"geo_scan_max", msg, msz);
    c->set_l2_scale = make_pso(dev, lib, @"geo_set_l2_scale", msg, msz);
    c->scan_l2 = make_pso(dev, lib, @"geo_scan_l2", msg, msz);
    c->write_summary = make_pso(dev, lib, @"geo_write_summary", msg, msz);
    c->ac_cpml_psi = make_pso(dev, lib, @"geo_ac_cpml_psi", msg, msz);
    c->ac_step_25d = make_pso(dev, lib, @"geo_ac_step_25d", msg, msz);
    c->ac_src_rec = make_pso(dev, lib, @"geo_ac_src_rec", msg, msz);
    c->el_vel_25d = make_pso(dev, lib, @"geo_el_vel_25d", msg, msz);
    c->el_stress_25d = make_pso(dev, lib, @"geo_el_stress_25d", msg, msz);
    c->el_src_rec = make_pso(dev, lib, @"geo_el_src_rec", msg, msz);
    c->rtm_bnd_io = make_pso(dev, lib, @"geo_rtm_bnd_io", msg, msz);
    c->rtm_rec_inject = make_pso(dev, lib, @"geo_rtm_rec_inject", msg, msz);
    c->rtm_corr_rec = make_pso(dev, lib, @"geo_rtm_corr_reconstruct", msg, msz);
    c->rtm_norm = make_pso(dev, lib, @"geo_rtm_norm", msg, msz);
    c->eik_init_vol = make_pso(dev, lib, @"geo_eik_init_vol", msg, msz);
    c->eik_init_src = make_pso(dev, lib, @"geo_eik_init_src", msg, msz);
    c->eik_arm = make_pso(dev, lib, @"geo_eik_arm", msg, msz);
    c->eik_brick_pass = make_pso(dev, lib, @"geo_eik_brick_pass", msg, msz);
    c->eik_check = make_pso(dev, lib, @"geo_eik_check", msg, msz);
    c->kirch_zrange = make_pso(dev, lib, @"geo_kirch_zrange", msg, msz);
    if (!c->init_state || !c->zero_f32 || !c->zero_u32 || !c->swap_f32 ||
        !c->val_f32 || !c->val_xyz || !c->val_tti || !c->val_media ||
        !c->scan_max || !c->set_l2_scale || !c->scan_l2 || !c->write_summary ||
        !c->ac_cpml_psi || !c->ac_step_25d || !c->ac_src_rec ||
        !c->el_vel_25d || !c->el_stress_25d || !c->el_src_rec ||
        !c->rtm_bnd_io || !c->rtm_rec_inject || !c->rtm_corr_rec ||
        !c->rtm_norm || !c->eik_init_vol || !c->eik_init_src || !c->eik_arm ||
        !c->eik_brick_pass || !c->eik_check || !c->kirch_zrange) {
        free_geo_cache(c);
        return NULL;
    }

    pthread_mutex_lock(&g_geo_cache_lock);
    for (size_t i = 0u; i < g_geo_cache_count; i++) {
        if (g_geo_caches[i] != NULL && g_geo_caches[i]->dev == dev) {
            geo_gpu_cache *hit = g_geo_caches[i];
            pthread_mutex_unlock(&g_geo_cache_lock);
            free_geo_cache(c);
            return hit;
        }
    }
    if (g_geo_cache_count < 8u) g_geo_caches[g_geo_cache_count++] = c;
    pthread_mutex_unlock(&g_geo_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent-gated scratch pool (zero addCompletedHandler)
// ---------------------------------------------------------------------------

enum {
    GEO_SC_CPML = 0,     // auto CPML state (acoustic/elastic/RTM)
    GEO_SC_RTM_SP = 1,   // RTM s_prev / Eikonal pinned
    GEO_SC_RTM_SC = 2,   // RTM s_curr / Eikonal brick_act
    GEO_SC_RTM_RP = 3,   // RTM r_prev / Eikonal ind_args
    GEO_SC_RTM_RC = 4,   // RTM r_curr
    GEO_SC_RTM_BND = 5,  // RTM boundary strips
    GEO_SC_RTM_IL = 6,   // RTM temp illum
    GEO_SC_DUMMY_W = 7,  // dummy writable buffer
    GEO_SC_PRIV_CNT = 8
};

@interface BmGeoScratch : NSObject {
@public
    id<MTLBuffer> _priv[GEO_SC_PRIV_CNT];
    id<MTLBuffer> _state;
    id<MTLBuffer> _c1d;
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmGeoScratch
@end

static int ensure_priv(BmGeoScratch *sc, id<MTLDevice> dev, int idx,
                       size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) return 1;
    sc->_priv[idx] = nil;
    sc->_priv[idx] = [dev newBufferWithLength:bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx] != nil;
}

static int ensure_shared(id<MTLBuffer> __strong *slot, id<MTLDevice> dev,
                         size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (*slot != nil && (*slot).length >= bytes) return 1;
    *slot = nil;
    *slot = [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
    return *slot != nil;
}

@interface BmGeoScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmGeoScratch *> *_slots;
}
- (BmGeoScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmGeoScratch *)sc;
@end

@implementation BmGeoScratchPool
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
- (BmGeoScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmGeoScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmGeoScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmGeoScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmGeoScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle & Adaptive Hetero State
// ---------------------------------------------------------------------------

typedef struct geo_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double wall_ns[3];
    uint32_t decide;
} geo_hetero_state;

struct bm_gpu_geo {
    bm_geo_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    geo_gpu_cache *cache;
    BmGeoScratch *sync_scratch;
    BmGeoScratchPool *encode_pool;
    float user_split_frac;
    geo_hetero_state hetero[GEO_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_geo *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + GEO_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_geo *ctx,
                                        id<MTLCommandBuffer> cb, int force_ts,
                                        double *gpu_ns_out,
                                        uint64_t *t_done_out)
{
    const int want_ts = (force_ts != 0 || gpu_ns_out != NULL);
    const uint64_t sig = want_ts ? 0ull : ++ctx->signal;
    if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
    [cb commit];
    bm_status st = BM_OK;
    if (sig != 0ull) {
        st = wait_event_spin(ctx, sig);
        if (t_done_out != NULL) *t_done_out = bm_cpu_now_ns();
        if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
            st = BM_ERR_GPU;
        }
    } else {
        [cb waitUntilCompleted];
        if (t_done_out != NULL) *t_done_out = bm_cpu_now_ns();
        if (cb.status != MTLCommandBufferStatusCompleted) {
            st = BM_ERR_GPU;
        } else if (gpu_ns_out != NULL) {
            CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
    }
    return st;
}

// ---------------------------------------------------------------------------
// Low-level Encoder Dispatch Helpers
// ---------------------------------------------------------------------------

static void disp_1d(id<MTLComputeCommandEncoder> enc,
                    id<MTLComputePipelineState> pso, uint64_t count,
                    NSUInteger tg_w)
{
    if (count == 0ull) return;
    uint64_t ntg = (count + (uint64_t)tg_w - 1ull) / (uint64_t)tg_w;
    if (ntg > 65535ull) ntg = 65535ull;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_w, 1u, 1u)];
}

static void disp_1d_exact(id<MTLComputeCommandEncoder> enc,
                          id<MTLComputePipelineState> pso, uint64_t count,
                          NSUInteger tg_w)
{
    if (count == 0ull) return;
    uint64_t ntg = (count + (uint64_t)tg_w - 1ull) / (uint64_t)tg_w;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_w, 1u, 1u)];
}

static void enc_init_state(id<MTLComputeCommandEncoder> enc, geo_gpu_cache *c,
                           id<MTLBuffer> st_buf)
{
    [enc setComputePipelineState:c->init_state];
    [enc setBuffer:st_buf offset:0u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void enc_zero_f32(id<MTLComputeCommandEncoder> enc, geo_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint64_t n)
{
    if (n == 0ull) return;
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBytes:&n length:sizeof n atIndex:1u];
    disp_1d_exact(enc, c->zero_f32, n, 256u);
}

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, geo_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint64_t n)
{
    if (n == 0ull) return;
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBytes:&n length:sizeof n atIndex:1u];
    disp_1d_exact(enc, c->zero_u32, n, 256u);
}

static void enc_val_f32(id<MTLComputeCommandEncoder> enc, geo_gpu_cache *c,
                        id<MTLBuffer> buf, size_t off, uint64_t n,
                        uint32_t mode, float p0, id<MTLBuffer> st_buf)
{
    if (n == 0ull) return;
    p_val_f32 P = {n, mode, 0u, p0, 0.0f, 0u, 0u};
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBuffer:st_buf offset:0u atIndex:1u];
    [enc setBytes:&P length:sizeof P atIndex:2u];
    disp_1d(enc, c->val_f32, n, 256u);
}

static void enc_val_xyz(id<MTLComputeCommandEncoder> enc, geo_gpu_cache *c,
                        id<MTLBuffer> buf, size_t off, uint32_t count,
                        uint32_t nx, uint32_t ny, uint32_t nz,
                        id<MTLBuffer> st_buf)
{
    if (count == 0u) return;
    p_val_xyz P = {count, nx, ny, nz};
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBuffer:st_buf offset:0u atIndex:1u];
    [enc setBytes:&P length:sizeof P atIndex:2u];
    disp_1d_exact(enc, c->val_xyz, count, 256u);
}

static void enc_scan_max(id<MTLComputeCommandEncoder> enc, geo_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint64_t n,
                         uint32_t slot, id<MTLBuffer> st_buf)
{
    if (n == 0ull) return;
    p_scan P = {n, slot, 0u};
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBuffer:st_buf offset:0u atIndex:1u];
    [enc setBytes:&P length:sizeof P atIndex:2u];
    disp_1d(enc, c->scan_max, n, 256u);
}

static void enc_set_l2_scale(id<MTLComputeCommandEncoder> enc, geo_gpu_cache *c,
                             id<MTLBuffer> st_buf, uint32_t n_slots)
{
    [enc setComputePipelineState:c->set_l2_scale];
    [enc setBuffer:st_buf offset:0u atIndex:0u];
    [enc setBytes:&n_slots length:sizeof n_slots atIndex:1u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static void enc_scan_l2(id<MTLComputeCommandEncoder> enc, geo_gpu_cache *c,
                        id<MTLBuffer> buf, size_t off, uint64_t n,
                        id<MTLBuffer> st_buf)
{
    if (n == 0ull) return;
    p_scan P = {n, 0u, 0u};
    [enc setBuffer:buf offset:off atIndex:0u];
    [enc setBuffer:st_buf offset:0u atIndex:1u];
    [enc setBytes:&P length:sizeof P atIndex:2u];
    disp_1d(enc, c->scan_l2, n, 256u);
}

static void enc_write_summary(id<MTLComputeCommandEncoder> enc,
                              geo_gpu_cache *c, id<MTLBuffer> st_buf,
                              id<MTLBuffer> sum_buf, size_t sum_off,
                              uint32_t op)
{
    if (sum_buf == nil) return;
    p_sum_out P = {op, 0u, 0u, 0u};
    [enc setComputePipelineState:c->write_summary];
    [enc setBuffer:st_buf offset:0u atIndex:0u];
    [enc setBuffer:sum_buf offset:sum_off atIndex:1u];
    [enc setBytes:&P length:sizeof P atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Unified Call Representation & Validation
// ---------------------------------------------------------------------------

typedef struct geo_call {
    int op;
    const void *desc;
    __unsafe_unretained id<MTLBuffer> buf[8];
    size_t off[8];
    uint32_t total_items; // n_shots (acoustic) or nz (kirchhoff)
} geo_call;

static bm_status validate_call(geo_call *call, id<MTLBuffer> sum_b,
                               size_t sum_off)
{
    if (call->desc == NULL) return BM_ERR_ARG;
    mtl_range outs[5];
    mtl_range ins[7];
    size_t n_out = 0u, n_in = 0u;
    bm_status st = BM_OK;

    switch (call->op) {
    case GEO_OP_ACOUSTIC: {
        // buf: 0=vp, 1=u_prev, 2=u_curr, 3=src_xyz, 4=src_wav, 5=rec_xyz,
        //      6=traces_out, 7=cpml_state
        const bm_geo_acoustic_desc *d =
            (const bm_geo_acoustic_desc *)call->desc;
        st = bm_geo_acoustic_desc_check(d);
        if (st != BM_OK) return st;
        const size_t ncells = (size_t)d->nx * d->ny * d->nz;
        const size_t wf_b = (size_t)d->n_shots * ncells * sizeof(float);
        const size_t tr_b =
            (size_t)d->n_shots * d->n_rec * d->n_steps * sizeof(float);
        const int has_pml = (d->pml_x > 0u || d->pml_y > 0u || d->pml_z > 0u);
        if ((call->buf[3] == nil) != (call->buf[4] == nil)) return BM_ERR_ARG;
        if (d->n_rec > 0u && (call->buf[5] == nil || call->buf[6] == nil)) {
            return BM_ERR_ARG;
        }
        if (d->n_rec == 0u && (call->buf[5] != nil || call->buf[6] != nil)) {
            return BM_ERR_ARG;
        }
        if (!has_pml && call->buf[7] != nil) return BM_ERR_ARG;
        const size_t cpml_b =
            call->buf[7] != nil ? bm_geo_acoustic_cpml_bytes(d) : 0u;
        if (!check_range4(call->buf[0], call->off[0], ncells * sizeof(float)) ||
            !check_range4(call->buf[1], call->off[1], wf_b) ||
            !check_range4(call->buf[2], call->off[2], wf_b) ||
            (call->buf[3] != nil &&
             !check_range4(call->buf[3], call->off[3],
                           (size_t)d->n_shots * 3u * sizeof(uint32_t))) ||
            (call->buf[4] != nil &&
             !check_range4(call->buf[4], call->off[4],
                           (size_t)d->n_shots * d->n_steps * sizeof(float))) ||
            (d->n_rec > 0u &&
             (!check_range4(call->buf[5], call->off[5],
                            (size_t)d->n_rec * 3u * sizeof(uint32_t)) ||
              !check_range4(call->buf[6], call->off[6], tr_b))) ||
            (call->buf[7] != nil &&
             !check_range4(call->buf[7], call->off[7], cpml_b))) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[1], call->off[1], wf_b};
        outs[n_out++] = (mtl_range){call->buf[2], call->off[2], wf_b};
        if (d->n_rec > 0u) {
            outs[n_out++] = (mtl_range){call->buf[6], call->off[6], tr_b};
        }
        if (call->buf[7] != nil) {
            outs[n_out++] = (mtl_range){call->buf[7], call->off[7], cpml_b};
        }
        ins[n_in++] =
            (mtl_range){call->buf[0], call->off[0], ncells * sizeof(float)};
        if (call->buf[3] != nil) {
            ins[n_in++] = (mtl_range){call->buf[3], call->off[3],
                                      (size_t)d->n_shots * 3u * sizeof(uint32_t)};
            ins[n_in++] = (mtl_range){
                call->buf[4], call->off[4],
                (size_t)d->n_shots * d->n_steps * sizeof(float)};
        }
        if (d->n_rec > 0u) {
            ins[n_in++] = (mtl_range){call->buf[5], call->off[5],
                                      (size_t)d->n_rec * 3u * sizeof(uint32_t)};
        }
        call->total_items = d->n_shots;
        break;
    }
    case GEO_OP_ELASTIC: {
        // buf: 0=media, 1=vel, 2=stress, 3=src_wav, 4=rec_xyz, 5=traces, 6=cpml
        const bm_geo_elastic_desc *d = (const bm_geo_elastic_desc *)call->desc;
        st = bm_geo_elastic_desc_check(d);
        if (st != BM_OK) return st;
        const size_t ncells = (size_t)d->nx * d->ny * d->nz;
        const size_t v_b = 3u * ncells * sizeof(float);
        const size_t s_b = 6u * ncells * sizeof(float);
        const size_t tr_b =
            (size_t)3u * d->n_rec * d->n_steps * sizeof(float);
        const int has_pml = (d->pml_x > 0u || d->pml_y > 0u || d->pml_z > 0u);
        if (d->n_rec > 0u && (call->buf[4] == nil || call->buf[5] == nil)) {
            return BM_ERR_ARG;
        }
        if (d->n_rec == 0u && (call->buf[4] != nil || call->buf[5] != nil)) {
            return BM_ERR_ARG;
        }
        if (!has_pml && call->buf[6] != nil) return BM_ERR_ARG;
        const size_t cpml_b =
            call->buf[6] != nil ? bm_geo_elastic_cpml_bytes(d) : 0u;
        if (!check_range4(call->buf[0], call->off[0], v_b) ||
            !check_range4(call->buf[1], call->off[1], v_b) ||
            !check_range4(call->buf[2], call->off[2], s_b) ||
            (call->buf[3] != nil &&
             !check_range4(call->buf[3], call->off[3],
                           (size_t)d->n_steps * sizeof(float))) ||
            (d->n_rec > 0u &&
             (!check_range4(call->buf[4], call->off[4],
                            (size_t)d->n_rec * 3u * sizeof(uint32_t)) ||
              !check_range4(call->buf[5], call->off[5], tr_b))) ||
            (call->buf[6] != nil &&
             !check_range4(call->buf[6], call->off[6], cpml_b))) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[1], call->off[1], v_b};
        outs[n_out++] = (mtl_range){call->buf[2], call->off[2], s_b};
        if (d->n_rec > 0u) {
            outs[n_out++] = (mtl_range){call->buf[5], call->off[5], tr_b};
        }
        if (call->buf[6] != nil) {
            outs[n_out++] = (mtl_range){call->buf[6], call->off[6], cpml_b};
        }
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], v_b};
        if (call->buf[3] != nil) {
            ins[n_in++] = (mtl_range){call->buf[3], call->off[3],
                                      (size_t)d->n_steps * sizeof(float)};
        }
        if (d->n_rec > 0u) {
            ins[n_in++] = (mtl_range){call->buf[4], call->off[4],
                                      (size_t)d->n_rec * 3u * sizeof(uint32_t)};
        }
        call->total_items = d->nz;
        break;
    }
    case GEO_OP_RTM: {
        // buf: 0=vp, 1=src_wav, 2=rec_xyz, 3=rec_data, 4=image_out, 5=illum_out
        const bm_geo_rtm_desc *d = (const bm_geo_rtm_desc *)call->desc;
        st = bm_geo_rtm_desc_check(d);
        if (st != BM_OK) return st;
        const size_t ncells = (size_t)d->nx * d->ny * d->nz;
        const size_t vol_b = ncells * sizeof(float);
        const size_t rd_b = (size_t)d->n_rec * d->n_steps * sizeof(float);
        if (!check_range4(call->buf[0], call->off[0], vol_b) ||
            !check_range4(call->buf[1], call->off[1],
                          (size_t)d->n_steps * sizeof(float)) ||
            !check_range4(call->buf[2], call->off[2],
                          (size_t)d->n_rec * 3u * sizeof(uint32_t)) ||
            !check_range4(call->buf[3], call->off[3], rd_b) ||
            !check_range4(call->buf[4], call->off[4], vol_b) ||
            (call->buf[5] != nil &&
             !check_range4(call->buf[5], call->off[5], vol_b))) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[4], call->off[4], vol_b};
        if (call->buf[5] != nil) {
            outs[n_out++] = (mtl_range){call->buf[5], call->off[5], vol_b};
        }
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], vol_b};
        ins[n_in++] = (mtl_range){call->buf[1], call->off[1],
                                  (size_t)d->n_steps * sizeof(float)};
        ins[n_in++] = (mtl_range){call->buf[2], call->off[2],
                                  (size_t)d->n_rec * 3u * sizeof(uint32_t)};
        ins[n_in++] = (mtl_range){call->buf[3], call->off[3], rd_b};
        call->total_items = d->nz;
        break;
    }
    case GEO_OP_EIKONAL: {
        // buf: 0=slowness, 1=src_xyz, 2=src_t0, 3=time_out
        const bm_geo_eikonal_desc *d = (const bm_geo_eikonal_desc *)call->desc;
        st = bm_geo_eikonal_desc_check(d);
        if (st != BM_OK) return st;
        const size_t ncells = (size_t)d->nx * d->ny * d->nz;
        const size_t vol_b = ncells * sizeof(float);
        if (!check_range4(call->buf[0], call->off[0], vol_b) ||
            !check_range4(call->buf[1], call->off[1],
                          (size_t)d->n_src * 3u * sizeof(uint32_t)) ||
            (call->buf[2] != nil &&
             !check_range4(call->buf[2], call->off[2],
                           (size_t)d->n_src * sizeof(float))) ||
            !check_range4(call->buf[3], call->off[3], vol_b)) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[3], call->off[3], vol_b};
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], vol_b};
        ins[n_in++] = (mtl_range){call->buf[1], call->off[1],
                                  (size_t)d->n_src * 3u * sizeof(uint32_t)};
        if (call->buf[2] != nil) {
            ins[n_in++] = (mtl_range){call->buf[2], call->off[2],
                                      (size_t)d->n_src * sizeof(float)};
        }
        call->total_items = d->nz;
        break;
    }
    default: {
        // GEO_OP_KIRCHHOFF:
        // buf: 0=traces, 1=src_pos, 2=rec_pos, 3=v_rms, 4=tt_tables,
        //      5=trace_tt_idx, 6=image_out
        const bm_geo_kirchhoff_desc *d =
            (const bm_geo_kirchhoff_desc *)call->desc;
        st = bm_geo_kirchhoff_desc_check(d);
        if (st != BM_OK) return st;
        if (d->tt_mode == BM_GEO_TT_STRAIGHT_RAY) {
            if (call->buf[4] != nil || call->buf[5] != nil) return BM_ERR_ARG;
            if (call->buf[3] == nil &&
                (d->v_const <= 0.0f || !isfinite(1.0f / d->v_const))) {
                return BM_ERR_RANGE;
            }
        } else {
            if (call->buf[3] != nil || call->buf[4] == nil ||
                call->buf[5] == nil) {
                return BM_ERR_ARG;
            }
        }
        const size_t ncells = (size_t)d->nx * d->ny * d->nz;
        const size_t vol_b = ncells * sizeof(float);
        const size_t tr_b = (size_t)d->n_traces * d->n_samples * sizeof(float);
        const size_t pos_b = (size_t)d->n_traces * 3u * sizeof(float);
        const size_t tt_b = (size_t)d->n_tt_tables * vol_b;
        const size_t tti_b = (size_t)d->n_traces * 2u * sizeof(uint32_t);
        if (!check_range4(call->buf[0], call->off[0], tr_b) ||
            !check_range4(call->buf[1], call->off[1], pos_b) ||
            !check_range4(call->buf[2], call->off[2], pos_b) ||
            (call->buf[3] != nil &&
             !check_range4(call->buf[3], call->off[3], vol_b)) ||
            (call->buf[4] != nil &&
             !check_range4(call->buf[4], call->off[4], tt_b)) ||
            (call->buf[5] != nil &&
             !check_range4(call->buf[5], call->off[5], tti_b)) ||
            !check_range4(call->buf[6], call->off[6], vol_b)) {
            return BM_ERR_ARG;
        }
        outs[n_out++] = (mtl_range){call->buf[6], call->off[6], vol_b};
        ins[n_in++] = (mtl_range){call->buf[0], call->off[0], tr_b};
        ins[n_in++] = (mtl_range){call->buf[1], call->off[1], pos_b};
        ins[n_in++] = (mtl_range){call->buf[2], call->off[2], pos_b};
        if (call->buf[3] != nil) {
            ins[n_in++] = (mtl_range){call->buf[3], call->off[3], vol_b};
        }
        if (call->buf[4] != nil) {
            ins[n_in++] = (mtl_range){call->buf[4], call->off[4], tt_b};
            ins[n_in++] = (mtl_range){call->buf[5], call->off[5], tti_b};
        }
        call->total_items = d->nz;
        break;
    }
    }
    if (sum_b != nil) {
        const size_t sb = BM_GEO_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(sum_b, sum_off, sb)) return BM_ERR_ARG;
        outs[n_out++] = (mtl_range){sum_b, sum_off, sb};
    }
    return check_mtl_overlaps(outs, n_out, ins, n_in) ? BM_ERR_ARG : BM_OK;
}

static int call_any_private(const geo_call *call)
{
    for (int i = 0; i < 8; i++) {
        if (is_private_buf(call->buf[i])) return 1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Core Single-CB Encoders (all 5 operations)
// ---------------------------------------------------------------------------

static bm_status upload_cpml_1d(BmGeoScratch *sc, id<MTLDevice> dev,
                                uint32_t px, uint32_t py, uint32_t pz,
                                float dx, float dy, float dz, float dt,
                                float vp_ref, float r0, float alpha_max,
                                float poly_m, int acoustic_zero_edge,
                                uint32_t *cx_off, uint32_t *cy_off,
                                uint32_t *cz_off)
{
    *cx_off = 0u;
    *cy_off = 0u;
    *cz_off = 0u;
    if (px == 0u && py == 0u && pz == 0u) return BM_OK;
    bm_geo_cpml_1d C;
    if (!bm_geo_cpml_build_1d(px, py, pz, dx, dy, dz, dt, vp_ref, r0, alpha_max,
                              poly_m, acoustic_zero_edge, &C)) {
        return BM_ERR_MEMORY;
    }
    size_t bytes = C.total_floats * sizeof(float);
    if (!ensure_shared(&sc->_c1d, dev, bytes)) {
        bm_geo_cpml_free_1d(&C);
        return BM_ERR_MEMORY;
    }
    memcpy(sc->_c1d.contents, C.storage, bytes);
    *cx_off = 0u;
    *cy_off = 8u * px;
    *cz_off = 8u * px + 8u * py;
    bm_geo_cpml_free_1d(&C);
    return BM_OK;
}

static bm_status encode_acoustic(bm_gpu_geo *ctx, id<MTLCommandBuffer> cb,
                                 BmGeoScratch *sc, const geo_call *call,
                                 uint32_t gpu_shots, int want_stats,
                                 id<MTLBuffer> sum_b, size_t sum_off)
{
    const bm_geo_acoustic_desc *d = (const bm_geo_acoustic_desc *)call->desc;
    geo_gpu_cache *c = ctx->cache;
    bm_status st = check_pso_tg(c->init_state, 1u);
    if (st == BM_OK) st = check_pso_tg(c->zero_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->swap_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->val_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->val_xyz, 256u);
    if (st == BM_OK) st = check_pso_tg(c->scan_max, 256u);
    if (st == BM_OK) st = check_pso_tg(c->set_l2_scale, 1u);
    if (st == BM_OK) st = check_pso_tg(c->scan_l2, 256u);
    if (st == BM_OK) st = check_pso_tg(c->write_summary, 1u);
    if (st == BM_OK) st = check_pso_tg(c->ac_cpml_psi, 256u);
    if (st == BM_OK) st = check_pso_tg(c->ac_step_25d, 256u);
    if (st == BM_OK) st = check_pso_tg(c->ac_src_rec, 256u);
    if (st != BM_OK) return st;

    const int has_pml = (d->pml_x > 0u || d->pml_y > 0u || d->pml_z > 0u);
    bm_geo_cpml_layout L;
    bm_geo_cpml_compute_layout(d->nx, d->ny, d->nz, d->pml_x, d->pml_y,
                               d->pml_z, 2u, gpu_shots, &L);
    if (!ensure_shared(&sc->_state, ctx->dev, sizeof(gpu_geo_state)) ||
        !ensure_priv(sc, ctx->dev, GEO_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (has_pml && call->buf[7] == nil) {
        if (!ensure_priv(sc, ctx->dev, GEO_SC_CPML, L.total_bytes)) {
            return BM_ERR_MEMORY;
        }
    }
    uint32_t cx_off = 0u, cy_off = 0u, cz_off = 0u;
    st = upload_cpml_1d(sc, ctx->dev, d->pml_x, d->pml_y, d->pml_z, d->dx,
                        d->dy, d->dz, d->dt, d->vp_ref, d->pml_r0,
                        d->pml_alpha_max, d->pml_poly_m, 1, &cx_off, &cy_off,
                        &cz_off);
    if (st != BM_OK) return st;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    const uint64_t ncells = (uint64_t)d->nx * d->ny * d->nz;
    const uint64_t shot_cells = (uint64_t)gpu_shots * ncells;
    const float dt2 = d->dt * d->dt;
    enc_init_state(enc, c, sc->_state);

    // Pre-validate all active inputs (NONFINITE > RANGE).
    enc_val_f32(enc, c, call->buf[0], call->off[0], ncells, 1u, dt2, sc->_state);
    enc_val_f32(enc, c, call->buf[1], call->off[1], shot_cells, 0u, 0.0f,
                sc->_state);
    enc_val_f32(enc, c, call->buf[2], call->off[2], shot_cells, 0u, 0.0f,
                sc->_state);
    if (call->buf[3] != nil) {
        enc_val_xyz(enc, c, call->buf[3], call->off[3], gpu_shots, d->nx, d->ny,
                    d->nz, sc->_state);
        enc_val_f32(enc, c, call->buf[4], call->off[4],
                    (uint64_t)gpu_shots * d->n_steps, 0u, 0.0f, sc->_state);
    }
    if (d->n_rec > 0u) {
        enc_val_xyz(enc, c, call->buf[5], call->off[5], d->n_rec, d->nx, d->ny,
                    d->nz, sc->_state);
    }
    id<MTLBuffer> cpml_b =
        has_pml ? (call->buf[7] != nil ? call->buf[7] : sc->_priv[GEO_SC_CPML])
                : sc->_priv[GEO_SC_DUMMY_W];
    size_t cpml_off = (has_pml && call->buf[7] != nil) ? call->off[7] : 0u;
    if (has_pml) {
        if (call->buf[7] != nil) {
            enc_val_f32(enc, c, cpml_b, cpml_off,
                        (uint64_t)gpu_shots * L.shot_floats, 0u, 0.0f,
                        sc->_state);
        } else {
            enc_zero_f32(enc, c, cpml_b, 0u,
                         (uint64_t)gpu_shots * L.shot_floats);
        }
    }
    id<MTLBuffer> c1d_b = has_pml ? sc->_c1d : c->ro_dummy;

    const uint64_t max_face =
        (L.x_plane > L.y_plane ? (L.x_plane > L.z_plane ? L.x_plane : L.z_plane)
                               : (L.y_plane > L.z_plane ? L.y_plane : L.z_plane));
    const NSUInteger gx = (d->nx + 15u) >> 4;
    const NSUInteger gy = (d->ny + 15u) >> 4;
    const NSUInteger gz = ((d->nz + 7u) >> 3) * (NSUInteger)gpu_shots;
    const float src_scale = dt2 / (d->dx * d->dy * d->dz);

    id<MTLBuffer> cur_b = call->buf[2], prv_b = call->buf[1];
    size_t cur_o = call->off[2], prv_o = call->off[1];

    p_ac_step AP = {d->nx,        d->ny,       d->nz,         gpu_shots,
                    d->pml_x,     d->pml_y,    d->pml_z,      has_pml ? 1u : 0u,
                    1.0f / d->dx, 1.0f / d->dy, 1.0f / d->dz, dt2,
                    L.x_off,      L.y_off,     L.z_off,       L.x_plane,
                    L.y_plane,    L.z_plane,   L.shot_floats, cx_off,
                    cy_off,       cz_off,      0u};

    for (uint32_t t = 0u; t < d->n_steps; t++) {
        const int is_last = (t + 1u == d->n_steps);
        AP.flags = (has_pml ? 1u : 0u) | (is_last ? 2u : 0u);
        if (has_pml && max_face > 0ull) {
            [enc setComputePipelineState:c->ac_cpml_psi];
            [enc setBuffer:cur_b offset:cur_o atIndex:0u];
            [enc setBuffer:cpml_b offset:cpml_off atIndex:1u];
            [enc setBuffer:c1d_b offset:0u atIndex:2u];
            [enc setBuffer:sc->_state offset:0u atIndex:3u];
            [enc setBytes:&AP length:sizeof AP atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (NSUInteger)((max_face + 255ull) >> 8),
                                          3u, gpu_shots)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc setComputePipelineState:c->ac_step_25d];
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:cur_b offset:cur_o atIndex:1u];
        [enc setBuffer:prv_b offset:prv_o atIndex:2u];
        [enc setBuffer:cpml_b offset:cpml_off atIndex:3u];
        [enc setBuffer:c1d_b offset:0u atIndex:4u];
        [enc setBuffer:sc->_state offset:0u atIndex:5u];
        [enc setBytes:&AP length:sizeof AP atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        if (call->buf[3] != nil || d->n_rec > 0u) {
            p_ac_sr SP = {d->nx,
                          d->ny,
                          d->nz,
                          gpu_shots,
                          d->n_rec,
                          d->n_steps,
                          t,
                          call->buf[3] != nil ? 1u : 0u,
                          src_scale,
                          0u,
                          0u,
                          0u};
            [enc setComputePipelineState:c->ac_src_rec];
            [enc setBuffer:prv_b offset:prv_o atIndex:0u];
            [enc setBuffer:call->buf[3] != nil ? call->buf[3] : c->ro_dummy
                    offset:call->buf[3] != nil ? call->off[3] : 0u
                   atIndex:1u];
            [enc setBuffer:call->buf[4] != nil ? call->buf[4] : c->ro_dummy
                    offset:call->buf[4] != nil ? call->off[4] : 0u
                   atIndex:2u];
            [enc setBuffer:d->n_rec > 0u ? call->buf[5] : c->ro_dummy
                    offset:d->n_rec > 0u ? call->off[5] : 0u
                   atIndex:3u];
            [enc setBuffer:d->n_rec > 0u ? call->buf[6]
                                         : sc->_priv[GEO_SC_DUMMY_W]
                    offset:d->n_rec > 0u ? call->off[6] : 0u
                   atIndex:4u];
            [enc setBuffer:sc->_state offset:0u atIndex:5u];
            [enc setBytes:&SP length:sizeof SP atIndex:6u];
            [enc dispatchThreadgroups:MTLSizeMake(gpu_shots, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        id<MTLBuffer> tb = cur_b;
        cur_b = prv_b;
        prv_b = tb;
        size_t to = cur_o;
        cur_o = prv_o;
        prv_o = to;
    }

    if ((d->n_steps & 1u) != 0u) {
        [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:0u];
        [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:1u];
        [enc setBuffer:sc->_state offset:0u atIndex:2u];
        [enc setBytes:&shot_cells length:sizeof shot_cells atIndex:3u];
        disp_1d_exact(enc, c->swap_f32, shot_cells, 256u);
    }

    if (want_stats || sum_b != nil) {
        enc_scan_max(enc, c, call->buf[2], call->off[2], shot_cells, 0u,
                     sc->_state);
        enc_val_f32(enc, c, call->buf[1], call->off[1], shot_cells, 0u, 0.0f,
                    sc->_state);
        if (has_pml && call->buf[7] != nil) {
            enc_val_f32(enc, c, cpml_b, cpml_off,
                        (uint64_t)gpu_shots * L.shot_floats, 0u, 0.0f,
                        sc->_state);
        }
        enc_set_l2_scale(enc, c, sc->_state, 1u);
        enc_scan_l2(enc, c, call->buf[2], call->off[2], shot_cells, sc->_state);
        enc_write_summary(enc, c, sc->_state, sum_b, sum_off, GEO_OP_ACOUSTIC);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_elastic(bm_gpu_geo *ctx, id<MTLCommandBuffer> cb,
                                BmGeoScratch *sc, const geo_call *call,
                                int want_stats, id<MTLBuffer> sum_b,
                                size_t sum_off)
{
    const bm_geo_elastic_desc *d = (const bm_geo_elastic_desc *)call->desc;
    geo_gpu_cache *c = ctx->cache;
    bm_status st = check_pso_tg(c->init_state, 1u);
    if (st == BM_OK) st = check_pso_tg(c->zero_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->val_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->val_xyz, 256u);
    if (st == BM_OK) st = check_pso_tg(c->val_media, 256u);
    if (st == BM_OK) st = check_pso_tg(c->scan_max, 256u);
    if (st == BM_OK) st = check_pso_tg(c->set_l2_scale, 1u);
    if (st == BM_OK) st = check_pso_tg(c->scan_l2, 256u);
    if (st == BM_OK) st = check_pso_tg(c->write_summary, 1u);
    if (st == BM_OK) st = check_pso_tg(c->el_vel_25d, 256u);
    if (st == BM_OK) st = check_pso_tg(c->el_stress_25d, 256u);
    if (st == BM_OK) st = check_pso_tg(c->el_src_rec, 256u);
    if (st != BM_OK) return st;

    const int has_pml = (d->pml_x > 0u || d->pml_y > 0u || d->pml_z > 0u);
    bm_geo_cpml_layout L;
    bm_geo_cpml_compute_layout(d->nx, d->ny, d->nz, d->pml_x, d->pml_y,
                               d->pml_z, 6u, 1u, &L);
    if (!ensure_shared(&sc->_state, ctx->dev, sizeof(gpu_geo_state)) ||
        !ensure_priv(sc, ctx->dev, GEO_SC_DUMMY_W, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (has_pml && call->buf[6] == nil) {
        if (!ensure_priv(sc, ctx->dev, GEO_SC_CPML, L.total_bytes)) {
            return BM_ERR_MEMORY;
        }
    }
    uint32_t cx_off = 0u, cy_off = 0u, cz_off = 0u;
    st = upload_cpml_1d(sc, ctx->dev, d->pml_x, d->pml_y, d->pml_z, d->dx,
                        d->dy, d->dz, d->dt, d->vp_ref, d->pml_r0,
                        d->pml_alpha_max, d->pml_poly_m, 0, &cx_off, &cy_off,
                        &cz_off);
    if (st != BM_OK) return st;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    const uint64_t ncells = (uint64_t)d->nx * d->ny * d->nz;
    enc_init_state(enc, c, sc->_state);

    // Pre-validate all active inputs (NONFINITE > RANGE).
    p_val_media MP = {ncells};
    [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
    [enc setBuffer:sc->_state offset:0u atIndex:1u];
    [enc setBytes:&MP length:sizeof MP atIndex:2u];
    disp_1d(enc, c->val_media, ncells, 256u);

    enc_val_f32(enc, c, call->buf[1], call->off[1], 3ull * ncells, 0u, 0.0f,
                sc->_state);
    enc_val_f32(enc, c, call->buf[2], call->off[2], 6ull * ncells, 0u, 0.0f,
                sc->_state);
    if (call->buf[3] != nil) {
        enc_val_f32(enc, c, call->buf[3], call->off[3], d->n_steps, 0u, 0.0f,
                    sc->_state);
        if (d->src_x >= d->nx || d->src_y >= d->ny || d->src_z >= d->nz) {
            uint32_t bad[3] = {d->src_x, d->src_y, d->src_z};
            p_val_xyz XP = {1u, d->nx, d->ny, d->nz};
            [enc setBytes:bad length:sizeof bad atIndex:0u];
            [enc setBuffer:sc->_state offset:0u atIndex:1u];
            [enc setBytes:&XP length:sizeof XP atIndex:2u];
            disp_1d_exact(enc, c->val_xyz, 1u, 1u);
        }
    }
    if (d->n_rec > 0u) {
        enc_val_xyz(enc, c, call->buf[4], call->off[4], d->n_rec, d->nx, d->ny,
                    d->nz, sc->_state);
    }
    id<MTLBuffer> cpml_b =
        has_pml ? (call->buf[6] != nil ? call->buf[6] : sc->_priv[GEO_SC_CPML])
                : sc->_priv[GEO_SC_DUMMY_W];
    size_t cpml_off = (has_pml && call->buf[6] != nil) ? call->off[6] : 0u;
    if (has_pml) {
        if (call->buf[6] != nil) {
            enc_val_f32(enc, c, cpml_b, cpml_off, L.shot_floats, 0u, 0.0f,
                        sc->_state);
        } else {
            enc_zero_f32(enc, c, cpml_b, 0u, L.shot_floats);
        }
    }
    id<MTLBuffer> c1d_b = has_pml ? sc->_c1d : c->ro_dummy;

    const NSUInteger gx = (d->nx + 15u) >> 4;
    const NSUInteger gy = (d->ny + 15u) >> 4;
    const NSUInteger gz = (d->nz + 7u) >> 3;
    const uint32_t fs_bit =
        (d->flags & BM_GEO_ELASTIC_FREE_SURFACE_TOP) != 0u ? 2u : 0u;
    const float src_scale = d->dt / (d->dx * d->dy * d->dz);
    p_el_step EP = {d->nx,        d->ny,       d->nz,        d->pml_x,
                    d->pml_y,     d->pml_z,    0u,           0u,
                    1.0f / d->dx, 1.0f / d->dy, 1.0f / d->dz, d->dt,
                    L.x_off,      L.y_off,     L.z_off,      L.x_plane,
                    L.y_plane,    L.z_plane,   cx_off,       cy_off,
                    cz_off,       0u};

    for (uint32_t t = 0u; t < d->n_steps; t++) {
        const uint32_t last_bit = (t + 1u == d->n_steps) ? 4u : 0u;
        EP.flags = (has_pml ? 1u : 0u) | fs_bit | last_bit;

        [enc setComputePipelineState:c->el_vel_25d];
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:1u];
        [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:2u];
        [enc setBuffer:cpml_b offset:cpml_off atIndex:3u];
        [enc setBuffer:c1d_b offset:0u atIndex:4u];
        [enc setBuffer:sc->_state offset:0u atIndex:5u];
        [enc setBytes:&EP length:sizeof EP atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        if ((call->buf[3] != nil && d->src_kind != BM_GEO_SRC_EXPLOSIVE) ||
            d->n_rec > 0u) {
            p_el_sr SR = {d->nx,
                          d->ny,
                          d->nz,
                          d->n_rec,
                          d->n_steps,
                          t,
                          (uint32_t)d->src_kind,
                          d->src_x,
                          d->src_y,
                          d->src_z,
                          (call->buf[3] != nil ? 1u : 0u) | fs_bit,
                          src_scale};
            [enc setComputePipelineState:c->el_src_rec];
            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:1u];
            [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:2u];
            [enc setBuffer:call->buf[3] != nil ? call->buf[3] : c->ro_dummy
                    offset:call->buf[3] != nil ? call->off[3] : 0u
                   atIndex:3u];
            [enc setBuffer:d->n_rec > 0u ? call->buf[4] : c->ro_dummy
                    offset:d->n_rec > 0u ? call->off[4] : 0u
                   atIndex:4u];
            [enc setBuffer:d->n_rec > 0u ? call->buf[5]
                                         : sc->_priv[GEO_SC_DUMMY_W]
                    offset:d->n_rec > 0u ? call->off[5] : 0u
                   atIndex:5u];
            [enc setBuffer:sc->_state offset:0u atIndex:6u];
            [enc setBytes:&SR length:sizeof SR atIndex:7u];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        [enc setComputePipelineState:c->el_stress_25d];
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:1u];
        [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:2u];
        [enc setBuffer:cpml_b offset:cpml_off atIndex:3u];
        [enc setBuffer:c1d_b offset:0u atIndex:4u];
        [enc setBuffer:sc->_state offset:0u atIndex:5u];
        [enc setBytes:&EP length:sizeof EP atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        if (call->buf[3] != nil && d->src_kind == BM_GEO_SRC_EXPLOSIVE) {
            p_el_sr SR = {d->nx,        d->ny,   d->nz,
                          0u,           d->n_steps, t,
                          0u,           d->src_x, d->src_y,
                          d->src_z,     1u | fs_bit | 4u,
                          src_scale};
            [enc setComputePipelineState:c->el_src_rec];
            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:1u];
            [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:2u];
            [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:3u];
            [enc setBuffer:c->ro_dummy offset:0u atIndex:4u];
            [enc setBuffer:sc->_priv[GEO_SC_DUMMY_W] offset:0u atIndex:5u];
            [enc setBuffer:sc->_state offset:0u atIndex:6u];
            [enc setBytes:&SR length:sizeof SR atIndex:7u];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
        }
    }

    if (want_stats || sum_b != nil) {
        enc_scan_max(enc, c, call->buf[1], call->off[1], 3ull * ncells, 0u,
                     sc->_state);
        enc_scan_max(enc, c, call->buf[2], call->off[2], 6ull * ncells, 1u,
                     sc->_state);
        if (has_pml && call->buf[6] != nil) {
            enc_val_f32(enc, c, cpml_b, cpml_off, L.shot_floats, 0u, 0.0f,
                        sc->_state);
        }
        enc_set_l2_scale(enc, c, sc->_state, 2u);
        enc_scan_l2(enc, c, call->buf[1], call->off[1], 3ull * ncells,
                    sc->_state);
        enc_scan_l2(enc, c, call->buf[2], call->off[2], 6ull * ncells,
                    sc->_state);
        enc_write_summary(enc, c, sc->_state, sum_b, sum_off, GEO_OP_ELASTIC);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_rtm(bm_gpu_geo *ctx, id<MTLCommandBuffer> cb,
                            BmGeoScratch *sc, const geo_call *call,
                            int want_stats, id<MTLBuffer> sum_b, size_t sum_off)
{
    const bm_geo_rtm_desc *d = (const bm_geo_rtm_desc *)call->desc;
    geo_gpu_cache *c = ctx->cache;
    bm_status st = check_pso_tg(c->init_state, 1u);
    if (st == BM_OK) st = check_pso_tg(c->zero_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->val_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->val_xyz, 256u);
    if (st == BM_OK) st = check_pso_tg(c->scan_max, 256u);
    if (st == BM_OK) st = check_pso_tg(c->set_l2_scale, 1u);
    if (st == BM_OK) st = check_pso_tg(c->scan_l2, 256u);
    if (st == BM_OK) st = check_pso_tg(c->write_summary, 1u);
    if (st == BM_OK) st = check_pso_tg(c->ac_cpml_psi, 256u);
    if (st == BM_OK) st = check_pso_tg(c->ac_step_25d, 256u);
    if (st == BM_OK) st = check_pso_tg(c->ac_src_rec, 256u);
    if (st == BM_OK) st = check_pso_tg(c->rtm_bnd_io, 256u);
    if (st == BM_OK) st = check_pso_tg(c->rtm_rec_inject, 256u);
    if (st == BM_OK) st = check_pso_tg(c->rtm_corr_rec, 256u);
    if (st == BM_OK) st = check_pso_tg(c->rtm_norm, 256u);
    if (st != BM_OK) return st;

    const size_t ncells = (size_t)d->nx * d->ny * d->nz;
    const size_t vol_b = ncells * sizeof(float);
    const int has_pml = (d->pml_x > 0u || d->pml_y > 0u || d->pml_z > 0u);
    const int unnorm = (d->flags & BM_GEO_RTM_UNNORMALIZED) != 0u;
    const int need_illum = (!unnorm || call->buf[5] != nil || want_stats ||
                            sum_b != nil);
    bm_geo_cpml_layout L;
    bm_geo_cpml_compute_layout(d->nx, d->ny, d->nz, d->pml_x, d->pml_y,
                               d->pml_z, 2u, 1u, &L);
    bm_geo_rtm_bnd_layout B;
    bm_geo_rtm_compute_bnd_layout(d, &B);

    if (!ensure_shared(&sc->_state, ctx->dev, sizeof(gpu_geo_state)) ||
        !ensure_priv(sc, ctx->dev, GEO_SC_DUMMY_W, 64u) ||
        !ensure_priv(sc, ctx->dev, GEO_SC_RTM_SP, vol_b) ||
        !ensure_priv(sc, ctx->dev, GEO_SC_RTM_SC, vol_b) ||
        !ensure_priv(sc, ctx->dev, GEO_SC_RTM_RP, vol_b) ||
        !ensure_priv(sc, ctx->dev, GEO_SC_RTM_RC, vol_b)) {
        return BM_ERR_MEMORY;
    }
    if (has_pml && (!ensure_priv(sc, ctx->dev, GEO_SC_CPML, L.total_bytes) ||
                    !ensure_priv(sc, ctx->dev, GEO_SC_RTM_BND, B.total_bytes))) {
        return BM_ERR_MEMORY;
    }
    if (need_illum && call->buf[5] == nil &&
        !ensure_priv(sc, ctx->dev, GEO_SC_RTM_IL, vol_b)) {
        return BM_ERR_MEMORY;
    }
    uint32_t cx_off = 0u, cy_off = 0u, cz_off = 0u;
    st = upload_cpml_1d(sc, ctx->dev, d->pml_x, d->pml_y, d->pml_z, d->dx,
                        d->dy, d->dz, d->dt, d->vp_ref, d->pml_r0,
                        d->pml_alpha_max, d->pml_poly_m, 1, &cx_off, &cy_off,
                        &cz_off);
    if (st != BM_OK) return st;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    const float dt2 = d->dt * d->dt;
    enc_init_state(enc, c, sc->_state);
    enc_val_f32(enc, c, call->buf[0], call->off[0], ncells, 1u, dt2, sc->_state);
    enc_val_f32(enc, c, call->buf[1], call->off[1], d->n_steps, 0u, 0.0f,
                sc->_state);
    enc_val_xyz(enc, c, call->buf[2], call->off[2], d->n_rec, d->nx, d->ny,
                d->nz, sc->_state);
    enc_val_f32(enc, c, call->buf[3], call->off[3],
                (uint64_t)d->n_rec * d->n_steps, 0u, 0.0f, sc->_state);

    id<MTLBuffer> sp = sc->_priv[GEO_SC_RTM_SP];
    id<MTLBuffer> s_c = sc->_priv[GEO_SC_RTM_SC];
    id<MTLBuffer> rp = sc->_priv[GEO_SC_RTM_RP];
    id<MTLBuffer> rc = sc->_priv[GEO_SC_RTM_RC];
    id<MTLBuffer> cpml_b =
        has_pml ? sc->_priv[GEO_SC_CPML] : sc->_priv[GEO_SC_DUMMY_W];
    id<MTLBuffer> bnd_b =
        has_pml ? sc->_priv[GEO_SC_RTM_BND] : sc->_priv[GEO_SC_DUMMY_W];
    id<MTLBuffer> il_b =
        need_illum ? (call->buf[5] != nil ? call->buf[5]
                                          : sc->_priv[GEO_SC_RTM_IL])
                   : sc->_priv[GEO_SC_DUMMY_W];
    size_t il_off = (need_illum && call->buf[5] != nil) ? call->off[5] : 0u;
    id<MTLBuffer> c1d_b = has_pml ? sc->_c1d : c->ro_dummy;

    enc_zero_f32(enc, c, sp, 0u, ncells);
    enc_zero_f32(enc, c, s_c, 0u, ncells);
    enc_zero_f32(enc, c, rp, 0u, ncells);
    enc_zero_f32(enc, c, rc, 0u, ncells);
    enc_zero_f32(enc, c, call->buf[4], call->off[4], ncells);
    if (need_illum) enc_zero_f32(enc, c, il_b, il_off, ncells);
    if (has_pml) enc_zero_f32(enc, c, cpml_b, 0u, L.shot_floats);

    const NSUInteger gx = (d->nx + 15u) >> 4;
    const NSUInteger gy = (d->ny + 15u) >> 4;
    const NSUInteger gz = (d->nz + 7u) >> 3;
    const float src_scale = dt2 / (d->dx * d->dy * d->dz);
    const uint64_t max_face =
        (L.x_plane > L.y_plane ? (L.x_plane > L.z_plane ? L.x_plane : L.z_plane)
                               : (L.y_plane > L.z_plane ? L.y_plane : L.z_plane));
    const uint64_t max_bf =
        (B.x_face > B.y_face ? (B.x_face > B.z_face ? B.x_face : B.z_face)
                             : (B.y_face > B.z_face ? B.y_face : B.z_face));
    const uint32_t src_xyz_host[3] = {d->src_x, d->src_y, d->src_z};
    p_ac_step AP = {d->nx,        d->ny,       d->nz,         1u,
                    d->pml_x,     d->pml_y,    d->pml_z,      has_pml ? 1u : 0u,
                    1.0f / d->dx, 1.0f / d->dy, 1.0f / d->dz, dt2,
                    L.x_off,      L.y_off,     L.z_off,       L.x_plane,
                    L.y_plane,    L.z_plane,   L.shot_floats, cx_off,
                    cy_off,       cz_off,      0u};

    // 1. Forward pass saving 4-cell boundary strips.
    for (uint32_t k = 0u; k < d->n_steps; k++) {
        if (has_pml && max_bf > 0ull && k > 0u) {
            p_rtm_bnd BP = {d->nx,   d->ny,   d->nz,   B.px,    B.py,
                            B.pz,    B.nx_i,  B.ny_i,  B.nz_i,  B.hx,
                            B.hy,    B.hz,    B.x_off, B.y_off, B.z_off,
                            (uint64_t)k * B.step_floats, 0u, 0u, 0u, 0u};
            [enc setComputePipelineState:c->rtm_bnd_io];
            [enc setBuffer:s_c offset:0u atIndex:0u];
            [enc setBuffer:bnd_b offset:0u atIndex:1u];
            [enc setBuffer:sc->_state offset:0u atIndex:2u];
            [enc setBytes:&BP length:sizeof BP atIndex:3u];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (NSUInteger)((max_bf + 255ull) >> 8),
                                          3u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        if (has_pml && max_face > 0ull) {
            [enc setComputePipelineState:c->ac_cpml_psi];
            [enc setBuffer:s_c offset:0u atIndex:0u];
            [enc setBuffer:cpml_b offset:0u atIndex:1u];
            [enc setBuffer:c1d_b offset:0u atIndex:2u];
            [enc setBuffer:sc->_state offset:0u atIndex:3u];
            [enc setBytes:&AP length:sizeof AP atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (NSUInteger)((max_face + 255ull) >> 8),
                                          3u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc setComputePipelineState:c->ac_step_25d];
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:s_c offset:0u atIndex:1u];
        [enc setBuffer:sp offset:0u atIndex:2u];
        [enc setBuffer:cpml_b offset:0u atIndex:3u];
        [enc setBuffer:c1d_b offset:0u atIndex:4u];
        [enc setBuffer:sc->_state offset:0u atIndex:5u];
        [enc setBytes:&AP length:sizeof AP atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        p_ac_sr SP = {d->nx, d->ny, d->nz, 1u, 0u, d->n_steps, k, 1u,
                      src_scale, 0u, 0u, 0u};
        [enc setComputePipelineState:c->ac_src_rec];
        [enc setBuffer:sp offset:0u atIndex:0u];
        [enc setBytes:src_xyz_host length:sizeof src_xyz_host atIndex:1u];
        [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:2u];
        [enc setBuffer:c->ro_dummy offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[GEO_SC_DUMMY_W] offset:0u atIndex:4u];
        [enc setBuffer:sc->_state offset:0u atIndex:5u];
        [enc setBytes:&SP length:sizeof SP atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        id<MTLBuffer> tmp = s_c;
        s_c = sp;
        sp = tmp;
    }

    // 2. Backward receiver propagation + reverse source reconstruction + correlation.
    if (has_pml) enc_zero_f32(enc, c, cpml_b, 0u, L.shot_floats);
    id<MTLBuffer> s_hi = s_c, s_mid = sp;
    const uint32_t fwi_bit = (d->flags & BM_GEO_RTM_FWI_GRAD) != 0u ? 2u : 0u;
    const uint32_t il_bit = need_illum ? 4u : 0u;
    const uint32_t nx_i = d->nx - 2u * d->pml_x;
    const uint32_t ny_i = d->ny - 2u * d->pml_y;
    const uint32_t nz_i = d->nz - 2u * d->pml_z;

    for (uint32_t rev = 0u; rev < d->n_steps; rev++) {
        uint32_t k = d->n_steps - 1u - rev;
        if (has_pml && max_face > 0ull) {
            [enc setComputePipelineState:c->ac_cpml_psi];
            [enc setBuffer:rc offset:0u atIndex:0u];
            [enc setBuffer:cpml_b offset:0u atIndex:1u];
            [enc setBuffer:c1d_b offset:0u atIndex:2u];
            [enc setBuffer:sc->_state offset:0u atIndex:3u];
            [enc setBytes:&AP length:sizeof AP atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (NSUInteger)((max_face + 255ull) >> 8),
                                          3u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc setComputePipelineState:c->ac_step_25d];
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:rc offset:0u atIndex:1u];
        [enc setBuffer:rp offset:0u atIndex:2u];
        [enc setBuffer:cpml_b offset:0u atIndex:3u];
        [enc setBuffer:c1d_b offset:0u atIndex:4u];
        [enc setBuffer:sc->_state offset:0u atIndex:5u];
        [enc setBytes:&AP length:sizeof AP atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        p_rtm_rec RP = {d->nx, d->ny, d->nz, d->n_rec, d->n_steps, k, dt2, 0u};
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:rp offset:0u atIndex:1u];
        [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:2u];
        [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:3u];
        [enc setBuffer:sc->_state offset:0u atIndex:4u];
        [enc setBytes:&RP length:sizeof RP atIndex:5u];
        disp_1d_exact(enc, c->rtm_rec_inject, d->n_rec, 256u);

        const int do_rec = (k > 0u);
        if (do_rec && has_pml && max_bf > 0ull) {
            p_rtm_bnd BP = {d->nx,   d->ny,   d->nz,   B.px,    B.py,
                            B.pz,    B.nx_i,  B.ny_i,  B.nz_i,  B.hx,
                            B.hy,    B.hz,    B.x_off, B.y_off, B.z_off,
                            (uint64_t)k * B.step_floats, 1u, 0u, 0u, 0u};
            [enc setComputePipelineState:c->rtm_bnd_io];
            [enc setBuffer:s_mid offset:0u atIndex:0u];
            [enc setBuffer:bnd_b offset:0u atIndex:1u];
            [enc setBuffer:sc->_state offset:0u atIndex:2u];
            [enc setBytes:&BP length:sizeof BP atIndex:3u];
            [enc dispatchThreadgroups:MTLSizeMake(
                                          (NSUInteger)((max_bf + 255ull) >> 8),
                                          3u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        p_rtm_corr CP = {d->nx,
                         d->ny,
                         d->nz,
                         d->pml_x,
                         d->pml_y,
                         d->pml_z,
                         d->src_x,
                         d->src_y,
                         d->src_z,
                         k,
                         (do_rec ? 1u : 0u) | fwi_bit | il_bit,
                         1.0f / (d->dx * d->dx),
                         1.0f / (d->dy * d->dy),
                         1.0f / (d->dz * d->dz),
                         dt2,
                         1.0f / dt2,
                         src_scale,
                         0u};
        [enc setComputePipelineState:c->rtm_corr_rec];
        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:s_hi offset:0u atIndex:1u];
        [enc setBuffer:s_mid offset:0u atIndex:2u];
        [enc setBuffer:rp offset:0u atIndex:3u];
        [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:4u];
        [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:5u];
        [enc setBuffer:il_b offset:il_off atIndex:6u];
        [enc setBuffer:sc->_state offset:0u atIndex:7u];
        [enc setBytes:&CP length:sizeof CP atIndex:8u];
        [enc dispatchThreadgroups:MTLSizeMake((nx_i + 7u) >> 3,
                                              (ny_i + 7u) >> 3,
                                              (nz_i + 3u) >> 2)
            threadsPerThreadgroup:MTLSizeMake(8u, 8u, 4u)];

        id<MTLBuffer> rtmp = rc;
        rc = rp;
        rp = rtmp;
        if (do_rec) {
            id<MTLBuffer> stmp = s_hi;
            s_hi = s_mid;
            s_mid = stmp;
        }
    }

    p_rtm_norm NP = {d->nx,
                     d->ny,
                     d->nz,
                     d->pml_x,
                     d->pml_y,
                     d->pml_z,
                     d->illum_eps > 0.0f ? d->illum_eps : 1.0e-6f,
                     (unnorm ? 1u : 0u) | (call->buf[5] != nil ? 2u : 0u)};
    [enc setComputePipelineState:c->rtm_norm];
    [enc setBuffer:call->buf[4] offset:call->off[4] atIndex:0u];
    [enc setBuffer:il_b offset:il_off atIndex:1u];
    [enc setBuffer:sc->_state offset:0u atIndex:2u];
    [enc setBytes:&NP length:sizeof NP atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake((d->nx + 7u) >> 3, (d->ny + 7u) >> 3,
                                          (d->nz + 3u) >> 2)
        threadsPerThreadgroup:MTLSizeMake(8u, 8u, 4u)];

    if (want_stats || sum_b != nil) {
        enc_scan_max(enc, c, call->buf[4], call->off[4], ncells, 0u,
                     sc->_state);
        if (need_illum) {
            enc_scan_max(enc, c, il_b, il_off, ncells, 1u, sc->_state);
        }
        enc_set_l2_scale(enc, c, sc->_state, 1u);
        enc_scan_l2(enc, c, call->buf[4], call->off[4], ncells, sc->_state);
        enc_write_summary(enc, c, sc->_state, sum_b, sum_off, GEO_OP_RTM);
    }
    [enc endEncoding];
    return BM_OK;
}

// Iteration cap for the eikonal sweep: explicit from the descriptor, otherwise
// two sweeps per brick face plus a small pad, capped at 512.
static uint32_t eikonal_max_iters(const bm_geo_eikonal_desc *d, uint32_t nbx,
                                  uint32_t nby, uint32_t nbz)
{
    uint32_t max_it = d->max_iters;
    if (max_it == 0u) {
        max_it = (nbx + nby + nbz) * 2u + 8u;
        if (max_it > 512u) max_it = 512u;
    }
    return max_it;
}

// One command buffer's worth of an eikonal solve: the sweep range [it_begin,
// it_end). `first` emits the setup kernels (state, sources, brick arming) and
// `last` emits the tail (statistics and the check flag that keeps the final
// delta). A converged sweep is a no-op, so splitting the range across command
// buffers cannot change the field.
static bm_status encode_eikonal(bm_gpu_geo *ctx, id<MTLCommandBuffer> cb,
                                BmGeoScratch *sc, const geo_call *call,
                                int want_stats, id<MTLBuffer> sum_b,
                                size_t sum_off, uint32_t it_begin,
                                uint32_t it_end, int first, int last)
{
    const bm_geo_eikonal_desc *d = (const bm_geo_eikonal_desc *)call->desc;
    geo_gpu_cache *c = ctx->cache;
    bm_status st = check_pso_tg(c->init_state, 1u);
    if (st == BM_OK) st = check_pso_tg(c->zero_u32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->val_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->val_xyz, 256u);
    if (st == BM_OK) st = check_pso_tg(c->scan_max, 256u);
    if (st == BM_OK) st = check_pso_tg(c->write_summary, 1u);
    if (st == BM_OK) st = check_pso_tg(c->eik_init_vol, 256u);
    if (st == BM_OK) st = check_pso_tg(c->eik_init_src, 256u);
    if (st == BM_OK) st = check_pso_tg(c->eik_arm, 1u);
    if (st == BM_OK) st = check_pso_tg(c->eik_brick_pass, 256u);
    if (st == BM_OK) st = check_pso_tg(c->eik_check, 1u);
    if (st != BM_OK) return st;

    const uint64_t ncells = (uint64_t)d->nx * d->ny * d->nz;
    const uint32_t nbx = (d->nx + 7u) >> 3;
    const uint32_t nby = (d->ny + 7u) >> 3;
    const uint32_t nbz = (d->nz + 7u) >> 3;
    const uint64_t nbricks = (uint64_t)nbx * nby * nbz;

    if (!ensure_shared(&sc->_state, ctx->dev, sizeof(gpu_geo_state)) ||
        !ensure_priv(sc, ctx->dev, GEO_SC_RTM_SP, (size_t)ncells) ||
        !ensure_priv(sc, ctx->dev, GEO_SC_RTM_SC,
                     (size_t)(nbricks * sizeof(uint32_t))) ||
        !ensure_priv(sc, ctx->dev, GEO_SC_RTM_RP, 64u)) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> pin_b = sc->_priv[GEO_SC_RTM_SP];
    id<MTLBuffer> act_b = sc->_priv[GEO_SC_RTM_SC];
    id<MTLBuffer> ind_b = sc->_priv[GEO_SC_RTM_RP];

    const float tol = d->tol > 0.0f ? d->tol : 1.0e-5f;
    const uint32_t nb_flag =
        (d->flags & BM_GEO_EIKONAL_INIT_NEIGHBORHOOD) != 0u ? 1u : 0u;
    const uint32_t t0_flag = call->buf[2] != nil ? 4u : 0u;
    p_eik EP = {d->nx,
                d->ny,
                d->nz,
                nbx,
                nby,
                nbz,
                d->n_src,
                0u,
                nb_flag | t0_flag,
                d->dx,
                d->dy,
                d->dz,
                1.0f / (d->dx * d->dx),
                1.0f / (d->dy * d->dy),
                1.0f / (d->dz * d->dz),
                tol};

    if (first) {
        enc_init_state(enc, c, sc->_state);
        enc_val_f32(enc, c, call->buf[0], call->off[0], ncells, 2u, 0.0f,
                    sc->_state);
        enc_val_xyz(enc, c, call->buf[1], call->off[1], d->n_src, d->nx, d->ny,
                    d->nz, sc->_state);
        if (call->buf[2] != nil) {
            enc_val_f32(enc, c, call->buf[2], call->off[2], d->n_src, 3u, 0.0f,
                        sc->_state);
        }

        enc_zero_u32(enc, c, act_b, 0u, nbricks);

        [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:0u];
        [enc setBuffer:pin_b offset:0u atIndex:1u];
        [enc setBuffer:sc->_state offset:0u atIndex:2u];
        [enc setBytes:&ncells length:sizeof ncells atIndex:3u];
        disp_1d(enc, c->eik_init_vol, ncells, 256u);

        [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
        [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:1u];
        [enc setBuffer:call->buf[2] != nil ? call->buf[2] : c->ro_dummy
                offset:call->buf[2] != nil ? call->off[2] : 0u
               atIndex:2u];
        [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:3u];
        [enc setBuffer:pin_b offset:0u atIndex:4u];
        [enc setBuffer:act_b offset:0u atIndex:5u];
        [enc setBuffer:sc->_state offset:0u atIndex:6u];
        [enc setBytes:&EP length:sizeof EP atIndex:7u];
        disp_1d_exact(enc, c->eik_init_src, d->n_src, 256u);

        [enc setComputePipelineState:c->eik_arm];
        [enc setBuffer:sc->_state offset:0u atIndex:0u];
        [enc setBuffer:ind_b offset:0u atIndex:1u];
        [enc setBytes:&EP length:sizeof EP atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }

    for (uint32_t it = it_begin; it < it_end; it++) {
        for (uint32_t col = 0u; col < 2u; col++) {
            EP.color = col;
            EP.flags = nb_flag;
            [enc setComputePipelineState:c->eik_brick_pass];
            [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
            [enc setBuffer:call->buf[3] offset:call->off[3] atIndex:1u];
            [enc setBuffer:pin_b offset:0u atIndex:2u];
            [enc setBuffer:act_b offset:0u atIndex:3u];
            [enc setBuffer:sc->_state offset:0u atIndex:4u];
            [enc setBytes:&EP length:sizeof EP atIndex:5u];
            [enc dispatchThreadgroupsWithIndirectBuffer:ind_b
                                   indirectBufferOffset:0u
                                  threadsPerThreadgroup:MTLSizeMake(8u, 8u, 4u)];
        }
        EP.flags = (last && it + 1u == it_end) ? 2u : 0u;
        [enc setComputePipelineState:c->eik_check];
        [enc setBuffer:sc->_state offset:0u atIndex:0u];
        [enc setBuffer:ind_b offset:0u atIndex:1u];
        [enc setBytes:&EP length:sizeof EP atIndex:2u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }

    if (last) {
        if (want_stats || sum_b != nil) {
            enc_scan_max(enc, c, call->buf[3], call->off[3], ncells, 0u,
                         sc->_state);
            enc_write_summary(enc, c, sc->_state, sum_b, sum_off,
                              GEO_OP_EIKONAL);
        } else {
            enc_val_f32(enc, c, call->buf[3], call->off[3], ncells, 0u, 0.0f,
                        sc->_state);
        }
    }
    [enc endEncoding];
    return BM_OK;
}

// Eikonal on the GPU, one command buffer per segment of sweeps, so the host can
// read geo_eik_check's converged flag back and stop encoding the rest of
// max_iters. The sweeps are no-ops past convergence, so the field, the reported
// iteration count and the final delta are the ones encoding everything gave.
static bm_status run_gpu_eikonal_locked(bm_gpu_geo *ctx, const geo_call *call,
                                        int force_ts, void *info,
                                        double *gpu_ns,
                                        gpu_geo_state *state_out,
                                        uint64_t *t_done)
{
    BmGeoScratch *sc = ctx->sync_scratch;
    const bm_geo_eikonal_desc *d = (const bm_geo_eikonal_desc *)call->desc;
    const uint32_t nbx = (d->nx + 7u) >> 3;
    const uint32_t nby = (d->ny + 7u) >> 3;
    const uint32_t nbz = (d->nz + 7u) >> 3;
    const uint32_t max_it = eikonal_max_iters(d, nbx, nby, nbz);
    const int want_stats = (info != NULL);
    const int want_ts = (force_ts != 0 || info != NULL);

    *gpu_ns = 0.0;
    uint32_t it_begin = 0u;
    uint32_t seg = GEO_EIK_SEG_FIRST;
    int finished = 0;

    while (it_begin < max_it) {
        uint32_t it_end = it_begin + seg;
        if (it_end < it_begin || it_end > max_it) it_end = max_it;
        const int last = (it_end == max_it) ? 1 : 0;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        bm_status st = encode_eikonal(ctx, cb, sc, call, want_stats, nil, 0u,
                                      it_begin, it_end, it_begin == 0u, last);
        if (st != BM_OK) return st;

        double seg_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, force_ts,
                                    want_ts ? &seg_ns : NULL, t_done);
        if (st != BM_OK) return st;
        if (want_ts) *gpu_ns += seg_ns;

        finished = last;
        it_begin = it_end;
        if (last) break;
        if (((const gpu_geo_state *)sc->_state.contents)->converged != 0u) {
            break;
        }
        seg *= 2u;
        if (seg > GEO_EIK_SEG_MAX) seg = GEO_EIK_SEG_MAX;
    }

    if (!finished) {
        // Converged inside a segment: the statistics still have to run.
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        bm_status st = encode_eikonal(ctx, cb, sc, call, want_stats, nil, 0u,
                                      it_begin, it_begin, 0, 1);
        if (st != BM_OK) return st;
        double seg_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, force_ts,
                                    want_ts ? &seg_ns : NULL, t_done);
        if (st != BM_OK) return st;
        if (want_ts) *gpu_ns += seg_ns;
    }

    memcpy(state_out, sc->_state.contents, sizeof *state_out);
    return err_to_status(state_out->err);
}

static bm_status encode_kirchhoff(bm_gpu_geo *ctx, id<MTLCommandBuffer> cb,
                                  BmGeoScratch *sc, const geo_call *call,
                                  uint32_t z_start, uint32_t z_end,
                                  int want_stats, id<MTLBuffer> sum_b,
                                  size_t sum_off)
{
    const bm_geo_kirchhoff_desc *d = (const bm_geo_kirchhoff_desc *)call->desc;
    geo_gpu_cache *c = ctx->cache;
    bm_status st = check_pso_tg(c->init_state, 1u);
    if (st == BM_OK) st = check_pso_tg(c->val_f32, 256u);
    if (st == BM_OK) st = check_pso_tg(c->val_tti, 256u);
    if (st == BM_OK) st = check_pso_tg(c->scan_max, 256u);
    if (st == BM_OK) st = check_pso_tg(c->set_l2_scale, 1u);
    if (st == BM_OK) st = check_pso_tg(c->scan_l2, 256u);
    if (st == BM_OK) st = check_pso_tg(c->write_summary, 1u);
    if (st == BM_OK) st = check_pso_tg(c->kirch_zrange, 256u);
    if (st != BM_OK) return st;

    if (!ensure_shared(&sc->_state, ctx->dev, sizeof(gpu_geo_state))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    const uint64_t plane = (uint64_t)d->nx * d->ny;
    const uint64_t ncells = plane * d->nz;
    const uint64_t z_off_f = (uint64_t)z_start * plane;
    const uint64_t z_cnt = (uint64_t)(z_end - z_start) * plane;

    enc_init_state(enc, c, sc->_state);
    enc_val_f32(enc, c, call->buf[0], call->off[0],
                (uint64_t)d->n_traces * d->n_samples, 0u, 0.0f, sc->_state);
    enc_val_f32(enc, c, call->buf[1], call->off[1], (uint64_t)d->n_traces * 3u,
                0u, 0.0f, sc->_state);
    enc_val_f32(enc, c, call->buf[2], call->off[2], (uint64_t)d->n_traces * 3u,
                0u, 0.0f, sc->_state);
    if (d->tt_mode == BM_GEO_TT_STRAIGHT_RAY) {
        if (call->buf[3] != nil) {
            enc_val_f32(enc, c, call->buf[3],
                        call->off[3] + (size_t)(z_off_f * sizeof(float)), z_cnt,
                        4u, 0.0f, sc->_state);
        }
    } else {
        p_val_tti TP = {d->n_traces, d->n_tt_tables, 0u, 0u};
        [enc setBuffer:call->buf[5] offset:call->off[5] atIndex:0u];
        [enc setBuffer:sc->_state offset:0u atIndex:1u];
        [enc setBytes:&TP length:sizeof TP atIndex:2u];
        disp_1d_exact(enc, c->val_tti, d->n_traces, 256u);
        for (uint32_t t = 0u; t < d->n_tt_tables; t++) {
            size_t toff =
                call->off[4] + (size_t)(((uint64_t)t * ncells + z_off_f) *
                                        sizeof(float));
            enc_val_f32(enc, c, call->buf[4], toff, z_cnt, 5u, 0.0f,
                        sc->_state);
        }
    }

    const float r_min =
        d->r_min > 0.0f ? d->r_min : fminf(d->dx, fminf(d->dy, d->dz));
    const float ap_max = d->aperture_max;
    const float ap_tap = d->aperture_taper;
    const float inv_ap_span =
        (ap_max > ap_tap)
            ? ((float)3.14159265358979323846 / (ap_max - ap_tap))
            : 0.0f;
    p_kirch KP = {d->nx,
                  d->ny,
                  d->nz,
                  z_start,
                  z_end,
                  d->n_traces,
                  d->n_samples,
                  d->n_tt_tables,
                  (uint32_t)d->tt_mode,
                  (uint32_t)d->interp,
                  d->flags,
                  call->buf[3] != nil ? 1u : 0u,
                  d->ox,
                  d->oy,
                  d->oz,
                  d->dx,
                  d->dy,
                  d->dz,
                  d->t0,
                  1.0f / d->dt,
                  d->v_const,
                  r_min,
                  ap_max,
                  ap_max * ap_max,
                  ap_tap,
                  ap_tap * ap_tap,
                  inv_ap_span,
                  0u};
    [enc setComputePipelineState:c->kirch_zrange];
    [enc setBuffer:call->buf[0] offset:call->off[0] atIndex:0u];
    [enc setBuffer:call->buf[1] offset:call->off[1] atIndex:1u];
    [enc setBuffer:call->buf[2] offset:call->off[2] atIndex:2u];
    [enc setBuffer:call->buf[3] != nil ? call->buf[3] : c->ro_dummy
            offset:call->buf[3] != nil ? call->off[3] : 0u
           atIndex:3u];
    [enc setBuffer:call->buf[4] != nil ? call->buf[4] : c->ro_dummy
            offset:call->buf[4] != nil ? call->off[4] : 0u
           atIndex:4u];
    [enc setBuffer:call->buf[5] != nil ? call->buf[5] : c->ro_dummy
            offset:call->buf[5] != nil ? call->off[5] : 0u
           atIndex:5u];
    [enc setBuffer:call->buf[6] offset:call->off[6] atIndex:6u];
    [enc setBuffer:sc->_state offset:0u atIndex:7u];
    [enc setBytes:&KP length:sizeof KP atIndex:8u];
    [enc dispatchThreadgroups:MTLSizeMake((d->nx + 15u) >> 4,
                                          (d->ny + 15u) >> 4,
                                          z_end - z_start)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    if (want_stats || sum_b != nil) {
        size_t out_off = call->off[6] + (size_t)(z_off_f * sizeof(float));
        enc_scan_max(enc, c, call->buf[6], out_off, z_cnt, 0u, sc->_state);
        enc_set_l2_scale(enc, c, sc->_state, 1u);
        enc_scan_l2(enc, c, call->buf[6], out_off, z_cnt, sc->_state);
        enc_write_summary(enc, c, sc->_state, sum_b, sum_off, GEO_OP_KIRCHHOFF);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_op(bm_gpu_geo *ctx, id<MTLCommandBuffer> cb,
                           BmGeoScratch *sc, const geo_call *call,
                           uint32_t gpu_items, int want_stats,
                           id<MTLBuffer> sum_b, size_t sum_off)
{
    switch (call->op) {
    case GEO_OP_ACOUSTIC:
        return encode_acoustic(ctx, cb, sc, call, gpu_items, want_stats, sum_b,
                               sum_off);
    case GEO_OP_ELASTIC:
        return encode_elastic(ctx, cb, sc, call, want_stats, sum_b, sum_off);
    case GEO_OP_RTM:
        return encode_rtm(ctx, cb, sc, call, want_stats, sum_b, sum_off);
    case GEO_OP_EIKONAL:
        return encode_eikonal(ctx, cb, sc, call, want_stats, sum_b, sum_off,
                              0u, eikonal_max_iters(
                                      (const bm_geo_eikonal_desc *)call->desc,
                                      (((const bm_geo_eikonal_desc *)call->desc)
                                               ->nx + 7u) >> 3,
                                      (((const bm_geo_eikonal_desc *)call->desc)
                                               ->ny + 7u) >> 3,
                                      (((const bm_geo_eikonal_desc *)call->desc)
                                               ->nz + 7u) >> 3),
                              1, 1);
    default:
        return encode_kirchhoff(ctx, cb, sc, call, 0u, gpu_items, want_stats,
                                sum_b, sum_off);
    }
}

// ---------------------------------------------------------------------------
// Adaptive Per-Shape Whole-Machine HETERO Calibration
// ---------------------------------------------------------------------------

static int call_supports_hetero_split(const geo_call *call)
{
    if (call->op == GEO_OP_KIRCHHOFF) {
        const bm_geo_kirchhoff_desc *d =
            (const bm_geo_kirchhoff_desc *)call->desc;
        return d->nz >= 2u;
    }
    if (call->op == GEO_OP_ACOUSTIC) {
        const bm_geo_acoustic_desc *d =
            (const bm_geo_acoustic_desc *)call->desc;
        return d->n_shots >= 2u;
    }
    return 0;
}

static uint64_t call_shape_key(const geo_call *call)
{
    uint64_t h = (uint64_t)(call->op + 1);
    switch (call->op) {
    case GEO_OP_ACOUSTIC: {
        const bm_geo_acoustic_desc *d =
            (const bm_geo_acoustic_desc *)call->desc;
        h = mix_key(h, ((uint64_t)d->nx << 32) | d->ny);
        h = mix_key(h, ((uint64_t)d->nz << 32) | d->n_steps);
        h = mix_key(h, ((uint64_t)d->n_shots << 32) | d->n_rec);
        h = mix_key(h, ((uint64_t)d->pml_x << 32) | d->pml_y);
        h = mix_key(h, ((uint64_t)d->pml_z << 32) | d->flags);
        h = mix_key(h, (call->buf[3] != nil ? 1ull : 0ull) |
                           (call->buf[7] != nil ? 2ull : 0ull));
        break;
    }
    case GEO_OP_KIRCHHOFF: {
        const bm_geo_kirchhoff_desc *d =
            (const bm_geo_kirchhoff_desc *)call->desc;
        h = mix_key(h, ((uint64_t)d->nx << 32) | d->ny);
        h = mix_key(h, ((uint64_t)d->nz << 32) | d->n_traces);
        h = mix_key(h, ((uint64_t)d->n_samples << 32) | d->n_tt_tables);
        h = mix_key(h, ((uint64_t)d->tt_mode << 32) | (uint64_t)d->interp);
        h = mix_key(h, ((uint64_t)d->flags << 32) |
                           (call->buf[3] != nil ? 1ull : 0ull));
        h = mix_key(h, (f32_bits(d->aperture_max) << 32) |
                           f32_bits(d->aperture_taper));
        break;
    }
    default:
        h = mix_key(h, call->total_items);
        break;
    }
    return finish_key(h);
}

static double call_item_work(const geo_call *call)
{
    switch (call->op) {
    case GEO_OP_ACOUSTIC: {
        const bm_geo_acoustic_desc *d =
            (const bm_geo_acoustic_desc *)call->desc;
        return (double)d->nx * (double)d->ny * (double)d->nz *
               (double)d->n_steps * 45.0;
    }
    case GEO_OP_ELASTIC: {
        const bm_geo_elastic_desc *d = (const bm_geo_elastic_desc *)call->desc;
        return (double)d->nx * (double)d->ny * (double)d->n_steps * 180.0;
    }
    case GEO_OP_RTM: {
        const bm_geo_rtm_desc *d = (const bm_geo_rtm_desc *)call->desc;
        return (double)d->nx * (double)d->ny * (double)d->n_steps * 140.0;
    }
    case GEO_OP_EIKONAL: {
        const bm_geo_eikonal_desc *d = (const bm_geo_eikonal_desc *)call->desc;
        return (double)d->nx * (double)d->ny * 400.0;
    }
    default: {
        const bm_geo_kirchhoff_desc *d =
            (const bm_geo_kirchhoff_desc *)call->desc;
        return (double)d->nx * (double)d->ny * (double)d->n_traces * 35.0;
    }
    }
}

static uint64_t call_split_step(const geo_call *call)
{
    if (call->op == GEO_OP_KIRCHHOFF) {
        const bm_geo_kirchhoff_desc *d =
            (const bm_geo_kirchhoff_desc *)call->desc;
        uint64_t plane_bytes = (uint64_t)d->nx * (uint64_t)d->ny * 4ull;
        return cacheline_step_u64(plane_bytes);
    }
    if (call->op == GEO_OP_ACOUSTIC) {
        const bm_geo_acoustic_desc *d =
            (const bm_geo_acoustic_desc *)call->desc;
        uint64_t vol_bytes =
            (uint64_t)d->nx * (uint64_t)d->ny * (uint64_t)d->nz * 4ull;
        uint64_t step = cacheline_step_u64(vol_bytes);
        if (d->n_rec > 0u) {
            uint64_t tr_bytes =
                (uint64_t)d->n_rec * (uint64_t)d->n_steps * 4ull;
            step = lcm_u64(step, cacheline_step_u64(tr_bytes));
        }
        return step;
    }
    return 1ull;
}

static uint32_t choose_hetero_gpu_items(uint32_t total, double frac,
                                        uint64_t step, int pinned_user)
{
    if (total == 0u || step == 0ull || step >= (uint64_t)total) return total;
    if (!pinned_user) {
        if (frac <= 0.0) return 0u;
        if (frac >= 1.0) return total;
    }
    uint64_t g = (uint64_t)llround(frac * (double)total);
    g = ((g + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > (uint64_t)total - step) g = ((uint64_t)total / step - 1ull) * step;
    if (g == 0ull || g >= (uint64_t)total) return pinned_user ? (uint32_t)step : total;
    return (uint32_t)g;
}

static double hetero_choose_frac(bm_gpu_geo *ctx, int op, uint64_t key,
                                 double total_work, double default_frac)
{
    if (ctx->user_split_frac > 0.0f) return (double)ctx->user_split_frac;
    geo_hetero_state *tr = &ctx->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = default_frac;
    }
    if (tr->calls < GEO_HETERO_CAL_CALLS) {
        return tr->gpu_frac;
    }
    if (tr->recal != 0u) {
        // Periodic 64-call probe: always exercise a split even if previously CPU/GPU.
        double probe = tr->gpu_frac;
        if (probe < GEO_HETERO_MIN_FRAC) probe = GEO_HETERO_MIN_FRAC;
        if (probe > GEO_HETERO_MAX_FRAC) probe = GEO_HETERO_MAX_FRAC;
        return probe;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        // Host-completion-time balance: launch + f*W/r_g = (1-f)*W/r_c.
        double denom = 1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate;
        double f = (total_work / tr->cpu_rate - tr->gpu_launch_ns) /
                   (total_work * denom);
        if (f <= 0.08) return 0.0;
        if (f >= 0.96) return 1.0;
        if (f < GEO_HETERO_MIN_FRAC) f = GEO_HETERO_MIN_FRAC;
        if (f > GEO_HETERO_MAX_FRAC) f = GEO_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > GEO_HETERO_HYSTERESIS) tr->gpu_frac = f;
        return tr->gpu_frac;
    }
    return tr->gpu_frac;
}

static int want_hetero_cal_wait(const bm_gpu_geo *ctx, int op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return 0;
    const geo_hetero_state *tr = &ctx->hetero[op];
    return tr->key != key || tr->calls < GEO_HETERO_CAL_CALLS || tr->recal != 0u;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb,
                                      uint64_t wall_ns, uint64_t gpu_ns,
                                      uint64_t cpu_ns)
{
    (void)cb;
    uint64_t oh = 0ull;
    if (wall_ns > gpu_ns && wall_ns > cpu_ns) oh = wall_ns - gpu_ns;
    if (oh > GEO_HETERO_OH_CAP_NS) oh = GEO_HETERO_OH_CAP_NS;
    return oh;
}

static void hetero_record(bm_gpu_geo *ctx, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, int used_wait_ts,
                          int path, uint64_t wall_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    geo_hetero_state *tr = &ctx->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = 0.75;
    }
    if (used_wait_ts) {
        if (gpu_work > 0.0 && gpu_ns > 0ull) {
            double r = gpu_work / (double)gpu_ns;
            if (tr->gpu_rate <= 0.0 || r > tr->gpu_rate * GEO_HETERO_SNAP_RATIO) {
                tr->gpu_rate = r;
            } else {
                tr->gpu_rate = (1.0 - GEO_HETERO_RATE_WEIGHT) * tr->gpu_rate +
                               GEO_HETERO_RATE_WEIGHT * r;
            }
        }
        if (cpu_work > 0.0 && cpu_ns > 0ull) {
            double r = cpu_work / (double)cpu_ns;
            if (tr->cpu_rate <= 0.0 || r > tr->cpu_rate * GEO_HETERO_SNAP_RATIO) {
                tr->cpu_rate = r;
            } else {
                tr->cpu_rate = (1.0 - GEO_HETERO_RATE_WEIGHT) * tr->cpu_rate +
                               GEO_HETERO_RATE_WEIGHT * r;
            }
        }
        if (gpu_ns > 0ull) {
            double l = (double)launch_ns;
            if (tr->gpu_launch_ns <= 0.0 ||
                l < tr->gpu_launch_ns / GEO_HETERO_SNAP_RATIO) {
                tr->gpu_launch_ns = l;
            } else {
                tr->gpu_launch_ns = 0.7 * tr->gpu_launch_ns + 0.3 * l;
            }
        }
    }
    if (wall_ns > 0ull && path >= 0 && path < 3) {
        double w = (double)wall_ns;
        tr->wall_ns[path] =
            tr->wall_ns[path] <= 0.0 ? w : (0.7 * tr->wall_ns[path] + 0.3 * w);
    }
    tr->calls += 1u;
    tr->recal = ((tr->calls & 63u) == 0u) ? 1u : 0u;
}

// ---------------------------------------------------------------------------
// Info Extraction & Pure-GPU Finiteness Parity
// ---------------------------------------------------------------------------

static bm_status fill_info_from_state(int op, const gpu_geo_state *s,
                                      double gpu_ns, void *info)
{
    if (info == NULL) return BM_OK;
    const double m0 = (double)state_f32(s->max_bits[0]);
    const double m1 = (double)state_f32(s->max_bits[1]);
    const double sc = (double)state_f32(s->scale_bits);
    const double sq = (double)state_f32(s->sum_bits);
    const double l2 = (sc > 0.0 && sq >= 0.0) ? (sc * sqrt(sq)) : 0.0;
    if (!isfinite(m0) || !isfinite(m1) || !isfinite(l2) || !isfinite(gpu_ns)) {
        return BM_ERR_NONFINITE;
    }
    switch (op) {
    case GEO_OP_ACOUSTIC: {
        bm_geo_acoustic_info *out = (bm_geo_acoustic_info *)info;
        out->max_abs_u = m0;
        out->l2_energy = l2;
        out->gpu_ns = gpu_ns;
        return BM_OK;
    }
    case GEO_OP_ELASTIC: {
        bm_geo_elastic_info *out = (bm_geo_elastic_info *)info;
        out->max_abs_vel = m0;
        out->max_abs_stress = m1;
        out->l2_energy = l2;
        out->gpu_ns = gpu_ns;
        return BM_OK;
    }
    case GEO_OP_RTM: {
        bm_geo_rtm_info *out = (bm_geo_rtm_info *)info;
        out->max_abs_image = m0;
        out->l2_image = l2;
        out->max_illum = m1;
        out->gpu_ns = gpu_ns;
        return BM_OK;
    }
    case GEO_OP_EIKONAL: {
        bm_geo_eikonal_info *out = (bm_geo_eikonal_info *)info;
        const double fd = (double)state_f32(s->delta_bits);
        if (!isfinite(fd)) return BM_ERR_NONFINITE;
        out->max_time = m0;
        out->final_delta = fd;
        out->iterations = s->iters;
        out->converged = (s->converged == 1u) ? 1u : 0u;
        out->gpu_ns = gpu_ns;
        return BM_OK;
    }
    default: {
        bm_geo_kirchhoff_info *out = (bm_geo_kirchhoff_info *)info;
        out->max_abs_image = m0;
        out->l2_image = l2;
        out->gpu_ns = gpu_ns;
        return BM_OK;
    }
    }
}

static inline float *fptr(const geo_call *c, int i)
{
    if (c->buf[i] == nil) return NULL;
    return (float *)((char *)c->buf[i].contents + c->off[i]);
}

static inline uint32_t *uptr(const geo_call *c, int i)
{
    if (c->buf[i] == nil) return NULL;
    return (uint32_t *)((char *)c->buf[i].contents + c->off[i]);
}

static bm_status cpu_full_op(const geo_call *c, const bm_geo_params *params,
                             void *info)
{
    switch (c->op) {
    case GEO_OP_ACOUSTIC:
        return bm_cpu_geo_acoustic_fdtd_f32(
            (const bm_geo_acoustic_desc *)c->desc, fptr(c, 0), fptr(c, 1),
            fptr(c, 2), uptr(c, 3), fptr(c, 4), uptr(c, 5), fptr(c, 6),
            fptr(c, 7), params, (bm_geo_acoustic_info *)info);
    case GEO_OP_ELASTIC:
        return bm_cpu_geo_elastic_fdtd_f32(
            (const bm_geo_elastic_desc *)c->desc, fptr(c, 0), fptr(c, 1),
            fptr(c, 2), fptr(c, 3), uptr(c, 4), fptr(c, 5), fptr(c, 6), params,
            (bm_geo_elastic_info *)info);
    case GEO_OP_RTM:
        return bm_cpu_geo_rtm_f32((const bm_geo_rtm_desc *)c->desc, fptr(c, 0),
                                  fptr(c, 1), uptr(c, 2), fptr(c, 3),
                                  fptr(c, 4), fptr(c, 5), params,
                                  (bm_geo_rtm_info *)info);
    case GEO_OP_EIKONAL:
        return bm_cpu_geo_eikonal3d_f32(
            (const bm_geo_eikonal_desc *)c->desc, fptr(c, 0), uptr(c, 1),
            fptr(c, 2), fptr(c, 3), params, (bm_geo_eikonal_info *)info);
    default:
        return bm_cpu_geo_kirchhoff_f32(
            (const bm_geo_kirchhoff_desc *)c->desc, fptr(c, 0), fptr(c, 1),
            fptr(c, 2), fptr(c, 3), fptr(c, 4), uptr(c, 5), fptr(c, 6), params,
            (bm_geo_kirchhoff_info *)info);
    }
}

static bm_status cpu_range_op(const geo_call *c, uint32_t start, uint32_t end,
                              uint32_t threads, double *mx_out, double *l2_out)
{
    if (c->op == GEO_OP_ACOUSTIC) {
        return bm_cpu_geo_acoustic_shots_range_f32(
            (const bm_geo_acoustic_desc *)c->desc, fptr(c, 0), fptr(c, 1),
            fptr(c, 2), uptr(c, 3), fptr(c, 4), uptr(c, 5), fptr(c, 6),
            fptr(c, 7), start, end, threads, 0, mx_out, l2_out);
    }
    return bm_cpu_geo_kirchhoff_zrange_f32(
        (const bm_geo_kirchhoff_desc *)c->desc, fptr(c, 0), fptr(c, 1),
        fptr(c, 2), fptr(c, 3), fptr(c, 4), uptr(c, 5), fptr(c, 6), start, end,
        threads, 0, mx_out, l2_out);
}

static bm_status run_gpu_locked(bm_gpu_geo *ctx, const geo_call *call,
                                int force_ts, void *info, double *gpu_ns,
                                gpu_geo_state *state_out, uint64_t *t_done)
{
    if (call->op == GEO_OP_EIKONAL) {
        return run_gpu_eikonal_locked(ctx, call, force_ts, info, gpu_ns,
                                      state_out, t_done);
    }
    BmGeoScratch *sc = ctx->sync_scratch;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    bm_status st =
        encode_op(ctx, cb, sc, call, call->total_items, info != NULL, nil, 0u);
    if (st != BM_OK) return st;
    *gpu_ns = 0.0;
    bm_status gst =
        commit_and_wait_locked(ctx, cb, force_ts,
                               (force_ts || info != NULL) ? gpu_ns : NULL,
                               t_done);
    if (gst != BM_OK) return gst;
    memcpy(state_out, sc->_state.contents, sizeof *state_out);
    return err_to_status(state_out->err);
}

static bm_status run_sync(bm_gpu_geo *ctx, geo_call *call,
                          const bm_geo_params *params, void *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_geo_params_check(params);
    if (st != BM_OK) return st;
    st = validate_call(call, nil, 0u);
    if (st != BM_OK) return st;

    const int any_priv = call_any_private(call);
    if ((ctx->mode == BM_GEO_CPU || ctx->mode == BM_GEO_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const double item_work = call_item_work(call);
    const double work = item_work * (double)call->total_items;
    bm_geo_mode eff = ctx->mode;
    if (eff == BM_GEO_AUTO) {
        eff = (!any_priv && work < GEO_AUTO_MIN_GPU_WORK) ? BM_GEO_CPU
                                                          : BM_GEO_GPU;
    }
    if (eff == BM_GEO_CPU) return cpu_full_op(call, params, info);

    const uint32_t threads = params ? params->threads : 0u;
    const int op = call->op;

    pthread_mutex_lock(&ctx->lock);
    if (eff == BM_GEO_HETERO && call_supports_hetero_split(call)) {
        const uint64_t key = call_shape_key(call);
        const double def_frac = (op == GEO_OP_KIRCHHOFF) ? 0.78 : 0.75;
        const double frac = hetero_choose_frac(ctx, op, key, work, def_frac);
        const int cal_wait = want_hetero_cal_wait(ctx, op, key);
        const int pinned = ctx->user_split_frac > 0.0f;

        if (!pinned && frac <= 0.0) {
            pthread_mutex_unlock(&ctx->lock);
            const uint64_t t0 = bm_cpu_now_ns();
            bm_status cst = cpu_full_op(call, params, info);
            const uint64_t t1 = bm_cpu_now_ns();
            pthread_mutex_lock(&ctx->lock);
            if (cst == BM_OK) {
                hetero_record(ctx, op, key, 0.0, work, 0ull, t1 - t0, 0ull, 1,
                              GEO_PATH_CPU, info == NULL ? t1 - t0 : 0ull);
            }
            pthread_mutex_unlock(&ctx->lock);
            return cst;
        }

        const uint64_t step = call_split_step(call);
        const uint32_t g =
            choose_hetero_gpu_items(call->total_items, frac, step, pinned);
        if (g > 0u && g < call->total_items) {
            const uint64_t t0 = bm_cpu_now_ns();
            BmGeoScratch *sc = ctx->sync_scratch;
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = encode_op(ctx, cb, sc, call, g, info != NULL, nil, 0u);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const int want_ts = cal_wait || info != NULL;
            const uint64_t sig = want_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            double c_mx = 0.0, c_l2 = 0.0;
            const uint64_t t_c0 = bm_cpu_now_ns();
            bm_status cst =
                cpu_range_op(call, g, call->total_items, threads, &c_mx, &c_l2);
            const uint64_t t_c1 = bm_cpu_now_ns();

            double gpu_ns = 0.0;
            bm_status gst = BM_OK;
            if (sig != 0ull) {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
            } else {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else {
                    CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                    gpu_ns = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                }
            }
            const uint64_t t_g1 = bm_cpu_now_ns();
            if (gst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return gst;
            }

            gpu_geo_state gs_state;
            memcpy(&gs_state, sc->_state.contents, sizeof gs_state);
            bm_status fst = merge_status(err_to_status(gs_state.err), cst);
            if (fst == BM_OK && info != NULL) {
                double g_mx = (double)state_f32(gs_state.max_bits[0]);
                double g_sc = (double)state_f32(gs_state.scale_bits);
                double g_sq = (double)state_f32(gs_state.sum_bits);
                double g_l2 =
                    (g_sc > 0.0 && g_sq >= 0.0) ? (g_sc * sqrt(g_sq)) : 0.0;
                double tot_mx = g_mx > c_mx ? g_mx : c_mx;
                double tot_l2 = hypot(g_l2, c_l2);
                if (!isfinite(tot_mx) || !isfinite(tot_l2) ||
                    !isfinite(gpu_ns)) {
                    fst = BM_ERR_NONFINITE;
                } else if (op == GEO_OP_ACOUSTIC) {
                    bm_geo_acoustic_info *ai = (bm_geo_acoustic_info *)info;
                    ai->max_abs_u = tot_mx;
                    ai->l2_energy = tot_l2;
                    ai->gpu_ns = gpu_ns;
                } else {
                    bm_geo_kirchhoff_info *ki = (bm_geo_kirchhoff_info *)info;
                    ki->max_abs_image = tot_mx;
                    ki->l2_image = tot_l2;
                    ki->gpu_ns = gpu_ns;
                }
            }
            if (fst == BM_OK) {
                const uint64_t gns_u = (uint64_t)gpu_ns;
                const uint64_t cns_u = t_c1 - t_c0;
                const uint64_t lns =
                    (sig == 0ull) ? measure_gpu_launch_ns(cb, t_g1 - t_c0,
                                                          gns_u, cns_u)
                                  : 0ull;
                hetero_record(ctx, op, key, (double)g * item_work,
                              (double)(call->total_items - g) * item_work,
                              gns_u, cns_u, lns, sig == 0ull, GEO_PATH_SPLIT,
                              info == NULL ? t_g1 - t0 : 0ull);
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Fallback to pure GPU inside HETERO (still updates recal counter!).
        double gpu_ns = 0.0;
        gpu_geo_state gs_state;
        uint64_t t_done = 0ull;
        const uint64_t t0 = bm_cpu_now_ns();
        bm_status gst = run_gpu_locked(ctx, call, cal_wait, info, &gpu_ns,
                                       &gs_state, &t_done);
        if (gst == BM_OK && info != NULL) {
            gst = fill_info_from_state(op, &gs_state, gpu_ns, info);
        }
        if (gst == BM_OK) {
            const uint64_t gns_u = (uint64_t)gpu_ns;
            const uint64_t wns = t_done > t0 ? t_done - t0 : 0ull;
            const uint64_t lns = (cal_wait || info != NULL) && wns > gns_u
                                     ? (wns - gns_u)
                                     : 0ull;
            hetero_record(ctx, op, key, work, 0.0, gns_u, 0ull, lns,
                          cal_wait || info != NULL, GEO_PATH_GPU,
                          info == NULL ? wns : 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        return gst;
    }

    double gpu_ns = 0.0;
    gpu_geo_state gs_state;
    uint64_t t_done = 0ull;
    bm_status gst =
        run_gpu_locked(ctx, call, 0, info, &gpu_ns, &gs_state, &t_done);
    if (gst == BM_OK && info != NULL) {
        gst = fill_info_from_state(op, &gs_state, gpu_ns, info);
    }
    pthread_mutex_unlock(&ctx->lock);
    return gst;
}

static bm_status run_encode_public(bm_gpu_geo *ctx, void *cb_ptr,
                                   geo_call *call, void *sum_ptr,
                                   size_t sum_off, const bm_geo_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_geo_params_check(params);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_ptr;
    st = validate_call(call, sum_b, sum_off);
    if (st != BM_OK) return st;

    BmGeoScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;

    st = encode_op(ctx, cb, sc, call, call->total_items, sum_b != nil, sum_b,
                   sum_off);
    if (st == BM_OK) {
        sc.doneSig += 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
    }
    [ctx->encode_pool recycle:sc];
    return st;
}

// ---------------------------------------------------------------------------
// Public Lifecycle & Split Controls
// ---------------------------------------------------------------------------

bm_status bm_gpu_geo_create(void *device, void *queue, bm_geo_mode mode,
                            bm_gpu_geo **out, char *message,
                            size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_geo_mode");
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "command queue does not belong to device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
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
        if (ev == nil) {
            set_msg(message, message_size,
                    "failed to create Metal shared event");
            return BM_ERR_METAL;
        }
        geo_gpu_cache *cache = get_or_build_cache(dev, message, message_size);
        if (cache == NULL) return BM_ERR_METAL;

        BmGeoScratch *sync_sc = [[BmGeoScratch alloc] init];
        BmGeoScratchPool *pool = [[BmGeoScratchPool alloc] init];
        if (sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "out of memory for geo scratch pool");
            return BM_ERR_MEMORY;
        }

        bm_gpu_geo *ctx = (bm_gpu_geo *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_geo");
            return BM_ERR_MEMORY;
        }
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->event = ev;
        ctx->cache = cache;
        ctx->sync_scratch = sync_sc;
        ctx->encode_pool = pool;
        pthread_mutex_init(&ctx->lock, NULL);
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_geo_free(bm_gpu_geo *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->dev = nil;
        ctx->queue = nil;
        ctx->event = nil;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        free(ctx);
    }
}

bm_status bm_gpu_geo_set_split(bm_gpu_geo *ctx, float gpu_frac)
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
// Public Composable _encode APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_geo_acoustic_fdtd_f32_encode(
    bm_gpu_geo *ctx, void *cb, const bm_geo_acoustic_desc *desc, void *vp_buf,
    size_t vp_off, void *u_prev_buf, size_t u_prev_off, void *u_curr_buf,
    size_t u_curr_off, void *src_xyz_buf, size_t src_xyz_off,
    void *src_wavelet_buf, size_t src_wavelet_off, void *rec_xyz_buf,
    size_t rec_xyz_off, void *traces_out_buf, size_t traces_out_off,
    void *cpml_state_buf, size_t cpml_state_off, void *summary_buf,
    size_t summary_off, const bm_geo_params *params)
{
    @autoreleasepool {
        geo_call call = {.op = GEO_OP_ACOUSTIC,
                         .desc = desc,
                         .buf = {(__bridge id<MTLBuffer>)vp_buf,
                                 (__bridge id<MTLBuffer>)u_prev_buf,
                                 (__bridge id<MTLBuffer>)u_curr_buf,
                                 (__bridge id<MTLBuffer>)src_xyz_buf,
                                 (__bridge id<MTLBuffer>)src_wavelet_buf,
                                 (__bridge id<MTLBuffer>)rec_xyz_buf,
                                 (__bridge id<MTLBuffer>)traces_out_buf,
                                 (__bridge id<MTLBuffer>)cpml_state_buf},
                         .off = {vp_off, u_prev_off, u_curr_off, src_xyz_off,
                                 src_wavelet_off, rec_xyz_off, traces_out_off,
                                 cpml_state_off}};
        return run_encode_public(ctx, cb, &call, summary_buf, summary_off,
                                 params);
    }
}

bm_status bm_gpu_geo_elastic_fdtd_f32_encode(
    bm_gpu_geo *ctx, void *cb, const bm_geo_elastic_desc *desc,
    void *media_buf, size_t media_off, void *vel_buf, size_t vel_off,
    void *stress_buf, size_t stress_off, void *src_wavelet_buf,
    size_t src_wavelet_off, void *rec_xyz_buf, size_t rec_xyz_off,
    void *traces_out_buf, size_t traces_out_off, void *cpml_state_buf,
    size_t cpml_state_off, void *summary_buf, size_t summary_off,
    const bm_geo_params *params)
{
    @autoreleasepool {
        geo_call call = {.op = GEO_OP_ELASTIC,
                         .desc = desc,
                         .buf = {(__bridge id<MTLBuffer>)media_buf,
                                 (__bridge id<MTLBuffer>)vel_buf,
                                 (__bridge id<MTLBuffer>)stress_buf,
                                 (__bridge id<MTLBuffer>)src_wavelet_buf,
                                 (__bridge id<MTLBuffer>)rec_xyz_buf,
                                 (__bridge id<MTLBuffer>)traces_out_buf,
                                 (__bridge id<MTLBuffer>)cpml_state_buf, nil},
                         .off = {media_off, vel_off, stress_off,
                                 src_wavelet_off, rec_xyz_off, traces_out_off,
                                 cpml_state_off, 0u}};
        return run_encode_public(ctx, cb, &call, summary_buf, summary_off,
                                 params);
    }
}

bm_status bm_gpu_geo_rtm_f32_encode(
    bm_gpu_geo *ctx, void *cb, const bm_geo_rtm_desc *desc, void *vp_buf,
    size_t vp_off, void *src_wavelet_buf, size_t src_wavelet_off,
    void *rec_xyz_buf, size_t rec_xyz_off, void *rec_data_buf,
    size_t rec_data_off, void *image_out_buf, size_t image_out_off,
    void *illum_out_buf, size_t illum_out_off, void *summary_buf,
    size_t summary_off, const bm_geo_params *params)
{
    @autoreleasepool {
        geo_call call = {.op = GEO_OP_RTM,
                         .desc = desc,
                         .buf = {(__bridge id<MTLBuffer>)vp_buf,
                                 (__bridge id<MTLBuffer>)src_wavelet_buf,
                                 (__bridge id<MTLBuffer>)rec_xyz_buf,
                                 (__bridge id<MTLBuffer>)rec_data_buf,
                                 (__bridge id<MTLBuffer>)image_out_buf,
                                 (__bridge id<MTLBuffer>)illum_out_buf, nil,
                                 nil},
                         .off = {vp_off, src_wavelet_off, rec_xyz_off,
                                 rec_data_off, image_out_off, illum_out_off, 0u,
                                 0u}};
        return run_encode_public(ctx, cb, &call, summary_buf, summary_off,
                                 params);
    }
}

bm_status bm_gpu_geo_eikonal3d_f32_encode(
    bm_gpu_geo *ctx, void *cb, const bm_geo_eikonal_desc *desc,
    void *slowness_buf, size_t slowness_off, void *src_xyz_buf,
    size_t src_xyz_off, void *src_t0_buf, size_t src_t0_off,
    void *time_out_buf, size_t time_out_off, void *summary_buf,
    size_t summary_off, const bm_geo_params *params)
{
    @autoreleasepool {
        geo_call call = {.op = GEO_OP_EIKONAL,
                         .desc = desc,
                         .buf = {(__bridge id<MTLBuffer>)slowness_buf,
                                 (__bridge id<MTLBuffer>)src_xyz_buf,
                                 (__bridge id<MTLBuffer>)src_t0_buf,
                                 (__bridge id<MTLBuffer>)time_out_buf, nil, nil,
                                 nil, nil},
                         .off = {slowness_off, src_xyz_off, src_t0_off,
                                 time_out_off, 0u, 0u, 0u, 0u}};
        return run_encode_public(ctx, cb, &call, summary_buf, summary_off,
                                 params);
    }
}

bm_status bm_gpu_geo_kirchhoff_f32_encode(
    bm_gpu_geo *ctx, void *cb, const bm_geo_kirchhoff_desc *desc,
    void *traces_buf, size_t traces_off, void *src_pos_buf, size_t src_pos_off,
    void *rec_pos_buf, size_t rec_pos_off, void *v_rms_buf, size_t v_rms_off,
    void *tt_tables_buf, size_t tt_tables_off, void *trace_tt_idx_buf,
    size_t trace_tt_idx_off, void *image_out_buf, size_t image_out_off,
    void *summary_buf, size_t summary_off, const bm_geo_params *params)
{
    @autoreleasepool {
        geo_call call = {.op = GEO_OP_KIRCHHOFF,
                         .desc = desc,
                         .buf = {(__bridge id<MTLBuffer>)traces_buf,
                                 (__bridge id<MTLBuffer>)src_pos_buf,
                                 (__bridge id<MTLBuffer>)rec_pos_buf,
                                 (__bridge id<MTLBuffer>)v_rms_buf,
                                 (__bridge id<MTLBuffer>)tt_tables_buf,
                                 (__bridge id<MTLBuffer>)trace_tt_idx_buf,
                                 (__bridge id<MTLBuffer>)image_out_buf, nil},
                         .off = {traces_off, src_pos_off, rec_pos_off,
                                 v_rms_off, tt_tables_off, trace_tt_idx_off,
                                 image_out_off, 0u}};
        return run_encode_public(ctx, cb, &call, summary_buf, summary_off,
                                 params);
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_geo_acoustic_fdtd_f32(
    bm_gpu_geo *ctx, const bm_geo_acoustic_desc *desc, void *vp_buf,
    void *u_prev_buf, void *u_curr_buf, void *src_xyz_buf,
    void *src_wavelet_buf, void *rec_xyz_buf, void *traces_out_buf,
    void *cpml_state_buf, const bm_geo_params *params,
    bm_geo_acoustic_info *info)
{
    @autoreleasepool {
        geo_call call = {.op = GEO_OP_ACOUSTIC,
                         .desc = desc,
                         .buf = {(__bridge id<MTLBuffer>)vp_buf,
                                 (__bridge id<MTLBuffer>)u_prev_buf,
                                 (__bridge id<MTLBuffer>)u_curr_buf,
                                 (__bridge id<MTLBuffer>)src_xyz_buf,
                                 (__bridge id<MTLBuffer>)src_wavelet_buf,
                                 (__bridge id<MTLBuffer>)rec_xyz_buf,
                                 (__bridge id<MTLBuffer>)traces_out_buf,
                                 (__bridge id<MTLBuffer>)cpml_state_buf}};
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_geo_elastic_fdtd_f32(
    bm_gpu_geo *ctx, const bm_geo_elastic_desc *desc, void *media_buf,
    void *vel_buf, void *stress_buf, void *src_wavelet_buf, void *rec_xyz_buf,
    void *traces_out_buf, void *cpml_state_buf, const bm_geo_params *params,
    bm_geo_elastic_info *info)
{
    @autoreleasepool {
        geo_call call = {.op = GEO_OP_ELASTIC,
                         .desc = desc,
                         .buf = {(__bridge id<MTLBuffer>)media_buf,
                                 (__bridge id<MTLBuffer>)vel_buf,
                                 (__bridge id<MTLBuffer>)stress_buf,
                                 (__bridge id<MTLBuffer>)src_wavelet_buf,
                                 (__bridge id<MTLBuffer>)rec_xyz_buf,
                                 (__bridge id<MTLBuffer>)traces_out_buf,
                                 (__bridge id<MTLBuffer>)cpml_state_buf, nil}};
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_geo_rtm_f32(bm_gpu_geo *ctx, const bm_geo_rtm_desc *desc,
                             void *vp_buf, void *src_wavelet_buf,
                             void *rec_xyz_buf, void *rec_data_buf,
                             void *image_out_buf, void *illum_out_buf,
                             const bm_geo_params *params,
                             bm_geo_rtm_info *info)
{
    @autoreleasepool {
        geo_call call = {.op = GEO_OP_RTM,
                         .desc = desc,
                         .buf = {(__bridge id<MTLBuffer>)vp_buf,
                                 (__bridge id<MTLBuffer>)src_wavelet_buf,
                                 (__bridge id<MTLBuffer>)rec_xyz_buf,
                                 (__bridge id<MTLBuffer>)rec_data_buf,
                                 (__bridge id<MTLBuffer>)image_out_buf,
                                 (__bridge id<MTLBuffer>)illum_out_buf, nil,
                                 nil}};
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_geo_eikonal3d_f32(bm_gpu_geo *ctx,
                                   const bm_geo_eikonal_desc *desc,
                                   void *slowness_buf, void *src_xyz_buf,
                                   void *src_t0_buf, void *time_out_buf,
                                   const bm_geo_params *params,
                                   bm_geo_eikonal_info *info)
{
    @autoreleasepool {
        geo_call call = {.op = GEO_OP_EIKONAL,
                         .desc = desc,
                         .buf = {(__bridge id<MTLBuffer>)slowness_buf,
                                 (__bridge id<MTLBuffer>)src_xyz_buf,
                                 (__bridge id<MTLBuffer>)src_t0_buf,
                                 (__bridge id<MTLBuffer>)time_out_buf, nil, nil,
                                 nil, nil}};
        return run_sync(ctx, &call, params, info);
    }
}

bm_status bm_gpu_geo_kirchhoff_f32(
    bm_gpu_geo *ctx, const bm_geo_kirchhoff_desc *desc, void *traces_buf,
    void *src_pos_buf, void *rec_pos_buf, void *v_rms_buf, void *tt_tables_buf,
    void *trace_tt_idx_buf, void *image_out_buf, const bm_geo_params *params,
    bm_geo_kirchhoff_info *info)
{
    @autoreleasepool {
        geo_call call = {.op = GEO_OP_KIRCHHOFF,
                         .desc = desc,
                         .buf = {(__bridge id<MTLBuffer>)traces_buf,
                                 (__bridge id<MTLBuffer>)src_pos_buf,
                                 (__bridge id<MTLBuffer>)rec_pos_buf,
                                 (__bridge id<MTLBuffer>)v_rms_buf,
                                 (__bridge id<MTLBuffer>)tt_tables_buf,
                                 (__bridge id<MTLBuffer>)trace_tt_idx_buf,
                                 (__bridge id<MTLBuffer>)image_out_buf, nil}};
        return run_sync(ctx, &call, params, info);
    }
}
