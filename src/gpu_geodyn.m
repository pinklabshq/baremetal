// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/geodyn.h>
#include <baremetal/timing.h>

#define GEO_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_geodyn.c for zero-copy concurrent HETERO
GEO_HIDDEN uint32_t bm_geodyn_pcores(void);
GEO_HIDDEN bm_status bm_geodyn_cpu_okada_range(
    const float *obs_xyz_in, const float *faults_in, float *disp_out,
    float *grad_out, float *stress_out, float *cfs_out,
    const bm_geodyn_okada_params *params, uint32_t o0, uint32_t o1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
GEO_HIDDEN bm_status bm_geodyn_cpu_viscoelastic_range(
    const float *patch_cfg_in, const float *strain_rate_in, float *stress_out,
    float *mu_out, float *vel_out, float *state_out,
    const bm_geodyn_viscoelastic_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);

#define GEO_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define GEO_POOL_KEEP 8u
#define GEO_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define GEO_SUM_BYTES ((size_t)BM_GEODYN_SUMMARY_WORDS * sizeof(uint32_t))
#define GEO_ST_NONFINITE 1u
#define GEO_ST_RANGE 2u

#define GEO_PI_F 3.14159265358979323846f
#define GEO_HALF_PI_F 1.57079632679489661923f
#define GEO_TWO_PI_F 6.28318530717958647692f

#define GEO_HETERO_CAL_CALLS 5u
#define GEO_HETERO_WINDOW 64u
#define GEO_HETERO_ALONE_TICK 32u
#define GEO_HETERO_MIN_FRAC 0.10
#define GEO_HETERO_MAX_FRAC 0.98
#define GEO_HETERO_HYSTERESIS 0.03
#define GEO_HETERO_RATE_ALPHA 0.50
#define GEO_HETERO_SNAP_RATIO 1.25
#define GEO_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_geodyn_mode m)
{
    return m >= BM_GEODYN_AUTO && m <= BM_GEODYN_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// Device match, 4-byte alignment, bounds, and 32-bit offset wraparound guard.
static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct geo_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} geo_mtl_range;

static inline int mtl_ranges_overlap(geo_mtl_range a, geo_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const geo_mtl_range *outs, size_t n_outs,
                              const geo_mtl_range *ins, size_t n_ins)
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

static inline uint32_t div_up(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & GEO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & GEO_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline double merge_ssq_rms(float g_sc, float g_ss, double c_sc,
                                   double c_ss, size_t total_n)
{
    if (total_n == 0u) return 0.0;
    double a_sc = (double)g_sc, a_ss = (double)g_ss;
    if (!isfinite(a_sc) || !isfinite(a_ss) || !isfinite(c_sc) ||
        !isfinite(c_ss)) {
        return 0.0;
    }
    if (a_sc == 0.0) {
        return c_sc > 0.0 ? c_sc * sqrt(c_ss / (double)total_n) : 0.0;
    }
    if (c_sc == 0.0) return a_sc * sqrt(a_ss / (double)total_n);
    if (a_sc >= c_sc) {
        double r = c_sc / a_sc;
        return a_sc * sqrt((a_ss + c_ss * (r * r)) / (double)total_n);
    }
    double r = a_sc / c_sc;
    return c_sc * sqrt((c_ss + a_ss * (r * r)) / (double)total_n);
}

typedef struct geo_out_stride {
    bm_geodyn_buf buf;
    uint64_t item_bytes;
} geo_out_stride;

// Choose split in [1, total - 1] nearest frac * total such that EVERY active
// output buffer has a 128-byte cacheline-disjoint boundary at item `split`.
static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const geo_out_stride *outs,
                                           size_t n_outs)
{
    if (total <= 1u || frac <= 0.0 || frac >= 1.0) return 0u;
    uint32_t target = (uint32_t)(frac * (double)total + 0.5);
    if (target < 1u) target = 1u;
    if (target >= total) target = total - 1u;

    for (uint32_t dist = 0u; dist < total; dist++) {
        uint32_t cands[2];
        uint32_t nc = 0u;
        if (dist == 0u) {
            cands[nc++] = target;
        } else {
            if (target + dist < total) cands[nc++] = target + dist;
            if (target > dist) cands[nc++] = target - dist;
        }
        for (uint32_t ci = 0u; ci < nc; ci++) {
            uint32_t s = cands[ci];
            int ok = 1;
            for (size_t k = 0u; k < n_outs; k++) {
                if (outs[k].buf.buf == NULL || outs[k].item_bytes == 0ull) {
                    continue;
                }
                id<MTLBuffer> mb = (__bridge id<MTLBuffer>)outs[k].buf.buf;
                uintptr_t addr = (uintptr_t)mb.contents + outs[k].buf.off +
                                 (uintptr_t)((uint64_t)s * outs[k].item_bytes);
                if ((addr & 127u) != 0u) {
                    ok = 0;
                    break;
                }
            }
            if (ok) return s;
        }
    }
    return 0u;
}

static inline const float *shared_f32_ro(bm_geodyn_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_geodyn_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

// ---------------------------------------------------------------------------
// Host / Device Shared Parameter & Status Structs
// ---------------------------------------------------------------------------

typedef struct GeoStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t aux_count;
    uint32_t reserved0;
    float total_val;
    float aux_val;
    float ssq_sc;
    float ssq_ss;
    float peak_val;
    float pad[7];
} GeoStatHost;

_Static_assert(sizeof(GeoStatHost) == 64u, "GeoStatHost must be 64 bytes");

typedef struct GeoStokesP {
    uint32_t nx, ny, nz, noslip;
    uint32_t mask, n_sweeps, pad0, pad1;
    float hx, hy, hz, wu;
    float wp, buoy_c, t_ref, kappa_t;
    float dt, pad2, pad3, pad4;
} GeoStokesP;

typedef struct GeoOkadaFault {
    float xf, yf, depth_c, half_l;
    float half_w, sphi, cphi, sd;
    float cd, u1, u2, u3i;
    uint32_t vert, pad0, pad1, pad2;
} GeoOkadaFault;

typedef struct GeoOkadaP {
    uint32_t o0, o1, nf, mask;
    // mask bits: 1=has_grad, 2=has_stress, 4=has_cfs, 8=need_met
    float lam, mu, alpha, f_1a;
    float f_a, f1, f2, fric_mu;
    float soft2, nx, ny, nz;
    float sx, sy, sz, pad0;
} GeoOkadaP;

typedef struct GeoFlexP {
    uint32_t nx, ny, n_iters, mask;
    // mask bits: 1=has_d_in, 2=clamped, 4=fixed_it, 8=has_mom, 16=has_str, 32=has_sum, 64=need_met
    float dx, dy, idx2, idy2;
    float kr, d_const, nu, young;
    float yield_s, tol, pad0, pad1;
} GeoFlexP;

typedef struct GeoSubP {
    uint32_t nx, ny, n_steps, mask;
    // mask bits: 1=custom_vel, 2=zero_vel, 4=has_hrad, 8=has_vx_o, 16=has_vz_o,
    //            32=has_hf, 64=has_geo, 128=has_sum, 256=need_met
    uint32_t bc[4];
    float dx, dz, dt, rho;
    float cp, k_cond, dip, v_slab;
    float h_op, shear_tau, shear_w, h_rad_u;
    float rx, rz, dtdx, dtdz;
    float half_dt_rcp, pad0, pad1, pad2;
} GeoSubP;

typedef struct GeoViscoP {
    uint32_t b0, b1, nt, max_nwt;
    uint32_t flags, mask, pad0, pad1;
    // mask bits: 1=has_sr, 2=has_vel, 4=has_state, 8=need_met
    float dt, rad_damp, pad2, pad3;
} GeoViscoP;

typedef struct GeoGiaP {
    uint32_t nx, ny, nt, n_sle;
    uint32_t mask, step, sle, commit_mode;
    // mask bits: 1=tv_ice, 2=has_iscale, 4=has_ocean, 8=two_mode,
    //            16=unif_tau, 32=has_hu, 64=has_hv, 128=has_sum, 256=need_met
    float lx, ly, dt, rho_i;
    float rho_w, rho_m, grav, grav_G;
    float rig_d, eta1, eta2, w1;
    float w2, tau_c, h_el, l_rat;
    float dkx, dky, geoid_c, pad0;
} GeoGiaP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source — Part 1:
// Common Status/SSQ/2D-FFT/Transpose + Pillars 1 (Stokes) & 2 (Okada)
// ---------------------------------------------------------------------------

static NSString *geodyn_metal_source_part1(void)
{
    return
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE     = 2u;\n"
        "constant float GEO_PI      = 3.14159265358979323846f;\n"
        "constant float GEO_HALF_PI = 1.57079632679489661923f;\n"
        "constant float GEO_TWO_PI  = 6.28318530717958647692f;\n"
        "constant float GEO_INV_2PI = 0.15915494309189533577f;\n"
        "\n"
        "struct GeoStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint aux_count;\n"
        "    uint reserved0;\n"
        "    float total_val;\n"
        "    float aux_val;\n"
        "    float ssq_sc;\n"
        "    float ssq_ss;\n"
        "    float peak_val;\n"
        "    float pad[7];\n"
        "};\n"
        "\n"
        "struct GeoStokesP {\n"
        "    uint nx, ny, nz, noslip;\n"
        "    uint mask, n_sweeps, pad0, pad1;\n"
        "    float hx, hy, hz, wu;\n"
        "    float wp, buoy_c, t_ref, kappa_t;\n"
        "    float dt, pad2, pad3, pad4;\n"
        "};\n"
        "\n"
        "struct GeoOkadaFault {\n"
        "    float xf, yf, depth_c, half_l;\n"
        "    float half_w, sphi, cphi, sd;\n"
        "    float cd, u1, u2, u3i;\n"
        "    uint vert, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct GeoOkadaP {\n"
        "    uint o0, o1, nf, mask;\n"
        "    float lam, mu, alpha, f_1a;\n"
        "    float f_a, f1, f2, fric_mu;\n"
        "    float soft2, nx, ny, nz;\n"
        "    float sx, sy, sz, pad0;\n"
        "};\n"
        "\n"
        "static inline void geo_set_st(device GeoStat *st, uint bits) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bits, memory_order_relaxed);\n"
        "}\n"
        "static inline bool geo_has_err(device GeoStat *st) {\n"
        "    return (atomic_load_explicit(&st->status_flags, memory_order_relaxed) &\n"
        "            (ST_NONFINITE | ST_RANGE)) != 0u;\n"
        "}\n"
        "\n"
        "static inline void ssq_add(thread float &sc, thread float &ss, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return;\n"
        "    if (!isfinite(ax)) { sc = ax; ss = 1.0f; return; }\n"
        "    if (!isfinite(sc)) return;\n"
        "    if (sc == 0.0f) { sc = ax; ss = 1.0f; }\n"
        "    else if (ax > sc) { float r = sc / ax; ss = 1.0f + ss * (r * r); sc = ax; }\n"
        "    else { float r = ax / sc; ss += r * r; }\n"
        "}\n"
        "static inline void ssq_merge(thread float &sc, thread float &ss, float bsc, float bss) {\n"
        "    if (bsc == 0.0f) return;\n"
        "    if (!isfinite(bsc) || !isfinite(bss)) { sc = bsc; ss = bss; return; }\n"
        "    if (!isfinite(sc)) return;\n"
        "    if (sc == 0.0f) { sc = bsc; ss = bss; }\n"
        "    else if (bsc >= sc) { float r = sc / bsc; ss = bss + ss * (r * r); sc = bsc; }\n"
        "    else { float r = bsc / sc; ss += bss * (r * r); }\n"
        "}\n"
        "static inline float harm4_safe(float e0, float e1, float e2, float e3) {\n"
        "    if (!isfinite(e0) || !isfinite(e1) || !isfinite(e2) || !isfinite(e3)) return 0.0f;\n"
        "    float m0 = e0 < e1 ? e0 : e1;\n"
        "    float m1 = e2 < e3 ? e2 : e3;\n"
        "    float mn = m0 < m1 ? m0 : m1;\n"
        "    if (mn <= 0.0f) return 0.0f;\n"
        "    float d = (mn / e0) + (mn / e1) + (mn / e2) + (mn / e3);\n"
        "    if (!isfinite(d) || d <= 0.0f) return 0.0f;\n"
        "    return 4.0f * (mn / d);\n"
        "}\n"
        "static inline float gpu_cbrt_pos(float x) {\n"
        "    if (!(x > 0.0f) || !isfinite(x)) return 0.0f;\n"
        "    int ex = 0;\n"
        "    float m = frexp(x, ex);\n"
        "    int q = ex / 3;\n"
        "    int r = ex - 3 * q;\n"
        "    if (r < 0) { r += 3; q -= 1; }\n"
        "    float ms = ldexp(m, r);\n"
        "    return ldexp(pow(ms, 1.0f / 3.0f), q);\n"
        "}\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float bb = s - a;\n"
        "    float e = (a - (s - bb)) + (b - bb);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    float2 t = df_two_sum(a.y, b.y);\n"
        "    s.y += t.x;\n"
        "    s = df_two_sum(s.x, s.y);\n"
        "    s.y += t.y;\n"
        "    return df_two_sum(s.x, s.y);\n"
        "}\n"
        "\n"
        "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                       constant uint &n [[buffer(1)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void k_val_finite_1d(device const float *a [[buffer(0)]],\n"
        "                            device GeoStat *st [[buffer(1)]],\n"
        "                            constant uint &n [[buffer(2)]],\n"
        "                            uint gid [[thread_position_in_grid]],\n"
        "                            uint gsz [[threads_per_grid]]) {\n"
        "    uint bad = 0u;\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        if (!isfinite(a[i])) bad = ST_NONFINITE;\n"
        "    }\n"
        "    if (bad != 0u) geo_set_st(st, bad);\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(device const GeoStat *st [[buffer(0)]],\n"
        "                            device uint *out [[buffer(1)]],\n"
        "                            constant uint2 &meta [[buffer(2)]]) {\n"
        "    uint fl = atomic_load_explicit((device atomic_uint *)&st->status_flags, memory_order_relaxed);\n"
        "    float scode = (fl & ST_NONFINITE) ? 1.0f : ((fl & ST_RANGE) ? 2.0f : 0.0f);\n"
        "    float rms = 0.0f;\n"
        "    if (meta.y > 0u && st->ssq_sc > 0.0f && isfinite(st->ssq_sc) && isfinite(st->ssq_ss)) {\n"
        "        rms = st->ssq_sc * sqrt(st->ssq_ss / float(meta.y));\n"
        "    }\n"
        "    out[0] = as_type<uint>(st->total_val);\n"
        "    out[1] = as_type<uint>(st->aux_val);\n"
        "    out[2] = as_type<uint>(st->peak_val);\n"
        "    out[3] = as_type<uint>(scode);\n"
        "    out[4] = meta.x;\n"
        "    out[5] = atomic_load_explicit((device atomic_uint *)&st->aux_count, memory_order_relaxed);\n"
        "    out[6] = atomic_load_explicit((device atomic_uint *)&st->max_iters, memory_order_relaxed);\n"
        "    out[7] = 0u;\n"
        "    out[8] = as_type<uint>(st->ssq_sc);\n"
        "    out[9] = as_type<uint>(st->ssq_ss);\n"
        "    out[10] = as_type<uint>(rms);\n"
        "    out[11] = fl;\n"
        "}\n"
        "\n"
        "kernel void k_reduce_batch_met(device const float *per [[buffer(0)]],\n"
        "                               device GeoStat *st [[buffer(1)]],\n"
        "                               constant uint4 &meta [[buffer(2)]],\n"
        "                               uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(geo_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    float tot = 0.0f, aux = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint i = tid; i < meta.x; i += 32u) {\n"
        "        tot += per[i * 5u + 0u];\n"
        "        aux += per[i * 5u + 1u];\n"
        "        ssq_merge(sc, ss, per[i * 5u + 2u], per[i * 5u + 3u]);\n"
        "        float vpk = per[i * 5u + 4u];\n"
        "        if (vpk > pk) pk = vpk;\n"
        "    }\n"
        "    tot = simd_sum(tot);\n"
        "    aux = simd_sum(aux);\n"
        "    pk = simd_max(pk);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float osc = simd_shuffle_down(sc, off);\n"
        "        float oss = simd_shuffle_down(ss, off);\n"
        "        ssq_merge(sc, ss, osc, oss);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->total_val = tot;\n"
        "        st->aux_val = aux;\n"
        "        st->ssq_sc = sc;\n"
        "        st->ssq_ss = ss;\n"
        "        st->peak_val = pk;\n"
        "        atomic_store_explicit(&st->aux_count, meta.y, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->max_iters, meta.z, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Shared Baremetal Radix-4/2 Dynamic-TG-SRAM 1D FFT (N pow2 in 4..2048) ----\n"
        "static inline void fft_1d_tg_bitrev(threadgroup float2 *sm, uint N, uint logN,\n"
        "                                    uint tid, uint tg_sz) {\n"
        "    const uint shift = 32u - logN;\n"
        "    for (uint i = tid; i < N; i += tg_sz) {\n"
        "        uint j = reverse_bits(i) >> shift;\n"
        "        if (j > i) {\n"
        "            float2 tmp = sm[i];\n"
        "            sm[i] = sm[j];\n"
        "            sm[j] = tmp;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "static inline void fft_1d_tg_exec(threadgroup float2 *sm, uint N, uint logN,\n"
        "                                  uint inv, uint tid, uint tg_sz) {\n"
        "    const float sgn = inv != 0u ? 1.0f : -1.0f;\n"
        "    uint s = 0u;\n"
        "    // Stage 0+1 fused Radix-4 (twiddle-free: w0 = 1, w1 = 1, w2 = sgn*i)\n"
        "    if (logN >= 2u) {\n"
        "        const uint qn = N >> 2u;\n"
        "        for (uint idx = tid; idx < qn; idx += tg_sz) {\n"
        "            uint u = idx << 2u;\n"
        "            float2 a0 = sm[u + 0u], a1 = sm[u + 1u], a2 = sm[u + 2u], a3 = sm[u + 3u];\n"
        "            float2 t0 = a0 + a1, t1 = a0 - a1;\n"
        "            float2 t2 = a2 + a3, t3 = a2 - a3;\n"
        "            float2 it3 = float2(-sgn * t3.y, sgn * t3.x);\n"
        "            sm[u + 0u] = t0 + t2;\n"
        "            sm[u + 2u] = t0 - t2;\n"
        "            sm[u + 1u] = t1 + it3;\n"
        "            sm[u + 3u] = t1 - it3;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        s = 2u;\n"
        "    }\n"
        "    // Remaining paired Radix-4 stages\n"
        "    for (; s + 1u < logN; s += 2u) {\n"
        "        const uint h = 1u << s;\n"
        "        const uint qn = N >> 2u;\n"
        "        const float ang_step = sgn * (GEO_TWO_PI / float(h << 2u));\n"
        "        for (uint idx = tid; idx < qn; idx += tg_sz) {\n"
        "            uint blk = idx >> s;\n"
        "            uint k = idx & (h - 1u);\n"
        "            uint u = (blk << (s + 2u)) + k;\n"
        "            float ang = ang_step * float(k);\n"
        "            float w0r;\n"
        "            float w0i = sincos(ang, w0r);\n"
        "            float w1r = w0r * w0r - w0i * w0i;\n"
        "            float w1i = 2.0f * w0r * w0i;\n"
        "            float w2r = -sgn * w0i;\n"
        "            float w2i = sgn * w0r;\n"
        "            float2 a0 = sm[u];\n"
        "            float2 a1 = sm[u + h];\n"
        "            float2 a2 = sm[u + (h << 1u)];\n"
        "            float2 a3 = sm[u + h * 3u];\n"
        "            float2 b1 = float2(a1.x * w1r - a1.y * w1i, a1.x * w1i + a1.y * w1r);\n"
        "            float2 b3 = float2(a3.x * w1r - a3.y * w1i, a3.x * w1i + a3.y * w1r);\n"
        "            float2 t0 = a0 + b1, t1 = a0 - b1;\n"
        "            float2 t2 = a2 + b3, t3 = a2 - b3;\n"
        "            float2 c2 = float2(t2.x * w0r - t2.y * w0i, t2.x * w0i + t2.y * w0r);\n"
        "            float2 c3 = float2(t3.x * w2r - t3.y * w2i, t3.x * w2i + t3.y * w2r);\n"
        "            sm[u] = t0 + c2;\n"
        "            sm[u + (h << 1u)] = t0 - c2;\n"
        "            sm[u + h] = t1 + c3;\n"
        "            sm[u + h * 3u] = t1 - c3;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Optional final Radix-2 stage for odd logN\n"
        "    if (s < logN) {\n"
        "        const uint half_l = 1u << s;\n"
        "        const uint len = half_l << 1u;\n"
        "        const float ang_step = sgn * (GEO_TWO_PI / float(len));\n"
        "        for (uint idx = tid; idx < (N >> 1u); idx += tg_sz) {\n"
        "            uint blk = idx >> s;\n"
        "            uint k = idx & (half_l - 1u);\n"
        "            uint u = blk * len + k;\n"
        "            uint v = u + half_l;\n"
        "            float ang = ang_step * float(k);\n"
        "            float wr;\n"
        "            float wi = sincos(ang, wr);\n"
        "            float2 a = sm[u], b = sm[v];\n"
        "            float2 t = float2(b.x * wr - b.y * wi, b.x * wi + b.y * wr);\n"
        "            sm[u] = a + t;\n"
        "            sm[v] = a - t;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_fft_rows_c32(device const float2 *in_b [[buffer(0)]],\n"
        "                           device float2 *out_b [[buffer(1)]],\n"
        "                           device GeoStat *st [[buffer(2)]],\n"
        "                           constant uint4 &p [[buffer(3)]],\n"
        "                           threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                           uint tgid [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_index_in_threadgroup]],\n"
        "                           uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    // p = {N, rows, inverse, log2N}\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint N = p.x, rows = p.y, inv = p.z, logN = p.w;\n"
        "    if (tgid >= rows) return;\n"
        "    const uint base = tgid * N;\n"
        "    const uint shift = 32u - logN;\n"
        "    for (uint i = tid; i < N; i += tg_sz) {\n"
        "        sm[reverse_bits(i) >> shift] = in_b[base + i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_1d_tg_exec(sm, N, logN, inv, tid, tg_sz);\n"
        "    float scale = inv != 0u ? (1.0f / float(N)) : 1.0f;\n"
        "    for (uint i = tid; i < N; i += tg_sz) {\n"
        "        out_b[base + i] = sm[i] * scale;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_cpx_transpose(device const float2 *src [[buffer(0)]],\n"
        "                            device float2 *dst [[buffer(1)]],\n"
        "                            device GeoStat *st [[buffer(2)]],\n"
        "                            constant uint2 &dims [[buffer(3)]],\n"
        "                            uint2 tgid [[threadgroup_position_in_grid]],\n"
        "                            uint2 ltid [[thread_position_in_threadgroup]],\n"
        "                            uint tid [[thread_index_in_threadgroup]]) {\n"
        "    // dims = {nx, ny}: src[ny][nx] -> dst[nx][ny]\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    threadgroup float2 tile[16][17];\n"
        "    uint x = tgid.x * 16u + ltid.x;\n"
        "    uint y = tgid.y * 16u + ltid.y;\n"
        "    if (x < dims.x && y < dims.y) tile[ltid.y][ltid.x] = src[y * dims.x + x];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint ox = tgid.y * 16u + ltid.x;\n"
        "    uint oy = tgid.x * 16u + ltid.y;\n"
        "    if (ox < dims.y && oy < dims.x) dst[oy * dims.y + ox] = tile[ltid.x][ltid.y];\n"
        "}\n"
        "\n"
        "// ---- PILLAR 1: Single-CB 2D/3D Variable-Viscosity Mantle Stokes Multigrid ----\n"
        "kernel void k_stokes_val_init(device const float *eta [[buffer(0)]],\n"
        "                              device const float *fx_in [[buffer(1)]],\n"
        "                              device const float *fy_in [[buffer(2)]],\n"
        "                              device const float *fz_in [[buffer(3)]],\n"
        "                              device const float *t_in [[buffer(4)]],\n"
        "                              device float *fy_eff [[buffer(5)]],\n"
        "                              device GeoStat *st [[buffer(6)]],\n"
        "                              constant GeoStokesP &p [[buffer(7)]],\n"
        "                              uint gid [[thread_position_in_grid]],\n"
        "                              uint gsz [[threads_per_grid]]) {\n"
        "    const uint n = p.nx * p.ny * p.nz;\n"
        "    const bool has_fz = (p.nz > 1u);\n"
        "    const bool has_t = (p.mask & 1u) != 0u;\n"
        "    uint fl = 0u;\n"
        "    for (uint i = gid; i < n; i += gsz) {\n"
        "        float e = eta[i], fx = fx_in[i], fy = fy_in[i];\n"
        "        if (!isfinite(e) || !isfinite(fx) || !isfinite(fy)) fl |= ST_NONFINITE;\n"
        "        else if (e <= 0.0f) fl |= ST_RANGE;\n"
        "        if (has_fz && !isfinite(fz_in[i])) fl |= ST_NONFINITE;\n"
        "        float fye = fy;\n"
        "        if (has_t) {\n"
        "            float tv = t_in[i];\n"
        "            if (!isfinite(tv)) fl |= ST_NONFINITE;\n"
        "            else if (p.buoy_c != 0.0f) {\n"
        "                fye = fy + p.buoy_c * (tv - p.t_ref);\n"
        "                if (!isfinite(fye)) fl |= ST_NONFINITE;\n"
        "            }\n"
        "        }\n"
        "        fy_eff[i] = fye;\n"
        "    }\n"
        "    if (fl != 0u) geo_set_st(st, fl);\n"
        "}\n"
        "\n"
        "kernel void k_stokes2d_faces(device const float *fx_c [[buffer(0)]],\n"
        "                             device const float *fy_c [[buffer(1)]],\n"
        "                             device float *fx_f [[buffer(2)]],\n"
        "                             device float *fy_f [[buffer(3)]],\n"
        "                             device GeoStat *st [[buffer(4)]],\n"
        "                             constant GeoStokesP &p [[buffer(5)]],\n"
        "                             uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny;\n"
        "    if (gid.x <= nx && gid.y < ny) {\n"
        "        uint idx = gid.y * (nx + 1u) + gid.x;\n"
        "        fx_f[idx] = (gid.x == 0u || gid.x == nx) ? 0.0f\n"
        "            : 0.5f * (fx_c[gid.y * nx + gid.x - 1u] + fx_c[gid.y * nx + gid.x]);\n"
        "    }\n"
        "    if (gid.x < nx && gid.y <= ny) {\n"
        "        uint idx = gid.y * nx + gid.x;\n"
        "        fy_f[idx] = (gid.y == 0u || gid.y == ny) ? 0.0f\n"
        "            : 0.5f * (fy_c[(gid.y - 1u) * nx + gid.x] + fy_c[gid.y * nx + gid.x]);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stokes2d_eta_coarsen(device const float *ef [[buffer(0)]],\n"
        "                                   device float *ec [[buffer(1)]],\n"
        "                                   device GeoStat *st [[buffer(2)]],\n"
        "                                   constant uint4 &dims [[buffer(3)]],\n"
        "                                   uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    // dims = {fnx, fny, cnx, cny}\n"
        "    if (gid.x >= dims.z || gid.y >= dims.w) return;\n"
        "    uint fnx = dims.x, fi = 2u * gid.x, fj = 2u * gid.y;\n"
        "    float e00 = ef[fj * fnx + fi], e10 = ef[fj * fnx + fi + 1u];\n"
        "    float e01 = ef[(fj + 1u) * fnx + fi], e11 = ef[(fj + 1u) * fnx + fi + 1u];\n"
        "    float gm = exp(0.25f * (log(e00) + log(e10) + log(e01) + log(e11)));\n"
        "    ec[gid.y * dims.z + gid.x] = (isfinite(gm) && gm > 0.0f) ? gm : harm4_safe(e00, e10, e01, e11);\n"
        "}\n"
        "\n"
        "kernel void k_stokes2d_ev(device const float *eta [[buffer(0)]],\n"
        "                          device float *ev [[buffer(1)]],\n"
        "                          device GeoStat *st [[buffer(2)]],\n"
        "                          constant GeoStokesP &p [[buffer(3)]],\n"
        "                          uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny;\n"
        "    if (gid.x > nx || gid.y > ny) return;\n"
        "    uint i0 = gid.x > 0u ? gid.x - 1u : 0u;\n"
        "    uint i1 = gid.x < nx ? gid.x : nx - 1u;\n"
        "    uint j0 = gid.y > 0u ? gid.y - 1u : 0u;\n"
        "    uint j1 = gid.y < ny ? gid.y : ny - 1u;\n"
        "    ev[gid.y * (nx + 1u) + gid.x] = harm4_safe(\n"
        "        eta[j0 * nx + i0], eta[j0 * nx + i1], eta[j1 * nx + i0], eta[j1 * nx + i1]);\n"
        "}\n"
        "\n"
        "kernel void k_stokes2d_diags(device const float *eta [[buffer(0)]],\n"
        "                             device const float *ev [[buffer(1)]],\n"
        "                             device float *du [[buffer(2)]],\n"
        "                             device float *dv [[buffer(3)]],\n"
        "                             device GeoStat *st [[buffer(4)]],\n"
        "                             constant GeoStokesP &p [[buffer(5)]],\n"
        "                             uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny;\n"
        "    const float ihx2 = (1.0f / p.hx) / p.hx, ihy2 = (1.0f / p.hy) / p.hy;\n"
        "    const bool ns = p.noslip != 0u;\n"
        "    if (gid.x <= nx && gid.y < ny) {\n"
        "        uint idx = gid.y * (nx + 1u) + gid.x;\n"
        "        if (gid.x == 0u || gid.x == nx) du[idx] = 0.0f;\n"
        "        else {\n"
        "            float eL = eta[gid.y * nx + gid.x - 1u], eR = eta[gid.y * nx + gid.x];\n"
        "            float d = 2.0f * (eL + eR) * ihx2;\n"
        "            float evB = ev[gid.y * (nx + 1u) + gid.x];\n"
        "            float evT = ev[(gid.y + 1u) * (nx + 1u) + gid.x];\n"
        "            if (gid.y > 0u) d += evB * ihy2; else if (ns) d += 2.0f * evB * ihy2;\n"
        "            if (gid.y + 1u < ny) d += evT * ihy2; else if (ns) d += 2.0f * evT * ihy2;\n"
        "            if (!isfinite(d) || d <= 0.0f) geo_set_st(st, ST_NONFINITE);\n"
        "            du[idx] = d;\n"
        "        }\n"
        "    }\n"
        "    if (gid.x < nx && gid.y <= ny) {\n"
        "        uint idx = gid.y * nx + gid.x;\n"
        "        if (gid.y == 0u || gid.y == ny) dv[idx] = 0.0f;\n"
        "        else {\n"
        "            float eB = eta[(gid.y - 1u) * nx + gid.x], eT = eta[gid.y * nx + gid.x];\n"
        "            float d = 2.0f * (eB + eT) * ihy2;\n"
        "            float evL = ev[gid.y * (nx + 1u) + gid.x];\n"
        "            float evR = ev[gid.y * (nx + 1u) + gid.x + 1u];\n"
        "            if (gid.x > 0u) d += evL * ihx2; else if (ns) d += 2.0f * evL * ihx2;\n"
        "            if (gid.x + 1u < nx) d += evR * ihx2; else if (ns) d += 2.0f * evR * ihx2;\n"
        "            if (!isfinite(d) || d <= 0.0f) geo_set_st(st, ST_NONFINITE);\n"
        "            dv[idx] = d;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stokes2d_invs(device const float *du [[buffer(0)]],\n"
        "                            device const float *dv [[buffer(1)]],\n"
        "                            device float *inv_s [[buffer(2)]],\n"
        "                            device GeoStat *st [[buffer(3)]],\n"
        "                            constant GeoStokesP &p [[buffer(4)]],\n"
        "                            uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny;\n"
        "    if (gid.x >= nx || gid.y >= ny) return;\n"
        "    float hx2 = p.hx * p.hx, hy2 = p.hy * p.hy;\n"
        "    float cL = gid.x > 0u ? du[gid.y * (nx + 1u) + gid.x] * hx2 : 0.0f;\n"
        "    float cR = gid.x + 1u < nx ? du[gid.y * (nx + 1u) + gid.x + 1u] * hx2 : 0.0f;\n"
        "    float cB = gid.y > 0u ? dv[gid.y * nx + gid.x] * hy2 : 0.0f;\n"
        "    float cT = gid.y + 1u < ny ? dv[(gid.y + 1u) * nx + gid.x] * hy2 : 0.0f;\n"
        "    if (!isfinite(cL) || !isfinite(cR) || !isfinite(cB) || !isfinite(cT)) { geo_set_st(st, ST_NONFINITE); return; }\n"
        "    float mn = FLT_MAX;\n"
        "    if (cL > 0.0f && cL < mn) mn = cL;\n"
        "    if (cR > 0.0f && cR < mn) mn = cR;\n"
        "    if (cB > 0.0f && cB < mn) mn = cB;\n"
        "    if (cT > 0.0f && cT < mn) mn = cT;\n"
        "    float acc = 0.0f;\n"
        "    if (cL > 0.0f) acc += mn / cL;\n"
        "    if (cR > 0.0f) acc += mn / cR;\n"
        "    if (cB > 0.0f) acc += mn / cB;\n"
        "    if (cT > 0.0f) acc += mn / cT;\n"
        "    float iv = (acc > 0.0f && mn < FLT_MAX) ? (mn / acc) : 0.0f;\n"
        "    if (!isfinite(iv)) geo_set_st(st, ST_NONFINITE);\n"
        "    inv_s[gid.y * nx + gid.x] = iv;\n"
        "}\n"
        "\n"
        "kernel void k_stokes2d_mom(device const float *ux [[buffer(0)]],\n"
        "                           device const float *uy [[buffer(1)]],\n"
        "                           device const float *pr [[buffer(2)]],\n"
        "                           device const float *eta [[buffer(3)]],\n"
        "                           device const float *ev [[buffer(4)]],\n"
        "                           device const float *fx [[buffer(5)]],\n"
        "                           device const float *fy [[buffer(6)]],\n"
        "                           device const float *du [[buffer(7)]],\n"
        "                           device const float *dv [[buffer(8)]],\n"
        "                           device float *ux_o [[buffer(9)]],\n"
        "                           device float *uy_o [[buffer(10)]],\n"
        "                           device GeoStat *st [[buffer(11)]],\n"
        "                           constant GeoStokesP &p [[buffer(12)]],\n"
        "                           uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny;\n"
        "    const float ihx = 1.0f / p.hx, ihy = 1.0f / p.hy;\n"
        "    const float ihx2 = ihx * ihx, ihy2 = ihy * ihy, ihxy = ihx * ihy;\n"
        "    const bool ns = p.noslip != 0u;\n"
        "    const bool wres = (p.mask & 2u) != 0u;\n"
        "    const float wu = p.wu;\n"
        "    if (gid.x <= nx && gid.y < ny) {\n"
        "        uint idx = gid.y * (nx + 1u) + gid.x;\n"
        "        if (gid.x == 0u || gid.x == nx) {\n"
        "            ux_o[idx] = 0.0f;\n"
        "        } else {\n"
        "            uint crow = gid.y * nx;\n"
        "            float uc = ux[idx];\n"
        "            float eL = eta[crow + gid.x - 1u], eR = eta[crow + gid.x];\n"
        "            float t_xx = (2.0f * eR * (uc - ux[idx + 1u]) + 2.0f * eL * (uc - ux[idx - 1u])) * ihx2;\n"
        "            float t_xy = 0.0f;\n"
        "            float evB = ev[gid.y * (nx + 1u) + gid.x];\n"
        "            float evT = ev[(gid.y + 1u) * (nx + 1u) + gid.x];\n"
        "            if (gid.y > 0u) {\n"
        "                t_xy += evB * ((uc - ux[idx - (nx + 1u)]) * ihy2 +\n"
        "                               (uy[crow + gid.x] - uy[crow + gid.x - 1u]) * ihxy);\n"
        "            } else if (ns) t_xy += evB * (2.0f * uc * ihy2);\n"
        "            if (gid.y + 1u < ny) {\n"
        "                t_xy += evT * ((uc - ux[idx + (nx + 1u)]) * ihy2 -\n"
        "                               (uy[crow + nx + gid.x] - uy[crow + nx + gid.x - 1u]) * ihxy);\n"
        "            } else if (ns) t_xy += evT * (2.0f * uc * ihy2);\n"
        "            float dp = (pr[crow + gid.x] - pr[crow + gid.x - 1u]) * ihx;\n"
        "            float r = fx[idx] - (t_xx + t_xy + dp);\n"
        "            float outv = wres ? r : (uc + wu * (r / du[idx]));\n"
        "            ux_o[idx] = outv;\n"
        "        }\n"
        "    }\n"
        "    if (gid.x < nx && gid.y <= ny) {\n"
        "        uint idx = gid.y * nx + gid.x;\n"
        "        if (gid.y == 0u || gid.y == ny) {\n"
        "            uy_o[idx] = 0.0f;\n"
        "        } else {\n"
        "            uint row = gid.y * nx, brow = (gid.y - 1u) * nx;\n"
        "            uint urow = gid.y * (nx + 1u), ubrow = (gid.y - 1u) * (nx + 1u);\n"
        "            float vc = uy[idx];\n"
        "            float eB = eta[brow + gid.x], eT = eta[row + gid.x];\n"
        "            float t_yy = (2.0f * eT * (vc - uy[idx + nx]) + 2.0f * eB * (vc - uy[idx - nx])) * ihy2;\n"
        "            float t_xy = 0.0f;\n"
        "            float evL = ev[urow + gid.x], evR = ev[urow + gid.x + 1u];\n"
        "            if (gid.x > 0u) {\n"
        "                t_xy += evL * ((vc - uy[idx - 1u]) * ihx2 +\n"
        "                               (ux[urow + gid.x] - ux[ubrow + gid.x]) * ihxy);\n"
        "            } else if (ns) t_xy += evL * (2.0f * vc * ihx2);\n"
        "            if (gid.x + 1u < nx) {\n"
        "                t_xy += evR * ((vc - uy[idx + 1u]) * ihx2 -\n"
        "                               (ux[urow + gid.x + 1u] - ux[ubrow + gid.x + 1u]) * ihxy);\n"
        "            } else if (ns) t_xy += evR * (2.0f * vc * ihx2);\n"
        "            float dp = (pr[row + gid.x] - pr[brow + gid.x]) * ihy;\n"
        "            float r = fy[idx] - (t_yy + t_xy + dp);\n"
        "            float outv = wres ? r : (vc + wu * (r / dv[idx]));\n"
        "            uy_o[idx] = outv;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stokes2d_p(device const float *ux [[buffer(0)]],\n"
        "                         device const float *uy [[buffer(1)]],\n"
        "                         device const float *fp [[buffer(2)]],\n"
        "                         device const float *inv_s [[buffer(3)]],\n"
        "                         device float *pr [[buffer(4)]],\n"
        "                         device GeoStat *st [[buffer(5)]],\n"
        "                         constant GeoStokesP &p [[buffer(6)]],\n"
        "                         uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny;\n"
        "    if (gid.x >= nx || gid.y >= ny) return;\n"
        "    uint c = gid.y * nx + gid.x;\n"
        "    uint u = gid.y * (nx + 1u) + gid.x;\n"
        "    float div = (ux[u + 1u] - ux[u]) / p.hx + (uy[c + nx] - uy[c]) / p.hy;\n"
        "    pr[c] -= p.wp * (div - fp[c]) * inv_s[c];\n"
        "}\n"
        "\n"
        "// Single-threadgroup TG-SRAM coarsest-grid solver for nx*ny <= 64 (zero DRAM sweeps!)\n"
        "kernel void k_stokes2d_coarse_tg(device const float *eta_g [[buffer(0)]],\n"
        "                                 device const float *ev_g [[buffer(1)]],\n"
        "                                 device const float *fx_g [[buffer(2)]],\n"
        "                                 device const float *fy_g [[buffer(3)]],\n"
        "                                 device const float *fp_g [[buffer(4)]],\n"
        "                                 device const float *du_g [[buffer(5)]],\n"
        "                                 device const float *dv_g [[buffer(6)]],\n"
        "                                 device const float *is_g [[buffer(7)]],\n"
        "                                 device float *ux_g [[buffer(8)]],\n"
        "                                 device float *uy_g [[buffer(9)]],\n"
        "                                 device float *pr_g [[buffer(10)]],\n"
        "                                 device GeoStat *st [[buffer(11)]],\n"
        "                                 constant GeoStokesP &p [[buffer(12)]],\n"
        "                                 uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint nx = p.nx, ny = p.ny;\n"
        "    const uint nc = nx * ny, nu = (nx + 1u) * ny, nv = nx * (ny + 1u), ne = (nx + 1u) * (ny + 1u);\n"
        "    threadgroup float eta[64], ev[81], ux[72], uy[72], pr[64], uxt[72], uyt[72];\n"
        "    threadgroup float fx[72], fy[72], fp[64], du[72], dv[72], invs[64];\n"
        "    for (uint i = tid; i < nc; i += 64u) { eta[i] = eta_g[i]; fp[i] = fp_g[i]; invs[i] = is_g[i]; pr[i] = pr_g[i]; }\n"
        "    for (uint i = tid; i < ne; i += 64u) ev[i] = ev_g[i];\n"
        "    for (uint i = tid; i < nu; i += 64u) { fx[i] = fx_g[i]; du[i] = du_g[i]; ux[i] = ux_g[i]; uxt[i] = 0.0f; }\n"
        "    for (uint i = tid; i < nv; i += 64u) { fy[i] = fy_g[i]; dv[i] = dv_g[i]; uy[i] = uy_g[i]; uyt[i] = 0.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const float ihx = 1.0f / p.hx, ihy = 1.0f / p.hy;\n"
        "    const float ihx2 = ihx * ihx, ihy2 = ihy * ihy, ihxy = ihx * ihy;\n"
        "    const bool ns = p.noslip != 0u;\n"
        "    for (uint sw = 0u; sw < p.n_sweeps; sw++) {\n"
        "        for (uint idx = tid; idx < nu; idx += 64u) {\n"
        "            uint j = idx / (nx + 1u), i = idx - j * (nx + 1u);\n"
        "            if (i == 0u || i == nx) uxt[idx] = 0.0f;\n"
        "            else {\n"
        "                uint crow = j * nx;\n"
        "                float uc = ux[idx], eL = eta[crow + i - 1u], eR = eta[crow + i];\n"
        "                float t_xx = (2.0f * eR * (uc - ux[idx + 1u]) + 2.0f * eL * (uc - ux[idx - 1u])) * ihx2;\n"
        "                float t_xy = 0.0f;\n"
        "                float evB = ev[j * (nx + 1u) + i], evT = ev[(j + 1u) * (nx + 1u) + i];\n"
        "                if (j > 0u) t_xy += evB * ((uc - ux[idx - (nx + 1u)]) * ihy2 + (uy[crow + i] - uy[crow + i - 1u]) * ihxy);\n"
        "                else if (ns) t_xy += evB * (2.0f * uc * ihy2);\n"
        "                if (j + 1u < ny) t_xy += evT * ((uc - ux[idx + (nx + 1u)]) * ihy2 - (uy[crow + nx + i] - uy[crow + nx + i - 1u]) * ihxy);\n"
        "                else if (ns) t_xy += evT * (2.0f * uc * ihy2);\n"
        "                float dp = (pr[crow + i] - pr[crow + i - 1u]) * ihx;\n"
        "                uxt[idx] = uc + p.wu * ((fx[idx] - (t_xx + t_xy + dp)) / du[idx]);\n"
        "            }\n"
        "        }\n"
        "        for (uint idx = tid; idx < nv; idx += 64u) {\n"
        "            uint j = idx / nx, i = idx - j * nx;\n"
        "            if (j == 0u || j == ny) uyt[idx] = 0.0f;\n"
        "            else {\n"
        "                uint row = j * nx, brow = (j - 1u) * nx;\n"
        "                uint urow = j * (nx + 1u), ubrow = (j - 1u) * (nx + 1u);\n"
        "                float vc = uy[idx], eB = eta[brow + i], eT = eta[row + i];\n"
        "                float t_yy = (2.0f * eT * (vc - uy[idx + nx]) + 2.0f * eB * (vc - uy[idx - nx])) * ihy2;\n"
        "                float t_xy = 0.0f;\n"
        "                float evL = ev[urow + i], evR = ev[urow + i + 1u];\n"
        "                if (i > 0u) t_xy += evL * ((vc - uy[idx - 1u]) * ihx2 + (ux[urow + i] - ux[ubrow + i]) * ihxy);\n"
        "                else if (ns) t_xy += evL * (2.0f * vc * ihx2);\n"
        "                if (i + 1u < nx) t_xy += evR * ((vc - uy[idx + 1u]) * ihx2 - (ux[urow + i + 1u] - ux[ubrow + i + 1u]) * ihxy);\n"
        "                else if (ns) t_xy += evR * (2.0f * vc * ihx2);\n"
        "                float dp = (pr[row + i] - pr[brow + i]) * ihy;\n"
        "                uyt[idx] = vc + p.wu * ((fy[idx] - (t_yy + t_xy + dp)) / dv[idx]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint i = tid; i < nu; i += 64u) ux[i] = uxt[i];\n"
        "        for (uint i = tid; i < nv; i += 64u) uy[i] = uyt[i];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < nc; idx += 64u) {\n"
        "            uint j = idx / nx, i = idx - j * nx;\n"
        "            uint u = j * (nx + 1u) + i;\n"
        "            float div = (ux[u + 1u] - ux[u]) * ihx + (uy[idx + nx] - uy[idx]) * ihy;\n"
        "            pr[idx] -= p.wp * (div - fp[idx]) * invs[idx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint i = tid; i < nu; i += 64u) ux_g[i] = ux[i];\n"
        "    for (uint i = tid; i < nv; i += 64u) uy_g[i] = uy[i];\n"
        "    for (uint i = tid; i < nc; i += 64u) pr_g[i] = pr[i];\n"
        "}\n"
        "\n"
        "kernel void k_stokes2d_restrict(device const float *ru [[buffer(0)]],\n"
        "                                device const float *rv [[buffer(1)]],\n"
        "                                device const float *ux_f [[buffer(2)]],\n"
        "                                device const float *uy_f [[buffer(3)]],\n"
        "                                device const float *fp_f [[buffer(4)]],\n"
        "                                device float *fx_c [[buffer(5)]],\n"
        "                                device float *fy_c [[buffer(6)]],\n"
        "                                device float *fp_c [[buffer(7)]],\n"
        "                                device float *ux_c [[buffer(8)]],\n"
        "                                device float *uy_c [[buffer(9)]],\n"
        "                                device float *pr_c [[buffer(10)]],\n"
        "                                device GeoStat *st [[buffer(11)]],\n"
        "                                constant GeoStokesP &p [[buffer(12)]],\n"
        "                                uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    // p.nx, p.ny are FINE dimensions; cnx = nx/2, cny = ny/2\n"
        "    const uint nx = p.nx, ny = p.ny, cnx = nx >> 1u, cny = ny >> 1u;\n"
        "    const float ihx = 1.0f / p.hx, ihy = 1.0f / p.hy;\n"
        "    if (gid.x < cnx && gid.y < cny) {\n"
        "        float sum = 0.0f;\n"
        "        for (uint dj = 0u; dj < 2u; dj++) {\n"
        "            uint fj = 2u * gid.y + dj;\n"
        "            for (uint di = 0u; di < 2u; di++) {\n"
        "                uint fi = 2u * gid.x + di;\n"
        "                uint u = fj * (nx + 1u) + fi, c = fj * nx + fi;\n"
        "                float div = (ux_f[u + 1u] - ux_f[u]) * ihx + (uy_f[c + nx] - uy_f[c]) * ihy;\n"
        "                sum += fp_f[c] - div;\n"
        "            }\n"
        "        }\n"
        "        uint cc = gid.y * cnx + gid.x;\n"
        "        fp_c[cc] = 0.25f * sum;\n"
        "        pr_c[cc] = 0.0f;\n"
        "    }\n"
        "    if (gid.x <= cnx && gid.y < cny) {\n"
        "        uint idx = gid.y * (cnx + 1u) + gid.x;\n"
        "        ux_c[idx] = 0.0f;\n"
        "        if (gid.x == 0u || gid.x == cnx) fx_c[idx] = 0.0f;\n"
        "        else {\n"
        "            uint f0 = (2u * gid.y) * (nx + 1u), f1 = (2u * gid.y + 1u) * (nx + 1u);\n"
        "            uint fi = 2u * gid.x;\n"
        "            fx_c[idx] = 0.25f * (ru[f0 + fi] + ru[f1 + fi]) +\n"
        "                        0.125f * (ru[f0 + fi - 1u] + ru[f0 + fi + 1u] +\n"
        "                                  ru[f1 + fi - 1u] + ru[f1 + fi + 1u]);\n"
        "        }\n"
        "    }\n"
        "    if (gid.x < cnx && gid.y <= cny) {\n"
        "        uint idx = gid.y * cnx + gid.x;\n"
        "        uy_c[idx] = 0.0f;\n"
        "        if (gid.y == 0u || gid.y == cny) fy_c[idx] = 0.0f;\n"
        "        else {\n"
        "            uint fj = 2u * gid.y, fi = 2u * gid.x;\n"
        "            fy_c[idx] = 0.25f * (rv[fj * nx + fi] + rv[fj * nx + fi + 1u]) +\n"
        "                        0.125f * (rv[(fj - 1u) * nx + fi] + rv[(fj + 1u) * nx + fi] +\n"
        "                                  rv[(fj - 1u) * nx + fi + 1u] + rv[(fj + 1u) * nx + fi + 1u]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stokes2d_prolong(device const float *ux_c [[buffer(0)]],\n"
        "                               device const float *uy_c [[buffer(1)]],\n"
        "                               device const float *pr_c [[buffer(2)]],\n"
        "                               device float *ux_f [[buffer(3)]],\n"
        "                               device float *uy_f [[buffer(4)]],\n"
        "                               device float *pr_f [[buffer(5)]],\n"
        "                               device GeoStat *st [[buffer(6)]],\n"
        "                               constant GeoStokesP &p [[buffer(7)]],\n"
        "                               uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny, cnx = nx >> 1u, cny = ny >> 1u;\n"
        "    if (gid.x < nx && gid.y < ny) {\n"
        "        pr_f[gid.y * nx + gid.x] += pr_c[(gid.y >> 1u) * cnx + (gid.x >> 1u)];\n"
        "    }\n"
        "    if (gid.x >= 1u && gid.x < nx && gid.y < ny) {\n"
        "        float yc = 0.5f * float(gid.y) - 0.25f;\n"
        "        int j0i = int(floor(yc));\n"
        "        uint cj0 = j0i < 0 ? 0u : (uint(j0i) >= cny ? cny - 1u : uint(j0i));\n"
        "        uint cj1 = cj0 + 1u < cny ? cj0 + 1u : cny - 1u;\n"
        "        float wy = clamp(yc - float(cj0), 0.0f, 1.0f);\n"
        "        uint ci = gid.x >> 1u;\n"
        "        float v;\n"
        "        if ((gid.x & 1u) == 0u) {\n"
        "            v = (1.0f - wy) * ux_c[cj0 * (cnx + 1u) + ci] + wy * ux_c[cj1 * (cnx + 1u) + ci];\n"
        "        } else {\n"
        "            float v0 = 0.5f * (ux_c[cj0 * (cnx + 1u) + ci] + ux_c[cj0 * (cnx + 1u) + ci + 1u]);\n"
        "            float v1 = 0.5f * (ux_c[cj1 * (cnx + 1u) + ci] + ux_c[cj1 * (cnx + 1u) + ci + 1u]);\n"
        "            v = (1.0f - wy) * v0 + wy * v1;\n"
        "        }\n"
        "        ux_f[gid.y * (nx + 1u) + gid.x] += v;\n"
        "    }\n"
        "    if (gid.x < nx && gid.y >= 1u && gid.y < ny) {\n"
        "        float xc = 0.5f * float(gid.x) - 0.25f;\n"
        "        int i0i = int(floor(xc));\n"
        "        uint ci0 = i0i < 0 ? 0u : (uint(i0i) >= cnx ? cnx - 1u : uint(i0i));\n"
        "        uint ci1 = ci0 + 1u < cnx ? ci0 + 1u : cnx - 1u;\n"
        "        float wx = clamp(xc - float(ci0), 0.0f, 1.0f);\n"
        "        uint cj = gid.y >> 1u;\n"
        "        float v;\n"
        "        if ((gid.y & 1u) == 0u) {\n"
        "            v = (1.0f - wx) * uy_c[cj * cnx + ci0] + wx * uy_c[cj * cnx + ci1];\n"
        "        } else {\n"
        "            float v0 = 0.5f * (uy_c[cj * cnx + ci0] + uy_c[(cj + 1u) * cnx + ci0]);\n"
        "            float v1 = 0.5f * (uy_c[cj * cnx + ci1] + uy_c[(cj + 1u) * cnx + ci1]);\n"
        "            v = (1.0f - wx) * v0 + wx * v1;\n"
        "        }\n"
        "        uy_f[gid.y * nx + gid.x] += v;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 3D Stokes kernels (nz > 1)\n"
        "kernel void k_stokes3d_pre(device const float *eta [[buffer(0)]],\n"
        "                           device float *du [[buffer(1)]],\n"
        "                           device float *dv [[buffer(2)]],\n"
        "                           device float *dw [[buffer(3)]],\n"
        "                           device GeoStat *st [[buffer(4)]],\n"
        "                           constant GeoStokesP &p [[buffer(5)]],\n"
        "                           uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz;\n"
        "    const float ihx2 = (1.0f / p.hx) / p.hx, ihy2 = (1.0f / p.hy) / p.hy, ihz2 = (1.0f / p.hz) / p.hz;\n"
        "    const bool ns = p.noslip != 0u;\n"
        "    if (gid.x <= nx && gid.y < ny && gid.z < nz) {\n"
        "        uint idx = (gid.z * ny + gid.y) * (nx + 1u) + gid.x;\n"
        "        if (gid.x == 0u || gid.x == nx) du[idx] = 0.0f;\n"
        "        else {\n"
        "            float eL = eta[(gid.z * ny + gid.y) * nx + gid.x - 1u];\n"
        "            float eR = eta[(gid.z * ny + gid.y) * nx + gid.x];\n"
        "            float ea = harm4_safe(eL, eR, eL, eR);\n"
        "            float d = 2.0f * (eL + eR) * ihx2;\n"
        "            if (gid.y > 0u) d += ea * ihy2; else if (ns) d += 2.0f * ea * ihy2;\n"
        "            if (gid.y + 1u < ny) d += ea * ihy2; else if (ns) d += 2.0f * ea * ihy2;\n"
        "            if (gid.z > 0u) d += ea * ihz2; else if (ns) d += 2.0f * ea * ihz2;\n"
        "            if (gid.z + 1u < nz) d += ea * ihz2; else if (ns) d += 2.0f * ea * ihz2;\n"
        "            if (!isfinite(d) || d <= 0.0f) geo_set_st(st, ST_NONFINITE);\n"
        "            du[idx] = d;\n"
        "        }\n"
        "    }\n"
        "    if (gid.x < nx && gid.y <= ny && gid.z < nz) {\n"
        "        uint idx = (gid.z * (ny + 1u) + gid.y) * nx + gid.x;\n"
        "        if (gid.y == 0u || gid.y == ny) dv[idx] = 0.0f;\n"
        "        else {\n"
        "            float eB = eta[(gid.z * ny + gid.y - 1u) * nx + gid.x];\n"
        "            float eT = eta[(gid.z * ny + gid.y) * nx + gid.x];\n"
        "            float ea = harm4_safe(eB, eT, eB, eT);\n"
        "            float d = 2.0f * (eB + eT) * ihy2;\n"
        "            if (gid.x > 0u) d += ea * ihx2; else if (ns) d += 2.0f * ea * ihx2;\n"
        "            if (gid.x + 1u < nx) d += ea * ihx2; else if (ns) d += 2.0f * ea * ihx2;\n"
        "            if (gid.z > 0u) d += ea * ihz2; else if (ns) d += 2.0f * ea * ihz2;\n"
        "            if (gid.z + 1u < nz) d += ea * ihz2; else if (ns) d += 2.0f * ea * ihz2;\n"
        "            if (!isfinite(d) || d <= 0.0f) geo_set_st(st, ST_NONFINITE);\n"
        "            dv[idx] = d;\n"
        "        }\n"
        "    }\n"
        "    if (gid.x < nx && gid.y < ny && gid.z <= nz) {\n"
        "        uint idx = (gid.z * ny + gid.y) * nx + gid.x;\n"
        "        if (gid.z == 0u || gid.z == nz) dw[idx] = 0.0f;\n"
        "        else {\n"
        "            float eF = eta[((gid.z - 1u) * ny + gid.y) * nx + gid.x];\n"
        "            float eK = eta[(gid.z * ny + gid.y) * nx + gid.x];\n"
        "            float ea = harm4_safe(eF, eK, eF, eK);\n"
        "            float d = 2.0f * (eF + eK) * ihz2;\n"
        "            if (gid.x > 0u) d += ea * ihx2; else if (ns) d += 2.0f * ea * ihx2;\n"
        "            if (gid.x + 1u < nx) d += ea * ihx2; else if (ns) d += 2.0f * ea * ihx2;\n"
        "            if (gid.y > 0u) d += ea * ihy2; else if (ns) d += 2.0f * ea * ihy2;\n"
        "            if (gid.y + 1u < ny) d += ea * ihy2; else if (ns) d += 2.0f * ea * ihy2;\n"
        "            if (!isfinite(d) || d <= 0.0f) geo_set_st(st, ST_NONFINITE);\n"
        "            dw[idx] = d;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stokes3d_invs(device const float *du [[buffer(0)]],\n"
        "                            device const float *dv [[buffer(1)]],\n"
        "                            device const float *dw [[buffer(2)]],\n"
        "                            device float *inv_s [[buffer(3)]],\n"
        "                            device GeoStat *st [[buffer(4)]],\n"
        "                            constant GeoStokesP &p [[buffer(5)]],\n"
        "                            uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz;\n"
        "    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) return;\n"
        "    float hx2 = p.hx * p.hx, hy2 = p.hy * p.hy, hz2 = p.hz * p.hz;\n"
        "    float cs[6];\n"
        "    cs[0] = gid.x > 0u ? du[(gid.z * ny + gid.y) * (nx + 1u) + gid.x] * hx2 : 0.0f;\n"
        "    cs[1] = gid.x + 1u < nx ? du[(gid.z * ny + gid.y) * (nx + 1u) + gid.x + 1u] * hx2 : 0.0f;\n"
        "    cs[2] = gid.y > 0u ? dv[(gid.z * (ny + 1u) + gid.y) * nx + gid.x] * hy2 : 0.0f;\n"
        "    cs[3] = gid.y + 1u < ny ? dv[(gid.z * (ny + 1u) + gid.y + 1u) * nx + gid.x] * hy2 : 0.0f;\n"
        "    cs[4] = gid.z > 0u ? dw[(gid.z * ny + gid.y) * nx + gid.x] * hz2 : 0.0f;\n"
        "    cs[5] = gid.z + 1u < nz ? dw[((gid.z + 1u) * ny + gid.y) * nx + gid.x] * hz2 : 0.0f;\n"
        "    float mn = FLT_MAX;\n"
        "    for (int q = 0; q < 6; q++) {\n"
        "        if (!isfinite(cs[q])) { geo_set_st(st, ST_NONFINITE); return; }\n"
        "        if (cs[q] > 0.0f && cs[q] < mn) mn = cs[q];\n"
        "    }\n"
        "    float acc = 0.0f; for (int q = 0; q < 6; q++) if (cs[q] > 0.0f) acc += mn / cs[q];\n"
        "    float iv = (acc > 0.0f && mn < FLT_MAX) ? (mn / acc) : 0.0f;\n"
        "    if (!isfinite(iv)) geo_set_st(st, ST_NONFINITE);\n"
        "    inv_s[(gid.z * ny + gid.y) * nx + gid.x] = iv;\n"
        "}\n"
        "\n"
        "kernel void k_stokes3d_mom(device const float *ux [[buffer(0)]],\n"
        "                           device const float *uy [[buffer(1)]],\n"
        "                           device const float *uz [[buffer(2)]],\n"
        "                           device const float *pr [[buffer(3)]],\n"
        "                           device const float *eta [[buffer(4)]],\n"
        "                           device const float *fx_c [[buffer(5)]],\n"
        "                           device const float *fy_c [[buffer(6)]],\n"
        "                           device const float *fz_c [[buffer(7)]],\n"
        "                           device const float *du [[buffer(8)]],\n"
        "                           device const float *dv [[buffer(9)]],\n"
        "                           device const float *dw [[buffer(10)]],\n"
        "                           device float *ux_o [[buffer(11)]],\n"
        "                           device float *uy_o [[buffer(12)]],\n"
        "                           device float *uz_o [[buffer(13)]],\n"
        "                           device GeoStat *st [[buffer(14)]],\n"
        "                           constant GeoStokesP &p [[buffer(15)]],\n"
        "                           uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz;\n"
        "    const float ihx = 1.0f / p.hx, ihy = 1.0f / p.hy, ihz = 1.0f / p.hz;\n"
        "    const float ihx2 = ihx * ihx, ihy2 = ihy * ihy, ihz2 = ihz * ihz;\n"
        "    const float ihxy = ihx * ihy, ihxz = ihx * ihz, ihyz = ihy * ihz;\n"
        "    const bool ns = p.noslip != 0u;\n"
        "    if (gid.x <= nx && gid.y < ny && gid.z < nz) {\n"
        "        uint idx = (gid.z * ny + gid.y) * (nx + 1u) + gid.x;\n"
        "        if (gid.x == 0u || gid.x == nx) ux_o[idx] = 0.0f;\n"
        "        else {\n"
        "            uint cL = (gid.z * ny + gid.y) * nx + gid.x - 1u, cR = cL + 1u;\n"
        "            float uc = ux[idx], eL = eta[cL], eR = eta[cR], ea = harm4_safe(eL, eR, eL, eR);\n"
        "            float res = (2.0f * eR * (uc - ux[idx + 1u]) + 2.0f * eL * (uc - ux[idx - 1u])) * ihx2;\n"
        "            if (gid.y > 0u) res += ea * ((uc - ux[idx - (nx + 1u)]) * ihy2 + (uy[(gid.z * (ny + 1u) + gid.y) * nx + gid.x] - uy[(gid.z * (ny + 1u) + gid.y) * nx + gid.x - 1u]) * ihxy);\n"
        "            else if (ns) res += ea * (2.0f * uc * ihy2);\n"
        "            if (gid.y + 1u < ny) res += ea * ((uc - ux[idx + (nx + 1u)]) * ihy2 - (uy[(gid.z * (ny + 1u) + gid.y + 1u) * nx + gid.x] - uy[(gid.z * (ny + 1u) + gid.y + 1u) * nx + gid.x - 1u]) * ihxy);\n"
        "            else if (ns) res += ea * (2.0f * uc * ihy2);\n"
        "            if (gid.z > 0u) res += ea * ((uc - ux[idx - ny * (nx + 1u)]) * ihz2 + (uz[(gid.z * ny + gid.y) * nx + gid.x] - uz[(gid.z * ny + gid.y) * nx + gid.x - 1u]) * ihxz);\n"
        "            else if (ns) res += ea * (2.0f * uc * ihz2);\n"
        "            if (gid.z + 1u < nz) res += ea * ((uc - ux[idx + ny * (nx + 1u)]) * ihz2 - (uz[((gid.z + 1u) * ny + gid.y) * nx + gid.x] - uz[((gid.z + 1u) * ny + gid.y) * nx + gid.x - 1u]) * ihxz);\n"
        "            else if (ns) res += ea * (2.0f * uc * ihz2);\n"
        "            float ff = 0.5f * (fx_c[cL] + fx_c[cR]);\n"
        "            ux_o[idx] = uc + p.wu * ((ff - (res + (pr[cR] - pr[cL]) * ihx)) / du[idx]);\n"
        "        }\n"
        "    }\n"
        "    if (gid.x < nx && gid.y <= ny && gid.z < nz) {\n"
        "        uint idx = (gid.z * (ny + 1u) + gid.y) * nx + gid.x;\n"
        "        if (gid.y == 0u || gid.y == ny) uy_o[idx] = 0.0f;\n"
        "        else {\n"
        "            uint cB = (gid.z * ny + gid.y - 1u) * nx + gid.x, cT = (gid.z * ny + gid.y) * nx + gid.x;\n"
        "            float vc = uy[idx], eB = eta[cB], eT = eta[cT], ea = harm4_safe(eB, eT, eB, eT);\n"
        "            float res = (2.0f * eT * (vc - uy[idx + nx]) + 2.0f * eB * (vc - uy[idx - nx])) * ihy2;\n"
        "            if (gid.x > 0u) res += ea * ((vc - uy[idx - 1u]) * ihx2 + (ux[(gid.z * ny + gid.y) * (nx + 1u) + gid.x] - ux[(gid.z * ny + gid.y - 1u) * (nx + 1u) + gid.x]) * ihxy);\n"
        "            else if (ns) res += ea * (2.0f * vc * ihx2);\n"
        "            if (gid.x + 1u < nx) res += ea * ((vc - uy[idx + 1u]) * ihx2 - (ux[(gid.z * ny + gid.y) * (nx + 1u) + gid.x + 1u] - ux[(gid.z * ny + gid.y - 1u) * (nx + 1u) + gid.x + 1u]) * ihxy);\n"
        "            else if (ns) res += ea * (2.0f * vc * ihx2);\n"
        "            if (gid.z > 0u) res += ea * ((vc - uy[idx - (ny + 1u) * nx]) * ihz2 + (uz[(gid.z * ny + gid.y) * nx + gid.x] - uz[(gid.z * ny + gid.y - 1u) * nx + gid.x]) * ihyz);\n"
        "            else if (ns) res += ea * (2.0f * vc * ihz2);\n"
        "            if (gid.z + 1u < nz) res += ea * ((vc - uy[idx + (ny + 1u) * nx]) * ihz2 - (uz[((gid.z + 1u) * ny + gid.y) * nx + gid.x] - uz[((gid.z + 1u) * ny + gid.y - 1u) * nx + gid.x]) * ihyz);\n"
        "            else if (ns) res += ea * (2.0f * vc * ihz2);\n"
        "            float ff = 0.5f * (fy_c[cB] + fy_c[cT]);\n"
        "            uy_o[idx] = vc + p.wu * ((ff - (res + (pr[cT] - pr[cB]) * ihy)) / dv[idx]);\n"
        "        }\n"
        "    }\n"
        "    if (gid.x < nx && gid.y < ny && gid.z <= nz) {\n"
        "        uint idx = (gid.z * ny + gid.y) * nx + gid.x;\n"
        "        if (gid.z == 0u || gid.z == nz) uz_o[idx] = 0.0f;\n"
        "        else {\n"
        "            uint cF = ((gid.z - 1u) * ny + gid.y) * nx + gid.x, cK = idx;\n"
        "            float wc = uz[idx], eF = eta[cF], eK = eta[cK], ea = harm4_safe(eF, eK, eF, eK);\n"
        "            float res = (2.0f * eK * (wc - uz[idx + ny * nx]) + 2.0f * eF * (wc - uz[idx - ny * nx])) * ihz2;\n"
        "            if (gid.x > 0u) res += ea * ((wc - uz[idx - 1u]) * ihx2 + (ux[(gid.z * ny + gid.y) * (nx + 1u) + gid.x] - ux[((gid.z - 1u) * ny + gid.y) * (nx + 1u) + gid.x]) * ihxz);\n"
        "            else if (ns) res += ea * (2.0f * wc * ihx2);\n"
        "            if (gid.x + 1u < nx) res += ea * ((wc - uz[idx + 1u]) * ihx2 - (ux[(gid.z * ny + gid.y) * (nx + 1u) + gid.x + 1u] - ux[((gid.z - 1u) * ny + gid.y) * (nx + 1u) + gid.x + 1u]) * ihxz);\n"
        "            else if (ns) res += ea * (2.0f * wc * ihx2);\n"
        "            if (gid.y > 0u) res += ea * ((wc - uz[idx - nx]) * ihy2 + (uy[(gid.z * (ny + 1u) + gid.y) * nx + gid.x] - uy[((gid.z - 1u) * (ny + 1u) + gid.y) * nx + gid.x]) * ihyz);\n"
        "            else if (ns) res += ea * (2.0f * wc * ihy2);\n"
        "            if (gid.y + 1u < ny) res += ea * ((wc - uz[idx + nx]) * ihy2 - (uy[(gid.z * (ny + 1u) + gid.y + 1u) * nx + gid.x] - uy[((gid.z - 1u) * (ny + 1u) + gid.y + 1u) * nx + gid.x]) * ihyz);\n"
        "            else if (ns) res += ea * (2.0f * wc * ihy2);\n"
        "            float ff = 0.5f * (fz_c[cF] + fz_c[cK]);\n"
        "            uz_o[idx] = wc + p.wu * ((ff - (res + (pr[cK] - pr[cF]) * ihz)) / dw[idx]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stokes3d_p(device const float *ux [[buffer(0)]],\n"
        "                         device const float *uy [[buffer(1)]],\n"
        "                         device const float *uz [[buffer(2)]],\n"
        "                         device const float *inv_s [[buffer(3)]],\n"
        "                         device float *pr [[buffer(4)]],\n"
        "                         device GeoStat *st [[buffer(5)]],\n"
        "                         constant GeoStokesP &p [[buffer(6)]],\n"
        "                         uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz;\n"
        "    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) return;\n"
        "    uint c = (gid.z * ny + gid.y) * nx + gid.x;\n"
        "    uint u = (gid.z * ny + gid.y) * (nx + 1u) + gid.x;\n"
        "    uint v = (gid.z * (ny + 1u) + gid.y) * nx + gid.x;\n"
        "    float div = (ux[u + 1u] - ux[u]) / p.hx + (uy[v + nx] - uy[v]) / p.hy +\n"
        "                (uz[c + ny * nx] - uz[c]) / p.hz;\n"
        "    pr[c] -= p.wp * div * inv_s[c];\n"
        "}\n"
        "\n"
        "kernel void k_stokes_pmean_part(device const float *pr [[buffer(0)]],\n"
        "                                device float2 *part [[buffer(1)]],\n"
        "                                device GeoStat *st [[buffer(2)]],\n"
        "                                constant uint &n [[buffer(3)]],\n"
        "                                uint tgid [[threadgroup_position_in_grid]],\n"
        "                                uint tid [[thread_index_in_threadgroup]],\n"
        "                                uint gsz [[threads_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    float2 s = float2(0.0f);\n"
        "    uint bad = 0u;\n"
        "    for (uint i = tgid * 256u + tid; i < n; i += gsz) {\n"
        "        float v = pr[i];\n"
        "        if (!isfinite(v)) bad = ST_NONFINITE;\n"
        "        else s = df_add(s, float2(v, 0.0f));\n"
        "    }\n"
        "    if (bad != 0u) geo_set_st(st, bad);\n"
        "    threadgroup float2 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        float ox = simd_shuffle_down(s.x, o), oy = simd_shuffle_down(s.y, o);\n"
        "        s = df_add(s, float2(ox, oy));\n"
        "    }\n"
        "    if (slid == 0u) red[sg] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 v = slid < 8u ? red[slid] : float2(0.0f);\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            float ox = simd_shuffle_down(v.x, o), oy = simd_shuffle_down(v.y, o);\n"
        "            v = df_add(v, float2(ox, oy));\n"
        "        }\n"
        "        if (slid == 0u) part[tgid] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stokes_pmean_fin(device const float2 *part [[buffer(0)]],\n"
        "                               device float *mean_out [[buffer(1)]],\n"
        "                               device GeoStat *st [[buffer(2)]],\n"
        "                               constant uint2 &pn [[buffer(3)]],\n"
        "                               uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(geo_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    float2 s = float2(0.0f);\n"
        "    for (uint i = tid; i < pn.x; i += 32u) s = df_add(s, part[i]);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        float ox = simd_shuffle_down(s.x, o), oy = simd_shuffle_down(s.y, o);\n"
        "        s = df_add(s, float2(ox, oy));\n"
        "    }\n"
        "    if (tid == 0u) mean_out[0] = (s.x + s.y) / float(pn.y);\n"
        "}\n"
        "\n"
        "kernel void k_stokes_psub_and_fin(device const float *ux [[buffer(0)]],\n"
        "                                  device const float *uy [[buffer(1)]],\n"
        "                                  device const float *uz [[buffer(2)]],\n"
        "                                  device float *pr [[buffer(3)]],\n"
        "                                  device const float *pmean_b [[buffer(4)]],\n"
        "                                  device float *red_part [[buffer(5)]],\n"
        "                                  device GeoStat *st [[buffer(6)]],\n"
        "                                  constant GeoStokesP &p [[buffer(7)]],\n"
        "                                  uint tgid [[threadgroup_position_in_grid]],\n"
        "                                  uint tid [[thread_index_in_threadgroup]],\n"
        "                                  uint gsz [[threads_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz, n = nx * ny * nz;\n"
        "    const float pm = pmean_b[0];\n"
        "    const float ihx = 1.0f / p.hx, ihy = 1.0f / p.hy, ihz = 1.0f / p.hz;\n"
        "    const bool do_red = (p.mask & 4u) != 0u;\n"
        "    uint bad = 0u;\n"
        "    float ke = 0.0f, mdiv = 0.0f, usc = 0.0f, uss = 0.0f, upk = 0.0f, psc = 0.0f, pss = 0.0f;\n"
        "    for (uint c = tgid * 256u + tid; c < n; c += gsz) {\n"
        "        float pv = pr[c] - pm;\n"
        "        pr[c] = pv;\n"
        "        uint k = c / (nx * ny), rem = c - k * (nx * ny);\n"
        "        uint j = rem / nx, i = rem - j * nx;\n"
        "        uint u = (k * ny + j) * (nx + 1u) + i;\n"
        "        uint v = (k * (ny + 1u) + j) * nx + i;\n"
        "        float u0 = ux[u], u1 = ux[u + 1u], v0 = uy[v], v1 = uy[v + nx];\n"
        "        float w0 = nz > 1u ? uz[c] : 0.0f, w1 = nz > 1u ? uz[c + nx * ny] : 0.0f;\n"
        "        if (!isfinite(pv) || !isfinite(u0) || !isfinite(u1) || !isfinite(v0) || !isfinite(v1) || !isfinite(w0) || !isfinite(w1)) {\n"
        "            bad = ST_NONFINITE;\n"
        "        } else if (do_red) {\n"
        "            float div = fabs((u1 - u0) * ihx + (v1 - v0) * ihy + (nz > 1u ? (w1 - w0) * ihz : 0.0f));\n"
        "            if (div > mdiv) mdiv = div;\n"
        "            float uc = 0.5f * (u0 + u1), vc = 0.5f * (v0 + v1), wc = 0.5f * (w0 + w1);\n"
        "            float spd = sqrt(uc * uc + vc * vc + wc * wc);\n"
        "            ssq_add(usc, uss, spd);\n"
        "            if (spd > upk) upk = spd;\n"
        "            ke += 0.5f * (uc * uc + vc * vc + wc * wc);\n"
        "            ssq_add(psc, pss, pv);\n"
        "        }\n"
        "    }\n"
        "    if (bad != 0u) geo_set_st(st, bad);\n"
        "    if (!do_red) return;\n"
        "    threadgroup float r_ke[8], r_md[8], r_usc[8], r_uss[8], r_upk[8], r_psc[8], r_pss[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    ke = simd_sum(ke); mdiv = simd_max(mdiv); upk = simd_max(upk);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        ssq_merge(usc, uss, simd_shuffle_down(usc, o), simd_shuffle_down(uss, o));\n"
        "        ssq_merge(psc, pss, simd_shuffle_down(psc, o), simd_shuffle_down(pss, o));\n"
        "    }\n"
        "    if (slid == 0u) { r_ke[sg]=ke; r_md[sg]=mdiv; r_usc[sg]=usc; r_uss[sg]=uss; r_upk[sg]=upk; r_psc[sg]=psc; r_pss[sg]=pss; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float k1 = slid < 8u ? r_ke[slid] : 0.0f;\n"
        "        float m1 = slid < 8u ? r_md[slid] : 0.0f;\n"
        "        float u1 = slid < 8u ? r_usc[slid] : 0.0f, u2 = slid < 8u ? r_uss[slid] : 0.0f;\n"
        "        float pk1 = slid < 8u ? r_upk[slid] : 0.0f;\n"
        "        float p1 = slid < 8u ? r_psc[slid] : 0.0f, p2 = slid < 8u ? r_pss[slid] : 0.0f;\n"
        "        k1 = simd_sum(k1); m1 = simd_max(m1); pk1 = simd_max(pk1);\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            ssq_merge(u1, u2, simd_shuffle_down(u1, o), simd_shuffle_down(u2, o));\n"
        "            ssq_merge(p1, p2, simd_shuffle_down(p1, o), simd_shuffle_down(p2, o));\n"
        "        }\n"
        "        if (slid == 0u) {\n"
        "            uint base = tgid * 8u;\n"
        "            red_part[base + 0u] = k1; red_part[base + 1u] = m1;\n"
        "            red_part[base + 2u] = u1; red_part[base + 3u] = u2;\n"
        "            red_part[base + 4u] = pk1; red_part[base + 5u] = p1;\n"
        "            red_part[base + 6u] = p2; red_part[base + 7u] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stokes_red_fin(device const float *red_part [[buffer(0)]],\n"
        "                             device float *sum_out [[buffer(1)]],\n"
        "                             device GeoStat *st [[buffer(2)]],\n"
        "                             constant uint4 &meta [[buffer(3)]],\n"
        "                             uint tid [[thread_index_in_threadgroup]]) {\n"
        "    // meta = {n_blks, n_cells, iters_used, has_sum_out}\n"
        "    if (simd_broadcast(geo_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    float ke = 0.0f, mdiv = 0.0f, usc = 0.0f, uss = 0.0f, upk = 0.0f, psc = 0.0f, pss = 0.0f;\n"
        "    for (uint i = tid; i < meta.x; i += 32u) {\n"
        "        uint b = i * 8u;\n"
        "        ke += red_part[b + 0u];\n"
        "        if (red_part[b + 1u] > mdiv) mdiv = red_part[b + 1u];\n"
        "        ssq_merge(usc, uss, red_part[b + 2u], red_part[b + 3u]);\n"
        "        if (red_part[b + 4u] > upk) upk = red_part[b + 4u];\n"
        "        ssq_merge(psc, pss, red_part[b + 5u], red_part[b + 6u]);\n"
        "    }\n"
        "    ke = simd_sum(ke); mdiv = simd_max(mdiv); upk = simd_max(upk);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        ssq_merge(usc, uss, simd_shuffle_down(usc, o), simd_shuffle_down(uss, o));\n"
        "        ssq_merge(psc, pss, simd_shuffle_down(psc, o), simd_shuffle_down(pss, o));\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->total_val = ke;\n"
        "        st->aux_val = mdiv;\n"
        "        st->ssq_sc = usc;\n"
        "        st->ssq_ss = uss;\n"
        "        st->peak_val = upk;\n"
        "        atomic_store_explicit(&st->max_iters, meta.z, memory_order_relaxed);\n"
        "        if (meta.w != 0u) {\n"
        "            float fn = float(meta.y);\n"
        "            float urms = usc > 0.0f ? usc * sqrt(uss / fn) : 0.0f;\n"
        "            float prms = psc > 0.0f ? psc * sqrt(pss / fn) : 0.0f;\n"
        "            float ke_m = ke / fn;\n"
        "            if (!isfinite(mdiv) || !isfinite(urms) || !isfinite(upk) || !isfinite(prms) || !isfinite(ke_m)) {\n"
        "                geo_set_st(st, ST_NONFINITE);\n"
        "            }\n"
        "            sum_out[0] = 0.0f;\n"
        "            sum_out[1] = mdiv;\n"
        "            sum_out[2] = urms;\n"
        "            sum_out[3] = upk;\n"
        "            sum_out[4] = prms;\n"
        "            sum_out[5] = ke_m;\n"
        "            sum_out[6] = float(meta.z);\n"
        "            sum_out[7] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stokes_thermal_step(device const float *t_in [[buffer(0)]],\n"
        "                                  device const float *ux [[buffer(1)]],\n"
        "                                  device const float *uy [[buffer(2)]],\n"
        "                                  device const float *uz [[buffer(3)]],\n"
        "                                  device float *t_out [[buffer(4)]],\n"
        "                                  device GeoStat *st [[buffer(5)]],\n"
        "                                  constant GeoStokesP &p [[buffer(6)]],\n"
        "                                  uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    const uint nx = p.nx, ny = p.ny, nz = p.nz;\n"
        "    if (gid.x >= nx || gid.y >= ny || gid.z >= nz) return;\n"
        "    uint c = (gid.z * ny + gid.y) * nx + gid.x;\n"
        "    float tc = t_in[c];\n"
        "    float tL = gid.x > 0u ? t_in[c - 1u] : tc;\n"
        "    float tR = gid.x + 1u < nx ? t_in[c + 1u] : tc;\n"
        "    float tB = gid.y > 0u ? t_in[c - nx] : tc;\n"
        "    float tT = gid.y + 1u < ny ? t_in[c + nx] : tc;\n"
        "    float ihx = 1.0f / p.hx, ihy = 1.0f / p.hy, ihz = 1.0f / p.hz;\n"
        "    float diff = (p.kappa_t * p.dt) * ((tL - 2.0f * tc + tR) * ihx * ihx + (tB - 2.0f * tc + tT) * ihy * ihy);\n"
        "    uint u = (gid.z * ny + gid.y) * (nx + 1u) + gid.x;\n"
        "    uint v = (gid.z * (ny + 1u) + gid.y) * nx + gid.x;\n"
        "    float uL = ux[u], uR = ux[u + 1u], vB = uy[v], vT = uy[v + nx];\n"
        "    float flxR = uR >= 0.0f ? uR * tc : uR * tR;\n"
        "    float flxL = uL >= 0.0f ? uL * tL : uL * tc;\n"
        "    float flxT = vT >= 0.0f ? vT * tc : vT * tT;\n"
        "    float flxB = vB >= 0.0f ? vB * tB : vB * tc;\n"
        "    float adv = -p.dt * ((flxR - flxL) * ihx + (flxT - flxB) * ihy);\n"
        "    if (nz > 1u) {\n"
        "        uint pl = nx * ny;\n"
        "        float tF = gid.z > 0u ? t_in[c - pl] : tc;\n"
        "        float tK = gid.z + 1u < nz ? t_in[c + pl] : tc;\n"
        "        diff += (p.kappa_t * p.dt) * (tF - 2.0f * tc + tK) * ihz * ihz;\n"
        "        float wF = uz[c], wK = uz[c + pl];\n"
        "        float flxK = wK >= 0.0f ? wK * tc : wK * tK;\n"
        "        float flxF = wF >= 0.0f ? wF * tF : wF * tc;\n"
        "        adv -= p.dt * (flxK - flxF) * ihz;\n"
        "    }\n"
        "    float tn = tc + diff + adv;\n"
        "    if (!isfinite(tn)) geo_set_st(st, ST_NONFINITE);\n"
        "    t_out[c] = tn;\n"
        "}\n"
        "\n"
        "// ---- PILLAR 2: Exact Okada (1985/1992) Rectangular Fault Dislocation + dCFS ----\n"
        "kernel void k_okada_prep_faults(device const float *faults_in [[buffer(0)]],\n"
        "                                device GeoOkadaFault *fpre [[buffer(1)]],\n"
        "                                device GeoStat *st [[buffer(2)]],\n"
        "                                constant uint &nf [[buffer(3)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= nf) return;\n"
        "    uint base = gid * 12u;\n"
        "    bool bad_nf = false;\n"
        "    for (uint k = 0u; k < 12u; k++) if (!isfinite(faults_in[base + k])) bad_nf = true;\n"
        "    if (bad_nf) { geo_set_st(st, ST_NONFINITE); return; }\n"
        "    float dc = faults_in[base + 2u], L = faults_in[base + 3u], W = faults_in[base + 4u];\n"
        "    float str = faults_in[base + 5u], dip = faults_in[base + 6u];\n"
        "    if (dc <= 0.0f || L <= 0.0f || W <= 0.0f || dip <= 0.0f || dip > GEO_HALF_PI + 1.0e-5f) {\n"
        "        geo_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    float sd = sin(dip), cd = cos(dip);\n"
        "    uint vert = fabs(cd) < 1.0e-3f ? 1u : 0u;\n"
        "    if (vert != 0u) { cd = 0.0f; sd = 1.0f; }\n"
        "    if (dc - 0.5f * W * sd < -1.0e-4f * (dc + W)) {\n"
        "        geo_set_st(st, ST_RANGE); return;\n"
        "    }\n"
        "    GeoOkadaFault fp;\n"
        "    fp.xf = faults_in[base + 0u]; fp.yf = faults_in[base + 1u];\n"
        "    fp.depth_c = dc; fp.half_l = 0.5f * L; fp.half_w = 0.5f * W;\n"
        "    fp.sphi = sin(str); fp.cphi = cos(str);\n"
        "    fp.sd = sd; fp.cd = cd;\n"
        "    fp.u1 = faults_in[base + 7u]; fp.u2 = faults_in[base + 8u]; fp.u3i = -faults_in[base + 9u];\n"
        "    fp.vert = vert; fp.pad0 = 0u; fp.pad1 = 0u; fp.pad2 = 0u;\n"
        "    fpre[gid] = fp;\n"
        "}\n"
        "\n"
        "static inline void gpu_okada_ua(float xi, float et, float q, float sd, float cd, float s_z,\n"
        "                                float f1, float f2, float u1, float u2, float u3i, float soft2,\n"
        "                                bool need_g, float sgn, thread float3 &val,\n"
        "                                thread float3 &gx, thread float3 &gy, thread float3 &gz) {\n"
        "    float R2 = xi * xi + et * et + q * q;\n"
        "    if (R2 < soft2) R2 = soft2;\n"
        "    float R = sqrt(R2), invR = 1.0f / R, invR3 = invR / R2;\n"
        "    float d_xi = R + xi, d_et = R + et;\n"
        "    bool s_xi = fabs(d_xi) < 1.0e-12f * R, s_et = fabs(d_et) < 1.0e-12f * R;\n"
        "    float x11 = s_xi ? 0.0f : (invR / d_xi);\n"
        "    float y11 = s_et ? 0.0f : (invR / d_et);\n"
        "    float ale = s_et ? -log(max(R - et, 1.0e-30f)) : log(d_et);\n"
        "    float axi = s_xi ? -log(max(R - xi, 1.0e-30f)) : log(d_xi);\n"
        "    float tt = fabs(q) < 1.0e-12f * R ? 0.0f : atan((xi * et) / (q * R));\n"
        "    float3 v = float3(0.0f);\n"
        "    if (u1 != 0.0f) {\n"
        "        float a0 = 0.5f * tt + f2 * xi * q * y11, a1 = f2 * q * invR, a2 = f1 * ale - f2 * q * q * y11;\n"
        "        v += u1 * float3(a0, a1 * cd - a2 * sd, a1 * sd + a2 * cd);\n"
        "    }\n"
        "    if (u2 != 0.0f) {\n"
        "        float a0 = f2 * q * invR, a1 = 0.5f * tt + f2 * et * q * x11, a2 = f1 * axi - f2 * q * q * x11;\n"
        "        v += u2 * float3(a0, a1 * cd - a2 * sd, a1 * sd + a2 * cd);\n"
        "    }\n"
        "    if (u3i != 0.0f) {\n"
        "        float a0 = -f1 * ale - f2 * q * q * y11, a1 = -f1 * axi - f2 * q * q * x11;\n"
        "        float a2 = 0.5f * tt - f2 * q * (et * x11 + xi * y11);\n"
        "        v += u3i * float3(a0, a1 * cd - a2 * sd, a1 * sd + a2 * cd);\n"
        "    }\n"
        "    val += sgn * v;\n"
        "    if (!need_g) return;\n"
        "    float x32 = s_xi ? 0.0f : (((2.0f * R + xi) * invR3) / (d_xi * d_xi));\n"
        "    float y32 = s_et ? 0.0f : (((2.0f * R + et) * invR3) / (d_et * d_et));\n"
        "    float xq2 = xi * xi + q * q, eq2 = et * et + q * q;\n"
        "    float tt_xi = (fabs(q) < 1.0e-12f * R || xq2 < 1.0e-24f * R2) ? 0.0f : (q * et) / (R * xq2);\n"
        "    float tt_et = (fabs(q) < 1.0e-12f * R || eq2 < 1.0e-24f * R2) ? 0.0f : (q * xi) / (R * eq2);\n"
        "    float tt_q = (xq2 < 1.0e-24f * R2 || eq2 < 1.0e-24f * R2) ? 0.0f : -(xi * et * invR) * ((1.0f / xq2) + (1.0f / eq2));\n"
        "    float3 dx = float3(0.0f), de = float3(0.0f), dq = float3(0.0f);\n"
        "    if (u1 != 0.0f) {\n"
        "        float x0 = 0.5f * tt_xi + f2 * q * (y11 - xi * xi * y32), x1 = -f2 * xi * q * invR3, x2 = f1 * xi * y11 + f2 * xi * q * q * y32;\n"
        "        float e0 = 0.5f * tt_et - f2 * xi * q * invR3, e1 = -f2 * et * q * invR3, e2 = f1 * invR + f2 * q * q * invR3;\n"
        "        float q0 = 0.5f * tt_q + f2 * xi * (y11 - q * q * y32), q1 = f2 * (invR - q * q * invR3), q2 = f1 * q * y11 - f2 * q * (2.0f * y11 - q * q * y32);\n"
        "        dx += u1 * float3(x0, x1 * cd - x2 * sd, x1 * sd + x2 * cd);\n"
        "        de += u1 * float3(e0, e1 * cd - e2 * sd, e1 * sd + e2 * cd);\n"
        "        dq += u1 * float3(q0, q1 * cd - q2 * sd, q1 * sd + q2 * cd);\n"
        "    }\n"
        "    if (u2 != 0.0f) {\n"
        "        float x0 = -f2 * xi * q * invR3, x1 = 0.5f * tt_xi - f2 * et * q * invR3, x2 = f1 * invR + f2 * q * q * invR3;\n"
        "        float e0 = -f2 * et * q * invR3, e1 = 0.5f * tt_et + f2 * q * (x11 - et * et * x32), e2 = f1 * et * x11 + f2 * et * q * q * x32;\n"
        "        float q0 = f2 * (invR - q * q * invR3), q1 = 0.5f * tt_q + f2 * et * (x11 - q * q * x32), q2 = f1 * q * x11 - f2 * q * (2.0f * x11 - q * q * x32);\n"
        "        dx += u2 * float3(x0, x1 * cd - x2 * sd, x1 * sd + x2 * cd);\n"
        "        de += u2 * float3(e0, e1 * cd - e2 * sd, e1 * sd + e2 * cd);\n"
        "        dq += u2 * float3(q0, q1 * cd - q2 * sd, q1 * sd + q2 * cd);\n"
        "    }\n"
        "    if (u3i != 0.0f) {\n"
        "        float x0 = -f1 * xi * y11 + f2 * xi * q * q * y32, x1 = -f1 * invR + f2 * q * q * invR3, x2 = 0.5f * tt_xi - f2 * q * (-et * invR3 + y11 - xi * xi * y32);\n"
        "        float e0 = -f1 * invR + f2 * q * q * invR3, e1 = -f1 * et * x11 + f2 * et * q * q * x32, e2 = 0.5f * tt_et - f2 * q * (x11 - et * et * x32 - xi * invR3);\n"
        "        float q0 = -f1 * q * y11 - f2 * q * (2.0f * y11 - q * q * y32), q1 = -f1 * q * x11 - f2 * q * (2.0f * x11 - q * q * x32), q2 = 0.5f * tt_q - f2 * ((et * x11 + xi * y11) - q * q * (et * x32 + xi * y32));\n"
        "        dx += u3i * float3(x0, x1 * cd - x2 * sd, x1 * sd + x2 * cd);\n"
        "        de += u3i * float3(e0, e1 * cd - e2 * sd, e1 * sd + e2 * cd);\n"
        "        dq += u3i * float3(q0, q1 * cd - q2 * sd, q1 * sd + q2 * cd);\n"
        "    }\n"
        "    gx += sgn * dx;\n"
        "    gy += sgn * (de * cd + dq * sd);\n"
        "    gz += sgn * (s_z * (de * sd - dq * cd));\n"
        "}\n"
        "\n"
        "static inline float gpu_log1p(float x) {\n"
        "    if (fabs(x) < 1.0e-4f) return x * (1.0f - x * (0.5f - x * (1.0f / 3.0f - 0.25f * x)));\n"
        "    float u = 1.0f + x;\n"
        "    return u == 1.0f ? x : log(u) * (x / (u - 1.0f));\n"
        "}\n"
        "\n"
        "static inline void gpu_okada_ubc(float xi, float et, float q, float z, float sd, float cd, bool vert,\n"
        "                                 float alpha, float f_1a, float f_a, float u1, float u2, float u3i, float soft2,\n"
        "                                 bool need_g, float sgn, thread float3 &val,\n"
        "                                 thread float3 &gx, thread float3 &gy, thread float3 &gz) {\n"
        "    float R2 = xi * xi + et * et + q * q;\n"
        "    if (R2 < soft2) R2 = soft2;\n"
        "    float R = sqrt(R2), invR = 1.0f / R, invR3 = invR / R2, invR5 = invR3 / R2;\n"
        "    float d_xi = R + xi, d_et = R + et;\n"
        "    bool s_xi = fabs(d_xi) < 1.0e-12f * R, s_et = fabs(d_et) < 1.0e-12f * R;\n"
        "    float x11 = s_xi ? 0.0f : (invR / d_xi), y11 = s_et ? 0.0f : (invR / d_et);\n"
        "    float x32 = s_xi ? 0.0f : (((2.0f * R + xi) * invR3) / (d_xi * d_xi));\n"
        "    float y32 = s_et ? 0.0f : (((2.0f * R + et) * invR3) / (d_et * d_et));\n"
        "    float ale = s_et ? -log(max(R - et, 1.0e-30f)) : log(d_et);\n"
        "    float tt = fabs(q) < 1.0e-12f * R ? 0.0f : atan((xi * et) / (q * R));\n"
        "    float d_t = et * sd - q * cd, y_t = et * cd + q * sd;\n"
        "    float Rd = max(R + d_t, 1.0e-12f * R), Rd2 = Rd * Rd, Rd3 = Rd2 * Rd, D11 = invR / Rd;\n"
        "    float xq2 = xi * xi + q * q;\n"
        "    float I1, I2, I3, I4, I5;\n"
        "    float3 I1g = float3(0.0f), I2g = float3(0.0f), I3g = float3(0.0f), I4g = float3(0.0f), I5g = float3(0.0f);\n"
        "    float3 aleg = float3(xi * y11, invR * cd + q * y11 * sd, -(invR * sd - q * y11 * cd));\n"
        "    if (vert) {\n"
        "        I4 = -q / Rd; I5 = -(xi * sd) / Rd;\n"
        "        I3 = 0.5f * ((et / Rd) + (y_t * q) / Rd2 - ale); I2 = -ale - I3; I1 = -0.5f * (xi * q) / Rd2;\n"
        "        if (need_g) {\n"
        "            I4g = float3((xi * q * invR) / Rd2, -sd / Rd + (q * y_t * invR) / Rd2, -q * D11);\n"
        "            I5g = float3(-sd / Rd + (xi * xi * sd * invR) / Rd2, (xi * sd * y_t * invR) / Rd2, -xi * sd * D11);\n"
        "            I3g = 0.5f * float3(-(et * xi * invR) / Rd2 - (2.0f * y_t * q * xi * invR) / Rd3 - aleg.x,\n"
        "                                -(et * y_t * invR) / Rd2 + (2.0f * y_t * sd) / Rd2 - (2.0f * y_t * q * y_t * invR) / Rd3 - aleg.y,\n"
        "                                -sd / Rd + et * D11 + (2.0f * y_t * q * D11) / Rd - aleg.z);\n"
        "            I2g = -aleg - I3g;\n"
        "            I1g = float3(-0.5f * q / Rd2 + (xi * xi * q * invR) / Rd3,\n"
        "                         -0.5f * (xi * sd) / Rd2 + (xi * q * y_t * invR) / Rd3, -(xi * q * D11) / Rd);\n"
        "        }\n"
        "    } else {\n"
        "        float X = sqrt(max(xq2, 1.0e-30f * R2));\n"
        "        if (!s_et && sd > 0.0f) {\n"
        "            float w = (-q - et * (cd / (1.0f + sd))) / d_et;\n"
        "            float wc = w * cd;\n"
        "            float l1 = fabs(wc) < 0.5f ? gpu_log1p(wc) : log(Rd / d_et);\n"
        "            I4 = (l1 / cd) + (cd / (1.0f + sd)) * ale;\n"
        "        } else I4 = (log(Rd) - sd * ale) / cd;\n"
        "        float RX = R + X, N = et * (X + q * cd) + X * RX * sd, D = xi * RX * cd;\n"
        "        I5 = (-2.0f / cd) * atan2(D, N);\n"
        "        I3 = ((y_t / Rd) / cd) - ale + (sd / cd) * I4; I2 = -ale - I3; I1 = -(xi / (cd * Rd)) - (sd / cd) * I5;\n"
        "        if (need_g) {\n"
        "            I4g = float3((xi * D11 - sd * aleg.x) / cd, (y_t * D11 - sd * aleg.y) / cd, (-invR - sd * aleg.z) / cd);\n"
        "            I3g = float3((-(y_t * xi * invR) / Rd2) / cd - aleg.x + (sd / cd) * I4g.x,\n"
        "                         ((1.0f / Rd) - (y_t * y_t * invR) / Rd2) / cd - aleg.y + (sd / cd) * I4g.y,\n"
        "                         (y_t * D11) / cd - aleg.z + (sd / cd) * I4g.z);\n"
        "            I2g = -aleg - I3g;\n"
        "            float nd2 = N * N + D * D;\n"
        "            if (nd2 > 1.0e-30f * R2 * R2) {\n"
        "                float inv_nd2 = (2.0f / cd) / nd2;\n"
        "                float3 Xg = float3(xi / X, (q * sd) / X, (q * cd) / X);\n"
        "                float3 Rg = float3(xi * invR, y_t * invR, -d_t * invR);\n"
        "                float3 RXg = Rg + Xg;\n"
        "                float3 Ng = float3(et * Xg.x + (Xg.x * RX + X * RXg.x) * sd,\n"
        "                                   cd * (X + q * cd) + et * (Xg.y + sd * cd) + (Xg.y * RX + X * RXg.y) * sd,\n"
        "                                   -sd * (X + q * cd) + et * (Xg.z + cd * cd) + (Xg.z * RX + X * RXg.z) * sd);\n"
        "                float3 Dg = float3((RX + xi * RXg.x) * cd, xi * RXg.y * cd, xi * RXg.z * cd);\n"
        "                I5g = inv_nd2 * (D * Ng - N * Dg);\n"
        "            }\n"
        "            I1g = float3(((-1.0f / Rd) + (xi * xi * invR) / Rd2) / cd - (sd / cd) * I5g.x,\n"
        "                         ((xi * y_t * invR) / Rd2) / cd - (sd / cd) * I5g.y,\n"
        "                         (-xi * D11) / cd - (sd / cd) * I5g.z);\n"
        "        }\n"
        "    }\n"
        "    float invRe = s_et ? 0.0f : (1.0f / d_et), A = q * invRe, qR = q * invR;\n"
        "    float3 vb = float3(0.0f), vc = float3(0.0f);\n"
        "    if (u1 != 0.0f) {\n"
        "        vb += u1 * float3(xi * q * y11 + tt + f_1a * I1 * sd,\n"
        "                          y_t * q * y11 + A * cd + f_1a * I2 * sd,\n"
        "                          d_t * q * y11 + A * sd + f_1a * I4 * sd);\n"
        "    }\n"
        "    if (u2 != 0.0f) {\n"
        "        vb += u2 * float3(qR - f_1a * I3 * sd * cd,\n"
        "                          y_t * q * x11 + cd * tt - f_1a * I1 * sd * cd,\n"
        "                          d_t * q * x11 + sd * tt - f_1a * I5 * sd * cd);\n"
        "    }\n"
        "    if (u3i != 0.0f) {\n"
        "        vb += u3i * float3(-q * q * y11 + f_1a * I3 * sd * sd,\n"
        "                           d_t * q * x11 + sd * (xi * q * y11 - tt) + f_1a * I1 * sd * sd,\n"
        "                           -y_t * q * x11 - cd * (xi * q * y11 - tt) + f_1a * I5 * sd * sd);\n"
        "    }\n"
        "    float c_t = d_t + z, h = q * cd - z, Z32 = sd * invR3 - h * y32;\n"
        "    if (z != 0.0f || need_g) {\n"
        "        if (u1 != 0.0f) {\n"
        "            float a0 = f_a * xi * y11 * cd - alpha * xi * q * Z32;\n"
        "            float a1 = f_a * (cd * invR + 2.0f * q * y11 * sd) - alpha * c_t * q * invR3;\n"
        "            float a2 = f_a * q * y11 * cd - alpha * (c_t * et * invR3 - z * y11 + xi * xi * Z32);\n"
        "            vc += u1 * float3(-a0, -(a1 * cd - a2 * sd), a1 * sd + a2 * cd);\n"
        "        }\n"
        "        if (u2 != 0.0f) {\n"
        "            float a0 = f_a * cd * invR - q * y11 * sd - alpha * c_t * q * invR3;\n"
        "            float a1 = f_a * y_t * x11 - alpha * c_t * et * q * x32;\n"
        "            float a2 = -d_t * x11 - xi * y11 * sd - alpha * c_t * (x11 - q * q * x32);\n"
        "            vc += u2 * float3(-a0, -(a1 * cd - a2 * sd), a1 * sd + a2 * cd);\n"
        "        }\n"
        "        if (u3i != 0.0f) {\n"
        "            float a0 = -f_a * (sd * invR + q * y11 * cd) - alpha * (z * y11 - q * q * Z32);\n"
        "            float a1 = f_a * 2.0f * xi * y11 * sd + d_t * x11 - alpha * c_t * (x11 - q * q * x32);\n"
        "            float a2 = f_a * (y_t * x11 + xi * y11 * cd) + alpha * q * (c_t * et * x32 + xi * Z32);\n"
        "            vc += u3i * float3(-a0, -(a1 * cd - a2 * sd), a1 * sd + a2 * cd);\n"
        "        }\n"
        "    }\n"
        "    val += sgn * (vb + z * vc);\n"
        "    if (!need_g) return;\n"
        "    float eq2 = et * et + q * q;\n"
        "    float tt_xi = (fabs(q) < 1.0e-12f * R || xq2 < 1.0e-24f * R2) ? 0.0f : (q * et) / (R * xq2);\n"
        "    float tt_et = (fabs(q) < 1.0e-12f * R || eq2 < 1.0e-24f * R2) ? 0.0f : (q * xi) / (R * eq2);\n"
        "    float tt_q = (xq2 < 1.0e-24f * R2 || eq2 < 1.0e-24f * R2) ? 0.0f : -(xi * et * invR) * ((1.0f / xq2) + (1.0f / eq2));\n"
        "    float3 ttg = float3(tt_xi, tt_et * cd + tt_q * sd, -(tt_et * sd - tt_q * cd));\n"
        "    float3 y11g = float3(-xi * y32, -invR3 * cd - q * y32 * sd, invR3 * sd - q * y32 * cd);\n"
        "    float3 x11g = float3(-invR3, -et * x32 * cd - q * x32 * sd, et * x32 * sd - q * x32 * cd);\n"
        "    float3 Ag = float3(-A * aleg.x, sd * invRe - A * aleg.y, cd * invRe - A * aleg.z);\n"
        "    float3 qRg = float3(-xi * q * invR3, sd * invR - q * y_t * invR3, cd * invR + q * d_t * invR3);\n"
        "    float3 bx = float3(0.0f), by = float3(0.0f), bz = vc;\n"
        "    if (u1 != 0.0f) {\n"
        "        bx += u1 * float3(q * y11 + xi * q * y11g.x + ttg.x + f_1a * I1g.x * sd,\n"
        "                          y_t * q * y11g.x + Ag.x * cd + f_1a * I2g.x * sd,\n"
        "                          d_t * q * y11g.x + Ag.x * sd + f_1a * I4g.x * sd);\n"
        "        by += u1 * float3(xi * (sd * y11 + q * y11g.y) + ttg.y + f_1a * I1g.y * sd,\n"
        "                          q * y11 + y_t * (sd * y11 + q * y11g.y) + Ag.y * cd + f_1a * I2g.y * sd,\n"
        "                          d_t * (sd * y11 + q * y11g.y) + Ag.y * sd + f_1a * I4g.y * sd);\n"
        "        bz += u1 * float3(xi * (cd * y11 + q * y11g.z) + ttg.z + f_1a * I1g.z * sd,\n"
        "                          y_t * (cd * y11 + q * y11g.z) + Ag.z * cd + f_1a * I2g.z * sd,\n"
        "                          -q * y11 + d_t * (cd * y11 + q * y11g.z) + Ag.z * sd + f_1a * I4g.z * sd);\n"
        "    }\n"
        "    if (u2 != 0.0f) {\n"
        "        bx += u2 * float3(qRg.x - f_1a * I3g.x * sd * cd,\n"
        "                          y_t * q * x11g.x + cd * ttg.x - f_1a * I1g.x * sd * cd,\n"
        "                          d_t * q * x11g.x + sd * ttg.x - f_1a * I5g.x * sd * cd);\n"
        "        by += u2 * float3(qRg.y - f_1a * I3g.y * sd * cd,\n"
        "                          q * x11 + y_t * (sd * x11 + q * x11g.y) + cd * ttg.y - f_1a * I1g.y * sd * cd,\n"
        "                          d_t * (sd * x11 + q * x11g.y) + sd * ttg.y - f_1a * I5g.y * sd * cd);\n"
        "        bz += u2 * float3(qRg.z - f_1a * I3g.z * sd * cd,\n"
        "                          y_t * (cd * x11 + q * x11g.z) + cd * ttg.z - f_1a * I1g.z * sd * cd,\n"
        "                          -q * x11 + d_t * (cd * x11 + q * x11g.z) + sd * ttg.z - f_1a * I5g.z * sd * cd);\n"
        "    }\n"
        "    if (u3i != 0.0f) {\n"
        "        bx += u3i * float3(-q * q * y11g.x + f_1a * I3g.x * sd * sd,\n"
        "                           d_t * q * x11g.x + sd * (q * y11 + xi * q * y11g.x - ttg.x) + f_1a * I1g.x * sd * sd,\n"
        "                           -y_t * q * x11g.x - cd * (q * y11 + xi * q * y11g.x - ttg.x) + f_1a * I5g.x * sd * sd);\n"
        "        by += u3i * float3(-2.0f * q * sd * y11 - q * q * y11g.y + f_1a * I3g.y * sd * sd,\n"
        "                           d_t * (sd * x11 + q * x11g.y) + sd * (xi * (sd * y11 + q * y11g.y) - ttg.y) + f_1a * I1g.y * sd * sd,\n"
        "                           -q * x11 - y_t * (sd * x11 + q * x11g.y) - cd * (xi * (sd * y11 + q * y11g.y) - ttg.y) + f_1a * I5g.y * sd * sd);\n"
        "        bz += u3i * float3(-2.0f * q * cd * y11 - q * q * y11g.z + f_1a * I3g.z * sd * sd,\n"
        "                           -q * x11 + d_t * (cd * x11 + q * x11g.z) + sd * (xi * (cd * y11 + q * y11g.z) - ttg.z) + f_1a * I1g.z * sd * sd,\n"
        "                           -y_t * (cd * x11 + q * x11g.z) - cd * (xi * (cd * y11 + q * y11g.z) - ttg.z) + f_1a * I5g.z * sd * sd);\n"
        "    }\n"
        "    if (z != 0.0f) {\n"
        "        float x53 = s_xi ? 0.0f : (((8.0f * R2 + 9.0f * R * xi + 3.0f * xi * xi) * invR5) / (d_xi * d_xi * d_xi));\n"
        "        float y53 = s_et ? 0.0f : (((8.0f * R2 + 9.0f * R * et + 3.0f * et * et) * invR5) / (d_et * d_et * d_et));\n"
        "        float3 x32g = float3(-3.0f * invR5, -y_t * x53, d_t * x53);\n"
        "        float3 y32g = float3(-xi * y53, -3.0f * invR5 * cd - q * sd * y53, 3.0f * invR5 * sd - q * cd * y53);\n"
        "        float3 Z32g = float3(-3.0f * xi * sd * invR5 - h * y32g.x,\n"
        "                             -3.0f * y_t * sd * invR5 - sd * cd * y32 - h * y32g.y,\n"
        "                             3.0f * d_t * sd * invR5 + sd * sd * y32 - h * y32g.z);\n"
        "        float3 iRg = float3(-xi * invR3, -y_t * invR3, d_t * invR3);\n"
        "        float3 iR3g = float3(-3.0f * xi * invR5, -3.0f * y_t * invR5, 3.0f * d_t * invR5);\n"
        "        float3 cx = float3(0.0f), cy = float3(0.0f), cz = float3(0.0f);\n"
        "        if (u1 != 0.0f) {\n"
        "            float x0 = f_a * (y11 + xi * y11g.x) * cd - alpha * q * (Z32 + xi * Z32g.x);\n"
        "            float x1 = f_a * (cd * iRg.x + 2.0f * q * y11g.x * sd) - alpha * c_t * q * iR3g.x;\n"
        "            float x2 = f_a * q * y11g.x * cd - alpha * (c_t * et * iR3g.x - z * y11g.x + 2.0f * xi * Z32 + xi * xi * Z32g.x);\n"
        "            float y0 = f_a * xi * y11g.y * cd - alpha * xi * (sd * Z32 + q * Z32g.y);\n"
        "            float y1 = f_a * (cd * iRg.y + 2.0f * (sd * y11 + q * y11g.y) * sd) - alpha * c_t * (sd * invR3 + q * iR3g.y);\n"
        "            float y2 = f_a * (sd * y11 + q * y11g.y) * cd - alpha * (c_t * (cd * invR3 + et * iR3g.y) - z * y11g.y + xi * xi * Z32g.y);\n"
        "            float z0 = f_a * xi * y11g.z * cd - alpha * xi * (cd * Z32 + q * Z32g.z);\n"
        "            float z1 = f_a * (cd * iRg.z + 2.0f * (cd * y11 + q * y11g.z) * sd) - alpha * c_t * (cd * invR3 + q * iR3g.z);\n"
        "            float z2 = f_a * (cd * y11 + q * y11g.z) * cd - alpha * (c_t * (-sd * invR3 + et * iR3g.z) - (y11 + z * y11g.z) + xi * xi * Z32g.z);\n"
        "            cx += u1 * float3(-x0, -(x1 * cd - x2 * sd), x1 * sd + x2 * cd);\n"
        "            cy += u1 * float3(-y0, -(y1 * cd - y2 * sd), y1 * sd + y2 * cd);\n"
        "            cz += u1 * float3(-z0, -(z1 * cd - z2 * sd), z1 * sd + z2 * cd);\n"
        "        }\n"
        "        if (u2 != 0.0f) {\n"
        "            float x0 = f_a * cd * iRg.x - q * y11g.x * sd - alpha * c_t * q * iR3g.x;\n"
        "            float x1 = f_a * y_t * x11g.x - alpha * c_t * et * q * x32g.x;\n"
        "            float x2 = -d_t * x11g.x - (y11 + xi * y11g.x) * sd - alpha * c_t * (x11g.x - q * q * x32g.x);\n"
        "            float y0 = f_a * cd * iRg.y - (sd * y11 + q * y11g.y) * sd - alpha * c_t * (sd * invR3 + q * iR3g.y);\n"
        "            float y1 = f_a * (x11 + y_t * x11g.y) - alpha * c_t * (cd * q * x32 + et * sd * x32 + et * q * x32g.y);\n"
        "            float y2 = -d_t * x11g.y - xi * y11g.y * sd - alpha * c_t * (x11g.y - 2.0f * q * sd * x32 - q * q * x32g.y);\n"
        "            float z0 = f_a * cd * iRg.z - (cd * y11 + q * y11g.z) * sd - alpha * c_t * (cd * invR3 + q * iR3g.z);\n"
        "            float z1 = f_a * y_t * x11g.z - alpha * c_t * (-sd * q * x32 + et * cd * x32 + et * q * x32g.z);\n"
        "            float z2 = x11 - d_t * x11g.z - xi * y11g.z * sd - alpha * c_t * (x11g.z - 2.0f * q * cd * x32 - q * q * x32g.z);\n"
        "            cx += u2 * float3(-x0, -(x1 * cd - x2 * sd), x1 * sd + x2 * cd);\n"
        "            cy += u2 * float3(-y0, -(y1 * cd - y2 * sd), y1 * sd + y2 * cd);\n"
        "            cz += u2 * float3(-z0, -(z1 * cd - z2 * sd), z1 * sd + z2 * cd);\n"
        "        }\n"
        "        if (u3i != 0.0f) {\n"
        "            float x0 = -f_a * (sd * iRg.x + q * y11g.x * cd) - alpha * (z * y11g.x - q * q * Z32g.x);\n"
        "            float x1 = f_a * 2.0f * (y11 + xi * y11g.x) * sd + d_t * x11g.x - alpha * c_t * (x11g.x - q * q * x32g.x);\n"
        "            float x2 = f_a * (y_t * x11g.x + (y11 + xi * y11g.x) * cd) + alpha * q * (c_t * et * x32g.x + Z32 + xi * Z32g.x);\n"
        "            float y0 = -f_a * (sd * iRg.y + (sd * y11 + q * y11g.y) * cd) - alpha * (z * y11g.y - 2.0f * q * sd * Z32 - q * q * Z32g.y);\n"
        "            float y1 = f_a * 2.0f * xi * y11g.y * sd + d_t * x11g.y - alpha * c_t * (x11g.y - 2.0f * q * sd * x32 - q * q * x32g.y);\n"
        "            float y2 = f_a * (x11 + y_t * x11g.y + xi * y11g.y * cd) + alpha * sd * (c_t * et * x32 + xi * Z32) + alpha * q * (c_t * (cd * x32 + et * x32g.y) + xi * Z32g.y);\n"
        "            float z0 = -f_a * (sd * iRg.z + (cd * y11 + q * y11g.z) * cd) - alpha * (y11 + z * y11g.z - 2.0f * q * cd * Z32 - q * q * Z32g.z);\n"
        "            float z1 = f_a * 2.0f * xi * y11g.z * sd - x11 + d_t * x11g.z - alpha * c_t * (x11g.z - 2.0f * q * cd * x32 - q * q * x32g.z);\n"
        "            float z2 = f_a * (y_t * x11g.z + xi * y11g.z * cd) + alpha * cd * (c_t * et * x32 + xi * Z32) + alpha * q * (c_t * (-sd * x32 + et * x32g.z) + xi * Z32g.z);\n"
        "            cx += u3i * float3(-x0, -(x1 * cd - x2 * sd), x1 * sd + x2 * cd);\n"
        "            cy += u3i * float3(-y0, -(y1 * cd - y2 * sd), y1 * sd + y2 * cd);\n"
        "            cz += u3i * float3(-z0, -(z1 * cd - z2 * sd), z1 * sd + z2 * cd);\n"
        "        }\n"
        "        bx += z * cx; by += z * cy; bz += z * cz;\n"
        "    } else {\n"
        "        float f1 = 0.5f * (1.0f - alpha), f2 = 0.5f * alpha;\n"
        "        float3 de = float3(0.0f), dq = float3(0.0f);\n"
        "        if (u1 != 0.0f) {\n"
        "            float e0 = 0.5f * tt_et - f2 * xi * q * invR3, e1 = -f2 * et * q * invR3, e2 = f1 * invR + f2 * q * q * invR3;\n"
        "            float q0 = 0.5f * tt_q + f2 * xi * (y11 - q * q * y32), q1 = f2 * (invR - q * q * invR3), q2 = f1 * q * y11 - f2 * q * (2.0f * y11 - q * q * y32);\n"
        "            de += u1 * float3(e0, e1 * cd - e2 * sd, e1 * sd + e2 * cd);\n"
        "            dq += u1 * float3(q0, q1 * cd - q2 * sd, q1 * sd + q2 * cd);\n"
        "        }\n"
        "        if (u2 != 0.0f) {\n"
        "            float e0 = -f2 * et * q * invR3, e1 = 0.5f * tt_et + f2 * q * (x11 - et * et * x32), e2 = f1 * et * x11 + f2 * et * q * q * x32;\n"
        "            float q0 = f2 * (invR - q * q * invR3), q1 = 0.5f * tt_q + f2 * et * (x11 - q * q * x32), q2 = f1 * q * x11 - f2 * q * (2.0f * x11 - q * q * x32);\n"
        "            de += u2 * float3(e0, e1 * cd - e2 * sd, e1 * sd + e2 * cd);\n"
        "            dq += u2 * float3(q0, q1 * cd - q2 * sd, q1 * sd + q2 * cd);\n"
        "        }\n"
        "        if (u3i != 0.0f) {\n"
        "            float e0 = -f1 * invR + f2 * q * q * invR3, e1 = -f1 * et * x11 + f2 * et * q * q * x32, e2 = 0.5f * tt_et - f2 * q * (x11 - et * et * x32 - xi * invR3);\n"
        "            float q0 = -f1 * q * y11 - f2 * q * (2.0f * y11 - q * q * y32), q1 = -f1 * q * x11 - f2 * q * (2.0f * x11 - q * q * x32), q2 = 0.5f * tt_q - f2 * ((et * x11 + xi * y11) - q * q * (et * x32 + xi * y32));\n"
        "            de += u3i * float3(e0, e1 * cd - e2 * sd, e1 * sd + e2 * cd);\n"
        "            dq += u3i * float3(q0, q1 * cd - q2 * sd, q1 * sd + q2 * cd);\n"
        "        }\n"
        "        bz += 2.0f * (de * sd - dq * cd);\n"
        "    }\n"
        "    gx += sgn * bx; gy += sgn * by; gz += sgn * bz;\n"
        "}\n"
        "\n"
        "kernel void k_okada_eval(device const float *obs_xyz [[buffer(0)]],\n"
        "                         device const GeoOkadaFault *fpre [[buffer(1)]],\n"
        "                         device float *disp_out [[buffer(2)]],\n"
        "                         device float *grad_out [[buffer(3)]],\n"
        "                         device float *stress_out [[buffer(4)]],\n"
        "                         device float *cfs_out [[buffer(5)]],\n"
        "                         device float *per_met [[buffer(6)]],\n"
        "                         device GeoStat *st [[buffer(7)]],\n"
        "                         constant GeoOkadaP &p [[buffer(8)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint tid [[thread_index_in_threadgroup]],\n"
        "                         uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    // Check obs non-finite priority even if faults set RANGE!\n"
        "    const uint nb = p.o1 - p.o0;\n"
        "    const bool active = gid < nb;\n"
        "    const uint o = p.o0 + gid;\n"
        "    float ox = 0.0f, oy = 0.0f, oz = 0.0f;\n"
        "    uint loc_fl = 0u;\n"
        "    if (active) {\n"
        "        ox = obs_xyz[o * 3u + 0u]; oy = obs_xyz[o * 3u + 1u]; oz = obs_xyz[o * 3u + 2u];\n"
        "        if (!isfinite(ox) || !isfinite(oy) || !isfinite(oz)) loc_fl = ST_NONFINITE;\n"
        "        else if (oz > 0.0f) loc_fl = ST_RANGE;\n"
        "        if (loc_fl != 0u) geo_set_st(st, loc_fl);\n"
        "    }\n"
        "    threadgroup uint tg_skip;\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const bool need_g = (p.mask & 7u) != 0u;\n"
        "    float3 ug = float3(0.0f);\n"
        "    float gg[9]; for (int k = 0; k < 9; k++) gg[k] = 0.0f;\n"
        "    threadgroup GeoOkadaFault tg_f[32];\n"
        "    for (uint base = 0u; base < p.nf; base += 32u) {\n"
        "        uint cnt = min(32u, p.nf - base);\n"
        "        if (tid < cnt) tg_f[tid] = fpre[base + tid];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active && loc_fl == 0u) {\n"
        "            for (uint f = 0u; f < cnt; f++) {\n"
        "                GeoOkadaFault fp = tg_f[f];\n"
        "                float dx = ox - fp.xf, dy = oy - fp.yf;\n"
        "                float lx = dx * fp.sphi + dy * fp.cphi;\n"
        "                float ly = -dx * fp.cphi + dy * fp.sphi;\n"
        "                float d_r = fp.depth_c + oz, p_r = ly * fp.cd + d_r * fp.sd, q_r = ly * fp.sd - d_r * fp.cd;\n"
        "                float d_i = fp.depth_c - oz, p_i = ly * fp.cd + d_i * fp.sd, q_i = ly * fp.sd - d_i * fp.cd;\n"
        "                float3 val = float3(0.0f), gx = float3(0.0f), gy = float3(0.0f), gz = float3(0.0f);\n"
        "                float xis[2] = {lx + fp.half_l, lx - fp.half_l};\n"
        "                float er[2] = {p_r + fp.half_w, p_r - fp.half_w};\n"
        "                float ei[2] = {p_i + fp.half_w, p_i - fp.half_w};\n"
        "                float sgns[2] = {1.0f, -1.0f};\n"
        "                bool vert = fp.vert != 0u;\n"
        "                for (int a = 0; a < 2; a++) {\n"
        "                    for (int b = 0; b < 2; b++) {\n"
        "                        float sgn = sgns[a] * sgns[b];\n"
        "                        if (oz != 0.0f) {\n"
        "                            gpu_okada_ua(xis[a], er[b], q_r, fp.sd, fp.cd, 1.0f, p.f1, p.f2, fp.u1, fp.u2, fp.u3i, p.soft2, need_g, sgn, val, gx, gy, gz);\n"
        "                            gpu_okada_ua(xis[a], ei[b], q_i, fp.sd, fp.cd, -1.0f, p.f1, p.f2, fp.u1, fp.u2, fp.u3i, p.soft2, need_g, -sgn, val, gx, gy, gz);\n"
        "                        }\n"
        "                        gpu_okada_ubc(xis[a], ei[b], q_i, oz, fp.sd, fp.cd, vert, p.alpha, p.f_1a, p.f_a, fp.u1, fp.u2, fp.u3i, p.soft2, need_g, sgn, val, gx, gy, gz);\n"
        "                    }\n"
        "                }\n"
        "                float3 ul = val * GEO_INV_2PI;\n"
        "                ug.x += fp.sphi * ul.x - fp.cphi * ul.y;\n"
        "                ug.y += fp.cphi * ul.x + fp.sphi * ul.y;\n"
        "                ug.z += ul.z;\n"
        "                if (need_g) {\n"
        "                    float3 gxs = gx * GEO_INV_2PI, gys = gy * GEO_INV_2PI, gzs = gz * GEO_INV_2PI;\n"
        "                    float r00 = fp.sphi, r01 = -fp.cphi, r10 = fp.cphi, r11 = fp.sphi;\n"
        "                    float m00 = r00 * gxs.x + r01 * gxs.y, m01 = r00 * gys.x + r01 * gys.y, m02 = r00 * gzs.x + r01 * gzs.y;\n"
        "                    float m10 = r10 * gxs.x + r11 * gxs.y, m11 = r10 * gys.x + r11 * gys.y, m12 = r10 * gzs.x + r11 * gzs.y;\n"
        "                    gg[0] += m00 * r00 + m01 * r01; gg[1] += m00 * r10 + m01 * r11; gg[2] += m02;\n"
        "                    gg[3] += m10 * r00 + m11 * r01; gg[4] += m10 * r10 + m11 * r11; gg[5] += m12;\n"
        "                    gg[6] += gxs.z * r00 + gys.z * r01; gg[7] += gxs.z * r10 + gys.z * r11; gg[8] += gzs.z;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float dmag = 0.0f, cfs_v = 0.0f;\n"
        "    if (active && loc_fl == 0u) {\n"
        "        if (!isfinite(ug.x) || !isfinite(ug.y) || !isfinite(ug.z)) { geo_set_st(st, ST_NONFINITE); }\n"
        "        else {\n"
        "            disp_out[o * 3u + 0u] = ug.x; disp_out[o * 3u + 1u] = ug.y; disp_out[o * 3u + 2u] = ug.z;\n"
        "            dmag = sqrt(ug.x * ug.x + ug.y * ug.y + ug.z * ug.z);\n"
        "            if (need_g) {\n"
        "                bool gok = true;\n"
        "                for (int k = 0; k < 9; k++) if (!isfinite(gg[k])) gok = false;\n"
        "                if (!gok) { geo_set_st(st, ST_NONFINITE); }\n"
        "                else {\n"
        "                    if ((p.mask & 1u) != 0u) for (int k = 0; k < 9; k++) grad_out[o * 9u + k] = gg[k];\n"
        "                    float div = gg[0] + gg[4] + gg[8];\n"
        "                    float sxx = p.lam * div + 2.0f * p.mu * gg[0];\n"
        "                    float syy = p.lam * div + 2.0f * p.mu * gg[4];\n"
        "                    float szz = p.lam * div + 2.0f * p.mu * gg[8];\n"
        "                    float sxy = p.mu * (gg[1] + gg[3]);\n"
        "                    float sxz = p.mu * (gg[2] + gg[6]);\n"
        "                    float syz = p.mu * (gg[5] + gg[7]);\n"
        "                    if (!isfinite(sxx) || !isfinite(syy) || !isfinite(szz) || !isfinite(sxy) || !isfinite(sxz) || !isfinite(syz)) {\n"
        "                        geo_set_st(st, ST_NONFINITE);\n"
        "                    } else {\n"
        "                        if ((p.mask & 2u) != 0u) {\n"
        "                            stress_out[o * 6u + 0u] = sxx; stress_out[o * 6u + 1u] = syy; stress_out[o * 6u + 2u] = szz;\n"
        "                            stress_out[o * 6u + 3u] = sxy; stress_out[o * 6u + 4u] = sxz; stress_out[o * 6u + 5u] = syz;\n"
        "                        }\n"
        "                        if ((p.mask & 4u) != 0u) {\n"
        "                            float tx = sxx * p.nx + sxy * p.ny + sxz * p.nz;\n"
        "                            float ty = sxy * p.nx + syy * p.ny + syz * p.nz;\n"
        "                            float tz = sxz * p.nx + syz * p.ny + szz * p.nz;\n"
        "                            float sn = tx * p.nx + ty * p.ny + tz * p.nz;\n"
        "                            float tau = tx * p.sx + ty * p.sy + tz * p.sz;\n"
        "                            cfs_v = tau + p.fric_mu * sn;\n"
        "                            if (!isfinite(cfs_v)) geo_set_st(st, ST_NONFINITE);\n"
        "                            else cfs_out[o] = cfs_v;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if ((p.mask & 8u) != 0u) {\n"
        "        // Reduce per-TG metrics (tg_sz == 128 -> 4 simdgroups)\n"
        "        float sc = 0.0f, ss = 0.0f;\n"
        "        if (active && loc_fl == 0u) ssq_add(sc, ss, dmag);\n"
        "        float s_tot = simd_sum(dmag), s_aux = simd_sum(cfs_v), s_pk = simd_max(dmag);\n"
        "        for (uint o2 = 16u; o2 > 0u; o2 >>= 1u) ssq_merge(sc, ss, simd_shuffle_down(sc, o2), simd_shuffle_down(ss, o2));\n"
        "        threadgroup float r_t[4], r_a[4], r_sc[4], r_ss[4], r_pk[4];\n"
        "        uint slid = tid & 31u, sg = tid >> 5u;\n"
        "        if (slid == 0u) { r_t[sg]=s_tot; r_a[sg]=s_aux; r_sc[sg]=sc; r_ss[sg]=ss; r_pk[sg]=s_pk; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            float t1 = slid < 4u ? r_t[slid] : 0.0f, a1 = slid < 4u ? r_a[slid] : 0.0f;\n"
        "            float sc1 = slid < 4u ? r_sc[slid] : 0.0f, ss1 = slid < 4u ? r_ss[slid] : 0.0f;\n"
        "            float pk1 = slid < 4u ? r_pk[slid] : 0.0f;\n"
        "            t1 = simd_sum(t1); a1 = simd_sum(a1); pk1 = simd_max(pk1);\n"
        "            for (uint o2 = 2u; o2 > 0u; o2 >>= 1u) ssq_merge(sc1, ss1, simd_shuffle_down(sc1, o2), simd_shuffle_down(ss1, o2));\n"
        "            if (slid == 0u) {\n"
        "                per_met[tgid * 5u + 0u] = t1; per_met[tgid * 5u + 1u] = a1;\n"
        "                per_met[tgid * 5u + 2u] = sc1; per_met[tgid * 5u + 3u] = ss1;\n"
        "                per_met[tgid * 5u + 4u] = pk1;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source — Part 2:
// Pillars 3 (Flexure), 4 (Subduction), 5 (Viscoelastic+R&S), 6 (Spectral GIA)
// ---------------------------------------------------------------------------

static NSString *geodyn_metal_source_part2(void)
{
    return
        @"\n"
        "struct GeoFlexP {\n"
        "    uint nx, ny, n_iters, mask;\n"
        "    float dx, dy, idx2, idy2;\n"
        "    float kr, d_const, nu, young;\n"
        "    float yield_s, tol, pad0, pad1;\n"
        "};\n"
        "\n"
        "struct GeoFlexSt {\n"
        "    float2 q_norm2;\n"
        "    float2 rz;\n"
        "    float2 pap;\n"
        "    float2 rz_new;\n"
        "    float2 rr;\n"
        "    float alpha;\n"
        "    float beta;\n"
        "    float q_scale;\n"
        "    float inv_q_scale;\n"
        "    uint converged;\n"
        "    uint iters_used;\n"
        "    float rel_res;\n"
        "    uint pad0;\n"
        "};\n"
        "\n"
        "struct GeoSubP {\n"
        "    uint nx, ny, n_steps, mask;\n"
        "    uint bc[4];\n"
        "    float dx, dz, dt, rho;\n"
        "    float cp, k_cond, dip, v_slab;\n"
        "    float h_op, shear_tau, shear_w, h_rad_u;\n"
        "    float rx, rz, dtdx, dtdz;\n"
        "    float half_dt_rcp, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct GeoViscoP {\n"
        "    uint b0, b1, nt, max_nwt;\n"
        "    uint flags, mask, pad0, pad1;\n"
        "    float dt, rad_damp, pad2, pad3;\n"
        "};\n"
        "\n"
        "struct GeoGiaP {\n"
        "    uint nx, ny, nt, n_sle;\n"
        "    uint mask, step, sle, commit_mode;\n"
        "    float lx, ly, dt, rho_i;\n"
        "    float rho_w, rho_m, grav, grav_G;\n"
        "    float rig_d, eta1, eta2, w1;\n"
        "    float w2, tau_c, h_el, l_rat;\n"
        "    float dkx, dky, geoid_c, pad0;\n"
        "};\n"
        "\n"
        "struct GeoGiaRed {\n"
        "    float2 ocean_area;\n"
        "    float2 ice_sum;\n"
        "    float2 oc_int;\n"
        "    float2 wtr_sum;\n"
        "    float c_eust;\n"
        "    float pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "static inline float2 df_two_prod(float a, float b) {\n"
        "    float p = a * b;\n"
        "    float e = isfinite(p) ? fma(a, b, -p) : 0.0f;\n"
        "    return float2(p, e);\n"
        "}\n"
        "\n"
        "static inline float gpu_one_minus_exp_neg(float x) {\n"
        "    if (x <= 0.0f) return 0.0f;\n"
        "    if (x < 1.0e-3f) return x * (1.0f - x * (0.5f - x * (1.0f / 6.0f - (1.0f / 24.0f) * x)));\n"
        "    if (x > 80.0f) return 1.0f;\n"
        "    return 1.0f - exp(-x);\n"
        "}\n"
        "\n"
        "static inline float gpu_phi1_neg(float x) {\n"
        "    if (x <= 0.0f) return 1.0f;\n"
        "    if (x < 1.0e-3f) return 1.0f - x * (0.5f - x * ((1.0f / 6.0f) - (1.0f / 24.0f) * x));\n"
        "    if (x > 80.0f) return 1.0f / x;\n"
        "    return (1.0f - exp(-x)) / x;\n"
        "}\n"
        "\n"
        "kernel void k_copy_f32(device const float *src [[buffer(0)]],\n"
        "                       device float *dst [[buffer(1)]],\n"
        "                       device GeoStat *st [[buffer(2)]],\n"
        "                       constant uint &n [[buffer(3)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n && !geo_has_err(st)) dst[gid] = src[gid];\n"
        "}\n"
        "\n"
        "kernel void k_stokes_momres_part(device const float *ru [[buffer(0)]],\n"
        "                                 device const float *fx [[buffer(1)]],\n"
        "                                 device const float *rv [[buffer(2)]],\n"
        "                                 device const float *fy [[buffer(3)]],\n"
        "                                 device float4 *part [[buffer(4)]],\n"
        "                                 device GeoStat *st [[buffer(5)]],\n"
        "                                 constant uint2 &ns [[buffer(6)]],\n"
        "                                 uint tgid [[threadgroup_position_in_grid]],\n"
        "                                 uint tid [[thread_index_in_threadgroup]],\n"
        "                                 uint gsz [[threads_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    float nsc = 0.0f, nss = 0.0f, dsc = 0.0f, dss = 0.0f;\n"
        "    for (uint i = tgid * 256u + tid; i < ns.x; i += gsz) {\n"
        "        ssq_add(nsc, nss, ru[i]);\n"
        "        ssq_add(dsc, dss, fx[i]);\n"
        "    }\n"
        "    for (uint i = tgid * 256u + tid; i < ns.y; i += gsz) {\n"
        "        ssq_add(nsc, nss, rv[i]);\n"
        "        ssq_add(dsc, dss, fy[i]);\n"
        "    }\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        ssq_merge(nsc, nss, simd_shuffle_down(nsc, o), simd_shuffle_down(nss, o));\n"
        "        ssq_merge(dsc, dss, simd_shuffle_down(dsc, o), simd_shuffle_down(dss, o));\n"
        "    }\n"
        "    threadgroup float4 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    if (slid == 0u) red[sg] = float4(nsc, nss, dsc, dss);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float4 v = slid < 8u ? red[slid] : float4(0.0f);\n"
        "        float vx = v.x, vy = v.y, vz = v.z, vw = v.w;\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            ssq_merge(vx, vy, simd_shuffle_down(vx, o), simd_shuffle_down(vy, o));\n"
        "            ssq_merge(vz, vw, simd_shuffle_down(vz, o), simd_shuffle_down(vw, o));\n"
        "        }\n"
        "        if (slid == 0u) part[tgid] = float4(vx, vy, vz, vw);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stokes_momres_fin(device const float4 *part [[buffer(0)]],\n"
        "                                device float *sum_out [[buffer(1)]],\n"
        "                                device GeoStat *st [[buffer(2)]],\n"
        "                                constant uint &n_blks [[buffer(3)]],\n"
        "                                uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(geo_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    float vx = 0.0f, vy = 0.0f, vz = 0.0f, vw = 0.0f;\n"
        "    for (uint i = tid; i < n_blks; i += 32u) {\n"
        "        float4 p = part[i];\n"
        "        ssq_merge(vx, vy, p.x, p.y);\n"
        "        ssq_merge(vz, vw, p.z, p.w);\n"
        "    }\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        ssq_merge(vx, vy, simd_shuffle_down(vx, o), simd_shuffle_down(vy, o));\n"
        "        ssq_merge(vz, vw, simd_shuffle_down(vz, o), simd_shuffle_down(vw, o));\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float num = vx > 0.0f ? vx * sqrt(vy) : 0.0f;\n"
        "        float den = vz > 0.0f ? vz * sqrt(vw) : 0.0f;\n"
        "        float rres = num / (den + 1.0e-30f);\n"
        "        if (!isfinite(rres)) geo_set_st(st, ST_NONFINITE);\n"
        "        sum_out[0] = rres;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- PILLAR 3: 2D Thin-Plate Lithospheric Flexure (Spectral + Fused 13-pt PCG) ----\n"
        "kernel void k_flex_val(device const float *load_in [[buffer(0)]],\n"
        "                       device const float *d_in [[buffer(1)]],\n"
        "                       device float *qmax_part [[buffer(2)]],\n"
        "                       device GeoStat *st [[buffer(3)]],\n"
        "                       constant GeoFlexP &p [[buffer(4)]],\n"
        "                       uint tgid [[threadgroup_position_in_grid]],\n"
        "                       uint tid [[thread_index_in_threadgroup]],\n"
        "                       uint gsz [[threads_per_grid]]) {\n"
        "    const uint n = p.nx * p.ny;\n"
        "    const bool has_d = (p.mask & 1u) != 0u;\n"
        "    uint fl = 0u;\n"
        "    float qmx = 0.0f;\n"
        "    for (uint i = tgid * 256u + tid; i < n; i += gsz) {\n"
        "        float q = load_in[i];\n"
        "        if (!isfinite(q)) fl |= ST_NONFINITE;\n"
        "        else { float aq = fabs(q); if (aq > qmx) qmx = aq; }\n"
        "        if (has_d) {\n"
        "            float dv = d_in[i];\n"
        "            if (!isfinite(dv)) fl |= ST_NONFINITE;\n"
        "            else if (dv < 0.0f) fl |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) geo_set_st(st, fl);\n"
        "    threadgroup float red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    qmx = simd_max(qmx);\n"
        "    if (slid == 0u) red[sg] = qmx;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float v = slid < 8u ? red[slid] : 0.0f;\n"
        "        v = simd_max(v);\n"
        "        if (slid == 0u) qmax_part[tgid] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_flex_qscale_fin(device const float *qmax_part [[buffer(0)]],\n"
        "                              device GeoFlexSt *fst [[buffer(1)]],\n"
        "                              device GeoStat *st [[buffer(2)]],\n"
        "                              constant uint &n_blks [[buffer(3)]],\n"
        "                              uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(geo_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    float mx = 0.0f;\n"
        "    for (uint i = tid; i < n_blks; i += 32u) {\n"
        "        float v = qmax_part[i];\n"
        "        if (v > mx) mx = v;\n"
        "    }\n"
        "    mx = simd_max(mx);\n"
        "    if (tid == 0u) {\n"
        "        fst->q_norm2 = float2(0.0f);\n"
        "        fst->rz = float2(0.0f);\n"
        "        fst->pap = float2(0.0f);\n"
        "        fst->rz_new = float2(0.0f);\n"
        "        fst->rr = float2(0.0f);\n"
        "        fst->alpha = 0.0f;\n"
        "        fst->beta = 0.0f;\n"
        "        fst->rel_res = 0.0f;\n"
        "        fst->iters_used = 0u;\n"
        "        if (mx == 0.0f) {\n"
        "            fst->q_scale = 1.0f;\n"
        "            fst->inv_q_scale = 1.0f;\n"
        "            fst->converged = 1u;\n"
        "        } else {\n"
        "            float e = floor(log2(mx));\n"
        "            float qs = exp2(e);\n"
        "            fst->q_scale = qs;\n"
        "            fst->inv_q_scale = exp2(-e);\n"
        "            fst->converged = 0u;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_flex_spec_prep(device const float *load_in [[buffer(0)]],\n"
        "                             device float2 *cpx [[buffer(1)]],\n"
        "                             device GeoStat *st [[buffer(2)]],\n"
        "                             constant uint &n [[buffer(3)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n && !geo_has_err(st)) cpx[gid] = float2(load_in[gid], 0.0f);\n"
        "}\n"
        "\n"
        "// Operates on transposed [nx][ny] spectrum: row = kx, col = ky\n"
        "kernel void k_flex_spec_div(device float2 *cpx [[buffer(0)]],\n"
        "                            device const float *d_in [[buffer(1)]],\n"
        "                            device GeoStat *st [[buffer(2)]],\n"
        "                            constant GeoFlexP &p [[buffer(3)]],\n"
        "                            uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    // gid.x = ky in [0, ny), gid.y = kx in [0, nx)\n"
        "    if (gid.x >= p.ny || gid.y >= p.nx) return;\n"
        "    float d0 = (p.mask & 1u) != 0u ? d_in[0] : p.d_const;\n"
        "    float sx = sin((GEO_PI * float(gid.y)) / float(p.nx));\n"
        "    float sy = sin((GEO_PI * float(gid.x)) / float(p.ny));\n"
        "    float lam = 4.0f * p.idx2 * sx * sx + 4.0f * p.idy2 * sy * sy;\n"
        "    float denom = (d0 > 0.0f ? d0 * (lam * lam) : 0.0f) + p.kr;\n"
        "    if (!isfinite(denom) || denom <= 0.0f) { geo_set_st(st, ST_NONFINITE); return; }\n"
        "    uint idx = gid.y * p.ny + gid.x;\n"
        "    cpx[idx] /= denom;\n"
        "}\n"
        "\n"
        "kernel void k_flex_spec_extract(device const float2 *cpx [[buffer(0)]],\n"
        "                                device float *w_out [[buffer(1)]],\n"
        "                                device GeoFlexSt *fst [[buffer(2)]],\n"
        "                                device GeoStat *st [[buffer(3)]],\n"
        "                                constant uint &n [[buffer(4)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    if (gid == 0u) { fst->iters_used = 1u; fst->rel_res = 0.0f; }\n"
        "    if (gid < n) {\n"
        "        float v = cpx[gid].x;\n"
        "        if (!isfinite(v)) geo_set_st(st, ST_NONFINITE);\n"
        "        w_out[gid] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_flex_pcg_init(device const float *load_in [[buffer(0)]],\n"
        "                            device const float *d_in [[buffer(1)]],\n"
        "                            device float *w_out [[buffer(2)]],\n"
        "                            device float *r_b [[buffer(3)]],\n"
        "                            device float *z_b [[buffer(4)]],\n"
        "                            device float *p_b [[buffer(5)]],\n"
        "                            device float *diag_b [[buffer(6)]],\n"
        "                            device float4 *part [[buffer(7)]],\n"
        "                            device const GeoFlexSt *fst [[buffer(8)]],\n"
        "                            device GeoStat *st [[buffer(9)]],\n"
        "                            constant GeoFlexP &p [[buffer(10)]],\n"
        "                            uint tgid [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_index_in_threadgroup]],\n"
        "                            uint gsz [[threads_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint nx = p.nx, ny = p.ny, n = nx * ny;\n"
        "    const bool has_d = (p.mask & 1u) != 0u;\n"
        "    const bool clamped = (p.mask & 2u) != 0u;\n"
        "    const float c0 = -2.0f * (p.idx2 + p.idy2);\n"
        "    const float c02 = c0 * c0, cx2 = p.idx2 * p.idx2, cy2 = p.idy2 * p.idy2;\n"
        "    const float inv_qs = fst->inv_q_scale;\n"
        "    float2 qn2 = float2(0.0f), rz = float2(0.0f);\n"
        "    uint bad = 0u;\n"
        "    for (uint idx = tgid * 256u + tid; idx < n; idx += gsz) {\n"
        "        uint j = idx / nx, i = idx - j * nx;\n"
        "        uint jm = j > 0u ? j - 1u : (clamped ? ny : ny - 1u);\n"
        "        uint jp = j + 1u < ny ? j + 1u : (clamped ? ny : 0u);\n"
        "        float dC = has_d ? d_in[idx] : p.d_const;\n"
        "        float dL = has_d ? (i > 0u ? d_in[idx - 1u] : (clamped ? 0.0f : d_in[j * nx + nx - 1u])) : ((i > 0u || !clamped) ? p.d_const : 0.0f);\n"
        "        float dR = has_d ? (i + 1u < nx ? d_in[idx + 1u] : (clamped ? 0.0f : d_in[j * nx])) : ((i + 1u < nx || !clamped) ? p.d_const : 0.0f);\n"
        "        float dB = has_d ? (jm < ny ? d_in[jm * nx + i] : 0.0f) : (jm < ny ? p.d_const : 0.0f);\n"
        "        float dT = has_d ? (jp < ny ? d_in[jp * nx + i] : 0.0f) : (jp < ny ? p.d_const : 0.0f);\n"
        "        float dv = dC * c02 + (dL + dR) * cx2 + (dB + dT) * cy2 + p.kr;\n"
        "        if (!isfinite(dv) || dv <= 0.0f) { bad = ST_NONFINITE; dv = 1.0f; }\n"
        "        float inv_d = 1.0f / dv;\n"
        "        diag_b[idx] = inv_d;\n"
        "        w_out[idx] = 0.0f;\n"
        "        float ri = load_in[idx] * inv_qs;\n"
        "        float zi = ri * inv_d;\n"
        "        r_b[idx] = ri; z_b[idx] = zi; p_b[idx] = zi;\n"
        "        qn2 = df_add(qn2, df_two_prod(ri, ri));\n"
        "        rz = df_add(rz, df_two_prod(ri, zi));\n"
        "    }\n"
        "    if (bad != 0u) geo_set_st(st, bad);\n"
        "    threadgroup float4 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        qn2 = df_add(qn2, float2(simd_shuffle_down(qn2.x, o), simd_shuffle_down(qn2.y, o)));\n"
        "        rz = df_add(rz, float2(simd_shuffle_down(rz.x, o), simd_shuffle_down(rz.y, o)));\n"
        "    }\n"
        "    if (slid == 0u) red[sg] = float4(qn2, rz);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float4 v = slid < 8u ? red[slid] : float4(0.0f);\n"
        "        float2 a = v.xy, b = v.zw;\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            a = df_add(a, float2(simd_shuffle_down(a.x, o), simd_shuffle_down(a.y, o)));\n"
        "            b = df_add(b, float2(simd_shuffle_down(b.x, o), simd_shuffle_down(b.y, o)));\n"
        "        }\n"
        "        if (slid == 0u) part[tgid] = float4(a, b);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_flex_init_fin(device const float4 *part [[buffer(0)]],\n"
        "                            device GeoFlexSt *fst [[buffer(1)]],\n"
        "                            device GeoStat *st [[buffer(2)]],\n"
        "                            constant uint &n_blks [[buffer(3)]],\n"
        "                            uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(geo_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    float2 qn2 = float2(0.0f), rz = float2(0.0f);\n"
        "    for (uint i = tid; i < n_blks; i += 32u) {\n"
        "        float4 v = part[i];\n"
        "        qn2 = df_add(qn2, v.xy);\n"
        "        rz = df_add(rz, v.zw);\n"
        "    }\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        qn2 = df_add(qn2, float2(simd_shuffle_down(qn2.x, o), simd_shuffle_down(qn2.y, o)));\n"
        "        rz = df_add(rz, float2(simd_shuffle_down(rz.x, o), simd_shuffle_down(rz.y, o)));\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        fst->q_norm2 = qn2;\n"
        "        fst->rz = rz;\n"
        "        if ((qn2.x + qn2.y) <= 0.0f) fst->converged = 1u;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline int flex_wrap(int g, int n) {\n"
        "    if (g < 0) return g + n;\n"
        "    if (g >= n) { g -= n; if (g >= n) g %= n; }\n"
        "    return g;\n"
        "}\n"
        "\n"
        "// Fused 1-pass 13-point biharmonic operator Ap = lap(D * lap(p)) + kr * p + dot(p, Ap)\n"
        "// 32x8 threads = 32x16 tile (2 rows/thread): 100% 32-wide coalesced loads, zero modulo, 4x fewer blocks\n"
        "kernel void k_flex_biharm_dot(device const float *p_b [[buffer(0)]],\n"
        "                              device const float *d_in [[buffer(1)]],\n"
        "                              device float *ap_b [[buffer(2)]],\n"
        "                              device float2 *part [[buffer(3)]],\n"
        "                              device const GeoFlexSt *fst [[buffer(4)]],\n"
        "                              device GeoStat *st [[buffer(5)]],\n"
        "                              constant GeoFlexP &p [[buffer(6)]],\n"
        "                              uint2 tgid [[threadgroup_position_in_grid]],\n"
        "                              uint2 ltid [[thread_position_in_threadgroup]],\n"
        "                              uint tid [[thread_index_in_threadgroup]],\n"
        "                              uint2 ntg [[threadgroups_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (geo_has_err(st) || fst->converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const int nx = int(p.nx), ny = int(p.ny);\n"
        "    const bool has_d = (p.mask & 1u) != 0u;\n"
        "    const bool clamped = (p.mask & 2u) != 0u;\n"
        "    const int bx = int(tgid.x * 32u), by = int(tgid.y * 16u);\n"
        "    threadgroup float s_p[20][36];\n"
        "    threadgroup float s_m[18][34];\n"
        "    for (uint q = tid; q < 720u; q += 256u) {\n"
        "        uint sy = q / 36u, sx = q - sy * 36u;\n"
        "        int gx = bx + int(sx) - 2, gy = by + int(sy) - 2;\n"
        "        float v = 0.0f;\n"
        "        if (clamped) {\n"
        "            if (gx >= 0 && gx < nx && gy >= 0 && gy < ny) v = p_b[uint(gy * nx + gx)];\n"
        "        } else {\n"
        "            int wx = flex_wrap(gx, nx), wy = flex_wrap(gy, ny);\n"
        "            v = p_b[uint(wy * nx + wx)];\n"
        "        }\n"
        "        s_p[sy][sx] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint q = tid; q < 612u; q += 256u) {\n"
        "        uint sy = q / 34u, sx = q - sy * 34u;\n"
        "        int gx = bx + int(sx) - 1, gy = by + int(sy) - 1;\n"
        "        float mv = 0.0f;\n"
        "        bool inside = (gx >= 0 && gx < nx && gy >= 0 && gy < ny);\n"
        "        if (!clamped || inside) {\n"
        "            int wx = clamped ? gx : flex_wrap(gx, nx);\n"
        "            int wy = clamped ? gy : flex_wrap(gy, ny);\n"
        "            float pc = s_p[sy + 1u][sx + 1u];\n"
        "            float lap = (s_p[sy + 1u][sx] - 2.0f * pc + s_p[sy + 1u][sx + 2u]) * p.idx2 +\n"
        "                        (s_p[sy][sx + 1u] - 2.0f * pc + s_p[sy + 2u][sx + 1u]) * p.idy2;\n"
        "            float dv = has_d ? d_in[uint(wy * nx + wx)] : p.d_const;\n"
        "            mv = dv * lap;\n"
        "        }\n"
        "        s_m[sy][sx] = mv;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    int gx = bx + int(ltid.x);\n"
        "    float2 dotv = float2(0.0f);\n"
        "    if (gx < nx) {\n"
        "        for (uint r = 0u; r < 2u; r++) {\n"
        "            uint ry = ltid.y + r * 8u;\n"
        "            int gy = by + int(ry);\n"
        "            if (gy < ny) {\n"
        "                float mc = s_m[ry + 1u][ltid.x + 1u];\n"
        "                float lapm = (s_m[ry + 1u][ltid.x] - 2.0f * mc + s_m[ry + 1u][ltid.x + 2u]) * p.idx2 +\n"
        "                             (s_m[ry][ltid.x + 1u] - 2.0f * mc + s_m[ry + 2u][ltid.x + 1u]) * p.idy2;\n"
        "                float pc = s_p[ry + 2u][ltid.x + 2u];\n"
        "                float apv = lapm + p.kr * pc;\n"
        "                ap_b[uint(gy * nx + gx)] = apv;\n"
        "                dotv = df_add(dotv, df_two_prod(pc, apv));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        dotv = df_add(dotv, float2(simd_shuffle_down(dotv.x, o), simd_shuffle_down(dotv.y, o)));\n"
        "    }\n"
        "    if (slid == 0u) red[sg] = dotv;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 v = slid < 8u ? red[slid] : float2(0.0f);\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            v = df_add(v, float2(simd_shuffle_down(v.x, o), simd_shuffle_down(v.y, o)));\n"
        "        }\n"
        "        if (slid == 0u) part[tgid.y * ntg.x + tgid.x] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_flex_alpha_fin(device const float2 *part [[buffer(0)]],\n"
        "                             device GeoFlexSt *fst [[buffer(1)]],\n"
        "                             device GeoStat *st [[buffer(2)]],\n"
        "                             constant uint2 &meta [[buffer(3)]],\n"
        "                             uint tid [[thread_index_in_threadgroup]]) {\n"
        "    // meta = {n_blks, iter_1based}, 256 threads\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (geo_has_err(st) || fst->converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    float2 pap = float2(0.0f);\n"
        "    for (uint i = tid; i < meta.x; i += 256u) pap = df_add(pap, part[i]);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        pap = df_add(pap, float2(simd_shuffle_down(pap.x, o), simd_shuffle_down(pap.y, o)));\n"
        "    }\n"
        "    threadgroup float2 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    if (slid == 0u) red[sg] = pap;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 v = slid < 8u ? red[slid] : float2(0.0f);\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            v = df_add(v, float2(simd_shuffle_down(v.x, o), simd_shuffle_down(v.y, o)));\n"
        "        }\n"
        "        if (slid == 0u) {\n"
        "            fst->pap = v;\n"
        "            float psum = v.x + v.y;\n"
        "            float rzsum = fst->rz.x + fst->rz.y;\n"
        "            if (!isfinite(psum) || !isfinite(rzsum)) {\n"
        "                geo_set_st(st, ST_NONFINITE);\n"
        "                fst->converged = 1u;\n"
        "                return;\n"
        "            }\n"
        "            fst->iters_used = meta.y;\n"
        "            if (psum <= 0.0f) { fst->alpha = 0.0f; fst->converged = 1u; return; }\n"
        "            float a = rzsum / psum;\n"
        "            if (!isfinite(a)) { fst->alpha = 0.0f; fst->converged = 1u; return; }\n"
        "            fst->alpha = a;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Updates r = r - alpha*Ap, z = r * inv_diag, dots (r, z) and (r, r) with float4 coalescing\n"
        "kernel void k_flex_axpy_dot(device float *r_b [[buffer(0)]],\n"
        "                            device float *z_b [[buffer(1)]],\n"
        "                            device const float *ap_b [[buffer(2)]],\n"
        "                            device const float *invd_b [[buffer(3)]],\n"
        "                            device float4 *part [[buffer(4)]],\n"
        "                            device const GeoFlexSt *fst [[buffer(5)]],\n"
        "                            device GeoStat *st [[buffer(6)]],\n"
        "                            constant uint &n [[buffer(7)]],\n"
        "                            uint tgid [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_index_in_threadgroup]],\n"
        "                            uint gsz [[threads_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (geo_has_err(st) || fst->converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const float a = fst->alpha;\n"
        "    float2 rz_new = float2(0.0f), rr = float2(0.0f);\n"
        "    if ((n & 3u) == 0u) {\n"
        "        const uint n4 = n >> 2u;\n"
        "        device float4 *r4 = (device float4 *)r_b;\n"
        "        device float4 *z4 = (device float4 *)z_b;\n"
        "        device const float4 *ap4 = (device const float4 *)ap_b;\n"
        "        device const float4 *id4 = (device const float4 *)invd_b;\n"
        "        for (uint i = tgid * 256u + tid; i < n4; i += gsz) {\n"
        "            float4 ri = r4[i] - a * ap4[i];\n"
        "            float4 zi = ri * id4[i];\n"
        "            r4[i] = ri;\n"
        "            z4[i] = zi;\n"
        "            float4 p_rz = ri * zi;\n"
        "            float4 p_rr = ri * ri;\n"
        "            rz_new = df_add(rz_new, float2((p_rz.x + p_rz.y) + (p_rz.z + p_rz.w), 0.0f));\n"
        "            rr = df_add(rr, float2((p_rr.x + p_rr.y) + (p_rr.z + p_rr.w), 0.0f));\n"
        "        }\n"
        "    } else {\n"
        "        for (uint i = tgid * 256u + tid; i < n; i += gsz) {\n"
        "            float ri = r_b[i] - a * ap_b[i];\n"
        "            float zi = ri * invd_b[i];\n"
        "            r_b[i] = ri; z_b[i] = zi;\n"
        "            rz_new = df_add(rz_new, df_two_prod(ri, zi));\n"
        "            rr = df_add(rr, df_two_prod(ri, ri));\n"
        "        }\n"
        "    }\n"
        "    threadgroup float4 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        rz_new = df_add(rz_new, float2(simd_shuffle_down(rz_new.x, o), simd_shuffle_down(rz_new.y, o)));\n"
        "        rr = df_add(rr, float2(simd_shuffle_down(rr.x, o), simd_shuffle_down(rr.y, o)));\n"
        "    }\n"
        "    if (slid == 0u) red[sg] = float4(rz_new, rr);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float4 v = slid < 8u ? red[slid] : float4(0.0f);\n"
        "        float2 va = v.xy, vb = v.zw;\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            va = df_add(va, float2(simd_shuffle_down(va.x, o), simd_shuffle_down(va.y, o)));\n"
        "            vb = df_add(vb, float2(simd_shuffle_down(vb.x, o), simd_shuffle_down(vb.y, o)));\n"
        "        }\n"
        "        if (slid == 0u) part[tgid] = float4(va, vb);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_flex_beta_fin(device const float4 *part [[buffer(0)]],\n"
        "                            device GeoFlexSt *fst [[buffer(1)]],\n"
        "                            device GeoStat *st [[buffer(2)]],\n"
        "                            constant GeoFlexP &p [[buffer(3)]],\n"
        "                            constant uint &n_blks [[buffer(4)]],\n"
        "                            uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = (geo_has_err(st) || fst->converged != 0u) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    float2 rz_new = float2(0.0f), rr = float2(0.0f);\n"
        "    for (uint i = tid; i < n_blks; i += 256u) {\n"
        "        float4 v = part[i];\n"
        "        rz_new = df_add(rz_new, v.xy);\n"
        "        rr = df_add(rr, v.zw);\n"
        "    }\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        rz_new = df_add(rz_new, float2(simd_shuffle_down(rz_new.x, o), simd_shuffle_down(rz_new.y, o)));\n"
        "        rr = df_add(rr, float2(simd_shuffle_down(rr.x, o), simd_shuffle_down(rr.y, o)));\n"
        "    }\n"
        "    threadgroup float4 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    if (slid == 0u) red[sg] = float4(rz_new, rr);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float4 v = slid < 8u ? red[slid] : float4(0.0f);\n"
        "        float2 va = v.xy, vb = v.zw;\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            va = df_add(va, float2(simd_shuffle_down(va.x, o), simd_shuffle_down(va.y, o)));\n"
        "            vb = df_add(vb, float2(simd_shuffle_down(vb.x, o), simd_shuffle_down(vb.y, o)));\n"
        "        }\n"
        "        if (slid == 0u) {\n"
        "            float rrs = vb.x + vb.y;\n"
        "            float qn2s = fst->q_norm2.x + fst->q_norm2.y;\n"
        "            float rzs = fst->rz.x + fst->rz.y;\n"
        "            float rzn = va.x + va.y;\n"
        "            fst->rel_res = sqrt(max(rrs, 0.0f) / (qn2s + 1.0e-30f));\n"
        "            bool fixed_it = (p.mask & 4u) != 0u;\n"
        "            if ((!fixed_it && rrs <= p.tol * p.tol * qn2s) || rzs <= 0.0f) {\n"
        "                fst->beta = 0.0f;\n"
        "                fst->converged = 1u;\n"
        "            } else {\n"
        "                float b = rzn / rzs;\n"
        "                if (!isfinite(b)) { fst->beta = 0.0f; fst->converged = 1u; }\n"
        "                else { fst->beta = b; fst->rz = va; }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused w = w + alpha*p and (when active) p = z + beta*p: reads p only ONCE per iter!\n"
        "kernel void k_flex_p_upd(device float *w_out [[buffer(0)]],\n"
        "                         device const float *z_b [[buffer(1)]],\n"
        "                         device float *p_b [[buffer(2)]],\n"
        "                         device const GeoFlexSt *fst [[buffer(3)]],\n"
        "                         device GeoStat *st [[buffer(4)]],\n"
        "                         constant uint4 &meta [[buffer(5)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    // meta = {n, iter_1based, want_p_upd, w_aligned16}\n"
        "    if (geo_has_err(st) || fst->iters_used != meta.y) return;\n"
        "    const float a = fst->alpha;\n"
        "    const bool upd_p = (meta.z != 0u && fst->converged == 0u);\n"
        "    const float b = fst->beta;\n"
        "    if (meta.w != 0u && (meta.x & 3u) == 0u) {\n"
        "        uint n4 = meta.x >> 2u;\n"
        "        if (gid >= n4) return;\n"
        "        device float4 *w4 = (device float4 *)w_out;\n"
        "        device const float4 *z4 = (device const float4 *)z_b;\n"
        "        device float4 *p4 = (device float4 *)p_b;\n"
        "        float4 pv = p4[gid];\n"
        "        w4[gid] += a * pv;\n"
        "        if (upd_p) p4[gid] = z4[gid] + b * pv;\n"
        "    } else {\n"
        "        if (gid >= meta.x) return;\n"
        "        float pv = p_b[gid];\n"
        "        w_out[gid] += a * pv;\n"
        "        if (upd_p) p_b[gid] = z_b[gid] + b * pv;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_flex_unscale_w(device float *w_out [[buffer(0)]],\n"
        "                             device const GeoFlexSt *fst [[buffer(1)]],\n"
        "                             device GeoStat *st [[buffer(2)]],\n"
        "                             constant uint &n [[buffer(3)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n && !geo_has_err(st)) {\n"
        "        float v = w_out[gid] * fst->q_scale;\n"
        "        if (!isfinite(v)) geo_set_st(st, ST_NONFINITE);\n"
        "        w_out[gid] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_flex_post_part(device const float *load_in [[buffer(0)]],\n"
        "                             device const float *d_in [[buffer(1)]],\n"
        "                             device const float *w_out [[buffer(2)]],\n"
        "                             device float *mom_out [[buffer(3)]],\n"
        "                             device float *str_out [[buffer(4)]],\n"
        "                             device float *red_part [[buffer(5)]],\n"
        "                             device GeoStat *st [[buffer(6)]],\n"
        "                             constant GeoFlexP &p [[buffer(7)]],\n"
        "                             uint tgid [[threadgroup_position_in_grid]],\n"
        "                             uint tid [[thread_index_in_threadgroup]],\n"
        "                             uint gsz [[threads_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint nx = p.nx, ny = p.ny, n = nx * ny;\n"
        "    const bool has_d = (p.mask & 1u) != 0u;\n"
        "    const bool clamped = (p.mask & 2u) != 0u;\n"
        "    const bool do_mom = (p.mask & 8u) != 0u;\n"
        "    const bool do_str = (p.mask & 16u) != 0u;\n"
        "    const bool do_sum = (p.mask & 32u) != 0u;\n"
        "    const bool do_met = (p.mask & 64u) != 0u;\n"
        "    const bool need_ms = do_mom || do_str || do_sum;\n"
        "    const float i4dxy = 0.25f / (p.dx * p.dy);\n"
        "    const float te_fac = (12.0f * (1.0f - p.nu * p.nu)) / p.young;\n"
        "    const float area = p.dx * p.dy;\n"
        "    float wmin = FLT_MAX, wmax = -FLT_MAX, smax = 0.0f, wpk = 0.0f, wsc = 0.0f, wss = 0.0f;\n"
        "    float2 lsum = float2(0.0f), bsum = float2(0.0f);\n"
        "    uint bad = 0u;\n"
        "    for (uint idx = tgid * 256u + tid; idx < n; idx += gsz) {\n"
        "        float wc = w_out[idx];\n"
        "        if (!isfinite(wc)) { bad = ST_NONFINITE; continue; }\n"
        "        if (need_ms) {\n"
        "            uint j = idx / nx, i = idx - j * nx;\n"
        "            uint jm = j > 0u ? j - 1u : (clamped ? ny : ny - 1u);\n"
        "            uint jp = j + 1u < ny ? j + 1u : (clamped ? ny : 0u);\n"
        "            uint im = i > 0u ? i - 1u : (clamped ? nx : nx - 1u);\n"
        "            uint ip = i + 1u < nx ? i + 1u : (clamped ? nx : 0u);\n"
        "            float wL = im < nx ? w_out[j * nx + im] : 0.0f;\n"
        "            float wR = ip < nx ? w_out[j * nx + ip] : 0.0f;\n"
        "            float wB = jm < ny ? w_out[jm * nx + i] : 0.0f;\n"
        "            float wT = jp < ny ? w_out[jp * nx + i] : 0.0f;\n"
        "            float wBL = (jm < ny && im < nx) ? w_out[jm * nx + im] : 0.0f;\n"
        "            float wBR = (jm < ny && ip < nx) ? w_out[jm * nx + ip] : 0.0f;\n"
        "            float wTL = (jp < ny && im < nx) ? w_out[jp * nx + im] : 0.0f;\n"
        "            float wTR = (jp < ny && ip < nx) ? w_out[jp * nx + ip] : 0.0f;\n"
        "            float wxx = (wL - 2.0f * wc + wR) * p.idx2;\n"
        "            float wyy = (wB - 2.0f * wc + wT) * p.idy2;\n"
        "            float wxy = (wTR - wTL - wBR + wBL) * i4dxy;\n"
        "            float dv = has_d ? d_in[idx] : p.d_const;\n"
        "            float mxx = -dv * (wxx + p.nu * wyy);\n"
        "            float myy = -dv * (wyy + p.nu * wxx);\n"
        "            float mxy = -dv * (1.0f - p.nu) * wxy;\n"
        "            if (do_mom) {\n"
        "                mom_out[idx * 3u + 0u] = mxx;\n"
        "                mom_out[idx * 3u + 1u] = myy;\n"
        "                mom_out[idx * 3u + 2u] = mxy;\n"
        "            }\n"
        "            float sig = 0.0f;\n"
        "            if (dv > 0.0f) {\n"
        "                float te = gpu_cbrt_pos(te_fac) * gpu_cbrt_pos(dv);\n"
        "                float ms = max(max(fabs(mxx), fabs(myy)), fabs(mxy));\n"
        "                if (te > 0.0f && ms > 0.0f) {\n"
        "                    float ax = mxx / ms, ay = myy / ms, axy = mxy / ms;\n"
        "                    float eqm = ms * sqrt(max(ax * ax - ax * ay + ay * ay + 3.0f * axy * axy, 0.0f));\n"
        "                    sig = (6.0f * eqm) / (te * te);\n"
        "                }\n"
        "            }\n"
        "            if (!isfinite(mxx) || !isfinite(myy) || !isfinite(mxy) || !isfinite(sig)) bad = ST_NONFINITE;\n"
        "            else {\n"
        "                if (p.yield_s > 0.0f && sig > p.yield_s) sig = p.yield_s;\n"
        "                if (do_str) str_out[idx] = sig;\n"
        "                if (sig > smax) smax = sig;\n"
        "            }\n"
        "        }\n"
        "        if (do_sum || do_met) {\n"
        "            if (wc < wmin) wmin = wc;\n"
        "            if (wc > wmax) wmax = wc;\n"
        "            float aw = fabs(wc); if (aw > wpk) wpk = aw;\n"
        "            ssq_add(wsc, wss, wc);\n"
        "            lsum = df_add(lsum, df_two_prod(load_in[idx], area));\n"
        "            bsum = df_add(bsum, df_two_prod(p.kr * wc, area));\n"
        "        }\n"
        "    }\n"
        "    if (bad != 0u) geo_set_st(st, bad);\n"
        "    if (!do_sum && !do_met) return;\n"
        "    threadgroup float r_wmin[8], r_wmax[8], r_smax[8], r_wpk[8], r_wsc[8], r_wss[8];\n"
        "    threadgroup float2 r_ls[8], r_bs[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    wmin = simd_min(wmin); wmax = simd_max(wmax); smax = simd_max(smax); wpk = simd_max(wpk);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        ssq_merge(wsc, wss, simd_shuffle_down(wsc, o), simd_shuffle_down(wss, o));\n"
        "        lsum = df_add(lsum, float2(simd_shuffle_down(lsum.x, o), simd_shuffle_down(lsum.y, o)));\n"
        "        bsum = df_add(bsum, float2(simd_shuffle_down(bsum.x, o), simd_shuffle_down(bsum.y, o)));\n"
        "    }\n"
        "    if (slid == 0u) { r_wmin[sg]=wmin; r_wmax[sg]=wmax; r_smax[sg]=smax; r_wpk[sg]=wpk; r_wsc[sg]=wsc; r_wss[sg]=wss; r_ls[sg]=lsum; r_bs[sg]=bsum; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float mn = slid < 8u ? r_wmin[slid] : FLT_MAX;\n"
        "        float mx = slid < 8u ? r_wmax[slid] : -FLT_MAX;\n"
        "        float sm = slid < 8u ? r_smax[slid] : 0.0f;\n"
        "        float pk = slid < 8u ? r_wpk[slid] : 0.0f;\n"
        "        float sc = slid < 8u ? r_wsc[slid] : 0.0f, ss = slid < 8u ? r_wss[slid] : 0.0f;\n"
        "        float2 ls = slid < 8u ? r_ls[slid] : float2(0.0f), bs = slid < 8u ? r_bs[slid] : float2(0.0f);\n"
        "        mn = simd_min(mn); mx = simd_max(mx); sm = simd_max(sm); pk = simd_max(pk);\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            ssq_merge(sc, ss, simd_shuffle_down(sc, o), simd_shuffle_down(ss, o));\n"
        "            ls = df_add(ls, float2(simd_shuffle_down(ls.x, o), simd_shuffle_down(ls.y, o)));\n"
        "            bs = df_add(bs, float2(simd_shuffle_down(bs.x, o), simd_shuffle_down(bs.y, o)));\n"
        "        }\n"
        "        if (slid == 0u) {\n"
        "            uint b = tgid * 10u;\n"
        "            red_part[b+0u]=mn; red_part[b+1u]=mx; red_part[b+2u]=sm; red_part[b+3u]=pk;\n"
        "            red_part[b+4u]=sc; red_part[b+5u]=ss; red_part[b+6u]=ls.x; red_part[b+7u]=ls.y;\n"
        "            red_part[b+8u]=bs.x; red_part[b+9u]=bs.y;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_flex_post_fin(device const float *red_part [[buffer(0)]],\n"
        "                            device float *sum_out [[buffer(1)]],\n"
        "                            device const GeoFlexSt *fst [[buffer(2)]],\n"
        "                            device GeoStat *st [[buffer(3)]],\n"
        "                            constant uint2 &meta [[buffer(4)]],\n"
        "                            uint tid [[thread_index_in_threadgroup]]) {\n"
        "    // meta = {n_blks, has_sum}\n"
        "    if (simd_broadcast(geo_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    float mn = FLT_MAX, mx = -FLT_MAX, sm = 0.0f, pk = 0.0f, sc = 0.0f, ss = 0.0f;\n"
        "    float2 ls = float2(0.0f), bs = float2(0.0f);\n"
        "    for (uint i = tid; i < meta.x; i += 32u) {\n"
        "        uint b = i * 10u;\n"
        "        if (red_part[b+0u] < mn) mn = red_part[b+0u];\n"
        "        if (red_part[b+1u] > mx) mx = red_part[b+1u];\n"
        "        if (red_part[b+2u] > sm) sm = red_part[b+2u];\n"
        "        if (red_part[b+3u] > pk) pk = red_part[b+3u];\n"
        "        ssq_merge(sc, ss, red_part[b+4u], red_part[b+5u]);\n"
        "        ls = df_add(ls, float2(red_part[b+6u], red_part[b+7u]));\n"
        "        bs = df_add(bs, float2(red_part[b+8u], red_part[b+9u]));\n"
        "    }\n"
        "    mn = simd_min(mn); mx = simd_max(mx); sm = simd_max(sm); pk = simd_max(pk);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        ssq_merge(sc, ss, simd_shuffle_down(sc, o), simd_shuffle_down(ss, o));\n"
        "        ls = df_add(ls, float2(simd_shuffle_down(ls.x, o), simd_shuffle_down(ls.y, o)));\n"
        "        bs = df_add(bs, float2(simd_shuffle_down(bs.x, o), simd_shuffle_down(bs.y, o)));\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float ltot = ls.x + ls.y, btot = bs.x + bs.y;\n"
        "        float rbe = fabs(btot - ltot) / (fabs(ltot) + 1.0e-12f);\n"
        "        st->total_val = btot;\n"
        "        st->aux_val = rbe;\n"
        "        st->ssq_sc = sc;\n"
        "        st->ssq_ss = ss;\n"
        "        st->peak_val = pk;\n"
        "        atomic_store_explicit(&st->max_iters, fst->iters_used, memory_order_relaxed);\n"
        "        if (meta.y != 0u) {\n"
        "            if (!isfinite(mx) || !isfinite(mn) || !isfinite(ltot) || !isfinite(btot) || !isfinite(rbe) || !isfinite(sm) || !isfinite(fst->rel_res)) {\n"
        "                geo_set_st(st, ST_NONFINITE);\n"
        "            }\n"
        "            sum_out[0] = mx; sum_out[1] = mn; sum_out[2] = ltot; sum_out[3] = btot;\n"
        "            sum_out[4] = rbe; sum_out[5] = sm; sum_out[6] = fst->rel_res;\n"
        "            sum_out[7] = float(fst->iters_used);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- PILLAR 4: 2D Subduction Corner-Flow & Wang-PCR Implicit Upwind-ADI ----\n"
        "kernel void k_f32_transpose(device const float *src [[buffer(0)]],\n"
        "                            device float *dst [[buffer(1)]],\n"
        "                            device GeoStat *st [[buffer(2)]],\n"
        "                            constant uint2 &dims [[buffer(3)]],\n"
        "                            uint2 tgid [[threadgroup_position_in_grid]],\n"
        "                            uint2 ltid [[thread_position_in_threadgroup]],\n"
        "                            uint tid [[thread_index_in_threadgroup]]) {\n"
        "    // dims = {nx, ny}: src[ny][nx] -> dst[nx][ny]\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    threadgroup float tile[16][17];\n"
        "    uint x = tgid.x * 16u + ltid.x, y = tgid.y * 16u + ltid.y;\n"
        "    if (x < dims.x && y < dims.y) tile[ltid.y][ltid.x] = src[y * dims.x + x];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint ox = tgid.y * 16u + ltid.x, oy = tgid.x * 16u + ltid.y;\n"
        "    if (ox < dims.y && oy < dims.x) dst[oy * dims.y + ox] = tile[ltid.x][ltid.y];\n"
        "}\n"
        "\n"
        "kernel void k_sub_init(device const float *t_in [[buffer(0)]],\n"
        "                       device const float *h_rad [[buffer(1)]],\n"
        "                       device const float *vx_in [[buffer(2)]],\n"
        "                       device const float *vz_in [[buffer(3)]],\n"
        "                       device float *t_cur [[buffer(4)]],\n"
        "                       device float *vx_b [[buffer(5)]],\n"
        "                       device float *vz_b [[buffer(6)]],\n"
        "                       device float *h_tot [[buffer(7)]],\n"
        "                       device GeoStat *st [[buffer(8)]],\n"
        "                       constant GeoSubP &p [[buffer(9)]],\n"
        "                       uint2 gid [[thread_position_in_grid]]) {\n"
        "    const uint nx = p.nx, ny = p.ny;\n"
        "    if (gid.x >= nx || gid.y >= ny) return;\n"
        "    uint idx = gid.y * nx + gid.x;\n"
        "    float tv = t_in[idx];\n"
        "    if (!isfinite(tv)) { geo_set_st(st, ST_NONFINITE); return; }\n"
        "    const bool cvel = (p.mask & 1u) != 0u;\n"
        "    const bool zvel = (p.mask & 2u) != 0u;\n"
        "    const bool hrad = (p.mask & 4u) != 0u;\n"
        "    float hr = 0.0f;\n"
        "    if (hrad) { hr = h_rad[idx]; if (!isfinite(hr)) { geo_set_st(st, ST_NONFINITE); return; } }\n"
        "    float vx = 0.0f, vz = 0.0f;\n"
        "    const float sd = sin(p.dip), cd = cos(p.dip), td = sd / cd;\n"
        "    const float x = float(gid.x) * p.dx, z = float(gid.y) * p.dz;\n"
        "    if (zvel) {\n"
        "        vx = 0.0f; vz = 0.0f;\n"
        "    } else if (cvel) {\n"
        "        vx = vx_in[idx]; vz = vz_in[idx];\n"
        "        if (!isfinite(vx) || !isfinite(vz)) { geo_set_st(st, ST_NONFINITE); return; }\n"
        "    } else {\n"
        "        float x_slab = z / td;\n"
        "        if (x <= x_slab + 1.0e-6f * p.dx) {\n"
        "            vx = p.v_slab * cd; vz = p.v_slab * sd;\n"
        "        } else if (z < p.h_op) {\n"
        "            vx = 0.0f; vz = 0.0f;\n"
        "        } else {\n"
        "            float x0 = p.h_op / td;\n"
        "            float denom = p.dip * p.dip - sd * sd;\n"
        "            float C = (p.dip * cd - sd) / denom;\n"
        "            float D = (-p.dip * sd) / denom;\n"
        "            float phi = clamp(atan2(z - p.h_op, x - x0), 0.0f, p.dip);\n"
        "            float sp = sin(phi), cp = cos(phi);\n"
        "            float ur = p.v_slab * (C * (sp + phi * cp) - D * phi * sp);\n"
        "            float up = -p.v_slab * (C * phi * sp + D * (phi * cp - sp));\n"
        "            vx = ur * cp - up * sp; vz = ur * sp + up * cp;\n"
        "        }\n"
        "    }\n"
        "    float ht = p.h_rad_u + hr;\n"
        "    if (p.shear_tau > 0.0f && p.v_slab > 0.0f && z >= p.h_op) {\n"
        "        float sh_amp = (p.shear_tau * p.v_slab) / (sqrt(GEO_TWO_PI) * p.shear_w);\n"
        "        float d_slab = x * sd - z * cd;\n"
        "        float e = -(d_slab * d_slab) / (2.0f * p.shear_w * p.shear_w);\n"
        "        if (e > -80.0f) ht += sh_amp * exp(e);\n"
        "    }\n"
        "    if (!isfinite(ht)) { geo_set_st(st, ST_NONFINITE); return; }\n"
        "    t_cur[idx] = tv;\n"
        "    vx_b[idx] = vx;\n"
        "    vz_b[idx] = vz;\n"
        "    h_tot[idx] = ht;\n"
        "}\n"
        "\n"
        "// 128-thread/row Wang partitioned elimination + 7-step TG-SRAM PCR (zero global cp scratch!)\n"
        "struct GeoAdiP {\n"
        "    uint n_len, n_rows, bc_lo, bc_hi;\n"
        "    float r_diff, dt_dh, half_dt_rcp, pad0;\n"
        "};\n"
        "\n"
        "kernel void k_sub_adi_pcr(device const float *t_src [[buffer(0)]],\n"
        "                          device float *t_dst [[buffer(1)]],\n"
        "                          device const float *vel [[buffer(2)]],\n"
        "                          device const float *h_tot [[buffer(3)]],\n"
        "                          device GeoStat *st [[buffer(4)]],\n"
        "                          constant GeoAdiP &ap [[buffer(5)]],\n"
        "                          uint tgid [[threadgroup_position_in_grid]],\n"
        "                          uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint N = ap.n_len;\n"
        "    if (tgid >= ap.n_rows) return;\n"
        "    const uint P = min(N, 128u);\n"
        "    const uint row = tgid * N;\n"
        "    const float r = ap.r_diff, dtdh = ap.dt_dh, hsrc = ap.half_dt_rcp;\n"
        "    threadgroup float ta[128], tb[128], tc[128], td[128];\n"
        "    float f[16], g[16], dp[16];\n"
        "    uint i0 = 0u, i1 = 0u, m = 0u;\n"
        "    float f_last = 0.0f, c_last = 0.0f, d_last = 0.0f;\n"
        "    if (tid < P) {\n"
        "        i0 = (N * tid) / P;\n"
        "        i1 = (N * (tid + 1u)) / P;\n"
        "        m = i1 - i0;\n"
        "        for (uint k = 0u; k < m; k++) {\n"
        "            uint idx = i0 + k;\n"
        "            float sub = 0.0f, diag = 1.0f, sup = 0.0f;\n"
        "            float rhs = t_src[row + idx];\n"
        "            if (idx == 0u) {\n"
        "                if (ap.bc_lo != 0u) {\n"
        "                    float u = vel[row];\n"
        "                    float um = u < 0.0f ? (-u) * dtdh : 0.0f;\n"
        "                    diag = 1.0f + r + um; sup = -(r + um);\n"
        "                    rhs += hsrc * h_tot[row];\n"
        "                }\n"
        "            } else if (idx + 1u == N) {\n"
        "                if (ap.bc_hi != 0u) {\n"
        "                    float u = vel[row + idx];\n"
        "                    float up = u > 0.0f ? u * dtdh : 0.0f;\n"
        "                    sub = -(r + up); diag = 1.0f + r + up;\n"
        "                    rhs += hsrc * h_tot[row + idx];\n"
        "                }\n"
        "            } else {\n"
        "                float u = vel[row + idx];\n"
        "                float up = u > 0.0f ? u * dtdh : 0.0f;\n"
        "                float um = u < 0.0f ? (-u) * dtdh : 0.0f;\n"
        "                sub = -(r + up); diag = 1.0f + 2.0f * r + up + um; sup = -(r + um);\n"
        "                rhs += hsrc * h_tot[row + idx];\n"
        "            }\n"
        "            if (k == 0u) {\n"
        "                float inv = 1.0f / diag;\n"
        "                f[0] = sub * inv; g[0] = sup * inv; dp[0] = rhs * inv;\n"
        "            } else {\n"
        "                float inv = 1.0f / (diag - sub * g[k - 1u]);\n"
        "                f[k] = (-sub * f[k - 1u]) * inv;\n"
        "                g[k] = sup * inv;\n"
        "                dp[k] = (rhs - sub * dp[k - 1u]) * inv;\n"
        "            }\n"
        "        }\n"
        "        f_last = f[m - 1u]; c_last = g[m - 1u]; d_last = dp[m - 1u];\n"
        "        if (m >= 2u) {\n"
        "            for (int k = int(m) - 3; k >= 0; k--) {\n"
        "                float ck = g[k];\n"
        "                f[k] = f[k] - ck * f[k + 1];\n"
        "                g[k] = -ck * g[k + 1];\n"
        "                dp[k] = dp[k] - ck * dp[k + 1];\n"
        "            }\n"
        "            ta[tid] = f[0]; tb[tid] = g[0]; tc[tid] = dp[0];\n"
        "        } else {\n"
        "            ta[tid] = 0.0f; tb[tid] = -1.0f; tc[tid] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float ra = 0.0f, rb = 1.0f, rc = 0.0f, rd = 0.0f;\n"
        "    if (tid < P) {\n"
        "        float cl = (tid + 1u < P) ? c_last : 0.0f;\n"
        "        float fn = (tid + 1u < P) ? ta[tid + 1u] : 0.0f;\n"
        "        float gn = (tid + 1u < P) ? tb[tid + 1u] : 0.0f;\n"
        "        float dn = (tid + 1u < P) ? tc[tid + 1u] : 0.0f;\n"
        "        ra = f_last;\n"
        "        rb = 1.0f - cl * fn;\n"
        "        rc = -cl * gn;\n"
        "        rd = d_last - cl * dn;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid < P) { ta[tid] = ra; tb[tid] = rb; tc[tid] = rc; td[tid] = rd; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 1u; s < P; s <<= 1u) {\n"
        "        float na = 0.0f, nb = 1.0f, nc = 0.0f, nd = 0.0f;\n"
        "        if (tid < P) {\n"
        "            float a = ta[tid], b = tb[tid], c = tc[tid], d = td[tid];\n"
        "            float k1 = tid >= s ? (-a / tb[tid - s]) : 0.0f;\n"
        "            float k2 = tid + s < P ? (-c / tb[tid + s]) : 0.0f;\n"
        "            nb = b + (tid >= s ? k1 * tc[tid - s] : 0.0f) + (tid + s < P ? k2 * ta[tid + s] : 0.0f);\n"
        "            nd = d + (tid >= s ? k1 * td[tid - s] : 0.0f) + (tid + s < P ? k2 * td[tid + s] : 0.0f);\n"
        "            na = tid >= s ? (k1 * ta[tid - s]) : 0.0f;\n"
        "            nc = tid + s < P ? (k2 * tc[tid + s]) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < P) { ta[tid] = na; tb[tid] = nb; tc[tid] = nc; td[tid] = nd; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < P) {\n"
        "        float xL = tid > 0u ? (td[tid - 1u] / tb[tid - 1u]) : 0.0f;\n"
        "        float xR = td[tid] / tb[tid];\n"
        "        t_dst[row + i1 - 1u] = xR;\n"
        "        for (uint k = 0u; k + 1u < m; k++) {\n"
        "            t_dst[row + i0 + k] = dp[k] - f[k] * xL - g[k] * xR;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_sub_hf_geo(device const float *t_out [[buffer(0)]],\n"
        "                         device float *hf_out [[buffer(1)]],\n"
        "                         device float *geo_out [[buffer(2)]],\n"
        "                         device float2 *q_part [[buffer(3)]],\n"
        "                         device GeoStat *st [[buffer(4)]],\n"
        "                         constant GeoSubP &p [[buffer(5)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    if ((p.mask & (32u | 128u | 256u)) != 0u && gid < p.nx) {\n"
        "        float q = p.k_cond * (t_out[p.nx + gid] - t_out[gid]) / p.dz;\n"
        "        if (!isfinite(q)) geo_set_st(st, ST_NONFINITE);\n"
        "        if ((p.mask & 32u) != 0u) hf_out[gid] = q;\n"
        "        q_part[gid] = float2(q, fabs(q));\n"
        "    }\n"
        "    if ((p.mask & 64u) != 0u && gid < p.ny) {\n"
        "        float td = sin(p.dip) / cos(p.dip);\n"
        "        float fi = clamp(((float(gid) * p.dz) / td) / p.dx, 0.0f, float(p.nx - 1u));\n"
        "        uint i0 = uint(fi);\n"
        "        uint i1 = i0 + 1u < p.nx ? i0 + 1u : p.nx - 1u;\n"
        "        float frac = fi - float(i0);\n"
        "        float gv = (1.0f - frac) * t_out[gid * p.nx + i0] + frac * t_out[gid * p.nx + i1];\n"
        "        if (!isfinite(gv)) geo_set_st(st, ST_NONFINITE);\n"
        "        geo_out[gid] = gv;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_sub_red_part(device const float *t_in [[buffer(0)]],\n"
        "                           device const float *t_out [[buffer(1)]],\n"
        "                           device const float *h_tot [[buffer(2)]],\n"
        "                           device float *red_part [[buffer(3)]],\n"
        "                           device GeoStat *st [[buffer(4)]],\n"
        "                           constant GeoSubP &p [[buffer(5)]],\n"
        "                           uint tgid [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_index_in_threadgroup]],\n"
        "                           uint gsz [[threads_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint n = p.nx * p.ny;\n"
        "    const bool do_red = (p.mask & (128u | 256u)) != 0u;\n"
        "    float tmin = FLT_MAX, tmax = -FLT_MAX, tpk = 0.0f, tsc = 0.0f, tss = 0.0f;\n"
        "    float2 tsum = float2(0.0f), tisum = float2(0.0f), hsum = float2(0.0f);\n"
        "    uint bad = 0u;\n"
        "    for (uint i = tgid * 256u + tid; i < n; i += gsz) {\n"
        "        float tf = t_out[i];\n"
        "        if (!isfinite(tf)) { bad = ST_NONFINITE; continue; }\n"
        "        if (do_red) {\n"
        "            if (tf < tmin) tmin = tf;\n"
        "            if (tf > tmax) tmax = tf;\n"
        "            float af = fabs(tf); if (af > tpk) tpk = af;\n"
        "            ssq_add(tsc, tss, tf);\n"
        "            tsum = df_add(tsum, float2(tf, 0.0f));\n"
        "            tisum = df_add(tisum, float2(t_in[i], 0.0f));\n"
        "            hsum = df_add(hsum, float2(h_tot[i], 0.0f));\n"
        "        }\n"
        "    }\n"
        "    if (bad != 0u) geo_set_st(st, bad);\n"
        "    if (!do_red) return;\n"
        "    threadgroup float r_mn[8], r_mx[8], r_pk[8], r_sc[8], r_ss[8];\n"
        "    threadgroup float2 r_ts[8], r_ti[8], r_hs[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    tmin = simd_min(tmin); tmax = simd_max(tmax); tpk = simd_max(tpk);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        ssq_merge(tsc, tss, simd_shuffle_down(tsc, o), simd_shuffle_down(tss, o));\n"
        "        tsum = df_add(tsum, float2(simd_shuffle_down(tsum.x, o), simd_shuffle_down(tsum.y, o)));\n"
        "        tisum = df_add(tisum, float2(simd_shuffle_down(tisum.x, o), simd_shuffle_down(tisum.y, o)));\n"
        "        hsum = df_add(hsum, float2(simd_shuffle_down(hsum.x, o), simd_shuffle_down(hsum.y, o)));\n"
        "    }\n"
        "    if (slid == 0u) { r_mn[sg]=tmin; r_mx[sg]=tmax; r_pk[sg]=tpk; r_sc[sg]=tsc; r_ss[sg]=tss; r_ts[sg]=tsum; r_ti[sg]=tisum; r_hs[sg]=hsum; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float mn = slid < 8u ? r_mn[slid] : FLT_MAX, mx = slid < 8u ? r_mx[slid] : -FLT_MAX;\n"
        "        float pk = slid < 8u ? r_pk[slid] : 0.0f, sc = slid < 8u ? r_sc[slid] : 0.0f, ss = slid < 8u ? r_ss[slid] : 0.0f;\n"
        "        float2 ts = slid < 8u ? r_ts[slid] : float2(0.0f), ti = slid < 8u ? r_ti[slid] : float2(0.0f), hs = slid < 8u ? r_hs[slid] : float2(0.0f);\n"
        "        mn = simd_min(mn); mx = simd_max(mx); pk = simd_max(pk);\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            ssq_merge(sc, ss, simd_shuffle_down(sc, o), simd_shuffle_down(ss, o));\n"
        "            ts = df_add(ts, float2(simd_shuffle_down(ts.x, o), simd_shuffle_down(ts.y, o)));\n"
        "            ti = df_add(ti, float2(simd_shuffle_down(ti.x, o), simd_shuffle_down(ti.y, o)));\n"
        "            hs = df_add(hs, float2(simd_shuffle_down(hs.x, o), simd_shuffle_down(hs.y, o)));\n"
        "        }\n"
        "        if (slid == 0u) {\n"
        "            uint b = tgid * 12u;\n"
        "            red_part[b+0u]=mn; red_part[b+1u]=mx; red_part[b+2u]=pk; red_part[b+3u]=sc; red_part[b+4u]=ss;\n"
        "            red_part[b+5u]=ts.x; red_part[b+6u]=ts.y; red_part[b+7u]=ti.x; red_part[b+8u]=ti.y;\n"
        "            red_part[b+9u]=hs.x; red_part[b+10u]=hs.y; red_part[b+11u]=0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_sub_red_fin(device const float *red_part [[buffer(0)]],\n"
        "                          device const float2 *q_part [[buffer(1)]],\n"
        "                          device float *sum_out [[buffer(2)]],\n"
        "                          device GeoStat *st [[buffer(3)]],\n"
        "                          constant GeoSubP &p [[buffer(4)]],\n"
        "                          constant uint &n_blks [[buffer(5)]],\n"
        "                          uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(geo_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    float mn = FLT_MAX, mx = -FLT_MAX, pk = 0.0f, sc = 0.0f, ss = 0.0f, qmx = 0.0f;\n"
        "    float2 ts = float2(0.0f), ti = float2(0.0f), hs = float2(0.0f), qs = float2(0.0f);\n"
        "    for (uint i = tid; i < n_blks; i += 32u) {\n"
        "        uint b = i * 12u;\n"
        "        if (red_part[b+0u] < mn) mn = red_part[b+0u];\n"
        "        if (red_part[b+1u] > mx) mx = red_part[b+1u];\n"
        "        if (red_part[b+2u] > pk) pk = red_part[b+2u];\n"
        "        ssq_merge(sc, ss, red_part[b+3u], red_part[b+4u]);\n"
        "        ts = df_add(ts, float2(red_part[b+5u], red_part[b+6u]));\n"
        "        ti = df_add(ti, float2(red_part[b+7u], red_part[b+8u]));\n"
        "        hs = df_add(hs, float2(red_part[b+9u], red_part[b+10u]));\n"
        "    }\n"
        "    for (uint i = tid; i < p.nx; i += 32u) {\n"
        "        float2 qv = q_part[i];\n"
        "        qs = df_add(qs, float2(qv.x, 0.0f));\n"
        "        if (qv.y > qmx) qmx = qv.y;\n"
        "    }\n"
        "    mn = simd_min(mn); mx = simd_max(mx); pk = simd_max(pk); qmx = simd_max(qmx);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        ssq_merge(sc, ss, simd_shuffle_down(sc, o), simd_shuffle_down(ss, o));\n"
        "        ts = df_add(ts, float2(simd_shuffle_down(ts.x, o), simd_shuffle_down(ts.y, o)));\n"
        "        ti = df_add(ti, float2(simd_shuffle_down(ti.x, o), simd_shuffle_down(ti.y, o)));\n"
        "        hs = df_add(hs, float2(simd_shuffle_down(hs.x, o), simd_shuffle_down(hs.y, o)));\n"
        "        qs = df_add(qs, float2(simd_shuffle_down(qs.x, o), simd_shuffle_down(qs.y, o)));\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float fn = float(p.nx * p.ny);\n"
        "        float rcp_a = (p.rho * p.cp) * (p.dx * p.dz);\n"
        "        float e_init = (ti.x + ti.y) * rcp_a;\n"
        "        float e_fin = (ts.x + ts.y) * rcp_a;\n"
        "        float e_src = (hs.x + hs.y) * (p.dt * float(p.n_steps) * p.dx * p.dz);\n"
        "        float q_mean = (qs.x + qs.y) / float(p.nx);\n"
        "        st->total_val = e_fin;\n"
        "        st->aux_val = q_mean;\n"
        "        st->ssq_sc = sc;\n"
        "        st->ssq_ss = ss;\n"
        "        st->peak_val = pk;\n"
        "        atomic_store_explicit(&st->max_iters, p.n_steps, memory_order_relaxed);\n"
        "        if ((p.mask & 128u) != 0u) {\n"
        "            float tmean = (ts.x + ts.y) / fn;\n"
        "            if (!isfinite(tmean) || !isfinite(mx) || !isfinite(mn) || !isfinite(q_mean) || !isfinite(qmx) || !isfinite(e_init) || !isfinite(e_fin) || !isfinite(e_src)) {\n"
        "                geo_set_st(st, ST_NONFINITE);\n"
        "            }\n"
        "            sum_out[0] = tmean; sum_out[1] = mx; sum_out[2] = mn;\n"
        "            sum_out[3] = q_mean; sum_out[4] = qmx;\n"
        "            sum_out[5] = e_init; sum_out[6] = e_fin; sum_out[7] = e_src;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- PILLAR 5: Batched Maxwell/Burgers Viscoelastic + Rate-and-State SDIRK2 ----\n"
        "static inline float gpu_rs_theta(float th0, float V, float Dc, float h, bool slip_law, thread float &dln_out) {\n"
        "    float x = (V * h) / Dc;\n"
        "    if (!slip_law) {\n"
        "        float ex = x > 80.0f ? 0.0f : exp(-x);\n"
        "        float p1 = gpu_phi1_neg(x);\n"
        "        float th = th0 * ex + h * p1;\n"
        "        float dp1 = x < 1.0e-3f ? (-0.5f + x * ((1.0f / 3.0f) - 0.125f * x)) : ((ex - p1) / x);\n"
        "        float dth_dz = x * (-th0 * ex + h * dp1);\n"
        "        dln_out = th > 0.0f ? (dth_dz / th) : 0.0f;\n"
        "        return th;\n"
        "    } else {\n"
        "        float y0 = max(log(V) + log(max(th0, FLT_MIN)) - log(Dc), -69.07755279f);\n"
        "        float ex = x > 80.0f ? 0.0f : exp(-x);\n"
        "        float y1c = clamp(y0 * ex, -60.0f, 60.0f);\n"
        "        float th = (Dc / V) * exp(y1c);\n"
        "        dln_out = -1.0f + ex * (1.0f - x * y0);\n"
        "        return th;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float gpu_rs_stage(float z_init, float th_prev, float tau_rhs, float sig_n,\n"
        "                                 float mu0, float a, float b, float Dc, float V0, float k_spr,\n"
        "                                 float eta_rad, float h, bool slip_law, uint max_nwt,\n"
        "                                 thread float &th_out, thread float &mu_out) {\n"
        "    float z = z_init, th = th_prev, mu = mu0;\n"
        "    const float damp = eta_rad + k_spr * h;\n"
        "    const float log_v0_dc = log(V0) - log(Dc);\n"
        "    for (uint it = 0u; it < max_nwt; it++) {\n"
        "        if (!isfinite(z)) return z;\n"
        "        float zc = clamp(z, -50.0f, 35.0f);\n"
        "        float V = V0 * exp(zc);\n"
        "        float dln = 0.0f;\n"
        "        th = gpu_rs_theta(th_prev, V, Dc, h, slip_law, dln);\n"
        "        float lth = max(log_v0_dc + log(max(th, FLT_MIN)), -69.07755279f);\n"
        "        mu = mu0 + a * zc + b * lth;\n"
        "        float F = sig_n * mu + damp * V - tau_rhs;\n"
        "        float dF = max(sig_n * (a + b * dln) + damp * V, 0.25f * sig_n * a + 1.0e-12f);\n"
        "        float dz = -F / dF;\n"
        "        if (!isfinite(dz)) return dz;\n"
        "        dz = clamp(dz, -4.0f, 4.0f);\n"
        "        z = zc + dz;\n"
        "        if (fabs(dz) < 1.0e-6f) break;\n"
        "    }\n"
        "    if (!isfinite(z)) return z;\n"
        "    float zc = clamp(z, -50.0f, 35.0f);\n"
        "    float V = V0 * exp(zc);\n"
        "    float dummy = 0.0f;\n"
        "    th = gpu_rs_theta(th_prev, V, Dc, h, slip_law, dummy);\n"
        "    mu = mu0 + a * zc + b * max(log_v0_dc + log(max(th, FLT_MIN)), -69.07755279f);\n"
        "    th_out = th; mu_out = mu;\n"
        "    return zc;\n"
        "}\n"
        "\n"
        "// 64 threads/TG (2 simdgroups) with 16-step TG-SRAM write staging for 100% coalesced bursts\n"
        "kernel void k_visco_eval(device const float *cfg_in [[buffer(0)]],\n"
        "                         device const float *sr_in [[buffer(1)]],\n"
        "                         device float *stress_out [[buffer(2)]],\n"
        "                         device float *mu_out [[buffer(3)]],\n"
        "                         device float *vel_out [[buffer(4)]],\n"
        "                         device float *state_out [[buffer(5)]],\n"
        "                         device float *per_met [[buffer(6)]],\n"
        "                         device GeoStat *st [[buffer(7)]],\n"
        "                         constant GeoViscoP &p [[buffer(8)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint tid [[thread_index_in_threadgroup]],\n"
        "                         uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    const uint nb = p.b1 - p.b0;\n"
        "    const bool active = gid < nb;\n"
        "    const uint b = p.b0 + gid;\n"
        "    const uint nt = p.nt;\n"
        "    const bool has_sr = (p.mask & 1u) != 0u;\n"
        "    const bool has_vel = (p.mask & 2u) != 0u;\n"
        "    const bool has_st = (p.mask & 4u) != 0u;\n"
        "    const bool slip_law = (p.flags & 1u) != 0u;\n"
        "    const bool creep = (p.flags & 2u) != 0u;\n"
        "    const bool el_fl = (p.flags & 4u) != 0u;\n"
        "    const float dt = p.dt;\n"
        "    const float gamma = 0.29289321881345248f;\n"
        "    uint loc_fl = 0u;\n"
        "    float Gm=1.0f, etam=1.0f, Gk=0.0f, etak=0.0f, sig0=0.0f, ed_bg=0.0f, sig_n=1.0f, mu0=0.0f;\n"
        "    float a=1.0f, bp=0.0f, Dc=1.0f, V0=1.0f, V_init=1.0f, th_init=1.0f, k_spr=0.0f, V_pl=0.0f;\n"
        "    if (active) {\n"
        "        uint cbase = b * 16u;\n"
        "        bool nf_bad = false;\n"
        "        for (uint q = 0u; q < 16u; q++) if (!isfinite(cfg_in[cbase + q])) nf_bad = true;\n"
        "        if (has_sr) {\n"
        "            uint sbase = b * nt;\n"
        "            for (uint t = 0u; t < nt; t++) if (!isfinite(sr_in[sbase + t])) nf_bad = true;\n"
        "        }\n"
        "        if (nf_bad) {\n"
        "            loc_fl = ST_NONFINITE;\n"
        "        } else {\n"
        "            Gm = cfg_in[cbase+0u]; etam = cfg_in[cbase+1u]; Gk = cfg_in[cbase+2u]; etak = cfg_in[cbase+3u];\n"
        "            sig0 = cfg_in[cbase+4u]; ed_bg = cfg_in[cbase+5u]; sig_n = cfg_in[cbase+6u]; mu0 = cfg_in[cbase+7u];\n"
        "            a = cfg_in[cbase+8u]; bp = cfg_in[cbase+9u]; Dc = cfg_in[cbase+10u]; V0 = cfg_in[cbase+11u];\n"
        "            V_init = cfg_in[cbase+12u]; th_init = cfg_in[cbase+13u]; k_spr = cfg_in[cbase+14u]; V_pl = cfg_in[cbase+15u];\n"
        "            bool is_el0 = el_fl || etam >= 1.0e30f;\n"
        "            if (Gm <= 0.0f || (!is_el0 && etam <= 0.0f) || Gk < 0.0f || etak < 0.0f ||\n"
        "                (Gk > 0.0f && !is_el0 && etak <= 0.0f) || sig_n <= 0.0f || mu0 < 0.0f ||\n"
        "                a <= 0.0f || bp < 0.0f || Dc <= 0.0f || V0 <= 0.0f || V_init <= 0.0f ||\n"
        "                th_init <= 0.0f || k_spr < 0.0f || V_pl < 0.0f) {\n"
        "                loc_fl = ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "        if (loc_fl != 0u) geo_set_st(st, loc_fl);\n"
        "    }\n"
        "    const bool valid = active && (loc_fl == 0u);\n"
        "    const bool is_el = el_fl || etam >= 1.0e30f;\n"
        "    const bool is_burgers = (!is_el && Gk > 0.0f && etak > 0.0f);\n"
        "    float sig1 = sig0, sig2 = 0.0f, eps_k = 0.0f, eps_v = 0.0f, eps_tot = 0.0f;\n"
        "    float e1_dec = 1.0f, e2_dec = 1.0f, c1_ed = Gm * dt, c2_ed = 0.0f;\n"
        "    float ek_dec = 1.0f, ek_om = 0.0f;\n"
        "    bool ok_b = valid;\n"
        "    if (valid) {\n"
        "        if (creep) {\n"
        "            if (is_burgers) {\n"
        "                float xk = (Gk / etak) * dt;\n"
        "                ek_dec = xk > 80.0f ? 0.0f : exp(-xk);\n"
        "                ek_om = gpu_one_minus_exp_neg(xk);\n"
        "            }\n"
        "        } else if (!is_el) {\n"
        "            if (!is_burgers) {\n"
        "                float xm = (Gm / etam) * dt;\n"
        "                e1_dec = xm > 80.0f ? 0.0f : exp(-xm);\n"
        "                c1_ed = dt * Gm * gpu_phi1_neg(xm);\n"
        "                if (!isfinite(c1_ed)) { ok_b = false; geo_set_st(st, ST_NONFINITE); }\n"
        "            } else {\n"
        "                float rm = Gm / etam, rk = Gk / etak, rmk = Gm / etak;\n"
        "                float sc = max(max(rm, rk), rmk);\n"
        "                if (!isfinite(rm) || !isfinite(rk) || !isfinite(rmk) || !(sc > 0.0f)) {\n"
        "                    ok_b = false; geo_set_st(st, ST_NONFINITE);\n"
        "                } else {\n"
        "                    float rm_s = rm / sc, rk_s = rk / sc, rmk_s = rmk / sc;\n"
        "                    float p1_s = rm_s + rk_s + rmk_s, p2_s = rm_s * rk_s;\n"
        "                    float d0 = rk_s + rmk_s - rm_s, d1 = 2.0f * sqrt(rm_s * rmk_s);\n"
        "                    float m = max(fabs(d0), fabs(d1));\n"
        "                    float disc_s = m > 0.0f ? m * sqrt((d0 / m) * (d0 / m) + (d1 / m) * (d1 / m)) : 0.0f;\n"
        "                    float lam1_s = 0.5f * (p1_s + disc_s);\n"
        "                    float lam2_s = lam1_s > 0.0f ? (p2_s / lam1_s) : 0.0f;\n"
        "                    float w1 = disc_s > 0.0f ? ((lam1_s - rk_s) / disc_s) : 1.0f;\n"
        "                    float lam1 = sc * lam1_s, lam2 = sc * lam2_s;\n"
        "                    float g1 = Gm * w1, g2 = Gm - g1;\n"
        "                    sig1 = sig0 * w1; sig2 = sig0 - sig1;\n"
        "                    float x1 = lam1 * dt, x2 = lam2 * dt;\n"
        "                    e1_dec = x1 > 80.0f ? 0.0f : exp(-x1);\n"
        "                    e2_dec = x2 > 80.0f ? 0.0f : exp(-x2);\n"
        "                    c1_ed = dt * g1 * gpu_phi1_neg(x1);\n"
        "                    c2_ed = dt * g2 * gpu_phi1_neg(x2);\n"
        "                    if (!isfinite(lam1) || !isfinite(lam2) || !isfinite(c1_ed) || !isfinite(c2_ed)) {\n"
        "                        ok_b = false; geo_set_st(st, ST_NONFINITE);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float V = V_init, th = th_init, slip = 0.0f;\n"
        "    float z_cur = valid ? (log(V_init) - log(V0)) : 0.0f;\n"
        "    float base_mu = mu0 + a * z_cur;\n"
        "    float log_v0_dc = valid ? (log(V0) - log(Dc)) : 0.0f;\n"
        "    float x_th = valid ? ((V_init / Dc) * dt) : 0.0f;\n"
        "    float et_dec = x_th > 80.0f ? 0.0f : exp(-x_th);\n"
        "    float th_add = dt * gpu_phi1_neg(x_th);\n"
        "    float sig_cur = sig0, mu_cur = mu0, tau_pk = fabs(sig0), vel_pk = V_init;\n"
        "    // 64 threads/TG (2 simdgroups) with 16-step single-array TG-SRAM (4.3 KiB) + float4 bursts\n"
        "    threadgroup float stg[2][32][17];\n"
        "    const uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    const uint sg_b0 = p.b0 + tgid * 64u + sg * 32u;\n"
        "    const bool use_f4 = ((p.mask & 16u) != 0u) && ((nt & 3u) == 0u);\n"
        "    const uint nt4 = nt >> 2u;\n"
        "    for (uint t0 = 0u; t0 < nt; t0 += 16u) {\n"
        "        uint chunk = min(16u, nt - t0);\n"
        "        float s_reg[16], m_reg[16], v_reg[16];\n"
        "        for (uint k = 0u; k < chunk; k++) {\n"
        "            uint t = t0 + k;\n"
        "            if (ok_b) {\n"
        "                float ed = has_sr ? sr_in[b * nt + t] : ed_bg;\n"
        "                float sig_prev = sig_cur;\n"
        "                if (creep) {\n"
        "                    if (!is_el) {\n"
        "                        eps_v += (sig0 / etam) * dt;\n"
        "                        if (is_burgers) eps_k = eps_k * ek_dec + (sig0 / Gk) * ek_om;\n"
        "                    }\n"
        "                    eps_tot = (sig0 / Gm) + eps_k + eps_v;\n"
        "                    sig_cur = eps_tot;\n"
        "                } else {\n"
        "                    sig1 = sig1 * e1_dec + c1_ed * ed;\n"
        "                    if (is_burgers) sig2 = sig2 * e2_dec + c2_ed * ed;\n"
        "                    sig_cur = is_burgers ? (sig1 + sig2) : sig1;\n"
        "                    eps_tot += ed * dt;\n"
        "                }\n"
        "                if (k_spr == 0.0f) {\n"
        "                    if (!slip_law) th = th * et_dec + th_add;\n"
        "                    else { float dummy = 0.0f; th = gpu_rs_theta(th, V_init, Dc, dt, true, dummy); }\n"
        "                    V = V_init; slip += V * dt;\n"
        "                    mu_cur = base_mu + bp * max(log_v0_dc + log(max(th, FLT_MIN)), -69.07755279f);\n"
        "                } else {\n"
        "                    float h1 = gamma * dt, h2 = (1.0f - gamma) * dt;\n"
        "                    float t_base = float(t) * dt;\n"
        "                    float s_mid = sig_prev + gamma * (sig_cur - sig_prev);\n"
        "                    float tau_rhs1 = s_mid + k_spr * (V_pl * (t_base + h1) - slip);\n"
        "                    float th1 = th, mu1 = mu0;\n"
        "                    float z1 = gpu_rs_stage(z_cur, th, tau_rhs1, sig_n, mu0, a, bp, Dc, V0, k_spr, p.rad_damp, h1, slip_law, p.max_nwt, th1, mu1);\n"
        "                    if (!isfinite(z1)) { ok_b = false; geo_set_st(st, ST_NONFINITE); }\n"
        "                    else {\n"
        "                        float V1 = V0 * exp(z1), slip1 = slip + h1 * V1;\n"
        "                        float tau_rhs2 = sig_cur + k_spr * (V_pl * (t_base + dt) - slip1);\n"
        "                        float th2 = th1, mu2 = mu1;\n"
        "                        float z2 = gpu_rs_stage(z1, th1, tau_rhs2, sig_n, mu0, a, bp, Dc, V0, k_spr, p.rad_damp, h2, slip_law, p.max_nwt, th2, mu2);\n"
        "                        if (!isfinite(z2)) { ok_b = false; geo_set_st(st, ST_NONFINITE); }\n"
        "                        else { z_cur = z2; V = V0 * exp(z2); th = th2; mu_cur = mu2; slip = slip1 + h2 * V; }\n"
        "                    }\n"
        "                }\n"
        "                if (ok_b && (!isfinite(sig_cur) || !isfinite(mu_cur) || !isfinite(V) || !isfinite(th) || !isfinite(slip) || !isfinite(eps_tot))) {\n"
        "                    ok_b = false; geo_set_st(st, ST_NONFINITE);\n"
        "                }\n"
        "                if (ok_b) {\n"
        "                    if (fabs(sig_cur) > tau_pk) tau_pk = fabs(sig_cur);\n"
        "                    if (V > vel_pk) vel_pk = V;\n"
        "                }\n"
        "            }\n"
        "            s_reg[k] = sig_cur; m_reg[k] = mu_cur; if (has_vel) v_reg[k] = V;\n"
        "        }\n"
        "        if (use_f4 && chunk == 16u) {\n"
        "            uint sp = slid >> 2u, sk = (slid & 3u) << 2u;\n"
        "            uint t04 = t0 >> 2u;\n"
        "            device float4 *s4 = (device float4 *)stress_out;\n"
        "            device float4 *m4 = (device float4 *)mu_out;\n"
        "            for (uint k = 0u; k < 16u; k++) stg[sg][slid][k] = s_reg[k];\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint r = 0u; r < 4u; r++) {\n"
        "                uint lp = r * 8u + sp, gb = sg_b0 + lp;\n"
        "                if (gb < p.b1) s4[gb * nt4 + t04 + (slid & 3u)] = float4(stg[sg][lp][sk], stg[sg][lp][sk+1u], stg[sg][lp][sk+2u], stg[sg][lp][sk+3u]);\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = 0u; k < 16u; k++) stg[sg][slid][k] = m_reg[k];\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint r = 0u; r < 4u; r++) {\n"
        "                uint lp = r * 8u + sp, gb = sg_b0 + lp;\n"
        "                if (gb < p.b1) m4[gb * nt4 + t04 + (slid & 3u)] = float4(stg[sg][lp][sk], stg[sg][lp][sk+1u], stg[sg][lp][sk+2u], stg[sg][lp][sk+3u]);\n"
        "            }\n"
        "            if (has_vel) {\n"
        "                device float4 *v4 = (device float4 *)vel_out;\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint k = 0u; k < 16u; k++) stg[sg][slid][k] = v_reg[k];\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint r = 0u; r < 4u; r++) {\n"
        "                    uint lp = r * 8u + sp, gb = sg_b0 + lp;\n"
        "                    if (gb < p.b1) v4[gb * nt4 + t04 + (slid & 3u)] = float4(stg[sg][lp][sk], stg[sg][lp][sk+1u], stg[sg][lp][sk+2u], stg[sg][lp][sk+3u]);\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            uint sub_p = slid >> 4u, sub_k = slid & 15u;\n"
        "            for (uint k = 0u; k < chunk; k++) stg[sg][slid][k] = s_reg[k];\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint r = 0u; r < 16u; r++) {\n"
        "                uint lp = r * 2u + sub_p, gb = sg_b0 + lp;\n"
        "                if (gb < p.b1 && sub_k < chunk) stress_out[gb * nt + t0 + sub_k] = stg[sg][lp][sub_k];\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = 0u; k < chunk; k++) stg[sg][slid][k] = m_reg[k];\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint r = 0u; r < 16u; r++) {\n"
        "                uint lp = r * 2u + sub_p, gb = sg_b0 + lp;\n"
        "                if (gb < p.b1 && sub_k < chunk) mu_out[gb * nt + t0 + sub_k] = stg[sg][lp][sub_k];\n"
        "            }\n"
        "            if (has_vel) {\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint k = 0u; k < chunk; k++) stg[sg][slid][k] = v_reg[k];\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint r = 0u; r < 16u; r++) {\n"
        "                    uint lp = r * 2u + sub_p, gb = sg_b0 + lp;\n"
        "                    if (gb < p.b1 && sub_k < chunk) vel_out[gb * nt + t0 + sub_k] = stg[sg][lp][sub_k];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (ok_b && has_st) {\n"
        "        uint sb = b * 8u;\n"
        "        state_out[sb+0u] = sig_cur; state_out[sb+1u] = eps_tot;\n"
        "        state_out[sb+2u] = mu_cur;  state_out[sb+3u] = V;\n"
        "        state_out[sb+4u] = th;      state_out[sb+5u] = slip;\n"
        "        state_out[sb+6u] = tau_pk;  state_out[sb+7u] = vel_pk;\n"
        "    }\n"
        "    if ((p.mask & 8u) != 0u) {\n"
        "        float sv = ok_b ? sig_cur : 0.0f;\n"
        "        float mv = ok_b ? mu_cur : 0.0f;\n"
        "        float pk = ok_b ? fabs(sig_cur) : 0.0f;\n"
        "        float sc = 0.0f, ss = 0.0f;\n"
        "        if (ok_b) ssq_add(sc, ss, sig_cur);\n"
        "        sv = simd_sum(sv); mv = simd_sum(mv); pk = simd_max(pk);\n"
        "        for (uint o = 16u; o > 0u; o >>= 1u) ssq_merge(sc, ss, simd_shuffle_down(sc, o), simd_shuffle_down(ss, o));\n"
        "        threadgroup float rt[2], ra[2], rsc[2], rss[2], rpk[2];\n"
        "        if (slid == 0u) { rt[sg]=sv; ra[sg]=mv; rsc[sg]=sc; rss[sg]=ss; rpk[sg]=pk; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float sc0 = rsc[0], ss0 = rss[0];\n"
        "            ssq_merge(sc0, ss0, rsc[1], rss[1]);\n"
        "            per_met[tgid * 5u + 0u] = rt[0] + rt[1];\n"
        "            per_met[tgid * 5u + 1u] = ra[0] + ra[1];\n"
        "            per_met[tgid * 5u + 2u] = sc0;\n"
        "            per_met[tgid * 5u + 3u] = ss0;\n"
        "            per_met[tgid * 5u + 4u] = max(rpk[0], rpk[1]);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- PILLAR 6: 5-Pass Fused R2C Radix-4 Spectral GIA & Viscoelastic SLE ----\n"
        "kernel void k_gia_val_oc(device const float *ice_in [[buffer(0)]],\n"
        "                         device const float *iscale_in [[buffer(1)]],\n"
        "                         device const float *oc_in [[buffer(2)]],\n"
        "                         device float4 *oc_part [[buffer(3)]],\n"
        "                         device GeoStat *st [[buffer(4)]],\n"
        "                         constant GeoGiaP &p [[buffer(5)]],\n"
        "                         uint tgid [[threadgroup_position_in_grid]],\n"
        "                         uint tid [[thread_index_in_threadgroup]],\n"
        "                         uint gsz [[threads_per_grid]]) {\n"
        "    const uint n = p.nx * p.ny;\n"
        "    const bool tv = (p.mask & 1u) != 0u;\n"
        "    const bool has_sc = (p.mask & 2u) != 0u;\n"
        "    const bool has_oc = (p.mask & 4u) != 0u;\n"
        "    const uint n_ice = tv ? (p.nt * n) : n;\n"
        "    uint fl = 0u;\n"
        "    float2 isum = float2(0.0f);\n"
        "    for (uint i = tgid * 256u + tid; i < n_ice; i += gsz) {\n"
        "        float iv = ice_in[i];\n"
        "        if (!isfinite(iv)) fl |= ST_NONFINITE;\n"
        "        else if (!tv && !has_sc) isum = df_add(isum, float2(iv, 0.0f));\n"
        "    }\n"
        "    if (has_sc) {\n"
        "        for (uint i = tgid * 256u + tid; i < p.nt; i += gsz) {\n"
        "            if (!isfinite(iscale_in[i])) fl |= ST_NONFINITE;\n"
        "        }\n"
        "    }\n"
        "    float2 ocs = float2(0.0f);\n"
        "    if (has_oc) {\n"
        "        for (uint i = tgid * 256u + tid; i < n; i += gsz) {\n"
        "            float m = oc_in[i];\n"
        "            if (!isfinite(m)) fl |= ST_NONFINITE;\n"
        "            else if (m < 0.0f || m > 1.0f) fl |= ST_RANGE;\n"
        "            else ocs = df_add(ocs, float2(m, 0.0f));\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) geo_set_st(st, fl);\n"
        "    threadgroup float4 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        ocs = df_add(ocs, float2(simd_shuffle_down(ocs.x, o), simd_shuffle_down(ocs.y, o)));\n"
        "        isum = df_add(isum, float2(simd_shuffle_down(isum.x, o), simd_shuffle_down(isum.y, o)));\n"
        "    }\n"
        "    if (slid == 0u) red[sg] = float4(ocs, isum);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float4 v = slid < 8u ? red[slid] : float4(0.0f);\n"
        "        float2 a = v.xy, b = v.zw;\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            a = df_add(a, float2(simd_shuffle_down(a.x, o), simd_shuffle_down(a.y, o)));\n"
        "            b = df_add(b, float2(simd_shuffle_down(b.x, o), simd_shuffle_down(b.y, o)));\n"
        "        }\n"
        "        if (slid == 0u) oc_part[tgid] = float4(a, b);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_gia_oc_fin(device const float4 *oc_part [[buffer(0)]],\n"
        "                         device GeoGiaRed *gred [[buffer(1)]],\n"
        "                         device GeoStat *st [[buffer(2)]],\n"
        "                         constant uint &n_blks [[buffer(3)]],\n"
        "                         uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(geo_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    float2 s = float2(0.0f), isum = float2(0.0f);\n"
        "    for (uint i = tid; i < n_blks; i += 32u) {\n"
        "        float4 v = oc_part[i];\n"
        "        s = df_add(s, v.xy);\n"
        "        isum = df_add(isum, v.zw);\n"
        "    }\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        s = df_add(s, float2(simd_shuffle_down(s.x, o), simd_shuffle_down(s.y, o)));\n"
        "        isum = df_add(isum, float2(simd_shuffle_down(isum.x, o), simd_shuffle_down(isum.y, o)));\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        gred->ocean_area = s;\n"
        "        gred->ice_sum = isum;\n"
        "        gred->oc_int = float2(0.0f);\n"
        "        gred->wtr_sum = float2(0.0f);\n"
        "        gred->c_eust = 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused Build-Load + R2C Half-Length Radix-4 Row-FFT -> half_cpx1[ny][nx/2 + 1]\n"
        "kernel void k_gia_fft_fwd_rows(device const float *ice_in [[buffer(0)]],\n"
        "                               device const float *iscale_in [[buffer(1)]],\n"
        "                               device const float *oc_in [[buffer(2)]],\n"
        "                               device const float *diff_in [[buffer(3)]],\n"
        "                               device const GeoGiaRed *gred [[buffer(4)]],\n"
        "                               device float2 *half_cpx1 [[buffer(5)]],\n"
        "                               device float2 *ice_part [[buffer(6)]],\n"
        "                               device GeoStat *st [[buffer(7)]],\n"
        "                               constant GeoGiaP &p [[buffer(8)]],\n"
        "                               constant uint &logM [[buffer(9)]],\n"
        "                               threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                               uint tgid [[threadgroup_position_in_grid]],\n"
        "                               uint tid [[thread_index_in_threadgroup]],\n"
        "                               uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint nx = p.nx, ny = p.ny;\n"
        "    if (tgid >= ny) return;\n"
        "    const uint M = nx >> 1u;\n"
        "    const uint row = tgid * nx;\n"
        "    const bool tv = (p.mask & 1u) != 0u;\n"
        "    const bool has_sc = (p.mask & 2u) != 0u;\n"
        "    const bool has_oc = (p.mask & 4u) != 0u;\n"
        "    const bool first_ever = (p.step == 0u && p.sle == 0u);\n"
        "    const uint ice_off = tv ? (p.step * (nx * ny)) : 0u;\n"
        "    const float isc = (!tv && has_sc) ? iscale_in[p.step] : 1.0f;\n"
        "    const float oa = gred->ocean_area.x + gred->ocean_area.y;\n"
        "    const bool use_rsl = (!first_ever && has_oc && oa > 0.0f);\n"
        "    const float cf = gred->c_eust;\n"
        "    const bool need_ice = (p.sle == 0u && (tv || has_sc));\n"
        "    const uint shiftM = 32u - logM;\n"
        "    float2 isum = float2(0.0f);\n"
        "    for (uint m = tid; m < M; m += tg_sz) {\n"
        "        uint i0 = row + (m << 1u);\n"
        "        uint i1 = i0 + 1u;\n"
        "        float iv0 = ice_in[ice_off + i0] * isc;\n"
        "        float iv1 = ice_in[ice_off + i1] * isc;\n"
        "        if (need_ice) isum = df_add(isum, float2(iv0 + iv1, 0.0f));\n"
        "        float l0 = p.rho_i * iv0, l1 = p.rho_i * iv1;\n"
        "        if (use_rsl) {\n"
        "            float oc0 = oc_in[i0], oc1 = oc_in[i1];\n"
        "            float r0 = oc0 * (diff_in[i0] + cf);\n"
        "            float r1 = oc1 * (diff_in[i1] + cf);\n"
        "            l0 += p.rho_w * (oc0 * r0);\n"
        "            l1 += p.rho_w * (oc1 * r1);\n"
        "        }\n"
        "        sm[reverse_bits(m) >> shiftM] = float2(l0, l1);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_1d_tg_exec(sm, M, logM, 0u, tid, tg_sz);\n"
        "    const uint out_row = tgid * (M + 1u);\n"
        "    if (tid == 0u) {\n"
        "        float2 z0 = sm[0];\n"
        "        half_cpx1[out_row + 0u] = float2(z0.x + z0.y, 0.0f);\n"
        "        half_cpx1[out_row + M] = float2(z0.x - z0.y, 0.0f);\n"
        "    }\n"
        "    const float ang_step = -GEO_TWO_PI / float(nx);\n"
        "    for (uint k = tid; k < M; k += tg_sz) {\n"
        "        if (k == 0u) continue;\n"
        "        float2 a = sm[k], b = sm[M - k];\n"
        "        float2 ev = 0.5f * float2(a.x + b.x, a.y - b.y);\n"
        "        float2 od = 0.5f * float2(a.y + b.y, b.x - a.x);\n"
        "        float wr;\n"
        "        float wi = sincos(ang_step * float(k), wr);\n"
        "        float2 wod = float2(od.x * wr - od.y * wi, od.x * wi + od.y * wr);\n"
        "        half_cpx1[out_row + k] = ev + wod;\n"
        "    }\n"
        "    if (need_ice) {\n"
        "        threadgroup float2 red[8];\n"
        "        uint slid = tid & 31u, sg = tid >> 5u, nsg = tg_sz >> 5u;\n"
        "        for (uint o = 16u; o > 0u; o >>= 1u) isum = df_add(isum, float2(simd_shuffle_down(isum.x, o), simd_shuffle_down(isum.y, o)));\n"
        "        if (slid == 0u) red[sg] = isum;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            float2 v = slid < nsg ? red[slid] : float2(0.0f);\n"
        "            for (uint o = 4u; o > 0u; o >>= 1u) v = df_add(v, float2(simd_shuffle_down(v.x, o), simd_shuffle_down(v.y, o)));\n"
        "            if (slid == 0u) ice_part[tgid] = v;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_gia_ice_fin(device const float2 *ice_part [[buffer(0)]],\n"
        "                          device GeoGiaRed *gred [[buffer(1)]],\n"
        "                          device GeoStat *st [[buffer(2)]],\n"
        "                          constant uint &n_blks [[buffer(3)]],\n"
        "                          uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    float2 s = float2(0.0f);\n"
        "    for (uint i = tid; i < n_blks; i += 256u) s = df_add(s, ice_part[i]);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) s = df_add(s, float2(simd_shuffle_down(s.x, o), simd_shuffle_down(s.y, o)));\n"
        "    threadgroup float2 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    if (slid == 0u) red[sg] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 v = slid < 8u ? red[slid] : float2(0.0f);\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) v = df_add(v, float2(simd_shuffle_down(v.x, o), simd_shuffle_down(v.y, o)));\n"
        "        if (slid == 0u) gred->ice_sum = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused Forward Col-FFT + On-the-Fly Normal-Mode Spectral Update + Inverse Col-IFFT (kx in 0..nx/2)\n"
        "kernel void k_gia_col_spec_ifft(device const float2 *half_cpx2 [[buffer(0)]],\n"
        "                                device float2 *full_cpx2 [[buffer(1)]],\n"
        "                                device float2 *m1 [[buffer(2)]],\n"
        "                                device float2 *m2 [[buffer(3)]],\n"
        "                                device float2 *horiz_cpx [[buffer(4)]],\n"
        "                                device GeoStat *st [[buffer(5)]],\n"
        "                                constant GeoGiaP &p [[buffer(6)]],\n"
        "                                constant uint &logNy [[buffer(7)]],\n"
        "                                threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                                uint tgid [[threadgroup_position_in_grid]],\n"
        "                                uint tid [[thread_index_in_threadgroup]],\n"
        "                                uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint nx = p.nx, ny = p.ny, M = nx >> 1u;\n"
        "    const uint kx = tgid;\n"
        "    if (kx > M) return;\n"
        "    const uint shiftY = 32u - logNy;\n"
        "    const uint col_off = kx * ny;\n"
        "    const bool use_dual = (ny <= 1024u);\n"
        "    const bool has_mirror = (kx > 0u && kx < M);\n"
        "    const uint mir_off = (nx - kx) * ny;\n"
        "    threadgroup float2 *sm_pos = sm;\n"
        "    threadgroup float2 *sm_neg = sm + ny;\n"
        "    for (uint y = tid; y < ny; y += tg_sz) {\n"
        "        sm_pos[reverse_bits(y) >> shiftY] = half_cpx2[col_off + y];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_1d_tg_exec(sm_pos, ny, logNy, 0u, tid, tg_sz);\n"
        "    const float kxf = float(kx) * p.dkx;\n"
        "    const float kx2 = kxf * kxf;\n"
        "    const float rmg = p.rho_m * p.grav;\n"
        "    const bool two_m = (p.mask & 8u) != 0u;\n"
        "    const bool unif_tau = (p.mask & 16u) != 0u;\n"
        "    const bool do_horiz = ((p.mask & (32u | 64u)) != 0u && p.commit_mode != 0u && p.step + 1u == p.nt);\n"
        "    for (uint ky = tid; ky < ny; ky += tg_sz) {\n"
        "        uint midx = col_off + ky;\n"
        "        float2 L = sm_pos[ky];\n"
        "        float2 ur = float2(0.0f), g = float2(0.0f);\n"
        "        float kmag = 0.0f;\n"
        "        int ky_i = (ky <= (ny >> 1u)) ? int(ky) : int(ky) - int(ny);\n"
        "        if (kx != 0u || ky != 0u) {\n"
        "            float kyf = float(ky_i) * p.dky;\n"
        "            float k2 = kx2 + kyf * kyf;\n"
        "            kmag = sqrt(k2);\n"
        "            float deff = rmg + (p.rig_d > 0.0f ? p.rig_d * (k2 * k2) : 0.0f);\n"
        "            if (!isfinite(deff) || deff <= 0.0f) { geo_set_st(st, ST_NONFINITE); deff = 1.0f; }\n"
        "            float g_deff = p.grav / deff;\n"
        "            float tau1 = unif_tau ? p.tau_c : ((2.0f * p.eta1 * kmag) / deff);\n"
        "            float x1 = tau1 > 0.0f ? (p.dt / tau1) : 100.0f;\n"
        "            float e1 = x1 > 80.0f ? 0.0f : exp(-x1);\n"
        "            float c1 = -p.w1 * g_deff * gpu_one_minus_exp_neg(x1);\n"
        "            float2 nw1 = m1[midx] * e1 + L * c1;\n"
        "            ur = L * (-p.h_el * g_deff) + nw1;\n"
        "            if (two_m) {\n"
        "                float tau2 = unif_tau ? p.tau_c : ((2.0f * p.eta2 * kmag) / deff);\n"
        "                float x2 = tau2 > 0.0f ? (p.dt / tau2) : 100.0f;\n"
        "                float e2 = x2 > 80.0f ? 0.0f : exp(-x2);\n"
        "                float c2 = -p.w2 * g_deff * gpu_one_minus_exp_neg(x2);\n"
        "                float2 nw2 = m2[midx] * e2 + L * c2;\n"
        "                ur += nw2;\n"
        "                if (p.commit_mode != 0u) m2[midx] = nw2;\n"
        "            }\n"
        "            if (p.commit_mode != 0u) m1[midx] = nw1;\n"
        "            g = (p.geoid_c / kmag) * (L + p.rho_m * ur);\n"
        "        }\n"
        "        uint ky2 = (ny - ky) & (ny - 1u);\n"
        "        if (do_horiz) {\n"
        "            if (kmag <= 0.0f) {\n"
        "                horiz_cpx[midx] = float2(0.0f);\n"
        "            } else {\n"
        "                float fx = (kx == M) ? 0.0f : (p.l_rat * (kxf / kmag));\n"
        "                float fy = (ky == (ny >> 1u)) ? 0.0f : (p.l_rat * ((float(ky_i) * p.dky) / kmag));\n"
        "                horiz_cpx[midx] = float2(-fy * ur.x - fx * ur.y, fx * ur.x - fy * ur.y);\n"
        "                if (has_mirror) {\n"
        "                    horiz_cpx[mir_off + ky2] = float2(-fx * ur.y + fy * ur.x, -fx * ur.x - fy * ur.y);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        sm_pos[ky] = float2(g.x - ur.y, g.y + ur.x);\n"
        "        if (has_mirror) {\n"
        "            float2 zn = float2(g.x + ur.y, -g.y + ur.x);\n"
        "            if (use_dual) sm_neg[ky2] = zn;\n"
        "            else full_cpx2[mir_off + ky2] = zn;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_1d_tg_bitrev(sm_pos, ny, logNy, tid, tg_sz);\n"
        "    fft_1d_tg_exec(sm_pos, ny, logNy, 1u, tid, tg_sz);\n"
        "    const float inv_ny = 1.0f / float(ny);\n"
        "    for (uint y = tid; y < ny; y += tg_sz) {\n"
        "        full_cpx2[col_off + y] = sm_pos[y] * inv_ny;\n"
        "    }\n"
        "    if (has_mirror) {\n"
        "        if (use_dual) {\n"
        "            fft_1d_tg_bitrev(sm_neg, ny, logNy, tid, tg_sz);\n"
        "            fft_1d_tg_exec(sm_neg, ny, logNy, 1u, tid, tg_sz);\n"
        "            for (uint y = tid; y < ny; y += tg_sz) {\n"
        "                full_cpx2[mir_off + y] = sm_neg[y] * inv_ny;\n"
        "            }\n"
        "        } else {\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint y = tid; y < ny; y += tg_sz) {\n"
        "                sm_pos[reverse_bits(y) >> shiftY] = full_cpx2[mir_off + y];\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            fft_1d_tg_exec(sm_pos, ny, logNy, 1u, tid, tg_sz);\n"
        "            for (uint y = tid; y < ny; y += tg_sz) {\n"
        "                full_cpx2[mir_off + y] = sm_pos[y] * inv_ny;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fused Inverse Row-IFFT + Unpack (diff on intermediate steps, geoid+uplift on final) + Ocean Integral\n"
        "kernel void k_gia_ifft_rows_unpack(device const float2 *full_cpx1 [[buffer(0)]],\n"
        "                                   device const float *oc_in [[buffer(1)]],\n"
        "                                   device float *geoid_out [[buffer(2)]],\n"
        "                                   device float *uplift_out [[buffer(3)]],\n"
        "                                   device float2 *oc_part [[buffer(4)]],\n"
        "                                   device GeoStat *st [[buffer(5)]],\n"
        "                                   constant GeoGiaP &p [[buffer(6)]],\n"
        "                                   constant uint &logNx [[buffer(7)]],\n"
        "                                   threadgroup float2 *sm [[threadgroup(0)]],\n"
        "                                   uint tgid [[threadgroup_position_in_grid]],\n"
        "                                   uint tid [[thread_index_in_threadgroup]],\n"
        "                                   uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint nx = p.nx, ny = p.ny;\n"
        "    if (tgid >= ny) return;\n"
        "    const uint row = tgid * nx;\n"
        "    const uint shiftX = 32u - logNx;\n"
        "    for (uint x = tid; x < nx; x += tg_sz) {\n"
        "        sm[reverse_bits(x) >> shiftX] = full_cpx1[row + x];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    fft_1d_tg_exec(sm, nx, logNx, 1u, tid, tg_sz);\n"
        "    const float inv_nx = 1.0f / float(nx);\n"
        "    const bool has_oc = (p.mask & 4u) != 0u;\n"
        "    const bool is_final = (p.commit_mode != 0u && p.step + 1u == p.nt);\n"
        "    float2 ocs = float2(0.0f);\n"
        "    uint bad = 0u;\n"
        "    for (uint x = tid; x < nx; x += tg_sz) {\n"
        "        float2 z = sm[x] * inv_nx;\n"
        "        if (!isfinite(z.x) || !isfinite(z.y)) bad = ST_NONFINITE;\n"
        "        float df = z.x - z.y;\n"
        "        if (is_final) {\n"
        "            geoid_out[row + x] = z.x;\n"
        "            uplift_out[row + x] = z.y;\n"
        "        } else {\n"
        "            geoid_out[row + x] = df;\n"
        "        }\n"
        "        if (has_oc) ocs = df_add(ocs, df_two_prod(oc_in[row + x], df));\n"
        "    }\n"
        "    if (bad != 0u) geo_set_st(st, bad);\n"
        "    if (!has_oc) return;\n"
        "    threadgroup float2 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u, nsg = tg_sz >> 5u;\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) ocs = df_add(ocs, float2(simd_shuffle_down(ocs.x, o), simd_shuffle_down(ocs.y, o)));\n"
        "    if (slid == 0u) red[sg] = ocs;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 v = slid < nsg ? red[slid] : float2(0.0f);\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) v = df_add(v, float2(simd_shuffle_down(v.x, o), simd_shuffle_down(v.y, o)));\n"
        "        if (slid == 0u) oc_part[tgid] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_gia_ceust_fin(device const float2 *oc_part [[buffer(0)]],\n"
        "                            device GeoGiaRed *gred [[buffer(1)]],\n"
        "                            device GeoStat *st [[buffer(2)]],\n"
        "                            constant GeoGiaP &p [[buffer(3)]],\n"
        "                            constant uint &n_blks [[buffer(4)]],\n"
        "                            uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    float2 s = float2(0.0f);\n"
        "    for (uint i = tid; i < n_blks; i += 256u) s = df_add(s, oc_part[i]);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) s = df_add(s, float2(simd_shuffle_down(s.x, o), simd_shuffle_down(s.y, o)));\n"
        "    threadgroup float2 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    if (slid == 0u) red[sg] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 v = slid < 8u ? red[slid] : float2(0.0f);\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) v = df_add(v, float2(simd_shuffle_down(v.x, o), simd_shuffle_down(v.y, o)));\n"
        "        if (slid == 0u) {\n"
        "            gred->oc_int = v;\n"
        "            float oa = gred->ocean_area.x + gred->ocean_area.y;\n"
        "            if ((p.mask & 4u) != 0u && oa > 0.0f) {\n"
        "                float isum = gred->ice_sum.x + gred->ice_sum.y;\n"
        "                float oint = v.x + v.y;\n"
        "                gred->c_eust = -((p.rho_i / p.rho_w) * isum + oint) / oa;\n"
        "            } else {\n"
        "                gred->c_eust = 0.0f;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_gia_sle_upd(device const float *oc_in [[buffer(0)]],\n"
        "                          device const float *geoid_out [[buffer(1)]],\n"
        "                          device const float *uplift_out [[buffer(2)]],\n"
        "                          device float *rsl_out [[buffer(3)]],\n"
        "                          device const GeoGiaRed *gred [[buffer(4)]],\n"
        "                          device float2 *wtr_part [[buffer(5)]],\n"
        "                          device GeoStat *st [[buffer(6)]],\n"
        "                          constant GeoGiaP &p [[buffer(7)]],\n"
        "                          uint tgid [[threadgroup_position_in_grid]],\n"
        "                          uint tid [[thread_index_in_threadgroup]],\n"
        "                          uint gsz [[threads_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint n = p.nx * p.ny;\n"
        "    const bool has_oc = (p.mask & 4u) != 0u;\n"
        "    const float oa = gred->ocean_area.x + gred->ocean_area.y;\n"
        "    const float cf = gred->c_eust;\n"
        "    const bool do_wtr = (p.commit_mode != 0u && p.step + 1u == p.nt);\n"
        "    float2 ws = float2(0.0f);\n"
        "    for (uint i = tgid * 256u + tid; i < n; i += gsz) {\n"
        "        float s = 0.0f;\n"
        "        if (has_oc && oa > 0.0f) s = oc_in[i] * ((geoid_out[i] - uplift_out[i]) + cf);\n"
        "        rsl_out[i] = s;\n"
        "        if (do_wtr) ws = df_add(ws, float2(s, 0.0f));\n"
        "    }\n"
        "    if (!do_wtr) return;\n"
        "    threadgroup float2 red[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) ws = df_add(ws, float2(simd_shuffle_down(ws.x, o), simd_shuffle_down(ws.y, o)));\n"
        "    if (slid == 0u) red[sg] = ws;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float2 v = slid < 8u ? red[slid] : float2(0.0f);\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) v = df_add(v, float2(simd_shuffle_down(v.x, o), simd_shuffle_down(v.y, o)));\n"
        "        if (slid == 0u) wtr_part[tgid] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_gia_horiz_unpack(device const float2 *hcpx [[buffer(0)]],\n"
        "                               device float *hu_out [[buffer(1)]],\n"
        "                               device float *hv_out [[buffer(2)]],\n"
        "                               device GeoStat *st [[buffer(3)]],\n"
        "                               constant GeoGiaP &p [[buffer(4)]],\n"
        "                               uint gid [[thread_position_in_grid]]) {\n"
        "    if (geo_has_err(st)) return;\n"
        "    if (gid < p.nx * p.ny) {\n"
        "        float2 v = hcpx[gid];\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) geo_set_st(st, ST_NONFINITE);\n"
        "        if ((p.mask & 32u) != 0u) hu_out[gid] = v.x;\n"
        "        if ((p.mask & 64u) != 0u) hv_out[gid] = v.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_gia_red_part(device const float *uplift_out [[buffer(0)]],\n"
        "                           device const float *geoid_out [[buffer(1)]],\n"
        "                           device const float *rsl_out [[buffer(2)]],\n"
        "                           device float *red_part [[buffer(3)]],\n"
        "                           device GeoStat *st [[buffer(4)]],\n"
        "                           constant GeoGiaP &p [[buffer(5)]],\n"
        "                           uint tgid [[threadgroup_position_in_grid]],\n"
        "                           uint tid [[thread_index_in_threadgroup]],\n"
        "                           uint gsz [[threads_per_grid]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = geo_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const uint n = p.nx * p.ny;\n"
        "    const bool do_red = (p.mask & (128u | 256u)) != 0u;\n"
        "    float umin = FLT_MAX, umax = -FLT_MAX, upk = 0.0f, usc = 0.0f, uss = 0.0f, gsc = 0.0f, gss = 0.0f;\n"
        "    uint bad = 0u;\n"
        "    for (uint i = tgid * 256u + tid; i < n; i += gsz) {\n"
        "        float uv = uplift_out[i], gv = geoid_out[i], rv = rsl_out[i];\n"
        "        if (!isfinite(uv) || !isfinite(gv) || !isfinite(rv)) { bad = ST_NONFINITE; continue; }\n"
        "        if (do_red) {\n"
        "            if (uv < umin) umin = uv;\n"
        "            if (uv > umax) umax = uv;\n"
        "            float au = fabs(uv); if (au > upk) upk = au;\n"
        "            ssq_add(usc, uss, uv);\n"
        "            ssq_add(gsc, gss, gv);\n"
        "        }\n"
        "    }\n"
        "    if (bad != 0u) geo_set_st(st, bad);\n"
        "    if (!do_red) return;\n"
        "    threadgroup float r_mn[8], r_mx[8], r_pk[8], r_us[8], r_u2[8], r_gs[8], r_g2[8];\n"
        "    uint slid = tid & 31u, sg = tid >> 5u;\n"
        "    umin = simd_min(umin); umax = simd_max(umax); upk = simd_max(upk);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        ssq_merge(usc, uss, simd_shuffle_down(usc, o), simd_shuffle_down(uss, o));\n"
        "        ssq_merge(gsc, gss, simd_shuffle_down(gsc, o), simd_shuffle_down(gss, o));\n"
        "    }\n"
        "    if (slid == 0u) { r_mn[sg]=umin; r_mx[sg]=umax; r_pk[sg]=upk; r_us[sg]=usc; r_u2[sg]=uss; r_gs[sg]=gsc; r_g2[sg]=gss; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float mn = slid < 8u ? r_mn[slid] : FLT_MAX, mx = slid < 8u ? r_mx[slid] : -FLT_MAX;\n"
        "        float pk = slid < 8u ? r_pk[slid] : 0.0f;\n"
        "        float u1 = slid < 8u ? r_us[slid] : 0.0f, u2 = slid < 8u ? r_u2[slid] : 0.0f;\n"
        "        float g1 = slid < 8u ? r_gs[slid] : 0.0f, g2 = slid < 8u ? r_g2[slid] : 0.0f;\n"
        "        mn = simd_min(mn); mx = simd_max(mx); pk = simd_max(pk);\n"
        "        for (uint o = 4u; o > 0u; o >>= 1u) {\n"
        "            ssq_merge(u1, u2, simd_shuffle_down(u1, o), simd_shuffle_down(u2, o));\n"
        "            ssq_merge(g1, g2, simd_shuffle_down(g1, o), simd_shuffle_down(g2, o));\n"
        "        }\n"
        "        if (slid == 0u) {\n"
        "            uint b = tgid * 8u;\n"
        "            red_part[b+0u]=mn; red_part[b+1u]=mx; red_part[b+2u]=pk;\n"
        "            red_part[b+3u]=u1; red_part[b+4u]=u2; red_part[b+5u]=g1;\n"
        "            red_part[b+6u]=g2; red_part[b+7u]=0.0f;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_gia_red_fin(device const float *red_part [[buffer(0)]],\n"
        "                          device const float2 *wtr_part [[buffer(1)]],\n"
        "                          device const GeoGiaRed *gred [[buffer(2)]],\n"
        "                          device float *sum_out [[buffer(3)]],\n"
        "                          device GeoStat *st [[buffer(4)]],\n"
        "                          constant GeoGiaP &p [[buffer(5)]],\n"
        "                          constant uint &n_blks [[buffer(6)]],\n"
        "                          uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (simd_broadcast(geo_has_err(st) ? 1u : 0u, 0) != 0u) return;\n"
        "    float mn = FLT_MAX, mx = -FLT_MAX, pk = 0.0f, u1 = 0.0f, u2 = 0.0f, g1 = 0.0f, g2 = 0.0f;\n"
        "    float2 ws = float2(0.0f);\n"
        "    for (uint i = tid; i < n_blks; i += 32u) {\n"
        "        uint b = i * 8u;\n"
        "        if (red_part[b+0u] < mn) mn = red_part[b+0u];\n"
        "        if (red_part[b+1u] > mx) mx = red_part[b+1u];\n"
        "        if (red_part[b+2u] > pk) pk = red_part[b+2u];\n"
        "        ssq_merge(u1, u2, red_part[b+3u], red_part[b+4u]);\n"
        "        ssq_merge(g1, g2, red_part[b+5u], red_part[b+6u]);\n"
        "        ws = df_add(ws, wtr_part[i]);\n"
        "    }\n"
        "    mn = simd_min(mn); mx = simd_max(mx); pk = simd_max(pk);\n"
        "    for (uint o = 16u; o > 0u; o >>= 1u) {\n"
        "        ssq_merge(u1, u2, simd_shuffle_down(u1, o), simd_shuffle_down(u2, o));\n"
        "        ssq_merge(g1, g2, simd_shuffle_down(g1, o), simd_shuffle_down(g2, o));\n"
        "        ws = df_add(ws, float2(simd_shuffle_down(ws.x, o), simd_shuffle_down(ws.y, o)));\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float fn = float(p.nx * p.ny);\n"
        "        float cell_a = (p.lx / float(p.nx)) * (p.ly / float(p.ny));\n"
        "        float oa = gred->ocean_area.x + gred->ocean_area.y;\n"
        "        float ice_m = p.rho_i * (gred->ice_sum.x + gred->ice_sum.y) * cell_a;\n"
        "        float wtr_m = p.rho_w * (ws.x + ws.y) * cell_a;\n"
        "        float m_err = ((p.mask & 4u) != 0u && oa > 0.0f) ? fabs(ice_m + wtr_m) / (fabs(ice_m) + 1.0e-12f) : 0.0f;\n"
        "        st->total_val = ice_m + wtr_m;\n"
        "        st->aux_val = m_err;\n"
        "        st->ssq_sc = u1;\n"
        "        st->ssq_ss = u2;\n"
        "        st->peak_val = pk;\n"
        "        atomic_store_explicit(&st->max_iters, p.nt, memory_order_relaxed);\n"
        "        if ((p.mask & 128u) != 0u) {\n"
        "            float grms = g1 > 0.0f ? g1 * sqrt(g2 / fn) : 0.0f;\n"
        "            if (!isfinite(mn) || !isfinite(mx) || !isfinite(grms) || !isfinite(gred->c_eust) || !isfinite(ice_m) || !isfinite(wtr_m) || !isfinite(m_err)) {\n"
        "                geo_set_st(st, ST_NONFINITE);\n"
        "            }\n"
        "            sum_out[0] = mn; sum_out[1] = mx;\n"
        "            sum_out[2] = grms;\n"
        "            sum_out[3] = gred->c_eust;\n"
        "            sum_out[4] = ice_m; sum_out[5] = wtr_m;\n"
        "            sum_out[6] = m_err; sum_out[7] = oa / fn;\n"
        "        }\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Device-Keyed Runtime-Compiled Metal PSO Cache (MTLMathModeSafe)
// ---------------------------------------------------------------------------

typedef enum geo_pso_id {
    PSO_ZERO_U32 = 0,
    PSO_VAL_FINITE_1D,
    PSO_WRITE_SUMMARY,
    PSO_REDUCE_BATCH_MET,
    PSO_COPY_F32,
    PSO_FFT_ROWS_C32,
    PSO_CPX_TRANSPOSE,
    PSO_F32_TRANSPOSE,
    // Pillar 1: Stokes
    PSO_STOKES_VAL_INIT,
    PSO_STOKES2D_FACES,
    PSO_STOKES2D_ETA_COARSEN,
    PSO_STOKES2D_EV,
    PSO_STOKES2D_DIAGS,
    PSO_STOKES2D_INVS,
    PSO_STOKES2D_MOM,
    PSO_STOKES2D_P,
    PSO_STOKES2D_COARSE_TG,
    PSO_STOKES2D_RESTRICT,
    PSO_STOKES2D_PROLONG,
    PSO_STOKES3D_PRE,
    PSO_STOKES3D_INVS,
    PSO_STOKES3D_MOM,
    PSO_STOKES3D_P,
    PSO_STOKES_PMEAN_PART,
    PSO_STOKES_PMEAN_FIN,
    PSO_STOKES_PSUB_AND_FIN,
    PSO_STOKES_RED_FIN,
    PSO_STOKES_MOMRES_PART,
    PSO_STOKES_MOMRES_FIN,
    PSO_STOKES_THERMAL_STEP,
    // Pillar 2: Okada
    PSO_OKADA_PREP_FAULTS,
    PSO_OKADA_EVAL,
    // Pillar 3: Flexure
    PSO_FLEX_VAL,
    PSO_FLEX_QSCALE_FIN,
    PSO_FLEX_SPEC_PREP,
    PSO_FLEX_SPEC_DIV,
    PSO_FLEX_SPEC_EXTRACT,
    PSO_FLEX_PCG_INIT,
    PSO_FLEX_INIT_FIN,
    PSO_FLEX_BIHARM_DOT,
    PSO_FLEX_ALPHA_FIN,
    PSO_FLEX_AXPY_DOT,
    PSO_FLEX_BETA_FIN,
    PSO_FLEX_P_UPD,
    PSO_FLEX_UNSCALE_W,
    PSO_FLEX_POST_PART,
    PSO_FLEX_POST_FIN,
    // Pillar 4: Subduction
    PSO_SUB_INIT,
    PSO_SUB_ADI_PCR,
    PSO_SUB_HF_GEO,
    PSO_SUB_RED_PART,
    PSO_SUB_RED_FIN,
    // Pillar 5: Viscoelastic + R&S
    PSO_VISCO_EVAL,
    // Pillar 6: GIA
    PSO_GIA_VAL_OC,
    PSO_GIA_OC_FIN,
    PSO_GIA_FFT_FWD_ROWS,
    PSO_GIA_ICE_FIN,
    PSO_GIA_COL_SPEC_IFFT,
    PSO_GIA_IFFT_ROWS_UNPACK,
    PSO_GIA_CEUST_FIN,
    PSO_GIA_SLE_UPD,
    PSO_GIA_HORIZ_UNPACK,
    PSO_GIA_RED_PART,
    PSO_GIA_RED_FIN,
    PSO_COUNT
} geo_pso_id;

static const char *const k_pso_names[PSO_COUNT] = {
    "k_zero_u32",
    "k_val_finite_1d",
    "k_write_summary",
    "k_reduce_batch_met",
    "k_copy_f32",
    "k_fft_rows_c32",
    "k_cpx_transpose",
    "k_f32_transpose",
    "k_stokes_val_init",
    "k_stokes2d_faces",
    "k_stokes2d_eta_coarsen",
    "k_stokes2d_ev",
    "k_stokes2d_diags",
    "k_stokes2d_invs",
    "k_stokes2d_mom",
    "k_stokes2d_p",
    "k_stokes2d_coarse_tg",
    "k_stokes2d_restrict",
    "k_stokes2d_prolong",
    "k_stokes3d_pre",
    "k_stokes3d_invs",
    "k_stokes3d_mom",
    "k_stokes3d_p",
    "k_stokes_pmean_part",
    "k_stokes_pmean_fin",
    "k_stokes_psub_and_fin",
    "k_stokes_red_fin",
    "k_stokes_momres_part",
    "k_stokes_momres_fin",
    "k_stokes_thermal_step",
    "k_okada_prep_faults",
    "k_okada_eval",
    "k_flex_val",
    "k_flex_qscale_fin",
    "k_flex_spec_prep",
    "k_flex_spec_div",
    "k_flex_spec_extract",
    "k_flex_pcg_init",
    "k_flex_init_fin",
    "k_flex_biharm_dot",
    "k_flex_alpha_fin",
    "k_flex_axpy_dot",
    "k_flex_beta_fin",
    "k_flex_p_upd",
    "k_flex_unscale_w",
    "k_flex_post_part",
    "k_flex_post_fin",
    "k_sub_init",
    "k_sub_adi_pcr",
    "k_sub_hf_geo",
    "k_sub_red_part",
    "k_sub_red_fin",
    "k_visco_eval",
    "k_gia_val_oc",
    "k_gia_oc_fin",
    "k_gia_fft_fwd_rows",
    "k_gia_ice_fin",
    "k_gia_col_spec_ifft",
    "k_gia_ifft_rows_unpack",
    "k_gia_ceust_fin",
    "k_gia_sle_upd",
    "k_gia_horiz_unpack",
    "k_gia_red_part",
    "k_gia_red_fin",
};

@interface BmGeoPsoCache : NSObject {
@public
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[PSO_COUNT];
}
@end
@implementation BmGeoPsoCache
@end

static pthread_mutex_t g_geo_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray<BmGeoPsoCache *> *g_geo_caches = nil;

static BmGeoPsoCache *geo_get_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_geo_cache_mu);
    if (g_geo_caches == nil) g_geo_caches = [NSMutableArray new];
    for (BmGeoPsoCache *c in g_geo_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_geo_cache_mu);
            return c;
        }
    }
    pthread_mutex_unlock(&g_geo_cache_mu);

    @autoreleasepool {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSString *src = [geodyn_metal_source_part1()
            stringByAppendingString:geodyn_metal_source_part2()];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                               options:opts
                                                 error:&err];
        if (lib == nil) {
            set_msg(msg, msz,
                    err ? err.localizedDescription.UTF8String
                        : "Metal shader compilation failed");
            return nil;
        }
        BmGeoPsoCache *nc = [BmGeoPsoCache new];
        nc->dev = dev;
        nc->lib = lib;
        for (int i = 0; i < PSO_COUNT; i++) {
            NSString *fn_name = [NSString stringWithUTF8String:k_pso_names[i]];
            id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
            if (fn == nil) {
                set_msg(msg, msz, "Missing Metal kernel function");
                return nil;
            }
            NSError *perr = nil;
            id<MTLComputePipelineState> ps =
                [dev newComputePipelineStateWithFunction:fn error:&perr];
            if (ps == nil) {
                set_msg(msg, msz,
                        perr ? perr.localizedDescription.UTF8String
                             : "Metal PSO creation failed");
                return nil;
            }
            nc->pso[i] = ps;
        }
        pthread_mutex_lock(&g_geo_cache_mu);
        for (BmGeoPsoCache *c in g_geo_caches) {
            if (c->dev == dev) {
                pthread_mutex_unlock(&g_geo_cache_mu);
                return c;
            }
        }
        [g_geo_caches addObject:nc];
        pthread_mutex_unlock(&g_geo_cache_mu);
        return nc;
    }
}

static inline int pso_fits_sg32(id<MTLComputePipelineState> ps,
                                NSUInteger req_tg)
{
    if (ps == nil) return 0;
    if (ps.threadExecutionWidth != 32u) return 0;
    if (ps.maxTotalThreadsPerThreadgroup < req_tg) return 0;
    return 1;
}

static inline uint32_t red_blocks(uint32_t n)
{
    uint32_t b = div_up(n, 256u);
    return b > 256u ? 256u : (b == 0u ? 1u : b);
}

static inline uint32_t geo_log2_pow2(uint32_t n)
{
    uint32_t l = 0u;
    while ((1u << l) < n) l++;
    return l;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

#define GEO_SCRATCH_BUFS 24u

@interface BmGeoScratchSlot : NSObject {
@public
    id<MTLSharedEvent> ev;
    uint64_t ev_val;
    id<MTLBuffer> st_buf;
    id<MTLBuffer> bufs[GEO_SCRATCH_BUFS];
    size_t caps[GEO_SCRATCH_BUFS];
}
@end
@implementation BmGeoScratchSlot
@end

static inline int wait_shared_event(id<MTLSharedEvent> ev, uint64_t target)
{
    if (ev.signaledValue >= target) return 1;
    uint64_t t0 = bm_cpu_now_ns();
    uint32_t spins = 0u;
    while (ev.signaledValue < target) {
        if (++spins < 4096u) {
            __asm__ volatile("yield");
        } else {
            if (bm_cpu_now_ns() - t0 > GEO_GPU_SPIN_TIMEOUT_NS) return 0;
            struct timespec ts = {0, 10000};
            nanosleep(&ts, NULL);
        }
    }
    return 1;
}

static BmGeoScratchSlot *pool_acquire(id<MTLDevice> dev,
                                      NSMutableArray<BmGeoScratchSlot *> *pool,
                                      pthread_mutex_t *mu)
{
    pthread_mutex_lock(mu);
    for (NSUInteger i = 0; i < pool.count; i++) {
        BmGeoScratchSlot *s = pool[i];
        if (s->ev.signaledValue >= s->ev_val) {
            [pool removeObjectAtIndex:i];
            pthread_mutex_unlock(mu);
            return s;
        }
    }
    pthread_mutex_unlock(mu);

    BmGeoScratchSlot *ns = [BmGeoScratchSlot new];
    ns->ev = [dev newSharedEvent];
    if (ns->ev == nil) return nil;
    ns->ev_val = 0ull;
    ns->st_buf = [dev newBufferWithLength:sizeof(GeoStatHost)
                                  options:MTLResourceStorageModeShared];
    if (ns->st_buf == nil) return nil;
    return ns;
}

static void pool_release(BmGeoScratchSlot *slot,
                         NSMutableArray<BmGeoScratchSlot *> *pool,
                         pthread_mutex_t *mu)
{
    if (slot == nil) return;
    pthread_mutex_lock(mu);
    if (pool.count < GEO_POOL_KEEP) {
        [pool addObject:slot];
    }
    pthread_mutex_unlock(mu);
}

static bm_status sc_prepare(id<MTLDevice> dev, BmGeoScratchSlot *slot,
                            const size_t *needs, uint32_t count)
{
    if (count > GEO_SCRATCH_BUFS) return BM_ERR_ARG;
    size_t total = sizeof(GeoStatHost);
    for (uint32_t i = 0u; i < count; i++) {
        if (needs[i] > (size_t)UINT32_MAX) return BM_ERR_MEMORY;
        if (needs[i] > GEO_SCRATCH_MAX_TOTAL - total) return BM_ERR_MEMORY;
        total += needs[i];
    }
    for (uint32_t i = 0u; i < count; i++) {
        size_t req = needs[i];
        if (req == 0u) continue;
        if (slot->bufs[i] == nil || slot->caps[i] < req) {
            size_t alloc_sz = (req + 255u) & ~(size_t)255u;
            if (alloc_sz > (size_t)UINT32_MAX) alloc_sz = req;
            id<MTLBuffer> nb =
                [dev newBufferWithLength:alloc_sz
                                 options:MTLResourceStorageModePrivate];
            if (nb == nil) return BM_ERR_MEMORY;
            slot->bufs[i] = nb;
            slot->caps[i] = alloc_sz;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Adaptive Shape-Keyed HETERO Calibration (Okada & Viscoelastic)
// ---------------------------------------------------------------------------

#define GEO_HETERO_SLOTS 32u

typedef struct geo_hetero_entry {
    uint64_t key;
    uint32_t used;
    uint32_t calls;
    uint32_t tick;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_oh_ns;
    int alone_mode; // 0 = split, 1 = gpu_alone, 2 = cpu_alone
} geo_hetero_entry;

struct bm_gpu_geodyn {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    BmGeoPsoCache *cache;
    bm_geodyn_mode mode;
    pthread_mutex_t mu;
    NSMutableArray<BmGeoScratchSlot *> *pool;
    float split_override; // 0.0f = adaptive, (0, 1) = fixed
    geo_hetero_entry htab[GEO_HETERO_SLOTS];
    uint32_t hnext;
};

static pthread_mutex_t g_geodyn_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static BmGeoPsoCache *lazy_cache_build(bm_gpu_geodyn *c, char *msg, size_t msg_sz)
{
    if (c == nil) return nil;
    void *raw = __atomic_load_n((void **)(void *)&c->cache, __ATOMIC_ACQUIRE);
    BmGeoPsoCache *have = (__bridge BmGeoPsoCache *)raw;
    if (have != nil) return have;
    pthread_mutex_lock(&g_geodyn_build_lock);
    if (c->cache == nil) {
        BmGeoPsoCache *built = geo_get_cache(c->dev, msg, msg_sz);
        if (built != nil) {
            __atomic_store_n((void **)(void *)&c->cache, (__bridge void *)built,
                             __ATOMIC_RELEASE);
        }
    }
    BmGeoPsoCache *out = (__bridge BmGeoPsoCache *)__atomic_load_n((void **)(void *)&c->cache,
                                                   __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_geodyn_build_lock);
    return out;
}

static BmGeoPsoCache *lazy_cache_get(const bm_gpu_geodyn *ctx_in)
{
    return lazy_cache_build((bm_gpu_geodyn *)ctx_in, nil, 0u);
}

static inline uint64_t geo_hetero_key(uint32_t pillar, uint32_t a, uint32_t b,
                                      uint32_t c)
{
    uint64_t k = ((uint64_t)pillar << 56) ^ ((uint64_t)a << 32) ^
                 ((uint64_t)b << 12) ^ (uint64_t)c;
    return k == 0ull ? 1ull : k;
}

static geo_hetero_entry *hetero_find_locked(bm_gpu_geodyn *ctx, uint64_t key)
{
    for (uint32_t i = 0u; i < GEO_HETERO_SLOTS; i++) {
        if (ctx->htab[i].used && ctx->htab[i].key == key) return &ctx->htab[i];
    }
    for (uint32_t i = 0u; i < GEO_HETERO_SLOTS; i++) {
        if (!ctx->htab[i].used) {
            memset(&ctx->htab[i], 0, sizeof ctx->htab[i]);
            ctx->htab[i].used = 1u;
            ctx->htab[i].key = key;
            ctx->htab[i].gpu_frac = 0.78;
            return &ctx->htab[i];
        }
    }
    uint32_t slot = ctx->hnext++ % GEO_HETERO_SLOTS;
    memset(&ctx->htab[slot], 0, sizeof ctx->htab[slot]);
    ctx->htab[slot].used = 1u;
    ctx->htab[slot].key = key;
    ctx->htab[slot].gpu_frac = 0.78;
    return &ctx->htab[slot];
}

// Returns frac in (0, 1) for split, 1.0 for GPU-only, 0.0 for CPU-only.
static double hetero_choose_frac(bm_gpu_geodyn *ctx, uint64_t key,
                                 int *probe_kind_out)
{
    pthread_mutex_lock(&ctx->mu);
    float ov = ctx->split_override;
    if (ov > 0.0f && ov < 1.0f) {
        pthread_mutex_unlock(&ctx->mu);
        *probe_kind_out = 0;
        return (double)ov;
    }
    geo_hetero_entry *e = hetero_find_locked(ctx, key);
    uint32_t call = e->calls++;
    double frac = e->gpu_frac;
    int probe = 0;
    if (call == 0u) {
        // Call 0: balanced initial split to measure both GPU and CPU rates
        frac = 0.75;
        probe = 0;
    } else if (call == 1u) {
        // Call 1: refined split
        frac = e->gpu_frac;
        probe = 0;
    } else if (call == 2u) {
        // Call 2: GPU-alone probe when GPU does >= 50% (captures GPU overhead & warm clock)
        if (e->gpu_frac >= 0.50) {
            frac = 1.0;
            probe = 1;
        } else {
            frac = 0.0;
            probe = 2;
        }
    } else if (call == 3u) {
        // Rate-gated CPU-alone probe only if CPU is competitive
        if (e->gpu_rate > 0.0 && e->cpu_rate >= 0.35 * e->gpu_rate &&
            e->gpu_frac < 0.70) {
            frac = 0.0;
            probe = 2;
        } else {
            frac = e->alone_mode == 1 ? 1.0 : e->gpu_frac;
            probe = 0;
        }
    } else {
        uint32_t tk = ++e->tick;
        if (tk % GEO_HETERO_WINDOW == 0u) {
            // Periodic 64-call recalibration split
            frac = e->gpu_frac;
            if (frac < GEO_HETERO_MIN_FRAC) frac = GEO_HETERO_MIN_FRAC;
            if (frac > GEO_HETERO_MAX_FRAC) frac = GEO_HETERO_MAX_FRAC;
            probe = 0;
        } else if (tk % GEO_HETERO_WINDOW == GEO_HETERO_ALONE_TICK &&
                   e->gpu_frac >= 0.85) {
            frac = 1.0;
            probe = 1;
        } else if (e->alone_mode == 1) {
            frac = 1.0;
        } else if (e->alone_mode == 2) {
            frac = 0.0;
        } else {
            frac = e->gpu_frac;
        }
    }
    pthread_mutex_unlock(&ctx->mu);
    *probe_kind_out = probe;
    return frac;
}

static void hetero_record(bm_gpu_geodyn *ctx, uint64_t key, int probe_kind,
                          uint32_t g_items, uint64_t g_ns, uint32_t c_items,
                          uint64_t c_ns, int gpu_already_done)
{
    pthread_mutex_lock(&ctx->mu);
    if (ctx->split_override > 0.0f && ctx->split_override < 1.0f) {
        pthread_mutex_unlock(&ctx->mu);
        return;
    }
    geo_hetero_entry *e = hetero_find_locked(ctx, key);
    if (g_items > 0u && g_ns > 0ull) {
        double r = (double)g_items / (double)g_ns;
        if (gpu_already_done && c_items > 0u) {
            // GPU finished before CPU: r is only a lower bound on true gpu_rate!
            if (e->gpu_rate <= 0.0 || r * 1.35 > e->gpu_rate) {
                e->gpu_rate = r * 1.35;
            }
        } else if (e->gpu_rate <= 0.0 || probe_kind == 1 || e->calls <= 2u ||
                   r > e->gpu_rate * GEO_HETERO_SNAP_RATIO ||
                   e->gpu_rate > r * GEO_HETERO_SNAP_RATIO) {
            e->gpu_rate = r;
        } else {
            e->gpu_rate = GEO_HETERO_RATE_ALPHA * r +
                          (1.0 - GEO_HETERO_RATE_ALPHA) * e->gpu_rate;
        }
    }
    if (c_items > 0u && c_ns > 0ull) {
        double r = (double)c_items / (double)c_ns;
        if (e->cpu_rate <= 0.0 || e->calls <= 2u ||
            r > e->cpu_rate * GEO_HETERO_SNAP_RATIO ||
            e->cpu_rate > r * GEO_HETERO_SNAP_RATIO) {
            e->cpu_rate = r;
        } else {
            e->cpu_rate = GEO_HETERO_RATE_ALPHA * r +
                          (1.0 - GEO_HETERO_RATE_ALPHA) * e->cpu_rate;
        }
    }
    if (e->gpu_rate > 0.0 && e->cpu_rate > 0.0) {
        double opt = e->gpu_rate / (e->gpu_rate + e->cpu_rate);
        if (opt < GEO_HETERO_MIN_FRAC) opt = GEO_HETERO_MIN_FRAC;
        if (opt > GEO_HETERO_MAX_FRAC) opt = GEO_HETERO_MAX_FRAC;
        if (fabs(opt - e->gpu_frac) > GEO_HETERO_HYSTERESIS) {
            e->gpu_frac = opt;
        }
        uint32_t tot = g_items + c_items;
        double t_gpu_only = (double)tot / e->gpu_rate;
        double t_cpu_only = (double)tot / e->cpu_rate;
        double t_split = (double)tot / (e->gpu_rate + e->cpu_rate);
        if (t_gpu_only <= t_split * 1.015 && e->gpu_frac > 0.94) {
            e->alone_mode = 1;
        } else if (t_cpu_only <= t_split * 1.015 && e->gpu_frac < 0.12) {
            e->alone_mode = 2;
        } else {
            e->alone_mode = 0;
        }
    }
    pthread_mutex_unlock(&ctx->mu);
}

// ---------------------------------------------------------------------------
// Context Lifecycle
// ---------------------------------------------------------------------------

bm_status bm_gpu_geodyn_create(void *device, void *queue, bm_geodyn_mode mode,
                               bm_gpu_geodyn **out, char *message,
                               size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "Invalid bm_geodyn_mode");
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        id<MTLDevice> dev =
            device ? (__bridge id<MTLDevice>)device : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "No Metal device available");
            return BM_ERR_METAL;
        }
        id<MTLCommandQueue> q = queue ? (__bridge id<MTLCommandQueue>)queue
                                      : [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "Failed to create Metal command queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size, "Metal queue device mismatch");
            return BM_ERR_ARG;
        }

        bm_gpu_geodyn *ctx = (bm_gpu_geodyn *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "Out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->dev = dev;
        ctx->queue = q;
        ctx->mode = mode;
        pthread_mutex_init(&ctx->mu, NULL);
        ctx->pool = [NSMutableArray new];
        ctx->split_override = 0.0f;
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_GEODYN_CPU && mode != BM_GEODYN_AUTO &&
        lazy_cache_build(ctx, message, message_size) == nil) {
        bm_gpu_geodyn_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        set_msg(message, message_size, "ok");
        return BM_OK;
    }
}

void bm_gpu_geodyn_free(bm_gpu_geodyn *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->mu);
        for (BmGeoScratchSlot *s in ctx->pool) {
            wait_shared_event(s->ev, s->ev_val);
        }
        [ctx->pool removeAllObjects];
        ctx->pool = nil;
        pthread_mutex_unlock(&ctx->mu);
        pthread_mutex_destroy(&ctx->mu);
        // The cache is owned by the device-keyed table, not by this
        // context, so clearing the field must not release it.
        __atomic_store_n((void **)(void *)&ctx->cache, NULL, __ATOMIC_RELEASE);
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_geodyn_set_split(bm_gpu_geodyn *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->mu);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->mu);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Common Encoding Helpers
// ---------------------------------------------------------------------------

static inline void enc_1d(id<MTLComputeCommandEncoder> enc,
                          id<MTLComputePipelineState> ps, uint32_t n,
                          uint32_t tg)
{
    if (n == 0u) return;
    [enc setComputePipelineState:ps];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static inline void enc_2d(id<MTLComputeCommandEncoder> enc,
                          id<MTLComputePipelineState> ps, uint32_t nx,
                          uint32_t ny, uint32_t tx, uint32_t ty)
{
    if (nx == 0u || ny == 0u) return;
    [enc setComputePipelineState:ps];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, tx), div_up(ny, ty), 1u)
        threadsPerThreadgroup:MTLSizeMake(tx, ty, 1u)];
}

static inline void enc_3d(id<MTLComputeCommandEncoder> enc,
                          id<MTLComputePipelineState> ps, uint32_t nx,
                          uint32_t ny, uint32_t nz, uint32_t tx, uint32_t ty,
                          uint32_t tz)
{
    if (nx == 0u || ny == 0u || nz == 0u) return;
    [enc setComputePipelineState:ps];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, tx), div_up(ny, ty),
                                          div_up(nz, tz))
        threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

static void enc_zero_buf(id<MTLComputeCommandEncoder> enc, BmGeoPsoCache *cache,
                         id<MTLBuffer> buf, size_t off, uint32_t n_u32)
{
    [enc setComputePipelineState:cache->pso[PSO_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n_u32 length:sizeof n_u32 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_u32, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_fft2d_fwd_to_transposed(id<MTLComputeCommandEncoder> enc,
                                        BmGeoPsoCache *cache,
                                        id<MTLBuffer> cpx_ny_nx,
                                        id<MTLBuffer> cpx_nx_ny,
                                        id<MTLBuffer> st_buf, uint32_t nx,
                                        uint32_t ny)
{
    uint32_t tg_x = nx <= 256u ? nx : 256u;
    if (tg_x < 32u) tg_x = 32u;
    uint32_t p1[4] = {nx, ny, 0u, geo_log2_pow2(nx)};
    [enc setComputePipelineState:cache->pso[PSO_FFT_ROWS_C32]];
    [enc setBuffer:cpx_ny_nx offset:0 atIndex:0];
    [enc setBuffer:cpx_ny_nx offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:p1 length:sizeof p1 atIndex:3];
    [enc setThreadgroupMemoryLength:(size_t)nx * 8u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(ny, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

    uint32_t dims[2] = {nx, ny};
    [enc setComputePipelineState:cache->pso[PSO_CPX_TRANSPOSE]];
    [enc setBuffer:cpx_ny_nx offset:0 atIndex:0];
    [enc setBuffer:cpx_nx_ny offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:dims length:sizeof dims atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, 16u), div_up(ny, 16u), 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    uint32_t tg_y = ny <= 256u ? ny : 256u;
    if (tg_y < 32u) tg_y = 32u;
    uint32_t p2[4] = {ny, nx, 0u, geo_log2_pow2(ny)};
    [enc setComputePipelineState:cache->pso[PSO_FFT_ROWS_C32]];
    [enc setBuffer:cpx_nx_ny offset:0 atIndex:0];
    [enc setBuffer:cpx_nx_ny offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:p2 length:sizeof p2 atIndex:3];
    [enc setThreadgroupMemoryLength:(size_t)ny * 8u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nx, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_y, 1u, 1u)];
}

static void enc_fft2d_inv_from_transposed(id<MTLComputeCommandEncoder> enc,
                                          BmGeoPsoCache *cache,
                                          id<MTLBuffer> cpx_nx_ny,
                                          id<MTLBuffer> cpx_ny_nx,
                                          id<MTLBuffer> st_buf, uint32_t nx,
                                          uint32_t ny)
{
    uint32_t tg_y = ny <= 256u ? ny : 256u;
    if (tg_y < 32u) tg_y = 32u;
    uint32_t p1[4] = {ny, nx, 1u, geo_log2_pow2(ny)};
    [enc setComputePipelineState:cache->pso[PSO_FFT_ROWS_C32]];
    [enc setBuffer:cpx_nx_ny offset:0 atIndex:0];
    [enc setBuffer:cpx_nx_ny offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:p1 length:sizeof p1 atIndex:3];
    [enc setThreadgroupMemoryLength:(size_t)ny * 8u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nx, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_y, 1u, 1u)];

    uint32_t dims[2] = {ny, nx};
    [enc setComputePipelineState:cache->pso[PSO_CPX_TRANSPOSE]];
    [enc setBuffer:cpx_nx_ny offset:0 atIndex:0];
    [enc setBuffer:cpx_ny_nx offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:dims length:sizeof dims atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(ny, 16u), div_up(nx, 16u), 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    uint32_t tg_x = nx <= 256u ? nx : 256u;
    if (tg_x < 32u) tg_x = 32u;
    uint32_t p2[4] = {nx, ny, 1u, geo_log2_pow2(nx)};
    [enc setComputePipelineState:cache->pso[PSO_FFT_ROWS_C32]];
    [enc setBuffer:cpx_ny_nx offset:0 atIndex:0];
    [enc setBuffer:cpx_ny_nx offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:p2 length:sizeof p2 atIndex:3];
    [enc setThreadgroupMemoryLength:(size_t)nx * 8u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(ny, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];
}

static void enc_write_summary_if_any(id<MTLComputeCommandEncoder> enc,
                                     BmGeoPsoCache *cache,
                                     id<MTLBuffer> st_buf,
                                     bm_geodyn_buf summary, uint32_t items,
                                     uint32_t rms_denom)
{
    if (summary.buf == NULL) return;
    uint32_t meta[2] = {items, rms_denom};
    [enc setComputePipelineState:cache->pso[PSO_WRITE_SUMMARY]];
    [enc setBuffer:st_buf offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)summary.buf
            offset:summary.off
           atIndex:1];
    [enc setBytes:meta length:sizeof meta atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static inline bm_status commit_and_wait(id<MTLCommandBuffer> cb,
                                        BmGeoScratchSlot *slot,
                                        uint64_t *gpu_ns_out)
{
    uint64_t val = ++slot->ev_val;
    [cb encodeSignalEvent:slot->ev value:val];
    uint64_t t0 = bm_cpu_now_ns();
    [cb commit];
    if (!wait_shared_event(slot->ev, val)) return BM_ERR_METAL;
    uint64_t t1 = bm_cpu_now_ns();
    if (gpu_ns_out != NULL) *gpu_ns_out = t1 - t0;
    if (cb.status == MTLCommandBufferStatusError) return BM_ERR_METAL;
    GeoStatHost *hs = (GeoStatHost *)slot->st_buf.contents;
    return flags_to_status(hs->status_flags);
}

// ===========================================================================
// PILLAR 1: Variable-Viscosity Mantle Stokes Convection (GPU / AUTO / CPU)
// ===========================================================================

static bm_status validate_stokes_bufs(
    id<MTLDevice> dev, bm_geodyn_buf eta_in, bm_geodyn_buf fx_in,
    bm_geodyn_buf fy_in, bm_geodyn_buf fz_in, bm_geodyn_buf temp_in,
    bm_geodyn_buf ux_out, bm_geodyn_buf uy_out, bm_geodyn_buf uz_out,
    bm_geodyn_buf p_out, bm_geodyn_buf temp_out,
    bm_geodyn_buf stokes_summary_out, bm_geodyn_buf summary,
    const bm_geodyn_stokes_params *params, int *any_priv_out)
{
    bm_status st = bm_geodyn_stokes_params_check(params);
    if (st != BM_OK) return st;
    const uint32_t nx = params->nx, ny = params->ny;
    const uint32_t nz = params->nz == 0u ? 1u : params->nz;
    if (nz > 1u && (fz_in.buf == NULL || uz_out.buf == NULL)) return BM_ERR_ARG;
    if ((params->flags & BM_GEODYN_STOKES_FLAG_THERMAL_STEP) != 0u &&
        (temp_in.buf == NULL || temp_out.buf == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t n = (size_t)nx * ny * nz;
    const size_t nu = (size_t)(nx + 1u) * ny * nz;
    const size_t nv = (size_t)nx * (ny + 1u) * nz;
    const size_t nw = (size_t)nx * ny * (nz + 1u);

    id<MTLBuffer> b_eta = (__bridge id<MTLBuffer>)eta_in.buf;
    id<MTLBuffer> b_fx = (__bridge id<MTLBuffer>)fx_in.buf;
    id<MTLBuffer> b_fy = (__bridge id<MTLBuffer>)fy_in.buf;
    id<MTLBuffer> b_fz = (__bridge id<MTLBuffer>)fz_in.buf;
    id<MTLBuffer> b_ti = (__bridge id<MTLBuffer>)temp_in.buf;
    id<MTLBuffer> b_ux = (__bridge id<MTLBuffer>)ux_out.buf;
    id<MTLBuffer> b_uy = (__bridge id<MTLBuffer>)uy_out.buf;
    id<MTLBuffer> b_uz = (__bridge id<MTLBuffer>)uz_out.buf;
    id<MTLBuffer> b_pr = (__bridge id<MTLBuffer>)p_out.buf;
    id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)temp_out.buf;
    id<MTLBuffer> b_ss = (__bridge id<MTLBuffer>)stokes_summary_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_eta, eta_in.off, n * 4u) ||
        !check_range(dev, b_fx, fx_in.off, n * 4u) ||
        !check_range(dev, b_fy, fy_in.off, n * 4u) ||
        !check_range(dev, b_ux, ux_out.off, nu * 4u) ||
        !check_range(dev, b_uy, uy_out.off, nv * 4u) ||
        !check_range(dev, b_pr, p_out.off, n * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_fz != nil && !check_range(dev, b_fz, fz_in.off, n * 4u)) return BM_ERR_ARG;
    if (b_ti != nil && !check_range(dev, b_ti, temp_in.off, n * 4u)) return BM_ERR_ARG;
    if (b_uz != nil && !check_range(dev, b_uz, uz_out.off, nw * 4u)) return BM_ERR_ARG;
    if (b_to != nil && !check_range(dev, b_to, temp_out.off, n * 4u)) return BM_ERR_ARG;
    if (b_ss != nil && !check_range(dev, b_ss, stokes_summary_out.off,
                                    BM_GEODYN_STOKES_SUM_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, GEO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    geo_mtl_range ins[5] = {
        {b_eta, eta_in.off, n * 4u},
        {b_fx, fx_in.off, n * 4u},
        {b_fy, fy_in.off, n * 4u},
        {b_fz, fz_in.off, b_fz ? n * 4u : 0u},
        {b_ti, temp_in.off, b_ti ? n * 4u : 0u},
    };
    geo_mtl_range outs[7] = {
        {b_ux, ux_out.off, nu * 4u},
        {b_uy, uy_out.off, nv * 4u},
        {b_uz, uz_out.off, b_uz ? nw * 4u : 0u},
        {b_pr, p_out.off, n * 4u},
        {b_to, temp_out.off, b_to ? n * 4u : 0u},
        {b_ss, stokes_summary_out.off,
         b_ss ? BM_GEODYN_STOKES_SUM_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? GEO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_eta) || is_private_buf(b_fx) || is_private_buf(b_fy) ||
            is_private_buf(b_fz) || is_private_buf(b_ti) || is_private_buf(b_ux) ||
            is_private_buf(b_uy) || is_private_buf(b_uz) || is_private_buf(b_pr) ||
            is_private_buf(b_to) || is_private_buf(b_ss) || is_private_buf(b_sm);
    }
    return BM_OK;
}

typedef struct stokes_gpu_lv {
    uint32_t nx, ny;
    float hx, hy;
    size_t off_eta, off_ev, off_ux, off_uy, off_uxt, off_uyt;
    size_t off_pr, off_fx, off_fy, off_fp, off_du, off_dv, off_invs;
} stokes_gpu_lv;

static void stokes2d_enc_smooth(
    id<MTLComputeCommandEncoder> enc, BmGeoPsoCache *cache,
    id<MTLBuffer> mg_b, id<MTLBuffer> st_buf, const stokes_gpu_lv *lv,
    id<MTLBuffer> eta_b, size_t eta_off,
    id<MTLBuffer> __strong *ux_b, size_t *ux_off,
    id<MTLBuffer> __strong *uxt_b, size_t *uxt_off,
    id<MTLBuffer> __strong *uy_b, size_t *uy_off,
    id<MTLBuffer> __strong *uyt_b, size_t *uyt_off,
    id<MTLBuffer> pr_b, size_t pr_off, uint32_t n_sweeps, GeoStokesP sp)
{
    sp.nx = lv->nx; sp.ny = lv->ny; sp.hx = lv->hx; sp.hy = lv->hy;
    sp.mask &= ~2u;
    for (uint32_t s = 0u; s < n_sweeps; s++) {
        [enc setComputePipelineState:cache->pso[PSO_STOKES2D_MOM]];
        [enc setBuffer:*ux_b offset:*ux_off atIndex:0];
        [enc setBuffer:*uy_b offset:*uy_off atIndex:1];
        [enc setBuffer:pr_b offset:pr_off atIndex:2];
        [enc setBuffer:eta_b offset:eta_off atIndex:3];
        [enc setBuffer:mg_b offset:lv->off_ev atIndex:4];
        [enc setBuffer:mg_b offset:lv->off_fx atIndex:5];
        [enc setBuffer:mg_b offset:lv->off_fy atIndex:6];
        [enc setBuffer:mg_b offset:lv->off_du atIndex:7];
        [enc setBuffer:mg_b offset:lv->off_dv atIndex:8];
        [enc setBuffer:*uxt_b offset:*uxt_off atIndex:9];
        [enc setBuffer:*uyt_b offset:*uyt_off atIndex:10];
        [enc setBuffer:st_buf offset:0 atIndex:11];
        [enc setBytes:&sp length:sizeof sp atIndex:12];
        enc_2d(enc, cache->pso[PSO_STOKES2D_MOM], lv->nx + 1u, lv->ny + 1u, 16u, 16u);
        id<MTLBuffer> tb = *ux_b; size_t to = *ux_off;
        *ux_b = *uxt_b; *ux_off = *uxt_off; *uxt_b = tb; *uxt_off = to;
        tb = *uy_b; to = *uy_off;
        *uy_b = *uyt_b; *uy_off = *uyt_off; *uyt_b = tb; *uyt_off = to;

        [enc setComputePipelineState:cache->pso[PSO_STOKES2D_P]];
        [enc setBuffer:*ux_b offset:*ux_off atIndex:0];
        [enc setBuffer:*uy_b offset:*uy_off atIndex:1];
        [enc setBuffer:mg_b offset:lv->off_fp atIndex:2];
        [enc setBuffer:mg_b offset:lv->off_invs atIndex:3];
        [enc setBuffer:pr_b offset:pr_off atIndex:4];
        [enc setBuffer:st_buf offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof sp atIndex:6];
        enc_2d(enc, cache->pso[PSO_STOKES2D_P], lv->nx, lv->ny, 16u, 16u);
    }
}

static bm_status stokes_encode_core(
    bm_gpu_geodyn *ctx, id<MTLCommandBuffer> cb, BmGeoScratchSlot *slot,
    bm_geodyn_buf eta_in, bm_geodyn_buf fx_in, bm_geodyn_buf fy_in,
    bm_geodyn_buf fz_in, bm_geodyn_buf temp_in, bm_geodyn_buf ux_out,
    bm_geodyn_buf uy_out, bm_geodyn_buf uz_out, bm_geodyn_buf p_out,
    bm_geodyn_buf temp_out, bm_geodyn_buf stokes_summary_out,
    bm_geodyn_buf summary, const bm_geodyn_stokes_params *params, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGeoPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_STOKES_PMEAN_PART], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_STOKES_PMEAN_FIN], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_STOKES_PSUB_AND_FIN], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_STOKES_RED_FIN], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_STOKES2D_COARSE_TG], 64u) ||
        !pso_fits_sg32(cache->pso[PSO_STOKES_MOMRES_PART], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_STOKES_MOMRES_FIN], 32u)) {
        return BM_ERR_METAL;
    }

    const uint32_t nx = params->nx, ny = params->ny;
    const uint32_t nz = params->nz == 0u ? 1u : params->nz;
    const uint32_t n = nx * ny * nz;
    const uint32_t nu = (nx + 1u) * ny * nz;
    const uint32_t nv = nx * (ny + 1u) * nz;
    const uint32_t nw = nx * ny * (nz + 1u);
    const uint32_t nit = params->n_iters == 0u ? 24u : params->n_iters;
    const uint32_t pre = params->pre_smooth == 0u ? 4u : params->pre_smooth;
    const uint32_t post = params->post_smooth == 0u ? 4u : params->post_smooth;
    const float lx = params->lx == 0.0f ? 1.0f : params->lx;
    const float ly = params->ly == 0.0f ? 1.0f : params->ly;
    const float lz = params->lz == 0.0f ? 1.0f : params->lz;
    const float hx = lx / (float)nx, hy = ly / (float)ny, hz = lz / (float)nz;
    const float wu = params->omega_u == 0.0f ? 0.50f : params->omega_u;
    const float wp = params->omega_p == 0.0f ? 0.50f : params->omega_p;
    const uint32_t noslip = (params->flags & BM_GEODYN_STOKES_FLAG_NOSLIP) ? 1u : 0u;
    const uint32_t n_blks = red_blocks(n);

    // Plan packed scratch layout BEFORE opening computeCommandEncoder
    stokes_gpu_lv lvs[16];
    uint32_t n_lv = 0u;
    size_t mg_bytes = 0u;
#define ALIGN256(x) (((x) + 255u) & ~(size_t)255u)
    if (nz == 1u) {
        uint32_t lnx = nx, lny = ny;
        float lhx = hx, lhy = hy;
        while (n_lv < 16u) {
            stokes_gpu_lv *lv = &lvs[n_lv];
            memset(lv, 0, sizeof *lv);
            lv->nx = lnx; lv->ny = lny; lv->hx = lhx; lv->hy = lhy;
            size_t cn = (size_t)lnx * lny * 4u;
            size_t un = (size_t)(lnx + 1u) * lny * 4u;
            size_t vn = (size_t)lnx * (lny + 1u) * 4u;
            size_t en = (size_t)(lnx + 1u) * (lny + 1u) * 4u;
            if (n_lv > 0u) {
                lv->off_eta = mg_bytes; mg_bytes = ALIGN256(mg_bytes + cn);
                lv->off_ux = mg_bytes;  mg_bytes = ALIGN256(mg_bytes + un);
                lv->off_uy = mg_bytes;  mg_bytes = ALIGN256(mg_bytes + vn);
                lv->off_pr = mg_bytes;  mg_bytes = ALIGN256(mg_bytes + cn);
            }
            lv->off_ev = mg_bytes;   mg_bytes = ALIGN256(mg_bytes + en);
            lv->off_uxt = mg_bytes;  mg_bytes = ALIGN256(mg_bytes + un);
            lv->off_uyt = mg_bytes;  mg_bytes = ALIGN256(mg_bytes + vn);
            lv->off_fx = mg_bytes;   mg_bytes = ALIGN256(mg_bytes + un);
            lv->off_fy = mg_bytes;   mg_bytes = ALIGN256(mg_bytes + vn);
            lv->off_fp = mg_bytes;   mg_bytes = ALIGN256(mg_bytes + cn);
            lv->off_du = mg_bytes;   mg_bytes = ALIGN256(mg_bytes + un);
            lv->off_dv = mg_bytes;   mg_bytes = ALIGN256(mg_bytes + vn);
            lv->off_invs = mg_bytes; mg_bytes = ALIGN256(mg_bytes + cn);
            n_lv++;
            if (lnx < 8u || lny < 8u || (lnx & 1u) != 0u || (lny & 1u) != 0u) break;
            lnx >>= 1u; lny >>= 1u; lhx *= 2.0f; lhy *= 2.0f;
        }
    } else {
        // 3D scratch: du, dv, dw, inv_s, ux_t, uy_t, uz_t
        mg_bytes = ALIGN256((size_t)nu * 4u) * 2u +
                   ALIGN256((size_t)nv * 4u) * 2u +
                   ALIGN256((size_t)nw * 4u) * 2u +
                   ALIGN256((size_t)n * 4u);
    }
    size_t needs[5] = {
        (size_t)n * 4u,                         // 0: fy_eff
        mg_bytes,                               // 1: packed MG or 3D buffers
        (size_t)n_blks * 8u * 4u,               // 2: red_part / pmean_part / momres_part
        64u,                                    // 3: pmean_out scalar
        0u,
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 4u);
    if (sc_st != BM_OK) return sc_st;

    id<MTLBuffer> b_eta = (__bridge id<MTLBuffer>)eta_in.buf;
    id<MTLBuffer> b_fx = (__bridge id<MTLBuffer>)fx_in.buf;
    id<MTLBuffer> b_fy = (__bridge id<MTLBuffer>)fy_in.buf;
    id<MTLBuffer> b_fz = fz_in.buf ? (__bridge id<MTLBuffer>)fz_in.buf : b_fx;
    size_t fz_off = fz_in.buf ? fz_in.off : fx_in.off;
    id<MTLBuffer> b_ti = temp_in.buf ? (__bridge id<MTLBuffer>)temp_in.buf : b_fx;
    size_t ti_off = temp_in.buf ? temp_in.off : fx_in.off;
    id<MTLBuffer> b_ux = (__bridge id<MTLBuffer>)ux_out.buf;
    id<MTLBuffer> b_uy = (__bridge id<MTLBuffer>)uy_out.buf;
    id<MTLBuffer> b_uz = uz_out.buf ? (__bridge id<MTLBuffer>)uz_out.buf : b_ux;
    size_t uz_off = uz_out.buf ? uz_out.off : ux_out.off;
    id<MTLBuffer> b_pr = (__bridge id<MTLBuffer>)p_out.buf;
    id<MTLBuffer> b_ss = stokes_summary_out.buf
                             ? (__bridge id<MTLBuffer>)stokes_summary_out.buf
                             : slot->bufs[3];
    size_t ss_off = stokes_summary_out.buf ? stokes_summary_out.off : 0u;
    id<MTLBuffer> st_buf = slot->st_buf;
    id<MTLBuffer> fy_eff = slot->bufs[0];
    id<MTLBuffer> mg_b = slot->bufs[1];
    id<MTLBuffer> red_b = slot->bufs[2];
    id<MTLBuffer> pm_b = slot->bufs[3];

    GeoStokesP sp;
    memset(&sp, 0, sizeof sp);
    sp.nx = nx; sp.ny = ny; sp.nz = nz; sp.noslip = noslip;
    sp.mask = (temp_in.buf != NULL ? 1u : 0u) |
              ((need_met || stokes_summary_out.buf != NULL || summary.buf != NULL) ? 4u : 0u);
    sp.hx = hx; sp.hy = hy; sp.hz = hz; sp.wu = wu; sp.wp = wp;
    sp.buoy_c = params->buoy_coeff; sp.t_ref = params->t_ref;
    sp.kappa_t = params->kappa_t; sp.dt = params->dt;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(GeoStatHost) / 4u));
    enc_zero_buf(enc, cache, b_ux, ux_out.off, nu);
    enc_zero_buf(enc, cache, b_uy, uy_out.off, nv);
    if (uz_out.buf != NULL) enc_zero_buf(enc, cache, b_uz, uz_off, nw);
    enc_zero_buf(enc, cache, b_pr, p_out.off, n);

    // Validate inputs & build fy_eff
    [enc setComputePipelineState:cache->pso[PSO_STOKES_VAL_INIT]];
    [enc setBuffer:b_eta offset:eta_in.off atIndex:0];
    [enc setBuffer:b_fx offset:fx_in.off atIndex:1];
    [enc setBuffer:b_fy offset:fy_in.off atIndex:2];
    [enc setBuffer:b_fz offset:fz_off atIndex:3];
    [enc setBuffer:b_ti offset:ti_off atIndex:4];
    [enc setBuffer:fy_eff offset:0 atIndex:5];
    [enc setBuffer:st_buf offset:0 atIndex:6];
    [enc setBytes:&sp length:sizeof sp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (nz == 1u && fz_in.buf != NULL) {
        [enc setComputePipelineState:cache->pso[PSO_VAL_FINITE_1D]];
        [enc setBuffer:b_fz offset:fz_off atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:&n length:sizeof n atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (nz == 1u) {
        // Level 0 faces & zero fp
        enc_zero_buf(enc, cache, mg_b, lvs[0].off_fp, n);
        [enc setComputePipelineState:cache->pso[PSO_STOKES2D_FACES]];
        [enc setBuffer:b_fx offset:fx_in.off atIndex:0];
        [enc setBuffer:fy_eff offset:0 atIndex:1];
        [enc setBuffer:mg_b offset:lvs[0].off_fx atIndex:2];
        [enc setBuffer:mg_b offset:lvs[0].off_fy atIndex:3];
        [enc setBuffer:st_buf offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof sp atIndex:5];
        enc_2d(enc, cache->pso[PSO_STOKES2D_FACES], nx + 1u, ny + 1u, 16u, 16u);

        // Coarsen eta & precompute ev, du, dv, inv_s on all levels
        for (uint32_t lv = 0u; lv < n_lv; lv++) {
            id<MTLBuffer> le_b = (lv == 0u) ? b_eta : mg_b;
            size_t le_o = (lv == 0u) ? eta_in.off : lvs[lv].off_eta;
            if (lv > 0u) {
                id<MTLBuffer> pe_b = (lv == 1u) ? b_eta : mg_b;
                size_t pe_o = (lv == 1u) ? eta_in.off : lvs[lv - 1u].off_eta;
                uint32_t d4[4] = {lvs[lv - 1u].nx, lvs[lv - 1u].ny, lvs[lv].nx, lvs[lv].ny};
                [enc setComputePipelineState:cache->pso[PSO_STOKES2D_ETA_COARSEN]];
                [enc setBuffer:pe_b offset:pe_o atIndex:0];
                [enc setBuffer:mg_b offset:le_o atIndex:1];
                [enc setBuffer:st_buf offset:0 atIndex:2];
                [enc setBytes:d4 length:sizeof d4 atIndex:3];
                enc_2d(enc, cache->pso[PSO_STOKES2D_ETA_COARSEN], lvs[lv].nx, lvs[lv].ny, 16u, 16u);
            }
            GeoStokesP lp = sp;
            lp.nx = lvs[lv].nx; lp.ny = lvs[lv].ny; lp.hx = lvs[lv].hx; lp.hy = lvs[lv].hy;
            [enc setComputePipelineState:cache->pso[PSO_STOKES2D_EV]];
            [enc setBuffer:le_b offset:le_o atIndex:0];
            [enc setBuffer:mg_b offset:lvs[lv].off_ev atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:&lp length:sizeof lp atIndex:3];
            enc_2d(enc, cache->pso[PSO_STOKES2D_EV], lp.nx + 1u, lp.ny + 1u, 16u, 16u);

            [enc setComputePipelineState:cache->pso[PSO_STOKES2D_DIAGS]];
            [enc setBuffer:le_b offset:le_o atIndex:0];
            [enc setBuffer:mg_b offset:lvs[lv].off_ev atIndex:1];
            [enc setBuffer:mg_b offset:lvs[lv].off_du atIndex:2];
            [enc setBuffer:mg_b offset:lvs[lv].off_dv atIndex:3];
            [enc setBuffer:st_buf offset:0 atIndex:4];
            [enc setBytes:&lp length:sizeof lp atIndex:5];
            enc_2d(enc, cache->pso[PSO_STOKES2D_DIAGS], lp.nx + 1u, lp.ny + 1u, 16u, 16u);

            [enc setComputePipelineState:cache->pso[PSO_STOKES2D_INVS]];
            [enc setBuffer:mg_b offset:lvs[lv].off_du atIndex:0];
            [enc setBuffer:mg_b offset:lvs[lv].off_dv atIndex:1];
            [enc setBuffer:mg_b offset:lvs[lv].off_invs atIndex:2];
            [enc setBuffer:st_buf offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof lp atIndex:4];
            enc_2d(enc, cache->pso[PSO_STOKES2D_INVS], lp.nx, lp.ny, 16u, 16u);
        }

        // Track current ping-pong ux/uy buffer per level
        id<MTLBuffer> cur_ux[16], cur_uxt[16], cur_uy[16], cur_uyt[16];
        size_t off_ux[16], off_uxt[16], off_uy[16], off_uyt[16];
        for (uint32_t lv = 0u; lv < n_lv; lv++) {
            cur_ux[lv] = (lv == 0u) ? b_ux : mg_b;
            off_ux[lv] = (lv == 0u) ? ux_out.off : lvs[lv].off_ux;
            cur_uxt[lv] = mg_b; off_uxt[lv] = lvs[lv].off_uxt;
            cur_uy[lv] = (lv == 0u) ? b_uy : mg_b;
            off_uy[lv] = (lv == 0u) ? uy_out.off : lvs[lv].off_uy;
            cur_uyt[lv] = mg_b; off_uyt[lv] = lvs[lv].off_uyt;
        }

        // Single-CB iterative V-cycle loop
        for (uint32_t it = 0u; it < nit; it++) {
            // Down-sweep: pre-smooth + residual + restrict
            for (uint32_t lv = 0u; lv + 1u < n_lv; lv++) {
                id<MTLBuffer> le_b = (lv == 0u) ? b_eta : mg_b;
                size_t le_o = (lv == 0u) ? eta_in.off : lvs[lv].off_eta;
                id<MTLBuffer> pr_b = (lv == 0u) ? b_pr : mg_b;
                size_t pr_o = (lv == 0u) ? p_out.off : lvs[lv].off_pr;
                stokes2d_enc_smooth(enc, cache, mg_b, st_buf, &lvs[lv], le_b, le_o,
                                    &cur_ux[lv], &off_ux[lv], &cur_uxt[lv], &off_uxt[lv],
                                    &cur_uy[lv], &off_uy[lv], &cur_uyt[lv], &off_uyt[lv],
                                    pr_b, pr_o, pre, sp);
                // Residual into cur_uxt / cur_uyt
                GeoStokesP rp = sp;
                rp.nx = lvs[lv].nx; rp.ny = lvs[lv].ny; rp.hx = lvs[lv].hx; rp.hy = lvs[lv].hy;
                rp.mask |= 2u;
                [enc setComputePipelineState:cache->pso[PSO_STOKES2D_MOM]];
                [enc setBuffer:cur_ux[lv] offset:off_ux[lv] atIndex:0];
                [enc setBuffer:cur_uy[lv] offset:off_uy[lv] atIndex:1];
                [enc setBuffer:pr_b offset:pr_o atIndex:2];
                [enc setBuffer:le_b offset:le_o atIndex:3];
                [enc setBuffer:mg_b offset:lvs[lv].off_ev atIndex:4];
                [enc setBuffer:mg_b offset:lvs[lv].off_fx atIndex:5];
                [enc setBuffer:mg_b offset:lvs[lv].off_fy atIndex:6];
                [enc setBuffer:mg_b offset:lvs[lv].off_du atIndex:7];
                [enc setBuffer:mg_b offset:lvs[lv].off_dv atIndex:8];
                [enc setBuffer:cur_uxt[lv] offset:off_uxt[lv] atIndex:9];
                [enc setBuffer:cur_uyt[lv] offset:off_uyt[lv] atIndex:10];
                [enc setBuffer:st_buf offset:0 atIndex:11];
                [enc setBytes:&rp length:sizeof rp atIndex:12];
                enc_2d(enc, cache->pso[PSO_STOKES2D_MOM], rp.nx + 1u, rp.ny + 1u, 16u, 16u);

                // Reset coarse ping-pong to canonical slots & restrict
                uint32_t cl = lv + 1u;
                cur_ux[cl] = mg_b; off_ux[cl] = lvs[cl].off_ux;
                cur_uxt[cl] = mg_b; off_uxt[cl] = lvs[cl].off_uxt;
                cur_uy[cl] = mg_b; off_uy[cl] = lvs[cl].off_uy;
                cur_uyt[cl] = mg_b; off_uyt[cl] = lvs[cl].off_uyt;
                [enc setComputePipelineState:cache->pso[PSO_STOKES2D_RESTRICT]];
                [enc setBuffer:cur_uxt[lv] offset:off_uxt[lv] atIndex:0];
                [enc setBuffer:cur_uyt[lv] offset:off_uyt[lv] atIndex:1];
                [enc setBuffer:cur_ux[lv] offset:off_ux[lv] atIndex:2];
                [enc setBuffer:cur_uy[lv] offset:off_uy[lv] atIndex:3];
                [enc setBuffer:mg_b offset:lvs[lv].off_fp atIndex:4];
                [enc setBuffer:mg_b offset:lvs[cl].off_fx atIndex:5];
                [enc setBuffer:mg_b offset:lvs[cl].off_fy atIndex:6];
                [enc setBuffer:mg_b offset:lvs[cl].off_fp atIndex:7];
                [enc setBuffer:mg_b offset:lvs[cl].off_ux atIndex:8];
                [enc setBuffer:mg_b offset:lvs[cl].off_uy atIndex:9];
                [enc setBuffer:mg_b offset:lvs[cl].off_pr atIndex:10];
                [enc setBuffer:st_buf offset:0 atIndex:11];
                [enc setBytes:&rp length:sizeof rp atIndex:12];
                enc_2d(enc, cache->pso[PSO_STOKES2D_RESTRICT], lvs[cl].nx + 1u, lvs[cl].ny + 1u, 16u, 16u);
            }

            // Coarsest solve: single-TG SRAM kernel when nx <= 8 && ny <= 8!
            uint32_t clv = n_lv - 1u;
            id<MTLBuffer> ce_b = (clv == 0u) ? b_eta : mg_b;
            size_t ce_o = (clv == 0u) ? eta_in.off : lvs[clv].off_eta;
            id<MTLBuffer> cpr_b = (clv == 0u) ? b_pr : mg_b;
            size_t cpr_o = (clv == 0u) ? p_out.off : lvs[clv].off_pr;
            if (lvs[clv].nx <= 8u && lvs[clv].ny <= 8u) {
                GeoStokesP cp = sp;
                cp.nx = lvs[clv].nx; cp.ny = lvs[clv].ny;
                cp.hx = lvs[clv].hx; cp.hy = lvs[clv].hy;
                cp.n_sweeps = 64u;
                [enc setComputePipelineState:cache->pso[PSO_STOKES2D_COARSE_TG]];
                [enc setBuffer:ce_b offset:ce_o atIndex:0];
                [enc setBuffer:mg_b offset:lvs[clv].off_ev atIndex:1];
                [enc setBuffer:mg_b offset:lvs[clv].off_fx atIndex:2];
                [enc setBuffer:mg_b offset:lvs[clv].off_fy atIndex:3];
                [enc setBuffer:mg_b offset:lvs[clv].off_fp atIndex:4];
                [enc setBuffer:mg_b offset:lvs[clv].off_du atIndex:5];
                [enc setBuffer:mg_b offset:lvs[clv].off_dv atIndex:6];
                [enc setBuffer:mg_b offset:lvs[clv].off_invs atIndex:7];
                [enc setBuffer:cur_ux[clv] offset:off_ux[clv] atIndex:8];
                [enc setBuffer:cur_uy[clv] offset:off_uy[clv] atIndex:9];
                [enc setBuffer:cpr_b offset:cpr_o atIndex:10];
                [enc setBuffer:st_buf offset:0 atIndex:11];
                [enc setBytes:&cp length:sizeof cp atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            } else {
                stokes2d_enc_smooth(enc, cache, mg_b, st_buf, &lvs[clv], ce_b, ce_o,
                                    &cur_ux[clv], &off_ux[clv], &cur_uxt[clv], &off_uxt[clv],
                                    &cur_uy[clv], &off_uy[clv], &cur_uyt[clv], &off_uyt[clv],
                                    cpr_b, cpr_o, 64u, sp);
            }

            // Up-sweep: prolong + post-smooth
            for (int lv_i = (int)n_lv - 2; lv_i >= 0; lv_i--) {
                uint32_t lv = (uint32_t)lv_i, cl = lv + 1u;
                id<MTLBuffer> le_b = (lv == 0u) ? b_eta : mg_b;
                size_t le_o = (lv == 0u) ? eta_in.off : lvs[lv].off_eta;
                id<MTLBuffer> pr_b = (lv == 0u) ? b_pr : mg_b;
                size_t pr_o = (lv == 0u) ? p_out.off : lvs[lv].off_pr;
                GeoStokesP pp = sp;
                pp.nx = lvs[lv].nx; pp.ny = lvs[lv].ny;
                pp.hx = lvs[lv].hx; pp.hy = lvs[lv].hy;
                [enc setComputePipelineState:cache->pso[PSO_STOKES2D_PROLONG]];
                [enc setBuffer:cur_ux[cl] offset:off_ux[cl] atIndex:0];
                [enc setBuffer:cur_uy[cl] offset:off_uy[cl] atIndex:1];
                [enc setBuffer:mg_b offset:lvs[cl].off_pr atIndex:2];
                [enc setBuffer:cur_ux[lv] offset:off_ux[lv] atIndex:3];
                [enc setBuffer:cur_uy[lv] offset:off_uy[lv] atIndex:4];
                [enc setBuffer:pr_b offset:pr_o atIndex:5];
                [enc setBuffer:st_buf offset:0 atIndex:6];
                [enc setBytes:&pp length:sizeof pp atIndex:7];
                enc_2d(enc, cache->pso[PSO_STOKES2D_PROLONG], pp.nx + 1u, pp.ny + 1u, 16u, 16u);

                stokes2d_enc_smooth(enc, cache, mg_b, st_buf, &lvs[lv], le_b, le_o,
                                    &cur_ux[lv], &off_ux[lv], &cur_uxt[lv], &off_uxt[lv],
                                    &cur_uy[lv], &off_uy[lv], &cur_uyt[lv], &off_uyt[lv],
                                    pr_b, pr_o, post, sp);
            }
        }

        // Copy back if ping-pong ended in scratch
        if (cur_ux[0] != b_ux) {
            [enc setComputePipelineState:cache->pso[PSO_COPY_F32]];
            [enc setBuffer:cur_ux[0] offset:off_ux[0] atIndex:0];
            [enc setBuffer:b_ux offset:ux_out.off atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:&nu length:sizeof nu atIndex:3];
            enc_1d(enc, cache->pso[PSO_COPY_F32], nu, 256u);
            cur_uxt[0] = cur_ux[0]; off_uxt[0] = off_ux[0];
        }
        if (cur_uy[0] != b_uy) {
            [enc setComputePipelineState:cache->pso[PSO_COPY_F32]];
            [enc setBuffer:cur_uy[0] offset:off_uy[0] atIndex:0];
            [enc setBuffer:b_uy offset:uy_out.off atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:&nv length:sizeof nv atIndex:3];
            enc_1d(enc, cache->pso[PSO_COPY_F32], nv, 256u);
            cur_uyt[0] = cur_uy[0]; off_uyt[0] = off_uy[0];
        }
    } else {
        // 3D variable-viscosity Stokes
        size_t o_du = 0u;
        size_t o_dv = ALIGN256(o_du + (size_t)nu * 4u);
        size_t o_dw = ALIGN256(o_dv + (size_t)nv * 4u);
        size_t o_is = ALIGN256(o_dw + (size_t)nw * 4u);
        size_t o_ut = ALIGN256(o_is + (size_t)n * 4u);
        size_t o_vt = ALIGN256(o_ut + (size_t)nu * 4u);
        size_t o_wt = ALIGN256(o_vt + (size_t)nv * 4u);

        [enc setComputePipelineState:cache->pso[PSO_STOKES3D_PRE]];
        [enc setBuffer:b_eta offset:eta_in.off atIndex:0];
        [enc setBuffer:mg_b offset:o_du atIndex:1];
        [enc setBuffer:mg_b offset:o_dv atIndex:2];
        [enc setBuffer:mg_b offset:o_dw atIndex:3];
        [enc setBuffer:st_buf offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof sp atIndex:5];
        enc_3d(enc, cache->pso[PSO_STOKES3D_PRE], nx + 1u, ny + 1u, nz + 1u, 8u, 8u, 4u);

        [enc setComputePipelineState:cache->pso[PSO_STOKES3D_INVS]];
        [enc setBuffer:mg_b offset:o_du atIndex:0];
        [enc setBuffer:mg_b offset:o_dv atIndex:1];
        [enc setBuffer:mg_b offset:o_dw atIndex:2];
        [enc setBuffer:mg_b offset:o_is atIndex:3];
        [enc setBuffer:st_buf offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof sp atIndex:5];
        enc_3d(enc, cache->pso[PSO_STOKES3D_INVS], nx, ny, nz, 8u, 8u, 4u);

        id<MTLBuffer> u0 = b_ux, u1 = mg_b, v0 = b_uy, v1 = mg_b, w0 = b_uz, w1 = mg_b;
        size_t ou0 = ux_out.off, ou1 = o_ut, ov0 = uy_out.off, ov1 = o_vt, ow0 = uz_off, ow1 = o_wt;
        uint32_t tot_sw = nit * (pre + post);
        for (uint32_t s = 0u; s < tot_sw; s++) {
            [enc setComputePipelineState:cache->pso[PSO_STOKES3D_MOM]];
            [enc setBuffer:u0 offset:ou0 atIndex:0];
            [enc setBuffer:v0 offset:ov0 atIndex:1];
            [enc setBuffer:w0 offset:ow0 atIndex:2];
            [enc setBuffer:b_pr offset:p_out.off atIndex:3];
            [enc setBuffer:b_eta offset:eta_in.off atIndex:4];
            [enc setBuffer:b_fx offset:fx_in.off atIndex:5];
            [enc setBuffer:fy_eff offset:0 atIndex:6];
            [enc setBuffer:b_fz offset:fz_off atIndex:7];
            [enc setBuffer:mg_b offset:o_du atIndex:8];
            [enc setBuffer:mg_b offset:o_dv atIndex:9];
            [enc setBuffer:mg_b offset:o_dw atIndex:10];
            [enc setBuffer:u1 offset:ou1 atIndex:11];
            [enc setBuffer:v1 offset:ov1 atIndex:12];
            [enc setBuffer:w1 offset:ow1 atIndex:13];
            [enc setBuffer:st_buf offset:0 atIndex:14];
            [enc setBytes:&sp length:sizeof sp atIndex:15];
            enc_3d(enc, cache->pso[PSO_STOKES3D_MOM], nx + 1u, ny + 1u, nz + 1u, 8u, 8u, 4u);
            id<MTLBuffer> tb; size_t to;
            tb = u0; u0 = u1; u1 = tb; to = ou0; ou0 = ou1; ou1 = to;
            tb = v0; v0 = v1; v1 = tb; to = ov0; ov0 = ov1; ov1 = to;
            tb = w0; w0 = w1; w1 = tb; to = ow0; ow0 = ow1; ow1 = to;

            [enc setComputePipelineState:cache->pso[PSO_STOKES3D_P]];
            [enc setBuffer:u0 offset:ou0 atIndex:0];
            [enc setBuffer:v0 offset:ov0 atIndex:1];
            [enc setBuffer:w0 offset:ow0 atIndex:2];
            [enc setBuffer:mg_b offset:o_is atIndex:3];
            [enc setBuffer:b_pr offset:p_out.off atIndex:4];
            [enc setBuffer:st_buf offset:0 atIndex:5];
            [enc setBytes:&sp length:sizeof sp atIndex:6];
            enc_3d(enc, cache->pso[PSO_STOKES3D_P], nx, ny, nz, 8u, 8u, 4u);
        }
        if (u0 != b_ux) {
            [enc setComputePipelineState:cache->pso[PSO_COPY_F32]];
            [enc setBuffer:u0 offset:ou0 atIndex:0];
            [enc setBuffer:b_ux offset:ux_out.off atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:&nu length:sizeof nu atIndex:3];
            enc_1d(enc, cache->pso[PSO_COPY_F32], nu, 256u);
        }
        if (v0 != b_uy) {
            [enc setComputePipelineState:cache->pso[PSO_COPY_F32]];
            [enc setBuffer:v0 offset:ov0 atIndex:0];
            [enc setBuffer:b_uy offset:uy_out.off atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:&nv length:sizeof nv atIndex:3];
            enc_1d(enc, cache->pso[PSO_COPY_F32], nv, 256u);
        }
        if (w0 != b_uz) {
            [enc setComputePipelineState:cache->pso[PSO_COPY_F32]];
            [enc setBuffer:w0 offset:ow0 atIndex:0];
            [enc setBuffer:b_uz offset:uz_off atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:&nw length:sizeof nw atIndex:3];
            enc_1d(enc, cache->pso[PSO_COPY_F32], nw, 256u);
        }
    }
#undef ALIGN256

    // Mean pressure subtraction + finite check + summary reduction
    [enc setComputePipelineState:cache->pso[PSO_STOKES_PMEAN_PART]];
    [enc setBuffer:b_pr offset:p_out.off atIndex:0];
    [enc setBuffer:red_b offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:&n length:sizeof n atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t pn[2] = {n_blks, n};
    [enc setComputePipelineState:cache->pso[PSO_STOKES_PMEAN_FIN]];
    [enc setBuffer:red_b offset:0 atIndex:0];
    [enc setBuffer:pm_b offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:pn length:sizeof pn atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    [enc setComputePipelineState:cache->pso[PSO_STOKES_PSUB_AND_FIN]];
    [enc setBuffer:b_ux offset:ux_out.off atIndex:0];
    [enc setBuffer:b_uy offset:uy_out.off atIndex:1];
    [enc setBuffer:b_uz offset:uz_off atIndex:2];
    [enc setBuffer:b_pr offset:p_out.off atIndex:3];
    [enc setBuffer:pm_b offset:0 atIndex:4];
    [enc setBuffer:red_b offset:0 atIndex:5];
    [enc setBuffer:st_buf offset:0 atIndex:6];
    [enc setBytes:&sp length:sizeof sp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if ((sp.mask & 4u) != 0u) {
        uint32_t meta[4] = {n_blks, n, nit, stokes_summary_out.buf != NULL ? 1u : 0u};
        [enc setComputePipelineState:cache->pso[PSO_STOKES_RED_FIN]];
        [enc setBuffer:red_b offset:0 atIndex:0];
        [enc setBuffer:b_ss offset:ss_off atIndex:1];
        [enc setBuffer:st_buf offset:0 atIndex:2];
        [enc setBytes:meta length:sizeof meta atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    if (nz == 1u && stokes_summary_out.buf != NULL) {
        // Compute exact relative momentum residual for sum_out[0]
        GeoStokesP rp = sp;
        rp.mask |= 2u;
        [enc setComputePipelineState:cache->pso[PSO_STOKES2D_MOM]];
        [enc setBuffer:b_ux offset:ux_out.off atIndex:0];
        [enc setBuffer:b_uy offset:uy_out.off atIndex:1];
        [enc setBuffer:b_pr offset:p_out.off atIndex:2];
        [enc setBuffer:b_eta offset:eta_in.off atIndex:3];
        [enc setBuffer:mg_b offset:lvs[0].off_ev atIndex:4];
        [enc setBuffer:mg_b offset:lvs[0].off_fx atIndex:5];
        [enc setBuffer:mg_b offset:lvs[0].off_fy atIndex:6];
        [enc setBuffer:mg_b offset:lvs[0].off_du atIndex:7];
        [enc setBuffer:mg_b offset:lvs[0].off_dv atIndex:8];
        [enc setBuffer:mg_b offset:lvs[0].off_uxt atIndex:9];
        [enc setBuffer:mg_b offset:lvs[0].off_uyt atIndex:10];
        [enc setBuffer:st_buf offset:0 atIndex:11];
        [enc setBytes:&rp length:sizeof rp atIndex:12];
        enc_2d(enc, cache->pso[PSO_STOKES2D_MOM], nx + 1u, ny + 1u, 16u, 16u);

        uint32_t ns[2] = {nu, nv};
        [enc setComputePipelineState:cache->pso[PSO_STOKES_MOMRES_PART]];
        [enc setBuffer:mg_b offset:lvs[0].off_uxt atIndex:0];
        [enc setBuffer:mg_b offset:lvs[0].off_fx atIndex:1];
        [enc setBuffer:mg_b offset:lvs[0].off_uyt atIndex:2];
        [enc setBuffer:mg_b offset:lvs[0].off_fy atIndex:3];
        [enc setBuffer:red_b offset:0 atIndex:4];
        [enc setBuffer:st_buf offset:0 atIndex:5];
        [enc setBytes:ns length:sizeof ns atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:cache->pso[PSO_STOKES_MOMRES_FIN]];
        [enc setBuffer:red_b offset:0 atIndex:0];
        [enc setBuffer:b_ss offset:ss_off atIndex:1];
        [enc setBuffer:st_buf offset:0 atIndex:2];
        [enc setBytes:&n_blks length:sizeof n_blks atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    if ((params->flags & BM_GEODYN_STOKES_FLAG_THERMAL_STEP) != 0u) {
        id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)temp_out.buf;
        [enc setComputePipelineState:cache->pso[PSO_STOKES_THERMAL_STEP]];
        [enc setBuffer:b_ti offset:ti_off atIndex:0];
        [enc setBuffer:b_ux offset:ux_out.off atIndex:1];
        [enc setBuffer:b_uy offset:uy_out.off atIndex:2];
        [enc setBuffer:b_uz offset:uz_off atIndex:3];
        [enc setBuffer:b_to offset:temp_out.off atIndex:4];
        [enc setBuffer:st_buf offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof sp atIndex:6];
        enc_3d(enc, cache->pso[PSO_STOKES_THERMAL_STEP], nx, ny, nz, 8u, 8u, 4u);
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, n, n);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_geodyn_stokes_f32_encode(
    bm_gpu_geodyn *ctx, void *cb_ptr, bm_geodyn_buf eta_in, bm_geodyn_buf fx_in,
    bm_geodyn_buf fy_in, bm_geodyn_buf fz_in, bm_geodyn_buf temp_in,
    bm_geodyn_buf ux_out, bm_geodyn_buf uy_out, bm_geodyn_buf uz_out,
    bm_geodyn_buf p_out, bm_geodyn_buf temp_out,
    bm_geodyn_buf stokes_summary_out, bm_geodyn_buf summary,
    const bm_geodyn_stokes_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_stokes_bufs(
            ctx->dev, eta_in, fx_in, fy_in, fz_in, temp_in, ux_out, uy_out,
            uz_out, p_out, temp_out, stokes_summary_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        st = stokes_encode_core(ctx, cb, slot, eta_in, fx_in, fy_in, fz_in,
                                temp_in, ux_out, uy_out, uz_out, p_out,
                                temp_out, stokes_summary_out, summary, params,
                                summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return st;
    }
}

bm_status bm_gpu_geodyn_stokes_f32(bm_gpu_geodyn *ctx, bm_geodyn_buf eta_in,
                                   bm_geodyn_buf fx_in, bm_geodyn_buf fy_in,
                                   bm_geodyn_buf fz_in, bm_geodyn_buf temp_in,
                                   bm_geodyn_buf ux_out, bm_geodyn_buf uy_out,
                                   bm_geodyn_buf uz_out, bm_geodyn_buf p_out,
                                   bm_geodyn_buf temp_out,
                                   bm_geodyn_buf stokes_summary_out,
                                   const bm_geodyn_stokes_params *params,
                                   bm_geodyn_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_geodyn_buf no_sum = {NULL, 0u};
        bm_status st = validate_stokes_bufs(
            ctx->dev, eta_in, fx_in, fy_in, fz_in, temp_in, ux_out, uy_out,
            uz_out, p_out, temp_out, stokes_summary_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GEODYN_CPU || ctx->mode == BM_GEODYN_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t nz = params->nz == 0u ? 1u : params->nz;
        const uint32_t n = params->nx * params->ny * nz;
        bm_geodyn_mode eff = ctx->mode;
        if (eff == BM_GEODYN_AUTO) {
            eff = (!any_priv && n < 2048u) ? BM_GEODYN_CPU : BM_GEODYN_GPU;
        } else if (eff == BM_GEODYN_HETERO) {
            eff = BM_GEODYN_GPU;
        }
        if (eff == BM_GEODYN_CPU) {
            return bm_cpu_geodyn_stokes_f32(
                shared_f32_ro(eta_in), shared_f32_ro(fx_in), shared_f32_ro(fy_in),
                shared_f32_ro(fz_in), shared_f32_ro(temp_in),
                shared_f32_rw(ux_out), shared_f32_rw(uy_out), shared_f32_rw(uz_out),
                shared_f32_rw(p_out), shared_f32_rw(temp_out),
                shared_f32_rw(stokes_summary_out), params, info);
        }
        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->mu); return BM_ERR_METAL; }
        st = stokes_encode_core(ctx, cb, slot, eta_in, fx_in, fy_in, fz_in,
                                temp_in, ux_out, uy_out, uz_out, p_out,
                                temp_out, stokes_summary_out, no_sum, params,
                                info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->mu); return st; }
        uint64_t gns = 0ull;
        st = commit_and_wait(cb, slot, &gns);
        if (st == BM_OK && info != NULL) {
            GeoStatHost *hs = (GeoStatHost *)slot->st_buf.contents;
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->iters_used = hs->max_iters;
            info->total_value = (double)hs->total_val;
            info->aux_value = (double)hs->aux_val;
            info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, 0.0, 0.0, n);
            info->output_peak = (double)hs->peak_val;
            info->gpu_ns = (double)gns;
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return st;
    }
}

// ===========================================================================
// PILLAR 2: Exact Okada Fault Dislocation + dCFS (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_okada_bufs(
    id<MTLDevice> dev, bm_geodyn_buf obs_xyz_in, bm_geodyn_buf faults_in,
    bm_geodyn_buf disp_out, bm_geodyn_buf grad_out, bm_geodyn_buf stress_out,
    bm_geodyn_buf cfs_out, bm_geodyn_buf summary,
    const bm_geodyn_okada_params *params, int *any_priv_out)
{
    bm_status st = bm_geodyn_okada_params_check(params);
    if (st != BM_OK) return st;
    const size_t no = params->n_obs, nf = params->n_faults;
    id<MTLBuffer> b_obs = (__bridge id<MTLBuffer>)obs_xyz_in.buf;
    id<MTLBuffer> b_flt = (__bridge id<MTLBuffer>)faults_in.buf;
    id<MTLBuffer> b_dsp = (__bridge id<MTLBuffer>)disp_out.buf;
    id<MTLBuffer> b_grd = (__bridge id<MTLBuffer>)grad_out.buf;
    id<MTLBuffer> b_str = (__bridge id<MTLBuffer>)stress_out.buf;
    id<MTLBuffer> b_cfs = (__bridge id<MTLBuffer>)cfs_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_obs, obs_xyz_in.off, no * 3u * 4u) ||
        !check_range(dev, b_flt, faults_in.off, nf * BM_GEODYN_OKADA_FAULT_STRIDE * 4u) ||
        !check_range(dev, b_dsp, disp_out.off, no * 3u * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_grd != nil && !check_range(dev, b_grd, grad_out.off, no * 9u * 4u)) return BM_ERR_ARG;
    if (b_str != nil && !check_range(dev, b_str, stress_out.off, no * 6u * 4u)) return BM_ERR_ARG;
    if (b_cfs != nil && !check_range(dev, b_cfs, cfs_out.off, no * 4u)) return BM_ERR_ARG;
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, GEO_SUM_BYTES)) return BM_ERR_ARG;

    geo_mtl_range ins[2] = {
        {b_obs, obs_xyz_in.off, no * 3u * 4u},
        {b_flt, faults_in.off, nf * BM_GEODYN_OKADA_FAULT_STRIDE * 4u},
    };
    geo_mtl_range outs[5] = {
        {b_dsp, disp_out.off, no * 3u * 4u},
        {b_grd, grad_out.off, b_grd ? no * 9u * 4u : 0u},
        {b_str, stress_out.off, b_str ? no * 6u * 4u : 0u},
        {b_cfs, cfs_out.off, b_cfs ? no * 4u : 0u},
        {b_sm, summary.off, b_sm ? GEO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_obs) || is_private_buf(b_flt) ||
                        is_private_buf(b_dsp) || is_private_buf(b_grd) ||
                        is_private_buf(b_str) || is_private_buf(b_cfs) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status okada_encode_core(
    bm_gpu_geodyn *ctx, id<MTLCommandBuffer> cb, BmGeoScratchSlot *slot,
    bm_geodyn_buf obs_xyz_in, bm_geodyn_buf faults_in, bm_geodyn_buf disp_out,
    bm_geodyn_buf grad_out, bm_geodyn_buf stress_out, bm_geodyn_buf cfs_out,
    bm_geodyn_buf summary, const bm_geodyn_okada_params *params, uint32_t o0,
    uint32_t o1, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGeoPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_OKADA_EVAL], 128u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nb = o1 - o0;
    const uint32_t ntg = div_up(nb, 128u);
    const uint32_t nf = params->n_faults;
    size_t needs[2] = {
        (size_t)nf * sizeof(GeoOkadaFault),
        need_met ? (size_t)ntg * 5u * 4u : 64u,
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 2u);
    if (sc_st != BM_OK) return sc_st;

    const float lam = params->lame_lambda == 0.0f ? 3.0e10f : params->lame_lambda;
    const float mu = params->shear_mu == 0.0f ? 3.0e10f : params->shear_mu;
    const float alpha = (lam + mu) / (lam + 2.0f * mu);
    const float rdip = params->recv_dip_rad == 0.0f ? GEO_HALF_PI_F : params->recv_dip_rad;
    const float rs = sinf(params->recv_strike_rad), rc = cosf(params->recv_strike_rad);
    const float rsd = sinf(rdip), rcd = cosf(rdip);
    const float rrs = sinf(params->recv_rake_rad), rrc = cosf(params->recv_rake_rad);
    const float soft = params->softening == 0.0f ? 1.0e-6f : params->softening;
    float esx = rs, esy = rc, esz = 0.0f;
    float eux = -rc * rcd, euy = rs * rcd, euz = rsd;

    GeoOkadaP op;
    memset(&op, 0, sizeof op);
    op.o0 = o0; op.o1 = o1; op.nf = nf;
    op.mask = (grad_out.buf ? 1u : 0u) | (stress_out.buf ? 2u : 0u) |
              (cfs_out.buf ? 4u : 0u) | (need_met ? 8u : 0u);
    op.lam = lam; op.mu = mu; op.alpha = alpha;
    op.f_1a = (1.0f - alpha) / alpha; op.f_a = 1.0f - alpha;
    op.f1 = 0.5f * (1.0f - alpha); op.f2 = 0.5f * alpha;
    op.fric_mu = params->friction_mu;
    op.soft2 = fmaxf(soft * soft, 1.0e-20f);
    op.nx = esy * euz - esz * euy;
    op.ny = esz * eux - esx * euz;
    op.nz = esx * euy - esy * eux;
    op.sx = rrc * esx + rrs * eux;
    op.sy = rrc * esy + rrs * euy;
    op.sz = rrc * esz + rrs * euz;

    id<MTLBuffer> b_obs = (__bridge id<MTLBuffer>)obs_xyz_in.buf;
    id<MTLBuffer> b_flt = (__bridge id<MTLBuffer>)faults_in.buf;
    id<MTLBuffer> b_dsp = (__bridge id<MTLBuffer>)disp_out.buf;
    id<MTLBuffer> b_grd = grad_out.buf ? (__bridge id<MTLBuffer>)grad_out.buf : b_dsp;
    size_t grd_o = grad_out.buf ? grad_out.off : disp_out.off;
    id<MTLBuffer> b_str = stress_out.buf ? (__bridge id<MTLBuffer>)stress_out.buf : b_dsp;
    size_t str_o = stress_out.buf ? stress_out.off : disp_out.off;
    id<MTLBuffer> b_cfs = cfs_out.buf ? (__bridge id<MTLBuffer>)cfs_out.buf : b_dsp;
    size_t cfs_o = cfs_out.buf ? cfs_out.off : disp_out.off;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(GeoStatHost) / 4u));

    [enc setComputePipelineState:cache->pso[PSO_OKADA_PREP_FAULTS]];
    [enc setBuffer:b_flt offset:faults_in.off atIndex:0];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:&nf length:sizeof nf atIndex:3];
    enc_1d(enc, cache->pso[PSO_OKADA_PREP_FAULTS], nf, 64u);

    [enc setComputePipelineState:cache->pso[PSO_OKADA_EVAL]];
    [enc setBuffer:b_obs offset:obs_xyz_in.off atIndex:0];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:1];
    [enc setBuffer:b_dsp offset:disp_out.off atIndex:2];
    [enc setBuffer:b_grd offset:grd_o atIndex:3];
    [enc setBuffer:b_str offset:str_o atIndex:4];
    [enc setBuffer:b_cfs offset:cfs_o atIndex:5];
    [enc setBuffer:slot->bufs[1] offset:0 atIndex:6];
    [enc setBuffer:st_buf offset:0 atIndex:7];
    [enc setBytes:&op length:sizeof op atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (need_met) {
        uint32_t rmeta[4] = {ntg, nf, 0u, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:slot->bufs[1] offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, nb, nb);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_geodyn_okada_f32_encode(
    bm_gpu_geodyn *ctx, void *cb_ptr, bm_geodyn_buf obs_xyz_in,
    bm_geodyn_buf faults_in, bm_geodyn_buf disp_out, bm_geodyn_buf grad_out,
    bm_geodyn_buf stress_out, bm_geodyn_buf cfs_out, bm_geodyn_buf summary,
    const bm_geodyn_okada_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_okada_bufs(
            ctx->dev, obs_xyz_in, faults_in, disp_out, grad_out, stress_out,
            cfs_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        st = okada_encode_core(ctx, cb, slot, obs_xyz_in, faults_in, disp_out,
                               grad_out, stress_out, cfs_out, summary, params,
                               0u, params->n_obs, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return st;
    }
}

bm_status bm_gpu_geodyn_okada_f32(bm_gpu_geodyn *ctx, bm_geodyn_buf obs_xyz_in,
                                  bm_geodyn_buf faults_in,
                                  bm_geodyn_buf disp_out,
                                  bm_geodyn_buf grad_out,
                                  bm_geodyn_buf stress_out,
                                  bm_geodyn_buf cfs_out,
                                  const bm_geodyn_okada_params *params,
                                  bm_geodyn_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_geodyn_buf no_sum = {NULL, 0u};
        bm_status st = validate_okada_bufs(
            ctx->dev, obs_xyz_in, faults_in, disp_out, grad_out, stress_out,
            cfs_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GEODYN_CPU || ctx->mode == BM_GEODYN_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t no = params->n_obs, nf = params->n_faults;
        bm_geodyn_mode eff = ctx->mode;
        if (eff == BM_GEODYN_AUTO) {
            if (any_priv) eff = BM_GEODYN_GPU;
            else if ((uint64_t)no * nf < 8192ull) eff = BM_GEODYN_CPU;
            else eff = BM_GEODYN_HETERO;
        }

        if (eff == BM_GEODYN_CPU) {
            return bm_cpu_geodyn_okada_f32(
                shared_f32_ro(obs_xyz_in), shared_f32_ro(faults_in),
                shared_f32_rw(disp_out), shared_f32_rw(grad_out),
                shared_f32_rw(stress_out), shared_f32_rw(cfs_out), params, info);
        }

        uint32_t split = no;
        int probe = 0;
        uint64_t hkey = geo_hetero_key(2u, no, nf,
                                       (grad_out.buf ? 1u : 0u) |
                                           (stress_out.buf ? 2u : 0u) |
                                           (cfs_out.buf ? 4u : 0u));
        if (eff == BM_GEODYN_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_geodyn_okada_f32(
                    shared_f32_ro(obs_xyz_in), shared_f32_ro(faults_in),
                    shared_f32_rw(disp_out), shared_f32_rw(grad_out),
                    shared_f32_rw(stress_out), shared_f32_rw(cfs_out), params,
                    info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, no, c1 - c0, 0);
                return st;
            } else if (frac < 1.0) {
                geo_out_stride ostrs[4] = {
                    {disp_out, 3u * 4u},
                    {grad_out, grad_out.buf ? 9u * 4u : 0u},
                    {stress_out, stress_out.buf ? 6u * 4u : 0u},
                    {cfs_out, cfs_out.buf ? 4u : 0u},
                };
                uint32_t s = choose_aligned_split_multi(no, frac, ostrs, 4u);
                if (s > 0u && s < no) split = s;
            }
        }

        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->mu); return BM_ERR_METAL; }
        st = okada_encode_core(ctx, cb, slot, obs_xyz_in, faults_in, disp_out,
                               grad_out, stress_out, cfs_out, no_sum, params,
                               0u, split, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->mu); return st; }

        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < no) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_geodyn_cpu_okada_range(
                shared_f32_ro(obs_xyz_in), shared_f32_ro(faults_in),
                shared_f32_rw(disp_out), shared_f32_rw(grad_out),
                shared_f32_rw(stress_out), shared_f32_rw(cfs_out), params,
                split, no, &c_tot, &c_aux, &c_sc, &c_ss, &c_pk);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_already_done = (split < no && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0;
        bm_status gst = (!waited || cb.status == MTLCommandBufferStatusError)
                            ? BM_ERR_METAL
                            : flags_to_status(((GeoStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_GEODYN_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, no - split, c_ns,
                              gpu_already_done);
            }
            if (info != NULL) {
                GeoStatHost *hs = (GeoStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = no - split;
                info->aux_count = nf;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value = (double)hs->aux_val + c_aux;
                info->output_rms =
                    merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss, no);
                info->output_peak =
                    (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 3: 2D Thin-Plate Lithospheric Flexure (Spectral + Fused 13-pt PCG)
// ===========================================================================

static bm_status validate_flexure_bufs(
    id<MTLDevice> dev, bm_geodyn_buf load_in, bm_geodyn_buf d_in,
    bm_geodyn_buf w_out, bm_geodyn_buf moment_out, bm_geodyn_buf stress_out,
    bm_geodyn_buf flex_summary_out, bm_geodyn_buf summary,
    const bm_geodyn_flexure_params *params, int *any_priv_out)
{
    bm_status st = bm_geodyn_flexure_params_check(params);
    if (st != BM_OK) return st;
    const size_t n = (size_t)params->nx * params->ny;
    id<MTLBuffer> b_ld = (__bridge id<MTLBuffer>)load_in.buf;
    id<MTLBuffer> b_di = (__bridge id<MTLBuffer>)d_in.buf;
    id<MTLBuffer> b_wo = (__bridge id<MTLBuffer>)w_out.buf;
    id<MTLBuffer> b_mo = (__bridge id<MTLBuffer>)moment_out.buf;
    id<MTLBuffer> b_so = (__bridge id<MTLBuffer>)stress_out.buf;
    id<MTLBuffer> b_fs = (__bridge id<MTLBuffer>)flex_summary_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_ld, load_in.off, n * 4u) ||
        !check_range(dev, b_wo, w_out.off, n * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_di != nil && !check_range(dev, b_di, d_in.off, n * 4u)) return BM_ERR_ARG;
    if (b_mo != nil && !check_range(dev, b_mo, moment_out.off, n * 3u * 4u)) return BM_ERR_ARG;
    if (b_so != nil && !check_range(dev, b_so, stress_out.off, n * 4u)) return BM_ERR_ARG;
    if (b_fs != nil && !check_range(dev, b_fs, flex_summary_out.off,
                                    BM_GEODYN_FLEX_SUM_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, GEO_SUM_BYTES)) return BM_ERR_ARG;

    geo_mtl_range ins[2] = {
        {b_ld, load_in.off, n * 4u},
        {b_di, d_in.off, b_di ? n * 4u : 0u},
    };
    geo_mtl_range outs[5] = {
        {b_wo, w_out.off, n * 4u},
        {b_mo, moment_out.off, b_mo ? n * 3u * 4u : 0u},
        {b_so, stress_out.off, b_so ? n * 4u : 0u},
        {b_fs, flex_summary_out.off, b_fs ? BM_GEODYN_FLEX_SUM_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? GEO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_ld) || is_private_buf(b_di) ||
                        is_private_buf(b_wo) || is_private_buf(b_mo) ||
                        is_private_buf(b_so) || is_private_buf(b_fs) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status flexure_encode_core(
    bm_gpu_geodyn *ctx, id<MTLCommandBuffer> cb, BmGeoScratchSlot *slot,
    bm_geodyn_buf load_in, bm_geodyn_buf d_in, bm_geodyn_buf w_out,
    bm_geodyn_buf moment_out, bm_geodyn_buf stress_out,
    bm_geodyn_buf flex_summary_out, bm_geodyn_buf summary,
    const bm_geodyn_flexure_params *params, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGeoPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_FLEX_VAL], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_FLEX_QSCALE_FIN], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_FLEX_PCG_INIT], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_FLEX_INIT_FIN], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_FLEX_BIHARM_DOT], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_FLEX_ALPHA_FIN], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_FLEX_AXPY_DOT], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_FLEX_BETA_FIN], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_FLEX_POST_PART], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_FLEX_POST_FIN], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_FFT_ROWS_C32], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_CPX_TRANSPOSE], 256u)) {
        return BM_ERR_METAL;
    }

    const uint32_t nx = params->nx, ny = params->ny, n = nx * ny;
    const uint32_t max_it = params->n_iters == 0u ? 128u : params->n_iters;
    const int spectral = (params->flags & BM_GEODYN_FLEX_FLAG_SPECTRAL) != 0u;
    const uint32_t n_blks_1d = red_blocks(n);
    const uint32_t n_blks_2d = div_up(nx, 32u) * div_up(ny, 16u);
    const size_t red_sz = (size_t)n_blks_1d * 10u * 4u > (size_t)n_blks_2d * 2u * 4u
                              ? (size_t)n_blks_1d * 10u * 4u
                              : (size_t)n_blks_2d * 2u * 4u;

    size_t needs[7] = {
        128u,                                  // 0: GeoFlexSt
        red_sz,                                // 1: red_part / dot_part
        spectral ? (size_t)n * 8u : (size_t)n * 4u, // 2: cpx1 or r_b
        spectral ? (size_t)n * 8u : (size_t)n * 4u, // 3: cpx2 or z_b
        spectral ? 0u : (size_t)n * 4u,        // 4: p_b
        spectral ? 0u : (size_t)n * 4u,        // 5: ap_b
        spectral ? 0u : (size_t)n * 4u,        // 6: diag_b
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 7u);
    if (sc_st != BM_OK) return sc_st;

    const float drho = params->delta_rho == 0.0f ? 2300.0f : params->delta_rho;
    const float g = params->gravity == 0.0f ? 9.81f : params->gravity;
    GeoFlexP fp;
    memset(&fp, 0, sizeof fp);
    fp.nx = nx; fp.ny = ny; fp.n_iters = max_it;
    fp.mask = (d_in.buf ? 1u : 0u) |
              ((params->flags & BM_GEODYN_FLEX_FLAG_CLAMPED_BC) ? 2u : 0u) |
              ((params->flags & BM_GEODYN_FLEX_FLAG_FIXED_ITERS) ? 4u : 0u) |
              (moment_out.buf ? 8u : 0u) |
              (stress_out.buf ? 16u : 0u) |
              (flex_summary_out.buf ? 32u : 0u) |
              ((need_met || summary.buf != NULL) ? 64u : 0u);
    fp.dx = params->dx; fp.dy = params->dy;
    fp.idx2 = (1.0f / params->dx) / params->dx;
    fp.idy2 = (1.0f / params->dy) / params->dy;
    fp.kr = drho * g;
    fp.d_const = params->d_const;
    fp.nu = params->poisson == 0.0f ? 0.25f : params->poisson;
    fp.young = params->young_e == 0.0f ? 7.0e10f : params->young_e;
    fp.yield_s = params->yield_stress;
    fp.tol = params->tol == 0.0f ? 1.0e-6f : params->tol;

    id<MTLBuffer> b_ld = (__bridge id<MTLBuffer>)load_in.buf;
    id<MTLBuffer> b_di = d_in.buf ? (__bridge id<MTLBuffer>)d_in.buf : b_ld;
    size_t di_o = d_in.buf ? d_in.off : load_in.off;
    id<MTLBuffer> b_wo = (__bridge id<MTLBuffer>)w_out.buf;
    id<MTLBuffer> b_mo = moment_out.buf ? (__bridge id<MTLBuffer>)moment_out.buf : b_wo;
    size_t mo_o = moment_out.buf ? moment_out.off : w_out.off;
    id<MTLBuffer> b_so = stress_out.buf ? (__bridge id<MTLBuffer>)stress_out.buf : b_wo;
    size_t so_o = stress_out.buf ? stress_out.off : w_out.off;
    id<MTLBuffer> b_fs = flex_summary_out.buf
                             ? (__bridge id<MTLBuffer>)flex_summary_out.buf
                             : slot->bufs[0];
    size_t fs_o = flex_summary_out.buf ? flex_summary_out.off : 0u;
    id<MTLBuffer> st_buf = slot->st_buf;
    id<MTLBuffer> fst_b = slot->bufs[0];
    id<MTLBuffer> red_b = slot->bufs[1];

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(GeoStatHost) / 4u));

    // Validate load_in & d_in (NONFINITE > RANGE) + compute exact power-of-2 q_scale
    [enc setComputePipelineState:cache->pso[PSO_FLEX_VAL]];
    [enc setBuffer:b_ld offset:load_in.off atIndex:0];
    [enc setBuffer:b_di offset:di_o atIndex:1];
    [enc setBuffer:red_b offset:0 atIndex:2];
    [enc setBuffer:st_buf offset:0 atIndex:3];
    [enc setBytes:&fp length:sizeof fp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks_1d, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:cache->pso[PSO_FLEX_QSCALE_FIN]];
    [enc setBuffer:red_b offset:0 atIndex:0];
    [enc setBuffer:fst_b offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:&n_blks_1d length:sizeof n_blks_1d atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    if (spectral) {
        [enc setComputePipelineState:cache->pso[PSO_FLEX_SPEC_PREP]];
        [enc setBuffer:b_ld offset:load_in.off atIndex:0];
        [enc setBuffer:slot->bufs[2] offset:0 atIndex:1];
        [enc setBuffer:st_buf offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof n atIndex:3];
        enc_1d(enc, cache->pso[PSO_FLEX_SPEC_PREP], n, 256u);

        enc_fft2d_fwd_to_transposed(enc, cache, slot->bufs[2], slot->bufs[3],
                                    st_buf, nx, ny);

        [enc setComputePipelineState:cache->pso[PSO_FLEX_SPEC_DIV]];
        [enc setBuffer:slot->bufs[3] offset:0 atIndex:0];
        [enc setBuffer:b_di offset:di_o atIndex:1];
        [enc setBuffer:st_buf offset:0 atIndex:2];
        [enc setBytes:&fp length:sizeof fp atIndex:3];
        enc_2d(enc, cache->pso[PSO_FLEX_SPEC_DIV], ny, nx, 16u, 16u);

        enc_fft2d_inv_from_transposed(enc, cache, slot->bufs[3], slot->bufs[2],
                                      st_buf, nx, ny);

        [enc setComputePipelineState:cache->pso[PSO_FLEX_SPEC_EXTRACT]];
        [enc setBuffer:slot->bufs[2] offset:0 atIndex:0];
        [enc setBuffer:b_wo offset:w_out.off atIndex:1];
        [enc setBuffer:fst_b offset:0 atIndex:2];
        [enc setBuffer:st_buf offset:0 atIndex:3];
        [enc setBytes:&n length:sizeof n atIndex:4];
        enc_1d(enc, cache->pso[PSO_FLEX_SPEC_EXTRACT], n, 256u);
    } else {
        id<MTLBuffer> r_b = slot->bufs[2], z_b = slot->bufs[3];
        id<MTLBuffer> p_b = slot->bufs[4], ap_b = slot->bufs[5], diag_b = slot->bufs[6];

        [enc setComputePipelineState:cache->pso[PSO_FLEX_PCG_INIT]];
        [enc setBuffer:b_ld offset:load_in.off atIndex:0];
        [enc setBuffer:b_di offset:di_o atIndex:1];
        [enc setBuffer:b_wo offset:w_out.off atIndex:2];
        [enc setBuffer:r_b offset:0 atIndex:3];
        [enc setBuffer:z_b offset:0 atIndex:4];
        [enc setBuffer:p_b offset:0 atIndex:5];
        [enc setBuffer:diag_b offset:0 atIndex:6];
        [enc setBuffer:red_b offset:0 atIndex:7];
        [enc setBuffer:fst_b offset:0 atIndex:8];
        [enc setBuffer:st_buf offset:0 atIndex:9];
        [enc setBytes:&fp length:sizeof fp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks_1d, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:cache->pso[PSO_FLEX_INIT_FIN]];
        [enc setBuffer:red_b offset:0 atIndex:0];
        [enc setBuffer:fst_b offset:0 atIndex:1];
        [enc setBuffer:st_buf offset:0 atIndex:2];
        [enc setBytes:&n_blks_1d length:sizeof n_blks_1d atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        const uint32_t w_al16 = ((w_out.off & 15u) == 0u && (n & 3u) == 0u) ? 1u : 0u;
        const uint32_t pupd_n = w_al16 ? (n >> 2u) : n;
        for (uint32_t it = 0u; it < max_it; it++) {
            [enc setComputePipelineState:cache->pso[PSO_FLEX_BIHARM_DOT]];
            [enc setBuffer:p_b offset:0 atIndex:0];
            [enc setBuffer:b_di offset:di_o atIndex:1];
            [enc setBuffer:ap_b offset:0 atIndex:2];
            [enc setBuffer:red_b offset:0 atIndex:3];
            [enc setBuffer:fst_b offset:0 atIndex:4];
            [enc setBuffer:st_buf offset:0 atIndex:5];
            [enc setBytes:&fp length:sizeof fp atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(nx, 32u), div_up(ny, 16u), 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];

            uint32_t ameta[2] = {n_blks_2d, it + 1u};
            [enc setComputePipelineState:cache->pso[PSO_FLEX_ALPHA_FIN]];
            [enc setBuffer:red_b offset:0 atIndex:0];
            [enc setBuffer:fst_b offset:0 atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:ameta length:sizeof ameta atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:cache->pso[PSO_FLEX_AXPY_DOT]];
            [enc setBuffer:r_b offset:0 atIndex:0];
            [enc setBuffer:z_b offset:0 atIndex:1];
            [enc setBuffer:ap_b offset:0 atIndex:2];
            [enc setBuffer:diag_b offset:0 atIndex:3];
            [enc setBuffer:red_b offset:0 atIndex:4];
            [enc setBuffer:fst_b offset:0 atIndex:5];
            [enc setBuffer:st_buf offset:0 atIndex:6];
            [enc setBytes:&n length:sizeof n atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(n_blks_1d, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:cache->pso[PSO_FLEX_BETA_FIN]];
            [enc setBuffer:red_b offset:0 atIndex:0];
            [enc setBuffer:fst_b offset:0 atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:&fp length:sizeof fp atIndex:3];
            [enc setBytes:&n_blks_1d length:sizeof n_blks_1d atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            uint32_t pmeta[4] = {n, it + 1u, (it + 1u < max_it) ? 1u : 0u, w_al16};
            [enc setComputePipelineState:cache->pso[PSO_FLEX_P_UPD]];
            [enc setBuffer:b_wo offset:w_out.off atIndex:0];
            [enc setBuffer:z_b offset:0 atIndex:1];
            [enc setBuffer:p_b offset:0 atIndex:2];
            [enc setBuffer:fst_b offset:0 atIndex:3];
            [enc setBuffer:st_buf offset:0 atIndex:4];
            [enc setBytes:pmeta length:sizeof pmeta atIndex:5];
            enc_1d(enc, cache->pso[PSO_FLEX_P_UPD], pupd_n, 256u);
        }

        [enc setComputePipelineState:cache->pso[PSO_FLEX_UNSCALE_W]];
        [enc setBuffer:b_wo offset:w_out.off atIndex:0];
        [enc setBuffer:fst_b offset:0 atIndex:1];
        [enc setBuffer:st_buf offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof n atIndex:3];
        enc_1d(enc, cache->pso[PSO_FLEX_UNSCALE_W], n, 256u);
    }

    // Post-process moments, stress, finite check, and summary
    if ((fp.mask & (8u | 16u | 32u | 64u)) != 0u) {
        [enc setComputePipelineState:cache->pso[PSO_FLEX_POST_PART]];
        [enc setBuffer:b_ld offset:load_in.off atIndex:0];
        [enc setBuffer:b_di offset:di_o atIndex:1];
        [enc setBuffer:b_wo offset:w_out.off atIndex:2];
        [enc setBuffer:b_mo offset:mo_o atIndex:3];
        [enc setBuffer:b_so offset:so_o atIndex:4];
        [enc setBuffer:red_b offset:0 atIndex:5];
        [enc setBuffer:st_buf offset:0 atIndex:6];
        [enc setBytes:&fp length:sizeof fp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_blks_1d, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if ((fp.mask & (32u | 64u)) != 0u) {
            uint32_t fmeta[2] = {n_blks_1d, flex_summary_out.buf ? 1u : 0u};
            [enc setComputePipelineState:cache->pso[PSO_FLEX_POST_FIN]];
            [enc setBuffer:red_b offset:0 atIndex:0];
            [enc setBuffer:b_fs offset:fs_o atIndex:1];
            [enc setBuffer:fst_b offset:0 atIndex:2];
            [enc setBuffer:st_buf offset:0 atIndex:3];
            [enc setBytes:fmeta length:sizeof fmeta atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        }
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, n, n);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_geodyn_flexure_f32_encode(
    bm_gpu_geodyn *ctx, void *cb_ptr, bm_geodyn_buf load_in, bm_geodyn_buf d_in,
    bm_geodyn_buf w_out, bm_geodyn_buf moment_out, bm_geodyn_buf stress_out,
    bm_geodyn_buf flex_summary_out, bm_geodyn_buf summary,
    const bm_geodyn_flexure_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_flexure_bufs(
            ctx->dev, load_in, d_in, w_out, moment_out, stress_out,
            flex_summary_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        st = flexure_encode_core(ctx, cb, slot, load_in, d_in, w_out,
                                 moment_out, stress_out, flex_summary_out,
                                 summary, params, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return st;
    }
}

bm_status bm_gpu_geodyn_flexure_f32(bm_gpu_geodyn *ctx, bm_geodyn_buf load_in,
                                    bm_geodyn_buf d_in, bm_geodyn_buf w_out,
                                    bm_geodyn_buf moment_out,
                                    bm_geodyn_buf stress_out,
                                    bm_geodyn_buf flex_summary_out,
                                    const bm_geodyn_flexure_params *params,
                                    bm_geodyn_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_geodyn_buf no_sum = {NULL, 0u};
        bm_status st = validate_flexure_bufs(
            ctx->dev, load_in, d_in, w_out, moment_out, stress_out,
            flex_summary_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GEODYN_CPU || ctx->mode == BM_GEODYN_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t n = params->nx * params->ny;
        bm_geodyn_mode eff = ctx->mode;
        if (eff == BM_GEODYN_AUTO) {
            eff = (!any_priv && n < 2048u) ? BM_GEODYN_CPU : BM_GEODYN_GPU;
        } else if (eff == BM_GEODYN_HETERO) {
            eff = BM_GEODYN_GPU;
        }
        if (eff == BM_GEODYN_CPU) {
            return bm_cpu_geodyn_flexure_f32(
                shared_f32_ro(load_in), shared_f32_ro(d_in),
                shared_f32_rw(w_out), shared_f32_rw(moment_out),
                shared_f32_rw(stress_out), shared_f32_rw(flex_summary_out),
                params, info);
        }
        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->mu); return BM_ERR_METAL; }
        st = flexure_encode_core(ctx, cb, slot, load_in, d_in, w_out,
                                 moment_out, stress_out, flex_summary_out,
                                 no_sum, params, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->mu); return st; }
        uint64_t gns = 0ull;
        st = commit_and_wait(cb, slot, &gns);
        if (st == BM_OK && info != NULL) {
            GeoStatHost *hs = (GeoStatHost *)slot->st_buf.contents;
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->iters_used = hs->max_iters;
            info->total_value = (double)hs->total_val;
            info->aux_value = (double)hs->aux_val;
            info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, 0.0, 0.0, n);
            info->output_peak = (double)hs->peak_val;
            info->gpu_ns = (double)gns;
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return st;
    }
}

// ===========================================================================
// PILLAR 4: 2D Subduction Thermal-Mechanical Corner-Flow + Wang-PCR ADI
// ===========================================================================

static bm_status validate_subduction_bufs(
    id<MTLDevice> dev, bm_geodyn_buf temp_in, bm_geodyn_buf h_rad_in,
    bm_geodyn_buf vx_in, bm_geodyn_buf vz_in, bm_geodyn_buf temp_out,
    bm_geodyn_buf vx_out, bm_geodyn_buf vz_out, bm_geodyn_buf heat_flux_out,
    bm_geodyn_buf slab_geotherm_out, bm_geodyn_buf sub_summary_out,
    bm_geodyn_buf summary, const bm_geodyn_subduction_params *params,
    int *any_priv_out)
{
    bm_status st = bm_geodyn_subduction_params_check(params);
    if (st != BM_OK) return st;
    const int custom_vel = (params->flags & BM_GEODYN_SUB_FLAG_CUSTOM_VEL) != 0u;
    if (custom_vel && (vx_in.buf == NULL || vz_in.buf == NULL)) return BM_ERR_ARG;

    const size_t nx = params->nx, ny = params->ny, n = nx * ny;
    id<MTLBuffer> b_ti = (__bridge id<MTLBuffer>)temp_in.buf;
    id<MTLBuffer> b_hr = (__bridge id<MTLBuffer>)h_rad_in.buf;
    id<MTLBuffer> b_vxi = (__bridge id<MTLBuffer>)vx_in.buf;
    id<MTLBuffer> b_vzi = (__bridge id<MTLBuffer>)vz_in.buf;
    id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)temp_out.buf;
    id<MTLBuffer> b_vxo = (__bridge id<MTLBuffer>)vx_out.buf;
    id<MTLBuffer> b_vzo = (__bridge id<MTLBuffer>)vz_out.buf;
    id<MTLBuffer> b_hf = (__bridge id<MTLBuffer>)heat_flux_out.buf;
    id<MTLBuffer> b_sg = (__bridge id<MTLBuffer>)slab_geotherm_out.buf;
    id<MTLBuffer> b_ss = (__bridge id<MTLBuffer>)sub_summary_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_ti, temp_in.off, n * 4u) ||
        !check_range(dev, b_to, temp_out.off, n * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_hr != nil && !check_range(dev, b_hr, h_rad_in.off, n * 4u)) return BM_ERR_ARG;
    if (custom_vel) {
        if (!check_range(dev, b_vxi, vx_in.off, n * 4u) ||
            !check_range(dev, b_vzi, vz_in.off, n * 4u)) {
            return BM_ERR_ARG;
        }
    }
    if (b_vxo != nil && !check_range(dev, b_vxo, vx_out.off, n * 4u)) return BM_ERR_ARG;
    if (b_vzo != nil && !check_range(dev, b_vzo, vz_out.off, n * 4u)) return BM_ERR_ARG;
    if (b_hf != nil && !check_range(dev, b_hf, heat_flux_out.off, nx * 4u)) return BM_ERR_ARG;
    if (b_sg != nil && !check_range(dev, b_sg, slab_geotherm_out.off, ny * 4u)) return BM_ERR_ARG;
    if (b_ss != nil && !check_range(dev, b_ss, sub_summary_out.off,
                                    BM_GEODYN_SUB_SUM_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, GEO_SUM_BYTES)) return BM_ERR_ARG;

    geo_mtl_range ins[4] = {
        {b_ti, temp_in.off, n * 4u},
        {b_hr, h_rad_in.off, b_hr ? n * 4u : 0u},
        {b_vxi, vx_in.off, custom_vel ? n * 4u : 0u},
        {b_vzi, vz_in.off, custom_vel ? n * 4u : 0u},
    };
    geo_mtl_range outs[7] = {
        {b_to, temp_out.off, n * 4u},
        {b_vxo, vx_out.off, b_vxo ? n * 4u : 0u},
        {b_vzo, vz_out.off, b_vzo ? n * 4u : 0u},
        {b_hf, heat_flux_out.off, b_hf ? nx * 4u : 0u},
        {b_sg, slab_geotherm_out.off, b_sg ? ny * 4u : 0u},
        {b_ss, sub_summary_out.off, b_ss ? BM_GEODYN_SUB_SUM_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? GEO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 4u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_ti) || is_private_buf(b_hr) ||
            (custom_vel && (is_private_buf(b_vxi) || is_private_buf(b_vzi))) ||
            is_private_buf(b_to) || is_private_buf(b_vxo) || is_private_buf(b_vzo) ||
            is_private_buf(b_hf) || is_private_buf(b_sg) || is_private_buf(b_ss) ||
            is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status subduction_encode_core(
    bm_gpu_geodyn *ctx, id<MTLCommandBuffer> cb, BmGeoScratchSlot *slot,
    bm_geodyn_buf temp_in, bm_geodyn_buf h_rad_in, bm_geodyn_buf vx_in,
    bm_geodyn_buf vz_in, bm_geodyn_buf temp_out, bm_geodyn_buf vx_out,
    bm_geodyn_buf vz_out, bm_geodyn_buf heat_flux_out,
    bm_geodyn_buf slab_geotherm_out, bm_geodyn_buf sub_summary_out,
    bm_geodyn_buf summary, const bm_geodyn_subduction_params *params,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGeoPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_SUB_ADI_PCR], 128u) ||
        !pso_fits_sg32(cache->pso[PSO_F32_TRANSPOSE], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_SUB_RED_PART], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_SUB_RED_FIN], 32u)) {
        return BM_ERR_METAL;
    }

    const uint32_t nx = params->nx, ny = params->ny, n = nx * ny;
    const uint32_t n_blks = red_blocks(n);
    size_t needs[8] = {
        vx_out.buf ? 0u : (size_t)n * 4u, // 0: vx scratch if vx_out == NULL
        vz_out.buf ? 0u : (size_t)n * 4u, // 1: vz scratch if vz_out == NULL
        (size_t)n * 4u,                   // 2: h_tot [ny][nx]
        (size_t)n * 4u,                   // 3: t_tmp1 [ny][nx] or [nx][ny]
        (size_t)n * 4u,                   // 4: t_tmp2 [nx][ny]
        (size_t)n * 4u,                   // 5: vz_T [nx][ny]
        (size_t)n * 4u,                   // 6: h_tot_T [nx][ny]
        (size_t)n_blks * 12u * 4u + (size_t)nx * 8u, // 7: red_part + q_part
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 8u);
    if (sc_st != BM_OK) return sc_st;

    const float rho = params->rho == 0.0f ? 3300.0f : params->rho;
    const float cp = params->cp == 0.0f ? 1250.0f : params->cp;
    const float kcond = params->k_cond == 0.0f ? 3.0f : params->k_cond;
    const float rcp = rho * cp, kap = kcond / rcp;
    const float dip = params->dip_rad == 0.0f ? (0.25f * GEO_PI_F) : params->dip_rad;
    const float sw = params->shear_width == 0.0f ? (2.0f * params->dz) : params->shear_width;

    GeoSubP sp;
    memset(&sp, 0, sizeof sp);
    sp.nx = nx; sp.ny = ny; sp.n_steps = params->n_steps;
    sp.mask = ((params->flags & BM_GEODYN_SUB_FLAG_CUSTOM_VEL) ? 1u : 0u) |
              ((params->flags & BM_GEODYN_SUB_FLAG_ZERO_VEL) ? 2u : 0u) |
              (h_rad_in.buf ? 4u : 0u) | (vx_out.buf ? 8u : 0u) |
              (vz_out.buf ? 16u : 0u) | (heat_flux_out.buf ? 32u : 0u) |
              (slab_geotherm_out.buf ? 64u : 0u) |
              (sub_summary_out.buf ? 128u : 0u) |
              ((need_met || summary.buf != NULL) ? 256u : 0u);
    for (int i = 0; i < 4; i++) sp.bc[i] = params->bc_type[i];
    sp.dx = params->dx; sp.dz = params->dz; sp.dt = params->dt;
    sp.rho = rho; sp.cp = cp; sp.k_cond = kcond; sp.dip = dip;
    sp.v_slab = params->v_slab; sp.h_op = params->h_override;
    sp.shear_tau = params->shear_tau; sp.shear_w = sw;
    sp.h_rad_u = params->h_rad_uniform;
    sp.rx = (kap * params->dt) / (params->dx * params->dx);
    sp.rz = (kap * params->dt) / (params->dz * params->dz);
    sp.dtdx = params->dt / params->dx;
    sp.dtdz = params->dt / params->dz;
    sp.half_dt_rcp = 0.5f * (params->dt / rcp);

    id<MTLBuffer> b_ti = (__bridge id<MTLBuffer>)temp_in.buf;
    id<MTLBuffer> b_hr = h_rad_in.buf ? (__bridge id<MTLBuffer>)h_rad_in.buf : b_ti;
    size_t hr_o = h_rad_in.buf ? h_rad_in.off : temp_in.off;
    id<MTLBuffer> b_vxi = vx_in.buf ? (__bridge id<MTLBuffer>)vx_in.buf : b_ti;
    size_t vxi_o = vx_in.buf ? vx_in.off : temp_in.off;
    id<MTLBuffer> b_vzi = vz_in.buf ? (__bridge id<MTLBuffer>)vz_in.buf : b_ti;
    size_t vzi_o = vz_in.buf ? vz_in.off : temp_in.off;
    id<MTLBuffer> b_to = (__bridge id<MTLBuffer>)temp_out.buf;
    id<MTLBuffer> b_vx = vx_out.buf ? (__bridge id<MTLBuffer>)vx_out.buf : slot->bufs[0];
    size_t vx_o = vx_out.buf ? vx_out.off : 0u;
    id<MTLBuffer> b_vz = vz_out.buf ? (__bridge id<MTLBuffer>)vz_out.buf : slot->bufs[1];
    size_t vz_o = vz_out.buf ? vz_out.off : 0u;
    id<MTLBuffer> b_ht = slot->bufs[2];
    id<MTLBuffer> b_t1 = slot->bufs[3];
    id<MTLBuffer> b_t2 = slot->bufs[4];
    id<MTLBuffer> b_vzt = slot->bufs[5];
    id<MTLBuffer> b_htt = slot->bufs[6];
    id<MTLBuffer> b_red = slot->bufs[7];
    size_t q_off = (size_t)n_blks * 12u * 4u;
    id<MTLBuffer> b_hf = heat_flux_out.buf ? (__bridge id<MTLBuffer>)heat_flux_out.buf : b_t1;
    size_t hf_o = heat_flux_out.buf ? heat_flux_out.off : 0u;
    id<MTLBuffer> b_sg = slab_geotherm_out.buf ? (__bridge id<MTLBuffer>)slab_geotherm_out.buf : b_t1;
    size_t sg_o = slab_geotherm_out.buf ? slab_geotherm_out.off : 0u;
    id<MTLBuffer> b_ss = sub_summary_out.buf ? (__bridge id<MTLBuffer>)sub_summary_out.buf : b_t1;
    size_t ss_o = sub_summary_out.buf ? sub_summary_out.off : 0u;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(GeoStatHost) / 4u));

    [enc setComputePipelineState:cache->pso[PSO_SUB_INIT]];
    [enc setBuffer:b_ti offset:temp_in.off atIndex:0];
    [enc setBuffer:b_hr offset:hr_o atIndex:1];
    [enc setBuffer:b_vxi offset:vxi_o atIndex:2];
    [enc setBuffer:b_vzi offset:vzi_o atIndex:3];
    [enc setBuffer:b_to offset:temp_out.off atIndex:4];
    [enc setBuffer:b_vx offset:vx_o atIndex:5];
    [enc setBuffer:b_vz offset:vz_o atIndex:6];
    [enc setBuffer:b_ht offset:0 atIndex:7];
    [enc setBuffer:st_buf offset:0 atIndex:8];
    [enc setBytes:&sp length:sizeof sp atIndex:9];
    enc_2d(enc, cache->pso[PSO_SUB_INIT], nx, ny, 16u, 16u);

    // Pre-transpose vz and h_tot ONCE before time loop
    uint32_t d_xy[2] = {nx, ny}, d_yx[2] = {ny, nx};
    [enc setComputePipelineState:cache->pso[PSO_F32_TRANSPOSE]];
    [enc setBuffer:b_vz offset:vz_o atIndex:0];
    [enc setBuffer:b_vzt offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:d_xy length:sizeof d_xy atIndex:3];
    enc_2d(enc, cache->pso[PSO_F32_TRANSPOSE], nx, ny, 16u, 16u);

    [enc setBuffer:b_ht offset:0 atIndex:0];
    [enc setBuffer:b_htt offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:d_xy length:sizeof d_xy atIndex:3];
    enc_2d(enc, cache->pso[PSO_F32_TRANSPOSE], nx, ny, 16u, 16u);

    typedef struct {
        uint32_t n_len, n_rows, bc_lo, bc_hi;
        float r_diff, dt_dh, half_dt_rcp, pad0;
    } GeoAdiPHost;
    GeoAdiPHost ap_x = {nx, ny, sp.bc[0], sp.bc[1], sp.rx, sp.dtdx, sp.half_dt_rcp, 0.0f};
    GeoAdiPHost ap_z = {ny, nx, sp.bc[2], sp.bc[3], sp.rz, sp.dtdz, sp.half_dt_rcp, 0.0f};

    for (uint32_t step = 0u; step < params->n_steps; step++) {
        // X-sweep: b_to [ny][nx] -> b_t1 [ny][nx]
        [enc setComputePipelineState:cache->pso[PSO_SUB_ADI_PCR]];
        [enc setBuffer:b_to offset:temp_out.off atIndex:0];
        [enc setBuffer:b_t1 offset:0 atIndex:1];
        [enc setBuffer:b_vx offset:vx_o atIndex:2];
        [enc setBuffer:b_ht offset:0 atIndex:3];
        [enc setBuffer:st_buf offset:0 atIndex:4];
        [enc setBytes:&ap_x length:sizeof ap_x atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ny, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        // Transpose b_t1 [ny][nx] -> b_t2 [nx][ny]
        [enc setComputePipelineState:cache->pso[PSO_F32_TRANSPOSE]];
        [enc setBuffer:b_t1 offset:0 atIndex:0];
        [enc setBuffer:b_t2 offset:0 atIndex:1];
        [enc setBuffer:st_buf offset:0 atIndex:2];
        [enc setBytes:d_xy length:sizeof d_xy atIndex:3];
        enc_2d(enc, cache->pso[PSO_F32_TRANSPOSE], nx, ny, 16u, 16u);

        // Z-sweep: b_t2 [nx][ny] -> b_t1 [nx][ny]
        [enc setComputePipelineState:cache->pso[PSO_SUB_ADI_PCR]];
        [enc setBuffer:b_t2 offset:0 atIndex:0];
        [enc setBuffer:b_t1 offset:0 atIndex:1];
        [enc setBuffer:b_vzt offset:0 atIndex:2];
        [enc setBuffer:b_htt offset:0 atIndex:3];
        [enc setBuffer:st_buf offset:0 atIndex:4];
        [enc setBytes:&ap_z length:sizeof ap_z atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nx, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

        // Transpose back b_t1 [nx][ny] -> b_to [ny][nx]
        [enc setComputePipelineState:cache->pso[PSO_F32_TRANSPOSE]];
        [enc setBuffer:b_t1 offset:0 atIndex:0];
        [enc setBuffer:b_to offset:temp_out.off atIndex:1];
        [enc setBuffer:st_buf offset:0 atIndex:2];
        [enc setBytes:d_yx length:sizeof d_yx atIndex:3];
        enc_2d(enc, cache->pso[PSO_F32_TRANSPOSE], ny, nx, 16u, 16u);
    }

    if ((sp.mask & (32u | 64u | 128u | 256u)) != 0u) {
        uint32_t mdim = nx > ny ? nx : ny;
        [enc setComputePipelineState:cache->pso[PSO_SUB_HF_GEO]];
        [enc setBuffer:b_to offset:temp_out.off atIndex:0];
        [enc setBuffer:b_hf offset:hf_o atIndex:1];
        [enc setBuffer:b_sg offset:sg_o atIndex:2];
        [enc setBuffer:b_red offset:q_off atIndex:3];
        [enc setBuffer:st_buf offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof sp atIndex:5];
        enc_1d(enc, cache->pso[PSO_SUB_HF_GEO], mdim, 256u);
    }

    [enc setComputePipelineState:cache->pso[PSO_SUB_RED_PART]];
    [enc setBuffer:b_ti offset:temp_in.off atIndex:0];
    [enc setBuffer:b_to offset:temp_out.off atIndex:1];
    [enc setBuffer:b_ht offset:0 atIndex:2];
    [enc setBuffer:b_red offset:0 atIndex:3];
    [enc setBuffer:st_buf offset:0 atIndex:4];
    [enc setBytes:&sp length:sizeof sp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if ((sp.mask & (128u | 256u)) != 0u) {
        [enc setComputePipelineState:cache->pso[PSO_SUB_RED_FIN]];
        [enc setBuffer:b_red offset:0 atIndex:0];
        [enc setBuffer:b_red offset:q_off atIndex:1];
        [enc setBuffer:b_ss offset:ss_o atIndex:2];
        [enc setBuffer:st_buf offset:0 atIndex:3];
        [enc setBytes:&sp length:sizeof sp atIndex:4];
        [enc setBytes:&n_blks length:sizeof n_blks atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, n, n);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_geodyn_subduction_f32_encode(
    bm_gpu_geodyn *ctx, void *cb_ptr, bm_geodyn_buf temp_in,
    bm_geodyn_buf h_rad_in, bm_geodyn_buf vx_in, bm_geodyn_buf vz_in,
    bm_geodyn_buf temp_out, bm_geodyn_buf vx_out, bm_geodyn_buf vz_out,
    bm_geodyn_buf heat_flux_out, bm_geodyn_buf slab_geotherm_out,
    bm_geodyn_buf sub_summary_out, bm_geodyn_buf summary,
    const bm_geodyn_subduction_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_subduction_bufs(
            ctx->dev, temp_in, h_rad_in, vx_in, vz_in, temp_out, vx_out,
            vz_out, heat_flux_out, slab_geotherm_out, sub_summary_out, summary,
            params, NULL);
        if (st != BM_OK) return st;
        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        st = subduction_encode_core(ctx, cb, slot, temp_in, h_rad_in, vx_in,
                                    vz_in, temp_out, vx_out, vz_out,
                                    heat_flux_out, slab_geotherm_out,
                                    sub_summary_out, summary, params,
                                    summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return st;
    }
}

bm_status bm_gpu_geodyn_subduction_f32(
    bm_gpu_geodyn *ctx, bm_geodyn_buf temp_in, bm_geodyn_buf h_rad_in,
    bm_geodyn_buf vx_in, bm_geodyn_buf vz_in, bm_geodyn_buf temp_out,
    bm_geodyn_buf vx_out, bm_geodyn_buf vz_out, bm_geodyn_buf heat_flux_out,
    bm_geodyn_buf slab_geotherm_out, bm_geodyn_buf sub_summary_out,
    const bm_geodyn_subduction_params *params, bm_geodyn_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_geodyn_buf no_sum = {NULL, 0u};
        bm_status st = validate_subduction_bufs(
            ctx->dev, temp_in, h_rad_in, vx_in, vz_in, temp_out, vx_out,
            vz_out, heat_flux_out, slab_geotherm_out, sub_summary_out, no_sum,
            params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GEODYN_CPU || ctx->mode == BM_GEODYN_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t n = params->nx * params->ny;
        bm_geodyn_mode eff = ctx->mode;
        if (eff == BM_GEODYN_AUTO) {
            eff = (!any_priv && n < 2048u) ? BM_GEODYN_CPU : BM_GEODYN_GPU;
        } else if (eff == BM_GEODYN_HETERO) {
            eff = BM_GEODYN_GPU;
        }
        if (eff == BM_GEODYN_CPU) {
            return bm_cpu_geodyn_subduction_f32(
                shared_f32_ro(temp_in), shared_f32_ro(h_rad_in),
                shared_f32_ro(vx_in), shared_f32_ro(vz_in),
                shared_f32_rw(temp_out), shared_f32_rw(vx_out),
                shared_f32_rw(vz_out), shared_f32_rw(heat_flux_out),
                shared_f32_rw(slab_geotherm_out), shared_f32_rw(sub_summary_out),
                params, info);
        }
        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->mu); return BM_ERR_METAL; }
        st = subduction_encode_core(ctx, cb, slot, temp_in, h_rad_in, vx_in,
                                    vz_in, temp_out, vx_out, vz_out,
                                    heat_flux_out, slab_geotherm_out,
                                    sub_summary_out, no_sum, params,
                                    info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->mu); return st; }
        uint64_t gns = 0ull;
        st = commit_and_wait(cb, slot, &gns);
        if (st == BM_OK && info != NULL) {
            GeoStatHost *hs = (GeoStatHost *)slot->st_buf.contents;
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->iters_used = hs->max_iters;
            info->total_value = (double)hs->total_val;
            info->aux_value = (double)hs->aux_val;
            info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, 0.0, 0.0, n);
            info->output_peak = (double)hs->peak_val;
            info->gpu_ns = (double)gns;
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return st;
    }
}

// ===========================================================================
// PILLAR 5: Batched Viscoelastic + R&S Friction (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_viscoelastic_bufs(
    id<MTLDevice> dev, bm_geodyn_buf patch_cfg_in, bm_geodyn_buf strain_rate_in,
    bm_geodyn_buf stress_out, bm_geodyn_buf mu_out, bm_geodyn_buf vel_out,
    bm_geodyn_buf state_out, bm_geodyn_buf summary,
    const bm_geodyn_viscoelastic_params *params, int *any_priv_out)
{
    bm_status st = bm_geodyn_viscoelastic_params_check(params);
    if (st != BM_OK) return st;
    const size_t B = params->batch, Nt = params->n_steps, bt = B * Nt * 4u;
    id<MTLBuffer> b_cfg = (__bridge id<MTLBuffer>)patch_cfg_in.buf;
    id<MTLBuffer> b_sr = (__bridge id<MTLBuffer>)strain_rate_in.buf;
    id<MTLBuffer> b_so = (__bridge id<MTLBuffer>)stress_out.buf;
    id<MTLBuffer> b_mo = (__bridge id<MTLBuffer>)mu_out.buf;
    id<MTLBuffer> b_vo = (__bridge id<MTLBuffer>)vel_out.buf;
    id<MTLBuffer> b_st = (__bridge id<MTLBuffer>)state_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_cfg, patch_cfg_in.off, B * BM_GEODYN_VISCO_CFG_STRIDE * 4u) ||
        !check_range(dev, b_so, stress_out.off, bt) ||
        !check_range(dev, b_mo, mu_out.off, bt)) {
        return BM_ERR_ARG;
    }
    if (b_sr != nil && !check_range(dev, b_sr, strain_rate_in.off, bt)) return BM_ERR_ARG;
    if (b_vo != nil && !check_range(dev, b_vo, vel_out.off, bt)) return BM_ERR_ARG;
    if (b_st != nil && !check_range(dev, b_st, state_out.off,
                                    B * BM_GEODYN_VISCO_STATE_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, GEO_SUM_BYTES)) return BM_ERR_ARG;

    geo_mtl_range ins[2] = {
        {b_cfg, patch_cfg_in.off, B * BM_GEODYN_VISCO_CFG_STRIDE * 4u},
        {b_sr, strain_rate_in.off, b_sr ? bt : 0u},
    };
    geo_mtl_range outs[5] = {
        {b_so, stress_out.off, bt},
        {b_mo, mu_out.off, bt},
        {b_vo, vel_out.off, b_vo ? bt : 0u},
        {b_st, state_out.off, b_st ? B * BM_GEODYN_VISCO_STATE_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? GEO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_cfg) || is_private_buf(b_sr) ||
                        is_private_buf(b_so) || is_private_buf(b_mo) ||
                        is_private_buf(b_vo) || is_private_buf(b_st) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status viscoelastic_encode_core(
    bm_gpu_geodyn *ctx, id<MTLCommandBuffer> cb, BmGeoScratchSlot *slot,
    bm_geodyn_buf patch_cfg_in, bm_geodyn_buf strain_rate_in,
    bm_geodyn_buf stress_out, bm_geodyn_buf mu_out, bm_geodyn_buf vel_out,
    bm_geodyn_buf state_out, bm_geodyn_buf summary,
    const bm_geodyn_viscoelastic_params *params, uint32_t b0, uint32_t b1,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGeoPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_VISCO_EVAL], 64u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nb = b1 - b0;
    const uint32_t ntg = div_up(nb, 64u);
    size_t needs[1] = {need_met ? (size_t)ntg * 5u * 4u : 64u};
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 1u);
    if (sc_st != BM_OK) return sc_st;

    const int al16 = ((stress_out.off & 15u) == 0u) &&
                     ((mu_out.off & 15u) == 0u) &&
                     (vel_out.buf == NULL || (vel_out.off & 15u) == 0u);
    GeoViscoP vp;
    memset(&vp, 0, sizeof vp);
    vp.b0 = b0; vp.b1 = b1; vp.nt = params->n_steps;
    vp.max_nwt = params->max_newton == 0u ? 6u : params->max_newton;
    vp.flags = params->flags;
    vp.mask = (strain_rate_in.buf ? 1u : 0u) | (vel_out.buf ? 2u : 0u) |
              (state_out.buf ? 4u : 0u) | (need_met ? 8u : 0u) |
              (al16 ? 16u : 0u);
    vp.dt = params->dt;
    vp.rad_damp = params->rad_damping == 0.0f ? 5.0e6f : params->rad_damping;

    id<MTLBuffer> b_cfg = (__bridge id<MTLBuffer>)patch_cfg_in.buf;
    id<MTLBuffer> b_sr = strain_rate_in.buf ? (__bridge id<MTLBuffer>)strain_rate_in.buf : b_cfg;
    size_t sr_o = strain_rate_in.buf ? strain_rate_in.off : patch_cfg_in.off;
    id<MTLBuffer> b_so = (__bridge id<MTLBuffer>)stress_out.buf;
    id<MTLBuffer> b_mo = (__bridge id<MTLBuffer>)mu_out.buf;
    id<MTLBuffer> b_vo = vel_out.buf ? (__bridge id<MTLBuffer>)vel_out.buf : b_so;
    size_t vo_o = vel_out.buf ? vel_out.off : stress_out.off;
    id<MTLBuffer> b_st = state_out.buf ? (__bridge id<MTLBuffer>)state_out.buf : b_so;
    size_t st_o = state_out.buf ? state_out.off : stress_out.off;
    id<MTLBuffer> st_buf = slot->st_buf;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(GeoStatHost) / 4u));

    [enc setComputePipelineState:cache->pso[PSO_VISCO_EVAL]];
    [enc setBuffer:b_cfg offset:patch_cfg_in.off atIndex:0];
    [enc setBuffer:b_sr offset:sr_o atIndex:1];
    [enc setBuffer:b_so offset:stress_out.off atIndex:2];
    [enc setBuffer:b_mo offset:mu_out.off atIndex:3];
    [enc setBuffer:b_vo offset:vo_o atIndex:4];
    [enc setBuffer:b_st offset:st_o atIndex:5];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:6];
    [enc setBuffer:st_buf offset:0 atIndex:7];
    [enc setBytes:&vp length:sizeof vp atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    if (need_met) {
        uint32_t rmeta[4] = {ntg, 0u, params->n_steps, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, nb, nb);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_geodyn_viscoelastic_f32_encode(
    bm_gpu_geodyn *ctx, void *cb_ptr, bm_geodyn_buf patch_cfg_in,
    bm_geodyn_buf strain_rate_in, bm_geodyn_buf stress_out,
    bm_geodyn_buf mu_out, bm_geodyn_buf vel_out, bm_geodyn_buf state_out,
    bm_geodyn_buf summary, const bm_geodyn_viscoelastic_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_viscoelastic_bufs(
            ctx->dev, patch_cfg_in, strain_rate_in, stress_out, mu_out,
            vel_out, state_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        st = viscoelastic_encode_core(ctx, cb, slot, patch_cfg_in,
                                      strain_rate_in, stress_out, mu_out,
                                      vel_out, state_out, summary, params, 0u,
                                      params->batch, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return st;
    }
}

bm_status bm_gpu_geodyn_viscoelastic_f32(
    bm_gpu_geodyn *ctx, bm_geodyn_buf patch_cfg_in,
    bm_geodyn_buf strain_rate_in, bm_geodyn_buf stress_out,
    bm_geodyn_buf mu_out, bm_geodyn_buf vel_out, bm_geodyn_buf state_out,
    const bm_geodyn_viscoelastic_params *params, bm_geodyn_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_geodyn_buf no_sum = {NULL, 0u};
        bm_status st = validate_viscoelastic_bufs(
            ctx->dev, patch_cfg_in, strain_rate_in, stress_out, mu_out,
            vel_out, state_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GEODYN_CPU || ctx->mode == BM_GEODYN_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t B = params->batch, Nt = params->n_steps;
        bm_geodyn_mode eff = ctx->mode;
        if (eff == BM_GEODYN_AUTO) {
            if (any_priv) eff = BM_GEODYN_GPU;
            else if ((uint64_t)B * Nt < 16384ull) eff = BM_GEODYN_CPU;
            else eff = BM_GEODYN_HETERO;
        }
        if (eff == BM_GEODYN_CPU) {
            return bm_cpu_geodyn_viscoelastic_f32(
                shared_f32_ro(patch_cfg_in), shared_f32_ro(strain_rate_in),
                shared_f32_rw(stress_out), shared_f32_rw(mu_out),
                shared_f32_rw(vel_out), shared_f32_rw(state_out), params, info);
        }

        uint32_t split = B;
        int probe = 0;
        uint64_t hkey = geo_hetero_key(5u, B, Nt,
                                       params->flags | (vel_out.buf ? 16u : 0u));
        if (eff == BM_GEODYN_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_geodyn_viscoelastic_f32(
                    shared_f32_ro(patch_cfg_in), shared_f32_ro(strain_rate_in),
                    shared_f32_rw(stress_out), shared_f32_rw(mu_out),
                    shared_f32_rw(vel_out), shared_f32_rw(state_out), params,
                    info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) hetero_record(ctx, hkey, probe, 0u, 0ull, B, c1 - c0, 0);
                return st;
            } else if (frac < 1.0) {
                geo_out_stride ostrs[4] = {
                    {stress_out, (uint64_t)Nt * 4u},
                    {mu_out, (uint64_t)Nt * 4u},
                    {vel_out, vel_out.buf ? (uint64_t)Nt * 4u : 0u},
                    {state_out, state_out.buf ? BM_GEODYN_VISCO_STATE_STRIDE * 4u : 0u},
                };
                uint32_t s = choose_aligned_split_multi(B, frac, ostrs, 4u);
                if (s > 0u && s < B) split = s;
            }
        }

        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->mu); return BM_ERR_METAL; }
        st = viscoelastic_encode_core(ctx, cb, slot, patch_cfg_in,
                                      strain_rate_in, stress_out, mu_out,
                                      vel_out, state_out, no_sum, params, 0u,
                                      split, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->mu); return st; }

        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < B) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_geodyn_cpu_viscoelastic_range(
                shared_f32_ro(patch_cfg_in), shared_f32_ro(strain_rate_in),
                shared_f32_rw(stress_out), shared_f32_rw(mu_out),
                shared_f32_rw(vel_out), shared_f32_rw(state_out), params,
                split, B, &c_tot, &c_aux, &c_sc, &c_ss, &c_pk);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_already_done = (split < B && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0;
        bm_status gst = (!waited || cb.status == MTLCommandBufferStatusError)
                            ? BM_ERR_METAL
                            : flags_to_status(((GeoStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_GEODYN_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, B - split, c_ns,
                              gpu_already_done);
            }
            if (info != NULL) {
                GeoStatHost *hs = (GeoStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = B - split;
                info->iters_used = Nt;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value = (double)hs->aux_val + c_aux;
                info->output_rms =
                    merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss, B);
                info->output_peak =
                    (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 6: Spectral GIA & Viscoelastic Sea-Level Equation (GPU / AUTO / CPU)
// ===========================================================================

static bm_status validate_gia_bufs(
    id<MTLDevice> dev, bm_geodyn_buf ice_load_in, bm_geodyn_buf ice_scale_in,
    bm_geodyn_buf ocean_mask_in, bm_geodyn_buf uplift_out,
    bm_geodyn_buf geoid_out, bm_geodyn_buf rsl_out, bm_geodyn_buf horiz_u_out,
    bm_geodyn_buf horiz_v_out, bm_geodyn_buf gia_summary_out,
    bm_geodyn_buf summary, const bm_geodyn_gia_params *params,
    int *any_priv_out)
{
    bm_status st = bm_geodyn_gia_params_check(params);
    if (st != BM_OK) return st;
    const size_t n = (size_t)params->nx * params->ny;
    const size_t nt = params->n_steps;
    const int tv_ice = (params->flags & BM_GEODYN_GIA_FLAG_TIME_VARYING_ICE) != 0u;
    const size_t ice_bytes = (tv_ice ? nt * n : n) * 4u;

    id<MTLBuffer> b_ice = (__bridge id<MTLBuffer>)ice_load_in.buf;
    id<MTLBuffer> b_isc = (__bridge id<MTLBuffer>)ice_scale_in.buf;
    id<MTLBuffer> b_oc = (__bridge id<MTLBuffer>)ocean_mask_in.buf;
    id<MTLBuffer> b_up = (__bridge id<MTLBuffer>)uplift_out.buf;
    id<MTLBuffer> b_ge = (__bridge id<MTLBuffer>)geoid_out.buf;
    id<MTLBuffer> b_rs = (__bridge id<MTLBuffer>)rsl_out.buf;
    id<MTLBuffer> b_hu = (__bridge id<MTLBuffer>)horiz_u_out.buf;
    id<MTLBuffer> b_hv = (__bridge id<MTLBuffer>)horiz_v_out.buf;
    id<MTLBuffer> b_gs = (__bridge id<MTLBuffer>)gia_summary_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_ice, ice_load_in.off, ice_bytes) ||
        !check_range(dev, b_up, uplift_out.off, n * 4u) ||
        !check_range(dev, b_ge, geoid_out.off, n * 4u) ||
        !check_range(dev, b_rs, rsl_out.off, n * 4u)) {
        return BM_ERR_ARG;
    }
    if (!tv_ice && b_isc != nil && !check_range(dev, b_isc, ice_scale_in.off, nt * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_oc != nil && !check_range(dev, b_oc, ocean_mask_in.off, n * 4u)) return BM_ERR_ARG;
    if (b_hu != nil && !check_range(dev, b_hu, horiz_u_out.off, n * 4u)) return BM_ERR_ARG;
    if (b_hv != nil && !check_range(dev, b_hv, horiz_v_out.off, n * 4u)) return BM_ERR_ARG;
    if (b_gs != nil && !check_range(dev, b_gs, gia_summary_out.off,
                                    BM_GEODYN_GIA_SUM_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, GEO_SUM_BYTES)) return BM_ERR_ARG;

    geo_mtl_range ins[3] = {
        {b_ice, ice_load_in.off, ice_bytes},
        {b_isc, ice_scale_in.off, (!tv_ice && b_isc) ? nt * 4u : 0u},
        {b_oc, ocean_mask_in.off, b_oc ? n * 4u : 0u},
    };
    geo_mtl_range outs[7] = {
        {b_up, uplift_out.off, n * 4u},
        {b_ge, geoid_out.off, n * 4u},
        {b_rs, rsl_out.off, n * 4u},
        {b_hu, horiz_u_out.off, b_hu ? n * 4u : 0u},
        {b_hv, horiz_v_out.off, b_hv ? n * 4u : 0u},
        {b_gs, gia_summary_out.off, b_gs ? BM_GEODYN_GIA_SUM_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? GEO_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf(b_ice) || (!tv_ice && is_private_buf(b_isc)) ||
            is_private_buf(b_oc) || is_private_buf(b_up) || is_private_buf(b_ge) ||
            is_private_buf(b_rs) || is_private_buf(b_hu) || is_private_buf(b_hv) ||
            is_private_buf(b_gs) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status gia_encode_core(
    bm_gpu_geodyn *ctx, id<MTLCommandBuffer> cb, BmGeoScratchSlot *slot,
    bm_geodyn_buf ice_load_in, bm_geodyn_buf ice_scale_in,
    bm_geodyn_buf ocean_mask_in, bm_geodyn_buf uplift_out,
    bm_geodyn_buf geoid_out, bm_geodyn_buf rsl_out, bm_geodyn_buf horiz_u_out,
    bm_geodyn_buf horiz_v_out, bm_geodyn_buf gia_summary_out,
    bm_geodyn_buf summary, const bm_geodyn_gia_params *params, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGeoPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_fits_sg32(cache->pso[PSO_GIA_VAL_OC], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_GIA_OC_FIN], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_GIA_FFT_FWD_ROWS], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_GIA_ICE_FIN], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_GIA_COL_SPEC_IFFT], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_GIA_IFFT_ROWS_UNPACK], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_GIA_CEUST_FIN], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_GIA_SLE_UPD], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_GIA_RED_PART], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_GIA_RED_FIN], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_FFT_ROWS_C32], 256u) ||
        !pso_fits_sg32(cache->pso[PSO_CPX_TRANSPOSE], 256u)) {
        return BM_ERR_METAL;
    }

    const uint32_t nx = params->nx, ny = params->ny, n = nx * ny;
    const uint32_t half_cols = (nx >> 1u) + 1u;
    const uint32_t half_n = half_cols * ny;
    const uint32_t nt = params->n_steps;
    const uint32_t n_sle = params->n_sle_iters == 0u ? 1u : params->n_sle_iters;
    const int two_mode = params->eta_2 > 0.0f;
    const int want_horiz = (horiz_u_out.buf != NULL || horiz_v_out.buf != NULL);
    const uint32_t n_blks = red_blocks(n);
    const size_t red_sz = (size_t)n_blks * 8u * 4u > (size_t)ny * 8u
                              ? (size_t)n_blks * 8u * 4u
                              : (size_t)ny * 8u;

    size_t needs[8] = {
        128u,                                  // 0: GeoGiaRed
        red_sz,                                // 1: red_part / oc_part / ice_part
        (size_t)n_blks * 2u * 4u,              // 2: wtr_part
        (size_t)n * 8u,                        // 3: cpx1 (also holds half_cpx1)
        (size_t)n * 8u,                        // 4: cpx2 (also holds full_cpx2)
        (size_t)half_n * 8u,                   // 5: m1 [nx/2+1][ny]
        two_mode ? (size_t)half_n * 8u : 64u,  // 6: m2 [nx/2+1][ny]
        want_horiz ? (size_t)n * 8u : 64u,     // 7: horiz_cpx [nx][ny]
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 8u);
    if (sc_st != BM_OK) return sc_st;

    const float rho_i = params->rho_ice == 0.0f ? 917.0f : params->rho_ice;
    const float rho_w = params->rho_water == 0.0f ? 1025.0f : params->rho_water;
    const float rho_m = params->rho_mantle == 0.0f ? 3300.0f : params->rho_mantle;
    const float grav = params->gravity == 0.0f ? 9.81f : params->gravity;
    const float grav_G = params->grav_G == 0.0f ? 6.67430e-11f : params->grav_G;
    const float eta1 = params->eta_1 == 0.0f ? 1.0e21f : params->eta_1;
    const float w1 = two_mode ? (params->mode_w1 == 0.0f ? 0.5f : params->mode_w1) : 1.0f;
    const int tv_ice = (params->flags & BM_GEODYN_GIA_FLAG_TIME_VARYING_ICE) != 0u;
    const int has_sc = (!tv_ice && ice_scale_in.buf != NULL);

    GeoGiaP gp;
    memset(&gp, 0, sizeof gp);
    gp.nx = nx; gp.ny = ny; gp.nt = nt; gp.n_sle = n_sle;
    gp.mask = (tv_ice ? 1u : 0u) | (has_sc ? 2u : 0u) |
              (ocean_mask_in.buf ? 4u : 0u) | (two_mode ? 8u : 0u) |
              ((params->flags & BM_GEODYN_GIA_FLAG_UNIFORM_TAU) ? 16u : 0u) |
              (horiz_u_out.buf ? 32u : 0u) | (horiz_v_out.buf ? 64u : 0u) |
              (gia_summary_out.buf ? 128u : 0u) |
              ((need_met || summary.buf != NULL) ? 256u : 0u);
    gp.lx = params->lx; gp.ly = params->ly; gp.dt = params->dt;
    gp.rho_i = rho_i; gp.rho_w = rho_w; gp.rho_m = rho_m;
    gp.grav = grav; gp.grav_G = grav_G; gp.rig_d = params->rigidity_d;
    gp.eta1 = eta1; gp.eta2 = params->eta_2;
    gp.w1 = w1; gp.w2 = two_mode ? (1.0f - w1) : 0.0f;
    gp.tau_c = params->tau_const; gp.h_el = params->h_elastic;
    gp.l_rat = params->l_horiz_ratio == 0.0f ? 0.3f : params->l_horiz_ratio;
    gp.dkx = GEO_TWO_PI_F / params->lx; gp.dky = GEO_TWO_PI_F / params->ly;
    gp.geoid_c = (GEO_TWO_PI_F * grav_G) / grav;

    id<MTLBuffer> b_ice = (__bridge id<MTLBuffer>)ice_load_in.buf;
    id<MTLBuffer> b_isc = has_sc ? (__bridge id<MTLBuffer>)ice_scale_in.buf : b_ice;
    size_t isc_o = has_sc ? ice_scale_in.off : ice_load_in.off;
    id<MTLBuffer> b_oc = ocean_mask_in.buf ? (__bridge id<MTLBuffer>)ocean_mask_in.buf : b_ice;
    size_t oc_o = ocean_mask_in.buf ? ocean_mask_in.off : ice_load_in.off;
    id<MTLBuffer> b_up = (__bridge id<MTLBuffer>)uplift_out.buf;
    id<MTLBuffer> b_ge = (__bridge id<MTLBuffer>)geoid_out.buf;
    id<MTLBuffer> b_rs = (__bridge id<MTLBuffer>)rsl_out.buf;
    id<MTLBuffer> b_hu = horiz_u_out.buf ? (__bridge id<MTLBuffer>)horiz_u_out.buf : b_up;
    size_t hu_o = horiz_u_out.buf ? horiz_u_out.off : uplift_out.off;
    id<MTLBuffer> b_hv = horiz_v_out.buf ? (__bridge id<MTLBuffer>)horiz_v_out.buf : b_up;
    size_t hv_o = horiz_v_out.buf ? horiz_v_out.off : uplift_out.off;
    id<MTLBuffer> b_gs = gia_summary_out.buf ? (__bridge id<MTLBuffer>)gia_summary_out.buf : slot->bufs[0];
    size_t gs_o = gia_summary_out.buf ? gia_summary_out.off : 0u;
    id<MTLBuffer> st_buf = slot->st_buf;
    id<MTLBuffer> gred_b = slot->bufs[0];
    id<MTLBuffer> red_b = slot->bufs[1];
    id<MTLBuffer> wtr_b = slot->bufs[2];
    id<MTLBuffer> cpx1 = slot->bufs[3];
    id<MTLBuffer> cpx2 = slot->bufs[4];
    id<MTLBuffer> m1_b = slot->bufs[5];
    id<MTLBuffer> m2_b = slot->bufs[6];
    id<MTLBuffer> hcpx = slot->bufs[7];

    const uint32_t logNx = geo_log2_pow2(nx);
    const uint32_t logNy = geo_log2_pow2(ny);
    const uint32_t logM = logNx - 1u;
    const uint32_t M = nx >> 1u;
    uint32_t tg_m = M <= 256u ? M : 256u; if (tg_m < 32u) tg_m = 32u;
    uint32_t tg_x = nx <= 256u ? nx : 256u; if (tg_x < 32u) tg_x = 32u;
    uint32_t tg_y = ny <= 256u ? ny : 256u; if (tg_y < 32u) tg_y = 32u;
    const size_t col_sm_bytes = (ny <= 1024u ? 2u : 1u) * (size_t)ny * 8u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, st_buf, 0u, (uint32_t)(sizeof(GeoStatHost) / 4u));
    enc_zero_buf(enc, cache, m1_b, 0u, half_n * 2u);
    if (two_mode) enc_zero_buf(enc, cache, m2_b, 0u, half_n * 2u);

    [enc setComputePipelineState:cache->pso[PSO_GIA_VAL_OC]];
    [enc setBuffer:b_ice offset:ice_load_in.off atIndex:0];
    [enc setBuffer:b_isc offset:isc_o atIndex:1];
    [enc setBuffer:b_oc offset:oc_o atIndex:2];
    [enc setBuffer:red_b offset:0 atIndex:3];
    [enc setBuffer:st_buf offset:0 atIndex:4];
    [enc setBytes:&gp length:sizeof gp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc setComputePipelineState:cache->pso[PSO_GIA_OC_FIN]];
    [enc setBuffer:red_b offset:0 atIndex:0];
    [enc setBuffer:gred_b offset:0 atIndex:1];
    [enc setBuffer:st_buf offset:0 atIndex:2];
    [enc setBytes:&n_blks length:sizeof n_blks atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    for (uint32_t step = 0u; step < nt; step++) {
        for (uint32_t sle = 0u; sle < n_sle; sle++) {
            gp.step = step;
            gp.sle = sle;
            gp.commit_mode = (sle + 1u == n_sle) ? 1u : 0u;

            // Pass 1: Fused build-load + R2C half-length row FFT -> cpx1[ny][nx/2 + 1]
            [enc setComputePipelineState:cache->pso[PSO_GIA_FFT_FWD_ROWS]];
            [enc setBuffer:b_ice offset:ice_load_in.off atIndex:0];
            [enc setBuffer:b_isc offset:isc_o atIndex:1];
            [enc setBuffer:b_oc offset:oc_o atIndex:2];
            [enc setBuffer:b_ge offset:geoid_out.off atIndex:3];
            [enc setBuffer:gred_b offset:0 atIndex:4];
            [enc setBuffer:cpx1 offset:0 atIndex:5];
            [enc setBuffer:red_b offset:0 atIndex:6];
            [enc setBuffer:st_buf offset:0 atIndex:7];
            [enc setBytes:&gp length:sizeof gp atIndex:8];
            [enc setBytes:&logM length:sizeof logM atIndex:9];
            [enc setThreadgroupMemoryLength:(size_t)M * 8u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(ny, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_m, 1u, 1u)];

            if (sle == 0u && (tv_ice || has_sc)) {
                [enc setComputePipelineState:cache->pso[PSO_GIA_ICE_FIN]];
                [enc setBuffer:red_b offset:0 atIndex:0];
                [enc setBuffer:gred_b offset:0 atIndex:1];
                [enc setBuffer:st_buf offset:0 atIndex:2];
                [enc setBytes:&ny length:sizeof ny atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }

            // Pass 2: Half-width transpose [ny][nx/2+1] -> cpx2[nx/2+1][ny] (writes into cpx2; use cpx1 as temp? No: cpx1 -> cpx2, wait col_spec reads cpx2 & writes cpx2!)
            // Wait: col_spec reads half_cpx2[0..M] and writes full_cpx2[0..nx-1]!
            // To avoid write-after-read race across threadgroups (kx writes nx-kx), keep half_cpx2 in cpx1?
            // cpx1 holds [ny][M+1] -> transpose into cpx2[M+1][ny] -> col_spec reads cpx2[0..M] and writes cpx1[0..nx-1]!
            // Then transpose2 transposes cpx1[nx][ny] -> cpx2[ny][nx], and ifft_rows reads cpx2[ny][nx]!
            uint32_t d_fwd[2] = {half_cols, ny};
            [enc setComputePipelineState:cache->pso[PSO_CPX_TRANSPOSE]];
            [enc setBuffer:cpx1 offset:0 atIndex:0];
            [enc setBuffer:cpx2 offset:0 atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:d_fwd length:sizeof d_fwd atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(half_cols, 16u), div_up(ny, 16u), 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

            // Pass 3: Fused Forward Col-FFT + Spectral Normal-Mode Update + Inverse Col-IFFT (cpx2 -> cpx1)
            [enc setComputePipelineState:cache->pso[PSO_GIA_COL_SPEC_IFFT]];
            [enc setBuffer:cpx2 offset:0 atIndex:0];
            [enc setBuffer:cpx1 offset:0 atIndex:1];
            [enc setBuffer:m1_b offset:0 atIndex:2];
            [enc setBuffer:m2_b offset:0 atIndex:3];
            [enc setBuffer:hcpx offset:0 atIndex:4];
            [enc setBuffer:st_buf offset:0 atIndex:5];
            [enc setBytes:&gp length:sizeof gp atIndex:6];
            [enc setBytes:&logNy length:sizeof logNy atIndex:7];
            [enc setThreadgroupMemoryLength:col_sm_bytes atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(half_cols, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_y, 1u, 1u)];

            // Pass 4: Transpose cpx1[nx][ny] -> cpx2[ny][nx]
            uint32_t d_inv[2] = {ny, nx};
            [enc setComputePipelineState:cache->pso[PSO_CPX_TRANSPOSE]];
            [enc setBuffer:cpx1 offset:0 atIndex:0];
            [enc setBuffer:cpx2 offset:0 atIndex:1];
            [enc setBuffer:st_buf offset:0 atIndex:2];
            [enc setBytes:d_inv length:sizeof d_inv atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(ny, 16u), div_up(nx, 16u), 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

            // Pass 5: Fused Inverse Row-IFFT + Unpack (diff / geoid+uplift) + Ocean Integral
            [enc setComputePipelineState:cache->pso[PSO_GIA_IFFT_ROWS_UNPACK]];
            [enc setBuffer:cpx2 offset:0 atIndex:0];
            [enc setBuffer:b_oc offset:oc_o atIndex:1];
            [enc setBuffer:b_ge offset:geoid_out.off atIndex:2];
            [enc setBuffer:b_up offset:uplift_out.off atIndex:3];
            [enc setBuffer:red_b offset:0 atIndex:4];
            [enc setBuffer:st_buf offset:0 atIndex:5];
            [enc setBytes:&gp length:sizeof gp atIndex:6];
            [enc setBytes:&logNx length:sizeof logNx atIndex:7];
            [enc setThreadgroupMemoryLength:(size_t)nx * 8u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(ny, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];

            if (ocean_mask_in.buf != NULL) {
                [enc setComputePipelineState:cache->pso[PSO_GIA_CEUST_FIN]];
                [enc setBuffer:red_b offset:0 atIndex:0];
                [enc setBuffer:gred_b offset:0 atIndex:1];
                [enc setBuffer:st_buf offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof gp atIndex:3];
                [enc setBytes:&ny length:sizeof ny atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
        }
    }

    // Materialize final rsl_out and water-mass integral ONCE after time loop!
    gp.step = nt - 1u;
    gp.sle = n_sle - 1u;
    gp.commit_mode = 1u;
    [enc setComputePipelineState:cache->pso[PSO_GIA_SLE_UPD]];
    [enc setBuffer:b_oc offset:oc_o atIndex:0];
    [enc setBuffer:b_ge offset:geoid_out.off atIndex:1];
    [enc setBuffer:b_up offset:uplift_out.off atIndex:2];
    [enc setBuffer:b_rs offset:rsl_out.off atIndex:3];
    [enc setBuffer:gred_b offset:0 atIndex:4];
    [enc setBuffer:wtr_b offset:0 atIndex:5];
    [enc setBuffer:st_buf offset:0 atIndex:6];
    [enc setBytes:&gp length:sizeof gp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (want_horiz) {
        enc_fft2d_inv_from_transposed(enc, cache, hcpx, cpx1, st_buf, nx, ny);
        [enc setComputePipelineState:cache->pso[PSO_GIA_HORIZ_UNPACK]];
        [enc setBuffer:cpx1 offset:0 atIndex:0];
        [enc setBuffer:b_hu offset:hu_o atIndex:1];
        [enc setBuffer:b_hv offset:hv_o atIndex:2];
        [enc setBuffer:st_buf offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof gp atIndex:4];
        enc_1d(enc, cache->pso[PSO_GIA_HORIZ_UNPACK], n, 256u);
    }

    [enc setComputePipelineState:cache->pso[PSO_GIA_RED_PART]];
    [enc setBuffer:b_up offset:uplift_out.off atIndex:0];
    [enc setBuffer:b_ge offset:geoid_out.off atIndex:1];
    [enc setBuffer:b_rs offset:rsl_out.off atIndex:2];
    [enc setBuffer:red_b offset:0 atIndex:3];
    [enc setBuffer:st_buf offset:0 atIndex:4];
    [enc setBytes:&gp length:sizeof gp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_blks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if ((gp.mask & (128u | 256u)) != 0u) {
        [enc setComputePipelineState:cache->pso[PSO_GIA_RED_FIN]];
        [enc setBuffer:red_b offset:0 atIndex:0];
        [enc setBuffer:wtr_b offset:0 atIndex:1];
        [enc setBuffer:gred_b offset:0 atIndex:2];
        [enc setBuffer:b_gs offset:gs_o atIndex:3];
        [enc setBuffer:st_buf offset:0 atIndex:4];
        [enc setBytes:&gp length:sizeof gp atIndex:5];
        [enc setBytes:&n_blks length:sizeof n_blks atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    enc_write_summary_if_any(enc, cache, st_buf, summary, n, n);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_geodyn_gia_f32_encode(
    bm_gpu_geodyn *ctx, void *cb_ptr, bm_geodyn_buf ice_load_in,
    bm_geodyn_buf ice_scale_in, bm_geodyn_buf ocean_mask_in,
    bm_geodyn_buf uplift_out, bm_geodyn_buf geoid_out, bm_geodyn_buf rsl_out,
    bm_geodyn_buf horiz_u_out, bm_geodyn_buf horiz_v_out,
    bm_geodyn_buf gia_summary_out, bm_geodyn_buf summary,
    const bm_geodyn_gia_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_gia_bufs(
            ctx->dev, ice_load_in, ice_scale_in, ocean_mask_in, uplift_out,
            geoid_out, rsl_out, horiz_u_out, horiz_v_out, gia_summary_out,
            summary, params, NULL);
        if (st != BM_OK) return st;
        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        st = gia_encode_core(ctx, cb, slot, ice_load_in, ice_scale_in,
                             ocean_mask_in, uplift_out, geoid_out, rsl_out,
                             horiz_u_out, horiz_v_out, gia_summary_out, summary,
                             params, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return st;
    }
}

bm_status bm_gpu_geodyn_gia_f32(bm_gpu_geodyn *ctx, bm_geodyn_buf ice_load_in,
                                bm_geodyn_buf ice_scale_in,
                                bm_geodyn_buf ocean_mask_in,
                                bm_geodyn_buf uplift_out,
                                bm_geodyn_buf geoid_out, bm_geodyn_buf rsl_out,
                                bm_geodyn_buf horiz_u_out,
                                bm_geodyn_buf horiz_v_out,
                                bm_geodyn_buf gia_summary_out,
                                const bm_geodyn_gia_params *params,
                                bm_geodyn_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_geodyn_buf no_sum = {NULL, 0u};
        bm_status st = validate_gia_bufs(
            ctx->dev, ice_load_in, ice_scale_in, ocean_mask_in, uplift_out,
            geoid_out, rsl_out, horiz_u_out, horiz_v_out, gia_summary_out,
            no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GEODYN_CPU || ctx->mode == BM_GEODYN_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t n = params->nx * params->ny;
        bm_geodyn_mode eff = ctx->mode;
        if (eff == BM_GEODYN_AUTO) {
            eff = (!any_priv && n < 2048u) ? BM_GEODYN_CPU : BM_GEODYN_GPU;
        } else if (eff == BM_GEODYN_HETERO) {
            eff = BM_GEODYN_GPU;
        }
        if (eff == BM_GEODYN_CPU) {
            return bm_cpu_geodyn_gia_f32(
                shared_f32_ro(ice_load_in), shared_f32_ro(ice_scale_in),
                shared_f32_ro(ocean_mask_in), shared_f32_rw(uplift_out),
                shared_f32_rw(geoid_out), shared_f32_rw(rsl_out),
                shared_f32_rw(horiz_u_out), shared_f32_rw(horiz_v_out),
                shared_f32_rw(gia_summary_out), params, info);
        }
        BmGeoScratchSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->mu);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) { pool_release(slot, ctx->pool, &ctx->mu); return BM_ERR_METAL; }
        st = gia_encode_core(ctx, cb, slot, ice_load_in, ice_scale_in,
                             ocean_mask_in, uplift_out, geoid_out, rsl_out,
                             horiz_u_out, horiz_v_out, gia_summary_out, no_sum,
                             params, info != NULL);
        if (st != BM_OK) { pool_release(slot, ctx->pool, &ctx->mu); return st; }
        uint64_t gns = 0ull;
        st = commit_and_wait(cb, slot, &gns);
        if (st == BM_OK && info != NULL) {
            GeoStatHost *hs = (GeoStatHost *)slot->st_buf.contents;
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->iters_used = hs->max_iters;
            info->total_value = (double)hs->total_val;
            info->aux_value = (double)hs->aux_val;
            info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, 0.0, 0.0, n);
            info->output_peak = (double)hs->peak_val;
            info->gpu_ns = (double)gns;
        }
        pool_release(slot, ctx->pool, &ctx->mu);
        return st;
    }
}
