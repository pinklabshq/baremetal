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

#include <baremetal/dem.h>
#include <baremetal/timing.h>

#define DEM_HIDDEN __attribute__((visibility("hidden")))

// Shared host/device binary layouts (verified via _Static_assert)
typedef struct DemPairMat {
    float e_star;
    float g_star;
    float damp_coeff;
    float mu_s;
    float mu_r;
    float coh;
    uint32_t rolling_model;
    uint32_t cohesion_model;
} DemPairMat;

_Static_assert(sizeof(DemPairMat) == 32u, "DemPairMat size mismatch");
_Static_assert(sizeof(bm_dem_wall) == 64u, "bm_dem_wall size mismatch");
_Static_assert(sizeof(bm_dem_contact_slot) == 16u,
               "bm_dem_contact_slot size mismatch");

typedef struct dem_diag_partial {
    double virial[9];
    double fabric[9];
    double vol_sum;
    double ke_sum;
    double kin_tr;
    uint64_t contact_doubled;
} dem_diag_partial;

// Hidden CPU helpers from src/cpu_dem.c
DEM_HIDDEN uint32_t bm_dem_pcores(void);
DEM_HIDDEN bm_status bm_dem_build_pair_table(
    const bm_dem_material *mats, uint32_t n_materials,
    DemPairMat out[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS]);
DEM_HIDDEN bm_status bm_dem_cpu_bp_count_range(
    const float *pos_rad, const uint32_t *p_cid, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, uint32_t *deg_out,
    const bm_dem_broadphase_params *params, uint32_t i0, uint32_t i1,
    uint32_t threads);
DEM_HIDDEN bm_status bm_dem_cpu_bp_emit_range(
    const float *pos_rad, const uint32_t *p_cid, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, const uint32_t *pair_off,
    uint32_t *pairs_out, const bm_dem_broadphase_params *params, uint32_t i0,
    uint32_t i1, uint32_t threads);
DEM_HIDDEN bm_status bm_dem_cpu_forces_range(
    const float *pos_rad, const float *vel_mass, const float *omega,
    const uint32_t *mat_ids, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, const bm_dem_contact_slot *hist_in,
    float *force_out, float *torque_out, bm_dem_contact_slot *hist_out,
    const bm_dem_forces_params *params, const DemPairMat *pm_tab, uint32_t i0,
    uint32_t i1, uint32_t threads, int validate_grid, int want_stats,
    uint64_t *contacts_out, double *ssq_out, double *peak_out);
DEM_HIDDEN bm_status bm_dem_cpu_step_batch_range(
    const float *pos_in, const float *vel_in, const float *omg_in,
    const uint32_t *mat_ids, const bm_dem_contact_slot *hist_in, float *pos_out,
    float *vel_out, float *omg_out, bm_dem_contact_slot *hist_out,
    const bm_dem_step_params *p, const DemPairMat *pm_tab, uint32_t b0,
    uint32_t b1, uint32_t threads);
DEM_HIDDEN bm_status bm_dem_cpu_clump_substep_range(
    const float *c_pos_cur, const float *c_quat_cur, const float *c_vel_cur,
    const float *c_omg_cur, const float *c_inertia, const float *local_spheres,
    const float *s_pos_rad, const float *s_vel_mass, const float *s_omg,
    const uint32_t *s_mat_ids, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, const bm_dem_contact_slot *hist_cur,
    bm_dem_contact_slot *hist_nxt, float *c_pos_nxt, float *c_quat_nxt,
    float *c_vel_nxt, float *c_omg_nxt, const bm_dem_clump_step_params *p,
    const DemPairMat *pm_tab, uint32_t c0, uint32_t c1, int stage,
    float t_elapsed, uint32_t threads);
DEM_HIDDEN bm_status bm_dem_cpu_clump_step_batch_range(
    const float *c_pos_in, const float *c_quat_in, const float *c_vel_in,
    const float *c_omg_in, const float *c_inertia, const float *local_spheres,
    const uint32_t *c_mat_ids, const bm_dem_contact_slot *hist_in,
    float *c_pos_out, float *c_quat_out, float *c_vel_out, float *c_omg_out,
    bm_dem_contact_slot *hist_out, const bm_dem_clump_step_params *p,
    const DemPairMat *pm_tab, uint32_t b0, uint32_t b1, uint32_t threads);
DEM_HIDDEN bm_status bm_dem_cpu_diag_mean_range(const float *vel_mass,
                                                uint32_t i0, uint32_t i1,
                                                uint32_t threads,
                                                double *mass_out,
                                                double mv_out[3]);
DEM_HIDDEN bm_status bm_dem_cpu_diag_accum_range(
    const float *pos_rad, const float *vel_mass, const float *omega,
    const uint32_t *mat_ids, const uint32_t *cell_offsets,
    const uint32_t *cell_particles, const bm_dem_contact_slot *hist_in,
    float *particle_stress_out, uint32_t *particle_coord_out,
    const bm_dem_diagnostics_params *params, const DemPairMat *pm_tab,
    const double mean_vel[3], uint32_t i0, uint32_t i1, uint32_t threads,
    int validate_grid, dem_diag_partial *out_partial);
DEM_HIDDEN void bm_dem_finalize_diag(const dem_diag_partial *acc,
                                     double total_mass,
                                     const double mean_vel[3], uint32_t n,
                                     double vol, bm_dem_diagnostics_out *out);

#define DEM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define DEM_POOL_KEEP 8u
#define DEM_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define DEM_TG 256u
#define DEM_SCAN_ELEMS 512u
#define DEM_SUM_BYTES ((size_t)BM_DEM_SUMMARY_WORDS * sizeof(uint32_t))
#define DEM_DIAG_BUF_BYTES ((size_t)BM_DEM_DIAG_FLOATS * sizeof(float))
#define DEM_ST_NONFINITE 1u
#define DEM_ST_RANGE 2u

#define DEM_HETERO_CAL_CALLS 4u
#define DEM_HETERO_WINDOW 64u
#define DEM_HETERO_ALONE_TICK 32u
#define DEM_HETERO_MIN_FRAC 0.05
#define DEM_HETERO_MAX_FRAC 0.97
#define DEM_HETERO_HYSTERESIS 0.02
#define DEM_HETERO_RATE_ALPHA 0.50
#define DEM_HETERO_SNAP_RATIO 1.25
#define DEM_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_dem_mode m)
{
    return m >= BM_DEM_AUTO && m <= BM_DEM_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct dem_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} dem_mtl_range;

static inline int mtl_ranges_overlap(dem_mtl_range a, dem_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const dem_mtl_range *outs, size_t n_outs,
                              const dem_mtl_range *ins, size_t n_ins)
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

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline uint32_t div_up(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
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

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return a > b ? a : b;
    return (a / gcd_u64(a, b)) * b;
}

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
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
    if ((f & DEM_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & DEM_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

// Host mirrors of MSL parameter structs
typedef struct DemGridP {
    float ox, oy, oz, h;
    uint32_t nx, ny, nz, periodic;
    float skin;
    uint32_t n;
    uint32_t n_cells;
    uint32_t batch;
} DemGridP;

typedef struct DemBpEmitP {
    DemGridP g;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t max_pairs;
    uint32_t has_pair_count;
} DemBpEmitP;

typedef struct DemForcesP {
    DemGridP g;
    float dt;
    float t_elapsed;
    float gx, gy, gz;
    float ldf, adf;
    uint32_t n_materials;
    uint32_t n_walls;
    uint32_t hist_slots;
    uint32_t flags;
    uint32_t has_mat_ids;
    uint32_t has_hist_in;
    uint32_t has_hist_out;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t stage;
    uint32_t exclude_clump_div;
    uint32_t sc;
    uint32_t n_clumps;
} DemForcesP;

typedef struct DemSsq {
    float sc;
    float ss;
} DemSsq;

typedef struct DemXAcc {
    float hi;
    float lo;
    int32_t ex;
    uint32_t pad;
} DemXAcc;

_Static_assert(sizeof(DemSsq) == 8u, "DemSsq layout");
_Static_assert(sizeof(DemXAcc) == 16u, "DemXAcc layout");

typedef struct DemDiagP {
    DemGridP g;
    float dt;
    float vol;
    uint32_t n_materials;
    uint32_t hist_slots;
    uint32_t has_mat_ids;
    uint32_t has_hist_in;
    uint32_t has_p_stress;
    uint32_t has_p_coord;
    uint32_t i_start;
    uint32_t i_end;
    uint32_t n_blocks;
    uint32_t write_diag;
    DemXAcc vol_xacc;
} DemDiagP;

typedef struct DemStatHost {
    uint32_t status_flags;
    uint32_t exact_count;
    uint32_t exact_count_hi;
    uint32_t reserved;
    DemSsq ssq;
    float peak;
    float aux;
} DemStatHost;

_Static_assert(sizeof(DemStatHost) == 32u, "DemStatHost layout");

typedef struct DemDiagAccBlock {
    DemXAcc virial[9];
    DemXAcc fabric[9];
    DemXAcc vol;
    DemXAcc ke;
    DemXAcc kin_tr;
    uint32_t c_lo;
    uint32_t c_hi;
    uint32_t pad0;
    uint32_t pad1;
} DemDiagAccBlock;

_Static_assert(sizeof(DemDiagAccBlock) == 352u, "DemDiagAccBlock layout");

typedef struct DemMeanBlock {
    DemXAcc mass;
    DemXAcc mvx;
    DemXAcc mvy;
    DemXAcc mvz;
} DemMeanBlock;

_Static_assert(sizeof(DemMeanBlock) == 64u, "DemMeanBlock layout");

static inline double xacc_to_double(DemXAcc a)
{
    double m = (double)a.hi + (double)a.lo;
    if (m == 0.0) return 0.0;
    return ldexp(m, a.ex);
}

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Kernels (MTLMathModeSafe)
// Part 1: Utility, Prefix Scan, DemSsq, DemXAcc, Broad-Phase, & HMT Contact
// ---------------------------------------------------------------------------

static const char kDemMslPart1[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "constant float DEM_PI = 3.14159265358979323846f;\n"
    "constant uint DEM_HIST_EMPTY = 0xFFFFFFFFu;\n"
    "constant uint DEM_HIST_WALL_BASE = 0x80000000u;\n"
    "constant uint DEM_MAX_MATERIALS = 8u;\n"
    "constant uint DEM_ST_NONFINITE = 1u;\n"
    "constant uint DEM_ST_RANGE = 2u;\n"
    "constant uint DEM_PERIODIC_X = 1u;\n"
    "constant uint DEM_PERIODIC_Y = 2u;\n"
    "constant uint DEM_PERIODIC_Z = 4u;\n"
    "constant uint DEM_FLAG_NO_WALL_MOVE = 1u;\n"
    "constant uint DEM_ROLL_NONE = 0u;\n"
    "constant uint DEM_ROLL_CDT = 1u;\n"
    "constant uint DEM_COH_NONE = 0u;\n"
    "constant uint DEM_COH_LINEAR = 1u;\n"
    "constant uint DEM_WALL_PLANE = 0u;\n"
    "constant uint DEM_WALL_CYLINDER = 1u;\n"
    "constant uint DEM_WALL_CONE = 2u;\n"
    "\n"
    "struct DemPairMat {\n"
    "    float e_star;\n"
    "    float g_star;\n"
    "    float damp_coeff;\n"
    "    float mu_s;\n"
    "    float mu_r;\n"
    "    float coh;\n"
    "    uint rolling_model;\n"
    "    uint cohesion_model;\n"
    "};\n"
    "\n"
    "struct DemWall {\n"
    "    uint type;\n"
    "    uint mat_id;\n"
    "    float a0, a1, a2;\n"
    "    float b0, b1, b2;\n"
    "    float c0, c1, c2;\n"
    "    float d0, d1, d2;\n"
    "    float e0, e1;\n"
    "};\n"
    "\n"
    "struct DemSlot {\n"
    "    uint partner_id;\n"
    "    float dt_x;\n"
    "    float dt_y;\n"
    "    float dt_z;\n"
    "};\n"
    "\n"
    "struct DemGridP {\n"
    "    float ox, oy, oz, h;\n"
    "    uint nx, ny, nz, periodic;\n"
    "    float skin;\n"
    "    uint n;\n"
    "    uint n_cells;\n"
    "    uint batch;\n"
    "};\n"
    "\n"
    "struct DemBpEmitP {\n"
    "    DemGridP g;\n"
    "    uint i_start;\n"
    "    uint i_end;\n"
    "    uint max_pairs;\n"
    "    uint has_pair_count;\n"
    "};\n"
    "\n"
    "struct DemForcesP {\n"
    "    DemGridP g;\n"
    "    float dt;\n"
    "    float t_elapsed;\n"
    "    float gx, gy, gz;\n"
    "    float ldf, adf;\n"
    "    uint n_materials;\n"
    "    uint n_walls;\n"
    "    uint hist_slots;\n"
    "    uint flags;\n"
    "    uint has_mat_ids;\n"
    "    uint has_hist_in;\n"
    "    uint has_hist_out;\n"
    "    uint i_start;\n"
    "    uint i_end;\n"
    "    uint stage;\n"
    "    uint exclude_clump_div;\n"
    "    uint sc;\n"
    "    uint n_clumps;\n"
    "};\n"
    "\n"
    "struct DemSsq { float sc; float ss; };\n"
    "struct DemXAcc { float hi; float lo; int ex; uint pad; };\n"
    "struct DemDiagP {\n"
    "    DemGridP g;\n"
    "    float dt;\n"
    "    float vol;\n"
    "    uint n_materials;\n"
    "    uint hist_slots;\n"
    "    uint has_mat_ids;\n"
    "    uint has_hist_in;\n"
    "    uint has_p_stress;\n"
    "    uint has_p_coord;\n"
    "    uint i_start;\n"
    "    uint i_end;\n"
    "    uint n_blocks;\n"
    "    uint write_diag;\n"
    "    DemXAcc vol_xacc;\n"
    "};\n"
    "\n"
    "struct DemDiagAccBlock {\n"
    "    DemXAcc virial[9];\n"
    "    DemXAcc fabric[9];\n"
    "    DemXAcc vol;\n"
    "    DemXAcc ke;\n"
    "    DemXAcc kin_tr;\n"
    "    uint c_lo, c_hi, pad0, pad1;\n"
    "};\n"
    "struct DemMeanBlock {\n"
    "    DemXAcc mass, mvx, mvy, mvz;\n"
    "};\n"
    "\n"
    "inline float4 ld4(device const float *p, ulong idx) {\n"
    "    ulong o = idx * 4ul;\n"
    "    return float4(p[o], p[o + 1ul], p[o + 2ul], p[o + 3ul]);\n"
    "}\n"
    "inline void st4(device float *p, ulong idx, float4 v) {\n"
    "    ulong o = idx * 4ul;\n"
    "    p[o] = v.x; p[o + 1ul] = v.y; p[o + 2ul] = v.z; p[o + 3ul] = v.w;\n"
    "}\n"
    "inline DemSlot ld_slot(device const uint *p, ulong idx) {\n"
    "    ulong o = idx * 4ul;\n"
    "    DemSlot s;\n"
    "    s.partner_id = p[o];\n"
    "    s.dt_x = as_type<float>(p[o + 1ul]);\n"
    "    s.dt_y = as_type<float>(p[o + 2ul]);\n"
    "    s.dt_z = as_type<float>(p[o + 3ul]);\n"
    "    return s;\n"
    "}\n"
    "inline void st_slot(device uint *p, ulong idx, uint pid, float3 d) {\n"
    "    ulong o = idx * 4ul;\n"
    "    p[o] = pid;\n"
    "    p[o + 1ul] = as_type<uint>(d.x);\n"
    "    p[o + 2ul] = as_type<uint>(d.y);\n"
    "    p[o + 3ul] = as_type<uint>(d.z);\n"
    "}\n"
    "\n"
    "// Overflow/underflow-proof scaled sum-of-squares (direct / scale, zero FTZ)\n"
    "inline void ssq_add(thread DemSsq &a, float v) {\n"
    "    float av = fabs(v);\n"
    "    if (av == 0.0f) return;\n"
    "    if (a.sc == 0.0f) { a.sc = av; a.ss = 1.0f; return; }\n"
    "    if (av > a.sc) {\n"
    "        float r = a.sc / av;\n"
    "        a.ss = fma(a.ss, r * r, 1.0f);\n"
    "        a.sc = av;\n"
    "    } else {\n"
    "        float r = av / a.sc;\n"
    "        a.ss = fma(r, r, a.ss);\n"
    "    }\n"
    "}\n"
    "inline DemSsq ssq_merge(DemSsq a, DemSsq b) {\n"
    "    if (b.sc == 0.0f) return a;\n"
    "    if (a.sc == 0.0f) return b;\n"
    "    if (b.sc > a.sc) {\n"
    "        float r = a.sc / b.sc;\n"
    "        b.ss = fma(a.ss, r * r, b.ss);\n"
    "        return b;\n"
    "    } else {\n"
    "        float r = b.sc / a.sc;\n"
    "        a.ss = fma(b.ss, r * r, a.ss);\n"
    "        return a;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Extended-exponent 48-bit compensated signed accumulator (1e-35..1e35 safe)\n"
    "inline DemXAcc xacc_zero() { return DemXAcc{0.0f, 0.0f, 0, 0u}; }\n"
    "inline void two_sum(thread float &hi, thread float &lo, float v) {\n"
    "    float s = hi + v;\n"
    "    float bp = s - hi;\n"
    "    lo += (hi - (s - bp)) + (v - bp);\n"
    "    hi = s;\n"
    "}\n"
    "inline DemXAcc xacc_norm(DemXAcc a) {\n"
    "    float s = a.hi + a.lo;\n"
    "    float e = a.lo - (s - a.hi);\n"
    "    if (s == 0.0f) return xacc_zero();\n"
    "    int de = 0;\n"
    "    float m = frexp(s, de);\n"
    "    a.hi = m;\n"
    "    a.lo = ldexp(e, -de);\n"
    "    a.ex += de;\n"
    "    return a;\n"
    "}\n"
    "inline DemXAcc xacc_from_f(float v) {\n"
    "    if (v == 0.0f) return xacc_zero();\n"
    "    int de = 0;\n"
    "    float m = frexp(v, de);\n"
    "    return DemXAcc{m, 0.0f, de, 0u};\n"
    "}\n"
    "inline DemXAcc xacc_from_prod2(float a, float b) {\n"
    "    if (a == 0.0f || b == 0.0f) return xacc_zero();\n"
    "    int ea = 0, eb = 0;\n"
    "    float ma = frexp(a, ea);\n"
    "    float mb = frexp(b, eb);\n"
    "    float p = ma * mb;\n"
    "    float er = fma(ma, mb, -p);\n"
    "    return xacc_norm(DemXAcc{p, er, ea + eb, 0u});\n"
    "}\n"
    "inline DemXAcc xacc_from_prod3(float a, float b, float c) {\n"
    "    if (a == 0.0f || b == 0.0f || c == 0.0f) return xacc_zero();\n"
    "    int ea = 0, eb = 0, ec = 0;\n"
    "    float ma = frexp(a, ea);\n"
    "    float mb = frexp(b, eb);\n"
    "    float mc = frexp(c, ec);\n"
    "    float p = ma * mb;\n"
    "    float e1 = fma(ma, mb, -p);\n"
    "    float q = p * mc;\n"
    "    float e2 = fma(p, mc, -q) + e1 * mc;\n"
    "    return xacc_norm(DemXAcc{q, e2, ea + eb + ec, 0u});\n"
    "}\n"
    "inline DemXAcc xacc_add(DemXAcc a, DemXAcc b) {\n"
    "    if (b.hi == 0.0f) return a;\n"
    "    if (a.hi == 0.0f) return b;\n"
    "    if (b.ex > a.ex) { DemXAcc t = a; a = b; b = t; }\n"
    "    int diff = a.ex - b.ex;\n"
    "    if (diff > 56) return a;\n"
    "    float bhi = ldexp(b.hi, -diff);\n"
    "    float blo = ldexp(b.lo, -diff);\n"
    "    two_sum(a.hi, a.lo, bhi);\n"
    "    a.lo += blo;\n"
    "    return xacc_norm(a);\n"
    "}\n"
    "inline float xacc_to_f(DemXAcc a) {\n"
    "    if (a.hi == 0.0f) return 0.0f;\n"
    "    return ldexp(a.hi + a.lo, a.ex);\n"
    "}\n"
    "inline float xacc_div_f(DemXAcc num, DemXAcc den) {\n"
    "    if (num.hi == 0.0f || den.hi == 0.0f) return 0.0f;\n"
    "    float q = (num.hi + num.lo) / (den.hi + den.lo);\n"
    "    return ldexp(q, num.ex - den.ex);\n"
    "}\n"
    "\n"
    "inline float norm3_safe(float3 v) {\n"
    "    float m = max(fabs(v.x), max(fabs(v.y), fabs(v.z)));\n"
    "    if (m == 0.0f) return 0.0f;\n"
    "    if (m >= 1.0e-15f && m <= 1.0e15f) return sqrt(dot(v, v));\n"
    "    float3 s = v / m;\n"
    "    return m * sqrt(dot(s, s));\n"
    "}\n"
    "inline bool dist_within(float3 d, float cut, thread float &dist_out) {\n"
    "    float m = max(fabs(d.x), max(fabs(d.y), fabs(d.z)));\n"
    "    if (m > cut) return false;\n"
    "    if (m == 0.0f) { dist_out = 0.0f; return true; }\n"
    "    if (cut >= 1.0e-15f && cut <= 1.0e15f) {\n"
    "        float d2 = dot(d, d);\n"
    "        if (d2 > cut * cut) return false;\n"
    "        dist_out = sqrt(d2);\n"
    "        return true;\n"
    "    }\n"
    "    float3 s = d / m;\n"
    "    float dist = m * sqrt(dot(s, s));\n"
    "    if (dist > cut) return false;\n"
    "    dist_out = dist;\n"
    "    return true;\n"
    "}\n"
    "\n"
    "inline float wrap_axis(float x, float origin, float len) {\n"
    "    float rel = x - origin;\n"
    "    float w = rel - floor(rel / len) * len;\n"
    "    if (w < 0.0f) w += len;\n"
    "    if (w >= len) w = 0.0f;\n"
    "    return origin + w;\n"
    "}\n"
    "inline uint cell_coord(float x, float origin, float h, uint naxis,\n"
    "                       bool is_per, thread uint &flags) {\n"
    "    if (!isfinite(x)) { flags |= DEM_ST_NONFINITE; return 0u; }\n"
    "    if (is_per) {\n"
    "        float len = float(naxis) * h;\n"
    "        float rel = x - origin;\n"
    "        float q = floor(rel / len);\n"
    "        if (!isfinite(q)) { flags |= DEM_ST_NONFINITE; return 0u; }\n"
    "        float w = rel - q * len;\n"
    "        if (w < 0.0f) w += len;\n"
    "        if (w >= len) w = 0.0f;\n"
    "        float fc = floor(w / h);\n"
    "        if (!isfinite(fc)) { flags |= DEM_ST_NONFINITE; return 0u; }\n"
    "        int ic = int(fc);\n"
    "        if (ic < 0) ic = 0;\n"
    "        else if (uint(ic) >= naxis) ic = int(naxis - 1u);\n"
    "        return uint(ic);\n"
    "    }\n"
    "    float fc = floor((x - origin) / h);\n"
    "    if (!isfinite(fc)) { flags |= DEM_ST_NONFINITE; return 0u; }\n"
    "    if (fc < 0.0f) return 0u;\n"
    "    if (fc >= float(naxis)) return naxis - 1u;\n"
    "    return uint(fc);\n"
    "}\n"
    "inline uint validate_pos_rad(float4 pr, constant DemGridP &g,\n"
    "                             thread uint &cx, thread uint &cy,\n"
    "                             thread uint &cz) {\n"
    "    if (!isfinite(pr.x) || !isfinite(pr.y) || !isfinite(pr.z) ||\n"
    "        !isfinite(pr.w)) return DEM_ST_NONFINITE;\n"
    "    uint f = 0u;\n"
    "    if (pr.w <= 0.0f) f |= DEM_ST_RANGE;\n"
    "    if (2.0f * pr.w + g.skin > g.h * 1.0001f) f |= DEM_ST_RANGE;\n"
    "    cx = cell_coord(pr.x, g.ox, g.h, g.nx, (g.periodic & DEM_PERIODIC_X) != 0u, f);\n"
    "    cy = cell_coord(pr.y, g.oy, g.h, g.ny, (g.periodic & DEM_PERIODIC_Y) != 0u, f);\n"
    "    cz = cell_coord(pr.z, g.oz, g.h, g.nz, (g.periodic & DEM_PERIODIC_Z) != 0u, f);\n"
    "    return f;\n"
    "}\n"
    "inline float min_image_fast(float d, float len) {\n"
    "    if (fabs(d) > len) d -= floor(d / len + 0.5f) * len;\n"
    "    float hl = 0.5f * len;\n"
    "    if (d > hl) d -= len;\n"
    "    else if (d < -hl) d += len;\n"
    "    return d;\n"
    "}\n"
    "inline float3 disp_periodic(float3 pi, float3 pj, constant DemGridP &g,\n"
    "                            float3 L) {\n"
    "    float3 d = pj - pi;\n"
    "    if ((g.periodic & DEM_PERIODIC_X) != 0u) d.x = min_image_fast(d.x, L.x);\n"
    "    if ((g.periodic & DEM_PERIODIC_Y) != 0u) d.y = min_image_fast(d.y, L.y);\n"
    "    if ((g.periodic & DEM_PERIODIC_Z) != 0u) d.z = min_image_fast(d.z, L.z);\n"
    "    return d;\n"
    "}\n"
    "inline void axis_neighbors(uint c, uint naxis, bool per,\n"
    "                           thread uint out[3], thread uint &cnt) {\n"
    "    if (naxis == 1u) { out[0] = 0u; cnt = 1u; return; }\n"
    "    if (per) {\n"
    "        if (naxis == 2u) { out[0] = 0u; out[1] = 1u; cnt = 2u; return; }\n"
    "        out[0] = (c == 0u) ? (naxis - 1u) : (c - 1u);\n"
    "        out[1] = c;\n"
    "        out[2] = (c + 1u == naxis) ? 0u : (c + 1u);\n"
    "        cnt = 3u;\n"
    "        return;\n"
    "    }\n"
    "    uint k = 0u;\n"
    "    if (c > 0u) out[k++] = c - 1u;\n"
    "    out[k++] = c;\n"
    "    if (c + 1u < naxis) out[k++] = c + 1u;\n"
    "    cnt = k;\n"
    "}\n"
    "inline void x_ranges(uint cx, uint nx, bool per, thread uint r0[2],\n"
    "                     thread uint r1[2], thread uint &nr) {\n"
    "    if (nx <= 2u) { r0[0] = 0u; r1[0] = nx; nr = 1u; return; }\n"
    "    if (cx > 0u && cx + 1u < nx) { r0[0] = cx - 1u; r1[0] = cx + 2u; nr = 1u; return; }\n"
    "    if (!per) {\n"
    "        if (cx == 0u) { r0[0] = 0u; r1[0] = 2u; }\n"
    "        else { r0[0] = nx - 2u; r1[0] = nx; }\n"
    "        nr = 1u;\n"
    "        return;\n"
    "    }\n"
    "    if (cx == 0u) {\n"
    "        r0[0] = 0u; r1[0] = 2u; r0[1] = nx - 1u; r1[1] = nx; nr = 2u;\n"
    "    } else {\n"
    "        r0[0] = nx - 2u; r1[0] = nx; r0[1] = 0u; r1[1] = 1u; nr = 2u;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Utility: zero u32 buffer\n"
    "kernel void dem_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                         constant uint &count [[buffer(1)]],\n"
    "                         uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid < count) buf[gid] = 0u;\n"
    "}\n"
    "\n"
    "// Utility: copy u32 buffer (supports batched stride along tg.y)\n"
    "kernel void dem_copy_u32(device const uint *src [[buffer(0)]],\n"
    "                         device uint *dst [[buffer(1)]],\n"
    "                         constant uint4 &P [[buffer(2)]],\n"
    "                         uint2 gid [[thread_position_in_grid]]) {\n"
    "    // P = {count, src_stride, dst_stride, batch}\n"
    "    if (gid.x < P.x && gid.y < P.w) {\n"
    "        dst[(ulong)gid.y * P.z + gid.x] = src[(ulong)gid.y * P.y + gid.x];\n"
    "    }\n"
    "}\n"
    "\n"
    "// Batched 512-element per-TG exclusive prefix scan\n"
    "kernel void dem_scan_blocks(device const uint *in_b [[buffer(0)]],\n"
    "                            device uint *out_b [[buffer(1)]],\n"
    "                            device uint *blk_sums [[buffer(2)]],\n"
    "                            constant uint4 &P [[buffer(3)]],\n"
    "                            uint2 tg [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_index_in_threadgroup]]) {\n"
    "    // P = {n, in_stride, out_stride, blk_stride}\n"
    "    const uint n = P.x;\n"
    "    const ulong bi_in = (ulong)tg.y * P.y;\n"
    "    const ulong bi_out = (ulong)tg.y * P.z;\n"
    "    const uint base = tg.x * 512u;\n"
    "    const uint i0 = base + tid * 2u;\n"
    "    const uint i1 = i0 + 1u;\n"
    "    uint v0 = (i0 < n) ? in_b[bi_in + i0] : 0u;\n"
    "    uint v1 = (i1 < n) ? in_b[bi_in + i1] : 0u;\n"
    "    uint pair_sum = v0 + v1;\n"
    "    uint sg_inc = simd_prefix_inclusive_sum(pair_sum);\n"
    "    threadgroup uint sg_tot[8];\n"
    "    threadgroup uint tg_tot;\n"
    "    uint sg = tid >> 5;\n"
    "    uint ln = tid & 31u;\n"
    "    if (ln == 31u) sg_tot[sg] = sg_inc;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sg == 0u) {\n"
    "        uint x = (ln < 8u) ? sg_tot[ln] : 0u;\n"
    "        uint ex = simd_prefix_exclusive_sum(x);\n"
    "        if (ln < 8u) sg_tot[ln] = ex;\n"
    "        if (ln == 7u) {\n"
    "            uint tot = ex + x;\n"
    "            tg_tot = tot;\n"
    "            blk_sums[(ulong)tg.y * P.w + tg.x] = tot;\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint ex_pair = sg_tot[sg] + (sg_inc - pair_sum);\n"
    "    if (i0 < n) out_b[bi_out + i0] = ex_pair;\n"
    "    if (i1 < n) out_b[bi_out + i1] = ex_pair + v0;\n"
    "    if (tg.x == 0u && tid == 0u && n <= 512u) {\n"
    "        out_b[bi_out + n] = tg_tot;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Add scanned block sums back and store total at out_b[n]\n"
    "kernel void dem_scan_add(device uint *out_b [[buffer(0)]],\n"
    "                         device const uint *blk_off [[buffer(1)]],\n"
    "                         device const uint *blk_tot [[buffer(2)]],\n"
    "                         constant uint4 &P [[buffer(3)]],\n"
    "                         uint2 tg [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_index_in_threadgroup]]) {\n"
    "    // P = {n, out_stride, blk_stride, write_end}\n"
    "    const uint n = P.x;\n"
    "    const ulong bi_out = (ulong)tg.y * P.y;\n"
    "    const uint add = blk_off[(ulong)tg.y * P.z + tg.x];\n"
    "    const uint base = tg.x * 512u;\n"
    "    const uint i0 = base + tid * 2u;\n"
    "    const uint i1 = i0 + 1u;\n"
    "    if (i0 < n) out_b[bi_out + i0] += add;\n"
    "    if (i1 < n) out_b[bi_out + i1] += add;\n"
    "    if (P.w != 0u && tg.x == 0u && tid == 0u) {\n"
    "        uint nb = (n + 511u) / 512u;\n"
    "        out_b[bi_out + n] = blk_off[(ulong)tg.y * P.z + nb - 1u] +\n"
    "                            blk_tot[(ulong)tg.y * P.z + nb - 1u];\n"
    "    }\n"
    "}\n"
    "\n"
    "// Spatial-hash step 1: validate pos_rad, assign cell id, increment counts\n"
    "kernel void dem_bp_bin(device const float *pos_rad [[buffer(0)]],\n"
    "                       device uint *p_cid [[buffer(1)]],\n"
    "                       device atomic_uint *cell_counts [[buffer(2)]],\n"
    "                       device atomic_uint *ctl [[buffer(3)]],\n"
    "                       constant DemGridP &g [[buffer(4)]],\n"
    "                       uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= g.n || gid.y >= g.batch) return;\n"
    "    const ulong idx = (ulong)gid.y * g.n + gid.x;\n"
    "    float4 pr = ld4(pos_rad, idx);\n"
    "    uint cx = 0u, cy = 0u, cz = 0u;\n"
    "    uint f = validate_pos_rad(pr, g, cx, cy, cz);\n"
    "    if (f != 0u) {\n"
    "        atomic_fetch_or_explicit(&ctl[0], f, memory_order_relaxed);\n"
    "        p_cid[idx] = 0u;\n"
    "        return;\n"
    "    }\n"
    "    uint cid = (cz * g.ny + cy) * g.nx + cx;\n"
    "    p_cid[idx] = cid;\n"
    "    atomic_fetch_add_explicit(&cell_counts[(ulong)gid.y * g.n_cells + cid],\n"
    "                              1u, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// Spatial-hash step 2: scatter particle IDs into cell_particles\n"
    "kernel void dem_bp_scatter(device const uint *p_cid [[buffer(0)]],\n"
    "                           device atomic_uint *cursor [[buffer(1)]],\n"
    "                           device uint *cell_particles [[buffer(2)]],\n"
    "                           device atomic_uint *ctl [[buffer(3)]],\n"
    "                           constant DemGridP &g [[buffer(4)]],\n"
    "                           uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= g.n || gid.y >= g.batch) return;\n"
    "    if (atomic_load_explicit(&ctl[0], memory_order_relaxed) != 0u) return;\n"
    "    const ulong idx = (ulong)gid.y * g.n + gid.x;\n"
    "    uint cid = p_cid[idx];\n"
    "    uint pos = atomic_fetch_add_explicit(\n"
    "        &cursor[(ulong)gid.y * g.n_cells + cid], 1u, memory_order_relaxed);\n"
    "    cell_particles[(ulong)gid.y * g.n + pos] = gid.x;\n"
    "}\n"
    "\n"
    "// Spatial-hash step 3: deterministic ascending sort within each cell\n"
    "kernel void dem_bp_sort_cells(device const uint *cell_offsets [[buffer(0)]],\n"
    "                              device uint *cell_particles [[buffer(1)]],\n"
    "                              device atomic_uint *ctl [[buffer(2)]],\n"
    "                              constant DemGridP &g [[buffer(3)]],\n"
    "                              uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= g.n_cells || gid.y >= g.batch) return;\n"
    "    if (atomic_load_explicit(&ctl[0], memory_order_relaxed) != 0u) return;\n"
    "    const ulong ob = (ulong)gid.y * (g.n_cells + 1u);\n"
    "    uint s = cell_offsets[ob + gid.x];\n"
    "    uint e = cell_offsets[ob + gid.x + 1u];\n"
    "    uint len = e - s;\n"
    "    if (len <= 1u) return;\n"
    "    device uint *arr = cell_particles + (ulong)gid.y * g.n + s;\n"
    "    if (len <= 32u) {\n"
    "        for (uint i = 1u; i < len; i++) {\n"
    "            uint key = arr[i];\n"
    "            uint j = i;\n"
    "            while (j > 0u && arr[j - 1u] > key) { arr[j] = arr[j - 1u]; j--; }\n"
    "            arr[j] = key;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    const uint gaps[9] = {1750u, 701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u};\n"
    "    for (uint gi = 0u; gi < 9u; gi++) {\n"
    "        uint gap = gaps[gi];\n"
    "        for (uint i = gap; i < len; i++) {\n"
    "            uint key = arr[i];\n"
    "            uint j = i;\n"
    "            while (j >= gap && arr[j - gap] > key) { arr[j] = arr[j - gap]; j -= gap; }\n"
    "            arr[j] = key;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Pack pos_rad into contiguous cell-sorted order for L1-coherent 9-row scans\n"
    "kernel void dem_bp_pack_pos(device const float *pos_rad [[buffer(0)]],\n"
    "                            device const uint *cell_particles [[buffer(1)]],\n"
    "                            device float *sorted_pos [[buffer(2)]],\n"
    "                            device atomic_uint *ctl [[buffer(3)]],\n"
    "                            constant DemGridP &g [[buffer(4)]],\n"
    "                            uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= g.n || gid.y >= g.batch) return;\n"
    "    if (atomic_load_explicit(&ctl[0], memory_order_relaxed) != 0u) return;\n"
    "    ulong base = (ulong)gid.y * g.n;\n"
    "    uint pid = cell_particles[base + gid.x];\n"
    "    st4(sorted_pos, base + gid.x, ld4(pos_rad, base + pid));\n"
    "}\n"
    "\n"
    "// Broad-phase pair count in cell-sorted order (skips j <= i before pos load)\n"
    "kernel void dem_bp_count_pairs(device const float *sorted_pos [[buffer(0)]],\n"
    "                               device const uint *p_cid [[buffer(1)]],\n"
    "                               device const uint *cell_offsets [[buffer(2)]],\n"
    "                               device const uint *cell_particles [[buffer(3)]],\n"
    "                               device uint *deg_out [[buffer(4)]],\n"
    "                               device atomic_uint *ctl [[buffer(5)]],\n"
    "                               constant DemBpEmitP &P [[buffer(6)]],\n"
    "                               uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.g.n) return;\n"
    "    if (atomic_load_explicit(&ctl[0], memory_order_relaxed) != 0u) return;\n"
    "    uint pid = cell_particles[gid];\n"
    "    if (pid < P.i_start || pid >= P.i_end) return;\n"
    "    float4 pi = ld4(sorted_pos, gid);\n"
    "    uint cid = p_cid[pid];\n"
    "    uint nx = P.g.nx, ny = P.g.ny, nz = P.g.nz;\n"
    "    uint cx = cid % nx;\n"
    "    uint tmp = cid / nx;\n"
    "    uint cy = tmp % ny;\n"
    "    uint cz = tmp / ny;\n"
    "    float3 L = float3(float(nx), float(ny), float(nz)) * P.g.h;\n"
    "    uint yn[3], zn[3], nyc = 0u, nzc = 0u;\n"
    "    uint xr0[2], xr1[2], nxr = 0u;\n"
    "    axis_neighbors(cy, ny, (P.g.periodic & DEM_PERIODIC_Y) != 0u, yn, nyc);\n"
    "    axis_neighbors(cz, nz, (P.g.periodic & DEM_PERIODIC_Z) != 0u, zn, nzc);\n"
    "    x_ranges(cx, nx, (P.g.periodic & DEM_PERIODIC_X) != 0u, xr0, xr1, nxr);\n"
    "    float ri_skin = pi.w + P.g.skin;\n"
    "    uint cnt = 0u;\n"
    "    for (uint iz = 0u; iz < nzc; iz++) {\n"
    "        uint zb = zn[iz] * ny;\n"
    "        for (uint iy = 0u; iy < nyc; iy++) {\n"
    "            uint rb = (zb + yn[iy]) * nx;\n"
    "            for (uint ir = 0u; ir < nxr; ir++) {\n"
    "                uint s = cell_offsets[rb + xr0[ir]];\n"
    "                uint e = cell_offsets[rb + xr1[ir]];\n"
    "                for (uint k = s; k < e; k++) {\n"
    "                    uint j = cell_particles[k];\n"
    "                    if (j <= pid) continue;\n"
    "                    float4 pj = ld4(sorted_pos, k);\n"
    "                    float3 d = disp_periodic(pi.xyz, pj.xyz, P.g, L);\n"
    "                    float dist = 0.0f;\n"
    "                    if (dist_within(d, ri_skin + pj.w, dist)) cnt++;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    deg_out[pid] = cnt;\n"
    "}\n"
    "\n"
    "// Broad-phase pair emission: sorted ascending j per particle i\n"
    "kernel void dem_bp_emit_pairs(device const float *sorted_pos [[buffer(0)]],\n"
    "                              device const uint *p_cid [[buffer(1)]],\n"
    "                              device const uint *cell_offsets [[buffer(2)]],\n"
    "                              device const uint *cell_particles [[buffer(3)]],\n"
    "                              device const uint *pair_off [[buffer(4)]],\n"
    "                              device uint *pairs_out [[buffer(5)]],\n"
    "                              device atomic_uint *ctl [[buffer(6)]],\n"
    "                              constant DemBpEmitP &P [[buffer(7)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid >= P.g.n) return;\n"
    "    if (atomic_load_explicit(&ctl[0], memory_order_relaxed) != 0u) return;\n"
    "    uint total_pairs = pair_off[P.g.n];\n"
    "    if (total_pairs > P.max_pairs) {\n"
    "        if (gid == 0u) atomic_fetch_or_explicit(&ctl[0], DEM_ST_RANGE, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    uint pid = cell_particles[gid];\n"
    "    if (pid < P.i_start || pid >= P.i_end) return;\n"
    "    uint base = pair_off[pid];\n"
    "    uint exp_cnt = pair_off[pid + 1u] - base;\n"
    "    if (exp_cnt == 0u) return;\n"
    "    float4 pi = ld4(sorted_pos, gid);\n"
    "    uint cid = p_cid[pid];\n"
    "    uint nx = P.g.nx, ny = P.g.ny, nz = P.g.nz;\n"
    "    uint cx = cid % nx;\n"
    "    uint tmp = cid / nx;\n"
    "    uint cy = tmp % ny;\n"
    "    uint cz = tmp / ny;\n"
    "    float3 L = float3(float(nx), float(ny), float(nz)) * P.g.h;\n"
    "    uint yn[3], zn[3], nyc = 0u, nzc = 0u;\n"
    "    uint xr0[2], xr1[2], nxr = 0u;\n"
    "    axis_neighbors(cy, ny, (P.g.periodic & DEM_PERIODIC_Y) != 0u, yn, nyc);\n"
    "    axis_neighbors(cz, nz, (P.g.periodic & DEM_PERIODIC_Z) != 0u, zn, nzc);\n"
    "    x_ranges(cx, nx, (P.g.periodic & DEM_PERIODIC_X) != 0u, xr0, xr1, nxr);\n"
    "    float ri_skin = pi.w + P.g.skin;\n"
    "    if (exp_cnt <= 32u) {\n"
    "        uint js[32];\n"
    "        uint cnt = 0u;\n"
    "        for (uint iz = 0u; iz < nzc; iz++) {\n"
    "            uint zb = zn[iz] * ny;\n"
    "            for (uint iy = 0u; iy < nyc; iy++) {\n"
    "                uint rb = (zb + yn[iy]) * nx;\n"
    "                for (uint ir = 0u; ir < nxr; ir++) {\n"
    "                    uint s = cell_offsets[rb + xr0[ir]];\n"
    "                    uint e = cell_offsets[rb + xr1[ir]];\n"
    "                    for (uint k = s; k < e; k++) {\n"
    "                        uint j = cell_particles[k];\n"
    "                        if (j <= pid) continue;\n"
    "                        float4 pj = ld4(sorted_pos, k);\n"
    "                        float3 d = disp_periodic(pi.xyz, pj.xyz, P.g, L);\n"
    "                        float dist = 0.0f;\n"
    "                        if (dist_within(d, ri_skin + pj.w, dist) && cnt < exp_cnt) {\n"
    "                            js[cnt++] = j;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (uint i = 1u; i < cnt; i++) {\n"
    "            uint key = js[i];\n"
    "            uint j = i;\n"
    "            while (j > 0u && js[j - 1u] > key) { js[j] = js[j - 1u]; j--; }\n"
    "            js[j] = key;\n"
    "        }\n"
    "        for (uint t = 0u; t < cnt; t++) {\n"
    "            ulong o = (ulong)(base + t) * 2ul;\n"
    "            pairs_out[o] = pid;\n"
    "            pairs_out[o + 1ul] = js[t];\n"
    "        }\n"
    "    } else {\n"
    "        uint cnt = 0u;\n"
    "        for (uint iz = 0u; iz < nzc; iz++) {\n"
    "            uint zb = zn[iz] * ny;\n"
    "            for (uint iy = 0u; iy < nyc; iy++) {\n"
    "                uint rb = (zb + yn[iy]) * nx;\n"
    "                for (uint ir = 0u; ir < nxr; ir++) {\n"
    "                    uint s = cell_offsets[rb + xr0[ir]];\n"
    "                    uint e = cell_offsets[rb + xr1[ir]];\n"
    "                    for (uint k = s; k < e; k++) {\n"
    "                        uint j = cell_particles[k];\n"
    "                        if (j <= pid) continue;\n"
    "                        float4 pj = ld4(sorted_pos, k);\n"
    "                        float3 d = disp_periodic(pi.xyz, pj.xyz, P.g, L);\n"
    "                        float dist = 0.0f;\n"
    "                        if (dist_within(d, ri_skin + pj.w, dist) && cnt < exp_cnt) {\n"
    "                            ulong o = (ulong)(base + cnt) * 2ul;\n"
    "                            pairs_out[o] = pid;\n"
    "                            pairs_out[o + 1ul] = j;\n"
    "                            cnt++;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        const uint gaps[9] = {1750u, 701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u};\n"
    "        for (uint gi = 0u; gi < 9u; gi++) {\n"
    "            uint gap = gaps[gi];\n"
    "            for (uint i = gap; i < cnt; i++) {\n"
    "                uint key = pairs_out[(ulong)(base + i) * 2ul + 1ul];\n"
    "                uint j = i;\n"
    "                while (j >= gap && pairs_out[(ulong)(base + j - gap) * 2ul + 1ul] > key) {\n"
    "                    pairs_out[(ulong)(base + j) * 2ul + 1ul] =\n"
    "                        pairs_out[(ulong)(base + j - gap) * 2ul + 1ul];\n"
    "                    j -= gap;\n"
    "                }\n"
    "                pairs_out[(ulong)(base + j) * 2ul + 1ul] = key;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Broad-phase finalize: exact pair count + status + optional summary\n"
    "kernel void dem_bp_finish(device const uint *pair_off [[buffer(0)]],\n"
    "                          device uint *pair_count_out [[buffer(1)]],\n"
    "                          device uint *stat_out [[buffer(2)]],\n"
    "                          device uint *sum_out [[buffer(3)]],\n"
    "                          constant DemBpEmitP &P [[buffer(4)]],\n"
    "                          constant uint &has_sum [[buffer(5)]],\n"
    "                          uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid != 0u) return;\n"
    "    uint st = stat_out[0];\n"
    "    uint pc = (st == 0u) ? pair_off[P.g.n] : 0u;\n"
    "    if (st == 0u && pc > P.max_pairs) st |= DEM_ST_RANGE;\n"
    "    stat_out[0] = st;\n"
    "    stat_out[1] = pc;\n"
    "    stat_out[2] = 0u;\n"
    "    if (P.has_pair_count != 0u) pair_count_out[0] = pc;\n"
    "    if (has_sum != 0u) {\n"
    "        float scode = (st & DEM_ST_NONFINITE) != 0u ? 1.0f\n"
    "                      : ((st & DEM_ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
    "        sum_out[0] = as_type<uint>(float(pc));\n"
    "        sum_out[1] = as_type<uint>(float(P.g.n));\n"
    "        sum_out[2] = as_type<uint>(float(P.g.n_cells));\n"
    "        sum_out[3] = as_type<uint>(scode);\n"
    "        sum_out[4] = pc;\n"
    "        sum_out[5] = st;\n"
    "        sum_out[6] = 0u;\n"
    "        sum_out[7] = 0u;\n"
    "    }\n"
    "}\n";

// MSL Part 2: Hertz-Mindlin Contact, Walls, Forces, Step, Clump DLM, Diagnostics
static const char kDemMslPart2[] =
    "\n"
    "inline float3 closest_pt_tri(float3 p, float3 a, float3 b, float3 c) {\n"
    "    float3 ab = b - a, ac = c - a, ap = p - a;\n"
    "    float d1 = dot(ab, ap), d2 = dot(ac, ap);\n"
    "    if (d1 <= 0.0f && d2 <= 0.0f) return a;\n"
    "    float3 bp = p - b;\n"
    "    float d3 = dot(ab, bp), d4 = dot(ac, bp);\n"
    "    if (d3 >= 0.0f && d4 <= d3) return b;\n"
    "    float vc = d1 * d4 - d3 * d2;\n"
    "    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + (d1 / (d1 - d3)) * ab;\n"
    "    float3 cp = p - c;\n"
    "    float d5 = dot(ab, cp), d6 = dot(ac, cp);\n"
    "    if (d6 >= 0.0f && d5 <= d6) return c;\n"
    "    float vb = d5 * d2 - d1 * d6;\n"
    "    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + (d2 / (d2 - d6)) * ac;\n"
    "    float va = d3 * d6 - d5 * d4;\n"
    "    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {\n"
    "        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));\n"
    "        return b + w * (c - b);\n"
    "    }\n"
    "    float denom = va + vb + vc;\n"
    "    return a + ab * (vb / denom) + ac * (vc / denom);\n"
    "}\n"
    "\n"
    "inline float3 hist_lookup(device const uint *hbuf, ulong row_slot,\n"
    "                          uint hist_slots, uint partner) {\n"
    "    for (uint s = 0u; s < hist_slots; s++) {\n"
    "        DemSlot sl = ld_slot(hbuf, row_slot + s);\n"
    "        if (sl.partner_id == partner) return float3(sl.dt_x, sl.dt_y, sl.dt_z);\n"
    "        if (sl.partner_id == DEM_HIST_EMPTY) break;\n"
    "    }\n"
    "    return float3(0.0f);\n"
    "}\n"
    "\n"
    "inline void eval_hmt(float3 n, float dn, float ell_i, float ell_j,\n"
    "                     float r_star, float m_star, float3 vi, float3 wi,\n"
    "                     float3 vj, float3 wj, DemPairMat pm, float dt,\n"
    "                     float3 dt_old, thread float3 &f_out,\n"
    "                     thread float3 &t_out, thread float3 &dt_new) {\n"
    "    float3 a = ell_i * wi + ell_j * wj;\n"
    "    float3 vrel = (vi - vj) + cross(a, n);\n"
    "    float vn = dot(vrel, n);\n"
    "    float3 vt = vrel - vn * n;\n"
    "    float sqrt_rdn = (r_star < 1.0e-15f || dn < 1.0e-15f || r_star > 1.0e15f || dn > 1.0e15f)\n"
    "                     ? (sqrt(r_star) * sqrt(dn)) : sqrt(r_star * dn);\n"
    "    float sn = 2.0f * pm.e_star * sqrt_rdn;\n"
    "    float fn_el = (4.0f / 3.0f) * pm.e_star * sqrt_rdn * dn;\n"
    "    float fn_damp = pm.damp_coeff * sqrt(sn * m_star) * vn;\n"
    "    float fn_hmt = fn_el + fn_damp;\n"
    "    float fn = 0.0f, fn_fric = 0.0f;\n"
    "    if (pm.cohesion_model == DEM_COH_NONE) {\n"
    "        fn = fn_hmt > 0.0f ? fn_hmt : 0.0f;\n"
    "        fn_fric = fn;\n"
    "    } else if (pm.cohesion_model == DEM_COH_LINEAR) {\n"
    "        fn = fn_hmt - DEM_PI * pm.coh * r_star * dn;\n"
    "        fn_fric = fn_hmt > 0.0f ? fn_hmt : 0.0f;\n"
    "    } else {\n"
    "        float a0 = sqrt_rdn;\n"
    "        fn = fn_hmt - sqrt(8.0f * DEM_PI * pm.coh * pm.e_star * a0 * a0 * a0);\n"
    "        fn_fric = fn_hmt > 0.0f ? fn_hmt : 0.0f;\n"
    "    }\n"
    "    float st = 8.0f * pm.g_star * sqrt_rdn;\n"
    "    float gt = pm.damp_coeff * sqrt(st * m_star);\n"
    "    float3 dt_tr = (dt_old - dot(dt_old, n) * n) + vt * dt;\n"
    "    float3 ft = -st * dt_tr - gt * vt;\n"
    "    float ft_lim = pm.mu_s * fn_fric;\n"
    "    float ft_mag = norm3_safe(ft);\n"
    "    if (ft_mag > ft_lim) {\n"
    "        if (ft_lim > 0.0f && ft_mag > 0.0f) {\n"
    "            float sc = ft_lim / ft_mag;\n"
    "            ft *= sc;\n"
    "            dt_tr *= sc;\n"
    "        } else {\n"
    "            ft = float3(0.0f);\n"
    "            dt_tr = float3(0.0f);\n"
    "        }\n"
    "    }\n"
    "    dt_new = dt_tr;\n"
    "    f_out = -fn * n + ft;\n"
    "    float3 tau = ell_i * cross(n, ft);\n"
    "    if (pm.rolling_model != DEM_ROLL_NONE && pm.mu_r > 0.0f && fn_fric > 0.0f) {\n"
    "        float3 wrel = wi - wj;\n"
    "        float tr_lim = pm.mu_r * r_star * fn_fric;\n"
    "        if (pm.rolling_model == DEM_ROLL_CDT) {\n"
    "            float wm = norm3_safe(wrel);\n"
    "            if (wm > 0.0f) tau -= (wrel / wm) * tr_lim;\n"
    "        } else {\n"
    "            float r2 = r_star * r_star;\n"
    "            float kr = st * r2;\n"
    "            float eta_r = pm.damp_coeff * sqrt(0.4f * st * m_star) * r2;\n"
    "            float3 rt = -(eta_r + kr * dt) * wrel;\n"
    "            float tm = norm3_safe(rt);\n"
    "            if (tm > tr_lim && tm > 0.0f) rt = (rt / tm) * tr_lim;\n"
    "            tau += rt;\n"
    "        }\n"
    "    }\n"
    "    t_out = tau;\n"
    "}\n"
    "\n"
    "inline bool eval_wall_geom(DemWall w, float4 pi, float t_el, uint flags,\n"
    "                           thread float3 &nc, thread float &dn,\n"
    "                           thread float &ell, thread float3 &vw,\n"
    "                           thread float3 &ww) {\n"
    "    float3 p = pi.xyz;\n"
    "    float ri = pi.w;\n"
    "    float3 wa = float3(w.a0, w.a1, w.a2);\n"
    "    float3 wb = float3(w.b0, w.b1, w.b2);\n"
    "    float3 wc = float3(w.c0, w.c1, w.c2);\n"
    "    float3 wd = float3(w.d0, w.d1, w.d2);\n"
    "    if (w.type == DEM_WALL_PLANE) {\n"
    "        float3 p0 = wa;\n"
    "        if (t_el != 0.0f && (flags & DEM_FLAG_NO_WALL_MOVE) == 0u) {\n"
    "            p0 += (dot(wc, wb) * t_el) * wb;\n"
    "        }\n"
    "        float dist = dot(p - p0, wb);\n"
    "        dn = ri - dist;\n"
    "        if (dn <= 0.0f) return false;\n"
    "        nc = -wb;\n"
    "        ell = dist > 0.0f ? dist : 0.0f;\n"
    "        ww = wd;\n"
    "        vw = wc + cross(ww, (p - dist * wb) - p0);\n"
    "        return true;\n"
    "    }\n"
    "    if (w.type == DEM_WALL_CYLINDER) {\n"
    "        float3 rel = p - wa;\n"
    "        float s = dot(rel, wb);\n"
    "        if (wd.y > 0.0f && fabs(s) > wd.y) return false;\n"
    "        float3 rv = rel - s * wb;\n"
    "        float rho = norm3_safe(rv);\n"
    "        float R = wd.x;\n"
    "        dn = rho + ri - R;\n"
    "        if (dn <= 0.0f) return false;\n"
    "        nc = (rho > 0.0f) ? (rv / rho) : float3(1.0f, 0.0f, 0.0f);\n"
    "        ell = (R - rho) > 0.0f ? (R - rho) : 0.0f;\n"
    "        ww = wd.z * wb;\n"
    "        vw = wc + cross(ww, R * nc);\n"
    "        return true;\n"
    "    }\n"
    "    if (w.type == DEM_WALL_CONE) {\n"
    "        float3 rel = p - wa;\n"
    "        float s = dot(rel, wb);\n"
    "        float r0 = wd.x, r1 = wd.y, zmin = wd.z, zmax = w.e0;\n"
    "        if (s < zmin - ri || s > zmax + ri) return false;\n"
    "        float3 rv = rel - s * wb;\n"
    "        float rho = norm3_safe(rv);\n"
    "        float3 rhat;\n"
    "        if (rho > 0.0f) {\n"
    "            rhat = rv / rho;\n"
    "        } else {\n"
    "            float3 c = (fabs(wb.x) < 0.9f) ? float3(0.0f, -wb.z, wb.y)\n"
    "                                           : float3(wb.z, 0.0f, -wb.x);\n"
    "            rhat = c / norm3_safe(c);\n"
    "        }\n"
    "        float ds = zmax - zmin, dr = r1 - r0;\n"
    "        float ab_len = norm3_safe(float3(ds, dr, 0.0f));\n"
    "        float t = clamp(((s - zmin) * (ds / ab_len) + (rho - r0) * (dr / ab_len)) / ab_len,\n"
    "                        0.0f, 1.0f);\n"
    "        float sq = zmin + t * ds, rq = r0 + t * dr;\n"
    "        float r_at_s = r0 + ((s - zmin) / ds) * dr;\n"
    "        if (t > 0.0f && t < 1.0f && rho > r_at_s) {\n"
    "            float ns = -dr / ab_len, nr = ds / ab_len;\n"
    "            dn = ri + (rho - r_at_s) * nr;\n"
    "            nc = ns * wb + nr * rhat;\n"
    "            ell = 0.0f;\n"
    "        } else {\n"
    "            float ms = sq - s, mr = rq - rho;\n"
    "            float md = norm3_safe(float3(ms, mr, 0.0f));\n"
    "            dn = ri - md;\n"
    "            if (dn <= 0.0f) return false;\n"
    "            if (md > 0.0f) {\n"
    "                nc = (ms / md) * wb + (mr / md) * rhat;\n"
    "            } else {\n"
    "                nc = (-dr / ab_len) * wb + (ds / ab_len) * rhat;\n"
    "            }\n"
    "            ell = md;\n"
    "        }\n"
    "        ww = w.e1 * wb;\n"
    "        vw = wc + cross(ww, rq * rhat);\n"
    "        return true;\n"
    "    }\n"
    "    float3 q = closest_pt_tri(p, wa, wb, wc);\n"
    "    float3 u = q - p;\n"
    "    float d = 0.0f;\n"
    "    if (!dist_within(u, ri, d)) return false;\n"
    "    dn = ri - d;\n"
    "    if (dn <= 0.0f) return false;\n"
    "    if (d > 0.0f) {\n"
    "        nc = u / d;\n"
    "    } else {\n"
    "        float3 cr = cross(wb - wa, wc - wa);\n"
    "        nc = -cr / norm3_safe(cr);\n"
    "    }\n"
    "    ell = d;\n"
    "    vw = wd;\n"
    "    ww = float3(0.0f);\n"
    "    return true;\n"
    "}\n"
    "\n"
    "// Validate caller-supplied CSR spatial hash cell_offsets and cell_particles\n"
    "kernel void dem_validate_grid(device const uint *cell_offsets [[buffer(0)]],\n"
    "                              device const uint *cell_particles [[buffer(1)]],\n"
    "                              device atomic_uint *ctl [[buffer(2)]],\n"
    "                              constant uint2 &P [[buffer(3)]],\n"
    "                              uint gid [[thread_position_in_grid]]) {\n"
    "    // P = {n_cells, n}\n"
    "    if (gid == 0u) {\n"
    "        if (cell_offsets[0] != 0u || cell_offsets[P.x] != P.y) {\n"
    "            atomic_fetch_or_explicit(&ctl[0], DEM_ST_RANGE, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    if (gid < P.x) {\n"
    "        if (cell_offsets[gid] > cell_offsets[gid + 1u]) {\n"
    "            atomic_fetch_or_explicit(&ctl[0], DEM_ST_RANGE, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    if (gid < P.y) {\n"
    "        if (cell_particles[gid] >= P.y) {\n"
    "            atomic_fetch_or_explicit(&ctl[0], DEM_ST_RANGE, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Pillar 2: Hertz-Mindlin-Tsuji Forces, Torques & Contact History\n"
    "kernel void dem_forces_eval(device const float *pos_rad [[buffer(0)]],\n"
    "                            device const float *vel_mass [[buffer(1)]],\n"
    "                            device const float *omega [[buffer(2)]],\n"
    "                            device const uint *mat_ids [[buffer(3)]],\n"
    "                            device const uint *cell_offsets [[buffer(4)]],\n"
    "                            device const uint *cell_particles [[buffer(5)]],\n"
    "                            device const uint *hist_in [[buffer(6)]],\n"
    "                            device float *force_out [[buffer(7)]],\n"
    "                            device float *torque_out [[buffer(8)]],\n"
    "                            device uint *hist_out [[buffer(9)]],\n"
    "                            constant DemPairMat *pm_tab [[buffer(10)]],\n"
    "                            constant DemWall *walls [[buffer(11)]],\n"
    "                            device atomic_uint *ctl [[buffer(12)]],\n"
    "                            constant DemForcesP &P [[buffer(13)]],\n"
    "                            uint gid [[thread_position_in_grid]],\n"
    "                            uint tid [[thread_index_in_threadgroup]]) {\n"
    "    threadgroup uint sm_c[256];\n"
    "    uint c_cnt = 0u;\n"
    "    uint i = P.i_start + gid;\n"
    "    if (i < P.i_end) {\n"
    "        float4 pi = ld4(pos_rad, i);\n"
    "        float4 vi = ld4(vel_mass, i);\n"
    "        float4 wi = ld4(omega, i);\n"
    "        uint cx = 0u, cy = 0u, cz = 0u;\n"
    "        uint f = validate_pos_rad(pi, P.g, cx, cy, cz);\n"
    "        if (!isfinite(vi.x) || !isfinite(vi.y) || !isfinite(vi.z) || !isfinite(vi.w) ||\n"
    "            !isfinite(wi.x) || !isfinite(wi.y) || !isfinite(wi.z)) f |= DEM_ST_NONFINITE;\n"
    "        if (vi.w <= 0.0f) f |= DEM_ST_RANGE;\n"
    "        uint mi_id = (P.has_mat_ids != 0u) ? mat_ids[i] : 0u;\n"
    "        if (mi_id >= P.n_materials) f |= DEM_ST_RANGE;\n"
    "        ulong hrow = (ulong)i * P.hist_slots;\n"
    "        uint h_pid[16];\n"
    "        uint h_in_cnt = 0u;\n"
    "        if (P.has_hist_in != 0u && P.hist_slots > 0u) {\n"
    "            for (uint s = 0u; s < P.hist_slots; s++) {\n"
    "                DemSlot sl = ld_slot(hist_in, hrow + s);\n"
    "                if (sl.partner_id == DEM_HIST_EMPTY) break;\n"
    "                if (!isfinite(sl.dt_x) || !isfinite(sl.dt_y) || !isfinite(sl.dt_z)) {\n"
    "                    f |= DEM_ST_NONFINITE;\n"
    "                }\n"
    "                h_pid[h_in_cnt++] = sl.partner_id;\n"
    "            }\n"
    "        }\n"
    "        if (f != 0u) {\n"
    "            atomic_fetch_or_explicit(&ctl[0], f, memory_order_relaxed);\n"
    "        } else if (atomic_load_explicit(&ctl[0], memory_order_relaxed) == 0u) {\n"
    "            float ri = pi.w, mi = vi.w;\n"
    "            float3 F = float3(P.gx, P.gy, P.gz) * mi;\n"
    "            float3 T = float3(0.0f);\n"
    "            float3 L = float3(float(P.g.nx), float(P.g.ny), float(P.g.nz)) * P.g.h;\n"
    "            uint yn[3], zn[3], nyc = 0u, nzc = 0u;\n"
    "            uint xr0[2], xr1[2], nxr = 0u;\n"
    "            axis_neighbors(cy, P.g.ny, (P.g.periodic & DEM_PERIODIC_Y) != 0u, yn, nyc);\n"
    "            axis_neighbors(cz, P.g.nz, (P.g.periodic & DEM_PERIODIC_Z) != 0u, zn, nzc);\n"
    "            x_ranges(cx, P.g.nx, (P.g.periodic & DEM_PERIODIC_X) != 0u, xr0, xr1, nxr);\n"
    "            uint h_cnt = 0u;\n"
    "            bool nonfin_nbr = false;\n"
    "            for (uint iz = 0u; iz < nzc && !nonfin_nbr; iz++) {\n"
    "                uint zb = zn[iz] * P.g.ny;\n"
    "                for (uint iy = 0u; iy < nyc && !nonfin_nbr; iy++) {\n"
    "                    uint rb = (zb + yn[iy]) * P.g.nx;\n"
    "                    for (uint ir = 0u; ir < nxr && !nonfin_nbr; ir++) {\n"
    "                        uint s = cell_offsets[rb + xr0[ir]];\n"
    "                        uint e = cell_offsets[rb + xr1[ir]];\n"
    "                        for (uint k = s; k < e; k++) {\n"
    "                            uint j = cell_particles[k];\n"
    "                            if (j == i) continue;\n"
    "                            float4 pj = ld4(pos_rad, j);\n"
    "                            float3 d = disp_periodic(pi.xyz, pj.xyz, P.g, L);\n"
    "                            float cut = ri + pj.w;\n"
    "                            float dist = 0.0f;\n"
    "                            if (!dist_within(d, cut, dist)) continue;\n"
    "                            float dn = cut - dist;\n"
    "                            if (dn <= 0.0f) continue;\n"
    "                            float4 vj = ld4(vel_mass, j);\n"
    "                            float4 wj = ld4(omega, j);\n"
    "                            if (!isfinite(vj.x) || !isfinite(vj.y) || !isfinite(vj.z) ||\n"
    "                                !isfinite(vj.w) || !isfinite(wj.x) || !isfinite(wj.y) ||\n"
    "                                !isfinite(wj.z) || !isfinite(pj.w)) {\n"
    "                                f |= DEM_ST_NONFINITE; nonfin_nbr = true; break;\n"
    "                            }\n"
    "                            uint mj_id = (P.has_mat_ids != 0u) ? mat_ids[j] : 0u;\n"
    "                            if (vj.w <= 0.0f || pj.w <= 0.0f || mj_id >= P.n_materials) {\n"
    "                                f |= DEM_ST_RANGE;\n"
    "                                continue;\n"
    "                            }\n"
    "                            float3 nc = (dist > 0.0f) ? (d / dist)\n"
    "                                                      : float3(0.0f, 0.0f, (i < j) ? 1.0f : -1.0f);\n"
    "                            float r_sum = ri + pj.w;\n"
    "                            float r_star = ri * (pj.w / r_sum);\n"
    "                            float m_star = mi * (vj.w / (mi + vj.w));\n"
    "                            float ell_i = dist * (ri / r_sum);\n"
    "                            float ell_j = dist * (pj.w / r_sum);\n"
    "                            DemPairMat pm = pm_tab[mi_id * DEM_MAX_MATERIALS + mj_id];\n"
    "                            float3 dt_old = float3(0.0f);\n"
    "                            for (uint hs = 0u; hs < h_in_cnt; hs++) {\n"
    "                                if (h_pid[hs] == j) {\n"
    "                                    DemSlot sl = ld_slot(hist_in, hrow + hs);\n"
    "                                    dt_old = float3(sl.dt_x, sl.dt_y, sl.dt_z);\n"
    "                                    break;\n"
    "                                }\n"
    "                            }\n"
    "                            float3 fc, tc, dt_new;\n"
    "                            eval_hmt(nc, dn, ell_i, ell_j, r_star, m_star, vi.xyz, wi.xyz,\n"
    "                                     vj.xyz, wj.xyz, pm, P.dt, dt_old, fc, tc, dt_new);\n"
    "                            F += fc; T += tc;\n"
    "                            c_cnt++;\n"
    "                            if (P.has_hist_out != 0u && h_cnt < P.hist_slots) {\n"
    "                                st_slot(hist_out, hrow + h_cnt, j, dt_new);\n"
    "                                h_cnt++;\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            if (!nonfin_nbr) {\n"
    "                for (uint w = 0u; w < P.n_walls; w++) {\n"
    "                    float3 nc, vw, ww;\n"
    "                    float dn = 0.0f, ell = 0.0f;\n"
    "                    if (!eval_wall_geom(walls[w], pi, P.t_elapsed, P.flags, nc, dn, ell, vw, ww)) continue;\n"
    "                    DemPairMat pm = pm_tab[mi_id * DEM_MAX_MATERIALS + walls[w].mat_id];\n"
    "                    uint wid = DEM_HIST_WALL_BASE | w;\n"
    "                    float3 dt_old = float3(0.0f);\n"
    "                    for (uint hs = 0u; hs < h_in_cnt; hs++) {\n"
    "                        if (h_pid[hs] == wid) {\n"
    "                            DemSlot sl = ld_slot(hist_in, hrow + hs);\n"
    "                            dt_old = float3(sl.dt_x, sl.dt_y, sl.dt_z);\n"
    "                            break;\n"
    "                        }\n"
    "                    }\n"
    "                    float3 fc, tc, dt_new;\n"
    "                    eval_hmt(nc, dn, ell, 0.0f, ri, mi, vi.xyz, wi.xyz, vw, ww, pm, P.dt,\n"
    "                             dt_old, fc, tc, dt_new);\n"
    "                    F += fc; T += tc;\n"
    "                    if (P.has_hist_out != 0u && h_cnt < P.hist_slots) {\n"
    "                        st_slot(hist_out, hrow + h_cnt, wid, dt_new);\n"
    "                        h_cnt++;\n"
    "                    }\n"
    "                }\n"
    "                if (P.has_hist_out != 0u) {\n"
    "                    for (uint s = h_cnt; s < P.hist_slots; s++) {\n"
    "                        st_slot(hist_out, hrow + s, DEM_HIST_EMPTY, float3(0.0f));\n"
    "                    }\n"
    "                }\n"
    "                if (!isfinite(F.x) || !isfinite(F.y) || !isfinite(F.z) ||\n"
    "                    !isfinite(T.x) || !isfinite(T.y) || !isfinite(T.z)) f |= DEM_ST_NONFINITE;\n"
    "            }\n"
    "            if (f != 0u) {\n"
    "                atomic_fetch_or_explicit(&ctl[0], f, memory_order_relaxed);\n"
    "                c_cnt = 0u;\n"
    "            } else {\n"
    "                st4(force_out, i, float4(F, 0.0f));\n"
    "                st4(torque_out, i, float4(T, 0.0f));\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    sm_c[tid] = c_cnt;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) sm_c[tid] += sm_c[tid + s];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u && sm_c[0] > 0u) atomic_fetch_add_explicit(&ctl[1], sm_c[0], memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// Pack kinematics into cell-sorted order for L1-coherent multi-substep loop\n"
    "kernel void dem_step_pack_sorted(device const float *pos [[buffer(0)]],\n"
    "                                 device const float *vel [[buffer(1)]],\n"
    "                                 device const float *omg [[buffer(2)]],\n"
    "                                 device const uint *mat_ids [[buffer(3)]],\n"
    "                                 device const uint *cell_particles [[buffer(4)]],\n"
    "                                 device float *s_pos [[buffer(5)]],\n"
    "                                 device float *s_vel [[buffer(6)]],\n"
    "                                 device float *s_omg [[buffer(7)]],\n"
    "                                 device uint *s_mat [[buffer(8)]],\n"
    "                                 device atomic_uint *ctl [[buffer(9)]],\n"
    "                                 constant DemForcesP &P [[buffer(10)]],\n"
    "                                 uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.g.n || gid.y >= P.g.batch) return;\n"
    "    ulong base = (ulong)gid.y * P.g.n;\n"
    "    uint st0 = atomic_load_explicit(&ctl[0], memory_order_relaxed);\n"
    "    ulong v_idx = base + gid.x;\n"
    "    float4 vv = ld4(vel, v_idx);\n"
    "    float4 ww = ld4(omg, v_idx);\n"
    "    uint vf = 0u;\n"
    "    if (!isfinite(vv.x) || !isfinite(vv.y) || !isfinite(vv.z) || !isfinite(vv.w) ||\n"
    "        !isfinite(ww.x) || !isfinite(ww.y) || !isfinite(ww.z)) vf |= DEM_ST_NONFINITE;\n"
    "    if (vv.w <= 0.0f) vf |= DEM_ST_RANGE;\n"
    "    uint vmid = (P.has_mat_ids != 0u) ? mat_ids[v_idx] : 0u;\n"
    "    if (vmid >= P.n_materials) vf |= DEM_ST_RANGE;\n"
    "    if (vf != 0u) { atomic_fetch_or_explicit(&ctl[0], vf, memory_order_relaxed); return; }\n"
    "    if (st0 != 0u) return;\n"
    "    uint pid = cell_particles[v_idx];\n"
    "    ulong src = base + pid;\n"
    "    uint mid = (P.has_mat_ids != 0u) ? mat_ids[src] : 0u;\n"
    "    st4(s_pos, v_idx, ld4(pos, src));\n"
    "    st4(s_vel, v_idx, ld4(vel, src));\n"
    "    st4(s_omg, v_idx, ld4(omg, src));\n"
    "    s_mat[v_idx] = mid;\n"
    "}\n"
    "\n"
    "// Initialize or copy persistent history buffer (breaks at first EMPTY slot)\n"
    "kernel void dem_init_hist(device const uint *hist_in [[buffer(0)]],\n"
    "                          device uint *hist_dst [[buffer(1)]],\n"
    "                          device atomic_uint *ctl [[buffer(2)]],\n"
    "                          constant uint3 &P [[buffer(3)]],\n"
    "                          uint gid [[thread_position_in_grid]]) {\n"
    "    // P = {total_n, hist_slots, has_hist_in}\n"
    "    if (gid >= P.x) return;\n"
    "    ulong base = (ulong)gid * P.y;\n"
    "    if (P.z != 0u) {\n"
    "        bool ended = false;\n"
    "        for (uint s = 0u; s < P.y; s++) {\n"
    "            if (!ended) {\n"
    "                DemSlot sl = ld_slot(hist_in, base + s);\n"
    "                if (sl.partner_id == DEM_HIST_EMPTY) {\n"
    "                    ended = true;\n"
    "                    st_slot(hist_dst, base + s, DEM_HIST_EMPTY, float3(0.0f));\n"
    "                } else {\n"
    "                    if (!isfinite(sl.dt_x) || !isfinite(sl.dt_y) || !isfinite(sl.dt_z)) {\n"
    "                        atomic_fetch_or_explicit(&ctl[0], DEM_ST_NONFINITE, memory_order_relaxed);\n"
    "                    }\n"
    "                    st_slot(hist_dst, base + s, sl.partner_id, float3(sl.dt_x, sl.dt_y, sl.dt_z));\n"
    "                }\n"
    "            } else {\n"
    "                st_slot(hist_dst, base + s, DEM_HIST_EMPTY, float3(0.0f));\n"
    "            }\n"
    "        }\n"
    "    } else {\n"
    "        for (uint s = 0u; s < P.y; s++) {\n"
    "            st_slot(hist_dst, base + s, DEM_HIST_EMPTY, float3(0.0f));\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Pillar 3: Single-CB Multi-Substep Velocity-Verlet (Cell-Sorted Coherent)\n"
    "kernel void dem_step_eval_integrate(\n"
    "    device const float *s_pos [[buffer(0)]],\n"
    "    device const float *s_vel [[buffer(1)]],\n"
    "    device const float *s_omg [[buffer(2)]],\n"
    "    device const uint *s_mat [[buffer(3)]],\n"
    "    device const uint *p_cid [[buffer(4)]],\n"
    "    device const uint *cell_offsets [[buffer(5)]],\n"
    "    device const uint *cell_particles [[buffer(6)]],\n"
    "    device const uint *hist_cur [[buffer(7)]],\n"
    "    device float *pos_nxt [[buffer(8)]],\n"
    "    device float *vel_nxt [[buffer(9)]],\n"
    "    device float *omg_nxt [[buffer(10)]],\n"
    "    device uint *hist_nxt [[buffer(11)]],\n"
    "    constant DemPairMat *pm_tab [[buffer(12)]],\n"
    "    constant DemWall *walls [[buffer(13)]],\n"
    "    device atomic_uint *ctl [[buffer(14)]],\n"
    "    constant DemForcesP &P [[buffer(15)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.g.n || gid.y >= P.g.batch) return;\n"
    "    if (atomic_load_explicit(&ctl[0], memory_order_relaxed) != 0u) return;\n"
    "    ulong base = (ulong)gid.y * P.g.n;\n"
    "    ulong ob = (ulong)gid.y * (P.g.n_cells + 1u);\n"
    "    ulong k_idx = base + gid.x;\n"
    "    uint pid = cell_particles[k_idx];\n"
    "    ulong p_idx = base + pid;\n"
    "    float4 pi = ld4(s_pos, k_idx);\n"
    "    float4 vi = ld4(s_vel, k_idx);\n"
    "    float4 wi = ld4(s_omg, k_idx);\n"
    "    uint mi_id = s_mat[k_idx];\n"
    "    uint cid = p_cid[p_idx];\n"
    "    uint nx = P.g.nx, ny = P.g.ny, nz = P.g.nz;\n"
    "    uint cx = cid % nx;\n"
    "    uint tmp = cid / nx;\n"
    "    uint cy = tmp % ny;\n"
    "    uint cz = tmp / ny;\n"
    "    float ri = pi.w, mi = vi.w;\n"
    "    float3 F = float3(P.gx, P.gy, P.gz) * mi;\n"
    "    float3 T = float3(0.0f);\n"
    "    float3 L = float3(float(nx), float(ny), float(nz)) * P.g.h;\n"
    "    uint yn[3], zn[3], nyc = 0u, nzc = 0u;\n"
    "    uint xr0[2], xr1[2], nxr = 0u;\n"
    "    axis_neighbors(cy, ny, (P.g.periodic & DEM_PERIODIC_Y) != 0u, yn, nyc);\n"
    "    axis_neighbors(cz, nz, (P.g.periodic & DEM_PERIODIC_Z) != 0u, zn, nzc);\n"
    "    x_ranges(cx, nx, (P.g.periodic & DEM_PERIODIC_X) != 0u, xr0, xr1, nxr);\n"
    "    ulong hrow = p_idx * P.hist_slots;\n"
    "    float dt_h = (P.stage == 0u) ? 0.0f : P.dt;\n"
    "    bool write_h = (P.stage != 0u) && (P.has_hist_out != 0u) && (P.hist_slots > 0u);\n"
    "    uint h_cnt = 0u;\n"
    "    for (uint iz = 0u; iz < nzc; iz++) {\n"
    "        uint zb = zn[iz] * ny;\n"
    "        for (uint iy = 0u; iy < nyc; iy++) {\n"
    "            uint rb = (zb + yn[iy]) * nx;\n"
    "            for (uint ir = 0u; ir < nxr; ir++) {\n"
    "                uint s = cell_offsets[ob + rb + xr0[ir]];\n"
    "                uint e = cell_offsets[ob + rb + xr1[ir]];\n"
    "                for (uint k = s; k < e; k++) {\n"
    "                    uint j = cell_particles[base + k];\n"
    "                    if (j == pid) continue;\n"
    "                    float4 pj = ld4(s_pos, base + k);\n"
    "                    float3 d = disp_periodic(pi.xyz, pj.xyz, P.g, L);\n"
    "                    float cut = ri + pj.w;\n"
    "                    float dist = 0.0f;\n"
    "                    if (!dist_within(d, cut, dist)) continue;\n"
    "                    float dn = cut - dist;\n"
    "                    if (dn <= 0.0f) continue;\n"
    "                    float4 vj = ld4(s_vel, base + k);\n"
    "                    float4 wj = ld4(s_omg, base + k);\n"
    "                    uint mj_id = s_mat[base + k];\n"
    "                    float3 nc = (dist > 0.0f) ? (d / dist)\n"
    "                                              : float3(0.0f, 0.0f, (pid < j) ? 1.0f : -1.0f);\n"
    "                    float r_sum = ri + pj.w;\n"
    "                    float r_star = ri * (pj.w / r_sum);\n"
    "                    float m_star = mi * (vj.w / (mi + vj.w));\n"
    "                    float ell_i = dist * (ri / r_sum);\n"
    "                    float ell_j = dist * (pj.w / r_sum);\n"
    "                    DemPairMat pm = pm_tab[mi_id * DEM_MAX_MATERIALS + mj_id];\n"
    "                    float3 dt_old = (P.hist_slots > 0u)\n"
    "                        ? hist_lookup(hist_cur, hrow, P.hist_slots, j) : float3(0.0f);\n"
    "                    float3 fc, tc, dt_new;\n"
    "                    eval_hmt(nc, dn, ell_i, ell_j, r_star, m_star, vi.xyz, wi.xyz,\n"
    "                             vj.xyz, wj.xyz, pm, dt_h, dt_old, fc, tc, dt_new);\n"
    "                    F += fc; T += tc;\n"
    "                    if (write_h && h_cnt < P.hist_slots) {\n"
    "                        st_slot(hist_nxt, hrow + h_cnt, j, dt_new);\n"
    "                        h_cnt++;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    for (uint w = 0u; w < P.n_walls; w++) {\n"
    "        float3 nc, vw, ww;\n"
    "        float dn = 0.0f, ell = 0.0f;\n"
    "        if (!eval_wall_geom(walls[w], pi, P.t_elapsed, P.flags, nc, dn, ell, vw, ww)) continue;\n"
    "        DemPairMat pm = pm_tab[mi_id * DEM_MAX_MATERIALS + walls[w].mat_id];\n"
    "        uint wid = DEM_HIST_WALL_BASE | w;\n"
    "        float3 dt_old = (P.hist_slots > 0u)\n"
    "            ? hist_lookup(hist_cur, hrow, P.hist_slots, wid) : float3(0.0f);\n"
    "        float3 fc, tc, dt_new;\n"
    "        eval_hmt(nc, dn, ell, 0.0f, ri, mi, vi.xyz, wi.xyz, vw, ww, pm, dt_h,\n"
    "                 dt_old, fc, tc, dt_new);\n"
    "        F += fc; T += tc;\n"
    "        if (write_h && h_cnt < P.hist_slots) {\n"
    "            st_slot(hist_nxt, hrow + h_cnt, wid, dt_new);\n"
    "            h_cnt++;\n"
    "        }\n"
    "    }\n"
    "    if (write_h) {\n"
    "        for (uint s = h_cnt; s < P.hist_slots; s++) {\n"
    "            st_slot(hist_nxt, hrow + s, DEM_HIST_EMPTY, float3(0.0f));\n"
    "        }\n"
    "    }\n"
    "    float3 a = F / mi;\n"
    "    float3 al = float3(\n"
    "        T.x == 0.0f ? 0.0f : (2.5f * ((T.x / mi) / ri) / ri),\n"
    "        T.y == 0.0f ? 0.0f : (2.5f * ((T.y / mi) / ri) / ri),\n"
    "        T.z == 0.0f ? 0.0f : (2.5f * ((T.z / mi) / ri) / ri));\n"
    "    float hdt = 0.5f * P.dt;\n"
    "    float3 v = vi.xyz, wv = wi.xyz, x = pi.xyz;\n"
    "    if (P.stage == 0u) {\n"
    "        v += hdt * a; wv += hdt * al; x += P.dt * v;\n"
    "    } else if (P.stage == 1u) {\n"
    "        v = (v + hdt * a) * P.ldf + hdt * a;\n"
    "        wv = (wv + hdt * al) * P.adf + hdt * al;\n"
    "        x += P.dt * v;\n"
    "    } else {\n"
    "        v = (v + hdt * a) * P.ldf;\n"
    "        wv = (wv + hdt * al) * P.adf;\n"
    "    }\n"
    "    if (P.stage != 2u) {\n"
    "        if ((P.g.periodic & DEM_PERIODIC_X) != 0u) x.x = wrap_axis(x.x, P.g.ox, L.x);\n"
    "        if ((P.g.periodic & DEM_PERIODIC_Y) != 0u) x.y = wrap_axis(x.y, P.g.oy, L.y);\n"
    "        if ((P.g.periodic & DEM_PERIODIC_Z) != 0u) x.z = wrap_axis(x.z, P.g.oz, L.z);\n"
    "    }\n"
    "    if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) ||\n"
    "        !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) ||\n"
    "        !isfinite(wv.x) || !isfinite(wv.y) || !isfinite(wv.z)) {\n"
    "        atomic_fetch_or_explicit(&ctl[0], DEM_ST_NONFINITE, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    st4(pos_nxt, p_idx, float4(x, ri));\n"
    "    st4(vel_nxt, p_idx, float4(v, mi));\n"
    "    st4(omg_nxt, p_idx, float4(wv, 0.0f));\n"
    "}\n";

// MSL Part 3: Multi-Sphere Clumps (Symplectic DLM), Love-Weber Diagnostics & DemSsq Summary
static const char kDemMslPart3[] =
    "\n"
    "inline float3 quat_rot(float4 q, float3 v) {\n"
    "    float3 qv = float3(q.y, q.z, q.w);\n"
    "    float3 t = 2.0f * cross(qv, v);\n"
    "    return v + q.x * t + cross(qv, t);\n"
    "}\n"
    "inline float3 quat_rot_inv(float4 q, float3 v) {\n"
    "    return quat_rot(float4(q.x, -q.y, -q.z, -q.w), v);\n"
    "}\n"
    "inline void dlm_axis(thread float4 &q, thread float3 &pi, float I_ax,\n"
    "                     float tau, int ax) {\n"
    "    float pa = (ax == 0) ? pi.x : ((ax == 1) ? pi.y : pi.z);\n"
    "    float theta = (pa / I_ax) * tau;\n"
    "    float h = 0.5f * theta;\n"
    "    float ch = cos(h), sh = sin(h);\n"
    "    float ct = ch * ch - sh * sh;\n"
    "    float st = 2.0f * sh * ch;\n"
    "    float w = q.x, x = q.y, y = q.z, z = q.w;\n"
    "    if (ax == 0) {\n"
    "        q = float4(w * ch - x * sh, w * sh + x * ch, y * ch + z * sh, z * ch - y * sh);\n"
    "        float p1 = pi.y, p2 = pi.z;\n"
    "        pi.y = ct * p1 + st * p2; pi.z = -st * p1 + ct * p2;\n"
    "    } else if (ax == 1) {\n"
    "        q = float4(w * ch - y * sh, x * ch - z * sh, w * sh + y * ch, z * ch + x * sh);\n"
    "        float p2 = pi.z, p0 = pi.x;\n"
    "        pi.z = ct * p2 + st * p0; pi.x = -st * p2 + ct * p0;\n"
    "    } else {\n"
    "        q = float4(w * ch - z * sh, x * ch + y * sh, y * ch - x * sh, w * sh + z * ch);\n"
    "        float p0 = pi.x, p1 = pi.y;\n"
    "        pi.x = ct * p0 + st * p1; pi.y = -st * p0 + ct * p1;\n"
    "    }\n"
    "}\n"
    "inline void dlm_free_step(thread float4 &q, thread float3 &pi, float3 I, float dt) {\n"
    "    float hdt = 0.5f * dt;\n"
    "    dlm_axis(q, pi, I.x, hdt, 0);\n"
    "    dlm_axis(q, pi, I.y, hdt, 1);\n"
    "    dlm_axis(q, pi, I.z, dt, 2);\n"
    "    dlm_axis(q, pi, I.y, hdt, 1);\n"
    "    dlm_axis(q, pi, I.x, hdt, 0);\n"
    "    float qn = sqrt(dot(q, q));\n"
    "    if (qn > 0.0f) q /= qn;\n"
    "}\n"
    "\n"
    "// Pillar 4A: Map rigid clump poses to constituent spheres\n"
    "kernel void dem_clump_map_poses(\n"
    "    device const float *c_pos [[buffer(0)]],\n"
    "    device const float *c_quat [[buffer(1)]],\n"
    "    device const float *c_vel [[buffer(2)]],\n"
    "    device const float *c_omg [[buffer(3)]],\n"
    "    device const float *c_iner [[buffer(4)]],\n"
    "    device const float *loc_sph [[buffer(5)]],\n"
    "    device const uint *c_mat [[buffer(6)]],\n"
    "    device float *s_pos [[buffer(7)]],\n"
    "    device float *s_vel [[buffer(8)]],\n"
    "    device float *s_omg [[buffer(9)]],\n"
    "    device uint *s_mat [[buffer(10)]],\n"
    "    device atomic_uint *ctl [[buffer(11)]],\n"
    "    constant DemForcesP &P [[buffer(12)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    if (gid.x >= P.n_clumps || gid.y >= P.g.batch) return;\n"
    "    ulong cidx = (ulong)gid.y * P.n_clumps + gid.x;\n"
    "    float4 pm = ld4(c_pos, cidx);\n"
    "    float4 q = ld4(c_quat, cidx);\n"
    "    float4 v = ld4(c_vel, cidx);\n"
    "    float4 wb = ld4(c_omg, cidx);\n"
    "    float4 I = ld4(c_iner, cidx);\n"
    "    uint f = 0u;\n"
    "    if (!isfinite(pm.x) || !isfinite(pm.y) || !isfinite(pm.z) || !isfinite(pm.w) ||\n"
    "        !isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z) || !isfinite(q.w) ||\n"
    "        !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) ||\n"
    "        !isfinite(wb.x) || !isfinite(wb.y) || !isfinite(wb.z) ||\n"
    "        !isfinite(I.x) || !isfinite(I.y) || !isfinite(I.z)) {\n"
    "        atomic_fetch_or_explicit(&ctl[0], DEM_ST_NONFINITE, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    float qn2 = dot(q, q);\n"
    "    if (!isfinite(qn2)) {\n"
    "        atomic_fetch_or_explicit(&ctl[0], DEM_ST_NONFINITE, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    if (pm.w <= 0.0f || I.x <= 0.0f || I.y <= 0.0f || I.z <= 0.0f ||\n"
    "        qn2 <= 0.0f || fabs(sqrt(qn2) - 1.0f) > 1.0e-2f) f |= DEM_ST_RANGE;\n"
    "    uint mid = (P.has_mat_ids != 0u) ? c_mat[cidx] : 0u;\n"
    "    if (mid >= P.n_materials) f |= DEM_ST_RANGE;\n"
    "    float4 qn = (qn2 > 0.0f) ? (q / sqrt(qn2)) : float4(1.0f, 0.0f, 0.0f, 0.0f);\n"
    "    float3 ww = quat_rot(qn, wb.xyz);\n"
    "    ulong sbase = cidx * P.sc;\n"
    "    for (uint s = 0u; s < P.sc; s++) {\n"
    "        float4 ls = ld4(loc_sph, sbase + s);\n"
    "        if (!isfinite(ls.x) || !isfinite(ls.y) || !isfinite(ls.z) || !isfinite(ls.w)) {\n"
    "            f |= DEM_ST_NONFINITE;\n"
    "            continue;\n"
    "        }\n"
    "        if (ls.w <= 0.0f) f |= DEM_ST_RANGE;\n"
    "        float3 rw = quat_rot(qn, ls.xyz);\n"
    "        st4(s_pos, sbase + s, float4(pm.xyz + rw, ls.w));\n"
    "        st4(s_vel, sbase + s, float4(v.xyz + cross(ww, rw), pm.w));\n"
    "        st4(s_omg, sbase + s, float4(ww, 0.0f));\n"
    "        s_mat[sbase + s] = mid;\n"
    "    }\n"
    "    if (f != 0u) atomic_fetch_or_explicit(&ctl[0], f, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// Pillar 4B: Rigid Clump Contact Accumulation & Symplectic DLM Integration\n"
    "kernel void dem_clump_eval_integrate(\n"
    "    device const float *c_pos_cur [[buffer(0)]],\n"
    "    device const float *c_quat_cur [[buffer(1)]],\n"
    "    device const float *c_vel_cur [[buffer(2)]],\n"
    "    device const float *c_omg_cur [[buffer(3)]],\n"
    "    device const float *c_iner [[buffer(4)]],\n"
    "    device const float *loc_sph [[buffer(5)]],\n"
    "    device const float *s_pos [[buffer(6)]],\n"
    "    device const float *s_vel [[buffer(7)]],\n"
    "    device const float *s_omg [[buffer(8)]],\n"
    "    device const uint *s_mat [[buffer(9)]],\n"
    "    device const uint *p_cid [[buffer(10)]],\n"
    "    device const uint *cell_offsets [[buffer(11)]],\n"
    "    device const uint *cell_particles [[buffer(12)]],\n"
    "    device const uint *hist_cur [[buffer(13)]],\n"
    "    device float *c_pos_nxt [[buffer(14)]],\n"
    "    device float *c_quat_nxt [[buffer(15)]],\n"
    "    device float *c_vel_nxt [[buffer(16)]],\n"
    "    device float *c_omg_nxt [[buffer(17)]],\n"
    "    device uint *hist_nxt [[buffer(18)]],\n"
    "    constant DemPairMat *pm_tab [[buffer(19)]],\n"
    "    constant DemWall *walls [[buffer(20)]],\n"
    "    device atomic_uint *ctl [[buffer(21)]],\n"
    "    constant DemForcesP &P [[buffer(22)]],\n"
    "    uint2 gid [[thread_position_in_grid]]) {\n"
    "    uint c = P.i_start + gid.x;\n"
    "    if (c >= P.i_end || gid.y >= P.g.batch) return;\n"
    "    if (atomic_load_explicit(&ctl[0], memory_order_relaxed) != 0u) return;\n"
    "    ulong cidx = (ulong)gid.y * P.n_clumps + c;\n"
    "    ulong s_ens_base = (ulong)gid.y * P.g.n;\n"
    "    ulong ob = (ulong)gid.y * (P.g.n_cells + 1u);\n"
    "    float4 pm = ld4(c_pos_cur, cidx);\n"
    "    float4 q = ld4(c_quat_cur, cidx);\n"
    "    float4 vin = ld4(c_vel_cur, cidx);\n"
    "    float4 win = ld4(c_omg_cur, cidx);\n"
    "    float4 I = ld4(c_iner, cidx);\n"
    "    float qn = sqrt(dot(q, q));\n"
    "    if (qn > 0.0f) q /= qn;\n"
    "    float M = pm.w;\n"
    "    float3 F = float3(P.gx, P.gy, P.gz) * M;\n"
    "    float3 Tw = float3(0.0f);\n"
    "    uint nx = P.g.nx, ny = P.g.ny, nz = P.g.nz;\n"
    "    float3 L = float3(float(nx), float(ny), float(nz)) * P.g.h;\n"
    "    float dt_h = (P.stage == 0u) ? 0.0f : P.dt;\n"
    "    bool write_h = (P.stage != 0u) && (P.has_hist_out != 0u) && (P.hist_slots > 0u);\n"
    "    for (uint s = 0u; s < P.sc; s++) {\n"
    "        uint si = c * P.sc + s;\n"
    "        ulong s_idx = s_ens_base + si;\n"
    "        float4 pi = ld4(s_pos, s_idx);\n"
    "        float4 vi = ld4(s_vel, s_idx);\n"
    "        float4 wi = ld4(s_omg, s_idx);\n"
    "        uint mi_id = s_mat[s_idx];\n"
    "        uint cid = p_cid[s_idx];\n"
    "        uint cx = cid % nx;\n"
    "        uint tmp = cid / nx;\n"
    "        uint cy = tmp % ny;\n"
    "        uint cz = tmp / ny;\n"
    "        uint yn[3], zn[3], nyc = 0u, nzc = 0u;\n"
    "        uint xr0[2], xr1[2], nxr = 0u;\n"
    "        axis_neighbors(cy, ny, (P.g.periodic & DEM_PERIODIC_Y) != 0u, yn, nyc);\n"
    "        axis_neighbors(cz, nz, (P.g.periodic & DEM_PERIODIC_Z) != 0u, zn, nzc);\n"
    "        x_ranges(cx, nx, (P.g.periodic & DEM_PERIODIC_X) != 0u, xr0, xr1, nxr);\n"
    "        float3 fs = float3(0.0f), ts = float3(0.0f);\n"
    "        ulong hrow = s_idx * P.hist_slots;\n"
    "        uint h_cnt = 0u;\n"
    "        for (uint iz = 0u; iz < nzc; iz++) {\n"
    "            uint zb = zn[iz] * ny;\n"
    "            for (uint iy = 0u; iy < nyc; iy++) {\n"
    "                uint rb = (zb + yn[iy]) * nx;\n"
    "                for (uint ir = 0u; ir < nxr; ir++) {\n"
    "                    uint st0 = cell_offsets[ob + rb + xr0[ir]];\n"
    "                    uint en0 = cell_offsets[ob + rb + xr1[ir]];\n"
    "                    for (uint k = st0; k < en0; k++) {\n"
    "                        uint j = cell_particles[s_ens_base + k];\n"
    "                        if ((j / P.sc) == c) continue;\n"
    "                        ulong j_idx = s_ens_base + j;\n"
    "                        float4 pj = ld4(s_pos, j_idx);\n"
    "                        float3 d = disp_periodic(pi.xyz, pj.xyz, P.g, L);\n"
    "                        float cut = pi.w + pj.w;\n"
    "                        float dist = 0.0f;\n"
    "                        if (!dist_within(d, cut, dist)) continue;\n"
    "                        float dn = cut - dist;\n"
    "                        if (dn <= 0.0f) continue;\n"
    "                        float4 vj = ld4(s_vel, j_idx);\n"
    "                        float4 wj = ld4(s_omg, j_idx);\n"
    "                        uint mj_id = s_mat[j_idx];\n"
    "                        float3 nc = (dist > 0.0f) ? (d / dist)\n"
    "                                                  : float3(0.0f, 0.0f, (si < j) ? 1.0f : -1.0f);\n"
    "                        float r_sum = pi.w + pj.w;\n"
    "                        float r_star = pi.w * (pj.w / r_sum);\n"
    "                        float m_star = vi.w * (vj.w / (vi.w + vj.w));\n"
    "                        float ell_i = dist * (pi.w / r_sum);\n"
    "                        float ell_j = dist * (pj.w / r_sum);\n"
    "                        DemPairMat pmt = pm_tab[mi_id * DEM_MAX_MATERIALS + mj_id];\n"
    "                        float3 dt_old = (P.hist_slots > 0u)\n"
    "                            ? hist_lookup(hist_cur, hrow, P.hist_slots, j) : float3(0.0f);\n"
    "                        float3 fc, tc, dt_new;\n"
    "                        eval_hmt(nc, dn, ell_i, ell_j, r_star, m_star, vi.xyz, wi.xyz,\n"
    "                                 vj.xyz, wj.xyz, pmt, dt_h, dt_old, fc, tc, dt_new);\n"
    "                        fs += fc; ts += tc;\n"
    "                        if (write_h && h_cnt < P.hist_slots) {\n"
    "                            st_slot(hist_nxt, hrow + h_cnt, j, dt_new);\n"
    "                            h_cnt++;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        for (uint w = 0u; w < P.n_walls; w++) {\n"
    "            float3 nc, vw, ww;\n"
    "            float dn = 0.0f, ell = 0.0f;\n"
    "            if (!eval_wall_geom(walls[w], pi, P.t_elapsed, P.flags, nc, dn, ell, vw, ww)) continue;\n"
    "            DemPairMat pmt = pm_tab[mi_id * DEM_MAX_MATERIALS + walls[w].mat_id];\n"
    "            uint wid = DEM_HIST_WALL_BASE | w;\n"
    "            float3 dt_old = (P.hist_slots > 0u)\n"
    "                ? hist_lookup(hist_cur, hrow, P.hist_slots, wid) : float3(0.0f);\n"
    "            float3 fc, tc, dt_new;\n"
    "            eval_hmt(nc, dn, ell, 0.0f, pi.w, vi.w, vi.xyz, wi.xyz, vw, ww, pmt, dt_h,\n"
    "                     dt_old, fc, tc, dt_new);\n"
    "            fs += fc; ts += tc;\n"
    "            if (write_h && h_cnt < P.hist_slots) {\n"
    "                st_slot(hist_nxt, hrow + h_cnt, wid, dt_new);\n"
    "                h_cnt++;\n"
    "            }\n"
    "        }\n"
    "        if (write_h) {\n"
    "            for (uint hs = h_cnt; hs < P.hist_slots; hs++) {\n"
    "                st_slot(hist_nxt, hrow + hs, DEM_HIST_EMPTY, float3(0.0f));\n"
    "            }\n"
    "        }\n"
    "        float3 rw = quat_rot(q, ld4(loc_sph, s_idx).xyz);\n"
    "        F += fs;\n"
    "        Tw += cross(rw, fs) + ts;\n"
    "    }\n"
    "    float3 Tb = quat_rot_inv(q, Tw);\n"
    "    float3 a = F / M;\n"
    "    float hdt = 0.5f * P.dt;\n"
    "    float3 v = vin.xyz;\n"
    "    float3 pi_b = I.xyz * win.xyz;\n"
    "    float3 x = pm.xyz;\n"
    "    if (P.stage == 0u) {\n"
    "        v += hdt * a; pi_b += hdt * Tb; x += P.dt * v;\n"
    "        dlm_free_step(q, pi_b, I.xyz, P.dt);\n"
    "    } else if (P.stage == 1u) {\n"
    "        v = (v + hdt * a) * P.ldf + hdt * a;\n"
    "        pi_b = (pi_b + hdt * Tb) * P.adf + hdt * Tb;\n"
    "        x += P.dt * v;\n"
    "        dlm_free_step(q, pi_b, I.xyz, P.dt);\n"
    "    } else {\n"
    "        v = (v + hdt * a) * P.ldf;\n"
    "        pi_b = (pi_b + hdt * Tb) * P.adf;\n"
    "    }\n"
    "    if (P.stage != 2u) {\n"
    "        if ((P.g.periodic & DEM_PERIODIC_X) != 0u) x.x = wrap_axis(x.x, P.g.ox, L.x);\n"
    "        if ((P.g.periodic & DEM_PERIODIC_Y) != 0u) x.y = wrap_axis(x.y, P.g.oy, L.y);\n"
    "        if ((P.g.periodic & DEM_PERIODIC_Z) != 0u) x.z = wrap_axis(x.z, P.g.oz, L.z);\n"
    "    }\n"
    "    float3 wb = pi_b / I.xyz;\n"
    "    if (!isfinite(x.x) || !isfinite(x.y) || !isfinite(x.z) ||\n"
    "        !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) ||\n"
    "        !isfinite(wb.x) || !isfinite(wb.y) || !isfinite(wb.z) ||\n"
    "        !isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z) || !isfinite(q.w)) {\n"
    "        atomic_fetch_or_explicit(&ctl[0], DEM_ST_NONFINITE, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    st4(c_pos_nxt, cidx, float4(x, M));\n"
    "    st4(c_quat_nxt, cidx, q);\n"
    "    st4(c_vel_nxt, cidx, float4(v, 0.0f));\n"
    "    st4(c_omg_nxt, cidx, float4(wb, 0.0f));\n"
    "}\n"
    "\n"
    "// Pillar 5A: Extended-exponent mean velocity pass 1 (per-TG)\n"
    "kernel void dem_diag_mean_p1(device const float *vel_mass [[buffer(0)]],\n"
    "                             device DemMeanBlock *blk [[buffer(1)]],\n"
    "                             device atomic_uint *ctl [[buffer(2)]],\n"
    "                             constant DemDiagP &P [[buffer(3)]],\n"
    "                             uint tg_id [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_index_in_threadgroup]],\n"
    "                             uint ntg [[threadgroups_per_grid]]) {\n"
    "    DemXAcc ms = xacc_zero(), mx = xacc_zero(), my = xacc_zero(), mz = xacc_zero();\n"
    "    uint lf = 0u;\n"
    "    uint stride = ntg * 256u;\n"
    "    for (uint i = P.i_start + tg_id * 256u + tid; i < P.i_end; i += stride) {\n"
    "        float4 v = ld4(vel_mass, i);\n"
    "        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {\n"
    "            lf |= DEM_ST_NONFINITE; continue;\n"
    "        }\n"
    "        if (v.w <= 0.0f) { lf |= DEM_ST_RANGE; continue; }\n"
    "        ms = xacc_add(ms, xacc_from_f(v.w));\n"
    "        mx = xacc_add(mx, xacc_from_prod2(v.w, v.x));\n"
    "        my = xacc_add(my, xacc_from_prod2(v.w, v.y));\n"
    "        mz = xacc_add(mz, xacc_from_prod2(v.w, v.z));\n"
    "    }\n"
    "    if (lf != 0u) atomic_fetch_or_explicit(&ctl[0], lf, memory_order_relaxed);\n"
    "    threadgroup DemMeanBlock sm[256];\n"
    "    sm[tid] = DemMeanBlock{ms, mx, my, mz};\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) {\n"
    "            sm[tid].mass = xacc_add(sm[tid].mass, sm[tid + s].mass);\n"
    "            sm[tid].mvx = xacc_add(sm[tid].mvx, sm[tid + s].mvx);\n"
    "            sm[tid].mvy = xacc_add(sm[tid].mvy, sm[tid + s].mvy);\n"
    "            sm[tid].mvz = xacc_add(sm[tid].mvz, sm[tid + s].mvz);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) blk[tg_id] = sm[0];\n"
    "}\n"
    "\n"
    "// Pillar 5A: Extended-exponent mean velocity pass 2 (single TG)\n"
    "kernel void dem_diag_mean_p2(device const DemMeanBlock *blk [[buffer(0)]],\n"
    "                             device DemMeanBlock *out_b [[buffer(1)]],\n"
    "                             device float *mean_v [[buffer(2)]],\n"
    "                             constant uint &n_blk [[buffer(3)]],\n"
    "                             uint tid [[thread_index_in_threadgroup]]) {\n"
    "    DemXAcc ms = xacc_zero(), mx = xacc_zero(), my = xacc_zero(), mz = xacc_zero();\n"
    "    for (uint i = tid; i < n_blk; i += 256u) {\n"
    "        DemMeanBlock b = blk[i];\n"
    "        ms = xacc_add(ms, b.mass);\n"
    "        mx = xacc_add(mx, b.mvx);\n"
    "        my = xacc_add(my, b.mvy);\n"
    "        mz = xacc_add(mz, b.mvz);\n"
    "    }\n"
    "    threadgroup DemMeanBlock sm[256];\n"
    "    sm[tid] = DemMeanBlock{ms, mx, my, mz};\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) {\n"
    "            sm[tid].mass = xacc_add(sm[tid].mass, sm[tid + s].mass);\n"
    "            sm[tid].mvx = xacc_add(sm[tid].mvx, sm[tid + s].mvx);\n"
    "            sm[tid].mvy = xacc_add(sm[tid].mvy, sm[tid + s].mvy);\n"
    "            sm[tid].mvz = xacc_add(sm[tid].mvz, sm[tid + s].mvz);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        out_b[0] = sm[0];\n"
    "        mean_v[0] = xacc_div_f(sm[0].mvx, sm[0].mass);\n"
    "        mean_v[1] = xacc_div_f(sm[0].mvy, sm[0].mass);\n"
    "        mean_v[2] = xacc_div_f(sm[0].mvz, sm[0].mass);\n"
    "        mean_v[3] = xacc_to_f(sm[0].mass);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Pillar 5B: Love-Weber Stress, Fabric, Coordination & KE pass 1\n"
    "kernel void dem_diag_accum_p1(\n"
    "    device const float *pos_rad [[buffer(0)]],\n"
    "    device const float *vel_mass [[buffer(1)]],\n"
    "    device const float *omega [[buffer(2)]],\n"
    "    device const uint *mat_ids [[buffer(3)]],\n"
    "    device const uint *cell_offsets [[buffer(4)]],\n"
    "    device const uint *cell_particles [[buffer(5)]],\n"
    "    device const uint *hist_in [[buffer(6)]],\n"
    "    device const float *mean_v [[buffer(7)]],\n"
    "    device float *p_stress [[buffer(8)]],\n"
    "    device uint *p_coord [[buffer(9)]],\n"
    "    device DemDiagAccBlock *blk [[buffer(10)]],\n"
    "    constant DemPairMat *pm_tab [[buffer(11)]],\n"
    "    device atomic_uint *ctl [[buffer(12)]],\n"
    "    constant DemDiagP &P [[buffer(13)]],\n"
    "    uint tg_id [[threadgroup_position_in_grid]],\n"
    "    uint tid [[thread_index_in_threadgroup]],\n"
    "    uint ntg [[threadgroups_per_grid]]) {\n"
    "    float3 mv = float3(mean_v[0], mean_v[1], mean_v[2]);\n"
    "    float3 L = float3(float(P.g.nx), float(P.g.ny), float(P.g.nz)) * P.g.h;\n"
    "    DemXAcc vir[9], fab[9];\n"
    "    float vir_f[9], fab_f[9];\n"
    "    for (uint q = 0u; q < 9u; q++) {\n"
    "        vir[q] = xacc_zero(); fab[q] = xacc_zero();\n"
    "        vir_f[q] = 0.0f; fab_f[q] = 0.0f;\n"
    "    }\n"
    "    DemXAcc vol_a = xacc_zero(), ke_a = xacc_zero(), ktr_a = xacc_zero();\n"
    "    float vol_f = 0.0f, ke_f = 0.0f, ktr_f = 0.0f;\n"
    "    ulong c_dbl = 0ul;\n"
    "    uint lf = 0u;\n"
    "    uint stride = ntg * 256u;\n"
    "    uint grid_err = atomic_load_explicit(&ctl[0], memory_order_relaxed);\n"
    "    bool pm_norm = true;\n"
    "    for (uint ma = 0u; ma < P.n_materials; ma++) {\n"
    "        for (uint mb = 0u; mb < P.n_materials; mb++) {\n"
    "            DemPairMat pm0 = pm_tab[ma * DEM_MAX_MATERIALS + mb];\n"
    "            if (pm0.e_star > 1.0e14f || pm0.g_star > 1.0e14f || pm0.e_star < 1.0e-10f) {\n"
    "                pm_norm = false;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    bool grid_norm = pm_norm && (P.g.h > 1.0e-12f && P.g.h < 1.0e12f);\n"
    "    for (uint i = P.i_start + tg_id * 256u + tid; i < P.i_end; i += stride) {\n"
    "        float4 pi = ld4(pos_rad, i);\n"
    "        float4 vi = ld4(vel_mass, i);\n"
    "        float4 wi = ld4(omega, i);\n"
    "        uint cx = 0u, cy = 0u, cz = 0u;\n"
    "        uint pf = validate_pos_rad(pi, P.g, cx, cy, cz);\n"
    "        if (!isfinite(vi.x) || !isfinite(vi.y) || !isfinite(vi.z) || !isfinite(vi.w) ||\n"
    "            !isfinite(wi.x) || !isfinite(wi.y) || !isfinite(wi.z)) pf |= DEM_ST_NONFINITE;\n"
    "        if (vi.w <= 0.0f) pf |= DEM_ST_RANGE;\n"
    "        uint mi_id = (P.has_mat_ids != 0u) ? mat_ids[i] : 0u;\n"
    "        if (mi_id >= P.n_materials) pf |= DEM_ST_RANGE;\n"
    "        ulong hrow = (ulong)i * P.hist_slots;\n"
    "        uint h_pid[16];\n"
    "        uint h_in_cnt = 0u;\n"
    "        if (P.has_hist_in != 0u && P.hist_slots > 0u) {\n"
    "            for (uint s = 0u; s < P.hist_slots; s++) {\n"
    "                DemSlot sl = ld_slot(hist_in, hrow + s);\n"
    "                if (sl.partner_id == DEM_HIST_EMPTY) break;\n"
    "                if (!isfinite(sl.dt_x) || !isfinite(sl.dt_y) || !isfinite(sl.dt_z)) {\n"
    "                    pf |= DEM_ST_NONFINITE;\n"
    "                }\n"
    "                h_pid[h_in_cnt++] = sl.partner_id;\n"
    "            }\n"
    "        }\n"
    "        lf |= pf;\n"
    "        if (pf != 0u || grid_err != 0u) continue;\n"
    "        float ri = pi.w, mi = vi.w;\n"
    "        float3 dv = vi.xyz - mv;\n"
    "        float vmag = max(fabs(vi.x), max(fabs(vi.y), fabs(vi.z)));\n"
    "        float wmag = max(fabs(wi.x), max(fabs(wi.y), fabs(wi.z)));\n"
    "        bool fast_i = grid_norm && (ri > 1.0e-10f && ri < 1.0e10f) &&\n"
    "                      (mi > 1.0e-10f && mi < 1.0e10f) && (vmag < 1.0e8f) && (wmag < 1.0e8f);\n"
    "        uint yn[3], zn[3], nyc = 0u, nzc = 0u;\n"
    "        uint xr0[2], xr1[2], nxr = 0u;\n"
    "        axis_neighbors(cy, P.g.ny, (P.g.periodic & DEM_PERIODIC_Y) != 0u, yn, nyc);\n"
    "        axis_neighbors(cz, P.g.nz, (P.g.periodic & DEM_PERIODIC_Z) != 0u, zn, nzc);\n"
    "        x_ranges(cx, P.g.nx, (P.g.periodic & DEM_PERIODIC_X) != 0u, xr0, xr1, nxr);\n"
    "        uint coord_i = 0u;\n"
    "        if (fast_i) {\n"
    "            float ps_f[9];\n"
    "            float lfab[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
    "            ps_f[0] = mi * dv.x * dv.x; ps_f[1] = mi * dv.x * dv.y; ps_f[2] = mi * dv.x * dv.z;\n"
    "            ps_f[3] = mi * dv.y * dv.x; ps_f[4] = mi * dv.y * dv.y; ps_f[5] = mi * dv.y * dv.z;\n"
    "            ps_f[6] = mi * dv.z * dv.x; ps_f[7] = mi * dv.z * dv.y; ps_f[8] = mi * dv.z * dv.z;\n"
    "            float dvol = ((4.0f / 3.0f) * DEM_PI) * ri * ri * ri;\n"
    "            float dktr = ps_f[0] + ps_f[4] + ps_f[8];\n"
    "            float dke = 0.5f * mi * (dot(vi.xyz, vi.xyz) + 0.4f * ri * ri * dot(wi.xyz, wi.xyz));\n"
    "            bool fast_ok = isfinite(vol_f + dvol) && isfinite(ktr_f + dktr) && isfinite(ke_f + dke);\n"
    "            for (uint iz = 0u; iz < nzc && fast_ok; iz++) {\n"
    "                uint zb = zn[iz] * P.g.ny;\n"
    "                for (uint iy = 0u; iy < nyc && fast_ok; iy++) {\n"
    "                    uint rb = (zb + yn[iy]) * P.g.nx;\n"
    "                    for (uint ir = 0u; ir < nxr && fast_ok; ir++) {\n"
    "                        uint s = cell_offsets[rb + xr0[ir]];\n"
    "                        uint e = cell_offsets[rb + xr1[ir]];\n"
    "                        for (uint k = s; k < e; k++) {\n"
    "                            uint j = cell_particles[k];\n"
    "                            if (j == i) continue;\n"
    "                            float4 pj = ld4(pos_rad, j);\n"
    "                            float3 d = disp_periodic(pi.xyz, pj.xyz, P.g, L);\n"
    "                            float cut = ri + pj.w;\n"
    "                            float d2 = dot(d, d);\n"
    "                            if (d2 >= cut * cut) continue;\n"
    "                            float dist = sqrt(d2);\n"
    "                            float dn = cut - dist;\n"
    "                            if (dn <= 0.0f) continue;\n"
    "                            float4 vj = ld4(vel_mass, j);\n"
    "                            float4 wj = ld4(omega, j);\n"
    "                            if (!isfinite(vj.x) || !isfinite(vj.y) || !isfinite(vj.z) ||\n"
    "                                !isfinite(vj.w) || !isfinite(wj.x) || !isfinite(wj.y) ||\n"
    "                                !isfinite(wj.z) || !isfinite(pj.w)) {\n"
    "                                lf |= DEM_ST_NONFINITE; continue;\n"
    "                            }\n"
    "                            uint mj_id = (P.has_mat_ids != 0u) ? mat_ids[j] : 0u;\n"
    "                            if (vj.w <= 0.0f || pj.w <= 0.0f || mj_id >= P.n_materials) {\n"
    "                                lf |= DEM_ST_RANGE; continue;\n"
    "                            }\n"
    "                            float vjm = max(fabs(vj.x), max(fabs(vj.y), fabs(vj.z)));\n"
    "                            float wjm = max(fabs(wj.x), max(fabs(wj.y), fabs(wj.z)));\n"
    "                            if (pj.w <= 1.0e-10f || pj.w >= 1.0e10f ||\n"
    "                                vj.w <= 1.0e-10f || vj.w >= 1.0e10f ||\n"
    "                                vjm >= 1.0e8f || wjm >= 1.0e8f) {\n"
    "                                fast_ok = false; break;\n"
    "                            }\n"
    "                            float3 nc = (dist > 0.0f) ? (d / dist)\n"
    "                                                      : float3(0.0f, 0.0f, (i < j) ? 1.0f : -1.0f);\n"
    "                            float r_sum = ri + pj.w;\n"
    "                            float r_star = ri * (pj.w / r_sum);\n"
    "                            float m_star = mi * (vj.w / (mi + vj.w));\n"
    "                            float ell_i = dist * (ri / r_sum);\n"
    "                            float ell_j = dist * (pj.w / r_sum);\n"
    "                            DemPairMat pm = pm_tab[mi_id * DEM_MAX_MATERIALS + mj_id];\n"
    "                            float3 dt_old = float3(0.0f);\n"
    "                            for (uint hs = 0u; hs < h_in_cnt; hs++) {\n"
    "                                if (h_pid[hs] == j) {\n"
    "                                    DemSlot sl = ld_slot(hist_in, hrow + hs);\n"
    "                                    dt_old = float3(sl.dt_x, sl.dt_y, sl.dt_z);\n"
    "                                    break;\n"
    "                                }\n"
    "                            }\n"
    "                            float3 fc, tc, dt_new;\n"
    "                            eval_hmt(nc, dn, ell_i, ell_j, r_star, m_star, vi.xyz, wi.xyz,\n"
    "                                     vj.xyz, wj.xyz, pm, P.dt, dt_old, fc, tc, dt_new);\n"
    "                            float3 hl = 0.5f * d;\n"
    "                            float3 fji = -fc;\n"
    "                            float3 hn = 0.5f * nc;\n"
    "                            ps_f[0] = fma(hl.x, fji.x, ps_f[0]); ps_f[1] = fma(hl.x, fji.y, ps_f[1]); ps_f[2] = fma(hl.x, fji.z, ps_f[2]);\n"
    "                            ps_f[3] = fma(hl.y, fji.x, ps_f[3]); ps_f[4] = fma(hl.y, fji.y, ps_f[4]); ps_f[5] = fma(hl.y, fji.z, ps_f[5]);\n"
    "                            ps_f[6] = fma(hl.z, fji.x, ps_f[6]); ps_f[7] = fma(hl.z, fji.y, ps_f[7]); ps_f[8] = fma(hl.z, fji.z, ps_f[8]);\n"
    "                            lfab[0] = fma(hn.x, nc.x, lfab[0]); lfab[1] = fma(hn.x, nc.y, lfab[1]); lfab[2] = fma(hn.x, nc.z, lfab[2]);\n"
    "                            lfab[3] = fma(hn.y, nc.x, lfab[3]); lfab[4] = fma(hn.y, nc.y, lfab[4]); lfab[5] = fma(hn.y, nc.z, lfab[5]);\n"
    "                            lfab[6] = fma(hn.z, nc.x, lfab[6]); lfab[7] = fma(hn.z, nc.y, lfab[7]); lfab[8] = fma(hn.z, nc.z, lfab[8]);\n"
    "                            coord_i++;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            if (fast_ok) {\n"
    "                for (uint q = 0u; q < 9u; q++) {\n"
    "                    if (!isfinite(ps_f[q]) || !isfinite(vir_f[q] + ps_f[q]) ||\n"
    "                        !isfinite(fab_f[q] + lfab[q])) {\n"
    "                        fast_ok = false; break;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            if (fast_ok) {\n"
    "                vol_f += dvol; ktr_f += dktr; ke_f += dke;\n"
    "                c_dbl += ulong(coord_i);\n"
    "                for (uint q = 0u; q < 9u; q++) {\n"
    "                    vir_f[q] += ps_f[q];\n"
    "                    fab_f[q] += lfab[q];\n"
    "                    if (P.has_p_stress != 0u) p_stress[(ulong)i * 9ul + q] = ps_f[q];\n"
    "                }\n"
    "                if (P.has_p_coord != 0u) p_coord[i] = coord_i;\n"
    "                continue;\n"
    "            }\n"
    "            coord_i = 0u;\n"
    "        }\n"
    "        DemXAcc ps[9];\n"
    "        ps[0] = xacc_from_prod3(mi, dv.x, dv.x);\n"
    "        ps[1] = xacc_from_prod3(mi, dv.x, dv.y);\n"
    "        ps[2] = xacc_from_prod3(mi, dv.x, dv.z);\n"
    "        ps[3] = xacc_from_prod3(mi, dv.y, dv.x);\n"
    "        ps[4] = xacc_from_prod3(mi, dv.y, dv.y);\n"
    "        ps[5] = xacc_from_prod3(mi, dv.y, dv.z);\n"
    "        ps[6] = xacc_from_prod3(mi, dv.z, dv.x);\n"
    "        ps[7] = xacc_from_prod3(mi, dv.z, dv.y);\n"
    "        ps[8] = xacc_from_prod3(mi, dv.z, dv.z);\n"
    "        DemXAcc r3 = xacc_from_prod3(ri, ri, ri);\n"
    "        if (r3.hi != 0.0f) {\n"
    "            DemXAcc vc = xacc_from_prod2((4.0f / 3.0f) * DEM_PI, r3.hi + r3.lo);\n"
    "            vc.ex += r3.ex;\n"
    "            vol_a = xacc_add(vol_a, vc);\n"
    "        }\n"
    "        DemXAcc ktr = xacc_add(xacc_add(ps[0], ps[4]), ps[8]);\n"
    "        ktr_a = xacc_add(ktr_a, ktr);\n"
    "        DemXAcc ke_t = xacc_add(xacc_add(xacc_from_prod3(0.5f * mi, vi.x, vi.x),\n"
    "                                         xacc_from_prod3(0.5f * mi, vi.y, vi.y)),\n"
    "                                xacc_from_prod3(0.5f * mi, vi.z, vi.z));\n"
    "        DemXAcc mr2 = xacc_from_prod3(0.2f * mi, ri, ri);\n"
    "        DemXAcc w2 = xacc_add(xacc_add(xacc_from_prod2(wi.x, wi.x),\n"
    "                                       xacc_from_prod2(wi.y, wi.y)),\n"
    "                              xacc_from_prod2(wi.z, wi.z));\n"
    "        DemXAcc ke_r = xacc_from_prod2(mr2.hi + mr2.lo, w2.hi + w2.lo);\n"
    "        if (ke_r.hi != 0.0f) ke_r.ex += mr2.ex + w2.ex;\n"
    "        ke_a = xacc_add(ke_a, xacc_add(ke_t, ke_r));\n"
    "        for (uint iz = 0u; iz < nzc; iz++) {\n"
    "            uint zb = zn[iz] * P.g.ny;\n"
    "            for (uint iy = 0u; iy < nyc; iy++) {\n"
    "                uint rb = (zb + yn[iy]) * P.g.nx;\n"
    "                for (uint ir = 0u; ir < nxr; ir++) {\n"
    "                    uint s = cell_offsets[rb + xr0[ir]];\n"
    "                    uint e = cell_offsets[rb + xr1[ir]];\n"
    "                    for (uint k = s; k < e; k++) {\n"
    "                        uint j = cell_particles[k];\n"
    "                        if (j == i) continue;\n"
    "                        float4 pj = ld4(pos_rad, j);\n"
    "                        float3 d = disp_periodic(pi.xyz, pj.xyz, P.g, L);\n"
    "                        float cut = ri + pj.w;\n"
    "                        float dist = 0.0f;\n"
    "                        if (!dist_within(d, cut, dist)) continue;\n"
    "                        float dn = cut - dist;\n"
    "                        if (dn <= 0.0f) continue;\n"
    "                        float4 vj = ld4(vel_mass, j);\n"
    "                        float4 wj = ld4(omega, j);\n"
    "                        if (!isfinite(vj.x) || !isfinite(vj.y) || !isfinite(vj.z) ||\n"
    "                            !isfinite(vj.w) || !isfinite(wj.x) || !isfinite(wj.y) ||\n"
    "                            !isfinite(wj.z) || !isfinite(pj.w)) {\n"
    "                            lf |= DEM_ST_NONFINITE; continue;\n"
    "                        }\n"
    "                        uint mj_id = (P.has_mat_ids != 0u) ? mat_ids[j] : 0u;\n"
    "                        if (vj.w <= 0.0f || pj.w <= 0.0f || mj_id >= P.n_materials) {\n"
    "                            lf |= DEM_ST_RANGE; continue;\n"
    "                        }\n"
    "                        float3 nc = (dist > 0.0f) ? (d / dist)\n"
    "                                                  : float3(0.0f, 0.0f, (i < j) ? 1.0f : -1.0f);\n"
    "                        float r_sum = ri + pj.w;\n"
    "                        float r_star = ri * (pj.w / r_sum);\n"
    "                        float m_star = mi * (vj.w / (mi + vj.w));\n"
    "                        float ell_i = dist * (ri / r_sum);\n"
    "                        float ell_j = dist * (pj.w / r_sum);\n"
    "                        DemPairMat pm = pm_tab[mi_id * DEM_MAX_MATERIALS + mj_id];\n"
    "                        float3 dt_old = (P.has_hist_in != 0u && P.hist_slots > 0u)\n"
    "                            ? hist_lookup(hist_in, hrow, P.hist_slots, j) : float3(0.0f);\n"
    "                        float3 fc, tc, dt_new;\n"
    "                        eval_hmt(nc, dn, ell_i, ell_j, r_star, m_star, vi.xyz, wi.xyz,\n"
    "                                 vj.xyz, wj.xyz, pm, P.dt, dt_old, fc, tc, dt_new);\n"
    "                        float3 fji = -fc;\n"
    "                        float lv[3] = {d.x, d.y, d.z};\n"
    "                        float fv[3] = {fji.x, fji.y, fji.z};\n"
    "                        float nv[3] = {nc.x, nc.y, nc.z};\n"
    "                        for (uint r = 0u; r < 3u; r++) {\n"
    "                            for (uint c = 0u; c < 3u; c++) {\n"
    "                                ps[r * 3u + c] = xacc_add(ps[r * 3u + c],\n"
    "                                    xacc_from_prod3(0.5f, lv[r], fv[c]));\n"
    "                                fab[r * 3u + c] = xacc_add(fab[r * 3u + c],\n"
    "                                    xacc_from_prod3(0.5f, nv[r], nv[c]));\n"
    "                            }\n"
    "                        }\n"
    "                        coord_i++;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        c_dbl += ulong(coord_i);\n"
    "        for (uint q = 0u; q < 9u; q++) {\n"
    "            vir[q] = xacc_add(vir[q], ps[q]);\n"
    "            if (P.has_p_stress != 0u) {\n"
    "                float sv = xacc_to_f(ps[q]);\n"
    "                if (!isfinite(sv)) lf |= DEM_ST_NONFINITE;\n"
    "                p_stress[(ulong)i * 9ul + q] = sv;\n"
    "            }\n"
    "        }\n"
    "        if (P.has_p_coord != 0u) p_coord[i] = coord_i;\n"
    "    }\n"
    "    for (uint q = 0u; q < 9u; q++) {\n"
    "        if (vir_f[q] != 0.0f) vir[q] = xacc_add(vir[q], xacc_from_f(vir_f[q]));\n"
    "        if (fab_f[q] != 0.0f) fab[q] = xacc_add(fab[q], xacc_from_f(fab_f[q]));\n"
    "    }\n"
    "    if (vol_f != 0.0f) vol_a = xacc_add(vol_a, xacc_from_f(vol_f));\n"
    "    if (ke_f != 0.0f) ke_a = xacc_add(ke_a, xacc_from_f(ke_f));\n"
    "    if (ktr_f != 0.0f) ktr_a = xacc_add(ktr_a, xacc_from_f(ktr_f));\n"
    "    if (lf != 0u) atomic_fetch_or_explicit(&ctl[0], lf, memory_order_relaxed);\n"
    "    // Reduce 256 threads per TG channel-by-channel using 4 KiB TG SRAM\n"
    "    threadgroup DemXAcc sm_x[256];\n"
    "    threadgroup ulong sm_c[256];\n"
    "    for (uint q = 0u; q < 9u; q++) {\n"
    "        sm_x[tid] = vir[q];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "            if (tid < s) sm_x[tid] = xacc_add(sm_x[tid], sm_x[tid + s]);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid == 0u) blk[tg_id].virial[q] = sm_x[0];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint q = 0u; q < 9u; q++) {\n"
    "        sm_x[tid] = fab[q];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "            if (tid < s) sm_x[tid] = xacc_add(sm_x[tid], sm_x[tid + s]);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid == 0u) blk[tg_id].fabric[q] = sm_x[0];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint ch = 0u; ch < 3u; ch++) {\n"
    "        sm_x[tid] = (ch == 0u) ? vol_a : ((ch == 1u) ? ke_a : ktr_a);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "            if (tid < s) sm_x[tid] = xacc_add(sm_x[tid], sm_x[tid + s]);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid == 0u) {\n"
    "            if (ch == 0u) blk[tg_id].vol = sm_x[0];\n"
    "            else if (ch == 1u) blk[tg_id].ke = sm_x[0];\n"
    "            else blk[tg_id].kin_tr = sm_x[0];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    sm_c[tid] = c_dbl;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) sm_c[tid] += sm_c[tid + s];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        blk[tg_id].c_lo = uint(sm_c[0] & 0xFFFFFFFFul);\n"
    "        blk[tg_id].c_hi = uint(sm_c[0] >> 32);\n"
    "        blk[tg_id].pad0 = 0u;\n"
    "        blk[tg_id].pad1 = 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Pillar 5B: Love-Weber final reduction & diag_out / summary write\n"
    "kernel void dem_diag_accum_p2(\n"
    "    device const DemDiagAccBlock *blk [[buffer(0)]],\n"
    "    device const DemMeanBlock *mean_b [[buffer(1)]],\n"
    "    device DemDiagAccBlock *out_acc [[buffer(2)]],\n"
    "    device float *diag_out [[buffer(3)]],\n"
    "    device uint *stat_out [[buffer(4)]],\n"
    "    device uint *sum_out [[buffer(5)]],\n"
    "    constant DemDiagP &P [[buffer(6)]],\n"
    "    constant uint &has_sum [[buffer(7)]],\n"
    "    uint tid [[thread_index_in_threadgroup]]) {\n"
    "    DemXAcc vir[9], fab[9];\n"
    "    for (uint q = 0u; q < 9u; q++) { vir[q] = xacc_zero(); fab[q] = xacc_zero(); }\n"
    "    DemXAcc vol_a = xacc_zero(), ke_a = xacc_zero(), ktr_a = xacc_zero();\n"
    "    ulong c_dbl = 0ul;\n"
    "    for (uint i = tid; i < P.n_blocks; i += 256u) {\n"
    "        for (uint q = 0u; q < 9u; q++) {\n"
    "            vir[q] = xacc_add(vir[q], blk[i].virial[q]);\n"
    "            fab[q] = xacc_add(fab[q], blk[i].fabric[q]);\n"
    "        }\n"
    "        vol_a = xacc_add(vol_a, blk[i].vol);\n"
    "        ke_a = xacc_add(ke_a, blk[i].ke);\n"
    "        ktr_a = xacc_add(ktr_a, blk[i].kin_tr);\n"
    "        c_dbl += ulong(blk[i].c_lo) | (ulong(blk[i].c_hi) << 32);\n"
    "    }\n"
    "    threadgroup DemXAcc sm_x[256];\n"
    "    threadgroup ulong sm_c[256];\n"
    "    DemDiagAccBlock fin;\n"
    "    for (uint q = 0u; q < 9u; q++) {\n"
    "        sm_x[tid] = vir[q];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "            if (tid < s) sm_x[tid] = xacc_add(sm_x[tid], sm_x[tid + s]);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        fin.virial[q] = sm_x[0];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint q = 0u; q < 9u; q++) {\n"
    "        sm_x[tid] = fab[q];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "            if (tid < s) sm_x[tid] = xacc_add(sm_x[tid], sm_x[tid + s]);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        fin.fabric[q] = sm_x[0];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (uint ch = 0u; ch < 3u; ch++) {\n"
    "        sm_x[tid] = (ch == 0u) ? vol_a : ((ch == 1u) ? ke_a : ktr_a);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "            if (tid < s) sm_x[tid] = xacc_add(sm_x[tid], sm_x[tid + s]);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (ch == 0u) fin.vol = sm_x[0];\n"
    "        else if (ch == 1u) fin.ke = sm_x[0];\n"
    "        else fin.kin_tr = sm_x[0];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    sm_c[tid] = c_dbl;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) sm_c[tid] += sm_c[tid + s];\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        ulong cd = sm_c[0];\n"
    "        ulong nc = cd >> 1;\n"
    "        fin.c_lo = uint(cd & 0xFFFFFFFFul);\n"
    "        fin.c_hi = uint(cd >> 32);\n"
    "        fin.pad0 = 0u; fin.pad1 = 0u;\n"
    "        out_acc[0] = fin;\n"
    "        uint st = stat_out[0];\n"
    "        stat_out[1] = uint(nc & 0xFFFFFFFFul);\n"
    "        stat_out[2] = uint(nc >> 32);\n"
    "        float scode = (st & DEM_ST_NONFINITE) != 0u ? 1.0f\n"
    "                      : ((st & DEM_ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
    "        DemXAcc xv = P.vol_xacc;\n"
    "        DemXAcc xnc = xacc_from_f(float(nc));\n"
    "        DemMeanBlock mb = mean_b[0];\n"
    "        float p_val = 0.0f;\n"
    "        if (P.write_diag != 0u) {\n"
    "            for (uint q = 0u; q < 9u; q++) {\n"
    "                diag_out[q] = xacc_div_f(fin.virial[q], xv);\n"
    "                diag_out[9u + q] = (nc > 0ul) ? xacc_div_f(fin.fabric[q], xnc) : 0.0f;\n"
    "            }\n"
    "            p_val = (diag_out[0] + diag_out[4] + diag_out[8]) / 3.0f;\n"
    "            diag_out[18] = p_val;\n"
    "            diag_out[19] = (2.0f * float(nc)) / float(P.g.n);\n"
    "            diag_out[20] = xacc_div_f(fin.vol, xv);\n"
    "            DemXAcc m3 = xacc_from_prod2(3.0f, mb.mass.hi + mb.mass.lo);\n"
    "            if (m3.hi != 0.0f) m3.ex += mb.mass.ex;\n"
    "            diag_out[21] = (mb.mass.hi != 0.0f) ? xacc_div_f(fin.kin_tr, m3) : 0.0f;\n"
    "            diag_out[22] = xacc_to_f(fin.ke);\n"
    "            diag_out[23] = xacc_to_f(mb.mass);\n"
    "            diag_out[24] = xacc_div_f(mb.mvx, mb.mass);\n"
    "            diag_out[25] = xacc_div_f(mb.mvy, mb.mass);\n"
    "            diag_out[26] = xacc_div_f(mb.mvz, mb.mass);\n"
    "            diag_out[27] = as_type<float>(uint(nc & 0xFFFFFFFFul));\n"
    "            diag_out[28] = as_type<float>(uint(nc >> 32));\n"
    "            diag_out[29] = scode;\n"
    "            diag_out[30] = 0.0f;\n"
    "            diag_out[31] = 0.0f;\n"
    "        }\n"
    "        if (has_sum != 0u) {\n"
    "            sum_out[0] = as_type<uint>(fabs(p_val));\n"
    "            sum_out[1] = as_type<uint>(xacc_to_f(fin.ke));\n"
    "            sum_out[2] = as_type<uint>(xacc_div_f(fin.vol, xv));\n"
    "            sum_out[3] = as_type<uint>(scode);\n"
    "            sum_out[4] = uint(nc & 0xFFFFFFFFul);\n"
    "            sum_out[5] = st;\n"
    "            sum_out[6] = 0u;\n"
    "            sum_out[7] = 0u;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Scaled DemSsq (ssq_add / ssq_merge) summary pass 1 over vec3-in-float4 output\n"
    "kernel void dem_ssq_summary_p1(device const float *vec4_b [[buffer(0)]],\n"
    "                               device float4 *blk [[buffer(1)]],\n"
    "                               device atomic_uint *ctl [[buffer(2)]],\n"
    "                               constant uint2 &P [[buffer(3)]],\n"
    "                               uint tg_id [[threadgroup_position_in_grid]],\n"
    "                               uint tid [[thread_index_in_threadgroup]],\n"
    "                               uint ntg [[threadgroups_per_grid]]) {\n"
    "    // P = {i_start, i_end}\n"
    "    DemSsq acc = DemSsq{0.0f, 0.0f};\n"
    "    float pk = 0.0f;\n"
    "    uint st0 = atomic_load_explicit(&ctl[0], memory_order_relaxed);\n"
    "    if (st0 == 0u) {\n"
    "        uint stride = ntg * 256u;\n"
    "        for (uint i = P.x + tg_id * 256u + tid; i < P.y; i += stride) {\n"
    "            float4 v = ld4(vec4_b, i);\n"
    "            ssq_add(acc, v.x);\n"
    "            ssq_add(acc, v.y);\n"
    "            ssq_add(acc, v.z);\n"
    "            float m = norm3_safe(v.xyz);\n"
    "            if (m > pk) pk = m;\n"
    "        }\n"
    "    }\n"
    "    threadgroup DemSsq sm_s[256];\n"
    "    threadgroup float sm_p[256];\n"
    "    sm_s[tid] = acc;\n"
    "    sm_p[tid] = pk;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) {\n"
    "            sm_s[tid] = ssq_merge(sm_s[tid], sm_s[tid + s]);\n"
    "            if (sm_p[tid + s] > sm_p[tid]) sm_p[tid] = sm_p[tid + s];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) blk[tg_id] = float4(sm_s[0].sc, sm_s[0].ss, sm_p[0], 0.0f);\n"
    "}\n"
    "\n"
    "// Scaled DemSsq summary pass 2: writes SH_STAT + optional 32-byte summary\n"
    "kernel void dem_ssq_summary_p2(device const float4 *blk [[buffer(0)]],\n"
    "                               device uint *stat_out [[buffer(1)]],\n"
    "                               device uint *sum_out [[buffer(2)]],\n"
    "                               constant uint4 &P [[buffer(3)]],\n"
    "                               uint tid [[thread_index_in_threadgroup]]) {\n"
    "    // P = {n_blocks, n_items, has_sum, halve_count}\n"
    "    DemSsq acc = DemSsq{0.0f, 0.0f};\n"
    "    float pk = 0.0f;\n"
    "    for (uint i = tid; i < P.x; i += 256u) {\n"
    "        float4 b = blk[i];\n"
    "        acc = ssq_merge(acc, DemSsq{b.x, b.y});\n"
    "        if (b.z > pk) pk = b.z;\n"
    "    }\n"
    "    threadgroup DemSsq sm_s[256];\n"
    "    threadgroup float sm_p[256];\n"
    "    sm_s[tid] = acc;\n"
    "    sm_p[tid] = pk;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
    "        if (tid < s) {\n"
    "            sm_s[tid] = ssq_merge(sm_s[tid], sm_s[tid + s]);\n"
    "            if (sm_p[tid + s] > sm_p[tid]) sm_p[tid] = sm_p[tid + s];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        uint st = stat_out[0];\n"
    "        uint cnt = (P.w == 1u) ? (stat_out[1] >> 1)\n"
    "                   : ((P.w == 2u) ? stat_out[1] : P.y);\n"
    "        stat_out[1] = cnt;\n"
    "        stat_out[4] = as_type<uint>(sm_s[0].sc);\n"
    "        stat_out[5] = as_type<uint>(sm_s[0].ss);\n"
    "        stat_out[6] = as_type<uint>(sm_p[0]);\n"
    "        stat_out[7] = as_type<uint>(float(cnt));\n"
    "        if (P.z != 0u) {\n"
    "            float rms = sm_s[0].sc * sqrt(sm_s[0].ss / float(max(P.y, 1u)));\n"
    "            float scode = (st & DEM_ST_NONFINITE) != 0u ? 1.0f\n"
    "                          : ((st & DEM_ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
    "            sum_out[0] = as_type<uint>(rms);\n"
    "            sum_out[1] = as_type<uint>(sm_p[0]);\n"
    "            sum_out[2] = as_type<uint>(float(cnt));\n"
    "            sum_out[3] = as_type<uint>(scode);\n"
    "            sum_out[4] = cnt;\n"
    "            sum_out[5] = st;\n"
    "            sum_out[6] = 0u;\n"
    "            sum_out[7] = 0u;\n"
    "        }\n"
    "    }\n"
    "}\n";

// ---------------------------------------------------------------------------
// ARC-Safe Metal Pipeline Cache
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_COPY_U32,
    K_SCAN_BLOCKS,
    K_SCAN_ADD,
    K_BP_BIN,
    K_BP_SCATTER,
    K_BP_SORT_CELLS,
    K_BP_PACK_POS,
    K_BP_COUNT_PAIRS,
    K_BP_EMIT_PAIRS,
    K_BP_FINISH,
    K_VALIDATE_GRID,
    K_FORCES_EVAL,
    K_STEP_PACK_SORTED,
    K_INIT_HIST,
    K_STEP_EVAL_INTEGRATE,
    K_CLUMP_MAP_POSES,
    K_CLUMP_EVAL_INTEGRATE,
    K_DIAG_MEAN_P1,
    K_DIAG_MEAN_P2,
    K_DIAG_ACCUM_P1,
    K_DIAG_ACCUM_P2,
    K_SSQ_SUMMARY_P1,
    K_SSQ_SUMMARY_P2,
    K_NUM
};

static const char *const kDemKernelNames[K_NUM] = {
    "dem_zero_u32",
    "dem_copy_u32",
    "dem_scan_blocks",
    "dem_scan_add",
    "dem_bp_bin",
    "dem_bp_scatter",
    "dem_bp_sort_cells",
    "dem_bp_pack_pos",
    "dem_bp_count_pairs",
    "dem_bp_emit_pairs",
    "dem_bp_finish",
    "dem_validate_grid",
    "dem_forces_eval",
    "dem_step_pack_sorted",
    "dem_init_hist",
    "dem_step_eval_integrate",
    "dem_clump_map_poses",
    "dem_clump_eval_integrate",
    "dem_diag_mean_p1",
    "dem_diag_mean_p2",
    "dem_diag_accum_p1",
    "dem_diag_accum_p2",
    "dem_ssq_summary_p1",
    "dem_ssq_summary_p2",
};

typedef struct dem_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_NUM];
    struct dem_gpu_cache *next;
} dem_gpu_cache;

static pthread_mutex_t g_dem_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static dem_gpu_cache *g_dem_cache_head = NULL;

static void free_dem_gpu_cache(dem_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_NUM; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
    free(c);
}

static dem_gpu_cache *get_dem_gpu_cache(id<MTLDevice> dev, char *msg,
                                        size_t msz)
{
    pthread_mutex_lock(&g_dem_cache_lock);
    for (dem_gpu_cache *c = g_dem_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_dem_cache_lock);
            return c;
        }
    }
    NSMutableString *src = [[NSMutableString alloc] init];
    [src appendFormat:@"%s%s%s", kDemMslPart1, kDemMslPart2, kDemMslPart3];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_dem_cache_lock);
        return NULL;
    }
    dem_gpu_cache *c = (dem_gpu_cache *)calloc(1u, sizeof(dem_gpu_cache));
    if (c == NULL) {
        set_msg(msg, msz, "out of memory allocating DEM GPU cache");
        pthread_mutex_unlock(&g_dem_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    for (int i = 0; i < K_NUM; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:@(kDemKernelNames[i])];
        id<MTLComputePipelineState> pso =
            (fn != nil) ? [dev newComputePipelineStateWithFunction:fn error:&err]
                        : nil;
        if (pso == nil) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "failed to create DEM PSO '%s': %s",
                         kDemKernelNames[i],
                         err != nil ? err.localizedDescription.UTF8String
                                    : "missing function");
            }
            free_dem_gpu_cache(c);
            pthread_mutex_unlock(&g_dem_cache_lock);
            return NULL;
        }
        c->pso[i] = pso;
    }
    c->next = g_dem_cache_head;
    g_dem_cache_head = c;
    pthread_mutex_unlock(&g_dem_cache_lock);
    return c;
}

static inline int pso_fits(const dem_gpu_cache *c, int k, uint32_t tg)
{
    id<MTLComputePipelineState> pso = c->pso[k];
    return pso != nil && pso.maxTotalThreadsPerThreadgroup >= tg &&
           pso.threadExecutionWidth == 32u;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

enum {
    SC_PCID = 0,
    SC_CELL_CNT,
    SC_CELL_OFF,
    SC_CELL_CUR,
    SC_CELL_PART,
    SC_SCAN_B1,
    SC_SCAN_B1O,
    SC_SCAN_B2,
    SC_SCAN_B2O,
    SC_SCAN_B3,
    SC_DEG,
    SC_PAIR_OFF,
    SC_SORT_POS,
    SC_SORT_VEL,
    SC_SORT_OMG,
    SC_SORT_MAT,
    SC_POS_TMP,
    SC_VEL_TMP,
    SC_OMG_TMP,
    SC_HIST_A,
    SC_HIST_B,
    SC_CLUMP_PTMP,
    SC_CLUMP_QTMP,
    SC_CLUMP_VTMP,
    SC_CLUMP_WTMP,
    SC_DIAG_MBLK,
    SC_DIAG_ABLK,
    SC_DIAG_MEANV,
    SC_SSQ_BLK,
    SC_DUMMY,
    SC_PRIV_COUNT
};

enum {
    SH_STAT = 0,
    SH_PMAT,
    SH_WALLS,
    SH_DIAG_MEAN,
    SH_DIAG_ACC,
    SH_PCID,
    SH_DEG,
    SH_PAIR_OFF,
    SH_SPH_POS,
    SH_SPH_VEL,
    SH_SPH_OMG,
    SH_SPH_MAT,
    SH_CELL_OFF,
    SH_CELL_PART,
    SH_CLUMP_PA,
    SH_CLUMP_QA,
    SH_CLUMP_VA,
    SH_CLUMP_WA,
    SH_HIST_A,
    SH_HIST_B,
    SH_COUNT
};

typedef struct dem_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} dem_need;

@interface BmDemScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmDemScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_buf(id<MTLBuffer> __strong *slot, id<MTLDevice> dev,
                      size_t bytes, MTLResourceOptions opts)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (*slot == nil || (*slot).length < need) {
        *slot = nil;
        *slot = [dev newBufferWithLength:need options:opts];
    }
    return *slot != nil;
}

static int sc_prepare(BmDemScratch *sc, id<MTLDevice> dev, const dem_need *need)
{
    size_t total_need = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need->priv[i] > (size_t)UINT32_MAX) return 0;
        if (need->priv[i] > DEM_SCRATCH_MAX_TOTAL - total_need) return 0;
        total_need += need->priv[i];
    }
    for (int i = 0; i < SH_COUNT; i++) {
        if (need->sh[i] > (size_t)UINT32_MAX) return 0;
        if (need->sh[i] > DEM_SCRATCH_MAX_TOTAL - total_need) return 0;
        total_need += need->sh[i];
    }
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        if (need->priv[i] > 0u &&
            !ensure_buf(&sc->_priv[i], dev, need->priv[i],
                        MTLResourceStorageModePrivate)) {
            return 0;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        if (need->sh[i] > 0u &&
            !ensure_buf(&sc->_sh[i], dev, need->sh[i],
                        MTLResourceStorageModeShared)) {
            return 0;
        }
    }
    return 1;
}

@interface BmDemScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmDemScratch *> *_slots;
}
- (BmDemScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmDemScratch *)sc;
@end

@implementation BmDemScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmDemScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmDemScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmDemScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc != nil) return sc;
    sc = [[BmDemScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = [dev newSharedEvent];
    if (sc.doneEvent == nil) return nil;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmDemScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < DEM_POOL_KEEP) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Context Lifecycle & Adaptive Whole-Machine HETERO Calibrator
// ---------------------------------------------------------------------------

enum {
    DOP_BROADPHASE = 0,
    DOP_FORCES = 1,
    DOP_STEP = 2,
    DOP_CLUMP = 3,
    DOP_DIAG = 4,
    DOP_COUNT = 5
};

#define DEM_HETERO_SLOTS 8u

typedef struct dem_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;  // items / ns
    double cpu_rate;  // items / ns
    double gpu_oh_ns; // fixed GPU submission overhead ns
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac; // <= 0 => CPU only, >= 1 => GPU only, (0,1) => split
} dem_hetero_track;

struct bm_gpu_dem {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    dem_gpu_cache *cache;
    BmDemScratchPool *pool;
    bm_dem_mode mode;
    float split_override; // 0.0f = adaptive, (0, 1) = fixed GPU frac
    pthread_mutex_t cal_lock;
    dem_hetero_track tracks[DOP_COUNT][DEM_HETERO_SLOTS];
    uint32_t next_evict[DOP_COUNT];
};

static pthread_mutex_t g_dem_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static dem_gpu_cache *lazy_cache_build(bm_gpu_dem *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    dem_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_dem_build_lock);
    if (c->cache == NULL) {
        dem_gpu_cache *built = get_dem_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    dem_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_dem_build_lock);
    return out;
}

static dem_gpu_cache *lazy_cache_get(const bm_gpu_dem *ctx_in)
{
    return lazy_cache_build((bm_gpu_dem *)ctx_in, NULL, 0u);
}

static inline uint64_t dem_shape_key(uint32_t op, uint64_t a, uint64_t b,
                                     uint64_t c, uint64_t d)
{
    uint64_t h = ((uint64_t)op + 1ull) * 0x9E3779B97F4A7C15ull;
    h ^= a * 0xBF58476D1CE4E5B9ull;
    h ^= (b + 0x94D049BB133111EBull + (h << 6) + (h >> 2));
    h ^= (c + 0x517CC1B727220A95ull + (h << 6) + (h >> 2));
    h ^= (d + 0xD6E8FEB86659FD93ull + (h << 6) + (h >> 2));
    h ^= h >> 31;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static dem_hetero_track *hetero_find_locked(bm_gpu_dem *ctx, uint32_t op,
                                            uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < DEM_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % DEM_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    dem_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

// Returns GPU fraction in [0.0, 1.0]: 0.0 = CPU only, 1.0 = GPU only,
// (0, 1) = concurrent split. Handles call-32 alone probe and call-64 recal.
static double hetero_choose_frac(bm_gpu_dem *ctx, uint32_t op, uint64_t key,
                                 double init_frac, int *is_probe_out)
{
    *is_probe_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    dem_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    double f = tr->frac;
    if (tr->calls < DEM_HETERO_CAL_CALLS) {
        *is_probe_out = 1;
        f = init_frac;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        // Periodically probe split even if previously locked onto GPU/CPU alone
        if (f <= 0.0) f = DEM_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == DEM_HETERO_ALONE_TICK) {
        *is_probe_out = 2; // alone baseline probe at call 32
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_dem *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    dem_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (DEM_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = tr->gpu_rate <= 0.0
                               ? r
                               : (1.0 - DEM_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     DEM_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (c_items > 0u && g_items == 0u) {
        if (tr->cpu_alone_ns <= 0.0 || wall_ns < tr->cpu_alone_ns * 0.9) {
            tr->cpu_alone_ns = wall_ns;
        } else {
            tr->cpu_alone_ns = 0.5 * tr->cpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)c_items / wall_ns;
            tr->cpu_rate = tr->cpu_rate <= 0.0
                               ? r
                               : (1.0 - DEM_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     DEM_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    // Both ran concurrently
    double oh = (double)DEM_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * DEM_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * DEM_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - DEM_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           DEM_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * DEM_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * DEM_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - DEM_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           DEM_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < DEM_HETERO_MIN_FRAC) nf = 0.0;
        else if (nf > DEM_HETERO_MAX_FRAC) nf = 1.0;
        if (tr->gpu_alone_ns > 0.0 && wall_ns > tr->gpu_alone_ns * 1.03) {
            nf = 1.0;
        }
        if (fabs(nf - tr->frac) >= DEM_HETERO_HYSTERESIS || tr->frac <= 0.0 ||
            tr->frac >= 1.0) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

// Strict 128B cache-line-disjoint split selector. Returns 0 if no valid
// aligned split in (0, total) exists (caller falls back cleanly to GPU/CPU).
static uint32_t choose_aligned_split(uint32_t total, double frac, uint64_t step)
{
    if (total <= 1u || step == 0ull || step >= (uint64_t)total) return 0u;
    if (frac <= 0.0 || frac >= 1.0) return 0u;
    uint64_t max_k = ((uint64_t)total - 1ull) / step;
    if (max_k == 0ull) return 0u;
    double raw = (frac * (double)total) / (double)step;
    uint64_t k = (uint64_t)(raw + 0.5);
    if (k < 1ull) k = 1ull;
    if (k > max_k) k = max_k;
    return (uint32_t)(k * step);
}

bm_status bm_gpu_dem_create(void *device, void *queue, bm_dem_mode mode,
                            bm_gpu_dem **out, char *message,
                            size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_dem_mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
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
        BmDemScratchPool *pool = [[BmDemScratchPool alloc] init];
        if (pool == nil) {
            set_msg(message, message_size, "failed to create scratch pool");
            return BM_ERR_MEMORY;
        }
        bm_gpu_dem *ctx = (bm_gpu_dem *)calloc(1u, sizeof(bm_gpu_dem));
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory allocating context");
            return BM_ERR_MEMORY;
        }
        ctx->dev = dev;
        ctx->queue = q;
        ctx->pool = pool;
        ctx->mode = mode;
        ctx->split_override = 0.0f;
        pthread_mutex_init(&ctx->cal_lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_DEM_CPU && mode != BM_DEM_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_dem_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_dem_free(bm_gpu_dem *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->cal_lock);
        ctx->pool = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_dem_set_split(bm_gpu_dem *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Low-Level Compute Encoding Helpers (Caller Owns Open Compute Encoder)
// ---------------------------------------------------------------------------

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc,
                         const dem_gpu_cache *c, id<MTLBuffer> buf, size_t off,
                         uint32_t count)
{
    if (count == 0u) return;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&count length:sizeof(count) atIndex:1];
    uint32_t tg = count < DEM_TG ? count : DEM_TG;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(count, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void enc_copy_u32(id<MTLComputeCommandEncoder> enc,
                         const dem_gpu_cache *c, id<MTLBuffer> src,
                         size_t src_off, id<MTLBuffer> dst, size_t dst_off,
                         uint32_t count, uint32_t src_stride,
                         uint32_t dst_stride, uint32_t batch)
{
    if (count == 0u || batch == 0u) return;
    uint32_t p[4] = {count, src_stride, dst_stride, batch};
    [enc setComputePipelineState:c->pso[K_COPY_U32]];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:p length:sizeof(p) atIndex:2];
    uint32_t tg = count < DEM_TG ? count : DEM_TG;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(count, tg), batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

// Adds required scan scratch sizes for up to 3 levels (supports n <= 134,217,728).
static void add_scan_need(dem_need *need, uint32_t n, uint32_t batch)
{
    uint32_t b1 = div_up(n, DEM_SCAN_ELEMS);
    uint32_t b2 = div_up(b1, DEM_SCAN_ELEMS);
    size_t s1 = (size_t)batch * (b1 + 1u) * sizeof(uint32_t);
    size_t s2 = (size_t)batch * (b2 + 1u) * sizeof(uint32_t);
    size_t s3 = (size_t)batch * 4u * sizeof(uint32_t);
    if (s1 > need->priv[SC_SCAN_B1]) need->priv[SC_SCAN_B1] = s1;
    if (s1 > need->priv[SC_SCAN_B1O]) need->priv[SC_SCAN_B1O] = s1;
    if (s2 > need->priv[SC_SCAN_B2]) need->priv[SC_SCAN_B2] = s2;
    if (s2 > need->priv[SC_SCAN_B2O]) need->priv[SC_SCAN_B2O] = s2;
    if (s3 > need->priv[SC_SCAN_B3]) need->priv[SC_SCAN_B3] = s3;
}

static void enc_scan_u32(id<MTLComputeCommandEncoder> enc,
                         const dem_gpu_cache *c, BmDemScratch *sc,
                         id<MTLBuffer> in_b, size_t in_off, id<MTLBuffer> out_b,
                         size_t out_off, uint32_t n, uint32_t in_stride,
                         uint32_t out_stride, uint32_t batch)
{
    uint32_t b1 = div_up(n, DEM_SCAN_ELEMS);
    uint32_t p0[4] = {n, in_stride, out_stride, b1 + 1u};
    [enc setComputePipelineState:c->pso[K_SCAN_BLOCKS]];
    [enc setBuffer:in_b offset:in_off atIndex:0];
    [enc setBuffer:out_b offset:out_off atIndex:1];
    [enc setBuffer:sc->_priv[SC_SCAN_B1] offset:0 atIndex:2];
    [enc setBytes:p0 length:sizeof(p0) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(b1, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
    if (b1 == 1u) return;

    uint32_t b2 = div_up(b1, DEM_SCAN_ELEMS);
    uint32_t p1[4] = {b1, b1 + 1u, b1 + 1u, b2 + 1u};
    [enc setComputePipelineState:c->pso[K_SCAN_BLOCKS]];
    [enc setBuffer:sc->_priv[SC_SCAN_B1] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_SCAN_B1O] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_SCAN_B2] offset:0 atIndex:2];
    [enc setBytes:p1 length:sizeof(p1) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(b2, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

    if (b2 > 1u) {
        uint32_t p2[4] = {b2, b2 + 1u, b2 + 1u, 4u};
        [enc setComputePipelineState:c->pso[K_SCAN_BLOCKS]];
        [enc setBuffer:sc->_priv[SC_SCAN_B2] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_SCAN_B2O] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_SCAN_B3] offset:0 atIndex:2];
        [enc setBytes:p2 length:sizeof(p2) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

        uint32_t a1[4] = {b1, b1 + 1u, b2 + 1u, 0u};
        [enc setComputePipelineState:c->pso[K_SCAN_ADD]];
        [enc setBuffer:sc->_priv[SC_SCAN_B1O] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_SCAN_B2O] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_SCAN_B2] offset:0 atIndex:2];
        [enc setBytes:a1 length:sizeof(a1) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(b2, batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
    }

    uint32_t a0[4] = {n, out_stride, b1 + 1u, 1u};
    [enc setComputePipelineState:c->pso[K_SCAN_ADD]];
    [enc setBuffer:out_b offset:out_off atIndex:0];
    [enc setBuffer:sc->_priv[SC_SCAN_B1O] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_SCAN_B1] offset:0 atIndex:2];
    [enc setBytes:a0 length:sizeof(a0) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(b1, batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
}

static void enc_build_cells(id<MTLComputeCommandEncoder> enc,
                            const dem_gpu_cache *c, BmDemScratch *sc,
                            id<MTLBuffer> pos_b, size_t pos_off,
                            id<MTLBuffer> p_cid_b, id<MTLBuffer> cell_off_b,
                            size_t cell_off_o, id<MTLBuffer> cell_part_b,
                            size_t cell_part_o, const DemGridP *gp)
{
    uint32_t total_cells = gp->n_cells * gp->batch;
    enc_zero_u32(enc, c, sc->_priv[SC_CELL_CNT], 0u, total_cells);

    [enc setComputePipelineState:c->pso[K_BP_BIN]];
    [enc setBuffer:pos_b offset:pos_off atIndex:0];
    [enc setBuffer:p_cid_b offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_CELL_CNT] offset:0 atIndex:2];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
    [enc setBytes:gp length:sizeof(*gp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(gp->n, DEM_TG), gp->batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

    enc_scan_u32(enc, c, sc, sc->_priv[SC_CELL_CNT], 0u, cell_off_b, cell_off_o,
                 gp->n_cells, gp->n_cells, gp->n_cells + 1u, gp->batch);

    enc_copy_u32(enc, c, cell_off_b, cell_off_o, sc->_priv[SC_CELL_CUR], 0u,
                 gp->n_cells, gp->n_cells + 1u, gp->n_cells, gp->batch);

    [enc setComputePipelineState:c->pso[K_BP_SCATTER]];
    [enc setBuffer:p_cid_b offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_CELL_CUR] offset:0 atIndex:1];
    [enc setBuffer:cell_part_b offset:cell_part_o atIndex:2];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
    [enc setBytes:gp length:sizeof(*gp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(gp->n, DEM_TG), gp->batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_BP_SORT_CELLS]];
    [enc setBuffer:cell_off_b offset:cell_off_o atIndex:0];
    [enc setBuffer:cell_part_b offset:cell_part_o atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBytes:gp length:sizeof(*gp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(gp->n_cells, DEM_TG),
                                          gp->batch, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
}

static void enc_ssq_summary(id<MTLComputeCommandEncoder> enc,
                            const dem_gpu_cache *c, BmDemScratch *sc,
                            id<MTLBuffer> vec4_b, size_t vec4_off, uint32_t i0,
                            uint32_t i1, uint32_t n_items,
                            id<MTLBuffer> sum_b, size_t sum_off,
                            uint32_t halve_count)
{
    uint32_t span = i1 > i0 ? (i1 - i0) : 0u;
    uint32_t nblk = span > 0u ? div_up(span, DEM_TG) : 1u;
    if (nblk > 256u) nblk = 256u;
    uint32_t p1[2] = {i0, i1};
    [enc setComputePipelineState:c->pso[K_SSQ_SUMMARY_P1]];
    [enc setBuffer:vec4_b offset:vec4_off atIndex:0];
    [enc setBuffer:sc->_priv[SC_SSQ_BLK] offset:0 atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBytes:p1 length:sizeof(p1) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(nblk, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

    uint32_t has_sum = sum_b != nil ? 1u : 0u;
    uint32_t p2[4] = {nblk, n_items, has_sum, halve_count};
    [enc setComputePipelineState:c->pso[K_SSQ_SUMMARY_P2]];
    [enc setBuffer:sc->_priv[SC_SSQ_BLK] offset:0 atIndex:0];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
    [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
            offset:(has_sum ? sum_off : 0u)
           atIndex:2];
    [enc setBytes:p2 length:sizeof(p2) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
}

static inline DemGridP make_grid_p(const bm_dem_grid_desc *g, float skin,
                                   uint32_t n, uint32_t batch)
{
    DemGridP gp;
    gp.ox = g->origin_x;
    gp.oy = g->origin_y;
    gp.oz = g->origin_z;
    gp.h = g->cell_size;
    gp.nx = g->nx;
    gp.ny = g->ny;
    gp.nz = g->nz;
    gp.periodic = g->periodic;
    gp.skin = skin;
    gp.n = n;
    gp.n_cells = g->nx * g->ny * g->nz;
    gp.batch = batch;
    return gp;
}

static inline DemXAcc double_to_xacc(double v)
{
    DemXAcc a = {0.0f, 0.0f, 0, 0u};
    if (v == 0.0 || !isfinite(v)) return a;
    int ex = 0;
    double m = frexp(v, &ex);
    float hi = (float)m;
    float lo = (float)(m - (double)hi);
    a.hi = hi;
    a.lo = lo;
    a.ex = (int32_t)ex;
    return a;
}

// ---------------------------------------------------------------------------
// Composable Single-Command-Buffer Metal _encode Implementations
// (Pre-allocate ALL scratch and validate ALL bounds/overlaps/PSOs BEFORE
//  opening [cb computeCommandEncoder]; recycle via per-slot MTLSharedEvent!)
// ---------------------------------------------------------------------------

static bm_status encode_broadphase_internal(
    bm_gpu_dem *ctx, id<MTLCommandBuffer> cb, bm_dem_buf pos_rad,
    bm_dem_buf cell_offsets_out, bm_dem_buf cell_particles_out,
    bm_dem_buf pairs_out, bm_dem_buf pair_count_out, bm_dem_buf summary,
    const bm_dem_broadphase_params *params, BmDemScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_dem_broadphase_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> pos_b = (__bridge id<MTLBuffer>)pos_rad.buf;
    id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)cell_offsets_out.buf;
    id<MTLBuffer> cp_b = (__bridge id<MTLBuffer>)cell_particles_out.buf;
    id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)pairs_out.buf;
    id<MTLBuffer> pc_b = (__bridge id<MTLBuffer>)pair_count_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t n = params->n;
    const uint32_t n_cells =
        params->grid.nx * params->grid.ny * params->grid.nz;
    const size_t pos_len = (size_t)n * 16u;
    const size_t co_len = (size_t)(n_cells + 1u) * 4u;
    const size_t cp_len = (size_t)n * 4u;
    const size_t pr_len = (size_t)params->max_pairs * 8u;
    if (!check_range(pos_b, pos_rad.off, pos_len) ||
        !check_range(co_b, cell_offsets_out.off, co_len) ||
        !check_range(cp_b, cell_particles_out.off, cp_len)) {
        return BM_ERR_ARG;
    }
    if (params->max_pairs > 0u && !check_range(pr_b, pairs_out.off, pr_len)) {
        return BM_ERR_ARG;
    }
    if (pc_b != nil && !check_range(pc_b, pair_count_out.off, 4u)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, DEM_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    dem_mtl_range outs[5] = {
        {co_b, cell_offsets_out.off, co_len},
        {cp_b, cell_particles_out.off, cp_len},
        {pr_b, pairs_out.off, pr_len},
        {pc_b, pair_count_out.off, pc_b != nil ? 4u : 0u},
        {sum_b, summary.off, sum_b != nil ? DEM_SUM_BYTES : 0u},
    };
    dem_mtl_range ins[1] = {{pos_b, pos_rad.off, pos_len}};
    if (check_mtl_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;

    const dem_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, DEM_TG) ||
        !pso_fits(c, K_SCAN_BLOCKS, DEM_TG) ||
        !pso_fits(c, K_SCAN_ADD, DEM_TG) || !pso_fits(c, K_BP_BIN, DEM_TG) ||
        !pso_fits(c, K_BP_SCATTER, DEM_TG) ||
        !pso_fits(c, K_BP_SORT_CELLS, DEM_TG) ||
        !pso_fits(c, K_BP_PACK_POS, DEM_TG) ||
        !pso_fits(c, K_BP_COUNT_PAIRS, DEM_TG) ||
        !pso_fits(c, K_BP_EMIT_PAIRS, DEM_TG) ||
        !pso_fits(c, K_BP_FINISH, 1u)) {
        return BM_ERR_METAL;
    }

    dem_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_PCID] = (size_t)n * 4u;
    need.priv[SC_CELL_CNT] = (size_t)n_cells * 4u;
    need.priv[SC_CELL_CUR] = (size_t)n_cells * 4u;
    need.priv[SC_SORT_POS] = pos_len;
    need.priv[SC_DEG] = (size_t)n * 4u;
    need.priv[SC_PAIR_OFF] = (size_t)(n + 1u) * 4u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;
    add_scan_need(&need, n_cells, 1u);
    add_scan_need(&need, n, 1u);

    BmDemScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    // Open compute encoder ONLY after all checks and scratch allocations pass!
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    DemGridP gp = make_grid_p(&params->grid, params->skin, n, 1u);
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);
    enc_build_cells(enc, c, sc, pos_b, pos_rad.off, sc->_priv[SC_PCID], co_b,
                    cell_offsets_out.off, cp_b, cell_particles_out.off, &gp);

    [enc setComputePipelineState:c->pso[K_BP_PACK_POS]];
    [enc setBuffer:pos_b offset:pos_rad.off atIndex:0];
    [enc setBuffer:cp_b offset:cell_particles_out.off atIndex:1];
    [enc setBuffer:sc->_priv[SC_SORT_POS] offset:0 atIndex:2];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, DEM_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

    DemBpEmitP ep = {gp, 0u, n, params->max_pairs, pc_b != nil ? 1u : 0u};
    [enc setComputePipelineState:c->pso[K_BP_COUNT_PAIRS]];
    [enc setBuffer:sc->_priv[SC_SORT_POS] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_PCID] offset:0 atIndex:1];
    [enc setBuffer:co_b offset:cell_offsets_out.off atIndex:2];
    [enc setBuffer:cp_b offset:cell_particles_out.off atIndex:3];
    [enc setBuffer:sc->_priv[SC_DEG] offset:0 atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:&ep length:sizeof(ep) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n, DEM_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

    enc_scan_u32(enc, c, sc, sc->_priv[SC_DEG], 0u, sc->_priv[SC_PAIR_OFF], 0u,
                 n, n, n + 1u, 1u);

    if (params->max_pairs > 0u) {
        [enc setComputePipelineState:c->pso[K_BP_EMIT_PAIRS]];
        [enc setBuffer:sc->_priv[SC_SORT_POS] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_PCID] offset:0 atIndex:1];
        [enc setBuffer:co_b offset:cell_offsets_out.off atIndex:2];
        [enc setBuffer:cp_b offset:cell_particles_out.off atIndex:3];
        [enc setBuffer:sc->_priv[SC_PAIR_OFF] offset:0 atIndex:4];
        [enc setBuffer:pr_b offset:pairs_out.off atIndex:5];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
        [enc setBytes:&ep length:sizeof(ep) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n, DEM_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
    }

    uint32_t has_sum = sum_b != nil ? 1u : 0u;
    [enc setComputePipelineState:c->pso[K_BP_FINISH]];
    [enc setBuffer:sc->_priv[SC_PAIR_OFF] offset:0 atIndex:0];
    [enc setBuffer:(pc_b != nil ? pc_b : sc->_priv[SC_DUMMY])
            offset:(pc_b != nil ? pair_count_out.off : 0u)
           atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
            offset:(has_sum ? summary.off : 0u)
           atIndex:3];
    [enc setBytes:&ep length:sizeof(ep) atIndex:4];
    [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_dem_broadphase_f32_encode(
    bm_gpu_dem *ctx, void *cb, bm_dem_buf pos_rad, bm_dem_buf cell_offsets_out,
    bm_dem_buf cell_particles_out, bm_dem_buf pairs_out,
    bm_dem_buf pair_count_out, bm_dem_buf summary,
    const bm_dem_broadphase_params *params)
{
    @autoreleasepool {
        return encode_broadphase_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, pos_rad, cell_offsets_out,
            cell_particles_out, pairs_out, pair_count_out, summary, params,
            NULL);
    }
}

static bm_status encode_forces_internal(
    bm_gpu_dem *ctx, id<MTLCommandBuffer> cb, bm_dem_buf pos_rad,
    bm_dem_buf vel_mass, bm_dem_buf omega, bm_dem_buf mat_ids,
    bm_dem_buf cell_offsets, bm_dem_buf cell_particles, bm_dem_buf hist_in,
    bm_dem_buf force_out, bm_dem_buf torque_out, bm_dem_buf hist_out,
    bm_dem_buf summary, const bm_dem_forces_params *params, uint32_t i_start,
    uint32_t i_end, int want_summary, BmDemScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_dem_forces_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> pos_b = (__bridge id<MTLBuffer>)pos_rad.buf;
    id<MTLBuffer> vel_b = (__bridge id<MTLBuffer>)vel_mass.buf;
    id<MTLBuffer> omg_b = (__bridge id<MTLBuffer>)omega.buf;
    id<MTLBuffer> mat_b = (__bridge id<MTLBuffer>)mat_ids.buf;
    id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)cell_offsets.buf;
    id<MTLBuffer> cp_b = (__bridge id<MTLBuffer>)cell_particles.buf;
    id<MTLBuffer> hi_b = (__bridge id<MTLBuffer>)hist_in.buf;
    id<MTLBuffer> fo_b = (__bridge id<MTLBuffer>)force_out.buf;
    id<MTLBuffer> to_b = (__bridge id<MTLBuffer>)torque_out.buf;
    id<MTLBuffer> ho_b = (__bridge id<MTLBuffer>)hist_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t n = params->n;
    const uint32_t n_cells =
        params->grid.nx * params->grid.ny * params->grid.nz;
    const size_t f4_len = (size_t)n * 16u;
    const size_t co_len = (size_t)(n_cells + 1u) * 4u;
    const size_t cp_len = (size_t)n * 4u;
    const size_t mat_len = (size_t)n * 4u;
    const size_t h_len =
        params->hist_slots > 0u ? (size_t)n * params->hist_slots * 16u : 0u;

    if (!check_range(pos_b, pos_rad.off, f4_len) ||
        !check_range(vel_b, vel_mass.off, f4_len) ||
        !check_range(omg_b, omega.off, f4_len) ||
        !check_range(co_b, cell_offsets.off, co_len) ||
        !check_range(cp_b, cell_particles.off, cp_len) ||
        !check_range(fo_b, force_out.off, f4_len) ||
        !check_range(to_b, torque_out.off, f4_len)) {
        return BM_ERR_ARG;
    }
    if (mat_b != nil && !check_range(mat_b, mat_ids.off, mat_len)) {
        return BM_ERR_ARG;
    }
    if (hi_b != nil && h_len > 0u && !check_range(hi_b, hist_in.off, h_len)) {
        return BM_ERR_ARG;
    }
    if (ho_b != nil && h_len > 0u && !check_range(ho_b, hist_out.off, h_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, DEM_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    dem_mtl_range outs[4] = {
        {fo_b, force_out.off, f4_len},
        {to_b, torque_out.off, f4_len},
        {ho_b, hist_out.off, (ho_b != nil && h_len > 0u) ? h_len : 0u},
        {sum_b, summary.off, sum_b != nil ? DEM_SUM_BYTES : 0u},
    };
    dem_mtl_range ins[7] = {
        {pos_b, pos_rad.off, f4_len},
        {vel_b, vel_mass.off, f4_len},
        {omg_b, omega.off, f4_len},
        {mat_b, mat_ids.off, mat_b != nil ? mat_len : 0u},
        {co_b, cell_offsets.off, co_len},
        {cp_b, cell_particles.off, cp_len},
        {hi_b, hist_in.off, (hi_b != nil && h_len > 0u) ? h_len : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 7u)) return BM_ERR_ARG;

    DemPairMat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
    st = bm_dem_build_pair_table(params->materials, params->n_materials, pm_tab);
    if (st != BM_OK) return st;

    const dem_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, DEM_TG) ||
        !pso_fits(c, K_VALIDATE_GRID, DEM_TG) ||
        !pso_fits(c, K_FORCES_EVAL, DEM_TG) ||
        !pso_fits(c, K_SSQ_SUMMARY_P1, DEM_TG) ||
        !pso_fits(c, K_SSQ_SUMMARY_P2, DEM_TG)) {
        return BM_ERR_METAL;
    }

    dem_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_SSQ_BLK] = 256u * 16u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;
    need.sh[SH_PMAT] = sizeof(pm_tab);
    need.sh[SH_WALLS] =
        params->n_walls > 0u ? (size_t)params->n_walls * sizeof(bm_dem_wall)
                             : 64u;

    BmDemScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    memcpy(sc->_sh[SH_PMAT].contents, pm_tab, sizeof(pm_tab));
    if (params->n_walls > 0u) {
        memcpy(sc->_sh[SH_WALLS].contents, params->walls,
               (size_t)params->n_walls * sizeof(bm_dem_wall));
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);
    uint32_t vg[2] = {n_cells, n};
    uint32_t vg_n = n_cells > n ? n_cells : n;
    [enc setComputePipelineState:c->pso[K_VALIDATE_GRID]];
    [enc setBuffer:co_b offset:cell_offsets.off atIndex:0];
    [enc setBuffer:cp_b offset:cell_particles.off atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBytes:vg length:sizeof(vg) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(vg_n, DEM_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

    DemForcesP fp;
    memset(&fp, 0, sizeof fp);
    fp.g = make_grid_p(&params->grid, params->skin, n, 1u);
    fp.dt = params->dt;
    fp.gx = params->gx;
    fp.gy = params->gy;
    fp.gz = params->gz;
    fp.n_materials = params->n_materials;
    fp.n_walls = params->n_walls;
    fp.hist_slots = params->hist_slots;
    fp.flags = params->flags;
    fp.has_mat_ids = mat_b != nil ? 1u : 0u;
    fp.has_hist_in = (hi_b != nil && params->hist_slots > 0u) ? 1u : 0u;
    fp.has_hist_out = (ho_b != nil && params->hist_slots > 0u) ? 1u : 0u;
    fp.i_start = i_start;
    fp.i_end = i_end;

    uint32_t span = i_end > i_start ? (i_end - i_start) : 0u;
    if (span > 0u) {
        [enc setComputePipelineState:c->pso[K_FORCES_EVAL]];
        [enc setBuffer:pos_b offset:pos_rad.off atIndex:0];
        [enc setBuffer:vel_b offset:vel_mass.off atIndex:1];
        [enc setBuffer:omg_b offset:omega.off atIndex:2];
        [enc setBuffer:(mat_b != nil ? mat_b : sc->_priv[SC_DUMMY])
                offset:(mat_b != nil ? mat_ids.off : 0u)
               atIndex:3];
        [enc setBuffer:co_b offset:cell_offsets.off atIndex:4];
        [enc setBuffer:cp_b offset:cell_particles.off atIndex:5];
        [enc setBuffer:(fp.has_hist_in ? hi_b : sc->_priv[SC_DUMMY])
                offset:(fp.has_hist_in ? hist_in.off : 0u)
               atIndex:6];
        [enc setBuffer:fo_b offset:force_out.off atIndex:7];
        [enc setBuffer:to_b offset:torque_out.off atIndex:8];
        [enc setBuffer:(fp.has_hist_out ? ho_b : sc->_priv[SC_DUMMY])
                offset:(fp.has_hist_out ? hist_out.off : 0u)
               atIndex:9];
        [enc setBuffer:sc->_sh[SH_PMAT] offset:0 atIndex:10];
        [enc setBuffer:sc->_sh[SH_WALLS] offset:0 atIndex:11];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:12];
        [enc setBytes:&fp length:sizeof(fp) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(span, DEM_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
    }

    if (want_summary || sum_b != nil) {
        uint32_t cnt_mode = (i_start == 0u && i_end == n) ? 1u : 2u;
        enc_ssq_summary(enc, c, sc, fo_b, force_out.off, i_start, i_end, span,
                        sum_b, summary.off, cnt_mode);
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_dem_forces_f32_encode(
    bm_gpu_dem *ctx, void *cb, bm_dem_buf pos_rad, bm_dem_buf vel_mass,
    bm_dem_buf omega, bm_dem_buf mat_ids, bm_dem_buf cell_offsets,
    bm_dem_buf cell_particles, bm_dem_buf hist_in, bm_dem_buf force_out,
    bm_dem_buf torque_out, bm_dem_buf hist_out, bm_dem_buf summary,
    const bm_dem_forces_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_forces_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, pos_rad, vel_mass, omega,
            mat_ids, cell_offsets, cell_particles, hist_in, force_out,
            torque_out, hist_out, summary, params, 0u, params->n, 0, NULL);
    }
}

static bm_status encode_step_internal(
    bm_gpu_dem *ctx, id<MTLCommandBuffer> cb, bm_dem_buf pos_rad_in,
    bm_dem_buf vel_mass_in, bm_dem_buf omega_in, bm_dem_buf mat_ids,
    bm_dem_buf hist_in, bm_dem_buf pos_rad_out, bm_dem_buf vel_mass_out,
    bm_dem_buf omega_out, bm_dem_buf hist_out, bm_dem_buf summary,
    const bm_dem_step_params *params, uint32_t batch_override, int want_summary,
    BmDemScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_dem_step_params_check(params);
    if (st != BM_OK) return st;

    const uint32_t n = params->n;
    const uint32_t batch =
        batch_override > 0u ? batch_override
                            : (params->batch == 0u ? 1u : params->batch);
    const uint32_t n_cells =
        params->grid.nx * params->grid.ny * params->grid.nz;
    const uint32_t hs = params->hist_slots;
    uint64_t total_n64 = 0ull, f4_len64 = 0ull, mat_len64 = 0ull, h_len64 = 0ull;
    if (mul_u64_ovf(n, batch, &total_n64) ||
        mul_u64_ovf(total_n64, 16ull, &f4_len64) ||
        mul_u64_ovf(total_n64, 4ull, &mat_len64) ||
        mul_u64_ovf(total_n64, (uint64_t)hs * 16ull, &h_len64) ||
        f4_len64 > (uint64_t)UINT32_MAX || h_len64 > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    id<MTLBuffer> pi_b = (__bridge id<MTLBuffer>)pos_rad_in.buf;
    id<MTLBuffer> vi_b = (__bridge id<MTLBuffer>)vel_mass_in.buf;
    id<MTLBuffer> wi_b = (__bridge id<MTLBuffer>)omega_in.buf;
    id<MTLBuffer> mat_b = (__bridge id<MTLBuffer>)mat_ids.buf;
    id<MTLBuffer> hi_b = (__bridge id<MTLBuffer>)hist_in.buf;
    id<MTLBuffer> po_b = (__bridge id<MTLBuffer>)pos_rad_out.buf;
    id<MTLBuffer> vo_b = (__bridge id<MTLBuffer>)vel_mass_out.buf;
    id<MTLBuffer> wo_b = (__bridge id<MTLBuffer>)omega_out.buf;
    id<MTLBuffer> ho_b = (__bridge id<MTLBuffer>)hist_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t f4_len = (size_t)f4_len64;
    const size_t mat_len = (size_t)mat_len64;
    const size_t h_len = (size_t)h_len64;
    if (!check_range(pi_b, pos_rad_in.off, f4_len) ||
        !check_range(vi_b, vel_mass_in.off, f4_len) ||
        !check_range(wi_b, omega_in.off, f4_len) ||
        !check_range(po_b, pos_rad_out.off, f4_len) ||
        !check_range(vo_b, vel_mass_out.off, f4_len) ||
        !check_range(wo_b, omega_out.off, f4_len)) {
        return BM_ERR_ARG;
    }
    if (mat_b != nil && !check_range(mat_b, mat_ids.off, mat_len)) {
        return BM_ERR_ARG;
    }
    if (hi_b != nil && h_len > 0u && !check_range(hi_b, hist_in.off, h_len)) {
        return BM_ERR_ARG;
    }
    if (ho_b != nil && h_len > 0u && !check_range(ho_b, hist_out.off, h_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, DEM_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    dem_mtl_range outs[5] = {
        {po_b, pos_rad_out.off, f4_len},
        {vo_b, vel_mass_out.off, f4_len},
        {wo_b, omega_out.off, f4_len},
        {ho_b, hist_out.off, (ho_b != nil && h_len > 0u) ? h_len : 0u},
        {sum_b, summary.off, sum_b != nil ? DEM_SUM_BYTES : 0u},
    };
    dem_mtl_range ins[5] = {
        {pi_b, pos_rad_in.off, f4_len},
        {vi_b, vel_mass_in.off, f4_len},
        {wi_b, omega_in.off, f4_len},
        {mat_b, mat_ids.off, mat_b != nil ? mat_len : 0u},
        {hi_b, hist_in.off, (hi_b != nil && h_len > 0u) ? h_len : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    DemPairMat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
    st = bm_dem_build_pair_table(params->materials, params->n_materials, pm_tab);
    if (st != BM_OK) return st;

    const dem_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, DEM_TG) || !pso_fits(c, K_COPY_U32, DEM_TG) ||
        !pso_fits(c, K_SCAN_BLOCKS, DEM_TG) ||
        !pso_fits(c, K_SCAN_ADD, DEM_TG) || !pso_fits(c, K_BP_BIN, DEM_TG) ||
        !pso_fits(c, K_BP_SCATTER, DEM_TG) ||
        !pso_fits(c, K_BP_SORT_CELLS, DEM_TG) ||
        !pso_fits(c, K_STEP_PACK_SORTED, DEM_TG) ||
        !pso_fits(c, K_INIT_HIST, DEM_TG) ||
        !pso_fits(c, K_STEP_EVAL_INTEGRATE, DEM_TG) ||
        !pso_fits(c, K_SSQ_SUMMARY_P1, DEM_TG) ||
        !pso_fits(c, K_SSQ_SUMMARY_P2, DEM_TG)) {
        return BM_ERR_METAL;
    }

    uint64_t total_cells64 = (uint64_t)n_cells * batch;
    uint64_t total_co64 = (uint64_t)(n_cells + 1u) * batch;
    if (total_co64 * 4ull > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;

    dem_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_PCID] = (size_t)total_n64 * 4u;
    need.priv[SC_CELL_CNT] = (size_t)total_cells64 * 4u;
    need.priv[SC_CELL_OFF] = (size_t)total_co64 * 4u;
    need.priv[SC_CELL_CUR] = (size_t)total_cells64 * 4u;
    need.priv[SC_CELL_PART] = (size_t)total_n64 * 4u;
    need.priv[SC_SORT_POS] = f4_len;
    need.priv[SC_SORT_VEL] = f4_len;
    need.priv[SC_SORT_OMG] = f4_len;
    need.priv[SC_SORT_MAT] = (size_t)total_n64 * 4u;
    need.priv[SC_POS_TMP] = f4_len;
    need.priv[SC_VEL_TMP] = f4_len;
    need.priv[SC_OMG_TMP] = f4_len;
    need.priv[SC_HIST_A] = h_len > 0u ? h_len : 64u;
    need.priv[SC_HIST_B] = h_len > 0u ? h_len : 64u;
    need.priv[SC_SSQ_BLK] = 256u * 16u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;
    need.sh[SH_PMAT] = sizeof(pm_tab);
    need.sh[SH_WALLS] =
        params->n_walls > 0u ? (size_t)params->n_walls * sizeof(bm_dem_wall)
                             : 64u;
    add_scan_need(&need, n_cells, batch);

    BmDemScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    memcpy(sc->_sh[SH_PMAT].contents, pm_tab, sizeof(pm_tab));
    if (params->n_walls > 0u) {
        memcpy(sc->_sh[SH_WALLS].contents, params->walls,
               (size_t)params->n_walls * sizeof(bm_dem_wall));
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    DemGridP gp = make_grid_p(&params->grid, params->skin, n, batch);
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);

    if (hs > 0u) {
        uint32_t total_n = (uint32_t)total_n64;
        uint32_t ihp[3] = {total_n, hs, hi_b != nil ? 1u : 0u};
        [enc setComputePipelineState:c->pso[K_INIT_HIST]];
        [enc setBuffer:(hi_b != nil ? hi_b : sc->_priv[SC_DUMMY])
                offset:(hi_b != nil ? hist_in.off : 0u)
               atIndex:0];
        [enc setBuffer:sc->_priv[SC_HIST_A] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:ihp length:sizeof(ihp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(total_n, DEM_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
    }

    DemForcesP fp;
    memset(&fp, 0, sizeof fp);
    fp.g = gp;
    fp.dt = params->dt;
    fp.gx = params->gx;
    fp.gy = params->gy;
    fp.gz = params->gz;
    fp.ldf = params->linear_damp > 0.0f
                 ? expf(-params->linear_damp * params->dt)
                 : 1.0f;
    fp.adf = params->angular_damp > 0.0f
                 ? expf(-params->angular_damp * params->dt)
                 : 1.0f;
    fp.n_materials = params->n_materials;
    fp.n_walls = params->n_walls;
    fp.hist_slots = hs;
    fp.flags = params->flags;
    fp.has_mat_ids = mat_b != nil ? 1u : 0u;
    fp.has_hist_in = hs > 0u ? 1u : 0u;
    fp.has_hist_out = hs > 0u ? 1u : 0u;

    id<MTLBuffer> cur_p = pi_b, cur_v = vi_b, cur_w = wi_b;
    size_t cur_po = pos_rad_in.off, cur_vo = vel_mass_in.off,
           cur_wo = omega_in.off;
    id<MTLBuffer> nxt_p = (params->n_substeps & 1u) ? sc->_priv[SC_POS_TMP] : po_b;
    id<MTLBuffer> nxt_v = (params->n_substeps & 1u) ? sc->_priv[SC_VEL_TMP] : vo_b;
    id<MTLBuffer> nxt_w = (params->n_substeps & 1u) ? sc->_priv[SC_OMG_TMP] : wo_b;
    size_t nxt_po = (params->n_substeps & 1u) ? 0u : pos_rad_out.off;
    size_t nxt_vo = (params->n_substeps & 1u) ? 0u : vel_mass_out.off;
    size_t nxt_wo = (params->n_substeps & 1u) ? 0u : omega_out.off;
    id<MTLBuffer> h_cur = sc->_priv[SC_HIST_A];
    id<MTLBuffer> h_nxt = sc->_priv[SC_HIST_B];

    // Stage 0 + Substeps 0 .. n_substeps - 1 all in ONE command buffer!
    for (uint32_t s = 0u; s <= params->n_substeps; s++) {
        int is_init = (s == 0u);
        int is_last = (s == params->n_substeps);
        if (s > 0u) {
            cur_p = nxt_p;
            cur_po = nxt_po;
            cur_v = nxt_v;
            cur_vo = nxt_vo;
            cur_w = nxt_w;
            cur_wo = nxt_wo;
            if (is_last) {
                nxt_p = po_b;
                nxt_po = pos_rad_out.off;
                nxt_v = vo_b;
                nxt_vo = vel_mass_out.off;
                nxt_w = wo_b;
                nxt_wo = omega_out.off;
            } else {
                int to_tmp = (cur_p == po_b);
                nxt_p = to_tmp ? sc->_priv[SC_POS_TMP] : po_b;
                nxt_po = to_tmp ? 0u : pos_rad_out.off;
                nxt_v = to_tmp ? sc->_priv[SC_VEL_TMP] : vo_b;
                nxt_vo = to_tmp ? 0u : vel_mass_out.off;
                nxt_w = to_tmp ? sc->_priv[SC_OMG_TMP] : wo_b;
                nxt_wo = to_tmp ? 0u : omega_out.off;
            }
        }

        enc_build_cells(enc, c, sc, cur_p, cur_po, sc->_priv[SC_PCID],
                        sc->_priv[SC_CELL_OFF], 0u, sc->_priv[SC_CELL_PART], 0u,
                        &gp);

        [enc setComputePipelineState:c->pso[K_STEP_PACK_SORTED]];
        [enc setBuffer:cur_p offset:cur_po atIndex:0];
        [enc setBuffer:cur_v offset:cur_vo atIndex:1];
        [enc setBuffer:cur_w offset:cur_wo atIndex:2];
        [enc setBuffer:(mat_b != nil ? mat_b : sc->_priv[SC_DUMMY])
                offset:(mat_b != nil ? mat_ids.off : 0u)
               atIndex:3];
        [enc setBuffer:sc->_priv[SC_CELL_PART] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_SORT_POS] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_SORT_VEL] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[SC_SORT_OMG] offset:0 atIndex:7];
        [enc setBuffer:sc->_priv[SC_SORT_MAT] offset:0 atIndex:8];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:9];
        [enc setBytes:&fp length:sizeof(fp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n, DEM_TG), batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

        fp.stage = is_init ? 0u : (is_last ? 2u : 1u);
        fp.t_elapsed = is_init ? 0.0f : ((float)s * params->dt);
        id<MTLBuffer> h_dst =
            (is_last && ho_b != nil && hs > 0u) ? ho_b : h_nxt;
        size_t h_dst_off = (is_last && ho_b != nil && hs > 0u) ? hist_out.off : 0u;

        [enc setComputePipelineState:c->pso[K_STEP_EVAL_INTEGRATE]];
        [enc setBuffer:sc->_priv[SC_SORT_POS] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_SORT_VEL] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_SORT_OMG] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_SORT_MAT] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_PCID] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_CELL_OFF] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_CELL_PART] offset:0 atIndex:6];
        [enc setBuffer:h_cur offset:0 atIndex:7];
        [enc setBuffer:nxt_p offset:nxt_po atIndex:8];
        [enc setBuffer:nxt_v offset:nxt_vo atIndex:9];
        [enc setBuffer:nxt_w offset:nxt_wo atIndex:10];
        [enc setBuffer:h_dst offset:h_dst_off atIndex:11];
        [enc setBuffer:sc->_sh[SH_PMAT] offset:0 atIndex:12];
        [enc setBuffer:sc->_sh[SH_WALLS] offset:0 atIndex:13];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:14];
        [enc setBytes:&fp length:sizeof(fp) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(n, DEM_TG), batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

        if (!is_init && !is_last) {
            id<MTLBuffer> ht = h_cur;
            h_cur = h_nxt;
            h_nxt = ht;
        }
    }

    if (want_summary || sum_b != nil) {
        enc_ssq_summary(enc, c, sc, vo_b, vel_mass_out.off, 0u,
                        (uint32_t)total_n64, (uint32_t)total_n64, sum_b,
                        summary.off, 0u);
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_dem_step_f32_encode(
    bm_gpu_dem *ctx, void *cb, bm_dem_buf pos_rad_in, bm_dem_buf vel_mass_in,
    bm_dem_buf omega_in, bm_dem_buf mat_ids, bm_dem_buf hist_in,
    bm_dem_buf pos_rad_out, bm_dem_buf vel_mass_out, bm_dem_buf omega_out,
    bm_dem_buf hist_out, bm_dem_buf summary, const bm_dem_step_params *params)
{
    @autoreleasepool {
        return encode_step_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, pos_rad_in, vel_mass_in,
            omega_in, mat_ids, hist_in, pos_rad_out, vel_mass_out, omega_out,
            hist_out, summary, params, 0u, 0, NULL);
    }
}

static bm_status encode_clump_step_internal(
    bm_gpu_dem *ctx, id<MTLCommandBuffer> cb, bm_dem_buf c_pos_in,
    bm_dem_buf c_quat_in, bm_dem_buf c_vel_in, bm_dem_buf c_omg_in,
    bm_dem_buf c_inertia, bm_dem_buf local_spheres, bm_dem_buf c_mat_ids,
    bm_dem_buf hist_in, bm_dem_buf c_pos_out, bm_dem_buf c_quat_out,
    bm_dem_buf c_vel_out, bm_dem_buf c_omg_out, bm_dem_buf hist_out,
    bm_dem_buf summary, const bm_dem_clump_step_params *params,
    uint32_t batch_override, int want_summary, BmDemScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_dem_clump_step_params_check(params);
    if (st != BM_OK) return st;

    const uint32_t nc = params->n_clumps;
    const uint32_t sc_cnt = params->spheres_per_clump;
    const uint32_t ns = nc * sc_cnt;
    const uint32_t batch =
        batch_override > 0u ? batch_override
                            : (params->batch == 0u ? 1u : params->batch);
    const uint32_t n_cells =
        params->grid.nx * params->grid.ny * params->grid.nz;
    const uint32_t hs = params->hist_slots;

    uint64_t total_c64 = 0ull, total_s64 = 0ull, c4_len64 = 0ull,
             s4_len64 = 0ull, cm_len64 = 0ull, h_len64 = 0ull;
    if (mul_u64_ovf(nc, batch, &total_c64) ||
        mul_u64_ovf(ns, batch, &total_s64) ||
        mul_u64_ovf(total_c64, 16ull, &c4_len64) ||
        mul_u64_ovf(total_s64, 16ull, &s4_len64) ||
        mul_u64_ovf(total_c64, 4ull, &cm_len64) ||
        mul_u64_ovf(total_s64, (uint64_t)hs * 16ull, &h_len64) ||
        c4_len64 > (uint64_t)UINT32_MAX || s4_len64 > (uint64_t)UINT32_MAX ||
        h_len64 > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    id<MTLBuffer> cpi_b = (__bridge id<MTLBuffer>)c_pos_in.buf;
    id<MTLBuffer> cqi_b = (__bridge id<MTLBuffer>)c_quat_in.buf;
    id<MTLBuffer> cvi_b = (__bridge id<MTLBuffer>)c_vel_in.buf;
    id<MTLBuffer> cwi_b = (__bridge id<MTLBuffer>)c_omg_in.buf;
    id<MTLBuffer> cin_b = (__bridge id<MTLBuffer>)c_inertia.buf;
    id<MTLBuffer> ls_b = (__bridge id<MTLBuffer>)local_spheres.buf;
    id<MTLBuffer> cmat_b = (__bridge id<MTLBuffer>)c_mat_ids.buf;
    id<MTLBuffer> hi_b = (__bridge id<MTLBuffer>)hist_in.buf;
    id<MTLBuffer> cpo_b = (__bridge id<MTLBuffer>)c_pos_out.buf;
    id<MTLBuffer> cqo_b = (__bridge id<MTLBuffer>)c_quat_out.buf;
    id<MTLBuffer> cvo_b = (__bridge id<MTLBuffer>)c_vel_out.buf;
    id<MTLBuffer> cwo_b = (__bridge id<MTLBuffer>)c_omg_out.buf;
    id<MTLBuffer> ho_b = (__bridge id<MTLBuffer>)hist_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const size_t c4_len = (size_t)c4_len64;
    const size_t s4_len = (size_t)s4_len64;
    const size_t cm_len = (size_t)cm_len64;
    const size_t h_len = (size_t)h_len64;
    if (!check_range(cpi_b, c_pos_in.off, c4_len) ||
        !check_range(cqi_b, c_quat_in.off, c4_len) ||
        !check_range(cvi_b, c_vel_in.off, c4_len) ||
        !check_range(cwi_b, c_omg_in.off, c4_len) ||
        !check_range(cin_b, c_inertia.off, c4_len) ||
        !check_range(ls_b, local_spheres.off, s4_len) ||
        !check_range(cpo_b, c_pos_out.off, c4_len) ||
        !check_range(cqo_b, c_quat_out.off, c4_len) ||
        !check_range(cvo_b, c_vel_out.off, c4_len) ||
        !check_range(cwo_b, c_omg_out.off, c4_len)) {
        return BM_ERR_ARG;
    }
    if (cmat_b != nil && !check_range(cmat_b, c_mat_ids.off, cm_len)) {
        return BM_ERR_ARG;
    }
    if (hi_b != nil && h_len > 0u && !check_range(hi_b, hist_in.off, h_len)) {
        return BM_ERR_ARG;
    }
    if (ho_b != nil && h_len > 0u && !check_range(ho_b, hist_out.off, h_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, DEM_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    dem_mtl_range outs[6] = {
        {cpo_b, c_pos_out.off, c4_len},
        {cqo_b, c_quat_out.off, c4_len},
        {cvo_b, c_vel_out.off, c4_len},
        {cwo_b, c_omg_out.off, c4_len},
        {ho_b, hist_out.off, (ho_b != nil && h_len > 0u) ? h_len : 0u},
        {sum_b, summary.off, sum_b != nil ? DEM_SUM_BYTES : 0u},
    };
    dem_mtl_range ins[8] = {
        {cpi_b, c_pos_in.off, c4_len},
        {cqi_b, c_quat_in.off, c4_len},
        {cvi_b, c_vel_in.off, c4_len},
        {cwi_b, c_omg_in.off, c4_len},
        {cin_b, c_inertia.off, c4_len},
        {ls_b, local_spheres.off, s4_len},
        {cmat_b, c_mat_ids.off, cmat_b != nil ? cm_len : 0u},
        {hi_b, hist_in.off, (hi_b != nil && h_len > 0u) ? h_len : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 8u)) return BM_ERR_ARG;

    DemPairMat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
    st = bm_dem_build_pair_table(params->materials, params->n_materials, pm_tab);
    if (st != BM_OK) return st;

    const dem_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, DEM_TG) || !pso_fits(c, K_COPY_U32, DEM_TG) ||
        !pso_fits(c, K_SCAN_BLOCKS, DEM_TG) ||
        !pso_fits(c, K_SCAN_ADD, DEM_TG) || !pso_fits(c, K_BP_BIN, DEM_TG) ||
        !pso_fits(c, K_BP_SCATTER, DEM_TG) ||
        !pso_fits(c, K_BP_SORT_CELLS, DEM_TG) ||
        !pso_fits(c, K_INIT_HIST, DEM_TG) ||
        !pso_fits(c, K_CLUMP_MAP_POSES, DEM_TG) ||
        !pso_fits(c, K_CLUMP_EVAL_INTEGRATE, DEM_TG) ||
        !pso_fits(c, K_SSQ_SUMMARY_P1, DEM_TG) ||
        !pso_fits(c, K_SSQ_SUMMARY_P2, DEM_TG)) {
        return BM_ERR_METAL;
    }

    uint64_t total_cells64 = (uint64_t)n_cells * batch;
    uint64_t total_co64 = (uint64_t)(n_cells + 1u) * batch;
    if (total_co64 * 4ull > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;

    dem_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_PCID] = (size_t)total_s64 * 4u;
    need.priv[SC_CELL_CNT] = (size_t)total_cells64 * 4u;
    need.priv[SC_CELL_OFF] = (size_t)total_co64 * 4u;
    need.priv[SC_CELL_CUR] = (size_t)total_cells64 * 4u;
    need.priv[SC_CELL_PART] = (size_t)total_s64 * 4u;
    need.priv[SC_SORT_POS] = s4_len;
    need.priv[SC_SORT_VEL] = s4_len;
    need.priv[SC_SORT_OMG] = s4_len;
    need.priv[SC_SORT_MAT] = (size_t)total_s64 * 4u;
    need.priv[SC_CLUMP_PTMP] = c4_len;
    need.priv[SC_CLUMP_QTMP] = c4_len;
    need.priv[SC_CLUMP_VTMP] = c4_len;
    need.priv[SC_CLUMP_WTMP] = c4_len;
    need.priv[SC_HIST_A] = h_len > 0u ? h_len : 64u;
    need.priv[SC_HIST_B] = h_len > 0u ? h_len : 64u;
    need.priv[SC_SSQ_BLK] = 256u * 16u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;
    need.sh[SH_PMAT] = sizeof(pm_tab);
    need.sh[SH_WALLS] =
        params->n_walls > 0u ? (size_t)params->n_walls * sizeof(bm_dem_wall)
                             : 64u;
    add_scan_need(&need, n_cells, batch);

    BmDemScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    memcpy(sc->_sh[SH_PMAT].contents, pm_tab, sizeof(pm_tab));
    if (params->n_walls > 0u) {
        memcpy(sc->_sh[SH_WALLS].contents, params->walls,
               (size_t)params->n_walls * sizeof(bm_dem_wall));
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    DemGridP gp = make_grid_p(&params->grid, params->skin, ns, batch);
    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);

    if (hs > 0u) {
        uint32_t total_s = (uint32_t)total_s64;
        uint32_t ihp[3] = {total_s, hs, hi_b != nil ? 1u : 0u};
        [enc setComputePipelineState:c->pso[K_INIT_HIST]];
        [enc setBuffer:(hi_b != nil ? hi_b : sc->_priv[SC_DUMMY])
                offset:(hi_b != nil ? hist_in.off : 0u)
               atIndex:0];
        [enc setBuffer:sc->_priv[SC_HIST_A] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:ihp length:sizeof(ihp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(total_s, DEM_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
    }

    DemForcesP fp;
    memset(&fp, 0, sizeof fp);
    fp.g = gp;
    fp.dt = params->dt;
    fp.gx = params->gx;
    fp.gy = params->gy;
    fp.gz = params->gz;
    fp.ldf = params->linear_damp > 0.0f
                 ? expf(-params->linear_damp * params->dt)
                 : 1.0f;
    fp.adf = params->angular_damp > 0.0f
                 ? expf(-params->angular_damp * params->dt)
                 : 1.0f;
    fp.n_materials = params->n_materials;
    fp.n_walls = params->n_walls;
    fp.hist_slots = hs;
    fp.flags = params->flags;
    fp.has_mat_ids = cmat_b != nil ? 1u : 0u;
    fp.has_hist_in = hs > 0u ? 1u : 0u;
    fp.has_hist_out = hs > 0u ? 1u : 0u;
    fp.i_start = 0u;
    fp.i_end = nc;
    fp.sc = sc_cnt;
    fp.n_clumps = nc;

    id<MTLBuffer> cur_p = cpi_b, cur_q = cqi_b, cur_v = cvi_b, cur_w = cwi_b;
    size_t cur_po = c_pos_in.off, cur_qo = c_quat_in.off,
           cur_vo = c_vel_in.off, cur_wo = c_omg_in.off;
    int odd = (params->n_substeps & 1u) != 0u;
    id<MTLBuffer> nxt_p = odd ? sc->_priv[SC_CLUMP_PTMP] : cpo_b;
    id<MTLBuffer> nxt_q = odd ? sc->_priv[SC_CLUMP_QTMP] : cqo_b;
    id<MTLBuffer> nxt_v = odd ? sc->_priv[SC_CLUMP_VTMP] : cvo_b;
    id<MTLBuffer> nxt_w = odd ? sc->_priv[SC_CLUMP_WTMP] : cwo_b;
    size_t nxt_po = odd ? 0u : c_pos_out.off;
    size_t nxt_qo = odd ? 0u : c_quat_out.off;
    size_t nxt_vo = odd ? 0u : c_vel_out.off;
    size_t nxt_wo = odd ? 0u : c_omg_out.off;
    id<MTLBuffer> h_cur = sc->_priv[SC_HIST_A];
    id<MTLBuffer> h_nxt = sc->_priv[SC_HIST_B];

    for (uint32_t s = 0u; s <= params->n_substeps; s++) {
        int is_init = (s == 0u);
        int is_last = (s == params->n_substeps);
        if (s > 0u) {
            cur_p = nxt_p;
            cur_po = nxt_po;
            cur_q = nxt_q;
            cur_qo = nxt_qo;
            cur_v = nxt_v;
            cur_vo = nxt_vo;
            cur_w = nxt_w;
            cur_wo = nxt_wo;
            if (is_last) {
                nxt_p = cpo_b;
                nxt_po = c_pos_out.off;
                nxt_q = cqo_b;
                nxt_qo = c_quat_out.off;
                nxt_v = cvo_b;
                nxt_vo = c_vel_out.off;
                nxt_w = cwo_b;
                nxt_wo = c_omg_out.off;
            } else {
                int to_tmp = (cur_p == cpo_b);
                nxt_p = to_tmp ? sc->_priv[SC_CLUMP_PTMP] : cpo_b;
                nxt_po = to_tmp ? 0u : c_pos_out.off;
                nxt_q = to_tmp ? sc->_priv[SC_CLUMP_QTMP] : cqo_b;
                nxt_qo = to_tmp ? 0u : c_quat_out.off;
                nxt_v = to_tmp ? sc->_priv[SC_CLUMP_VTMP] : cvo_b;
                nxt_vo = to_tmp ? 0u : c_vel_out.off;
                nxt_w = to_tmp ? sc->_priv[SC_CLUMP_WTMP] : cwo_b;
                nxt_wo = to_tmp ? 0u : c_omg_out.off;
            }
        }

        [enc setComputePipelineState:c->pso[K_CLUMP_MAP_POSES]];
        [enc setBuffer:cur_p offset:cur_po atIndex:0];
        [enc setBuffer:cur_q offset:cur_qo atIndex:1];
        [enc setBuffer:cur_v offset:cur_vo atIndex:2];
        [enc setBuffer:cur_w offset:cur_wo atIndex:3];
        [enc setBuffer:cin_b offset:c_inertia.off atIndex:4];
        [enc setBuffer:ls_b offset:local_spheres.off atIndex:5];
        [enc setBuffer:(cmat_b != nil ? cmat_b : sc->_priv[SC_DUMMY])
                offset:(cmat_b != nil ? c_mat_ids.off : 0u)
               atIndex:6];
        [enc setBuffer:sc->_priv[SC_SORT_POS] offset:0 atIndex:7];
        [enc setBuffer:sc->_priv[SC_SORT_VEL] offset:0 atIndex:8];
        [enc setBuffer:sc->_priv[SC_SORT_OMG] offset:0 atIndex:9];
        [enc setBuffer:sc->_priv[SC_SORT_MAT] offset:0 atIndex:10];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:11];
        [enc setBytes:&fp length:sizeof(fp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nc, DEM_TG), batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

        enc_build_cells(enc, c, sc, sc->_priv[SC_SORT_POS], 0u,
                        sc->_priv[SC_PCID], sc->_priv[SC_CELL_OFF], 0u,
                        sc->_priv[SC_CELL_PART], 0u, &gp);

        fp.stage = is_init ? 0u : (is_last ? 2u : 1u);
        fp.t_elapsed = is_init ? 0.0f : ((float)s * params->dt);
        id<MTLBuffer> h_dst =
            (is_last && ho_b != nil && hs > 0u) ? ho_b : h_nxt;
        size_t h_dst_off = (is_last && ho_b != nil && hs > 0u) ? hist_out.off : 0u;

        [enc setComputePipelineState:c->pso[K_CLUMP_EVAL_INTEGRATE]];
        [enc setBuffer:cur_p offset:cur_po atIndex:0];
        [enc setBuffer:cur_q offset:cur_qo atIndex:1];
        [enc setBuffer:cur_v offset:cur_vo atIndex:2];
        [enc setBuffer:cur_w offset:cur_wo atIndex:3];
        [enc setBuffer:cin_b offset:c_inertia.off atIndex:4];
        [enc setBuffer:ls_b offset:local_spheres.off atIndex:5];
        [enc setBuffer:sc->_priv[SC_SORT_POS] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[SC_SORT_VEL] offset:0 atIndex:7];
        [enc setBuffer:sc->_priv[SC_SORT_OMG] offset:0 atIndex:8];
        [enc setBuffer:sc->_priv[SC_SORT_MAT] offset:0 atIndex:9];
        [enc setBuffer:sc->_priv[SC_PCID] offset:0 atIndex:10];
        [enc setBuffer:sc->_priv[SC_CELL_OFF] offset:0 atIndex:11];
        [enc setBuffer:sc->_priv[SC_CELL_PART] offset:0 atIndex:12];
        [enc setBuffer:h_cur offset:0 atIndex:13];
        [enc setBuffer:nxt_p offset:nxt_po atIndex:14];
        [enc setBuffer:nxt_q offset:nxt_qo atIndex:15];
        [enc setBuffer:nxt_v offset:nxt_vo atIndex:16];
        [enc setBuffer:nxt_w offset:nxt_wo atIndex:17];
        [enc setBuffer:h_dst offset:h_dst_off atIndex:18];
        [enc setBuffer:sc->_sh[SH_PMAT] offset:0 atIndex:19];
        [enc setBuffer:sc->_sh[SH_WALLS] offset:0 atIndex:20];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:21];
        [enc setBytes:&fp length:sizeof(fp) atIndex:22];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nc, DEM_TG), batch, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

        if (!is_init && !is_last) {
            id<MTLBuffer> ht = h_cur;
            h_cur = h_nxt;
            h_nxt = ht;
        }
    }

    if (want_summary || sum_b != nil) {
        enc_ssq_summary(enc, c, sc, cvo_b, c_vel_out.off, 0u,
                        (uint32_t)total_c64, (uint32_t)total_c64, sum_b,
                        summary.off, 0u);
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_dem_clump_step_f32_encode(
    bm_gpu_dem *ctx, void *cb, bm_dem_buf clump_pos_mass_in,
    bm_dem_buf clump_quat_in, bm_dem_buf clump_vel_in,
    bm_dem_buf clump_omega_body_in, bm_dem_buf clump_inertia,
    bm_dem_buf local_spheres, bm_dem_buf clump_mat_ids, bm_dem_buf hist_in,
    bm_dem_buf clump_pos_mass_out, bm_dem_buf clump_quat_out,
    bm_dem_buf clump_vel_out, bm_dem_buf clump_omega_body_out,
    bm_dem_buf hist_out, bm_dem_buf summary,
    const bm_dem_clump_step_params *params)
{
    @autoreleasepool {
        return encode_clump_step_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, clump_pos_mass_in,
            clump_quat_in, clump_vel_in, clump_omega_body_in, clump_inertia,
            local_spheres, clump_mat_ids, hist_in, clump_pos_mass_out,
            clump_quat_out, clump_vel_out, clump_omega_body_out, hist_out,
            summary, params, 0u, 0, NULL);
    }
}

static bm_status encode_diagnostics_internal(
    bm_gpu_dem *ctx, id<MTLCommandBuffer> cb, bm_dem_buf pos_rad,
    bm_dem_buf vel_mass, bm_dem_buf omega, bm_dem_buf mat_ids,
    bm_dem_buf cell_offsets, bm_dem_buf cell_particles, bm_dem_buf hist_in,
    bm_dem_buf particle_stress_out, bm_dem_buf particle_coord_out,
    bm_dem_buf diag_out, bm_dem_buf summary,
    const bm_dem_diagnostics_params *params, uint32_t i_start, uint32_t i_end,
    const float *override_mean_vel, BmDemScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_dem_diagnostics_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> pos_b = (__bridge id<MTLBuffer>)pos_rad.buf;
    id<MTLBuffer> vel_b = (__bridge id<MTLBuffer>)vel_mass.buf;
    id<MTLBuffer> omg_b = (__bridge id<MTLBuffer>)omega.buf;
    id<MTLBuffer> mat_b = (__bridge id<MTLBuffer>)mat_ids.buf;
    id<MTLBuffer> co_b = (__bridge id<MTLBuffer>)cell_offsets.buf;
    id<MTLBuffer> cp_b = (__bridge id<MTLBuffer>)cell_particles.buf;
    id<MTLBuffer> hi_b = (__bridge id<MTLBuffer>)hist_in.buf;
    id<MTLBuffer> ps_b = (__bridge id<MTLBuffer>)particle_stress_out.buf;
    id<MTLBuffer> pc_b = (__bridge id<MTLBuffer>)particle_coord_out.buf;
    id<MTLBuffer> dg_b = (__bridge id<MTLBuffer>)diag_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t n = params->n;
    const uint32_t n_cells =
        params->grid.nx * params->grid.ny * params->grid.nz;
    const size_t f4_len = (size_t)n * 16u;
    const size_t co_len = (size_t)(n_cells + 1u) * 4u;
    const size_t cp_len = (size_t)n * 4u;
    const size_t mat_len = (size_t)n * 4u;
    const size_t h_len =
        params->hist_slots > 0u ? (size_t)n * params->hist_slots * 16u : 0u;
    const size_t ps_len = (size_t)n * 36u;
    const size_t pc_len = (size_t)n * 4u;

    if (!check_range(pos_b, pos_rad.off, f4_len) ||
        !check_range(vel_b, vel_mass.off, f4_len) ||
        !check_range(omg_b, omega.off, f4_len) ||
        !check_range(co_b, cell_offsets.off, co_len) ||
        !check_range(cp_b, cell_particles.off, cp_len)) {
        return BM_ERR_ARG;
    }
    if (mat_b != nil && !check_range(mat_b, mat_ids.off, mat_len)) {
        return BM_ERR_ARG;
    }
    if (hi_b != nil && h_len > 0u && !check_range(hi_b, hist_in.off, h_len)) {
        return BM_ERR_ARG;
    }
    if (ps_b != nil && !check_range(ps_b, particle_stress_out.off, ps_len)) {
        return BM_ERR_ARG;
    }
    if (pc_b != nil && !check_range(pc_b, particle_coord_out.off, pc_len)) {
        return BM_ERR_ARG;
    }
    if (dg_b != nil && !check_range(dg_b, diag_out.off, DEM_DIAG_BUF_BYTES)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, DEM_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    dem_mtl_range outs[4] = {
        {ps_b, particle_stress_out.off, ps_b != nil ? ps_len : 0u},
        {pc_b, particle_coord_out.off, pc_b != nil ? pc_len : 0u},
        {dg_b, diag_out.off, dg_b != nil ? DEM_DIAG_BUF_BYTES : 0u},
        {sum_b, summary.off, sum_b != nil ? DEM_SUM_BYTES : 0u},
    };
    dem_mtl_range ins[7] = {
        {pos_b, pos_rad.off, f4_len},
        {vel_b, vel_mass.off, f4_len},
        {omg_b, omega.off, f4_len},
        {mat_b, mat_ids.off, mat_b != nil ? mat_len : 0u},
        {co_b, cell_offsets.off, co_len},
        {cp_b, cell_particles.off, cp_len},
        {hi_b, hist_in.off, (hi_b != nil && h_len > 0u) ? h_len : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 7u)) return BM_ERR_ARG;

    double vol =
        params->volume > 0.0f
            ? (double)params->volume
            : ((double)params->grid.nx * (double)params->grid.ny *
               (double)params->grid.nz * (double)params->grid.cell_size *
               (double)params->grid.cell_size * (double)params->grid.cell_size);
    if (!isfinite(vol) || vol <= 0.0) return BM_ERR_NONFINITE;

    DemPairMat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
    st = bm_dem_build_pair_table(params->materials, params->n_materials, pm_tab);
    if (st != BM_OK) return st;

    const dem_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, DEM_TG) ||
        !pso_fits(c, K_VALIDATE_GRID, DEM_TG) ||
        !pso_fits(c, K_DIAG_MEAN_P1, DEM_TG) ||
        !pso_fits(c, K_DIAG_MEAN_P2, DEM_TG) ||
        !pso_fits(c, K_DIAG_ACCUM_P1, DEM_TG) ||
        !pso_fits(c, K_DIAG_ACCUM_P2, DEM_TG)) {
        return BM_ERR_METAL;
    }

    uint32_t span = i_end > i_start ? (i_end - i_start) : 1u;
    uint32_t nblk = div_up(span, DEM_TG);
    if (nblk > 512u) nblk = 512u;

    dem_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DIAG_MBLK] = (size_t)nblk * sizeof(DemMeanBlock);
    need.priv[SC_DIAG_ABLK] = (size_t)nblk * sizeof(DemDiagAccBlock);
    need.priv[SC_DIAG_MEANV] = 64u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;
    need.sh[SH_PMAT] = sizeof(pm_tab);
    need.sh[SH_DIAG_MEAN] = sizeof(DemMeanBlock);
    need.sh[SH_DIAG_ACC] = sizeof(DemDiagAccBlock);

    BmDemScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    memcpy(sc->_sh[SH_PMAT].contents, pm_tab, sizeof(pm_tab));
    if (override_mean_vel != NULL) {
        // Store caller-provided global mean_vel in SH_DIAG_MEAN for HETERO
        float *mv_dst = (float *)sc->_sh[SH_DIAG_MEAN].contents;
        mv_dst[0] = override_mean_vel[0];
        mv_dst[1] = override_mean_vel[1];
        mv_dst[2] = override_mean_vel[2];
        mv_dst[3] = 0.0f;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);
    uint32_t vg[2] = {n_cells, n};
    uint32_t vg_n = n_cells > n ? n_cells : n;
    [enc setComputePipelineState:c->pso[K_VALIDATE_GRID]];
    [enc setBuffer:co_b offset:cell_offsets.off atIndex:0];
    [enc setBuffer:cp_b offset:cell_particles.off atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBytes:vg length:sizeof(vg) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(vg_n, DEM_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

    DemDiagP dp;
    memset(&dp, 0, sizeof dp);
    dp.g = make_grid_p(&params->grid, params->skin, n, 1u);
    dp.dt = params->dt;
    dp.vol = (float)vol;
    dp.n_materials = params->n_materials;
    dp.hist_slots = params->hist_slots;
    dp.has_mat_ids = mat_b != nil ? 1u : 0u;
    dp.has_hist_in = (hi_b != nil && params->hist_slots > 0u) ? 1u : 0u;
    dp.has_p_stress = ps_b != nil ? 1u : 0u;
    dp.has_p_coord = pc_b != nil ? 1u : 0u;
    dp.i_start = i_start;
    dp.i_end = i_end;
    dp.n_blocks = nblk;
    dp.write_diag = dg_b != nil ? 1u : 0u;
    dp.vol_xacc = double_to_xacc(vol);

    id<MTLBuffer> mv_buf = sc->_priv[SC_DIAG_MEANV];
    if (override_mean_vel == NULL) {
        [enc setComputePipelineState:c->pso[K_DIAG_MEAN_P1]];
        [enc setBuffer:vel_b offset:vel_mass.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_DIAG_MBLK] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(nblk, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_DIAG_MEAN_P2]];
        [enc setBuffer:sc->_priv[SC_DIAG_MBLK] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SH_DIAG_MEAN] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_DIAG_MEANV] offset:0 atIndex:2];
        [enc setBytes:&nblk length:sizeof(nblk) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
    } else {
        mv_buf = sc->_sh[SH_DIAG_MEAN];
    }

    [enc setComputePipelineState:c->pso[K_DIAG_ACCUM_P1]];
    [enc setBuffer:pos_b offset:pos_rad.off atIndex:0];
    [enc setBuffer:vel_b offset:vel_mass.off atIndex:1];
    [enc setBuffer:omg_b offset:omega.off atIndex:2];
    [enc setBuffer:(mat_b != nil ? mat_b : sc->_priv[SC_DUMMY])
            offset:(mat_b != nil ? mat_ids.off : 0u)
           atIndex:3];
    [enc setBuffer:co_b offset:cell_offsets.off atIndex:4];
    [enc setBuffer:cp_b offset:cell_particles.off atIndex:5];
    [enc setBuffer:(dp.has_hist_in ? hi_b : sc->_priv[SC_DUMMY])
            offset:(dp.has_hist_in ? hist_in.off : 0u)
           atIndex:6];
    [enc setBuffer:mv_buf offset:0 atIndex:7];
    [enc setBuffer:(ps_b != nil ? ps_b : sc->_priv[SC_DUMMY])
            offset:(ps_b != nil ? particle_stress_out.off : 0u)
           atIndex:8];
    [enc setBuffer:(pc_b != nil ? pc_b : sc->_priv[SC_DUMMY])
            offset:(pc_b != nil ? particle_coord_out.off : 0u)
           atIndex:9];
    [enc setBuffer:sc->_priv[SC_DIAG_ABLK] offset:0 atIndex:10];
    [enc setBuffer:sc->_sh[SH_PMAT] offset:0 atIndex:11];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:12];
    [enc setBytes:&dp length:sizeof(dp) atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(nblk, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

    uint32_t has_sum = sum_b != nil ? 1u : 0u;
    [enc setComputePipelineState:c->pso[K_DIAG_ACCUM_P2]];
    [enc setBuffer:sc->_priv[SC_DIAG_ABLK] offset:0 atIndex:0];
    [enc setBuffer:sc->_sh[SH_DIAG_MEAN] offset:0 atIndex:1];
    [enc setBuffer:sc->_sh[SH_DIAG_ACC] offset:0 atIndex:2];
    [enc setBuffer:(dg_b != nil ? dg_b : sc->_priv[SC_DUMMY])
            offset:(dg_b != nil ? diag_out.off : 0u)
           atIndex:3];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
    [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
            offset:(has_sum ? summary.off : 0u)
           atIndex:5];
    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
    [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_dem_diagnostics_f32_encode(
    bm_gpu_dem *ctx, void *cb, bm_dem_buf pos_rad, bm_dem_buf vel_mass,
    bm_dem_buf omega, bm_dem_buf mat_ids, bm_dem_buf cell_offsets,
    bm_dem_buf cell_particles, bm_dem_buf hist_in,
    bm_dem_buf particle_stress_out, bm_dem_buf particle_coord_out,
    bm_dem_buf diag_out, bm_dem_buf summary,
    const bm_dem_diagnostics_params *params)
{
    @autoreleasepool {
        if (params == NULL || diag_out.buf == NULL) return BM_ERR_ARG;
        return encode_diagnostics_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, pos_rad, vel_mass, omega,
            mat_ids, cell_offsets, cell_particles, hist_in, particle_stress_out,
            particle_coord_out, diag_out, summary, params, 0u, params->n, NULL,
            NULL);
    }
}

// ---------------------------------------------------------------------------
// Synchronous Execution Helpers & Whole-Machine BM_DEM_HETERO Implementations
// ---------------------------------------------------------------------------

static bm_status wait_cb_sc(id<MTLCommandBuffer> cb, BmDemScratch *sc,
                            int want_gpu_ns, double *gpu_ns_out)
{
    if (want_gpu_ns) {
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) return BM_ERR_GPU;
        if (gpu_ns_out != NULL) {
            double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1.0e9;
            *gpu_ns_out = dt > 0.0 ? dt : 0.0;
        }
        return BM_OK;
    }
    const uint64_t target = sc.doneSig;
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < target) {
        if (bm_cpu_now_ns() - t0 > DEM_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    if (cb.status == MTLCommandBufferStatusError) return BM_ERR_GPU;
    return BM_OK;
}

static inline int any_private_bufs(const bm_dem_buf *bufs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (bufs[i].buf != NULL &&
            is_private_buf((__bridge id<MTLBuffer>)bufs[i].buf)) {
            return 1;
        }
    }
    return 0;
}

static inline void *shared_ptr(bm_dem_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    if (mb.contents == NULL) return NULL;
    return (uint8_t *)mb.contents + b.off;
}

static void write_diag_buf_from_out(float *dst, const bm_dem_diagnostics_out *d,
                                    bm_status st)
{
    if (dst == NULL) return;
    for (int q = 0; q < 9; q++) {
        dst[q] = (float)d->stress[q];
        dst[9 + q] = (float)d->fabric[q];
    }
    dst[18] = (float)d->pressure;
    dst[19] = (float)d->coordination_number;
    dst[20] = (float)d->packing_fraction;
    dst[21] = (float)d->granular_temp;
    dst[22] = (float)d->kinetic_energy;
    dst[23] = (float)d->total_mass;
    dst[24] = (float)d->mean_vel[0];
    dst[25] = (float)d->mean_vel[1];
    dst[26] = (float)d->mean_vel[2];
    uint32_t clo = (uint32_t)(d->contact_count & 0xFFFFFFFFull);
    uint32_t chi = (uint32_t)(d->contact_count >> 32);
    memcpy(&dst[27], &clo, 4u);
    memcpy(&dst[28], &chi, 4u);
    dst[29] = st == BM_ERR_NONFINITE ? 1.0f : (st == BM_ERR_RANGE ? 2.0f : 0.0f);
    dst[30] = 0.0f;
    dst[31] = 0.0f;
}

// ---------------------------------------------------------------------------
// 1. Synchronous Broad-Phase (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

bm_status bm_gpu_dem_broadphase_f32(bm_gpu_dem *ctx, bm_dem_buf pos_rad,
                                    bm_dem_buf cell_offsets_out,
                                    bm_dem_buf cell_particles_out,
                                    bm_dem_buf pairs_out,
                                    bm_dem_buf pair_count_out,
                                    const bm_dem_broadphase_params *params,
                                    bm_dem_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_dem_broadphase_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_dem_buf active[5] = {pos_rad, cell_offsets_out, cell_particles_out,
                                pairs_out, pair_count_out};
        int has_priv = any_private_bufs(active, 5u);
        if ((ctx->mode == BM_DEM_CPU || ctx->mode == BM_DEM_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }

        const uint32_t n = params->n;
        const uint32_t n_cells =
            params->grid.nx * params->grid.ny * params->grid.nz;
        if (!check_range((__bridge id<MTLBuffer>)pos_rad.buf, pos_rad.off,
                         (size_t)n * 16u) ||
            !check_range((__bridge id<MTLBuffer>)cell_offsets_out.buf,
                         cell_offsets_out.off, (size_t)(n_cells + 1u) * 4u) ||
            !check_range((__bridge id<MTLBuffer>)cell_particles_out.buf,
                         cell_particles_out.off, (size_t)n * 4u)) {
            return BM_ERR_ARG;
        }
        if (params->max_pairs > 0u &&
            !check_range((__bridge id<MTLBuffer>)pairs_out.buf, pairs_out.off,
                         (size_t)params->max_pairs * 8u)) {
            return BM_ERR_ARG;
        }
        if (pair_count_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)pair_count_out.buf,
                         pair_count_out.off, 4u)) {
            return BM_ERR_ARG;
        }

        bm_dem_mode eff = ctx->mode;
        if (eff == BM_DEM_AUTO) {
            eff = (has_priv || n >= 16384u) ? BM_DEM_GPU : BM_DEM_CPU;
        }

        if (eff == BM_DEM_CPU) {
            return bm_cpu_dem_broadphase_f32(
                (const float *)shared_ptr(pos_rad),
                (uint32_t *)shared_ptr(cell_offsets_out),
                (uint32_t *)shared_ptr(cell_particles_out),
                (uint32_t *)shared_ptr(pairs_out),
                (uint32_t *)shared_ptr(pair_count_out), params, info);
        }

        if (eff == BM_DEM_HETERO) {
            uint64_t key =
                dem_shape_key(DOP_BROADPHASE, n, n_cells, params->max_pairs,
                              params->grid.periodic);
            int is_probe = 0;
            double frac =
                hetero_choose_frac(ctx, DOP_BROADPHASE, key, 0.80, &is_probe);
            uint32_t split = choose_aligned_split(n, frac, 32ull);
            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_dem_broadphase_f32(
                    (const float *)shared_ptr(pos_rad),
                    (uint32_t *)shared_ptr(cell_offsets_out),
                    (uint32_t *)shared_ptr(cell_particles_out),
                    (uint32_t *)shared_ptr(pairs_out),
                    (uint32_t *)shared_ptr(pair_count_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, DOP_BROADPHASE, key, 0u, n, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.80);
                }
                return st;
            }
            if (split > 0u && split < n) {
                // Phase 1: GPU builds cells & counts [0, split), CPU counts [split, n)
                uint64_t t_wall0 = bm_cpu_now_ns();
                id<MTLBuffer> pos_b = (__bridge id<MTLBuffer>)pos_rad.buf;
                id<MTLBuffer> co_b =
                    (__bridge id<MTLBuffer>)cell_offsets_out.buf;
                id<MTLBuffer> cp_b =
                    (__bridge id<MTLBuffer>)cell_particles_out.buf;
                id<MTLBuffer> pr_b = (__bridge id<MTLBuffer>)pairs_out.buf;
                dem_mtl_range outs[4] = {
                    {co_b, cell_offsets_out.off, (size_t)(n_cells + 1u) * 4u},
                    {cp_b, cell_particles_out.off, (size_t)n * 4u},
                    {pr_b, pairs_out.off, (size_t)params->max_pairs * 8u},
                    {(__bridge id<MTLBuffer>)pair_count_out.buf,
                     pair_count_out.off,
                     pair_count_out.buf != NULL ? 4u : 0u},
                };
                dem_mtl_range ins[1] = {{pos_b, pos_rad.off, (size_t)n * 16u}};
                if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

                dem_need need;
                memset(&need, 0, sizeof need);
                need.priv[SC_CELL_CNT] = (size_t)n_cells * 4u;
                need.priv[SC_CELL_CUR] = (size_t)n_cells * 4u;
                need.priv[SC_SORT_POS] = (size_t)n * 16u;
                need.priv[SC_DUMMY] = 64u;
                need.sh[SH_STAT] = 64u;
                need.sh[SH_PCID] = (size_t)n * 4u;
                need.sh[SH_DEG] = (size_t)n * 4u;
                need.sh[SH_PAIR_OFF] = (size_t)(n + 1u) * 4u;
                add_scan_need(&need, n_cells, 1u);

                BmDemScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
                if (sc == nil) return BM_ERR_METAL;
                if (!sc_prepare(sc, ctx->dev, &need)) {
                    [ctx->pool recycle:sc];
                    return BM_ERR_METAL;
                }
                const dem_gpu_cache *c = lazy_cache_get(ctx);
                DemGridP gp = make_grid_p(&params->grid, params->skin, n, 1u);

                // Step A: Build cells on GPU (deterministic CSR)
                id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
                if (cb1 == nil || enc1 == nil) {
                    [ctx->pool recycle:sc];
                    return BM_ERR_METAL;
                }
                enc_zero_u32(enc1, c, sc->_sh[SH_STAT], 0u, 8u);
                enc_build_cells(enc1, c, sc, pos_b, pos_rad.off,
                                sc->_sh[SH_PCID], co_b, cell_offsets_out.off,
                                cp_b, cell_particles_out.off, &gp);
                [enc1 setComputePipelineState:c->pso[K_BP_PACK_POS]];
                [enc1 setBuffer:pos_b offset:pos_rad.off atIndex:0];
                [enc1 setBuffer:cp_b offset:cell_particles_out.off atIndex:1];
                [enc1 setBuffer:sc->_priv[SC_SORT_POS] offset:0 atIndex:2];
                [enc1 setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
                [enc1 setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc1 dispatchThreadgroups:MTLSizeMake(div_up(n, DEM_TG), 1u, 1u)
                     threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
                [enc1 endEncoding];
                uint64_t sig1 = sc.doneSig + 1ull;
                sc.doneSig = sig1;
                [cb1 encodeSignalEvent:sc.doneEvent value:sig1];
                [cb1 commit];
                double g_ns1 = 0.0;
                st = wait_cb_sc(cb1, sc, info != NULL, &g_ns1);
                if (st != BM_OK) {
                    [ctx->pool recycle:sc];
                    return st;
                }
                DemStatHost *sh_st = (DemStatHost *)sc->_sh[SH_STAT].contents;
                if (sh_st->status_flags != 0u) {
                    bm_status es = flags_to_status(sh_st->status_flags);
                    [ctx->pool recycle:sc];
                    return es;
                }

                // Step B: Concurrent GPU [0, split) + CPU [split, n) pair counting
                id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                if (cb2 == nil || enc2 == nil) {
                    [ctx->pool recycle:sc];
                    return BM_ERR_METAL;
                }
                DemBpEmitP ep_g = {gp, 0u, split, params->max_pairs, 0u};
                [enc2 setComputePipelineState:c->pso[K_BP_COUNT_PAIRS]];
                [enc2 setBuffer:sc->_priv[SC_SORT_POS] offset:0 atIndex:0];
                [enc2 setBuffer:sc->_sh[SH_PCID] offset:0 atIndex:1];
                [enc2 setBuffer:co_b offset:cell_offsets_out.off atIndex:2];
                [enc2 setBuffer:cp_b offset:cell_particles_out.off atIndex:3];
                [enc2 setBuffer:sc->_sh[SH_DEG] offset:0 atIndex:4];
                [enc2 setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
                [enc2 setBytes:&ep_g length:sizeof(ep_g) atIndex:6];
                [enc2 dispatchThreadgroups:MTLSizeMake(div_up(n, DEM_TG), 1u, 1u)
                     threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
                [enc2 endEncoding];
                uint64_t sig2 = sc.doneSig + 1ull;
                sc.doneSig = sig2;
                [cb2 encodeSignalEvent:sc.doneEvent value:sig2];
                uint64_t tg0 = bm_cpu_now_ns();
                [cb2 commit];

                uint64_t tc0 = bm_cpu_now_ns();
                bm_dem_cpu_bp_count_range(
                    (const float *)shared_ptr(pos_rad),
                    (const uint32_t *)sc->_sh[SH_PCID].contents,
                    (const uint32_t *)shared_ptr(cell_offsets_out),
                    (const uint32_t *)shared_ptr(cell_particles_out),
                    (uint32_t *)sc->_sh[SH_DEG].contents, params, split, n,
                    params->threads);
                uint64_t tc1 = bm_cpu_now_ns();

                double g_ns2 = 0.0;
                st = wait_cb_sc(cb2, sc, info != NULL, &g_ns2);
                uint64_t tg1 = bm_cpu_now_ns();
                if (st != BM_OK) {
                    [ctx->pool recycle:sc];
                    return st;
                }

                uint32_t *deg = (uint32_t *)sc->_sh[SH_DEG].contents;
                uint32_t *poff = (uint32_t *)sc->_sh[SH_PAIR_OFF].contents;
                uint64_t total_pairs = 0ull;
                for (uint32_t i = 0u; i < n; i++) {
                    poff[i] = (uint32_t)total_pairs;
                    total_pairs += (uint64_t)deg[i];
                }
                poff[n] = (uint32_t)total_pairs;
                if (total_pairs > (uint64_t)UINT32_MAX ||
                    total_pairs > (uint64_t)params->max_pairs) {
                    if (pair_count_out.buf != NULL) {
                        *(uint32_t *)shared_ptr(pair_count_out) =
                            total_pairs > (uint64_t)UINT32_MAX
                                ? UINT32_MAX
                                : (uint32_t)total_pairs;
                    }
                    [ctx->pool recycle:sc];
                    return BM_ERR_RANGE;
                }

                // Step C: Find 128B cache-line-disjoint pair split (poff[s2] % 16 == 0)
                uint32_t split2 = 0u;
                if (total_pairs > 0ull) {
                    for (uint32_t rad = 0u; rad < n; rad++) {
                        if (split + rad < n &&
                            (poff[split + rad] & 15u) == 0u &&
                            poff[split + rad] > 0u &&
                            poff[split + rad] < total_pairs) {
                            split2 = split + rad;
                            break;
                        }
                        if (rad > 0u && rad < split &&
                            (poff[split - rad] & 15u) == 0u &&
                            poff[split - rad] > 0u &&
                            poff[split - rad] < total_pairs) {
                            split2 = split - rad;
                            break;
                        }
                    }
                }

                uint64_t tc2 = 0ull, tc3 = 0ull, tg2 = 0ull, tg3 = 0ull;
                double g_ns3 = 0.0;
                uint32_t g_emit_end = split2 > 0u ? split2 : n;
                if (total_pairs > 0ull) {
                    id<MTLCommandBuffer> cb3 = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc3 =
                        [cb3 computeCommandEncoder];
                    if (cb3 == nil || enc3 == nil) {
                        [ctx->pool recycle:sc];
                        return BM_ERR_METAL;
                    }
                    DemBpEmitP ep_e = {gp, 0u, g_emit_end, params->max_pairs,
                                       0u};
                    [enc3 setComputePipelineState:c->pso[K_BP_EMIT_PAIRS]];
                    [enc3 setBuffer:sc->_priv[SC_SORT_POS] offset:0 atIndex:0];
                    [enc3 setBuffer:sc->_sh[SH_PCID] offset:0 atIndex:1];
                    [enc3 setBuffer:co_b offset:cell_offsets_out.off atIndex:2];
                    [enc3 setBuffer:cp_b
                             offset:cell_particles_out.off
                            atIndex:3];
                    [enc3 setBuffer:sc->_sh[SH_PAIR_OFF] offset:0 atIndex:4];
                    [enc3 setBuffer:pr_b offset:pairs_out.off atIndex:5];
                    [enc3 setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
                    [enc3 setBytes:&ep_e length:sizeof(ep_e) atIndex:7];
                    [enc3 dispatchThreadgroups:MTLSizeMake(div_up(n, DEM_TG),
                                                           1u, 1u)
                         threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
                    [enc3 endEncoding];
                    uint64_t sig3 = sc.doneSig + 1ull;
                    sc.doneSig = sig3;
                    [cb3 encodeSignalEvent:sc.doneEvent value:sig3];
                    tg2 = bm_cpu_now_ns();
                    [cb3 commit];

                    bm_status cst3 = BM_OK;
                    if (g_emit_end < n) {
                        tc2 = bm_cpu_now_ns();
                        cst3 = bm_dem_cpu_bp_emit_range(
                            (const float *)shared_ptr(pos_rad),
                            (const uint32_t *)sc->_sh[SH_PCID].contents,
                            (const uint32_t *)shared_ptr(cell_offsets_out),
                            (const uint32_t *)shared_ptr(cell_particles_out),
                            poff, (uint32_t *)shared_ptr(pairs_out), params,
                            g_emit_end, n, params->threads);
                        tc3 = bm_cpu_now_ns();
                    }
                    st = wait_cb_sc(cb3, sc, info != NULL, &g_ns3);
                    tg3 = bm_cpu_now_ns();
                    if (st != BM_OK) {
                        [ctx->pool recycle:sc];
                        return st;
                    }
                    if (cst3 != BM_OK) {
                        [ctx->pool recycle:sc];
                        return cst3;
                    }
                }

                if (pair_count_out.buf != NULL) {
                    *(uint32_t *)shared_ptr(pair_count_out) =
                        (uint32_t)total_pairs;
                }
                uint64_t t_wall1 = bm_cpu_now_ns();
                [ctx->pool recycle:sc];
                hetero_record(ctx, DOP_BROADPHASE, key, split, n - split,
                              (double)((tg1 - tg0) + (tg3 - tg2)),
                              (double)((tc1 - tc0) + (tc3 - tc2)),
                              (double)(t_wall1 - t_wall0), 0.80);
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = n - split;
                    info->pair_count = (uint32_t)total_pairs;
                    info->gpu_ns = g_ns1 + g_ns2 + g_ns3;
                }
                return BM_OK;
            }
            // Fall through to GPU-only and record alone telemetry
        }

        // Pure GPU path (also used by AUTO and HETERO fallback / call-32 probe)
        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmDemScratch *sc = nil;
        bm_dem_buf no_sum = {NULL, 0u};
        st = encode_broadphase_internal(ctx, cb, pos_rad, cell_offsets_out,
                                        cell_particles_out, pairs_out,
                                        pair_count_out, no_sum, params, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        DemStatHost stat = *(const DemStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        bm_status res_st = flags_to_status(stat.status_flags);
        if (res_st != BM_OK) return res_st;
        if (eff == BM_DEM_HETERO) {
            uint64_t key =
                dem_shape_key(DOP_BROADPHASE, n, n_cells, params->max_pairs,
                              params->grid.periodic);
            hetero_record(ctx, DOP_BROADPHASE, key, n, 0u, (double)(tw1 - tw0),
                          0.0, (double)(tw1 - tw0), 0.80);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->pair_count = stat.exact_count;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// 2. Synchronous Forces & Torques (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

bm_status bm_gpu_dem_forces_f32(bm_gpu_dem *ctx, bm_dem_buf pos_rad,
                                bm_dem_buf vel_mass, bm_dem_buf omega,
                                bm_dem_buf mat_ids, bm_dem_buf cell_offsets,
                                bm_dem_buf cell_particles, bm_dem_buf hist_in,
                                bm_dem_buf force_out, bm_dem_buf torque_out,
                                bm_dem_buf hist_out,
                                const bm_dem_forces_params *params,
                                bm_dem_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_dem_forces_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_dem_buf active[10] = {pos_rad,        vel_mass,   omega,
                                 mat_ids,        cell_offsets, cell_particles,
                                 hist_in,        force_out,  torque_out,
                                 hist_out};
        int has_priv = any_private_bufs(active, 10u);
        if ((ctx->mode == BM_DEM_CPU || ctx->mode == BM_DEM_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }

        const uint32_t n = params->n;
        const uint32_t n_cells =
            params->grid.nx * params->grid.ny * params->grid.nz;
        const size_t f4_len = (size_t)n * 16u;
        const size_t h_len =
            params->hist_slots > 0u ? (size_t)n * params->hist_slots * 16u : 0u;
        if (!check_range((__bridge id<MTLBuffer>)pos_rad.buf, pos_rad.off,
                         f4_len) ||
            !check_range((__bridge id<MTLBuffer>)vel_mass.buf, vel_mass.off,
                         f4_len) ||
            !check_range((__bridge id<MTLBuffer>)omega.buf, omega.off, f4_len) ||
            !check_range((__bridge id<MTLBuffer>)cell_offsets.buf,
                         cell_offsets.off, (size_t)(n_cells + 1u) * 4u) ||
            !check_range((__bridge id<MTLBuffer>)cell_particles.buf,
                         cell_particles.off, (size_t)n * 4u) ||
            !check_range((__bridge id<MTLBuffer>)force_out.buf, force_out.off,
                         f4_len) ||
            !check_range((__bridge id<MTLBuffer>)torque_out.buf, torque_out.off,
                         f4_len)) {
            return BM_ERR_ARG;
        }
        if (mat_ids.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)mat_ids.buf, mat_ids.off,
                         (size_t)n * 4u)) {
            return BM_ERR_ARG;
        }
        if (hist_in.buf != NULL && h_len > 0u &&
            !check_range((__bridge id<MTLBuffer>)hist_in.buf, hist_in.off,
                         h_len)) {
            return BM_ERR_ARG;
        }
        if (hist_out.buf != NULL && h_len > 0u &&
            !check_range((__bridge id<MTLBuffer>)hist_out.buf, hist_out.off,
                         h_len)) {
            return BM_ERR_ARG;
        }

        bm_dem_mode eff = ctx->mode;
        if (eff == BM_DEM_AUTO) {
            if (has_priv) eff = BM_DEM_GPU;
            else if (n >= 32768u) eff = BM_DEM_HETERO;
            else if (n >= 4096u) eff = BM_DEM_GPU;
            else eff = BM_DEM_CPU;
        }

        if (eff == BM_DEM_CPU) {
            return bm_cpu_dem_forces_f32(
                (const float *)shared_ptr(pos_rad),
                (const float *)shared_ptr(vel_mass),
                (const float *)shared_ptr(omega),
                (const uint32_t *)shared_ptr(mat_ids),
                (const uint32_t *)shared_ptr(cell_offsets),
                (const uint32_t *)shared_ptr(cell_particles),
                (const bm_dem_contact_slot *)shared_ptr(hist_in),
                (float *)shared_ptr(force_out), (float *)shared_ptr(torque_out),
                (bm_dem_contact_slot *)shared_ptr(hist_out), params, info);
        }

        uint64_t key = dem_shape_key(
            DOP_FORCES, n, ((uint64_t)n_cells << 16) | params->n_walls,
            ((uint64_t)params->hist_slots << 16) | params->n_materials,
            ((uint64_t)params->grid.periodic << 8) |
                (hist_out.buf != NULL ? 1ull : 0ull));

        if (eff == BM_DEM_HETERO) {
            int is_probe = 0;
            double frac =
                hetero_choose_frac(ctx, DOP_FORCES, key, 0.85, &is_probe);
            // Output buffers: force_out (16B/item), torque_out (16B/item),
            // optional hist_out (hist_slots * 16B/item). Step = 8 items = 128B!
            uint64_t step = 8ull;
            if (hist_out.buf != NULL && params->hist_slots > 0u) {
                step = lcm_u64(
                    step, cacheline_step_u64((uint64_t)params->hist_slots * 16ull));
            }
            uint32_t split = choose_aligned_split(n, frac, step);

            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_dem_forces_f32(
                    (const float *)shared_ptr(pos_rad),
                    (const float *)shared_ptr(vel_mass),
                    (const float *)shared_ptr(omega),
                    (const uint32_t *)shared_ptr(mat_ids),
                    (const uint32_t *)shared_ptr(cell_offsets),
                    (const uint32_t *)shared_ptr(cell_particles),
                    (const bm_dem_contact_slot *)shared_ptr(hist_in),
                    (float *)shared_ptr(force_out),
                    (float *)shared_ptr(torque_out),
                    (bm_dem_contact_slot *)shared_ptr(hist_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, DOP_FORCES, key, 0u, n, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }

            if (split > 0u && split < n) {
                DemPairMat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
                st = bm_dem_build_pair_table(params->materials,
                                             params->n_materials, pm_tab);
                if (st != BM_OK) return st;

                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmDemScratch *sc = nil;
                bm_dem_buf no_sum = {NULL, 0u};
                st = encode_forces_internal(
                    ctx, cb, pos_rad, vel_mass, omega, mat_ids, cell_offsets,
                    cell_particles, hist_in, force_out, torque_out, hist_out,
                    no_sum, params, 0u, split, info != NULL, &sc);
                if (st != BM_OK) return st;
                uint64_t tg0 = bm_cpu_now_ns();
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                uint64_t cpu_contacts = 0ull;
                double cpu_ssq = 0.0, cpu_peak = 0.0;
                bm_status cst = bm_dem_cpu_forces_range(
                    (const float *)shared_ptr(pos_rad),
                    (const float *)shared_ptr(vel_mass),
                    (const float *)shared_ptr(omega),
                    (const uint32_t *)shared_ptr(mat_ids),
                    (const uint32_t *)shared_ptr(cell_offsets),
                    (const uint32_t *)shared_ptr(cell_particles),
                    (const bm_dem_contact_slot *)shared_ptr(hist_in),
                    (float *)shared_ptr(force_out),
                    (float *)shared_ptr(torque_out),
                    (bm_dem_contact_slot *)shared_ptr(hist_out), params, pm_tab,
                    split, n, params->threads, 1, info != NULL, &cpu_contacts,
                    &cpu_ssq, &cpu_peak);
                uint64_t tc1 = bm_cpu_now_ns();

                int gpu_early = (sc.doneEvent.signaledValue >= sc.doneSig);
                int want_ts = (info != NULL || is_probe != 0);
                double gpu_ns = 0.0;
                bm_status w_st = wait_cb_sc(cb, sc, want_ts, &gpu_ns);
                uint64_t tg1 = bm_cpu_now_ns();
                DemStatHost stat =
                    *(const DemStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (w_st != BM_OK) return w_st;
                bm_status gst = flags_to_status(stat.status_flags);
                bm_status mst = merge_err(gst, cst);
                if (mst != BM_OK) return mst;

                double c_dur = (double)(tc1 - tc0);
                double g_dur = (want_ts && gpu_ns > 0.0)
                                   ? (gpu_ns + 40000.0)
                                   : (gpu_early ? (0.72 * c_dur)
                                                : (double)(tg1 - tg0));
                hetero_record(ctx, DOP_FORCES, key, split, n - split, g_dur,
                              c_dur, (double)(tg1 - tw0), 0.85);
                if (info != NULL) {
                    double g_ssq = (double)stat.ssq.sc * (double)stat.ssq.sc *
                                   (double)stat.ssq.ss;
                    double pk = (double)stat.peak > cpu_peak ? (double)stat.peak
                                                             : cpu_peak;
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = n - split;
                    info->contact_count =
                        (uint32_t)(((uint64_t)stat.exact_count + cpu_contacts) /
                                   2ull);
                    info->output_rms = sqrt((g_ssq + cpu_ssq) / (double)n);
                    info->output_peak = pk;
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        // Pure GPU path
        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmDemScratch *sc = nil;
        bm_dem_buf no_sum = {NULL, 0u};
        st = encode_forces_internal(
            ctx, cb, pos_rad, vel_mass, omega, mat_ids, cell_offsets,
            cell_particles, hist_in, force_out, torque_out, hist_out, no_sum,
            params, 0u, n, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        DemStatHost stat = *(const DemStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        bm_status res_st = flags_to_status(stat.status_flags);
        if (res_st != BM_OK) return res_st;
        if (eff == BM_DEM_HETERO) {
            hetero_record(ctx, DOP_FORCES, key, n, 0u, (double)(tw1 - tw0), 0.0,
                          (double)(tw1 - tw0), 0.72);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->contact_count = stat.exact_count;
            info->output_rms =
                (double)stat.ssq.sc * sqrt((double)stat.ssq.ss / (double)n);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// 3. Synchronous Multi-Substep Velocity-Verlet (Single & Batched Ensembles)
// ---------------------------------------------------------------------------

bm_status bm_gpu_dem_step_f32(bm_gpu_dem *ctx, bm_dem_buf pos_rad_in,
                              bm_dem_buf vel_mass_in, bm_dem_buf omega_in,
                              bm_dem_buf mat_ids, bm_dem_buf hist_in,
                              bm_dem_buf pos_rad_out, bm_dem_buf vel_mass_out,
                              bm_dem_buf omega_out, bm_dem_buf hist_out,
                              const bm_dem_step_params *params,
                              bm_dem_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_dem_step_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_dem_buf active[9] = {pos_rad_in,   vel_mass_in,  omega_in,
                                mat_ids,      hist_in,      pos_rad_out,
                                vel_mass_out, omega_out,    hist_out};
        int has_priv = any_private_bufs(active, 9u);
        if ((ctx->mode == BM_DEM_CPU || ctx->mode == BM_DEM_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }

        const uint32_t n = params->n;
        const uint32_t batch = params->batch == 0u ? 1u : params->batch;
        const uint32_t hs = params->hist_slots;
        const size_t total_n = (size_t)n * batch;
        const size_t f4_len = total_n * 16u;
        const size_t h_len = hs > 0u ? total_n * hs * 16u : 0u;
        if (!check_range((__bridge id<MTLBuffer>)pos_rad_in.buf, pos_rad_in.off,
                         f4_len) ||
            !check_range((__bridge id<MTLBuffer>)vel_mass_in.buf,
                         vel_mass_in.off, f4_len) ||
            !check_range((__bridge id<MTLBuffer>)omega_in.buf, omega_in.off,
                         f4_len) ||
            !check_range((__bridge id<MTLBuffer>)pos_rad_out.buf,
                         pos_rad_out.off, f4_len) ||
            !check_range((__bridge id<MTLBuffer>)vel_mass_out.buf,
                         vel_mass_out.off, f4_len) ||
            !check_range((__bridge id<MTLBuffer>)omega_out.buf, omega_out.off,
                         f4_len)) {
            return BM_ERR_ARG;
        }
        if (mat_ids.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)mat_ids.buf, mat_ids.off,
                         total_n * 4u)) {
            return BM_ERR_ARG;
        }
        if (hist_in.buf != NULL && h_len > 0u &&
            !check_range((__bridge id<MTLBuffer>)hist_in.buf, hist_in.off,
                         h_len)) {
            return BM_ERR_ARG;
        }
        if (hist_out.buf != NULL && h_len > 0u &&
            !check_range((__bridge id<MTLBuffer>)hist_out.buf, hist_out.off,
                         h_len)) {
            return BM_ERR_ARG;
        }

        bm_dem_mode eff = ctx->mode;
        if (eff == BM_DEM_AUTO) {
            if (has_priv) eff = BM_DEM_GPU;
            else if (batch > 1u && total_n >= 32768u) eff = BM_DEM_HETERO;
            else if (total_n >= 4096u) eff = BM_DEM_GPU;
            else eff = BM_DEM_CPU;
        }

        if (eff == BM_DEM_CPU) {
            return bm_cpu_dem_step_f32(
                (const float *)shared_ptr(pos_rad_in),
                (const float *)shared_ptr(vel_mass_in),
                (const float *)shared_ptr(omega_in),
                (const uint32_t *)shared_ptr(mat_ids),
                (const bm_dem_contact_slot *)shared_ptr(hist_in),
                (float *)shared_ptr(pos_rad_out),
                (float *)shared_ptr(vel_mass_out),
                (float *)shared_ptr(omega_out),
                (bm_dem_contact_slot *)shared_ptr(hist_out), params, info);
        }

        uint64_t key = dem_shape_key(
            DOP_STEP, ((uint64_t)n << 16) | batch,
            ((uint64_t)params->n_substeps << 16) | params->n_walls,
            ((uint64_t)hs << 16) | params->n_materials,
            ((uint64_t)params->grid.periodic << 8) | params->flags);

        if (eff == BM_DEM_HETERO && batch > 1u) {
            int is_probe = 0;
            double frac =
                hetero_choose_frac(ctx, DOP_STEP, key, 0.78, &is_probe);
            uint64_t step = cacheline_step_u64((uint64_t)n * 16ull);
            if (hist_out.buf != NULL && hs > 0u) {
                step = lcm_u64(
                    step, cacheline_step_u64((uint64_t)n * hs * 16ull));
            }
            uint32_t split_b = choose_aligned_split(batch, frac, step);

            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_dem_step_f32(
                    (const float *)shared_ptr(pos_rad_in),
                    (const float *)shared_ptr(vel_mass_in),
                    (const float *)shared_ptr(omega_in),
                    (const uint32_t *)shared_ptr(mat_ids),
                    (const bm_dem_contact_slot *)shared_ptr(hist_in),
                    (float *)shared_ptr(pos_rad_out),
                    (float *)shared_ptr(vel_mass_out),
                    (float *)shared_ptr(omega_out),
                    (bm_dem_contact_slot *)shared_ptr(hist_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, DOP_STEP, key, 0u, batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.78);
                }
                return st;
            }

            if (split_b > 0u && split_b < batch) {
                DemPairMat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
                st = bm_dem_build_pair_table(params->materials,
                                             params->n_materials, pm_tab);
                if (st != BM_OK) return st;

                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmDemScratch *sc = nil;
                bm_dem_buf no_sum = {NULL, 0u};
                st = encode_step_internal(
                    ctx, cb, pos_rad_in, vel_mass_in, omega_in, mat_ids,
                    hist_in, pos_rad_out, vel_mass_out, omega_out, hist_out,
                    no_sum, params, split_b, info != NULL, &sc);
                if (st != BM_OK) return st;
                uint64_t tg0 = bm_cpu_now_ns();
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_dem_cpu_step_batch_range(
                    (const float *)shared_ptr(pos_rad_in),
                    (const float *)shared_ptr(vel_mass_in),
                    (const float *)shared_ptr(omega_in),
                    (const uint32_t *)shared_ptr(mat_ids),
                    (const bm_dem_contact_slot *)shared_ptr(hist_in),
                    (float *)shared_ptr(pos_rad_out),
                    (float *)shared_ptr(vel_mass_out),
                    (float *)shared_ptr(omega_out),
                    (bm_dem_contact_slot *)shared_ptr(hist_out), params, pm_tab,
                    split_b, batch, params->threads);
                uint64_t tc1 = bm_cpu_now_ns();

                int gpu_early = (sc.doneEvent.signaledValue >= sc.doneSig);
                int want_ts = (info != NULL || is_probe != 0);
                double gpu_ns = 0.0;
                bm_status w_st = wait_cb_sc(cb, sc, want_ts, &gpu_ns);
                uint64_t tg1 = bm_cpu_now_ns();
                DemStatHost stat =
                    *(const DemStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (w_st != BM_OK) return w_st;
                bm_status gst = flags_to_status(stat.status_flags);
                bm_status mst = merge_err(gst, cst);
                if (mst != BM_OK) return mst;

                double c_dur = (double)(tc1 - tc0);
                double g_dur = (want_ts && gpu_ns > 0.0)
                                   ? (gpu_ns + 40000.0)
                                   : (gpu_early ? (0.72 * c_dur)
                                                : (double)(tg1 - tg0));
                hetero_record(ctx, DOP_STEP, key, split_b, batch - split_b,
                              g_dur, c_dur, (double)(tg1 - tw0), 0.78);
                if (info != NULL) {
                    const float *vo = (const float *)shared_ptr(vel_mass_out);
                    double c_ssq = 0.0, c_pk = 0.0;
                    for (size_t i = (size_t)split_b * n; i < total_n; i++) {
                        const float *v = &vo[i * 4u];
                        double v2 = (double)v[0] * v[0] + (double)v[1] * v[1] +
                                    (double)v[2] * v[2];
                        c_ssq += v2;
                        double vm = sqrt(v2);
                        if (vm > c_pk) c_pk = vm;
                    }
                    double g_ssq = (double)stat.ssq.sc * (double)stat.ssq.sc *
                                   (double)stat.ssq.ss;
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split_b * n;
                    info->cpu_items = (batch - split_b) * n;
                    info->output_rms = sqrt((g_ssq + c_ssq) / (double)total_n);
                    info->output_peak =
                        (double)stat.peak > c_pk ? (double)stat.peak : c_pk;
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        // Pure GPU single-CB path (all B ensembles & K substeps in ONE CB)
        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmDemScratch *sc = nil;
        bm_dem_buf no_sum = {NULL, 0u};
        st = encode_step_internal(ctx, cb, pos_rad_in, vel_mass_in, omega_in,
                                  mat_ids, hist_in, pos_rad_out, vel_mass_out,
                                  omega_out, hist_out, no_sum, params, batch,
                                  info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        DemStatHost stat = *(const DemStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        bm_status res_st = flags_to_status(stat.status_flags);
        if (res_st != BM_OK) return res_st;
        if (eff == BM_DEM_HETERO) {
            hetero_record(ctx, DOP_STEP, key, batch, 0u, (double)(tw1 - tw0),
                          0.0, (double)(tw1 - tw0), 0.78);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)total_n;
            info->output_rms = (double)stat.ssq.sc *
                               sqrt((double)stat.ssq.ss / (double)total_n);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// 4. Synchronous Multi-Sphere Rigid Clump Step (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

bm_status bm_gpu_dem_clump_step_f32(
    bm_gpu_dem *ctx, bm_dem_buf c_pos_in, bm_dem_buf c_quat_in,
    bm_dem_buf c_vel_in, bm_dem_buf c_omg_in, bm_dem_buf c_inertia,
    bm_dem_buf local_spheres, bm_dem_buf c_mat_ids, bm_dem_buf hist_in,
    bm_dem_buf c_pos_out, bm_dem_buf c_quat_out, bm_dem_buf c_vel_out,
    bm_dem_buf c_omg_out, bm_dem_buf hist_out,
    const bm_dem_clump_step_params *params, bm_dem_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_dem_clump_step_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_dem_buf active[13] = {c_pos_in,     c_quat_in,  c_vel_in,
                                 c_omg_in,     c_inertia,  local_spheres,
                                 c_mat_ids,    hist_in,    c_pos_out,
                                 c_quat_out,   c_vel_out,  c_omg_out,
                                 hist_out};
        int has_priv = any_private_bufs(active, 13u);
        if ((ctx->mode == BM_DEM_CPU || ctx->mode == BM_DEM_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }

        const uint32_t nc = params->n_clumps;
        const uint32_t sc_cnt = params->spheres_per_clump;
        const uint32_t ns = nc * sc_cnt;
        const uint32_t batch = params->batch == 0u ? 1u : params->batch;
        const uint32_t hs = params->hist_slots;
        const size_t total_c = (size_t)nc * batch;
        const size_t total_s = (size_t)ns * batch;
        const size_t c4_len = total_c * 16u;
        const size_t s4_len = total_s * 16u;
        const size_t h_len = hs > 0u ? total_s * hs * 16u : 0u;
        if (!check_range((__bridge id<MTLBuffer>)c_pos_in.buf, c_pos_in.off,
                         c4_len) ||
            !check_range((__bridge id<MTLBuffer>)c_quat_in.buf, c_quat_in.off,
                         c4_len) ||
            !check_range((__bridge id<MTLBuffer>)c_vel_in.buf, c_vel_in.off,
                         c4_len) ||
            !check_range((__bridge id<MTLBuffer>)c_omg_in.buf, c_omg_in.off,
                         c4_len) ||
            !check_range((__bridge id<MTLBuffer>)c_inertia.buf, c_inertia.off,
                         c4_len) ||
            !check_range((__bridge id<MTLBuffer>)local_spheres.buf,
                         local_spheres.off, s4_len) ||
            !check_range((__bridge id<MTLBuffer>)c_pos_out.buf, c_pos_out.off,
                         c4_len) ||
            !check_range((__bridge id<MTLBuffer>)c_quat_out.buf, c_quat_out.off,
                         c4_len) ||
            !check_range((__bridge id<MTLBuffer>)c_vel_out.buf, c_vel_out.off,
                         c4_len) ||
            !check_range((__bridge id<MTLBuffer>)c_omg_out.buf, c_omg_out.off,
                         c4_len)) {
            return BM_ERR_ARG;
        }
        if (c_mat_ids.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)c_mat_ids.buf, c_mat_ids.off,
                         total_c * 4u)) {
            return BM_ERR_ARG;
        }
        if (hist_in.buf != NULL && h_len > 0u &&
            !check_range((__bridge id<MTLBuffer>)hist_in.buf, hist_in.off,
                         h_len)) {
            return BM_ERR_ARG;
        }
        if (hist_out.buf != NULL && h_len > 0u &&
            !check_range((__bridge id<MTLBuffer>)hist_out.buf, hist_out.off,
                         h_len)) {
            return BM_ERR_ARG;
        }

        bm_dem_mode eff = ctx->mode;
        if (eff == BM_DEM_AUTO) {
            if (has_priv) eff = BM_DEM_GPU;
            else if (batch > 1u && total_s >= 32768u) eff = BM_DEM_HETERO;
            else if (total_s >= 2048u) eff = BM_DEM_GPU;
            else eff = BM_DEM_CPU;
        }

        if (eff == BM_DEM_CPU) {
            return bm_cpu_dem_clump_step_f32(
                (const float *)shared_ptr(c_pos_in),
                (const float *)shared_ptr(c_quat_in),
                (const float *)shared_ptr(c_vel_in),
                (const float *)shared_ptr(c_omg_in),
                (const float *)shared_ptr(c_inertia),
                (const float *)shared_ptr(local_spheres),
                (const uint32_t *)shared_ptr(c_mat_ids),
                (const bm_dem_contact_slot *)shared_ptr(hist_in),
                (float *)shared_ptr(c_pos_out),
                (float *)shared_ptr(c_quat_out), (float *)shared_ptr(c_vel_out),
                (float *)shared_ptr(c_omg_out),
                (bm_dem_contact_slot *)shared_ptr(hist_out), params, info);
        }

        uint64_t key = dem_shape_key(
            DOP_CLUMP, ((uint64_t)nc << 16) | batch,
            ((uint64_t)sc_cnt << 16) | params->n_substeps,
            ((uint64_t)hs << 16) | params->n_walls,
            ((uint64_t)params->grid.periodic << 8) | params->flags);

        if (eff == BM_DEM_HETERO && batch > 1u) {
            int is_probe = 0;
            double frac =
                hetero_choose_frac(ctx, DOP_CLUMP, key, 0.78, &is_probe);
            uint64_t step = cacheline_step_u64((uint64_t)nc * 16ull);
            if (hist_out.buf != NULL && hs > 0u) {
                step = lcm_u64(
                    step, cacheline_step_u64((uint64_t)ns * hs * 16ull));
            }
            uint32_t split_b = choose_aligned_split(batch, frac, step);

            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                st = bm_cpu_dem_clump_step_f32(
                    (const float *)shared_ptr(c_pos_in),
                    (const float *)shared_ptr(c_quat_in),
                    (const float *)shared_ptr(c_vel_in),
                    (const float *)shared_ptr(c_omg_in),
                    (const float *)shared_ptr(c_inertia),
                    (const float *)shared_ptr(local_spheres),
                    (const uint32_t *)shared_ptr(c_mat_ids),
                    (const bm_dem_contact_slot *)shared_ptr(hist_in),
                    (float *)shared_ptr(c_pos_out),
                    (float *)shared_ptr(c_quat_out),
                    (float *)shared_ptr(c_vel_out),
                    (float *)shared_ptr(c_omg_out),
                    (bm_dem_contact_slot *)shared_ptr(hist_out), params, info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, DOP_CLUMP, key, 0u, batch, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.78);
                }
                return st;
            }

            if (split_b > 0u && split_b < batch) {
                DemPairMat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
                st = bm_dem_build_pair_table(params->materials,
                                             params->n_materials, pm_tab);
                if (st != BM_OK) return st;

                uint64_t tw0 = bm_cpu_now_ns();
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmDemScratch *sc = nil;
                bm_dem_buf no_sum = {NULL, 0u};
                st = encode_clump_step_internal(
                    ctx, cb, c_pos_in, c_quat_in, c_vel_in, c_omg_in, c_inertia,
                    local_spheres, c_mat_ids, hist_in, c_pos_out, c_quat_out,
                    c_vel_out, c_omg_out, hist_out, no_sum, params, split_b,
                    info != NULL, &sc);
                if (st != BM_OK) return st;
                uint64_t tg0 = bm_cpu_now_ns();
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                bm_status cst = bm_dem_cpu_clump_step_batch_range(
                    (const float *)shared_ptr(c_pos_in),
                    (const float *)shared_ptr(c_quat_in),
                    (const float *)shared_ptr(c_vel_in),
                    (const float *)shared_ptr(c_omg_in),
                    (const float *)shared_ptr(c_inertia),
                    (const float *)shared_ptr(local_spheres),
                    (const uint32_t *)shared_ptr(c_mat_ids),
                    (const bm_dem_contact_slot *)shared_ptr(hist_in),
                    (float *)shared_ptr(c_pos_out),
                    (float *)shared_ptr(c_quat_out),
                    (float *)shared_ptr(c_vel_out),
                    (float *)shared_ptr(c_omg_out),
                    (bm_dem_contact_slot *)shared_ptr(hist_out), params, pm_tab,
                    split_b, batch, params->threads);
                uint64_t tc1 = bm_cpu_now_ns();

                int gpu_early = (sc.doneEvent.signaledValue >= sc.doneSig);
                int want_ts = (info != NULL || is_probe != 0);
                double gpu_ns = 0.0;
                bm_status w_st = wait_cb_sc(cb, sc, want_ts, &gpu_ns);
                uint64_t tg1 = bm_cpu_now_ns();
                DemStatHost stat =
                    *(const DemStatHost *)sc->_sh[SH_STAT].contents;
                [ctx->pool recycle:sc];
                if (w_st != BM_OK) return w_st;
                bm_status gst = flags_to_status(stat.status_flags);
                bm_status mst = merge_err(gst, cst);
                if (mst != BM_OK) return mst;

                double c_dur = (double)(tc1 - tc0);
                double g_dur = (want_ts && gpu_ns > 0.0)
                                   ? (gpu_ns + 40000.0)
                                   : (gpu_early ? (0.72 * c_dur)
                                                : (double)(tg1 - tg0));
                hetero_record(ctx, DOP_CLUMP, key, split_b, batch - split_b,
                              g_dur, c_dur, (double)(tg1 - tw0), 0.78);
                if (info != NULL) {
                    const float *vo = (const float *)shared_ptr(c_vel_out);
                    double c_ssq = 0.0, c_pk = 0.0;
                    for (size_t i = (size_t)split_b * nc; i < total_c; i++) {
                        const float *v = &vo[i * 4u];
                        double v2 = (double)v[0] * v[0] + (double)v[1] * v[1] +
                                    (double)v[2] * v[2];
                        c_ssq += v2;
                        double vm = sqrt(v2);
                        if (vm > c_pk) c_pk = vm;
                    }
                    double g_ssq = (double)stat.ssq.sc * (double)stat.ssq.sc *
                                   (double)stat.ssq.ss;
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split_b * nc;
                    info->cpu_items = (batch - split_b) * nc;
                    info->output_rms = sqrt((g_ssq + c_ssq) / (double)total_c);
                    info->output_peak =
                        (double)stat.peak > c_pk ? (double)stat.peak : c_pk;
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        } else if (eff == BM_DEM_HETERO && batch == 1u) {
            // Single-ensemble clump HETERO: per-substep 128B-aligned clump split
            // when split_override > 0 or adaptive calibrator chooses a split.
            int is_probe = 0;
            double init_f = params->n_substeps == 1u ? 0.75 : 1.0;
            double frac =
                hetero_choose_frac(ctx, DOP_CLUMP, key, init_f, &is_probe);
            uint64_t step = 8ull;
            if (hist_out.buf != NULL && hs > 0u) {
                step = lcm_u64(
                    step, cacheline_step_u64((uint64_t)sc_cnt * hs * 16ull));
            }
            uint32_t split_c = choose_aligned_split(nc, frac, step);
            if (split_c > 0u && split_c < nc &&
                (ctx->split_override > 0.0f || frac < 1.0)) {
                dem_mtl_range cl_outs[5] = {
                    {(__bridge id<MTLBuffer>)c_pos_out.buf, c_pos_out.off,
                     c4_len},
                    {(__bridge id<MTLBuffer>)c_quat_out.buf, c_quat_out.off,
                     c4_len},
                    {(__bridge id<MTLBuffer>)c_vel_out.buf, c_vel_out.off,
                     c4_len},
                    {(__bridge id<MTLBuffer>)c_omg_out.buf, c_omg_out.off,
                     c4_len},
                    {(__bridge id<MTLBuffer>)hist_out.buf, hist_out.off,
                     (hist_out.buf != NULL && h_len > 0u) ? h_len : 0u},
                };
                dem_mtl_range cl_ins[8] = {
                    {(__bridge id<MTLBuffer>)c_pos_in.buf, c_pos_in.off, c4_len},
                    {(__bridge id<MTLBuffer>)c_quat_in.buf, c_quat_in.off,
                     c4_len},
                    {(__bridge id<MTLBuffer>)c_vel_in.buf, c_vel_in.off, c4_len},
                    {(__bridge id<MTLBuffer>)c_omg_in.buf, c_omg_in.off, c4_len},
                    {(__bridge id<MTLBuffer>)c_inertia.buf, c_inertia.off,
                     c4_len},
                    {(__bridge id<MTLBuffer>)local_spheres.buf,
                     local_spheres.off, s4_len},
                    {(__bridge id<MTLBuffer>)c_mat_ids.buf, c_mat_ids.off,
                     c_mat_ids.buf != NULL ? total_c * 4u : 0u},
                    {(__bridge id<MTLBuffer>)hist_in.buf, hist_in.off,
                     (hist_in.buf != NULL && h_len > 0u) ? h_len : 0u},
                };
                if (check_mtl_overlaps(cl_outs, 5u, cl_ins, 8u)) {
                    return BM_ERR_ARG;
                }

                const dem_gpu_cache *c = lazy_cache_get(ctx);
                if (!pso_fits(c, K_ZERO_U32, DEM_TG) ||
                    !pso_fits(c, K_COPY_U32, DEM_TG) ||
                    !pso_fits(c, K_SCAN_BLOCKS, DEM_TG) ||
                    !pso_fits(c, K_SCAN_ADD, DEM_TG) ||
                    !pso_fits(c, K_BP_BIN, DEM_TG) ||
                    !pso_fits(c, K_BP_SCATTER, DEM_TG) ||
                    !pso_fits(c, K_BP_SORT_CELLS, DEM_TG) ||
                    !pso_fits(c, K_CLUMP_MAP_POSES, DEM_TG) ||
                    !pso_fits(c, K_CLUMP_EVAL_INTEGRATE, DEM_TG)) {
                    return BM_ERR_METAL;
                }

                DemPairMat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
                st = bm_dem_build_pair_table(params->materials,
                                             params->n_materials, pm_tab);
                if (st != BM_OK) return st;

                const uint32_t n_cells =
                    params->grid.nx * params->grid.ny * params->grid.nz;
                dem_need need;
                memset(&need, 0, sizeof need);
                need.priv[SC_CELL_CNT] = (size_t)n_cells * 4u;
                need.priv[SC_CELL_CUR] = (size_t)n_cells * 4u;
                need.priv[SC_DUMMY] = 64u;
                need.sh[SH_STAT] = 64u;
                need.sh[SH_PMAT] = sizeof(pm_tab);
                need.sh[SH_WALLS] =
                    params->n_walls > 0u
                        ? (size_t)params->n_walls * sizeof(bm_dem_wall)
                        : 64u;
                need.sh[SH_PCID] = (size_t)ns * 4u;
                need.sh[SH_SPH_POS] = s4_len;
                need.sh[SH_SPH_VEL] = s4_len;
                need.sh[SH_SPH_OMG] = s4_len;
                need.sh[SH_SPH_MAT] = (size_t)ns * 4u;
                need.sh[SH_CELL_OFF] = (size_t)(n_cells + 1u) * 4u;
                need.sh[SH_CELL_PART] = (size_t)ns * 4u;
                need.sh[SH_CLUMP_PA] = c4_len;
                need.sh[SH_CLUMP_QA] = c4_len;
                need.sh[SH_CLUMP_VA] = c4_len;
                need.sh[SH_CLUMP_WA] = c4_len;
                need.sh[SH_HIST_A] = h_len > 0u ? h_len : 64u;
                need.sh[SH_HIST_B] = h_len > 0u ? h_len : 64u;
                add_scan_need(&need, n_cells, 1u);

                BmDemScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
                if (sc == nil) return BM_ERR_METAL;
                if (!sc_prepare(sc, ctx->dev, &need)) {
                    [ctx->pool recycle:sc];
                    return BM_ERR_METAL;
                }
                memcpy(sc->_sh[SH_PMAT].contents, pm_tab, sizeof(pm_tab));
                if (params->n_walls > 0u) {
                    memcpy(sc->_sh[SH_WALLS].contents, params->walls,
                           (size_t)params->n_walls * sizeof(bm_dem_wall));
                }
                bm_status hist_st = BM_OK;
                if (hs > 0u) {
                    bm_dem_contact_slot *ha =
                        (bm_dem_contact_slot *)sc->_sh[SH_HIST_A].contents;
                    if (hist_in.buf != NULL) {
                        const bm_dem_contact_slot *hsrc =
                            (const bm_dem_contact_slot *)shared_ptr(hist_in);
                        for (uint32_t i = 0u; i < ns; i++) {
                            int ended = 0;
                            for (uint32_t sl = 0u; sl < hs; sl++) {
                                size_t idx = (size_t)i * hs + sl;
                                if (!ended) {
                                    bm_dem_contact_slot e = hsrc[idx];
                                    if (e.partner_id == BM_DEM_HIST_EMPTY) {
                                        ended = 1;
                                        ha[idx].partner_id = BM_DEM_HIST_EMPTY;
                                        ha[idx].dt_x = ha[idx].dt_y =
                                            ha[idx].dt_z = 0.0f;
                                    } else {
                                        if (!isfinite(e.dt_x) ||
                                            !isfinite(e.dt_y) ||
                                            !isfinite(e.dt_z)) {
                                            hist_st = BM_ERR_NONFINITE;
                                        }
                                        ha[idx] = e;
                                    }
                                } else {
                                    ha[idx].partner_id = BM_DEM_HIST_EMPTY;
                                    ha[idx].dt_x = ha[idx].dt_y =
                                        ha[idx].dt_z = 0.0f;
                                }
                            }
                        }
                    } else {
                        for (size_t s = 0u; s < (size_t)ns * hs; s++) {
                            ha[s].partner_id = BM_DEM_HIST_EMPTY;
                            ha[s].dt_x = ha[s].dt_y = ha[s].dt_z = 0.0f;
                        }
                    }
                }

                DemGridP gp = make_grid_p(&params->grid, params->skin, ns, 1u);
                DemForcesP fp;
                memset(&fp, 0, sizeof fp);
                fp.g = gp;
                fp.dt = params->dt;
                fp.gx = params->gx;
                fp.gy = params->gy;
                fp.gz = params->gz;
                fp.ldf = params->linear_damp > 0.0f
                             ? expf(-params->linear_damp * params->dt)
                             : 1.0f;
                fp.adf = params->angular_damp > 0.0f
                             ? expf(-params->angular_damp * params->dt)
                             : 1.0f;
                fp.n_materials = params->n_materials;
                fp.n_walls = params->n_walls;
                fp.hist_slots = hs;
                fp.flags = params->flags;
                fp.has_mat_ids = c_mat_ids.buf != NULL ? 1u : 0u;
                fp.has_hist_in = hs > 0u ? 1u : 0u;
                fp.has_hist_out = hs > 0u ? 1u : 0u;
                fp.i_start = 0u;
                fp.i_end = split_c;
                fp.sc = sc_cnt;
                fp.n_clumps = nc;

                id<MTLBuffer> cpi_b = (__bridge id<MTLBuffer>)c_pos_in.buf;
                id<MTLBuffer> cqi_b = (__bridge id<MTLBuffer>)c_quat_in.buf;
                id<MTLBuffer> cvi_b = (__bridge id<MTLBuffer>)c_vel_in.buf;
                id<MTLBuffer> cwi_b = (__bridge id<MTLBuffer>)c_omg_in.buf;
                id<MTLBuffer> cin_b = (__bridge id<MTLBuffer>)c_inertia.buf;
                id<MTLBuffer> ls_b = (__bridge id<MTLBuffer>)local_spheres.buf;
                id<MTLBuffer> cm_b = (__bridge id<MTLBuffer>)c_mat_ids.buf;
                id<MTLBuffer> cpo_b = (__bridge id<MTLBuffer>)c_pos_out.buf;
                id<MTLBuffer> cqo_b = (__bridge id<MTLBuffer>)c_quat_out.buf;
                id<MTLBuffer> cvo_b = (__bridge id<MTLBuffer>)c_vel_out.buf;
                id<MTLBuffer> cwo_b = (__bridge id<MTLBuffer>)c_omg_out.buf;
                id<MTLBuffer> ho_b = (__bridge id<MTLBuffer>)hist_out.buf;

                int odd = (params->n_substeps & 1u) != 0u;
                id<MTLBuffer> cur_p = cpi_b, cur_q = cqi_b, cur_v = cvi_b,
                              cur_w = cwi_b;
                size_t cur_po = c_pos_in.off, cur_qo = c_quat_in.off,
                       cur_vo = c_vel_in.off, cur_wo = c_omg_in.off;
                id<MTLBuffer> nxt_p = odd ? sc->_sh[SH_CLUMP_PA] : cpo_b;
                id<MTLBuffer> nxt_q = odd ? sc->_sh[SH_CLUMP_QA] : cqo_b;
                id<MTLBuffer> nxt_v = odd ? sc->_sh[SH_CLUMP_VA] : cvo_b;
                id<MTLBuffer> nxt_w = odd ? sc->_sh[SH_CLUMP_WA] : cwo_b;
                size_t nxt_po = odd ? 0u : c_pos_out.off;
                size_t nxt_qo = odd ? 0u : c_quat_out.off;
                size_t nxt_vo = odd ? 0u : c_vel_out.off;
                size_t nxt_wo = odd ? 0u : c_omg_out.off;
                id<MTLBuffer> h_cur = sc->_sh[SH_HIST_A];
                id<MTLBuffer> h_nxt = sc->_sh[SH_HIST_B];

                uint64_t tw0 = bm_cpu_now_ns();
                double g_acc_ns = 0.0, c_acc_ns = 0.0, gpu_ts_acc = 0.0;
                for (uint32_t s = 0u; s <= params->n_substeps; s++) {
                    int is_init = (s == 0u);
                    int is_last = (s == params->n_substeps);
                    if (s > 0u) {
                        cur_p = nxt_p;
                        cur_po = nxt_po;
                        cur_q = nxt_q;
                        cur_qo = nxt_qo;
                        cur_v = nxt_v;
                        cur_vo = nxt_vo;
                        cur_w = nxt_w;
                        cur_wo = nxt_wo;
                        if (is_last) {
                            nxt_p = cpo_b;
                            nxt_po = c_pos_out.off;
                            nxt_q = cqo_b;
                            nxt_qo = c_quat_out.off;
                            nxt_v = cvo_b;
                            nxt_vo = c_vel_out.off;
                            nxt_w = cwo_b;
                            nxt_wo = c_omg_out.off;
                        } else {
                            int to_tmp = (cur_p == cpo_b);
                            nxt_p = to_tmp ? sc->_sh[SH_CLUMP_PA] : cpo_b;
                            nxt_po = to_tmp ? 0u : c_pos_out.off;
                            nxt_q = to_tmp ? sc->_sh[SH_CLUMP_QA] : cqo_b;
                            nxt_qo = to_tmp ? 0u : c_quat_out.off;
                            nxt_v = to_tmp ? sc->_sh[SH_CLUMP_VA] : cvo_b;
                            nxt_vo = to_tmp ? 0u : c_vel_out.off;
                            nxt_w = to_tmp ? sc->_sh[SH_CLUMP_WA] : cwo_b;
                            nxt_wo = to_tmp ? 0u : c_omg_out.off;
                        }
                    }

                    // Pose map + spatial hash on GPU into shared buffers
                    id<MTLCommandBuffer> cba = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enca =
                        [cba computeCommandEncoder];
                    if (cba == nil || enca == nil) {
                        [ctx->pool recycle:sc];
                        return BM_ERR_METAL;
                    }
                    enc_zero_u32(enca, c, sc->_sh[SH_STAT], 0u, 8u);
                    [enca setComputePipelineState:c->pso[K_CLUMP_MAP_POSES]];
                    [enca setBuffer:cur_p offset:cur_po atIndex:0];
                    [enca setBuffer:cur_q offset:cur_qo atIndex:1];
                    [enca setBuffer:cur_v offset:cur_vo atIndex:2];
                    [enca setBuffer:cur_w offset:cur_wo atIndex:3];
                    [enca setBuffer:cin_b offset:c_inertia.off atIndex:4];
                    [enca setBuffer:ls_b offset:local_spheres.off atIndex:5];
                    [enca setBuffer:(cm_b != nil ? cm_b : sc->_priv[SC_DUMMY])
                             offset:(cm_b != nil ? c_mat_ids.off : 0u)
                            atIndex:6];
                    [enca setBuffer:sc->_sh[SH_SPH_POS] offset:0 atIndex:7];
                    [enca setBuffer:sc->_sh[SH_SPH_VEL] offset:0 atIndex:8];
                    [enca setBuffer:sc->_sh[SH_SPH_OMG] offset:0 atIndex:9];
                    [enca setBuffer:sc->_sh[SH_SPH_MAT] offset:0 atIndex:10];
                    [enca setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:11];
                    [enca setBytes:&fp length:sizeof(fp) atIndex:12];
                    [enca dispatchThreadgroups:MTLSizeMake(div_up(nc, DEM_TG),
                                                           1u, 1u)
                         threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
                    enc_build_cells(enca, c, sc, sc->_sh[SH_SPH_POS], 0u,
                                    sc->_sh[SH_PCID], sc->_sh[SH_CELL_OFF], 0u,
                                    sc->_sh[SH_CELL_PART], 0u, &gp);
                    [enca endEncoding];
                    uint64_t siga = sc.doneSig + 1ull;
                    sc.doneSig = siga;
                    [cba encodeSignalEvent:sc.doneEvent value:siga];
                    [cba commit];
                    double gnsa = 0.0;
                    st = wait_cb_sc(cba, sc, info != NULL, &gnsa);
                    gpu_ts_acc += gnsa;
                    if (st != BM_OK) {
                        [ctx->pool recycle:sc];
                        return st;
                    }
                    DemStatHost st_a =
                        *(const DemStatHost *)sc->_sh[SH_STAT].contents;
                    bm_status pre_st =
                        merge_err(flags_to_status(st_a.status_flags), hist_st);
                    if (pre_st != BM_OK) {
                        [ctx->pool recycle:sc];
                        return pre_st;
                    }

                    // Concurrent GPU [0, split_c) + CPU [split_c, nc) clump integrate
                    fp.stage = is_init ? 0u : (is_last ? 2u : 1u);
                    fp.t_elapsed = is_init ? 0.0f : ((float)s * params->dt);
                    id<MTLBuffer> h_dst =
                        (is_last && ho_b != nil && hs > 0u) ? ho_b : h_nxt;
                    size_t h_dst_off =
                        (is_last && ho_b != nil && hs > 0u) ? hist_out.off : 0u;

                    id<MTLCommandBuffer> cbb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> encb =
                        [cbb computeCommandEncoder];
                    if (cbb == nil || encb == nil) {
                        [ctx->pool recycle:sc];
                        return BM_ERR_METAL;
                    }
                    [encb setComputePipelineState:c->pso[K_CLUMP_EVAL_INTEGRATE]];
                    [encb setBuffer:cur_p offset:cur_po atIndex:0];
                    [encb setBuffer:cur_q offset:cur_qo atIndex:1];
                    [encb setBuffer:cur_v offset:cur_vo atIndex:2];
                    [encb setBuffer:cur_w offset:cur_wo atIndex:3];
                    [encb setBuffer:cin_b offset:c_inertia.off atIndex:4];
                    [encb setBuffer:ls_b offset:local_spheres.off atIndex:5];
                    [encb setBuffer:sc->_sh[SH_SPH_POS] offset:0 atIndex:6];
                    [encb setBuffer:sc->_sh[SH_SPH_VEL] offset:0 atIndex:7];
                    [encb setBuffer:sc->_sh[SH_SPH_OMG] offset:0 atIndex:8];
                    [encb setBuffer:sc->_sh[SH_SPH_MAT] offset:0 atIndex:9];
                    [encb setBuffer:sc->_sh[SH_PCID] offset:0 atIndex:10];
                    [encb setBuffer:sc->_sh[SH_CELL_OFF] offset:0 atIndex:11];
                    [encb setBuffer:sc->_sh[SH_CELL_PART] offset:0 atIndex:12];
                    [encb setBuffer:h_cur offset:0 atIndex:13];
                    [encb setBuffer:nxt_p offset:nxt_po atIndex:14];
                    [encb setBuffer:nxt_q offset:nxt_qo atIndex:15];
                    [encb setBuffer:nxt_v offset:nxt_vo atIndex:16];
                    [encb setBuffer:nxt_w offset:nxt_wo atIndex:17];
                    [encb setBuffer:h_dst offset:h_dst_off atIndex:18];
                    [encb setBuffer:sc->_sh[SH_PMAT] offset:0 atIndex:19];
                    [encb setBuffer:sc->_sh[SH_WALLS] offset:0 atIndex:20];
                    [encb setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:21];
                    [encb setBytes:&fp length:sizeof(fp) atIndex:22];
                    [encb dispatchThreadgroups:MTLSizeMake(
                                                   div_up(split_c, DEM_TG), 1u,
                                                   1u)
                         threadsPerThreadgroup:MTLSizeMake(DEM_TG, 1u, 1u)];
                    [encb endEncoding];
                    uint64_t sigb = sc.doneSig + 1ull;
                    sc.doneSig = sigb;
                    [cbb encodeSignalEvent:sc.doneEvent value:sigb];
                    uint64_t tg0 = bm_cpu_now_ns();
                    [cbb commit];

                    uint64_t tc0 = bm_cpu_now_ns();
                    bm_status cst = bm_dem_cpu_clump_substep_range(
                        (const float *)((uint8_t *)cur_p.contents + cur_po),
                        (const float *)((uint8_t *)cur_q.contents + cur_qo),
                        (const float *)((uint8_t *)cur_v.contents + cur_vo),
                        (const float *)((uint8_t *)cur_w.contents + cur_wo),
                        (const float *)shared_ptr(c_inertia),
                        (const float *)shared_ptr(local_spheres),
                        (const float *)sc->_sh[SH_SPH_POS].contents,
                        (const float *)sc->_sh[SH_SPH_VEL].contents,
                        (const float *)sc->_sh[SH_SPH_OMG].contents,
                        (const uint32_t *)sc->_sh[SH_SPH_MAT].contents,
                        (const uint32_t *)sc->_sh[SH_CELL_OFF].contents,
                        (const uint32_t *)sc->_sh[SH_CELL_PART].contents,
                        hs > 0u ? (const bm_dem_contact_slot *)h_cur.contents
                                : NULL,
                        hs > 0u ? (bm_dem_contact_slot *)((uint8_t *)h_dst.contents +
                                                          h_dst_off)
                                : NULL,
                        (float *)((uint8_t *)nxt_p.contents + nxt_po),
                        (float *)((uint8_t *)nxt_q.contents + nxt_qo),
                        (float *)((uint8_t *)nxt_v.contents + nxt_vo),
                        (float *)((uint8_t *)nxt_w.contents + nxt_wo), params,
                        pm_tab, split_c, nc, (int)fp.stage, fp.t_elapsed,
                        params->threads);
                    uint64_t tc1 = bm_cpu_now_ns();

                    int gpu_early = (sc.doneEvent.signaledValue >= sc.doneSig);
                    int want_ts = (info != NULL || is_probe != 0);
                    double gnsb = 0.0;
                    st = wait_cb_sc(cbb, sc, want_ts, &gnsb);
                    uint64_t tg1 = bm_cpu_now_ns();
                    gpu_ts_acc += gnsb;
                    double cd = (double)(tc1 - tc0);
                    g_acc_ns += (want_ts && gnsb > 0.0)
                                    ? (gnsb + 40000.0)
                                    : (gpu_early ? (0.72 * cd)
                                                 : (double)(tg1 - tg0));
                    c_acc_ns += cd;
                    DemStatHost st_b =
                        *(const DemStatHost *)sc->_sh[SH_STAT].contents;
                    if (st != BM_OK) {
                        [ctx->pool recycle:sc];
                        return st;
                    }
                    bm_status mst =
                        merge_err(flags_to_status(st_b.status_flags), cst);
                    if (mst != BM_OK) {
                        [ctx->pool recycle:sc];
                        return mst;
                    }
                    if (!is_init && !is_last) {
                        id<MTLBuffer> ht = h_cur;
                        h_cur = h_nxt;
                        h_nxt = ht;
                    }
                }
                uint64_t tw1 = bm_cpu_now_ns();
                [ctx->pool recycle:sc];
                hetero_record(ctx, DOP_CLUMP, key, split_c, nc - split_c,
                              g_acc_ns, c_acc_ns, (double)(tw1 - tw0), init_f);
                if (info != NULL) {
                    const float *vo = (const float *)shared_ptr(c_vel_out);
                    double ssq = 0.0, pk = 0.0;
                    for (uint32_t i = 0u; i < nc; i++) {
                        const float *v = &vo[(size_t)i * 4u];
                        double v2 = (double)v[0] * v[0] + (double)v[1] * v[1] +
                                    (double)v[2] * v[2];
                        ssq += v2;
                        double vm = sqrt(v2);
                        if (vm > pk) pk = vm;
                    }
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split_c;
                    info->cpu_items = nc - split_c;
                    info->output_rms = sqrt(ssq / (double)nc);
                    info->output_peak = pk;
                    info->gpu_ns = gpu_ts_acc;
                }
                return BM_OK;
            }
        }

        // Pure GPU single-CB path (all B ensembles & K substeps in ONE CB)
        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmDemScratch *sc = nil;
        bm_dem_buf no_sum = {NULL, 0u};
        st = encode_clump_step_internal(
            ctx, cb, c_pos_in, c_quat_in, c_vel_in, c_omg_in, c_inertia,
            local_spheres, c_mat_ids, hist_in, c_pos_out, c_quat_out, c_vel_out,
            c_omg_out, hist_out, no_sum, params, batch, info != NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        DemStatHost stat = *(const DemStatHost *)sc->_sh[SH_STAT].contents;
        [ctx->pool recycle:sc];
        bm_status res_st = flags_to_status(stat.status_flags);
        if (res_st != BM_OK) return res_st;
        if (eff == BM_DEM_HETERO) {
            hetero_record(ctx, DOP_CLUMP, key, batch > 1u ? batch : nc, 0u,
                          (double)(tw1 - tw0), 0.0, (double)(tw1 - tw0), 0.78);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = (uint32_t)total_c;
            info->output_rms = (double)stat.ssq.sc *
                               sqrt((double)stat.ssq.ss / (double)total_c);
            info->output_peak = (double)stat.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// 5. Synchronous Micro-Macro Continuum Diagnostics (AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

bm_status bm_gpu_dem_diagnostics_f32(
    bm_gpu_dem *ctx, bm_dem_buf pos_rad, bm_dem_buf vel_mass, bm_dem_buf omega,
    bm_dem_buf mat_ids, bm_dem_buf cell_offsets, bm_dem_buf cell_particles,
    bm_dem_buf hist_in, bm_dem_buf particle_stress_out,
    bm_dem_buf particle_coord_out, bm_dem_buf diag_buf,
    bm_dem_diagnostics_out *diag_out, const bm_dem_diagnostics_params *params,
    bm_dem_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (diag_buf.buf == NULL && diag_out == NULL) return BM_ERR_ARG;
    bm_status st = bm_dem_diagnostics_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        bm_dem_buf active[10] = {pos_rad,        vel_mass,
                                 omega,          mat_ids,
                                 cell_offsets,   cell_particles,
                                 hist_in,        particle_stress_out,
                                 particle_coord_out, diag_buf};
        int has_priv = any_private_bufs(active, 10u);
        if ((ctx->mode == BM_DEM_CPU || ctx->mode == BM_DEM_HETERO) &&
            has_priv) {
            return BM_ERR_ARG;
        }

        const uint32_t n = params->n;
        const uint32_t n_cells =
            params->grid.nx * params->grid.ny * params->grid.nz;
        const size_t f4_len = (size_t)n * 16u;
        const size_t h_len =
            params->hist_slots > 0u ? (size_t)n * params->hist_slots * 16u : 0u;
        if (!check_range((__bridge id<MTLBuffer>)pos_rad.buf, pos_rad.off,
                         f4_len) ||
            !check_range((__bridge id<MTLBuffer>)vel_mass.buf, vel_mass.off,
                         f4_len) ||
            !check_range((__bridge id<MTLBuffer>)omega.buf, omega.off, f4_len) ||
            !check_range((__bridge id<MTLBuffer>)cell_offsets.buf,
                         cell_offsets.off, (size_t)(n_cells + 1u) * 4u) ||
            !check_range((__bridge id<MTLBuffer>)cell_particles.buf,
                         cell_particles.off, (size_t)n * 4u)) {
            return BM_ERR_ARG;
        }
        if (mat_ids.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)mat_ids.buf, mat_ids.off,
                         (size_t)n * 4u)) {
            return BM_ERR_ARG;
        }
        if (hist_in.buf != NULL && h_len > 0u &&
            !check_range((__bridge id<MTLBuffer>)hist_in.buf, hist_in.off,
                         h_len)) {
            return BM_ERR_ARG;
        }
        if (particle_stress_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)particle_stress_out.buf,
                         particle_stress_out.off, (size_t)n * 36u)) {
            return BM_ERR_ARG;
        }
        if (particle_coord_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)particle_coord_out.buf,
                         particle_coord_out.off, (size_t)n * 4u)) {
            return BM_ERR_ARG;
        }
        if (diag_buf.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)diag_buf.buf, diag_buf.off,
                         DEM_DIAG_BUF_BYTES)) {
            return BM_ERR_ARG;
        }
        dem_mtl_range dg_outs[3] = {
            {(__bridge id<MTLBuffer>)particle_stress_out.buf,
             particle_stress_out.off,
             particle_stress_out.buf != NULL ? (size_t)n * 36u : 0u},
            {(__bridge id<MTLBuffer>)particle_coord_out.buf,
             particle_coord_out.off,
             particle_coord_out.buf != NULL ? (size_t)n * 4u : 0u},
            {(__bridge id<MTLBuffer>)diag_buf.buf, diag_buf.off,
             diag_buf.buf != NULL ? DEM_DIAG_BUF_BYTES : 0u},
        };
        dem_mtl_range dg_ins[7] = {
            {(__bridge id<MTLBuffer>)pos_rad.buf, pos_rad.off, f4_len},
            {(__bridge id<MTLBuffer>)vel_mass.buf, vel_mass.off, f4_len},
            {(__bridge id<MTLBuffer>)omega.buf, omega.off, f4_len},
            {(__bridge id<MTLBuffer>)mat_ids.buf, mat_ids.off,
             mat_ids.buf != NULL ? (size_t)n * 4u : 0u},
            {(__bridge id<MTLBuffer>)cell_offsets.buf, cell_offsets.off,
             (size_t)(n_cells + 1u) * 4u},
            {(__bridge id<MTLBuffer>)cell_particles.buf, cell_particles.off,
             (size_t)n * 4u},
            {(__bridge id<MTLBuffer>)hist_in.buf, hist_in.off,
             (hist_in.buf != NULL && h_len > 0u) ? h_len : 0u},
        };
        if (check_mtl_overlaps(dg_outs, 3u, dg_ins, 7u)) return BM_ERR_ARG;

        double vol =
            params->volume > 0.0f
                ? (double)params->volume
                : ((double)params->grid.nx * (double)params->grid.ny *
                   (double)params->grid.nz * (double)params->grid.cell_size *
                   (double)params->grid.cell_size *
                   (double)params->grid.cell_size);
        if (!isfinite(vol) || vol <= 0.0) return BM_ERR_NONFINITE;

        bm_dem_mode eff = ctx->mode;
        if (eff == BM_DEM_AUTO) {
            if (has_priv) eff = BM_DEM_GPU;
            else if (n >= 32768u) eff = BM_DEM_HETERO;
            else if (n >= 4096u) eff = BM_DEM_GPU;
            else eff = BM_DEM_CPU;
        }

        if (eff == BM_DEM_CPU) {
            bm_dem_diagnostics_out tmp_out;
            bm_dem_diagnostics_out *dst_out =
                diag_out != NULL ? diag_out : &tmp_out;
            st = bm_cpu_dem_diagnostics_f32(
                (const float *)shared_ptr(pos_rad),
                (const float *)shared_ptr(vel_mass),
                (const float *)shared_ptr(omega),
                (const uint32_t *)shared_ptr(mat_ids),
                (const uint32_t *)shared_ptr(cell_offsets),
                (const uint32_t *)shared_ptr(cell_particles),
                (const bm_dem_contact_slot *)shared_ptr(hist_in),
                (float *)shared_ptr(particle_stress_out),
                (uint32_t *)shared_ptr(particle_coord_out), dst_out, params,
                info);
            if (st == BM_OK && diag_buf.buf != NULL) {
                write_diag_buf_from_out((float *)shared_ptr(diag_buf), dst_out,
                                        BM_OK);
            }
            return st;
        }

        uint64_t key = dem_shape_key(
            DOP_DIAG, n, n_cells,
            ((uint64_t)params->hist_slots << 16) | params->n_materials,
            ((uint64_t)params->grid.periodic << 8) |
                (particle_stress_out.buf != NULL ? 1ull : 0ull) |
                (particle_coord_out.buf != NULL ? 2ull : 0ull));

        if (eff == BM_DEM_HETERO) {
            int is_probe = 0;
            double frac =
                hetero_choose_frac(ctx, DOP_DIAG, key, 0.85, &is_probe);
            uint64_t step = 8ull;
            if (particle_stress_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64(36ull));
            }
            if (particle_coord_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64(4ull));
            }
            uint32_t split = choose_aligned_split(n, frac, step);

            if (frac <= 0.0 && ctx->split_override <= 0.0f) {
                uint64_t t0 = bm_cpu_now_ns();
                bm_dem_diagnostics_out tmp_out;
                bm_dem_diagnostics_out *dst_out =
                    diag_out != NULL ? diag_out : &tmp_out;
                st = bm_cpu_dem_diagnostics_f32(
                    (const float *)shared_ptr(pos_rad),
                    (const float *)shared_ptr(vel_mass),
                    (const float *)shared_ptr(omega),
                    (const uint32_t *)shared_ptr(mat_ids),
                    (const uint32_t *)shared_ptr(cell_offsets),
                    (const uint32_t *)shared_ptr(cell_particles),
                    (const bm_dem_contact_slot *)shared_ptr(hist_in),
                    (float *)shared_ptr(particle_stress_out),
                    (uint32_t *)shared_ptr(particle_coord_out), dst_out, params,
                    info);
                uint64_t t1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    if (diag_buf.buf != NULL) {
                        write_diag_buf_from_out((float *)shared_ptr(diag_buf),
                                                dst_out, BM_OK);
                    }
                    hetero_record(ctx, DOP_DIAG, key, 0u, n, 0.0,
                                  (double)(t1 - t0), (double)(t1 - t0), 0.72);
                }
                return st;
            }

            if (split > 0u && split < n) {
                DemPairMat pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
                st = bm_dem_build_pair_table(params->materials,
                                             params->n_materials, pm_tab);
                if (st != BM_OK) return st;

                uint64_t tw0 = bm_cpu_now_ns();
                // Fast parallel CPU mean-velocity reduction (only 16 B/particle)
                double total_mass = 0.0, mv[3] = {0.0, 0.0, 0.0};
                bm_status ms = bm_dem_cpu_diag_mean_range(
                    (const float *)shared_ptr(vel_mass), 0u, n, params->threads,
                    &total_mass, mv);
                if (ms != BM_OK) {
                    // Check full inputs so NONFINITE outranks RANGE
                    if (ms == BM_ERR_RANGE) {
                        dem_diag_partial dummy_p;
                        bm_status cs = bm_dem_cpu_diag_accum_range(
                            (const float *)shared_ptr(pos_rad),
                            (const float *)shared_ptr(vel_mass),
                            (const float *)shared_ptr(omega),
                            (const uint32_t *)shared_ptr(mat_ids),
                            (const uint32_t *)shared_ptr(cell_offsets),
                            (const uint32_t *)shared_ptr(cell_particles),
                            (const bm_dem_contact_slot *)shared_ptr(hist_in),
                            NULL, NULL, params, pm_tab, mv, 0u, n,
                            params->threads, 1, &dummy_p);
                        return merge_err(ms, cs);
                    }
                    return ms;
                }
                double mean_vel[3] = {0.0, 0.0, 0.0};
                if (total_mass > 0.0) {
                    mean_vel[0] = mv[0] / total_mass;
                    mean_vel[1] = mv[1] / total_mass;
                    mean_vel[2] = mv[2] / total_mass;
                }
                float mean_vel_f[3] = {(float)mean_vel[0], (float)mean_vel[1],
                                       (float)mean_vel[2]};

                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) return BM_ERR_METAL;
                BmDemScratch *sc = nil;
                bm_dem_buf no_buf = {NULL, 0u};
                st = encode_diagnostics_internal(
                    ctx, cb, pos_rad, vel_mass, omega, mat_ids, cell_offsets,
                    cell_particles, hist_in, particle_stress_out,
                    particle_coord_out, no_buf, no_buf, params, 0u, split,
                    mean_vel_f, &sc);
                if (st != BM_OK) return st;
                uint64_t tg0 = bm_cpu_now_ns();
                [cb commit];

                uint64_t tc0 = bm_cpu_now_ns();
                dem_diag_partial cpu_acc;
                bm_status cst = bm_dem_cpu_diag_accum_range(
                    (const float *)shared_ptr(pos_rad),
                    (const float *)shared_ptr(vel_mass),
                    (const float *)shared_ptr(omega),
                    (const uint32_t *)shared_ptr(mat_ids),
                    (const uint32_t *)shared_ptr(cell_offsets),
                    (const uint32_t *)shared_ptr(cell_particles),
                    (const bm_dem_contact_slot *)shared_ptr(hist_in),
                    (float *)shared_ptr(particle_stress_out),
                    (uint32_t *)shared_ptr(particle_coord_out), params, pm_tab,
                    mean_vel, split, n, params->threads, 1, &cpu_acc);
                uint64_t tc1 = bm_cpu_now_ns();

                int gpu_early = (sc.doneEvent.signaledValue >= sc.doneSig);
                int want_ts = (info != NULL || is_probe != 0);
                double gpu_ns = 0.0;
                bm_status w_st = wait_cb_sc(cb, sc, want_ts, &gpu_ns);
                uint64_t tg1 = bm_cpu_now_ns();
                DemStatHost stat =
                    *(const DemStatHost *)sc->_sh[SH_STAT].contents;
                DemDiagAccBlock g_acc =
                    *(const DemDiagAccBlock *)sc->_sh[SH_DIAG_ACC].contents;
                [ctx->pool recycle:sc];
                if (w_st != BM_OK) return w_st;
                bm_status gst = flags_to_status(stat.status_flags);
                bm_status mst = merge_err(gst, cst);
                if (mst != BM_OK) return mst;

                dem_diag_partial merged = cpu_acc;
                for (int q = 0; q < 9; q++) {
                    merged.virial[q] += xacc_to_double(g_acc.virial[q]);
                    merged.fabric[q] += xacc_to_double(g_acc.fabric[q]);
                }
                merged.vol_sum += xacc_to_double(g_acc.vol);
                merged.ke_sum += xacc_to_double(g_acc.ke);
                merged.kin_tr += xacc_to_double(g_acc.kin_tr);
                merged.contact_doubled +=
                    (uint64_t)g_acc.c_lo | ((uint64_t)g_acc.c_hi << 32);

                bm_dem_diagnostics_out fin_out;
                bm_dem_finalize_diag(&merged, total_mass, mean_vel, n, vol,
                                     &fin_out);
                if (diag_out != NULL) *diag_out = fin_out;
                if (diag_buf.buf != NULL) {
                    write_diag_buf_from_out((float *)shared_ptr(diag_buf),
                                            &fin_out, BM_OK);
                }
                double c_dur = (double)(tc1 - tc0);
                double g_dur = (want_ts && gpu_ns > 0.0)
                                   ? (gpu_ns + 40000.0)
                                   : (gpu_early ? (0.72 * c_dur)
                                                : (double)(tg1 - tg0));
                hetero_record(ctx, DOP_DIAG, key, split, n - split, g_dur,
                              c_dur, (double)(tg1 - tw0), 0.85);
                if (info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_items = split;
                    info->cpu_items = n - split;
                    info->contact_count = (uint32_t)fin_out.contact_count;
                    info->output_rms = fabs(fin_out.pressure);
                    info->output_peak = fin_out.kinetic_energy;
                    info->gpu_ns = gpu_ns;
                }
                return BM_OK;
            }
        }

        // Pure GPU path (accepts private buffers cleanly!)
        uint64_t tw0 = bm_cpu_now_ns();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmDemScratch *sc = nil;
        bm_dem_buf no_sum = {NULL, 0u};
        st = encode_diagnostics_internal(
            ctx, cb, pos_rad, vel_mass, omega, mat_ids, cell_offsets,
            cell_particles, hist_in, particle_stress_out, particle_coord_out,
            diag_buf, no_sum, params, 0u, n, NULL, &sc);
        if (st != BM_OK) return st;
        [cb commit];
        double gpu_ns = 0.0;
        st = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t tw1 = bm_cpu_now_ns();
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        DemStatHost stat = *(const DemStatHost *)sc->_sh[SH_STAT].contents;
        DemMeanBlock g_mean =
            *(const DemMeanBlock *)sc->_sh[SH_DIAG_MEAN].contents;
        DemDiagAccBlock g_acc =
            *(const DemDiagAccBlock *)sc->_sh[SH_DIAG_ACC].contents;
        [ctx->pool recycle:sc];
        bm_status res_st = flags_to_status(stat.status_flags);
        if (res_st != BM_OK) return res_st;

        dem_diag_partial acc;
        memset(&acc, 0, sizeof acc);
        for (int q = 0; q < 9; q++) {
            acc.virial[q] = xacc_to_double(g_acc.virial[q]);
            acc.fabric[q] = xacc_to_double(g_acc.fabric[q]);
        }
        acc.vol_sum = xacc_to_double(g_acc.vol);
        acc.ke_sum = xacc_to_double(g_acc.ke);
        acc.kin_tr = xacc_to_double(g_acc.kin_tr);
        acc.contact_doubled =
            (uint64_t)g_acc.c_lo | ((uint64_t)g_acc.c_hi << 32);
        double total_mass = xacc_to_double(g_mean.mass);
        double mean_vel[3] = {
            total_mass > 0.0 ? xacc_to_double(g_mean.mvx) / total_mass : 0.0,
            total_mass > 0.0 ? xacc_to_double(g_mean.mvy) / total_mass : 0.0,
            total_mass > 0.0 ? xacc_to_double(g_mean.mvz) / total_mass : 0.0};
        bm_dem_diagnostics_out fin_out;
        bm_dem_finalize_diag(&acc, total_mass, mean_vel, n, vol, &fin_out);
        if (diag_out != NULL) *diag_out = fin_out;
        if (eff == BM_DEM_HETERO) {
            hetero_record(ctx, DOP_DIAG, key, n, 0u, (double)(tw1 - tw0), 0.0,
                          (double)(tw1 - tw0), 0.72);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->contact_count = (uint32_t)fin_out.contact_count;
            info->output_rms = fabs(fin_out.pressure);
            info->output_peak = fin_out.kinetic_energy;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }
}
