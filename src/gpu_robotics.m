// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/robotics.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice workers from src/cpu_robotics.c for HETERO execution.
__attribute__((visibility("hidden"))) bm_status bm_cpu_robotics_fk_jac_range(
    const bm_robotics_model *model, const float *q, const float *qd,
    float *pos_out, float *rot_out, float *vel_out, float *jac_out,
    const bm_robotics_fk_jac_params *params, uint32_t b_start, uint32_t b_end);
__attribute__((visibility("hidden"))) bm_status bm_cpu_robotics_rnea_range(
    const bm_robotics_model *model, const float *q, const float *qd,
    const float *qdd, const float *f_ext, float *tau_out,
    const bm_robotics_rnea_params *params, uint32_t b_start, uint32_t b_end);
__attribute__((visibility("hidden"))) bm_status bm_cpu_robotics_crba_range(
    const bm_robotics_model *model, const float *q, float *m_out,
    const bm_robotics_crba_params *params, uint32_t b_start, uint32_t b_end);
__attribute__((visibility("hidden"))) bm_status bm_cpu_robotics_aba_range(
    const bm_robotics_model *model, const float *q, const float *qd,
    const float *tau, const float *f_ext, float *qdd_out,
    const bm_robotics_aba_params *params, uint32_t b_start, uint32_t b_end);
__attribute__((visibility("hidden"))) bm_status
bm_cpu_robotics_step_contact_range(
    const bm_robotics_model *model, const float *q_in, const float *qd_in,
    const float *tau, const float *hf_heights, float *q_out, float *qd_out,
    float *lambda_out, uint32_t *active_count_out,
    const bm_robotics_contact_params *params, uint32_t b_start, uint32_t b_end,
    uint32_t *active_total_out);
__attribute__((visibility("hidden"))) bm_status bm_cpu_robotics_ilqr_range(
    const float *a_mat, const float *b_mat, const float *d_vec,
    const float *q_diag, const float *r_diag, const float *qf_diag,
    const float *x0, const float *x_ref, const float *u_init,
    const float *u_min, const float *u_max, float *x_out, float *u_out,
    float *cost_out, const bm_robotics_ilqr_params *params, uint32_t b_start,
    uint32_t b_end, double *cost_sum_out, uint32_t *conv_sum_out);

#define ROB_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define ROB_HETERO_CAL_CALLS 4u
#define ROB_HETERO_RATE_WEIGHT 0.5
#define ROB_HETERO_SNAP_RATIO 1.15
#define ROB_HETERO_OH_CAP_NS 80000ull
#define ROB_HETERO_HYSTERESIS 0.02
#define ROB_HETERO_MIN_FRAC 0.10
#define ROB_HETERO_MAX_FRAC 0.96
#define ROB_AUTO_GPU_MIN_BATCH 256u
#define ROB_MAX_STATE_VAL 1.0e12f
#define ROB_MIN_INERTIA_PIV 1.0e-9f
#define ROB_MAX_COORD 1.0e6f
#define ROB_MAX_COND_RATIO 1.0e8f

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_robotics_mode m)
{
    return m >= BM_ROBOTICS_AUTO && m <= BM_ROBOTICS_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int mul_ov_sz(size_t a, size_t b, size_t *out)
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

static inline int check_tg_fit(id<MTLComputePipelineState> pso, uint32_t tg)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= tg;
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

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t g = gcd_u64(stride_bytes & 127ull, 128ull);
    return g > 0ull ? (128ull / g) : 128ull;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return a > b ? a : b;
    return (a / gcd_u64(a, b)) * b;
}

static inline uint64_t shape_key_rob(uint32_t a, uint32_t b, uint32_t c,
                                     uint32_t d)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0xD6E8FEB86659FD93ull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

// ---------------------------------------------------------------------------
// Host / MSL Layout-Matched Model & Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_rob_model {
    uint32_t n_links;
    uint32_t n_dof;
    uint32_t max_depth;
    uint32_t rot_id_lo;
    uint32_t rot_id_hi;
    uint32_t pad_m0;
    uint32_t pad_m1;
    uint32_t pad_m2;
    float grav[4];
    int32_t parent[BM_ROBOTICS_MAX_LINKS];
    uint32_t joint[BM_ROBOTICS_MAX_LINKS];
    int32_t dof_off[BM_ROBOTICS_MAX_LINKS];
    uint32_t depth[BM_ROBOTICS_MAX_LINKS];
    int32_t first_child[BM_ROBOTICS_MAX_LINKS];
    int32_t next_sibling[BM_ROBOTICS_MAX_LINKS];
    float arm[BM_ROBOTICS_MAX_LINKS];
    float damp[BM_ROBOTICS_MAX_LINKS];
    float R_T[BM_ROBOTICS_MAX_LINKS * 9u];
    float p_T[BM_ROBOTICS_MAX_LINKS * 3u];
    float I_sym[BM_ROBOTICS_MAX_LINKS * 21u];
} gpu_rob_model;

typedef struct gpu_rob_fk_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t ee_link;
    uint32_t has_vel;
    float ee_off[4];
} gpu_rob_fk_p;

typedef struct gpu_rob_dyn_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t has_fext;
    uint32_t pad0;
} gpu_rob_dyn_p;

typedef struct gpu_rob_contact_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t n_steps;
    uint32_t pgs_iters;
    uint32_t n_spheres;
    uint32_t terrain;
    uint32_t hf_nx;
    uint32_t hf_ny;
    uint32_t has_lam;
    uint32_t has_act;
    uint32_t pad0;
    uint32_t pad1;
    float plane_n[4];
    float plane_d;
    float hf_x0;
    float hf_y0;
    float hf_dx;
    float hf_dy;
    float dt;
    float erp;
    float cfm;
    float margin;
    float rest_thresh;
    float pad2;
    float pad3;
    uint32_t sp_link[BM_ROBOTICS_MAX_CONTACTS];
    float sp_pos[BM_ROBOTICS_MAX_CONTACTS * 4u];
    float sp_rad[BM_ROBOTICS_MAX_CONTACTS];
    float sp_mu[BM_ROBOTICS_MAX_CONTACTS];
    float sp_rest[BM_ROBOTICS_MAX_CONTACTS];
} gpu_rob_contact_p;

typedef struct gpu_rob_ilqr_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t n_x;
    uint32_t n_u;
    uint32_t horizon;
    uint32_t max_iters;
    uint32_t is_nl;
    uint32_t has_d;
    uint32_t has_xref;
    uint32_t has_box;
    uint32_t has_cost;
    uint32_t pad0;
    float g_nl;
    float c_nl;
    float reg_init;
    float reg_min;
    float reg_max;
    float tol;
    float pad1;
    float pad2;
} gpu_rob_ilqr_p;

typedef struct gpu_rob_sum_p {
    uint32_t mode; // 0 = basic err only, 1 = contact active sum, 2 = ilqr stats
    uint32_t b_count;
    uint32_t pad0;
    uint32_t pad1;
} gpu_rob_sum_p;

static void pack_gpu_model(const bm_robotics_model *m, gpu_rob_model *gm)
{
    memset(gm, 0, sizeof *gm);
    gm->n_links = m->n_links;
    gm->n_dof = m->n_dof;
    gm->grav[0] = m->gravity[0];
    gm->grav[1] = m->gravity[1];
    gm->grav[2] = m->gravity[2];
    for (uint32_t i = 0u; i < BM_ROBOTICS_MAX_LINKS; i++) {
        gm->first_child[i] = -1;
        gm->next_sibling[i] = -1;
    }
    uint32_t dof = 0u;
    uint32_t max_d = 0u;
    uint32_t rot_lo = 0u, rot_hi = 0u;
    for (uint32_t i = 0u; i < m->n_links; i++) {
        const bm_robotics_link *L = &m->links[i];
        gm->parent[i] = L->parent;
        gm->joint[i] = (uint32_t)L->joint;
        uint32_t nd = (L->joint == BM_ROBOTICS_JOINT_FIXED)
                          ? 0u
                          : ((L->joint == BM_ROBOTICS_JOINT_FREE) ? 6u : 1u);
        gm->dof_off[i] = (nd > 0u) ? (int32_t)dof : -1;
        dof += nd;
        if (L->parent < 0) {
            gm->depth[i] = 0u;
        } else {
            gm->depth[i] = gm->depth[L->parent] + 1u;
            gm->next_sibling[i] = gm->first_child[L->parent];
            gm->first_child[L->parent] = (int32_t)i;
        }
        if (gm->depth[i] > max_d) max_d = gm->depth[i];
        gm->arm[i] = L->armature;
        gm->damp[i] = L->damping;
        memcpy(gm->R_T + i * 9u, L->parent_rot, 9u * sizeof(float));
        memcpy(gm->p_T + i * 3u, L->parent_pos, 3u * sizeof(float));
        const float *R = L->parent_rot;
        if (R[0] == 1.0f && R[1] == 0.0f && R[2] == 0.0f && R[3] == 0.0f &&
            R[4] == 1.0f && R[5] == 0.0f && R[6] == 0.0f && R[7] == 0.0f &&
            R[8] == 1.0f) {
            if (i < 32u) rot_lo |= (1u << i);
            else rot_hi |= (1u << (i - 32u));
        }

        const double mass = (double)L->mass;
        const double cx = (double)L->com[0];
        const double cy = (double)L->com[1];
        const double cz = (double)L->com[2];
        const double c2 = cx * cx + cy * cy + cz * cz;
        const double io00 = (double)L->inertia_com[0] + mass * (c2 - cx * cx);
        const double io11 = (double)L->inertia_com[1] + mass * (c2 - cy * cy);
        const double io22 = (double)L->inertia_com[2] + mass * (c2 - cz * cz);
        const double io01 = (double)L->inertia_com[3] - mass * cx * cy;
        const double io02 = (double)L->inertia_com[4] - mass * cx * cz;
        const double io12 = (double)L->inertia_com[5] - mass * cy * cz;
        float *s = gm->I_sym + i * 21u;
        s[0] = (float)io00;
        s[1] = (float)io01;
        s[2] = (float)io02;
        s[3] = 0.0f;
        s[4] = (float)(-mass * cz);
        s[5] = (float)(mass * cy);
        s[6] = (float)io11;
        s[7] = (float)io12;
        s[8] = (float)(mass * cz);
        s[9] = 0.0f;
        s[10] = (float)(-mass * cx);
        s[11] = (float)io22;
        s[12] = (float)(-mass * cy);
        s[13] = (float)(mass * cx);
        s[14] = 0.0f;
        s[15] = (float)mass;
        s[16] = 0.0f;
        s[17] = 0.0f;
        s[18] = (float)mass;
        s[19] = 0.0f;
        s[20] = (float)mass;
    }
    gm->max_depth = max_d;
    gm->rot_id_lo = rot_lo;
    gm->rot_id_hi = rot_hi;
}

static void pack_gpu_contact_p(const bm_robotics_contact_params *cp,
                               uint32_t b_start, uint32_t b_count, int has_lam,
                               int has_act, gpu_rob_contact_p *gp)
{
    memset(gp, 0, sizeof *gp);
    gp->b_start = b_start;
    gp->b_count = b_count;
    gp->n_steps = cp->n_steps;
    gp->pgs_iters = cp->pgs_iters;
    gp->n_spheres = cp->n_spheres;
    gp->terrain = (uint32_t)cp->terrain;
    gp->hf_nx = cp->hf_nx;
    gp->hf_ny = cp->hf_ny;
    gp->has_lam = (uint32_t)(has_lam ? 1u : 0u);
    gp->has_act = (uint32_t)(has_act ? 1u : 0u);
    gp->plane_n[0] = cp->plane_normal[0];
    gp->plane_n[1] = cp->plane_normal[1];
    gp->plane_n[2] = cp->plane_normal[2];
    gp->plane_d = cp->plane_offset;
    gp->hf_x0 = cp->hf_x0;
    gp->hf_y0 = cp->hf_y0;
    gp->hf_dx = cp->hf_dx;
    gp->hf_dy = cp->hf_dy;
    gp->dt = cp->dt;
    gp->erp = cp->erp;
    gp->cfm = cp->cfm;
    gp->margin = cp->contact_margin;
    gp->rest_thresh = cp->restitution_thresh;
    for (uint32_t k = 0u; k < cp->n_spheres; k++) {
        gp->sp_link[k] = cp->spheres[k].link_idx;
        gp->sp_pos[k * 4u + 0u] = cp->spheres[k].local_pos[0];
        gp->sp_pos[k * 4u + 1u] = cp->spheres[k].local_pos[1];
        gp->sp_pos[k * 4u + 2u] = cp->spheres[k].local_pos[2];
        gp->sp_rad[k] = cp->spheres[k].radius;
        gp->sp_mu[k] = cp->spheres[k].mu;
        gp->sp_rest[k] = cp->spheres[k].restitution;
    }
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source (Compiled at Runtime with MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *robotics_metal_source_part1(void)
{
    return
        @"#include <metal_stdlib>\n"
         "#include <metal_simdgroup_matrix>\n"
         "using namespace metal;\n"
         "\n"
         "constant constexpr uint MAX_LINKS = 64u;\n"
         "constant constexpr uint MAX_DOF = 64u;\n"
         "constant constexpr uint MAX_CONTACTS = 16u;\n"
         "constant constexpr float MAX_STATE_VAL = 1.0e12f;\n"
         "\n"
         "constant constexpr uchar SYM6_IDX[6][6] = {\n"
         "    {0, 1, 2, 3, 4, 5},\n"
         "    {1, 6, 7, 8, 9, 10},\n"
         "    {2, 7, 11, 12, 13, 14},\n"
         "    {3, 8, 12, 15, 16, 17},\n"
         "    {4, 9, 13, 16, 18, 19},\n"
         "    {5, 10, 14, 17, 19, 20},\n"
         "};\n"
         "\n"
         "struct GpuRobModel {\n"
         "    uint n_links;\n"
         "    uint n_dof;\n"
         "    uint max_depth;\n"
         "    uint rot_id_lo;\n"
         "    uint rot_id_hi;\n"
         "    uint pad_m0;\n"
         "    uint pad_m1;\n"
         "    uint pad_m2;\n"
         "    float grav[4];\n"
         "    int parent[MAX_LINKS];\n"
         "    uint joint[MAX_LINKS];\n"
         "    int dof_off[MAX_LINKS];\n"
         "    uint depth[MAX_LINKS];\n"
         "    int first_child[MAX_LINKS];\n"
         "    int next_sibling[MAX_LINKS];\n"
         "    float arm[MAX_LINKS];\n"
         "    float damp[MAX_LINKS];\n"
         "    float R_T[MAX_LINKS * 9u];\n"
         "    float p_T[MAX_LINKS * 3u];\n"
         "    float I_sym[MAX_LINKS * 21u];\n"
         "};\n"
         "\n"
         "struct GpuRobFkP {\n"
         "    uint b_start;\n"
         "    uint b_count;\n"
         "    uint ee_link;\n"
         "    uint has_vel;\n"
         "    float ee_off[4];\n"
         "};\n"
         "\n"
         "struct GpuRobDynP {\n"
         "    uint b_start;\n"
         "    uint b_count;\n"
         "    uint has_fext;\n"
         "    uint pad0;\n"
         "};\n"
         "\n"
         "struct GpuRobContactP {\n"
         "    uint b_start;\n"
         "    uint b_count;\n"
         "    uint n_steps;\n"
         "    uint pgs_iters;\n"
         "    uint n_spheres;\n"
         "    uint terrain;\n"
         "    uint hf_nx;\n"
         "    uint hf_ny;\n"
         "    uint has_lam;\n"
         "    uint has_act;\n"
         "    uint pad0;\n"
         "    uint pad1;\n"
         "    float plane_n[4];\n"
         "    float plane_d;\n"
         "    float hf_x0;\n"
         "    float hf_y0;\n"
         "    float hf_dx;\n"
         "    float hf_dy;\n"
         "    float dt;\n"
         "    float erp;\n"
         "    float cfm;\n"
         "    float margin;\n"
         "    float rest_thresh;\n"
         "    float pad2;\n"
         "    float pad3;\n"
         "    uint sp_link[MAX_CONTACTS];\n"
         "    float sp_pos[MAX_CONTACTS * 4u];\n"
         "    float sp_rad[MAX_CONTACTS];\n"
         "    float sp_mu[MAX_CONTACTS];\n"
         "    float sp_rest[MAX_CONTACTS];\n"
         "};\n"
         "\n"
         "struct GpuRobIlqrP {\n"
         "    uint b_start;\n"
         "    uint b_count;\n"
         "    uint n_x;\n"
         "    uint n_u;\n"
         "    uint horizon;\n"
         "    uint max_iters;\n"
         "    uint is_nl;\n"
         "    uint has_d;\n"
         "    uint has_xref;\n"
         "    uint has_box;\n"
         "    uint has_cost;\n"
         "    uint pad0;\n"
         "    float g_nl;\n"
         "    float c_nl;\n"
         "    float reg_init;\n"
         "    float reg_min;\n"
         "    float reg_max;\n"
         "    float tol;\n"
         "    float pad1;\n"
         "    float pad2;\n"
         "};\n"
         "\n"
         "struct GpuRobSumP {\n"
         "    uint mode;\n"
         "    uint b_count;\n"
         "    uint pad0;\n"
         "    uint pad1;\n"
         "};\n"
         "\n"
         "static inline float3 cross3f(float3 a, float3 b) { return cross(a, b); }\n"
         "\n"
         "static inline float3 m3_mul_v(const thread float R[9], float3 v) {\n"
         "    return float3(\n"
         "        R[0] * v.x + R[1] * v.y + R[2] * v.z,\n"
         "        R[3] * v.x + R[4] * v.y + R[5] * v.z,\n"
         "        R[6] * v.x + R[7] * v.y + R[8] * v.z);\n"
         "}\n"
         "\n"
         "static inline float3 m3_tmul_v(const thread float R[9], float3 v) {\n"
         "    return float3(\n"
         "        R[0] * v.x + R[3] * v.y + R[6] * v.z,\n"
         "        R[1] * v.x + R[4] * v.y + R[7] * v.z,\n"
         "        R[2] * v.x + R[5] * v.y + R[8] * v.z);\n"
         "}\n"
         "\n"
         "static inline void m3_mul(const thread float A[9], const thread float B[9],\n"
         "                          thread float C[9]) {\n"
         "    for (uint r = 0u; r < 3u; r++) {\n"
         "        float a0 = A[r * 3u + 0u], a1 = A[r * 3u + 1u], a2 = A[r * 3u + 2u];\n"
         "        C[r * 3u + 0u] = a0 * B[0] + a1 * B[3] + a2 * B[6];\n"
         "        C[r * 3u + 1u] = a0 * B[1] + a1 * B[4] + a2 * B[7];\n"
         "        C[r * 3u + 2u] = a0 * B[2] + a1 * B[5] + a2 * B[8];\n"
         "    }\n"
         "}\n"
         "\n"
         "static inline void so3_exp_m(float3 r, thread float R[9]) {\n"
         "    float th2 = dot(r, r);\n"
         "    float A, B;\n"
         "    if (th2 < 1.0e-8f) {\n"
         "        A = 1.0f - th2 * (1.0f / 6.0f - th2 * (1.0f / 120.0f));\n"
         "        B = 0.5f - th2 * (1.0f / 24.0f - th2 * (1.0f / 720.0f));\n"
         "    } else {\n"
         "        float th = sqrt(th2);\n"
         "        A = sin(th) / th;\n"
         "        B = (1.0f - cos(th)) / th2;\n"
         "    }\n"
         "    float xx = r.x * r.x, yy = r.y * r.y, zz = r.z * r.z;\n"
         "    float xy = r.x * r.y, xz = r.x * r.z, yz = r.y * r.z;\n"
         "    R[0] = 1.0f - B * (yy + zz); R[1] = B * xy - A * r.z; R[2] = B * xz + A * r.y;\n"
         "    R[3] = B * xy + A * r.z; R[4] = 1.0f - B * (xx + zz); R[5] = B * yz - A * r.x;\n"
         "    R[6] = B * xz - A * r.y; R[7] = B * yz + A * r.x; R[8] = 1.0f - B * (xx + yy);\n"
         "}\n"
         "\n"
         "static inline float3 so3_log_m(const thread float R[9]) {\n"
         "    float c = clamp(0.5f * (R[0] + R[4] + R[8] - 1.0f), -1.0f, 1.0f);\n"
         "    float th = acos(c);\n"
         "    if (th < 1.0e-4f) {\n"
         "        float sc = 0.5f + (th * th) * (1.0f / 12.0f);\n"
         "        return float3(sc * (R[7] - R[5]), sc * (R[2] - R[6]), sc * (R[3] - R[1]));\n"
         "    }\n"
         "    if (th > 3.14159265f - 1.0e-3f) {\n"
         "        float ax = sqrt(max(0.0f, 0.5f * (R[0] + 1.0f)));\n"
         "        float ay = sqrt(max(0.0f, 0.5f * (R[4] + 1.0f)));\n"
         "        float az = sqrt(max(0.0f, 0.5f * (R[8] + 1.0f)));\n"
         "        if (ax >= ay && ax >= az) {\n"
         "            if (R[7] - R[5] < 0.0f) ax = -ax;\n"
         "            ay = (ax != 0.0f) ? (0.5f * (R[1] + R[3]) / ax) : ay;\n"
         "            az = (ax != 0.0f) ? (0.5f * (R[2] + R[6]) / ax) : az;\n"
         "        } else if (ay >= az) {\n"
         "            if (R[2] - R[6] < 0.0f) ay = -ay;\n"
         "            ax = (ay != 0.0f) ? (0.5f * (R[1] + R[3]) / ay) : ax;\n"
         "            az = (ay != 0.0f) ? (0.5f * (R[5] + R[7]) / ay) : az;\n"
         "        } else {\n"
         "            if (R[3] - R[1] < 0.0f) az = -az;\n"
         "            ax = (az != 0.0f) ? (0.5f * (R[2] + R[6]) / az) : ax;\n"
         "            ay = (az != 0.0f) ? (0.5f * (R[5] + R[7]) / az) : ay;\n"
         "        }\n"
         "        float n = sqrt(ax * ax + ay * ay + az * az);\n"
         "        float s = (n > 1.0e-12f) ? (th / n) : 0.0f;\n"
         "        return float3(ax * s, ay * s, az * s);\n"
         "    }\n"
         "    float sc = th / (2.0f * sin(th));\n"
         "    return float3(sc * (R[7] - R[5]), sc * (R[2] - R[6]), sc * (R[3] - R[1]));\n"
         "}\n"
         "\n"
         "static inline bool link_rot_is_id(constant GpuRobModel &M, uint i) {\n"
         "    return (i < 32u) ? (((M.rot_id_lo >> i) & 1u) != 0u)\n"
         "                     : (((M.rot_id_hi >> (i - 32u)) & 1u) != 0u);\n"
         "}\n"
         "\n"
         "static inline void link_rel_pose_cs(constant GpuRobModel &M, uint i,\n"
         "                                    float qi, float c, float s,\n"
         "                                    float3 q_ang, float3 q_pos,\n"
         "                                    thread float Rr[9], thread float3 &pr) {\n"
         "    float3 pT = float3(M.p_T[i * 3u + 0u], M.p_T[i * 3u + 1u], M.p_T[i * 3u + 2u]);\n"
         "    uint jt = M.joint[i];\n"
         "    bool is_id = link_rot_is_id(M, i);\n"
         "    if (jt <= 2u) {\n"
         "        float RJ[9];\n"
         "        if (jt == 0u) {\n"
         "            RJ[0]=1.0f; RJ[1]=0.0f; RJ[2]=0.0f;\n"
         "            RJ[3]=0.0f; RJ[4]=c;    RJ[5]=-s;\n"
         "            RJ[6]=0.0f; RJ[7]=s;    RJ[8]=c;\n"
         "        } else if (jt == 1u) {\n"
         "            RJ[0]=c;    RJ[1]=0.0f; RJ[2]=s;\n"
         "            RJ[3]=0.0f; RJ[4]=1.0f; RJ[5]=0.0f;\n"
         "            RJ[6]=-s;   RJ[7]=0.0f; RJ[8]=c;\n"
         "        } else {\n"
         "            RJ[0]=c;    RJ[1]=-s;   RJ[2]=0.0f;\n"
         "            RJ[3]=s;    RJ[4]=c;    RJ[5]=0.0f;\n"
         "            RJ[6]=0.0f; RJ[7]=0.0f; RJ[8]=1.0f;\n"
         "        }\n"
         "        if (is_id) { for (uint k = 0u; k < 9u; k++) Rr[k] = RJ[k]; }\n"
         "        else { float RT[9]; for (uint k = 0u; k < 9u; k++) RT[k] = M.R_T[i*9u+k]; m3_mul(RT, RJ, Rr); }\n"
         "        pr = pT;\n"
         "    } else if (jt <= 5u) {\n"
         "        uint ax = jt - 3u;\n"
         "        if (is_id) {\n"
         "            Rr[0]=1;Rr[1]=0;Rr[2]=0;Rr[3]=0;Rr[4]=1;Rr[5]=0;Rr[6]=0;Rr[7]=0;Rr[8]=1;\n"
         "            pr = pT;\n"
         "            if (ax == 0u) pr.x += qi; else if (ax == 1u) pr.y += qi; else pr.z += qi;\n"
         "        } else {\n"
         "            for (uint k = 0u; k < 9u; k++) Rr[k] = M.R_T[i * 9u + k];\n"
         "            pr = pT + float3(Rr[ax], Rr[3u + ax], Rr[6u + ax]) * qi;\n"
         "        }\n"
         "    } else if (jt == 7u) {\n"
         "        float RJ[9];\n"
         "        so3_exp_m(q_ang, RJ);\n"
         "        if (is_id) {\n"
         "            for (uint k = 0u; k < 9u; k++) Rr[k] = RJ[k];\n"
         "            pr = pT + q_pos;\n"
         "        } else {\n"
         "            float RT[9]; for (uint k = 0u; k < 9u; k++) RT[k] = M.R_T[i*9u+k];\n"
         "            m3_mul(RT, RJ, Rr);\n"
         "            pr = pT + m3_mul_v(RT, q_pos);\n"
         "        }\n"
         "    } else {\n"
         "        for (uint k = 0u; k < 9u; k++) Rr[k] = M.R_T[i * 9u + k];\n"
         "        pr = pT;\n"
         "    }\n"
         "}\n"
         "\n"
         "static inline void link_rel_pose_dev(constant GpuRobModel &M, uint i,\n"
         "                                     const device float *q,\n"
         "                                     thread float Rr[9], thread float3 &pr) {\n"
         "    uint jt = M.joint[i];\n"
         "    int d = M.dof_off[i];\n"
         "    float qi = (jt <= 5u) ? q[d] : 0.0f;\n"
         "    float c = (jt <= 2u) ? cos(qi) : 1.0f;\n"
         "    float s = (jt <= 2u) ? sin(qi) : 0.0f;\n"
         "    float3 qa = (jt == 7u) ? float3(q[d], q[d+1], q[d+2]) : float3(0.0f);\n"
         "    float3 qp = (jt == 7u) ? float3(q[d+3], q[d+4], q[d+5]) : float3(0.0f);\n"
         "    link_rel_pose_cs(M, i, qi, c, s, qa, qp, Rr, pr);\n"
         "}\n"
         "\n"
         "static inline void link_rel_pose_tg(constant GpuRobModel &M, uint i,\n"
         "                                    const threadgroup float *q,\n"
         "                                    thread float Rr[9], thread float3 &pr) {\n"
         "    float RT[9];\n"
         "    for (uint k = 0u; k < 9u; k++) RT[k] = M.R_T[i * 9u + k];\n"
         "    float3 pT = float3(M.p_T[i * 3u + 0u], M.p_T[i * 3u + 1u], M.p_T[i * 3u + 2u]);\n"
         "    uint jt = M.joint[i];\n"
         "    int d = M.dof_off[i];\n"
         "    if (jt <= 2u) {\n"
         "        float ang = q[d];\n"
         "        float c = cos(ang), s = sin(ang);\n"
         "        float RJ[9];\n"
         "        if (jt == 0u) {\n"
         "            RJ[0]=1.0f; RJ[1]=0.0f; RJ[2]=0.0f;\n"
         "            RJ[3]=0.0f; RJ[4]=c;    RJ[5]=-s;\n"
         "            RJ[6]=0.0f; RJ[7]=s;    RJ[8]=c;\n"
         "        } else if (jt == 1u) {\n"
         "            RJ[0]=c;    RJ[1]=0.0f; RJ[2]=s;\n"
         "            RJ[3]=0.0f; RJ[4]=1.0f; RJ[5]=0.0f;\n"
         "            RJ[6]=-s;   RJ[7]=0.0f; RJ[8]=c;\n"
         "        } else {\n"
         "            RJ[0]=c;    RJ[1]=-s;   RJ[2]=0.0f;\n"
         "            RJ[3]=s;    RJ[4]=c;    RJ[5]=0.0f;\n"
         "            RJ[6]=0.0f; RJ[7]=0.0f; RJ[8]=1.0f;\n"
         "        }\n"
         "        m3_mul(RT, RJ, Rr);\n"
         "        pr = pT;\n"
         "    } else if (jt <= 5u) {\n"
         "        float qi = q[d];\n"
         "        uint ax = jt - 3u;\n"
         "        for (uint k = 0u; k < 9u; k++) Rr[k] = RT[k];\n"
         "        pr = pT + float3(RT[0u * 3u + ax], RT[1u * 3u + ax], RT[2u * 3u + ax]) * qi;\n"
         "    } else if (jt == 7u) {\n"
         "        float RJ[9];\n"
         "        so3_exp_m(float3(q[d], q[d + 1], q[d + 2]), RJ);\n"
         "        m3_mul(RT, RJ, Rr);\n"
         "        pr = pT + m3_mul_v(RT, float3(q[d + 3], q[d + 4], q[d + 5]));\n"
         "    } else {\n"
         "        for (uint k = 0u; k < 9u; k++) Rr[k] = RT[k];\n"
         "        pr = pT;\n"
         "    }\n"
         "}\n"
         "\n"
         "static inline void xform_motion_m(const thread float R[9], float3 p,\n"
         "                                  float3 wp, float3 up,\n"
         "                                  thread float3 &wc, thread float3 &uc) {\n"
         "    wc = m3_tmul_v(R, wp);\n"
         "    uc = m3_tmul_v(R, up - cross(p, wp));\n"
         "}\n"
         "\n"
         "static inline void xform_force_m(const thread float R[9], float3 p,\n"
         "                                 float3 nc, float3 lc,\n"
         "                                 thread float3 &np, thread float3 &lp) {\n"
         "    lp = m3_mul_v(R, lc);\n"
         "    np = m3_mul_v(R, nc) + cross(p, lp);\n"
         "}\n"
         "\n"
         "static inline void sym6_mul_m(const thread float s[21], float3 w, float3 u,\n"
         "                              thread float3 &n_out, thread float3 &l_out) {\n"
         "    n_out.x = s[0]*w.x + s[1]*w.y + s[2]*w.z + s[3]*u.x + s[4]*u.y + s[5]*u.z;\n"
         "    n_out.y = s[1]*w.x + s[6]*w.y + s[7]*w.z + s[8]*u.x + s[9]*u.y + s[10]*u.z;\n"
         "    n_out.z = s[2]*w.x + s[7]*w.y + s[11]*w.z + s[12]*u.x + s[13]*u.y + s[14]*u.z;\n"
         "    l_out.x = s[3]*w.x + s[8]*w.y + s[12]*w.z + s[15]*u.x + s[16]*u.y + s[17]*u.z;\n"
         "    l_out.y = s[4]*w.x + s[9]*w.y + s[13]*w.z + s[16]*u.x + s[18]*u.y + s[19]*u.z;\n"
         "    l_out.z = s[5]*w.x + s[10]*w.y + s[14]*w.z + s[17]*u.x + s[19]*u.y + s[20]*u.z;\n"
         "}\n"
         "\n"
         "static inline void xform_sym6_out(const thread float R[9], float3 p,\n"
         "                                  const thread float ic[21],\n"
         "                                  thread float io[21]) {\n"
         "    float A[9] = {ic[0], ic[1], ic[2], ic[1], ic[6], ic[7], ic[2], ic[7], ic[11]};\n"
         "    float B[9] = {ic[3], ic[4], ic[5], ic[8], ic[9], ic[10], ic[12], ic[13], ic[14]};\n"
         "    float D[9] = {ic[15], ic[16], ic[17], ic[16], ic[18], ic[19], ic[17], ic[19], ic[20]};\n"
         "    float T[9], A1[9], B1[9], D1[9];\n"
         "    m3_mul(R, A, T);\n"
         "    A1[0]=T[0]*R[0]+T[1]*R[1]+T[2]*R[2]; A1[1]=T[0]*R[3]+T[1]*R[4]+T[2]*R[5]; A1[2]=T[0]*R[6]+T[1]*R[7]+T[2]*R[8];\n"
         "    A1[3]=A1[1]; A1[4]=T[3]*R[3]+T[4]*R[4]+T[5]*R[5]; A1[5]=T[3]*R[6]+T[4]*R[7]+T[5]*R[8];\n"
         "    A1[6]=A1[2]; A1[7]=A1[5]; A1[8]=T[6]*R[6]+T[7]*R[7]+T[8]*R[8];\n"
         "    m3_mul(R, B, T);\n"
         "    for (uint r = 0u; r < 3u; r++)\n"
         "        for (uint c = 0u; c < 3u; c++)\n"
         "            B1[r*3u+c] = T[r*3u]*R[c*3u] + T[r*3u+1u]*R[c*3u+1u] + T[r*3u+2u]*R[c*3u+2u];\n"
         "    m3_mul(R, D, T);\n"
         "    D1[0]=T[0]*R[0]+T[1]*R[1]+T[2]*R[2]; D1[1]=T[0]*R[3]+T[1]*R[4]+T[2]*R[5]; D1[2]=T[0]*R[6]+T[1]*R[7]+T[2]*R[8];\n"
         "    D1[3]=D1[1]; D1[4]=T[3]*R[3]+T[4]*R[4]+T[5]*R[5]; D1[5]=T[3]*R[6]+T[4]*R[7]+T[5]*R[8];\n"
         "    D1[6]=D1[2]; D1[7]=D1[5]; D1[8]=T[6]*R[6]+T[7]*R[7]+T[8]*R[8];\n"
         "    float Bnew[9];\n"
         "    for (uint c = 0u; c < 3u; c++) {\n"
         "        float d0 = D1[c], d1 = D1[3u + c], d2 = D1[6u + c];\n"
         "        Bnew[c]      = B1[c]      + (p.y * d2 - p.z * d1);\n"
         "        Bnew[3u + c] = B1[3u + c] + (p.z * d0 - p.x * d2);\n"
         "        Bnew[6u + c] = B1[6u + c] + (p.x * d1 - p.y * d0);\n"
         "    }\n"
         "    float Anew[9];\n"
         "    for (uint r = 0u; r < 3u; r++) {\n"
         "        float b0 = B1[r*3u], b1 = B1[r*3u+1u], b2 = B1[r*3u+2u];\n"
         "        float m0 = b2 * p.y - b1 * p.z;\n"
         "        float m1 = b0 * p.z - b2 * p.x;\n"
         "        float m2 = b1 * p.x - b0 * p.y;\n"
         "        for (uint c = r; c < 3u; c++) {\n"
         "            float bn0 = Bnew[c*3u], bn1 = Bnew[c*3u+1u], bn2 = Bnew[c*3u+2u];\n"
         "            float pbt = (r == 0u) ? (p.y * bn2 - p.z * bn1)\n"
         "                      : ((r == 1u) ? (p.z * bn0 - p.x * bn2)\n"
         "                                   : (p.x * bn1 - p.y * bn0));\n"
         "            float mv = (c == 0u) ? m0 : ((c == 1u) ? m1 : m2);\n"
         "            Anew[r*3u+c] = A1[r*3u+c] + mv + pbt;\n"
         "        }\n"
         "    }\n"
         "    io[0] = Anew[0]; io[1] = Anew[1]; io[2] = Anew[2];\n"
         "    io[3] = Bnew[0]; io[4] = Bnew[1]; io[5] = Bnew[2];\n"
         "    io[6] = Anew[4]; io[7] = Anew[5];\n"
         "    io[8] = Bnew[3]; io[9] = Bnew[4]; io[10] = Bnew[5];\n"
         "    io[11] = Anew[8];\n"
         "    io[12] = Bnew[6]; io[13] = Bnew[7]; io[14] = Bnew[8];\n"
         "    io[15] = D1[0]; io[16] = D1[1]; io[17] = D1[2];\n"
         "    io[18] = D1[4]; io[19] = D1[5]; io[20] = D1[8];\n"
         "}\n"
         "\n"
         "static inline bool chol6_solve_m(const thread float s[21],\n"
         "                                 const thread float rhs[6],\n"
         "                                 thread float x[6]) {\n"
         "    float L[36];\n"
         "    for (uint k = 0u; k < 36u; k++) L[k] = 0.0f;\n"
         "    for (uint i = 0u; i < 6u; i++) {\n"
         "        for (uint j = 0u; j <= i; j++) {\n"
         "            float sum = s[SYM6_IDX[i][j]];\n"
         "            for (uint k = 0u; k < j; k++) sum -= L[i * 6u + k] * L[j * 6u + k];\n"
         "            if (i == j) {\n"
         "                if (!(sum > 1.0e-12f) || !isfinite(sum)) return false;\n"
         "                L[i * 6u + j] = sqrt(sum);\n"
         "            } else {\n"
         "                L[i * 6u + j] = sum / L[j * 6u + j];\n"
         "            }\n"
         "        }\n"
         "    }\n"
         "    float y[6];\n"
         "    for (uint i = 0u; i < 6u; i++) {\n"
         "        float sum = rhs[i];\n"
         "        for (uint k = 0u; k < i; k++) sum -= L[i * 6u + k] * y[k];\n"
         "        y[i] = sum / L[i * 6u + i];\n"
         "    }\n"
         "    for (int i = 5; i >= 0; i--) {\n"
         "        float sum = y[i];\n"
         "        for (uint k = uint(i) + 1u; k < 6u; k++) sum -= L[k * 6u + uint(i)] * x[k];\n"
         "        x[i] = sum / L[uint(i) * 6u + uint(i)];\n"
         "    }\n"
         "    return true;\n"
         "}\n"
         "\n"
         "static inline uint check_vec_dev(const device float *v, uint n) {\n"
         "    uint bits = 0u;\n"
         "    for (uint i = 0u; i < n; i++) {\n"
         "        float x = v[i];\n"
         "        if (!isfinite(x)) bits |= 1u;\n"
         "        else if (fabs(x) > MAX_STATE_VAL) bits |= 2u;\n"
         "    }\n"
         "    return bits;\n"
         "}\n"
         "\n"
         "// ---------------------------------------------------------------------------\n"
         "// Kernel: Zero & Finalize Summary\n"
         "// ---------------------------------------------------------------------------\n"
         "\n"
         "kernel void rob_zero_u32(device uint *buf [[buffer(0)]],\n"
         "                         constant uint &count [[buffer(1)]],\n"
         "                         uint gid [[thread_position_in_grid]]) {\n"
         "    if (gid < count) buf[gid] = 0u;\n"
         "}\n"
         "\n"
         "kernel void rob_finalize_summary_f32(\n"
         "    const device uint *err_flag [[buffer(0)]],\n"
         "    const device uint *aux_u32 [[buffer(1)]],\n"
         "    const device float *aux_f32 [[buffer(2)]],\n"
         "    device float *summary_out [[buffer(3)]],\n"
         "    constant GpuRobSumP &P [[buffer(4)]],\n"
         "    uint gid [[thread_position_in_grid]]) {\n"
         "    if (gid > 0u) return;\n"
         "    uint ef = err_flag[0];\n"
         "    float err_code = (ef & 1u) ? 1.0f : ((ef & 2u) ? 2.0f : 0.0f);\n"
         "    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;\n"
         "    if (P.mode == 1u) {\n"
         "        uint act_tot = 0u;\n"
         "        for (uint b = 0u; b < P.b_count; b++) act_tot += aux_u32[b];\n"
         "        s0 = float(act_tot);\n"
         "    } else if (P.mode == 2u) {\n"
         "        float csum_hi = 0.0f, csum_lo = 0.0f, cmax = 0.0f;\n"
         "        uint conv = 0u;\n"
         "        for (uint b = 0u; b < P.b_count; b++) {\n"
         "            float c = aux_f32[b];\n"
         "            if (isfinite(c)) {\n"
         "                float s = csum_hi + c;\n"
         "                float bb = s - csum_hi;\n"
         "                float e = (csum_hi - (s - bb)) + (c - bb);\n"
         "                csum_hi = s;\n"
         "                csum_lo += e;\n"
         "                if (c > cmax) cmax = c;\n"
         "            }\n"
         "            conv += aux_u32[b];\n"
         "        }\n"
         "        if (P.b_count > 0u) {\n"
         "            float bh = float(P.b_count & 0xFFFF0000u);\n"
         "            float bl = float(P.b_count & 0x0000FFFFu);\n"
         "            float n_hi = bh + bl;\n"
         "            float n_lo = (bh - n_hi) + bl;\n"
         "            float q = csum_hi / n_hi;\n"
         "            float r = fma(-q, n_hi, csum_hi) + (csum_lo - q * n_lo);\n"
         "            s0 = q + r / n_hi;\n"
         "        }\n"
         "        s1 = cmax;\n"
         "        s2 = float(conv);\n"
         "    }\n"
         "    summary_out[0] = s0;\n"
         "    summary_out[1] = s1;\n"
         "    summary_out[2] = s2;\n"
         "    summary_out[3] = err_code;\n"
         "}\n"
         "\n"
         "// ---------------------------------------------------------------------------\n"
         "// Pillar 1A: Batched FK + World Geometric Jacobian\n"
         "// ---------------------------------------------------------------------------\n"
         "\n"
         "kernel void rob_fk_jac_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_all [[buffer(1)]],\n"
         "    const device float *qd_all [[buffer(2)]],\n"
         "    device float *pos_all [[buffer(3)]],\n"
         "    device float *rot_all [[buffer(4)]],\n"
         "    device float *vel_all [[buffer(5)]],\n"
         "    device float *jac_all [[buffer(6)]],\n"
         "    device atomic_uint *err_flag [[buffer(7)]],\n"
         "    constant GpuRobFkP &P [[buffer(8)]],\n"
         "    uint gid [[thread_position_in_grid]]) {\n"
         "    if (gid >= P.b_count) return;\n"
         "    const uint b = P.b_start + gid;\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q = q_all + ulong(b) * nd;\n"
         "    const device float *qd = qd_all + ulong(b) * nd;\n"
         "    uint eb = check_vec_dev(q, nd);\n"
         "    if (P.has_vel != 0u) eb |= check_vec_dev(qd, nd);\n"
         "    if (eb != 0u) {\n"
         "        atomic_fetch_or_explicit(err_flag, eb, memory_order_relaxed);\n"
         "        return;\n"
         "    }\n"
         "\n"
         "    device float *pos_o = pos_all + ulong(b) * nl * 3u;\n"
         "    device float *rot_o = rot_all + ulong(b) * nl * 9u;\n"
         "    device float *vel_o = vel_all + ulong(b) * nl * 6u;\n"
         "    device float *jac_o = jac_all + ulong(b) * 6u * nd;\n"
         "\n"
         "    for (uint i = 0u; i < nl; i++) {\n"
         "        float Rr[9], Rw[9];\n"
         "        float3 pr, pw;\n"
         "        link_rel_pose_dev(M, i, q, Rr, pr);\n"
         "        int p = M.parent[i];\n"
         "        if (p < 0) {\n"
         "            for (uint k = 0u; k < 9u; k++) Rw[k] = Rr[k];\n"
         "            pw = pr;\n"
         "        } else {\n"
         "            float Rp[9];\n"
         "            for (uint k = 0u; k < 9u; k++) Rp[k] = rot_o[uint(p) * 9u + k];\n"
         "            float3 pp = float3(pos_o[uint(p) * 3u], pos_o[uint(p) * 3u + 1u],\n"
         "                               pos_o[uint(p) * 3u + 2u]);\n"
         "            m3_mul(Rp, Rr, Rw);\n"
         "            pw = pp + m3_mul_v(Rp, pr);\n"
         "        }\n"
         "        pos_o[i * 3u + 0u] = pw.x;\n"
         "        pos_o[i * 3u + 1u] = pw.y;\n"
         "        pos_o[i * 3u + 2u] = pw.z;\n"
         "        for (uint k = 0u; k < 9u; k++) rot_o[i * 9u + k] = Rw[k];\n"
         "\n"
         "        if (P.has_vel != 0u) {\n"
         "            float3 wc = float3(0.0f), uc = float3(0.0f);\n"
         "            if (p >= 0) {\n"
         "                float3 wp = float3(vel_o[uint(p)*6u], vel_o[uint(p)*6u+1u], vel_o[uint(p)*6u+2u]);\n"
         "                float3 up = float3(vel_o[uint(p)*6u+3u], vel_o[uint(p)*6u+4u], vel_o[uint(p)*6u+5u]);\n"
         "                xform_motion_m(Rr, pr, wp, up, wc, uc);\n"
         "            }\n"
         "            uint jt = M.joint[i];\n"
         "            int d = M.dof_off[i];\n"
         "            if (jt == 0u) wc.x += qd[d];\n"
         "            else if (jt == 1u) wc.y += qd[d];\n"
         "            else if (jt == 2u) wc.z += qd[d];\n"
         "            else if (jt == 3u) uc.x += qd[d];\n"
         "            else if (jt == 4u) uc.y += qd[d];\n"
         "            else if (jt == 5u) uc.z += qd[d];\n"
         "            else if (jt == 7u) {\n"
         "                wc += float3(qd[d], qd[d+1], qd[d+2]);\n"
         "                uc += float3(qd[d+3], qd[d+4], qd[d+5]);\n"
         "            }\n"
         "            vel_o[i*6u+0u] = wc.x; vel_o[i*6u+1u] = wc.y; vel_o[i*6u+2u] = wc.z;\n"
         "            vel_o[i*6u+3u] = uc.x; vel_o[i*6u+4u] = uc.y; vel_o[i*6u+5u] = uc.z;\n"
         "        }\n"
         "    }\n"
         "\n"
         "    for (uint k = 0u; k < 6u * nd; k++) jac_o[k] = 0.0f;\n"
         "    float Ree[9];\n"
         "    for (uint k = 0u; k < 9u; k++) Ree[k] = rot_o[P.ee_link * 9u + k];\n"
         "    float3 pee = float3(pos_o[P.ee_link*3u], pos_o[P.ee_link*3u+1u], pos_o[P.ee_link*3u+2u])\n"
         "               + m3_mul_v(Ree, float3(P.ee_off[0], P.ee_off[1], P.ee_off[2]));\n"
         "    int cur = int(P.ee_link);\n"
         "    while (cur >= 0) {\n"
         "        uint k = uint(cur);\n"
         "        uint jt = M.joint[k];\n"
         "        int d = M.dof_off[k];\n"
         "        float3 pk = float3(pos_o[k*3u], pos_o[k*3u+1u], pos_o[k*3u+2u]);\n"
         "        if (jt <= 2u) {\n"
         "            float3 aw = float3(rot_o[k*9u + jt], rot_o[k*9u + 3u + jt], rot_o[k*9u + 6u + jt]);\n"
         "            float3 vl = cross(aw, pee - pk);\n"
         "            jac_o[0u*nd + uint(d)] = aw.x; jac_o[1u*nd + uint(d)] = aw.y; jac_o[2u*nd + uint(d)] = aw.z;\n"
         "            jac_o[3u*nd + uint(d)] = vl.x; jac_o[4u*nd + uint(d)] = vl.y; jac_o[5u*nd + uint(d)] = vl.z;\n"
         "        } else if (jt <= 5u) {\n"
         "            uint ax = jt - 3u;\n"
         "            jac_o[3u*nd + uint(d)] = rot_o[k*9u + ax];\n"
         "            jac_o[4u*nd + uint(d)] = rot_o[k*9u + 3u + ax];\n"
         "            jac_o[5u*nd + uint(d)] = rot_o[k*9u + 6u + ax];\n"
         "        } else if (jt == 7u) {\n"
         "            float3 r = pee - pk;\n"
         "            for (uint ax = 0u; ax < 3u; ax++) {\n"
         "                float3 col = float3(rot_o[k*9u + ax], rot_o[k*9u + 3u + ax], rot_o[k*9u + 6u + ax]);\n"
         "                float3 vl = cross(col, r);\n"
         "                uint ca = uint(d) + ax, cl = uint(d) + 3u + ax;\n"
         "                jac_o[0u*nd + ca] = col.x; jac_o[1u*nd + ca] = col.y; jac_o[2u*nd + ca] = col.z;\n"
         "                jac_o[3u*nd + ca] = vl.x;  jac_o[4u*nd + ca] = vl.y;  jac_o[5u*nd + ca] = vl.z;\n"
         "                jac_o[3u*nd + cl] = col.x; jac_o[4u*nd + cl] = col.y; jac_o[5u*nd + cl] = col.z;\n"
         "            }\n"
         "        }\n"
         "        cur = M.parent[k];\n"
         "    }\n"
         "}\n"
         "\n"
         "// ---------------------------------------------------------------------------\n"
         "// Pillar 1B: Batched RNEA (Depth-Parallel 1-Simdgroup/Robot & General)\n"
         "// ---------------------------------------------------------------------------\n"
         "\n"
         "kernel void rob_rnea_sg32_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_all [[buffer(1)]],\n"
         "    const device float *qd_all [[buffer(2)]],\n"
         "    const device float *qdd_all [[buffer(3)]],\n"
         "    const device float *fext_all [[buffer(4)]],\n"
         "    device float *tau_all [[buffer(5)]],\n"
         "    device atomic_uint *err_flag [[buffer(6)]],\n"
         "    constant GpuRobDynP &P [[buffer(7)]],\n"
         "    uint tgid [[threadgroup_position_in_grid]],\n"
         "    uint lid [[thread_position_in_threadgroup]],\n"
         "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
         "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
         "    // 4 simdgroups (128 threads) per TG = 4 robots/TG; 9 KiB TG SRAM total.\n"
         "    threadgroup float s_v[4][32][6];\n"
         "    threadgroup float s_a[4][32][6];\n"
         "    threadgroup float s_f[4][32][6];\n"
         "\n"
         "    const uint local_b = tgid * 4u + sg_id;\n"
         "    const bool valid_b = (local_b < P.b_count);\n"
         "    const uint b = P.b_start + (valid_b ? local_b : 0u);\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q = q_all + ulong(b) * nd;\n"
         "    const device float *qd = qd_all + ulong(b) * nd;\n"
         "    const device float *qdd = qdd_all + ulong(b) * nd;\n"
         "    device float *tau_o = tau_all + ulong(b) * nd;\n"
         "\n"
         "    // Uniform validation across all 32 simdgroup threads (zero divergent shuffles).\n"
         "    uint my_eb = 0u;\n"
         "    if (valid_b) {\n"
         "        for (uint d = sg_tid; d < nd; d += 32u) {\n"
         "            float x0 = q[d], x1 = qd[d], x2 = qdd[d];\n"
         "            if (!isfinite(x0) || !isfinite(x1) || !isfinite(x2)) my_eb |= 1u;\n"
         "            else if (fabs(x0) > MAX_STATE_VAL || fabs(x1) > MAX_STATE_VAL ||\n"
         "                     fabs(x2) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        }\n"
         "        if (P.has_fext != 0u && sg_tid < nl) {\n"
         "            const device float *fe = fext_all + ulong(b) * nl * 6u + sg_tid * 6u;\n"
         "            for (uint k = 0u; k < 6u; k++) {\n"
         "                if (!isfinite(fe[k])) my_eb |= 1u;\n"
         "                else if (fabs(fe[k]) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "            }\n"
         "        }\n"
         "    }\n"
         "    const uint sg_eb = simd_or(my_eb);\n"
         "    if (sg_eb != 0u) {\n"
         "        if (valid_b && sg_tid == 0u) {\n"
         "            atomic_fetch_or_explicit(err_flag, sg_eb, memory_order_relaxed);\n"
         "        }\n"
         "        return;\n"
         "    }\n"
         "    if (!valid_b) return;\n"
         "\n"
         "    float Rr[9];\n"
         "    float3 pr = float3(0.0f);\n"
         "    float3 vj_w = float3(0.0f), vj_u = float3(0.0f);\n"
         "    float3 aj_w = float3(0.0f), aj_u = float3(0.0f);\n"
         "    uint jt = 6u;\n"
         "    int dof = -1;\n"
         "    int par = -1;\n"
         "    uint my_depth = 0u;\n"
         "\n"
         "    if (sg_tid < nl) {\n"
         "        jt = M.joint[sg_tid];\n"
         "        dof = M.dof_off[sg_tid];\n"
         "        par = M.parent[sg_tid];\n"
         "        my_depth = M.depth[sg_tid];\n"
         "        link_rel_pose_dev(M, sg_tid, q, Rr, pr);\n"
         "        if (jt == 0u)      { vj_w.x = qd[dof]; aj_w.x = qdd[dof]; }\n"
         "        else if (jt == 1u) { vj_w.y = qd[dof]; aj_w.y = qdd[dof]; }\n"
         "        else if (jt == 2u) { vj_w.z = qd[dof]; aj_w.z = qdd[dof]; }\n"
         "        else if (jt == 3u) { vj_u.x = qd[dof]; aj_u.x = qdd[dof]; }\n"
         "        else if (jt == 4u) { vj_u.y = qd[dof]; aj_u.y = qdd[dof]; }\n"
         "        else if (jt == 5u) { vj_u.z = qd[dof]; aj_u.z = qdd[dof]; }\n"
         "        else if (jt == 7u) {\n"
         "            vj_w = float3(qd[dof], qd[dof+1], qd[dof+2]);\n"
         "            vj_u = float3(qd[dof+3], qd[dof+4], qd[dof+5]);\n"
         "            aj_w = float3(qdd[dof], qdd[dof+1], qdd[dof+2]);\n"
         "            aj_u = float3(qdd[dof+3], qdd[dof+4], qdd[dof+5]);\n"
         "        }\n"
         "    }\n"
         "\n"
         "    float3 vw = float3(0.0f), vu = float3(0.0f);\n"
         "    float3 aw = float3(0.0f), au = float3(0.0f);\n"
         "    const float3 a0u = float3(-M.grav[0], -M.grav[1], -M.grav[2]);\n"
         "\n"
         "    // Forward kinematics & accelerations level by tree depth.\n"
         "    for (uint dep = 0u; dep <= M.max_depth; dep++) {\n"
         "        if (sg_tid < nl && my_depth == dep) {\n"
         "            if (par < 0) {\n"
         "                vw = vj_w;\n"
         "                vu = vj_u;\n"
         "                xform_motion_m(Rr, pr, float3(0.0f), a0u, aw, au);\n"
         "                aw += aj_w;\n"
         "                au += aj_u;\n"
         "            } else {\n"
         "                float3 vpw = float3(s_v[sg_id][par][0], s_v[sg_id][par][1], s_v[sg_id][par][2]);\n"
         "                float3 vpu = float3(s_v[sg_id][par][3], s_v[sg_id][par][4], s_v[sg_id][par][5]);\n"
         "                float3 apw = float3(s_a[sg_id][par][0], s_a[sg_id][par][1], s_a[sg_id][par][2]);\n"
         "                float3 apu = float3(s_a[sg_id][par][3], s_a[sg_id][par][4], s_a[sg_id][par][5]);\n"
         "                float3 vxw, vxu, axw, axu;\n"
         "                xform_motion_m(Rr, pr, vpw, vpu, vxw, vxu);\n"
         "                vw = vxw + vj_w;\n"
         "                vu = vxu + vj_u;\n"
         "                xform_motion_m(Rr, pr, apw, apu, axw, axu);\n"
         "                aw = axw + cross(vw, vj_w) + aj_w;\n"
         "                au = axu + cross(vw, vj_u) + cross(vu, vj_w) + aj_u;\n"
         "            }\n"
         "            s_v[sg_id][sg_tid][0] = vw.x; s_v[sg_id][sg_tid][1] = vw.y; s_v[sg_id][sg_tid][2] = vw.z;\n"
         "            s_v[sg_id][sg_tid][3] = vu.x; s_v[sg_id][sg_tid][4] = vu.y; s_v[sg_id][sg_tid][5] = vu.z;\n"
         "            s_a[sg_id][sg_tid][0] = aw.x; s_a[sg_id][sg_tid][1] = aw.y; s_a[sg_id][sg_tid][2] = aw.z;\n"
         "            s_a[sg_id][sg_tid][3] = au.x; s_a[sg_id][sg_tid][4] = au.y; s_a[sg_id][sg_tid][5] = au.z;\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "    }\n"
         "\n"
         "    // All links compute body spatial force in parallel.\n"
         "    float3 fn = float3(0.0f), fl = float3(0.0f);\n"
         "    if (sg_tid < nl) {\n"
         "        float Is[21];\n"
         "        for (uint k = 0u; k < 21u; k++) Is[k] = M.I_sym[sg_tid * 21u + k];\n"
         "        float3 Ian, Ial, Ivn, Ivl;\n"
         "        sym6_mul_m(Is, aw, au, Ian, Ial);\n"
         "        sym6_mul_m(Is, vw, vu, Ivn, Ivl);\n"
         "        fn = Ian + cross(vw, Ivn) + cross(vu, Ivl);\n"
         "        fl = Ial + cross(vw, Ivl);\n"
         "        if (P.has_fext != 0u) {\n"
         "            const device float *fe = fext_all + ulong(b) * nl * 6u + sg_tid * 6u;\n"
         "            fn -= float3(fe[0], fe[1], fe[2]);\n"
         "            fl -= float3(fe[3], fe[4], fe[5]);\n"
         "        }\n"
         "        s_f[sg_id][sg_tid][0] = fn.x; s_f[sg_id][sg_tid][1] = fn.y; s_f[sg_id][sg_tid][2] = fn.z;\n"
         "        s_f[sg_id][sg_tid][3] = fl.x; s_f[sg_id][sg_tid][4] = fl.y; s_f[sg_id][sg_tid][5] = fl.z;\n"
         "    }\n"
         "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "    // Backward force accumulation by tree depth (reuse s_a as child->parent force slot).\n"
         "    for (int dep = int(M.max_depth); dep >= 0; dep--) {\n"
         "        if (sg_tid < nl && int(my_depth) == dep) {\n"
         "            // Sum transformed forces from all children (computed at dep + 1).\n"
         "            int ch = M.first_child[sg_tid];\n"
         "            while (ch >= 0) {\n"
         "                fn += float3(s_a[sg_id][ch][0], s_a[sg_id][ch][1], s_a[sg_id][ch][2]);\n"
         "                fl += float3(s_a[sg_id][ch][3], s_a[sg_id][ch][4], s_a[sg_id][ch][5]);\n"
         "                ch = M.next_sibling[ch];\n"
         "            }\n"
         "            if (jt <= 5u) {\n"
         "                float fj = (jt == 0u) ? fn.x : ((jt == 1u) ? fn.y : ((jt == 2u) ? fn.z :\n"
         "                           ((jt == 3u) ? fl.x : ((jt == 4u) ? fl.y : fl.z))));\n"
         "                float tv = fj + M.arm[sg_tid] * qdd[dof] + M.damp[sg_tid] * qd[dof];\n"
         "                if (!isfinite(tv)) {\n"
         "                    atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "                }\n"
         "                tau_o[dof] = tv;\n"
         "            } else if (jt == 7u) {\n"
         "                float fv[6] = {fn.x, fn.y, fn.z, fl.x, fl.y, fl.z};\n"
         "                for (uint k = 0u; k < 6u; k++) {\n"
         "                    float tv = fv[k] + M.arm[sg_tid] * qdd[dof + int(k)] +\n"
         "                               M.damp[sg_tid] * qd[dof + int(k)];\n"
         "                    if (!isfinite(tv)) {\n"
         "                        atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "                    }\n"
         "                    tau_o[dof + int(k)] = tv;\n"
         "                }\n"
         "            }\n"
         "            if (par >= 0) {\n"
         "                float3 np, lp;\n"
         "                xform_force_m(Rr, pr, fn, fl, np, lp);\n"
         "                s_a[sg_id][sg_tid][0] = np.x; s_a[sg_id][sg_tid][1] = np.y; s_a[sg_id][sg_tid][2] = np.z;\n"
         "                s_a[sg_id][sg_tid][3] = lp.x; s_a[sg_id][sg_tid][4] = lp.y; s_a[sg_id][sg_tid][5] = lp.z;\n"
         "            }\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "    }\n"
         "    (void)lid;\n"
         "}\n"
         "\n"
         "kernel void rob_rnea_t1_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_all [[buffer(1)]],\n"
         "    const device float *qd_all [[buffer(2)]],\n"
         "    const device float *qdd_all [[buffer(3)]],\n"
         "    const device float *fext_all [[buffer(4)]],\n"
         "    device float *tau_all [[buffer(5)]],\n"
         "    device atomic_uint *err_flag [[buffer(6)]],\n"
         "    constant GpuRobDynP &P [[buffer(7)]],\n"
         "    uint gid [[thread_position_in_grid]]) {\n"
         "    if (gid >= P.b_count) return;\n"
         "    const uint b = P.b_start + gid;\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q = q_all + ulong(b) * nd;\n"
         "    const device float *qd = qd_all + ulong(b) * nd;\n"
         "    const device float *qdd = qdd_all + ulong(b) * nd;\n"
         "    uint eb = check_vec_dev(q, nd) | check_vec_dev(qd, nd) | check_vec_dev(qdd, nd);\n"
         "    if (P.has_fext != 0u) eb |= check_vec_dev(fext_all + ulong(b) * nl * 6u, nl * 6u);\n"
         "    if (eb != 0u) {\n"
         "        atomic_fetch_or_explicit(err_flag, eb, memory_order_relaxed);\n"
         "        return;\n"
         "    }\n"
         "\n"
         "    float v_w[MAX_LINKS * 3u], v_u[MAX_LINKS * 3u];\n"
         "    float a_w[MAX_LINKS * 3u], a_u[MAX_LINKS * 3u];\n"
         "    float f_n[MAX_LINKS * 3u], f_l[MAX_LINKS * 3u];\n"
         "    const float3 a0u = float3(-M.grav[0], -M.grav[1], -M.grav[2]);\n"
         "\n"
         "    for (uint i = 0u; i < nl; i++) {\n"
         "        float Rr[9];\n"
         "        float3 pr;\n"
         "        link_rel_pose_dev(M, i, q, Rr, pr);\n"
         "        int p = M.parent[i];\n"
         "        uint jt = M.joint[i];\n"
         "        int d = M.dof_off[i];\n"
         "        float3 vjw = float3(0.0f), vju = float3(0.0f);\n"
         "        float3 ajw = float3(0.0f), aju = float3(0.0f);\n"
         "        if (jt == 0u)      { vjw.x = qd[d]; ajw.x = qdd[d]; }\n"
         "        else if (jt == 1u) { vjw.y = qd[d]; ajw.y = qdd[d]; }\n"
         "        else if (jt == 2u) { vjw.z = qd[d]; ajw.z = qdd[d]; }\n"
         "        else if (jt == 3u) { vju.x = qd[d]; aju.x = qdd[d]; }\n"
         "        else if (jt == 4u) { vju.y = qd[d]; aju.y = qdd[d]; }\n"
         "        else if (jt == 5u) { vju.z = qd[d]; aju.z = qdd[d]; }\n"
         "        else if (jt == 7u) {\n"
         "            vjw = float3(qd[d], qd[d+1], qd[d+2]);\n"
         "            vju = float3(qd[d+3], qd[d+4], qd[d+5]);\n"
         "            ajw = float3(qdd[d], qdd[d+1], qdd[d+2]);\n"
         "            aju = float3(qdd[d+3], qdd[d+4], qdd[d+5]);\n"
         "        }\n"
         "        float3 vw, vu, aw, au;\n"
         "        if (p < 0) {\n"
         "            vw = vjw; vu = vju;\n"
         "            xform_motion_m(Rr, pr, float3(0.0f), a0u, aw, au);\n"
         "            aw += ajw; au += aju;\n"
         "        } else {\n"
         "            uint pu = uint(p) * 3u;\n"
         "            float3 vpw = float3(v_w[pu], v_w[pu+1u], v_w[pu+2u]);\n"
         "            float3 vpu = float3(v_u[pu], v_u[pu+1u], v_u[pu+2u]);\n"
         "            float3 apw = float3(a_w[pu], a_w[pu+1u], a_w[pu+2u]);\n"
         "            float3 apu = float3(a_u[pu], a_u[pu+1u], a_u[pu+2u]);\n"
         "            float3 vxw, vxu, axw, axu;\n"
         "            xform_motion_m(Rr, pr, vpw, vpu, vxw, vxu);\n"
         "            vw = vxw + vjw; vu = vxu + vju;\n"
         "            xform_motion_m(Rr, pr, apw, apu, axw, axu);\n"
         "            aw = axw + cross(vw, vjw) + ajw;\n"
         "            au = axu + cross(vw, vju) + cross(vu, vjw) + aju;\n"
         "        }\n"
         "        uint iu = i * 3u;\n"
         "        v_w[iu]=vw.x; v_w[iu+1u]=vw.y; v_w[iu+2u]=vw.z;\n"
         "        v_u[iu]=vu.x; v_u[iu+1u]=vu.y; v_u[iu+2u]=vu.z;\n"
         "        a_w[iu]=aw.x; a_w[iu+1u]=aw.y; a_w[iu+2u]=aw.z;\n"
         "        a_u[iu]=au.x; a_u[iu+1u]=au.y; a_u[iu+2u]=au.z;\n"
         "\n"
         "        float Is[21];\n"
         "        for (uint k = 0u; k < 21u; k++) Is[k] = M.I_sym[i * 21u + k];\n"
         "        float3 Ian, Ial, Ivn, Ivl;\n"
         "        sym6_mul_m(Is, aw, au, Ian, Ial);\n"
         "        sym6_mul_m(Is, vw, vu, Ivn, Ivl);\n"
         "        float3 fn = Ian + cross(vw, Ivn) + cross(vu, Ivl);\n"
         "        float3 fl = Ial + cross(vw, Ivl);\n"
         "        if (P.has_fext != 0u) {\n"
         "            const device float *fe = fext_all + ulong(b) * nl * 6u + i * 6u;\n"
         "            fn -= float3(fe[0], fe[1], fe[2]);\n"
         "            fl -= float3(fe[3], fe[4], fe[5]);\n"
         "        }\n"
         "        f_n[iu]=fn.x; f_n[iu+1u]=fn.y; f_n[iu+2u]=fn.z;\n"
         "        f_l[iu]=fl.x; f_l[iu+1u]=fl.y; f_l[iu+2u]=fl.z;\n"
         "    }\n"
         "\n"
         "    device float *tau_o = tau_all + ulong(b) * nd;\n"
         "    for (int ii = int(nl) - 1; ii >= 0; ii--) {\n"
         "        uint i = uint(ii);\n"
         "        uint iu = i * 3u;\n"
         "        float3 fn = float3(f_n[iu], f_n[iu+1u], f_n[iu+2u]);\n"
         "        float3 fl = float3(f_l[iu], f_l[iu+1u], f_l[iu+2u]);\n"
         "        uint jt = M.joint[i];\n"
         "        int d = M.dof_off[i];\n"
         "        if (jt <= 5u) {\n"
         "            float fj = (jt == 0u) ? fn.x : ((jt == 1u) ? fn.y : ((jt == 2u) ? fn.z :\n"
         "                       ((jt == 3u) ? fl.x : ((jt == 4u) ? fl.y : fl.z))));\n"
         "            float tv = fj + M.arm[i] * qdd[d] + M.damp[i] * qd[d];\n"
         "            if (!isfinite(tv)) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "            tau_o[d] = tv;\n"
         "        } else if (jt == 7u) {\n"
         "            float fv[6] = {fn.x, fn.y, fn.z, fl.x, fl.y, fl.z};\n"
         "            for (uint k = 0u; k < 6u; k++) {\n"
         "                float tv = fv[k] + M.arm[i] * qdd[d+int(k)] + M.damp[i] * qd[d+int(k)];\n"
         "                if (!isfinite(tv)) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "                tau_o[d+int(k)] = tv;\n"
         "            }\n"
         "        }\n"
         "        int p = M.parent[i];\n"
         "        if (p >= 0) {\n"
         "            float Rr[9];\n"
         "            float3 pr, np, lp;\n"
         "            link_rel_pose_dev(M, i, q, Rr, pr);\n"
         "            xform_force_m(Rr, pr, fn, fl, np, lp);\n"
         "            uint pu = uint(p) * 3u;\n"
         "            f_n[pu]+=np.x; f_n[pu+1u]+=np.y; f_n[pu+2u]+=np.z;\n"
         "            f_l[pu]+=lp.x; f_l[pu+1u]+=lp.y; f_l[pu+2u]+=lp.z;\n"
         "        }\n"
         "    }\n"
         "}\n"
         "\n"
         "// ---------------------------------------------------------------------------\n"
         "// Pillar 2A: Batched CRBA (Parallel-Column 1-Simdgroup/Robot & General)\n"
         "// ---------------------------------------------------------------------------\n"
         "\n"
         "kernel void rob_crba_sg32_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_all [[buffer(1)]],\n"
         "    device float *m_all [[buffer(2)]],\n"
         "    device atomic_uint *err_flag [[buffer(3)]],\n"
         "    constant GpuRobDynP &P [[buffer(4)]],\n"
         "    uint tgid [[threadgroup_position_in_grid]],\n"
         "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
         "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
         "    // 2 simdgroups (64 threads) per TG = 2 robots/TG; 13.8 KiB TG SRAM.\n"
         "    threadgroup float s_Ic[2][32][21];\n"
         "    threadgroup float s_tmp[2][32][21];\n"
         "    threadgroup float s_Rr[2][32][9];\n"
         "    threadgroup float s_pr[2][32][3];\n"
         "\n"
         "    const uint local_b = tgid * 2u + sg_id;\n"
         "    const bool valid_b = (local_b < P.b_count);\n"
         "    const uint b = P.b_start + (valid_b ? local_b : 0u);\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q = q_all + ulong(b) * nd;\n"
         "\n"
         "    uint my_eb = 0u;\n"
         "    if (valid_b) {\n"
         "        for (uint d = sg_tid; d < nd; d += 32u) {\n"
         "            float x = q[d];\n"
         "            if (!isfinite(x)) my_eb |= 1u;\n"
         "            else if (fabs(x) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        }\n"
         "    }\n"
         "    const uint sg_eb = simd_or(my_eb);\n"
         "    if (sg_eb != 0u) {\n"
         "        if (valid_b && sg_tid == 0u) {\n"
         "            atomic_fetch_or_explicit(err_flag, sg_eb, memory_order_relaxed);\n"
         "        }\n"
         "        return;\n"
         "    }\n"
         "    if (!valid_b) return;\n"
         "\n"
         "    device float *mo = m_all + ulong(b) * nd * nd;\n"
         "    for (uint k = sg_tid; k < nd * nd; k += 32u) mo[k] = 0.0f;\n"
         "\n"
         "    float Rr[9];\n"
         "    float3 pr = float3(0.0f);\n"
         "    uint my_depth = 0u;\n"
         "    int par = -1;\n"
         "    if (sg_tid < nl) {\n"
         "        my_depth = M.depth[sg_tid];\n"
         "        par = M.parent[sg_tid];\n"
         "        link_rel_pose_dev(M, sg_tid, q, Rr, pr);\n"
         "        for (uint k = 0u; k < 9u; k++) s_Rr[sg_id][sg_tid][k] = Rr[k];\n"
         "        s_pr[sg_id][sg_tid][0] = pr.x; s_pr[sg_id][sg_tid][1] = pr.y; s_pr[sg_id][sg_tid][2] = pr.z;\n"
         "        for (uint k = 0u; k < 21u; k++) s_Ic[sg_id][sg_tid][k] = M.I_sym[sg_tid * 21u + k];\n"
         "    }\n"
         "    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
         "\n"
         "    for (int dep = int(M.max_depth); dep >= 0; dep--) {\n"
         "        if (sg_tid < nl && int(my_depth) == dep) {\n"
         "            float ic_loc[21];\n"
         "            for (uint k = 0u; k < 21u; k++) ic_loc[k] = s_Ic[sg_id][sg_tid][k];\n"
         "            int ch = M.first_child[sg_tid];\n"
         "            while (ch >= 0) {\n"
         "                for (uint k = 0u; k < 21u; k++) ic_loc[k] += s_tmp[sg_id][ch][k];\n"
         "                ch = M.next_sibling[ch];\n"
         "            }\n"
         "            for (uint k = 0u; k < 21u; k++) s_Ic[sg_id][sg_tid][k] = ic_loc[k];\n"
         "            if (par >= 0) {\n"
         "                float io[21];\n"
         "                xform_sym6_out(Rr, pr, ic_loc, io);\n"
         "                for (uint k = 0u; k < 21u; k++) s_tmp[sg_id][sg_tid][k] = io[k];\n"
         "            }\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "    }\n"
         "\n"
         "    // All links fill their columns of M(q) simultaneously in parallel!\n"
         "    if (sg_tid < nl) {\n"
         "        uint jt = M.joint[sg_tid];\n"
         "        int di = M.dof_off[sg_tid];\n"
         "        if (jt <= 5u) {\n"
         "            float F[6];\n"
         "            for (uint r = 0u; r < 6u; r++) F[r] = s_Ic[sg_id][sg_tid][SYM6_IDX[r][jt]];\n"
         "            mo[uint(di) * nd + uint(di)] = F[jt] + M.arm[sg_tid];\n"
         "            float3 fn = float3(F[0], F[1], F[2]);\n"
         "            float3 fl = float3(F[3], F[4], F[5]);\n"
         "            int j = int(sg_tid);\n"
         "            while (M.parent[j] >= 0) {\n"
         "                float Rj[9];\n"
         "                for (uint k = 0u; k < 9u; k++) Rj[k] = s_Rr[sg_id][j][k];\n"
         "                float3 pj = float3(s_pr[sg_id][j][0], s_pr[sg_id][j][1], s_pr[sg_id][j][2]);\n"
         "                float3 np, lp;\n"
         "                xform_force_m(Rj, pj, fn, fl, np, lp);\n"
         "                fn = np; fl = lp;\n"
         "                j = M.parent[j];\n"
         "                uint jtj = M.joint[j];\n"
         "                int dj = M.dof_off[j];\n"
         "                if (jtj <= 5u) {\n"
         "                    float val = (jtj == 0u) ? fn.x : ((jtj == 1u) ? fn.y : ((jtj == 2u) ? fn.z :\n"
         "                                ((jtj == 3u) ? fl.x : ((jtj == 4u) ? fl.y : fl.z))));\n"
         "                    mo[uint(di) * nd + uint(dj)] = val;\n"
         "                    mo[uint(dj) * nd + uint(di)] = val;\n"
         "                } else if (jtj == 7u) {\n"
         "                    float fv[6] = {fn.x, fn.y, fn.z, fl.x, fl.y, fl.z};\n"
         "                    for (uint k = 0u; k < 6u; k++) {\n"
         "                        mo[uint(di) * nd + uint(dj) + k] = fv[k];\n"
         "                        mo[(uint(dj) + k) * nd + uint(di)] = fv[k];\n"
         "                    }\n"
         "                }\n"
         "            }\n"
         "        } else if (jt == 7u) {\n"
         "            for (uint r = 0u; r < 6u; r++) {\n"
         "                for (uint c = 0u; c < 6u; c++) {\n"
         "                    float val = s_Ic[sg_id][sg_tid][SYM6_IDX[r][c]] + (r == c ? M.arm[sg_tid] : 0.0f);\n"
         "                    mo[(uint(di) + r) * nd + (uint(di) + c)] = val;\n"
         "                }\n"
         "            }\n"
         "        }\n"
         "    }\n"
         "}\n"
         "\n"
         "// 4 robots/TG (128 threads, 13.8 KiB TG SRAM) for nl <= 16 (12/18-DOF robots!)\n"
         "kernel void rob_crba_sg32_16_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_all [[buffer(1)]],\n"
         "    device float *m_all [[buffer(2)]],\n"
         "    device atomic_uint *err_flag [[buffer(3)]],\n"
         "    constant GpuRobDynP &P [[buffer(4)]],\n"
         "    uint tgid [[threadgroup_position_in_grid]],\n"
         "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
         "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
         "    threadgroup float s_Ic[4][16][21];\n"
         "    threadgroup float s_tmp[4][16][21];\n"
         "    threadgroup float s_Rr[4][16][9];\n"
         "    threadgroup float s_pr[4][16][3];\n"
         "    const uint local_b = tgid * 4u + sg_id;\n"
         "    const bool valid_b = (local_b < P.b_count);\n"
         "    const uint b = P.b_start + (valid_b ? local_b : 0u);\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q = q_all + ulong(b) * nd;\n"
         "    uint my_eb = 0u;\n"
         "    if (valid_b) {\n"
         "        for (uint d = sg_tid; d < nd; d += 32u) {\n"
         "            float x = q[d];\n"
         "            if (!isfinite(x)) my_eb |= 1u;\n"
         "            else if (fabs(x) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        }\n"
         "    }\n"
         "    const uint sg_eb = simd_or(my_eb);\n"
         "    if (sg_eb != 0u) {\n"
         "        if (valid_b && sg_tid == 0u) atomic_fetch_or_explicit(err_flag, sg_eb, memory_order_relaxed);\n"
         "        return;\n"
         "    }\n"
         "    if (!valid_b) return;\n"
         "    device float *mo = m_all + ulong(b) * nd * nd;\n"
         "    for (uint k = sg_tid; k < nd * nd; k += 32u) mo[k] = 0.0f;\n"
         "    float Rr[9]; float3 pr = float3(0.0f);\n"
         "    uint my_depth = 0u; int par = -1;\n"
         "    if (sg_tid < nl) {\n"
         "        my_depth = M.depth[sg_tid]; par = M.parent[sg_tid];\n"
         "        link_rel_pose_dev(M, sg_tid, q, Rr, pr);\n"
         "        for (uint k = 0u; k < 9u; k++) s_Rr[sg_id][sg_tid][k] = Rr[k];\n"
         "        s_pr[sg_id][sg_tid][0]=pr.x; s_pr[sg_id][sg_tid][1]=pr.y; s_pr[sg_id][sg_tid][2]=pr.z;\n"
         "        for (uint k = 0u; k < 21u; k++) s_Ic[sg_id][sg_tid][k] = M.I_sym[sg_tid * 21u + k];\n"
         "    }\n"
         "    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
         "    for (int dep = int(M.max_depth); dep >= 0; dep--) {\n"
         "        if (sg_tid < nl && int(my_depth) == dep) {\n"
         "            float ic_loc[21];\n"
         "            for (uint k = 0u; k < 21u; k++) ic_loc[k] = s_Ic[sg_id][sg_tid][k];\n"
         "            int ch = M.first_child[sg_tid];\n"
         "            while (ch >= 0) {\n"
         "                for (uint k = 0u; k < 21u; k++) ic_loc[k] += s_tmp[sg_id][ch][k];\n"
         "                ch = M.next_sibling[ch];\n"
         "            }\n"
         "            for (uint k = 0u; k < 21u; k++) s_Ic[sg_id][sg_tid][k] = ic_loc[k];\n"
         "            if (par >= 0) {\n"
         "                float io[21]; xform_sym6_out(Rr, pr, ic_loc, io);\n"
         "                for (uint k = 0u; k < 21u; k++) s_tmp[sg_id][sg_tid][k] = io[k];\n"
         "            }\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "    }\n"
         "    if (sg_tid < nl) {\n"
         "        uint jt = M.joint[sg_tid]; int di = M.dof_off[sg_tid];\n"
         "        if (jt <= 5u) {\n"
         "            float F[6]; for (uint r = 0u; r < 6u; r++) F[r] = s_Ic[sg_id][sg_tid][SYM6_IDX[r][jt]];\n"
         "            mo[uint(di) * nd + uint(di)] = F[jt] + M.arm[sg_tid];\n"
         "            float3 fn = float3(F[0], F[1], F[2]), fl = float3(F[3], F[4], F[5]);\n"
         "            int j = int(sg_tid);\n"
         "            while (M.parent[j] >= 0) {\n"
         "                float Rj[9]; for (uint k = 0u; k < 9u; k++) Rj[k] = s_Rr[sg_id][j][k];\n"
         "                float3 pj = float3(s_pr[sg_id][j][0], s_pr[sg_id][j][1], s_pr[sg_id][j][2]), np, lp;\n"
         "                xform_force_m(Rj, pj, fn, fl, np, lp); fn = np; fl = lp;\n"
         "                j = M.parent[j]; uint jtj = M.joint[j]; int dj = M.dof_off[j];\n"
         "                if (jtj <= 5u) {\n"
         "                    float val = (jtj==0u)?fn.x:((jtj==1u)?fn.y:((jtj==2u)?fn.z:((jtj==3u)?fl.x:((jtj==4u)?fl.y:fl.z))));\n"
         "                    mo[uint(di)*nd + uint(dj)] = val; mo[uint(dj)*nd + uint(di)] = val;\n"
         "                } else if (jtj == 7u) {\n"
         "                    float fv[6] = {fn.x, fn.y, fn.z, fl.x, fl.y, fl.z};\n"
         "                    for (uint k = 0u; k < 6u; k++) {\n"
         "                        mo[uint(di)*nd + uint(dj) + k] = fv[k];\n"
         "                        mo[(uint(dj) + k)*nd + uint(di)] = fv[k];\n"
         "                    }\n"
         "                }\n"
         "            }\n"
         "        } else if (jt == 7u) {\n"
         "            for (uint r = 0u; r < 6u; r++)\n"
         "                for (uint c = 0u; c < 6u; c++)\n"
         "                    mo[(uint(di)+r)*nd + (uint(di)+c)] = s_Ic[sg_id][sg_tid][SYM6_IDX[r][c]] + (r==c ? M.arm[sg_tid] : 0.0f);\n"
         "        }\n"
         "    }\n"
         "}\n"
         "\n"
         "kernel void rob_crba_t1_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_all [[buffer(1)]],\n"
         "    device float *m_all [[buffer(2)]],\n"
         "    device atomic_uint *err_flag [[buffer(3)]],\n"
         "    constant GpuRobDynP &P [[buffer(4)]],\n"
         "    uint gid [[thread_position_in_grid]]) {\n"
         "    if (gid >= P.b_count) return;\n"
         "    const uint b = P.b_start + gid;\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q = q_all + ulong(b) * nd;\n"
         "    uint eb = check_vec_dev(q, nd);\n"
         "    if (eb != 0u) {\n"
         "        atomic_fetch_or_explicit(err_flag, eb, memory_order_relaxed);\n"
         "        return;\n"
         "    }\n"
         "    float Ic[MAX_LINKS * 21u];\n"
         "    for (uint i = 0u; i < nl; i++) {\n"
         "        for (uint k = 0u; k < 21u; k++) Ic[i * 21u + k] = M.I_sym[i * 21u + k];\n"
         "    }\n"
         "    device float *mo = m_all + ulong(b) * nd * nd;\n"
         "    for (uint k = 0u; k < nd * nd; k++) mo[k] = 0.0f;\n"
         "\n"
         "    for (int ii = int(nl) - 1; ii >= 0; ii--) {\n"
         "        uint i = uint(ii);\n"
         "        int p = M.parent[i];\n"
         "        if (p >= 0) {\n"
         "            float Rr[9], ic_loc[21], io[21];\n"
         "            float3 pr;\n"
         "            link_rel_pose_dev(M, i, q, Rr, pr);\n"
         "            for (uint k = 0u; k < 21u; k++) ic_loc[k] = Ic[i * 21u + k];\n"
         "            xform_sym6_out(Rr, pr, ic_loc, io);\n"
         "            for (uint k = 0u; k < 21u; k++) Ic[uint(p) * 21u + k] += io[k];\n"
         "        }\n"
         "    }\n"
         "    for (uint i = 0u; i < nl; i++) {\n"
         "        uint jt = M.joint[i];\n"
         "        int di = M.dof_off[i];\n"
         "        if (jt <= 5u) {\n"
         "            float F[6];\n"
         "            for (uint r = 0u; r < 6u; r++) F[r] = Ic[i * 21u + SYM6_IDX[r][jt]];\n"
         "            mo[uint(di) * nd + uint(di)] = F[jt] + M.arm[i];\n"
         "            float3 fn = float3(F[0], F[1], F[2]), fl = float3(F[3], F[4], F[5]);\n"
         "            int j = int(i);\n"
         "            while (M.parent[j] >= 0) {\n"
         "                float Rj[9];\n"
         "                float3 pj, np, lp;\n"
         "                link_rel_pose_dev(M, uint(j), q, Rj, pj);\n"
         "                xform_force_m(Rj, pj, fn, fl, np, lp);\n"
         "                fn = np; fl = lp;\n"
         "                j = M.parent[j];\n"
         "                uint jtj = M.joint[j];\n"
         "                int dj = M.dof_off[j];\n"
         "                if (jtj <= 5u) {\n"
         "                    float val = (jtj == 0u) ? fn.x : ((jtj == 1u) ? fn.y : ((jtj == 2u) ? fn.z :\n"
         "                                ((jtj == 3u) ? fl.x : ((jtj == 4u) ? fl.y : fl.z))));\n"
         "                    mo[uint(di) * nd + uint(dj)] = val;\n"
         "                    mo[uint(dj) * nd + uint(di)] = val;\n"
         "                } else if (jtj == 7u) {\n"
         "                    float fv[6] = {fn.x, fn.y, fn.z, fl.x, fl.y, fl.z};\n"
         "                    for (uint k = 0u; k < 6u; k++) {\n"
         "                        mo[uint(di) * nd + uint(dj) + k] = fv[k];\n"
         "                        mo[(uint(dj) + k) * nd + uint(di)] = fv[k];\n"
         "                    }\n"
         "                }\n"
         "            }\n"
         "        } else if (jt == 7u) {\n"
         "            for (uint r = 0u; r < 6u; r++) {\n"
         "                for (uint c = 0u; c < 6u; c++) {\n"
         "                    float val = Ic[i * 21u + SYM6_IDX[r][c]] + (r == c ? M.arm[i] : 0.0f);\n"
         "                    mo[(uint(di) + r) * nd + (uint(di) + c)] = val;\n"
         "                }\n"
         "            }\n"
         "        }\n"
         "    }\n"
         "}\n"
         "\n"
         "// ---------------------------------------------------------------------------\n"
         "// Pillar 2B: Batched Featherstone O(N) ABA (Depth-Parallel SG32 & General)\n"
         "// ---------------------------------------------------------------------------\n"
         "\n"
         "kernel void rob_aba_sg32_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_all [[buffer(1)]],\n"
         "    const device float *qd_all [[buffer(2)]],\n"
         "    const device float *tau_all [[buffer(3)]],\n"
         "    const device float *fext_all [[buffer(4)]],\n"
         "    device float *qdd_all [[buffer(5)]],\n"
         "    device atomic_uint *err_flag [[buffer(6)]],\n"
         "    constant GpuRobDynP &P [[buffer(7)]],\n"
         "    uint tgid [[threadgroup_position_in_grid]],\n"
         "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
         "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
         "    // 2 simdgroups (64 threads) per TG = 2 robots/TG; 13.8 KiB TG SRAM.\n"
         "    threadgroup float s_IA[2][32][21];\n"
         "    threadgroup float s_tmpI[2][32][21];\n"
         "    threadgroup float s_v6[2][32][6];\n"
         "    threadgroup float s_pa[2][32][6];\n"
         "\n"
         "    const uint local_b = tgid * 2u + sg_id;\n"
         "    const bool valid_b = (local_b < P.b_count);\n"
         "    const uint b = P.b_start + (valid_b ? local_b : 0u);\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q = q_all + ulong(b) * nd;\n"
         "    const device float *qd = qd_all + ulong(b) * nd;\n"
         "    const device float *tau = tau_all + ulong(b) * nd;\n"
         "    device float *qdd_o = qdd_all + ulong(b) * nd;\n"
         "\n"
         "    uint my_eb = 0u;\n"
         "    if (valid_b) {\n"
         "        for (uint d = sg_tid; d < nd; d += 32u) {\n"
         "            float x0 = q[d], x1 = qd[d], x2 = tau[d];\n"
         "            if (!isfinite(x0) || !isfinite(x1) || !isfinite(x2)) my_eb |= 1u;\n"
         "            else if (fabs(x0) > MAX_STATE_VAL || fabs(x1) > MAX_STATE_VAL ||\n"
         "                     fabs(x2) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        }\n"
         "        if (P.has_fext != 0u && sg_tid < nl) {\n"
         "            const device float *fe = fext_all + ulong(b) * nl * 6u + sg_tid * 6u;\n"
         "            for (uint k = 0u; k < 6u; k++) {\n"
         "                if (!isfinite(fe[k])) my_eb |= 1u;\n"
         "                else if (fabs(fe[k]) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "            }\n"
         "        }\n"
         "    }\n"
         "    const uint sg_eb = simd_or(my_eb);\n"
         "    if (sg_eb != 0u) {\n"
         "        if (valid_b && sg_tid == 0u) {\n"
         "            atomic_fetch_or_explicit(err_flag, sg_eb, memory_order_relaxed);\n"
         "        }\n"
         "        return;\n"
         "    }\n"
         "    if (!valid_b) return;\n"
         "\n"
         "    float Rr[9];\n"
         "    float3 pr = float3(0.0f);\n"
         "    float3 vjw = float3(0.0f), vju = float3(0.0f);\n"
         "    uint jt = 6u;\n"
         "    int dof = -1;\n"
         "    int par = -1;\n"
         "    uint my_depth = 0u;\n"
         "    if (sg_tid < nl) {\n"
         "        jt = M.joint[sg_tid];\n"
         "        dof = M.dof_off[sg_tid];\n"
         "        par = M.parent[sg_tid];\n"
         "        my_depth = M.depth[sg_tid];\n"
         "        link_rel_pose_dev(M, sg_tid, q, Rr, pr);\n"
         "        if (jt == 0u) vjw.x = qd[dof];\n"
         "        else if (jt == 1u) vjw.y = qd[dof];\n"
         "        else if (jt == 2u) vjw.z = qd[dof];\n"
         "        else if (jt == 3u) vju.x = qd[dof];\n"
         "        else if (jt == 4u) vju.y = qd[dof];\n"
         "        else if (jt == 5u) vju.z = qd[dof];\n"
         "        else if (jt == 7u) {\n"
         "            vjw = float3(qd[dof], qd[dof+1], qd[dof+2]);\n"
         "            vju = float3(qd[dof+3], qd[dof+4], qd[dof+5]);\n"
         "        }\n"
         "    }\n"
         "\n"
         "    // Pass 1: forward velocities, Coriolis c_i, bias pA.\n"
         "    float3 vw = float3(0.0f), vu = float3(0.0f);\n"
         "    float3 cw = float3(0.0f), cu = float3(0.0f);\n"
         "    for (uint dep = 0u; dep <= M.max_depth; dep++) {\n"
         "        if (sg_tid < nl && my_depth == dep) {\n"
         "            if (par < 0) {\n"
         "                vw = vjw; vu = vju;\n"
         "                cw = float3(0.0f); cu = float3(0.0f);\n"
         "            } else {\n"
         "                float3 vpw = float3(s_v6[sg_id][par][0], s_v6[sg_id][par][1], s_v6[sg_id][par][2]);\n"
         "                float3 vpu = float3(s_v6[sg_id][par][3], s_v6[sg_id][par][4], s_v6[sg_id][par][5]);\n"
         "                float3 vxw, vxu;\n"
         "                xform_motion_m(Rr, pr, vpw, vpu, vxw, vxu);\n"
         "                vw = vxw + vjw; vu = vxu + vju;\n"
         "                cw = cross(vw, vjw);\n"
         "                cu = cross(vw, vju) + cross(vu, vjw);\n"
         "            }\n"
         "            s_v6[sg_id][sg_tid][0]=vw.x; s_v6[sg_id][sg_tid][1]=vw.y; s_v6[sg_id][sg_tid][2]=vw.z;\n"
         "            s_v6[sg_id][sg_tid][3]=vu.x; s_v6[sg_id][sg_tid][4]=vu.y; s_v6[sg_id][sg_tid][5]=vu.z;\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "    }\n"
         "\n"
         "    float3 pAn = float3(0.0f), pAl = float3(0.0f);\n"
         "    if (sg_tid < nl) {\n"
         "        float Is[21];\n"
         "        for (uint k = 0u; k < 21u; k++) {\n"
         "            Is[k] = M.I_sym[sg_tid * 21u + k];\n"
         "            s_IA[sg_id][sg_tid][k] = Is[k];\n"
         "        }\n"
         "        float3 Ivn, Ivl;\n"
         "        sym6_mul_m(Is, vw, vu, Ivn, Ivl);\n"
         "        pAn = cross(vw, Ivn) + cross(vu, Ivl);\n"
         "        pAl = cross(vw, Ivl);\n"
         "        if (P.has_fext != 0u) {\n"
         "            const device float *fe = fext_all + ulong(b) * nl * 6u + sg_tid * 6u;\n"
         "            pAn -= float3(fe[0], fe[1], fe[2]);\n"
         "            pAl -= float3(fe[3], fe[4], fe[5]);\n"
         "        }\n"
         "    }\n"
         "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "    // Pass 2: backward articulated inertia & bias propagation.\n"
         "    float Uv[6] = {0,0,0,0,0,0};\n"
         "    float d_piv = 1.0f, u_val = 0.0f;\n"
         "    uint bad_piv = 0u;\n"
         "    for (int dep = int(M.max_depth); dep >= 0; dep--) {\n"
         "        if (sg_tid < nl && int(my_depth) == dep) {\n"
         "            float IA_loc[21];\n"
         "            for (uint k = 0u; k < 21u; k++) IA_loc[k] = s_IA[sg_id][sg_tid][k];\n"
         "            int ch = M.first_child[sg_tid];\n"
         "            while (ch >= 0) {\n"
         "                for (uint k = 0u; k < 21u; k++) IA_loc[k] += s_tmpI[sg_id][ch][k];\n"
         "                pAn += float3(s_pa[sg_id][ch][0], s_pa[sg_id][ch][1], s_pa[sg_id][ch][2]);\n"
         "                pAl += float3(s_pa[sg_id][ch][3], s_pa[sg_id][ch][4], s_pa[sg_id][ch][5]);\n"
         "                ch = M.next_sibling[ch];\n"
         "            }\n"
         "            for (uint k = 0u; k < 21u; k++) s_IA[sg_id][sg_tid][k] = IA_loc[k];\n"
         "\n"
         "            if (jt <= 5u) {\n"
         "                for (uint r = 0u; r < 6u; r++) Uv[r] = IA_loc[SYM6_IDX[r][jt]];\n"
         "                d_piv = Uv[jt] + M.arm[sg_tid];\n"
         "                if (!isfinite(d_piv)) bad_piv |= 1u;\n"
         "                else if (!(d_piv > 1.0e-12f)) bad_piv |= 2u;\n"
         "                float pAj = (jt == 0u) ? pAn.x : ((jt == 1u) ? pAn.y : ((jt == 2u) ? pAn.z :\n"
         "                            ((jt == 3u) ? pAl.x : ((jt == 4u) ? pAl.y : pAl.z))));\n"
         "                u_val = tau[dof] - M.damp[sg_tid] * qd[dof] - pAj;\n"
         "                if (par >= 0 && bad_piv == 0u) {\n"
         "                    float inv_d = 1.0f / d_piv;\n"
         "                    float Ia[21];\n"
         "                    uint idx = 0u;\n"
         "                    for (uint r = 0u; r < 6u; r++) {\n"
         "                        for (uint c = r; c < 6u; c++) {\n"
         "                            Ia[idx] = IA_loc[idx] - Uv[r] * Uv[c] * inv_d;\n"
         "                            idx++;\n"
         "                        }\n"
         "                    }\n"
         "                    float3 Iacn, Iacl;\n"
         "                    sym6_mul_m(Ia, cw, cu, Iacn, Iacl);\n"
         "                    float ud = u_val * inv_d;\n"
         "                    float3 pan = pAn + Iacn + float3(Uv[0], Uv[1], Uv[2]) * ud;\n"
         "                    float3 pal = pAl + Iacl + float3(Uv[3], Uv[4], Uv[5]) * ud;\n"
         "                    float io[21];\n"
         "                    xform_sym6_out(Rr, pr, Ia, io);\n"
         "                    for (uint k = 0u; k < 21u; k++) s_tmpI[sg_id][sg_tid][k] = io[k];\n"
         "                    float3 np, lp;\n"
         "                    xform_force_m(Rr, pr, pan, pal, np, lp);\n"
         "                    s_pa[sg_id][sg_tid][0]=np.x; s_pa[sg_id][sg_tid][1]=np.y; s_pa[sg_id][sg_tid][2]=np.z;\n"
         "                    s_pa[sg_id][sg_tid][3]=lp.x; s_pa[sg_id][sg_tid][4]=lp.y; s_pa[sg_id][sg_tid][5]=lp.z;\n"
         "                }\n"
         "            } else if (jt == 6u && par >= 0) {\n"
         "                float3 Iacn, Iacl, np, lp;\n"
         "                sym6_mul_m(IA_loc, cw, cu, Iacn, Iacl);\n"
         "                float io[21];\n"
         "                xform_sym6_out(Rr, pr, IA_loc, io);\n"
         "                for (uint k = 0u; k < 21u; k++) s_tmpI[sg_id][sg_tid][k] = io[k];\n"
         "                xform_force_m(Rr, pr, pAn + Iacn, pAl + Iacl, np, lp);\n"
         "                s_pa[sg_id][sg_tid][0]=np.x; s_pa[sg_id][sg_tid][1]=np.y; s_pa[sg_id][sg_tid][2]=np.z;\n"
         "                s_pa[sg_id][sg_tid][3]=lp.x; s_pa[sg_id][sg_tid][4]=lp.y; s_pa[sg_id][sg_tid][5]=lp.z;\n"
         "            }\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "    }\n"
         "\n"
         "    const uint any_bad = simd_or(bad_piv);\n"
         "    if (any_bad != 0u) {\n"
         "        if (sg_tid == 0u) atomic_fetch_or_explicit(err_flag, any_bad, memory_order_relaxed);\n"
         "        return;\n"
         "    }\n"
         "\n"
         "    // Pass 3: forward accelerations & qdd (reuse s_v6 for spatial accelerations a).\n"
         "    const float3 a0u = float3(-M.grav[0], -M.grav[1], -M.grav[2]);\n"
         "    for (uint dep = 0u; dep <= M.max_depth; dep++) {\n"
         "        if (sg_tid < nl && my_depth == dep) {\n"
         "            float3 apw, apu;\n"
         "            if (par < 0) {\n"
         "                xform_motion_m(Rr, pr, float3(0.0f), a0u, apw, apu);\n"
         "            } else {\n"
         "                float3 pw_a = float3(s_v6[sg_id][par][0], s_v6[sg_id][par][1], s_v6[sg_id][par][2]);\n"
         "                float3 pu_a = float3(s_v6[sg_id][par][3], s_v6[sg_id][par][4], s_v6[sg_id][par][5]);\n"
         "                xform_motion_m(Rr, pr, pw_a, pu_a, apw, apu);\n"
         "                apw += cw; apu += cu;\n"
         "            }\n"
         "            if (jt <= 5u) {\n"
         "                float dot_u = Uv[0]*apw.x + Uv[1]*apw.y + Uv[2]*apw.z +\n"
         "                              Uv[3]*apu.x + Uv[4]*apu.y + Uv[5]*apu.z;\n"
         "                float qdd_i = (u_val - dot_u) / d_piv;\n"
         "                if (!isfinite(qdd_i)) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "                qdd_o[dof] = qdd_i;\n"
         "                if (jt == 0u) apw.x += qdd_i;\n"
         "                else if (jt == 1u) apw.y += qdd_i;\n"
         "                else if (jt == 2u) apw.z += qdd_i;\n"
         "                else if (jt == 3u) apu.x += qdd_i;\n"
         "                else if (jt == 4u) apu.y += qdd_i;\n"
         "                else apu.z += qdd_i;\n"
         "            } else if (jt == 7u) {\n"
         "                float IA_loc[21], IA_reg[21];\n"
         "                for (uint k = 0u; k < 21u; k++) {\n"
         "                    IA_loc[k] = s_IA[sg_id][sg_tid][k];\n"
         "                    IA_reg[k] = IA_loc[k];\n"
         "                }\n"
         "                IA_reg[0] += M.arm[sg_tid]; IA_reg[6] += M.arm[sg_tid];\n"
         "                IA_reg[11] += M.arm[sg_tid]; IA_reg[15] += M.arm[sg_tid];\n"
         "                IA_reg[18] += M.arm[sg_tid]; IA_reg[20] += M.arm[sg_tid];\n"
         "                float3 IAapn, IAapl;\n"
         "                sym6_mul_m(IA_loc, apw, apu, IAapn, IAapl);\n"
         "                float rhs[6] = {\n"
         "                    tau[dof+0] - M.damp[sg_tid]*qd[dof+0] - pAn.x - IAapn.x,\n"
         "                    tau[dof+1] - M.damp[sg_tid]*qd[dof+1] - pAn.y - IAapn.y,\n"
         "                    tau[dof+2] - M.damp[sg_tid]*qd[dof+2] - pAn.z - IAapn.z,\n"
         "                    tau[dof+3] - M.damp[sg_tid]*qd[dof+3] - pAl.x - IAapl.x,\n"
         "                    tau[dof+4] - M.damp[sg_tid]*qd[dof+4] - pAl.y - IAapl.y,\n"
         "                    tau[dof+5] - M.damp[sg_tid]*qd[dof+5] - pAl.z - IAapl.z\n"
         "                };\n"
         "                float qdd_f[6];\n"
         "                if (!chol6_solve_m(IA_reg, rhs, qdd_f)) {\n"
         "                    atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed);\n"
         "                    for (uint k = 0u; k < 6u; k++) qdd_f[k] = 0.0f;\n"
         "                }\n"
         "                for (uint k = 0u; k < 6u; k++) {\n"
         "                    if (!isfinite(qdd_f[k])) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "                    qdd_o[dof + int(k)] = qdd_f[k];\n"
         "                }\n"
         "                apw += float3(qdd_f[0], qdd_f[1], qdd_f[2]);\n"
         "                apu += float3(qdd_f[3], qdd_f[4], qdd_f[5]);\n"
         "            }\n"
         "            s_v6[sg_id][sg_tid][0]=apw.x; s_v6[sg_id][sg_tid][1]=apw.y; s_v6[sg_id][sg_tid][2]=apw.z;\n"
         "            s_v6[sg_id][sg_tid][3]=apu.x; s_v6[sg_id][sg_tid][4]=apu.y; s_v6[sg_id][sg_tid][5]=apu.z;\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "    }\n"
         "}\n"
         "\n"
         "kernel void rob_aba_t1_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_all [[buffer(1)]],\n"
         "    const device float *qd_all [[buffer(2)]],\n"
         "    const device float *tau_all [[buffer(3)]],\n"
         "    const device float *fext_all [[buffer(4)]],\n"
         "    device float *qdd_all [[buffer(5)]],\n"
         "    device atomic_uint *err_flag [[buffer(6)]],\n"
         "    constant GpuRobDynP &P [[buffer(7)]],\n"
         "    uint gid [[thread_position_in_grid]]) {\n"
         "    if (gid >= P.b_count) return;\n"
         "    const uint b = P.b_start + gid;\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q = q_all + ulong(b) * nd;\n"
         "    const device float *qd = qd_all + ulong(b) * nd;\n"
         "    const device float *tau = tau_all + ulong(b) * nd;\n"
         "    uint eb = check_vec_dev(q, nd) | check_vec_dev(qd, nd) | check_vec_dev(tau, nd);\n"
         "    if (P.has_fext != 0u) eb |= check_vec_dev(fext_all + ulong(b) * nl * 6u, nl * 6u);\n"
         "    if (eb != 0u) {\n"
         "        atomic_fetch_or_explicit(err_flag, eb, memory_order_relaxed);\n"
         "        return;\n"
         "    }\n"
         "\n"
         "    float vw[MAX_LINKS * 3u], vu[MAX_LINKS * 3u];\n"
         "    float cw[MAX_LINKS * 3u], cu[MAX_LINKS * 3u];\n"
         "    float IA[MAX_LINKS * 21u];\n"
         "    float pAn[MAX_LINKS * 3u], pAl[MAX_LINKS * 3u];\n"
         "    float Uv[MAX_LINKS * 6u];\n"
         "    float d_piv[MAX_LINKS], u_val[MAX_LINKS];\n"
         "    float aw[MAX_LINKS * 3u], au[MAX_LINKS * 3u];\n"
         "\n"
         "    for (uint i = 0u; i < nl; i++) {\n"
         "        float Rr[9];\n"
         "        float3 pr;\n"
         "        link_rel_pose_dev(M, i, q, Rr, pr);\n"
         "        int p = M.parent[i];\n"
         "        uint jt = M.joint[i];\n"
         "        int d = M.dof_off[i];\n"
         "        float3 vjw = float3(0.0f), vju = float3(0.0f);\n"
         "        if (jt == 0u) vjw.x = qd[d];\n"
         "        else if (jt == 1u) vjw.y = qd[d];\n"
         "        else if (jt == 2u) vjw.z = qd[d];\n"
         "        else if (jt == 3u) vju.x = qd[d];\n"
         "        else if (jt == 4u) vju.y = qd[d];\n"
         "        else if (jt == 5u) vju.z = qd[d];\n"
         "        else if (jt == 7u) {\n"
         "            vjw = float3(qd[d], qd[d+1], qd[d+2]);\n"
         "            vju = float3(qd[d+3], qd[d+4], qd[d+5]);\n"
         "        }\n"
         "        float3 lvw, lvu, lcw, lcu;\n"
         "        if (p < 0) {\n"
         "            lvw = vjw; lvu = vju; lcw = float3(0.0f); lcu = float3(0.0f);\n"
         "        } else {\n"
         "            uint pu = uint(p) * 3u;\n"
         "            float3 vxw, vxu;\n"
         "            xform_motion_m(Rr, pr, float3(vw[pu], vw[pu+1u], vw[pu+2u]),\n"
         "                           float3(vu[pu], vu[pu+1u], vu[pu+2u]), vxw, vxu);\n"
         "            lvw = vxw + vjw; lvu = vxu + vju;\n"
         "            lcw = cross(lvw, vjw);\n"
         "            lcu = cross(lvw, vju) + cross(lvu, vjw);\n"
         "        }\n"
         "        uint iu = i * 3u;\n"
         "        vw[iu]=lvw.x; vw[iu+1u]=lvw.y; vw[iu+2u]=lvw.z;\n"
         "        vu[iu]=lvu.x; vu[iu+1u]=lvu.y; vu[iu+2u]=lvu.z;\n"
         "        cw[iu]=lcw.x; cw[iu+1u]=lcw.y; cw[iu+2u]=lcw.z;\n"
         "        cu[iu]=lcu.x; cu[iu+1u]=lcu.y; cu[iu+2u]=lcu.z;\n"
         "        float Is[21];\n"
         "        for (uint k = 0u; k < 21u; k++) {\n"
         "            Is[k] = M.I_sym[i * 21u + k];\n"
         "            IA[i * 21u + k] = Is[k];\n"
         "        }\n"
         "        float3 Ivn, Ivl;\n"
         "        sym6_mul_m(Is, lvw, lvu, Ivn, Ivl);\n"
         "        float3 pn = cross(lvw, Ivn) + cross(lvu, Ivl);\n"
         "        float3 pl = cross(lvw, Ivl);\n"
         "        if (P.has_fext != 0u) {\n"
         "            const device float *fe = fext_all + ulong(b) * nl * 6u + i * 6u;\n"
         "            pn -= float3(fe[0], fe[1], fe[2]);\n"
         "            pl -= float3(fe[3], fe[4], fe[5]);\n"
         "        }\n"
         "        pAn[iu]=pn.x; pAn[iu+1u]=pn.y; pAn[iu+2u]=pn.z;\n"
         "        pAl[iu]=pl.x; pAl[iu+1u]=pl.y; pAl[iu+2u]=pl.z;\n"
         "    }\n"
         "\n"
         "    for (int ii = int(nl) - 1; ii >= 0; ii--) {\n"
         "        uint i = uint(ii);\n"
         "        uint iu = i * 3u;\n"
         "        uint jt = M.joint[i];\n"
         "        int d = M.dof_off[i];\n"
         "        int p = M.parent[i];\n"
         "        float3 pn = float3(pAn[iu], pAn[iu+1u], pAn[iu+2u]);\n"
         "        float3 pl = float3(pAl[iu], pAl[iu+1u], pAl[iu+2u]);\n"
         "        if (jt <= 5u) {\n"
         "            float uloc[6];\n"
         "            for (uint r = 0u; r < 6u; r++) {\n"
         "                uloc[r] = IA[i * 21u + SYM6_IDX[r][jt]];\n"
         "                Uv[i * 6u + r] = uloc[r];\n"
         "            }\n"
         "            float dv = uloc[jt] + M.arm[i];\n"
         "            if (!isfinite(dv)) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "            if (!(dv > 1.0e-12f)) { atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed); return; }\n"
         "            d_piv[i] = dv;\n"
         "            float pj = (jt == 0u) ? pn.x : ((jt == 1u) ? pn.y : ((jt == 2u) ? pn.z :\n"
         "                       ((jt == 3u) ? pl.x : ((jt == 4u) ? pl.y : pl.z))));\n"
         "            float uv = tau[d] - M.damp[i] * qd[d] - pj;\n"
         "            u_val[i] = uv;\n"
         "            if (p >= 0) {\n"
         "                float inv_d = 1.0f / dv;\n"
         "                float Ia[21], io[21], Rr[9];\n"
         "                float3 pr;\n"
         "                link_rel_pose_dev(M, i, q, Rr, pr);\n"
         "                uint idx = 0u;\n"
         "                for (uint r = 0u; r < 6u; r++) {\n"
         "                    for (uint c = r; c < 6u; c++) {\n"
         "                        Ia[idx] = IA[i * 21u + idx] - uloc[r] * uloc[c] * inv_d;\n"
         "                        idx++;\n"
         "                    }\n"
         "                }\n"
         "                float3 Iacn, Iacl, np, lp;\n"
         "                sym6_mul_m(Ia, float3(cw[iu], cw[iu+1u], cw[iu+2u]),\n"
         "                           float3(cu[iu], cu[iu+1u], cu[iu+2u]), Iacn, Iacl);\n"
         "                float ud = uv * inv_d;\n"
         "                xform_sym6_out(Rr, pr, Ia, io);\n"
         "                for (uint k = 0u; k < 21u; k++) IA[uint(p) * 21u + k] += io[k];\n"
         "                xform_force_m(Rr, pr, pn + Iacn + float3(uloc[0], uloc[1], uloc[2]) * ud,\n"
         "                              pl + Iacl + float3(uloc[3], uloc[4], uloc[5]) * ud, np, lp);\n"
         "                uint pu = uint(p) * 3u;\n"
         "                pAn[pu]+=np.x; pAn[pu+1u]+=np.y; pAn[pu+2u]+=np.z;\n"
         "                pAl[pu]+=lp.x; pAl[pu+1u]+=lp.y; pAl[pu+2u]+=lp.z;\n"
         "            }\n"
         "        } else if (jt == 6u && p >= 0) {\n"
         "            float IA_loc[21], io[21], Rr[9];\n"
         "            float3 pr, Iacn, Iacl, np, lp;\n"
         "            link_rel_pose_dev(M, i, q, Rr, pr);\n"
         "            for (uint k = 0u; k < 21u; k++) IA_loc[k] = IA[i * 21u + k];\n"
         "            sym6_mul_m(IA_loc, float3(cw[iu], cw[iu+1u], cw[iu+2u]),\n"
         "                       float3(cu[iu], cu[iu+1u], cu[iu+2u]), Iacn, Iacl);\n"
         "            xform_sym6_out(Rr, pr, IA_loc, io);\n"
         "            for (uint k = 0u; k < 21u; k++) IA[uint(p) * 21u + k] += io[k];\n"
         "            xform_force_m(Rr, pr, pn + Iacn, pl + Iacl, np, lp);\n"
         "            uint pu = uint(p) * 3u;\n"
         "            pAn[pu]+=np.x; pAn[pu+1u]+=np.y; pAn[pu+2u]+=np.z;\n"
         "            pAl[pu]+=lp.x; pAl[pu+1u]+=lp.y; pAl[pu+2u]+=lp.z;\n"
         "        }\n"
         "    }\n"
         "\n"
         "    device float *qdd_o = qdd_all + ulong(b) * nd;\n"
         "    const float3 a0u = float3(-M.grav[0], -M.grav[1], -M.grav[2]);\n"
         "    for (uint i = 0u; i < nl; i++) {\n"
         "        uint iu = i * 3u;\n"
         "        float Rr[9];\n"
         "        float3 pr, apw, apu;\n"
         "        link_rel_pose_dev(M, i, q, Rr, pr);\n"
         "        int p = M.parent[i];\n"
         "        if (p < 0) {\n"
         "            xform_motion_m(Rr, pr, float3(0.0f), a0u, apw, apu);\n"
         "        } else {\n"
         "            uint pu = uint(p) * 3u;\n"
         "            xform_motion_m(Rr, pr, float3(aw[pu], aw[pu+1u], aw[pu+2u]),\n"
         "                           float3(au[pu], au[pu+1u], au[pu+2u]), apw, apu);\n"
         "            apw += float3(cw[iu], cw[iu+1u], cw[iu+2u]);\n"
         "            apu += float3(cu[iu], cu[iu+1u], cu[iu+2u]);\n"
         "        }\n"
         "        uint jt = M.joint[i];\n"
         "        int d = M.dof_off[i];\n"
         "        if (jt <= 5u) {\n"
         "            float dot_u = Uv[i*6u+0u]*apw.x + Uv[i*6u+1u]*apw.y + Uv[i*6u+2u]*apw.z +\n"
         "                          Uv[i*6u+3u]*apu.x + Uv[i*6u+4u]*apu.y + Uv[i*6u+5u]*apu.z;\n"
         "            float qdd_i = (u_val[i] - dot_u) / d_piv[i];\n"
         "            if (!isfinite(qdd_i)) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "            qdd_o[d] = qdd_i;\n"
         "            if (jt == 0u) apw.x += qdd_i;\n"
         "            else if (jt == 1u) apw.y += qdd_i;\n"
         "            else if (jt == 2u) apw.z += qdd_i;\n"
         "            else if (jt == 3u) apu.x += qdd_i;\n"
         "            else if (jt == 4u) apu.y += qdd_i;\n"
         "            else apu.z += qdd_i;\n"
         "        } else if (jt == 7u) {\n"
         "            float IA_loc[21], IA_reg[21];\n"
         "            for (uint k = 0u; k < 21u; k++) { IA_loc[k] = IA[i*21u+k]; IA_reg[k] = IA_loc[k]; }\n"
         "            IA_reg[0]+=M.arm[i]; IA_reg[6]+=M.arm[i]; IA_reg[11]+=M.arm[i];\n"
         "            IA_reg[15]+=M.arm[i]; IA_reg[18]+=M.arm[i]; IA_reg[20]+=M.arm[i];\n"
         "            float3 IAapn, IAapl;\n"
         "            sym6_mul_m(IA_loc, apw, apu, IAapn, IAapl);\n"
         "            float rhs[6] = {\n"
         "                tau[d+0]-M.damp[i]*qd[d+0]-pAn[iu+0u]-IAapn.x,\n"
         "                tau[d+1]-M.damp[i]*qd[d+1]-pAn[iu+1u]-IAapn.y,\n"
         "                tau[d+2]-M.damp[i]*qd[d+2]-pAn[iu+2u]-IAapn.z,\n"
         "                tau[d+3]-M.damp[i]*qd[d+3]-pAl[iu+0u]-IAapl.x,\n"
         "                tau[d+4]-M.damp[i]*qd[d+4]-pAl[iu+1u]-IAapl.y,\n"
         "                tau[d+5]-M.damp[i]*qd[d+5]-pAl[iu+2u]-IAapl.z\n"
         "            };\n"
         "            float qdd_f[6];\n"
         "            if (!chol6_solve_m(IA_reg, rhs, qdd_f)) {\n"
         "                atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed);\n"
         "                return;\n"
         "            }\n"
         "            for (uint k = 0u; k < 6u; k++) {\n"
         "                if (!isfinite(qdd_f[k])) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "                qdd_o[d + int(k)] = qdd_f[k];\n"
         "            }\n"
         "            apw += float3(qdd_f[0], qdd_f[1], qdd_f[2]);\n"
         "            apu += float3(qdd_f[3], qdd_f[4], qdd_f[5]);\n"
         "        }\n"
         "        aw[iu]=apw.x; aw[iu+1u]=apw.y; aw[iu+2u]=apw.z;\n"
         "        au[iu]=apu.x; au[iu+1u]=apu.y; au[iu+2u]=apu.z;\n"
         "    }\n"
         "}\n"
         "\n"
         "// Compact 1-thread-per-robot kernels for nl <= 32 (100% SIMD utilization!)\n"
         "kernel void rob_rnea_t1_32_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_all [[buffer(1)]],\n"
         "    const device float *qd_all [[buffer(2)]],\n"
         "    const device float *qdd_all [[buffer(3)]],\n"
         "    const device float *fext_all [[buffer(4)]],\n"
         "    device float *tau_all [[buffer(5)]],\n"
         "    device atomic_uint *err_flag [[buffer(6)]],\n"
         "    constant GpuRobDynP &P [[buffer(7)]],\n"
         "    uint gid [[thread_position_in_grid]]) {\n"
         "    if (gid >= P.b_count) return;\n"
         "    const uint b = P.b_start + gid;\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q = q_all + ulong(b) * nd;\n"
         "    const device float *qd = qd_all + ulong(b) * nd;\n"
         "    const device float *qdd = qdd_all + ulong(b) * nd;\n"
         "    uint eb = check_vec_dev(q, nd) | check_vec_dev(qd, nd) | check_vec_dev(qdd, nd);\n"
         "    if (P.has_fext != 0u) eb |= check_vec_dev(fext_all + ulong(b) * nl * 6u, nl * 6u);\n"
         "    if (eb != 0u) { atomic_fetch_or_explicit(err_flag, eb, memory_order_relaxed); return; }\n"
         "    float3 vw[32], vu[32], aw[32], au[32], fn[32], fl[32];\n"
         "    float cq[32], sq[32];\n"
         "    const float3 a0u = float3(-M.grav[0], -M.grav[1], -M.grav[2]);\n"
         "    for (uint i = 0u; i < nl; i++) {\n"
         "        uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "        float qi = (jt <= 5u) ? q[d] : 0.0f;\n"
         "        float ci = (jt <= 2u) ? cos(qi) : 1.0f;\n"
         "        float si = (jt <= 2u) ? sin(qi) : 0.0f;\n"
         "        cq[i] = ci; sq[i] = si;\n"
         "        float3 qa = (jt == 7u) ? float3(q[d], q[d+1], q[d+2]) : float3(0.0f);\n"
         "        float3 qp = (jt == 7u) ? float3(q[d+3], q[d+4], q[d+5]) : float3(0.0f);\n"
         "        float Rr[9]; float3 pr;\n"
         "        link_rel_pose_cs(M, i, qi, ci, si, qa, qp, Rr, pr);\n"
         "        float3 vjw = float3(0.0f), vju = float3(0.0f), ajw = float3(0.0f), aju = float3(0.0f);\n"
         "        if (jt == 0u) { vjw.x = qd[d]; ajw.x = qdd[d]; }\n"
         "        else if (jt == 1u) { vjw.y = qd[d]; ajw.y = qdd[d]; }\n"
         "        else if (jt == 2u) { vjw.z = qd[d]; ajw.z = qdd[d]; }\n"
         "        else if (jt == 3u) { vju.x = qd[d]; aju.x = qdd[d]; }\n"
         "        else if (jt == 4u) { vju.y = qd[d]; aju.y = qdd[d]; }\n"
         "        else if (jt == 5u) { vju.z = qd[d]; aju.z = qdd[d]; }\n"
         "        else if (jt == 7u) {\n"
         "            vjw = float3(qd[d], qd[d+1], qd[d+2]); vju = float3(qd[d+3], qd[d+4], qd[d+5]);\n"
         "            ajw = float3(qdd[d], qdd[d+1], qdd[d+2]); aju = float3(qdd[d+3], qdd[d+4], qdd[d+5]);\n"
         "        }\n"
         "        float3 lvw, lvu, law, lau;\n"
         "        if (p < 0) {\n"
         "            lvw = vjw; lvu = vju;\n"
         "            xform_motion_m(Rr, pr, float3(0.0f), a0u, law, lau);\n"
         "            law += ajw; lau += aju;\n"
         "        } else {\n"
         "            float3 vxw, vxu, axw, axu;\n"
         "            xform_motion_m(Rr, pr, vw[p], vu[p], vxw, vxu);\n"
         "            lvw = vxw + vjw; lvu = vxu + vju;\n"
         "            xform_motion_m(Rr, pr, aw[p], au[p], axw, axu);\n"
         "            law = axw + cross(lvw, vjw) + ajw;\n"
         "            lau = axu + cross(lvw, vju) + cross(lvu, vjw) + aju;\n"
         "        }\n"
         "        vw[i] = lvw; vu[i] = lvu; aw[i] = law; au[i] = lau;\n"
         "        float Is[21]; for (uint k = 0u; k < 21u; k++) Is[k] = M.I_sym[i * 21u + k];\n"
         "        float3 Ian, Ial, Ivn, Ivl;\n"
         "        sym6_mul_m(Is, law, lau, Ian, Ial);\n"
         "        sym6_mul_m(Is, lvw, lvu, Ivn, Ivl);\n"
         "        float3 lfn = Ian + cross(lvw, Ivn) + cross(lvu, Ivl);\n"
         "        float3 lfl = Ial + cross(lvw, Ivl);\n"
         "        if (P.has_fext != 0u) {\n"
         "            const device float *fe = fext_all + ulong(b) * nl * 6u + i * 6u;\n"
         "            lfn -= float3(fe[0], fe[1], fe[2]); lfl -= float3(fe[3], fe[4], fe[5]);\n"
         "        }\n"
         "        fn[i] = lfn; fl[i] = lfl;\n"
         "    }\n"
         "    device float *tau_o = tau_all + ulong(b) * nd;\n"
         "    for (int ii = int(nl) - 1; ii >= 0; ii--) {\n"
         "        uint i = uint(ii); uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "        float3 lfn = fn[i], lfl = fl[i];\n"
         "        if (jt <= 5u) {\n"
         "            float fj = (jt==0u)?lfn.x:((jt==1u)?lfn.y:((jt==2u)?lfn.z:((jt==3u)?lfl.x:((jt==4u)?lfl.y:lfl.z))));\n"
         "            float tv = fj + M.arm[i]*qdd[d] + M.damp[i]*qd[d];\n"
         "            if (!isfinite(tv)) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "            tau_o[d] = tv;\n"
         "        } else if (jt == 7u) {\n"
         "            float fv[6] = {lfn.x, lfn.y, lfn.z, lfl.x, lfl.y, lfl.z};\n"
         "            for (uint k = 0u; k < 6u; k++) {\n"
         "                float tv = fv[k] + M.arm[i]*qdd[d+int(k)] + M.damp[i]*qd[d+int(k)];\n"
         "                if (!isfinite(tv)) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "                tau_o[d+int(k)] = tv;\n"
         "            }\n"
         "        }\n"
         "        if (p >= 0) {\n"
         "            float qi = (jt <= 5u) ? q[d] : 0.0f;\n"
         "            float3 qa = (jt == 7u) ? float3(q[d], q[d+1], q[d+2]) : float3(0.0f);\n"
         "            float3 qp = (jt == 7u) ? float3(q[d+3], q[d+4], q[d+5]) : float3(0.0f);\n"
         "            float Rr[9]; float3 pr, np, lp;\n"
         "            link_rel_pose_cs(M, i, qi, cq[i], sq[i], qa, qp, Rr, pr);\n"
         "            xform_force_m(Rr, pr, lfn, lfl, np, lp);\n"
         "            fn[p] += np; fl[p] += lp;\n"
         "        }\n"
         "    }\n"
         "}\n"
         "\n"
         "kernel void rob_crba_t1_32_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_all [[buffer(1)]],\n"
         "    device float *m_all [[buffer(2)]],\n"
         "    device atomic_uint *err_flag [[buffer(3)]],\n"
         "    constant GpuRobDynP &P [[buffer(4)]],\n"
         "    uint gid [[thread_position_in_grid]]) {\n"
         "    if (gid >= P.b_count) return;\n"
         "    const uint b = P.b_start + gid;\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q = q_all + ulong(b) * nd;\n"
         "    uint eb = check_vec_dev(q, nd);\n"
         "    if (eb != 0u) { atomic_fetch_or_explicit(err_flag, eb, memory_order_relaxed); return; }\n"
         "    float Ic[32 * 21u], cq[32], sq[32];\n"
         "    for (uint i = 0u; i < nl; i++) {\n"
         "        uint jt = M.joint[i]; int d = M.dof_off[i];\n"
         "        float qi = (jt <= 2u) ? q[d] : 0.0f;\n"
         "        cq[i] = (jt <= 2u) ? cos(qi) : 1.0f;\n"
         "        sq[i] = (jt <= 2u) ? sin(qi) : 0.0f;\n"
         "        for (uint k = 0u; k < 21u; k++) Ic[i * 21u + k] = M.I_sym[i * 21u + k];\n"
         "    }\n"
         "    device float *mo = m_all + ulong(b) * nd * nd;\n"
         "    for (uint k = 0u; k < nd * nd; k++) mo[k] = 0.0f;\n"
         "    for (int ii = int(nl) - 1; ii >= 0; ii--) {\n"
         "        uint i = uint(ii); int p = M.parent[i];\n"
         "        if (p >= 0) {\n"
         "            uint jt = M.joint[i]; int d = M.dof_off[i];\n"
         "            float qi = (jt <= 5u) ? q[d] : 0.0f;\n"
         "            float3 qa = (jt == 7u) ? float3(q[d], q[d+1], q[d+2]) : float3(0.0f);\n"
         "            float3 qp = (jt == 7u) ? float3(q[d+3], q[d+4], q[d+5]) : float3(0.0f);\n"
         "            float Rr[9], ic_loc[21], io[21]; float3 pr;\n"
         "            link_rel_pose_cs(M, i, qi, cq[i], sq[i], qa, qp, Rr, pr);\n"
         "            for (uint k = 0u; k < 21u; k++) ic_loc[k] = Ic[i * 21u + k];\n"
         "            xform_sym6_out(Rr, pr, ic_loc, io);\n"
         "            for (uint k = 0u; k < 21u; k++) Ic[uint(p) * 21u + k] += io[k];\n"
         "        }\n"
         "    }\n"
         "    for (uint i = 0u; i < nl; i++) {\n"
         "        uint jt = M.joint[i]; int di = M.dof_off[i];\n"
         "        if (jt <= 5u) {\n"
         "            float F[6];\n"
         "            for (uint r = 0u; r < 6u; r++) F[r] = Ic[i * 21u + SYM6_IDX[r][jt]];\n"
         "            mo[uint(di) * nd + uint(di)] = F[jt] + M.arm[i];\n"
         "            float3 lfn = float3(F[0], F[1], F[2]), lfl = float3(F[3], F[4], F[5]);\n"
         "            int j = int(i);\n"
         "            while (M.parent[j] >= 0) {\n"
         "                uint ju = uint(j); uint jtj = M.joint[ju]; int dj = M.dof_off[ju];\n"
         "                float qj = (jtj <= 5u) ? q[dj] : 0.0f;\n"
         "                float3 qa = (jtj == 7u) ? float3(q[dj], q[dj+1], q[dj+2]) : float3(0.0f);\n"
         "                float3 qp = (jtj == 7u) ? float3(q[dj+3], q[dj+4], q[dj+5]) : float3(0.0f);\n"
         "                float Rj[9]; float3 pj, np, lp;\n"
         "                link_rel_pose_cs(M, ju, qj, cq[ju], sq[ju], qa, qp, Rj, pj);\n"
         "                xform_force_m(Rj, pj, lfn, lfl, np, lp);\n"
         "                lfn = np; lfl = lp;\n"
         "                j = M.parent[ju]; jtj = M.joint[j]; dj = M.dof_off[j];\n"
         "                if (jtj <= 5u) {\n"
         "                    float val = (jtj==0u)?lfn.x:((jtj==1u)?lfn.y:((jtj==2u)?lfn.z:((jtj==3u)?lfl.x:((jtj==4u)?lfl.y:lfl.z))));\n"
         "                    mo[uint(di)*nd + uint(dj)] = val; mo[uint(dj)*nd + uint(di)] = val;\n"
         "                } else if (jtj == 7u) {\n"
         "                    float fv[6] = {lfn.x, lfn.y, lfn.z, lfl.x, lfl.y, lfl.z};\n"
         "                    for (uint k = 0u; k < 6u; k++) {\n"
         "                        mo[uint(di)*nd + uint(dj) + k] = fv[k];\n"
         "                        mo[(uint(dj) + k)*nd + uint(di)] = fv[k];\n"
         "                    }\n"
         "                }\n"
         "            }\n"
         "        } else if (jt == 7u) {\n"
         "            for (uint r = 0u; r < 6u; r++)\n"
         "                for (uint c = 0u; c < 6u; c++)\n"
         "                    mo[(uint(di)+r)*nd + (uint(di)+c)] = Ic[i*21u + SYM6_IDX[r][c]] + (r==c ? M.arm[i] : 0.0f);\n"
         "        }\n"
         "    }\n"
         "}\n"
         "\n"
         "// Zero-stack-spill AoSoA-32 (32-thread coalesced, zero set-aliasing) 1-thread/robot O(N) ABA (nl <= 32)\n"
         "kernel void rob_aba_t1_32_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_all [[buffer(1)]],\n"
         "    const device float *qd_all [[buffer(2)]],\n"
         "    const device float *tau_all [[buffer(3)]],\n"
         "    const device float *fext_all [[buffer(4)]],\n"
         "    device float *qdd_all [[buffer(5)]],\n"
         "    device atomic_uint *err_flag [[buffer(6)]],\n"
         "    constant GpuRobDynP &P [[buffer(7)]],\n"
         "    device float *ws_all [[buffer(8)]],\n"
         "    uint gid [[thread_position_in_grid]]) {\n"
         "    if (gid >= P.b_count) return;\n"
         "    const uint b = P.b_start + gid;\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q = q_all + ulong(b) * nd;\n"
         "    const device float *qd = qd_all + ulong(b) * nd;\n"
         "    const device float *tau = tau_all + ulong(b) * nd;\n"
         "    uint eb = check_vec_dev(q, nd) | check_vec_dev(qd, nd) | check_vec_dev(tau, nd);\n"
         "    if (P.has_fext != 0u) eb |= check_vec_dev(fext_all + ulong(b) * nl * 6u, nl * 6u);\n"
         "    if (eb != 0u) { atomic_fetch_or_explicit(err_flag, eb, memory_order_relaxed); return; }\n"
         "\n"
         "    const uint sg_off = gid & 31u;\n"
         "    const uint sg_g = gid >> 5;\n"
         "    device float *w_IA  = ws_all + ulong(sg_g) * (49u * nl) * 32u + sg_off;\n"
         "    device float *w_Uv  = w_IA  + (nl * 21u) * 32u;\n"
         "    device float *w_v6  = w_Uv  + (nl * 6u) * 32u;\n"
         "    device float *w_c6  = w_v6  + (nl * 6u) * 32u;\n"
         "    device float *w_pA  = w_c6  + (nl * 6u) * 32u;\n"
         "    device float *w_sc4 = w_pA  + (nl * 6u) * 32u;\n"
         "\n"
         "    for (uint i = 0u; i < nl; i++) {\n"
         "        uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "        float qi = (jt <= 5u) ? q[d] : 0.0f;\n"
         "        float ci = (jt <= 2u) ? cos(qi) : 1.0f;\n"
         "        float si = (jt <= 2u) ? sin(qi) : 0.0f;\n"
         "        w_sc4[(i*4u + 2u) * 32u] = ci;\n"
         "        w_sc4[(i*4u + 3u) * 32u] = si;\n"
         "        float3 qa = (jt == 7u) ? float3(q[d], q[d+1], q[d+2]) : float3(0.0f);\n"
         "        float3 qp = (jt == 7u) ? float3(q[d+3], q[d+4], q[d+5]) : float3(0.0f);\n"
         "        float Rr[9]; float3 pr;\n"
         "        link_rel_pose_cs(M, i, qi, ci, si, qa, qp, Rr, pr);\n"
         "        float3 vjw = float3(0.0f), vju = float3(0.0f);\n"
         "        if (jt == 0u) vjw.x = qd[d]; else if (jt == 1u) vjw.y = qd[d]; else if (jt == 2u) vjw.z = qd[d];\n"
         "        else if (jt == 3u) vju.x = qd[d]; else if (jt == 4u) vju.y = qd[d]; else if (jt == 5u) vju.z = qd[d];\n"
         "        else if (jt == 7u) { vjw = float3(qd[d], qd[d+1], qd[d+2]); vju = float3(qd[d+3], qd[d+4], qd[d+5]); }\n"
         "        float3 lvw, lvu, lcw, lcu;\n"
         "        if (p < 0) { lvw = vjw; lvu = vju; lcw = float3(0.0f); lcu = float3(0.0f); }\n"
         "        else {\n"
         "            uint pu = uint(p) * 6u;\n"
         "            float3 vpw = float3(w_v6[(pu)*32u], w_v6[(pu+1u)*32u], w_v6[(pu+2u)*32u]);\n"
         "            float3 vpu = float3(w_v6[(pu+3u)*32u], w_v6[(pu+4u)*32u], w_v6[(pu+5u)*32u]);\n"
         "            float3 vxw, vxu;\n"
         "            xform_motion_m(Rr, pr, vpw, vpu, vxw, vxu);\n"
         "            lvw = vxw + vjw; lvu = vxu + vju;\n"
         "            lcw = cross(lvw, vjw); lcu = cross(lvw, vju) + cross(lvu, vjw);\n"
         "        }\n"
         "        uint iu = i * 6u;\n"
         "        w_v6[(iu)*32u]=lvw.x; w_v6[(iu+1u)*32u]=lvw.y; w_v6[(iu+2u)*32u]=lvw.z;\n"
         "        w_v6[(iu+3u)*32u]=lvu.x; w_v6[(iu+4u)*32u]=lvu.y; w_v6[(iu+5u)*32u]=lvu.z;\n"
         "        w_c6[(iu)*32u]=lcw.x; w_c6[(iu+1u)*32u]=lcw.y; w_c6[(iu+2u)*32u]=lcw.z;\n"
         "        w_c6[(iu+3u)*32u]=lcu.x; w_c6[(iu+4u)*32u]=lcu.y; w_c6[(iu+5u)*32u]=lcu.z;\n"
         "        float Is[21];\n"
         "        for (uint k = 0u; k < 21u; k++) { Is[k] = M.I_sym[i*21u+k]; w_IA[(i*21u+k)*32u] = Is[k]; }\n"
         "        float3 Ivn, Ivl;\n"
         "        sym6_mul_m(Is, lvw, lvu, Ivn, Ivl);\n"
         "        float3 pn = cross(lvw, Ivn) + cross(lvu, Ivl), pl = cross(lvw, Ivl);\n"
         "        if (P.has_fext != 0u) {\n"
         "            const device float *fe = fext_all + ulong(b) * nl * 6u + i * 6u;\n"
         "            pn -= float3(fe[0], fe[1], fe[2]); pl -= float3(fe[3], fe[4], fe[5]);\n"
         "        }\n"
         "        w_pA[(iu)*32u]=pn.x; w_pA[(iu+1u)*32u]=pn.y; w_pA[(iu+2u)*32u]=pn.z;\n"
         "        w_pA[(iu+3u)*32u]=pl.x; w_pA[(iu+4u)*32u]=pl.y; w_pA[(iu+5u)*32u]=pl.z;\n"
         "    }\n"
         "    for (int ii = int(nl) - 1; ii >= 0; ii--) {\n"
         "        uint i = uint(ii); uint iu = i * 6u; uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "        float3 pn = float3(w_pA[(iu)*32u], w_pA[(iu+1u)*32u], w_pA[(iu+2u)*32u]);\n"
         "        float3 pl = float3(w_pA[(iu+3u)*32u], w_pA[(iu+4u)*32u], w_pA[(iu+5u)*32u]);\n"
         "        if (jt <= 5u) {\n"
         "            float IA_loc[21], uloc[6];\n"
         "            for (uint k = 0u; k < 21u; k++) IA_loc[k] = w_IA[(i*21u+k)*32u];\n"
         "            for (uint r = 0u; r < 6u; r++) { uloc[r] = IA_loc[SYM6_IDX[r][jt]]; w_Uv[(iu+r)*32u] = uloc[r]; }\n"
         "            float dv = uloc[jt] + M.arm[i];\n"
         "            if (!isfinite(dv)) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "            if (!(dv > 1.0e-12f)) { atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed); return; }\n"
         "            float inv_d = 1.0f / dv;\n"
         "            w_sc4[(i*4u+0u)*32u] = inv_d;\n"
         "            float pj = (jt==0u)?pn.x:((jt==1u)?pn.y:((jt==2u)?pn.z:((jt==3u)?pl.x:((jt==4u)?pl.y:pl.z))));\n"
         "            float uv = tau[d] - M.damp[i]*qd[d] - pj;\n"
         "            w_sc4[(i*4u+1u)*32u] = uv;\n"
         "            if (p >= 0) {\n"
         "                float Ia[21], io[21], Rr[9]; float3 pr;\n"
         "                link_rel_pose_cs(M, i, q[d], w_sc4[(i*4u+2u)*32u], w_sc4[(i*4u+3u)*32u],\n"
         "                                 float3(0.0f), float3(0.0f), Rr, pr);\n"
         "                uint idx = 0u;\n"
         "                for (uint r = 0u; r < 6u; r++)\n"
         "                    for (uint c = r; c < 6u; c++) { Ia[idx] = IA_loc[idx] - uloc[r]*uloc[c]*inv_d; idx++; }\n"
         "                float3 lcw = float3(w_c6[(iu)*32u], w_c6[(iu+1u)*32u], w_c6[(iu+2u)*32u]);\n"
         "                float3 lcu = float3(w_c6[(iu+3u)*32u], w_c6[(iu+4u)*32u], w_c6[(iu+5u)*32u]);\n"
         "                float3 Iacn, Iacl, np, lp;\n"
         "                sym6_mul_m(Ia, lcw, lcu, Iacn, Iacl);\n"
         "                float ud = uv * inv_d;\n"
         "                xform_sym6_out(Rr, pr, Ia, io);\n"
         "                for (uint k = 0u; k < 21u; k++) w_IA[(uint(p)*21u+k)*32u] += io[k];\n"
         "                xform_force_m(Rr, pr, pn + Iacn + float3(uloc[0],uloc[1],uloc[2])*ud,\n"
         "                              pl + Iacl + float3(uloc[3],uloc[4],uloc[5])*ud, np, lp);\n"
         "                uint pu = uint(p) * 6u;\n"
         "                w_pA[(pu)*32u]+=np.x; w_pA[(pu+1u)*32u]+=np.y; w_pA[(pu+2u)*32u]+=np.z;\n"
         "                w_pA[(pu+3u)*32u]+=lp.x; w_pA[(pu+4u)*32u]+=lp.y; w_pA[(pu+5u)*32u]+=lp.z;\n"
         "            }\n"
         "        } else if (jt == 6u && p >= 0) {\n"
         "            float IA_loc[21], io[21], Rr[9]; float3 pr, Iacn, Iacl, np, lp;\n"
         "            link_rel_pose_cs(M, i, 0.0f, 1.0f, 0.0f, float3(0.0f), float3(0.0f), Rr, pr);\n"
         "            for (uint k = 0u; k < 21u; k++) IA_loc[k] = w_IA[(i*21u+k)*32u];\n"
         "            float3 lcw = float3(w_c6[(iu)*32u], w_c6[(iu+1u)*32u], w_c6[(iu+2u)*32u]);\n"
         "            float3 lcu = float3(w_c6[(iu+3u)*32u], w_c6[(iu+4u)*32u], w_c6[(iu+5u)*32u]);\n"
         "            sym6_mul_m(IA_loc, lcw, lcu, Iacn, Iacl);\n"
         "            xform_sym6_out(Rr, pr, IA_loc, io);\n"
         "            for (uint k = 0u; k < 21u; k++) w_IA[(uint(p)*21u+k)*32u] += io[k];\n"
         "            xform_force_m(Rr, pr, pn + Iacn, pl + Iacl, np, lp);\n"
         "            uint pu = uint(p) * 6u;\n"
         "            w_pA[(pu)*32u]+=np.x; w_pA[(pu+1u)*32u]+=np.y; w_pA[(pu+2u)*32u]+=np.z;\n"
         "            w_pA[(pu+3u)*32u]+=lp.x; w_pA[(pu+4u)*32u]+=lp.y; w_pA[(pu+5u)*32u]+=lp.z;\n"
         "        }\n"
         "    }\n"
         "    device float *qdd_o = qdd_all + ulong(b) * nd;\n"
         "    const float3 a0u = float3(-M.grav[0], -M.grav[1], -M.grav[2]);\n"
         "    for (uint i = 0u; i < nl; i++) {\n"
         "        uint iu = i * 6u; uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "        float qi = (jt <= 5u) ? q[d] : 0.0f;\n"
         "        float3 qa = (jt == 7u) ? float3(q[d], q[d+1], q[d+2]) : float3(0.0f);\n"
         "        float3 qp = (jt == 7u) ? float3(q[d+3], q[d+4], q[d+5]) : float3(0.0f);\n"
         "        float Rr[9]; float3 pr, apw, apu;\n"
         "        link_rel_pose_cs(M, i, qi, w_sc4[(i*4u+2u)*32u], w_sc4[(i*4u+3u)*32u], qa, qp, Rr, pr);\n"
         "        if (p < 0) xform_motion_m(Rr, pr, float3(0.0f), a0u, apw, apu);\n"
         "        else {\n"
         "            uint pu = uint(p) * 6u;\n"
         "            float3 awp = float3(w_v6[(pu)*32u], w_v6[(pu+1u)*32u], w_v6[(pu+2u)*32u]);\n"
         "            float3 aup = float3(w_v6[(pu+3u)*32u], w_v6[(pu+4u)*32u], w_v6[(pu+5u)*32u]);\n"
         "            xform_motion_m(Rr, pr, awp, aup, apw, apu);\n"
         "            apw += float3(w_c6[(iu)*32u], w_c6[(iu+1u)*32u], w_c6[(iu+2u)*32u]);\n"
         "            apu += float3(w_c6[(iu+3u)*32u], w_c6[(iu+4u)*32u], w_c6[(iu+5u)*32u]);\n"
         "        }\n"
         "        if (jt <= 5u) {\n"
         "            float dot_u = w_Uv[(iu)*32u]*apw.x + w_Uv[(iu+1u)*32u]*apw.y +\n"
         "                          w_Uv[(iu+2u)*32u]*apw.z + w_Uv[(iu+3u)*32u]*apu.x +\n"
         "                          w_Uv[(iu+4u)*32u]*apu.y + w_Uv[(iu+5u)*32u]*apu.z;\n"
         "            float qdd_i = (w_sc4[(i*4u+1u)*32u] - dot_u) * w_sc4[(i*4u+0u)*32u];\n"
         "            if (!isfinite(qdd_i)) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "            qdd_o[d] = qdd_i;\n"
         "            if (jt==0u) apw.x+=qdd_i; else if(jt==1u) apw.y+=qdd_i; else if(jt==2u) apw.z+=qdd_i;\n"
         "            else if(jt==3u) apu.x+=qdd_i; else if(jt==4u) apu.y+=qdd_i; else apu.z+=qdd_i;\n"
         "        } else if (jt == 7u) {\n"
         "            float IA_loc[21], IA_reg[21];\n"
         "            for (uint k = 0u; k < 21u; k++) { IA_loc[k] = w_IA[(i*21u+k)*32u]; IA_reg[k] = IA_loc[k]; }\n"
         "            IA_reg[0]+=M.arm[i]; IA_reg[6]+=M.arm[i]; IA_reg[11]+=M.arm[i];\n"
         "            IA_reg[15]+=M.arm[i]; IA_reg[18]+=M.arm[i]; IA_reg[20]+=M.arm[i];\n"
         "            float3 IAapn, IAapl; sym6_mul_m(IA_loc, apw, apu, IAapn, IAapl);\n"
         "            float rhs[6] = {\n"
         "                tau[d+0]-M.damp[i]*qd[d+0]-w_pA[(iu+0u)*32u]-IAapn.x,\n"
         "                tau[d+1]-M.damp[i]*qd[d+1]-w_pA[(iu+1u)*32u]-IAapn.y,\n"
         "                tau[d+2]-M.damp[i]*qd[d+2]-w_pA[(iu+2u)*32u]-IAapn.z,\n"
         "                tau[d+3]-M.damp[i]*qd[d+3]-w_pA[(iu+3u)*32u]-IAapl.x,\n"
         "                tau[d+4]-M.damp[i]*qd[d+4]-w_pA[(iu+4u)*32u]-IAapl.y,\n"
         "                tau[d+5]-M.damp[i]*qd[d+5]-w_pA[(iu+5u)*32u]-IAapl.z\n"
         "            };\n"
         "            float qdd_f[6];\n"
         "            if (!chol6_solve_m(IA_reg, rhs, qdd_f)) {\n"
         "                atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed);\n"
         "                return;\n"
         "            }\n"
         "            for (uint k = 0u; k < 6u; k++) {\n"
         "                if (!isfinite(qdd_f[k])) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "                qdd_o[d + int(k)] = qdd_f[k];\n"
         "            }\n"
         "            apw += float3(qdd_f[0], qdd_f[1], qdd_f[2]);\n"
         "            apu += float3(qdd_f[3], qdd_f[4], qdd_f[5]);\n"
         "        }\n"
         "        w_v6[(iu)*32u]=apw.x; w_v6[(iu+1u)*32u]=apw.y; w_v6[(iu+2u)*32u]=apw.z;\n"
         "        w_v6[(iu+3u)*32u]=apu.x; w_v6[(iu+4u)*32u]=apu.y; w_v6[(iu+5u)*32u]=apu.z;\n"
         "    }\n"
         "}\n";
}

static NSString *robotics_metal_source_part2(void)
{
    return
        @"// ---------------------------------------------------------------------------\n"
         "// Pillar 3: Multi-Step Symplectic Contact Rollout + PGS Friction-Cone LCP\n"
         "// ---------------------------------------------------------------------------\n"
         "\n"
         "static inline void make_tangent_m(float3 n, thread float3 &t1, thread float3 &t2) {\n"
         "    float3 ref = (fabs(n.x) < 0.9f) ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);\n"
         "    t1 = normalize(cross(ref, n));\n"
         "    t2 = cross(n, t1);\n"
         "}\n"
         "\n"
         "static inline uint eval_terrain_m(constant GpuRobContactP &P,\n"
         "                                  const device float *hf, float3 pc, float rad,\n"
         "                                  thread float &phi_out, thread float3 &n_out,\n"
         "                                  thread float3 &pk_out) {\n"
         "    if (P.terrain == 0u) {\n"
         "        n_out = float3(P.plane_n[0], P.plane_n[1], P.plane_n[2]);\n"
         "        phi_out = dot(n_out, pc) - P.plane_d - rad;\n"
         "        pk_out = pc - rad * n_out;\n"
         "        return 0u;\n"
         "    }\n"
         "    float fx_raw = (pc.x - P.hf_x0) / P.hf_dx;\n"
         "    float fy_raw = (pc.y - P.hf_y0) / P.hf_dy;\n"
         "    if (!isfinite(fx_raw) || !isfinite(fy_raw)) return 1u;\n"
         "    float mx = float(P.hf_nx - 1u);\n"
         "    float my = float(P.hf_ny - 1u);\n"
         "    float fx = clamp(fx_raw, 0.0f, mx);\n"
         "    float fy = clamp(fy_raw, 0.0f, my);\n"
         "    uint ix = uint(int(clamp(floor(fx), 0.0f, float(P.hf_nx - 2u))));\n"
         "    uint iy = uint(int(clamp(floor(fy), 0.0f, float(P.hf_ny - 2u))));\n"
         "    float tx = clamp(fx - float(ix), 0.0f, 1.0f);\n"
         "    float ty = clamp(fy - float(iy), 0.0f, 1.0f);\n"
         "    uint nx = P.hf_nx;\n"
         "    float h00 = hf[iy * nx + ix];\n"
         "    float h10 = hf[iy * nx + ix + 1u];\n"
         "    float h01 = hf[(iy + 1u) * nx + ix];\n"
         "    float h11 = hf[(iy + 1u) * nx + ix + 1u];\n"
         "    if (!isfinite(h00) || !isfinite(h10) || !isfinite(h01) || !isfinite(h11)) return 1u;\n"
         "    float h0 = h00 + tx * (h10 - h00);\n"
         "    float h1 = h01 + tx * (h11 - h01);\n"
         "    float h = h0 + ty * (h1 - h0);\n"
         "    float dhdx = ((1.0f - ty) * (h10 - h00) + ty * (h11 - h01)) / P.hf_dx;\n"
         "    float dhdy = ((1.0f - tx) * (h01 - h00) + tx * (h11 - h10)) / P.hf_dy;\n"
         "    float inv_n = rsqrt(dhdx * dhdx + dhdy * dhdy + 1.0f);\n"
         "    n_out = float3(-dhdx * inv_n, -dhdy * inv_n, inv_n);\n"
         "    phi_out = (pc.z - h) * n_out.z - rad;\n"
         "    pk_out = pc - rad * n_out;\n"
         "    return 0u;\n"
         "}\n"
         "\n"
         "kernel void rob_step_contact_sg32_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_in_all [[buffer(1)]],\n"
         "    const device float *qd_in_all [[buffer(2)]],\n"
         "    const device float *tau_all [[buffer(3)]],\n"
         "    const device float *hf_heights [[buffer(4)]],\n"
         "    device float *q_out_all [[buffer(5)]],\n"
         "    device float *qd_out_all [[buffer(6)]],\n"
         "    device float *lam_out_all [[buffer(7)]],\n"
         "    device uint *act_out_all [[buffer(8)]],\n"
         "    device atomic_uint *err_flag [[buffer(9)]],\n"
         "    constant GpuRobContactP &P [[buffer(10)]],\n"
         "    uint tgid [[threadgroup_position_in_grid]],\n"
         "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
         "    // 1 simdgroup (32 threads) per robot; 100% TG-resident across all N_steps!\n"
         "    // Handles nl <= 32, nd <= 32, n_spheres <= 8 (~22.5 KiB TG SRAM <= 32 KiB).\n"
         "    threadgroup float s_q[32];\n"
         "    threadgroup float s_qd[32];\n"
         "    threadgroup float s_tau[32];\n"
         "    threadgroup float s_qds[32];\n"
         "    threadgroup float s_IA[32][21];\n"
         "    threadgroup float s_tmpI[32][21];\n"
         "    threadgroup float s_Rw[32][9];\n"
         "    threadgroup float s_pw[32][3];\n"
         "    threadgroup float s_v6[32][6];\n"
         "    threadgroup float s_pa[32][6];\n"
         "    threadgroup float s_M[32 * 32];\n"
         "    threadgroup float s_Jc[24 * 32];\n"
         "    threadgroup float s_Y[24 * 32];\n"
         "    threadgroup float s_W[24 * 24];\n"
         "    threadgroup float s_rhs[24];\n"
         "    threadgroup float s_lam[24];\n"
         "    threadgroup uint s_act_idx[8];\n"
         "    threadgroup float s_act_phi[8];\n"
         "    threadgroup float s_act_mu[8];\n"
         "    threadgroup float s_act_n[8][3];\n"
         "    threadgroup float s_act_t1[8][3];\n"
         "    threadgroup float s_act_t2[8][3];\n"
         "    threadgroup float s_act_pk[8][3];\n"
         "    threadgroup uint s_n_act;\n"
         "    threadgroup float s_tmp_v[32];\n"
         "\n"
         "    if (tgid >= P.b_count) return;\n"
         "    const uint b = P.b_start + tgid;\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const device float *q_in = q_in_all + ulong(b) * nd;\n"
         "    const device float *qd_in = qd_in_all + ulong(b) * nd;\n"
         "    const device float *tau_in = tau_all + ulong(b) * nd;\n"
         "\n"
         "    uint my_eb = 0u;\n"
         "    if (sg_tid < nd) {\n"
         "        float x0 = q_in[sg_tid], x1 = qd_in[sg_tid], x2 = tau_in[sg_tid];\n"
         "        if (!isfinite(x0) || !isfinite(x1) || !isfinite(x2)) my_eb |= 1u;\n"
         "        else if (fabs(x0) > MAX_STATE_VAL || fabs(x1) > MAX_STATE_VAL ||\n"
         "                 fabs(x2) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        s_q[sg_tid] = x0;\n"
         "        s_qd[sg_tid] = x1;\n"
         "        s_tau[sg_tid] = x2;\n"
         "    } else {\n"
         "        s_q[sg_tid] = 0.0f;\n"
         "        s_qd[sg_tid] = 0.0f;\n"
         "        s_tau[sg_tid] = 0.0f;\n"
         "    }\n"
         "    const uint init_eb = simd_or(my_eb);\n"
         "    if (init_eb != 0u) {\n"
         "        if (sg_tid == 0u) atomic_fetch_or_explicit(err_flag, init_eb, memory_order_relaxed);\n"
         "        return;\n"
         "    }\n"
         "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "    const uint jt = (sg_tid < nl) ? M.joint[sg_tid] : 6u;\n"
         "    const int dof = (sg_tid < nl) ? M.dof_off[sg_tid] : -1;\n"
         "    const int par = (sg_tid < nl) ? M.parent[sg_tid] : -1;\n"
         "    const uint my_depth = (sg_tid < nl) ? M.depth[sg_tid] : 0u;\n"
         "    const float3 a0u = float3(-M.grav[0], -M.grav[1], -M.grav[2]);\n"
         "\n"
         "    uint last_n_act = 0u;\n"
         "    float last_lam_val[24];\n"
         "    for (uint k = 0u; k < 24u; k++) last_lam_val[k] = 0.0f;\n"
         "\n"
         "    for (uint step = 0u; step < P.n_steps; step++) {\n"
         "        // 1. Parallel ABA + World FK (Rw, pw)\n"
         "        float Rr[9];\n"
         "        float3 pr = float3(0.0f);\n"
         "        float3 vjw = float3(0.0f), vju = float3(0.0f);\n"
         "        if (sg_tid < nl) {\n"
         "            link_rel_pose_tg(M, sg_tid, s_q, Rr, pr);\n"
         "            if (jt == 0u) vjw.x = s_qd[dof];\n"
         "            else if (jt == 1u) vjw.y = s_qd[dof];\n"
         "            else if (jt == 2u) vjw.z = s_qd[dof];\n"
         "            else if (jt == 3u) vju.x = s_qd[dof];\n"
         "            else if (jt == 4u) vju.y = s_qd[dof];\n"
         "            else if (jt == 5u) vju.z = s_qd[dof];\n"
         "            else if (jt == 7u) {\n"
         "                vjw = float3(s_qd[dof], s_qd[dof+1], s_qd[dof+2]);\n"
         "                vju = float3(s_qd[dof+3], s_qd[dof+4], s_qd[dof+5]);\n"
         "            }\n"
         "        }\n"
         "        float3 vw = float3(0.0f), vu = float3(0.0f);\n"
         "        float3 cw = float3(0.0f), cu = float3(0.0f);\n"
         "        for (uint dep = 0u; dep <= M.max_depth; dep++) {\n"
         "            if (sg_tid < nl && my_depth == dep) {\n"
         "                float Rw[9];\n"
         "                float3 pw;\n"
         "                if (par < 0) {\n"
         "                    for (uint k = 0u; k < 9u; k++) Rw[k] = Rr[k];\n"
         "                    pw = pr;\n"
         "                    vw = vjw; vu = vju;\n"
         "                    cw = float3(0.0f); cu = float3(0.0f);\n"
         "                } else {\n"
         "                    float Rp[9];\n"
         "                    for (uint k = 0u; k < 9u; k++) Rp[k] = s_Rw[par][k];\n"
         "                    float3 pp = float3(s_pw[par][0], s_pw[par][1], s_pw[par][2]);\n"
         "                    m3_mul(Rp, Rr, Rw);\n"
         "                    pw = pp + m3_mul_v(Rp, pr);\n"
         "                    float3 vxw, vxu;\n"
         "                    xform_motion_m(Rr, pr,\n"
         "                                   float3(s_v6[par][0], s_v6[par][1], s_v6[par][2]),\n"
         "                                   float3(s_v6[par][3], s_v6[par][4], s_v6[par][5]),\n"
         "                                   vxw, vxu);\n"
         "                    vw = vxw + vjw; vu = vxu + vju;\n"
         "                    cw = cross(vw, vjw);\n"
         "                    cu = cross(vw, vju) + cross(vu, vjw);\n"
         "                }\n"
         "                for (uint k = 0u; k < 9u; k++) s_Rw[sg_tid][k] = Rw[k];\n"
         "                s_pw[sg_tid][0] = pw.x; s_pw[sg_tid][1] = pw.y; s_pw[sg_tid][2] = pw.z;\n"
         "                s_v6[sg_tid][0] = vw.x; s_v6[sg_tid][1] = vw.y; s_v6[sg_tid][2] = vw.z;\n"
         "                s_v6[sg_tid][3] = vu.x; s_v6[sg_tid][4] = vu.y; s_v6[sg_tid][5] = vu.z;\n"
         "            }\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        }\n"
         "\n"
         "        float3 pAn = float3(0.0f), pAl = float3(0.0f);\n"
         "        if (sg_tid < nl) {\n"
         "            float Is[21];\n"
         "            for (uint k = 0u; k < 21u; k++) {\n"
         "                Is[k] = M.I_sym[sg_tid * 21u + k];\n"
         "                s_IA[sg_tid][k] = Is[k];\n"
         "            }\n"
         "            float3 Ivn, Ivl;\n"
         "            sym6_mul_m(Is, vw, vu, Ivn, Ivl);\n"
         "            pAn = cross(vw, Ivn) + cross(vu, Ivl);\n"
         "            pAl = cross(vw, Ivl);\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "        float Uv[6] = {0,0,0,0,0,0};\n"
         "        float d_piv = 1.0f, u_val = 0.0f;\n"
         "        uint step_eb = 0u;\n"
         "        for (int dep = int(M.max_depth); dep >= 0; dep--) {\n"
         "            if (sg_tid < nl && int(my_depth) == dep) {\n"
         "                float IA_loc[21];\n"
         "                for (uint k = 0u; k < 21u; k++) IA_loc[k] = s_IA[sg_tid][k];\n"
         "                int ch = M.first_child[sg_tid];\n"
         "                while (ch >= 0) {\n"
         "                    for (uint k = 0u; k < 21u; k++) IA_loc[k] += s_tmpI[ch][k];\n"
         "                    pAn += float3(s_pa[ch][0], s_pa[ch][1], s_pa[ch][2]);\n"
         "                    pAl += float3(s_pa[ch][3], s_pa[ch][4], s_pa[ch][5]);\n"
         "                    ch = M.next_sibling[ch];\n"
         "                }\n"
         "                for (uint k = 0u; k < 21u; k++) s_IA[sg_tid][k] = IA_loc[k];\n"
         "                if (jt <= 5u) {\n"
         "                    for (uint r = 0u; r < 6u; r++) Uv[r] = IA_loc[SYM6_IDX[r][jt]];\n"
         "                    d_piv = Uv[jt] + M.arm[sg_tid];\n"
         "                    if (!isfinite(d_piv)) step_eb |= 1u;\n"
         "                    else if (!(d_piv > 1.0e-12f)) step_eb |= 2u;\n"
         "                    float pAj = (jt == 0u) ? pAn.x : ((jt == 1u) ? pAn.y : ((jt == 2u) ? pAn.z :\n"
         "                                ((jt == 3u) ? pAl.x : ((jt == 4u) ? pAl.y : pAl.z))));\n"
         "                    u_val = s_tau[dof] - M.damp[sg_tid] * s_qd[dof] - pAj;\n"
         "                    if (par >= 0 && step_eb == 0u) {\n"
         "                        float inv_d = 1.0f / d_piv;\n"
         "                        float Ia[21], io[21];\n"
         "                        uint idx = 0u;\n"
         "                        for (uint r = 0u; r < 6u; r++)\n"
         "                            for (uint c = r; c < 6u; c++) { Ia[idx] = IA_loc[idx] - Uv[r]*Uv[c]*inv_d; idx++; }\n"
         "                        float3 Iacn, Iacl, np, lp;\n"
         "                        sym6_mul_m(Ia, cw, cu, Iacn, Iacl);\n"
         "                        float ud = u_val * inv_d;\n"
         "                        xform_sym6_out(Rr, pr, Ia, io);\n"
         "                        for (uint k = 0u; k < 21u; k++) s_tmpI[sg_tid][k] = io[k];\n"
         "                        xform_force_m(Rr, pr, pAn + Iacn + float3(Uv[0],Uv[1],Uv[2])*ud,\n"
         "                                      pAl + Iacl + float3(Uv[3],Uv[4],Uv[5])*ud, np, lp);\n"
         "                        s_pa[sg_tid][0]=np.x; s_pa[sg_tid][1]=np.y; s_pa[sg_tid][2]=np.z;\n"
         "                        s_pa[sg_tid][3]=lp.x; s_pa[sg_tid][4]=lp.y; s_pa[sg_tid][5]=lp.z;\n"
         "                    }\n"
         "                } else if (jt == 6u && par >= 0) {\n"
         "                    float io[21];\n"
         "                    float3 Iacn, Iacl, np, lp;\n"
         "                    sym6_mul_m(IA_loc, cw, cu, Iacn, Iacl);\n"
         "                    xform_sym6_out(Rr, pr, IA_loc, io);\n"
         "                    for (uint k = 0u; k < 21u; k++) s_tmpI[sg_tid][k] = io[k];\n"
         "                    xform_force_m(Rr, pr, pAn + Iacn, pAl + Iacl, np, lp);\n"
         "                    s_pa[sg_tid][0]=np.x; s_pa[sg_tid][1]=np.y; s_pa[sg_tid][2]=np.z;\n"
         "                    s_pa[sg_tid][3]=lp.x; s_pa[sg_tid][4]=lp.y; s_pa[sg_tid][5]=lp.z;\n"
         "                }\n"
         "            }\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        }\n"
         "        uint any_eb = simd_or(step_eb);\n"
         "        if (any_eb != 0u) {\n"
         "            if (sg_tid == 0u) atomic_fetch_or_explicit(err_flag, any_eb, memory_order_relaxed);\n"
         "            return;\n"
         "        }\n"
         "\n"
         "        for (uint dep = 0u; dep <= M.max_depth; dep++) {\n"
         "            if (sg_tid < nl && my_depth == dep) {\n"
         "                float3 apw, apu;\n"
         "                if (par < 0) {\n"
         "                    xform_motion_m(Rr, pr, float3(0.0f), a0u, apw, apu);\n"
         "                } else {\n"
         "                    xform_motion_m(Rr, pr,\n"
         "                                   float3(s_v6[par][0], s_v6[par][1], s_v6[par][2]),\n"
         "                                   float3(s_v6[par][3], s_v6[par][4], s_v6[par][5]),\n"
         "                                   apw, apu);\n"
         "                    apw += cw; apu += cu;\n"
         "                }\n"
         "                if (jt <= 5u) {\n"
         "                    float dot_u = Uv[0]*apw.x + Uv[1]*apw.y + Uv[2]*apw.z +\n"
         "                                  Uv[3]*apu.x + Uv[4]*apu.y + Uv[5]*apu.z;\n"
         "                    float qdd_i = (u_val - dot_u) / d_piv;\n"
         "                    float qds = s_qd[dof] + P.dt * qdd_i;\n"
         "                    if (!isfinite(qds)) step_eb |= 1u;\n"
         "                    s_qds[dof] = qds;\n"
         "                    if (jt == 0u) apw.x += qdd_i;\n"
         "                    else if (jt == 1u) apw.y += qdd_i;\n"
         "                    else if (jt == 2u) apw.z += qdd_i;\n"
         "                    else if (jt == 3u) apu.x += qdd_i;\n"
         "                    else if (jt == 4u) apu.y += qdd_i;\n"
         "                    else apu.z += qdd_i;\n"
         "                } else if (jt == 7u) {\n"
         "                    float IA_loc[21], IA_reg[21];\n"
         "                    for (uint k = 0u; k < 21u; k++) { IA_loc[k] = s_IA[sg_tid][k]; IA_reg[k] = IA_loc[k]; }\n"
         "                    IA_reg[0]+=M.arm[sg_tid]; IA_reg[6]+=M.arm[sg_tid]; IA_reg[11]+=M.arm[sg_tid];\n"
         "                    IA_reg[15]+=M.arm[sg_tid]; IA_reg[18]+=M.arm[sg_tid]; IA_reg[20]+=M.arm[sg_tid];\n"
         "                    float3 IAapn, IAapl;\n"
         "                    sym6_mul_m(IA_loc, apw, apu, IAapn, IAapl);\n"
         "                    float rhs6[6] = {\n"
         "                        s_tau[dof+0]-M.damp[sg_tid]*s_qd[dof+0]-pAn.x-IAapn.x,\n"
         "                        s_tau[dof+1]-M.damp[sg_tid]*s_qd[dof+1]-pAn.y-IAapn.y,\n"
         "                        s_tau[dof+2]-M.damp[sg_tid]*s_qd[dof+2]-pAn.z-IAapn.z,\n"
         "                        s_tau[dof+3]-M.damp[sg_tid]*s_qd[dof+3]-pAl.x-IAapl.x,\n"
         "                        s_tau[dof+4]-M.damp[sg_tid]*s_qd[dof+4]-pAl.y-IAapl.y,\n"
         "                        s_tau[dof+5]-M.damp[sg_tid]*s_qd[dof+5]-pAl.z-IAapl.z\n"
         "                    };\n"
         "                    float qdd_f[6];\n"
         "                    if (!chol6_solve_m(IA_reg, rhs6, qdd_f)) {\n"
         "                        step_eb |= 2u;\n"
         "                        for (uint k = 0u; k < 6u; k++) qdd_f[k] = 0.0f;\n"
         "                    }\n"
         "                    for (uint k = 0u; k < 6u; k++) {\n"
         "                        float qds = s_qd[dof + int(k)] + P.dt * qdd_f[k];\n"
         "                        if (!isfinite(qds)) step_eb |= 1u;\n"
         "                        s_qds[dof + int(k)] = qds;\n"
         "                    }\n"
         "                    apw += float3(qdd_f[0], qdd_f[1], qdd_f[2]);\n"
         "                    apu += float3(qdd_f[3], qdd_f[4], qdd_f[5]);\n"
         "                }\n"
         "                s_v6[sg_tid][0]=apw.x; s_v6[sg_tid][1]=apw.y; s_v6[sg_tid][2]=apw.z;\n"
         "                s_v6[sg_tid][3]=apu.x; s_v6[sg_tid][4]=apu.y; s_v6[sg_tid][5]=apu.z;\n"
         "            }\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        }\n"
         "        any_eb = simd_or(step_eb);\n"
         "        if (any_eb != 0u) {\n"
         "            if (sg_tid == 0u) atomic_fetch_or_explicit(err_flag, any_eb, memory_order_relaxed);\n"
         "            return;\n"
         "        }\n"
         "\n"
         "        // 2. Contact Detection (thread 0 compacts active spheres deterministically in sphere order).\n"
         "        if (sg_tid == 0u) {\n"
         "            uint na = 0u;\n"
         "            for (uint s = 0u; s < P.n_spheres; s++) {\n"
         "                uint li = P.sp_link[s];\n"
         "                float Rl[9];\n"
         "                for (uint k = 0u; k < 9u; k++) Rl[k] = s_Rw[li][k];\n"
         "                float3 pl = float3(s_pw[li][0], s_pw[li][1], s_pw[li][2]);\n"
         "                float3 lp = float3(P.sp_pos[s*4u], P.sp_pos[s*4u+1u], P.sp_pos[s*4u+2u]);\n"
         "                float3 pc = pl + m3_mul_v(Rl, lp);\n"
         "                float phi = 0.0f;\n"
         "                float3 nc, pk;\n"
         "                uint teb = eval_terrain_m(P, hf_heights, pc, P.sp_rad[s], phi, nc, pk);\n"
         "                if (teb != 0u) { step_eb |= teb; break; }\n"
         "                if (phi <= P.margin) {\n"
         "                    s_act_idx[na] = s;\n"
         "                    s_act_phi[na] = phi;\n"
         "                    s_act_mu[na] = P.sp_mu[s];\n"
         "                    s_act_n[na][0]=nc.x; s_act_n[na][1]=nc.y; s_act_n[na][2]=nc.z;\n"
         "                    float3 t1, t2;\n"
         "                    make_tangent_m(nc, t1, t2);\n"
         "                    s_act_t1[na][0]=t1.x; s_act_t1[na][1]=t1.y; s_act_t1[na][2]=t1.z;\n"
         "                    s_act_t2[na][0]=t2.x; s_act_t2[na][1]=t2.y; s_act_t2[na][2]=t2.z;\n"
         "                    s_act_pk[na][0]=pk.x; s_act_pk[na][1]=pk.y; s_act_pk[na][2]=pk.z;\n"
         "                    na++;\n"
         "                }\n"
         "            }\n"
         "            s_n_act = na;\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        any_eb = simd_or(step_eb);\n"
         "        if (any_eb != 0u) {\n"
         "            if (sg_tid == 0u) atomic_fetch_or_explicit(err_flag, any_eb, memory_order_relaxed);\n"
         "            return;\n"
         "        }\n"
         "        const uint n_act = s_n_act;\n"
         "\n"
         "        if (n_act > 0u) {\n"
         "            const uint nc3 = n_act * 3u;\n"
         "            // Zero Jc and M in parallel.\n"
         "            for (uint k = sg_tid; k < nc3 * nd; k += 32u) s_Jc[k] = 0.0f;\n"
         "            for (uint k = sg_tid; k < nd * nd; k += 32u) s_M[k] = 0.0f;\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "            // Build contact Jacobians (one thread per active contact a < n_act).\n"
         "            if (sg_tid < n_act) {\n"
         "                uint a = sg_tid;\n"
         "                uint s = s_act_idx[a];\n"
         "                uint li = P.sp_link[s];\n"
         "                float3 nc = float3(s_act_n[a][0], s_act_n[a][1], s_act_n[a][2]);\n"
         "                float3 t1 = float3(s_act_t1[a][0], s_act_t1[a][1], s_act_t1[a][2]);\n"
         "                float3 t2 = float3(s_act_t2[a][0], s_act_t2[a][1], s_act_t2[a][2]);\n"
         "                float3 pk = float3(s_act_pk[a][0], s_act_pk[a][1], s_act_pk[a][2]);\n"
         "                uint r0 = a * 3u;\n"
         "                int cur = int(li);\n"
         "                while (cur >= 0) {\n"
         "                    uint k = uint(cur);\n"
         "                    uint jtk = M.joint[k];\n"
         "                    int dk = M.dof_off[k];\n"
         "                    float3 pwk = float3(s_pw[k][0], s_pw[k][1], s_pw[k][2]);\n"
         "                    if (jtk <= 2u) {\n"
         "                        float3 aw = float3(s_Rw[k][jtk], s_Rw[k][3u+jtk], s_Rw[k][6u+jtk]);\n"
         "                        float3 vl = cross(aw, pk - pwk);\n"
         "                        s_Jc[(r0+0u)*nd + uint(dk)] = dot(nc, vl);\n"
         "                        s_Jc[(r0+1u)*nd + uint(dk)] = dot(t1, vl);\n"
         "                        s_Jc[(r0+2u)*nd + uint(dk)] = dot(t2, vl);\n"
         "                    } else if (jtk <= 5u) {\n"
         "                        uint ax = jtk - 3u;\n"
         "                        float3 vl = float3(s_Rw[k][ax], s_Rw[k][3u+ax], s_Rw[k][6u+ax]);\n"
         "                        s_Jc[(r0+0u)*nd + uint(dk)] = dot(nc, vl);\n"
         "                        s_Jc[(r0+1u)*nd + uint(dk)] = dot(t1, vl);\n"
         "                        s_Jc[(r0+2u)*nd + uint(dk)] = dot(t2, vl);\n"
         "                    } else if (jtk == 7u) {\n"
         "                        float3 rv = pk - pwk;\n"
         "                        for (uint ax = 0u; ax < 3u; ax++) {\n"
         "                            float3 col = float3(s_Rw[k][ax], s_Rw[k][3u+ax], s_Rw[k][6u+ax]);\n"
         "                            float3 vl = cross(col, rv);\n"
         "                            uint ca = uint(dk) + ax, cl = uint(dk) + 3u + ax;\n"
         "                            s_Jc[(r0+0u)*nd + ca] = dot(nc, vl);\n"
         "                            s_Jc[(r0+1u)*nd + ca] = dot(t1, vl);\n"
         "                            s_Jc[(r0+2u)*nd + ca] = dot(t2, vl);\n"
         "                            s_Jc[(r0+0u)*nd + cl] = dot(nc, col);\n"
         "                            s_Jc[(r0+1u)*nd + cl] = dot(t1, col);\n"
         "                            s_Jc[(r0+2u)*nd + cl] = dot(t2, col);\n"
         "                        }\n"
         "                    }\n"
         "                    cur = M.parent[k];\n"
         "                }\n"
         "            }\n"
         "\n"
         "            // Parallel CRBA into s_M (reuse s_IA for Ic, s_Rw temporarily holds Rr? No, compute from Rr in registers!).\n"
         "            if (sg_tid < nl) {\n"
         "                for (uint k = 0u; k < 21u; k++) s_IA[sg_tid][k] = M.I_sym[sg_tid * 21u + k];\n"
         "                for (uint k = 0u; k < 9u; k++) s_Rw[sg_tid][k] = Rr[k];\n"
         "                s_pw[sg_tid][0] = pr.x; s_pw[sg_tid][1] = pr.y; s_pw[sg_tid][2] = pr.z;\n"
         "            }\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "            for (int dep = int(M.max_depth); dep >= 0; dep--) {\n"
         "                if (sg_tid < nl && int(my_depth) == dep) {\n"
         "                    float ic[21];\n"
         "                    for (uint k = 0u; k < 21u; k++) ic[k] = s_IA[sg_tid][k];\n"
         "                    int ch = M.first_child[sg_tid];\n"
         "                    while (ch >= 0) {\n"
         "                        for (uint k = 0u; k < 21u; k++) ic[k] += s_tmpI[ch][k];\n"
         "                        ch = M.next_sibling[ch];\n"
         "                    }\n"
         "                    for (uint k = 0u; k < 21u; k++) s_IA[sg_tid][k] = ic[k];\n"
         "                    if (par >= 0) {\n"
         "                        float io[21];\n"
         "                        xform_sym6_out(Rr, pr, ic, io);\n"
         "                        for (uint k = 0u; k < 21u; k++) s_tmpI[sg_tid][k] = io[k];\n"
         "                    }\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "            }\n"
         "            if (sg_tid < nl) {\n"
         "                if (jt <= 5u) {\n"
         "                    float F[6];\n"
         "                    for (uint r = 0u; r < 6u; r++) F[r] = s_IA[sg_tid][SYM6_IDX[r][jt]];\n"
         "                    s_M[uint(dof) * nd + uint(dof)] = F[jt] + M.arm[sg_tid];\n"
         "                    float3 fn = float3(F[0], F[1], F[2]), fl = float3(F[3], F[4], F[5]);\n"
         "                    int j = int(sg_tid);\n"
         "                    while (M.parent[j] >= 0) {\n"
         "                        float Rj[9];\n"
         "                        for (uint k = 0u; k < 9u; k++) Rj[k] = s_Rw[j][k];\n"
         "                        float3 pj = float3(s_pw[j][0], s_pw[j][1], s_pw[j][2]);\n"
         "                        float3 np, lp;\n"
         "                        xform_force_m(Rj, pj, fn, fl, np, lp);\n"
         "                        fn = np; fl = lp;\n"
         "                        j = M.parent[j];\n"
         "                        uint jtj = M.joint[j];\n"
         "                        int dj = M.dof_off[j];\n"
         "                        if (jtj <= 5u) {\n"
         "                            float val = (jtj == 0u) ? fn.x : ((jtj == 1u) ? fn.y : ((jtj == 2u) ? fn.z :\n"
         "                                        ((jtj == 3u) ? fl.x : ((jtj == 4u) ? fl.y : fl.z))));\n"
         "                            s_M[uint(dof) * nd + uint(dj)] = val;\n"
         "                            s_M[uint(dj) * nd + uint(dof)] = val;\n"
         "                        } else if (jtj == 7u) {\n"
         "                            float fv[6] = {fn.x, fn.y, fn.z, fl.x, fl.y, fl.z};\n"
         "                            for (uint k = 0u; k < 6u; k++) {\n"
         "                                s_M[uint(dof) * nd + uint(dj) + k] = fv[k];\n"
         "                                s_M[(uint(dj) + k) * nd + uint(dof)] = fv[k];\n"
         "                            }\n"
         "                        }\n"
         "                    }\n"
         "                } else if (jt == 7u) {\n"
         "                    for (uint r = 0u; r < 6u; r++)\n"
         "                        for (uint c = 0u; c < 6u; c++)\n"
         "                            s_M[(uint(dof)+r)*nd + (uint(dof)+c)] =\n"
         "                                s_IA[sg_tid][SYM6_IDX[r][c]] + (r == c ? M.arm[sg_tid] : 0.0f);\n"
         "                }\n"
         "            }\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "            // In-place Cholesky factorization s_M -> L (lower triangle) with uniform simd_sum!\n"
         "            uint chol_bad = 0u;\n"
         "            for (uint i = 0u; i < nd; i++) {\n"
         "                for (uint j = 0u; j < i; j++) {\n"
         "                    float prod = (sg_tid < j) ? (s_M[i * nd + sg_tid] * s_M[j * nd + sg_tid]) : 0.0f;\n"
         "                    float dot_v = simd_sum(prod);\n"
         "                    if (sg_tid == 0u) s_M[i * nd + j] = (s_M[i * nd + j] - dot_v) / s_M[j * nd + j];\n"
         "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                }\n"
         "                float prod_d = (sg_tid < i) ? (s_M[i * nd + sg_tid] * s_M[i * nd + sg_tid]) : 0.0f;\n"
         "                float sum_d = simd_sum(prod_d);\n"
         "                if (sg_tid == 0u) {\n"
         "                    float diag = s_M[i * nd + i] - sum_d;\n"
         "                    if (!(diag > 1.0e-12f) || !isfinite(diag)) {\n"
         "                        chol_bad = 2u;\n"
         "                        s_M[i * nd + i] = 1.0f;\n"
         "                    } else {\n"
         "                        s_M[i * nd + i] = sqrt(diag);\n"
         "                    }\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "            }\n"
         "            if (simd_or(chol_bad) != 0u) {\n"
         "                if (sg_tid == 0u) atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed);\n"
         "                return;\n"
         "            }\n"
         "\n"
         "            // Parallel forward triangular solve L * Y[r]^T = Jc[r]^T (all nc3 rows in parallel!).\n"
         "            if (sg_tid < nc3) {\n"
         "                uint r = sg_tid;\n"
         "                for (uint i = 0u; i < nd; i++) {\n"
         "                    float s = s_Jc[r * nd + i];\n"
         "                    for (uint k = 0u; k < i; k++) s -= s_M[i * nd + k] * s_Y[r * nd + k];\n"
         "                    s_Y[r * nd + i] = s / s_M[i * nd + i];\n"
         "                }\n"
         "                // Free velocity + bias into s_rhs[r]\n"
         "                float vf = 0.0f;\n"
         "                for (uint d = 0u; d < nd; d++) vf += s_Jc[r * nd + d] * s_qds[d];\n"
         "                if ((r % 3u) == 0u) {\n"
         "                    uint a = r / 3u;\n"
         "                    uint sp_i = s_act_idx[a];\n"
         "                    float vp = 0.0f;\n"
         "                    for (uint d = 0u; d < nd; d++) vp += s_Jc[r * nd + d] * s_qd[d];\n"
         "                    float bias = 0.0f;\n"
         "                    if (s_act_phi[a] < 0.0f && P.erp > 0.0f) bias += (P.erp / P.dt) * s_act_phi[a];\n"
         "                    if (vp < -P.rest_thresh && P.sp_rest[sp_i] > 0.0f) bias += P.sp_rest[sp_i] * vp;\n"
         "                    vf += bias;\n"
         "                }\n"
         "                s_rhs[r] = vf;\n"
         "                s_lam[r] = 0.0f;\n"
         "            }\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "            // Parallel Delassus W = Y * Y^T + cfm * I.\n"
         "            for (uint idx = sg_tid; idx < nc3 * nc3; idx += 32u) {\n"
         "                uint r = idx / nc3;\n"
         "                uint c = idx % nc3;\n"
         "                float s = (r == c) ? P.cfm : 0.0f;\n"
         "                for (uint d = 0u; d < nd; d++) s += s_Y[r * nd + d] * s_Y[c * nd + d];\n"
         "                s_W[idx] = s;\n"
         "            }\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "            // PGS Coulomb friction-cone solver (uniform simd_sum per row!).\n"
         "            for (uint it = 0u; it < P.pgs_iters; it++) {\n"
         "                for (uint a = 0u; a < n_act; a++) {\n"
         "                    uint r0 = a * 3u;\n"
         "                    float tn = (sg_tid < nc3) ? (s_W[r0 * nc3 + sg_tid] * s_lam[sg_tid]) : 0.0f;\n"
         "                    float rn = simd_sum(tn);\n"
         "                    if (sg_tid == 0u) {\n"
         "                        float dn = s_W[r0 * nc3 + r0];\n"
         "                        if (dn > 1.0e-12f) s_lam[r0] = max(0.0f, s_lam[r0] - (s_rhs[r0] + rn) / dn);\n"
         "                    }\n"
         "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                    float lim = s_act_mu[a] * s_lam[r0];\n"
         "                    if (lim <= 0.0f) {\n"
         "                        if (sg_tid == 0u) { s_lam[r0 + 1u] = 0.0f; s_lam[r0 + 2u] = 0.0f; }\n"
         "                        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                    } else {\n"
         "                        uint r1 = r0 + 1u, r2 = r0 + 2u;\n"
         "                        float t1 = (sg_tid < nc3) ? (s_W[r1 * nc3 + sg_tid] * s_lam[sg_tid]) : 0.0f;\n"
         "                        float res1 = simd_sum(t1);\n"
         "                        if (sg_tid == 0u) {\n"
         "                            float d1 = s_W[r1 * nc3 + r1];\n"
         "                            if (d1 > 1.0e-12f) s_lam[r1] -= (s_rhs[r1] + res1) / d1;\n"
         "                        }\n"
         "                        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                        float t2 = (sg_tid < nc3) ? (s_W[r2 * nc3 + sg_tid] * s_lam[sg_tid]) : 0.0f;\n"
         "                        float res2 = simd_sum(t2);\n"
         "                        if (sg_tid == 0u) {\n"
         "                            float d2 = s_W[r2 * nc3 + r2];\n"
         "                            if (d2 > 1.0e-12f) s_lam[r2] -= (s_rhs[r2] + res2) / d2;\n"
         "                            float lt1 = s_lam[r1], lt2 = s_lam[r2];\n"
         "                            float mag = sqrt(lt1 * lt1 + lt2 * lt2);\n"
         "                            if (mag > lim) {\n"
         "                                float sc = lim / mag;\n"
         "                                s_lam[r1] = lt1 * sc;\n"
         "                                s_lam[r2] = lt2 * sc;\n"
         "                            }\n"
         "                        }\n"
         "                        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                    }\n"
         "                }\n"
         "            }\n"
         "\n"
         "            // Apply generalized impulse: dqd = (L L^T)^{-1} (Jc^T * lam).\n"
         "            if (sg_tid < nd) {\n"
         "                float s = 0.0f;\n"
         "                for (uint r = 0u; r < nc3; r++) s += s_Jc[r * nd + sg_tid] * s_lam[r];\n"
         "                s_tmp_v[sg_tid] = s;\n"
         "            }\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "            if (sg_tid == 0u) {\n"
         "                for (uint i = 0u; i < nd; i++) {\n"
         "                    float s = s_tmp_v[i];\n"
         "                    for (uint k = 0u; k < i; k++) s -= s_M[i * nd + k] * s_tmp_v[k];\n"
         "                    s_tmp_v[i] = s / s_M[i * nd + i];\n"
         "                }\n"
         "                for (int ii = int(nd) - 1; ii >= 0; ii--) {\n"
         "                    uint i = uint(ii);\n"
         "                    float s = s_tmp_v[i];\n"
         "                    for (uint k = i + 1u; k < nd; k++) s -= s_M[k * nd + i] * s_tmp_v[k];\n"
         "                    s_tmp_v[i] = s / s_M[i * nd + i];\n"
         "                }\n"
         "            }\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "            if (sg_tid < nd) {\n"
         "                float qdn = s_qds[sg_tid] + s_tmp_v[sg_tid];\n"
         "                if (!isfinite(qdn)) step_eb |= 1u;\n"
         "                s_qd[sg_tid] = qdn;\n"
         "            }\n"
         "        } else {\n"
         "            if (sg_tid < nd) s_qd[sg_tid] = s_qds[sg_tid];\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "        // 3. Semi-implicit Euler position integration.\n"
         "        if (sg_tid < nl) {\n"
         "            if (jt <= 5u) {\n"
         "                float qn = s_q[dof] + P.dt * s_qd[dof];\n"
         "                if (!isfinite(qn)) step_eb |= 1u;\n"
         "                s_q[dof] = qn;\n"
         "            } else if (jt == 7u) {\n"
         "                float RJ[9], dR[9], Rn[9];\n"
         "                so3_exp_m(float3(s_q[dof], s_q[dof+1], s_q[dof+2]), RJ);\n"
         "                so3_exp_m(float3(P.dt*s_qd[dof], P.dt*s_qd[dof+1], P.dt*s_qd[dof+2]), dR);\n"
         "                m3_mul(RJ, dR, Rn);\n"
         "                float3 rnew = so3_log_m(Rn);\n"
         "                float3 vw_n = m3_mul_v(RJ, float3(s_qd[dof+3], s_qd[dof+4], s_qd[dof+5]));\n"
         "                s_q[dof+0] = rnew.x; s_q[dof+1] = rnew.y; s_q[dof+2] = rnew.z;\n"
         "                s_q[dof+3] += P.dt * vw_n.x;\n"
         "                s_q[dof+4] += P.dt * vw_n.y;\n"
         "                s_q[dof+5] += P.dt * vw_n.z;\n"
         "                for (uint k = 0u; k < 6u; k++) if (!isfinite(s_q[dof+int(k)])) step_eb |= 1u;\n"
         "            }\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        any_eb = simd_or(step_eb);\n"
         "        if (any_eb != 0u) {\n"
         "            if (sg_tid == 0u) atomic_fetch_or_explicit(err_flag, any_eb, memory_order_relaxed);\n"
         "            return;\n"
         "        }\n"
         "        if (step + 1u == P.n_steps && sg_tid == 0u) {\n"
         "            last_n_act = n_act;\n"
         "            for (uint k = 0u; k < P.n_spheres * 3u; k++) last_lam_val[k] = 0.0f;\n"
         "            for (uint a = 0u; a < n_act; a++) {\n"
         "                uint s = s_act_idx[a];\n"
         "                last_lam_val[s*3u+0u] = s_lam[a*3u+0u];\n"
         "                last_lam_val[s*3u+1u] = s_lam[a*3u+1u];\n"
         "                last_lam_val[s*3u+2u] = s_lam[a*3u+2u];\n"
         "            }\n"
         "        }\n"
         "    }\n"
         "\n"
         "    if (sg_tid < nd) {\n"
         "        q_out_all[ulong(b) * nd + sg_tid] = s_q[sg_tid];\n"
         "        qd_out_all[ulong(b) * nd + sg_tid] = s_qd[sg_tid];\n"
         "    }\n"
         "    if (sg_tid == 0u) {\n"
         "        if (P.has_lam != 0u && P.n_spheres > 0u) {\n"
         "            device float *lo = lam_out_all + ulong(b) * P.n_spheres * 3u;\n"
         "            for (uint k = 0u; k < P.n_spheres * 3u; k++) lo[k] = last_lam_val[k];\n"
         "        }\n"
         "        if (P.has_act != 0u) act_out_all[b] = last_n_act;\n"
         "    }\n"
         "}\n"
         "\n"
         "// General fallback for nl > 32 || nd > 32 || n_spheres > 8 (1 thread/robot, private scratch).\n"
         "kernel void rob_step_contact_gen_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_in_all [[buffer(1)]],\n"
         "    const device float *qd_in_all [[buffer(2)]],\n"
         "    const device float *tau_all [[buffer(3)]],\n"
         "    const device float *hf_heights [[buffer(4)]],\n"
         "    device float *q_out_all [[buffer(5)]],\n"
         "    device float *qd_out_all [[buffer(6)]],\n"
         "    device float *lam_out_all [[buffer(7)]],\n"
         "    device uint *act_out_all [[buffer(8)]],\n"
         "    device float *ws_all [[buffer(9)]],\n"
         "    device atomic_uint *err_flag [[buffer(10)]],\n"
         "    constant GpuRobContactP &P [[buffer(11)]],\n"
         "    uint gid [[thread_position_in_grid]]) {\n"
         "    if (gid >= P.b_count) return;\n"
         "    const uint b = P.b_start + gid;\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const uint ns = P.n_spheres;\n"
         "    const device float *q_in = q_in_all + ulong(b) * nd;\n"
         "    const device float *qd_in = qd_in_all + ulong(b) * nd;\n"
         "    const device float *tau_in = tau_all + ulong(b) * nd;\n"
         "    uint eb = check_vec_dev(q_in, nd) | check_vec_dev(qd_in, nd) | check_vec_dev(tau_in, nd);\n"
         "    if (eb != 0u) { atomic_fetch_or_explicit(err_flag, eb, memory_order_relaxed); return; }\n"
         "\n"
         "    // Per-env device scratch layout: M[nd*nd], L[nd*nd], Jc[ns*3*nd], Y[ns*3*nd], W[(ns*3)^2]\n"
         "    const uint ns3 = ns * 3u;\n"
         "    const ulong per_env = ulong(2u * nd * nd + 2u * ns3 * nd + ns3 * ns3);\n"
         "    device float *ws = ws_all + ulong(gid) * per_env;\n"
         "    device float *Mat = ws;\n"
         "    device float *L = Mat + ulong(nd) * nd;\n"
         "    device float *Jc = L + ulong(nd) * nd;\n"
         "    device float *Y = Jc + ulong(ns3) * nd;\n"
         "    device float *W = Y + ulong(ns3) * nd;\n"
         "\n"
         "    float q_cur[MAX_DOF], qd_cur[MAX_DOF], qd_star[MAX_DOF];\n"
         "    for (uint d = 0u; d < nd; d++) { q_cur[d] = q_in[d]; qd_cur[d] = qd_in[d]; }\n"
         "\n"
         "    float Rw[MAX_LINKS * 9u], pw[MAX_LINKS * 3u];\n"
         "    float vw[MAX_LINKS * 3u], vu[MAX_LINKS * 3u];\n"
         "    float cw[MAX_LINKS * 3u], cu[MAX_LINKS * 3u];\n"
         "    float IA[MAX_LINKS * 21u], pAn[MAX_LINKS * 3u], pAl[MAX_LINKS * 3u];\n"
         "    float Uv[MAX_LINKS * 6u], d_piv[MAX_LINKS], u_val[MAX_LINKS];\n"
         "    float aw[MAX_LINKS * 3u], au[MAX_LINKS * 3u];\n"
         "    const float3 a0u = float3(-M.grav[0], -M.grav[1], -M.grav[2]);\n"
         "\n"
         "    uint last_n_act = 0u;\n"
         "    float last_lam[MAX_CONTACTS * 3u];\n"
         "    for (uint k = 0u; k < ns3; k++) last_lam[k] = 0.0f;\n"
         "\n"
         "    for (uint step = 0u; step < P.n_steps; step++) {\n"
         "        // ABA + FK\n"
         "        for (uint i = 0u; i < nl; i++) {\n"
         "            float Rr[9], Rwi[9];\n"
         "            float3 pr, pwi;\n"
         "            // Read from q_cur (local array) -> wrap via link_rel_pose logic.\n"
         "            float RT[9];\n"
         "            for (uint k = 0u; k < 9u; k++) RT[k] = M.R_T[i*9u+k];\n"
         "            float3 pT = float3(M.p_T[i*3u], M.p_T[i*3u+1u], M.p_T[i*3u+2u]);\n"
         "            uint jt = M.joint[i];\n"
         "            int d = M.dof_off[i];\n"
         "            if (jt <= 2u) {\n"
         "                float c = cos(q_cur[d]), s = sin(q_cur[d]);\n"
         "                float RJ[9];\n"
         "                if (jt == 0u) { RJ[0]=1;RJ[1]=0;RJ[2]=0;RJ[3]=0;RJ[4]=c;RJ[5]=-s;RJ[6]=0;RJ[7]=s;RJ[8]=c; }\n"
         "                else if (jt == 1u) { RJ[0]=c;RJ[1]=0;RJ[2]=s;RJ[3]=0;RJ[4]=1;RJ[5]=0;RJ[6]=-s;RJ[7]=0;RJ[8]=c; }\n"
         "                else { RJ[0]=c;RJ[1]=-s;RJ[2]=0;RJ[3]=s;RJ[4]=c;RJ[5]=0;RJ[6]=0;RJ[7]=0;RJ[8]=1; }\n"
         "                m3_mul(RT, RJ, Rr); pr = pT;\n"
         "            } else if (jt <= 5u) {\n"
         "                uint ax = jt - 3u;\n"
         "                for (uint k = 0u; k < 9u; k++) Rr[k] = RT[k];\n"
         "                pr = pT + float3(RT[ax], RT[3u+ax], RT[6u+ax]) * q_cur[d];\n"
         "            } else if (jt == 7u) {\n"
         "                float RJ[9];\n"
         "                so3_exp_m(float3(q_cur[d], q_cur[d+1], q_cur[d+2]), RJ);\n"
         "                m3_mul(RT, RJ, Rr);\n"
         "                pr = pT + m3_mul_v(RT, float3(q_cur[d+3], q_cur[d+4], q_cur[d+5]));\n"
         "            } else {\n"
         "                for (uint k = 0u; k < 9u; k++) Rr[k] = RT[k];\n"
         "                pr = pT;\n"
         "            }\n"
         "            int p = M.parent[i];\n"
         "            if (p < 0) {\n"
         "                for (uint k = 0u; k < 9u; k++) Rwi[k] = Rr[k];\n"
         "                pwi = pr;\n"
         "            } else {\n"
         "                float Rp[9];\n"
         "                for (uint k = 0u; k < 9u; k++) Rp[k] = Rw[uint(p)*9u+k];\n"
         "                m3_mul(Rp, Rr, Rwi);\n"
         "                pwi = float3(pw[uint(p)*3u], pw[uint(p)*3u+1u], pw[uint(p)*3u+2u]) + m3_mul_v(Rp, pr);\n"
         "            }\n"
         "            for (uint k = 0u; k < 9u; k++) Rw[i*9u+k] = Rwi[k];\n"
         "            pw[i*3u]=pwi.x; pw[i*3u+1u]=pwi.y; pw[i*3u+2u]=pwi.z;\n"
         "\n"
         "            float3 vjw = float3(0.0f), vju = float3(0.0f);\n"
         "            if (jt == 0u) vjw.x = qd_cur[d];\n"
         "            else if (jt == 1u) vjw.y = qd_cur[d];\n"
         "            else if (jt == 2u) vjw.z = qd_cur[d];\n"
         "            else if (jt == 3u) vju.x = qd_cur[d];\n"
         "            else if (jt == 4u) vju.y = qd_cur[d];\n"
         "            else if (jt == 5u) vju.z = qd_cur[d];\n"
         "            else if (jt == 7u) { vjw = float3(qd_cur[d],qd_cur[d+1],qd_cur[d+2]); vju = float3(qd_cur[d+3],qd_cur[d+4],qd_cur[d+5]); }\n"
         "            float3 lvw, lvu, lcw, lcu;\n"
         "            if (p < 0) { lvw = vjw; lvu = vju; lcw = float3(0.0f); lcu = float3(0.0f); }\n"
         "            else {\n"
         "                uint pu = uint(p)*3u;\n"
         "                float3 vxw, vxu;\n"
         "                xform_motion_m(Rr, pr, float3(vw[pu],vw[pu+1u],vw[pu+2u]), float3(vu[pu],vu[pu+1u],vu[pu+2u]), vxw, vxu);\n"
         "                lvw = vxw + vjw; lvu = vxu + vju;\n"
         "                lcw = cross(lvw, vjw); lcu = cross(lvw, vju) + cross(lvu, vjw);\n"
         "            }\n"
         "            uint iu = i*3u;\n"
         "            vw[iu]=lvw.x; vw[iu+1u]=lvw.y; vw[iu+2u]=lvw.z;\n"
         "            vu[iu]=lvu.x; vu[iu+1u]=lvu.y; vu[iu+2u]=lvu.z;\n"
         "            cw[iu]=lcw.x; cw[iu+1u]=lcw.y; cw[iu+2u]=lcw.z;\n"
         "            cu[iu]=lcu.x; cu[iu+1u]=lcu.y; cu[iu+2u]=lcu.z;\n"
         "            float Is[21];\n"
         "            for (uint k = 0u; k < 21u; k++) { Is[k] = M.I_sym[i*21u+k]; IA[i*21u+k] = Is[k]; }\n"
         "            float3 Ivn, Ivl;\n"
         "            sym6_mul_m(Is, lvw, lvu, Ivn, Ivl);\n"
         "            float3 pn = cross(lvw, Ivn) + cross(lvu, Ivl), pl = cross(lvw, Ivl);\n"
         "            pAn[iu]=pn.x; pAn[iu+1u]=pn.y; pAn[iu+2u]=pn.z;\n"
         "            pAl[iu]=pl.x; pAl[iu+1u]=pl.y; pAl[iu+2u]=pl.z;\n"
         "        }\n"
         "        for (int ii = int(nl) - 1; ii >= 0; ii--) {\n"
         "            uint i = uint(ii); uint iu = i*3u; uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "            float3 pn = float3(pAn[iu],pAn[iu+1u],pAn[iu+2u]), pl = float3(pAl[iu],pAl[iu+1u],pAl[iu+2u]);\n"
         "            if (jt <= 5u) {\n"
         "                float uloc[6];\n"
         "                for (uint r = 0u; r < 6u; r++) { uloc[r] = IA[i*21u + SYM6_IDX[r][jt]]; Uv[i*6u+r] = uloc[r]; }\n"
         "                float dv = uloc[jt] + M.arm[i];\n"
         "                if (!isfinite(dv)) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "                if (!(dv > 1.0e-12f)) { atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed); return; }\n"
         "                d_piv[i] = dv;\n"
         "                float pj = (jt==0u)?pn.x:((jt==1u)?pn.y:((jt==2u)?pn.z:((jt==3u)?pl.x:((jt==4u)?pl.y:pl.z))));\n"
         "                float uv = tau_in[d] - M.damp[i]*qd_cur[d] - pj;\n"
         "                u_val[i] = uv;\n"
         "                if (p >= 0) {\n"
         "                    float Rr[9], RT[9], Ia[21], io[21];\n"
         "                    for (uint k = 0u; k < 9u; k++) RT[k] = M.R_T[i*9u+k];\n"
         "                    float3 pT = float3(M.p_T[i*3u],M.p_T[i*3u+1u],M.p_T[i*3u+2u]), pr;\n"
         "                    if (jt <= 2u) {\n"
         "                        float c = cos(q_cur[d]), s = sin(q_cur[d]); float RJ[9];\n"
         "                        if (jt==0u){RJ[0]=1;RJ[1]=0;RJ[2]=0;RJ[3]=0;RJ[4]=c;RJ[5]=-s;RJ[6]=0;RJ[7]=s;RJ[8]=c;}\n"
         "                        else if(jt==1u){RJ[0]=c;RJ[1]=0;RJ[2]=s;RJ[3]=0;RJ[4]=1;RJ[5]=0;RJ[6]=-s;RJ[7]=0;RJ[8]=c;}\n"
         "                        else{RJ[0]=c;RJ[1]=-s;RJ[2]=0;RJ[3]=s;RJ[4]=c;RJ[5]=0;RJ[6]=0;RJ[7]=0;RJ[8]=1;}\n"
         "                        m3_mul(RT, RJ, Rr); pr = pT;\n"
         "                    } else { uint ax = jt-3u; for(uint k=0u;k<9u;k++) Rr[k]=RT[k]; pr = pT + float3(RT[ax],RT[3u+ax],RT[6u+ax])*q_cur[d]; }\n"
         "                    float inv_d = 1.0f / dv; uint idx = 0u;\n"
         "                    for (uint r = 0u; r < 6u; r++) for (uint c = r; c < 6u; c++) { Ia[idx] = IA[i*21u+idx] - uloc[r]*uloc[c]*inv_d; idx++; }\n"
         "                    float3 Iacn, Iacl, np, lp;\n"
         "                    sym6_mul_m(Ia, float3(cw[iu],cw[iu+1u],cw[iu+2u]), float3(cu[iu],cu[iu+1u],cu[iu+2u]), Iacn, Iacl);\n"
         "                    float ud = uv * inv_d;\n"
         "                    xform_sym6_out(Rr, pr, Ia, io);\n"
         "                    for (uint k = 0u; k < 21u; k++) IA[uint(p)*21u+k] += io[k];\n"
         "                    xform_force_m(Rr, pr, pn + Iacn + float3(uloc[0],uloc[1],uloc[2])*ud, pl + Iacl + float3(uloc[3],uloc[4],uloc[5])*ud, np, lp);\n"
         "                    uint pu = uint(p)*3u; pAn[pu]+=np.x; pAn[pu+1u]+=np.y; pAn[pu+2u]+=np.z; pAl[pu]+=lp.x; pAl[pu+1u]+=lp.y; pAl[pu+2u]+=lp.z;\n"
         "                }\n"
         "            } else if (jt == 6u && p >= 0) {\n"
         "                float Rr[9], IA_loc[21], io[21];\n"
         "                for (uint k = 0u; k < 9u; k++) Rr[k] = M.R_T[i*9u+k];\n"
         "                float3 pr = float3(M.p_T[i*3u],M.p_T[i*3u+1u],M.p_T[i*3u+2u]), Iacn, Iacl, np, lp;\n"
         "                for (uint k = 0u; k < 21u; k++) IA_loc[k] = IA[i*21u+k];\n"
         "                sym6_mul_m(IA_loc, float3(cw[iu],cw[iu+1u],cw[iu+2u]), float3(cu[iu],cu[iu+1u],cu[iu+2u]), Iacn, Iacl);\n"
         "                xform_sym6_out(Rr, pr, IA_loc, io);\n"
         "                for (uint k = 0u; k < 21u; k++) IA[uint(p)*21u+k] += io[k];\n"
         "                xform_force_m(Rr, pr, pn + Iacn, pl + Iacl, np, lp);\n"
         "                uint pu = uint(p)*3u; pAn[pu]+=np.x; pAn[pu+1u]+=np.y; pAn[pu+2u]+=np.z; pAl[pu]+=lp.x; pAl[pu+1u]+=lp.y; pAl[pu+2u]+=lp.z;\n"
         "            }\n"
         "        }\n"
         "        for (uint i = 0u; i < nl; i++) {\n"
         "            uint iu = i*3u; uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "            float Rr[9], RT[9];\n"
         "            for (uint k = 0u; k < 9u; k++) RT[k] = M.R_T[i*9u+k];\n"
         "            float3 pT = float3(M.p_T[i*3u],M.p_T[i*3u+1u],M.p_T[i*3u+2u]), pr;\n"
         "            if (jt <= 2u) {\n"
         "                float c = cos(q_cur[d]), s = sin(q_cur[d]); float RJ[9];\n"
         "                if (jt==0u){RJ[0]=1;RJ[1]=0;RJ[2]=0;RJ[3]=0;RJ[4]=c;RJ[5]=-s;RJ[6]=0;RJ[7]=s;RJ[8]=c;}\n"
         "                else if(jt==1u){RJ[0]=c;RJ[1]=0;RJ[2]=s;RJ[3]=0;RJ[4]=1;RJ[5]=0;RJ[6]=-s;RJ[7]=0;RJ[8]=c;}\n"
         "                else{RJ[0]=c;RJ[1]=-s;RJ[2]=0;RJ[3]=s;RJ[4]=c;RJ[5]=0;RJ[6]=0;RJ[7]=0;RJ[8]=1;}\n"
         "                m3_mul(RT, RJ, Rr); pr = pT;\n"
         "            } else if (jt <= 5u) { uint ax = jt-3u; for(uint k=0u;k<9u;k++) Rr[k]=RT[k]; pr = pT + float3(RT[ax],RT[3u+ax],RT[6u+ax])*q_cur[d]; }\n"
         "            else if (jt == 7u) { float RJ[9]; so3_exp_m(float3(q_cur[d],q_cur[d+1],q_cur[d+2]), RJ); m3_mul(RT, RJ, Rr); pr = pT + m3_mul_v(RT, float3(q_cur[d+3],q_cur[d+4],q_cur[d+5])); }\n"
         "            else { for (uint k = 0u; k < 9u; k++) Rr[k] = RT[k]; pr = pT; }\n"
         "            float3 apw, apu;\n"
         "            if (p < 0) xform_motion_m(Rr, pr, float3(0.0f), a0u, apw, apu);\n"
         "            else {\n"
         "                uint pu = uint(p)*3u;\n"
         "                xform_motion_m(Rr, pr, float3(aw[pu],aw[pu+1u],aw[pu+2u]), float3(au[pu],au[pu+1u],au[pu+2u]), apw, apu);\n"
         "                apw += float3(cw[iu],cw[iu+1u],cw[iu+2u]); apu += float3(cu[iu],cu[iu+1u],cu[iu+2u]);\n"
         "            }\n"
         "            if (jt <= 5u) {\n"
         "                float du = Uv[i*6u]*apw.x+Uv[i*6u+1u]*apw.y+Uv[i*6u+2u]*apw.z+Uv[i*6u+3u]*apu.x+Uv[i*6u+4u]*apu.y+Uv[i*6u+5u]*apu.z;\n"
         "                float qdd_i = (u_val[i] - du) / d_piv[i];\n"
         "                float qds = qd_cur[d] + P.dt * qdd_i;\n"
         "                if (!isfinite(qds)) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "                qd_star[d] = qds;\n"
         "                if (jt==0u) apw.x+=qdd_i; else if(jt==1u) apw.y+=qdd_i; else if(jt==2u) apw.z+=qdd_i;\n"
         "                else if(jt==3u) apu.x+=qdd_i; else if(jt==4u) apu.y+=qdd_i; else apu.z+=qdd_i;\n"
         "            } else if (jt == 7u) {\n"
         "                float IA_loc[21], IA_reg[21];\n"
         "                for (uint k=0u;k<21u;k++) { IA_loc[k]=IA[i*21u+k]; IA_reg[k]=IA_loc[k]; }\n"
         "                IA_reg[0]+=M.arm[i]; IA_reg[6]+=M.arm[i]; IA_reg[11]+=M.arm[i];\n"
         "                IA_reg[15]+=M.arm[i]; IA_reg[18]+=M.arm[i]; IA_reg[20]+=M.arm[i];\n"
         "                float3 IAapn, IAapl; sym6_mul_m(IA_loc, apw, apu, IAapn, IAapl);\n"
         "                float rhs6[6] = {\n"
         "                    tau_in[d+0]-M.damp[i]*qd_cur[d+0]-pAn[iu+0u]-IAapn.x,\n"
         "                    tau_in[d+1]-M.damp[i]*qd_cur[d+1]-pAn[iu+1u]-IAapn.y,\n"
         "                    tau_in[d+2]-M.damp[i]*qd_cur[d+2]-pAn[iu+2u]-IAapn.z,\n"
         "                    tau_in[d+3]-M.damp[i]*qd_cur[d+3]-pAl[iu+0u]-IAapl.x,\n"
         "                    tau_in[d+4]-M.damp[i]*qd_cur[d+4]-pAl[iu+1u]-IAapl.y,\n"
         "                    tau_in[d+5]-M.damp[i]*qd_cur[d+5]-pAl[iu+2u]-IAapl.z\n"
         "                };\n"
         "                float qdd_f[6];\n"
         "                if (!chol6_solve_m(IA_reg, rhs6, qdd_f)) { atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed); return; }\n"
         "                for (uint k = 0u; k < 6u; k++) {\n"
         "                    float qds = qd_cur[d+int(k)] + P.dt * qdd_f[k];\n"
         "                    if (!isfinite(qds)) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "                    qd_star[d+int(k)] = qds;\n"
         "                }\n"
         "                apw += float3(qdd_f[0],qdd_f[1],qdd_f[2]); apu += float3(qdd_f[3],qdd_f[4],qdd_f[5]);\n"
         "            }\n"
         "            aw[iu]=apw.x; aw[iu+1u]=apw.y; aw[iu+2u]=apw.z; au[iu]=apu.x; au[iu+1u]=apu.y; au[iu+2u]=apu.z;\n"
         "        }\n"
         "\n"
         "        // Contacts\n"
         "        uint n_act = 0u;\n"
         "        uint act_idx[MAX_CONTACTS];\n"
         "        float act_phi[MAX_CONTACTS], act_mu[MAX_CONTACTS];\n"
         "        float3 act_n[MAX_CONTACTS], act_t1[MAX_CONTACTS], act_t2[MAX_CONTACTS], act_pk[MAX_CONTACTS];\n"
         "        for (uint s = 0u; s < ns; s++) {\n"
         "            uint li = P.sp_link[s];\n"
         "            float Rl[9]; for (uint k=0u;k<9u;k++) Rl[k] = Rw[li*9u+k];\n"
         "            float3 pc = float3(pw[li*3u],pw[li*3u+1u],pw[li*3u+2u]) +\n"
         "                        m3_mul_v(Rl, float3(P.sp_pos[s*4u],P.sp_pos[s*4u+1u],P.sp_pos[s*4u+2u]));\n"
         "            float phi = 0.0f; float3 nc, pk;\n"
         "            uint teb = eval_terrain_m(P, hf_heights, pc, P.sp_rad[s], phi, nc, pk);\n"
         "            if (teb != 0u) { atomic_fetch_or_explicit(err_flag, teb, memory_order_relaxed); return; }\n"
         "            if (phi <= P.margin) {\n"
         "                act_idx[n_act] = s; act_phi[n_act] = phi; act_mu[n_act] = P.sp_mu[s];\n"
         "                act_n[n_act] = nc; make_tangent_m(nc, act_t1[n_act], act_t2[n_act]);\n"
         "                act_pk[n_act] = pk; n_act++;\n"
         "            }\n"
         "        }\n"
         "\n"
         "        float lam_cur[MAX_CONTACTS * 3u];\n"
         "        if (n_act > 0u) {\n"
         "            uint nc3 = n_act * 3u;\n"
         "            for (uint k = 0u; k < nc3 * nd; k++) Jc[k] = 0.0f;\n"
         "            for (uint k = 0u; k < nd * nd; k++) Mat[k] = 0.0f;\n"
         "            for (uint a = 0u; a < n_act; a++) {\n"
         "                uint s = act_idx[a]; uint li = P.sp_link[s]; uint r0 = a * 3u;\n"
         "                int cur = int(li);\n"
         "                while (cur >= 0) {\n"
         "                    uint k = uint(cur); uint jtk = M.joint[k]; int dk = M.dof_off[k];\n"
         "                    float3 pwk = float3(pw[k*3u],pw[k*3u+1u],pw[k*3u+2u]);\n"
         "                    if (jtk <= 2u) {\n"
         "                        float3 aw_v = float3(Rw[k*9u+jtk], Rw[k*9u+3u+jtk], Rw[k*9u+6u+jtk]);\n"
         "                        float3 vl = cross(aw_v, act_pk[a] - pwk);\n"
         "                        Jc[(r0+0u)*nd+uint(dk)] = dot(act_n[a], vl);\n"
         "                        Jc[(r0+1u)*nd+uint(dk)] = dot(act_t1[a], vl);\n"
         "                        Jc[(r0+2u)*nd+uint(dk)] = dot(act_t2[a], vl);\n"
         "                    } else if (jtk <= 5u) {\n"
         "                        uint ax = jtk-3u;\n"
         "                        float3 vl = float3(Rw[k*9u+ax], Rw[k*9u+3u+ax], Rw[k*9u+6u+ax]);\n"
         "                        Jc[(r0+0u)*nd+uint(dk)] = dot(act_n[a], vl);\n"
         "                        Jc[(r0+1u)*nd+uint(dk)] = dot(act_t1[a], vl);\n"
         "                        Jc[(r0+2u)*nd+uint(dk)] = dot(act_t2[a], vl);\n"
         "                    } else if (jtk == 7u) {\n"
         "                        float3 rv = act_pk[a] - pwk;\n"
         "                        for (uint ax = 0u; ax < 3u; ax++) {\n"
         "                            float3 col = float3(Rw[k*9u+ax], Rw[k*9u+3u+ax], Rw[k*9u+6u+ax]);\n"
         "                            float3 vl = cross(col, rv);\n"
         "                            uint ca = uint(dk)+ax, cl = uint(dk)+3u+ax;\n"
         "                            Jc[(r0+0u)*nd+ca] = dot(act_n[a], vl); Jc[(r0+1u)*nd+ca] = dot(act_t1[a], vl); Jc[(r0+2u)*nd+ca] = dot(act_t2[a], vl);\n"
         "                            Jc[(r0+0u)*nd+cl] = dot(act_n[a], col); Jc[(r0+1u)*nd+cl] = dot(act_t1[a], col); Jc[(r0+2u)*nd+cl] = dot(act_t2[a], col);\n"
         "                        }\n"
         "                    }\n"
         "                    cur = M.parent[k];\n"
         "                }\n"
         "            }\n"
         "            // CRBA\n"
         "            for (uint i = 0u; i < nl; i++) for (uint k = 0u; k < 21u; k++) IA[i*21u+k] = M.I_sym[i*21u+k];\n"
         "            for (int ii = int(nl)-1; ii >= 0; ii--) {\n"
         "                uint i = uint(ii); int p = M.parent[i];\n"
         "                if (p >= 0) {\n"
         "                    float Rr[9], RT[9], ic[21], io[21];\n"
         "                    for (uint k=0u;k<9u;k++) RT[k] = M.R_T[i*9u+k];\n"
         "                    float3 pT = float3(M.p_T[i*3u],M.p_T[i*3u+1u],M.p_T[i*3u+2u]), pr;\n"
         "                    uint jt = M.joint[i]; int d = M.dof_off[i];\n"
         "                    if (jt <= 2u) {\n"
         "                        float c=cos(q_cur[d]), s=sin(q_cur[d]); float RJ[9];\n"
         "                        if(jt==0u){RJ[0]=1;RJ[1]=0;RJ[2]=0;RJ[3]=0;RJ[4]=c;RJ[5]=-s;RJ[6]=0;RJ[7]=s;RJ[8]=c;}\n"
         "                        else if(jt==1u){RJ[0]=c;RJ[1]=0;RJ[2]=s;RJ[3]=0;RJ[4]=1;RJ[5]=0;RJ[6]=-s;RJ[7]=0;RJ[8]=c;}\n"
         "                        else{RJ[0]=c;RJ[1]=-s;RJ[2]=0;RJ[3]=s;RJ[4]=c;RJ[5]=0;RJ[6]=0;RJ[7]=0;RJ[8]=1;}\n"
         "                        m3_mul(RT, RJ, Rr); pr = pT;\n"
         "                    } else if (jt <= 5u) { uint ax=jt-3u; for(uint k=0u;k<9u;k++) Rr[k]=RT[k]; pr = pT + float3(RT[ax],RT[3u+ax],RT[6u+ax])*q_cur[d]; }\n"
         "                    else { for(uint k=0u;k<9u;k++) Rr[k]=RT[k]; pr = pT; }\n"
         "                    for (uint k=0u;k<21u;k++) ic[k] = IA[i*21u+k];\n"
         "                    xform_sym6_out(Rr, pr, ic, io);\n"
         "                    for (uint k=0u;k<21u;k++) IA[uint(p)*21u+k] += io[k];\n"
         "                }\n"
         "            }\n"
         "            for (uint i = 0u; i < nl; i++) {\n"
         "                uint jt = M.joint[i]; int di = M.dof_off[i];\n"
         "                if (jt <= 5u) {\n"
         "                    float F[6]; for (uint r=0u;r<6u;r++) F[r] = IA[i*21u + SYM6_IDX[r][jt]];\n"
         "                    Mat[uint(di)*nd + uint(di)] = F[jt] + M.arm[i];\n"
         "                    float3 fn = float3(F[0],F[1],F[2]), fl = float3(F[3],F[4],F[5]);\n"
         "                    int j = int(i);\n"
         "                    while (M.parent[j] >= 0) {\n"
         "                        float Rj[9], RT[9];\n"
         "                        for(uint k=0u;k<9u;k++) RT[k]=M.R_T[uint(j)*9u+k];\n"
         "                        float3 pT = float3(M.p_T[uint(j)*3u],M.p_T[uint(j)*3u+1u],M.p_T[uint(j)*3u+2u]), pj;\n"
         "                        uint jtj = M.joint[j]; int dj = M.dof_off[j];\n"
         "                        if (jtj <= 2u) {\n"
         "                            float c=cos(q_cur[dj]), s=sin(q_cur[dj]); float RJ[9];\n"
         "                            if(jtj==0u){RJ[0]=1;RJ[1]=0;RJ[2]=0;RJ[3]=0;RJ[4]=c;RJ[5]=-s;RJ[6]=0;RJ[7]=s;RJ[8]=c;}\n"
         "                            else if(jtj==1u){RJ[0]=c;RJ[1]=0;RJ[2]=s;RJ[3]=0;RJ[4]=1;RJ[5]=0;RJ[6]=-s;RJ[7]=0;RJ[8]=c;}\n"
         "                            else{RJ[0]=c;RJ[1]=-s;RJ[2]=0;RJ[3]=s;RJ[4]=c;RJ[5]=0;RJ[6]=0;RJ[7]=0;RJ[8]=1;}\n"
         "                            m3_mul(RT, RJ, Rj); pj = pT;\n"
         "                        } else if (jtj <= 5u) { uint ax=jtj-3u; for(uint k=0u;k<9u;k++) Rj[k]=RT[k]; pj = pT + float3(RT[ax],RT[3u+ax],RT[6u+ax])*q_cur[dj]; }\n"
         "                        else { for(uint k=0u;k<9u;k++) Rj[k]=RT[k]; pj = pT; }\n"
         "                        float3 np, lp; xform_force_m(Rj, pj, fn, fl, np, lp); fn = np; fl = lp;\n"
         "                        j = M.parent[j]; jtj = M.joint[j]; dj = M.dof_off[j];\n"
         "                        if (jtj <= 5u) {\n"
         "                            float val = (jtj==0u)?fn.x:((jtj==1u)?fn.y:((jtj==2u)?fn.z:((jtj==3u)?fl.x:((jtj==4u)?fl.y:fl.z))));\n"
         "                            Mat[uint(di)*nd+uint(dj)] = val; Mat[uint(dj)*nd+uint(di)] = val;\n"
         "                        } else if (jtj == 7u) {\n"
         "                            float fv[6] = {fn.x,fn.y,fn.z,fl.x,fl.y,fl.z};\n"
         "                            for (uint k=0u;k<6u;k++) { Mat[uint(di)*nd+uint(dj)+k]=fv[k]; Mat[(uint(dj)+k)*nd+uint(di)]=fv[k]; }\n"
         "                        }\n"
         "                    }\n"
         "                } else if (jt == 7u) {\n"
         "                    for (uint r=0u;r<6u;r++) for (uint c=0u;c<6u;c++)\n"
         "                        Mat[(uint(di)+r)*nd+(uint(di)+c)] = IA[i*21u + SYM6_IDX[r][c]] + (r==c?M.arm[i]:0.0f);\n"
         "                }\n"
         "            }\n"
         "            // Cholesky\n"
         "            for (uint i = 0u; i < nd; i++) {\n"
         "                for (uint j = 0u; j < i; j++) {\n"
         "                    float s = Mat[i*nd+j];\n"
         "                    for (uint k = 0u; k < j; k++) s -= L[i*nd+k] * L[j*nd+k];\n"
         "                    L[i*nd+j] = s / L[j*nd+j];\n"
         "                }\n"
         "                float diag = Mat[i*nd+i];\n"
         "                for (uint k = 0u; k < i; k++) diag -= L[i*nd+k] * L[i*nd+k];\n"
         "                if (!(diag > 1.0e-12f) || !isfinite(diag)) { atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed); return; }\n"
         "                L[i*nd+i] = sqrt(diag);\n"
         "                for (uint j = i + 1u; j < nd; j++) L[i*nd+j] = 0.0f;\n"
         "            }\n"
         "            float rhs_c[MAX_CONTACTS * 3u];\n"
         "            for (uint r = 0u; r < nc3; r++) {\n"
         "                for (uint i = 0u; i < nd; i++) {\n"
         "                    float s = Jc[r*nd+i];\n"
         "                    for (uint k = 0u; k < i; k++) s -= L[i*nd+k] * Y[r*nd+k];\n"
         "                    Y[r*nd+i] = s / L[i*nd+i];\n"
         "                }\n"
         "                float vf = 0.0f;\n"
         "                for (uint d = 0u; d < nd; d++) vf += Jc[r*nd+d] * qd_star[d];\n"
         "                if ((r % 3u) == 0u) {\n"
         "                    uint a = r / 3u; uint sp_i = act_idx[a];\n"
         "                    float vp = 0.0f; for (uint d=0u;d<nd;d++) vp += Jc[r*nd+d]*qd_cur[d];\n"
         "                    float bias = 0.0f;\n"
         "                    if (act_phi[a] < 0.0f && P.erp > 0.0f) bias += (P.erp / P.dt) * act_phi[a];\n"
         "                    if (vp < -P.rest_thresh && P.sp_rest[sp_i] > 0.0f) bias += P.sp_rest[sp_i] * vp;\n"
         "                    vf += bias;\n"
         "                }\n"
         "                rhs_c[r] = vf; lam_cur[r] = 0.0f;\n"
         "            }\n"
         "            for (uint r = 0u; r < nc3; r++) {\n"
         "                for (uint c = 0u; c <= r; c++) {\n"
         "                    float s = (r == c) ? P.cfm : 0.0f;\n"
         "                    for (uint d = 0u; d < nd; d++) s += Y[r*nd+d] * Y[c*nd+d];\n"
         "                    W[r*nc3+c] = s; W[c*nc3+r] = s;\n"
         "                }\n"
         "            }\n"
         "            for (uint it = 0u; it < P.pgs_iters; it++) {\n"
         "                for (uint a = 0u; a < n_act; a++) {\n"
         "                    uint r0 = a*3u;\n"
         "                    float dn = W[r0*nc3+r0];\n"
         "                    if (dn > 1.0e-12f) {\n"
         "                        float res = rhs_c[r0];\n"
         "                        for (uint j = 0u; j < nc3; j++) res += W[r0*nc3+j] * lam_cur[j];\n"
         "                        lam_cur[r0] = max(0.0f, lam_cur[r0] - res / dn);\n"
         "                    }\n"
         "                    float lim = act_mu[a] * lam_cur[r0];\n"
         "                    if (lim <= 0.0f) { lam_cur[r0+1u]=0.0f; lam_cur[r0+2u]=0.0f; }\n"
         "                    else {\n"
         "                        uint r1 = r0+1u, r2 = r0+2u;\n"
         "                        float d1 = W[r1*nc3+r1];\n"
         "                        if (d1 > 1.0e-12f) {\n"
         "                            float res1 = rhs_c[r1]; for (uint j=0u;j<nc3;j++) res1 += W[r1*nc3+j]*lam_cur[j];\n"
         "                            lam_cur[r1] -= res1 / d1;\n"
         "                        }\n"
         "                        float d2 = W[r2*nc3+r2];\n"
         "                        if (d2 > 1.0e-12f) {\n"
         "                            float res2 = rhs_c[r2]; for (uint j=0u;j<nc3;j++) res2 += W[r2*nc3+j]*lam_cur[j];\n"
         "                            lam_cur[r2] -= res2 / d2;\n"
         "                        }\n"
         "                        float mag = sqrt(lam_cur[r1]*lam_cur[r1] + lam_cur[r2]*lam_cur[r2]);\n"
         "                        if (mag > lim) { float sc = lim / mag; lam_cur[r1]*=sc; lam_cur[r2]*=sc; }\n"
         "                    }\n"
         "                }\n"
         "            }\n"
         "            float tmp_v[MAX_DOF];\n"
         "            for (uint d = 0u; d < nd; d++) {\n"
         "                float s = 0.0f; for (uint r = 0u; r < nc3; r++) s += Jc[r*nd+d] * lam_cur[r];\n"
         "                tmp_v[d] = s;\n"
         "            }\n"
         "            for (uint i = 0u; i < nd; i++) {\n"
         "                float s = tmp_v[i]; for (uint k=0u;k<i;k++) s -= L[i*nd+k]*tmp_v[k];\n"
         "                tmp_v[i] = s / L[i*nd+i];\n"
         "            }\n"
         "            for (int ii = int(nd)-1; ii >= 0; ii--) {\n"
         "                uint i = uint(ii); float s = tmp_v[i];\n"
         "                for (uint k=i+1u;k<nd;k++) s -= L[k*nd+i]*tmp_v[k];\n"
         "                tmp_v[i] = s / L[i*nd+i];\n"
         "            }\n"
         "            for (uint d = 0u; d < nd; d++) {\n"
         "                qd_cur[d] = qd_star[d] + tmp_v[d];\n"
         "                if (!isfinite(qd_cur[d])) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "            }\n"
         "        } else {\n"
         "            for (uint d = 0u; d < nd; d++) qd_cur[d] = qd_star[d];\n"
         "        }\n"
         "\n"
         "        for (uint i = 0u; i < nl; i++) {\n"
         "            uint jt = M.joint[i]; int d = M.dof_off[i];\n"
         "            if (jt <= 5u) q_cur[d] += P.dt * qd_cur[d];\n"
         "            else if (jt == 7u) {\n"
         "                float RJ[9], dR[9], Rn[9];\n"
         "                so3_exp_m(float3(q_cur[d],q_cur[d+1],q_cur[d+2]), RJ);\n"
         "                so3_exp_m(float3(P.dt*qd_cur[d],P.dt*qd_cur[d+1],P.dt*qd_cur[d+2]), dR);\n"
         "                m3_mul(RJ, dR, Rn);\n"
         "                float3 rn = so3_log_m(Rn);\n"
         "                float3 vw_n = m3_mul_v(RJ, float3(qd_cur[d+3],qd_cur[d+4],qd_cur[d+5]));\n"
         "                q_cur[d]=rn.x; q_cur[d+1]=rn.y; q_cur[d+2]=rn.z;\n"
         "                q_cur[d+3]+=P.dt*vw_n.x; q_cur[d+4]+=P.dt*vw_n.y; q_cur[d+5]+=P.dt*vw_n.z;\n"
         "            }\n"
         "        }\n"
         "        for (uint d = 0u; d < nd; d++) {\n"
         "            if (!isfinite(q_cur[d])) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "        }\n"
         "        if (step + 1u == P.n_steps) {\n"
         "            last_n_act = n_act;\n"
         "            for (uint k = 0u; k < ns3; k++) last_lam[k] = 0.0f;\n"
         "            for (uint a = 0u; a < n_act; a++) {\n"
         "                uint s = act_idx[a];\n"
         "                last_lam[s*3u+0u] = lam_cur[a*3u+0u];\n"
         "                last_lam[s*3u+1u] = lam_cur[a*3u+1u];\n"
         "                last_lam[s*3u+2u] = lam_cur[a*3u+2u];\n"
         "            }\n"
         "        }\n"
         "    }\n"
         "    for (uint d = 0u; d < nd; d++) {\n"
         "        q_out_all[ulong(b)*nd + d] = q_cur[d];\n"
         "        qd_out_all[ulong(b)*nd + d] = qd_cur[d];\n"
         "    }\n"
         "    if (P.has_lam != 0u && ns > 0u) {\n"
         "        for (uint k = 0u; k < ns3; k++) lam_out_all[ulong(b)*ns3 + k] = last_lam[k];\n"
         "    }\n"
         "    if (P.has_act != 0u) act_out_all[b] = last_n_act;\n"
         "}\n"
         "\n"
         "// ---------------------------------------------------------------------------\n"
         "// Pillar 4: Batched Threadgroup-Resident Riccati iLQR Trajectory Optimizer\n"
         "// ---------------------------------------------------------------------------\n"
         "\n"
         "static inline void ilqr_sg32_core(\n"
         "    const device float *a_all, const device float *b_all,\n"
         "    const device float *d_all, const device float *q_diag,\n"
         "    const device float *r_diag, const device float *qf_diag,\n"
         "    const device float *x0_all, const device float *xref_all,\n"
         "    const device float *u_init_all, const device float *u_min,\n"
         "    const device float *u_max, device float *x_out_all,\n"
         "    device float *u_out_all, device float *cost_out_all,\n"
         "    device uint *conv_out_all, device float *k_ws_all,\n"
         "    device atomic_uint *err_flag, constant GpuRobIlqrP &P,\n"
         "    uint tgid, uint sg_tid,\n"
         "    threadgroup float *s_A, threadgroup float *s_B, threadgroup float *s_Vxx,\n"
         "    threadgroup float *s_tmp, threadgroup float *s_Qxx, threadgroup float *s_Qux,\n"
         "    threadgroup float *s_Kt, threadgroup float *s_Quu, threadgroup float *s_Lu,\n"
         "    threadgroup float *s_d, threadgroup float *s_Q, threadgroup float *s_Qf,\n"
         "    threadgroup float *s_R, threadgroup float *s_umin, threadgroup float *s_umax,\n"
         "    threadgroup float *s_Vx, threadgroup float *s_Qx, threadgroup float *s_Qu,\n"
         "    threadgroup float *s_kt, threadgroup float *s_dc, threadgroup float *s_dg,\n"
         "    threadgroup float *s_xcur, threadgroup float *s_xnew, threadgroup float *s_ucur) {\n"
         "\n"
         "    if (tgid >= P.b_count) return;\n"
         "    const uint b = P.b_start + tgid;\n"
         "    const uint nx = P.n_x;\n"
         "    const uint nu = P.n_u;\n"
         "    const uint T = P.horizon;\n"
         "    const uint h_nx = nx >> 1;\n"
         "\n"
         "    const device float *Ab = a_all + ulong(b) * nx * nx;\n"
         "    const device float *Bb = b_all + ulong(b) * nx * nu;\n"
         "    const device float *db = d_all + ulong(b) * nx;\n"
         "    const device float *x0b = x0_all + ulong(b) * nx;\n"
         "    const device float *xrb = xref_all + ulong(b) * (T + 1u) * nx;\n"
         "    const device float *uib = u_init_all + ulong(b) * T * nu;\n"
         "    device float *xob = x_out_all + ulong(b) * (T + 1u) * nx;\n"
         "    device float *uob = u_out_all + ulong(b) * T * nu;\n"
         "\n"
         "    // Private per-problem workspace: k_seq[T*nu], K_seq[T*nu*nx], x_try[(T+1)*nx], u_try[T*nu]\n"
         "    const ulong ws_stride = ulong(2u * T * nu + T * nu * nx + (T + 1u) * nx);\n"
         "    device float *k_seq = k_ws_all + ulong(tgid) * ws_stride;\n"
         "    device float *K_seq = k_seq + ulong(T) * nu;\n"
         "    device float *x_try = K_seq + ulong(T) * nu * nx;\n"
         "    device float *u_try = x_try + ulong(T + 1u) * nx;\n"
         "\n"
         "    // Load A, B, d, Q, Qf, R, bounds and validate finiteness/range uniformly.\n"
         "    uint my_eb = 0u;\n"
         "    for (uint k = sg_tid; k < nx * nx; k += 32u) {\n"
         "        float v = Ab[k];\n"
         "        if (!isfinite(v)) my_eb |= 1u; else if (fabs(v) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        s_A[k] = v;\n"
         "    }\n"
         "    for (uint k = sg_tid; k < nx * nu; k += 32u) {\n"
         "        float v = Bb[k];\n"
         "        if (!isfinite(v)) my_eb |= 1u; else if (fabs(v) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        s_B[k] = v;\n"
         "    }\n"
         "    if (sg_tid < nx) {\n"
         "        float qv = q_diag[sg_tid], qfv = qf_diag[sg_tid];\n"
         "        float dv = (P.has_d != 0u) ? db[sg_tid] : 0.0f;\n"
         "        float x0v = x0b[sg_tid];\n"
         "        if (!isfinite(qv) || !isfinite(qfv) || !isfinite(dv) || !isfinite(x0v)) my_eb |= 1u;\n"
         "        else if (qv < 0.0f || qv > 1.0e6f || qfv < 0.0f || qfv > 1.0e6f ||\n"
         "                 fabs(dv) > MAX_STATE_VAL || fabs(x0v) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        s_Q[sg_tid] = qv; s_Qf[sg_tid] = qfv; s_d[sg_tid] = dv;\n"
         "        s_xcur[sg_tid] = x0v;\n"
         "        xob[sg_tid] = x0v;\n"
         "    }\n"
         "    if (sg_tid < nu) {\n"
         "        float rv = r_diag[sg_tid];\n"
         "        if (!isfinite(rv)) my_eb |= 1u;\n"
         "        else if (rv < 1.0e-9f || rv > 1.0e6f) my_eb |= 2u;\n"
         "        s_R[sg_tid] = rv;\n"
         "        if (P.has_box != 0u) {\n"
         "            float lo = u_min[sg_tid], hi = u_max[sg_tid];\n"
         "            if (!isfinite(lo) || !isfinite(hi)) my_eb |= 1u;\n"
         "            else if (lo > hi || fabs(lo) > MAX_STATE_VAL || fabs(hi) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "            s_umin[sg_tid] = lo; s_umax[sg_tid] = hi;\n"
         "        } else {\n"
         "            s_umin[sg_tid] = -1.0e30f; s_umax[sg_tid] = 1.0e30f;\n"
         "        }\n"
         "    }\n"
         "    // Check R condition ratio & u_init / x_ref finiteness uniformly.\n"
         "    float r_for_min = (sg_tid < nu) ? s_R[sg_tid] : 1.0e30f;\n"
         "    float r_for_max = (sg_tid < nu) ? s_R[sg_tid] : 0.0f;\n"
         "    float rmin = simd_min(r_for_min), rmax = simd_max(r_for_max);\n"
         "    if (rmin > 0.0f && (rmax / rmin) > 1.0e8f) my_eb |= 2u;\n"
         "\n"
         "    for (uint k = sg_tid; k < T * nu; k += 32u) {\n"
         "        float v = uib[k];\n"
         "        if (!isfinite(v)) my_eb |= 1u; else if (fabs(v) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "    }\n"
         "    if (P.has_xref != 0u) {\n"
         "        for (uint k = sg_tid; k < (T + 1u) * nx; k += 32u) {\n"
         "            float v = xrb[k];\n"
         "            if (!isfinite(v)) my_eb |= 1u; else if (fabs(v) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        }\n"
         "    }\n"
         "    const uint init_eb = simd_or(my_eb);\n"
         "    if (init_eb != 0u) {\n"
         "        if (sg_tid == 0u) atomic_fetch_or_explicit(err_flag, init_eb, memory_order_relaxed);\n"
         "        return;\n"
         "    }\n"
         "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "    // Clamp initial controls into uob and perform initial forward rollout into xob.\n"
         "    float J_cur = 0.0f;\n"
         "    for (uint t = 0u; t < T; t++) {\n"
         "        if (sg_tid < nu) {\n"
         "            float v = uib[t * nu + sg_tid];\n"
         "            if (P.has_box != 0u) v = clamp(v, s_umin[sg_tid], s_umax[sg_tid]);\n"
         "            s_ucur[sg_tid] = v;\n"
         "            uob[t * nu + sg_tid] = v;\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        float c_x = 0.0f, c_u = 0.0f;\n"
         "        if (sg_tid < nx) {\n"
         "            float xr = (P.has_xref != 0u) ? xrb[t * nx + sg_tid] : 0.0f;\n"
         "            float e = s_xcur[sg_tid] - xr;\n"
         "            c_x = 0.5f * s_Q[sg_tid] * e * e;\n"
         "            float val = s_d[sg_tid];\n"
         "            for (uint j = 0u; j < nx; j++) val += s_A[sg_tid * nx + j] * s_xcur[j];\n"
         "            for (uint m = 0u; m < nu; m++) val += s_B[sg_tid * nu + m] * s_ucur[m];\n"
         "            if (P.is_nl != 0u) {\n"
         "                uint p = (nx > 1u) ? ((sg_tid + h_nx) % nx) : 0u;\n"
         "                val += P.g_nl * sin(s_xcur[p]) + P.c_nl * tanh(s_xcur[sg_tid]);\n"
         "            }\n"
         "            s_xnew[sg_tid] = val;\n"
         "            xob[(t + 1u) * nx + sg_tid] = val;\n"
         "        }\n"
         "        if (sg_tid < nu) c_u = 0.5f * s_R[sg_tid] * s_ucur[sg_tid] * s_ucur[sg_tid];\n"
         "        J_cur += simd_sum(c_x + c_u);\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        if (sg_tid < nx) s_xcur[sg_tid] = s_xnew[sg_tid];\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "    }\n"
         "    float c_T = 0.0f;\n"
         "    if (sg_tid < nx) {\n"
         "        float xr = (P.has_xref != 0u) ? xrb[T * nx + sg_tid] : 0.0f;\n"
         "        float e = s_xcur[sg_tid] - xr;\n"
         "        c_T = 0.5f * s_Qf[sg_tid] * e * e;\n"
         "    }\n"
         "    J_cur += simd_sum(c_T);\n"
         "    if (!isfinite(J_cur)) {\n"
         "        if (sg_tid == 0u) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "        return;\n"
         "    }\n"
         "    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
         "\n"
         "    float reg = P.reg_init;\n"
         "    uint converged = 0u;\n"
         "    const float alphas[6] = {1.0f, 0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f};\n"
         "\n"
         "    for (uint iter = 0u; iter < P.max_iters; iter++) {\n"
         "        bool bwd_ok = false;\n"
         "        for (uint retry = 0u; retry < 8u; retry++) {\n"
         "            // Terminal value derivatives.\n"
         "            for (uint k = sg_tid; k < nx * nx; k += 32u) s_Vxx[k] = 0.0f;\n"
         "            if (sg_tid < nx) {\n"
         "                float xr = (P.has_xref != 0u) ? xrb[T * nx + sg_tid] : 0.0f;\n"
         "                s_Vx[sg_tid] = s_Qf[sg_tid] * (xob[T * nx + sg_tid] - xr);\n"
         "                s_Vxx[sg_tid * nx + sg_tid] = s_Qf[sg_tid];\n"
         "            }\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "            bwd_ok = true;\n"
         "            for (int tt = int(T) - 1; tt >= 0; tt--) {\n"
         "                const uint t = uint(tt);\n"
         "                if (sg_tid < nx) {\n"
         "                    float xt = xob[t * nx + sg_tid];\n"
         "                    s_xcur[sg_tid] = xt;\n"
         "                    if (P.is_nl != 0u) {\n"
         "                        uint p = (nx > 1u) ? ((sg_tid + h_nx) % nx) : 0u;\n"
         "                        float th = tanh(xt);\n"
         "                        s_dc[sg_tid] = P.c_nl * (1.0f - th * th);\n"
         "                        s_dg[sg_tid] = P.g_nl * cos(xob[t * nx + p]);\n"
         "                    } else {\n"
         "                        s_dc[sg_tid] = 0.0f;\n"
         "                        s_dg[sg_tid] = 0.0f;\n"
         "                    }\n"
         "                }\n"
         "                if (sg_tid < nu) s_ucur[sg_tid] = uob[t * nu + sg_tid];\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "                // Qx = Q*(x - xref) + Fx^T * Vx, Qu = R*u + B^T * Vx.\n"
         "                // Using bijection inverse k_inv(j) = (j + nx - half) % nx.\n"
         "                if (sg_tid < nx) {\n"
         "                    uint j = sg_tid;\n"
         "                    float xr = (P.has_xref != 0u) ? xrb[t * nx + j] : 0.0f;\n"
         "                    float s = s_Q[j] * (s_xcur[j] - xr);\n"
         "                    for (uint i = 0u; i < nx; i++) s += s_A[i * nx + j] * s_Vx[i];\n"
         "                    if (P.is_nl != 0u) {\n"
         "                        uint kinv = (nx > 1u) ? ((j + nx - h_nx) % nx) : 0u;\n"
         "                        s += s_dc[j] * s_Vx[j] + s_dg[kinv] * s_Vx[kinv];\n"
         "                    }\n"
         "                    s_Qx[j] = s;\n"
         "                }\n"
         "                if (sg_tid < nu) {\n"
         "                    uint m = sg_tid;\n"
         "                    float s = s_R[m] * s_ucur[m];\n"
         "                    for (uint i = 0u; i < nx; i++) s += s_B[i * nu + m] * s_Vx[i];\n"
         "                    s_Qu[m] = s;\n"
         "                }\n"
         "\n"
         "                // tmp = Vxx * Fx (nx x nx): thread j computes column j!\n"
         "                if (sg_tid < nx) {\n"
         "                    uint j = sg_tid;\n"
         "                    uint kinv = (nx > 1u) ? ((j + nx - h_nx) % nx) : 0u;\n"
         "                    float dcj = s_dc[j], dgk = s_dg[kinv];\n"
         "                    for (uint i = 0u; i < nx; i++) {\n"
         "                        float s = 0.0f;\n"
         "                        for (uint k = 0u; k < nx; k++) s += s_Vxx[i * nx + k] * s_A[k * nx + j];\n"
         "                        if (P.is_nl != 0u) {\n"
         "                            s += s_Vxx[i * nx + j] * dcj + s_Vxx[i * nx + kinv] * dgk;\n"
         "                        }\n"
         "                        s_tmp[i * nx + j] = s;\n"
         "                    }\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "                // Qxx = diag(Q) + Fx^T * tmp & Qux = B^T * tmp (thread j computes col j!).\n"
         "                if (sg_tid < nx) {\n"
         "                    uint j = sg_tid;\n"
         "                    for (uint i = 0u; i < nx; i++) {\n"
         "                        float s = (i == j) ? s_Q[i] : 0.0f;\n"
         "                        for (uint k = 0u; k < nx; k++) s += s_A[k * nx + i] * s_tmp[k * nx + j];\n"
         "                        if (P.is_nl != 0u) {\n"
         "                            uint kinv = (nx > 1u) ? ((i + nx - h_nx) % nx) : 0u;\n"
         "                            s += s_dc[i] * s_tmp[i * nx + j] + s_dg[kinv] * s_tmp[kinv * nx + j];\n"
         "                        }\n"
         "                        s_Qxx[i * nx + j] = s;\n"
         "                    }\n"
         "                    for (uint m = 0u; m < nu; m++) {\n"
         "                        float s = 0.0f;\n"
         "                        for (uint k = 0u; k < nx; k++) s += s_B[k * nu + m] * s_tmp[k * nx + j];\n"
         "                        s_Qux[m * nx + j] = s;\n"
         "                    }\n"
         "                }\n"
         "\n"
         "                // Quu = diag(R) + B^T * Vxx * B (first Kt holds B^T * Vxx).\n"
         "                if (sg_tid < nx) {\n"
         "                    uint j = sg_tid;\n"
         "                    for (uint m = 0u; m < nu; m++) {\n"
         "                        float s = 0.0f;\n"
         "                        for (uint k = 0u; k < nx; k++) s += s_B[k * nu + m] * s_Vxx[k * nx + j];\n"
         "                        s_Kt[m * nx + j] = s;\n"
         "                    }\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "                // Compute Quu and active-set clamped mask + Cholesky Lu.\n"
         "                uint my_clamp = 0u;\n"
         "                if (sg_tid < nu) {\n"
         "                    uint m = sg_tid;\n"
         "                    for (uint l = 0u; l < nu; l++) {\n"
         "                        float s = (m == l) ? s_R[m] : 0.0f;\n"
         "                        for (uint k = 0u; k < nx; k++) s += s_Kt[m * nx + k] * s_B[k * nu + l];\n"
         "                        s_Quu[m * nu + l] = s;\n"
         "                    }\n"
         "                    if (P.has_box != 0u) {\n"
         "                        if ((s_ucur[m] <= s_umin[m] + 1.0e-6f && s_Qu[m] > 0.0f) ||\n"
         "                            (s_ucur[m] >= s_umax[m] - 1.0e-6f && s_Qu[m] < 0.0f)) {\n"
         "                            my_clamp = (1u << m);\n"
         "                        }\n"
         "                    }\n"
         "                }\n"
         "                const uint cmask = simd_or(my_clamp);\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "                uint chol_fail = 0u;\n"
         "                if (sg_tid == 0u) {\n"
         "                    for (uint m = 0u; m < nu; m++) {\n"
         "                        bool cm = ((cmask >> m) & 1u) != 0u;\n"
         "                        for (uint l = 0u; l < nu; l++) {\n"
         "                            bool cl = ((cmask >> l) & 1u) != 0u;\n"
         "                            s_Lu[m * nu + l] = (cm || cl) ? ((m == l) ? 1.0f : 0.0f)\n"
         "                                                          : (s_Quu[m * nu + l] + (m == l ? reg : 0.0f));\n"
         "                        }\n"
         "                    }\n"
         "                    for (uint i = 0u; i < nu; i++) {\n"
         "                        for (uint j = 0u; j < i; j++) {\n"
         "                            float s = s_Lu[i * nu + j];\n"
         "                            for (uint k = 0u; k < j; k++) s -= s_Lu[i * nu + k] * s_Lu[j * nu + k];\n"
         "                            s_Lu[i * nu + j] = s / s_Lu[j * nu + j];\n"
         "                        }\n"
         "                        float diag = s_Lu[i * nu + i];\n"
         "                        for (uint k = 0u; k < i; k++) diag -= s_Lu[i * nu + k] * s_Lu[i * nu + k];\n"
         "                        if (!(diag > 1.0e-12f) || !isfinite(diag)) { chol_fail = 1u; break; }\n"
         "                        s_Lu[i * nu + i] = sqrt(diag);\n"
         "                        for (uint j = i + 1u; j < nu; j++) s_Lu[i * nu + j] = 0.0f;\n"
         "                    }\n"
         "                    if (chol_fail == 0u) {\n"
         "                        // Solve kt = -Quu_eff^{-1} Qu\n"
         "                        float yv[16];\n"
         "                        for (uint i = 0u; i < nu; i++) {\n"
         "                            float s = ((cmask >> i) & 1u) ? 0.0f : -s_Qu[i];\n"
         "                            for (uint k = 0u; k < i; k++) s -= s_Lu[i * nu + k] * yv[k];\n"
         "                            yv[i] = s / s_Lu[i * nu + i];\n"
         "                        }\n"
         "                        for (int ii = int(nu) - 1; ii >= 0; ii--) {\n"
         "                            uint i = uint(ii);\n"
         "                            float s = yv[i];\n"
         "                            for (uint k = i + 1u; k < nu; k++) s -= s_Lu[k * nu + i] * s_kt[k];\n"
         "                            s_kt[i] = s / s_Lu[i * nu + i];\n"
         "                            k_seq[t * nu + i] = s_kt[i];\n"
         "                        }\n"
         "                    }\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                if (simd_or(chol_fail) != 0u) { bwd_ok = false; break; }\n"
         "\n"
         "                // Solve all nx columns of Kt = -Quu_eff^{-1} Qux IN PARALLEL!\n"
         "                if (sg_tid < nx) {\n"
         "                    uint j = sg_tid;\n"
         "                    float yv[16], xv[16];\n"
         "                    for (uint i = 0u; i < nu; i++) {\n"
         "                        float s = ((cmask >> i) & 1u) ? 0.0f : -s_Qux[i * nx + j];\n"
         "                        for (uint k = 0u; k < i; k++) s -= s_Lu[i * nu + k] * yv[k];\n"
         "                        yv[i] = s / s_Lu[i * nu + i];\n"
         "                    }\n"
         "                    for (int ii = int(nu) - 1; ii >= 0; ii--) {\n"
         "                        uint i = uint(ii);\n"
         "                        float s = yv[i];\n"
         "                        for (uint k = i + 1u; k < nu; k++) s -= s_Lu[k * nu + i] * xv[k];\n"
         "                        xv[i] = s / s_Lu[i * nu + i];\n"
         "                        s_Kt[i * nx + j] = xv[i];\n"
         "                        K_seq[(t * nu + i) * nx + j] = xv[i];\n"
         "                    }\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "                // Tassa symmetric Joseph update: Vx and Vxx in parallel across nx threads!\n"
         "                if (sg_tid < nu) {\n"
         "                    float s = s_Qu[sg_tid];\n"
         "                    for (uint l = 0u; l < nu; l++) s += s_Quu[sg_tid * nu + l] * s_kt[l];\n"
         "                    s_ucur[sg_tid] = s; // reuse s_ucur for Quu*kt + Qu\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "                if (sg_tid < nx) {\n"
         "                    uint j = sg_tid;\n"
         "                    float svx = s_Qx[j];\n"
         "                    for (uint m = 0u; m < nu; m++) {\n"
         "                        svx += s_Kt[m * nx + j] * s_ucur[m] + s_Qux[m * nx + j] * s_kt[m];\n"
         "                    }\n"
         "                    s_Vx[j] = svx;\n"
         "                    // Compute column j of Quu * Kt in registers.\n"
         "                    float quuk[16];\n"
         "                    for (uint m = 0u; m < nu; m++) {\n"
         "                        float qv = 0.0f;\n"
         "                        for (uint l = 0u; l < nu; l++) qv += s_Quu[m * nu + l] * s_Kt[l * nx + j];\n"
         "                        quuk[m] = qv;\n"
         "                    }\n"
         "                    for (uint i = 0u; i < nx; i++) {\n"
         "                        float s = 0.5f * (s_Qxx[i * nx + j] + s_Qxx[j * nx + i]);\n"
         "                        for (uint m = 0u; m < nu; m++) {\n"
         "                            s += s_Kt[m * nx + i] * quuk[m] +\n"
         "                                 s_Kt[m * nx + i] * s_Qux[m * nx + j] +\n"
         "                                 s_Qux[m * nx + i] * s_Kt[m * nx + j];\n"
         "                        }\n"
         "                        s_Vxx[i * nx + j] = s;\n"
         "                    }\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "            }\n"
         "            if (bwd_ok) break;\n"
         "            reg = max(reg * 10.0f, max(P.reg_min, 1.0e-4f));\n"
         "            if (reg > P.reg_max) break;\n"
         "        }\n"
         "        if (!bwd_ok) break;\n"
         "        simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
         "\n"
         "        // Forward backtracking line search.\n"
         "        bool accepted = false;\n"
         "        float J_prev = J_cur;\n"
         "        for (uint ai = 0u; ai < 6u; ai++) {\n"
         "            float alpha = alphas[ai];\n"
         "            if (sg_tid < nx) {\n"
         "                s_xcur[sg_tid] = x0b[sg_tid];\n"
         "                x_try[sg_tid] = x0b[sg_tid];\n"
         "            }\n"
         "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "            float J_new = 0.0f;\n"
         "            uint fin_bad = 0u;\n"
         "            for (uint t = 0u; t < T; t++) {\n"
         "                if (sg_tid < nx) s_xnew[sg_tid] = s_xcur[sg_tid] - xob[t * nx + sg_tid]; // dx\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                float cu = 0.0f;\n"
         "                if (sg_tid < nu) {\n"
         "                    uint m = sg_tid;\n"
         "                    float v = uob[t * nu + m] + alpha * k_seq[t * nu + m];\n"
         "                    for (uint j = 0u; j < nx; j++) v += K_seq[(t * nu + m) * nx + j] * s_xnew[j];\n"
         "                    if (P.has_box != 0u) v = clamp(v, s_umin[m], s_umax[m]);\n"
         "                    if (!isfinite(v)) fin_bad = 1u;\n"
         "                    s_ucur[m] = v;\n"
         "                    u_try[t * nu + m] = v;\n"
         "                    cu = 0.5f * s_R[m] * v * v;\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                float cx = 0.0f;\n"
         "                if (sg_tid < nx) {\n"
         "                    float xr = (P.has_xref != 0u) ? xrb[t * nx + sg_tid] : 0.0f;\n"
         "                    float e = s_xcur[sg_tid] - xr;\n"
         "                    cx = 0.5f * s_Q[sg_tid] * e * e;\n"
         "                    float xn = s_d[sg_tid];\n"
         "                    for (uint j = 0u; j < nx; j++) xn += s_A[sg_tid * nx + j] * s_xcur[j];\n"
         "                    for (uint m = 0u; m < nu; m++) xn += s_B[sg_tid * nu + m] * s_ucur[m];\n"
         "                    if (P.is_nl != 0u) {\n"
         "                        uint p = (nx > 1u) ? ((sg_tid + h_nx) % nx) : 0u;\n"
         "                        xn += P.g_nl * sin(s_xcur[p]) + P.c_nl * tanh(s_xcur[sg_tid]);\n"
         "                    }\n"
         "                    if (!isfinite(xn)) fin_bad = 1u;\n"
         "                    s_xnew[sg_tid] = xn;\n"
         "                    x_try[(t + 1u) * nx + sg_tid] = xn;\n"
         "                }\n"
         "                J_new += simd_sum(cx + cu);\n"
         "                if (simd_or(fin_bad) != 0u) break;\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                if (sg_tid < nx) s_xcur[sg_tid] = s_xnew[sg_tid];\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "            }\n"
         "            if (simd_or(fin_bad) != 0u) continue;\n"
         "            float cT = 0.0f;\n"
         "            if (sg_tid < nx) {\n"
         "                float xr = (P.has_xref != 0u) ? xrb[T * nx + sg_tid] : 0.0f;\n"
         "                float e = s_xcur[sg_tid] - xr;\n"
         "                cT = 0.5f * s_Qf[sg_tid] * e * e;\n"
         "            }\n"
         "            J_new += simd_sum(cT);\n"
         "            if (isfinite(J_new) && J_new <= J_cur) {\n"
         "                simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
         "                for (uint k = sg_tid; k < (T + 1u) * nx; k += 32u) xob[k] = x_try[k];\n"
         "                for (uint k = sg_tid; k < T * nu; k += 32u) uob[k] = u_try[k];\n"
         "                simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
         "                J_cur = J_new;\n"
         "                accepted = true;\n"
         "                reg = max(reg * 0.25f, P.reg_min);\n"
         "                break;\n"
         "            }\n"
         "        }\n"
         "        if (accepted) {\n"
         "            if (fabs(J_prev - J_cur) <= P.tol * (1.0f + fabs(J_cur))) {\n"
         "                converged = 1u;\n"
         "                break;\n"
         "            }\n"
         "        } else {\n"
         "            reg = max(reg * 10.0f, max(P.reg_min, 1.0e-4f));\n"
         "            if (reg >= P.reg_max) break;\n"
         "        }\n"
         "    }\n"
         "\n"
         "    if (sg_tid == 0u) {\n"
         "        if (P.has_cost != 0u) cost_out_all[b] = J_cur;\n"
         "        conv_out_all[tgid] = converged;\n"
         "    }\n"
         "}\n"
         "\n"
         "kernel void rob_ilqr_sg32_small_f32(\n"
         "    const device float *a_all [[buffer(0)]],\n"
         "    const device float *b_all [[buffer(1)]],\n"
         "    const device float *d_all [[buffer(2)]],\n"
         "    const device float *q_diag [[buffer(3)]],\n"
         "    const device float *r_diag [[buffer(4)]],\n"
         "    const device float *qf_diag [[buffer(5)]],\n"
         "    const device float *x0_all [[buffer(6)]],\n"
         "    const device float *xref_all [[buffer(7)]],\n"
         "    const device float *u_init_all [[buffer(8)]],\n"
         "    const device float *u_min [[buffer(9)]],\n"
         "    const device float *u_max [[buffer(10)]],\n"
         "    device float *x_out_all [[buffer(11)]],\n"
         "    device float *u_out_all [[buffer(12)]],\n"
         "    device float *cost_out_all [[buffer(13)]],\n"
         "    device uint *conv_out_all [[buffer(14)]],\n"
         "    device float *k_ws_all [[buffer(15)]],\n"
         "    device atomic_uint *err_flag [[buffer(16)]],\n"
         "    constant GpuRobIlqrP &P [[buffer(17)]],\n"
         "    uint tgid [[threadgroup_position_in_grid]],\n"
         "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
         "    // <= 13.0 KiB TG SRAM (nx <= 24, nu <= 8) -> 2+ TGs/core on Apple G16!\n"
         "    threadgroup float s_A[24*24], s_B[24*8], s_Vxx[24*24], s_tmp[24*24], s_Qxx[24*24];\n"
         "    threadgroup float s_Qux[8*24], s_Kt[8*24], s_Quu[8*8], s_Lu[8*8];\n"
         "    threadgroup float s_d[24], s_Q[24], s_Qf[24], s_R[8], s_umin[8], s_umax[8];\n"
         "    threadgroup float s_Vx[24], s_Qx[24], s_Qu[8], s_kt[8], s_dc[24], s_dg[24];\n"
         "    threadgroup float s_xcur[24], s_xnew[24], s_ucur[8];\n"
         "    ilqr_sg32_core(a_all, b_all, d_all, q_diag, r_diag, qf_diag, x0_all, xref_all,\n"
         "                   u_init_all, u_min, u_max, x_out_all, u_out_all, cost_out_all,\n"
         "                   conv_out_all, k_ws_all, err_flag, P, tgid, sg_tid,\n"
         "                   s_A, s_B, s_Vxx, s_tmp, s_Qxx, s_Qux, s_Kt, s_Quu, s_Lu,\n"
         "                   s_d, s_Q, s_Qf, s_R, s_umin, s_umax, s_Vx, s_Qx, s_Qu, s_kt,\n"
         "                   s_dc, s_dg, s_xcur, s_xnew, s_ucur);\n"
         "}\n"
         "\n"
         "kernel void rob_ilqr_sg32_f32(\n"
         "    const device float *a_all [[buffer(0)]],\n"
         "    const device float *b_all [[buffer(1)]],\n"
         "    const device float *d_all [[buffer(2)]],\n"
         "    const device float *q_diag [[buffer(3)]],\n"
         "    const device float *r_diag [[buffer(4)]],\n"
         "    const device float *qf_diag [[buffer(5)]],\n"
         "    const device float *x0_all [[buffer(6)]],\n"
         "    const device float *xref_all [[buffer(7)]],\n"
         "    const device float *u_init_all [[buffer(8)]],\n"
         "    const device float *u_min [[buffer(9)]],\n"
         "    const device float *u_max [[buffer(10)]],\n"
         "    device float *x_out_all [[buffer(11)]],\n"
         "    device float *u_out_all [[buffer(12)]],\n"
         "    device float *cost_out_all [[buffer(13)]],\n"
         "    device uint *conv_out_all [[buffer(14)]],\n"
         "    device float *k_ws_all [[buffer(15)]],\n"
         "    device atomic_uint *err_flag [[buffer(16)]],\n"
         "    constant GpuRobIlqrP &P [[buffer(17)]],\n"
         "    uint tgid [[threadgroup_position_in_grid]],\n"
         "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
         "    // <= 26.0 KiB TG SRAM (nx <= 32, nu <= 16).\n"
         "    threadgroup float s_A[32*32], s_B[32*16], s_Vxx[32*32], s_tmp[32*32], s_Qxx[32*32];\n"
         "    threadgroup float s_Qux[16*32], s_Kt[16*32], s_Quu[16*16], s_Lu[16*16];\n"
         "    threadgroup float s_d[32], s_Q[32], s_Qf[32], s_R[16], s_umin[16], s_umax[16];\n"
         "    threadgroup float s_Vx[32], s_Qx[32], s_Qu[16], s_kt[16], s_dc[32], s_dg[32];\n"
         "    threadgroup float s_xcur[32], s_xnew[32], s_ucur[16];\n"
         "    ilqr_sg32_core(a_all, b_all, d_all, q_diag, r_diag, qf_diag, x0_all, xref_all,\n"
         "                   u_init_all, u_min, u_max, x_out_all, u_out_all, cost_out_all,\n"
         "                   conv_out_all, k_ws_all, err_flag, P, tgid, sg_tid,\n"
         "                   s_A, s_B, s_Vxx, s_tmp, s_Qxx, s_Qux, s_Kt, s_Quu, s_Lu,\n"
         "                   s_d, s_Q, s_Qf, s_R, s_umin, s_umax, s_Vx, s_Qx, s_Qu, s_kt,\n"
         "                   s_dc, s_dg, s_xcur, s_xnew, s_ucur);\n"
         "}\n";
}

static NSString *robotics_metal_source_part3(void)
{
    return
        @"// ---------------------------------------------------------------------------\n"
         "// Fast 1-Thread-Per-Robot FK-First Coalesced-SoA Contact Rollout (nl,nd<=32)\n"
         "// ---------------------------------------------------------------------------\n"
         "\n"
         "kernel void rob_step_contact_t1_f32(\n"
         "    constant GpuRobModel &M [[buffer(0)]],\n"
         "    const device float *q_in_all [[buffer(1)]],\n"
         "    const device float *qd_in_all [[buffer(2)]],\n"
         "    const device float *tau_all [[buffer(3)]],\n"
         "    const device float *hf_heights [[buffer(4)]],\n"
         "    device float *q_out_all [[buffer(5)]],\n"
         "    device float *qd_out_all [[buffer(6)]],\n"
         "    device float *lam_out_all [[buffer(7)]],\n"
         "    device uint *act_out_all [[buffer(8)]],\n"
         "    device float *ws_all [[buffer(9)]],\n"
         "    device atomic_uint *err_flag [[buffer(10)]],\n"
         "    constant GpuRobContactP &P [[buffer(11)]],\n"
         "    uint gid [[thread_position_in_grid]]) {\n"
         "    if (gid >= P.b_count) return;\n"
         "    const uint b = P.b_start + gid;\n"
         "    const uint nl = M.n_links;\n"
         "    const uint nd = M.n_dof;\n"
         "    const uint ns = P.n_spheres;\n"
         "    const uint ns3 = ns * 3u;\n"
         "    const device float *q_in = q_in_all + ulong(b) * nd;\n"
         "    const device float *qd_in = qd_in_all + ulong(b) * nd;\n"
         "    const device float *tau_in = tau_all + ulong(b) * nd;\n"
         "    uint eb = check_vec_dev(q_in, nd) | check_vec_dev(qd_in, nd) | check_vec_dev(tau_in, nd);\n"
         "    if (eb != 0u) { atomic_fetch_or_explicit(err_flag, eb, memory_order_relaxed); return; }\n"
         "\n"
         "    // AoSoA-32 coalesced, zero cache-set aliasing device workspace for Mat/Jc/Y/W\n"
         "    const uint sg_off = gid & 31u;\n"
         "    const uint sg_g = gid >> 5;\n"
         "    const uint per_env = nd * nd + 2u * ns3 * nd + ns3 * ns3;\n"
         "    device float *ws_M  = ws_all + ulong(sg_g) * per_env * 32u + sg_off;\n"
         "    device float *ws_Jc = ws_M  + (nd * nd) * 32u;\n"
         "    device float *ws_Y  = ws_Jc + (ns3 * nd) * 32u;\n"
         "    device float *ws_W  = ws_Y  + (ns3 * nd) * 32u;\n"
         "\n"
         "    float q_cur[32], qd_cur[32], qd_star[32];\n"
         "    for (uint d = 0u; d < nd; d++) {\n"
         "        q_cur[d] = q_in[d];\n"
         "        qd_cur[d] = qd_in[d];\n"
         "    }\n"
         "\n"
         "    float Rw[32 * 9u];\n"
         "    float3 pw[32], vw[32], vu[32], auxw[32], auxu[32], pAn[32], pAl[32];\n"
         "    float IA[32 * 21u], cq[32], sq[32];\n"
         "    const float3 a0u = float3(-M.grav[0], -M.grav[1], -M.grav[2]);\n"
         "    uint last_n_act = 0u;\n"
         "\n"
         "    for (uint step = 0u; step < P.n_steps; step++) {\n"
         "        // 1. World FK + Velocities (cache cos/sin once per step!)\n"
         "        for (uint i = 0u; i < nl; i++) {\n"
         "            uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "            float qi = (jt <= 5u) ? q_cur[d] : 0.0f;\n"
         "            float ci = (jt <= 2u) ? cos(qi) : 1.0f;\n"
         "            float si = (jt <= 2u) ? sin(qi) : 0.0f;\n"
         "            cq[i] = ci; sq[i] = si;\n"
         "            float3 qa = (jt == 7u) ? float3(q_cur[d], q_cur[d+1], q_cur[d+2]) : float3(0.0f);\n"
         "            float3 qp = (jt == 7u) ? float3(q_cur[d+3], q_cur[d+4], q_cur[d+5]) : float3(0.0f);\n"
         "            float Rr[9], Rwi[9]; float3 pr, pwi;\n"
         "            link_rel_pose_cs(M, i, qi, ci, si, qa, qp, Rr, pr);\n"
         "            if (p < 0) {\n"
         "                for (uint k = 0u; k < 9u; k++) Rwi[k] = Rr[k];\n"
         "                pwi = pr;\n"
         "            } else {\n"
         "                float Rp[9]; for (uint k = 0u; k < 9u; k++) Rp[k] = Rw[uint(p)*9u+k];\n"
         "                m3_mul(Rp, Rr, Rwi);\n"
         "                pwi = pw[p] + m3_mul_v(Rp, pr);\n"
         "            }\n"
         "            for (uint k = 0u; k < 9u; k++) Rw[i*9u+k] = Rwi[k];\n"
         "            pw[i] = pwi;\n"
         "\n"
         "            float3 vjw = float3(0.0f), vju = float3(0.0f);\n"
         "            if (jt == 0u) vjw.x = qd_cur[d]; else if (jt == 1u) vjw.y = qd_cur[d]; else if (jt == 2u) vjw.z = qd_cur[d];\n"
         "            else if (jt == 3u) vju.x = qd_cur[d]; else if (jt == 4u) vju.y = qd_cur[d]; else if (jt == 5u) vju.z = qd_cur[d];\n"
         "            else if (jt == 7u) { vjw = float3(qd_cur[d],qd_cur[d+1],qd_cur[d+2]); vju = float3(qd_cur[d+3],qd_cur[d+4],qd_cur[d+5]); }\n"
         "            float3 lvw, lvu, lcw, lcu;\n"
         "            if (p < 0) { lvw = vjw; lvu = vju; lcw = float3(0.0f); lcu = float3(0.0f); }\n"
         "            else {\n"
         "                float3 vxw, vxu;\n"
         "                xform_motion_m(Rr, pr, vw[p], vu[p], vxw, vxu);\n"
         "                lvw = vxw + vjw; lvu = vxu + vju;\n"
         "                lcw = cross(lvw, vjw); lcu = cross(lvw, vju) + cross(lvu, vjw);\n"
         "            }\n"
         "            vw[i] = lvw; vu[i] = lvu; auxw[i] = lcw; auxu[i] = lcu;\n"
         "            for (uint k = 0u; k < 21u; k++) IA[i*21u+k] = M.I_sym[i*21u+k];\n"
         "        }\n"
         "\n"
         "        // 2. Contact Detection + Immediate AoSoA-32 Jacobian Jc\n"
         "        uint n_act = 0u;\n"
         "        ulong act_idx_pk = 0ull;\n"
         "        float act_phi[8], act_mu[8];\n"
         "        for (uint s = 0u; s < ns; s++) {\n"
         "            uint li = P.sp_link[s];\n"
         "            float Rl[9]; for (uint k = 0u; k < 9u; k++) Rl[k] = Rw[li*9u+k];\n"
         "            float3 pc = pw[li] + m3_mul_v(Rl, float3(P.sp_pos[s*4u], P.sp_pos[s*4u+1u], P.sp_pos[s*4u+2u]));\n"
         "            float phi = 0.0f; float3 nc, pk;\n"
         "            uint teb = eval_terrain_m(P, hf_heights, pc, P.sp_rad[s], phi, nc, pk);\n"
         "            if (teb != 0u) { atomic_fetch_or_explicit(err_flag, teb, memory_order_relaxed); return; }\n"
         "            if (phi <= P.margin) {\n"
         "                float3 t1, t2; make_tangent_m(nc, t1, t2);\n"
         "                uint r0 = n_act * 3u;\n"
         "                for (uint d = 0u; d < nd; d++) {\n"
         "                    ws_Jc[((r0+0u)*nd + d) * 32u] = 0.0f;\n"
         "                    ws_Jc[((r0+1u)*nd + d) * 32u] = 0.0f;\n"
         "                    ws_Jc[((r0+2u)*nd + d) * 32u] = 0.0f;\n"
         "                }\n"
         "                int cur = int(li);\n"
         "                while (cur >= 0) {\n"
         "                    uint k = uint(cur); uint jtk = M.joint[k]; int dk = M.dof_off[k];\n"
         "                    float3 pwk = pw[k];\n"
         "                    if (jtk <= 2u) {\n"
         "                        float3 aw_v = float3(Rw[k*9u+jtk], Rw[k*9u+3u+jtk], Rw[k*9u+6u+jtk]);\n"
         "                        float3 vl = cross(aw_v, pk - pwk);\n"
         "                        ws_Jc[((r0+0u)*nd + uint(dk)) * 32u] = dot(nc, vl);\n"
         "                        ws_Jc[((r0+1u)*nd + uint(dk)) * 32u] = dot(t1, vl);\n"
         "                        ws_Jc[((r0+2u)*nd + uint(dk)) * 32u] = dot(t2, vl);\n"
         "                    } else if (jtk <= 5u) {\n"
         "                        uint ax = jtk - 3u;\n"
         "                        float3 vl = float3(Rw[k*9u+ax], Rw[k*9u+3u+ax], Rw[k*9u+6u+ax]);\n"
         "                        ws_Jc[((r0+0u)*nd + uint(dk)) * 32u] = dot(nc, vl);\n"
         "                        ws_Jc[((r0+1u)*nd + uint(dk)) * 32u] = dot(t1, vl);\n"
         "                        ws_Jc[((r0+2u)*nd + uint(dk)) * 32u] = dot(t2, vl);\n"
         "                    } else if (jtk == 7u) {\n"
         "                        float3 rv = pk - pwk;\n"
         "                        for (uint ax = 0u; ax < 3u; ax++) {\n"
         "                            float3 col = float3(Rw[k*9u+ax], Rw[k*9u+3u+ax], Rw[k*9u+6u+ax]);\n"
         "                            float3 vl = cross(col, rv);\n"
         "                            uint ca = uint(dk) + ax, cl = uint(dk) + 3u + ax;\n"
         "                            ws_Jc[((r0+0u)*nd + ca) * 32u] = dot(nc, vl);\n"
         "                            ws_Jc[((r0+1u)*nd + ca) * 32u] = dot(t1, vl);\n"
         "                            ws_Jc[((r0+2u)*nd + ca) * 32u] = dot(t2, vl);\n"
         "                            ws_Jc[((r0+0u)*nd + cl) * 32u] = dot(nc, col);\n"
         "                            ws_Jc[((r0+1u)*nd + cl) * 32u] = dot(t1, col);\n"
         "                            ws_Jc[((r0+2u)*nd + cl) * 32u] = dot(t2, col);\n"
         "                        }\n"
         "                    }\n"
         "                    cur = M.parent[k];\n"
         "                }\n"
         "                act_idx_pk |= (ulong(s & 15u) << (n_act * 4u));\n"
         "                act_phi[n_act] = phi; act_mu[n_act] = P.sp_mu[s];\n"
         "                n_act++;\n"
         "            }\n"
         "        }\n"
         "\n"
         "        float lam_cur[24];\n"
         "        if (n_act == 0u) {\n"
         "            // Fast O(N) ABA (no M, no Cholesky, no Delassus!)\n"
         "            float Uv[32 * 6u], inv_piv[32], u_val[32];\n"
         "            for (uint i = 0u; i < nl; i++) {\n"
         "                float Is[21]; for (uint k = 0u; k < 21u; k++) Is[k] = M.I_sym[i*21u+k];\n"
         "                float3 Ivn, Ivl; sym6_mul_m(Is, vw[i], vu[i], Ivn, Ivl);\n"
         "                pAn[i] = cross(vw[i], Ivn) + cross(vu[i], Ivl);\n"
         "                pAl[i] = cross(vw[i], Ivl);\n"
         "            }\n"
         "            for (int ii = int(nl) - 1; ii >= 0; ii--) {\n"
         "                uint i = uint(ii); uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "                float3 pn = pAn[i], pl = pAl[i];\n"
         "                if (jt <= 5u) {\n"
         "                    float uloc[6];\n"
         "                    for (uint r = 0u; r < 6u; r++) { uloc[r] = IA[i*21u + SYM6_IDX[r][jt]]; Uv[i*6u+r] = uloc[r]; }\n"
         "                    float dv = uloc[jt] + M.arm[i];\n"
         "                    if (!isfinite(dv)) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "                    if (!(dv > 1.0e-12f)) { atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed); return; }\n"
         "                    float inv_d = 1.0f / dv;\n"
         "                    inv_piv[i] = inv_d;\n"
         "                    float pj = (jt==0u)?pn.x:((jt==1u)?pn.y:((jt==2u)?pn.z:((jt==3u)?pl.x:((jt==4u)?pl.y:pl.z))));\n"
         "                    float uv = tau_in[d] - M.damp[i]*qd_cur[d] - pj;\n"
         "                    u_val[i] = uv;\n"
         "                    if (p >= 0) {\n"
         "                        float Ia[21], io[21], Rr[9]; float3 pr;\n"
         "                        link_rel_pose_cs(M, i, q_cur[d], cq[i], sq[i], float3(0.0f), float3(0.0f), Rr, pr);\n"
         "                        uint idx = 0u;\n"
         "                        for (uint r = 0u; r < 6u; r++) for (uint c = r; c < 6u; c++) { Ia[idx] = IA[i*21u+idx] - uloc[r]*uloc[c]*inv_d; idx++; }\n"
         "                        float3 Iacn, Iacl, np, lp;\n"
         "                        sym6_mul_m(Ia, auxw[i], auxu[i], Iacn, Iacl);\n"
         "                        float ud = uv * inv_d;\n"
         "                        xform_sym6_out(Rr, pr, Ia, io);\n"
         "                        for (uint k = 0u; k < 21u; k++) IA[uint(p)*21u+k] += io[k];\n"
         "                        xform_force_m(Rr, pr, pn + Iacn + float3(uloc[0],uloc[1],uloc[2])*ud,\n"
         "                                      pl + Iacl + float3(uloc[3],uloc[4],uloc[5])*ud, np, lp);\n"
         "                        pAn[p] += np; pAl[p] += lp;\n"
         "                    }\n"
         "                } else if (jt == 6u && p >= 0) {\n"
         "                    float IA_loc[21], io[21], Rr[9]; float3 pr, Iacn, Iacl, np, lp;\n"
         "                    link_rel_pose_cs(M, i, 0.0f, 1.0f, 0.0f, float3(0.0f), float3(0.0f), Rr, pr);\n"
         "                    for (uint k = 0u; k < 21u; k++) IA_loc[k] = IA[i*21u+k];\n"
         "                    sym6_mul_m(IA_loc, auxw[i], auxu[i], Iacn, Iacl);\n"
         "                    xform_sym6_out(Rr, pr, IA_loc, io);\n"
         "                    for (uint k = 0u; k < 21u; k++) IA[uint(p)*21u+k] += io[k];\n"
         "                    xform_force_m(Rr, pr, pn + Iacn, pl + Iacl, np, lp);\n"
         "                    pAn[p] += np; pAl[p] += lp;\n"
         "                }\n"
         "            }\n"
         "            for (uint i = 0u; i < nl; i++) {\n"
         "                uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "                float qi = (jt <= 5u) ? q_cur[d] : 0.0f;\n"
         "                float3 qa = (jt == 7u) ? float3(q_cur[d],q_cur[d+1],q_cur[d+2]) : float3(0.0f);\n"
         "                float3 qp = (jt == 7u) ? float3(q_cur[d+3],q_cur[d+4],q_cur[d+5]) : float3(0.0f);\n"
         "                float Rr[9]; float3 pr, apw, apu;\n"
         "                link_rel_pose_cs(M, i, qi, cq[i], sq[i], qa, qp, Rr, pr);\n"
         "                if (p < 0) xform_motion_m(Rr, pr, float3(0.0f), a0u, apw, apu);\n"
         "                else { xform_motion_m(Rr, pr, vw[p], vu[p], apw, apu); apw += auxw[i]; apu += auxu[i]; }\n"
         "                if (jt <= 5u) {\n"
         "                    float du = Uv[i*6u]*apw.x+Uv[i*6u+1u]*apw.y+Uv[i*6u+2u]*apw.z+Uv[i*6u+3u]*apu.x+Uv[i*6u+4u]*apu.y+Uv[i*6u+5u]*apu.z;\n"
         "                    float qdd_i = (u_val[i] - du) * inv_piv[i];\n"
         "                    float qdn = qd_cur[d] + P.dt * qdd_i;\n"
         "                    if (!isfinite(qdn)) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "                    qd_cur[d] = qdn;\n"
         "                    if (jt==0u) apw.x+=qdd_i; else if(jt==1u) apw.y+=qdd_i; else if(jt==2u) apw.z+=qdd_i;\n"
         "                    else if(jt==3u) apu.x+=qdd_i; else if(jt==4u) apu.y+=qdd_i; else apu.z+=qdd_i;\n"
         "                } else if (jt == 7u) {\n"
         "                    float IA_loc[21], IA_reg[21];\n"
         "                    for (uint k=0u;k<21u;k++) { IA_loc[k]=IA[i*21u+k]; IA_reg[k]=IA_loc[k]; }\n"
         "                    IA_reg[0]+=M.arm[i]; IA_reg[6]+=M.arm[i]; IA_reg[11]+=M.arm[i];\n"
         "                    IA_reg[15]+=M.arm[i]; IA_reg[18]+=M.arm[i]; IA_reg[20]+=M.arm[i];\n"
         "                    float3 IAapn, IAapl; sym6_mul_m(IA_loc, apw, apu, IAapn, IAapl);\n"
         "                    float rhs6[6] = {\n"
         "                        tau_in[d+0]-M.damp[i]*qd_cur[d+0]-pAn[i].x-IAapn.x,\n"
         "                        tau_in[d+1]-M.damp[i]*qd_cur[d+1]-pAn[i].y-IAapn.y,\n"
         "                        tau_in[d+2]-M.damp[i]*qd_cur[d+2]-pAn[i].z-IAapn.z,\n"
         "                        tau_in[d+3]-M.damp[i]*qd_cur[d+3]-pAl[i].x-IAapl.x,\n"
         "                        tau_in[d+4]-M.damp[i]*qd_cur[d+4]-pAl[i].y-IAapl.y,\n"
         "                        tau_in[d+5]-M.damp[i]*qd_cur[d+5]-pAl[i].z-IAapl.z\n"
         "                    };\n"
         "                    float qdd_f[6];\n"
         "                    if (!chol6_solve_m(IA_reg, rhs6, qdd_f)) { atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed); return; }\n"
         "                    for (uint k = 0u; k < 6u; k++) {\n"
         "                        float qdn = qd_cur[d+int(k)] + P.dt * qdd_f[k];\n"
         "                        if (!isfinite(qdn)) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "                        qd_cur[d+int(k)] = qdn;\n"
         "                    }\n"
         "                    apw += float3(qdd_f[0],qdd_f[1],qdd_f[2]); apu += float3(qdd_f[3],qdd_f[4],qdd_f[5]);\n"
         "                }\n"
         "                vw[i] = apw; vu[i] = apu;\n"
         "            }\n"
         "        } else {\n"
         "            // Active contacts: SINGLE fused RNEA(0) + CRBA + In-Place AoSoA-32 Cholesky!\n"
         "            for (uint i = 0u; i < nl; i++) {\n"
         "                uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "                float qi = (jt <= 5u) ? q_cur[d] : 0.0f;\n"
         "                float3 qa = (jt == 7u) ? float3(q_cur[d],q_cur[d+1],q_cur[d+2]) : float3(0.0f);\n"
         "                float3 qp = (jt == 7u) ? float3(q_cur[d+3],q_cur[d+4],q_cur[d+5]) : float3(0.0f);\n"
         "                float Rr[9]; float3 pr, law, lau;\n"
         "                link_rel_pose_cs(M, i, qi, cq[i], sq[i], qa, qp, Rr, pr);\n"
         "                if (p < 0) xform_motion_m(Rr, pr, float3(0.0f), a0u, law, lau);\n"
         "                else {\n"
         "                    xform_motion_m(Rr, pr, auxw[p], auxu[p], law, lau);\n"
         "                    law += auxw[i]; lau += auxu[i];\n"
         "                }\n"
         "                auxw[i] = law; auxu[i] = lau;\n"
         "                float Is[21]; for (uint k = 0u; k < 21u; k++) Is[k] = M.I_sym[i*21u+k];\n"
         "                float3 Ian, Ial, Ivn, Ivl;\n"
         "                sym6_mul_m(Is, law, lau, Ian, Ial);\n"
         "                sym6_mul_m(Is, vw[i], vu[i], Ivn, Ivl);\n"
         "                pAn[i] = Ian + cross(vw[i], Ivn) + cross(vu[i], Ivl);\n"
         "                pAl[i] = Ial + cross(vw[i], Ivl);\n"
         "            }\n"
         "            float tmp_v[32];\n"
         "            for (int ii = int(nl) - 1; ii >= 0; ii--) {\n"
         "                uint i = uint(ii); uint jt = M.joint[i]; int d = M.dof_off[i]; int p = M.parent[i];\n"
         "                float3 fn = pAn[i], fl = pAl[i];\n"
         "                if (jt <= 5u) {\n"
         "                    float fj = (jt==0u)?fn.x:((jt==1u)?fn.y:((jt==2u)?fn.z:((jt==3u)?fl.x:((jt==4u)?fl.y:fl.z))));\n"
         "                    tmp_v[d] = tau_in[d] - (fj + M.damp[i]*qd_cur[d]);\n"
         "                } else if (jt == 7u) {\n"
         "                    tmp_v[d+0]=tau_in[d+0]-(fn.x+M.damp[i]*qd_cur[d+0]); tmp_v[d+1]=tau_in[d+1]-(fn.y+M.damp[i]*qd_cur[d+1]);\n"
         "                    tmp_v[d+2]=tau_in[d+2]-(fn.z+M.damp[i]*qd_cur[d+2]); tmp_v[d+3]=tau_in[d+3]-(fl.x+M.damp[i]*qd_cur[d+3]);\n"
         "                    tmp_v[d+4]=tau_in[d+4]-(fl.y+M.damp[i]*qd_cur[d+4]); tmp_v[d+5]=tau_in[d+5]-(fl.z+M.damp[i]*qd_cur[d+5]);\n"
         "                }\n"
         "                if (p >= 0) {\n"
         "                    float qi = (jt <= 5u) ? q_cur[d] : 0.0f;\n"
         "                    float3 qa = (jt == 7u) ? float3(q_cur[d],q_cur[d+1],q_cur[d+2]) : float3(0.0f);\n"
         "                    float3 qp = (jt == 7u) ? float3(q_cur[d+3],q_cur[d+4],q_cur[d+5]) : float3(0.0f);\n"
         "                    float Rr[9], ic[21], io[21]; float3 pr, np, lp;\n"
         "                    link_rel_pose_cs(M, i, qi, cq[i], sq[i], qa, qp, Rr, pr);\n"
         "                    xform_force_m(Rr, pr, fn, fl, np, lp);\n"
         "                    pAn[p] += np; pAl[p] += lp;\n"
         "                    for (uint k = 0u; k < 21u; k++) ic[k] = IA[i*21u+k];\n"
         "                    xform_sym6_out(Rr, pr, ic, io);\n"
         "                    for (uint k = 0u; k < 21u; k++) IA[uint(p)*21u+k] += io[k];\n"
         "                }\n"
         "            }\n"
         "            const uint nc3 = n_act * 3u;\n"
         "            for (uint k = 0u; k < nd * nd; k++) ws_M[k * 32u] = 0.0f;\n"
         "            for (uint i = 0u; i < nl; i++) {\n"
         "                uint jt = M.joint[i]; int di = M.dof_off[i];\n"
         "                if (jt <= 5u) {\n"
         "                    float F[6]; for (uint r = 0u; r < 6u; r++) F[r] = IA[i*21u + SYM6_IDX[r][jt]];\n"
         "                    ws_M[(uint(di)*nd + uint(di)) * 32u] = F[jt] + M.arm[i];\n"
         "                    float3 fn = float3(F[0],F[1],F[2]), fl = float3(F[3],F[4],F[5]);\n"
         "                    int j = int(i);\n"
         "                    while (M.parent[j] >= 0) {\n"
         "                        uint ju = uint(j); uint jtj = M.joint[ju]; int dj = M.dof_off[ju];\n"
         "                        float qj = (jtj <= 5u) ? q_cur[dj] : 0.0f;\n"
         "                        float3 qa = (jtj == 7u) ? float3(q_cur[dj],q_cur[dj+1],q_cur[dj+2]) : float3(0.0f);\n"
         "                        float3 qp = (jtj == 7u) ? float3(q_cur[dj+3],q_cur[dj+4],q_cur[dj+5]) : float3(0.0f);\n"
         "                        float Rj[9]; float3 pj, np, lp;\n"
         "                        link_rel_pose_cs(M, ju, qj, cq[ju], sq[ju], qa, qp, Rj, pj);\n"
         "                        xform_force_m(Rj, pj, fn, fl, np, lp); fn = np; fl = lp;\n"
         "                        j = M.parent[ju]; jtj = M.joint[j]; dj = M.dof_off[j];\n"
         "                        if (jtj <= 5u) {\n"
         "                            float val = (jtj==0u)?fn.x:((jtj==1u)?fn.y:((jtj==2u)?fn.z:((jtj==3u)?fl.x:((jtj==4u)?fl.y:fl.z))));\n"
         "                            ws_M[(uint(di)*nd + uint(dj)) * 32u] = val;\n"
         "                            ws_M[(uint(dj)*nd + uint(di)) * 32u] = val;\n"
         "                        } else if (jtj == 7u) {\n"
         "                            float fv[6] = {fn.x,fn.y,fn.z,fl.x,fl.y,fl.z};\n"
         "                            for (uint k = 0u; k < 6u; k++) {\n"
         "                                ws_M[(uint(di)*nd + uint(dj) + k) * 32u] = fv[k];\n"
         "                                ws_M[((uint(dj) + k)*nd + uint(di)) * 32u] = fv[k];\n"
         "                            }\n"
         "                        }\n"
         "                    }\n"
         "                } else if (jt == 7u) {\n"
         "                    for (uint r = 0u; r < 6u; r++)\n"
         "                        for (uint c = 0u; c < 6u; c++)\n"
         "                            ws_M[((uint(di)+r)*nd + (uint(di)+c)) * 32u] =\n"
         "                                IA[i*21u + SYM6_IDX[r][c]] + (r==c ? M.arm[i] : 0.0f);\n"
         "                }\n"
         "            }\n"
         "            // In-place AoSoA-32 Cholesky (store 1/L_ii on diagonal!)\n"
         "            for (uint i = 0u; i < nd; i++) {\n"
         "                for (uint j = 0u; j < i; j++) {\n"
         "                    float s = ws_M[(i*nd + j) * 32u];\n"
         "                    for (uint k = 0u; k < j; k++)\n"
         "                        s -= ws_M[(i*nd + k) * 32u] * ws_M[(j*nd + k) * 32u];\n"
         "                    ws_M[(i*nd + j) * 32u] = s * ws_M[(j*nd + j) * 32u];\n"
         "                }\n"
         "                float diag = ws_M[(i*nd + i) * 32u];\n"
         "                for (uint k = 0u; k < i; k++) {\n"
         "                    float v = ws_M[(i*nd + k) * 32u]; diag -= v * v;\n"
         "                }\n"
         "                if (!(diag > 1.0e-12f) || !isfinite(diag)) {\n"
         "                    atomic_fetch_or_explicit(err_flag, 2u, memory_order_relaxed); return;\n"
         "                }\n"
         "                ws_M[(i*nd + i) * 32u] = 1.0f / sqrt(diag);\n"
         "            }\n"
         "            // Unconstrained qdd = L^{-T} L^{-1} (tau - bias) -> qd_star\n"
         "            for (uint i = 0u; i < nd; i++) {\n"
         "                float s = tmp_v[i];\n"
         "                for (uint k = 0u; k < i; k++) s -= ws_M[(i*nd + k) * 32u] * tmp_v[k];\n"
         "                tmp_v[i] = s * ws_M[(i*nd + i) * 32u];\n"
         "            }\n"
         "            for (int ii = int(nd) - 1; ii >= 0; ii--) {\n"
         "                uint i = uint(ii); float s = tmp_v[i];\n"
         "                for (uint k = i + 1u; k < nd; k++) s -= ws_M[(k*nd + i) * 32u] * tmp_v[k];\n"
         "                tmp_v[i] = s * ws_M[(i*nd + i) * 32u];\n"
         "                float qds = qd_cur[i] + P.dt * tmp_v[i];\n"
         "                if (!isfinite(qds)) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "                qd_star[i] = qds;\n"
         "            }\n"
         "            // Solve L * Y[r]^T = Jc[r]^T + free velocity rhs\n"
         "            float rhs_c[24];\n"
         "            for (uint r = 0u; r < nc3; r++) {\n"
         "                float vf = 0.0f;\n"
         "                for (uint i = 0u; i < nd; i++) {\n"
         "                    float jv = ws_Jc[(r*nd + i) * 32u];\n"
         "                    vf += jv * qd_star[i];\n"
         "                    float s = jv;\n"
         "                    for (uint k = 0u; k < i; k++)\n"
         "                        s -= ws_M[(i*nd + k) * 32u] * ws_Y[(r*nd + k) * 32u];\n"
         "                    ws_Y[(r*nd + i) * 32u] = s * ws_M[(i*nd + i) * 32u];\n"
         "                }\n"
         "                if ((r % 3u) == 0u) {\n"
         "                    uint a = r / 3u; uint sp_i = uint((act_idx_pk >> (a * 4u)) & 15ull);\n"
         "                    float vp = 0.0f;\n"
         "                    for (uint d = 0u; d < nd; d++) vp += ws_Jc[(r*nd + d) * 32u] * qd_cur[d];\n"
         "                    float bias_c = 0.0f;\n"
         "                    if (act_phi[a] < 0.0f && P.erp > 0.0f) bias_c += (P.erp / P.dt) * act_phi[a];\n"
         "                    if (vp < -P.rest_thresh && P.sp_rest[sp_i] > 0.0f) bias_c += P.sp_rest[sp_i] * vp;\n"
         "                    vf += bias_c;\n"
         "                }\n"
         "                rhs_c[r] = vf; lam_cur[r] = 0.0f;\n"
         "            }\n"
         "            // Delassus W = Y * Y^T + cfm * I\n"
         "            for (uint r = 0u; r < nc3; r++) {\n"
         "                for (uint c = 0u; c <= r; c++) {\n"
         "                    float s = (r == c) ? P.cfm : 0.0f;\n"
         "                    for (uint d = 0u; d < nd; d++)\n"
         "                        s += ws_Y[(r*nd + d) * 32u] * ws_Y[(c*nd + d) * 32u];\n"
         "                    ws_W[(r*nc3 + c) * 32u] = s;\n"
         "                    ws_W[(c*nc3 + r) * 32u] = s;\n"
         "                }\n"
         "            }\n"
         "            // PGS Coulomb friction-cone LCP solver (zero barriers!)\n"
         "            for (uint it = 0u; it < P.pgs_iters; it++) {\n"
         "                for (uint a = 0u; a < n_act; a++) {\n"
         "                    uint r0 = a * 3u;\n"
         "                    float dn = ws_W[(r0*nc3 + r0) * 32u];\n"
         "                    if (dn > 1.0e-12f) {\n"
         "                        float res = rhs_c[r0];\n"
         "                        for (uint j = 0u; j < nc3; j++) res += ws_W[(r0*nc3 + j) * 32u] * lam_cur[j];\n"
         "                        lam_cur[r0] = max(0.0f, lam_cur[r0] - res / dn);\n"
         "                    }\n"
         "                    float lim = act_mu[a] * lam_cur[r0];\n"
         "                    if (lim <= 0.0f) { lam_cur[r0+1u] = 0.0f; lam_cur[r0+2u] = 0.0f; }\n"
         "                    else {\n"
         "                        uint r1 = r0 + 1u, r2 = r0 + 2u;\n"
         "                        float d1 = ws_W[(r1*nc3 + r1) * 32u];\n"
         "                        if (d1 > 1.0e-12f) {\n"
         "                            float res1 = rhs_c[r1];\n"
         "                            for (uint j = 0u; j < nc3; j++) res1 += ws_W[(r1*nc3 + j) * 32u] * lam_cur[j];\n"
         "                            lam_cur[r1] -= res1 / d1;\n"
         "                        }\n"
         "                        float d2 = ws_W[(r2*nc3 + r2) * 32u];\n"
         "                        if (d2 > 1.0e-12f) {\n"
         "                            float res2 = rhs_c[r2];\n"
         "                            for (uint j = 0u; j < nc3; j++) res2 += ws_W[(r2*nc3 + j) * 32u] * lam_cur[j];\n"
         "                            lam_cur[r2] -= res2 / d2;\n"
         "                        }\n"
         "                        float mag = sqrt(lam_cur[r1]*lam_cur[r1] + lam_cur[r2]*lam_cur[r2]);\n"
         "                        if (mag > lim) { float sc = lim / mag; lam_cur[r1] *= sc; lam_cur[r2] *= sc; }\n"
         "                    }\n"
         "                }\n"
         "            }\n"
         "            // Apply generalized impulse dqd = L^{-T} L^{-1} (Jc^T * lam)\n"
         "            for (uint d = 0u; d < nd; d++) {\n"
         "                float s = 0.0f;\n"
         "                for (uint r = 0u; r < nc3; r++) s += ws_Jc[(r*nd + d) * 32u] * lam_cur[r];\n"
         "                tmp_v[d] = s;\n"
         "            }\n"
         "            for (uint i = 0u; i < nd; i++) {\n"
         "                float s = tmp_v[i];\n"
         "                for (uint k = 0u; k < i; k++) s -= ws_M[(i*nd + k) * 32u] * tmp_v[k];\n"
         "                tmp_v[i] = s * ws_M[(i*nd + i) * 32u];\n"
         "            }\n"
         "            for (int ii = int(nd) - 1; ii >= 0; ii--) {\n"
         "                uint i = uint(ii); float s = tmp_v[i];\n"
         "                for (uint k = i + 1u; k < nd; k++) s -= ws_M[(k*nd + i) * 32u] * tmp_v[k];\n"
         "                tmp_v[i] = s * ws_M[(i*nd + i) * 32u];\n"
         "                qd_cur[i] = qd_star[i] + tmp_v[i];\n"
         "                if (!isfinite(qd_cur[i])) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "            }\n"
         "        }\n"
         "\n"
         "        // 3. Semi-implicit Euler position integration\n"
         "        for (uint i = 0u; i < nl; i++) {\n"
         "            uint jt = M.joint[i]; int d = M.dof_off[i];\n"
         "            if (jt <= 5u) q_cur[d] += P.dt * qd_cur[d];\n"
         "            else if (jt == 7u) {\n"
         "                float RJ[9], dR[9], Rn[9];\n"
         "                so3_exp_m(float3(q_cur[d],q_cur[d+1],q_cur[d+2]), RJ);\n"
         "                so3_exp_m(float3(P.dt*qd_cur[d],P.dt*qd_cur[d+1],P.dt*qd_cur[d+2]), dR);\n"
         "                m3_mul(RJ, dR, Rn);\n"
         "                float3 rn = so3_log_m(Rn);\n"
         "                float3 vw_n = m3_mul_v(RJ, float3(qd_cur[d+3],qd_cur[d+4],qd_cur[d+5]));\n"
         "                q_cur[d]=rn.x; q_cur[d+1]=rn.y; q_cur[d+2]=rn.z;\n"
         "                q_cur[d+3]+=P.dt*vw_n.x; q_cur[d+4]+=P.dt*vw_n.y; q_cur[d+5]+=P.dt*vw_n.z;\n"
         "            }\n"
         "        }\n"
         "        for (uint d = 0u; d < nd; d++) {\n"
         "            if (!isfinite(q_cur[d])) { atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed); return; }\n"
         "        }\n"
         "        if (step + 1u == P.n_steps) {\n"
         "            last_n_act = n_act;\n"
         "            if (P.has_lam != 0u && ns > 0u) {\n"
         "                for (uint k = 0u; k < ns3; k++) lam_out_all[ulong(b)*ns3 + k] = 0.0f;\n"
         "                for (uint a = 0u; a < n_act; a++) {\n"
         "                    uint s = uint((act_idx_pk >> (a * 4u)) & 15ull);\n"
         "                    lam_out_all[ulong(b)*ns3 + s*3u+0u] = lam_cur[a*3u+0u];\n"
         "                    lam_out_all[ulong(b)*ns3 + s*3u+1u] = lam_cur[a*3u+1u];\n"
         "                    lam_out_all[ulong(b)*ns3 + s*3u+2u] = lam_cur[a*3u+2u];\n"
         "                }\n"
         "            }\n"
         "        }\n"
         "    }\n"
         "    for (uint d = 0u; d < nd; d++) {\n"
         "        q_out_all[ulong(b)*nd + d] = q_cur[d];\n"
         "        qd_out_all[ulong(b)*nd + d] = qd_cur[d];\n"
         "    }\n"
         "    if (P.has_act != 0u) act_out_all[b] = last_n_act;\n"
         "}\n"
         "\n"
         "// ---------------------------------------------------------------------------\n"
         "// Register-Resident Hardware simdgroup_float8x8 Riccati iLQR (nx<=24, nu<=8)\n"
         "// ---------------------------------------------------------------------------\n"
         "\n"
         "template<uint NX, bool STAGE_VXX>\n"
         "static inline void ilqr_sgm_core(\n"
         "    const device float *a_all, const device float *b_all,\n"
         "    const device float *d_all, const device float *q_diag,\n"
         "    const device float *r_diag, const device float *qf_diag,\n"
         "    const device float *x0_all, const device float *xref_all,\n"
         "    const device float *u_init_all, const device float *u_min,\n"
         "    const device float *u_max, device float *x_out_all,\n"
         "    device float *u_out_all, device float *cost_out_all,\n"
         "    device uint *conv_out_all, device float *k_ws_all,\n"
         "    device atomic_uint *err_flag, constant GpuRobIlqrP &P,\n"
         "    uint tgid, uint sg_tid,\n"
         "    threadgroup float *s_A, threadgroup float *s_Fx,\n"
         "    threadgroup float *s_Vxx, threadgroup float *s_B,\n"
         "    threadgroup float *s_Qux, threadgroup float *s_Kt,\n"
         "    threadgroup float *s_Quu, threadgroup float *s_Lu,\n"
         "    threadgroup float *s_vec) {\n"
         "\n"
         "    if (tgid >= P.b_count) return;\n"
         "    constexpr uint T8 = NX / 8u;\n"
         "    const uint b = P.b_start + tgid;\n"
         "    const uint nx = P.n_x;\n"
         "    const uint nu = P.n_u;\n"
         "    const uint T = P.horizon;\n"
         "    const uint h_nx = nx >> 1;\n"
         "\n"
         "    threadgroup float *s_d    = s_vec + 0u * NX;\n"
         "    threadgroup float *s_Q    = s_vec + 1u * NX;\n"
         "    threadgroup float *s_Qf   = s_vec + 2u * NX;\n"
         "    threadgroup float *s_Vx   = s_vec + 3u * NX;\n"
         "    threadgroup float *s_Qx   = s_vec + 4u * NX;\n"
         "    threadgroup float *s_xcur = s_vec + 5u * NX;\n"
         "    threadgroup float *s_xnew = s_vec + 6u * NX;\n"
         "    threadgroup float *s_R    = s_vec + 7u * NX;\n"
         "    threadgroup float *s_umin = s_R + 8u;\n"
         "    threadgroup float *s_umax = s_R + 16u;\n"
         "    threadgroup float *s_Qu   = s_R + 24u;\n"
         "    threadgroup float *s_kt   = s_R + 32u;\n"
         "    threadgroup float *s_ucur = s_R + 40u;\n"
         "    threadgroup float *s_qkt  = s_R + 48u;\n"
         "\n"
         "    const device float *Ab = a_all + ulong(b) * nx * nx;\n"
         "    const device float *Bb = b_all + ulong(b) * nx * nu;\n"
         "    const device float *db = d_all + ulong(b) * nx;\n"
         "    const device float *x0b = x0_all + ulong(b) * nx;\n"
         "    const device float *xrb = xref_all + ulong(b) * (T + 1u) * nx;\n"
         "    const device float *uib = u_init_all + ulong(b) * T * nu;\n"
         "    device float *xob = x_out_all + ulong(b) * (T + 1u) * nx;\n"
         "    device float *uob = u_out_all + ulong(b) * T * nu;\n"
         "\n"
         "    const ulong ws_stride = ulong(2u * T * nu + T * nu * nx + (T + 1u) * nx);\n"
         "    device float *k_seq = k_ws_all + ulong(tgid) * ws_stride;\n"
         "    device float *K_seq = k_seq + ulong(T) * nu;\n"
         "    device float *x_try = K_seq + ulong(T) * nu * nx;\n"
         "    device float *u_try = x_try + ulong(T + 1u) * nx;\n"
         "\n"
         "    for (uint k = sg_tid; k < NX * NX; k += 32u) { s_A[k] = 0.0f; s_Fx[k] = 0.0f; }\n"
         "    for (uint k = sg_tid; k < NX * 8u; k += 32u) { s_B[k] = 0.0f; s_Qux[k] = 0.0f; s_Kt[k] = 0.0f; }\n"
         "    for (uint k = sg_tid; k < 64u; k += 32u) s_Quu[k] = 0.0f;\n"
         "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "    uint my_eb = 0u;\n"
         "    for (uint k = sg_tid; k < nx * nx; k += 32u) {\n"
         "        float v = Ab[k];\n"
         "        if (!isfinite(v)) my_eb |= 1u; else if (fabs(v) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        uint r = k / nx, c = k % nx;\n"
         "        s_A[r * NX + c] = v;\n"
         "    }\n"
         "    for (uint k = sg_tid; k < nx * nu; k += 32u) {\n"
         "        float v = Bb[k];\n"
         "        if (!isfinite(v)) my_eb |= 1u; else if (fabs(v) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        uint r = k / nu, m = k % nu;\n"
         "        s_B[r * 8u + m] = v;\n"
         "    }\n"
         "    if (sg_tid < NX) { s_d[sg_tid]=0.0f; s_Q[sg_tid]=0.0f; s_Qf[sg_tid]=0.0f; s_xcur[sg_tid]=0.0f; }\n"
         "    if (sg_tid < nx) {\n"
         "        float qv = q_diag[sg_tid], qfv = qf_diag[sg_tid];\n"
         "        float dv = (P.has_d != 0u) ? db[sg_tid] : 0.0f;\n"
         "        float x0v = x0b[sg_tid];\n"
         "        if (!isfinite(qv) || !isfinite(qfv) || !isfinite(dv) || !isfinite(x0v)) my_eb |= 1u;\n"
         "        else if (qv < 0.0f || qv > 1.0e6f || qfv < 0.0f || qfv > 1.0e6f ||\n"
         "                 fabs(dv) > MAX_STATE_VAL || fabs(x0v) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        s_Q[sg_tid] = qv; s_Qf[sg_tid] = qfv; s_d[sg_tid] = dv;\n"
         "        s_xcur[sg_tid] = x0v; xob[sg_tid] = x0v;\n"
         "    }\n"
         "    if (sg_tid < 8u) { s_R[sg_tid]=0.0f; s_umin[sg_tid]=-1.0e30f; s_umax[sg_tid]=1.0e30f; s_ucur[sg_tid]=0.0f; s_qkt[sg_tid]=0.0f; }\n"
         "    if (sg_tid < nu) {\n"
         "        float rv = r_diag[sg_tid];\n"
         "        if (!isfinite(rv)) my_eb |= 1u;\n"
         "        else if (rv < 1.0e-9f || rv > 1.0e6f) my_eb |= 2u;\n"
         "        s_R[sg_tid] = rv;\n"
         "        if (P.has_box != 0u) {\n"
         "            float lo = u_min[sg_tid], hi = u_max[sg_tid];\n"
         "            if (!isfinite(lo) || !isfinite(hi)) my_eb |= 1u;\n"
         "            else if (lo > hi || fabs(lo) > MAX_STATE_VAL || fabs(hi) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "            s_umin[sg_tid] = lo; s_umax[sg_tid] = hi;\n"
         "        }\n"
         "    }\n"
         "    float r_for_min = (sg_tid < nu) ? s_R[sg_tid] : 1.0e30f;\n"
         "    float r_for_max = (sg_tid < nu) ? s_R[sg_tid] : 0.0f;\n"
         "    float rmin = simd_min(r_for_min), rmax = simd_max(r_for_max);\n"
         "    if (rmin > 0.0f && (rmax / rmin) > 1.0e8f) my_eb |= 2u;\n"
         "    for (uint k = sg_tid; k < T * nu; k += 32u) {\n"
         "        float v = uib[k];\n"
         "        if (!isfinite(v)) my_eb |= 1u; else if (fabs(v) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "    }\n"
         "    if (P.has_xref != 0u) {\n"
         "        for (uint k = sg_tid; k < (T + 1u) * nx; k += 32u) {\n"
         "            float v = xrb[k];\n"
         "            if (!isfinite(v)) my_eb |= 1u; else if (fabs(v) > MAX_STATE_VAL) my_eb |= 2u;\n"
         "        }\n"
         "    }\n"
         "    const uint init_eb = simd_or(my_eb);\n"
         "    if (init_eb != 0u) {\n"
         "        if (sg_tid == 0u) atomic_fetch_or_explicit(err_flag, init_eb, memory_order_relaxed);\n"
         "        return;\n"
         "    }\n"
         "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "    // Load permanent simdgroup_float8x8 matrices (when STAGE_VXX==false, keep B/Bt/Q/Qf in registers!)\n"
         "    simdgroup_float8x8 mRdiag;\n"
         "    if (sg_tid < nu) s_Quu[sg_tid * 8u + sg_tid] = s_R[sg_tid];\n"
         "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "    simdgroup_load(mRdiag, s_Quu, 8u);\n"
         "    simdgroup_float8x8 mB[STAGE_VXX ? 1u : T8], mBt[STAGE_VXX ? 1u : T8];\n"
         "    simdgroup_float8x8 mQdiag[STAGE_VXX ? 1u : T8], mQfdiag[STAGE_VXX ? 1u : T8];\n"
         "    if (!STAGE_VXX) {\n"
         "        for (uint ti = 0u; ti < T8; ti++) {\n"
         "            simdgroup_load(mB[ti], s_B + (ti * 8u) * 8u, 8u);\n"
         "            simdgroup_load(mBt[ti], s_B + (ti * 8u) * 8u, 8u, ulong2(0), true);\n"
         "        }\n"
         "        if (sg_tid < nx) s_Fx[sg_tid * NX + sg_tid] = s_Q[sg_tid];\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        for (uint ti = 0u; ti < T8; ti++) {\n"
         "            simdgroup_load(mQdiag[ti], s_Fx + (ti * 8u) * NX + (ti * 8u), NX);\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        if (sg_tid < nx) s_Fx[sg_tid * NX + sg_tid] = s_Qf[sg_tid];\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        for (uint ti = 0u; ti < T8; ti++) {\n"
         "            simdgroup_load(mQfdiag[ti], s_Fx + (ti * 8u) * NX + (ti * 8u), NX);\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        if (sg_tid < nx) s_Fx[sg_tid * NX + sg_tid] = 0.0f;\n"
         "    }\n"
         "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "\n"
         "    // Initial rollout (double-buffered pointer swap -> 2 barriers/step!)\n"
         "    float J_cur = 0.0f;\n"
         "    threadgroup float *px = s_xcur, *pxn = s_xnew;\n"
         "    for (uint t = 0u; t < T; t++) {\n"
         "        if (sg_tid < nu) {\n"
         "            float v = uib[t * nu + sg_tid];\n"
         "            if (P.has_box != 0u) v = clamp(v, s_umin[sg_tid], s_umax[sg_tid]);\n"
         "            s_ucur[sg_tid] = v; uob[t * nu + sg_tid] = v;\n"
         "        }\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "        float c_x = 0.0f, c_u = 0.0f;\n"
         "        if (sg_tid < nx) {\n"
         "            float xr = (P.has_xref != 0u) ? xrb[t * nx + sg_tid] : 0.0f;\n"
         "            float e = px[sg_tid] - xr;\n"
         "            c_x = 0.5f * s_Q[sg_tid] * e * e;\n"
         "            float val = s_d[sg_tid];\n"
         "            for (uint j = 0u; j < nx; j++) val += s_A[sg_tid * NX + j] * px[j];\n"
         "            for (uint m = 0u; m < nu; m++) val += s_B[sg_tid * 8u + m] * s_ucur[m];\n"
         "            if (P.is_nl != 0u) {\n"
         "                uint p = (nx > 1u) ? ((sg_tid + h_nx) % nx) : 0u;\n"
         "                val += P.g_nl * sin(px[p]) + P.c_nl * tanh(px[sg_tid]);\n"
         "            }\n"
         "            pxn[sg_tid] = val; xob[(t + 1u) * nx + sg_tid] = val;\n"
         "        }\n"
         "        if (sg_tid < nu) c_u = 0.5f * s_R[sg_tid] * s_ucur[sg_tid] * s_ucur[sg_tid];\n"
         "        J_cur += simd_sum(c_x + c_u);\n"
         "        threadgroup float *tp = px; px = pxn; pxn = tp;\n"
         "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "    }\n"
         "    float c_T = 0.0f;\n"
         "    if (sg_tid < nx) {\n"
         "        float xr = (P.has_xref != 0u) ? xrb[T * nx + sg_tid] : 0.0f;\n"
         "        float e = px[sg_tid] - xr;\n"
         "        c_T = 0.5f * s_Qf[sg_tid] * e * e;\n"
         "    }\n"
         "    J_cur += simd_sum(c_T);\n"
         "    if (!isfinite(J_cur)) {\n"
         "        if (sg_tid == 0u) atomic_fetch_or_explicit(err_flag, 1u, memory_order_relaxed);\n"
         "        return;\n"
         "    }\n"
         "    simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
         "\n"
         "    float reg = P.reg_init;\n"
         "    uint converged = 0u;\n"
         "    const float alphas[6] = {1.0f, 0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f};\n"
         "    const simdgroup_float8x8 mZero = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
         "    const threadgroup float *pFx = (P.is_nl != 0u) ? s_Fx : s_A;\n"
         "\n"
         "    for (uint iter = 0u; iter < P.max_iters; iter++) {\n"
         "        for (uint k = sg_tid; k < 8u * NX; k += 32u) s_Kt[k] = 0.0f;\n"
         "        bool bwd_ok = false;\n"
         "        for (uint retry = 0u; retry < 8u; retry++) {\n"
         "            simdgroup_float8x8 mVxx[T8][T8];\n"
         "            if (STAGE_VXX) {\n"
         "                for (uint k = sg_tid; k < NX * NX; k += 32u) s_Vxx[k] = 0.0f;\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                if (sg_tid < nx) s_Vxx[sg_tid * NX + sg_tid] = s_Qf[sg_tid];\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                for (uint ti = 0u; ti < T8; ti++)\n"
         "                    for (uint tj = 0u; tj < T8; tj++)\n"
         "                        simdgroup_load(mVxx[ti][tj], s_Vxx + (ti * 8u) * NX + (tj * 8u), NX);\n"
         "            } else {\n"
         "                for (uint ti = 0u; ti < T8; ti++)\n"
         "                    for (uint tj = 0u; tj < T8; tj++)\n"
         "                        mVxx[ti][tj] = (ti == tj) ? mQfdiag[ti] : mZero;\n"
         "            }\n"
         "            if (sg_tid < NX) s_Vx[sg_tid] = 0.0f;\n"
         "            if (sg_tid < nx) {\n"
         "                float xr = (P.has_xref != 0u) ? xrb[T * nx + sg_tid] : 0.0f;\n"
         "                s_Vx[sg_tid] = s_Qf[sg_tid] * (xob[T * nx + sg_tid] - xr);\n"
         "            }\n"
         "            bwd_ok = true;\n"
         "\n"
         "            for (int tt = int(T) - 1; tt >= 0; tt--) {\n"
         "                const uint t = uint(tt);\n"
         "                // 1. Stage x_t, u_t, and per-row Fx = A + nl_jac\n"
         "                if (sg_tid < nx) {\n"
         "                    float xt = xob[t * nx + sg_tid];\n"
         "                    s_xcur[sg_tid] = xt;\n"
         "                    if (P.is_nl != 0u) {\n"
         "                        uint p = (nx > 1u) ? ((sg_tid + h_nx) % nx) : 0u;\n"
         "                        float th = tanh(xt);\n"
         "                        float dc = P.c_nl * (1.0f - th * th);\n"
         "                        float dg = P.g_nl * cos(xob[t * nx + p]);\n"
         "                        for (uint c = 0u; c < nx; c++) s_Fx[sg_tid * NX + c] = s_A[sg_tid * NX + c];\n"
         "                        s_Fx[sg_tid * NX + sg_tid] += dc;\n"
         "                        s_Fx[sg_tid * NX + p] += dg;\n"
         "                    }\n"
         "                }\n"
         "                if (sg_tid < nu) s_ucur[sg_tid] = uob[t * nu + sg_tid];\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup); // Barrier 1\n"
         "\n"
         "                // 2. Qx, Qu, active-set box clamp mask, and hardware matrix Quu/Qux/Qxx\n"
         "                if (sg_tid < nx) {\n"
         "                    uint j = sg_tid;\n"
         "                    float xr = (P.has_xref != 0u) ? xrb[t * nx + j] : 0.0f;\n"
         "                    float s = s_Q[j] * (s_xcur[j] - xr);\n"
         "                    for (uint i = 0u; i < nx; i++) s += pFx[i * NX + j] * s_Vx[i];\n"
         "                    s_Qx[j] = s;\n"
         "                }\n"
         "                uint my_clamp = 0u;\n"
         "                if (sg_tid < nu) {\n"
         "                    uint m = sg_tid;\n"
         "                    float s = s_R[m] * s_ucur[m];\n"
         "                    for (uint i = 0u; i < nx; i++) s += s_B[i * 8u + m] * s_Vx[i];\n"
         "                    s_Qu[m] = s;\n"
         "                    if (P.has_box != 0u) {\n"
         "                        if ((s_ucur[m] <= s_umin[m] + 1.0e-6f && s > 0.0f) ||\n"
         "                            (s_ucur[m] >= s_umax[m] - 1.0e-6f && s < 0.0f)) {\n"
         "                            my_clamp = (1u << m);\n"
         "                        }\n"
         "                    }\n"
         "                }\n"
         "                const uint cmask = simd_or(my_clamp);\n"
         "\n"
         "                simdgroup_float8x8 mQuu = mRdiag;\n"
         "                for (uint tj = 0u; tj < T8; tj++) {\n"
         "                    simdgroup_float8x8 tux = mZero;\n"
         "                    for (uint tk = 0u; tk < T8; tk++) {\n"
         "                        simdgroup_float8x8 bt_k;\n"
         "                        if (STAGE_VXX) simdgroup_load(bt_k, s_B + (tk * 8u) * 8u, 8u, ulong2(0), true);\n"
         "                        else bt_k = mBt[tk];\n"
         "                        simdgroup_multiply_accumulate(tux, bt_k, mVxx[tk][tj], tux);\n"
         "                    }\n"
         "                    simdgroup_float8x8 b_j;\n"
         "                    if (STAGE_VXX) simdgroup_load(b_j, s_B + (tj * 8u) * 8u, 8u);\n"
         "                    else b_j = mB[tj];\n"
         "                    simdgroup_multiply_accumulate(mQuu, tux, b_j, mQuu);\n"
         "                }\n"
         "                simdgroup_store(mQuu, s_Quu, 8u);\n"
         "\n"
         "                simdgroup_float8x8 mQxx[STAGE_VXX ? 1u : T8][STAGE_VXX ? 1u : T8];\n"
         "                for (uint tj = 0u; tj < T8; tj++) {\n"
         "                    simdgroup_float8x8 mTmp[T8];\n"
         "                    for (uint ti = 0u; ti < T8; ti++) mTmp[ti] = mZero;\n"
         "                    for (uint tk = 0u; tk < T8; tk++) {\n"
         "                        simdgroup_float8x8 mFxk;\n"
         "                        simdgroup_load(mFxk, pFx + (tk * 8u) * NX + (tj * 8u), NX);\n"
         "                        for (uint ti = 0u; ti < T8; ti++) {\n"
         "                            simdgroup_multiply_accumulate(mTmp[ti], mVxx[ti][tk], mFxk, mTmp[ti]);\n"
         "                        }\n"
         "                    }\n"
         "                    simdgroup_float8x8 mQuxj = mZero;\n"
         "                    for (uint tk = 0u; tk < T8; tk++) {\n"
         "                        simdgroup_float8x8 bt_k;\n"
         "                        if (STAGE_VXX) simdgroup_load(bt_k, s_B + (tk * 8u) * 8u, 8u, ulong2(0), true);\n"
         "                        else bt_k = mBt[tk];\n"
         "                        simdgroup_multiply_accumulate(mQuxj, bt_k, mTmp[tk], mQuxj);\n"
         "                    }\n"
         "                    simdgroup_store(mQuxj, s_Qux + tj * 8u, NX);\n"
         "                    for (uint ti = 0u; ti < T8; ti++) {\n"
         "                        simdgroup_float8x8 acc = (!STAGE_VXX && ti == tj) ? mQdiag[ti] : mZero;\n"
         "                        for (uint tk = 0u; tk < T8; tk++) {\n"
         "                            simdgroup_float8x8 mFxT;\n"
         "                            simdgroup_load(mFxT, pFx + (tk * 8u) * NX + (ti * 8u), NX, ulong2(0), true);\n"
         "                            simdgroup_multiply_accumulate(acc, mFxT, mTmp[tk], acc);\n"
         "                        }\n"
         "                        if (STAGE_VXX) simdgroup_store(acc, s_Vxx + (ti * 8u) * NX + (tj * 8u), NX);\n"
         "                        else mQxx[ti][tj] = acc;\n"
         "                    }\n"
         "                }\n"
         "                if (!STAGE_VXX) {\n"
         "                    for (uint ti = 0u; ti < T8; ti++)\n"
         "                        for (uint tj = 0u; tj < T8; tj++) mVxx[ti][tj] = mQxx[ti][tj];\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup); // Barrier 2\n"
         "\n"
         "                // 3. Active-set Cholesky of Quu_eff [nu x nu] + diagonal +Q when STAGE_VXX\n"
         "                if (STAGE_VXX && sg_tid < nx) s_Vxx[sg_tid * NX + sg_tid] += s_Q[sg_tid];\n"
         "                uint chol_fail = 0u;\n"
         "                if (sg_tid == 0u) {\n"
         "                    for (uint m = 0u; m < nu; m++) {\n"
         "                        bool cm = ((cmask >> m) & 1u) != 0u;\n"
         "                        for (uint l = 0u; l < nu; l++) {\n"
         "                            bool cl = ((cmask >> l) & 1u) != 0u;\n"
         "                            s_Lu[m * 8u + l] = (cm || cl) ? ((m == l) ? 1.0f : 0.0f)\n"
         "                                                          : (s_Quu[m * 8u + l] + (m == l ? reg : 0.0f));\n"
         "                        }\n"
         "                    }\n"
         "                    for (uint i = 0u; i < nu; i++) {\n"
         "                        for (uint j = 0u; j < i; j++) {\n"
         "                            float s = s_Lu[i * 8u + j];\n"
         "                            for (uint k = 0u; k < j; k++) s -= s_Lu[i * 8u + k] * s_Lu[j * 8u + k];\n"
         "                            s_Lu[i * 8u + j] = s * s_Lu[j * 8u + j];\n"
         "                        }\n"
         "                        float diag = s_Lu[i * 8u + i];\n"
         "                        for (uint k = 0u; k < i; k++) diag -= s_Lu[i * 8u + k] * s_Lu[i * 8u + k];\n"
         "                        if (!(diag > 1.0e-12f) || !isfinite(diag)) { chol_fail = 1u; break; }\n"
         "                        s_Lu[i * 8u + i] = 1.0f / sqrt(diag);\n"
         "                        for (uint j = i + 1u; j < nu; j++) s_Lu[i * 8u + j] = 0.0f;\n"
         "                    }\n"
         "                    if (chol_fail == 0u) {\n"
         "                        float yv[8];\n"
         "                        for (uint i = 0u; i < nu; i++) {\n"
         "                            float s = ((cmask >> i) & 1u) ? 0.0f : -s_Qu[i];\n"
         "                            for (uint k = 0u; k < i; k++) s -= s_Lu[i * 8u + k] * yv[k];\n"
         "                            yv[i] = s * s_Lu[i * 8u + i];\n"
         "                        }\n"
         "                        for (int ii = int(nu) - 1; ii >= 0; ii--) {\n"
         "                            uint i = uint(ii); float s = yv[i];\n"
         "                            for (uint k = i + 1u; k < nu; k++) s -= s_Lu[k * 8u + i] * s_kt[k];\n"
         "                            s_kt[i] = s * s_Lu[i * 8u + i];\n"
         "                            k_seq[t * nu + i] = s_kt[i];\n"
         "                        }\n"
         "                    }\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup); // Barrier 3\n"
         "                if (simd_or(chol_fail) != 0u) { bwd_ok = false; break; }\n"
         "\n"
         "                // 4. Solve all nx columns of Kt in parallel\n"
         "                if (sg_tid < nx) {\n"
         "                    uint j = sg_tid;\n"
         "                    float yv[8], xv[8];\n"
         "                    for (uint i = 0u; i < nu; i++) {\n"
         "                        float s = ((cmask >> i) & 1u) ? 0.0f : -s_Qux[i * NX + j];\n"
         "                        for (uint k = 0u; k < i; k++) s -= s_Lu[i * 8u + k] * yv[k];\n"
         "                        yv[i] = s * s_Lu[i * 8u + i];\n"
         "                    }\n"
         "                    for (int ii = int(nu) - 1; ii >= 0; ii--) {\n"
         "                        uint i = uint(ii); float s = yv[i];\n"
         "                        for (uint k = i + 1u; k < nu; k++) s -= s_Lu[k * 8u + i] * xv[k];\n"
         "                        xv[i] = s * s_Lu[i * 8u + i];\n"
         "                        s_Kt[i * NX + j] = xv[i];\n"
         "                        K_seq[(t * nu + i) * nx + j] = xv[i];\n"
         "                    }\n"
         "                }\n"
         "                if (sg_tid < nu) {\n"
         "                    float s = s_Qu[sg_tid];\n"
         "                    for (uint l = 0u; l < nu; l++) s += s_Quu[sg_tid * 8u + l] * s_kt[l];\n"
         "                    s_qkt[sg_tid] = s;\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup); // Barrier 4\n"
         "\n"
         "                // 5. Register-resident Joseph update Vxx += Kt^T*(Quu*Kt + Qux) + Qux^T*Kt & Vx!\n"
         "                if (sg_tid < nx) {\n"
         "                    uint j = sg_tid;\n"
         "                    float svx = s_Qx[j];\n"
         "                    for (uint m = 0u; m < nu; m++)\n"
         "                        svx += s_Kt[m * NX + j] * s_qkt[m] + s_Qux[m * NX + j] * s_kt[m];\n"
         "                    s_Vx[j] = svx;\n"
         "                }\n"
         "                simdgroup_float8x8 mKt[T8], mQK[T8];\n"
         "                for (uint tj = 0u; tj < T8; tj++) {\n"
         "                    simdgroup_float8x8 mQuxj;\n"
         "                    simdgroup_load(mKt[tj], s_Kt + tj * 8u, NX);\n"
         "                    simdgroup_load(mQuxj, s_Qux + tj * 8u, NX);\n"
         "                    simdgroup_multiply_accumulate(mQK[tj], mQuu, mKt[tj], mQuxj);\n"
         "                }\n"
         "                for (uint ti = 0u; ti < T8; ti++) {\n"
         "                    simdgroup_float8x8 mKtT, mQuxT;\n"
         "                    simdgroup_load(mKtT, s_Kt + ti * 8u, NX, ulong2(0), true);\n"
         "                    simdgroup_load(mQuxT, s_Qux + ti * 8u, NX, ulong2(0), true);\n"
         "                    for (uint tj = 0u; tj < T8; tj++) {\n"
         "                        if (STAGE_VXX) simdgroup_load(mVxx[ti][tj], s_Vxx + (ti * 8u) * NX + (tj * 8u), NX);\n"
         "                        simdgroup_multiply_accumulate(mVxx[ti][tj], mKtT, mQK[tj], mVxx[ti][tj]);\n"
         "                        simdgroup_multiply_accumulate(mVxx[ti][tj], mQuxT, mKt[tj], mVxx[ti][tj]);\n"
         "                    }\n"
         "                }\n"
         "            }\n"
         "            if (bwd_ok) break;\n"
         "            reg = max(reg * 10.0f, max(P.reg_min, 1.0e-4f));\n"
         "            if (reg > P.reg_max) break;\n"
         "        }\n"
         "        if (!bwd_ok) break;\n"
         "        simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
         "\n"
         "        // Forward backtracking line search (2 barriers/step via 3-buffer px/pxn/s_dx!)\n"
         "        bool accepted = false;\n"
         "        float J_prev = J_cur;\n"
         "        threadgroup float *s_dx = s_Qx;\n"
         "        for (uint ai = 0u; ai < 6u; ai++) {\n"
         "            float alpha = alphas[ai];\n"
         "            px = s_xcur; pxn = s_xnew;\n"
         "            if (sg_tid < nx) { px[sg_tid] = x0b[sg_tid]; x_try[sg_tid] = x0b[sg_tid]; }\n"
         "            float J_new = 0.0f;\n"
         "            uint fin_bad = 0u;\n"
         "            for (uint t = 0u; t < T; t++) {\n"
         "                if (sg_tid < nx) s_dx[sg_tid] = px[sg_tid] - xob[t * nx + sg_tid];\n"
         "                if (t > 0u) {\n"
         "                    const device float *Kt_dev = K_seq + ulong(t) * nu * nx;\n"
         "                    for (uint k = sg_tid; k < nu * nx; k += 32u) s_Kt[k] = Kt_dev[k];\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                float cu = 0.0f;\n"
         "                if (sg_tid < nu) {\n"
         "                    uint m = sg_tid;\n"
         "                    float v = uob[t * nu + m] + alpha * k_seq[t * nu + m];\n"
         "                    if (t > 0u) {\n"
         "                        for (uint j = 0u; j < nx; j++) v += s_Kt[m * nx + j] * s_dx[j];\n"
         "                    }\n"
         "                    if (P.has_box != 0u) v = clamp(v, s_umin[m], s_umax[m]);\n"
         "                    if (!isfinite(v)) fin_bad = 1u;\n"
         "                    s_ucur[m] = v; u_try[t * nu + m] = v;\n"
         "                    cu = 0.5f * s_R[m] * v * v;\n"
         "                }\n"
         "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
         "                float cx = 0.0f;\n"
         "                if (sg_tid < nx) {\n"
         "                    float xr = (P.has_xref != 0u) ? xrb[t * nx + sg_tid] : 0.0f;\n"
         "                    float e = px[sg_tid] - xr;\n"
         "                    cx = 0.5f * s_Q[sg_tid] * e * e;\n"
         "                    float xn = s_d[sg_tid];\n"
         "                    for (uint j = 0u; j < nx; j++) xn += s_A[sg_tid * NX + j] * px[j];\n"
         "                    for (uint m = 0u; m < nu; m++) xn += s_B[sg_tid * 8u + m] * s_ucur[m];\n"
         "                    if (P.is_nl != 0u) {\n"
         "                        uint p = (nx > 1u) ? ((sg_tid + h_nx) % nx) : 0u;\n"
         "                        xn += P.g_nl * sin(px[p]) + P.c_nl * tanh(px[sg_tid]);\n"
         "                    }\n"
         "                    if (!isfinite(xn)) fin_bad = 1u;\n"
         "                    pxn[sg_tid] = xn; x_try[(t + 1u) * nx + sg_tid] = xn;\n"
         "                }\n"
         "                J_new += simd_sum(cx + cu);\n"
         "                if (simd_or(fin_bad) != 0u) break;\n"
         "                threadgroup float *tp = px; px = pxn; pxn = tp;\n"
         "            }\n"
         "            if (simd_or(fin_bad) != 0u) continue;\n"
         "            float cT = 0.0f;\n"
         "            if (sg_tid < nx) {\n"
         "                float xr = (P.has_xref != 0u) ? xrb[T * nx + sg_tid] : 0.0f;\n"
         "                float e = px[sg_tid] - xr;\n"
         "                cT = 0.5f * s_Qf[sg_tid] * e * e;\n"
         "            }\n"
         "            J_new += simd_sum(cT);\n"
         "            if (isfinite(J_new) && J_new <= J_cur) {\n"
         "                simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
         "                for (uint k = sg_tid; k < (T + 1u) * nx; k += 32u) xob[k] = x_try[k];\n"
         "                for (uint k = sg_tid; k < T * nu; k += 32u) uob[k] = u_try[k];\n"
         "                simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
         "                J_cur = J_new; accepted = true;\n"
         "                reg = max(reg * 0.25f, P.reg_min); break;\n"
         "            }\n"
         "        }\n"
         "        if (accepted) {\n"
         "            if (fabs(J_prev - J_cur) <= P.tol * (1.0f + fabs(J_cur))) { converged = 1u; break; }\n"
         "        } else {\n"
         "            reg = max(reg * 10.0f, max(P.reg_min, 1.0e-4f));\n"
         "            if (reg >= P.reg_max) break;\n"
         "        }\n"
         "    }\n"
         "    if (sg_tid == 0u) {\n"
         "        if (P.has_cost != 0u) cost_out_all[b] = J_cur;\n"
         "        conv_out_all[tgid] = converged;\n"
         "    }\n"
         "}\n"
         "\n"
         "kernel void rob_ilqr_sgm16_f32(\n"
         "    const device float *a_all [[buffer(0)]], const device float *b_all [[buffer(1)]],\n"
         "    const device float *d_all [[buffer(2)]], const device float *q_diag [[buffer(3)]],\n"
         "    const device float *r_diag [[buffer(4)]], const device float *qf_diag [[buffer(5)]],\n"
         "    const device float *x0_all [[buffer(6)]], const device float *xref_all [[buffer(7)]],\n"
         "    const device float *u_init_all [[buffer(8)]], const device float *u_min [[buffer(9)]],\n"
         "    const device float *u_max [[buffer(10)]], device float *x_out_all [[buffer(11)]],\n"
         "    device float *u_out_all [[buffer(12)]], device float *cost_out_all [[buffer(13)]],\n"
         "    device uint *conv_out_all [[buffer(14)]], device float *k_ws_all [[buffer(15)]],\n"
         "    device atomic_uint *err_flag [[buffer(16)]], constant GpuRobIlqrP &P [[buffer(17)]],\n"
         "    uint tgid [[threadgroup_position_in_grid]],\n"
         "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
         "    // 4.8 KiB TG SRAM (nx <= 16, nu <= 8), 100% register-resident Vxx!\n"
         "    threadgroup float s_A[16*16], s_Fx[16*16], s_dummy[1];\n"
         "    threadgroup float s_B[16*8], s_Qux[8*16], s_Kt[8*16];\n"
         "    threadgroup float s_Quu[8*8], s_Lu[8*8], s_vec[7*16 + 56];\n"
         "    ilqr_sgm_core<16u, false>(a_all, b_all, d_all, q_diag, r_diag, qf_diag, x0_all, xref_all,\n"
         "                              u_init_all, u_min, u_max, x_out_all, u_out_all, cost_out_all,\n"
         "                              conv_out_all, k_ws_all, err_flag, P, tgid, sg_tid,\n"
         "                              s_A, s_Fx, s_dummy, s_B, s_Qux, s_Kt, s_Quu, s_Lu, s_vec);\n"
         "}\n"
         "\n"
         "kernel void rob_ilqr_sgm24_f32(\n"
         "    const device float *a_all [[buffer(0)]], const device float *b_all [[buffer(1)]],\n"
         "    const device float *d_all [[buffer(2)]], const device float *q_diag [[buffer(3)]],\n"
         "    const device float *r_diag [[buffer(4)]], const device float *qf_diag [[buffer(5)]],\n"
         "    const device float *x0_all [[buffer(6)]], const device float *xref_all [[buffer(7)]],\n"
         "    const device float *u_init_all [[buffer(8)]], const device float *u_min [[buffer(9)]],\n"
         "    const device float *u_max [[buffer(10)]], device float *x_out_all [[buffer(11)]],\n"
         "    device float *u_out_all [[buffer(12)]], device float *cost_out_all [[buffer(13)]],\n"
         "    device uint *conv_out_all [[buffer(14)]], device float *k_ws_all [[buffer(15)]],\n"
         "    device atomic_uint *err_flag [[buffer(16)]], constant GpuRobIlqrP &P [[buffer(17)]],\n"
         "    uint tgid [[threadgroup_position_in_grid]],\n"
         "    uint sg_tid [[thread_index_in_simdgroup]]) {\n"
         "    // 10.6 KiB TG SRAM (16 < nx <= 24, nu <= 8), low-register STAGE_VXX for max occupancy!\n"
         "    threadgroup float s_A[24*24], s_Fx[24*24], s_Vxx[24*24];\n"
         "    threadgroup float s_B[24*8], s_Qux[8*24], s_Kt[8*24];\n"
         "    threadgroup float s_Quu[8*8], s_Lu[8*8], s_vec[7*24 + 56];\n"
         "    ilqr_sgm_core<24u, true>(a_all, b_all, d_all, q_diag, r_diag, qf_diag, x0_all, xref_all,\n"
         "                             u_init_all, u_min, u_max, x_out_all, u_out_all, cost_out_all,\n"
         "                             conv_out_all, k_ws_all, err_flag, P, tgid, sg_tid,\n"
         "                             s_A, s_Fx, s_Vxx, s_B, s_Qux, s_Kt, s_Quu, s_Lu, s_vec);\n"
         "}\n";
}

static NSString *robotics_metal_source(void)
{
    return [[robotics_metal_source_part1()
        stringByAppendingString:robotics_metal_source_part2()]
        stringByAppendingString:robotics_metal_source_part3()];
}

// ---------------------------------------------------------------------------
// Per-Device PSO Cache (ARC-Clean Cleanup on Partial Init Failure)
// ---------------------------------------------------------------------------

typedef struct robotics_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> finalize_summary;
    id<MTLComputePipelineState> fk_jac;
    id<MTLComputePipelineState> rnea_sg32;
    id<MTLComputePipelineState> rnea_t1_32;
    id<MTLComputePipelineState> rnea_t1;
    id<MTLComputePipelineState> crba_sg32_16;
    id<MTLComputePipelineState> crba_sg32;
    id<MTLComputePipelineState> crba_t1_32;
    id<MTLComputePipelineState> crba_t1;
    id<MTLComputePipelineState> aba_sg32;
    id<MTLComputePipelineState> aba_t1_32;
    id<MTLComputePipelineState> aba_t1;
    id<MTLComputePipelineState> contact_sg32;
    id<MTLComputePipelineState> contact_t1;
    id<MTLComputePipelineState> contact_gen;
    id<MTLComputePipelineState> ilqr_sgm16;
    id<MTLComputePipelineState> ilqr_sgm24;
    id<MTLComputePipelineState> ilqr_small;
    id<MTLComputePipelineState> ilqr_full;
    struct robotics_gpu_cache *next;
} robotics_gpu_cache;

static pthread_mutex_t g_rob_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static robotics_gpu_cache *g_rob_cache_head = NULL;

static void clear_robotics_cache(robotics_gpu_cache *n)
{
    if (n == NULL) return;
    n->dev = nil;
    n->lib = nil;
    n->ro_dummy = nil;
    n->zero_u32 = nil;
    n->finalize_summary = nil;
    n->fk_jac = nil;
    n->rnea_sg32 = nil;
    n->rnea_t1_32 = nil;
    n->rnea_t1 = nil;
    n->crba_sg32_16 = nil;
    n->crba_sg32 = nil;
    n->crba_t1_32 = nil;
    n->crba_t1 = nil;
    n->aba_sg32 = nil;
    n->aba_t1_32 = nil;
    n->aba_t1 = nil;
    n->contact_sg32 = nil;
    n->contact_t1 = nil;
    n->contact_gen = nil;
    n->ilqr_sgm16 = nil;
    n->ilqr_sgm24 = nil;
    n->ilqr_small = nil;
    n->ilqr_full = nil;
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

static robotics_gpu_cache *get_robotics_gpu_cache(id<MTLDevice> dev, char *msg,
                                                  size_t msz)
{
    pthread_mutex_lock(&g_rob_cache_lock);
    for (robotics_gpu_cache *c = g_rob_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_rob_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:robotics_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_rob_cache_lock);
        return NULL;
    }
    robotics_gpu_cache *n =
        (robotics_gpu_cache *)calloc(1u, sizeof(robotics_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating robotics GPU cache");
        pthread_mutex_unlock(&g_rob_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) memset(n->ro_dummy.contents, 0, 256u);
    n->zero_u32 = make_pso(dev, lib, @"rob_zero_u32", msg, msz);
    n->finalize_summary =
        make_pso(dev, lib, @"rob_finalize_summary_f32", msg, msz);
    n->fk_jac = make_pso(dev, lib, @"rob_fk_jac_f32", msg, msz);
    n->rnea_sg32 = make_pso(dev, lib, @"rob_rnea_sg32_f32", msg, msz);
    n->rnea_t1_32 = make_pso(dev, lib, @"rob_rnea_t1_32_f32", msg, msz);
    n->rnea_t1 = make_pso(dev, lib, @"rob_rnea_t1_f32", msg, msz);
    n->crba_sg32_16 = make_pso(dev, lib, @"rob_crba_sg32_16_f32", msg, msz);
    n->crba_sg32 = make_pso(dev, lib, @"rob_crba_sg32_f32", msg, msz);
    n->crba_t1_32 = make_pso(dev, lib, @"rob_crba_t1_32_f32", msg, msz);
    n->crba_t1 = make_pso(dev, lib, @"rob_crba_t1_f32", msg, msz);
    n->aba_sg32 = make_pso(dev, lib, @"rob_aba_sg32_f32", msg, msz);
    n->aba_t1_32 = make_pso(dev, lib, @"rob_aba_t1_32_f32", msg, msz);
    n->aba_t1 = make_pso(dev, lib, @"rob_aba_t1_f32", msg, msz);
    n->contact_sg32 = make_pso(dev, lib, @"rob_step_contact_sg32_f32", msg, msz);
    n->contact_t1 = make_pso(dev, lib, @"rob_step_contact_t1_f32", msg, msz);
    n->contact_gen = make_pso(dev, lib, @"rob_step_contact_gen_f32", msg, msz);
    n->ilqr_sgm16 = make_pso(dev, lib, @"rob_ilqr_sgm16_f32", msg, msz);
    n->ilqr_sgm24 = make_pso(dev, lib, @"rob_ilqr_sgm24_f32", msg, msz);
    n->ilqr_small = make_pso(dev, lib, @"rob_ilqr_sg32_small_f32", msg, msz);
    n->ilqr_full = make_pso(dev, lib, @"rob_ilqr_sg32_f32", msg, msz);

    const int ok = (n->ro_dummy != nil && n->zero_u32 != nil &&
                    n->finalize_summary != nil && n->fk_jac != nil &&
                    n->rnea_sg32 != nil && n->rnea_t1_32 != nil &&
                    n->rnea_t1 != nil && n->crba_sg32_16 != nil &&
                    n->crba_sg32 != nil && n->crba_t1_32 != nil &&
                    n->crba_t1 != nil && n->aba_sg32 != nil &&
                    n->aba_t1_32 != nil && n->aba_t1 != nil &&
                    n->contact_sg32 != nil && n->contact_t1 != nil &&
                    n->contact_gen != nil && n->ilqr_sgm16 != nil &&
                    n->ilqr_sgm24 != nil && n->ilqr_small != nil &&
                    n->ilqr_full != nil);
    if (!ok) {
        clear_robotics_cache(n);
        free(n);
        pthread_mutex_unlock(&g_rob_cache_lock);
        return NULL;
    }
    n->next = g_rob_cache_head;
    g_rob_cache_head = n;
    pthread_mutex_unlock(&g_rob_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    ROB_SC_PRIV_ERR = 0,   // uint32 err_flag[1]
    ROB_SC_PRIV_WS = 1,    // general contact scratch or iLQR k/K/try scratch
    ROB_SC_PRIV_AUX_U = 2, // aux uint32 array (active_count or converged)
    ROB_SC_PRIV_AUX_F = 3, // aux float array (ilqr cost when cost_out is nil)
    ROB_SC_PRIV_COUNT = 4
};

enum {
    ROB_SC_SH_MODEL = 0, // gpu_rob_model
    ROB_SC_SH_PARAM = 1, // gpu_rob_contact_p / params
    ROB_SC_SH_STAT = 2,  // summary_out[4] for synchronous error/metric readback
    ROB_SC_SH_COUNT = 3
};

@interface BmRoboticsScratch : NSObject {
  @public
    id<MTLBuffer> _priv[ROB_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[ROB_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmRoboticsScratch
- (void)dealloc
{
    for (int i = 0; i < ROB_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < ROB_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmRoboticsScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmRoboticsScratch *sc, id<MTLDevice> dev, int slot,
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

@interface BmRoboticsScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmRoboticsScratch *> *_slots;
}
- (BmRoboticsScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmRoboticsScratch *)sc;
@end

@implementation BmRoboticsScratchPool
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
- (BmRoboticsScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmRoboticsScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmRoboticsScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmRoboticsScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmRoboticsScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle & Shape-Key-Aware Adaptive Hetero Engine
// ---------------------------------------------------------------------------

enum {
    ROB_OP_FK = 0,
    ROB_OP_RNEA = 1,
    ROB_OP_CRBA = 2,
    ROB_OP_ABA = 3,
    ROB_OP_CONTACT = 4,
    ROB_OP_ILQR = 5,
    ROB_OP_COUNT = 6
};

typedef struct rob_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} rob_hetero_state;

struct bm_gpu_robotics {
    bm_robotics_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    robotics_gpu_cache *cache;
    BmRoboticsScratch *sync_scratch;
    BmRoboticsScratchPool *encode_pool;
    float user_split_frac;
    rob_hetero_state hetero[ROB_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_robotics_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static robotics_gpu_cache *lazy_cache_build(bm_gpu_robotics *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    robotics_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_robotics_build_lock);
    if (c->cache == NULL) {
        robotics_gpu_cache *built = get_robotics_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    robotics_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_robotics_build_lock);
    return out;
}

static robotics_gpu_cache *lazy_cache_get(const bm_gpu_robotics *ctx_in)
{
    return lazy_cache_build((bm_gpu_robotics *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_robotics *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + ROB_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_robotics *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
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

static bm_status summary_err_to_status(float err_code)
{
    if (err_code == 1.0f) return BM_ERR_NONFINITE;
    if (err_code == 2.0f) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * ROB_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = ROB_HETERO_RATE_WEIGHT * cur +
                (1.0 - ROB_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > ROB_HETERO_OH_CAP_NS) ns = ROB_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_robotics *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    rob_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < ROB_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_robotics *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    rob_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < ROB_HETERO_MIN_FRAC) f = ROB_HETERO_MIN_FRAC;
        if (f > ROB_HETERO_MAX_FRAC) f = ROB_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= ROB_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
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
        if (d > 0.0 && d < (double)ROB_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_robotics *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns)
{
    if (eng->user_split_frac > 0.0f) return;
    rob_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
    update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
    if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static uint32_t compute_aligned_gpu_count(uint32_t total, uint64_t align,
                                          double frac)
{
    if (align == 0ull) align = 1ull;
    if ((uint64_t)total < 2ull * align) return total;
    const uint64_t max_gpu = (((uint64_t)total - align) / align) * align;
    if (max_gpu < align) return total;
    uint64_t g = (uint64_t)llround((double)total * frac);
    g = ((g + align / 2ull) / align) * align;
    if (g < align) g = align;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_robotics_mode resolve_mode(bm_gpu_robotics *eng, int any_priv,
                                     uint32_t batch)
{
    if (eng->mode == BM_ROBOTICS_CPU) return BM_ROBOTICS_CPU;
    if (eng->mode == BM_ROBOTICS_GPU) return BM_ROBOTICS_GPU;
    if (eng->mode == BM_ROBOTICS_HETERO) return BM_ROBOTICS_HETERO;
    // BM_ROBOTICS_AUTO: private buffers ALWAYS run on GPU (even batch = 1!).
    if (any_priv) return BM_ROBOTICS_GPU;
    if (batch < ROB_AUTO_GPU_MIN_BATCH) return BM_ROBOTICS_CPU;
    return BM_ROBOTICS_GPU;
}

bm_status bm_gpu_robotics_create(void *device, void *queue,
                                 bm_robotics_mode mode, bm_gpu_robotics **out,
                                 char *message, size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size,
                "invalid bm_gpu_robotics_create arguments");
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
        BmRoboticsScratch *sync_sc = [[BmRoboticsScratch alloc] init];
        BmRoboticsScratchPool *pool = [[BmRoboticsScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_robotics *eng =
            (bm_gpu_robotics *)calloc(1u, sizeof(bm_gpu_robotics));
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
    if (mode != BM_ROBOTICS_CPU && mode != BM_ROBOTICS_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_robotics_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_robotics_free(bm_gpu_robotics *ctx)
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

bm_status bm_gpu_robotics_set_split(bm_gpu_robotics *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Single-CB GPU Encoding Helpers (Pre-Alloc & TG-Fit Before Encode)
// ---------------------------------------------------------------------------

static void encode_zero_u32_in(id<MTLComputeCommandEncoder> enc,
                               robotics_gpu_cache *c, id<MTLBuffer> buf,
                               uint32_t count)
{
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:buf offset:0u atIndex:0u];
    [enc setBytes:&count length:sizeof count atIndex:1u];
    uint32_t tg = count < 64u ? (count > 0u ? count : 1u) : 64u;
    [enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_finalize_summary_in(id<MTLComputeCommandEncoder> enc,
                                       robotics_gpu_cache *c,
                                       id<MTLBuffer> err_buf,
                                       id<MTLBuffer> aux_u_buf,
                                       size_t aux_u_off,
                                       id<MTLBuffer> aux_f_buf,
                                       size_t aux_f_off, id<MTLBuffer> sum_buf,
                                       size_t sum_off, uint32_t mode,
                                       uint32_t b_count)
{
    gpu_rob_sum_p sp = {mode, b_count, 0u, 0u};
    [enc setComputePipelineState:c->finalize_summary];
    [enc setBuffer:err_buf offset:0u atIndex:0u];
    [enc setBuffer:(aux_u_buf != nil ? aux_u_buf : c->ro_dummy)
            offset:(aux_u_buf != nil ? aux_u_off : 0u)
           atIndex:1u];
    [enc setBuffer:(aux_f_buf != nil ? aux_f_buf : c->ro_dummy)
            offset:(aux_f_buf != nil ? aux_f_off : 0u)
           atIndex:2u];
    [enc setBuffer:sum_buf offset:sum_off atIndex:3u];
    [enc setBytes:&sp length:sizeof sp atIndex:4u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static bm_status encode_fk_jac_sc(
    bm_gpu_robotics *eng, id<MTLCommandBuffer> cb, BmRoboticsScratch *sc,
    const bm_robotics_model *model, id<MTLBuffer> q_buf, size_t q_off,
    id<MTLBuffer> qd_buf, size_t qd_off, id<MTLBuffer> pos_buf, size_t pos_off,
    id<MTLBuffer> rot_buf, size_t rot_off, id<MTLBuffer> vel_buf,
    size_t vel_off, id<MTLBuffer> jac_buf, size_t jac_off,
    id<MTLBuffer> sum_buf, size_t sum_off,
    const bm_robotics_fk_jac_params *params, uint32_t b_start, uint32_t b_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    robotics_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t tg = 64u;
    if (!check_tg_fit(c->zero_u32, 1u) || !check_tg_fit(c->fk_jac, tg) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, ROB_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, ROB_SC_PRIV_AUX_F, 64u) ||
        !ensure_sh(sc, eng->dev, ROB_SC_SH_MODEL, sizeof(gpu_rob_model))) {
        return BM_ERR_MEMORY;
    }
    pack_gpu_model(model, (gpu_rob_model *)sc->_sh[ROB_SC_SH_MODEL].contents);

    gpu_rob_fk_p fp = {b_start,
                       b_count,
                       params->ee_link,
                       vel_buf != nil ? 1u : 0u,
                       {params->ee_offset[0], params->ee_offset[1],
                        params->ee_offset[2], 0.0f}};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_zero_u32_in(enc, c, sc->_priv[ROB_SC_PRIV_ERR], 1u);
    [enc setComputePipelineState:c->fk_jac];
    [enc setBuffer:sc->_sh[ROB_SC_SH_MODEL] offset:0u atIndex:0u];
    [enc setBuffer:q_buf offset:q_off atIndex:1u];
    [enc setBuffer:(qd_buf != nil ? qd_buf : c->ro_dummy)
            offset:(qd_buf != nil ? qd_off : 0u)
           atIndex:2u];
    [enc setBuffer:pos_buf offset:pos_off atIndex:3u];
    [enc setBuffer:rot_buf offset:rot_off atIndex:4u];
    [enc setBuffer:(vel_buf != nil ? vel_buf : sc->_priv[ROB_SC_PRIV_AUX_F])
            offset:(vel_buf != nil ? vel_off : 0u)
           atIndex:5u];
    [enc setBuffer:jac_buf offset:jac_off atIndex:6u];
    [enc setBuffer:sc->_priv[ROB_SC_PRIV_ERR] offset:0u atIndex:7u];
    [enc setBytes:&fp length:sizeof fp atIndex:8u];
    uint32_t tgs = (b_count + tg - 1u) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[ROB_SC_PRIV_ERR], nil, 0u,
                                   nil, 0u, sum_buf, sum_off, 0u, b_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_rnea_sc(
    bm_gpu_robotics *eng, id<MTLCommandBuffer> cb, BmRoboticsScratch *sc,
    const bm_robotics_model *model, id<MTLBuffer> q_buf, size_t q_off,
    id<MTLBuffer> qd_buf, size_t qd_off, id<MTLBuffer> qdd_buf, size_t qdd_off,
    id<MTLBuffer> fext_buf, size_t fext_off, id<MTLBuffer> tau_buf,
    size_t tau_off, id<MTLBuffer> sum_buf, size_t sum_off, uint32_t b_start,
    uint32_t b_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    robotics_gpu_cache *c = lazy_cache_get(eng);
    if (!ensure_priv(sc, eng->dev, ROB_SC_PRIV_ERR, 16u) ||
        !ensure_sh(sc, eng->dev, ROB_SC_SH_MODEL, sizeof(gpu_rob_model))) {
        return BM_ERR_MEMORY;
    }
    gpu_rob_model *gm = (gpu_rob_model *)sc->_sh[ROB_SC_SH_MODEL].contents;
    pack_gpu_model(model, gm);
    const int use_t1_32 = (gm->n_links <= 32u && b_count >= 128u);
    const int use_sg32 =
        (!use_t1_32 && gm->n_links <= 32u && gm->max_depth <= 10u);
    id<MTLComputePipelineState> pso =
        use_t1_32 ? c->rnea_t1_32 : (use_sg32 ? c->rnea_sg32 : c->rnea_t1);
    const uint32_t tg = use_sg32 ? 128u : 64u;
    if (!check_tg_fit(c->zero_u32, 1u) || !check_tg_fit(pso, tg) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }

    gpu_rob_dyn_p dp = {b_start, b_count, fext_buf != nil ? 1u : 0u, 0u};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_zero_u32_in(enc, c, sc->_priv[ROB_SC_PRIV_ERR], 1u);
    [enc setComputePipelineState:pso];
    [enc setBuffer:sc->_sh[ROB_SC_SH_MODEL] offset:0u atIndex:0u];
    [enc setBuffer:q_buf offset:q_off atIndex:1u];
    [enc setBuffer:qd_buf offset:qd_off atIndex:2u];
    [enc setBuffer:qdd_buf offset:qdd_off atIndex:3u];
    [enc setBuffer:(fext_buf != nil ? fext_buf : c->ro_dummy)
            offset:(fext_buf != nil ? fext_off : 0u)
           atIndex:4u];
    [enc setBuffer:tau_buf offset:tau_off atIndex:5u];
    [enc setBuffer:sc->_priv[ROB_SC_PRIV_ERR] offset:0u atIndex:6u];
    [enc setBytes:&dp length:sizeof dp atIndex:7u];
    uint32_t tgs = use_sg32 ? ((b_count + 3u) / 4u) : ((b_count + tg - 1u) / tg);
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[ROB_SC_PRIV_ERR], nil, 0u,
                                   nil, 0u, sum_buf, sum_off, 0u, b_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_crba_sc(bm_gpu_robotics *eng, id<MTLCommandBuffer> cb,
                                BmRoboticsScratch *sc,
                                const bm_robotics_model *model,
                                id<MTLBuffer> q_buf, size_t q_off,
                                id<MTLBuffer> m_buf, size_t m_off,
                                id<MTLBuffer> sum_buf, size_t sum_off,
                                uint32_t b_start, uint32_t b_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    robotics_gpu_cache *c = lazy_cache_get(eng);
    if (!ensure_priv(sc, eng->dev, ROB_SC_PRIV_ERR, 16u) ||
        !ensure_sh(sc, eng->dev, ROB_SC_SH_MODEL, sizeof(gpu_rob_model))) {
        return BM_ERR_MEMORY;
    }
    gpu_rob_model *gm = (gpu_rob_model *)sc->_sh[ROB_SC_SH_MODEL].contents;
    pack_gpu_model(model, gm);
    const int use_sg32_16 = (gm->n_links <= 16u);
    const int use_sg32 = (!use_sg32_16 && gm->n_links <= 32u);
    id<MTLComputePipelineState> pso =
        use_sg32_16 ? c->crba_sg32_16
                    : (use_sg32 ? c->crba_sg32 : c->crba_t1);
    const uint32_t tg = use_sg32_16 ? 128u : 64u;
    if (!check_tg_fit(c->zero_u32, 1u) || !check_tg_fit(pso, tg) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }

    gpu_rob_dyn_p dp = {b_start, b_count, 0u, 0u};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_zero_u32_in(enc, c, sc->_priv[ROB_SC_PRIV_ERR], 1u);
    [enc setComputePipelineState:pso];
    [enc setBuffer:sc->_sh[ROB_SC_SH_MODEL] offset:0u atIndex:0u];
    [enc setBuffer:q_buf offset:q_off atIndex:1u];
    [enc setBuffer:m_buf offset:m_off atIndex:2u];
    [enc setBuffer:sc->_priv[ROB_SC_PRIV_ERR] offset:0u atIndex:3u];
    [enc setBytes:&dp length:sizeof dp atIndex:4u];
    uint32_t tgs = use_sg32_16
                       ? ((b_count + 3u) / 4u)
                       : (use_sg32 ? ((b_count + 1u) / 2u)
                                   : ((b_count + tg - 1u) / tg));
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[ROB_SC_PRIV_ERR], nil, 0u,
                                   nil, 0u, sum_buf, sum_off, 0u, b_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_aba_sc(
    bm_gpu_robotics *eng, id<MTLCommandBuffer> cb, BmRoboticsScratch *sc,
    const bm_robotics_model *model, id<MTLBuffer> q_buf, size_t q_off,
    id<MTLBuffer> qd_buf, size_t qd_off, id<MTLBuffer> tau_buf, size_t tau_off,
    id<MTLBuffer> fext_buf, size_t fext_off, id<MTLBuffer> qdd_buf,
    size_t qdd_off, id<MTLBuffer> sum_buf, size_t sum_off, uint32_t b_start,
    uint32_t b_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    robotics_gpu_cache *c = lazy_cache_get(eng);
    if (!ensure_priv(sc, eng->dev, ROB_SC_PRIV_ERR, 16u) ||
        !ensure_sh(sc, eng->dev, ROB_SC_SH_MODEL, sizeof(gpu_rob_model))) {
        return BM_ERR_MEMORY;
    }
    gpu_rob_model *gm = (gpu_rob_model *)sc->_sh[ROB_SC_SH_MODEL].contents;
    pack_gpu_model(model, gm);
    const int use_t1_32 = (gm->n_links <= 32u && b_count >= 128u);
    const int use_sg32 =
        (!use_t1_32 && gm->n_links <= 32u && gm->max_depth <= 10u);
    id<MTLComputePipelineState> pso =
        use_t1_32 ? c->aba_t1_32 : (use_sg32 ? c->aba_sg32 : c->aba_t1);
    const uint32_t tg = 64u;
    if (!check_tg_fit(c->zero_u32, 1u) || !check_tg_fit(pso, tg) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }

    uint32_t chunk_b = b_count;
    if (use_t1_32) {
        const size_t per_env_bytes =
            49u * (size_t)gm->n_links * sizeof(float);
        const size_t cap = 160u * 1024u * 1024u;
        size_t max_c = per_env_bytes > 0u ? (cap / per_env_bytes) : b_count;
        if (max_c >= 64u) max_c = (max_c / 64u) * 64u;
        else if (max_c < 32u) max_c = 32u;
        if (max_c < (size_t)chunk_b) chunk_b = (uint32_t)max_c;
        const size_t alloc_envs = (((size_t)chunk_b + 31u) / 32u) * 32u;
        if (!ensure_priv(sc, eng->dev, ROB_SC_PRIV_WS,
                         alloc_envs * per_env_bytes)) {
            return BM_ERR_MEMORY;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_zero_u32_in(enc, c, sc->_priv[ROB_SC_PRIV_ERR], 1u);
    if (use_t1_32) {
        for (uint32_t off = 0u; off < b_count; off += chunk_b) {
            uint32_t cnt = b_count - off;
            if (cnt > chunk_b) cnt = chunk_b;
            gpu_rob_dyn_p dp = {b_start + off, cnt,
                                fext_buf != nil ? 1u : 0u, 0u};
            [enc setComputePipelineState:pso];
            [enc setBuffer:sc->_sh[ROB_SC_SH_MODEL] offset:0u atIndex:0u];
            [enc setBuffer:q_buf offset:q_off atIndex:1u];
            [enc setBuffer:qd_buf offset:qd_off atIndex:2u];
            [enc setBuffer:tau_buf offset:tau_off atIndex:3u];
            [enc setBuffer:(fext_buf != nil ? fext_buf : c->ro_dummy)
                    offset:(fext_buf != nil ? fext_off : 0u)
                   atIndex:4u];
            [enc setBuffer:qdd_buf offset:qdd_off atIndex:5u];
            [enc setBuffer:sc->_priv[ROB_SC_PRIV_ERR] offset:0u atIndex:6u];
            [enc setBytes:&dp length:sizeof dp atIndex:7u];
            [enc setBuffer:sc->_priv[ROB_SC_PRIV_WS] offset:0u atIndex:8u];
            uint32_t tgs = (cnt + tg - 1u) / tg;
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        }
    } else {
        gpu_rob_dyn_p dp = {b_start, b_count, fext_buf != nil ? 1u : 0u, 0u};
        [enc setComputePipelineState:pso];
        [enc setBuffer:sc->_sh[ROB_SC_SH_MODEL] offset:0u atIndex:0u];
        [enc setBuffer:q_buf offset:q_off atIndex:1u];
        [enc setBuffer:qd_buf offset:qd_off atIndex:2u];
        [enc setBuffer:tau_buf offset:tau_off atIndex:3u];
        [enc setBuffer:(fext_buf != nil ? fext_buf : c->ro_dummy)
                offset:(fext_buf != nil ? fext_off : 0u)
               atIndex:4u];
        [enc setBuffer:qdd_buf offset:qdd_off atIndex:5u];
        [enc setBuffer:sc->_priv[ROB_SC_PRIV_ERR] offset:0u atIndex:6u];
        [enc setBytes:&dp length:sizeof dp atIndex:7u];
        uint32_t tgs =
            use_sg32 ? ((b_count + 1u) / 2u) : ((b_count + tg - 1u) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }
    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[ROB_SC_PRIV_ERR], nil, 0u,
                                   nil, 0u, sum_buf, sum_off, 0u, b_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_step_contact_sc(
    bm_gpu_robotics *eng, id<MTLCommandBuffer> cb, BmRoboticsScratch *sc,
    const bm_robotics_model *model, id<MTLBuffer> q_in_buf, size_t q_in_off,
    id<MTLBuffer> qd_in_buf, size_t qd_in_off, id<MTLBuffer> tau_buf,
    size_t tau_off, id<MTLBuffer> hf_buf, size_t hf_off,
    id<MTLBuffer> q_out_buf, size_t q_out_off, id<MTLBuffer> qd_out_buf,
    size_t qd_out_off, id<MTLBuffer> lam_buf, size_t lam_off,
    id<MTLBuffer> act_buf, size_t act_off, id<MTLBuffer> sum_buf,
    size_t sum_off, const bm_robotics_contact_params *params, uint32_t b_start,
    uint32_t b_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    robotics_gpu_cache *c = lazy_cache_get(eng);
    const int fits_small = (model->n_links <= 32u && model->n_dof <= 32u &&
                            params->n_spheres <= 8u);
    const int use_t1 = (fits_small && b_count >= 64u);
    const int use_sg32 = (fits_small && !use_t1);
    id<MTLComputePipelineState> pso =
        use_t1 ? c->contact_t1 : (use_sg32 ? c->contact_sg32 : c->contact_gen);
    const uint32_t tg = use_sg32 ? 32u : 64u;
    if (!check_tg_fit(c->zero_u32, 1u) || !check_tg_fit(pso, tg) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }

    // Pre-allocate ALL scratch before opening any command encoder!
    const size_t aux_u_bytes = (size_t)(b_start + b_count) * sizeof(uint32_t);
    if (!ensure_priv(sc, eng->dev, ROB_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, ROB_SC_PRIV_AUX_U, aux_u_bytes) ||
        !ensure_priv(sc, eng->dev, ROB_SC_PRIV_AUX_F, 64u) ||
        !ensure_sh(sc, eng->dev, ROB_SC_SH_MODEL, sizeof(gpu_rob_model)) ||
        !ensure_sh(sc, eng->dev, ROB_SC_SH_PARAM, sizeof(gpu_rob_contact_p))) {
        return BM_ERR_MEMORY;
    }
    uint32_t chunk_b = b_count;
    if (!use_sg32) {
        const size_t nd = (size_t)model->n_dof;
        const size_t ns3 = (size_t)params->n_spheres * 3u;
        const size_t per_env_bytes =
            ((use_t1 ? 1u : 2u) * nd * nd + 2u * ns3 * nd + ns3 * ns3) *
            sizeof(float);
        const size_t cap =
            use_t1 ? (96u * 1024u * 1024u) : (64u * 1024u * 1024u);
        size_t max_c = per_env_bytes > 0u ? (cap / per_env_bytes) : b_count;
        if (use_t1 && max_c >= 64u) max_c = (max_c / 64u) * 64u;
        else if (max_c < 1u) max_c = 1u;
        if (max_c < (size_t)chunk_b) chunk_b = (uint32_t)max_c;
        const size_t alloc_envs =
            use_t1 ? ((((size_t)chunk_b + 31u) / 32u) * 32u) : (size_t)chunk_b;
        if (!ensure_priv(sc, eng->dev, ROB_SC_PRIV_WS,
                         alloc_envs * per_env_bytes)) {
            return BM_ERR_MEMORY;
        }
    }

    pack_gpu_model(model, (gpu_rob_model *)sc->_sh[ROB_SC_SH_MODEL].contents);
    const int write_act = (act_buf != nil || sum_buf != nil);
    id<MTLBuffer> act_dst =
        (act_buf != nil) ? act_buf : sc->_priv[ROB_SC_PRIV_AUX_U];
    const size_t act_dst_off = (act_buf != nil) ? act_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_zero_u32_in(enc, c, sc->_priv[ROB_SC_PRIV_ERR], 1u);
    if (act_buf == nil && sum_buf != nil) {
        encode_zero_u32_in(enc, c, sc->_priv[ROB_SC_PRIV_AUX_U],
                           b_start + b_count);
    }

    if (use_sg32) {
        gpu_rob_contact_p *gp =
            (gpu_rob_contact_p *)sc->_sh[ROB_SC_SH_PARAM].contents;
        pack_gpu_contact_p(params, b_start, b_count, lam_buf != nil, write_act,
                           gp);
        [enc setComputePipelineState:c->contact_sg32];
        [enc setBuffer:sc->_sh[ROB_SC_SH_MODEL] offset:0u atIndex:0u];
        [enc setBuffer:q_in_buf offset:q_in_off atIndex:1u];
        [enc setBuffer:qd_in_buf offset:qd_in_off atIndex:2u];
        [enc setBuffer:tau_buf offset:tau_off atIndex:3u];
        [enc setBuffer:(hf_buf != nil ? hf_buf : c->ro_dummy)
                offset:(hf_buf != nil ? hf_off : 0u)
               atIndex:4u];
        [enc setBuffer:q_out_buf offset:q_out_off atIndex:5u];
        [enc setBuffer:qd_out_buf offset:qd_out_off atIndex:6u];
        [enc setBuffer:(lam_buf != nil ? lam_buf : sc->_priv[ROB_SC_PRIV_AUX_F])
                offset:(lam_buf != nil ? lam_off : 0u)
               atIndex:7u];
        [enc setBuffer:act_dst offset:act_dst_off atIndex:8u];
        [enc setBuffer:sc->_priv[ROB_SC_PRIV_ERR] offset:0u atIndex:9u];
        [enc setBuffer:sc->_sh[ROB_SC_SH_PARAM] offset:0u atIndex:10u];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    } else {
        for (uint32_t off = 0u; off < b_count; off += chunk_b) {
            uint32_t cnt = b_count - off;
            if (cnt > chunk_b) cnt = chunk_b;
            gpu_rob_contact_p gp;
            pack_gpu_contact_p(params, b_start + off, cnt, lam_buf != nil,
                               write_act, &gp);
            [enc setComputePipelineState:pso];
            [enc setBuffer:sc->_sh[ROB_SC_SH_MODEL] offset:0u atIndex:0u];
            [enc setBuffer:q_in_buf offset:q_in_off atIndex:1u];
            [enc setBuffer:qd_in_buf offset:qd_in_off atIndex:2u];
            [enc setBuffer:tau_buf offset:tau_off atIndex:3u];
            [enc setBuffer:(hf_buf != nil ? hf_buf : c->ro_dummy)
                    offset:(hf_buf != nil ? hf_off : 0u)
                   atIndex:4u];
            [enc setBuffer:q_out_buf offset:q_out_off atIndex:5u];
            [enc setBuffer:qd_out_buf offset:qd_out_off atIndex:6u];
            [enc setBuffer:(lam_buf != nil ? lam_buf
                                           : sc->_priv[ROB_SC_PRIV_AUX_F])
                    offset:(lam_buf != nil ? lam_off : 0u)
                   atIndex:7u];
            [enc setBuffer:act_dst offset:act_dst_off atIndex:8u];
            [enc setBuffer:sc->_priv[ROB_SC_PRIV_WS] offset:0u atIndex:9u];
            [enc setBuffer:sc->_priv[ROB_SC_PRIV_ERR] offset:0u atIndex:10u];
            [enc setBytes:&gp length:sizeof gp atIndex:11u];
            uint32_t tgs = (cnt + tg - 1u) / tg;
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        }
    }

    if (sum_buf != nil) {
        encode_finalize_summary_in(
            enc, c, sc->_priv[ROB_SC_PRIV_ERR], act_dst,
            act_dst_off + (size_t)b_start * sizeof(uint32_t), nil, 0u, sum_buf,
            sum_off, 1u, b_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_ilqr_sc(
    bm_gpu_robotics *eng, id<MTLCommandBuffer> cb, BmRoboticsScratch *sc,
    id<MTLBuffer> a_buf, size_t a_off, id<MTLBuffer> b_buf, size_t b_off,
    id<MTLBuffer> d_buf, size_t d_off, id<MTLBuffer> q_diag_buf,
    size_t q_diag_off, id<MTLBuffer> r_diag_buf, size_t r_diag_off,
    id<MTLBuffer> qf_diag_buf, size_t qf_diag_off, id<MTLBuffer> x0_buf,
    size_t x0_off, id<MTLBuffer> xref_buf, size_t xref_off,
    id<MTLBuffer> u_init_buf, size_t u_init_off, id<MTLBuffer> u_min_buf,
    size_t u_min_off, id<MTLBuffer> u_max_buf, size_t u_max_off,
    id<MTLBuffer> x_out_buf, size_t x_out_off, id<MTLBuffer> u_out_buf,
    size_t u_out_off, id<MTLBuffer> cost_buf, size_t cost_off,
    id<MTLBuffer> sum_buf, size_t sum_off,
    const bm_robotics_ilqr_params *params, uint32_t b_start, uint32_t b_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    robotics_gpu_cache *c = lazy_cache_get(eng);
    id<MTLComputePipelineState> pso = c->ilqr_full;
    if (params->n_u <= 8u && params->n_x <= 16u) pso = c->ilqr_sgm16;
    else if (params->n_u <= 8u && params->n_x <= 24u) pso = c->ilqr_sgm24;
    if (!check_tg_fit(c->zero_u32, 1u) || !check_tg_fit(pso, 32u) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }

    const size_t nx = (size_t)params->n_x;
    const size_t nu = (size_t)params->n_u;
    const size_t T = (size_t)params->horizon;
    const size_t ws_floats = 2u * T * nu + T * nu * nx + (T + 1u) * nx;
    const size_t ws_bytes_per = ws_floats * sizeof(float);
    const size_t cap = 128u * 1024u * 1024u;
    uint32_t chunk_b = b_count;
    size_t max_c = ws_bytes_per > 0u ? (cap / ws_bytes_per) : b_count;
    if (max_c < 1u) max_c = 1u;
    if (max_c < (size_t)chunk_b) chunk_b = (uint32_t)max_c;

    if (!ensure_priv(sc, eng->dev, ROB_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, ROB_SC_PRIV_WS,
                     (size_t)chunk_b * ws_bytes_per) ||
        !ensure_priv(sc, eng->dev, ROB_SC_PRIV_AUX_U,
                     (size_t)b_count * sizeof(uint32_t)) ||
        !ensure_priv(sc, eng->dev, ROB_SC_PRIV_AUX_F,
                     (size_t)(b_start + b_count) * sizeof(float))) {
        return BM_ERR_MEMORY;
    }

    id<MTLBuffer> cost_dst =
        (cost_buf != nil) ? cost_buf : sc->_priv[ROB_SC_PRIV_AUX_F];
    const size_t cost_dst_off = (cost_buf != nil) ? cost_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_zero_u32_in(enc, c, sc->_priv[ROB_SC_PRIV_ERR], 1u);
    encode_zero_u32_in(enc, c, sc->_priv[ROB_SC_PRIV_AUX_U], b_count);

    for (uint32_t off = 0u; off < b_count; off += chunk_b) {
        uint32_t cnt = b_count - off;
        if (cnt > chunk_b) cnt = chunk_b;
        gpu_rob_ilqr_p ip = {
            b_start + off,
            cnt,
            params->n_x,
            params->n_u,
            params->horizon,
            params->max_iters,
            params->dyn_type == BM_ROBOTICS_ILQR_DYN_NONLINEAR ? 1u : 0u,
            d_buf != nil ? 1u : 0u,
            xref_buf != nil ? 1u : 0u,
            (u_min_buf != nil && u_max_buf != nil) ? 1u : 0u,
            1u,
            0u,
            params->g_nl,
            params->c_nl,
            params->reg_init,
            params->reg_min,
            params->reg_max,
            params->tol,
            0.0f,
            0.0f};
        [enc setComputePipelineState:pso];
        [enc setBuffer:a_buf offset:a_off atIndex:0u];
        [enc setBuffer:b_buf offset:b_off atIndex:1u];
        [enc setBuffer:(d_buf != nil ? d_buf : c->ro_dummy)
                offset:(d_buf != nil ? d_off : 0u)
               atIndex:2u];
        [enc setBuffer:q_diag_buf offset:q_diag_off atIndex:3u];
        [enc setBuffer:r_diag_buf offset:r_diag_off atIndex:4u];
        [enc setBuffer:qf_diag_buf offset:qf_diag_off atIndex:5u];
        [enc setBuffer:x0_buf offset:x0_off atIndex:6u];
        [enc setBuffer:(xref_buf != nil ? xref_buf : c->ro_dummy)
                offset:(xref_buf != nil ? xref_off : 0u)
               atIndex:7u];
        [enc setBuffer:u_init_buf offset:u_init_off atIndex:8u];
        [enc setBuffer:(u_min_buf != nil ? u_min_buf : c->ro_dummy)
                offset:(u_min_buf != nil ? u_min_off : 0u)
               atIndex:9u];
        [enc setBuffer:(u_max_buf != nil ? u_max_buf : c->ro_dummy)
                offset:(u_max_buf != nil ? u_max_off : 0u)
               atIndex:10u];
        [enc setBuffer:x_out_buf offset:x_out_off atIndex:11u];
        [enc setBuffer:u_out_buf offset:u_out_off atIndex:12u];
        [enc setBuffer:cost_dst offset:cost_dst_off atIndex:13u];
        [enc setBuffer:sc->_priv[ROB_SC_PRIV_AUX_U]
                offset:(size_t)off * sizeof(uint32_t)
               atIndex:14u];
        [enc setBuffer:sc->_priv[ROB_SC_PRIV_WS] offset:0u atIndex:15u];
        [enc setBuffer:sc->_priv[ROB_SC_PRIV_ERR] offset:0u atIndex:16u];
        [enc setBytes:&ip length:sizeof ip atIndex:17u];
        [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    if (sum_buf != nil) {
        encode_finalize_summary_in(
            enc, c, sc->_priv[ROB_SC_PRIV_ERR], sc->_priv[ROB_SC_PRIV_AUX_U],
            0u, cost_dst, cost_dst_off + (size_t)b_start * sizeof(float),
            sum_buf, sum_off, 2u, b_count);
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB Metal _encode APIs (Zero Completion Handlers)
// ---------------------------------------------------------------------------

static inline bm_status check_m_x_n_overlaps(
    id<MTLBuffer> const *outs, const size_t *out_offs, const size_t *out_lens,
    int n_out, id<MTLBuffer> const *ins, const size_t *in_offs,
    const size_t *in_lens, int n_in)
{
    for (int i = 0; i < n_out; i++) {
        for (int j = i + 1; j < n_out; j++) {
            if (bufs_overlap(outs[i], out_offs[i], out_lens[i], outs[j],
                             out_offs[j], out_lens[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < n_in; k++) {
            if (bufs_overlap(outs[i], out_offs[i], out_lens[i], ins[k],
                             in_offs[k], in_lens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

bm_status bm_gpu_robotics_fk_jac_f32_encode(
    bm_gpu_robotics *ctx, void *cb_ptr, const bm_robotics_model *model,
    void *q_ptr, size_t q_off, void *qd_ptr, size_t qd_off, void *pos_ptr,
    size_t pos_off, void *rot_ptr, size_t rot_off, void *vel_ptr,
    size_t vel_off, void *jac_ptr, size_t jac_off, void *sum_ptr,
    size_t sum_off, const bm_robotics_fk_jac_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_fk_jac_params_check(model, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> qd_buf = (__bridge id<MTLBuffer>)qd_ptr;
        id<MTLBuffer> pos_buf = (__bridge id<MTLBuffer>)pos_ptr;
        id<MTLBuffer> rot_buf = (__bridge id<MTLBuffer>)rot_ptr;
        id<MTLBuffer> vel_buf = (__bridge id<MTLBuffer>)vel_ptr;
        id<MTLBuffer> jac_buf = (__bridge id<MTLBuffer>)jac_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;
        if (vel_buf != nil && qd_buf == nil) return BM_ERR_ARG;

        const size_t B = (size_t)params->batch;
        const size_t nl = (size_t)model->n_links;
        const size_t nd = (size_t)model->n_dof;
        size_t q_b = 0u, pos_b = 0u, rot_b = 0u, vel_b = 0u, jac_b = 0u;
        const size_t sum_b = BM_ROBOTICS_SUMMARY_FLOATS * sizeof(float);
        if (mul_ov_sz(B * nd, sizeof(float), &q_b) ||
            mul_ov_sz(B * nl * 3u, sizeof(float), &pos_b) ||
            mul_ov_sz(B * nl * 9u, sizeof(float), &rot_b) ||
            mul_ov_sz(B * nl * 6u, sizeof(float), &vel_b) ||
            mul_ov_sz(B * 6u * nd, sizeof(float), &jac_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(q_buf, q_off, q_b, 4u) ||
            (vel_buf != nil && !check_range(qd_buf, qd_off, q_b, 4u)) ||
            !check_range(pos_buf, pos_off, pos_b, 4u) ||
            !check_range(rot_buf, rot_off, rot_b, 4u) ||
            (vel_buf != nil && !check_range(vel_buf, vel_off, vel_b, 4u)) ||
            !check_range(jac_buf, jac_off, jac_b, 4u) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[5] = {pos_buf, rot_buf, vel_buf, jac_buf, sum_buf};
        size_t o_offs[5] = {pos_off, rot_off, vel_off, jac_off, sum_off};
        size_t o_lens[5] = {pos_b, rot_b, vel_buf != nil ? vel_b : 0u, jac_b,
                            sum_buf != nil ? sum_b : 0u};
        id<MTLBuffer> ins[2] = {q_buf, qd_buf};
        size_t i_offs[2] = {q_off, qd_off};
        size_t i_lens[2] = {q_b, vel_buf != nil ? q_b : 0u};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 5, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;

        BmRoboticsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_fk_jac_sc(ctx, cb, sc, model, q_buf, q_off, qd_buf, qd_off,
                              pos_buf, pos_off, rot_buf, rot_off, vel_buf,
                              vel_off, jac_buf, jac_off, sum_buf, sum_off,
                              params, 0u, params->batch);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_robotics_rnea_f32_encode(
    bm_gpu_robotics *ctx, void *cb_ptr, const bm_robotics_model *model,
    void *q_ptr, size_t q_off, void *qd_ptr, size_t qd_off, void *qdd_ptr,
    size_t qdd_off, void *fext_ptr, size_t fext_off, void *tau_ptr,
    size_t tau_off, void *sum_ptr, size_t sum_off,
    const bm_robotics_rnea_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_rnea_params_check(model, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> qd_buf = (__bridge id<MTLBuffer>)qd_ptr;
        id<MTLBuffer> qdd_buf = (__bridge id<MTLBuffer>)qdd_ptr;
        id<MTLBuffer> fext_buf = (__bridge id<MTLBuffer>)fext_ptr;
        id<MTLBuffer> tau_buf = (__bridge id<MTLBuffer>)tau_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const size_t B = (size_t)params->batch;
        const size_t nl = (size_t)model->n_links;
        const size_t nd = (size_t)model->n_dof;
        size_t v_b = 0u, f_b = 0u;
        const size_t sum_b = BM_ROBOTICS_SUMMARY_FLOATS * sizeof(float);
        if (mul_ov_sz(B * nd, sizeof(float), &v_b) ||
            mul_ov_sz(B * nl * 6u, sizeof(float), &f_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(q_buf, q_off, v_b, 4u) ||
            !check_range(qd_buf, qd_off, v_b, 4u) ||
            !check_range(qdd_buf, qdd_off, v_b, 4u) ||
            (fext_buf != nil && !check_range(fext_buf, fext_off, f_b, 4u)) ||
            !check_range(tau_buf, tau_off, v_b, 4u) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {tau_buf, sum_buf};
        size_t o_offs[2] = {tau_off, sum_off};
        size_t o_lens[2] = {v_b, sum_buf != nil ? sum_b : 0u};
        id<MTLBuffer> ins[4] = {q_buf, qd_buf, qdd_buf, fext_buf};
        size_t i_offs[4] = {q_off, qd_off, qdd_off, fext_off};
        size_t i_lens[4] = {v_b, v_b, v_b, fext_buf != nil ? f_b : 0u};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 2, ins, i_offs, i_lens,
                                  4);
        if (st != BM_OK) return st;

        BmRoboticsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_rnea_sc(ctx, cb, sc, model, q_buf, q_off, qd_buf, qd_off,
                            qdd_buf, qdd_off, fext_buf, fext_off, tau_buf,
                            tau_off, sum_buf, sum_off, 0u, params->batch);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_robotics_crba_f32_encode(
    bm_gpu_robotics *ctx, void *cb_ptr, const bm_robotics_model *model,
    void *q_ptr, size_t q_off, void *m_ptr, size_t m_off, void *sum_ptr,
    size_t sum_off, const bm_robotics_crba_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_crba_params_check(model, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> m_buf = (__bridge id<MTLBuffer>)m_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const size_t B = (size_t)params->batch;
        const size_t nd = (size_t)model->n_dof;
        size_t q_b = 0u, m_b = 0u;
        const size_t sum_b = BM_ROBOTICS_SUMMARY_FLOATS * sizeof(float);
        if (mul_ov_sz(B * nd, sizeof(float), &q_b) ||
            mul_ov_sz(B * nd * nd, sizeof(float), &m_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(q_buf, q_off, q_b, 4u) ||
            !check_range(m_buf, m_off, m_b, 4u) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {m_buf, sum_buf};
        size_t o_offs[2] = {m_off, sum_off};
        size_t o_lens[2] = {m_b, sum_buf != nil ? sum_b : 0u};
        id<MTLBuffer> ins[1] = {q_buf};
        size_t i_offs[1] = {q_off};
        size_t i_lens[1] = {q_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 2, ins, i_offs, i_lens,
                                  1);
        if (st != BM_OK) return st;

        BmRoboticsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_crba_sc(ctx, cb, sc, model, q_buf, q_off, m_buf, m_off,
                            sum_buf, sum_off, 0u, params->batch);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_robotics_aba_f32_encode(
    bm_gpu_robotics *ctx, void *cb_ptr, const bm_robotics_model *model,
    void *q_ptr, size_t q_off, void *qd_ptr, size_t qd_off, void *tau_ptr,
    size_t tau_off, void *fext_ptr, size_t fext_off, void *qdd_ptr,
    size_t qdd_off, void *sum_ptr, size_t sum_off,
    const bm_robotics_aba_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_aba_params_check(model, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> qd_buf = (__bridge id<MTLBuffer>)qd_ptr;
        id<MTLBuffer> tau_buf = (__bridge id<MTLBuffer>)tau_ptr;
        id<MTLBuffer> fext_buf = (__bridge id<MTLBuffer>)fext_ptr;
        id<MTLBuffer> qdd_buf = (__bridge id<MTLBuffer>)qdd_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const size_t B = (size_t)params->batch;
        const size_t nl = (size_t)model->n_links;
        const size_t nd = (size_t)model->n_dof;
        size_t v_b = 0u, f_b = 0u;
        const size_t sum_b = BM_ROBOTICS_SUMMARY_FLOATS * sizeof(float);
        if (mul_ov_sz(B * nd, sizeof(float), &v_b) ||
            mul_ov_sz(B * nl * 6u, sizeof(float), &f_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(q_buf, q_off, v_b, 4u) ||
            !check_range(qd_buf, qd_off, v_b, 4u) ||
            !check_range(tau_buf, tau_off, v_b, 4u) ||
            (fext_buf != nil && !check_range(fext_buf, fext_off, f_b, 4u)) ||
            !check_range(qdd_buf, qdd_off, v_b, 4u) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {qdd_buf, sum_buf};
        size_t o_offs[2] = {qdd_off, sum_off};
        size_t o_lens[2] = {v_b, sum_buf != nil ? sum_b : 0u};
        id<MTLBuffer> ins[4] = {q_buf, qd_buf, tau_buf, fext_buf};
        size_t i_offs[4] = {q_off, qd_off, tau_off, fext_off};
        size_t i_lens[4] = {v_b, v_b, v_b, fext_buf != nil ? f_b : 0u};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 2, ins, i_offs, i_lens,
                                  4);
        if (st != BM_OK) return st;

        BmRoboticsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_aba_sc(ctx, cb, sc, model, q_buf, q_off, qd_buf, qd_off,
                           tau_buf, tau_off, fext_buf, fext_off, qdd_buf,
                           qdd_off, sum_buf, sum_off, 0u, params->batch);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_robotics_step_contact_f32_encode(
    bm_gpu_robotics *ctx, void *cb_ptr, const bm_robotics_model *model,
    void *q_in_ptr, size_t q_in_off, void *qd_in_ptr, size_t qd_in_off,
    void *tau_ptr, size_t tau_off, void *hf_ptr, size_t hf_off,
    void *q_out_ptr, size_t q_out_off, void *qd_out_ptr, size_t qd_out_off,
    void *lam_ptr, size_t lam_off, void *act_ptr, size_t act_off,
    void *sum_ptr, size_t sum_off, const bm_robotics_contact_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_contact_params_check(model, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> q_in_buf = (__bridge id<MTLBuffer>)q_in_ptr;
        id<MTLBuffer> qd_in_buf = (__bridge id<MTLBuffer>)qd_in_ptr;
        id<MTLBuffer> tau_buf = (__bridge id<MTLBuffer>)tau_ptr;
        id<MTLBuffer> hf_buf = (__bridge id<MTLBuffer>)hf_ptr;
        id<MTLBuffer> q_out_buf = (__bridge id<MTLBuffer>)q_out_ptr;
        id<MTLBuffer> qd_out_buf = (__bridge id<MTLBuffer>)qd_out_ptr;
        id<MTLBuffer> lam_buf = (__bridge id<MTLBuffer>)lam_ptr;
        id<MTLBuffer> act_buf = (__bridge id<MTLBuffer>)act_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;
        if (params->terrain == BM_ROBOTICS_TERRAIN_HEIGHTFIELD &&
            hf_buf == nil) {
            return BM_ERR_ARG;
        }

        const size_t B = (size_t)params->batch;
        const size_t nd = (size_t)model->n_dof;
        size_t v_b = 0u, lam_b = 0u, act_b = 0u, hf_b = 0u;
        const size_t sum_b = BM_ROBOTICS_SUMMARY_FLOATS * sizeof(float);
        if (mul_ov_sz(B * nd, sizeof(float), &v_b) ||
            mul_ov_sz(B * (size_t)params->n_spheres * 3u, sizeof(float),
                      &lam_b) ||
            mul_ov_sz(B, sizeof(uint32_t), &act_b)) {
            return BM_ERR_RANGE;
        }
        if (params->terrain == BM_ROBOTICS_TERRAIN_HEIGHTFIELD &&
            mul_ov_sz((size_t)params->hf_nx * params->hf_ny, sizeof(float),
                      &hf_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(q_in_buf, q_in_off, v_b, 4u) ||
            !check_range(qd_in_buf, qd_in_off, v_b, 4u) ||
            !check_range(tau_buf, tau_off, v_b, 4u) ||
            (hf_b > 0u && !check_range(hf_buf, hf_off, hf_b, 4u)) ||
            !check_range(q_out_buf, q_out_off, v_b, 4u) ||
            !check_range(qd_out_buf, qd_out_off, v_b, 4u) ||
            (lam_buf != nil && lam_b > 0u &&
             !check_range(lam_buf, lam_off, lam_b, 4u)) ||
            (act_buf != nil && !check_range(act_buf, act_off, act_b, 4u)) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        // Allow exact in-place q_out == q_in and qd_out == qd_in only.
        if (bufs_partial_overlap(q_out_buf, q_out_off, q_in_buf, q_in_off,
                                 v_b) ||
            bufs_partial_overlap(qd_out_buf, qd_out_off, qd_in_buf, qd_in_off,
                                 v_b) ||
            bufs_overlap(q_out_buf, q_out_off, v_b, qd_in_buf, qd_in_off,
                         v_b) ||
            bufs_overlap(qd_out_buf, qd_out_off, v_b, q_in_buf, q_in_off,
                         v_b)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[5] = {q_out_buf, qd_out_buf, lam_buf, act_buf,
                                 sum_buf};
        size_t o_offs[5] = {q_out_off, qd_out_off, lam_off, act_off, sum_off};
        size_t o_lens[5] = {v_b, v_b, lam_buf != nil ? lam_b : 0u,
                            act_buf != nil ? act_b : 0u,
                            sum_buf != nil ? sum_b : 0u};
        id<MTLBuffer> ins[2] = {tau_buf, hf_buf};
        size_t i_offs[2] = {tau_off, hf_off};
        size_t i_lens[2] = {v_b, hf_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 5, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;
        for (int i = 2; i < 5; i++) {
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], q_in_buf, q_in_off,
                             v_b) ||
                bufs_overlap(outs[i], o_offs[i], o_lens[i], qd_in_buf,
                             qd_in_off, v_b)) {
                return BM_ERR_ARG;
            }
        }

        BmRoboticsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_step_contact_sc(ctx, cb, sc, model, q_in_buf, q_in_off,
                                    qd_in_buf, qd_in_off, tau_buf, tau_off,
                                    hf_buf, hf_off, q_out_buf, q_out_off,
                                    qd_out_buf, qd_out_off, lam_buf, lam_off,
                                    act_buf, act_off, sum_buf, sum_off, params,
                                    0u, params->batch);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_robotics_ilqr_f32_encode(
    bm_gpu_robotics *ctx, void *cb_ptr, void *a_ptr, size_t a_off, void *b_ptr,
    size_t b_off, void *d_ptr, size_t d_off, void *qd_ptr, size_t qd_off,
    void *rd_ptr, size_t rd_off, void *qfd_ptr, size_t qfd_off, void *x0_ptr,
    size_t x0_off, void *xref_ptr, size_t xref_off, void *ui_ptr, size_t ui_off,
    void *umin_ptr, size_t umin_off, void *umax_ptr, size_t umax_off,
    void *xo_ptr, size_t xo_off, void *uo_ptr, size_t uo_off, void *co_ptr,
    size_t co_off, void *sum_ptr, size_t sum_off,
    const bm_robotics_ilqr_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_ilqr_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        id<MTLBuffer> a_buf = (__bridge id<MTLBuffer>)a_ptr;
        id<MTLBuffer> b_buf = (__bridge id<MTLBuffer>)b_ptr;
        id<MTLBuffer> d_buf = (__bridge id<MTLBuffer>)d_ptr;
        id<MTLBuffer> qd_buf = (__bridge id<MTLBuffer>)qd_ptr;
        id<MTLBuffer> rd_buf = (__bridge id<MTLBuffer>)rd_ptr;
        id<MTLBuffer> qfd_buf = (__bridge id<MTLBuffer>)qfd_ptr;
        id<MTLBuffer> x0_buf = (__bridge id<MTLBuffer>)x0_ptr;
        id<MTLBuffer> xref_buf = (__bridge id<MTLBuffer>)xref_ptr;
        id<MTLBuffer> ui_buf = (__bridge id<MTLBuffer>)ui_ptr;
        id<MTLBuffer> umin_buf = (__bridge id<MTLBuffer>)umin_ptr;
        id<MTLBuffer> umax_buf = (__bridge id<MTLBuffer>)umax_ptr;
        id<MTLBuffer> xo_buf = (__bridge id<MTLBuffer>)xo_ptr;
        id<MTLBuffer> uo_buf = (__bridge id<MTLBuffer>)uo_ptr;
        id<MTLBuffer> co_buf = (__bridge id<MTLBuffer>)co_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;
        if ((umin_buf == nil) != (umax_buf == nil)) return BM_ERR_ARG;

        const size_t B = (size_t)params->batch;
        const size_t nx = (size_t)params->n_x;
        const size_t nu = (size_t)params->n_u;
        const size_t T = (size_t)params->horizon;
        size_t a_b = 0u, b_b = 0u, d_b = 0u, x0_b = 0u, x_b = 0u, u_b = 0u,
               c_b = 0u;
        const size_t qd_b = nx * sizeof(float);
        const size_t rd_b = nu * sizeof(float);
        const size_t sum_b = BM_ROBOTICS_SUMMARY_FLOATS * sizeof(float);
        if (mul_ov_sz(B * nx * nx, sizeof(float), &a_b) ||
            mul_ov_sz(B * nx * nu, sizeof(float), &b_b) ||
            mul_ov_sz(B * nx, sizeof(float), &d_b) ||
            mul_ov_sz(B * nx, sizeof(float), &x0_b) ||
            mul_ov_sz(B * (T + 1u) * nx, sizeof(float), &x_b) ||
            mul_ov_sz(B * T * nu, sizeof(float), &u_b) ||
            mul_ov_sz(B, sizeof(float), &c_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(a_buf, a_off, a_b, 4u) ||
            !check_range(b_buf, b_off, b_b, 4u) ||
            (d_buf != nil && !check_range(d_buf, d_off, d_b, 4u)) ||
            !check_range(qd_buf, qd_off, qd_b, 4u) ||
            !check_range(rd_buf, rd_off, rd_b, 4u) ||
            !check_range(qfd_buf, qfd_off, qd_b, 4u) ||
            !check_range(x0_buf, x0_off, x0_b, 4u) ||
            (xref_buf != nil && !check_range(xref_buf, xref_off, x_b, 4u)) ||
            !check_range(ui_buf, ui_off, u_b, 4u) ||
            (umin_buf != nil && !check_range(umin_buf, umin_off, rd_b, 4u)) ||
            (umax_buf != nil && !check_range(umax_buf, umax_off, rd_b, 4u)) ||
            !check_range(xo_buf, xo_off, x_b, 4u) ||
            !check_range(uo_buf, uo_off, u_b, 4u) ||
            (co_buf != nil && !check_range(co_buf, co_off, c_b, 4u)) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        // Allow exact in-place u_out == u_init; reject all other overlaps.
        if (bufs_partial_overlap(uo_buf, uo_off, ui_buf, ui_off, u_b)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {xo_buf, uo_buf, co_buf, sum_buf};
        size_t o_offs[4] = {xo_off, uo_off, co_off, sum_off};
        size_t o_lens[4] = {x_b, u_b, co_buf != nil ? c_b : 0u,
                            sum_buf != nil ? sum_b : 0u};
        id<MTLBuffer> ins[10] = {a_buf,  b_buf, d_buf,    qd_buf,   rd_buf,
                                 qfd_buf, x0_buf, xref_buf, umin_buf, umax_buf};
        size_t i_offs[10] = {a_off,  b_off, d_off,    qd_off,   rd_off,
                             qfd_off, x0_off, xref_off, umin_off, umax_off};
        size_t i_lens[10] = {a_b,
                             b_b,
                             d_buf != nil ? d_b : 0u,
                             qd_b,
                             rd_b,
                             qd_b,
                             x0_b,
                             xref_buf != nil ? x_b : 0u,
                             umin_buf != nil ? rd_b : 0u,
                             umax_buf != nil ? rd_b : 0u};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 4, ins, i_offs, i_lens,
                                  10);
        if (st != BM_OK) return st;
        for (int i = 0; i < 4; i++) {
            if (i != 1 && bufs_overlap(outs[i], o_offs[i], o_lens[i], ui_buf,
                                       ui_off, u_b)) {
                return BM_ERR_ARG;
            }
        }

        BmRoboticsScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_ilqr_sc(ctx, cb, sc, a_buf, a_off, b_buf, b_off, d_buf,
                            d_off, qd_buf, qd_off, rd_buf, rd_off, qfd_buf,
                            qfd_off, x0_buf, x0_off, xref_buf, xref_off, ui_buf,
                            ui_off, umin_buf, umin_off, umax_buf, umax_off,
                            xo_buf, xo_off, uo_buf, uo_off, co_buf, co_off,
                            sum_buf, sum_off, params, 0u, params->batch);
        if (st == BM_OK) {
            sc.doneSig += 1u;
            [cb encodeSignalEvent:sc.doneEvent value:sc.doneSig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous GPU / AUTO / CPU / Whole-Machine HETERO Entry Points
// ---------------------------------------------------------------------------

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static bm_status check_shared_ilqr_diags(id<MTLBuffer> qd_buf,
                                         id<MTLBuffer> rd_buf,
                                         id<MTLBuffer> qfd_buf,
                                         id<MTLBuffer> umin_buf,
                                         id<MTLBuffer> umax_buf, uint32_t nx,
                                         uint32_t nu)
{
    if (!is_private_buf(qd_buf) && !is_private_buf(qfd_buf)) {
        const float *q = (const float *)qd_buf.contents;
        const float *qf = (const float *)qfd_buf.contents;
        for (uint32_t i = 0u; i < nx; i++) {
            if (!isfinite(q[i]) || !isfinite(qf[i])) return BM_ERR_NONFINITE;
            if (q[i] < 0.0f || q[i] > ROB_MAX_COORD || qf[i] < 0.0f ||
                qf[i] > ROB_MAX_COORD) {
                return BM_ERR_RANGE;
            }
        }
    }
    if (!is_private_buf(rd_buf)) {
        const float *r = (const float *)rd_buf.contents;
        double rmin = 1e30, rmax = 0.0;
        for (uint32_t m = 0u; m < nu; m++) {
            if (!isfinite(r[m])) return BM_ERR_NONFINITE;
            if (r[m] < ROB_MIN_INERTIA_PIV || r[m] > ROB_MAX_COORD) {
                return BM_ERR_RANGE;
            }
            if ((double)r[m] < rmin) rmin = (double)r[m];
            if ((double)r[m] > rmax) rmax = (double)r[m];
        }
        if (rmax / rmin > (double)ROB_MAX_COND_RATIO) return BM_ERR_RANGE;
    }
    if (umin_buf != nil && umax_buf != nil && !is_private_buf(umin_buf) &&
        !is_private_buf(umax_buf)) {
        const float *lo = (const float *)umin_buf.contents;
        const float *hi = (const float *)umax_buf.contents;
        for (uint32_t m = 0u; m < nu; m++) {
            if (!isfinite(lo[m]) || !isfinite(hi[m])) return BM_ERR_NONFINITE;
            if (lo[m] > hi[m] || fabsf(lo[m]) > ROB_MAX_STATE_VAL ||
                fabsf(hi[m]) > ROB_MAX_STATE_VAL) {
                return BM_ERR_RANGE;
            }
        }
    }
    return BM_OK;
}

bm_status bm_gpu_robotics_fk_jac_f32(bm_gpu_robotics *ctx,
                                     const bm_robotics_model *model,
                                     void *q_ptr, void *qd_ptr, void *pos_ptr,
                                     void *rot_ptr, void *vel_ptr,
                                     void *jac_ptr,
                                     const bm_robotics_fk_jac_params *params,
                                     bm_robotics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_fk_jac_params_check(model, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> qd_buf = (__bridge id<MTLBuffer>)qd_ptr;
        id<MTLBuffer> pos_buf = (__bridge id<MTLBuffer>)pos_ptr;
        id<MTLBuffer> rot_buf = (__bridge id<MTLBuffer>)rot_ptr;
        id<MTLBuffer> vel_buf = (__bridge id<MTLBuffer>)vel_ptr;
        id<MTLBuffer> jac_buf = (__bridge id<MTLBuffer>)jac_ptr;
        if (vel_buf != nil && qd_buf == nil) return BM_ERR_ARG;

        const size_t B = (size_t)params->batch;
        const size_t nl = (size_t)model->n_links;
        const size_t nd = (size_t)model->n_dof;
        size_t q_b = 0u, pos_b = 0u, rot_b = 0u, vel_b = 0u, jac_b = 0u;
        if (mul_ov_sz(B * nd, sizeof(float), &q_b) ||
            mul_ov_sz(B * nl * 3u, sizeof(float), &pos_b) ||
            mul_ov_sz(B * nl * 9u, sizeof(float), &rot_b) ||
            mul_ov_sz(B * nl * 6u, sizeof(float), &vel_b) ||
            mul_ov_sz(B * 6u * nd, sizeof(float), &jac_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(q_buf, 0u, q_b, 4u) ||
            (vel_buf != nil && !check_range(qd_buf, 0u, q_b, 4u)) ||
            !check_range(pos_buf, 0u, pos_b, 4u) ||
            !check_range(rot_buf, 0u, rot_b, 4u) ||
            (vel_buf != nil && !check_range(vel_buf, 0u, vel_b, 4u)) ||
            !check_range(jac_buf, 0u, jac_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {pos_buf, rot_buf, vel_buf, jac_buf};
        size_t o_offs[4] = {0u, 0u, 0u, 0u};
        size_t o_lens[4] = {pos_b, rot_b, vel_buf != nil ? vel_b : 0u, jac_b};
        id<MTLBuffer> ins[2] = {q_buf, qd_buf};
        size_t i_offs[2] = {0u, 0u};
        size_t i_lens[2] = {q_b, vel_buf != nil ? q_b : 0u};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 4, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;

        const int any_priv =
            is_private_buf(q_buf) || (vel_buf != nil && is_private_buf(qd_buf)) ||
            is_private_buf(pos_buf) || is_private_buf(rot_buf) ||
            (vel_buf != nil && is_private_buf(vel_buf)) ||
            is_private_buf(jac_buf);
        if ((ctx->mode == BM_ROBOTICS_CPU || ctx->mode == BM_ROBOTICS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_robotics_mode eff =
            resolve_mode(ctx, any_priv, params->batch);
        if (eff == BM_ROBOTICS_CPU) {
            return bm_cpu_robotics_fk_jac_f32(
                model, (const float *)q_buf.contents,
                vel_buf != nil ? (const float *)qd_buf.contents : NULL,
                (float *)pos_buf.contents, (float *)rot_buf.contents,
                vel_buf != nil ? (float *)vel_buf.contents : NULL,
                (float *)jac_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRoboticsScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, ROB_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        if (eff == BM_ROBOTICS_HETERO) {
            uint64_t align = cacheline_step_u64(nl * 12ull);
            align = lcm_u64(align, cacheline_step_u64(nl * 36ull));
            if (vel_buf != nil) {
                align = lcm_u64(align, cacheline_step_u64(nl * 24ull));
            }
            align = lcm_u64(align, cacheline_step_u64(nd * 24ull));
            const uint64_t key =
                shape_key_rob(params->batch, model->n_links, model->n_dof,
                              vel_buf != nil ? 1u : 0u);
            const int cal_wait = want_hetero_cal_wait(ctx, ROB_OP_FK, key);
            const double frac = hetero_choose_frac(
                ctx, ROB_OP_FK, key, (double)params->batch, 0.70);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_robotics_fk_jac_f32(
                    model, (const float *)q_buf.contents,
                    vel_buf != nil ? (const float *)qd_buf.contents : NULL,
                    (float *)pos_buf.contents, (float *)rot_buf.contents,
                    vel_buf != nil ? (float *)vel_buf.contents : NULL,
                    (float *)jac_buf.contents, params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->batch, align, frac);
            if (g > 0u && g < params->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_fk_jac_sc(ctx, cb, sc, model, q_buf, 0u, qd_buf, 0u,
                                      pos_buf, 0u, rot_buf, 0u, vel_buf, 0u,
                                      jac_buf, 0u, sc->_sh[ROB_SC_SH_STAT], 0u,
                                      params, 0u, g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_robotics_fk_jac_range(
                    model, (const float *)q_buf.contents,
                    vel_buf != nil ? (const float *)qd_buf.contents : NULL,
                    (float *)pos_buf.contents, (float *)rot_buf.contents,
                    vel_buf != nil ? (float *)vel_buf.contents : NULL,
                    (float *)jac_buf.contents, params, g, params->batch);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                }
                bm_status fst = merge_err(gst, cst);
                if (cal_wait && fst == BM_OK && gpu_ns > 0.0) {
                    uint64_t lns = measure_gpu_launch_ns(
                        cb, wall, (uint64_t)gpu_ns, cpu_ns);
                    hetero_record(ctx, ROB_OP_FK, key, (double)g,
                                  (double)(params->batch - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns);
                }
                if (fst == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_batch = g;
                    info->cpu_batch = params->batch - g;
                    info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        // Pure GPU path (covers GPU, AUTO >= thresh or private, and small HETERO fallback).
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_fk_jac_sc(ctx, cb, sc, model, q_buf, 0u, qd_buf, 0u,
                              pos_buf, 0u, rot_buf, 0u, vel_buf, 0u, jac_buf,
                              0u, sc->_sh[ROB_SC_SH_STAT], 0u, params, 0u,
                              params->batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_batch = params->batch;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_robotics_rnea_f32(bm_gpu_robotics *ctx,
                                   const bm_robotics_model *model, void *q_ptr,
                                   void *qd_ptr, void *qdd_ptr, void *fext_ptr,
                                   void *tau_ptr,
                                   const bm_robotics_rnea_params *params,
                                   bm_robotics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_rnea_params_check(model, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> qd_buf = (__bridge id<MTLBuffer>)qd_ptr;
        id<MTLBuffer> qdd_buf = (__bridge id<MTLBuffer>)qdd_ptr;
        id<MTLBuffer> fext_buf = (__bridge id<MTLBuffer>)fext_ptr;
        id<MTLBuffer> tau_buf = (__bridge id<MTLBuffer>)tau_ptr;
        const size_t B = (size_t)params->batch;
        const size_t nl = (size_t)model->n_links;
        const size_t nd = (size_t)model->n_dof;
        size_t v_b = 0u, f_b = 0u;
        if (mul_ov_sz(B * nd, sizeof(float), &v_b) ||
            mul_ov_sz(B * nl * 6u, sizeof(float), &f_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(q_buf, 0u, v_b, 4u) ||
            !check_range(qd_buf, 0u, v_b, 4u) ||
            !check_range(qdd_buf, 0u, v_b, 4u) ||
            (fext_buf != nil && !check_range(fext_buf, 0u, f_b, 4u)) ||
            !check_range(tau_buf, 0u, v_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {tau_buf};
        size_t o_offs[1] = {0u}, o_lens[1] = {v_b};
        id<MTLBuffer> ins[4] = {q_buf, qd_buf, qdd_buf, fext_buf};
        size_t i_offs[4] = {0u, 0u, 0u, 0u};
        size_t i_lens[4] = {v_b, v_b, v_b, fext_buf != nil ? f_b : 0u};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 1, ins, i_offs, i_lens,
                                  4);
        if (st != BM_OK) return st;

        const int any_priv =
            is_private_buf(q_buf) || is_private_buf(qd_buf) ||
            is_private_buf(qdd_buf) ||
            (fext_buf != nil && is_private_buf(fext_buf)) ||
            is_private_buf(tau_buf);
        if ((ctx->mode == BM_ROBOTICS_CPU || ctx->mode == BM_ROBOTICS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_robotics_mode eff =
            resolve_mode(ctx, any_priv, params->batch);
        if (eff == BM_ROBOTICS_CPU) {
            return bm_cpu_robotics_rnea_f32(
                model, (const float *)q_buf.contents,
                (const float *)qd_buf.contents, (const float *)qdd_buf.contents,
                fext_buf != nil ? (const float *)fext_buf.contents : NULL,
                (float *)tau_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRoboticsScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, ROB_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        if (eff == BM_ROBOTICS_HETERO) {
            const uint64_t align = cacheline_step_u64(nd * 4ull);
            const uint64_t key =
                shape_key_rob(params->batch, model->n_links, model->n_dof,
                              fext_buf != nil ? 1u : 0u);
            const int cal_wait = want_hetero_cal_wait(ctx, ROB_OP_RNEA, key);
            const double frac = hetero_choose_frac(
                ctx, ROB_OP_RNEA, key, (double)params->batch, 0.72);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_robotics_rnea_f32(
                    model, (const float *)q_buf.contents,
                    (const float *)qd_buf.contents,
                    (const float *)qdd_buf.contents,
                    fext_buf != nil ? (const float *)fext_buf.contents : NULL,
                    (float *)tau_buf.contents, params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->batch, align, frac);
            if (g > 0u && g < params->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_rnea_sc(ctx, cb, sc, model, q_buf, 0u, qd_buf, 0u,
                                    qdd_buf, 0u, fext_buf, 0u, tau_buf, 0u,
                                    sc->_sh[ROB_SC_SH_STAT], 0u, 0u, g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_robotics_rnea_range(
                    model, (const float *)q_buf.contents,
                    (const float *)qd_buf.contents,
                    (const float *)qdd_buf.contents,
                    fext_buf != nil ? (const float *)fext_buf.contents : NULL,
                    (float *)tau_buf.contents, params, g, params->batch);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                }
                bm_status fst = merge_err(gst, cst);
                if (cal_wait && fst == BM_OK && gpu_ns > 0.0) {
                    uint64_t lns = measure_gpu_launch_ns(
                        cb, wall, (uint64_t)gpu_ns, cpu_ns);
                    hetero_record(ctx, ROB_OP_RNEA, key, (double)g,
                                  (double)(params->batch - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns);
                }
                if (fst == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_batch = g;
                    info->cpu_batch = params->batch - g;
                    info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_rnea_sc(ctx, cb, sc, model, q_buf, 0u, qd_buf, 0u, qdd_buf,
                            0u, fext_buf, 0u, tau_buf, 0u,
                            sc->_sh[ROB_SC_SH_STAT], 0u, 0u, params->batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_batch = params->batch;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_robotics_crba_f32(bm_gpu_robotics *ctx,
                                   const bm_robotics_model *model, void *q_ptr,
                                   void *m_ptr,
                                   const bm_robotics_crba_params *params,
                                   bm_robotics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_crba_params_check(model, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> m_buf = (__bridge id<MTLBuffer>)m_ptr;
        const size_t B = (size_t)params->batch;
        const size_t nd = (size_t)model->n_dof;
        size_t q_b = 0u, m_b = 0u;
        if (mul_ov_sz(B * nd, sizeof(float), &q_b) ||
            mul_ov_sz(B * nd * nd, sizeof(float), &m_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(q_buf, 0u, q_b, 4u) ||
            !check_range(m_buf, 0u, m_b, 4u) ||
            bufs_overlap(m_buf, 0u, m_b, q_buf, 0u, q_b)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(q_buf) || is_private_buf(m_buf);
        if ((ctx->mode == BM_ROBOTICS_CPU || ctx->mode == BM_ROBOTICS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_robotics_mode eff =
            resolve_mode(ctx, any_priv, params->batch);
        if (eff == BM_ROBOTICS_CPU) {
            return bm_cpu_robotics_crba_f32(model, (const float *)q_buf.contents,
                                            (float *)m_buf.contents, params,
                                            info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRoboticsScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, ROB_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        if (eff == BM_ROBOTICS_HETERO) {
            const uint64_t align = cacheline_step_u64(nd * nd * 4ull);
            const uint64_t key =
                shape_key_rob(params->batch, model->n_links, model->n_dof, 0u);
            const int cal_wait = want_hetero_cal_wait(ctx, ROB_OP_CRBA, key);
            const double frac = hetero_choose_frac(
                ctx, ROB_OP_CRBA, key, (double)params->batch, 0.78);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_robotics_crba_f32(
                    model, (const float *)q_buf.contents,
                    (float *)m_buf.contents, params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->batch, align, frac);
            if (g > 0u && g < params->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_crba_sc(ctx, cb, sc, model, q_buf, 0u, m_buf, 0u,
                                    sc->_sh[ROB_SC_SH_STAT], 0u, 0u, g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_robotics_crba_range(
                    model, (const float *)q_buf.contents,
                    (float *)m_buf.contents, params, g, params->batch);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                }
                bm_status fst = merge_err(gst, cst);
                if (cal_wait && fst == BM_OK && gpu_ns > 0.0) {
                    uint64_t lns = measure_gpu_launch_ns(
                        cb, wall, (uint64_t)gpu_ns, cpu_ns);
                    hetero_record(ctx, ROB_OP_CRBA, key, (double)g,
                                  (double)(params->batch - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns);
                }
                if (fst == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_batch = g;
                    info->cpu_batch = params->batch - g;
                    info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_crba_sc(ctx, cb, sc, model, q_buf, 0u, m_buf, 0u,
                            sc->_sh[ROB_SC_SH_STAT], 0u, 0u, params->batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_batch = params->batch;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_robotics_aba_f32(bm_gpu_robotics *ctx,
                                  const bm_robotics_model *model, void *q_ptr,
                                  void *qd_ptr, void *tau_ptr, void *fext_ptr,
                                  void *qdd_ptr,
                                  const bm_robotics_aba_params *params,
                                  bm_robotics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_aba_params_check(model, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> q_buf = (__bridge id<MTLBuffer>)q_ptr;
        id<MTLBuffer> qd_buf = (__bridge id<MTLBuffer>)qd_ptr;
        id<MTLBuffer> tau_buf = (__bridge id<MTLBuffer>)tau_ptr;
        id<MTLBuffer> fext_buf = (__bridge id<MTLBuffer>)fext_ptr;
        id<MTLBuffer> qdd_buf = (__bridge id<MTLBuffer>)qdd_ptr;
        const size_t B = (size_t)params->batch;
        const size_t nl = (size_t)model->n_links;
        const size_t nd = (size_t)model->n_dof;
        size_t v_b = 0u, f_b = 0u;
        if (mul_ov_sz(B * nd, sizeof(float), &v_b) ||
            mul_ov_sz(B * nl * 6u, sizeof(float), &f_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(q_buf, 0u, v_b, 4u) ||
            !check_range(qd_buf, 0u, v_b, 4u) ||
            !check_range(tau_buf, 0u, v_b, 4u) ||
            (fext_buf != nil && !check_range(fext_buf, 0u, f_b, 4u)) ||
            !check_range(qdd_buf, 0u, v_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {qdd_buf};
        size_t o_offs[1] = {0u}, o_lens[1] = {v_b};
        id<MTLBuffer> ins[4] = {q_buf, qd_buf, tau_buf, fext_buf};
        size_t i_offs[4] = {0u, 0u, 0u, 0u};
        size_t i_lens[4] = {v_b, v_b, v_b, fext_buf != nil ? f_b : 0u};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 1, ins, i_offs, i_lens,
                                  4);
        if (st != BM_OK) return st;

        const int any_priv =
            is_private_buf(q_buf) || is_private_buf(qd_buf) ||
            is_private_buf(tau_buf) ||
            (fext_buf != nil && is_private_buf(fext_buf)) ||
            is_private_buf(qdd_buf);
        if ((ctx->mode == BM_ROBOTICS_CPU || ctx->mode == BM_ROBOTICS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_robotics_mode eff =
            resolve_mode(ctx, any_priv, params->batch);
        if (eff == BM_ROBOTICS_CPU) {
            return bm_cpu_robotics_aba_f32(
                model, (const float *)q_buf.contents,
                (const float *)qd_buf.contents, (const float *)tau_buf.contents,
                fext_buf != nil ? (const float *)fext_buf.contents : NULL,
                (float *)qdd_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRoboticsScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, ROB_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        if (eff == BM_ROBOTICS_HETERO) {
            const uint64_t align = cacheline_step_u64(nd * 4ull);
            const uint64_t key =
                shape_key_rob(params->batch, model->n_links, model->n_dof,
                              fext_buf != nil ? 1u : 0u);
            const int cal_wait = want_hetero_cal_wait(ctx, ROB_OP_ABA, key);
            const double frac = hetero_choose_frac(
                ctx, ROB_OP_ABA, key, (double)params->batch, 0.72);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_robotics_aba_f32(
                    model, (const float *)q_buf.contents,
                    (const float *)qd_buf.contents,
                    (const float *)tau_buf.contents,
                    fext_buf != nil ? (const float *)fext_buf.contents : NULL,
                    (float *)qdd_buf.contents, params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->batch, align, frac);
            if (g > 0u && g < params->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_aba_sc(ctx, cb, sc, model, q_buf, 0u, qd_buf, 0u,
                                   tau_buf, 0u, fext_buf, 0u, qdd_buf, 0u,
                                   sc->_sh[ROB_SC_SH_STAT], 0u, 0u, g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_robotics_aba_range(
                    model, (const float *)q_buf.contents,
                    (const float *)qd_buf.contents,
                    (const float *)tau_buf.contents,
                    fext_buf != nil ? (const float *)fext_buf.contents : NULL,
                    (float *)qdd_buf.contents, params, g, params->batch);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                }
                bm_status fst = merge_err(gst, cst);
                if (cal_wait && fst == BM_OK && gpu_ns > 0.0) {
                    uint64_t lns = measure_gpu_launch_ns(
                        cb, wall, (uint64_t)gpu_ns, cpu_ns);
                    hetero_record(ctx, ROB_OP_ABA, key, (double)g,
                                  (double)(params->batch - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns);
                }
                if (fst == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_batch = g;
                    info->cpu_batch = params->batch - g;
                    info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_aba_sc(ctx, cb, sc, model, q_buf, 0u, qd_buf, 0u, tau_buf,
                           0u, fext_buf, 0u, qdd_buf, 0u,
                           sc->_sh[ROB_SC_SH_STAT], 0u, 0u, params->batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_batch = params->batch;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_robotics_step_contact_f32(
    bm_gpu_robotics *ctx, const bm_robotics_model *model, void *q_in_ptr,
    void *qd_in_ptr, void *tau_ptr, void *hf_ptr, void *q_out_ptr,
    void *qd_out_ptr, void *lam_ptr, void *act_ptr,
    const bm_robotics_contact_params *params, bm_robotics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_contact_params_check(model, params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> q_in_buf = (__bridge id<MTLBuffer>)q_in_ptr;
        id<MTLBuffer> qd_in_buf = (__bridge id<MTLBuffer>)qd_in_ptr;
        id<MTLBuffer> tau_buf = (__bridge id<MTLBuffer>)tau_ptr;
        id<MTLBuffer> hf_buf = (__bridge id<MTLBuffer>)hf_ptr;
        id<MTLBuffer> q_out_buf = (__bridge id<MTLBuffer>)q_out_ptr;
        id<MTLBuffer> qd_out_buf = (__bridge id<MTLBuffer>)qd_out_ptr;
        id<MTLBuffer> lam_buf = (__bridge id<MTLBuffer>)lam_ptr;
        id<MTLBuffer> act_buf = (__bridge id<MTLBuffer>)act_ptr;
        if (params->terrain == BM_ROBOTICS_TERRAIN_HEIGHTFIELD &&
            hf_buf == nil) {
            return BM_ERR_ARG;
        }
        const size_t B = (size_t)params->batch;
        const size_t nd = (size_t)model->n_dof;
        size_t v_b = 0u, lam_b = 0u, act_b = 0u, hf_b = 0u;
        if (mul_ov_sz(B * nd, sizeof(float), &v_b) ||
            mul_ov_sz(B * (size_t)params->n_spheres * 3u, sizeof(float),
                      &lam_b) ||
            mul_ov_sz(B, sizeof(uint32_t), &act_b)) {
            return BM_ERR_RANGE;
        }
        if (params->terrain == BM_ROBOTICS_TERRAIN_HEIGHTFIELD &&
            mul_ov_sz((size_t)params->hf_nx * params->hf_ny, sizeof(float),
                      &hf_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(q_in_buf, 0u, v_b, 4u) ||
            !check_range(qd_in_buf, 0u, v_b, 4u) ||
            !check_range(tau_buf, 0u, v_b, 4u) ||
            (hf_b > 0u && !check_range(hf_buf, 0u, hf_b, 4u)) ||
            !check_range(q_out_buf, 0u, v_b, 4u) ||
            !check_range(qd_out_buf, 0u, v_b, 4u) ||
            (lam_buf != nil && lam_b > 0u &&
             !check_range(lam_buf, 0u, lam_b, 4u)) ||
            (act_buf != nil && !check_range(act_buf, 0u, act_b, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(q_out_buf, 0u, v_b, qd_in_buf, 0u, v_b) ||
            bufs_overlap(qd_out_buf, 0u, v_b, q_in_buf, 0u, v_b) ||
            bufs_overlap(q_out_buf, 0u, v_b, qd_out_buf, 0u, v_b)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {q_out_buf, qd_out_buf, lam_buf, act_buf};
        size_t o_offs[4] = {0u, 0u, 0u, 0u};
        size_t o_lens[4] = {v_b, v_b, lam_buf != nil ? lam_b : 0u,
                            act_buf != nil ? act_b : 0u};
        id<MTLBuffer> ins[2] = {tau_buf, hf_buf};
        size_t i_offs[2] = {0u, 0u}, i_lens[2] = {v_b, hf_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 4, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;
        for (int i = 2; i < 4; i++) {
            if (bufs_overlap(outs[i], 0u, o_lens[i], q_in_buf, 0u, v_b) ||
                bufs_overlap(outs[i], 0u, o_lens[i], qd_in_buf, 0u, v_b)) {
                return BM_ERR_ARG;
            }
        }

        const int any_priv =
            is_private_buf(q_in_buf) || is_private_buf(qd_in_buf) ||
            is_private_buf(tau_buf) ||
            (hf_b > 0u && is_private_buf(hf_buf)) || is_private_buf(q_out_buf) ||
            is_private_buf(qd_out_buf) ||
            (lam_buf != nil && is_private_buf(lam_buf)) ||
            (act_buf != nil && is_private_buf(act_buf));
        if ((ctx->mode == BM_ROBOTICS_CPU || ctx->mode == BM_ROBOTICS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        const bm_robotics_mode eff =
            resolve_mode(ctx, any_priv, params->batch);
        if (eff == BM_ROBOTICS_CPU) {
            return bm_cpu_robotics_step_contact_f32(
                model, (const float *)q_in_buf.contents,
                (const float *)qd_in_buf.contents,
                (const float *)tau_buf.contents,
                hf_b > 0u ? (const float *)hf_buf.contents : NULL,
                (float *)q_out_buf.contents, (float *)qd_out_buf.contents,
                lam_buf != nil ? (float *)lam_buf.contents : NULL,
                act_buf != nil ? (uint32_t *)act_buf.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRoboticsScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, ROB_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        if (eff == BM_ROBOTICS_HETERO) {
            uint64_t align = cacheline_step_u64(nd * 4ull);
            if (lam_buf != nil && params->n_spheres > 0u) {
                align = lcm_u64(align,
                                cacheline_step_u64(params->n_spheres * 12ull));
            }
            if (act_buf != nil) align = lcm_u64(align, 32ull);
            const uint64_t key =
                shape_key_rob(params->batch, model->n_dof, params->n_steps,
                              params->n_spheres);
            const int cal_wait =
                want_hetero_cal_wait(ctx, ROB_OP_CONTACT, key);
            const double frac = hetero_choose_frac(
                ctx, ROB_OP_CONTACT, key, (double)params->batch, 0.75);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_robotics_step_contact_f32(
                    model, (const float *)q_in_buf.contents,
                    (const float *)qd_in_buf.contents,
                    (const float *)tau_buf.contents,
                    hf_b > 0u ? (const float *)hf_buf.contents : NULL,
                    (float *)q_out_buf.contents, (float *)qd_out_buf.contents,
                    lam_buf != nil ? (float *)lam_buf.contents : NULL,
                    act_buf != nil ? (uint32_t *)act_buf.contents : NULL,
                    params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->batch, align, frac);
            if (g > 0u && g < params->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_step_contact_sc(
                    ctx, cb, sc, model, q_in_buf, 0u, qd_in_buf, 0u, tau_buf,
                    0u, hf_buf, 0u, q_out_buf, 0u, qd_out_buf, 0u, lam_buf, 0u,
                    act_buf, 0u, sc->_sh[ROB_SC_SH_STAT], 0u, params, 0u, g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                uint32_t cpu_act = 0u;
                bm_status cst = bm_cpu_robotics_step_contact_range(
                    model, (const float *)q_in_buf.contents,
                    (const float *)qd_in_buf.contents,
                    (const float *)tau_buf.contents,
                    hf_b > 0u ? (const float *)hf_buf.contents : NULL,
                    (float *)q_out_buf.contents, (float *)qd_out_buf.contents,
                    lam_buf != nil ? (float *)lam_buf.contents : NULL,
                    act_buf != nil ? (uint32_t *)act_buf.contents : NULL,
                    params, g, params->batch, &cpu_act);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                uint32_t gpu_act = 0u;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                    gpu_act = (uint32_t)llroundf(stat[0]);
                }
                bm_status fst = merge_err(gst, cst);
                if (cal_wait && fst == BM_OK && gpu_ns > 0.0) {
                    uint64_t lns = measure_gpu_launch_ns(
                        cb, wall, (uint64_t)gpu_ns, cpu_ns);
                    hetero_record(ctx, ROB_OP_CONTACT, key, (double)g,
                                  (double)(params->batch - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns);
                }
                if (fst == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_batch = g;
                    info->cpu_batch = params->batch - g;
                    info->active_contacts_total = gpu_act + cpu_act;
                    info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_step_contact_sc(ctx, cb, sc, model, q_in_buf, 0u, qd_in_buf,
                                    0u, tau_buf, 0u, hf_buf, 0u, q_out_buf, 0u,
                                    qd_out_buf, 0u, lam_buf, 0u, act_buf, 0u,
                                    sc->_sh[ROB_SC_SH_STAT], 0u, params, 0u,
                                    params->batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        uint32_t gpu_act = 0u;
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
            gpu_act = (uint32_t)llroundf(stat[0]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_batch = params->batch;
            info->active_contacts_total = gpu_act;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_robotics_ilqr_f32(
    bm_gpu_robotics *ctx, void *a_ptr, void *b_ptr, void *d_ptr, void *qd_ptr,
    void *rd_ptr, void *qfd_ptr, void *x0_ptr, void *xref_ptr, void *ui_ptr,
    void *umin_ptr, void *umax_ptr, void *xo_ptr, void *uo_ptr, void *co_ptr,
    const bm_robotics_ilqr_params *params, bm_robotics_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_robotics_ilqr_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> a_buf = (__bridge id<MTLBuffer>)a_ptr;
        id<MTLBuffer> b_buf = (__bridge id<MTLBuffer>)b_ptr;
        id<MTLBuffer> d_buf = (__bridge id<MTLBuffer>)d_ptr;
        id<MTLBuffer> qd_buf = (__bridge id<MTLBuffer>)qd_ptr;
        id<MTLBuffer> rd_buf = (__bridge id<MTLBuffer>)rd_ptr;
        id<MTLBuffer> qfd_buf = (__bridge id<MTLBuffer>)qfd_ptr;
        id<MTLBuffer> x0_buf = (__bridge id<MTLBuffer>)x0_ptr;
        id<MTLBuffer> xref_buf = (__bridge id<MTLBuffer>)xref_ptr;
        id<MTLBuffer> ui_buf = (__bridge id<MTLBuffer>)ui_ptr;
        id<MTLBuffer> umin_buf = (__bridge id<MTLBuffer>)umin_ptr;
        id<MTLBuffer> umax_buf = (__bridge id<MTLBuffer>)umax_ptr;
        id<MTLBuffer> xo_buf = (__bridge id<MTLBuffer>)xo_ptr;
        id<MTLBuffer> uo_buf = (__bridge id<MTLBuffer>)uo_ptr;
        id<MTLBuffer> co_buf = (__bridge id<MTLBuffer>)co_ptr;
        if ((umin_buf == nil) != (umax_buf == nil)) return BM_ERR_ARG;

        const size_t B = (size_t)params->batch;
        const size_t nx = (size_t)params->n_x;
        const size_t nu = (size_t)params->n_u;
        const size_t T = (size_t)params->horizon;
        size_t a_b = 0u, b_b = 0u, d_b = 0u, x0_b = 0u, x_b = 0u, u_b = 0u,
               c_b = 0u;
        const size_t qd_b = nx * sizeof(float);
        const size_t rd_b = nu * sizeof(float);
        if (mul_ov_sz(B * nx * nx, sizeof(float), &a_b) ||
            mul_ov_sz(B * nx * nu, sizeof(float), &b_b) ||
            mul_ov_sz(B * nx, sizeof(float), &d_b) ||
            mul_ov_sz(B * nx, sizeof(float), &x0_b) ||
            mul_ov_sz(B * (T + 1u) * nx, sizeof(float), &x_b) ||
            mul_ov_sz(B * T * nu, sizeof(float), &u_b) ||
            mul_ov_sz(B, sizeof(float), &c_b)) {
            return BM_ERR_RANGE;
        }
        if (!check_range(a_buf, 0u, a_b, 4u) ||
            !check_range(b_buf, 0u, b_b, 4u) ||
            (d_buf != nil && !check_range(d_buf, 0u, d_b, 4u)) ||
            !check_range(qd_buf, 0u, qd_b, 4u) ||
            !check_range(rd_buf, 0u, rd_b, 4u) ||
            !check_range(qfd_buf, 0u, qd_b, 4u) ||
            !check_range(x0_buf, 0u, x0_b, 4u) ||
            (xref_buf != nil && !check_range(xref_buf, 0u, x_b, 4u)) ||
            !check_range(ui_buf, 0u, u_b, 4u) ||
            (umin_buf != nil && !check_range(umin_buf, 0u, rd_b, 4u)) ||
            (umax_buf != nil && !check_range(umax_buf, 0u, rd_b, 4u)) ||
            !check_range(xo_buf, 0u, x_b, 4u) ||
            !check_range(uo_buf, 0u, u_b, 4u) ||
            (co_buf != nil && !check_range(co_buf, 0u, c_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {xo_buf, uo_buf, co_buf};
        size_t o_offs[3] = {0u, 0u, 0u};
        size_t o_lens[3] = {x_b, u_b, co_buf != nil ? c_b : 0u};
        id<MTLBuffer> ins[10] = {a_buf,  b_buf, d_buf,    qd_buf,   rd_buf,
                                 qfd_buf, x0_buf, xref_buf, umin_buf, umax_buf};
        size_t i_offs[10] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        size_t i_lens[10] = {a_b,
                             b_b,
                             d_buf != nil ? d_b : 0u,
                             qd_b,
                             rd_b,
                             qd_b,
                             x0_b,
                             xref_buf != nil ? x_b : 0u,
                             umin_buf != nil ? rd_b : 0u,
                             umax_buf != nil ? rd_b : 0u};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 3, ins, i_offs, i_lens,
                                  10);
        if (st != BM_OK) return st;
        if (bufs_overlap(xo_buf, 0u, x_b, ui_buf, 0u, u_b) ||
            (co_buf != nil && bufs_overlap(co_buf, 0u, c_b, ui_buf, 0u, u_b))) {
            return BM_ERR_ARG;
        }

        const int any_priv =
            is_private_buf(a_buf) || is_private_buf(b_buf) ||
            (d_buf != nil && is_private_buf(d_buf)) || is_private_buf(qd_buf) ||
            is_private_buf(rd_buf) || is_private_buf(qfd_buf) ||
            is_private_buf(x0_buf) ||
            (xref_buf != nil && is_private_buf(xref_buf)) ||
            is_private_buf(ui_buf) ||
            (umin_buf != nil && is_private_buf(umin_buf)) ||
            (umax_buf != nil && is_private_buf(umax_buf)) ||
            is_private_buf(xo_buf) || is_private_buf(uo_buf) ||
            (co_buf != nil && is_private_buf(co_buf));
        if ((ctx->mode == BM_ROBOTICS_CPU || ctx->mode == BM_ROBOTICS_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }

        // Validate small shared diagonal/bound buffers up front for CPU/GPU parity.
        st = check_shared_ilqr_diags(qd_buf, rd_buf, qfd_buf, umin_buf,
                                     umax_buf, params->n_x, params->n_u);
        if (st != BM_OK) return st;

        const bm_robotics_mode eff =
            resolve_mode(ctx, any_priv, params->batch);
        if (eff == BM_ROBOTICS_CPU) {
            return bm_cpu_robotics_ilqr_f32(
                (const float *)a_buf.contents, (const float *)b_buf.contents,
                d_buf != nil ? (const float *)d_buf.contents : NULL,
                (const float *)qd_buf.contents, (const float *)rd_buf.contents,
                (const float *)qfd_buf.contents, (const float *)x0_buf.contents,
                xref_buf != nil ? (const float *)xref_buf.contents : NULL,
                (const float *)ui_buf.contents,
                umin_buf != nil ? (const float *)umin_buf.contents : NULL,
                umax_buf != nil ? (const float *)umax_buf.contents : NULL,
                (float *)xo_buf.contents, (float *)uo_buf.contents,
                co_buf != nil ? (float *)co_buf.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRoboticsScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, ROB_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }
        if (eff == BM_ROBOTICS_HETERO) {
            uint64_t align = cacheline_step_u64((T + 1ull) * nx * 4ull);
            align = lcm_u64(align, cacheline_step_u64(T * nu * 4ull));
            if (co_buf != nil) align = lcm_u64(align, 32ull);
            const uint64_t key = shape_key_rob(params->batch, params->n_x,
                                               params->n_u, params->horizon);
            const int cal_wait = want_hetero_cal_wait(ctx, ROB_OP_ILQR, key);
            const double frac = hetero_choose_frac(
                ctx, ROB_OP_ILQR, key, (double)params->batch, 0.78);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_robotics_ilqr_f32(
                    (const float *)a_buf.contents, (const float *)b_buf.contents,
                    d_buf != nil ? (const float *)d_buf.contents : NULL,
                    (const float *)qd_buf.contents,
                    (const float *)rd_buf.contents,
                    (const float *)qfd_buf.contents,
                    (const float *)x0_buf.contents,
                    xref_buf != nil ? (const float *)xref_buf.contents : NULL,
                    (const float *)ui_buf.contents,
                    umin_buf != nil ? (const float *)umin_buf.contents : NULL,
                    umax_buf != nil ? (const float *)umax_buf.contents : NULL,
                    (float *)xo_buf.contents, (float *)uo_buf.contents,
                    co_buf != nil ? (float *)co_buf.contents : NULL, params,
                    info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->batch, align, frac);
            if (g > 0u && g < params->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_ilqr_sc(
                    ctx, cb, sc, a_buf, 0u, b_buf, 0u, d_buf, 0u, qd_buf, 0u,
                    rd_buf, 0u, qfd_buf, 0u, x0_buf, 0u, xref_buf, 0u, ui_buf,
                    0u, umin_buf, 0u, umax_buf, 0u, xo_buf, 0u, uo_buf, 0u,
                    co_buf, 0u, sc->_sh[ROB_SC_SH_STAT], 0u, params, 0u, g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                double cpu_csum = 0.0;
                uint32_t cpu_conv = 0u;
                bm_status cst = bm_cpu_robotics_ilqr_range(
                    (const float *)a_buf.contents, (const float *)b_buf.contents,
                    d_buf != nil ? (const float *)d_buf.contents : NULL,
                    (const float *)qd_buf.contents,
                    (const float *)rd_buf.contents,
                    (const float *)qfd_buf.contents,
                    (const float *)x0_buf.contents,
                    xref_buf != nil ? (const float *)xref_buf.contents : NULL,
                    (const float *)ui_buf.contents,
                    umin_buf != nil ? (const float *)umin_buf.contents : NULL,
                    umax_buf != nil ? (const float *)umax_buf.contents : NULL,
                    (float *)xo_buf.contents, (float *)uo_buf.contents,
                    co_buf != nil ? (float *)co_buf.contents : NULL, params, g,
                    params->batch, &cpu_csum, &cpu_conv);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                double gpu_csum = 0.0;
                uint32_t gpu_conv = 0u;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                    gpu_csum = (double)stat[0] * (double)g;
                    gpu_conv = (uint32_t)llroundf(stat[2]);
                }
                bm_status fst = merge_err(gst, cst);
                if (cal_wait && fst == BM_OK && gpu_ns > 0.0) {
                    uint64_t lns = measure_gpu_launch_ns(
                        cb, wall, (uint64_t)gpu_ns, cpu_ns);
                    hetero_record(ctx, ROB_OP_ILQR, key, (double)g,
                                  (double)(params->batch - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns);
                }
                if (fst == BM_OK && info != NULL) {
                    memset(info, 0, sizeof *info);
                    info->gpu_batch = g;
                    info->cpu_batch = params->batch - g;
                    info->converged_count = gpu_conv + cpu_conv;
                    info->mean_cost =
                        (gpu_csum + cpu_csum) / (double)params->batch;
                    info->gpu_ns = gpu_ns;
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_ilqr_sc(ctx, cb, sc, a_buf, 0u, b_buf, 0u, d_buf, 0u,
                            qd_buf, 0u, rd_buf, 0u, qfd_buf, 0u, x0_buf, 0u,
                            xref_buf, 0u, ui_buf, 0u, umin_buf, 0u, umax_buf,
                            0u, xo_buf, 0u, uo_buf, 0u, co_buf, 0u,
                            sc->_sh[ROB_SC_SH_STAT], 0u, params, 0u,
                            params->batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        double mean_cost = 0.0;
        uint32_t conv = 0u;
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[ROB_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
            mean_cost = (double)stat[0];
            conv = (uint32_t)llroundf(stat[2]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_batch = params->batch;
            info->converged_count = conv;
            info->mean_cost = mean_cost;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
