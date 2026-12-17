// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/robotics.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON articulated rigid-body dynamics (FK, geometric
// Jacobian, RNEA, CRBA, O(N) ABA), multi-step PGS Coulomb contact LCP physics,
// and batched finite-horizon iLQR trajectory optimization engine. Emits zero
// SVE/SME instructions.

#define ROB_CPU_SCRATCH_SLOTS 4u
#define ROB_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define ROB_MAX_COORD 1.0e6f
#define ROB_MIN_MASS 1.0e-6f
#define ROB_MAX_MASS 1.0e6f
#define ROB_MIN_INERTIA_PIV 1.0e-9f
#define ROB_MAX_COND_RATIO 1.0e8f
#define ROB_MAX_STATE_VAL 1.0e12f

// ---------------------------------------------------------------------------
// Thread Detection & Bounded Global CPU Scratch Pool (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_rob_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_rob_pcores = 1u;

static void detect_rob_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_ROBOTICS_MAX_THREADS) cores = BM_ROBOTICS_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_rob_pcores = cores;
}

static uint32_t rob_pcores(void)
{
    pthread_once(&g_rob_pcores_once, detect_rob_pcores);
    return g_rob_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? rob_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct rob_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} rob_scratch_slot;

static pthread_mutex_t g_rob_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static rob_scratch_slot g_rob_scratch[ROB_CPU_SCRATCH_SLOTS];
static size_t g_rob_scratch_total = 0u;

static void *rob_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= ROB_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_rob_scratch_lock);
        for (uint32_t i = 0u; i < ROB_CPU_SCRATCH_SLOTS; i++) {
            if (!g_rob_scratch[i].in_use && g_rob_scratch[i].cap >= bytes) {
                g_rob_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_rob_scratch[i].ptr;
                pthread_mutex_unlock(&g_rob_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < ROB_CPU_SCRATCH_SLOTS; i++) {
            if (!g_rob_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_rob_scratch[i].cap;
                if (g_rob_scratch_total - cur_cap + new_cap <=
                    ROB_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_rob_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_rob_scratch_lock);
                        return NULL;
                    }
                    g_rob_scratch_total =
                        g_rob_scratch_total - cur_cap + new_cap;
                    g_rob_scratch[i].ptr = np;
                    g_rob_scratch[i].cap = new_cap;
                    g_rob_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_rob_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_rob_scratch_lock);
    }
    return malloc(bytes);
}

static void rob_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_rob_scratch_lock);
        g_rob_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_rob_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_robotics_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_rob_scratch_lock);
    for (uint32_t i = 0u; i < ROB_CPU_SCRATCH_SLOTS; i++) {
        free(g_rob_scratch[i].ptr);
        g_rob_scratch[i].ptr = NULL;
        g_rob_scratch[i].cap = 0u;
        g_rob_scratch[i].in_use = 0;
    }
    g_rob_scratch_total = 0u;
    pthread_mutex_unlock(&g_rob_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Aliasing & Pure Model / Parameter Validators
// ---------------------------------------------------------------------------

static inline int mul_ov_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ptrs_overlap(const void *a, size_t a_bytes, const void *b,
                               size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) return 0;
    const uintptr_t ua = (uintptr_t)a;
    const uintptr_t ub = (uintptr_t)b;
    const uintptr_t ea = (ua <= UINTPTR_MAX - a_bytes) ? (ua + a_bytes) : UINTPTR_MAX;
    const uintptr_t eb = (ub <= UINTPTR_MAX - b_bytes) ? (ub + b_bytes) : UINTPTR_MAX;
    return ua < eb && ub < ea;
}

static inline int ptrs_partial_overlap(const void *a, const void *b,
                                       size_t bytes)
{
    if (a == NULL || b == NULL || bytes == 0u || a == b) return 0;
    return ptrs_overlap(a, bytes, b, bytes);
}

static inline uint32_t joint_dof(bm_robotics_joint_type jt)
{
    if (jt == BM_ROBOTICS_JOINT_FIXED) return 0u;
    if (jt == BM_ROBOTICS_JOINT_FREE) return 6u;
    return 1u;
}

static inline int valid_joint(bm_robotics_joint_type jt)
{
    return jt >= BM_ROBOTICS_JOINT_REVOLUTE_X && jt <= BM_ROBOTICS_JOINT_FREE;
}

bm_status bm_robotics_model_dof_count(const bm_robotics_model *model,
                                      uint32_t *n_dof_out)
{
    if (model == NULL || n_dof_out == NULL) return BM_ERR_ARG;
    if (model->n_links == 0u || model->n_links > BM_ROBOTICS_MAX_LINKS) {
        return BM_ERR_RANGE;
    }
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < model->n_links; i++) {
        if (!valid_joint(model->links[i].joint)) return BM_ERR_ARG;
        sum += joint_dof(model->links[i].joint);
    }
    *n_dof_out = sum;
    return BM_OK;
}

bm_status bm_robotics_model_check(const bm_robotics_model *model)
{
    if (model == NULL) return BM_ERR_ARG;
    if (model->n_links == 0u || model->n_links > BM_ROBOTICS_MAX_LINKS) {
        return BM_ERR_RANGE;
    }
    for (uint32_t k = 0u; k < 3u; k++) {
        if (!isfinite(model->gravity[k])) return BM_ERR_NONFINITE;
        if (fabsf(model->gravity[k]) > ROB_MAX_COORD) return BM_ERR_RANGE;
    }
    uint32_t dof_sum = 0u;
    double min_mass = 1e30, max_mass = 0.0;
    for (uint32_t i = 0u; i < model->n_links; i++) {
        const bm_robotics_link *L = &model->links[i];
        if (!valid_joint(L->joint)) return BM_ERR_ARG;
        if (L->parent < -1 || L->parent >= (int32_t)i) return BM_ERR_ARG;
        if (L->joint == BM_ROBOTICS_JOINT_FREE && L->parent != -1) {
            return BM_ERR_ARG;
        }
        for (uint32_t k = 0u; k < 9u; k++) {
            if (!isfinite(L->parent_rot[k])) return BM_ERR_NONFINITE;
        }
        // Check SO(3) orthonormality: ||R^T R - I||_inf < 1e-3, det(R) ~ +1.
        double R[9];
        for (uint32_t k = 0u; k < 9u; k++) R[k] = (double)L->parent_rot[k];
        for (uint32_t r = 0u; r < 3u; r++) {
            for (uint32_t c = 0u; c < 3u; c++) {
                double dot = R[0u * 3u + r] * R[0u * 3u + c] +
                             R[1u * 3u + r] * R[1u * 3u + c] +
                             R[2u * 3u + r] * R[2u * 3u + c];
                double tgt = (r == c) ? 1.0 : 0.0;
                if (fabs(dot - tgt) > 1e-3) return BM_ERR_RANGE;
            }
        }
        double det = R[0] * (R[4] * R[8] - R[5] * R[7]) -
                     R[1] * (R[3] * R[8] - R[5] * R[6]) +
                     R[2] * (R[3] * R[7] - R[4] * R[6]);
        if (fabs(det - 1.0) > 1e-2) return BM_ERR_RANGE;

        for (uint32_t k = 0u; k < 3u; k++) {
            if (!isfinite(L->parent_pos[k]) || !isfinite(L->com[k])) {
                return BM_ERR_NONFINITE;
            }
            if (fabsf(L->parent_pos[k]) > ROB_MAX_COORD ||
                fabsf(L->com[k]) > ROB_MAX_COORD) {
                return BM_ERR_RANGE;
            }
        }
        if (!isfinite(L->mass) || !isfinite(L->armature) ||
            !isfinite(L->damping)) {
            return BM_ERR_NONFINITE;
        }
        if (L->mass < ROB_MIN_MASS || L->mass > ROB_MAX_MASS) {
            return BM_ERR_RANGE;
        }
        if (L->armature < 0.0f || L->armature > ROB_MAX_COORD ||
            L->damping < 0.0f || L->damping > ROB_MAX_COORD) {
            return BM_ERR_RANGE;
        }
        if ((double)L->mass < min_mass) min_mass = (double)L->mass;
        if ((double)L->mass > max_mass) max_mass = (double)L->mass;

        for (uint32_t k = 0u; k < 6u; k++) {
            if (!isfinite(L->inertia_com[k])) return BM_ERR_NONFINITE;
        }
        // Strict 3x3 SPD check on inertia_com via Cholesky pivots.
        const double ixx = (double)L->inertia_com[0];
        const double iyy = (double)L->inertia_com[1];
        const double izz = (double)L->inertia_com[2];
        const double ixy = (double)L->inertia_com[3];
        const double ixz = (double)L->inertia_com[4];
        const double iyz = (double)L->inertia_com[5];
        if (ixx < ROB_MIN_INERTIA_PIV || iyy < ROB_MIN_INERTIA_PIV ||
            izz < ROB_MIN_INERTIA_PIV) {
            return BM_ERR_RANGE;
        }
        const double l00 = sqrt(ixx);
        const double l10 = ixy / l00;
        const double d1 = iyy - l10 * l10;
        if (!(d1 >= ROB_MIN_INERTIA_PIV)) return BM_ERR_RANGE;
        const double l11 = sqrt(d1);
        const double l20 = ixz / l00;
        const double l21 = (iyz - l20 * l10) / l11;
        const double d2 = izz - l20 * l20 - l21 * l21;
        if (!(d2 >= ROB_MIN_INERTIA_PIV)) return BM_ERR_RANGE;
        const double max_d = fmax(ixx, fmax(iyy, izz));
        const double min_p = fmin(ixx, fmin(d1, d2));
        if (max_d > 1.0e9 || (max_d / min_p) > (double)ROB_MAX_COND_RATIO) {
            return BM_ERR_RANGE;
        }
        dof_sum += joint_dof(L->joint);
    }
    if (max_mass / min_mass > (double)ROB_MAX_COND_RATIO) {
        return BM_ERR_RANGE;
    }
    if (dof_sum == 0u || dof_sum > BM_ROBOTICS_MAX_DOF ||
        model->n_dof != dof_sum) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_robotics_fk_jac_params_check(const bm_robotics_model *model,
                                          const bm_robotics_fk_jac_params *p)
{
    bm_status st = bm_robotics_model_check(model);
    if (st != BM_OK) return st;
    if (p == NULL) return BM_ERR_ARG;
    if (p->batch == 0u || p->flags != 0u ||
        p->threads > BM_ROBOTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->ee_link >= model->n_links) return BM_ERR_RANGE;
    for (uint32_t k = 0u; k < 3u; k++) {
        if (!isfinite(p->ee_offset[k])) return BM_ERR_NONFINITE;
        if (fabsf(p->ee_offset[k]) > ROB_MAX_COORD) return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_robotics_rnea_params_check(const bm_robotics_model *model,
                                        const bm_robotics_rnea_params *p)
{
    bm_status st = bm_robotics_model_check(model);
    if (st != BM_OK) return st;
    if (p == NULL || p->batch == 0u || p->flags != 0u ||
        p->threads > BM_ROBOTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_robotics_crba_params_check(const bm_robotics_model *model,
                                        const bm_robotics_crba_params *p)
{
    bm_status st = bm_robotics_model_check(model);
    if (st != BM_OK) return st;
    if (p == NULL || p->batch == 0u || p->flags != 0u ||
        p->threads > BM_ROBOTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_robotics_aba_params_check(const bm_robotics_model *model,
                                       const bm_robotics_aba_params *p)
{
    bm_status st = bm_robotics_model_check(model);
    if (st != BM_OK) return st;
    if (p == NULL || p->batch == 0u || p->flags != 0u ||
        p->threads > BM_ROBOTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_robotics_contact_params_check(const bm_robotics_model *model,
                                           const bm_robotics_contact_params *p)
{
    bm_status st = bm_robotics_model_check(model);
    if (st != BM_OK) return st;
    if (p == NULL || p->batch == 0u || p->n_steps == 0u ||
        p->pgs_iters == 0u || p->flags != 0u ||
        p->threads > BM_ROBOTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_spheres > BM_ROBOTICS_MAX_CONTACTS) return BM_ERR_RANGE;
    if (!isfinite(p->dt) || !isfinite(p->erp) || !isfinite(p->cfm) ||
        !isfinite(p->contact_margin) || !isfinite(p->restitution_thresh)) {
        return BM_ERR_NONFINITE;
    }
    if (p->dt < 1.0e-6f || p->dt > 1.0f || !isfinite(1.0f / p->dt)) {
        return BM_ERR_RANGE;
    }
    if (p->erp < 0.0f || p->erp > 1.0f || p->cfm < 0.0f || p->cfm > 1.0e6f ||
        p->contact_margin < 0.0f || p->contact_margin > 1.0e4f ||
        p->restitution_thresh < 0.0f || p->restitution_thresh > 1.0e4f) {
        return BM_ERR_RANGE;
    }
    for (uint32_t k = 0u; k < p->n_spheres; k++) {
        const bm_robotics_contact_sphere *s = &p->spheres[k];
        if (s->link_idx >= model->n_links) return BM_ERR_RANGE;
        for (uint32_t c = 0u; c < 3u; c++) {
            if (!isfinite(s->local_pos[c])) return BM_ERR_NONFINITE;
            if (fabsf(s->local_pos[c]) > ROB_MAX_COORD) return BM_ERR_RANGE;
        }
        if (!isfinite(s->radius) || !isfinite(s->mu) ||
            !isfinite(s->restitution)) {
            return BM_ERR_NONFINITE;
        }
        if (s->radius < 0.0f || s->radius > ROB_MAX_COORD || s->mu < 0.0f ||
            s->mu > 1.0e4f || s->restitution < 0.0f || s->restitution > 1.0f) {
            return BM_ERR_RANGE;
        }
    }
    if (p->terrain == BM_ROBOTICS_TERRAIN_PLANE) {
        for (uint32_t c = 0u; c < 3u; c++) {
            if (!isfinite(p->plane_normal[c])) return BM_ERR_NONFINITE;
        }
        if (!isfinite(p->plane_offset)) return BM_ERR_NONFINITE;
        if (fabsf(p->plane_offset) > ROB_MAX_COORD) return BM_ERR_RANGE;
        double nlen = sqrt((double)p->plane_normal[0] * p->plane_normal[0] +
                           (double)p->plane_normal[1] * p->plane_normal[1] +
                           (double)p->plane_normal[2] * p->plane_normal[2]);
        if (fabs(nlen - 1.0) > 1e-3) return BM_ERR_RANGE;
    } else if (p->terrain == BM_ROBOTICS_TERRAIN_HEIGHTFIELD) {
        if (p->hf_nx < 2u || p->hf_ny < 2u || p->hf_nx > 4096u ||
            p->hf_ny > 4096u) {
            return BM_ERR_RANGE;
        }
        if (!isfinite(p->hf_x0) || !isfinite(p->hf_y0) ||
            !isfinite(p->hf_dx) || !isfinite(p->hf_dy)) {
            return BM_ERR_NONFINITE;
        }
        if (p->hf_dx < 1.0e-5f || p->hf_dx > 1.0e5f || p->hf_dy < 1.0e-5f ||
            p->hf_dy > 1.0e5f || !isfinite(1.0f / p->hf_dx) ||
            !isfinite(1.0f / p->hf_dy)) {
            return BM_ERR_RANGE;
        }
        if (fabsf(p->hf_x0) > ROB_MAX_COORD || fabsf(p->hf_y0) > ROB_MAX_COORD) {
            return BM_ERR_RANGE;
        }
    } else {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_robotics_ilqr_params_check(const bm_robotics_ilqr_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->batch == 0u || p->max_iters == 0u || p->flags != 0u ||
        p->threads > BM_ROBOTICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_x == 0u || p->n_x > BM_ROBOTICS_ILQR_MAX_NX || p->n_u == 0u ||
        p->n_u > BM_ROBOTICS_ILQR_MAX_NU || p->horizon == 0u ||
        p->horizon > BM_ROBOTICS_ILQR_MAX_HORIZON) {
        return BM_ERR_RANGE;
    }
    if (p->dyn_type != BM_ROBOTICS_ILQR_DYN_LINEAR &&
        p->dyn_type != BM_ROBOTICS_ILQR_DYN_NONLINEAR) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->g_nl) || !isfinite(p->c_nl) || !isfinite(p->reg_init) ||
        !isfinite(p->reg_min) || !isfinite(p->reg_max) || !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (fabsf(p->g_nl) > 1.0e4f || fabsf(p->c_nl) > 1.0e4f ||
        p->reg_init < 0.0f || p->reg_min < 0.0f || p->reg_max <= 0.0f ||
        p->reg_min > p->reg_max || p->reg_init > p->reg_max ||
        p->reg_max > 1.0e10f || p->tol < 0.0f || p->tol > 1.0e4f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Precomputed Model & 3D / 6D Featherstone Spatial Algebra Primitives
// ---------------------------------------------------------------------------

typedef struct rob_prep_model {
    uint32_t n_links;
    uint32_t n_dof;
    float grav[3];
    int32_t parent[BM_ROBOTICS_MAX_LINKS];
    uint32_t joint[BM_ROBOTICS_MAX_LINKS];
    int32_t dof_off[BM_ROBOTICS_MAX_LINKS];
    float R_T[BM_ROBOTICS_MAX_LINKS][9];
    float p_T[BM_ROBOTICS_MAX_LINKS][3];
    float I_sym[BM_ROBOTICS_MAX_LINKS][21]; // upper-tri 6x6 spatial inertia at link origin
    float arm[BM_ROBOTICS_MAX_LINKS];
    float damp[BM_ROBOTICS_MAX_LINKS];
    uint8_t rot_is_id[BM_ROBOTICS_MAX_LINKS];
} rob_prep_model;

// Upper-triangular index map for symmetric 6x6 matrix stored in 21 floats:
// row 0: 0..5, row 1: 6..10, row 2: 11..14, row 3: 15..17, row 4: 18..19, row 5: 20.
static const uint8_t g_sym6_idx[6][6] = {
    {0, 1, 2, 3, 4, 5},
    {1, 6, 7, 8, 9, 10},
    {2, 7, 11, 12, 13, 14},
    {3, 8, 12, 15, 16, 17},
    {4, 9, 13, 16, 18, 19},
    {5, 10, 14, 17, 19, 20},
};

static void prep_model(const bm_robotics_model *m, rob_prep_model *pm)
{
    pm->n_links = m->n_links;
    pm->n_dof = m->n_dof;
    pm->grav[0] = m->gravity[0];
    pm->grav[1] = m->gravity[1];
    pm->grav[2] = m->gravity[2];
    uint32_t dof = 0u;
    for (uint32_t i = 0u; i < m->n_links; i++) {
        const bm_robotics_link *L = &m->links[i];
        pm->parent[i] = L->parent;
        pm->joint[i] = (uint32_t)L->joint;
        uint32_t nd = joint_dof(L->joint);
        pm->dof_off[i] = (nd > 0u) ? (int32_t)dof : -1;
        dof += nd;
        memcpy(pm->R_T[i], L->parent_rot, 9u * sizeof(float));
        memcpy(pm->p_T[i], L->parent_pos, 3u * sizeof(float));
        const float *R = L->parent_rot;
        pm->rot_is_id[i] =
            (uint8_t)(R[0] == 1.0f && R[1] == 0.0f && R[2] == 0.0f &&
                      R[3] == 0.0f && R[4] == 1.0f && R[5] == 0.0f &&
                      R[6] == 0.0f && R[7] == 0.0f && R[8] == 1.0f);
        pm->arm[i] = L->armature;
        pm->damp[i] = L->damping;

        // Build 6x6 spatial inertia at link origin in double for high precision.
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
        // H = m * [c]_x = [[0, -m*cz, m*cy], [m*cz, 0, -m*cx], [-m*cy, m*cx, 0]]
        float *s = pm->I_sym[i];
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
}

static inline void cross3(const float a[3], const float b[3], float out[3])
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline void mat3_mul_vec(const float R[9], const float v[3], float out[3])
{
    out[0] = R[0] * v[0] + R[1] * v[1] + R[2] * v[2];
    out[1] = R[3] * v[0] + R[4] * v[1] + R[5] * v[2];
    out[2] = R[6] * v[0] + R[7] * v[1] + R[8] * v[2];
}

static inline void mat3_tmul_vec(const float R[9], const float v[3],
                                 float out[3])
{
    out[0] = R[0] * v[0] + R[3] * v[1] + R[6] * v[2];
    out[1] = R[1] * v[0] + R[4] * v[1] + R[7] * v[2];
    out[2] = R[2] * v[0] + R[5] * v[1] + R[8] * v[2];
}

static inline void mat3_mul(const float A[9], const float B[9], float C[9])
{
    for (uint32_t r = 0u; r < 3u; r++) {
        const float a0 = A[r * 3u + 0u];
        const float a1 = A[r * 3u + 1u];
        const float a2 = A[r * 3u + 2u];
        C[r * 3u + 0u] = a0 * B[0] + a1 * B[3] + a2 * B[6];
        C[r * 3u + 1u] = a0 * B[1] + a1 * B[4] + a2 * B[7];
        C[r * 3u + 2u] = a0 * B[2] + a1 * B[5] + a2 * B[8];
    }
}

static inline void so3_exp(const float r[3], float R[9])
{
    const float th2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    float A, B;
    if (th2 < 1.0e-8f) {
        A = 1.0f - th2 * (1.0f / 6.0f - th2 * (1.0f / 120.0f));
        B = 0.5f - th2 * (1.0f / 24.0f - th2 * (1.0f / 720.0f));
    } else {
        const float th = sqrtf(th2);
        A = sinf(th) / th;
        B = (1.0f - cosf(th)) / th2;
    }
    const float wx = r[0], wy = r[1], wz = r[2];
    const float xx = wx * wx, yy = wy * wy, zz = wz * wz;
    const float xy = wx * wy, xz = wx * wz, yz = wy * wz;
    R[0] = 1.0f - B * (yy + zz);
    R[1] = B * xy - A * wz;
    R[2] = B * xz + A * wy;
    R[3] = B * xy + A * wz;
    R[4] = 1.0f - B * (xx + zz);
    R[5] = B * yz - A * wx;
    R[6] = B * xz - A * wy;
    R[7] = B * yz + A * wx;
    R[8] = 1.0f - B * (xx + yy);
}

static inline void so3_log(const float R[9], float r[3])
{
    const float tr = R[0] + R[4] + R[8];
    float c = 0.5f * (tr - 1.0f);
    if (c > 1.0f) c = 1.0f;
    if (c < -1.0f) c = -1.0f;
    const float th = acosf(c);
    if (th < 1.0e-4f) {
        const float sc = 0.5f + (th * th) * (1.0f / 12.0f);
        r[0] = sc * (R[7] - R[5]);
        r[1] = sc * (R[2] - R[6]);
        r[2] = sc * (R[3] - R[1]);
    } else if (th > 3.14159265f - 1.0e-3f) {
        // Near pi: extract axis from largest diagonal of (R + I) / 2.
        float ax = sqrtf(fmaxf(0.0f, 0.5f * (R[0] + 1.0f)));
        float ay = sqrtf(fmaxf(0.0f, 0.5f * (R[4] + 1.0f)));
        float az = sqrtf(fmaxf(0.0f, 0.5f * (R[8] + 1.0f)));
        if (ax >= ay && ax >= az) {
            if (R[7] - R[5] < 0.0f) ax = -ax;
            ay = (ax != 0.0f) ? (0.5f * (R[1] + R[3]) / ax) : ay;
            az = (ax != 0.0f) ? (0.5f * (R[2] + R[6]) / ax) : az;
        } else if (ay >= az) {
            if (R[2] - R[6] < 0.0f) ay = -ay;
            ax = (ay != 0.0f) ? (0.5f * (R[1] + R[3]) / ay) : ax;
            az = (ay != 0.0f) ? (0.5f * (R[5] + R[7]) / ay) : az;
        } else {
            if (R[3] - R[1] < 0.0f) az = -az;
            ax = (az != 0.0f) ? (0.5f * (R[2] + R[6]) / az) : ax;
            ay = (az != 0.0f) ? (0.5f * (R[5] + R[7]) / az) : ay;
        }
        const float n = sqrtf(ax * ax + ay * ay + az * az);
        const float s = (n > 1.0e-12f) ? (th / n) : 0.0f;
        r[0] = ax * s;
        r[1] = ay * s;
        r[2] = az * s;
    } else {
        const float sc = th / (2.0f * sinf(th));
        r[0] = sc * (R[7] - R[5]);
        r[1] = sc * (R[2] - R[6]);
        r[2] = sc * (R[3] - R[1]);
    }
}

// Compute link i relative pose (R_rel, p_rel) in parent frame from q.
static inline void link_rel_pose(const rob_prep_model *pm, uint32_t i,
                                 const float *q, float R_rel[9], float p_rel[3])
{
    const float *RT = pm->R_T[i];
    const float *pT = pm->p_T[i];
    const uint32_t jt = pm->joint[i];
    const int32_t d = pm->dof_off[i];
    if (jt <= (uint32_t)BM_ROBOTICS_JOINT_REVOLUTE_Z) {
        const float ang = q[d];
        const float c = cosf(ang);
        const float s = sinf(ang);
        float RJ[9];
        if (jt == (uint32_t)BM_ROBOTICS_JOINT_REVOLUTE_X) {
            RJ[0] = 1.0f; RJ[1] = 0.0f; RJ[2] = 0.0f;
            RJ[3] = 0.0f; RJ[4] = c;    RJ[5] = -s;
            RJ[6] = 0.0f; RJ[7] = s;    RJ[8] = c;
        } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_REVOLUTE_Y) {
            RJ[0] = c;    RJ[1] = 0.0f; RJ[2] = s;
            RJ[3] = 0.0f; RJ[4] = 1.0f; RJ[5] = 0.0f;
            RJ[6] = -s;   RJ[7] = 0.0f; RJ[8] = c;
        } else {
            RJ[0] = c;    RJ[1] = -s;   RJ[2] = 0.0f;
            RJ[3] = s;    RJ[4] = c;    RJ[5] = 0.0f;
            RJ[6] = 0.0f; RJ[7] = 0.0f; RJ[8] = 1.0f;
        }
        mat3_mul(RT, RJ, R_rel);
        p_rel[0] = pT[0];
        p_rel[1] = pT[1];
        p_rel[2] = pT[2];
    } else if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
        const float qi = q[d];
        const uint32_t ax = jt - (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_X;
        memcpy(R_rel, RT, 9u * sizeof(float));
        p_rel[0] = pT[0] + RT[0u * 3u + ax] * qi;
        p_rel[1] = pT[1] + RT[1u * 3u + ax] * qi;
        p_rel[2] = pT[2] + RT[2u * 3u + ax] * qi;
    } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
        float RJ[9];
        so3_exp(q + d, RJ);
        mat3_mul(RT, RJ, R_rel);
        float rp[3];
        mat3_mul_vec(RT, q + d + 3, rp);
        p_rel[0] = pT[0] + rp[0];
        p_rel[1] = pT[1] + rp[1];
        p_rel[2] = pT[2] + rp[2];
    } else {
        memcpy(R_rel, RT, 9u * sizeof(float));
        p_rel[0] = pT[0];
        p_rel[1] = pT[1];
        p_rel[2] = pT[2];
    }
}

// Plucker motion transform v_child = X * v_parent:
// w_c = R^T w_p, u_c = R^T (u_p - p x w_p).
static inline void xform_motion(const float R[9], const float p[3],
                                const float vp[6], float vc[6])
{
    float pxw[3], u_sub[3];
    cross3(p, vp, pxw);
    u_sub[0] = vp[3] - pxw[0];
    u_sub[1] = vp[4] - pxw[1];
    u_sub[2] = vp[5] - pxw[2];
    mat3_tmul_vec(R, vp, vc);
    mat3_tmul_vec(R, u_sub, vc + 3);
}

// Plucker dual force transform f_parent = X^T * f_child:
// l_p = R l_c, n_p = R n_c + p x l_p.
static inline void xform_force(const float R[9], const float p[3],
                               const float fc[6], float fp[6])
{
    float rn[3], rl[3], pxl[3];
    mat3_mul_vec(R, fc, rn);
    mat3_mul_vec(R, fc + 3, rl);
    cross3(p, rl, pxl);
    fp[0] = rn[0] + pxl[0];
    fp[1] = rn[1] + pxl[1];
    fp[2] = rn[2] + pxl[2];
    fp[3] = rl[0];
    fp[4] = rl[1];
    fp[5] = rl[2];
}

// Motion cross product v1 x v2 = [w1 x w2; w1 x u2 + u1 x w2].
static inline void spatial_cross_m(const float v1[6], const float v2[6],
                                   float out[6])
{
    float c0[3], c1[3], c2[3];
    cross3(v1, v2, c0);
    cross3(v1, v2 + 3, c1);
    cross3(v1 + 3, v2, c2);
    out[0] = c0[0];
    out[1] = c0[1];
    out[2] = c0[2];
    out[3] = c1[0] + c2[0];
    out[4] = c1[1] + c2[1];
    out[5] = c1[2] + c2[2];
}

// Dual force cross product v x* f = [w x n + u x l; w x l].
static inline void spatial_cross_f(const float v[6], const float f[6],
                                   float out[6])
{
    float c0[3], c1[3], c2[3];
    cross3(v, f, c0);
    cross3(v + 3, f + 3, c1);
    cross3(v, f + 3, c2);
    out[0] = c0[0] + c1[0];
    out[1] = c0[1] + c1[1];
    out[2] = c0[2] + c1[2];
    out[3] = c2[0];
    out[4] = c2[1];
    out[5] = c2[2];
}

// Symmetric 6x6 matrix-vector product y = I_sym * x.
static inline void sym6_mul_vec(const float s[21], const float x[6], float y[6])
{
    y[0] = s[0] * x[0] + s[1] * x[1] + s[2] * x[2] + s[3] * x[3] +
           s[4] * x[4] + s[5] * x[5];
    y[1] = s[1] * x[0] + s[6] * x[1] + s[7] * x[2] + s[8] * x[3] +
           s[9] * x[4] + s[10] * x[5];
    y[2] = s[2] * x[0] + s[7] * x[1] + s[11] * x[2] + s[12] * x[3] +
           s[13] * x[4] + s[14] * x[5];
    y[3] = s[3] * x[0] + s[8] * x[1] + s[12] * x[2] + s[15] * x[3] +
           s[16] * x[4] + s[17] * x[5];
    y[4] = s[4] * x[0] + s[9] * x[1] + s[13] * x[2] + s[16] * x[3] +
           s[18] * x[4] + s[19] * x[5];
    y[5] = s[5] * x[0] + s[10] * x[1] + s[14] * x[2] + s[17] * x[3] +
           s[19] * x[4] + s[20] * x[5];
}

// Accumulate I_parent += X^T * I_child * X for symmetric 6x6 matrices.
static void xform_sym6_accum(const float R[9], const float p[3],
                             const float ic[21], float ip[21])
{
    // Unpack 3x3 blocks A (sym), B (gen), D (sym) of ic.
    float A[9] = {ic[0], ic[1], ic[2], ic[1], ic[6], ic[7], ic[2], ic[7], ic[11]};
    float B[9] = {ic[3], ic[4], ic[5], ic[8], ic[9], ic[10], ic[12], ic[13], ic[14]};
    float D[9] = {ic[15], ic[16], ic[17], ic[16], ic[18], ic[19], ic[17], ic[19], ic[20]};
    float T[9], A1[9], B1[9], D1[9];
    // R * M * R^T
    mat3_mul(R, A, T);
    for (uint32_t r = 0u; r < 3u; r++) {
        for (uint32_t c = 0u; c < 3u; c++) {
            A1[r * 3u + c] = T[r * 3u + 0u] * R[c * 3u + 0u] +
                             T[r * 3u + 1u] * R[c * 3u + 1u] +
                             T[r * 3u + 2u] * R[c * 3u + 2u];
        }
    }
    mat3_mul(R, B, T);
    for (uint32_t r = 0u; r < 3u; r++) {
        for (uint32_t c = 0u; c < 3u; c++) {
            B1[r * 3u + c] = T[r * 3u + 0u] * R[c * 3u + 0u] +
                             T[r * 3u + 1u] * R[c * 3u + 1u] +
                             T[r * 3u + 2u] * R[c * 3u + 2u];
        }
    }
    mat3_mul(R, D, T);
    for (uint32_t r = 0u; r < 3u; r++) {
        for (uint32_t c = 0u; c < 3u; c++) {
            D1[r * 3u + c] = T[r * 3u + 0u] * R[c * 3u + 0u] +
                             T[r * 3u + 1u] * R[c * 3u + 1u] +
                             T[r * 3u + 2u] * R[c * 3u + 2u];
        }
    }
    // [p]_x = [[0, -pz, py], [pz, 0, -px], [-py, px, 0]]
    const float px = p[0], py = p[1], pz = p[2];
    float Bnew[9];
    for (uint32_t c = 0u; c < 3u; c++) {
        const float d0 = D1[0u * 3u + c];
        const float d1 = D1[1u * 3u + c];
        const float d2 = D1[2u * 3u + c];
        Bnew[0u * 3u + c] = B1[0u * 3u + c] + (py * d2 - pz * d1);
        Bnew[1u * 3u + c] = B1[1u * 3u + c] + (pz * d0 - px * d2);
        Bnew[2u * 3u + c] = B1[2u * 3u + c] + (px * d1 - py * d0);
    }
    // Anew = A1 - B1 * [p]_x + [p]_x * Bnew^T
    float Anew[9];
    for (uint32_t r = 0u; r < 3u; r++) {
        const float b0 = B1[r * 3u + 0u];
        const float b1 = B1[r * 3u + 1u];
        const float b2 = B1[r * 3u + 2u];
        // -(B1 * [p]_x) row r = [-(b1*pz - b2*py), -(-b0*pz + b2*px), -(b0*py - b1*px)]
        float m0 = b2 * py - b1 * pz;
        float m1 = b0 * pz - b2 * px;
        float m2 = b1 * px - b0 * py;
        // ([p]_x * Bnew^T) row r, col c: ([p]_x row r) dot (Bnew row c)
        for (uint32_t c = 0u; c < 3u; c++) {
            const float bn0 = Bnew[c * 3u + 0u];
            const float bn1 = Bnew[c * 3u + 1u];
            const float bn2 = Bnew[c * 3u + 2u];
            float pbt = 0.0f;
            if (r == 0u) pbt = py * bn2 - pz * bn1;
            else if (r == 1u) pbt = pz * bn0 - px * bn2;
            else pbt = px * bn1 - py * bn0;
            const float mv = (c == 0u) ? m0 : ((c == 1u) ? m1 : m2);
            Anew[r * 3u + c] = A1[r * 3u + c] + mv + pbt;
        }
    }
    ip[0] += Anew[0];
    ip[1] += 0.5f * (Anew[1] + Anew[3]);
    ip[2] += 0.5f * (Anew[2] + Anew[6]);
    ip[3] += Bnew[0];
    ip[4] += Bnew[1];
    ip[5] += Bnew[2];
    ip[6] += Anew[4];
    ip[7] += 0.5f * (Anew[5] + Anew[7]);
    ip[8] += Bnew[3];
    ip[9] += Bnew[4];
    ip[10] += Bnew[5];
    ip[11] += Anew[8];
    ip[12] += Bnew[6];
    ip[13] += Bnew[7];
    ip[14] += Bnew[8];
    ip[15] += D1[0];
    ip[16] += 0.5f * (D1[1] + D1[3]);
    ip[17] += 0.5f * (D1[2] + D1[6]);
    ip[18] += D1[4];
    ip[19] += 0.5f * (D1[5] + D1[7]);
    ip[20] += D1[8];
}

// Cholesky solve for symmetric 6x6 SPD system (used by FREE joint in ABA).
static int chol6_solve(const float s[21], const float rhs[6], float x[6])
{
    float L[36];
    memset(L, 0, sizeof L);
    for (uint32_t i = 0u; i < 6u; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            float sum = s[g_sym6_idx[i][j]];
            for (uint32_t k = 0u; k < j; k++) sum -= L[i * 6u + k] * L[j * 6u + k];
            if (i == j) {
                if (!(sum > 1.0e-12f) || !isfinite(sum)) return 0;
                L[i * 6u + j] = sqrtf(sum);
            } else {
                L[i * 6u + j] = sum / L[j * 6u + j];
            }
        }
    }
    float y[6];
    for (uint32_t i = 0u; i < 6u; i++) {
        float sum = rhs[i];
        for (uint32_t k = 0u; k < i; k++) sum -= L[i * 6u + k] * y[k];
        y[i] = sum / L[i * 6u + i];
    }
    for (int i = 5; i >= 0; i--) {
        float sum = y[i];
        for (uint32_t k = (uint32_t)i + 1u; k < 6u; k++) {
            sum -= L[k * 6u + (uint32_t)i] * x[k];
        }
        x[i] = sum / L[(uint32_t)i * 6u + (uint32_t)i];
    }
    return 1;
}

static inline void record_err_atomic(int *err_slot, bm_status code)
{
    if (code == BM_OK) return;
    int prev = __atomic_load_n(err_slot, __ATOMIC_RELAXED);
    // Prioritize BM_ERR_NONFINITE over BM_ERR_RANGE.
    while (prev == (int)BM_OK ||
           (code == BM_ERR_NONFINITE && prev != (int)BM_ERR_NONFINITE)) {
        if (__atomic_compare_exchange_n(err_slot, &prev, (int)code, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
}

static inline bm_status check_vec_finite_range(const float *v, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(v[i])) return BM_ERR_NONFINITE;
        if (fabsf(v[i]) > ROB_MAX_STATE_VAL) return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: FK + Geometric Jacobian & RNEA Single-Environment Kernels
// ---------------------------------------------------------------------------

static bm_status fk_jac_one(const rob_prep_model *pm, const float *q,
                            const float *qd, uint32_t ee_link,
                            const float ee_off[3], float *pos_out,
                            float *rot_out, float *vel_out, float *jac_out)
{
    const uint32_t nl = pm->n_links;
    const uint32_t nd = pm->n_dof;
    bm_status st = check_vec_finite_range(q, nd);
    if (st != BM_OK) return st;
    if (vel_out != NULL) {
        st = check_vec_finite_range(qd, nd);
        if (st != BM_OK) return st;
    }

    float Rw[BM_ROBOTICS_MAX_LINKS][9];
    float pw[BM_ROBOTICS_MAX_LINKS][3];
    float vw[BM_ROBOTICS_MAX_LINKS][6];

    for (uint32_t i = 0u; i < nl; i++) {
        float Rr[9], pr[3];
        link_rel_pose(pm, i, q, Rr, pr);
        const int32_t p = pm->parent[i];
        if (p < 0) {
            memcpy(Rw[i], Rr, 9u * sizeof(float));
            pw[i][0] = pr[0];
            pw[i][1] = pr[1];
            pw[i][2] = pr[2];
        } else {
            mat3_mul(Rw[p], Rr, Rw[i]);
            float rp[3];
            mat3_mul_vec(Rw[p], pr, rp);
            pw[i][0] = pw[p][0] + rp[0];
            pw[i][1] = pw[p][1] + rp[1];
            pw[i][2] = pw[p][2] + rp[2];
        }
        memcpy(pos_out + i * 3u, pw[i], 3u * sizeof(float));
        memcpy(rot_out + i * 9u, Rw[i], 9u * sizeof(float));

        if (vel_out != NULL) {
            float v_cur[6] = {0};
            if (p >= 0) xform_motion(Rr, pr, vw[p], v_cur);
            const uint32_t jt = pm->joint[i];
            const int32_t d = pm->dof_off[i];
            if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
                v_cur[jt] += qd[d];
            } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
                for (uint32_t k = 0u; k < 6u; k++) v_cur[k] += qd[d + (int32_t)k];
            }
            memcpy(vw[i], v_cur, 6u * sizeof(float));
            memcpy(vel_out + i * 6u, v_cur, 6u * sizeof(float));
        }
    }

    // World-frame 6 x n_dof geometric Jacobian at (ee_link, ee_off).
    memset(jac_out, 0, (size_t)6u * nd * sizeof(float));
    float off_w[3], p_ee[3];
    mat3_mul_vec(Rw[ee_link], ee_off, off_w);
    p_ee[0] = pw[ee_link][0] + off_w[0];
    p_ee[1] = pw[ee_link][1] + off_w[1];
    p_ee[2] = pw[ee_link][2] + off_w[2];

    int32_t cur = (int32_t)ee_link;
    while (cur >= 0) {
        const uint32_t k = (uint32_t)cur;
        const uint32_t jt = pm->joint[k];
        const int32_t d = pm->dof_off[k];
        if (jt <= (uint32_t)BM_ROBOTICS_JOINT_REVOLUTE_Z) {
            const uint32_t ax = jt;
            const float a_w[3] = {Rw[k][0u * 3u + ax], Rw[k][1u * 3u + ax],
                                  Rw[k][2u * 3u + ax]};
            const float r[3] = {p_ee[0] - pw[k][0], p_ee[1] - pw[k][1],
                                p_ee[2] - pw[k][2]};
            float v_lin[3];
            cross3(a_w, r, v_lin);
            jac_out[0u * nd + (uint32_t)d] = a_w[0];
            jac_out[1u * nd + (uint32_t)d] = a_w[1];
            jac_out[2u * nd + (uint32_t)d] = a_w[2];
            jac_out[3u * nd + (uint32_t)d] = v_lin[0];
            jac_out[4u * nd + (uint32_t)d] = v_lin[1];
            jac_out[5u * nd + (uint32_t)d] = v_lin[2];
        } else if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
            const uint32_t ax = jt - (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_X;
            jac_out[3u * nd + (uint32_t)d] = Rw[k][0u * 3u + ax];
            jac_out[4u * nd + (uint32_t)d] = Rw[k][1u * 3u + ax];
            jac_out[5u * nd + (uint32_t)d] = Rw[k][2u * 3u + ax];
        } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
            const float r[3] = {p_ee[0] - pw[k][0], p_ee[1] - pw[k][1],
                                p_ee[2] - pw[k][2]};
            for (uint32_t ax = 0u; ax < 3u; ax++) {
                const float col[3] = {Rw[k][0u * 3u + ax], Rw[k][1u * 3u + ax],
                                      Rw[k][2u * 3u + ax]};
                float v_lin[3];
                cross3(col, r, v_lin);
                const uint32_t ca = (uint32_t)d + ax;
                const uint32_t cl = (uint32_t)d + 3u + ax;
                jac_out[0u * nd + ca] = col[0];
                jac_out[1u * nd + ca] = col[1];
                jac_out[2u * nd + ca] = col[2];
                jac_out[3u * nd + ca] = v_lin[0];
                jac_out[4u * nd + ca] = v_lin[1];
                jac_out[5u * nd + ca] = v_lin[2];
                jac_out[3u * nd + cl] = col[0];
                jac_out[4u * nd + cl] = col[1];
                jac_out[5u * nd + cl] = col[2];
            }
        }
        cur = pm->parent[k];
    }
    return BM_OK;
}

static bm_status rnea_one(const rob_prep_model *pm, const float *q,
                          const float *qd, const float *qdd, const float *f_ext,
                          float *tau_out)
{
    const uint32_t nl = pm->n_links;
    const uint32_t nd = pm->n_dof;
    bm_status st = check_vec_finite_range(q, nd);
    if (st != BM_OK) return st;
    st = check_vec_finite_range(qd, nd);
    if (st != BM_OK) return st;
    st = check_vec_finite_range(qdd, nd);
    if (st != BM_OK) return st;
    if (f_ext != NULL) {
        st = check_vec_finite_range(f_ext, nl * 6u);
        if (st != BM_OK) return st;
    }

    float Rr[BM_ROBOTICS_MAX_LINKS][9];
    float pr[BM_ROBOTICS_MAX_LINKS][3];
    float v[BM_ROBOTICS_MAX_LINKS][6];
    float a[BM_ROBOTICS_MAX_LINKS][6];
    float f[BM_ROBOTICS_MAX_LINKS][6];
    const float a0[6] = {0.0f, 0.0f, 0.0f, -pm->grav[0], -pm->grav[1],
                         -pm->grav[2]};

    for (uint32_t i = 0u; i < nl; i++) {
        link_rel_pose(pm, i, q, Rr[i], pr[i]);
        const int32_t p = pm->parent[i];
        const uint32_t jt = pm->joint[i];
        const int32_t d = pm->dof_off[i];

        float v_j[6] = {0};
        if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
            v_j[jt] = qd[d];
        } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
            for (uint32_t k = 0u; k < 6u; k++) v_j[k] = qd[d + (int32_t)k];
        }

        if (p < 0) {
            memcpy(v[i], v_j, 6u * sizeof(float));
            xform_motion(Rr[i], pr[i], a0, a[i]);
        } else {
            float vp_x[6], ap_x[6], vxj[6];
            xform_motion(Rr[i], pr[i], v[p], vp_x);
            for (uint32_t k = 0u; k < 6u; k++) v[i][k] = vp_x[k] + v_j[k];
            xform_motion(Rr[i], pr[i], a[p], ap_x);
            spatial_cross_m(v[i], v_j, vxj);
            for (uint32_t k = 0u; k < 6u; k++) a[i][k] = ap_x[k] + vxj[k];
        }
        if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
            a[i][jt] += qdd[d];
        } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
            for (uint32_t k = 0u; k < 6u; k++) a[i][k] += qdd[d + (int32_t)k];
        }

        float Ia[6], Iv[6], vxIv[6];
        sym6_mul_vec(pm->I_sym[i], a[i], Ia);
        sym6_mul_vec(pm->I_sym[i], v[i], Iv);
        spatial_cross_f(v[i], Iv, vxIv);
        for (uint32_t k = 0u; k < 6u; k++) {
            float fe = (f_ext != NULL) ? f_ext[i * 6u + k] : 0.0f;
            f[i][k] = Ia[k] + vxIv[k] - fe;
        }
    }

    for (int32_t ii = (int32_t)nl - 1; ii >= 0; ii--) {
        const uint32_t i = (uint32_t)ii;
        const uint32_t jt = pm->joint[i];
        const int32_t d = pm->dof_off[i];
        if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
            tau_out[d] =
                f[i][jt] + pm->arm[i] * qdd[d] + pm->damp[i] * qd[d];
        } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
            for (uint32_t k = 0u; k < 6u; k++) {
                tau_out[d + (int32_t)k] =
                    f[i][k] + pm->arm[i] * qdd[d + (int32_t)k] +
                    pm->damp[i] * qd[d + (int32_t)k];
            }
        }
        const int32_t p = pm->parent[i];
        if (p >= 0) {
            float fp[6];
            xform_force(Rr[i], pr[i], f[i], fp);
            for (uint32_t k = 0u; k < 6u; k++) f[p][k] += fp[k];
        }
    }
    for (uint32_t d = 0u; d < nd; d++) {
        if (!isfinite(tau_out[d])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: CRBA Mass Matrix & Featherstone O(N) ABA Single-Env Kernels
// ---------------------------------------------------------------------------

static bm_status crba_one(const rob_prep_model *pm, const float *q,
                          float *m_out)
{
    const uint32_t nl = pm->n_links;
    const uint32_t nd = pm->n_dof;
    bm_status st = check_vec_finite_range(q, nd);
    if (st != BM_OK) return st;

    float Rr[BM_ROBOTICS_MAX_LINKS][9];
    float pr[BM_ROBOTICS_MAX_LINKS][3];
    float Ic[BM_ROBOTICS_MAX_LINKS][21];

    for (uint32_t i = 0u; i < nl; i++) {
        link_rel_pose(pm, i, q, Rr[i], pr[i]);
        memcpy(Ic[i], pm->I_sym[i], 21u * sizeof(float));
    }

    memset(m_out, 0, (size_t)nd * nd * sizeof(float));

    for (int32_t ii = (int32_t)nl - 1; ii >= 0; ii--) {
        const uint32_t i = (uint32_t)ii;
        const int32_t p = pm->parent[i];
        if (p >= 0) {
            xform_sym6_accum(Rr[i], pr[i], Ic[i], Ic[p]);
        }
    }

    for (uint32_t i = 0u; i < nl; i++) {
        const uint32_t jt = pm->joint[i];
        const int32_t di = pm->dof_off[i];
        if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
            float F[6];
            for (uint32_t r = 0u; r < 6u; r++) {
                F[r] = Ic[i][g_sym6_idx[r][jt]];
            }
            m_out[(uint32_t)di * nd + (uint32_t)di] = F[jt] + pm->arm[i];
            int32_t j = (int32_t)i;
            while (pm->parent[j] >= 0) {
                float Fp[6];
                xform_force(Rr[j], pr[j], F, Fp);
                memcpy(F, Fp, 6u * sizeof(float));
                j = pm->parent[j];
                const uint32_t jtj = pm->joint[j];
                const int32_t dj = pm->dof_off[j];
                if (jtj <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
                    const float val = F[jtj];
                    m_out[(uint32_t)di * nd + (uint32_t)dj] = val;
                    m_out[(uint32_t)dj * nd + (uint32_t)di] = val;
                } else if (jtj == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
                    for (uint32_t k = 0u; k < 6u; k++) {
                        m_out[(uint32_t)di * nd + (uint32_t)dj + k] = F[k];
                        m_out[((uint32_t)dj + k) * nd + (uint32_t)di] = F[k];
                    }
                }
            }
        } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
            // Root FREE joint 6x6 diagonal block = Ic[i] + diag(arm[i]).
            for (uint32_t r = 0u; r < 6u; r++) {
                for (uint32_t c = 0u; c < 6u; c++) {
                    float val = Ic[i][g_sym6_idx[r][c]];
                    if (r == c) val += pm->arm[i];
                    m_out[((uint32_t)di + r) * nd + ((uint32_t)di + c)] = val;
                }
            }
        }
    }
    return BM_OK;
}

static bm_status aba_one(const rob_prep_model *pm, const float *q,
                         const float *qd, const float *tau, const float *f_ext,
                         float *qdd_out, float Rw_opt[][9], float pw_opt[][3])
{
    const uint32_t nl = pm->n_links;
    const uint32_t nd = pm->n_dof;
    bm_status st = check_vec_finite_range(q, nd);
    if (st != BM_OK) return st;
    st = check_vec_finite_range(qd, nd);
    if (st != BM_OK) return st;
    st = check_vec_finite_range(tau, nd);
    if (st != BM_OK) return st;
    if (f_ext != NULL) {
        st = check_vec_finite_range(f_ext, nl * 6u);
        if (st != BM_OK) return st;
    }

    float Rr[BM_ROBOTICS_MAX_LINKS][9];
    float pr[BM_ROBOTICS_MAX_LINKS][3];
    float v[BM_ROBOTICS_MAX_LINKS][6];
    float c_v[BM_ROBOTICS_MAX_LINKS][6];
    float IA[BM_ROBOTICS_MAX_LINKS][21];
    float pA[BM_ROBOTICS_MAX_LINKS][6];
    float U[BM_ROBOTICS_MAX_LINKS][6];
    float d_piv[BM_ROBOTICS_MAX_LINKS];
    float u_val[BM_ROBOTICS_MAX_LINKS];
    float a[BM_ROBOTICS_MAX_LINKS][6];
    const float a0[6] = {0.0f, 0.0f, 0.0f, -pm->grav[0], -pm->grav[1],
                         -pm->grav[2]};

    // Pass 1: forward kinematics, velocity, bias forces.
    for (uint32_t i = 0u; i < nl; i++) {
        link_rel_pose(pm, i, q, Rr[i], pr[i]);
        const int32_t p = pm->parent[i];
        if (Rw_opt != NULL && pw_opt != NULL) {
            if (p < 0) {
                memcpy(Rw_opt[i], Rr[i], 9u * sizeof(float));
                pw_opt[i][0] = pr[i][0];
                pw_opt[i][1] = pr[i][1];
                pw_opt[i][2] = pr[i][2];
            } else {
                mat3_mul(Rw_opt[p], Rr[i], Rw_opt[i]);
                float rp[3];
                mat3_mul_vec(Rw_opt[p], pr[i], rp);
                pw_opt[i][0] = pw_opt[p][0] + rp[0];
                pw_opt[i][1] = pw_opt[p][1] + rp[1];
                pw_opt[i][2] = pw_opt[p][2] + rp[2];
            }
        }
        const uint32_t jt = pm->joint[i];
        const int32_t d = pm->dof_off[i];
        float v_j[6] = {0};
        if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
            v_j[jt] = qd[d];
        } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
            for (uint32_t k = 0u; k < 6u; k++) v_j[k] = qd[d + (int32_t)k];
        }
        if (p < 0) {
            memcpy(v[i], v_j, 6u * sizeof(float));
            memset(c_v[i], 0, 6u * sizeof(float));
        } else {
            float vp_x[6];
            xform_motion(Rr[i], pr[i], v[p], vp_x);
            for (uint32_t k = 0u; k < 6u; k++) v[i][k] = vp_x[k] + v_j[k];
            spatial_cross_m(v[i], v_j, c_v[i]);
        }
        memcpy(IA[i], pm->I_sym[i], 21u * sizeof(float));
        float Iv[6], vxIv[6];
        sym6_mul_vec(pm->I_sym[i], v[i], Iv);
        spatial_cross_f(v[i], Iv, vxIv);
        for (uint32_t k = 0u; k < 6u; k++) {
            float fe = (f_ext != NULL) ? f_ext[i * 6u + k] : 0.0f;
            pA[i][k] = vxIv[k] - fe;
        }
    }

    // Pass 2: backward articulated inertia & bias propagation.
    for (int32_t ii = (int32_t)nl - 1; ii >= 0; ii--) {
        const uint32_t i = (uint32_t)ii;
        const uint32_t jt = pm->joint[i];
        const int32_t d = pm->dof_off[i];
        const int32_t p = pm->parent[i];
        if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
            for (uint32_t r = 0u; r < 6u; r++) {
                U[i][r] = IA[i][g_sym6_idx[r][jt]];
            }
            const float dv = U[i][jt] + pm->arm[i];
            if (!isfinite(dv)) return BM_ERR_NONFINITE;
            if (!(dv > 1.0e-12f)) return BM_ERR_RANGE;
            d_piv[i] = dv;
            const float uv =
                tau[d] - pm->damp[i] * qd[d] - pA[i][jt];
            u_val[i] = uv;
            if (p >= 0) {
                const float inv_d = 1.0f / dv;
                float Ia[21];
                uint32_t idx = 0u;
                for (uint32_t r = 0u; r < 6u; r++) {
                    for (uint32_t c = r; c < 6u; c++) {
                        Ia[idx] = IA[i][idx] - U[i][r] * U[i][c] * inv_d;
                        idx++;
                    }
                }
                float Iac[6], pa[6], pa_p[6];
                sym6_mul_vec(Ia, c_v[i], Iac);
                const float u_over_d = uv * inv_d;
                for (uint32_t k = 0u; k < 6u; k++) {
                    pa[k] = pA[i][k] + Iac[k] + U[i][k] * u_over_d;
                }
                xform_sym6_accum(Rr[i], pr[i], Ia, IA[p]);
                xform_force(Rr[i], pr[i], pa, pa_p);
                for (uint32_t k = 0u; k < 6u; k++) pA[p][k] += pa_p[k];
            }
        } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FIXED) {
            if (p >= 0) {
                float Iac[6], pa[6], pa_p[6];
                sym6_mul_vec(IA[i], c_v[i], Iac);
                for (uint32_t k = 0u; k < 6u; k++) pa[k] = pA[i][k] + Iac[k];
                xform_sym6_accum(Rr[i], pr[i], IA[i], IA[p]);
                xform_force(Rr[i], pr[i], pa, pa_p);
                for (uint32_t k = 0u; k < 6u; k++) pA[p][k] += pa_p[k];
            }
        }
    }

    // Pass 3: forward accelerations & qdd.
    for (uint32_t i = 0u; i < nl; i++) {
        const int32_t p = pm->parent[i];
        float ap[6];
        if (p < 0) {
            xform_motion(Rr[i], pr[i], a0, ap);
        } else {
            xform_motion(Rr[i], pr[i], a[p], ap);
            for (uint32_t k = 0u; k < 6u; k++) ap[k] += c_v[i][k];
        }
        const uint32_t jt = pm->joint[i];
        const int32_t d = pm->dof_off[i];
        if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
            float dot = 0.0f;
            for (uint32_t k = 0u; k < 6u; k++) dot += U[i][k] * ap[k];
            const float qdd_i = (u_val[i] - dot) / d_piv[i];
            if (!isfinite(qdd_i)) return BM_ERR_NONFINITE;
            qdd_out[d] = qdd_i;
            memcpy(a[i], ap, 6u * sizeof(float));
            a[i][jt] += qdd_i;
        } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
            float IA_reg[21];
            memcpy(IA_reg, IA[i], 21u * sizeof(float));
            IA_reg[0] += pm->arm[i];
            IA_reg[6] += pm->arm[i];
            IA_reg[11] += pm->arm[i];
            IA_reg[15] += pm->arm[i];
            IA_reg[18] += pm->arm[i];
            IA_reg[20] += pm->arm[i];
            float IAap[6], rhs[6], qdd_f[6];
            sym6_mul_vec(IA[i], ap, IAap);
            for (uint32_t k = 0u; k < 6u; k++) {
                rhs[k] = tau[d + (int32_t)k] -
                         pm->damp[i] * qd[d + (int32_t)k] - pA[i][k] - IAap[k];
            }
            if (!chol6_solve(IA_reg, rhs, qdd_f)) return BM_ERR_RANGE;
            for (uint32_t k = 0u; k < 6u; k++) {
                if (!isfinite(qdd_f[k])) return BM_ERR_NONFINITE;
                qdd_out[d + (int32_t)k] = qdd_f[k];
                a[i][k] = ap[k] + qdd_f[k];
            }
        } else {
            memcpy(a[i], ap, 6u * sizeof(float));
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Normal-Mode ARM64 NEON Linear Algebra Kernels (Zero SVE/SME)
// ---------------------------------------------------------------------------

static inline float neon_dot_f32(const float *a, const float *b, uint32_t n)
{
    uint32_t i = 0u;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4u <= n; i += 4u) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float s = vaddvq_f32(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static inline int chol_factor_f32(const float *A, float *L, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        float *Li = L + i * n;
        for (uint32_t j = 0u; j < i; j++) {
            const float *Lj = L + j * n;
            const float dot = neon_dot_f32(Li, Lj, j);
            Li[j] = (A[i * n + j] - dot) / Lj[j];
        }
        const float diag = A[i * n + i] - neon_dot_f32(Li, Li, i);
        if (!(diag > 1.0e-12f) || !isfinite(diag)) return 0;
        Li[i] = sqrtf(diag);
        for (uint32_t j = i + 1u; j < n; j++) Li[j] = 0.0f;
    }
    return 1;
}

static inline void chol_solve_l_f32(const float *L, const float *b, float *y,
                                    uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        const float *Li = L + i * n;
        const float dot = neon_dot_f32(Li, y, i);
        y[i] = (b[i] - dot) / Li[i];
    }
}

static inline void chol_solve_lt_f32(const float *L, const float *y, float *x,
                                     uint32_t n)
{
    for (int32_t ii = (int32_t)n - 1; ii >= 0; ii--) {
        const uint32_t i = (uint32_t)ii;
        float sum = y[i];
        for (uint32_t k = i + 1u; k < n; k++) {
            sum -= L[k * n + i] * x[k];
        }
        x[i] = sum / L[i * n + i];
    }
}

// ---------------------------------------------------------------------------
// Pillar 3: Multi-Step Symplectic Contact Rollout + PGS Friction-Cone LCP
// ---------------------------------------------------------------------------

static inline void make_tangent_basis(const float n[3], float t1[3], float t2[3])
{
    float ref[3];
    if (fabsf(n[0]) < 0.9f) {
        ref[0] = 1.0f; ref[1] = 0.0f; ref[2] = 0.0f;
    } else {
        ref[0] = 0.0f; ref[1] = 1.0f; ref[2] = 0.0f;
    }
    cross3(ref, n, t1);
    const float len = sqrtf(t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]);
    const float inv = (len > 1.0e-12f) ? (1.0f / len) : 1.0f;
    t1[0] *= inv; t1[1] *= inv; t1[2] *= inv;
    cross3(n, t1, t2);
}

static inline bm_status eval_terrain(const bm_robotics_contact_params *cp,
                                     const float *hf, const float pc[3],
                                     float radius, float *phi_out,
                                     float n_out[3], float pk_out[3])
{
    if (cp->terrain == BM_ROBOTICS_TERRAIN_PLANE) {
        n_out[0] = cp->plane_normal[0];
        n_out[1] = cp->plane_normal[1];
        n_out[2] = cp->plane_normal[2];
        const float dist =
            n_out[0] * pc[0] + n_out[1] * pc[1] + n_out[2] * pc[2] -
            cp->plane_offset;
        *phi_out = dist - radius;
        pk_out[0] = pc[0] - radius * n_out[0];
        pk_out[1] = pc[1] - radius * n_out[1];
        pk_out[2] = pc[2] - radius * n_out[2];
        return BM_OK;
    }
    // Bilinear heightfield with strict float pre-clamp before int cast.
    const float fx_raw = (pc[0] - cp->hf_x0) / cp->hf_dx;
    const float fy_raw = (pc[1] - cp->hf_y0) / cp->hf_dy;
    if (!isfinite(fx_raw) || !isfinite(fy_raw)) return BM_ERR_NONFINITE;
    const float max_x = (float)(cp->hf_nx - 1u);
    const float max_y = (float)(cp->hf_ny - 1u);
    const float fx = fmaxf(0.0f, fminf(max_x, fx_raw));
    const float fy = fmaxf(0.0f, fminf(max_y, fy_raw));
    uint32_t ix = (uint32_t)(int)fmaxf(0.0f, fminf(max_x - 1.0f, floorf(fx)));
    uint32_t iy = (uint32_t)(int)fmaxf(0.0f, fminf(max_y - 1.0f, floorf(fy)));
    if (ix >= cp->hf_nx - 1u) ix = cp->hf_nx - 2u;
    if (iy >= cp->hf_ny - 1u) iy = cp->hf_ny - 2u;
    const float tx = fmaxf(0.0f, fminf(1.0f, fx - (float)ix));
    const float ty = fmaxf(0.0f, fminf(1.0f, fy - (float)iy));
    const uint32_t nx = cp->hf_nx;
    const float h00 = hf[iy * nx + ix];
    const float h10 = hf[iy * nx + (ix + 1u)];
    const float h01 = hf[(iy + 1u) * nx + ix];
    const float h11 = hf[(iy + 1u) * nx + (ix + 1u)];
    if (!isfinite(h00) || !isfinite(h10) || !isfinite(h01) || !isfinite(h11)) {
        return BM_ERR_NONFINITE;
    }
    const float h0 = h00 + tx * (h10 - h00);
    const float h1 = h01 + tx * (h11 - h01);
    const float h = h0 + ty * (h1 - h0);
    const float dhdx = ((1.0f - ty) * (h10 - h00) + ty * (h11 - h01)) / cp->hf_dx;
    const float dhdy = ((1.0f - tx) * (h01 - h00) + tx * (h11 - h10)) / cp->hf_dy;
    const float inv_n = 1.0f / sqrtf(dhdx * dhdx + dhdy * dhdy + 1.0f);
    n_out[0] = -dhdx * inv_n;
    n_out[1] = -dhdy * inv_n;
    n_out[2] = inv_n;
    *phi_out = (pc[2] - h) * n_out[2] - radius;
    pk_out[0] = pc[0] - radius * n_out[0];
    pk_out[1] = pc[1] - radius * n_out[1];
    pk_out[2] = pc[2] - radius * n_out[2];
    return BM_OK;
}

static bm_status step_contact_one(const rob_prep_model *pm,
                                  const bm_robotics_contact_params *cp,
                                  const float *hf, const float *q_in,
                                  const float *qd_in, const float *tau,
                                  float *q_out, float *qd_out,
                                  float *lambda_out, uint32_t *act_out)
{
    const uint32_t nd = pm->n_dof;
    const uint32_t nl = pm->n_links;
    bm_status st = check_vec_finite_range(q_in, nd);
    if (st != BM_OK) return st;
    st = check_vec_finite_range(qd_in, nd);
    if (st != BM_OK) return st;
    st = check_vec_finite_range(tau, nd);
    if (st != BM_OK) return st;

    float q_cur[BM_ROBOTICS_MAX_DOF];
    float qd_cur[BM_ROBOTICS_MAX_DOF];
    float qdd[BM_ROBOTICS_MAX_DOF];
    float qd_star[BM_ROBOTICS_MAX_DOF];
    float Rw[BM_ROBOTICS_MAX_LINKS][9];
    float pw[BM_ROBOTICS_MAX_LINKS][3];
    float M[BM_ROBOTICS_MAX_DOF * BM_ROBOTICS_MAX_DOF];
    float L[BM_ROBOTICS_MAX_DOF * BM_ROBOTICS_MAX_DOF];
    // Up to 16 active contacts * 3 rows = 48 rows.
    float Jc[BM_ROBOTICS_MAX_CONTACTS * 3u * BM_ROBOTICS_MAX_DOF];
    float Y[BM_ROBOTICS_MAX_CONTACTS * 3u * BM_ROBOTICS_MAX_DOF];
    float W[(BM_ROBOTICS_MAX_CONTACTS * 3u) * (BM_ROBOTICS_MAX_CONTACTS * 3u)];
    float rhs[BM_ROBOTICS_MAX_CONTACTS * 3u];
    float lam[BM_ROBOTICS_MAX_CONTACTS * 3u];
    uint32_t act_idx[BM_ROBOTICS_MAX_CONTACTS];
    float act_mu[BM_ROBOTICS_MAX_CONTACTS];

    memcpy(q_cur, q_in, nd * sizeof(float));
    memcpy(qd_cur, qd_in, nd * sizeof(float));

    uint32_t last_n_act = 0u;
    float last_lam[BM_ROBOTICS_MAX_CONTACTS * 3u];
    memset(last_lam, 0, sizeof last_lam);

    for (uint32_t step = 0u; step < cp->n_steps; step++) {
        st = aba_one(pm, q_cur, qd_cur, tau, NULL, qdd, Rw, pw);
        if (st != BM_OK) return st;
        for (uint32_t d = 0u; d < nd; d++) {
            qd_star[d] = qd_cur[d] + cp->dt * qdd[d];
            if (!isfinite(qd_star[d])) return BM_ERR_NONFINITE;
        }

        // Contact detection against terrain.
        uint32_t n_act = 0u;
        float act_phi[BM_ROBOTICS_MAX_CONTACTS];
        float act_n[BM_ROBOTICS_MAX_CONTACTS][3];
        float act_t1[BM_ROBOTICS_MAX_CONTACTS][3];
        float act_t2[BM_ROBOTICS_MAX_CONTACTS][3];
        float act_pk[BM_ROBOTICS_MAX_CONTACTS][3];

        for (uint32_t s = 0u; s < cp->n_spheres; s++) {
            const bm_robotics_contact_sphere *sp = &cp->spheres[s];
            const uint32_t li = sp->link_idx;
            float loc_w[3], pc[3], n_c[3], pk[3], phi = 0.0f;
            mat3_mul_vec(Rw[li], sp->local_pos, loc_w);
            pc[0] = pw[li][0] + loc_w[0];
            pc[1] = pw[li][1] + loc_w[1];
            pc[2] = pw[li][2] + loc_w[2];
            st = eval_terrain(cp, hf, pc, sp->radius, &phi, n_c, pk);
            if (st != BM_OK) return st;
            if (phi <= cp->contact_margin) {
                act_idx[n_act] = s;
                act_phi[n_act] = phi;
                act_mu[n_act] = sp->mu;
                memcpy(act_n[n_act], n_c, 3u * sizeof(float));
                make_tangent_basis(n_c, act_t1[n_act], act_t2[n_act]);
                memcpy(act_pk[n_act], pk, 3u * sizeof(float));
                n_act++;
            }
        }

        if (n_act > 0u) {
            const uint32_t nc3 = n_act * 3u;
            memset(Jc, 0, (size_t)nc3 * nd * sizeof(float));
            // Build 3 x nd contact Jacobian per active contact.
            for (uint32_t a = 0u; a < n_act; a++) {
                const uint32_t s = act_idx[a];
                const uint32_t li = cp->spheres[s].link_idx;
                float *Jn = Jc + (a * 3u + 0u) * nd;
                float *Jt1 = Jc + (a * 3u + 1u) * nd;
                float *Jt2 = Jc + (a * 3u + 2u) * nd;
                int32_t cur = (int32_t)li;
                while (cur >= 0) {
                    const uint32_t k = (uint32_t)cur;
                    const uint32_t jt = pm->joint[k];
                    const int32_t d = pm->dof_off[k];
                    if (jt <= (uint32_t)BM_ROBOTICS_JOINT_REVOLUTE_Z) {
                        const float aw[3] = {Rw[k][0u * 3u + jt],
                                             Rw[k][1u * 3u + jt],
                                             Rw[k][2u * 3u + jt]};
                        const float r[3] = {act_pk[a][0] - pw[k][0],
                                            act_pk[a][1] - pw[k][1],
                                            act_pk[a][2] - pw[k][2]};
                        float vl[3];
                        cross3(aw, r, vl);
                        Jn[d] = act_n[a][0] * vl[0] + act_n[a][1] * vl[1] +
                                act_n[a][2] * vl[2];
                        Jt1[d] = act_t1[a][0] * vl[0] + act_t1[a][1] * vl[1] +
                                 act_t1[a][2] * vl[2];
                        Jt2[d] = act_t2[a][0] * vl[0] + act_t2[a][1] * vl[1] +
                                 act_t2[a][2] * vl[2];
                    } else if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
                        const uint32_t ax =
                            jt - (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_X;
                        const float vl[3] = {Rw[k][0u * 3u + ax],
                                             Rw[k][1u * 3u + ax],
                                             Rw[k][2u * 3u + ax]};
                        Jn[d] = act_n[a][0] * vl[0] + act_n[a][1] * vl[1] +
                                act_n[a][2] * vl[2];
                        Jt1[d] = act_t1[a][0] * vl[0] + act_t1[a][1] * vl[1] +
                                 act_t1[a][2] * vl[2];
                        Jt2[d] = act_t2[a][0] * vl[0] + act_t2[a][1] * vl[1] +
                                 act_t2[a][2] * vl[2];
                    } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
                        const float r[3] = {act_pk[a][0] - pw[k][0],
                                            act_pk[a][1] - pw[k][1],
                                            act_pk[a][2] - pw[k][2]};
                        for (uint32_t ax = 0u; ax < 3u; ax++) {
                            const float col[3] = {Rw[k][0u * 3u + ax],
                                                  Rw[k][1u * 3u + ax],
                                                  Rw[k][2u * 3u + ax]};
                            float vl[3];
                            cross3(col, r, vl);
                            const uint32_t ca = (uint32_t)d + ax;
                            const uint32_t cl = (uint32_t)d + 3u + ax;
                            Jn[ca] = act_n[a][0] * vl[0] + act_n[a][1] * vl[1] +
                                     act_n[a][2] * vl[2];
                            Jt1[ca] = act_t1[a][0] * vl[0] +
                                      act_t1[a][1] * vl[1] +
                                      act_t1[a][2] * vl[2];
                            Jt2[ca] = act_t2[a][0] * vl[0] +
                                      act_t2[a][1] * vl[1] +
                                      act_t2[a][2] * vl[2];
                            Jn[cl] = act_n[a][0] * col[0] +
                                     act_n[a][1] * col[1] +
                                     act_n[a][2] * col[2];
                            Jt1[cl] = act_t1[a][0] * col[0] +
                                      act_t1[a][1] * col[1] +
                                      act_t1[a][2] * col[2];
                            Jt2[cl] = act_t2[a][0] * col[0] +
                                      act_t2[a][1] * col[1] +
                                      act_t2[a][2] * col[2];
                        }
                    }
                    cur = pm->parent[k];
                }
            }

            st = crba_one(pm, q_cur, M);
            if (st != BM_OK) return st;
            if (!chol_factor_f32(M, L, nd)) return BM_ERR_RANGE;

            // Solve L * Y[r]^T = Jc[r]^T for each contact row r.
            for (uint32_t r = 0u; r < nc3; r++) {
                chol_solve_l_f32(L, Jc + r * nd, Y + r * nd, nd);
            }
            // Delassus matrix W = Y * Y^T + cfm * I.
            for (uint32_t r = 0u; r < nc3; r++) {
                for (uint32_t c = 0u; c <= r; c++) {
                    float val = neon_dot_f32(Y + r * nd, Y + c * nd, nd);
                    if (r == c) val += cp->cfm;
                    W[r * nc3 + c] = val;
                    W[c * nc3 + r] = val;
                }
            }
            // Free velocity + Baumgarte ERP + restitution bias.
            for (uint32_t a = 0u; a < n_act; a++) {
                const uint32_t s = act_idx[a];
                const uint32_t r0 = a * 3u;
                const float vn_free = neon_dot_f32(Jc + r0 * nd, qd_star, nd);
                const float vn_prev = neon_dot_f32(Jc + r0 * nd, qd_cur, nd);
                float bias = 0.0f;
                if (act_phi[a] < 0.0f && cp->erp > 0.0f) {
                    bias += (cp->erp / cp->dt) * act_phi[a];
                }
                if (vn_prev < -cp->restitution_thresh &&
                    cp->spheres[s].restitution > 0.0f) {
                    bias += cp->spheres[s].restitution * vn_prev;
                }
                rhs[r0 + 0u] = vn_free + bias;
                rhs[r0 + 1u] = neon_dot_f32(Jc + (r0 + 1u) * nd, qd_star, nd);
                rhs[r0 + 2u] = neon_dot_f32(Jc + (r0 + 2u) * nd, qd_star, nd);
            }

            // Projected Gauss-Seidel (PGS) with isotropic Coulomb friction cone.
            memset(lam, 0, nc3 * sizeof(float));
            for (uint32_t it = 0u; it < cp->pgs_iters; it++) {
                for (uint32_t a = 0u; a < n_act; a++) {
                    const uint32_t r0 = a * 3u;
                    const float dn = W[r0 * nc3 + r0];
                    if (dn > 1.0e-12f) {
                        const float res_n =
                            rhs[r0] + neon_dot_f32(W + r0 * nc3, lam, nc3);
                        float ln = lam[r0] - res_n / dn;
                        if (ln < 0.0f) ln = 0.0f;
                        lam[r0] = ln;
                    }
                    const float lim = act_mu[a] * lam[r0];
                    if (lim <= 0.0f) {
                        lam[r0 + 1u] = 0.0f;
                        lam[r0 + 2u] = 0.0f;
                    } else {
                        const uint32_t r1 = r0 + 1u;
                        const uint32_t r2 = r0 + 2u;
                        const float d1 = W[r1 * nc3 + r1];
                        if (d1 > 1.0e-12f) {
                            const float res1 =
                                rhs[r1] + neon_dot_f32(W + r1 * nc3, lam, nc3);
                            lam[r1] -= res1 / d1;
                        }
                        const float d2 = W[r2 * nc3 + r2];
                        if (d2 > 1.0e-12f) {
                            const float res2 =
                                rhs[r2] + neon_dot_f32(W + r2 * nc3, lam, nc3);
                            lam[r2] -= res2 / d2;
                        }
                        const float lt1 = lam[r1];
                        const float lt2 = lam[r2];
                        const float mag = sqrtf(lt1 * lt1 + lt2 * lt2);
                        if (mag > lim) {
                            const float sc = lim / mag;
                            lam[r1] = lt1 * sc;
                            lam[r2] = lt2 * sc;
                        }
                    }
                }
            }

            // Apply generalized impulse: dqd = M^{-1} (Jc^T * lam).
            float tau_imp[BM_ROBOTICS_MAX_DOF];
            float tmp_y[BM_ROBOTICS_MAX_DOF];
            float dqd[BM_ROBOTICS_MAX_DOF];
            memset(tau_imp, 0, nd * sizeof(float));
            for (uint32_t r = 0u; r < nc3; r++) {
                const float lr = lam[r];
                const float *Jr = Jc + r * nd;
                for (uint32_t d = 0u; d < nd; d++) tau_imp[d] += Jr[d] * lr;
            }
            chol_solve_l_f32(L, tau_imp, tmp_y, nd);
            chol_solve_lt_f32(L, tmp_y, dqd, nd);
            for (uint32_t d = 0u; d < nd; d++) {
                qd_cur[d] = qd_star[d] + dqd[d];
                if (!isfinite(qd_cur[d])) return BM_ERR_NONFINITE;
            }
        } else {
            memcpy(qd_cur, qd_star, nd * sizeof(float));
        }

        // Semi-implicit Euler position integration (exact SO(3) exp/log for FREE).
        for (uint32_t i = 0u; i < nl; i++) {
            const uint32_t jt = pm->joint[i];
            const int32_t d = pm->dof_off[i];
            if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
                q_cur[d] += cp->dt * qd_cur[d];
            } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
                float RJ[9], dR[9], Rnext[9], wdt[3], vw[3];
                so3_exp(q_cur + d, RJ);
                wdt[0] = cp->dt * qd_cur[d + 0];
                wdt[1] = cp->dt * qd_cur[d + 1];
                wdt[2] = cp->dt * qd_cur[d + 2];
                so3_exp(wdt, dR);
                mat3_mul(RJ, dR, Rnext);
                so3_log(Rnext, q_cur + d);
                mat3_mul_vec(RJ, qd_cur + d + 3, vw);
                q_cur[d + 3] += cp->dt * vw[0];
                q_cur[d + 4] += cp->dt * vw[1];
                q_cur[d + 5] += cp->dt * vw[2];
            }
        }
        for (uint32_t d = 0u; d < nd; d++) {
            if (!isfinite(q_cur[d])) return BM_ERR_NONFINITE;
        }

        if (step + 1u == cp->n_steps) {
            last_n_act = n_act;
            memset(last_lam, 0, cp->n_spheres * 3u * sizeof(float));
            for (uint32_t a = 0u; a < n_act; a++) {
                const uint32_t s = act_idx[a];
                last_lam[s * 3u + 0u] = lam[a * 3u + 0u];
                last_lam[s * 3u + 1u] = lam[a * 3u + 1u];
                last_lam[s * 3u + 2u] = lam[a * 3u + 2u];
            }
        }
    }

    memcpy(q_out, q_cur, nd * sizeof(float));
    memcpy(qd_out, qd_cur, nd * sizeof(float));
    if (lambda_out != NULL && cp->n_spheres > 0u) {
        memcpy(lambda_out, last_lam, cp->n_spheres * 3u * sizeof(float));
    }
    if (act_out != NULL) *act_out = last_n_act;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Finite-Horizon iLQR Trajectory Optimizer
// ---------------------------------------------------------------------------

static inline void ilqr_step_dyn(const float *A, const float *B, const float *d,
                                 const float *x, const float *u, float *xn,
                                 uint32_t nx, uint32_t nu, int is_nl,
                                 float g_nl, float c_nl)
{
    const uint32_t half = nx >> 1;
    for (uint32_t i = 0u; i < nx; i++) {
        float val = (d != NULL) ? d[i] : 0.0f;
        val += neon_dot_f32(A + i * nx, x, nx);
        val += neon_dot_f32(B + i * nu, u, nu);
        if (is_nl) {
            const uint32_t p = (nx > 1u) ? ((i + half) % nx) : 0u;
            val += g_nl * sinf(x[p]) + c_nl * tanhf(x[i]);
        }
        xn[i] = val;
    }
}

static inline float ilqr_rollout_cost(const float *A, const float *B,
                                      const float *d, const float *Q,
                                      const float *R, const float *Qf,
                                      const float *x_ref, const float *x0,
                                      const float *u_seq, float *x_seq,
                                      uint32_t nx, uint32_t nu, uint32_t T,
                                      int is_nl, float g_nl, float c_nl)
{
    memcpy(x_seq, x0, nx * sizeof(float));
    double J = 0.0;
    for (uint32_t t = 0u; t < T; t++) {
        const float *xt = x_seq + t * nx;
        const float *ut = u_seq + t * nu;
        const float *xr = (x_ref != NULL) ? (x_ref + t * nx) : NULL;
        for (uint32_t i = 0u; i < nx; i++) {
            const double dx = (double)xt[i] - (xr != NULL ? (double)xr[i] : 0.0);
            J += 0.5 * (double)Q[i] * dx * dx;
        }
        for (uint32_t m = 0u; m < nu; m++) {
            const double um = (double)ut[m];
            J += 0.5 * (double)R[m] * um * um;
        }
        ilqr_step_dyn(A, B, d, xt, ut, x_seq + (t + 1u) * nx, nx, nu, is_nl,
                      g_nl, c_nl);
    }
    const float *xT = x_seq + T * nx;
    const float *xrT = (x_ref != NULL) ? (x_ref + T * nx) : NULL;
    for (uint32_t i = 0u; i < nx; i++) {
        const double dx = (double)xT[i] - (xrT != NULL ? (double)xrT[i] : 0.0);
        J += 0.5 * (double)Qf[i] * dx * dx;
    }
    return (float)J;
}

static bm_status ilqr_one(const bm_robotics_ilqr_params *ip, const float *A,
                          const float *B, const float *d_vec, const float *Q,
                          const float *R, const float *Qf, const float *x0,
                          const float *x_ref, const float *u_init,
                          const float *u_min, const float *u_max, float *x_out,
                          float *u_out, float *cost_out, uint32_t *conv_out,
                          float *ws)
{
    const uint32_t nx = ip->n_x;
    const uint32_t nu = ip->n_u;
    const uint32_t T = ip->horizon;
    const int is_nl = (ip->dyn_type == BM_ROBOTICS_ILQR_DYN_NONLINEAR);
    const int has_box = (u_min != NULL && u_max != NULL);

    bm_status st = check_vec_finite_range(A, nx * nx);
    if (st != BM_OK) return st;
    st = check_vec_finite_range(B, nx * nu);
    if (st != BM_OK) return st;
    if (d_vec != NULL) {
        st = check_vec_finite_range(d_vec, nx);
        if (st != BM_OK) return st;
    }
    st = check_vec_finite_range(x0, nx);
    if (st != BM_OK) return st;
    if (x_ref != NULL) {
        st = check_vec_finite_range(x_ref, (T + 1u) * nx);
        if (st != BM_OK) return st;
    }
    st = check_vec_finite_range(u_init, T * nu);
    if (st != BM_OK) return st;

    // Partition per-worker workspace ws (zero malloc inside loop!).
    float *u_cur = ws;
    float *x_cur = u_cur + T * nu;
    float *u_try = x_cur + (T + 1u) * nx;
    float *x_try = u_try + T * nu;
    float *k_seq = x_try + (T + 1u) * nx;
    float *K_seq = k_seq + T * nu;

    for (uint32_t t = 0u; t < T; t++) {
        for (uint32_t m = 0u; m < nu; m++) {
            float v = u_init[t * nu + m];
            if (has_box) v = fmaxf(u_min[m], fminf(u_max[m], v));
            u_cur[t * nu + m] = v;
        }
    }

    float J_cur =
        ilqr_rollout_cost(A, B, d_vec, Q, R, Qf, x_ref, x0, u_cur, x_cur, nx,
                          nu, T, is_nl, ip->g_nl, ip->c_nl);
    if (!isfinite(J_cur)) return BM_ERR_NONFINITE;

    float reg = ip->reg_init;
    uint32_t converged = 0u;

    float Vx[BM_ROBOTICS_ILQR_MAX_NX];
    float Vxx[BM_ROBOTICS_ILQR_MAX_NX * BM_ROBOTICS_ILQR_MAX_NX];
    float Fx[BM_ROBOTICS_ILQR_MAX_NX * BM_ROBOTICS_ILQR_MAX_NX];
    float tmp_xx[BM_ROBOTICS_ILQR_MAX_NX * BM_ROBOTICS_ILQR_MAX_NX];
    float tmp_ux[BM_ROBOTICS_ILQR_MAX_NU * BM_ROBOTICS_ILQR_MAX_NX];
    float Qx[BM_ROBOTICS_ILQR_MAX_NX];
    float Qu[BM_ROBOTICS_ILQR_MAX_NU];
    float Qxx[BM_ROBOTICS_ILQR_MAX_NX * BM_ROBOTICS_ILQR_MAX_NX];
    float Qux[BM_ROBOTICS_ILQR_MAX_NU * BM_ROBOTICS_ILQR_MAX_NX];
    float Quu[BM_ROBOTICS_ILQR_MAX_NU * BM_ROBOTICS_ILQR_MAX_NU];
    float Quu_eff[BM_ROBOTICS_ILQR_MAX_NU * BM_ROBOTICS_ILQR_MAX_NU];
    float Lu[BM_ROBOTICS_ILQR_MAX_NU * BM_ROBOTICS_ILQR_MAX_NU];
    float col_rhs[BM_ROBOTICS_ILQR_MAX_NU];
    float col_y[BM_ROBOTICS_ILQR_MAX_NU];
    float col_sol[BM_ROBOTICS_ILQR_MAX_NU];
    float Quu_k[BM_ROBOTICS_ILQR_MAX_NU];
    float Quu_K[BM_ROBOTICS_ILQR_MAX_NU * BM_ROBOTICS_ILQR_MAX_NX];
    const uint32_t half = nx >> 1;
    static const float alphas[6] = {1.0f, 0.5f, 0.25f, 0.125f, 0.0625f,
                                    0.03125f};

    for (uint32_t iter = 0u; iter < ip->max_iters; iter++) {
        // Backward Riccati pass with LM regularization retries.
        int bwd_ok = 0;
        for (uint32_t retry = 0u; retry < 8u; retry++) {
            const float *xT = x_cur + T * nx;
            const float *xrT = (x_ref != NULL) ? (x_ref + T * nx) : NULL;
            memset(Vxx, 0, nx * nx * sizeof(float));
            for (uint32_t i = 0u; i < nx; i++) {
                const float dx = xT[i] - (xrT != NULL ? xrT[i] : 0.0f);
                Vx[i] = Qf[i] * dx;
                Vxx[i * nx + i] = Qf[i];
            }
            bwd_ok = 1;
            for (int32_t tt = (int32_t)T - 1; tt >= 0; tt--) {
                const uint32_t t = (uint32_t)tt;
                const float *xt = x_cur + t * nx;
                const float *ut = u_cur + t * nu;
                const float *xr = (x_ref != NULL) ? (x_ref + t * nx) : NULL;

                // Exact analytic Jacobian Fx = df/dx.
                memcpy(Fx, A, nx * nx * sizeof(float));
                if (is_nl) {
                    for (uint32_t i = 0u; i < nx; i++) {
                        const uint32_t p = (nx > 1u) ? ((i + half) % nx) : 0u;
                        Fx[i * nx + p] += ip->g_nl * cosf(xt[p]);
                        const float th = tanhf(xt[i]);
                        Fx[i * nx + i] += ip->c_nl * (1.0f - th * th);
                    }
                }

                // Qx = Q*(x - xref) + Fx^T * Vx, Qu = R*u + B^T * Vx.
                for (uint32_t j = 0u; j < nx; j++) {
                    float s = Q[j] * (xt[j] - (xr != NULL ? xr[j] : 0.0f));
                    for (uint32_t i = 0u; i < nx; i++) s += Fx[i * nx + j] * Vx[i];
                    Qx[j] = s;
                }
                for (uint32_t m = 0u; m < nu; m++) {
                    float s = R[m] * ut[m];
                    for (uint32_t i = 0u; i < nx; i++) s += B[i * nu + m] * Vx[i];
                    Qu[m] = s;
                }

                // tmp_xx = Vxx * Fx (nx x nx)
                for (uint32_t i = 0u; i < nx; i++) {
                    const float *Vrow = Vxx + i * nx;
                    for (uint32_t j = 0u; j < nx; j++) {
                        float s = 0.0f;
                        for (uint32_t k = 0u; k < nx; k++) {
                            s += Vrow[k] * Fx[k * nx + j];
                        }
                        tmp_xx[i * nx + j] = s;
                    }
                }
                // Qxx = diag(Q) + Fx^T * tmp_xx
                for (uint32_t i = 0u; i < nx; i++) {
                    for (uint32_t j = 0u; j <= i; j++) {
                        float s = (i == j) ? Q[i] : 0.0f;
                        for (uint32_t k = 0u; k < nx; k++) {
                            s += Fx[k * nx + i] * tmp_xx[k * nx + j];
                        }
                        Qxx[i * nx + j] = s;
                        Qxx[j * nx + i] = s;
                    }
                }
                // Qux = B^T * tmp_xx (nu x nx)
                for (uint32_t m = 0u; m < nu; m++) {
                    for (uint32_t j = 0u; j < nx; j++) {
                        float s = 0.0f;
                        for (uint32_t k = 0u; k < nx; k++) {
                            s += B[k * nu + m] * tmp_xx[k * nx + j];
                        }
                        Qux[m * nx + j] = s;
                    }
                }
                // tmp_ux = B^T * Vxx (nu x nx), Quu = diag(R) + tmp_ux * B
                for (uint32_t m = 0u; m < nu; m++) {
                    for (uint32_t j = 0u; j < nx; j++) {
                        float s = 0.0f;
                        for (uint32_t k = 0u; k < nx; k++) {
                            s += B[k * nu + m] * Vxx[k * nx + j];
                        }
                        tmp_ux[m * nx + j] = s;
                    }
                }
                for (uint32_t m = 0u; m < nu; m++) {
                    for (uint32_t l = 0u; l <= m; l++) {
                        float s = (m == l) ? R[m] : 0.0f;
                        for (uint32_t k = 0u; k < nx; k++) {
                            s += tmp_ux[m * nx + k] * B[k * nu + l];
                        }
                        Quu[m * nu + l] = s;
                        Quu[l * nu + m] = s;
                    }
                }

                // Active-set clamped mask for box constraints + LM reg.
                uint32_t clamped_mask = 0u;
                if (has_box) {
                    for (uint32_t m = 0u; m < nu; m++) {
                        if ((ut[m] <= u_min[m] + 1.0e-6f && Qu[m] > 0.0f) ||
                            (ut[m] >= u_max[m] - 1.0e-6f && Qu[m] < 0.0f)) {
                            clamped_mask |= (1u << m);
                        }
                    }
                }
                for (uint32_t m = 0u; m < nu; m++) {
                    const int cm = (int)((clamped_mask >> m) & 1u);
                    for (uint32_t l = 0u; l < nu; l++) {
                        const int cl = (int)((clamped_mask >> l) & 1u);
                        if (cm || cl) {
                            Quu_eff[m * nu + l] = (m == l) ? 1.0f : 0.0f;
                        } else {
                            Quu_eff[m * nu + l] =
                                Quu[m * nu + l] + (m == l ? reg : 0.0f);
                        }
                    }
                }
                if (!chol_factor_f32(Quu_eff, Lu, nu)) {
                    bwd_ok = 0;
                    break;
                }

                float *kt = k_seq + t * nu;
                float *Kt = K_seq + t * nu * nx;
                for (uint32_t m = 0u; m < nu; m++) {
                    col_rhs[m] =
                        ((clamped_mask >> m) & 1u) ? 0.0f : -Qu[m];
                }
                chol_solve_l_f32(Lu, col_rhs, col_y, nu);
                chol_solve_lt_f32(Lu, col_y, kt, nu);

                for (uint32_t j = 0u; j < nx; j++) {
                    for (uint32_t m = 0u; m < nu; m++) {
                        col_rhs[m] = ((clamped_mask >> m) & 1u)
                                         ? 0.0f
                                         : -Qux[m * nx + j];
                    }
                    chol_solve_l_f32(Lu, col_rhs, col_y, nu);
                    chol_solve_lt_f32(Lu, col_y, col_sol, nu);
                    for (uint32_t m = 0u; m < nu; m++) {
                        Kt[m * nx + j] = col_sol[m];
                    }
                }

                // Tassa symmetric Joseph value-function update:
                // Vx = Qx + K^T (Quu*k + Qu) + Qux^T k
                // Vxx = Qxx + K^T (Quu*K) + K^T Qux + Qux^T K
                for (uint32_t m = 0u; m < nu; m++) {
                    Quu_k[m] = neon_dot_f32(Quu + m * nu, kt, nu);
                }
                for (uint32_t i = 0u; i < nx; i++) {
                    float s = Qx[i];
                    for (uint32_t m = 0u; m < nu; m++) {
                        s += Kt[m * nx + i] * (Quu_k[m] + Qu[m]) +
                             Qux[m * nx + i] * kt[m];
                    }
                    Vx[i] = s;
                }
                for (uint32_t m = 0u; m < nu; m++) {
                    for (uint32_t j = 0u; j < nx; j++) {
                        float s = 0.0f;
                        for (uint32_t l = 0u; l < nu; l++) {
                            s += Quu[m * nu + l] * Kt[l * nx + j];
                        }
                        Quu_K[m * nx + j] = s;
                    }
                }
                for (uint32_t i = 0u; i < nx; i++) {
                    for (uint32_t j = 0u; j <= i; j++) {
                        float s = Qxx[i * nx + j];
                        for (uint32_t m = 0u; m < nu; m++) {
                            s += Kt[m * nx + i] * Quu_K[m * nx + j] +
                                 Kt[m * nx + i] * Qux[m * nx + j] +
                                 Qux[m * nx + i] * Kt[m * nx + j];
                        }
                        Vxx[i * nx + j] = s;
                        Vxx[j * nx + i] = s;
                    }
                }
            }
            if (bwd_ok) break;
            reg = fmaxf(reg * 10.0f, fmaxf(ip->reg_min, 1.0e-4f));
            if (reg > ip->reg_max) break;
        }
        if (!bwd_ok) break;

        // Forward backtracking line search.
        int accepted = 0;
        float J_prev = J_cur;
        for (uint32_t ai = 0u; ai < 6u; ai++) {
            const float alpha = alphas[ai];
            memcpy(x_try, x0, nx * sizeof(float));
            double J_new_d = 0.0;
            int finite_ok = 1;
            for (uint32_t t = 0u; t < T; t++) {
                const float *xt = x_cur + t * nx;
                const float *xn = x_try + t * nx;
                const float *ut = u_cur + t * nu;
                const float *kt = k_seq + t * nu;
                const float *Kt = K_seq + t * nu * nx;
                float *un = u_try + t * nu;
                float dx[BM_ROBOTICS_ILQR_MAX_NX];
                for (uint32_t i = 0u; i < nx; i++) dx[i] = xn[i] - xt[i];
                for (uint32_t m = 0u; m < nu; m++) {
                    float val =
                        ut[m] + alpha * kt[m] + neon_dot_f32(Kt + m * nx, dx, nx);
                    if (has_box) val = fmaxf(u_min[m], fminf(u_max[m], val));
                    if (!isfinite(val)) { finite_ok = 0; break; }
                    un[m] = val;
                }
                if (!finite_ok) break;
                const float *xr = (x_ref != NULL) ? (x_ref + t * nx) : NULL;
                for (uint32_t i = 0u; i < nx; i++) {
                    const double e =
                        (double)xn[i] - (xr != NULL ? (double)xr[i] : 0.0);
                    J_new_d += 0.5 * (double)Q[i] * e * e;
                }
                for (uint32_t m = 0u; m < nu; m++) {
                    const double um = (double)un[m];
                    J_new_d += 0.5 * (double)R[m] * um * um;
                }
                ilqr_step_dyn(A, B, d_vec, xn, un, x_try + (t + 1u) * nx, nx,
                              nu, is_nl, ip->g_nl, ip->c_nl);
            }
            if (!finite_ok) continue;
            const float *xT = x_try + T * nx;
            const float *xrT = (x_ref != NULL) ? (x_ref + T * nx) : NULL;
            for (uint32_t i = 0u; i < nx; i++) {
                if (!isfinite(xT[i])) { finite_ok = 0; break; }
                const double e =
                    (double)xT[i] - (xrT != NULL ? (double)xrT[i] : 0.0);
                J_new_d += 0.5 * (double)Qf[i] * e * e;
            }
            if (!finite_ok || !isfinite(J_new_d)) continue;
            const float J_new = (float)J_new_d;
            if (J_new <= J_cur) {
                memcpy(x_cur, x_try, (T + 1u) * nx * sizeof(float));
                memcpy(u_cur, u_try, T * nu * sizeof(float));
                J_cur = J_new;
                accepted = 1;
                reg = fmaxf(reg * 0.25f, ip->reg_min);
                break;
            }
        }
        if (accepted) {
            if (fabsf(J_prev - J_cur) <= ip->tol * (1.0f + fabsf(J_cur))) {
                converged = 1u;
                break;
            }
        } else {
            reg = fmaxf(reg * 10.0f, fmaxf(ip->reg_min, 1.0e-4f));
            if (reg >= ip->reg_max) break;
        }
    }

    memcpy(x_out, x_cur, (T + 1u) * nx * sizeof(float));
    memcpy(u_out, u_cur, T * nu * sizeof(float));
    if (cost_out != NULL) *cost_out = J_cur;
    if (conv_out != NULL) *conv_out = converged;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Hidden Range-Slice Workers for Multi-Thread CPU & Whole-Machine HETERO
// ---------------------------------------------------------------------------

typedef struct fk_job {
    const rob_prep_model *pm;
    const float *q;
    const float *qd;
    float *pos_out;
    float *rot_out;
    float *vel_out;
    float *jac_out;
    uint32_t ee_link;
    float ee_off[3];
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    int err;
} fk_job;

static void fk_worker(void *ctx, uint32_t idx)
{
    fk_job *j = (fk_job *)ctx;
    const uint32_t tot = j->b_end - j->b_start;
    const uint32_t s = j->b_start + (uint32_t)(((uint64_t)tot * idx) / j->parts);
    const uint32_t e =
        j->b_start + (uint32_t)(((uint64_t)tot * (idx + 1u)) / j->parts);
    const uint32_t nl = j->pm->n_links;
    const uint32_t nd = j->pm->n_dof;
    for (uint32_t b = s; b < e; b++) {
        bm_status st = fk_jac_one(
            j->pm, j->q + (size_t)b * nd,
            j->qd != NULL ? (j->qd + (size_t)b * nd) : NULL, j->ee_link,
            j->ee_off, j->pos_out + (size_t)b * nl * 3u,
            j->rot_out + (size_t)b * nl * 9u,
            j->vel_out != NULL ? (j->vel_out + (size_t)b * nl * 6u) : NULL,
            j->jac_out + (size_t)b * 6u * nd);
        if (st != BM_OK) record_err_atomic(&j->err, st);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_robotics_fk_jac_range(
    const bm_robotics_model *model, const float *q, const float *qd,
    float *pos_out, float *rot_out, float *vel_out, float *jac_out,
    const bm_robotics_fk_jac_params *params, uint32_t b_start, uint32_t b_end)
{
    if (b_start >= b_end) return BM_OK;
    rob_prep_model pm;
    prep_model(model, &pm);
    const uint32_t n = b_end - b_start;
    const uint32_t parts = resolve_threads(params->threads, n, 16u);
    fk_job job = {&pm, q, qd, pos_out, rot_out, vel_out, jac_out,
                  params->ee_link,
                  {params->ee_offset[0], params->ee_offset[1],
                   params->ee_offset[2]},
                  b_start, b_end, parts, (int)BM_OK};
    if (parts <= 1u) fk_worker(&job, 0u);
    else bm_sme_pool_run(fk_worker, &job, parts);
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
}

typedef struct rnea_job {
    const rob_prep_model *pm;
    const float *q;
    const float *qd;
    const float *qdd;
    const float *f_ext;
    float *tau_out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    int err;
} rnea_job;

// ---------------------------------------------------------------------------
// 4-Wide Normal-Mode ARM64 NEON Batched Spatial Algebra (RNEA & O(N) ABA)
// ---------------------------------------------------------------------------

static inline void neon_sincos4(float32x4_t x, float32x4_t *s_out,
                                float32x4_t *c_out)
{
    if (vmaxvq_f32(vabsq_f32(x)) > 100.0f) {
        float xv[4], sv[4], cv[4];
        vst1q_f32(xv, x);
        for (int k = 0; k < 4; k++) {
            sv[k] = sinf(xv[k]);
            cv[k] = cosf(xv[k]);
        }
        *s_out = vld1q_f32(sv);
        *c_out = vld1q_f32(cv);
        return;
    }
    const float32x4_t inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t q = vrndnq_f32(vmulq_f32(x, inv_pio2));
    // Cody-Waite 3-term reduction: x - q * (pi/2)
    float32x4_t r = vfmsq_f32(x, q, vdupq_n_f32(1.5703125f));
    r = vfmsq_f32(r, q, vdupq_n_f32(4.837512969970703125e-4f));
    r = vfmsq_f32(r, q, vdupq_n_f32(7.549789948768648e-8f));
    const float32x4_t r2 = vmulq_f32(r, r);
    // Degree-9 sin & degree-8 cos minimax polynomials (< 1 ULP on [-pi/4, pi/4])
    float32x4_t sp = vdupq_n_f32(2.755731922e-6f);
    sp = vfmaq_f32(vdupq_n_f32(-1.984126984e-4f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(8.333333333e-3f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.666666667e-1f), sp, r2);
    sp = vfmaq_f32(r, vmulq_f32(r, r2), sp);

    float32x4_t cp = vdupq_n_f32(2.480158730e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.388888889e-3f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(4.166666667e-2f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(-0.5f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(1.0f), r2, cp);

    const int32x4_t qi = vcvtq_s32_f32(q);
    const uint32x4_t swap = vtstq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(1u));
    const uint32x4_t sneg = vtstq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(2u));
    const uint32x4_t cneg = vtstq_u32(
        vreinterpretq_u32_s32(vaddq_s32(qi, vdupq_n_s32(1))), vdupq_n_u32(2u));
    const uint32x4_t sgn = vdupq_n_u32(0x80000000u);

    float32x4_t sv = vbslq_f32(swap, cp, sp);
    float32x4_t cv = vbslq_f32(swap, sp, cp);
    sv = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(sv), vandq_u32(sneg, sgn)));
    cv = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(cv), vandq_u32(cneg, sgn)));
    *s_out = sv;
    *c_out = cv;
}

static inline float32x4_t load4_strided(const float *base, uint32_t off,
                                        size_t stride)
{
    float v[4] = {base[off], base[stride + off], base[2u * stride + off],
                  base[3u * stride + off]};
    return vld1q_f32(v);
}

static inline void store4_strided(float *base, uint32_t off, size_t stride,
                                  float32x4_t v)
{
    float a[4];
    vst1q_f32(a, v);
    base[off] = a[0];
    base[stride + off] = a[1];
    base[2u * stride + off] = a[2];
    base[3u * stride + off] = a[3];
}

static inline int check4_finite_range(const float *base, uint32_t n,
                                      size_t stride)
{
    const float32x4_t lim = vdupq_n_f32(ROB_MAX_STATE_VAL);
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    for (uint32_t i = 0u; i < n; i++) {
        float32x4_t v = load4_strided(base, i, stride);
        uint32x4_t nf =
            vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_m), exp_m);
        uint32x4_t oor = vcgtq_f32(vabsq_f32(v), lim);
        bad = vorrq_u32(bad, vorrq_u32(nf, oor));
    }
    return vmaxvq_u32(bad) == 0u;
}

static inline void n4_cross3(const float32x4_t a[3], const float32x4_t b[3],
                             float32x4_t o[3])
{
    o[0] = vfmsq_f32(vmulq_f32(a[1], b[2]), a[2], b[1]);
    o[1] = vfmsq_f32(vmulq_f32(a[2], b[0]), a[0], b[2]);
    o[2] = vfmsq_f32(vmulq_f32(a[0], b[1]), a[1], b[0]);
}

static inline void n4_m3v(const float32x4_t R[9], const float32x4_t v[3],
                          float32x4_t o[3])
{
    o[0] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[0], v[0]), R[1], v[1]), R[2], v[2]);
    o[1] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[3], v[0]), R[4], v[1]), R[5], v[2]);
    o[2] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[6], v[0]), R[7], v[1]), R[8], v[2]);
}

static inline void n4_m3tv(const float32x4_t R[9], const float32x4_t v[3],
                           float32x4_t o[3])
{
    o[0] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[0], v[0]), R[3], v[1]), R[6], v[2]);
    o[1] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[1], v[0]), R[4], v[1]), R[7], v[2]);
    o[2] = vfmaq_f32(vfmaq_f32(vmulq_f32(R[2], v[0]), R[5], v[1]), R[8], v[2]);
}

static inline void n4_xm(const float32x4_t R[9], const float32x4_t p[3],
                         const float32x4_t vp[6], float32x4_t vc[6])
{
    float32x4_t pxw[3], us[3];
    n4_cross3(p, vp, pxw);
    us[0] = vsubq_f32(vp[3], pxw[0]);
    us[1] = vsubq_f32(vp[4], pxw[1]);
    us[2] = vsubq_f32(vp[5], pxw[2]);
    n4_m3tv(R, vp, vc);
    n4_m3tv(R, us, vc + 3);
}

static inline void n4_xf(const float32x4_t R[9], const float32x4_t p[3],
                         const float32x4_t fc[6], float32x4_t fp[6])
{
    float32x4_t rn[3], rl[3], pxl[3];
    n4_m3v(R, fc, rn);
    n4_m3v(R, fc + 3, rl);
    n4_cross3(p, rl, pxl);
    fp[0] = vaddq_f32(rn[0], pxl[0]);
    fp[1] = vaddq_f32(rn[1], pxl[1]);
    fp[2] = vaddq_f32(rn[2], pxl[2]);
    fp[3] = rl[0];
    fp[4] = rl[1];
    fp[5] = rl[2];
}

static inline void n4_sym6_mul_const(const float s[21], const float32x4_t v[6],
                                     float32x4_t o[6])
{
    const float32x4_t v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3], v4 = v[4],
                      v5 = v[5];
    o[0] = vfmaq_n_f32(
        vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(v0, s[0]),
                                                        v1, s[1]),
                                            v2, s[2]),
                                v3, s[3]),
                    v4, s[4]),
        v5, s[5]);
    o[1] = vfmaq_n_f32(
        vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(v0, s[1]),
                                                        v1, s[6]),
                                            v2, s[7]),
                                v3, s[8]),
                    v4, s[9]),
        v5, s[10]);
    o[2] = vfmaq_n_f32(
        vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(v0, s[2]),
                                                        v1, s[7]),
                                            v2, s[11]),
                                v3, s[12]),
                    v4, s[13]),
        v5, s[14]);
    o[3] = vfmaq_n_f32(
        vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(v0, s[3]),
                                                        v1, s[8]),
                                            v2, s[12]),
                                v3, s[15]),
                    v4, s[16]),
        v5, s[17]);
    o[4] = vfmaq_n_f32(
        vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(v0, s[4]),
                                                        v1, s[9]),
                                            v2, s[13]),
                                v3, s[16]),
                    v4, s[18]),
        v5, s[19]);
    o[5] = vfmaq_n_f32(
        vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(v0, s[5]),
                                                        v1, s[10]),
                                            v2, s[14]),
                                v3, s[17]),
                    v4, s[19]),
        v5, s[20]);
}

static inline void n4_sym6_mul(const float32x4_t s[21], const float32x4_t v[6],
                               float32x4_t o[6])
{
    const float32x4_t v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3], v4 = v[4],
                      v5 = v[5];
    o[0] = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s[0], v0),
                                                             s[1], v1),
                                                   s[2], v2),
                                         s[3], v3),
                               s[4], v4),
                     s[5], v5);
    o[1] = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s[1], v0),
                                                             s[6], v1),
                                                   s[7], v2),
                                         s[8], v3),
                               s[9], v4),
                     s[10], v5);
    o[2] = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s[2], v0),
                                                             s[7], v1),
                                                   s[11], v2),
                                         s[12], v3),
                               s[13], v4),
                     s[14], v5);
    o[3] = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s[3], v0),
                                                             s[8], v1),
                                                   s[12], v2),
                                         s[15], v3),
                               s[16], v4),
                     s[17], v5);
    o[4] = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s[4], v0),
                                                             s[9], v1),
                                                   s[13], v2),
                                         s[16], v3),
                               s[18], v4),
                     s[19], v5);
    o[5] = vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(s[5], v0),
                                                             s[10], v1),
                                                   s[14], v2),
                                         s[17], v3),
                               s[19], v4),
                     s[20], v5);
}

static inline void n4_rel_pose(const rob_prep_model *pm, uint32_t i,
                               const float *q_base, size_t nd,
                               float32x4_t Rr[9], float32x4_t pr[3])
{
    const uint32_t jt = pm->joint[i];
    const int32_t d = pm->dof_off[i];
    const float *RT = pm->R_T[i];
    const float *pT = pm->p_T[i];
    const float32x4_t z0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(1.0f);
    pr[0] = vdupq_n_f32(pT[0]);
    pr[1] = vdupq_n_f32(pT[1]);
    pr[2] = vdupq_n_f32(pT[2]);

    if (jt <= (uint32_t)BM_ROBOTICS_JOINT_REVOLUTE_Z) {
        float32x4_t s, c;
        neon_sincos4(load4_strided(q_base, (uint32_t)d, nd), &s, &c);
        float32x4_t ns = vnegq_f32(s);
        float32x4_t RJ[9];
        if (jt == 0u) {
            RJ[0] = o1; RJ[1] = z0; RJ[2] = z0;
            RJ[3] = z0; RJ[4] = c;  RJ[5] = ns;
            RJ[6] = z0; RJ[7] = s;  RJ[8] = c;
        } else if (jt == 1u) {
            RJ[0] = c;  RJ[1] = z0; RJ[2] = s;
            RJ[3] = z0; RJ[4] = o1; RJ[5] = z0;
            RJ[6] = ns; RJ[7] = z0; RJ[8] = c;
        } else {
            RJ[0] = c;  RJ[1] = ns; RJ[2] = z0;
            RJ[3] = s;  RJ[4] = c;  RJ[5] = z0;
            RJ[6] = z0; RJ[7] = z0; RJ[8] = o1;
        }
        if (pm->rot_is_id[i]) {
            for (int k = 0; k < 9; k++) Rr[k] = RJ[k];
        } else {
            for (int r = 0; r < 3; r++)
                for (int col = 0; col < 3; col++)
                    Rr[r * 3 + col] = vfmaq_n_f32(
                        vfmaq_n_f32(vmulq_n_f32(RJ[col], RT[r * 3]),
                                    RJ[3 + col], RT[r * 3 + 1]),
                        RJ[6 + col], RT[r * 3 + 2]);
        }
    } else if (jt <= (uint32_t)BM_ROBOTICS_JOINT_PRISMATIC_Z) {
        const uint32_t ax = jt - 3u;
        float32x4_t qi = load4_strided(q_base, (uint32_t)d, nd);
        for (int k = 0; k < 9; k++) Rr[k] = vdupq_n_f32(RT[k]);
        pr[0] = vfmaq_n_f32(pr[0], qi, RT[ax]);
        pr[1] = vfmaq_n_f32(pr[1], qi, RT[3u + ax]);
        pr[2] = vfmaq_n_f32(pr[2], qi, RT[6u + ax]);
    } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FREE) {
        float rr_s[4][9], pr_s[4][3];
        for (int k = 0; k < 4; k++) {
            link_rel_pose(pm, i, q_base + (size_t)k * nd, rr_s[k], pr_s[k]);
        }
        for (int m = 0; m < 9; m++) {
            float t[4] = {rr_s[0][m], rr_s[1][m], rr_s[2][m], rr_s[3][m]};
            Rr[m] = vld1q_f32(t);
        }
        for (int m = 0; m < 3; m++) {
            float t[4] = {pr_s[0][m], pr_s[1][m], pr_s[2][m], pr_s[3][m]};
            pr[m] = vld1q_f32(t);
        }
    } else {
        for (int k = 0; k < 9; k++) Rr[k] = vdupq_n_f32(RT[k]);
    }
}

static inline void n4_xform_sym6_accum(const float32x4_t R[9],
                                       const float32x4_t p[3],
                                       const float32x4_t ic[21],
                                       float32x4_t ip[21])
{
    const float32x4_t A[9] = {ic[0], ic[1], ic[2],  ic[1], ic[6],
                              ic[7], ic[2], ic[7],  ic[11]};
    const float32x4_t B[9] = {ic[3],  ic[4],  ic[5],  ic[8], ic[9],
                              ic[10], ic[12], ic[13], ic[14]};
    const float32x4_t D[9] = {ic[15], ic[16], ic[17], ic[16], ic[18],
                              ic[19], ic[17], ic[19], ic[20]};
    float32x4_t T[9], A1[9], B1[9], D1[9];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            T[r * 3 + c] = vfmaq_f32(
                vfmaq_f32(vmulq_f32(R[r * 3], A[c]), R[r * 3 + 1], A[3 + c]),
                R[r * 3 + 2], A[6 + c]);
    A1[0] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[0], R[0]), T[1], R[1]), T[2], R[2]);
    A1[1] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[0], R[3]), T[1], R[4]), T[2], R[5]);
    A1[2] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[0], R[6]), T[1], R[7]), T[2], R[8]);
    A1[4] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[3], R[3]), T[4], R[4]), T[5], R[5]);
    A1[5] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[3], R[6]), T[4], R[7]), T[5], R[8]);
    A1[8] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[6], R[6]), T[7], R[7]), T[8], R[8]);

    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            T[r * 3 + c] = vfmaq_f32(
                vfmaq_f32(vmulq_f32(R[r * 3], B[c]), R[r * 3 + 1], B[3 + c]),
                R[r * 3 + 2], B[6 + c]);
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            B1[r * 3 + c] = vfmaq_f32(
                vfmaq_f32(vmulq_f32(T[r * 3], R[c * 3]), T[r * 3 + 1],
                          R[c * 3 + 1]),
                T[r * 3 + 2], R[c * 3 + 2]);

    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            T[r * 3 + c] = vfmaq_f32(
                vfmaq_f32(vmulq_f32(R[r * 3], D[c]), R[r * 3 + 1], D[3 + c]),
                R[r * 3 + 2], D[6 + c]);
    D1[0] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[0], R[0]), T[1], R[1]), T[2], R[2]);
    D1[1] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[0], R[3]), T[1], R[4]), T[2], R[5]);
    D1[2] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[0], R[6]), T[1], R[7]), T[2], R[8]);
    D1[3] = D1[1];
    D1[4] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[3], R[3]), T[4], R[4]), T[5], R[5]);
    D1[5] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[3], R[6]), T[4], R[7]), T[5], R[8]);
    D1[6] = D1[2];
    D1[7] = D1[5];
    D1[8] = vfmaq_f32(vfmaq_f32(vmulq_f32(T[6], R[6]), T[7], R[7]), T[8], R[8]);

    float32x4_t Bnew[9];
    for (int c = 0; c < 3; c++) {
        float32x4_t d0 = D1[c], d1 = D1[3 + c], d2 = D1[6 + c];
        Bnew[c] = vaddq_f32(B1[c], vfmsq_f32(vmulq_f32(p[1], d2), p[2], d1));
        Bnew[3 + c] =
            vaddq_f32(B1[3 + c], vfmsq_f32(vmulq_f32(p[2], d0), p[0], d2));
        Bnew[6 + c] =
            vaddq_f32(B1[6 + c], vfmsq_f32(vmulq_f32(p[0], d1), p[1], d0));
    }
    float32x4_t Anew[9];
    for (int r = 0; r < 3; r++) {
        float32x4_t b0 = B1[r * 3], b1 = B1[r * 3 + 1], b2 = B1[r * 3 + 2];
        float32x4_t m[3] = {
            vfmsq_f32(vmulq_f32(b2, p[1]), b1, p[2]),
            vfmsq_f32(vmulq_f32(b0, p[2]), b2, p[0]),
            vfmsq_f32(vmulq_f32(b1, p[0]), b0, p[1]),
        };
        for (int c = r; c < 3; c++) {
            float32x4_t bn0 = Bnew[c * 3], bn1 = Bnew[c * 3 + 1],
                        bn2 = Bnew[c * 3 + 2];
            float32x4_t pbt =
                (r == 0) ? vfmsq_f32(vmulq_f32(p[1], bn2), p[2], bn1)
                         : ((r == 1)
                                ? vfmsq_f32(vmulq_f32(p[2], bn0), p[0], bn2)
                                : vfmsq_f32(vmulq_f32(p[0], bn1), p[1], bn0));
            Anew[r * 3 + c] =
                vaddq_f32(vaddq_f32(A1[r * 3 + c], m[c]), pbt);
        }
    }
    ip[0] = vaddq_f32(ip[0], Anew[0]);
    ip[1] = vaddq_f32(ip[1], Anew[1]);
    ip[2] = vaddq_f32(ip[2], Anew[2]);
    ip[3] = vaddq_f32(ip[3], Bnew[0]);
    ip[4] = vaddq_f32(ip[4], Bnew[1]);
    ip[5] = vaddq_f32(ip[5], Bnew[2]);
    ip[6] = vaddq_f32(ip[6], Anew[4]);
    ip[7] = vaddq_f32(ip[7], Anew[5]);
    ip[8] = vaddq_f32(ip[8], Bnew[3]);
    ip[9] = vaddq_f32(ip[9], Bnew[4]);
    ip[10] = vaddq_f32(ip[10], Bnew[5]);
    ip[11] = vaddq_f32(ip[11], Anew[8]);
    ip[12] = vaddq_f32(ip[12], Bnew[6]);
    ip[13] = vaddq_f32(ip[13], Bnew[7]);
    ip[14] = vaddq_f32(ip[14], Bnew[8]);
    ip[15] = vaddq_f32(ip[15], D1[0]);
    ip[16] = vaddq_f32(ip[16], D1[1]);
    ip[17] = vaddq_f32(ip[17], D1[2]);
    ip[18] = vaddq_f32(ip[18], D1[4]);
    ip[19] = vaddq_f32(ip[19], D1[5]);
    ip[20] = vaddq_f32(ip[20], D1[8]);
}

static int rnea_4x_neon(const rob_prep_model *pm, const float *q_b,
                        const float *qd_b, const float *qdd_b,
                        const float *fext_b, float *tau_b)
{
    const uint32_t nl = pm->n_links, nd = pm->n_dof;
    if (!check4_finite_range(q_b, nd, nd) ||
        !check4_finite_range(qd_b, nd, nd) ||
        !check4_finite_range(qdd_b, nd, nd) ||
        (fext_b != NULL && !check4_finite_range(fext_b, nl * 6u, nl * 6u))) {
        return 0;
    }
    float32x4_t Rr[32][9], pr[32][3], v[32][6], a[32][6], f[32][6];
    const float32x4_t z0 = vdupq_n_f32(0.0f);
    const float32x4_t a0[6] = {z0,
                               z0,
                               z0,
                               vdupq_n_f32(-pm->grav[0]),
                               vdupq_n_f32(-pm->grav[1]),
                               vdupq_n_f32(-pm->grav[2])};

    for (uint32_t i = 0u; i < nl; i++) {
        n4_rel_pose(pm, i, q_b, nd, Rr[i], pr[i]);
        const int32_t p = pm->parent[i];
        const uint32_t jt = pm->joint[i];
        const int32_t d = pm->dof_off[i];
        float32x4_t vj[6] = {z0, z0, z0, z0, z0, z0};
        if (jt <= 5u) vj[jt] = load4_strided(qd_b, (uint32_t)d, nd);
        else if (jt == 7u)
            for (uint32_t k = 0u; k < 6u; k++)
                vj[k] = load4_strided(qd_b, (uint32_t)d + k, nd);

        if (p < 0) {
            for (uint32_t k = 0u; k < 6u; k++) v[i][k] = vj[k];
            n4_xm(Rr[i], pr[i], a0, a[i]);
        } else {
            float32x4_t vpx[6], apx[6], c0[3], c1[3], c2[3];
            n4_xm(Rr[i], pr[i], v[p], vpx);
            for (uint32_t k = 0u; k < 6u; k++) v[i][k] = vaddq_f32(vpx[k], vj[k]);
            n4_xm(Rr[i], pr[i], a[p], apx);
            n4_cross3(v[i], vj, c0);
            n4_cross3(v[i], vj + 3, c1);
            n4_cross3(v[i] + 3, vj, c2);
            a[i][0] = vaddq_f32(apx[0], c0[0]);
            a[i][1] = vaddq_f32(apx[1], c0[1]);
            a[i][2] = vaddq_f32(apx[2], c0[2]);
            a[i][3] = vaddq_f32(apx[3], vaddq_f32(c1[0], c2[0]));
            a[i][4] = vaddq_f32(apx[4], vaddq_f32(c1[1], c2[1]));
            a[i][5] = vaddq_f32(apx[5], vaddq_f32(c1[2], c2[2]));
        }
        if (jt <= 5u)
            a[i][jt] = vaddq_f32(a[i][jt], load4_strided(qdd_b, (uint32_t)d, nd));
        else if (jt == 7u)
            for (uint32_t k = 0u; k < 6u; k++)
                a[i][k] = vaddq_f32(a[i][k],
                                    load4_strided(qdd_b, (uint32_t)d + k, nd));

        float32x4_t Ia[6], Iv[6], c0[3], c1[3], c2[3];
        n4_sym6_mul_const(pm->I_sym[i], a[i], Ia);
        n4_sym6_mul_const(pm->I_sym[i], v[i], Iv);
        n4_cross3(v[i], Iv, c0);
        n4_cross3(v[i] + 3, Iv + 3, c1);
        n4_cross3(v[i], Iv + 3, c2);
        f[i][0] = vaddq_f32(Ia[0], vaddq_f32(c0[0], c1[0]));
        f[i][1] = vaddq_f32(Ia[1], vaddq_f32(c0[1], c1[1]));
        f[i][2] = vaddq_f32(Ia[2], vaddq_f32(c0[2], c1[2]));
        f[i][3] = vaddq_f32(Ia[3], c2[0]);
        f[i][4] = vaddq_f32(Ia[4], c2[1]);
        f[i][5] = vaddq_f32(Ia[5], c2[2]);
        if (fext_b != NULL) {
            for (uint32_t k = 0u; k < 6u; k++)
                f[i][k] = vsubq_f32(
                    f[i][k], load4_strided(fext_b, i * 6u + k, nl * 6u));
        }
    }
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    uint32x4_t nf_bad = vdupq_n_u32(0u);
    for (int32_t ii = (int32_t)nl - 1; ii >= 0; ii--) {
        const uint32_t i = (uint32_t)ii;
        const uint32_t jt = pm->joint[i];
        const int32_t d = pm->dof_off[i];
        if (jt <= 5u) {
            float32x4_t tv = vfmaq_n_f32(
                vfmaq_n_f32(f[i][jt], load4_strided(qdd_b, (uint32_t)d, nd),
                            pm->arm[i]),
                load4_strided(qd_b, (uint32_t)d, nd), pm->damp[i]);
            nf_bad = vorrq_u32(
                nf_bad,
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(tv), exp_m), exp_m));
            store4_strided(tau_b, (uint32_t)d, nd, tv);
        } else if (jt == 7u) {
            for (uint32_t k = 0u; k < 6u; k++) {
                float32x4_t tv = vfmaq_n_f32(
                    vfmaq_n_f32(f[i][k],
                                load4_strided(qdd_b, (uint32_t)d + k, nd),
                                pm->arm[i]),
                    load4_strided(qd_b, (uint32_t)d + k, nd), pm->damp[i]);
                nf_bad = vorrq_u32(
                    nf_bad,
                    vceqq_u32(vandq_u32(vreinterpretq_u32_f32(tv), exp_m),
                              exp_m));
                store4_strided(tau_b, (uint32_t)d + k, nd, tv);
            }
        }
        const int32_t p = pm->parent[i];
        if (p >= 0) {
            float32x4_t fp[6];
            n4_xf(Rr[i], pr[i], f[i], fp);
            for (uint32_t k = 0u; k < 6u; k++)
                f[p][k] = vaddq_f32(f[p][k], fp[k]);
        }
    }
    return vmaxvq_u32(nf_bad) == 0u;
}

static int aba_4x_neon(const rob_prep_model *pm, const float *q_b,
                       const float *qd_b, const float *tau_b,
                       const float *fext_b, float *qdd_b)
{
    const uint32_t nl = pm->n_links, nd = pm->n_dof;
    for (uint32_t i = 0u; i < nl; i++) {
        if (pm->joint[i] == (uint32_t)BM_ROBOTICS_JOINT_FREE &&
            pm->parent[i] >= 0)
            return 0;
    }
    if (!check4_finite_range(q_b, nd, nd) ||
        !check4_finite_range(qd_b, nd, nd) ||
        !check4_finite_range(tau_b, nd, nd) ||
        (fext_b != NULL && !check4_finite_range(fext_b, nl * 6u, nl * 6u))) {
        return 0;
    }
    float32x4_t Rr[32][9], pr[32][3], v[32][6], cv[32][6], IA[32][21], pA[32][6];
    float32x4_t U[32][6], dpiv[32], uval[32], a[32][6];
    const float32x4_t z0 = vdupq_n_f32(0.0f);
    const float32x4_t a0[6] = {z0,
                               z0,
                               z0,
                               vdupq_n_f32(-pm->grav[0]),
                               vdupq_n_f32(-pm->grav[1]),
                               vdupq_n_f32(-pm->grav[2])};

    for (uint32_t i = 0u; i < nl; i++) {
        n4_rel_pose(pm, i, q_b, nd, Rr[i], pr[i]);
        const int32_t p = pm->parent[i];
        const uint32_t jt = pm->joint[i];
        const int32_t d = pm->dof_off[i];
        float32x4_t vj[6] = {z0, z0, z0, z0, z0, z0};
        if (jt <= 5u) vj[jt] = load4_strided(qd_b, (uint32_t)d, nd);
        else if (jt == 7u)
            for (uint32_t k = 0u; k < 6u; k++)
                vj[k] = load4_strided(qd_b, (uint32_t)d + k, nd);
        if (p < 0) {
            for (uint32_t k = 0u; k < 6u; k++) { v[i][k] = vj[k]; cv[i][k] = z0; }
        } else {
            float32x4_t vpx[6], c0[3], c1[3], c2[3];
            n4_xm(Rr[i], pr[i], v[p], vpx);
            for (uint32_t k = 0u; k < 6u; k++) v[i][k] = vaddq_f32(vpx[k], vj[k]);
            n4_cross3(v[i], vj, c0);
            n4_cross3(v[i], vj + 3, c1);
            n4_cross3(v[i] + 3, vj, c2);
            cv[i][0] = c0[0]; cv[i][1] = c0[1]; cv[i][2] = c0[2];
            cv[i][3] = vaddq_f32(c1[0], c2[0]);
            cv[i][4] = vaddq_f32(c1[1], c2[1]);
            cv[i][5] = vaddq_f32(c1[2], c2[2]);
        }
        for (uint32_t k = 0u; k < 21u; k++) IA[i][k] = vdupq_n_f32(pm->I_sym[i][k]);
        float32x4_t Iv[6], c0[3], c1[3], c2[3];
        n4_sym6_mul_const(pm->I_sym[i], v[i], Iv);
        n4_cross3(v[i], Iv, c0);
        n4_cross3(v[i] + 3, Iv + 3, c1);
        n4_cross3(v[i], Iv + 3, c2);
        pA[i][0] = vaddq_f32(c0[0], c1[0]);
        pA[i][1] = vaddq_f32(c0[1], c1[1]);
        pA[i][2] = vaddq_f32(c0[2], c1[2]);
        pA[i][3] = c2[0]; pA[i][4] = c2[1]; pA[i][5] = c2[2];
        if (fext_b != NULL) {
            for (uint32_t k = 0u; k < 6u; k++)
                pA[i][k] = vsubq_f32(
                    pA[i][k], load4_strided(fext_b, i * 6u + k, nl * 6u));
        }
    }
    const float32x4_t min_piv = vdupq_n_f32(1.0e-12f);
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    for (int32_t ii = (int32_t)nl - 1; ii >= 0; ii--) {
        const uint32_t i = (uint32_t)ii;
        const uint32_t jt = pm->joint[i];
        const int32_t d = pm->dof_off[i];
        const int32_t p = pm->parent[i];
        if (jt <= 5u) {
            for (uint32_t r = 0u; r < 6u; r++) U[i][r] = IA[i][g_sym6_idx[r][jt]];
            float32x4_t dv = vaddq_f32(U[i][jt], vdupq_n_f32(pm->arm[i]));
            if (vminvq_u32(vcgtq_f32(dv, min_piv)) == 0u ||
                vmaxvq_u32(vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(dv), exp_m), exp_m)) != 0u) {
                return 0;
            }
            dpiv[i] = dv;
            float32x4_t uv = vsubq_f32(
                vfmsq_n_f32(load4_strided(tau_b, (uint32_t)d, nd),
                            load4_strided(qd_b, (uint32_t)d, nd), pm->damp[i]),
                pA[i][jt]);
            uval[i] = uv;
            if (p >= 0) {
                float32x4_t inv_d = vdivq_f32(vdupq_n_f32(1.0f), dv);
                float32x4_t Ia[21], Iac[6], pa[6], pap[6];
                uint32_t idx = 0u;
                for (uint32_t r = 0u; r < 6u; r++) {
                    float32x4_t ur = vmulq_f32(U[i][r], inv_d);
                    for (uint32_t c = r; c < 6u; c++) {
                        Ia[idx] = vfmsq_f32(IA[i][idx], ur, U[i][c]);
                        idx++;
                    }
                }
                n4_sym6_mul(Ia, cv[i], Iac);
                float32x4_t ud = vmulq_f32(uv, inv_d);
                for (uint32_t k = 0u; k < 6u; k++)
                    pa[k] = vfmaq_f32(vaddq_f32(pA[i][k], Iac[k]), U[i][k], ud);
                n4_xform_sym6_accum(Rr[i], pr[i], Ia, IA[p]);
                n4_xf(Rr[i], pr[i], pa, pap);
                for (uint32_t k = 0u; k < 6u; k++)
                    pA[p][k] = vaddq_f32(pA[p][k], pap[k]);
            }
        } else if (jt == (uint32_t)BM_ROBOTICS_JOINT_FIXED && p >= 0) {
            float32x4_t Iac[6], pa[6], pap[6];
            n4_sym6_mul(IA[i], cv[i], Iac);
            for (uint32_t k = 0u; k < 6u; k++) pa[k] = vaddq_f32(pA[i][k], Iac[k]);
            n4_xform_sym6_accum(Rr[i], pr[i], IA[i], IA[p]);
            n4_xf(Rr[i], pr[i], pa, pap);
            for (uint32_t k = 0u; k < 6u; k++)
                pA[p][k] = vaddq_f32(pA[p][k], pap[k]);
        }
    }
    uint32x4_t nf_bad = vdupq_n_u32(0u);
    for (uint32_t i = 0u; i < nl; i++) {
        const int32_t p = pm->parent[i];
        float32x4_t ap[6];
        if (p < 0) {
            n4_xm(Rr[i], pr[i], a0, ap);
        } else {
            n4_xm(Rr[i], pr[i], a[p], ap);
            for (uint32_t k = 0u; k < 6u; k++) ap[k] = vaddq_f32(ap[k], cv[i][k]);
        }
        const uint32_t jt = pm->joint[i];
        const int32_t d = pm->dof_off[i];
        if (jt <= 5u) {
            float32x4_t dt = vfmaq_f32(
                vfmaq_f32(
                    vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(U[i][0], ap[0]),
                                                  U[i][1], ap[1]),
                                        U[i][2], ap[2]),
                              U[i][3], ap[3]),
                    U[i][4], ap[4]),
                U[i][5], ap[5]);
            float32x4_t qdd_i = vdivq_f32(vsubq_f32(uval[i], dt), dpiv[i]);
            nf_bad = vorrq_u32(
                nf_bad,
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(qdd_i), exp_m), exp_m));
            store4_strided(qdd_b, (uint32_t)d, nd, qdd_i);
            for (uint32_t k = 0u; k < 6u; k++) a[i][k] = ap[k];
            a[i][jt] = vaddq_f32(a[i][jt], qdd_i);
        } else if (jt == 7u) {
            float32x4_t IAap[6], rhs[6];
            n4_sym6_mul(IA[i], ap, IAap);
            for (uint32_t k = 0u; k < 6u; k++) {
                rhs[k] = vsubq_f32(
                    vsubq_f32(
                        vfmsq_n_f32(load4_strided(tau_b, (uint32_t)d + k, nd),
                                    load4_strided(qd_b, (uint32_t)d + k, nd),
                                    pm->damp[i]),
                        pA[i][k]),
                    IAap[k]);
            }
            // Solve 4x 6x6 Cholesky systems directly (scalar 6x6 is ~70 ops each)
            float ia_s[21][4], rh_s[6][4], q6_s[6][4];
            for (uint32_t k = 0u; k < 21u; k++) vst1q_f32(ia_s[k], IA[i][k]);
            for (uint32_t k = 0u; k < 6u; k++) vst1q_f32(rh_s[k], rhs[k]);
            for (int l = 0; l < 4; l++) {
                float reg[21], rb[6], xo[6];
                for (uint32_t k = 0u; k < 21u; k++) reg[k] = ia_s[k][l];
                reg[0] += pm->arm[i]; reg[6] += pm->arm[i]; reg[11] += pm->arm[i];
                reg[15] += pm->arm[i]; reg[18] += pm->arm[i]; reg[20] += pm->arm[i];
                for (uint32_t k = 0u; k < 6u; k++) rb[k] = rh_s[k][l];
                if (!chol6_solve(reg, rb, xo)) return 0;
                for (uint32_t k = 0u; k < 6u; k++) q6_s[k][l] = xo[k];
            }
            for (uint32_t k = 0u; k < 6u; k++) {
                float32x4_t qk = vld1q_f32(q6_s[k]);
                nf_bad = vorrq_u32(
                    nf_bad,
                    vceqq_u32(vandq_u32(vreinterpretq_u32_f32(qk), exp_m), exp_m));
                store4_strided(qdd_b, (uint32_t)d + k, nd, qk);
                a[i][k] = vaddq_f32(ap[k], qk);
            }
        } else {
            for (uint32_t k = 0u; k < 6u; k++) a[i][k] = ap[k];
        }
    }
    return vmaxvq_u32(nf_bad) == 0u;
}

static void rnea_worker(void *ctx, uint32_t idx)
{
    rnea_job *j = (rnea_job *)ctx;
    const uint32_t tot = j->b_end - j->b_start;
    const uint32_t s = j->b_start + (uint32_t)(((uint64_t)tot * idx) / j->parts);
    const uint32_t e =
        j->b_start + (uint32_t)(((uint64_t)tot * (idx + 1u)) / j->parts);
    const uint32_t nl = j->pm->n_links;
    const uint32_t nd = j->pm->n_dof;
    uint32_t b = s;
    if (nl <= 32u) {
        for (; b + 4u <= e; b += 4u) {
            if (!rnea_4x_neon(
                    j->pm, j->q + (size_t)b * nd, j->qd + (size_t)b * nd,
                    j->qdd + (size_t)b * nd,
                    j->f_ext != NULL ? (j->f_ext + (size_t)b * nl * 6u) : NULL,
                    j->tau_out + (size_t)b * nd)) {
                for (uint32_t k = 0u; k < 4u; k++) {
                    bm_status st = rnea_one(
                        j->pm, j->q + (size_t)(b + k) * nd,
                        j->qd + (size_t)(b + k) * nd,
                        j->qdd + (size_t)(b + k) * nd,
                        j->f_ext != NULL
                            ? (j->f_ext + (size_t)(b + k) * nl * 6u)
                            : NULL,
                        j->tau_out + (size_t)(b + k) * nd);
                    if (st != BM_OK) record_err_atomic(&j->err, st);
                }
            }
        }
    }
    for (; b < e; b++) {
        bm_status st = rnea_one(
            j->pm, j->q + (size_t)b * nd, j->qd + (size_t)b * nd,
            j->qdd + (size_t)b * nd,
            j->f_ext != NULL ? (j->f_ext + (size_t)b * nl * 6u) : NULL,
            j->tau_out + (size_t)b * nd);
        if (st != BM_OK) record_err_atomic(&j->err, st);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_robotics_rnea_range(
    const bm_robotics_model *model, const float *q, const float *qd,
    const float *qdd, const float *f_ext, float *tau_out,
    const bm_robotics_rnea_params *params, uint32_t b_start, uint32_t b_end)
{
    if (b_start >= b_end) return BM_OK;
    rob_prep_model pm;
    prep_model(model, &pm);
    const uint32_t n = b_end - b_start;
    const uint32_t parts = resolve_threads(params->threads, n, 16u);
    rnea_job job = {&pm, q, qd, qdd, f_ext, tau_out, b_start, b_end, parts,
                    (int)BM_OK};
    if (parts <= 1u) rnea_worker(&job, 0u);
    else bm_sme_pool_run(rnea_worker, &job, parts);
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
}

typedef struct crba_job {
    const rob_prep_model *pm;
    const float *q;
    float *m_out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    int err;
} crba_job;

static void crba_worker(void *ctx, uint32_t idx)
{
    crba_job *j = (crba_job *)ctx;
    const uint32_t tot = j->b_end - j->b_start;
    const uint32_t s = j->b_start + (uint32_t)(((uint64_t)tot * idx) / j->parts);
    const uint32_t e =
        j->b_start + (uint32_t)(((uint64_t)tot * (idx + 1u)) / j->parts);
    const uint32_t nd = j->pm->n_dof;
    const size_t nn = (size_t)nd * nd;
    for (uint32_t b = s; b < e; b++) {
        bm_status st =
            crba_one(j->pm, j->q + (size_t)b * nd, j->m_out + (size_t)b * nn);
        if (st != BM_OK) record_err_atomic(&j->err, st);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_robotics_crba_range(
    const bm_robotics_model *model, const float *q, float *m_out,
    const bm_robotics_crba_params *params, uint32_t b_start, uint32_t b_end)
{
    if (b_start >= b_end) return BM_OK;
    rob_prep_model pm;
    prep_model(model, &pm);
    const uint32_t n = b_end - b_start;
    const uint32_t parts = resolve_threads(params->threads, n, 8u);
    crba_job job = {&pm, q, m_out, b_start, b_end, parts, (int)BM_OK};
    if (parts <= 1u) crba_worker(&job, 0u);
    else bm_sme_pool_run(crba_worker, &job, parts);
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
}

typedef struct aba_job {
    const rob_prep_model *pm;
    const float *q;
    const float *qd;
    const float *tau;
    const float *f_ext;
    float *qdd_out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    int err;
} aba_job;

static void aba_worker(void *ctx, uint32_t idx)
{
    aba_job *j = (aba_job *)ctx;
    const uint32_t tot = j->b_end - j->b_start;
    const uint32_t s = j->b_start + (uint32_t)(((uint64_t)tot * idx) / j->parts);
    const uint32_t e =
        j->b_start + (uint32_t)(((uint64_t)tot * (idx + 1u)) / j->parts);
    const uint32_t nl = j->pm->n_links;
    const uint32_t nd = j->pm->n_dof;
    uint32_t b = s;
    if (nl <= 32u) {
        for (; b + 4u <= e; b += 4u) {
            if (!aba_4x_neon(
                    j->pm, j->q + (size_t)b * nd, j->qd + (size_t)b * nd,
                    j->tau + (size_t)b * nd,
                    j->f_ext != NULL ? (j->f_ext + (size_t)b * nl * 6u) : NULL,
                    j->qdd_out + (size_t)b * nd)) {
                for (uint32_t k = 0u; k < 4u; k++) {
                    bm_status st = aba_one(
                        j->pm, j->q + (size_t)(b + k) * nd,
                        j->qd + (size_t)(b + k) * nd,
                        j->tau + (size_t)(b + k) * nd,
                        j->f_ext != NULL
                            ? (j->f_ext + (size_t)(b + k) * nl * 6u)
                            : NULL,
                        j->qdd_out + (size_t)(b + k) * nd, NULL, NULL);
                    if (st != BM_OK) record_err_atomic(&j->err, st);
                }
            }
        }
    }
    for (; b < e; b++) {
        bm_status st = aba_one(
            j->pm, j->q + (size_t)b * nd, j->qd + (size_t)b * nd,
            j->tau + (size_t)b * nd,
            j->f_ext != NULL ? (j->f_ext + (size_t)b * nl * 6u) : NULL,
            j->qdd_out + (size_t)b * nd, NULL, NULL);
        if (st != BM_OK) record_err_atomic(&j->err, st);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_robotics_aba_range(
    const bm_robotics_model *model, const float *q, const float *qd,
    const float *tau, const float *f_ext, float *qdd_out,
    const bm_robotics_aba_params *params, uint32_t b_start, uint32_t b_end)
{
    if (b_start >= b_end) return BM_OK;
    rob_prep_model pm;
    prep_model(model, &pm);
    const uint32_t n = b_end - b_start;
    const uint32_t parts = resolve_threads(params->threads, n, 8u);
    aba_job job = {&pm, q, qd, tau, f_ext, qdd_out, b_start, b_end, parts,
                   (int)BM_OK};
    if (parts <= 1u) aba_worker(&job, 0u);
    else bm_sme_pool_run(aba_worker, &job, parts);
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
}

typedef struct contact_job {
    const rob_prep_model *pm;
    const bm_robotics_contact_params *cp;
    const float *hf;
    const float *q_in;
    const float *qd_in;
    const float *tau;
    float *q_out;
    float *qd_out;
    float *lambda_out;
    uint32_t *act_out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    uint32_t part_act[BM_SME_MAX_THREADS];
    int err;
} contact_job;

static void contact_worker(void *ctx, uint32_t idx)
{
    contact_job *j = (contact_job *)ctx;
    const uint32_t tot = j->b_end - j->b_start;
    const uint32_t s = j->b_start + (uint32_t)(((uint64_t)tot * idx) / j->parts);
    const uint32_t e =
        j->b_start + (uint32_t)(((uint64_t)tot * (idx + 1u)) / j->parts);
    const uint32_t nd = j->pm->n_dof;
    const uint32_t ns3 = j->cp->n_spheres * 3u;
    uint32_t act_sum = 0u;
    for (uint32_t b = s; b < e; b++) {
        uint32_t ac = 0u;
        bm_status st = step_contact_one(
            j->pm, j->cp, j->hf, j->q_in + (size_t)b * nd,
            j->qd_in + (size_t)b * nd, j->tau + (size_t)b * nd,
            j->q_out + (size_t)b * nd, j->qd_out + (size_t)b * nd,
            (j->lambda_out != NULL && ns3 > 0u)
                ? (j->lambda_out + (size_t)b * ns3)
                : NULL,
            &ac);
        if (st != BM_OK) {
            record_err_atomic(&j->err, st);
        } else {
            if (j->act_out != NULL) j->act_out[b] = ac;
            act_sum += ac;
        }
    }
    j->part_act[idx] = act_sum;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_robotics_step_contact_range(
    const bm_robotics_model *model, const float *q_in, const float *qd_in,
    const float *tau, const float *hf_heights, float *q_out, float *qd_out,
    float *lambda_out, uint32_t *active_count_out,
    const bm_robotics_contact_params *params, uint32_t b_start, uint32_t b_end,
    uint32_t *active_total_out)
{
    if (b_start >= b_end) {
        if (active_total_out != NULL) *active_total_out = 0u;
        return BM_OK;
    }
    rob_prep_model pm;
    prep_model(model, &pm);
    const uint32_t n = b_end - b_start;
    const uint32_t parts = resolve_threads(params->threads, n, 2u);
    contact_job job;
    memset(&job, 0, sizeof job);
    job.pm = &pm;
    job.cp = params;
    job.hf = hf_heights;
    job.q_in = q_in;
    job.qd_in = qd_in;
    job.tau = tau;
    job.q_out = q_out;
    job.qd_out = qd_out;
    job.lambda_out = lambda_out;
    job.act_out = active_count_out;
    job.b_start = b_start;
    job.b_end = b_end;
    job.parts = parts;
    job.err = (int)BM_OK;
    if (parts <= 1u) contact_worker(&job, 0u);
    else bm_sme_pool_run(contact_worker, &job, parts);
    uint32_t tot_a = 0u;
    for (uint32_t p = 0u; p < parts; p++) tot_a += job.part_act[p];
    if (active_total_out != NULL) *active_total_out = tot_a;
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
}

typedef struct ilqr_job {
    const bm_robotics_ilqr_params *ip;
    const float *a_mat;
    const float *b_mat;
    const float *d_vec;
    const float *q_diag;
    const float *r_diag;
    const float *qf_diag;
    const float *x0;
    const float *x_ref;
    const float *u_init;
    const float *u_min;
    const float *u_max;
    float *x_out;
    float *u_out;
    float *cost_out;
    float *ws_base;
    size_t ws_floats_per_part;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t parts;
    double part_cost[BM_SME_MAX_THREADS];
    uint32_t part_conv[BM_SME_MAX_THREADS];
    int err;
} ilqr_job;

static void ilqr_worker(void *ctx, uint32_t idx)
{
    ilqr_job *j = (ilqr_job *)ctx;
    const uint32_t tot = j->b_end - j->b_start;
    const uint32_t s = j->b_start + (uint32_t)(((uint64_t)tot * idx) / j->parts);
    const uint32_t e =
        j->b_start + (uint32_t)(((uint64_t)tot * (idx + 1u)) / j->parts);
    const uint32_t nx = j->ip->n_x;
    const uint32_t nu = j->ip->n_u;
    const uint32_t T = j->ip->horizon;
    float *ws = j->ws_base + (size_t)idx * j->ws_floats_per_part;
    double csum = 0.0;
    uint32_t cvsum = 0u;
    for (uint32_t b = s; b < e; b++) {
        float cval = 0.0f;
        uint32_t cv = 0u;
        bm_status st = ilqr_one(
            j->ip, j->a_mat + (size_t)b * nx * nx,
            j->b_mat + (size_t)b * nx * nu,
            j->d_vec != NULL ? (j->d_vec + (size_t)b * nx) : NULL, j->q_diag,
            j->r_diag, j->qf_diag, j->x0 + (size_t)b * nx,
            j->x_ref != NULL ? (j->x_ref + (size_t)b * (T + 1u) * nx) : NULL,
            j->u_init + (size_t)b * T * nu, j->u_min, j->u_max,
            j->x_out + (size_t)b * (T + 1u) * nx, j->u_out + (size_t)b * T * nu,
            &cval, &cv, ws);
        if (st != BM_OK) {
            record_err_atomic(&j->err, st);
        } else {
            if (j->cost_out != NULL) j->cost_out[b] = cval;
            csum += (double)cval;
            cvsum += cv;
        }
    }
    j->part_cost[idx] = csum;
    j->part_conv[idx] = cvsum;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_robotics_ilqr_range(
    const float *a_mat, const float *b_mat, const float *d_vec,
    const float *q_diag, const float *r_diag, const float *qf_diag,
    const float *x0, const float *x_ref, const float *u_init,
    const float *u_min, const float *u_max, float *x_out, float *u_out,
    float *cost_out, const bm_robotics_ilqr_params *params, uint32_t b_start,
    uint32_t b_end, double *cost_sum_out, uint32_t *conv_sum_out)
{
    if (b_start >= b_end) {
        if (cost_sum_out != NULL) *cost_sum_out = 0.0;
        if (conv_sum_out != NULL) *conv_sum_out = 0u;
        return BM_OK;
    }
    const uint32_t nx = params->n_x;
    const uint32_t nu = params->n_u;
    const uint32_t T = params->horizon;
    const uint32_t n = b_end - b_start;
    const uint32_t parts = resolve_threads(params->threads, n, 2u);
    const size_t ws_per =
        (size_t)3u * T * nu + (size_t)2u * (T + 1u) * nx + (size_t)T * nu * nx;
    size_t ws_bytes = 0u;
    if (mul_ov_sz(ws_per * (size_t)parts, sizeof(float), &ws_bytes)) {
        return BM_ERR_RANGE;
    }
    int slot = -1;
    float *ws = (float *)rob_scratch_borrow(ws_bytes, &slot);
    if (ws == NULL) return BM_ERR_MEMORY;

    ilqr_job job;
    memset(&job, 0, sizeof job);
    job.ip = params;
    job.a_mat = a_mat;
    job.b_mat = b_mat;
    job.d_vec = d_vec;
    job.q_diag = q_diag;
    job.r_diag = r_diag;
    job.qf_diag = qf_diag;
    job.x0 = x0;
    job.x_ref = x_ref;
    job.u_init = u_init;
    job.u_min = u_min;
    job.u_max = u_max;
    job.x_out = x_out;
    job.u_out = u_out;
    job.cost_out = cost_out;
    job.ws_base = ws;
    job.ws_floats_per_part = ws_per;
    job.b_start = b_start;
    job.b_end = b_end;
    job.parts = parts;
    job.err = (int)BM_OK;

    if (parts <= 1u) ilqr_worker(&job, 0u);
    else bm_sme_pool_run(ilqr_worker, &job, parts);

    double csum = 0.0;
    uint32_t cvsum = 0u;
    for (uint32_t p = 0u; p < parts; p++) {
        csum += job.part_cost[p];
        cvsum += job.part_conv[p];
    }
    rob_scratch_release(slot, ws);
    if (cost_sum_out != NULL) *cost_sum_out = csum;
    if (conv_sum_out != NULL) *conv_sum_out = cvsum;
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_ACQUIRE);
}

// ---------------------------------------------------------------------------
// Public C11 CPU Entry Points (Full Bounds & M*M + M*N Overlap Validation)
// ---------------------------------------------------------------------------

static bm_status check_ilqr_diags_bounds(const float *q_diag,
                                         const float *r_diag,
                                         const float *qf_diag,
                                         const float *u_min, const float *u_max,
                                         uint32_t nx, uint32_t nu)
{
    for (uint32_t i = 0u; i < nx; i++) {
        if (!isfinite(q_diag[i]) || !isfinite(qf_diag[i])) {
            return BM_ERR_NONFINITE;
        }
        if (q_diag[i] < 0.0f || q_diag[i] > ROB_MAX_COORD ||
            qf_diag[i] < 0.0f || qf_diag[i] > ROB_MAX_COORD) {
            return BM_ERR_RANGE;
        }
    }
    double r_min = 1e30, r_max = 0.0;
    for (uint32_t m = 0u; m < nu; m++) {
        if (!isfinite(r_diag[m])) return BM_ERR_NONFINITE;
        if (r_diag[m] < ROB_MIN_INERTIA_PIV || r_diag[m] > ROB_MAX_COORD) {
            return BM_ERR_RANGE;
        }
        if ((double)r_diag[m] < r_min) r_min = (double)r_diag[m];
        if ((double)r_diag[m] > r_max) r_max = (double)r_diag[m];
    }
    if (r_max / r_min > (double)ROB_MAX_COND_RATIO) return BM_ERR_RANGE;
    if (u_min != NULL && u_max != NULL) {
        for (uint32_t m = 0u; m < nu; m++) {
            if (!isfinite(u_min[m]) || !isfinite(u_max[m])) {
                return BM_ERR_NONFINITE;
            }
            if (u_min[m] > u_max[m] || fabsf(u_min[m]) > ROB_MAX_STATE_VAL ||
                fabsf(u_max[m]) > ROB_MAX_STATE_VAL) {
                return BM_ERR_RANGE;
            }
        }
    }
    return BM_OK;
}

bm_status bm_cpu_robotics_fk_jac_f32(const bm_robotics_model *model,
                                     const float *q, const float *qd,
                                     float *pos_out, float *rot_out,
                                     float *vel_out, float *jac_out,
                                     const bm_robotics_fk_jac_params *params,
                                     bm_robotics_info *info)
{
    bm_status st = bm_robotics_fk_jac_params_check(model, params);
    if (st != BM_OK) return st;
    if (q == NULL || pos_out == NULL || rot_out == NULL || jac_out == NULL) {
        return BM_ERR_ARG;
    }
    if (vel_out != NULL && qd == NULL) return BM_ERR_ARG;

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
    const void *outs[4] = {pos_out, rot_out, vel_out, jac_out};
    const size_t out_b[4] = {pos_b, rot_b, vel_out != NULL ? vel_b : 0u, jac_b};
    const void *ins[2] = {q, qd};
    const size_t in_b[2] = {q_b, qd != NULL ? q_b : 0u};
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            if (ptrs_overlap(outs[i], out_b[i], outs[j], out_b[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < 2; k++) {
            if (ptrs_overlap(outs[i], out_b[i], ins[k], in_b[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    st = bm_cpu_robotics_fk_jac_range(model, q, qd, pos_out, rot_out, vel_out,
                                      jac_out, params, 0u, params->batch);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_batch = params->batch;
    }
    return st;
}

bm_status bm_cpu_robotics_rnea_f32(const bm_robotics_model *model,
                                   const float *q, const float *qd,
                                   const float *qdd, const float *f_ext,
                                   float *tau_out,
                                   const bm_robotics_rnea_params *params,
                                   bm_robotics_info *info)
{
    bm_status st = bm_robotics_rnea_params_check(model, params);
    if (st != BM_OK) return st;
    if (q == NULL || qd == NULL || qdd == NULL || tau_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = (size_t)params->batch;
    const size_t nl = (size_t)model->n_links;
    const size_t nd = (size_t)model->n_dof;
    size_t v_b = 0u, f_b = 0u;
    if (mul_ov_sz(B * nd, sizeof(float), &v_b) ||
        mul_ov_sz(B * nl * 6u, sizeof(float), &f_b)) {
        return BM_ERR_RANGE;
    }
    if (ptrs_overlap(tau_out, v_b, q, v_b) ||
        ptrs_overlap(tau_out, v_b, qd, v_b) ||
        ptrs_overlap(tau_out, v_b, qdd, v_b) ||
        (f_ext != NULL && ptrs_overlap(tau_out, v_b, f_ext, f_b))) {
        return BM_ERR_ARG;
    }
    st = bm_cpu_robotics_rnea_range(model, q, qd, qdd, f_ext, tau_out, params,
                                    0u, params->batch);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_batch = params->batch;
    }
    return st;
}

bm_status bm_cpu_robotics_crba_f32(const bm_robotics_model *model,
                                   const float *q, float *m_out,
                                   const bm_robotics_crba_params *params,
                                   bm_robotics_info *info)
{
    bm_status st = bm_robotics_crba_params_check(model, params);
    if (st != BM_OK) return st;
    if (q == NULL || m_out == NULL) return BM_ERR_ARG;
    const size_t B = (size_t)params->batch;
    const size_t nd = (size_t)model->n_dof;
    size_t q_b = 0u, m_b = 0u;
    if (mul_ov_sz(B * nd, sizeof(float), &q_b) ||
        mul_ov_sz(B * nd * nd, sizeof(float), &m_b)) {
        return BM_ERR_RANGE;
    }
    if (ptrs_overlap(m_out, m_b, q, q_b)) return BM_ERR_ARG;
    st = bm_cpu_robotics_crba_range(model, q, m_out, params, 0u, params->batch);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_batch = params->batch;
    }
    return st;
}

bm_status bm_cpu_robotics_aba_f32(const bm_robotics_model *model,
                                  const float *q, const float *qd,
                                  const float *tau, const float *f_ext,
                                  float *qdd_out,
                                  const bm_robotics_aba_params *params,
                                  bm_robotics_info *info)
{
    bm_status st = bm_robotics_aba_params_check(model, params);
    if (st != BM_OK) return st;
    if (q == NULL || qd == NULL || tau == NULL || qdd_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = (size_t)params->batch;
    const size_t nl = (size_t)model->n_links;
    const size_t nd = (size_t)model->n_dof;
    size_t v_b = 0u, f_b = 0u;
    if (mul_ov_sz(B * nd, sizeof(float), &v_b) ||
        mul_ov_sz(B * nl * 6u, sizeof(float), &f_b)) {
        return BM_ERR_RANGE;
    }
    if (ptrs_overlap(qdd_out, v_b, q, v_b) ||
        ptrs_overlap(qdd_out, v_b, qd, v_b) ||
        ptrs_overlap(qdd_out, v_b, tau, v_b) ||
        (f_ext != NULL && ptrs_overlap(qdd_out, v_b, f_ext, f_b))) {
        return BM_ERR_ARG;
    }
    st = bm_cpu_robotics_aba_range(model, q, qd, tau, f_ext, qdd_out, params,
                                   0u, params->batch);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_batch = params->batch;
    }
    return st;
}

bm_status bm_cpu_robotics_step_contact_f32(
    const bm_robotics_model *model, const float *q_in, const float *qd_in,
    const float *tau, const float *hf_heights, float *q_out, float *qd_out,
    float *lambda_out, uint32_t *active_count_out,
    const bm_robotics_contact_params *params, bm_robotics_info *info)
{
    bm_status st = bm_robotics_contact_params_check(model, params);
    if (st != BM_OK) return st;
    if (q_in == NULL || qd_in == NULL || tau == NULL || q_out == NULL ||
        qd_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->terrain == BM_ROBOTICS_TERRAIN_HEIGHTFIELD &&
        hf_heights == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = (size_t)params->batch;
    const size_t nd = (size_t)model->n_dof;
    size_t v_b = 0u, lam_b = 0u, ac_b = 0u, hf_b = 0u;
    if (mul_ov_sz(B * nd, sizeof(float), &v_b) ||
        mul_ov_sz(B * (size_t)params->n_spheres * 3u, sizeof(float), &lam_b) ||
        mul_ov_sz(B, sizeof(uint32_t), &ac_b)) {
        return BM_ERR_RANGE;
    }
    if (params->terrain == BM_ROBOTICS_TERRAIN_HEIGHTFIELD) {
        if (mul_ov_sz((size_t)params->hf_nx * params->hf_ny, sizeof(float),
                      &hf_b)) {
            return BM_ERR_RANGE;
        }
    }
    // Allow exact in-place q_out == q_in and qd_out == qd_in; reject all others.
    if (ptrs_partial_overlap(q_out, q_in, v_b) ||
        ptrs_partial_overlap(qd_out, qd_in, v_b) ||
        ptrs_overlap(q_out, v_b, qd_in, v_b) ||
        ptrs_overlap(qd_out, v_b, q_in, v_b) ||
        ptrs_overlap(q_out, v_b, qd_out, v_b)) {
        return BM_ERR_ARG;
    }
    const void *outs[4] = {q_out, qd_out, lambda_out, active_count_out};
    const size_t out_b[4] = {v_b, v_b, lambda_out != NULL ? lam_b : 0u,
                             active_count_out != NULL ? ac_b : 0u};
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            if (ptrs_overlap(outs[i], out_b[i], outs[j], out_b[j])) {
                return BM_ERR_ARG;
            }
        }
        if (ptrs_overlap(outs[i], out_b[i], tau, v_b) ||
            (hf_b > 0u && ptrs_overlap(outs[i], out_b[i], hf_heights, hf_b))) {
            return BM_ERR_ARG;
        }
        if (i >= 2 && (ptrs_overlap(outs[i], out_b[i], q_in, v_b) ||
                       ptrs_overlap(outs[i], out_b[i], qd_in, v_b))) {
            return BM_ERR_ARG;
        }
    }
    uint32_t act_tot = 0u;
    st = bm_cpu_robotics_step_contact_range(
        model, q_in, qd_in, tau, hf_heights, q_out, qd_out, lambda_out,
        active_count_out, params, 0u, params->batch, &act_tot);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_batch = params->batch;
        info->active_contacts_total = act_tot;
    }
    return st;
}

bm_status bm_cpu_robotics_ilqr_f32(
    const float *a_mat, const float *b_mat, const float *d_vec,
    const float *q_diag, const float *r_diag, const float *qf_diag,
    const float *x0, const float *x_ref, const float *u_init,
    const float *u_min, const float *u_max, float *x_out, float *u_out,
    float *cost_out, const bm_robotics_ilqr_params *params,
    bm_robotics_info *info)
{
    bm_status st = bm_robotics_ilqr_params_check(params);
    if (st != BM_OK) return st;
    if (a_mat == NULL || b_mat == NULL || q_diag == NULL || r_diag == NULL ||
        qf_diag == NULL || x0 == NULL || u_init == NULL || x_out == NULL ||
        u_out == NULL) {
        return BM_ERR_ARG;
    }
    if ((u_min == NULL) != (u_max == NULL)) return BM_ERR_ARG;

    const size_t B = (size_t)params->batch;
    const size_t nx = (size_t)params->n_x;
    const size_t nu = (size_t)params->n_u;
    const size_t T = (size_t)params->horizon;
    size_t a_b = 0u, b_b = 0u, d_b = 0u, x0_b = 0u, x_b = 0u, u_b = 0u, c_b = 0u;
    if (mul_ov_sz(B * nx * nx, sizeof(float), &a_b) ||
        mul_ov_sz(B * nx * nu, sizeof(float), &b_b) ||
        mul_ov_sz(B * nx, sizeof(float), &d_b) ||
        mul_ov_sz(B * nx, sizeof(float), &x0_b) ||
        mul_ov_sz(B * (T + 1u) * nx, sizeof(float), &x_b) ||
        mul_ov_sz(B * T * nu, sizeof(float), &u_b) ||
        mul_ov_sz(B, sizeof(float), &c_b)) {
        return BM_ERR_RANGE;
    }
    const size_t qd_b = nx * sizeof(float);
    const size_t rd_b = nu * sizeof(float);

    st = check_ilqr_diags_bounds(q_diag, r_diag, qf_diag, u_min, u_max,
                                 params->n_x, params->n_u);
    if (st != BM_OK) return st;

    // Allow exact in-place u_out == u_init; reject all other overlaps.
    if (ptrs_partial_overlap(u_out, u_init, u_b)) return BM_ERR_ARG;
    const void *outs[3] = {x_out, u_out, cost_out};
    const size_t out_b[3] = {x_b, u_b, cost_out != NULL ? c_b : 0u};
    const void *ins[10] = {a_mat,  b_mat, d_vec, q_diag, r_diag,
                           qf_diag, x0,   x_ref, u_min,  u_max};
    const size_t in_b[10] = {a_b,
                             b_b,
                             d_vec != NULL ? d_b : 0u,
                             qd_b,
                             rd_b,
                             qd_b,
                             x0_b,
                             x_ref != NULL ? x_b : 0u,
                             u_min != NULL ? rd_b : 0u,
                             u_max != NULL ? rd_b : 0u};
    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            if (ptrs_overlap(outs[i], out_b[i], outs[j], out_b[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < 10; k++) {
            if (ptrs_overlap(outs[i], out_b[i], ins[k], in_b[k])) {
                return BM_ERR_ARG;
            }
        }
        if (i != 1 && ptrs_overlap(outs[i], out_b[i], u_init, u_b)) {
            return BM_ERR_ARG;
        }
    }

    double csum = 0.0;
    uint32_t cvsum = 0u;
    st = bm_cpu_robotics_ilqr_range(a_mat, b_mat, d_vec, q_diag, r_diag,
                                    qf_diag, x0, x_ref, u_init, u_min, u_max,
                                    x_out, u_out, cost_out, params, 0u,
                                    params->batch, &csum, &cvsum);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_batch = params->batch;
        info->converged_count = cvsum;
        info->mean_cost = csum / (double)params->batch;
    }
    return st;
}
