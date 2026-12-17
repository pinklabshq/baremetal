// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/slam.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#define SLAM_CPU_SCRATCH_SLOTS 4u
#define SLAM_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define SLAM_MAX_ELEMS ((size_t)1u << 30)
#define SLAM_DEFAULT_MIN_DEPTH 1e-4f
#define SLAM_DEFAULT_BA_LM_ITERS 10u
#define SLAM_DEFAULT_BA_PCG_ITERS 32u
#define SLAM_DEFAULT_PGO_LM_ITERS 15u
#define SLAM_DEFAULT_PGO_PCG_ITERS 40u
#define SLAM_DEFAULT_LAMBDA_INIT 1e-3f
#define SLAM_DEFAULT_LAMBDA_MIN 1e-7f
#define SLAM_DEFAULT_LAMBDA_MAX 1e7f
#define SLAM_DEFAULT_BA_PCG_RTOL 1e-3f
#define SLAM_DEFAULT_PGO_PCG_RTOL 1e-4f
#define SLAM_DEFAULT_BA_COST_RTOL 1e-6f
#define SLAM_DEFAULT_PGO_COST_RTOL 1e-7f
#define SLAM_DEFAULT_GRAD_TOL 1e-6f
#define SLAM_MAX_LM_ITERS 512u
#define SLAM_MAX_PCG_ITERS 1024u
#define SLAM_DAMP_FLOOR 1e-6f

static pthread_once_t g_slam_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_slam_pcores = 1u;

static void detect_slam_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_SLAM_MAX_THREADS) {
        cores = BM_SLAM_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_slam_pcores = cores;
}

static uint32_t slam_pcores(void)
{
    pthread_once(&g_slam_pcores_once, detect_slam_pcores);
    return g_slam_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? slam_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) {
        n = BM_SME_MAX_THREADS;
    }
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) {
            cap = 1u;
        }
        if ((uint64_t)n > cap) {
            n = (uint32_t)cap;
        }
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

// ---------------------------------------------------------------------------
// Bounded CPU Scratch Cache (<= 32 MiB Total, __attribute__((destructor)))
// ---------------------------------------------------------------------------

typedef struct slam_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} slam_scratch_slot;

static pthread_mutex_t g_slam_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static slam_scratch_slot g_slam_scratch[SLAM_CPU_SCRATCH_SLOTS];
static size_t g_slam_scratch_total_cap = 0u;

static void *slam_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= SLAM_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_slam_scratch_lock);
        for (uint32_t i = 0u; i < SLAM_CPU_SCRATCH_SLOTS; i++) {
            if (!g_slam_scratch[i].in_use && g_slam_scratch[i].cap >= bytes) {
                g_slam_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_slam_scratch[i].ptr;
                pthread_mutex_unlock(&g_slam_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < SLAM_CPU_SCRATCH_SLOTS; i++) {
            if (!g_slam_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_slam_scratch[i].cap;
                if (g_slam_scratch_total_cap - cur_cap + new_cap <=
                    SLAM_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_slam_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_slam_scratch_lock);
                        return NULL;
                    }
                    g_slam_scratch_total_cap =
                        g_slam_scratch_total_cap - cur_cap + new_cap;
                    g_slam_scratch[i].ptr = np;
                    g_slam_scratch[i].cap = new_cap;
                    g_slam_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_slam_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_slam_scratch_lock);
    }
    return malloc(bytes);
}

static void slam_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_slam_scratch_lock);
        g_slam_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_slam_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_slam_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_slam_scratch_lock);
    for (uint32_t i = 0u; i < SLAM_CPU_SCRATCH_SLOTS; i++) {
        free(g_slam_scratch[i].ptr);
        g_slam_scratch[i].ptr = NULL;
        g_slam_scratch[i].cap = 0u;
        g_slam_scratch[i].in_use = 0;
    }
    g_slam_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_slam_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Overlap, & Parameter / Descriptor Validation
// ---------------------------------------------------------------------------

typedef struct host_range {
    const void *ptr;
    size_t bytes;
} host_range;

static inline int mul_ovf_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int ptrs_overlap(const void *a, size_t a_bytes, const void *b,
                               size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t pa = (uintptr_t)a;
    const uintptr_t pb = (uintptr_t)b;
    if (pa == pb) {
        return 1;
    }
    if (pa < pb) {
        return (pb - pa) < a_bytes;
    }
    return (pa - pb) < b_bytes;
}

static int check_host_overlaps(const host_range *outs, size_t n_outs,
                               const host_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].bytes == 0u) {
            continue;
        }
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptrs_overlap(outs[i].ptr, outs[i].bytes, outs[j].ptr,
                             outs[j].bytes)) {
                return 1;
            }
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptrs_overlap(outs[i].ptr, outs[i].bytes, ins[j].ptr,
                             ins[j].bytes)) {
                return 1;
            }
        }
    }
    return 0;
}

bm_status bm_slam_params_check(const bm_slam_params *params,
                               uint32_t allowed_flags)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_SLAM_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~allowed_flags) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_slam_intrinsics_check(const bm_slam_intrinsics *intr)
{
    if (intr == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(intr->fx) || !isfinite(intr->fy) || !isfinite(intr->cx) ||
        !isfinite(intr->cy) || !isfinite(intr->k1) || !isfinite(intr->k2) ||
        !isfinite(intr->p1) || !isfinite(intr->p2)) {
        return BM_ERR_NONFINITE;
    }
    if (intr->fx <= 0.0f || intr->fy <= 0.0f ||
        !isfinite(1.0f / intr->fx) || !isfinite(1.0f / intr->fy) ||
        intr->fx > 1e15f || intr->fy > 1e15f ||
        intr->fx < 1e-15f || intr->fy < 1e-15f ||
        fabsf(intr->cx) > 1e15f || fabsf(intr->cy) > 1e15f ||
        fabsf(intr->k1) > 1e12f || fabsf(intr->k2) > 1e12f ||
        fabsf(intr->p1) > 1e12f || fabsf(intr->p2) > 1e12f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status check_loss_cfg(bm_slam_loss loss, float huber_delta)
{
    if (loss != BM_SLAM_LOSS_L2 && loss != BM_SLAM_LOSS_HUBER &&
        loss != BM_SLAM_LOSS_CAUCHY) {
        return BM_ERR_ARG;
    }
    if (loss != BM_SLAM_LOSS_L2) {
        if (!isfinite(huber_delta)) {
            return BM_ERR_NONFINITE;
        }
        if (huber_delta <= 0.0f || huber_delta > 1e15f ||
            huber_delta < 1e-15f || !isfinite(huber_delta * huber_delta) ||
            !isfinite(1.0f / (huber_delta * huber_delta))) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_slam_imu_desc_check(const bm_slam_imu_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->n_samples == 0u) {
        return BM_ERR_RANGE;
    }
    size_t total = 0u, bytes = 0u;
    if (mul_ovf_sz((size_t)desc->batch, (size_t)desc->n_samples, &total) ||
        total > SLAM_MAX_ELEMS / 3u ||
        mul_ovf_sz((size_t)desc->batch, BM_SLAM_IMU_COV_FLOATS * sizeof(float),
                   &bytes)) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->dt) || !isfinite(desc->sigma_g) ||
        !isfinite(desc->sigma_a)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->dt < 0.0f || desc->dt > 1e6f ||
        (desc->dt > 0.0f && (desc->dt < 1e-12f || !isfinite(1.0f / desc->dt)))) {
        return BM_ERR_RANGE;
    }
    if (desc->sigma_g < 0.0f || desc->sigma_a < 0.0f ||
        desc->sigma_g > 1e12f || desc->sigma_a > 1e12f) {
        return BM_ERR_RANGE;
    }
    const float ref_dt = desc->dt > 0.0f ? desc->dt : 1.0f;
    const float sg2 = desc->sigma_g * desc->sigma_g * ref_dt;
    const float sa2 = desc->sigma_a * desc->sigma_a * ref_dt;
    const float sa2_dt2 = sa2 * ref_dt * ref_dt;
    if (!isfinite(sg2) || !isfinite(sa2) || !isfinite(sa2_dt2)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_slam_reproj_desc_check(const bm_slam_reproj_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n_cams == 0u || desc->n_pts == 0u || desc->n_obs == 0u) {
        return BM_ERR_RANGE;
    }
    size_t b_cam = 0u, b_pt = 0u, b_obs = 0u;
    if (mul_ovf_sz((size_t)desc->n_cams, BM_SLAM_POSE_FLOATS * sizeof(float),
                   &b_cam) ||
        mul_ovf_sz((size_t)desc->n_pts, 3u * sizeof(float), &b_pt) ||
        mul_ovf_sz((size_t)desc->n_obs, 12u * sizeof(float), &b_obs) ||
        (size_t)desc->n_obs > SLAM_MAX_ELEMS / 12u) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_slam_intrinsics_check(&desc->intr);
    if (st != BM_OK) {
        return st;
    }
    st = check_loss_cfg(desc->loss, desc->huber_delta);
    if (st != BM_OK) {
        return st;
    }
    if (!isfinite(desc->min_depth)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->min_depth < 0.0f || desc->min_depth > 1e12f) {
        return BM_ERR_RANGE;
    }
    const float md =
        desc->min_depth > 0.0f ? desc->min_depth : SLAM_DEFAULT_MIN_DEPTH;
    if (md < 1e-12f || !isfinite(desc->intr.fx / md) ||
        !isfinite(desc->intr.fy / md)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_slam_ba_desc_check(const bm_slam_ba_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_SLAM_BA_FIXED_ITERS) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n_cams == 0u || desc->n_pts == 0u || desc->n_obs == 0u ||
        desc->n_fixed_cams >= desc->n_cams) {
        return BM_ERR_RANGE;
    }
    size_t b_cam = 0u, b_pt = 0u, b_obs = 0u;
    if (mul_ovf_sz((size_t)desc->n_cams, 21u * sizeof(float), &b_cam) ||
        mul_ovf_sz((size_t)desc->n_pts, 6u * sizeof(float), &b_pt) ||
        mul_ovf_sz((size_t)desc->n_obs, 32u, &b_obs) ||
        (size_t)desc->n_obs > SLAM_MAX_ELEMS / 8u) {
        return BM_ERR_RANGE;
    }
    bm_status st = bm_slam_intrinsics_check(&desc->intr);
    if (st != BM_OK) {
        return st;
    }
    st = check_loss_cfg(desc->loss, desc->huber_delta);
    if (st != BM_OK) {
        return st;
    }
    if (!isfinite(desc->min_depth) || !isfinite(desc->lambda_init) ||
        !isfinite(desc->lambda_min) || !isfinite(desc->lambda_max) ||
        !isfinite(desc->pcg_rtol) || !isfinite(desc->cost_rtol) ||
        !isfinite(desc->grad_tol)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->min_depth < 0.0f || desc->min_depth > 1e12f) {
        return BM_ERR_RANGE;
    }
    const float md =
        desc->min_depth > 0.0f ? desc->min_depth : SLAM_DEFAULT_MIN_DEPTH;
    if (md < 1e-12f || !isfinite(desc->intr.fx / md) ||
        !isfinite(desc->intr.fy / md)) {
        return BM_ERR_RANGE;
    }
    if (desc->max_lm_iters > SLAM_MAX_LM_ITERS ||
        desc->max_pcg_iters > SLAM_MAX_PCG_ITERS) {
        return BM_ERR_RANGE;
    }
    const float lmin =
        desc->lambda_min > 0.0f ? desc->lambda_min : SLAM_DEFAULT_LAMBDA_MIN;
    const float lmax =
        desc->lambda_max > 0.0f ? desc->lambda_max : SLAM_DEFAULT_LAMBDA_MAX;
    const float linit =
        desc->lambda_init > 0.0f ? desc->lambda_init : SLAM_DEFAULT_LAMBDA_INIT;
    if (desc->lambda_init < 0.0f || desc->lambda_min < 0.0f ||
        desc->lambda_max < 0.0f || lmin < 1e-15f || lmax > 1e15f ||
        lmin > lmax || linit < lmin || linit > lmax) {
        return BM_ERR_RANGE;
    }
    if (desc->pcg_rtol < 0.0f || desc->pcg_rtol >= 1.0f ||
        desc->cost_rtol < 0.0f || desc->cost_rtol >= 1.0f ||
        desc->grad_tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_slam_pgo_desc_check(const bm_slam_pgo_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if ((desc->flags & ~BM_SLAM_PGO_FIXED_ITERS) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n_poses < 2u || desc->n_edges == 0u ||
        desc->n_fixed_poses >= desc->n_poses) {
        return BM_ERR_RANGE;
    }
    size_t b_p = 0u, b_e = 0u;
    if (mul_ovf_sz((size_t)desc->n_poses, 21u * sizeof(float), &b_p) ||
        mul_ovf_sz((size_t)desc->n_edges, 36u * sizeof(float), &b_e) ||
        (size_t)desc->n_edges > SLAM_MAX_ELEMS / 36u) {
        return BM_ERR_RANGE;
    }
    bm_status st = check_loss_cfg(desc->loss, desc->huber_delta);
    if (st != BM_OK) {
        return st;
    }
    if (!isfinite(desc->lambda_init) || !isfinite(desc->lambda_min) ||
        !isfinite(desc->lambda_max) || !isfinite(desc->pcg_rtol) ||
        !isfinite(desc->cost_rtol) || !isfinite(desc->grad_tol)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->max_lm_iters > SLAM_MAX_LM_ITERS ||
        desc->max_pcg_iters > SLAM_MAX_PCG_ITERS) {
        return BM_ERR_RANGE;
    }
    const float lmin =
        desc->lambda_min > 0.0f ? desc->lambda_min : SLAM_DEFAULT_LAMBDA_MIN;
    const float lmax =
        desc->lambda_max > 0.0f ? desc->lambda_max : SLAM_DEFAULT_LAMBDA_MAX;
    const float linit =
        desc->lambda_init > 0.0f ? desc->lambda_init : SLAM_DEFAULT_LAMBDA_INIT;
    if (desc->lambda_init < 0.0f || desc->lambda_min < 0.0f ||
        desc->lambda_max < 0.0f || lmin < 1e-15f || lmax > 1e15f ||
        lmin > lmax || linit < lmin || linit > lmax) {
        return BM_ERR_RANGE;
    }
    if (desc->pcg_rtol < 0.0f || desc->pcg_rtol >= 1.0f ||
        desc->cost_rtol < 0.0f || desc->cost_rtol >= 1.0f ||
        desc->grad_tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Exact SO(3) / SE(3) Lie-Group Algebra (Taylor Branches + Pi Extraction)
// ---------------------------------------------------------------------------

static inline void mat3_mul(const float a[9], const float b[9], float out[9])
{
    for (int r = 0; r < 3; r++) {
        const float a0 = a[r * 3 + 0];
        const float a1 = a[r * 3 + 1];
        const float a2 = a[r * 3 + 2];
        out[r * 3 + 0] = a0 * b[0] + a1 * b[3] + a2 * b[6];
        out[r * 3 + 1] = a0 * b[1] + a1 * b[4] + a2 * b[7];
        out[r * 3 + 2] = a0 * b[2] + a1 * b[5] + a2 * b[8];
    }
}

static inline void mat3_mul_bt(const float a[9], const float b[9], float out[9])
{
    for (int r = 0; r < 3; r++) {
        const float a0 = a[r * 3 + 0];
        const float a1 = a[r * 3 + 1];
        const float a2 = a[r * 3 + 2];
        out[r * 3 + 0] = a0 * b[0] + a1 * b[1] + a2 * b[2];
        out[r * 3 + 1] = a0 * b[3] + a1 * b[4] + a2 * b[5];
        out[r * 3 + 2] = a0 * b[6] + a1 * b[7] + a2 * b[8];
    }
}

static inline void mat3_mul_at(const float a[9], const float b[9], float out[9])
{
    for (int r = 0; r < 3; r++) {
        const float a0 = a[0 * 3 + r];
        const float a1 = a[1 * 3 + r];
        const float a2 = a[2 * 3 + r];
        out[r * 3 + 0] = a0 * b[0] + a1 * b[3] + a2 * b[6];
        out[r * 3 + 1] = a0 * b[1] + a1 * b[4] + a2 * b[7];
        out[r * 3 + 2] = a0 * b[2] + a1 * b[5] + a2 * b[8];
    }
}

static inline void mat3_vec(const float a[9], const float v[3], float out[3])
{
    out[0] = a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
    out[1] = a[3] * v[0] + a[4] * v[1] + a[5] * v[2];
    out[2] = a[6] * v[0] + a[7] * v[1] + a[8] * v[2];
}

static inline void skew3(const float w[3], float out[9])
{
    out[0] = 0.0f;  out[1] = -w[2]; out[2] = w[1];
    out[3] = w[2];  out[4] = 0.0f;  out[5] = -w[0];
    out[6] = -w[1]; out[7] = w[0];  out[8] = 0.0f;
}

void bm_slam_so3_exp_f32(const float phi[3], float r_out[9])
{
    const float wx = phi[0], wy = phi[1], wz = phi[2];
    const float th2 = wx * wx + wy * wy + wz * wz;
    float ca, cb;
    if (th2 < 4e-2f) {
        const float th4 = th2 * th2;
        const float th6 = th4 * th2;
        ca = 1.0f - th2 * (1.0f / 6.0f) + th4 * (1.0f / 120.0f) -
             th6 * (1.0f / 5040.0f);
        cb = 0.5f - th2 * (1.0f / 24.0f) + th4 * (1.0f / 720.0f) -
             th6 * (1.0f / 40320.0f);
    } else {
        const float th = sqrtf(th2);
        const float sh = sinf(0.5f * th);
        ca = sinf(th) / th;
        cb = (2.0f * sh * sh) / th2;
    }
    const float xx = wx * wx, yy = wy * wy, zz = wz * wz;
    const float xy = wx * wy, xz = wx * wz, yz = wy * wz;
    r_out[0] = 1.0f - cb * (yy + zz);
    r_out[1] = cb * xy - ca * wz;
    r_out[2] = cb * xz + ca * wy;
    r_out[3] = cb * xy + ca * wz;
    r_out[4] = 1.0f - cb * (xx + zz);
    r_out[5] = cb * yz - ca * wx;
    r_out[6] = cb * xz - ca * wy;
    r_out[7] = cb * yz + ca * wx;
    r_out[8] = 1.0f - cb * (xx + yy);
}

void bm_slam_so3_log_f32(const float r[9], float phi_out[3])
{
    const float vx = 0.5f * (r[7] - r[5]);
    const float vy = 0.5f * (r[2] - r[6]);
    const float vz = 0.5f * (r[3] - r[1]);
    const float s = sqrtf(vx * vx + vy * vy + vz * vz);
    const float tr = r[0] + r[4] + r[8];
    const float c = 0.5f * (tr - 1.0f);
    const float th = atan2f(s, c);

    if (th < 1e-4f) {
        const float th2 = th * th;
        const float sc =
            1.0f + th2 * (1.0f / 6.0f) + th2 * th2 * (7.0f / 360.0f);
        phi_out[0] = sc * vx;
        phi_out[1] = sc * vy;
        phi_out[2] = sc * vz;
        return;
    }
    if (th < 3.14059265f) {
        const float sc = th / s;
        phi_out[0] = sc * vx;
        phi_out[1] = sc * vy;
        phi_out[2] = sc * vz;
        return;
    }
    // Near theta == pi: extract normalized axis from largest diagonal of R.
    const float omc = fmaxf(1.0f - c, 1e-12f);
    float u[3] = {0.0f, 0.0f, 0.0f};
    if (r[0] >= r[4] && r[0] >= r[8]) {
        const float uk = sqrtf(fmaxf((r[0] - c) / omc, 0.0f));
        const float inv = uk > 1e-12f ? (1.0f / (2.0f * omc * uk)) : 0.0f;
        u[0] = uk;
        u[1] = (r[1] + r[3]) * inv;
        u[2] = (r[2] + r[6]) * inv;
    } else if (r[4] >= r[8]) {
        const float uk = sqrtf(fmaxf((r[4] - c) / omc, 0.0f));
        const float inv = uk > 1e-12f ? (1.0f / (2.0f * omc * uk)) : 0.0f;
        u[1] = uk;
        u[0] = (r[1] + r[3]) * inv;
        u[2] = (r[5] + r[7]) * inv;
    } else {
        const float uk = sqrtf(fmaxf((r[8] - c) / omc, 0.0f));
        const float inv = uk > 1e-12f ? (1.0f / (2.0f * omc * uk)) : 0.0f;
        u[2] = uk;
        u[0] = (r[2] + r[6]) * inv;
        u[1] = (r[5] + r[7]) * inv;
    }
    const float un = sqrtf(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (un > 1e-12f) {
        u[0] /= un;
        u[1] /= un;
        u[2] /= un;
    }
    if (s > 1e-12f && (u[0] * vx + u[1] * vy + u[2] * vz) < 0.0f) {
        u[0] = -u[0];
        u[1] = -u[1];
        u[2] = -u[2];
    }
    phi_out[0] = th * u[0];
    phi_out[1] = th * u[1];
    phi_out[2] = th * u[2];
}

void bm_slam_so3_jr_f32(const float phi[3], float jr_out[9])
{
    const float wx = phi[0], wy = phi[1], wz = phi[2];
    const float th2 = wx * wx + wy * wy + wz * wz;
    float cb, cc;
    if (th2 < 4e-2f) {
        const float th4 = th2 * th2;
        const float th6 = th4 * th2;
        cb = 0.5f - th2 * (1.0f / 24.0f) + th4 * (1.0f / 720.0f) -
             th6 * (1.0f / 40320.0f);
        cc = (1.0f / 6.0f) - th2 * (1.0f / 120.0f) + th4 * (1.0f / 5040.0f) -
             th6 * (1.0f / 362880.0f);
    } else {
        const float th = sqrtf(th2);
        const float sh = sinf(0.5f * th);
        cb = (2.0f * sh * sh) / th2;
        cc = (th - sinf(th)) / (th2 * th);
    }
    const float xx = wx * wx, yy = wy * wy, zz = wz * wz;
    const float xy = wx * wy, xz = wx * wz, yz = wy * wz;
    jr_out[0] = 1.0f - cc * (yy + zz);
    jr_out[1] = cc * xy + cb * wz;
    jr_out[2] = cc * xz - cb * wy;
    jr_out[3] = cc * xy - cb * wz;
    jr_out[4] = 1.0f - cc * (xx + zz);
    jr_out[5] = cc * yz + cb * wx;
    jr_out[6] = cc * xz + cb * wy;
    jr_out[7] = cc * yz - cb * wx;
    jr_out[8] = 1.0f - cc * (xx + yy);
}

static inline void so3_jl_f32(const float phi[3], float jl_out[9])
{
    const float neg[3] = {-phi[0], -phi[1], -phi[2]};
    bm_slam_so3_jr_f32(neg, jl_out);
}

void bm_slam_so3_jr_inv_f32(const float phi[3], float jr_inv_out[9])
{
    const float wx = phi[0], wy = phi[1], wz = phi[2];
    const float th2 = wx * wx + wy * wy + wz * wz;
    float cd;
    if (th2 < 4e-2f) {
        const float th4 = th2 * th2;
        const float th6 = th4 * th2;
        cd = (1.0f / 12.0f) + th2 * (1.0f / 720.0f) +
             th4 * (1.0f / 30240.0f) + th6 * (1.0f / 1209600.0f);
    } else {
        const float th = sqrtf(th2);
        const float half = 0.5f * th;
        const float sh = sinf(half);
        const float ch = cosf(half);
        const float cot_h = fabsf(sh) > 1e-12f ? (ch / sh) : 0.0f;
        cd = (1.0f - half * cot_h) / th2;
    }
    const float xx = wx * wx, yy = wy * wy, zz = wz * wz;
    const float xy = wx * wy, xz = wx * wz, yz = wy * wz;
    jr_inv_out[0] = 1.0f - cd * (yy + zz);
    jr_inv_out[1] = cd * xy - 0.5f * wz;
    jr_inv_out[2] = cd * xz + 0.5f * wy;
    jr_inv_out[3] = cd * xy + 0.5f * wz;
    jr_inv_out[4] = 1.0f - cd * (xx + zz);
    jr_inv_out[5] = cd * yz - 0.5f * wx;
    jr_inv_out[6] = cd * xz - 0.5f * wy;
    jr_inv_out[7] = cd * yz + 0.5f * wx;
    jr_inv_out[8] = 1.0f - cd * (xx + yy);
}

static inline void so3_jl_inv_f32(const float phi[3], float jl_inv_out[9])
{
    const float neg[3] = {-phi[0], -phi[1], -phi[2]};
    bm_slam_so3_jr_inv_f32(neg, jl_inv_out);
}

void bm_slam_se3_exp_f32(const float xi[6], float t_out[12])
{
    float jl[9];
    bm_slam_so3_exp_f32(xi, t_out);
    so3_jl_f32(xi, jl);
    mat3_vec(jl, xi + 3, t_out + 9);
}

void bm_slam_se3_log_f32(const float t_mat[12], float xi_out[6])
{
    float jl_inv[9];
    bm_slam_so3_log_f32(t_mat, xi_out);
    so3_jl_inv_f32(xi_out, jl_inv);
    mat3_vec(jl_inv, t_mat + 9, xi_out + 3);
}

static void se3_ql_block_f32(const float phi[3], const float rho[3],
                             float q_out[9])
{
    float px[9], rx[9], px2[9], px_rx[9], rx_px[9], px_rx_px[9];
    float px2_rx[9], rx_px2[9], px_rx_px2[9], px2_rx_px[9];
    skew3(phi, px);
    skew3(rho, rx);
    mat3_mul(px, px, px2);
    mat3_mul(px, rx, px_rx);
    mat3_mul(rx, px, rx_px);
    mat3_mul(px_rx, px, px_rx_px);
    mat3_mul(px2, rx, px2_rx);
    mat3_mul(rx, px2, rx_px2);
    mat3_mul(px_rx, px2, px_rx_px2);
    mat3_mul(px2_rx, px, px2_rx_px);

    const float th2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    float c1, c2, c3;
    if (th2 < 1e-4f) {
        const float th4 = th2 * th2;
        c1 = (1.0f / 6.0f) - th2 * (1.0f / 120.0f) + th4 * (1.0f / 5040.0f);
        c2 = (1.0f / 24.0f) - th2 * (1.0f / 720.0f) + th4 * (1.0f / 40320.0f);
        c3 = (1.0f / 120.0f) - th2 * (1.0f / 2520.0f) +
             th4 * (1.0f / 120960.0f);
    } else {
        const double th = sqrt((double)th2);
        const double st = sin(th);
        const double ct = cos(th);
        const double t2 = th * th;
        const double t3 = t2 * th;
        const double t4 = t2 * t2;
        const double t5 = t4 * th;
        c1 = (float)((th - st) / t3);
        c2 = (float)((t2 + 2.0 * ct - 2.0) / (2.0 * t4));
        c3 = (float)((2.0 * th - 3.0 * st + th * ct) / (2.0 * t5));
    }
    for (int i = 0; i < 9; i++) {
        q_out[i] = 0.5f * rx[i] +
                   c1 * (px_rx[i] + rx_px[i] + px_rx_px[i]) +
                   c2 * (px2_rx[i] + rx_px2[i] - 3.0f * px_rx_px[i]) +
                   c3 * (px_rx_px2[i] + px2_rx_px[i]);
    }
}

void bm_slam_se3_jr_inv_f32(const float xi[6], float jr_inv_out[36])
{
    float jri[9], qr[9], tmp[9], ll[9];
    const float nphi[3] = {-xi[0], -xi[1], -xi[2]};
    const float nrho[3] = {-xi[3], -xi[4], -xi[5]};
    bm_slam_so3_jr_inv_f32(xi, jri);
    se3_ql_block_f32(nphi, nrho, qr);
    mat3_mul(jri, qr, tmp);
    mat3_mul(tmp, jri, ll);
    memset(jr_inv_out, 0, 36u * sizeof(float));
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            jr_inv_out[r * 6 + c] = jri[r * 3 + c];
            jr_inv_out[(r + 3) * 6 + c] = -ll[r * 3 + c];
            jr_inv_out[(r + 3) * 6 + (c + 3)] = jri[r * 3 + c];
        }
    }
}

void bm_slam_se3_compose_f32(const float t1[12], const float t2[12],
                             float out[12])
{
    float r_res[9], t_res[3];
    mat3_mul(t1, t2, r_res);
    mat3_vec(t1, t2 + 9, t_res);
    t_res[0] += t1[9];
    t_res[1] += t1[10];
    t_res[2] += t1[11];
    memcpy(out, r_res, 9u * sizeof(float));
    memcpy(out + 9, t_res, 3u * sizeof(float));
}

void bm_slam_se3_inverse_f32(const float t_mat[12], float out[12])
{
    float rt[9], ti[3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            rt[r * 3 + c] = t_mat[c * 3 + r];
        }
    }
    mat3_vec(rt, t_mat + 9, ti);
    memcpy(out, rt, 9u * sizeof(float));
    out[9] = -ti[0];
    out[10] = -ti[1];
    out[11] = -ti[2];
}

// ---------------------------------------------------------------------------
// Exact 3x3 & 6x6 Symmetric Cholesky Inverses (Packed Upper-Triangle Layout)
// ---------------------------------------------------------------------------
// 3x3 packed symmetric: [a00, a01, a02, a11, a12, a22]
// 6x6 packed symmetric: row r=0..5, col c=r..5 (21 entries).

static inline int sym6_idx(int r, int c)
{
    if (r > c) {
        int t = r;
        r = c;
        c = t;
    }
    return r * 6 - (r * (r - 1)) / 2 + (c - r);
}

static inline void chol3_inv_sym(const float a[6], float inv_out[6])
{
    float l00 = sqrtf(fmaxf(a[0], 1e-30f));
    float l10 = a[1] / l00;
    float l20 = a[2] / l00;
    float d1 = a[3] - l10 * l10;
    float l11 = sqrtf(fmaxf(d1, 1e-30f));
    float l21 = (a[4] - l20 * l10) / l11;
    float d2 = a[5] - l20 * l20 - l21 * l21;
    float l22 = sqrtf(fmaxf(d2, 1e-30f));

    // Invert lower-triangular L -> M = L^{-1}, then A^{-1} = M^T M.
    float m00 = 1.0f / l00;
    float m11 = 1.0f / l11;
    float m22 = 1.0f / l22;
    float m10 = -l10 * m00 * m11;
    float m21 = -l21 * m11 * m22;
    float m20 = -(l20 * m00 + l21 * m10) * m22;

    inv_out[0] = m00 * m00 + m10 * m10 + m20 * m20;
    inv_out[1] = m10 * m11 + m20 * m21;
    inv_out[2] = m20 * m22;
    inv_out[3] = m11 * m11 + m21 * m21;
    inv_out[4] = m21 * m22;
    inv_out[5] = m22 * m22;
}

static inline void chol6_inv_sym(const float a[21], float inv_out[21])
{
    float l[6][6];
    memset(l, 0, sizeof l);
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j <= i; j++) {
            float sum = a[sym6_idx(j, i)];
            for (int k = 0; k < j; k++) {
                sum -= l[i][k] * l[j][k];
            }
            if (i == j) {
                l[i][j] = sqrtf(fmaxf(sum, 1e-30f));
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    float m[6][6];
    memset(m, 0, sizeof m);
    for (int i = 0; i < 6; i++) {
        m[i][i] = 1.0f / l[i][i];
        for (int j = 0; j < i; j++) {
            float s = 0.0f;
            for (int k = j; k < i; k++) {
                s += l[i][k] * m[k][j];
            }
            m[i][j] = -s * m[i][i];
        }
    }
    int idx = 0;
    for (int r = 0; r < 6; r++) {
        for (int c = r; c < 6; c++) {
            float s = 0.0f;
            for (int k = c; k < 6; k++) {
                s += m[k][r] * m[k][c];
            }
            inv_out[idx++] = s;
        }
    }
}

static inline void sym3_mul_vec(const float m[6], const float v[3],
                                float out[3])
{
    out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
    out[1] = m[1] * v[0] + m[3] * v[1] + m[4] * v[2];
    out[2] = m[2] * v[0] + m[4] * v[1] + m[5] * v[2];
}

static inline void sym6_mul_vec(const float m[21], const float v[6],
                                float out[6])
{
    out[0] = m[0] * v[0] + m[1] * v[1] + m[2] * v[2] + m[3] * v[3] +
             m[4] * v[4] + m[5] * v[5];
    out[1] = m[1] * v[0] + m[6] * v[1] + m[7] * v[2] + m[8] * v[3] +
             m[9] * v[4] + m[10] * v[5];
    out[2] = m[2] * v[0] + m[7] * v[1] + m[11] * v[2] + m[12] * v[3] +
             m[13] * v[4] + m[14] * v[5];
    out[3] = m[3] * v[0] + m[8] * v[1] + m[12] * v[2] + m[15] * v[3] +
             m[16] * v[4] + m[17] * v[5];
    out[4] = m[4] * v[0] + m[9] * v[1] + m[13] * v[2] + m[16] * v[3] +
             m[18] * v[4] + m[19] * v[5];
    out[5] = m[5] * v[0] + m[10] * v[1] + m[14] * v[2] + m[17] * v[3] +
             m[19] * v[4] + m[20] * v[5];
}

// ---------------------------------------------------------------------------
// Pillar 1: Batched On-Manifold Forster IMU Preintegration (CPU 10-Core)
// ---------------------------------------------------------------------------

typedef struct imu_job {
    uint32_t b_start;
    uint32_t b_end;
    uint32_t n_samples;
    uint32_t n_parts;
    float dt_const;
    float sigma_g;
    float sigma_a;
    const float *gyro;
    const float *accel;
    const float *dt_arr;
    const float *bias_g;
    const float *bias_a;
    float *delta_r;
    float *delta_v;
    float *delta_p;
    float *cov;
    float *jac;
    int err; // atomic: 0=ok, 1=nonfinite, 2=range
} imu_job;

static void imu_record_err(int *err_ptr, int code)
{
    int cur = __atomic_load_n(err_ptr, __ATOMIC_RELAXED);
    while (cur == 0 || (cur == 2 && code == 1)) {
        if (__atomic_compare_exchange_n(err_ptr, &cur, code, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
}

static void imu_preint_one(const imu_job *j, uint32_t b)
{
    const uint32_t ns = j->n_samples;
    const size_t base3 = (size_t)b * (size_t)ns * 3u;
    const float *gptr = j->gyro + base3;
    const float *aptr = j->accel + base3;
    const float *dptr =
        j->dt_arr != NULL ? j->dt_arr + (size_t)b * (size_t)ns : NULL;

    float bg[3] = {0.0f, 0.0f, 0.0f};
    float ba[3] = {0.0f, 0.0f, 0.0f};
    if (j->bias_g != NULL) {
        bg[0] = j->bias_g[3u * (size_t)b + 0u];
        bg[1] = j->bias_g[3u * (size_t)b + 1u];
        bg[2] = j->bias_g[3u * (size_t)b + 2u];
        if (!isfinite(bg[0]) || !isfinite(bg[1]) || !isfinite(bg[2])) {
            imu_record_err((int *)&j->err, 1);
            return;
        }
    }
    if (j->bias_a != NULL) {
        ba[0] = j->bias_a[3u * (size_t)b + 0u];
        ba[1] = j->bias_a[3u * (size_t)b + 1u];
        ba[2] = j->bias_a[3u * (size_t)b + 2u];
        if (!isfinite(ba[0]) || !isfinite(ba[1]) || !isfinite(ba[2])) {
            imu_record_err((int *)&j->err, 1);
            return;
        }
    }

    float dR[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    float dv[3] = {0.0f, 0.0f, 0.0f};
    float dp[3] = {0.0f, 0.0f, 0.0f};

    // 9x9 covariance blocks: c00 (sym), c01, c02, c11 (sym), c12, c22 (sym).
    float c00[9], c01[9], c02[9], c11[9], c12[9], c22[9];
    float jr_bg[9], jv_bg[9], jv_ba[9], jp_bg[9], jp_ba[9];
    const int want_cov = j->cov != NULL;
    const int want_jac = j->jac != NULL;
    if (want_cov) {
        memset(c00, 0, sizeof c00);
        memset(c01, 0, sizeof c01);
        memset(c02, 0, sizeof c02);
        memset(c11, 0, sizeof c11);
        memset(c12, 0, sizeof c12);
        memset(c22, 0, sizeof c22);
    }
    if (want_jac) {
        memset(jr_bg, 0, sizeof jr_bg);
        memset(jv_bg, 0, sizeof jv_bg);
        memset(jv_ba, 0, sizeof jv_ba);
        memset(jp_bg, 0, sizeof jp_bg);
        memset(jp_ba, 0, sizeof jp_ba);
    }

    const float sg = j->sigma_g;
    const float sa = j->sigma_a;
    const float sg_sq = sg * sg;
    const float sa_sq = sa * sa;

    for (uint32_t k = 0u; k < ns; k++) {
        const float dt = dptr != NULL ? dptr[k] : j->dt_const;
        if (!isfinite(dt)) {
            imu_record_err((int *)&j->err, 1);
            return;
        }
        if (dt <= 0.0f || dt > 1e6f || dt < 1e-12f) {
            imu_record_err((int *)&j->err, 2);
            return;
        }
        const float gx = gptr[3u * k + 0u];
        const float gy = gptr[3u * k + 1u];
        const float gz = gptr[3u * k + 2u];
        const float ax0 = aptr[3u * k + 0u];
        const float ay0 = aptr[3u * k + 1u];
        const float az0 = aptr[3u * k + 2u];
        if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz) ||
            !isfinite(ax0) || !isfinite(ay0) || !isfinite(az0)) {
            imu_record_err((int *)&j->err, 1);
            return;
        }
        const float w[3] = {gx - bg[0], gy - bg[1], gz - bg[2]};
        const float a[3] = {ax0 - ba[0], ay0 - ba[1], az0 - ba[2]};
        const float phi[3] = {w[0] * dt, w[1] * dt, w[2] * dt};
        if (!isfinite(phi[0]) || !isfinite(phi[1]) || !isfinite(phi[2]) ||
            !isfinite(a[0]) || !isfinite(a[1]) || !isfinite(a[2])) {
            imu_record_err((int *)&j->err, 1);
            return;
        }

        float dR_step[9], jr_step[9];
        bm_slam_so3_exp_f32(phi, dR_step);
        if (want_cov || want_jac) {
            bm_slam_so3_jr_f32(phi, jr_step);
        }

        const float hdt2 = 0.5f * dt * dt;
        float f_vr[9], f_pr[9];
        if (want_cov || want_jac) {
            float ax_skew[9], dR_ax[9];
            skew3(a, ax_skew);
            mat3_mul(dR, ax_skew, dR_ax);
            for (int i = 0; i < 9; i++) {
                f_vr[i] = -dR_ax[i] * dt;
                f_pr[i] = -dR_ax[i] * hdt2;
            }
        }

        if (want_jac) {
            float a_bg[9], njr[9];
            mat3_mul(f_vr, jr_bg, a_bg);
            const float hdt = 0.5f * dt;
            for (int i = 0; i < 9; i++) {
                jp_bg[i] = jp_bg[i] + jv_bg[i] * dt + a_bg[i] * hdt;
                jp_ba[i] = jp_ba[i] + jv_ba[i] * dt - dR[i] * hdt2;
                jv_bg[i] = jv_bg[i] + a_bg[i];
                jv_ba[i] = jv_ba[i] - dR[i] * dt;
            }
            mat3_mul_at(dR_step, jr_bg, njr);
            for (int i = 0; i < 9; i++) {
                jr_bg[i] = njr[i] - jr_step[i] * dt;
            }
        }

        if (want_cov) {
            float f_rr[9];
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    f_rr[r * 3 + c] = dR_step[c * 3 + r];
                }
            }
            float vr_c00[9], pr_c00[9], vr_c01[9], pr_c01[9], pr_c02[9];
            float vr_c02[9], c00_vrt[9], c00_prt[9], c01t_prt[9];
            float tmp0[9], tmp1[9], q_rr[9];
            float n00[9], n01[9], n02[9], n11[9], n12[9], n22[9];

            mat3_mul(f_vr, c00, vr_c00);
            const float hdt = 0.5f * dt;
            for (int i = 0; i < 9; i++) {
                pr_c00[i] = vr_c00[i] * hdt;
            }
            mat3_mul(f_vr, c01, vr_c01);
            for (int i = 0; i < 9; i++) {
                pr_c01[i] = vr_c01[i] * hdt;
            }
            mat3_mul(f_vr, c02, vr_c02);
            for (int i = 0; i < 9; i++) {
                pr_c02[i] = vr_c02[i] * hdt;
            }
            mat3_mul_bt(c00, f_vr, c00_vrt);
            for (int i = 0; i < 9; i++) {
                c00_prt[i] = c00_vrt[i] * hdt;
            }

            // n00 = f_rr * c00 * f_rr^T + (sg^2 * dt) * jr_step * jr_step^T
            mat3_mul(f_rr, c00, tmp0);
            mat3_mul_bt(tmp0, f_rr, n00);
            mat3_mul_bt(jr_step, jr_step, q_rr);
            const float sg2_dt = sg_sq * dt;
            for (int i = 0; i < 9; i++) {
                n00[i] += sg2_dt * q_rr[i];
            }
            for (int r = 0; r < 3; r++) {
                for (int c = r + 1; c < 3; c++) {
                    float avg = 0.5f * (n00[r * 3 + c] + n00[c * 3 + r]);
                    n00[r * 3 + c] = avg;
                    n00[c * 3 + r] = avg;
                }
            }

            // n01 = f_rr * (c00 * f_vr^T + c01)
            for (int i = 0; i < 9; i++) {
                tmp0[i] = c00_vrt[i] + c01[i];
            }
            mat3_mul(f_rr, tmp0, n01);

            // n02 = f_rr * (c00 * f_pr^T + dt * c01 + c02)
            for (int i = 0; i < 9; i++) {
                tmp0[i] = c00_prt[i] + dt * c01[i] + c02[i];
            }
            mat3_mul(f_rr, tmp0, n02);

            // n11 = vr_c00 * f_vr^T + vr_c01 + vr_c01^T + c11 + (sa^2 * dt) I
            mat3_mul_bt(vr_c00, f_vr, tmp0);
            const float sa2_dt = sa_sq * dt;
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    n11[r * 3 + c] = tmp0[r * 3 + c] + vr_c01[r * 3 + c] +
                                     vr_c01[c * 3 + r] + c11[r * 3 + c] +
                                     (r == c ? sa2_dt : 0.0f);
                }
            }
            for (int r = 0; r < 3; r++) {
                for (int c = r + 1; c < 3; c++) {
                    float avg = 0.5f * (n11[r * 3 + c] + n11[c * 3 + r]);
                    n11[r * 3 + c] = avg;
                    n11[c * 3 + r] = avg;
                }
            }

            // n12 = vr_c00 * f_pr^T + c01^T * f_pr^T + dt*(vr_c01 + c11) +
            //       vr_c02 + c12 + (0.5 * sa^2 * dt^2) I
            mat3_mul_bt(vr_c00, f_pr, tmp0);
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    tmp1[r * 3 + c] = c01[c * 3 + r];
                }
            }
            mat3_mul_bt(tmp1, f_pr, c01t_prt);
            const float q_vp = 0.5f * sa2_dt * dt;
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    const int idx = r * 3 + c;
                    n12[idx] = tmp0[idx] + c01t_prt[idx] +
                               dt * (vr_c01[idx] + c11[idx]) + vr_c02[idx] +
                               c12[idx] + (r == c ? q_vp : 0.0f);
                }
            }

            // n22 = pr_c00 * f_pr^T + dt*(pr_c01 + pr_c01^T) +
            //       (pr_c02 + pr_c02^T) + dt^2*c11 + dt*(c12 + c12^T) + c22 +
            //       (0.25 * sa^2 * dt^3) I
            mat3_mul_bt(pr_c00, f_pr, tmp0);
            const float dt2 = dt * dt;
            const float q_pp = 0.25f * sa2_dt * dt2;
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    const int rc = r * 3 + c;
                    const int cr = c * 3 + r;
                    n22[rc] = tmp0[rc] + dt * (pr_c01[rc] + pr_c01[cr]) +
                              (pr_c02[rc] + pr_c02[cr]) + dt2 * c11[rc] +
                              dt * (c12[rc] + c12[cr]) + c22[rc] +
                              (r == c ? q_pp : 0.0f);
                }
            }
            for (int r = 0; r < 3; r++) {
                for (int c = r + 1; c < 3; c++) {
                    float avg = 0.5f * (n22[r * 3 + c] + n22[c * 3 + r]);
                    n22[r * 3 + c] = avg;
                    n22[c * 3 + r] = avg;
                }
            }

            memcpy(c00, n00, sizeof c00);
            memcpy(c01, n01, sizeof c01);
            memcpy(c02, n02, sizeof c02);
            memcpy(c11, n11, sizeof c11);
            memcpy(c12, n12, sizeof c12);
            memcpy(c22, n22, sizeof c22);
        }

        // Nominal state propagation.
        float dR_a[3], dR_next[9];
        mat3_vec(dR, a, dR_a);
        dp[0] += dv[0] * dt + dR_a[0] * hdt2;
        dp[1] += dv[1] * dt + dR_a[1] * hdt2;
        dp[2] += dv[2] * dt + dR_a[2] * hdt2;
        dv[0] += dR_a[0] * dt;
        dv[1] += dR_a[1] * dt;
        dv[2] += dR_a[2] * dt;
        mat3_mul(dR, dR_step, dR_next);
        memcpy(dR, dR_next, sizeof dR);
    }

    if (!isfinite(dp[0]) || !isfinite(dp[1]) || !isfinite(dp[2]) ||
        !isfinite(dv[0]) || !isfinite(dv[1]) || !isfinite(dv[2])) {
        imu_record_err((int *)&j->err, 1);
        return;
    }

    memcpy(j->delta_r + (size_t)b * 9u, dR, 9u * sizeof(float));
    memcpy(j->delta_v + (size_t)b * 3u, dv, 3u * sizeof(float));
    memcpy(j->delta_p + (size_t)b * 3u, dp, 3u * sizeof(float));

    if (want_cov) {
        float *co = j->cov + (size_t)b * BM_SLAM_IMU_COV_FLOATS;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                co[r * 9 + c] = c00[r * 3 + c];
                co[r * 9 + (c + 3)] = c01[r * 3 + c];
                co[r * 9 + (c + 6)] = c02[r * 3 + c];
                co[(r + 3) * 9 + c] = c01[c * 3 + r];
                co[(r + 3) * 9 + (c + 3)] = c11[r * 3 + c];
                co[(r + 3) * 9 + (c + 6)] = c12[r * 3 + c];
                co[(r + 6) * 9 + c] = c02[c * 3 + r];
                co[(r + 6) * 9 + (c + 3)] = c12[c * 3 + r];
                co[(r + 6) * 9 + (c + 6)] = c22[r * 3 + c];
            }
        }
        if (!isfinite(c00[0]) || !isfinite(c11[0]) || !isfinite(c22[0])) {
            imu_record_err((int *)&j->err, 1);
            return;
        }
    }
    if (want_jac) {
        float *jo = j->jac + (size_t)b * BM_SLAM_IMU_JAC_FLOATS;
        memcpy(jo + 0u, jr_bg, 9u * sizeof(float));
        memcpy(jo + 9u, jv_bg, 9u * sizeof(float));
        memcpy(jo + 18u, jv_ba, 9u * sizeof(float));
        memcpy(jo + 27u, jp_bg, 9u * sizeof(float));
        memcpy(jo + 36u, jp_ba, 9u * sizeof(float));
    }
}

static void imu_worker(void *ctx, uint32_t idx)
{
    imu_job *j = (imu_job *)ctx;
    const uint32_t total = j->b_end - j->b_start;
    const uint32_t b0 = j->b_start + (uint32_t)(((uint64_t)total * idx) / j->n_parts);
    const uint32_t b1 = j->b_start + (uint32_t)(((uint64_t)total * (idx + 1u)) / j->n_parts);
    for (uint32_t b = b0; b < b1; b++) {
        if (__atomic_load_n(&j->err, __ATOMIC_RELAXED) != 0) {
            return;
        }
        imu_preint_one(j, b);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_imu_preint_range_f32(
    const bm_slam_imu_desc *desc, uint32_t b_start, uint32_t b_end,
    const float *gyro, const float *accel, const float *dt_arr,
    const float *bias_g, const float *bias_a, float *delta_r_out,
    float *delta_v_out, float *delta_p_out, float *cov_out, float *jac_out,
    uint32_t threads)
{
    if (b_start >= b_end) {
        return BM_OK;
    }
    const uint32_t cnt = b_end - b_start;
    const uint32_t n_parts = resolve_threads(threads, cnt, 4u);
    imu_job job = {
        .b_start = b_start,
        .b_end = b_end,
        .n_samples = desc->n_samples,
        .n_parts = n_parts,
        .dt_const = desc->dt,
        .sigma_g = desc->sigma_g,
        .sigma_a = desc->sigma_a,
        .gyro = gyro,
        .accel = accel,
        .dt_arr = dt_arr,
        .bias_g = bias_g,
        .bias_a = bias_a,
        .delta_r = delta_r_out,
        .delta_v = delta_v_out,
        .delta_p = delta_p_out,
        .cov = cov_out,
        .jac = jac_out,
        .err = 0,
    };
    if (n_parts <= 1u) {
        imu_worker(&job, 0u);
    } else {
        bm_sme_pool_run(imu_worker, &job, n_parts);
    }
    const int err = __atomic_load_n(&job.err, __ATOMIC_RELAXED);
    if (err == 1) {
        return BM_ERR_NONFINITE;
    }
    if (err == 2) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_cpu_slam_imu_preint_f32(
    const bm_slam_imu_desc *desc, const float *gyro, const float *accel,
    const float *dt_arr, const float *bias_g, const float *bias_a,
    float *delta_r_out, float *delta_v_out, float *delta_p_out, float *cov_out,
    float *jac_out, const bm_slam_params *params, bm_slam_imu_info *info)
{
    bm_status st = bm_slam_imu_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_slam_params_check(params, 0u);
    if (st != BM_OK) {
        return st;
    }
    if (dt_arr == NULL && desc->dt <= 0.0f) {
        return BM_ERR_RANGE;
    }
    if (gyro == NULL || accel == NULL || delta_r_out == NULL ||
        delta_v_out == NULL || delta_p_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t bn = (size_t)desc->batch * (size_t)desc->n_samples;
    const host_range outs[5] = {
        {delta_r_out, (size_t)desc->batch * 9u * sizeof(float)},
        {delta_v_out, (size_t)desc->batch * 3u * sizeof(float)},
        {delta_p_out, (size_t)desc->batch * 3u * sizeof(float)},
        {cov_out, cov_out != NULL
                      ? (size_t)desc->batch * BM_SLAM_IMU_COV_FLOATS * sizeof(float)
                      : 0u},
        {jac_out, jac_out != NULL
                      ? (size_t)desc->batch * BM_SLAM_IMU_JAC_FLOATS * sizeof(float)
                      : 0u},
    };
    const host_range ins[5] = {
        {gyro, bn * 3u * sizeof(float)},
        {accel, bn * 3u * sizeof(float)},
        {dt_arr, dt_arr != NULL ? bn * sizeof(float) : 0u},
        {bias_g, bias_g != NULL ? (size_t)desc->batch * 3u * sizeof(float) : 0u},
        {bias_a, bias_a != NULL ? (size_t)desc->batch * 3u * sizeof(float) : 0u},
    };
    if (check_host_overlaps(outs, 5u, ins, 5u)) {
        return BM_ERR_ARG;
    }
    if (info != NULL) {
        info->gpu_ns = 0.0;
    }
    return bm_cpu_slam_imu_preint_range_f32(
        desc, 0u, desc->batch, gyro, accel, dt_arr, bias_g, bias_a, delta_r_out,
        delta_v_out, delta_p_out, cov_out, jac_out,
        params != NULL ? params->threads : 0u);
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched Brown-Conrady Reprojection + Robust Loss + 2x6/2x3 Jacs
// ---------------------------------------------------------------------------

static inline void eval_robust_loss(bm_slam_loss loss, float delta, float s,
                                    float *rho_out, float *w_out)
{
    if (loss == BM_SLAM_LOSS_L2) {
        *rho_out = s;
        *w_out = 1.0f;
        return;
    }
    if (loss == BM_SLAM_LOSS_HUBER) {
        const float r = sqrtf(s);
        if (r <= delta) {
            *rho_out = s;
            *w_out = 1.0f;
        } else {
            *rho_out = 2.0f * delta * r - delta * delta;
            *w_out = sqrtf(delta / r);
        }
        return;
    }
    const float c2 = delta * delta;
    const float ratio = s / c2;
    *rho_out = c2 * log1pf(ratio);
    *w_out = 1.0f / sqrtf(1.0f + ratio);
}

typedef struct reproj_job {
    uint32_t o_start;
    uint32_t o_end;
    uint32_t n_cams;
    uint32_t n_pts;
    uint32_t n_parts;
    bm_slam_intrinsics intr;
    bm_slam_loss loss;
    float huber_delta;
    float min_depth;
    const float *poses;
    const float *points;
    const uint32_t *obs_cam;
    const uint32_t *obs_pt;
    const float *obs_uv;
    float *res_out;
    float *j_cam_out;
    float *j_pt_out;
    float *weight_out;
    double part_cost[BM_SLAM_MAX_THREADS];
    double part_sq[BM_SLAM_MAX_THREADS];
    int err; // atomic: 0=ok, 1=nonfinite, 2=range
} reproj_job;

static void reproj_worker(void *ctx, uint32_t idx)
{
    reproj_job *j = (reproj_job *)ctx;
    const uint32_t total = j->o_end - j->o_start;
    const uint32_t k0 =
        j->o_start + (uint32_t)(((uint64_t)total * idx) / j->n_parts);
    const uint32_t k1 =
        j->o_start + (uint32_t)(((uint64_t)total * (idx + 1u)) / j->n_parts);

    const float fx = j->intr.fx, fy = j->intr.fy;
    const float cx = j->intr.cx, cy = j->intr.cy;
    const float k1d = j->intr.k1, k2d = j->intr.k2;
    const float p1d = j->intr.p1, p2d = j->intr.p2;
    const float md = j->min_depth;
    const bm_slam_loss loss = j->loss;
    const float hdelta = j->huber_delta;
    const int want_jc = j->j_cam_out != NULL;
    const int want_jp = j->j_pt_out != NULL;
    const int want_w = j->weight_out != NULL;

    double lcost = 0.0;
    double lsq = 0.0;

    // 4-wide ARM64 NEON vector path for contiguous observation quads.
    uint32_t k = k0;
    const float32x4_t v_fx = vdupq_n_f32(fx);
    const float32x4_t v_fy = vdupq_n_f32(fy);
    const float32x4_t v_cx = vdupq_n_f32(cx);
    const float32x4_t v_cy = vdupq_n_f32(cy);
    const float32x4_t v_k1 = vdupq_n_f32(k1d);
    const float32x4_t v_k2 = vdupq_n_f32(k2d);
    const float32x4_t v_p1 = vdupq_n_f32(p1d);
    const float32x4_t v_p2 = vdupq_n_f32(p2d);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_two = vdupq_n_f32(2.0f);
    const float32x4_t v_six = vdupq_n_f32(6.0f);

    for (; k + 4u <= k1; k += 4u) {
        uint32_t ci[4], pi[4];
        float X[4], Y[4], Z[4], uo[4], vo[4];
        float R0[4], R1[4], R2[4], R3[4], R4[4], R5[4], R6[4], R7[4], R8[4];
        int local_err = 0;
        for (int q = 0; q < 4; q++) {
            const uint32_t kk = k + (uint32_t)q;
            ci[q] = j->obs_cam[kk];
            pi[q] = j->obs_pt[kk];
            if (ci[q] >= j->n_cams || pi[q] >= j->n_pts) {
                local_err = 2;
                break;
            }
            const float *T = j->poses + (size_t)ci[q] * 12u;
            const float *P = j->points + (size_t)pi[q] * 3u;
            const float px = P[0], py = P[1], pz = P[2];
            const float xc = T[0] * px + T[1] * py + T[2] * pz + T[9];
            const float yc = T[3] * px + T[4] * py + T[5] * pz + T[10];
            const float zc = T[6] * px + T[7] * py + T[8] * pz + T[11];
            const float uu = j->obs_uv[2u * (size_t)kk + 0u];
            const float vv = j->obs_uv[2u * (size_t)kk + 1u];
            if (!isfinite(xc) || !isfinite(yc) || !isfinite(zc) ||
                !isfinite(uu) || !isfinite(vv)) {
                local_err = 1;
                break;
            }
            if (zc < md) {
                local_err = 2;
                break;
            }
            X[q] = xc;
            Y[q] = yc;
            Z[q] = zc;
            uo[q] = uu;
            vo[q] = vv;
            if (want_jp) {
                R0[q] = T[0]; R1[q] = T[1]; R2[q] = T[2];
                R3[q] = T[3]; R4[q] = T[4]; R5[q] = T[5];
                R6[q] = T[6]; R7[q] = T[7]; R8[q] = T[8];
            }
        }
        if (local_err != 0) {
            imu_record_err(&j->err, local_err);
            return;
        }
        const float32x4_t vX = vld1q_f32(X);
        const float32x4_t vY = vld1q_f32(Y);
        const float32x4_t vZ = vld1q_f32(Z);
        const float32x4_t v_invz = vdivq_f32(v_one, vZ);
        const float32x4_t vx = vmulq_f32(vX, v_invz);
        const float32x4_t vy = vmulq_f32(vY, v_invz);
        const float32x4_t vx2 = vmulq_f32(vx, vx);
        const float32x4_t vy2 = vmulq_f32(vy, vy);
        const float32x4_t vxy = vmulq_f32(vx, vy);
        const float32x4_t vr2 = vaddq_f32(vx2, vy2);
        const float32x4_t vrad = vfmaq_f32(v_one, vr2, vfmaq_f32(v_k1, v_k2, vr2));
        const float32x4_t v2xy = vmulq_f32(v_two, vxy);
        const float32x4_t vxd = vfmaq_f32(
            vfmaq_f32(vmulq_f32(vx, vrad), v_p1, v2xy), v_p2,
            vfmaq_f32(vr2, v_two, vx2));
        const float32x4_t vyd = vfmaq_f32(
            vfmaq_f32(vmulq_f32(vy, vrad), v_p1, vfmaq_f32(vr2, v_two, vy2)),
            v_p2, v2xy);
        const float32x4_t vup = vfmaq_f32(v_cx, v_fx, vxd);
        const float32x4_t vvp = vfmaq_f32(v_cy, v_fy, vyd);
        const float32x4_t veu = vsubq_f32(vup, vld1q_f32(uo));
        const float32x4_t vev = vsubq_f32(vvp, vld1q_f32(vo));

        float eu_a[4], ev_a[4], w_a[4];
        vst1q_f32(eu_a, veu);
        vst1q_f32(ev_a, vev);
        for (int q = 0; q < 4; q++) {
            const float s = eu_a[q] * eu_a[q] + ev_a[q] * ev_a[q];
            if (!isfinite(s)) {
                imu_record_err(&j->err, 1);
                return;
            }
            float rho = 0.0f, w = 1.0f;
            eval_robust_loss(loss, hdelta, s, &rho, &w);
            w_a[q] = w;
            lcost += 0.5 * (double)rho;
            lsq += (double)s;
            j->res_out[2u * (size_t)(k + (uint32_t)q) + 0u] = w * eu_a[q];
            j->res_out[2u * (size_t)(k + (uint32_t)q) + 1u] = w * ev_a[q];
            if (want_w) {
                j->weight_out[k + (uint32_t)q] = w;
            }
        }
        if (want_jc || want_jp) {
            const float32x4_t vw = vld1q_f32(w_a);
            const float32x4_t vdr = vfmaq_f32(v_k1, vmulq_f32(v_two, v_k2), vr2);
            const float32x4_t vD00 = vfmaq_f32(
                vfmaq_f32(vfmaq_f32(vrad, vmulq_f32(v_two, vx2), vdr),
                          vmulq_f32(v_two, v_p1), vy),
                vmulq_f32(v_six, v_p2), vx);
            const float32x4_t vD01 = vfmaq_f32(
                vfmaq_f32(vmulq_f32(v2xy, vdr), vmulq_f32(v_two, v_p1), vx),
                vmulq_f32(v_two, v_p2), vy);
            const float32x4_t vD11 = vfmaq_f32(
                vfmaq_f32(vfmaq_f32(vrad, vmulq_f32(v_two, vy2), vdr),
                          vmulq_f32(v_six, v_p1), vy),
                vmulq_f32(v_two, v_p2), vx);

            const float32x4_t vfx_iz = vmulq_f32(vmulq_f32(vw, v_fx), v_invz);
            const float32x4_t vfy_iz = vmulq_f32(vmulq_f32(vw, v_fy), v_invz);
            const float32x4_t vj00 = vmulq_f32(vfx_iz, vD00);
            const float32x4_t vj01 = vmulq_f32(vfx_iz, vD01);
            const float32x4_t vj02 =
                vnegq_f32(vfmaq_f32(vmulq_f32(vj00, vx), vj01, vy));
            const float32x4_t vj10 = vmulq_f32(vfy_iz, vD01);
            const float32x4_t vj11 = vmulq_f32(vfy_iz, vD11);
            const float32x4_t vj12 =
                vnegq_f32(vfmaq_f32(vmulq_f32(vj10, vx), vj11, vy));

            float j00[4], j01[4], j02[4], j10[4], j11[4], j12[4];
            vst1q_f32(j00, vj00); vst1q_f32(j01, vj01); vst1q_f32(j02, vj02);
            vst1q_f32(j10, vj10); vst1q_f32(j11, vj11); vst1q_f32(j12, vj12);
            for (int q = 0; q < 4; q++) {
                const uint32_t kk = k + (uint32_t)q;
                if (want_jc) {
                    float *jc = j->j_cam_out + (size_t)kk * 12u;
                    jc[0] = -j01[q] * Z[q] + j02[q] * Y[q];
                    jc[1] = j00[q] * Z[q] - j02[q] * X[q];
                    jc[2] = -j00[q] * Y[q] + j01[q] * X[q];
                    jc[3] = j00[q];
                    jc[4] = j01[q];
                    jc[5] = j02[q];
                    jc[6] = -j11[q] * Z[q] + j12[q] * Y[q];
                    jc[7] = j10[q] * Z[q] - j12[q] * X[q];
                    jc[8] = -j10[q] * Y[q] + j11[q] * X[q];
                    jc[9] = j10[q];
                    jc[10] = j11[q];
                    jc[11] = j12[q];
                }
                if (want_jp) {
                    float *jp = j->j_pt_out + (size_t)kk * 6u;
                    jp[0] = j00[q] * R0[q] + j01[q] * R3[q] + j02[q] * R6[q];
                    jp[1] = j00[q] * R1[q] + j01[q] * R4[q] + j02[q] * R7[q];
                    jp[2] = j00[q] * R2[q] + j01[q] * R5[q] + j02[q] * R8[q];
                    jp[3] = j10[q] * R0[q] + j11[q] * R3[q] + j12[q] * R6[q];
                    jp[4] = j10[q] * R1[q] + j11[q] * R4[q] + j12[q] * R7[q];
                    jp[5] = j10[q] * R2[q] + j11[q] * R5[q] + j12[q] * R8[q];
                }
            }
        }
    }

    // Scalar tail for remaining < 4 observations.
    for (; k < k1; k++) {
        const uint32_t ci = j->obs_cam[k];
        const uint32_t pi = j->obs_pt[k];
        if (ci >= j->n_cams || pi >= j->n_pts) {
            imu_record_err(&j->err, 2);
            return;
        }
        const float *T = j->poses + (size_t)ci * 12u;
        const float *P = j->points + (size_t)pi * 3u;
        const float X = T[0] * P[0] + T[1] * P[1] + T[2] * P[2] + T[9];
        const float Y = T[3] * P[0] + T[4] * P[1] + T[5] * P[2] + T[10];
        const float Z = T[6] * P[0] + T[7] * P[1] + T[8] * P[2] + T[11];
        const float uo = j->obs_uv[2u * (size_t)k + 0u];
        const float vo = j->obs_uv[2u * (size_t)k + 1u];
        if (!isfinite(X) || !isfinite(Y) || !isfinite(Z) ||
            !isfinite(uo) || !isfinite(vo)) {
            imu_record_err(&j->err, 1);
            return;
        }
        if (Z < md) {
            imu_record_err(&j->err, 2);
            return;
        }
        const float inv_z = 1.0f / Z;
        const float x = X * inv_z;
        const float y = Y * inv_z;
        const float r2 = x * x + y * y;
        const float rad = 1.0f + r2 * (k1d + k2d * r2);
        const float xd = x * rad + 2.0f * p1d * x * y + p2d * (r2 + 2.0f * x * x);
        const float yd = y * rad + p1d * (r2 + 2.0f * y * y) + 2.0f * p2d * x * y;
        const float eu = fx * xd + cx - uo;
        const float ev = fy * yd + cy - vo;
        const float s = eu * eu + ev * ev;
        if (!isfinite(s)) {
            imu_record_err(&j->err, 1);
            return;
        }
        float rho = 0.0f, w = 1.0f;
        eval_robust_loss(loss, hdelta, s, &rho, &w);
        lcost += 0.5 * (double)rho;
        lsq += (double)s;
        j->res_out[2u * (size_t)k + 0u] = w * eu;
        j->res_out[2u * (size_t)k + 1u] = w * ev;
        if (want_w) {
            j->weight_out[k] = w;
        }
        if (want_jc || want_jp) {
            const float dr = k1d + 2.0f * k2d * r2;
            const float d00 = rad + 2.0f * x * x * dr + 2.0f * p1d * y + 6.0f * p2d * x;
            const float d01 = 2.0f * x * y * dr + 2.0f * p1d * x + 2.0f * p2d * y;
            const float d11 = rad + 2.0f * y * y * dr + 6.0f * p1d * y + 2.0f * p2d * x;
            const float fx_iz = w * fx * inv_z;
            const float fy_iz = w * fy * inv_z;
            const float j00 = fx_iz * d00;
            const float j01 = fx_iz * d01;
            const float j02 = -(j00 * x + j01 * y);
            const float j10 = fy_iz * d01;
            const float j11 = fy_iz * d11;
            const float j12 = -(j10 * x + j11 * y);
            if (want_jc) {
                float *jc = j->j_cam_out + (size_t)k * 12u;
                jc[0] = -j01 * Z + j02 * Y;
                jc[1] = j00 * Z - j02 * X;
                jc[2] = -j00 * Y + j01 * X;
                jc[3] = j00;
                jc[4] = j01;
                jc[5] = j02;
                jc[6] = -j11 * Z + j12 * Y;
                jc[7] = j10 * Z - j12 * X;
                jc[8] = -j10 * Y + j11 * X;
                jc[9] = j10;
                jc[10] = j11;
                jc[11] = j12;
            }
            if (want_jp) {
                float *jp = j->j_pt_out + (size_t)k * 6u;
                jp[0] = j00 * T[0] + j01 * T[3] + j02 * T[6];
                jp[1] = j00 * T[1] + j01 * T[4] + j02 * T[7];
                jp[2] = j00 * T[2] + j01 * T[5] + j02 * T[8];
                jp[3] = j10 * T[0] + j11 * T[3] + j12 * T[6];
                jp[4] = j10 * T[1] + j11 * T[4] + j12 * T[7];
                jp[5] = j10 * T[2] + j11 * T[5] + j12 * T[8];
            }
        }
    }
    j->part_cost[idx] = lcost;
    j->part_sq[idx] = lsq;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_reproj_jac_range_f32(
    const bm_slam_reproj_desc *desc, uint32_t o_start, uint32_t o_end,
    const float *poses, const float *points, const uint32_t *obs_cam,
    const uint32_t *obs_pt, const float *obs_uv, float *res_out,
    float *j_cam_out, float *j_pt_out, float *weight_out, uint32_t threads,
    double *cost_out, double *sq_out)
{
    if (cost_out != NULL) {
        *cost_out = 0.0;
    }
    if (sq_out != NULL) {
        *sq_out = 0.0;
    }
    if (o_start >= o_end) {
        return BM_OK;
    }
    const uint32_t cnt = o_end - o_start;
    const uint32_t n_parts = resolve_threads(threads, cnt, 256u);
    const float md =
        desc->min_depth > 0.0f ? desc->min_depth : SLAM_DEFAULT_MIN_DEPTH;
    reproj_job job;
    memset(&job, 0, sizeof job);
    job.o_start = o_start;
    job.o_end = o_end;
    job.n_cams = desc->n_cams;
    job.n_pts = desc->n_pts;
    job.n_parts = n_parts;
    job.intr = desc->intr;
    job.loss = desc->loss;
    job.huber_delta = desc->huber_delta;
    job.min_depth = md;
    job.poses = poses;
    job.points = points;
    job.obs_cam = obs_cam;
    job.obs_pt = obs_pt;
    job.obs_uv = obs_uv;
    job.res_out = res_out;
    job.j_cam_out = j_cam_out;
    job.j_pt_out = j_pt_out;
    job.weight_out = weight_out;
    if (n_parts <= 1u) {
        reproj_worker(&job, 0u);
    } else {
        bm_sme_pool_run(reproj_worker, &job, n_parts);
    }
    const int err = __atomic_load_n(&job.err, __ATOMIC_RELAXED);
    if (err == 1) {
        return BM_ERR_NONFINITE;
    }
    if (err == 2) {
        return BM_ERR_RANGE;
    }
    double tc = 0.0, tsq = 0.0;
    for (uint32_t i = 0u; i < n_parts; i++) {
        tc += job.part_cost[i];
        tsq += job.part_sq[i];
    }
    if (cost_out != NULL) {
        *cost_out = tc;
    }
    if (sq_out != NULL) {
        *sq_out = tsq;
    }
    return BM_OK;
}

bm_status bm_cpu_slam_reproj_jac_f32(
    const bm_slam_reproj_desc *desc, const float *poses, const float *points,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    float *res_out, float *j_cam_out, float *j_pt_out, float *weight_out,
    const bm_slam_params *params, bm_slam_reproj_info *info)
{
    bm_status st = bm_slam_reproj_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_slam_params_check(params, 0u);
    if (st != BM_OK) {
        return st;
    }
    if (poses == NULL || points == NULL || obs_cam == NULL || obs_pt == NULL ||
        obs_uv == NULL || res_out == NULL) {
        return BM_ERR_ARG;
    }
    const host_range outs[4] = {
        {res_out, (size_t)desc->n_obs * 2u * sizeof(float)},
        {j_cam_out, j_cam_out != NULL
                        ? (size_t)desc->n_obs * 12u * sizeof(float)
                        : 0u},
        {j_pt_out, j_pt_out != NULL
                       ? (size_t)desc->n_obs * 6u * sizeof(float)
                       : 0u},
        {weight_out, weight_out != NULL
                         ? (size_t)desc->n_obs * sizeof(float)
                         : 0u},
    };
    const host_range ins[5] = {
        {poses, (size_t)desc->n_cams * 12u * sizeof(float)},
        {points, (size_t)desc->n_pts * 3u * sizeof(float)},
        {obs_cam, (size_t)desc->n_obs * sizeof(uint32_t)},
        {obs_pt, (size_t)desc->n_obs * sizeof(uint32_t)},
        {obs_uv, (size_t)desc->n_obs * 2u * sizeof(float)},
    };
    if (check_host_overlaps(outs, 4u, ins, 5u)) {
        return BM_ERR_ARG;
    }
    double cost = 0.0, sq = 0.0;
    st = bm_cpu_slam_reproj_jac_range_f32(
        desc, 0u, desc->n_obs, poses, points, obs_cam, obs_pt, obs_uv, res_out,
        j_cam_out, j_pt_out, weight_out,
        params != NULL ? params->threads : 0u, &cost, &sq);
    if (st == BM_OK && info != NULL) {
        info->total_cost = cost;
        info->rmse_px = sqrt(sq / (double)desc->n_obs);
        info->gpu_ns = 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 3: Matrix-Free Schur-Complement LM Bundle Adjustment (CPU 10-Core)
// ---------------------------------------------------------------------------
// Compact 8-float per-observation Jacobian cache (32 B):
//   [0]=j00, [1]=j01, [2]=j10, [3]=j11, [4]=X, [5]=Y, [6]=Z, [7]=inv_z
// With poses[c] = (R, t) L1/L2 resident, all of A_k (2x6) and B_k (2x3)
// reconstruct algebraically without materializing W_k (72 B) or dense S.

typedef struct ba_pt_csr {
    uint32_t n_pts;
    uint32_t n_obs;
    uint32_t *pt_off;   // [n_pts + 1]
    uint32_t *obs_cam;  // [n_obs] sorted by point
    float *obs_uv;      // [n_obs * 2] sorted by point
} ba_pt_csr;

static void ba_pt_csr_free(ba_pt_csr *csr)
{
    free(csr->pt_off);
    free(csr->obs_cam);
    free(csr->obs_uv);
    memset(csr, 0, sizeof *csr);
}

static bm_status ba_pt_csr_build(uint32_t n_cams, uint32_t n_pts,
                                 uint32_t n_obs, const uint32_t *obs_cam,
                                 const uint32_t *obs_pt, const float *obs_uv,
                                 ba_pt_csr *out)
{
    memset(out, 0, sizeof *out);
    uint32_t *off = (uint32_t *)calloc((size_t)n_pts + 1u, sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc((size_t)n_pts * sizeof(uint32_t));
    uint32_t *oc = (uint32_t *)malloc((size_t)n_obs * sizeof(uint32_t));
    float *ouv = (float *)malloc((size_t)n_obs * 2u * sizeof(float));
    if (off == NULL || cur == NULL || oc == NULL || ouv == NULL) {
        free(off);
        free(cur);
        free(oc);
        free(ouv);
        return BM_ERR_MEMORY;
    }
    for (uint32_t k = 0u; k < n_obs; k++) {
        const uint32_t c = obs_cam[k];
        const uint32_t p = obs_pt[k];
        if (c >= n_cams || p >= n_pts) {
            free(off);
            free(cur);
            free(oc);
            free(ouv);
            return BM_ERR_RANGE;
        }
        off[p + 1u]++;
    }
    for (uint32_t p = 0u; p < n_pts; p++) {
        off[p + 1u] += off[p];
        cur[p] = off[p];
    }
    for (uint32_t k = 0u; k < n_obs; k++) {
        const uint32_t p = obs_pt[k];
        const uint32_t dst = cur[p]++;
        oc[dst] = obs_cam[k];
        ouv[2u * (size_t)dst + 0u] = obs_uv[2u * (size_t)k + 0u];
        ouv[2u * (size_t)dst + 1u] = obs_uv[2u * (size_t)k + 1u];
    }
    free(cur);
    out->n_pts = n_pts;
    out->n_obs = n_obs;
    out->pt_off = off;
    out->obs_cam = oc;
    out->obs_uv = ouv;
    return BM_OK;
}

typedef struct ba_lin_job {
    uint32_t n_cams;
    uint32_t n_fixed;
    uint32_t p_start;
    uint32_t p_end;
    uint32_t n_parts;
    bm_slam_intrinsics intr;
    bm_slam_loss loss;
    float hdelta;
    float min_depth;
    const float *poses;
    const float *points;
    const uint32_t *pt_off;
    const uint32_t *obs_cam;
    const float *obs_uv;
    float *obs_jac; // [n_obs * 8]
    float *v_blk;   // [n_pts * 6]
    float *g_p;     // [n_pts * 3]
    float *u_parts; // [n_parts * n_cams * 21]
    float *gc_parts; // [n_parts * n_cams * 6]
    double part_cost[BM_SLAM_MAX_THREADS];
    int err;
} ba_lin_job;

static void ba_lin_worker(void *ctx, uint32_t tid)
{
    ba_lin_job *j = (ba_lin_job *)ctx;
    const uint32_t total = j->p_end - j->p_start;
    const uint32_t p0 =
        j->p_start + (uint32_t)(((uint64_t)total * tid) / j->n_parts);
    const uint32_t p1 =
        j->p_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / j->n_parts);

    const size_t u_stride = (size_t)j->n_cams * 21u;
    const size_t g_stride = (size_t)j->n_cams * 6u;
    float *uloc = j->u_parts + (size_t)tid * u_stride;
    float *gloc = j->gc_parts + (size_t)tid * g_stride;
    memset(uloc, 0, u_stride * sizeof(float));
    memset(gloc, 0, g_stride * sizeof(float));

    const float fx = j->intr.fx, fy = j->intr.fy;
    const float cx = j->intr.cx, cy = j->intr.cy;
    const float k1d = j->intr.k1, k2d = j->intr.k2;
    const float p1d = j->intr.p1, p2d = j->intr.p2;
    const float md = j->min_depth;
    const bm_slam_loss loss = j->loss;
    const float hdelta = j->hdelta;
    double lcost = 0.0;

    for (uint32_t pt = p0; pt < p1; pt++) {
        if (__atomic_load_n(&j->err, __ATOMIC_RELAXED) != 0) {
            return;
        }
        const float *P = j->points + (size_t)pt * 3u;
        const float px = P[0], py = P[1], pz = P[2];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) {
            imu_record_err(&j->err, 1);
            return;
        }
        float v00 = 0.0f, v01 = 0.0f, v02 = 0.0f;
        float v11 = 0.0f, v12 = 0.0f, v22 = 0.0f;
        float gp0 = 0.0f, gp1 = 0.0f, gp2 = 0.0f;

        const uint32_t m0 = j->pt_off[pt];
        const uint32_t m1 = j->pt_off[pt + 1u];
        for (uint32_t m = m0; m < m1; m++) {
            const uint32_t ci = j->obs_cam[m];
            const float *T = j->poses + (size_t)ci * 12u;
            const float X = T[0] * px + T[1] * py + T[2] * pz + T[9];
            const float Y = T[3] * px + T[4] * py + T[5] * pz + T[10];
            const float Z = T[6] * px + T[7] * py + T[8] * pz + T[11];
            const float uo = j->obs_uv[2u * (size_t)m + 0u];
            const float vo = j->obs_uv[2u * (size_t)m + 1u];
            if (!isfinite(X) || !isfinite(Y) || !isfinite(Z) ||
                !isfinite(uo) || !isfinite(vo)) {
                imu_record_err(&j->err, 1);
                return;
            }
            if (Z < md) {
                imu_record_err(&j->err, 2);
                return;
            }
            const float inv_z = 1.0f / Z;
            const float x = X * inv_z;
            const float y = Y * inv_z;
            const float r2 = x * x + y * y;
            const float rad = 1.0f + r2 * (k1d + k2d * r2);
            const float xd =
                x * rad + 2.0f * p1d * x * y + p2d * (r2 + 2.0f * x * x);
            const float yd =
                y * rad + p1d * (r2 + 2.0f * y * y) + 2.0f * p2d * x * y;
            const float eu = fx * xd + cx - uo;
            const float ev = fy * yd + cy - vo;
            const float s = eu * eu + ev * ev;
            if (!isfinite(s)) {
                imu_record_err(&j->err, 1);
                return;
            }
            float rho = 0.0f, w = 1.0f;
            eval_robust_loss(loss, hdelta, s, &rho, &w);
            lcost += 0.5 * (double)rho;

            const float dr = k1d + 2.0f * k2d * r2;
            const float d00 =
                rad + 2.0f * x * x * dr + 2.0f * p1d * y + 6.0f * p2d * x;
            const float d01 =
                2.0f * x * y * dr + 2.0f * p1d * x + 2.0f * p2d * y;
            const float d11 =
                rad + 2.0f * y * y * dr + 6.0f * p1d * y + 2.0f * p2d * x;
            const float fx_iz = w * fx * inv_z;
            const float fy_iz = w * fy * inv_z;
            const float j00 = fx_iz * d00;
            const float j01 = fx_iz * d01;
            const float j02 = -(j00 * x + j01 * y);
            const float j10 = fy_iz * d01;
            const float j11 = fy_iz * d11;
            const float j12 = -(j10 * x + j11 * y);
            const float ru = w * eu;
            const float rv = w * ev;

            float *oj = j->obs_jac + (size_t)m * 8u;
            oj[0] = j00; oj[1] = j01; oj[2] = j10; oj[3] = j11;
            oj[4] = X;   oj[5] = Y;   oj[6] = Z;   oj[7] = inv_z;

            // Point block V_j += B^T B, g_p_j -= B^T r
            const float b00 = j00 * T[0] + j01 * T[3] + j02 * T[6];
            const float b01 = j00 * T[1] + j01 * T[4] + j02 * T[7];
            const float b02 = j00 * T[2] + j01 * T[5] + j02 * T[8];
            const float b10 = j10 * T[0] + j11 * T[3] + j12 * T[6];
            const float b11 = j10 * T[1] + j11 * T[4] + j12 * T[7];
            const float b12 = j10 * T[2] + j11 * T[5] + j12 * T[8];
            v00 += b00 * b00 + b10 * b10;
            v01 += b00 * b01 + b10 * b11;
            v02 += b00 * b02 + b10 * b12;
            v11 += b01 * b01 + b11 * b11;
            v12 += b01 * b02 + b11 * b12;
            v22 += b02 * b02 + b12 * b12;
            gp0 -= b00 * ru + b10 * rv;
            gp1 -= b01 * ru + b11 * rv;
            gp2 -= b02 * ru + b12 * rv;

            if (ci >= j->n_fixed) {
                const float a0[6] = {-j01 * Z + j02 * Y, j00 * Z - j02 * X,
                                     -j00 * Y + j01 * X, j00, j01, j02};
                const float a1[6] = {-j11 * Z + j12 * Y, j10 * Z - j12 * X,
                                     -j10 * Y + j11 * X, j10, j11, j12};
                float *ui = uloc + (size_t)ci * 21u;
                float *gi = gloc + (size_t)ci * 6u;
                int idx = 0;
                for (int r = 0; r < 6; r++) {
                    gi[r] -= a0[r] * ru + a1[r] * rv;
                    for (int c = r; c < 6; c++) {
                        ui[idx++] += a0[r] * a0[c] + a1[r] * a1[c];
                    }
                }
            }
        }
        float *vo = j->v_blk + (size_t)pt * 6u;
        vo[0] = v00; vo[1] = v01; vo[2] = v02;
        vo[3] = v11; vo[4] = v12; vo[5] = v22;
        float *go = j->g_p + (size_t)pt * 3u;
        go[0] = gp0; go[1] = gp1; go[2] = gp2;
    }
    j->part_cost[tid] = lcost;
}

static bm_status ba_linearize_pts_impl(
    const bm_slam_ba_desc *desc, const float *poses, const float *points,
    const uint32_t *pt_off, const uint32_t *obs_cam, const float *obs_uv,
    uint32_t p_start, uint32_t p_end, float *obs_jac, float *u_blk, float *g_c,
    float *v_blk, float *g_p, double *cost_out, uint32_t threads)
{
    const uint32_t n_cams = desc->n_cams;
    memset(u_blk, 0, (size_t)n_cams * 21u * sizeof(float));
    memset(g_c, 0, (size_t)n_cams * 6u * sizeof(float));
    *cost_out = 0.0;
    if (p_start >= p_end) {
        return BM_OK;
    }
    const uint32_t cnt = p_end - p_start;
    const uint32_t n_parts = resolve_threads(threads, cnt, 32u);
    const size_t part_floats = (size_t)n_parts * (size_t)n_cams * 27u;
    int sc_slot = -1;
    float *sc = (float *)slam_scratch_borrow(part_floats * sizeof(float), &sc_slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }
    float *u_parts = sc;
    float *gc_parts = sc + (size_t)n_parts * (size_t)n_cams * 21u;
    const float md =
        desc->min_depth > 0.0f ? desc->min_depth : SLAM_DEFAULT_MIN_DEPTH;
    ba_lin_job job;
    memset(&job, 0, sizeof job);
    job.n_cams = n_cams;
    job.n_fixed = desc->n_fixed_cams;
    job.p_start = p_start;
    job.p_end = p_end;
    job.n_parts = n_parts;
    job.intr = desc->intr;
    job.loss = desc->loss;
    job.hdelta = desc->huber_delta;
    job.min_depth = md;
    job.poses = poses;
    job.points = points;
    job.pt_off = pt_off;
    job.obs_cam = obs_cam;
    job.obs_uv = obs_uv;
    job.obs_jac = obs_jac;
    job.v_blk = v_blk;
    job.g_p = g_p;
    job.u_parts = u_parts;
    job.gc_parts = gc_parts;
    if (n_parts <= 1u) {
        ba_lin_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ba_lin_worker, &job, n_parts);
    }
    const int err = __atomic_load_n(&job.err, __ATOMIC_RELAXED);
    if (err != 0) {
        slam_scratch_release(sc_slot, sc);
        return err == 1 ? BM_ERR_NONFINITE : BM_ERR_RANGE;
    }
    double tc = 0.0;
    const size_t u_tot = (size_t)n_cams * 21u;
    const size_t g_tot = (size_t)n_cams * 6u;
    for (uint32_t t = 0u; t < n_parts; t++) {
        tc += job.part_cost[t];
        const float *ut = u_parts + (size_t)t * u_tot;
        const float *gt = gc_parts + (size_t)t * g_tot;
        for (size_t i = 0u; i < u_tot; i++) {
            u_blk[i] += ut[i];
        }
        for (size_t i = 0u; i < g_tot; i++) {
            g_c[i] += gt[i];
        }
    }
    *cost_out = tc;
    slam_scratch_release(sc_slot, sc);
    return BM_OK;
}

// Single-pass L1-hot point Schur accumulation:
//   For every point j in [p_start, p_end):
//     if mode == 0 (RHS):      q_cam[c] -= W_k * (V_inv[j] * g_p[j])
//     if mode == 1 (Schur mv): t_p = sum W_k^T * x_cam[c];
//                              v_j = V_inv[j] * t_p;
//                              q_cam[c] -= W_k * v_j
//     if mode == 2 (backsub):  t_p = sum W_k^T * x_cam[c];
//                              dp_j = V_inv[j] * (g_p[j] - t_p);
//                              pts_trial[j] = pts[j] + dp_j;
//                              pred_p += dp_j^T (g_p[j] + d_p * dp_j)
typedef struct ba_pt_op_job {
    uint32_t mode;
    uint32_t n_cams;
    uint32_t n_fixed;
    uint32_t p_start;
    uint32_t p_end;
    uint32_t n_parts;
    float lambda;
    const float *poses;
    const float *points;
    const uint32_t *pt_off;
    const uint32_t *obs_cam;
    const float *obs_jac;
    const float *v_blk;
    float *v_inv;
    const float *g_p;
    const float *x_cam;
    float *q_parts;
    float *pts_trial;
    double part_pred[BM_SLAM_MAX_THREADS];
} ba_pt_op_job;

static void ba_pt_op_worker(void *ctx, uint32_t tid)
{
    ba_pt_op_job *j = (ba_pt_op_job *)ctx;
    const uint32_t total = j->p_end - j->p_start;
    const uint32_t p0 =
        j->p_start + (uint32_t)(((uint64_t)total * tid) / j->n_parts);
    const uint32_t p1 =
        j->p_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / j->n_parts);

    const size_t q_stride = (size_t)j->n_cams * 6u;
    float *qloc = j->q_parts != NULL ? j->q_parts + (size_t)tid * q_stride : NULL;
    if (qloc != NULL) {
        memset(qloc, 0, q_stride * sizeof(float));
    }
    double lpred = 0.0;

    for (uint32_t pt = p0; pt < p1; pt++) {
        const uint32_t m0 = j->pt_off[pt];
        const uint32_t m1 = j->pt_off[pt + 1u];

        if (j->mode == 0u) {
            // Compute damped V_inv[pt] and subtract W * (V_inv * g_p) into qloc.
            const float *vb = j->v_blk + (size_t)pt * 6u;
            float vd[6] = {vb[0], vb[1], vb[2], vb[3], vb[4], vb[5]};
            vd[0] += j->lambda * fmaxf(vb[0], SLAM_DAMP_FLOOR);
            vd[3] += j->lambda * fmaxf(vb[3], SLAM_DAMP_FLOOR);
            vd[5] += j->lambda * fmaxf(vb[5], SLAM_DAMP_FLOOR);
            float vi[6];
            chol3_inv_sym(vd, vi);
            memcpy(j->v_inv + (size_t)pt * 6u, vi, 6u * sizeof(float));
            float qj[3];
            sym3_mul_vec(vi, j->g_p + (size_t)pt * 3u, qj);
            for (uint32_t m = m0; m < m1; m++) {
                const uint32_t ci = j->obs_cam[m];
                if (ci < j->n_fixed) {
                    continue;
                }
                const float *T = j->poses + (size_t)ci * 12u;
                const float *oj = j->obs_jac + (size_t)m * 8u;
                const float j00 = oj[0], j01 = oj[1], j10 = oj[2], j11 = oj[3];
                const float X = oj[4], Y = oj[5], Z = oj[6], iz = oj[7];
                const float x = X * iz, y = Y * iz;
                const float j02 = -(j00 * x + j01 * y);
                const float j12 = -(j10 * x + j11 * y);
                const float qcx = T[0] * qj[0] + T[1] * qj[1] + T[2] * qj[2];
                const float qcy = T[3] * qj[0] + T[4] * qj[1] + T[5] * qj[2];
                const float qcz = T[6] * qj[0] + T[7] * qj[1] + T[8] * qj[2];
                const float v0 = j00 * qcx + j01 * qcy + j02 * qcz;
                const float v1 = j10 * qcx + j11 * qcy + j12 * qcz;
                const float g0 = j00 * v0 + j10 * v1;
                const float g1 = j01 * v0 + j11 * v1;
                const float g2 = j02 * v0 + j12 * v1;
                float *qc = qloc + (size_t)ci * 6u;
                qc[0] -= Y * g2 - Z * g1;
                qc[1] -= Z * g0 - X * g2;
                qc[2] -= X * g1 - Y * g0;
                qc[3] -= g0;
                qc[4] -= g1;
                qc[5] -= g2;
            }
        } else {
            // Pass 1 over point's observations: t_p = sum W_k^T * x_cam[ci]
            float tp[3] = {0.0f, 0.0f, 0.0f};
            for (uint32_t m = m0; m < m1; m++) {
                const uint32_t ci = j->obs_cam[m];
                if (ci < j->n_fixed) {
                    continue;
                }
                const float *T = j->poses + (size_t)ci * 12u;
                const float *xc = j->x_cam + (size_t)ci * 6u;
                const float *oj = j->obs_jac + (size_t)m * 8u;
                const float j00 = oj[0], j01 = oj[1], j10 = oj[2], j11 = oj[3];
                const float X = oj[4], Y = oj[5], Z = oj[6], iz = oj[7];
                const float x = X * iz, y = Y * iz;
                const float j02 = -(j00 * x + j01 * y);
                const float j12 = -(j10 * x + j11 * y);
                const float dpx = xc[1] * Z - xc[2] * Y + xc[3];
                const float dpy = xc[2] * X - xc[0] * Z + xc[4];
                const float dpz = xc[0] * Y - xc[1] * X + xc[5];
                const float u0 = j00 * dpx + j01 * dpy + j02 * dpz;
                const float u1 = j10 * dpx + j11 * dpy + j12 * dpz;
                const float qcx = j00 * u0 + j10 * u1;
                const float qcy = j01 * u0 + j11 * u1;
                const float qcz = j02 * u0 + j12 * u1;
                tp[0] += T[0] * qcx + T[3] * qcy + T[6] * qcz;
                tp[1] += T[1] * qcx + T[4] * qcy + T[7] * qcz;
                tp[2] += T[2] * qcx + T[5] * qcy + T[8] * qcz;
            }
            const float *vi = j->v_inv + (size_t)pt * 6u;
            if (j->mode == 1u) {
                float qj[3];
                sym3_mul_vec(vi, tp, qj);
                for (uint32_t m = m0; m < m1; m++) {
                    const uint32_t ci = j->obs_cam[m];
                    if (ci < j->n_fixed) {
                        continue;
                    }
                    const float *T = j->poses + (size_t)ci * 12u;
                    const float *oj = j->obs_jac + (size_t)m * 8u;
                    const float j00 = oj[0], j01 = oj[1], j10 = oj[2],
                                j11 = oj[3];
                    const float X = oj[4], Y = oj[5], Z = oj[6], iz = oj[7];
                    const float x = X * iz, y = Y * iz;
                    const float j02 = -(j00 * x + j01 * y);
                    const float j12 = -(j10 * x + j11 * y);
                    const float qcx = T[0] * qj[0] + T[1] * qj[1] + T[2] * qj[2];
                    const float qcy = T[3] * qj[0] + T[4] * qj[1] + T[5] * qj[2];
                    const float qcz = T[6] * qj[0] + T[7] * qj[1] + T[8] * qj[2];
                    const float v0 = j00 * qcx + j01 * qcy + j02 * qcz;
                    const float v1 = j10 * qcx + j11 * qcy + j12 * qcz;
                    const float g0 = j00 * v0 + j10 * v1;
                    const float g1 = j01 * v0 + j11 * v1;
                    const float g2 = j02 * v0 + j12 * v1;
                    float *qc = qloc + (size_t)ci * 6u;
                    qc[0] -= Y * g2 - Z * g1;
                    qc[1] -= Z * g0 - X * g2;
                    qc[2] -= X * g1 - Y * g0;
                    qc[3] -= g0;
                    qc[4] -= g1;
                    qc[5] -= g2;
                }
            } else {
                const float *gp = j->g_p + (size_t)pt * 3u;
                const float rhs[3] = {gp[0] - tp[0], gp[1] - tp[1],
                                      gp[2] - tp[2]};
                float dpj[3];
                sym3_mul_vec(vi, rhs, dpj);
                const float *vb = j->v_blk + (size_t)pt * 6u;
                const float d0 = j->lambda * fmaxf(vb[0], SLAM_DAMP_FLOOR);
                const float d1 = j->lambda * fmaxf(vb[3], SLAM_DAMP_FLOOR);
                const float d2 = j->lambda * fmaxf(vb[5], SLAM_DAMP_FLOOR);
                lpred += 0.5 * ((double)dpj[0] * (double)(gp[0] + d0 * dpj[0]) +
                                (double)dpj[1] * (double)(gp[1] + d1 * dpj[1]) +
                                (double)dpj[2] * (double)(gp[2] + d2 * dpj[2]));
                const float *pin = j->points + (size_t)pt * 3u;
                float *pout = j->pts_trial + (size_t)pt * 3u;
                pout[0] = pin[0] + dpj[0];
                pout[1] = pin[1] + dpj[1];
                pout[2] = pin[2] + dpj[2];
            }
        }
    }
    j->part_pred[tid] = lpred;
}

static bm_status ba_run_pt_op(uint32_t mode, uint32_t n_cams, uint32_t n_fixed,
                              uint32_t p_start, uint32_t p_end, float lambda,
                              const float *poses, const float *points,
                              const uint32_t *pt_off, const uint32_t *obs_cam,
                              const float *obs_jac, const float *v_blk,
                              float *v_inv, const float *g_p,
                              const float *x_cam, float *q_accum,
                              float *pts_trial, double *pred_out,
                              uint32_t threads)
{
    if (pred_out != NULL) {
        *pred_out = 0.0;
    }
    if (p_start >= p_end) {
        return BM_OK;
    }
    const uint32_t cnt = p_end - p_start;
    const uint32_t n_parts = resolve_threads(threads, cnt, 32u);
    int sc_slot = -1;
    float *q_parts = NULL;
    if (mode != 2u) {
        const size_t q_bytes =
            (size_t)n_parts * (size_t)n_cams * 6u * sizeof(float);
        q_parts = (float *)slam_scratch_borrow(q_bytes, &sc_slot);
        if (q_parts == NULL) {
            return BM_ERR_MEMORY;
        }
    }
    ba_pt_op_job job;
    memset(&job, 0, sizeof job);
    job.mode = mode;
    job.n_cams = n_cams;
    job.n_fixed = n_fixed;
    job.p_start = p_start;
    job.p_end = p_end;
    job.n_parts = n_parts;
    job.lambda = lambda;
    job.poses = poses;
    job.points = points;
    job.pt_off = pt_off;
    job.obs_cam = obs_cam;
    job.obs_jac = obs_jac;
    job.v_blk = v_blk;
    job.v_inv = v_inv;
    job.g_p = g_p;
    job.x_cam = x_cam;
    job.q_parts = q_parts;
    job.pts_trial = pts_trial;
    if (n_parts <= 1u) {
        ba_pt_op_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ba_pt_op_worker, &job, n_parts);
    }
    if (mode != 2u) {
        const size_t n6 = (size_t)n_cams * 6u;
        for (uint32_t t = 0u; t < n_parts; t++) {
            const float *qt = q_parts + (size_t)t * n6;
            for (size_t i = 0u; i < n6; i++) {
                q_accum[i] += qt[i];
            }
        }
        slam_scratch_release(sc_slot, q_parts);
    } else if (pred_out != NULL) {
        double tp = 0.0;
        for (uint32_t t = 0u; t < n_parts; t++) {
            tp += job.part_pred[t];
        }
        *pred_out = tp;
    }
    return BM_OK;
}

typedef struct ba_cost_job {
    uint32_t p_start;
    uint32_t p_end;
    uint32_t n_parts;
    bm_slam_intrinsics intr;
    bm_slam_loss loss;
    float hdelta;
    float min_depth;
    const float *poses;
    const float *points;
    const uint32_t *pt_off;
    const uint32_t *obs_cam;
    const float *obs_uv;
    double part_cost[BM_SLAM_MAX_THREADS];
    int err;
} ba_cost_job;

static void ba_cost_worker(void *ctx, uint32_t tid)
{
    ba_cost_job *j = (ba_cost_job *)ctx;
    const uint32_t total = j->p_end - j->p_start;
    const uint32_t p0 =
        j->p_start + (uint32_t)(((uint64_t)total * tid) / j->n_parts);
    const uint32_t p1 =
        j->p_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / j->n_parts);
    const float fx = j->intr.fx, fy = j->intr.fy;
    const float cx = j->intr.cx, cy = j->intr.cy;
    const float k1d = j->intr.k1, k2d = j->intr.k2;
    const float p1d = j->intr.p1, p2d = j->intr.p2;
    const float md = j->min_depth;
    const bm_slam_loss loss = j->loss;
    const float hdelta = j->hdelta;
    double lcost = 0.0;
    for (uint32_t pt = p0; pt < p1; pt++) {
        if (__atomic_load_n(&j->err, __ATOMIC_RELAXED) != 0) {
            return;
        }
        const float *P = j->points + (size_t)pt * 3u;
        const float px = P[0], py = P[1], pz = P[2];
        const uint32_t m0 = j->pt_off[pt];
        const uint32_t m1 = j->pt_off[pt + 1u];
        for (uint32_t m = m0; m < m1; m++) {
            const uint32_t ci = j->obs_cam[m];
            const float *T = j->poses + (size_t)ci * 12u;
            const float X = T[0] * px + T[1] * py + T[2] * pz + T[9];
            const float Y = T[3] * px + T[4] * py + T[5] * pz + T[10];
            const float Z = T[6] * px + T[7] * py + T[8] * pz + T[11];
            if (!isfinite(X) || !isfinite(Y) || !isfinite(Z)) {
                imu_record_err(&j->err, 1);
                return;
            }
            if (Z < md) {
                imu_record_err(&j->err, 2);
                return;
            }
            const float inv_z = 1.0f / Z;
            const float x = X * inv_z;
            const float y = Y * inv_z;
            const float r2 = x * x + y * y;
            const float rad = 1.0f + r2 * (k1d + k2d * r2);
            const float xd =
                x * rad + 2.0f * p1d * x * y + p2d * (r2 + 2.0f * x * x);
            const float yd =
                y * rad + p1d * (r2 + 2.0f * y * y) + 2.0f * p2d * x * y;
            const float eu = fx * xd + cx - j->obs_uv[2u * (size_t)m + 0u];
            const float ev = fy * yd + cy - j->obs_uv[2u * (size_t)m + 1u];
            const float s = eu * eu + ev * ev;
            if (!isfinite(s)) {
                imu_record_err(&j->err, 1);
                return;
            }
            float rho = 0.0f, w = 1.0f;
            eval_robust_loss(loss, hdelta, s, &rho, &w);
            lcost += 0.5 * (double)rho;
        }
    }
    j->part_cost[tid] = lcost;
}

static bm_status ba_eval_cost_pts_impl(
    const bm_slam_ba_desc *desc, const float *poses, const float *points,
    const uint32_t *pt_off, const uint32_t *obs_cam, const float *obs_uv,
    uint32_t p_start, uint32_t p_end, double *cost_out, uint32_t threads)
{
    *cost_out = 0.0;
    if (p_start >= p_end) {
        return BM_OK;
    }
    const uint32_t cnt = p_end - p_start;
    const uint32_t n_parts = resolve_threads(threads, cnt, 64u);
    const float md =
        desc->min_depth > 0.0f ? desc->min_depth : SLAM_DEFAULT_MIN_DEPTH;
    ba_cost_job job;
    memset(&job, 0, sizeof job);
    job.p_start = p_start;
    job.p_end = p_end;
    job.n_parts = n_parts;
    job.intr = desc->intr;
    job.loss = desc->loss;
    job.hdelta = desc->huber_delta;
    job.min_depth = md;
    job.poses = poses;
    job.points = points;
    job.pt_off = pt_off;
    job.obs_cam = obs_cam;
    job.obs_uv = obs_uv;
    if (n_parts <= 1u) {
        ba_cost_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ba_cost_worker, &job, n_parts);
    }
    const int err = __atomic_load_n(&job.err, __ATOMIC_RELAXED);
    if (err != 0) {
        return err == 1 ? BM_ERR_NONFINITE : BM_ERR_RANGE;
    }
    double tc = 0.0;
    for (uint32_t t = 0u; t < n_parts; t++) {
        tc += job.part_cost[t];
    }
    *cost_out = tc;
    return BM_OK;
}

// Hidden CPU point-partition helpers exported to src/gpu_slam.m for HETERO BA.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_ba_lin_pts_f32(
    const bm_slam_ba_desc *desc, const float *poses, const float *points,
    const uint32_t *pt_off, const uint32_t *obs_cam, const float *obs_uv,
    uint32_t p_start, uint32_t p_end, float *obs_jac, float *u_blk, float *g_c,
    float *v_blk, float *g_p, double *cost_out, uint32_t threads)
{
    return ba_linearize_pts_impl(desc, poses, points, pt_off, obs_cam, obs_uv,
                                 p_start, p_end, obs_jac, u_blk, g_c, v_blk,
                                 g_p, cost_out, threads);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_ba_pt_op_f32(
    uint32_t mode, uint32_t n_cams, uint32_t n_fixed, uint32_t p_start,
    uint32_t p_end, float lambda, const float *poses, const float *points,
    const uint32_t *pt_off, const uint32_t *obs_cam, const float *obs_jac,
    const float *v_blk, float *v_inv, const float *g_p, const float *x_cam,
    float *q_accum, float *pts_trial, double *pred_out, uint32_t threads)
{
    return ba_run_pt_op(mode, n_cams, n_fixed, p_start, p_end, lambda, poses,
                        points, pt_off, obs_cam, obs_jac, v_blk, v_inv, g_p,
                        x_cam, q_accum, pts_trial, pred_out, threads);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_ba_cost_pts_f32(
    const bm_slam_ba_desc *desc, const float *poses, const float *points,
    const uint32_t *pt_off, const uint32_t *obs_cam, const float *obs_uv,
    uint32_t p_start, uint32_t p_end, double *cost_out, uint32_t threads)
{
    return ba_eval_cost_pts_impl(desc, poses, points, pt_off, obs_cam, obs_uv,
                                 p_start, p_end, cost_out, threads);
}

bm_status bm_cpu_slam_ba_schur_matvec_f32(
    const bm_slam_ba_desc *desc, const float *poses, const float *points,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    float lambda, const float *x_cam, float *y_cam_out,
    const bm_slam_params *params)
{
    bm_status st = bm_slam_ba_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_slam_params_check(params, BM_SLAM_BA_FIXED_ITERS);
    if (st != BM_OK) {
        return st;
    }
    if (!isfinite(lambda)) {
        return BM_ERR_NONFINITE;
    }
    if (lambda <= 0.0f || lambda > 1e15f || lambda < 1e-15f) {
        return BM_ERR_RANGE;
    }
    if (poses == NULL || points == NULL || obs_cam == NULL || obs_pt == NULL ||
        obs_uv == NULL || x_cam == NULL || y_cam_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t nc = desc->n_cams;
    const uint32_t np = desc->n_pts;
    const uint32_t no = desc->n_obs;
    const host_range outs[1] = {{y_cam_out, (size_t)nc * 6u * sizeof(float)}};
    const host_range ins[6] = {
        {poses, (size_t)nc * 12u * sizeof(float)},
        {points, (size_t)np * 3u * sizeof(float)},
        {obs_cam, (size_t)no * sizeof(uint32_t)},
        {obs_pt, (size_t)no * sizeof(uint32_t)},
        {obs_uv, (size_t)no * 2u * sizeof(float)},
        {x_cam, (size_t)nc * 6u * sizeof(float)},
    };
    if (check_host_overlaps(outs, 1u, ins, 6u)) {
        return BM_ERR_ARG;
    }
    for (size_t i = 0u; i < (size_t)nc * 6u; i++) {
        if (!isfinite(x_cam[i])) {
            return BM_ERR_NONFINITE;
        }
    }

    ba_pt_csr csr;
    st = ba_pt_csr_build(nc, np, no, obs_cam, obs_pt, obs_uv, &csr);
    if (st != BM_OK) {
        return st;
    }
    float *obs_jac = (float *)malloc((size_t)no * 8u * sizeof(float));
    float *u_blk = (float *)malloc((size_t)nc * 21u * sizeof(float));
    float *g_c = (float *)malloc((size_t)nc * 6u * sizeof(float));
    float *v_blk = (float *)malloc((size_t)np * 6u * sizeof(float));
    float *v_inv = (float *)malloc((size_t)np * 6u * sizeof(float));
    float *g_p = (float *)malloc((size_t)np * 3u * sizeof(float));
    if (obs_jac == NULL || u_blk == NULL || g_c == NULL || v_blk == NULL ||
        v_inv == NULL || g_p == NULL) {
        free(obs_jac); free(u_blk); free(g_c);
        free(v_blk); free(v_inv); free(g_p);
        ba_pt_csr_free(&csr);
        return BM_ERR_MEMORY;
    }
    const uint32_t threads = params != NULL ? params->threads : 0u;
    double cost = 0.0;
    st = ba_linearize_pts_impl(desc, poses, points, csr.pt_off, csr.obs_cam,
                               csr.obs_uv, 0u, np, obs_jac, u_blk, g_c, v_blk,
                               g_p, &cost, threads);
    if (st == BM_OK) {
        for (uint32_t p = 0u; p < np; p++) {
            const float *vb = v_blk + (size_t)p * 6u;
            float vd[6] = {vb[0], vb[1], vb[2], vb[3], vb[4], vb[5]};
            vd[0] += lambda * fmaxf(vb[0], SLAM_DAMP_FLOOR);
            vd[3] += lambda * fmaxf(vb[3], SLAM_DAMP_FLOOR);
            vd[5] += lambda * fmaxf(vb[5], SLAM_DAMP_FLOOR);
            chol3_inv_sym(vd, v_inv + (size_t)p * 6u);
        }
        for (uint32_t c = 0u; c < nc; c++) {
            float *yc = y_cam_out + (size_t)c * 6u;
            if (c < desc->n_fixed_cams) {
                memset(yc, 0, 6u * sizeof(float));
                continue;
            }
            const float *ub = u_blk + (size_t)c * 21u;
            float ud[21];
            memcpy(ud, ub, 21u * sizeof(float));
            static const int kDiag6[6] = {0, 6, 11, 15, 18, 20};
            for (int d = 0; d < 6; d++) {
                const int di = kDiag6[d];
                ud[di] += lambda * fmaxf(ub[di], SLAM_DAMP_FLOOR);
            }
            sym6_mul_vec(ud, x_cam + (size_t)c * 6u, yc);
        }
        st = ba_run_pt_op(1u, nc, desc->n_fixed_cams, 0u, np, lambda, poses,
                          points, csr.pt_off, csr.obs_cam, obs_jac, v_blk,
                          v_inv, g_p, x_cam, y_cam_out, NULL, NULL, threads);
    }
    free(obs_jac); free(u_blk); free(g_c);
    free(v_blk); free(v_inv); free(g_p);
    ba_pt_csr_free(&csr);
    return st;
}

bm_status bm_cpu_slam_ba_lm_f32(
    const bm_slam_ba_desc *desc, const float *poses_in, const float *points_in,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    float *poses_out, float *points_out, const bm_slam_params *params,
    bm_slam_ba_info *info)
{
    bm_status st = bm_slam_ba_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_slam_params_check(params, BM_SLAM_BA_FIXED_ITERS);
    if (st != BM_OK) {
        return st;
    }
    if (poses_in == NULL || points_in == NULL || obs_cam == NULL ||
        obs_pt == NULL || obs_uv == NULL || poses_out == NULL ||
        points_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t nc = desc->n_cams;
    const uint32_t np = desc->n_pts;
    const uint32_t no = desc->n_obs;
    const uint32_t nf = desc->n_fixed_cams;
    const host_range outs[2] = {
        {poses_out, (size_t)nc * 12u * sizeof(float)},
        {points_out, (size_t)np * 3u * sizeof(float)},
    };
    const host_range ins[5] = {
        {poses_in, (size_t)nc * 12u * sizeof(float)},
        {points_in, (size_t)np * 3u * sizeof(float)},
        {obs_cam, (size_t)no * sizeof(uint32_t)},
        {obs_pt, (size_t)no * sizeof(uint32_t)},
        {obs_uv, (size_t)no * 2u * sizeof(float)},
    };
    if (check_host_overlaps(outs, 2u, ins, 5u)) {
        return BM_ERR_ARG;
    }
    for (size_t i = 0u; i < (size_t)nc * 12u; i++) {
        if (!isfinite(poses_in[i])) {
            return BM_ERR_NONFINITE;
        }
    }

    ba_pt_csr csr;
    st = ba_pt_csr_build(nc, np, no, obs_cam, obs_pt, obs_uv, &csr);
    if (st != BM_OK) {
        return st;
    }

    const size_t n6 = (size_t)nc * 6u;
    float *obs_jac = (float *)malloc((size_t)no * 8u * sizeof(float));
    float *u_blk = (float *)malloc((size_t)nc * 21u * sizeof(float));
    float *ud_blk = (float *)malloc((size_t)nc * 21u * sizeof(float));
    float *m_inv = (float *)malloc((size_t)nc * 21u * sizeof(float));
    float *g_c = (float *)malloc(n6 * sizeof(float));
    float *b_s = (float *)malloc(n6 * sizeof(float));
    float *dc = (float *)malloc(n6 * sizeof(float));
    float *r_v = (float *)malloc(n6 * sizeof(float));
    float *z_v = (float *)malloc(n6 * sizeof(float));
    float *p_v = (float *)malloc(n6 * sizeof(float));
    float *q_v = (float *)malloc(n6 * sizeof(float));
    float *v_blk = (float *)malloc((size_t)np * 6u * sizeof(float));
    float *v_inv = (float *)malloc((size_t)np * 6u * sizeof(float));
    float *g_p = (float *)malloc((size_t)np * 3u * sizeof(float));
    float *poses_tr = (float *)malloc((size_t)nc * 12u * sizeof(float));
    float *pts_tr = (float *)malloc((size_t)np * 3u * sizeof(float));
    if (obs_jac == NULL || u_blk == NULL || ud_blk == NULL || m_inv == NULL ||
        g_c == NULL || b_s == NULL || dc == NULL || r_v == NULL ||
        z_v == NULL || p_v == NULL || q_v == NULL || v_blk == NULL ||
        v_inv == NULL || g_p == NULL || poses_tr == NULL || pts_tr == NULL) {
        free(obs_jac); free(u_blk); free(ud_blk); free(m_inv);
        free(g_c); free(b_s); free(dc); free(r_v); free(z_v);
        free(p_v); free(q_v); free(v_blk); free(v_inv); free(g_p);
        free(poses_tr); free(pts_tr);
        ba_pt_csr_free(&csr);
        return BM_ERR_MEMORY;
    }

    memcpy(poses_out, poses_in, (size_t)nc * 12u * sizeof(float));
    memcpy(points_out, points_in, (size_t)np * 3u * sizeof(float));

    const uint32_t max_lm =
        desc->max_lm_iters > 0u ? desc->max_lm_iters : SLAM_DEFAULT_BA_LM_ITERS;
    const uint32_t max_pcg = desc->max_pcg_iters > 0u
                                 ? desc->max_pcg_iters
                                 : SLAM_DEFAULT_BA_PCG_ITERS;
    float lambda =
        desc->lambda_init > 0.0f ? desc->lambda_init : SLAM_DEFAULT_LAMBDA_INIT;
    const float lmin =
        desc->lambda_min > 0.0f ? desc->lambda_min : SLAM_DEFAULT_LAMBDA_MIN;
    const float lmax =
        desc->lambda_max > 0.0f ? desc->lambda_max : SLAM_DEFAULT_LAMBDA_MAX;
    const double pcg_rtol = desc->pcg_rtol > 0.0f
                                ? (double)desc->pcg_rtol
                                : (double)SLAM_DEFAULT_BA_PCG_RTOL;
    const double cost_rtol = desc->cost_rtol > 0.0f
                                 ? (double)desc->cost_rtol
                                 : (double)SLAM_DEFAULT_BA_COST_RTOL;
    const double grad_tol = desc->grad_tol > 0.0f
                                ? (double)desc->grad_tol
                                : (double)SLAM_DEFAULT_GRAD_TOL;
    const int fixed_iters =
        (((desc->flags | (params != NULL ? params->flags : 0u)) &
          BM_SLAM_BA_FIXED_ITERS) != 0u);
    const uint32_t threads = params != NULL ? params->threads : 0u;
    float nu = 2.0f;

    double cost_cur = 0.0, cost_init = 0.0;
    uint32_t lm_iters = 0u, lm_acc = 0u, pcg_tot = 0u;
    int converged = 0;
    int need_lin = 1;
    static const int kDiag6[6] = {0, 6, 11, 15, 18, 20};

    for (uint32_t it = 0u; it < max_lm; it++) {
        if (need_lin) {
            st = ba_linearize_pts_impl(desc, poses_out, points_out, csr.pt_off,
                                       csr.obs_cam, csr.obs_uv, 0u, np, obs_jac,
                                       u_blk, g_c, v_blk, g_p, &cost_cur,
                                       threads);
            if (st != BM_OK) {
                break;
            }
            if (it == 0u) {
                cost_init = cost_cur;
            }
            need_lin = 0;
            if (!fixed_iters) {
                double ginf = 0.0;
                for (size_t i = (size_t)nf * 6u; i < n6; i++) {
                    double a = fabs((double)g_c[i]);
                    if (a > ginf) ginf = a;
                }
                for (size_t i = 0u; i < (size_t)np * 3u; i++) {
                    double a = fabs((double)g_p[i]);
                    if (a > ginf) ginf = a;
                }
                if (ginf <= grad_tol) {
                    converged = 1;
                    break;
                }
            }
        }
        lm_iters++;

        // Build damped camera blocks U_d, preconditioner U_d^{-1}, and b_s.
        for (uint32_t c = 0u; c < nc; c++) {
            float *ud = ud_blk + (size_t)c * 21u;
            float *mi = m_inv + (size_t)c * 21u;
            if (c < nf) {
                memset(ud, 0, 21u * sizeof(float));
                memset(mi, 0, 21u * sizeof(float));
                memset(b_s + (size_t)c * 6u, 0, 6u * sizeof(float));
                continue;
            }
            const float *ub = u_blk + (size_t)c * 21u;
            memcpy(ud, ub, 21u * sizeof(float));
            for (int d = 0; d < 6; d++) {
                const int di = kDiag6[d];
                ud[di] += lambda * fmaxf(ub[di], SLAM_DAMP_FLOOR);
            }
            chol6_inv_sym(ud, mi);
            memcpy(b_s + (size_t)c * 6u, g_c + (size_t)c * 6u,
                   6u * sizeof(float));
        }

        st = ba_run_pt_op(0u, nc, nf, 0u, np, lambda, poses_out, points_out,
                          csr.pt_off, csr.obs_cam, obs_jac, v_blk, v_inv, g_p,
                          NULL, b_s, NULL, NULL, threads);
        if (st != BM_OK) {
            break;
        }

        // Matrix-Free Block-Jacobi PCG for S_d * dc = b_s.
        memset(dc, 0, n6 * sizeof(float));
        memcpy(r_v, b_s, n6 * sizeof(float));
        double b_norm2 = 0.0, rz = 0.0;
        for (uint32_t c = 0u; c < nc; c++) {
            if (c < nf) {
                memset(z_v + (size_t)c * 6u, 0, 6u * sizeof(float));
                memset(p_v + (size_t)c * 6u, 0, 6u * sizeof(float));
                continue;
            }
            const float *rc = r_v + (size_t)c * 6u;
            float *zc = z_v + (size_t)c * 6u;
            sym6_mul_vec(m_inv + (size_t)c * 21u, rc, zc);
            memcpy(p_v + (size_t)c * 6u, zc, 6u * sizeof(float));
            for (int d = 0; d < 6; d++) {
                b_norm2 += (double)rc[d] * (double)rc[d];
                rz += (double)rc[d] * (double)zc[d];
            }
        }
        const double tol2 = pcg_rtol * pcg_rtol * b_norm2;
        if (b_norm2 > 0.0 && isfinite(rz) && rz > 0.0) {
            for (uint32_t pit = 0u; pit < max_pcg; pit++) {
                pcg_tot++;
                for (uint32_t c = 0u; c < nc; c++) {
                    float *qc = q_v + (size_t)c * 6u;
                    if (c < nf) {
                        memset(qc, 0, 6u * sizeof(float));
                    } else {
                        sym6_mul_vec(ud_blk + (size_t)c * 21u,
                                     p_v + (size_t)c * 6u, qc);
                    }
                }
                st = ba_run_pt_op(1u, nc, nf, 0u, np, lambda, poses_out,
                                  points_out, csr.pt_off, csr.obs_cam, obs_jac,
                                  v_blk, v_inv, g_p, p_v, q_v, NULL, NULL,
                                  threads);
                if (st != BM_OK) {
                    break;
                }
                double pq = 0.0;
                for (size_t i = (size_t)nf * 6u; i < n6; i++) {
                    pq += (double)p_v[i] * (double)q_v[i];
                }
                if (!isfinite(pq) || pq <= 0.0) {
                    break;
                }
                const float alpha = (float)(rz / pq);
                if (!isfinite(alpha)) {
                    break;
                }
                double r_norm2 = 0.0, rz_new = 0.0;
                for (uint32_t c = nf; c < nc; c++) {
                    float *dcc = dc + (size_t)c * 6u;
                    float *rc = r_v + (size_t)c * 6u;
                    const float *pc = p_v + (size_t)c * 6u;
                    const float *qc = q_v + (size_t)c * 6u;
                    for (int d = 0; d < 6; d++) {
                        dcc[d] += alpha * pc[d];
                        rc[d] -= alpha * qc[d];
                        r_norm2 += (double)rc[d] * (double)rc[d];
                    }
                    float *zc = z_v + (size_t)c * 6u;
                    sym6_mul_vec(m_inv + (size_t)c * 21u, rc, zc);
                    for (int d = 0; d < 6; d++) {
                        rz_new += (double)rc[d] * (double)zc[d];
                    }
                }
                if (!isfinite(r_norm2) || r_norm2 <= tol2 ||
                    !isfinite(rz_new) || rz_new <= 0.0) {
                    break;
                }
                const float beta = (float)(rz_new / rz);
                for (size_t i = (size_t)nf * 6u; i < n6; i++) {
                    p_v[i] = z_v[i] + beta * p_v[i];
                }
                rz = rz_new;
            }
        }
        if (st != BM_OK) {
            break;
        }

        // Back-substitute delta_p = V_d^{-1} (g_p - W^T dc) and update trial state.
        double pred_p = 0.0;
        st = ba_run_pt_op(2u, nc, nf, 0u, np, lambda, poses_out, points_out,
                          csr.pt_off, csr.obs_cam, obs_jac, v_blk, v_inv, g_p,
                          dc, NULL, pts_tr, &pred_p, threads);
        if (st != BM_OK) {
            break;
        }
        double pred_c = 0.0;
        for (uint32_t c = 0u; c < nc; c++) {
            float *pt = poses_tr + (size_t)c * 12u;
            const float *po = poses_out + (size_t)c * 12u;
            if (c < nf) {
                memcpy(pt, po, 12u * sizeof(float));
                continue;
            }
            const float *dcc = dc + (size_t)c * 6u;
            const float *gc = g_c + (size_t)c * 6u;
            const float *rc = r_v + (size_t)c * 6u;
            const float *ub = u_blk + (size_t)c * 21u;
            for (int d = 0; d < 6; d++) {
                const float da = lambda * fmaxf(ub[kDiag6[d]], SLAM_DAMP_FLOOR);
                pred_c += 0.5 * (double)dcc[d] *
                          (double)(gc[d] + da * dcc[d] + rc[d]);
            }
            float dT[12];
            bm_slam_se3_exp_f32(dcc, dT);
            bm_slam_se3_compose_f32(dT, po, pt);
        }
        const double pred_red = pred_c + pred_p;

        double cost_trial = 0.0;
        bm_status cst = ba_eval_cost_pts_impl(
            desc, poses_tr, pts_tr, csr.pt_off, csr.obs_cam, csr.obs_uv, 0u, np,
            &cost_trial, threads);
        int accept = 0;
        double rho_lm = -1.0;
        if (cst == BM_OK && isfinite(cost_trial) && pred_red > 0.0 &&
            cost_trial <= cost_cur) {
            rho_lm = (cost_cur - cost_trial) / pred_red;
            if (rho_lm > 0.0) {
                accept = 1;
            }
        }
        if (accept) {
            const double rel_dec =
                (cost_cur - cost_trial) / (cost_cur + 1e-12);
            memcpy(poses_out, poses_tr, (size_t)nc * 12u * sizeof(float));
            memcpy(points_out, pts_tr, (size_t)np * 3u * sizeof(float));
            cost_cur = cost_trial;
            lm_acc++;
            need_lin = 1;
            const double t = 2.0 * rho_lm - 1.0;
            const double fac = fmax(1.0 / 3.0, 1.0 - t * t * t);
            lambda = fmaxf(lmin, (float)((double)lambda * fac));
            nu = 2.0f;
            if (!fixed_iters && rel_dec <= cost_rtol) {
                converged = 1;
                break;
            }
        } else {
            const double next_l = (double)lambda * (double)nu;
            nu = fminf(nu * 2.0f, 1e6f);
            if (next_l > (double)lmax) {
                lambda = lmax;
                if (!fixed_iters) {
                    break;
                }
            } else {
                lambda = (float)next_l;
            }
        }
    }

    if (st == BM_OK && info != NULL) {
        info->cost_init = cost_init;
        info->cost_final = cost_cur;
        info->final_lambda = (double)lambda;
        info->lm_iters = lm_iters;
        info->lm_accepted = lm_acc;
        info->pcg_iters = pcg_tot;
        info->converged = converged;
        info->gpu_ns = 0.0;
    }

    free(obs_jac); free(u_blk); free(ud_blk); free(m_inv);
    free(g_c); free(b_s); free(dc); free(r_v); free(z_v);
    free(p_v); free(q_v); free(v_blk); free(v_inv); free(g_p);
    free(poses_tr); free(pts_tr);
    ba_pt_csr_free(&csr);
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched SE(3) Pose-Graph Optimization (CPU 10-Core)
// ---------------------------------------------------------------------------

typedef struct pgo_csr {
    uint32_t n_poses;
    uint32_t n_edges;
    uint32_t *off;      // [n_poses + 1]
    uint32_t *adj_edge; // [2 * n_edges] bit 0 = dir (0: i->j H_ij, 1: j->i H_ij^T), >>1 = edge idx
    uint32_t *adj_nbr;  // [2 * n_edges] neighbor pose index
} pgo_csr;

static void pgo_csr_free(pgo_csr *csr)
{
    free(csr->off);
    free(csr->adj_edge);
    free(csr->adj_nbr);
    memset(csr, 0, sizeof *csr);
}

static bm_status pgo_csr_build(uint32_t n_poses, uint32_t n_edges,
                               const uint32_t *edge_i, const uint32_t *edge_j,
                               pgo_csr *out)
{
    memset(out, 0, sizeof *out);
    uint32_t *off = (uint32_t *)calloc((size_t)n_poses + 1u, sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc((size_t)n_poses * sizeof(uint32_t));
    uint32_t *ae = (uint32_t *)malloc((size_t)n_edges * 2u * sizeof(uint32_t));
    uint32_t *an = (uint32_t *)malloc((size_t)n_edges * 2u * sizeof(uint32_t));
    if (off == NULL || cur == NULL || ae == NULL || an == NULL) {
        free(off); free(cur); free(ae); free(an);
        return BM_ERR_MEMORY;
    }
    for (uint32_t e = 0u; e < n_edges; e++) {
        const uint32_t u = edge_i[e];
        const uint32_t v = edge_j[e];
        if (u >= n_poses || v >= n_poses) {
            free(off); free(cur); free(ae); free(an);
            return BM_ERR_RANGE;
        }
        off[u + 1u]++;
        off[v + 1u]++;
    }
    for (uint32_t p = 0u; p < n_poses; p++) {
        off[p + 1u] += off[p];
        cur[p] = off[p];
    }
    for (uint32_t e = 0u; e < n_edges; e++) {
        const uint32_t u = edge_i[e];
        const uint32_t v = edge_j[e];
        const uint32_t pu = cur[u]++;
        ae[pu] = (e << 1u) | 0u;
        an[pu] = v;
        const uint32_t pv = cur[v]++;
        ae[pv] = (e << 1u) | 1u;
        an[pv] = u;
    }
    free(cur);
    out->n_poses = n_poses;
    out->n_edges = n_edges;
    out->off = off;
    out->adj_edge = ae;
    out->adj_nbr = an;
    return BM_OK;
}

static inline void unpack_sym6(const float *packed, float full[36])
{
    if (packed == NULL) {
        memset(full, 0, 36u * sizeof(float));
        for (int i = 0; i < 6; i++) {
            full[i * 6 + i] = 1.0f;
        }
        return;
    }
    int idx = 0;
    for (int r = 0; r < 6; r++) {
        for (int c = r; c < 6; c++) {
            const float val = packed[idx++];
            full[r * 6 + c] = val;
            full[c * 6 + r] = val;
        }
    }
}

static inline void se3_adjoint(const float t_mat[12], float ad[36])
{
    float tx[9], txr[9];
    skew3(t_mat + 9, tx);
    mat3_mul(tx, t_mat, txr);
    memset(ad, 0, 36u * sizeof(float));
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            ad[r * 6 + c] = t_mat[r * 3 + c];
            ad[(r + 3) * 6 + c] = txr[r * 3 + c];
            ad[(r + 3) * 6 + (c + 3)] = t_mat[r * 3 + c];
        }
    }
}

static inline void mat6_mul(const float a[36], const float b[36], float out[36])
{
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c < 6; c++) {
            float s = 0.0f;
            for (int k = 0; k < 6; k++) {
                s += a[r * 6 + k] * b[k * 6 + c];
            }
            out[r * 6 + c] = s;
        }
    }
}

static inline void mat6_at_b(const float a[36], const float b[36], float out[36])
{
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c < 6; c++) {
            float s = 0.0f;
            for (int k = 0; k < 6; k++) {
                s += a[k * 6 + r] * b[k * 6 + c];
            }
            out[r * 6 + c] = s;
        }
    }
}

typedef struct pgo_edge_job {
    uint32_t n_edges;
    uint32_t n_fixed;
    uint32_t n_parts;
    bm_slam_loss loss;
    float hdelta;
    const float *poses;
    const uint32_t *edge_i;
    const uint32_t *edge_j;
    const float *edge_meas;
    const float *edge_info;
    float *h_ii_e; // [n_edges * 21]
    float *h_jj_e; // [n_edges * 21]
    float *h_ij_e; // [n_edges * 36]
    float *g_i_e;  // [n_edges * 6]
    float *g_j_e;  // [n_edges * 6]
    int cost_only;
    double part_cost[BM_SLAM_MAX_THREADS];
    int err;
} pgo_edge_job;

static void pgo_edge_worker(void *ctx, uint32_t tid)
{
    pgo_edge_job *j = (pgo_edge_job *)ctx;
    const uint32_t e0 =
        (uint32_t)(((uint64_t)j->n_edges * tid) / j->n_parts);
    const uint32_t e1 =
        (uint32_t)(((uint64_t)j->n_edges * (tid + 1u)) / j->n_parts);
    double lcost = 0.0;

    for (uint32_t e = e0; e < e1; e++) {
        if (__atomic_load_n(&j->err, __ATOMIC_RELAXED) != 0) {
            return;
        }
        const uint32_t u = j->edge_i[e];
        const uint32_t v = j->edge_j[e];
        const float *tu = j->poses + (size_t)u * 12u;
        const float *tv = j->poses + (size_t)v * 12u;
        const float *zm = j->edge_meas + (size_t)e * 12u;

        float tu_inv[12], t_rel[12], zm_inv[12], err_t[12], e_vec[6];
        bm_slam_se3_inverse_f32(tu, tu_inv);
        bm_slam_se3_compose_f32(tu_inv, tv, t_rel);
        bm_slam_se3_inverse_f32(zm, zm_inv);
        bm_slam_se3_compose_f32(zm_inv, t_rel, err_t);
        bm_slam_se3_log_f32(err_t, e_vec);
        for (int d = 0; d < 6; d++) {
            if (!isfinite(e_vec[d])) {
                imu_record_err(&j->err, 1);
                return;
            }
        }

        float om[36], om_e[6];
        unpack_sym6(j->edge_info != NULL ? j->edge_info + (size_t)e * 21u : NULL,
                    om);
        float s = 0.0f;
        for (int r = 0; r < 6; r++) {
            float sum = 0.0f;
            for (int c = 0; c < 6; c++) {
                sum += om[r * 6 + c] * e_vec[c];
            }
            om_e[r] = sum;
            s += e_vec[r] * sum;
        }
        if (!isfinite(s)) {
            imu_record_err(&j->err, 1);
            return;
        }
        if (s < 0.0f) {
            s = 0.0f;
        }
        float rho = 0.0f, w = 1.0f;
        eval_robust_loss(j->loss, j->hdelta, s, &rho, &w);
        lcost += 0.5 * (double)rho;

        if (j->cost_only) {
            continue;
        }

        const float w2 = w * w;
        for (int k = 0; k < 36; k++) {
            om[k] *= w2;
        }
        for (int d = 0; d < 6; d++) {
            om_e[d] *= w2;
        }

        // J_j = J_r^{-1}(e), J_i = -J_j * Ad(T_j^{-1} T_i) = -J_j * Ad(t_rel^{-1})
        float j_j[36], t_ji[12], ad_ji[36], j_i[36];
        bm_slam_se3_jr_inv_f32(e_vec, j_j);
        bm_slam_se3_inverse_f32(t_rel, t_ji);
        se3_adjoint(t_ji, ad_ji);
        mat6_mul(j_j, ad_ji, j_i);
        for (int k = 0; k < 36; k++) {
            j_i[k] = -j_i[k];
        }
        if (u == v) {
            // Self-edge: d(T_u^{-1} T_u)/d(delta_u) = 0 identically.
            memset(j->h_ii_e + (size_t)e * 21u, 0, 21u * sizeof(float));
            memset(j->h_jj_e + (size_t)e * 21u, 0, 21u * sizeof(float));
            memset(j->h_ij_e + (size_t)e * 36u, 0, 36u * sizeof(float));
            memset(j->g_i_e + (size_t)e * 6u, 0, 6u * sizeof(float));
            memset(j->g_j_e + (size_t)e * 6u, 0, 6u * sizeof(float));
            continue;
        }

        float om_ji[36], om_jj[36], hii[36], hjj[36], hij[36];
        mat6_mul(om, j_i, om_ji);
        mat6_mul(om, j_j, om_jj);
        mat6_at_b(j_i, om_ji, hii);
        mat6_at_b(j_j, om_jj, hjj);
        mat6_at_b(j_i, om_jj, hij);

        float *hii_o = j->h_ii_e + (size_t)e * 21u;
        float *hjj_o = j->h_jj_e + (size_t)e * 21u;
        int idx = 0;
        for (int r = 0; r < 6; r++) {
            for (int c = r; c < 6; c++) {
                hii_o[idx] = 0.5f * (hii[r * 6 + c] + hii[c * 6 + r]);
                hjj_o[idx] = 0.5f * (hjj[r * 6 + c] + hjj[c * 6 + r]);
                idx++;
            }
        }
        memcpy(j->h_ij_e + (size_t)e * 36u, hij, 36u * sizeof(float));

        float *gi_o = j->g_i_e + (size_t)e * 6u;
        float *gj_o = j->g_j_e + (size_t)e * 6u;
        for (int r = 0; r < 6; r++) {
            float si = 0.0f, sj = 0.0f;
            for (int k = 0; k < 6; k++) {
                si += j_i[k * 6 + r] * om_e[k];
                sj += j_j[k * 6 + r] * om_e[k];
            }
            gi_o[r] = -si;
            gj_o[r] = -sj;
        }
    }
    j->part_cost[tid] = lcost;
}

typedef struct pgo_node_job {
    uint32_t mode; // 0=assemble diag+grad, 1=damp+inv, 2=spmv H_d*p
    uint32_t n_poses;
    uint32_t n_fixed;
    uint32_t n_parts;
    float lambda;
    const uint32_t *off;
    const uint32_t *adj_edge;
    const uint32_t *adj_nbr;
    const float *h_ii_e;
    const float *h_jj_e;
    const float *h_ij_e;
    const float *g_i_e;
    const float *g_j_e;
    float *h_diag;
    float *h_damp;
    float *m_inv;
    float *grad;
    const float *p_vec;
    float *q_vec;
} pgo_node_job;

static void pgo_node_worker(void *ctx, uint32_t tid)
{
    pgo_node_job *j = (pgo_node_job *)ctx;
    const uint32_t p0 =
        (uint32_t)(((uint64_t)j->n_poses * tid) / j->n_parts);
    const uint32_t p1 =
        (uint32_t)(((uint64_t)j->n_poses * (tid + 1u)) / j->n_parts);
    static const int kDiag6[6] = {0, 6, 11, 15, 18, 20};

    for (uint32_t p = p0; p < p1; p++) {
        if (j->mode == 0u) {
            float hd[21];
            float gv[6];
            memset(hd, 0, sizeof hd);
            memset(gv, 0, sizeof gv);
            if (p >= j->n_fixed) {
                const uint32_t a0 = j->off[p];
                const uint32_t a1 = j->off[p + 1u];
                for (uint32_t a = a0; a < a1; a++) {
                    const uint32_t code = j->adj_edge[a];
                    const uint32_t e = code >> 1u;
                    const uint32_t dir = code & 1u;
                    const float *hb = (dir == 0u ? j->h_ii_e : j->h_jj_e) +
                                      (size_t)e * 21u;
                    const float *gb = (dir == 0u ? j->g_i_e : j->g_j_e) +
                                      (size_t)e * 6u;
                    for (int k = 0; k < 21; k++) hd[k] += hb[k];
                    for (int k = 0; k < 6; k++) gv[k] += gb[k];
                }
            }
            memcpy(j->h_diag + (size_t)p * 21u, hd, sizeof hd);
            memcpy(j->grad + (size_t)p * 6u, gv, sizeof gv);
        } else if (j->mode == 1u) {
            float *hd = j->h_damp + (size_t)p * 21u;
            float *mi = j->m_inv + (size_t)p * 21u;
            if (p < j->n_fixed) {
                memset(hd, 0, 21u * sizeof(float));
                memset(mi, 0, 21u * sizeof(float));
            } else {
                const float *hb = j->h_diag + (size_t)p * 21u;
                memcpy(hd, hb, 21u * sizeof(float));
                for (int d = 0; d < 6; d++) {
                    const int di = kDiag6[d];
                    hd[di] += j->lambda * fmaxf(hb[di], SLAM_DAMP_FLOOR);
                }
                chol6_inv_sym(hd, mi);
            }
        } else {
            float *qo = j->q_vec + (size_t)p * 6u;
            if (p < j->n_fixed) {
                memset(qo, 0, 6u * sizeof(float));
                continue;
            }
            float acc[6];
            sym6_mul_vec(j->h_damp + (size_t)p * 21u, j->p_vec + (size_t)p * 6u,
                         acc);
            const uint32_t a0 = j->off[p];
            const uint32_t a1 = j->off[p + 1u];
            for (uint32_t a = a0; a < a1; a++) {
                const uint32_t nbr = j->adj_nbr[a];
                if (nbr < j->n_fixed) {
                    continue;
                }
                const uint32_t code = j->adj_edge[a];
                const uint32_t e = code >> 1u;
                const uint32_t dir = code & 1u;
                const float *he = j->h_ij_e + (size_t)e * 36u;
                const float *pn = j->p_vec + (size_t)nbr * 6u;
                if (dir == 0u) {
                    for (int r = 0; r < 6; r++) {
                        acc[r] += he[r * 6 + 0] * pn[0] +
                                  he[r * 6 + 1] * pn[1] +
                                  he[r * 6 + 2] * pn[2] +
                                  he[r * 6 + 3] * pn[3] +
                                  he[r * 6 + 4] * pn[4] +
                                  he[r * 6 + 5] * pn[5];
                    }
                } else {
                    for (int r = 0; r < 6; r++) {
                        acc[r] += he[0 * 6 + r] * pn[0] +
                                  he[1 * 6 + r] * pn[1] +
                                  he[2 * 6 + r] * pn[2] +
                                  he[3 * 6 + r] * pn[3] +
                                  he[4 * 6 + r] * pn[4] +
                                  he[5 * 6 + r] * pn[5];
                    }
                }
            }
            memcpy(qo, acc, sizeof acc);
        }
    }
}

bm_status bm_cpu_slam_pgo_lm_f32(
    const bm_slam_pgo_desc *desc, const float *poses_in,
    const uint32_t *edge_i, const uint32_t *edge_j, const float *edge_meas,
    const float *edge_info, float *poses_out, const bm_slam_params *params,
    bm_slam_pgo_info *info)
{
    bm_status st = bm_slam_pgo_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_slam_params_check(params, BM_SLAM_PGO_FIXED_ITERS);
    if (st != BM_OK) {
        return st;
    }
    if (poses_in == NULL || edge_i == NULL || edge_j == NULL ||
        edge_meas == NULL || poses_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t np = desc->n_poses;
    const uint32_t ne = desc->n_edges;
    const uint32_t nf = desc->n_fixed_poses;
    const host_range outs[1] = {{poses_out, (size_t)np * 12u * sizeof(float)}};
    const host_range ins[5] = {
        {poses_in, (size_t)np * 12u * sizeof(float)},
        {edge_i, (size_t)ne * sizeof(uint32_t)},
        {edge_j, (size_t)ne * sizeof(uint32_t)},
        {edge_meas, (size_t)ne * 12u * sizeof(float)},
        {edge_info, edge_info != NULL ? (size_t)ne * 21u * sizeof(float) : 0u},
    };
    if (check_host_overlaps(outs, 1u, ins, 5u)) {
        return BM_ERR_ARG;
    }
    for (size_t i = 0u; i < (size_t)np * 12u; i++) {
        if (!isfinite(poses_in[i])) {
            return BM_ERR_NONFINITE;
        }
    }
    for (size_t i = 0u; i < (size_t)ne * 12u; i++) {
        if (!isfinite(edge_meas[i])) {
            return BM_ERR_NONFINITE;
        }
    }
    if (edge_info != NULL) {
        for (size_t i = 0u; i < (size_t)ne * 21u; i++) {
            if (!isfinite(edge_info[i])) {
                return BM_ERR_NONFINITE;
            }
        }
    }

    pgo_csr csr;
    st = pgo_csr_build(np, ne, edge_i, edge_j, &csr);
    if (st != BM_OK) {
        return st;
    }

    const size_t n6 = (size_t)np * 6u;
    float *h_ii_e = (float *)malloc((size_t)ne * 21u * sizeof(float));
    float *h_jj_e = (float *)malloc((size_t)ne * 21u * sizeof(float));
    float *h_ij_e = (float *)malloc((size_t)ne * 36u * sizeof(float));
    float *g_i_e = (float *)malloc((size_t)ne * 6u * sizeof(float));
    float *g_j_e = (float *)malloc((size_t)ne * 6u * sizeof(float));
    float *h_diag = (float *)malloc((size_t)np * 21u * sizeof(float));
    float *h_damp = (float *)malloc((size_t)np * 21u * sizeof(float));
    float *m_inv = (float *)malloc((size_t)np * 21u * sizeof(float));
    float *grad = (float *)malloc(n6 * sizeof(float));
    float *dx = (float *)malloc(n6 * sizeof(float));
    float *r_v = (float *)malloc(n6 * sizeof(float));
    float *z_v = (float *)malloc(n6 * sizeof(float));
    float *p_v = (float *)malloc(n6 * sizeof(float));
    float *q_v = (float *)malloc(n6 * sizeof(float));
    float *poses_tr = (float *)malloc((size_t)np * 12u * sizeof(float));
    if (h_ii_e == NULL || h_jj_e == NULL || h_ij_e == NULL || g_i_e == NULL ||
        g_j_e == NULL || h_diag == NULL || h_damp == NULL || m_inv == NULL ||
        grad == NULL || dx == NULL || r_v == NULL || z_v == NULL ||
        p_v == NULL || q_v == NULL || poses_tr == NULL) {
        free(h_ii_e); free(h_jj_e); free(h_ij_e); free(g_i_e); free(g_j_e);
        free(h_diag); free(h_damp); free(m_inv); free(grad); free(dx);
        free(r_v); free(z_v); free(p_v); free(q_v); free(poses_tr);
        pgo_csr_free(&csr);
        return BM_ERR_MEMORY;
    }

    memcpy(poses_out, poses_in, (size_t)np * 12u * sizeof(float));

    const uint32_t max_lm = desc->max_lm_iters > 0u
                                ? desc->max_lm_iters
                                : SLAM_DEFAULT_PGO_LM_ITERS;
    const uint32_t max_pcg = desc->max_pcg_iters > 0u
                                 ? desc->max_pcg_iters
                                 : SLAM_DEFAULT_PGO_PCG_ITERS;
    float lambda =
        desc->lambda_init > 0.0f ? desc->lambda_init : SLAM_DEFAULT_LAMBDA_INIT;
    const float lmin =
        desc->lambda_min > 0.0f ? desc->lambda_min : SLAM_DEFAULT_LAMBDA_MIN;
    const float lmax =
        desc->lambda_max > 0.0f ? desc->lambda_max : SLAM_DEFAULT_LAMBDA_MAX;
    const double pcg_rtol = desc->pcg_rtol > 0.0f
                                ? (double)desc->pcg_rtol
                                : (double)SLAM_DEFAULT_PGO_PCG_RTOL;
    const double cost_rtol = desc->cost_rtol > 0.0f
                                 ? (double)desc->cost_rtol
                                 : (double)SLAM_DEFAULT_PGO_COST_RTOL;
    const double grad_tol = desc->grad_tol > 0.0f
                                ? (double)desc->grad_tol
                                : (double)SLAM_DEFAULT_GRAD_TOL;
    const int fixed_iters =
        (((desc->flags | (params != NULL ? params->flags : 0u)) &
          BM_SLAM_PGO_FIXED_ITERS) != 0u);
    const uint32_t threads = params != NULL ? params->threads : 0u;
    const uint32_t edge_parts = resolve_threads(threads, ne, 32u);
    const uint32_t node_parts = resolve_threads(threads, np, 32u);
    float nu = 2.0f;

    double cost_cur = 0.0, cost_init = 0.0;
    uint32_t lm_iters = 0u, lm_acc = 0u, pcg_tot = 0u;
    int converged = 0;
    int need_lin = 1;
    static const int kDiag6[6] = {0, 6, 11, 15, 18, 20};

    for (uint32_t it = 0u; it < max_lm; it++) {
        if (need_lin) {
            pgo_edge_job ej;
            memset(&ej, 0, sizeof ej);
            ej.n_edges = ne;
            ej.n_fixed = nf;
            ej.n_parts = edge_parts;
            ej.loss = desc->loss;
            ej.hdelta = desc->huber_delta;
            ej.poses = poses_out;
            ej.edge_i = edge_i;
            ej.edge_j = edge_j;
            ej.edge_meas = edge_meas;
            ej.edge_info = edge_info;
            ej.h_ii_e = h_ii_e;
            ej.h_jj_e = h_jj_e;
            ej.h_ij_e = h_ij_e;
            ej.g_i_e = g_i_e;
            ej.g_j_e = g_j_e;
            ej.cost_only = 0;
            if (edge_parts <= 1u) {
                pgo_edge_worker(&ej, 0u);
            } else {
                bm_sme_pool_run(pgo_edge_worker, &ej, edge_parts);
            }
            const int err = __atomic_load_n(&ej.err, __ATOMIC_RELAXED);
            if (err != 0) {
                st = err == 1 ? BM_ERR_NONFINITE : BM_ERR_RANGE;
                break;
            }
            cost_cur = 0.0;
            for (uint32_t t = 0u; t < edge_parts; t++) {
                cost_cur += ej.part_cost[t];
            }
            if (it == 0u) {
                cost_init = cost_cur;
            }
            pgo_node_job nj;
            memset(&nj, 0, sizeof nj);
            nj.mode = 0u;
            nj.n_poses = np;
            nj.n_fixed = nf;
            nj.n_parts = node_parts;
            nj.off = csr.off;
            nj.adj_edge = csr.adj_edge;
            nj.adj_nbr = csr.adj_nbr;
            nj.h_ii_e = h_ii_e;
            nj.h_jj_e = h_jj_e;
            nj.h_ij_e = h_ij_e;
            nj.g_i_e = g_i_e;
            nj.g_j_e = g_j_e;
            nj.h_diag = h_diag;
            nj.grad = grad;
            if (node_parts <= 1u) {
                pgo_node_worker(&nj, 0u);
            } else {
                bm_sme_pool_run(pgo_node_worker, &nj, node_parts);
            }
            need_lin = 0;
            if (!fixed_iters) {
                double ginf = 0.0;
                for (size_t i = (size_t)nf * 6u; i < n6; i++) {
                    double a = fabs((double)grad[i]);
                    if (a > ginf) ginf = a;
                }
                if (ginf <= grad_tol) {
                    converged = 1;
                    break;
                }
            }
        }
        lm_iters++;

        pgo_node_job dj;
        memset(&dj, 0, sizeof dj);
        dj.mode = 1u;
        dj.n_poses = np;
        dj.n_fixed = nf;
        dj.n_parts = node_parts;
        dj.lambda = lambda;
        dj.h_diag = h_diag;
        dj.h_damp = h_damp;
        dj.m_inv = m_inv;
        if (node_parts <= 1u) {
            pgo_node_worker(&dj, 0u);
        } else {
            bm_sme_pool_run(pgo_node_worker, &dj, node_parts);
        }

        // 6x6 Block-Jacobi PCG for H_d * dx = grad.
        memset(dx, 0, n6 * sizeof(float));
        memcpy(r_v, grad, n6 * sizeof(float));
        double b_norm2 = 0.0, rz = 0.0;
        for (uint32_t p = 0u; p < np; p++) {
            if (p < nf) {
                memset(z_v + (size_t)p * 6u, 0, 6u * sizeof(float));
                memset(p_v + (size_t)p * 6u, 0, 6u * sizeof(float));
                continue;
            }
            const float *rp = r_v + (size_t)p * 6u;
            float *zp = z_v + (size_t)p * 6u;
            sym6_mul_vec(m_inv + (size_t)p * 21u, rp, zp);
            memcpy(p_v + (size_t)p * 6u, zp, 6u * sizeof(float));
            for (int d = 0; d < 6; d++) {
                b_norm2 += (double)rp[d] * (double)rp[d];
                rz += (double)rp[d] * (double)zp[d];
            }
        }
        const double tol2 = pcg_rtol * pcg_rtol * b_norm2;
        if (b_norm2 > 0.0 && isfinite(rz) && rz > 0.0) {
            pgo_node_job mj;
            memset(&mj, 0, sizeof mj);
            mj.mode = 2u;
            mj.n_poses = np;
            mj.n_fixed = nf;
            mj.n_parts = node_parts;
            mj.off = csr.off;
            mj.adj_edge = csr.adj_edge;
            mj.adj_nbr = csr.adj_nbr;
            mj.h_ij_e = h_ij_e;
            mj.h_damp = h_damp;
            mj.p_vec = p_v;
            mj.q_vec = q_v;
            for (uint32_t pit = 0u; pit < max_pcg; pit++) {
                pcg_tot++;
                if (node_parts <= 1u) {
                    pgo_node_worker(&mj, 0u);
                } else {
                    bm_sme_pool_run(pgo_node_worker, &mj, node_parts);
                }
                double pq = 0.0;
                for (size_t i = (size_t)nf * 6u; i < n6; i++) {
                    pq += (double)p_v[i] * (double)q_v[i];
                }
                if (!isfinite(pq) || pq <= 0.0) {
                    break;
                }
                const float alpha = (float)(rz / pq);
                if (!isfinite(alpha)) {
                    break;
                }
                double r_norm2 = 0.0, rz_new = 0.0;
                for (uint32_t p = nf; p < np; p++) {
                    float *dxp = dx + (size_t)p * 6u;
                    float *rp = r_v + (size_t)p * 6u;
                    const float *pp = p_v + (size_t)p * 6u;
                    const float *qp = q_v + (size_t)p * 6u;
                    for (int d = 0; d < 6; d++) {
                        dxp[d] += alpha * pp[d];
                        rp[d] -= alpha * qp[d];
                        r_norm2 += (double)rp[d] * (double)rp[d];
                    }
                    float *zp = z_v + (size_t)p * 6u;
                    sym6_mul_vec(m_inv + (size_t)p * 21u, rp, zp);
                    for (int d = 0; d < 6; d++) {
                        rz_new += (double)rp[d] * (double)zp[d];
                    }
                }
                if (!isfinite(r_norm2) || r_norm2 <= tol2 ||
                    !isfinite(rz_new) || rz_new <= 0.0) {
                    break;
                }
                const float beta = (float)(rz_new / rz);
                for (size_t i = (size_t)nf * 6u; i < n6; i++) {
                    p_v[i] = z_v[i] + beta * p_v[i];
                }
                rz = rz_new;
            }
        }

        // Retract T_trial[p] = T_cur[p] * Exp(dx[p]) keeping anchor poses exact.
        double pred_red = 0.0;
        for (uint32_t p = 0u; p < np; p++) {
            float *pt = poses_tr + (size_t)p * 12u;
            const float *po = poses_out + (size_t)p * 12u;
            if (p < nf) {
                memcpy(pt, po, 12u * sizeof(float));
                continue;
            }
            const float *dxp = dx + (size_t)p * 6u;
            const float *gp = grad + (size_t)p * 6u;
            const float *rp = r_v + (size_t)p * 6u;
            const float *hb = h_diag + (size_t)p * 21u;
            for (int d = 0; d < 6; d++) {
                const float da = lambda * fmaxf(hb[kDiag6[d]], SLAM_DAMP_FLOOR);
                pred_red += 0.5 * (double)dxp[d] *
                            (double)(gp[d] + da * dxp[d] + rp[d]);
            }
            float dT[12];
            bm_slam_se3_exp_f32(dxp, dT);
            bm_slam_se3_compose_f32(po, dT, pt);
        }

        pgo_edge_job cj;
        memset(&cj, 0, sizeof cj);
        cj.n_edges = ne;
        cj.n_fixed = nf;
        cj.n_parts = edge_parts;
        cj.loss = desc->loss;
        cj.hdelta = desc->huber_delta;
        cj.poses = poses_tr;
        cj.edge_i = edge_i;
        cj.edge_j = edge_j;
        cj.edge_meas = edge_meas;
        cj.edge_info = edge_info;
        cj.cost_only = 1;
        if (edge_parts <= 1u) {
            pgo_edge_worker(&cj, 0u);
        } else {
            bm_sme_pool_run(pgo_edge_worker, &cj, edge_parts);
        }
        double cost_trial = 0.0;
        const int cerr = __atomic_load_n(&cj.err, __ATOMIC_RELAXED);
        if (cerr == 0) {
            for (uint32_t t = 0u; t < edge_parts; t++) {
                cost_trial += cj.part_cost[t];
            }
        }
        int accept = 0;
        double rho_lm = -1.0;
        if (cerr == 0 && isfinite(cost_trial) && pred_red > 0.0 &&
            cost_trial <= cost_cur) {
            rho_lm = (cost_cur - cost_trial) / pred_red;
            if (rho_lm > 0.0) {
                accept = 1;
            }
        }
        if (accept) {
            const double rel_dec =
                (cost_cur - cost_trial) / (cost_cur + 1e-12);
            memcpy(poses_out, poses_tr, (size_t)np * 12u * sizeof(float));
            cost_cur = cost_trial;
            lm_acc++;
            need_lin = 1;
            const double t = 2.0 * rho_lm - 1.0;
            const double fac = fmax(1.0 / 3.0, 1.0 - t * t * t);
            lambda = fmaxf(lmin, (float)((double)lambda * fac));
            nu = 2.0f;
            if (!fixed_iters && rel_dec <= cost_rtol) {
                converged = 1;
                break;
            }
        } else {
            const double next_l = (double)lambda * (double)nu;
            nu = fminf(nu * 2.0f, 1e6f);
            if (next_l > (double)lmax) {
                lambda = lmax;
                if (!fixed_iters) {
                    break;
                }
            } else {
                lambda = (float)next_l;
            }
        }
    }

    if (st == BM_OK && info != NULL) {
        info->cost_init = cost_init;
        info->cost_final = cost_cur;
        info->final_lambda = (double)lambda;
        info->lm_iters = lm_iters;
        info->lm_accepted = lm_acc;
        info->pcg_iters = pcg_tot;
        info->converged = converged;
        info->gpu_ns = 0.0;
    }

    free(h_ii_e); free(h_jj_e); free(h_ij_e); free(g_i_e); free(g_j_e);
    free(h_diag); free(h_damp); free(m_inv); free(grad); free(dx);
    free(r_v); free(z_v); free(p_v); free(q_v); free(poses_tr);
    pgo_csr_free(&csr);
    return st;
}

typedef struct ba_csr_build_job {
    uint32_t n_cams;
    uint32_t n_pts;
    uint32_t n_obs;
    uint32_t g_pts;
    uint32_t n_parts;
    const uint32_t *obs_cam;
    const uint32_t *obs_pt;
    const float *obs_uv;
    uint32_t *c_pt_off;
    uint32_t *c_pt_cur;
    uint32_t *c_obs_cam;
    float *c_obs_uv;
    int err;
} ba_csr_build_job;

static void ba_csr_count_worker(void *arg, uint32_t part)
{
    ba_csr_build_job *j = (ba_csr_build_job *)arg;
    const uint32_t k0 = (uint32_t)(((uint64_t)j->n_obs * part) / j->n_parts);
    const uint32_t k1 =
        (uint32_t)(((uint64_t)j->n_obs * (part + 1u)) / j->n_parts);
    for (uint32_t k = k0; k < k1; k++) {
        const uint32_t ci = j->obs_cam[k];
        const uint32_t pi = j->obs_pt[k];
        if (ci >= j->n_cams || pi >= j->n_pts) {
            __atomic_store_n(&j->err, 2, __ATOMIC_RELAXED);
            return;
        }
        if (pi >= j->g_pts) {
            __atomic_fetch_add(&j->c_pt_off[(pi - j->g_pts) + 1u], 1u,
                               __ATOMIC_RELAXED);
        }
    }
}

static void ba_csr_scatter_worker(void *arg, uint32_t part)
{
    ba_csr_build_job *j = (ba_csr_build_job *)arg;
    const uint32_t k0 = (uint32_t)(((uint64_t)j->n_obs * part) / j->n_parts);
    const uint32_t k1 =
        (uint32_t)(((uint64_t)j->n_obs * (part + 1u)) / j->n_parts);
    for (uint32_t k = k0; k < k1; k++) {
        const uint32_t pi = j->obs_pt[k];
        if (pi >= j->g_pts) {
            const uint32_t dst = __atomic_fetch_add(
                &j->c_pt_cur[pi - j->g_pts], 1u, __ATOMIC_RELAXED);
            j->c_obs_cam[dst] = j->obs_cam[k];
            j->c_obs_uv[2u * (size_t)dst + 0u] = j->obs_uv[2u * (size_t)k + 0u];
            j->c_obs_uv[2u * (size_t)dst + 1u] = j->obs_uv[2u * (size_t)k + 1u];
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_slam_ba_build_pt_csr_f32(
    uint32_t n_cams, uint32_t n_pts, uint32_t n_obs, uint32_t g_pts,
    const uint32_t *obs_cam, const uint32_t *obs_pt, const float *obs_uv,
    uint32_t *c_pt_off, uint32_t *c_pt_cur, uint32_t *c_obs_cam,
    float *c_obs_uv, uint32_t *c_obs_out, uint32_t threads)
{
    const uint32_t c_pts = n_pts - g_pts;
    memset(c_pt_off, 0, ((size_t)c_pts + 1u) * sizeof(uint32_t));
    const uint32_t nt = resolve_threads(threads, n_obs, 4096u);
    ba_csr_build_job job = {
        .n_cams = n_cams, .n_pts = n_pts, .n_obs = n_obs, .g_pts = g_pts,
        .n_parts = nt, .obs_cam = obs_cam, .obs_pt = obs_pt, .obs_uv = obs_uv,
        .c_pt_off = c_pt_off, .c_pt_cur = c_pt_cur,
        .c_obs_cam = c_obs_cam, .c_obs_uv = c_obs_uv, .err = 0,
    };
    if (nt <= 1u) {
        ba_csr_count_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ba_csr_count_worker, &job, nt);
    }
    if (job.err != 0) {
        return BM_ERR_RANGE;
    }
    for (uint32_t p = 0u; p < c_pts; p++) {
        c_pt_off[p + 1u] += c_pt_off[p];
        c_pt_cur[p] = c_pt_off[p];
    }
    const uint32_t c_obs = c_pt_off[c_pts];
    if (c_obs_out != NULL) {
        *c_obs_out = c_obs;
    }
    if (c_obs == 0u) {
        return BM_OK;
    }
    if (nt <= 1u) {
        ba_csr_scatter_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ba_csr_scatter_worker, &job, nt);
    }
    return BM_OK;
}
