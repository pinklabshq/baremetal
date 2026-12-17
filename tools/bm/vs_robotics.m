// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/robotics.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define ROBVS_CPU_THREADS 10u
#define ROBVS_TRIAL_SAMPLES 3
#define ROBVS_TRIAL_WARM_NS 15000000ull
#define ROBVS_SPIN_TIMEOUT_NS 60000000000ull
#define ROBVS_MAX_CANDS 8
#define ROBVS_MAX_RAM_BYTES (6ull << 30)
#define ROBVS_CONTACT_PGS_ITERS 12u
#define ROBVS_ILQR_MAX_ITERS 8u

typedef enum robvs_kind {
    RVS_HETERO_RNEA = 0,
    RVS_GPU_CRBA = 1,
    RVS_GPU_ABA = 2,
    RVS_HETERO_ABA = 3,
    RVS_GPU_CONTACT = 4,
    RVS_GPU_ILQR = 5,
} robvs_kind;

typedef enum robvs_cand {
    RC_GCD_10C = 0,
    RC_ACCEL_10C = 1,
    RC_CPU_1T = 2,
    RC_MPSG_L1 = 3,
    RC_MPSG_L0 = 4,
    RC_MPSG_EX_L1 = 5,
    RC_MPSG_EX_L0 = 6,
} robvs_cand;

static id<MTLDevice> g_rvs_dev;
static id<MTLCommandQueue> g_rvs_q;
static id<MTLSharedEvent> g_rvs_ev;
static uint64_t g_rvs_sig;

static bm_status rvs_open_metal(char *message, size_t message_size)
{
    if (g_rvs_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size,
                 "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_rvs_dev = dev;
    g_rvs_q = q;
    g_rvs_ev = ev;
    return BM_OK;
}

static inline int is_mpsg_cand(robvs_cand c)
{
    return c >= RC_MPSG_L1 && c <= RC_MPSG_EX_L0;
}

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_sym(uint64_t *s)
{
    return 2.0 * ((double)(sm64(s) >> 11) * 0x1.0p-53) - 1.0;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_rvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_rvs_sig;
    [mcb encodeSignalEvent:g_rvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_rvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > ROBVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// Strict && verification on 100% of elements against pure-double reference.
static void check_f32_strict(const float *got, const double *ref, size_t n,
                             double tol_rel, double tol_abs_scale, int *pass,
                             double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double g = (double)got[i];
        const double r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *pass = 0;
            *rel_out = INFINITY;
            *max_out = INFINITY;
            return;
        }
        const double df = fabs(g - r);
        e2 += df * df;
        r2 += r * r;
        if (df > ma) ma = df;
        const double ar = fabs(r);
        if (ar > mr) mr = ar;
    }
    const double rl = sqrt(e2) / (sqrt(r2) + 1e-12);
    const double lim = tol_abs_scale * (mr > 1.0 ? mr : 1.0);
    *rel_out = rl;
    *max_out = ma;
    *pass = (rl <= tol_rel) && (ma <= lim);
}

// ---------------------------------------------------------------------------
// Deterministic Articulated Tree Model Builder (Supports Any 1 <= N_dof <= 64)
// ---------------------------------------------------------------------------

static void set_eye3(float R[9])
{
    R[0]=1; R[1]=0; R[2]=0; R[3]=0; R[4]=1; R[5]=0; R[6]=0; R[7]=0; R[8]=1;
}

static void init_link(bm_robotics_link *L, int32_t parent,
                      bm_robotics_joint_type jt, float px, float py, float pz,
                      float mass, float cx, float cy, float cz, float ixx,
                      float iyy, float izz, float arm, float damp)
{
    memset(L, 0, sizeof *L);
    L->parent = parent;
    L->joint = jt;
    set_eye3(L->parent_rot);
    L->parent_pos[0] = px; L->parent_pos[1] = py; L->parent_pos[2] = pz;
    L->mass = mass;
    L->com[0] = cx; L->com[1] = cy; L->com[2] = cz;
    L->inertia_com[0] = ixx; L->inertia_com[1] = iyy; L->inertia_com[2] = izz;
    L->inertia_com[3] = 0.01f * fminf(ixx, iyy);
    L->inertia_com[4] = -0.008f * fminf(ixx, izz);
    L->inertia_com[5] = 0.012f * fminf(iyy, izz);
    L->armature = arm;
    L->damping = damp;
}

static void build_bench_model(uint32_t n_dof, bm_robotics_model *m,
                              uint32_t leaf_links[4], uint32_t *n_leaves_out)
{
    memset(m, 0, sizeof *m);
    m->gravity[0] = 0.0f; m->gravity[1] = 0.0f; m->gravity[2] = -9.81f;
    uint32_t idx = 0u;
    uint32_t n_leaves = 0u;

    if (n_dof == 12u) {
        // Fixed-base 4-leg quadruped limb assembly (4 branches x 3 rev = 12 DOF).
        const float hx[4] = {0.25f, 0.25f, -0.25f, -0.25f};
        const float hy[4] = {0.16f, -0.16f, 0.16f, -0.16f};
        for (int leg = 0; leg < 4; leg++) {
            uint32_t h = idx;
            init_link(&m->links[idx++], -1, BM_ROBOTICS_JOINT_REVOLUTE_X,
                      hx[leg], hy[leg], 0.42f, 0.8f, 0.0f, 0.0f, -0.04f,
                      0.018f, 0.020f, 0.016f, 0.01f, 0.01f);
            uint32_t th = idx;
            init_link(&m->links[idx++], (int32_t)h, BM_ROBOTICS_JOINT_REVOLUTE_Y,
                      0.0f, 0.0f, -0.04f, 1.1f, 0.0f, 0.0f, -0.11f,
                      0.026f, 0.028f, 0.014f, 0.01f, 0.01f);
            uint32_t sh = idx;
            init_link(&m->links[idx++], (int32_t)th, BM_ROBOTICS_JOINT_REVOLUTE_Y,
                      0.0f, 0.0f, -0.20f, 0.65f, 0.0f, 0.0f, -0.10f,
                      0.015f, 0.016f, 0.009f, 0.01f, 0.01f);
            leaf_links[n_leaves++] = sh;
        }
    } else if (n_dof == 18u) {
        // Floating-base quadruped: 6 FREE torso + 4 legs x 3 rev = 18 DOF.
        init_link(&m->links[idx++], -1, BM_ROBOTICS_JOINT_FREE, 0.0f, 0.0f,
                  0.0f, 6.5f, 0.01f, 0.0f, 0.02f, 0.14f, 0.26f, 0.30f, 0.01f,
                  0.02f);
        const float hx[4] = {0.25f, 0.25f, -0.25f, -0.25f};
        const float hy[4] = {0.16f, -0.16f, 0.16f, -0.16f};
        for (int leg = 0; leg < 4; leg++) {
            uint32_t h = idx;
            init_link(&m->links[idx++], 0, BM_ROBOTICS_JOINT_REVOLUTE_X,
                      hx[leg], hy[leg], -0.04f, 0.8f, 0.0f, 0.0f, -0.03f,
                      0.018f, 0.020f, 0.016f, 0.01f, 0.01f);
            uint32_t th = idx;
            init_link(&m->links[idx++], (int32_t)h, BM_ROBOTICS_JOINT_REVOLUTE_Y,
                      0.0f, 0.0f, -0.04f, 1.1f, 0.0f, 0.0f, -0.11f,
                      0.026f, 0.028f, 0.014f, 0.01f, 0.01f);
            uint32_t sh = idx;
            init_link(&m->links[idx++], (int32_t)th, BM_ROBOTICS_JOINT_REVOLUTE_Y,
                      0.0f, 0.0f, -0.20f, 0.65f, 0.0f, 0.0f, -0.10f,
                      0.015f, 0.016f, 0.009f, 0.01f, 0.01f);
            leaf_links[n_leaves++] = sh;
        }
    } else if (n_dof == 28u) {
        // Floating-base humanoid: 6 FREE + 3 torso + 2x5 arms + 2x4 legs + 1 head = 28 DOF.
        init_link(&m->links[idx++], -1, BM_ROBOTICS_JOINT_FREE, 0.0f, 0.0f,
                  0.0f, 8.0f, 0.0f, 0.0f, 0.02f, 0.18f, 0.20f, 0.22f, 0.02f,
                  0.02f);
        init_link(&m->links[idx++], 0, BM_ROBOTICS_JOINT_REVOLUTE_Z, 0.0f, 0.0f,
                  0.12f, 4.0f, 0.0f, 0.0f, 0.07f, 0.09f, 0.10f, 0.08f, 0.01f, 0.02f);
        init_link(&m->links[idx++], 1, BM_ROBOTICS_JOINT_REVOLUTE_Y, 0.0f, 0.0f,
                  0.14f, 3.5f, 0.0f, 0.0f, 0.07f, 0.08f, 0.09f, 0.07f, 0.01f, 0.02f);
        uint32_t chest = idx;
        init_link(&m->links[idx++], 2, BM_ROBOTICS_JOINT_REVOLUTE_X, 0.0f, 0.0f,
                  0.14f, 5.0f, 0.01f, 0.0f, 0.09f, 0.12f, 0.14f, 0.11f, 0.01f, 0.02f);
        for (int s = 0; s < 2; s++) {
            uint32_t p = chest;
            bm_robotics_joint_type jts[5] = {
                BM_ROBOTICS_JOINT_REVOLUTE_Y, BM_ROBOTICS_JOINT_REVOLUTE_X,
                BM_ROBOTICS_JOINT_REVOLUTE_Z, BM_ROBOTICS_JOINT_REVOLUTE_Y,
                BM_ROBOTICS_JOINT_REVOLUTE_X};
            for (int j = 0; j < 5; j++) {
                init_link(&m->links[idx], (int32_t)p, jts[j], 0.0f,
                          j == 0 ? (s == 0 ? 0.22f : -0.22f) : 0.0f,
                          j == 0 ? 0.10f : -0.15f, 0.9f, 0.0f, 0.0f, -0.06f,
                          0.016f, 0.017f, 0.013f, 0.01f, 0.01f);
                p = idx++;
            }
            leaf_links[n_leaves++] = p;
        }
        for (int s = 0; s < 2; s++) {
            uint32_t p = 0u;
            bm_robotics_joint_type jts[4] = {
                BM_ROBOTICS_JOINT_REVOLUTE_X, BM_ROBOTICS_JOINT_REVOLUTE_Y,
                BM_ROBOTICS_JOINT_REVOLUTE_Y, BM_ROBOTICS_JOINT_REVOLUTE_Y};
            for (int j = 0; j < 4; j++) {
                init_link(&m->links[idx], (int32_t)p, jts[j], 0.0f,
                          j == 0 ? (s == 0 ? 0.12f : -0.12f) : 0.0f,
                          j == 0 ? -0.06f : -0.20f, 1.8f, 0.0f, 0.0f, -0.10f,
                          0.032f, 0.034f, 0.020f, 0.01f, 0.015f);
                p = idx++;
            }
            leaf_links[n_leaves++] = p;
        }
        init_link(&m->links[idx++], (int32_t)chest, BM_ROBOTICS_JOINT_REVOLUTE_Z,
                  0.0f, 0.0f, 0.20f, 1.5f, 0.01f, 0.0f, 0.06f, 0.02f, 0.02f,
                  0.018f, 0.01f, 0.01f);
    } else {
        // General branching tree for any random survey N_dof in 1..64!
        uint32_t rem = n_dof;
        uint32_t n_branches = (n_dof >= 10u) ? 4u : ((n_dof >= 4u) ? 2u : 1u);
        int32_t root_id = -1;
        if (n_dof >= 14u) {
            init_link(&m->links[idx++], -1, BM_ROBOTICS_JOINT_FREE, 0.0f, 0.0f,
                      0.0f, 6.0f, 0.0f, 0.0f, 0.02f, 0.15f, 0.22f, 0.26f, 0.01f,
                      0.02f);
            root_id = 0;
            rem -= 6u;
        }
        for (uint32_t br = 0u; br < n_branches && rem > 0u; br++) {
            uint32_t cnt = (rem + (n_branches - br) - 1u) / (n_branches - br);
            int32_t p = root_id;
            float ox = (br < 2u) ? 0.20f : -0.20f;
            float oy = (br & 1u) ? -0.15f : 0.15f;
            for (uint32_t j = 0u; j < cnt; j++) {
                bm_robotics_joint_type jt =
                    (bm_robotics_joint_type)((br + j) % 3u);
                init_link(&m->links[idx], p, jt, j == 0u ? ox : 0.0f,
                          j == 0u ? oy : 0.0f, j == 0u ? -0.04f : -0.18f,
                          0.85f, 0.0f, 0.0f, -0.08f, 0.020f, 0.022f, 0.014f,
                          0.01f, 0.01f);
                p = (int32_t)idx++;
                rem--;
            }
            if (n_leaves < 4u) leaf_links[n_leaves++] = (uint32_t)p;
        }
    }
    m->n_links = idx;
    m->n_dof = n_dof;
    if (n_leaves_out != NULL) *n_leaves_out = n_leaves;
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Math & Zero-Malloc CPU/Accelerate Baselines
// ---------------------------------------------------------------------------

typedef struct rvs_prep_d {
    uint32_t nl, nd;
    double grav[3];
    int32_t parent[BM_ROBOTICS_MAX_LINKS];
    uint32_t joint[BM_ROBOTICS_MAX_LINKS];
    int32_t dof[BM_ROBOTICS_MAX_LINKS];
    double RT[BM_ROBOTICS_MAX_LINKS][9];
    double pT[BM_ROBOTICS_MAX_LINKS][3];
    double I6[BM_ROBOTICS_MAX_LINKS][36];
    double arm[BM_ROBOTICS_MAX_LINKS], damp[BM_ROBOTICS_MAX_LINKS];
} rvs_prep_d;

typedef struct rvs_prep_f {
    uint32_t nl, nd;
    float grav[3];
    int32_t parent[BM_ROBOTICS_MAX_LINKS];
    uint32_t joint[BM_ROBOTICS_MAX_LINKS];
    int32_t dof[BM_ROBOTICS_MAX_LINKS];
    float RT[BM_ROBOTICS_MAX_LINKS][9];
    float pT[BM_ROBOTICS_MAX_LINKS][3];
    float I6[BM_ROBOTICS_MAX_LINKS][36];
    float arm[BM_ROBOTICS_MAX_LINKS], damp[BM_ROBOTICS_MAX_LINKS];
} rvs_prep_f;

static void build_prep(const bm_robotics_model *m, rvs_prep_d *pd, rvs_prep_f *pf)
{
    pd->nl = pf->nl = m->n_links;
    pd->nd = pf->nd = m->n_dof;
    for (int k = 0; k < 3; k++) { pd->grav[k] = m->gravity[k]; pf->grav[k] = m->gravity[k]; }
    int d = 0;
    for (uint32_t i = 0u; i < m->n_links; i++) {
        const bm_robotics_link *L = &m->links[i];
        pd->parent[i] = pf->parent[i] = L->parent;
        pd->joint[i] = pf->joint[i] = (uint32_t)L->joint;
        uint32_t nd_i = (L->joint == BM_ROBOTICS_JOINT_FIXED)
                            ? 0u
                            : ((L->joint == BM_ROBOTICS_JOINT_FREE) ? 6u : 1u);
        pd->dof[i] = pf->dof[i] = nd_i > 0u ? d : -1;
        d += (int)nd_i;
        for (int k = 0; k < 9; k++) { pd->RT[i][k] = L->parent_rot[k]; pf->RT[i][k] = L->parent_rot[k]; }
        for (int k = 0; k < 3; k++) { pd->pT[i][k] = L->parent_pos[k]; pf->pT[i][k] = L->parent_pos[k]; }
        pd->arm[i] = L->armature; pf->arm[i] = L->armature;
        pd->damp[i] = L->damping; pf->damp[i] = L->damping;

        double I6[36] = {0};
        double ms = L->mass, cx = L->com[0], cy = L->com[1], cz = L->com[2];
        double c2 = cx*cx + cy*cy + cz*cz;
        I6[0]=L->inertia_com[0]+ms*(c2-cx*cx); I6[7]=L->inertia_com[1]+ms*(c2-cy*cy); I6[14]=L->inertia_com[2]+ms*(c2-cz*cz);
        I6[1]=I6[6]=L->inertia_com[3]-ms*cx*cy; I6[2]=I6[12]=L->inertia_com[4]-ms*cx*cz; I6[8]=I6[13]=L->inertia_com[5]-ms*cy*cz;
        I6[4]=-ms*cz; I6[5]=ms*cy; I6[9]=ms*cz; I6[11]=-ms*cx; I6[15]=-ms*cy; I6[16]=ms*cx;
        I6[19]=ms*cz; I6[20]=-ms*cy; I6[24]=-ms*cz; I6[26]=ms*cx; I6[30]=ms*cy; I6[31]=-ms*cx;
        I6[21]=I6[28]=I6[35]=ms;
        for (int k = 0; k < 36; k++) { pd->I6[i][k] = I6[k]; pf->I6[i][k] = (float)I6[k]; }
    }
}

static inline void d_c3(const double a[3], const double b[3], double o[3])
{
    o[0]=a[1]*b[2]-a[2]*b[1]; o[1]=a[2]*b[0]-a[0]*b[2]; o[2]=a[0]*b[1]-a[1]*b[0];
}
static inline void d_m3v(const double R[9], const double v[3], double o[3])
{
    o[0]=R[0]*v[0]+R[1]*v[1]+R[2]*v[2];
    o[1]=R[3]*v[0]+R[4]*v[1]+R[5]*v[2];
    o[2]=R[6]*v[0]+R[7]*v[1]+R[8]*v[2];
}
static inline void d_m3tv(const double R[9], const double v[3], double o[3])
{
    o[0]=R[0]*v[0]+R[3]*v[1]+R[6]*v[2];
    o[1]=R[1]*v[0]+R[4]*v[1]+R[7]*v[2];
    o[2]=R[2]*v[0]+R[5]*v[1]+R[8]*v[2];
}
static inline void d_m3m(const double A[9], const double B[9], double C[9])
{
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            C[r*3+c] = A[r*3]*B[c] + A[r*3+1]*B[3+c] + A[r*3+2]*B[6+c];
}
static inline void d_exp3(const double r[3], double R[9])
{
    double th2 = r[0]*r[0]+r[1]*r[1]+r[2]*r[2];
    double A = th2 < 1e-12 ? (1.0 - th2/6.0) : sin(sqrt(th2))/sqrt(th2);
    double B = th2 < 1e-12 ? (0.5 - th2/24.0) : (1.0 - cos(sqrt(th2)))/th2;
    double xx=r[0]*r[0], yy=r[1]*r[1], zz=r[2]*r[2], xy=r[0]*r[1], xz=r[0]*r[2], yz=r[1]*r[2];
    R[0]=1-B*(yy+zz); R[1]=B*xy-A*r[2]; R[2]=B*xz+A*r[1];
    R[3]=B*xy+A*r[2]; R[4]=1-B*(xx+zz); R[5]=B*yz-A*r[0];
    R[6]=B*xz-A*r[1]; R[7]=B*yz+A*r[0]; R[8]=1-B*(xx+yy);
}
static inline void d_log3(const double R[9], double r[3])
{
    double c = 0.5*(R[0]+R[4]+R[8]-1.0);
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    double th = acos(c);
    double sc = th < 1e-6 ? (0.5 + th*th/12.0) : (th / (2.0 * sin(th)));
    r[0]=sc*(R[7]-R[5]); r[1]=sc*(R[2]-R[6]); r[2]=sc*(R[3]-R[1]);
}

static void d_rel_pose(const rvs_prep_d *p, uint32_t i, const double *q,
                       double Rr[9], double pr[3])
{
    uint32_t jt = p->joint[i];
    int d = p->dof[i];
    if (jt <= 2u) {
        double c = cos(q[d]), s = sin(q[d]), RJ[9] = {0};
        if (jt == 0u) { RJ[0]=1;RJ[4]=c;RJ[5]=-s;RJ[7]=s;RJ[8]=c; }
        else if (jt == 1u) { RJ[0]=c;RJ[2]=s;RJ[4]=1;RJ[6]=-s;RJ[8]=c; }
        else { RJ[0]=c;RJ[1]=-s;RJ[3]=s;RJ[4]=c;RJ[8]=1; }
        d_m3m(p->RT[i], RJ, Rr);
        memcpy(pr, p->pT[i], 3*sizeof(double));
    } else if (jt <= 5u) {
        int ax = (int)jt - 3;
        memcpy(Rr, p->RT[i], 9*sizeof(double));
        for (int r = 0; r < 3; r++) pr[r] = p->pT[i][r] + p->RT[i][r*3+ax]*q[d];
    } else if (jt == 7u) {
        double RJ[9], rp[3];
        d_exp3(q + d, RJ);
        d_m3m(p->RT[i], RJ, Rr);
        d_m3v(p->RT[i], q + d + 3, rp);
        for (int r = 0; r < 3; r++) pr[r] = p->pT[i][r] + rp[r];
    } else {
        memcpy(Rr, p->RT[i], 9*sizeof(double));
        memcpy(pr, p->pT[i], 3*sizeof(double));
    }
}

static inline void d_xm(const double R[9], const double p[3], const double vp[6], double vc[6])
{
    double pxw[3], us[3];
    d_c3(p, vp, pxw);
    us[0]=vp[3]-pxw[0]; us[1]=vp[4]-pxw[1]; us[2]=vp[5]-pxw[2];
    d_m3tv(R, vp, vc); d_m3tv(R, us, vc+3);
}
static inline void d_xf(const double R[9], const double p[3], const double fc[6], double fp[6])
{
    double rn[3], rl[3], pxl[3];
    d_m3v(R, fc, rn); d_m3v(R, fc+3, rl); d_c3(p, rl, pxl);
    fp[0]=rn[0]+pxl[0]; fp[1]=rn[1]+pxl[1]; fp[2]=rn[2]+pxl[2];
    fp[3]=rl[0]; fp[4]=rl[1]; fp[5]=rl[2];
}
static inline void d_crm6(const double a[6], const double b[6], double o[6])
{
    double c0[3], c1[3], c2[3];
    d_c3(a, b, c0); d_c3(a, b+3, c1); d_c3(a+3, b, c2);
    o[0]=c0[0]; o[1]=c0[1]; o[2]=c0[2];
    o[3]=c1[0]+c2[0]; o[4]=c1[1]+c2[1]; o[5]=c1[2]+c2[2];
}
static inline void d_crf6(const double v[6], const double f[6], double o[6])
{
    double c0[3], c1[3], c2[3];
    d_c3(v, f, c0); d_c3(v+3, f+3, c1); d_c3(v, f+3, c2);
    o[0]=c0[0]+c1[0]; o[1]=c0[1]+c1[1]; o[2]=c0[2]+c1[2];
    o[3]=c2[0]; o[4]=c2[1]; o[5]=c2[2];
}
static inline void d_i6v(const double I6[36], const double v[6], double o[6])
{
    for (int r = 0; r < 6; r++) {
        double s = 0.0;
        for (int c = 0; c < 6; c++) s += I6[r*6+c]*v[c];
        o[r] = s;
    }
}
static void d_xform_I6_add(const double R[9], const double p[3],
                           const double Ic[36], double Ip[36])
{
    double X[36] = {0}, px[9] = {0,-p[2],p[1], p[2],0,-p[0], -p[1],p[0],0}, Rt[9], bl[9];
    for (int r=0;r<3;r++) for (int c=0;c<3;c++) Rt[r*3+c]=R[c*3+r];
    d_m3m(Rt, px, bl);
    for (int r=0;r<3;r++) for (int c=0;c<3;c++) {
        X[r*6+c]=Rt[r*3+c]; X[(r+3)*6+c]=-bl[r*3+c]; X[(r+3)*6+c+3]=Rt[r*3+c];
    }
    double T[36] = {0};
    for (int r=0;r<6;r++) for (int c=0;c<6;c++) for (int k=0;k<6;k++) T[r*6+c]+=Ic[r*6+k]*X[k*6+c];
    for (int r=0;r<6;r++) for (int c=0;c<6;c++) for (int k=0;k<6;k++) Ip[r*6+c]+=X[k*6+r]*T[k*6+c];
}

static void ref_rnea_d(const rvs_prep_d *pm, const float *q_f, const float *qd_f,
                       const float *qdd_f, double *tau_out)
{
    const uint32_t nl = pm->nl, nd = pm->nd;
    double q[64], qd[64], qdd[64];
    for (uint32_t i = 0u; i < nd; i++) { q[i]=q_f[i]; qd[i]=qd_f[i]; qdd[i]=qdd_f[i]; }
    double Rr[64][9], pr[64][3], v[64][6], a[64][6], f[64][6];
    double a0[6] = {0,0,0,-pm->grav[0],-pm->grav[1],-pm->grav[2]};
    for (uint32_t i = 0u; i < nl; i++) {
        d_rel_pose(pm, i, q, Rr[i], pr[i]);
        int p = pm->parent[i], d = pm->dof[i];
        uint32_t jt = pm->joint[i];
        double vj[6] = {0}, aj[6] = {0};
        if (jt <= 5u) { vj[jt]=qd[d]; aj[jt]=qdd[d]; }
        else if (jt == 7u) { for(int k=0;k<6;k++){vj[k]=qd[d+k]; aj[k]=qdd[d+k];} }
        if (p < 0) {
            memcpy(v[i], vj, 6*sizeof(double));
            d_xm(Rr[i], pr[i], a0, a[i]);
            for (int k=0;k<6;k++) a[i][k]+=aj[k];
        } else {
            double vp[6], ap[6], cx[6];
            d_xm(Rr[i], pr[i], v[p], vp);
            for (int k=0;k<6;k++) v[i][k]=vp[k]+vj[k];
            d_xm(Rr[i], pr[i], a[p], ap);
            d_crm6(v[i], vj, cx);
            for (int k=0;k<6;k++) a[i][k]=ap[k]+cx[k]+aj[k];
        }
        double Ia[6], Iv[6], vxIv[6];
        d_i6v(pm->I6[i], a[i], Ia);
        d_i6v(pm->I6[i], v[i], Iv);
        d_crf6(v[i], Iv, vxIv);
        for (int k=0;k<6;k++) f[i][k]=Ia[k]+vxIv[k];
    }
    for (int i = (int)nl - 1; i >= 0; i--) {
        uint32_t jt = pm->joint[i]; int d = pm->dof[i];
        if (jt <= 5u) tau_out[d] = f[i][jt] + pm->arm[i]*qdd[d] + pm->damp[i]*qd[d];
        else if (jt == 7u) for(int k=0;k<6;k++) tau_out[d+k]=f[i][k]+pm->arm[i]*qdd[d+k]+pm->damp[i]*qd[d+k];
        int p = pm->parent[i];
        if (p >= 0) {
            double fp[6]; d_xf(Rr[i], pr[i], f[i], fp);
            for (int k=0;k<6;k++) f[p][k]+=fp[k];
        }
    }
}

static void ref_crba_d(const rvs_prep_d *pm, const float *q_f, double *M_out)
{
    const uint32_t nl = pm->nl, nd = pm->nd;
    double q[64];
    for (uint32_t i = 0u; i < nd; i++) q[i] = q_f[i];
    double Rr[64][9], pr[64][3], Ic[64][36];
    for (uint32_t i = 0u; i < nl; i++) {
        d_rel_pose(pm, i, q, Rr[i], pr[i]);
        memcpy(Ic[i], pm->I6[i], 36*sizeof(double));
    }
    memset(M_out, 0, (size_t)nd * nd * sizeof(double));
    for (int i = (int)nl - 1; i >= 0; i--) {
        int p = pm->parent[i];
        if (p >= 0) d_xform_I6_add(Rr[i], pr[i], Ic[i], Ic[p]);
    }
    for (uint32_t i = 0u; i < nl; i++) {
        uint32_t jt = pm->joint[i]; int di = pm->dof[i];
        if (jt <= 5u) {
            double F[6];
            for (int r=0;r<6;r++) F[r]=Ic[i][r*6+jt];
            M_out[di*nd+di] = F[jt] + pm->arm[i];
            int j = (int)i;
            while (pm->parent[j] >= 0) {
                double Fp[6]; d_xf(Rr[j], pr[j], F, Fp); memcpy(F, Fp, 6*sizeof(double));
                j = pm->parent[j]; uint32_t jtj = pm->joint[j]; int dj = pm->dof[j];
                if (jtj <= 5u) M_out[di*nd+dj] = M_out[dj*nd+di] = F[jtj];
                else if (jtj == 7u) for(int k=0;k<6;k++) M_out[di*nd+dj+k]=M_out[(dj+k)*nd+di]=F[k];
            }
        } else if (jt == 7u) {
            for (int r=0;r<6;r++) for (int c=0;c<6;c++)
                M_out[(di+r)*nd+(di+c)] = Ic[i][r*6+c] + (r==c ? pm->arm[i] : 0.0);
        }
    }
}

static void d_chol_fac(const double *A, double *L, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = A[i*n+j];
            for (uint32_t k = 0u; k < j; k++) s -= L[i*n+k]*L[j*n+k];
            L[i*n+j] = (i == j) ? sqrt(s) : (s / L[j*n+j]);
        }
        for (uint32_t j = i + 1u; j < n; j++) L[i*n+j] = 0.0;
    }
}
static void d_chol_sl(const double *L, const double *b, double *y, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        double s = b[i];
        for (uint32_t k = 0u; k < i; k++) s -= L[i*n+k]*y[k];
        y[i] = s / L[i*n+i];
    }
}
static void d_chol_slt(const double *L, const double *y, double *x, uint32_t n)
{
    for (int i = (int)n - 1; i >= 0; i--) {
        double s = y[i];
        for (uint32_t k = (uint32_t)i + 1u; k < n; k++) s -= L[k*n+i]*x[k];
        x[i] = s / L[i*n+i];
    }
}

static void ref_aba_d(const rvs_prep_d *pm, const float *q_f, const float *qd_f,
                      const float *tau_f, double *qdd_out)
{
    const uint32_t nd = pm->nd;
    float zeros[64] = {0};
    double bias[64], M[64*64], L[64*64], rhs[64], y[64];
    ref_rnea_d(pm, q_f, qd_f, zeros, bias);
    ref_crba_d(pm, q_f, M);
    for (uint32_t i = 0u; i < nd; i++) rhs[i] = (double)tau_f[i] - bias[i];
    d_chol_fac(M, L, nd);
    d_chol_sl(L, rhs, y, nd);
    d_chol_slt(L, y, qdd_out, nd);
}

static void ref_contact_d(const rvs_prep_d *pm,
                          const bm_robotics_contact_params *cp,
                          const float *q_in, const float *qd_in,
                          const float *tau_in, double *q_out, double *qd_out)
{
    const uint32_t nl = pm->nl, nd = pm->nd;
    double qc[64], qdc[64], qdd[64], qds[64];
    for (uint32_t d = 0u; d < nd; d++) { qc[d]=q_in[d]; qdc[d]=qd_in[d]; }
    double Rw[64][9], pw[64][3], M[64*64], L[64*64];
    double Jc[48*64], Y[48*64], W[48*48], rhs[48], lam[48];
    const double n_p[3] = {cp->plane_normal[0], cp->plane_normal[1], cp->plane_normal[2]};
    double ref_v[3] = {fabs(n_p[0]) < 0.9 ? 1.0 : 0.0, fabs(n_p[0]) < 0.9 ? 0.0 : 1.0, 0.0};
    double t1[3], t2[3];
    d_c3(ref_v, n_p, t1);
    double tl = sqrt(t1[0]*t1[0]+t1[1]*t1[1]+t1[2]*t1[2]);
    t1[0]/=tl; t1[1]/=tl; t1[2]/=tl;
    d_c3(n_p, t1, t2);

    for (uint32_t step = 0u; step < cp->n_steps; step++) {
        // Double FK + ABA via CRBA+RNEA(0)
        float qf[64], qdf[64];
        for (uint32_t d = 0u; d < nd; d++) { qf[d]=(float)qc[d]; qdf[d]=(float)qdc[d]; }
        // Exact pure-double RNEA(0) & CRBA using qc, qdc directly:
        double Rr[64][9], pr[64][3], v[64][6], a[64][6], f[64][6], Ic[64][36], bias[64];
        double a0[6] = {0,0,0,-pm->grav[0],-pm->grav[1],-pm->grav[2]};
        for (uint32_t i = 0u; i < nl; i++) {
            d_rel_pose(pm, i, qc, Rr[i], pr[i]);
            int p = pm->parent[i], d = pm->dof[i];
            if (p < 0) { memcpy(Rw[i], Rr[i], 9*sizeof(double)); memcpy(pw[i], pr[i], 3*sizeof(double)); }
            else {
                d_m3m(Rw[p], Rr[i], Rw[i]);
                double rp[3]; d_m3v(Rw[p], pr[i], rp);
                for (int k=0;k<3;k++) pw[i][k]=pw[p][k]+rp[k];
            }
            uint32_t jt = pm->joint[i];
            double vj[6] = {0};
            if (jt <= 5u) vj[jt]=qdc[d];
            else if (jt == 7u) for(int k=0;k<6;k++) vj[k]=qdc[d+k];
            if (p < 0) { memcpy(v[i], vj, 6*sizeof(double)); d_xm(Rr[i], pr[i], a0, a[i]); }
            else {
                double vp[6], ap[6], cx[6];
                d_xm(Rr[i], pr[i], v[p], vp); for(int k=0;k<6;k++) v[i][k]=vp[k]+vj[k];
                d_xm(Rr[i], pr[i], a[p], ap); d_crm6(v[i], vj, cx);
                for (int k=0;k<6;k++) a[i][k]=ap[k]+cx[k];
            }
            double Ia[6], Iv[6], vxIv[6];
            d_i6v(pm->I6[i], a[i], Ia); d_i6v(pm->I6[i], v[i], Iv); d_crf6(v[i], Iv, vxIv);
            for (int k=0;k<6;k++) f[i][k]=Ia[k]+vxIv[k];
            memcpy(Ic[i], pm->I6[i], 36*sizeof(double));
        }
        for (int i = (int)nl - 1; i >= 0; i--) {
            uint32_t jt = pm->joint[i]; int d = pm->dof[i];
            if (jt <= 5u) bias[d] = f[i][jt] + pm->damp[i]*qdc[d];
            else if (jt == 7u) for(int k=0;k<6;k++) bias[d+k]=f[i][k]+pm->damp[i]*qdc[d+k];
            int p = pm->parent[i];
            if (p >= 0) {
                double fp[6]; d_xf(Rr[i], pr[i], f[i], fp);
                for (int k=0;k<6;k++) f[p][k]+=fp[k];
                d_xform_I6_add(Rr[i], pr[i], Ic[i], Ic[p]);
            }
        }
        memset(M, 0, (size_t)nd * nd * sizeof(double));
        for (uint32_t i = 0u; i < nl; i++) {
            uint32_t jt = pm->joint[i]; int di = pm->dof[i];
            if (jt <= 5u) {
                double F[6]; for(int r=0;r<6;r++) F[r]=Ic[i][r*6+jt];
                M[di*nd+di] = F[jt] + pm->arm[i];
                int j = (int)i;
                while (pm->parent[j] >= 0) {
                    double Fp[6]; d_xf(Rr[j], pr[j], F, Fp); memcpy(F, Fp, 6*sizeof(double));
                    j = pm->parent[j]; uint32_t jtj = pm->joint[j]; int dj = pm->dof[j];
                    if (jtj <= 5u) M[di*nd+dj] = M[dj*nd+di] = F[jtj];
                    else if (jtj == 7u) for(int k=0;k<6;k++) M[di*nd+dj+k]=M[(dj+k)*nd+di]=F[k];
                }
            } else if (jt == 7u) {
                for (int r=0;r<6;r++) for (int c=0;c<6;c++)
                    M[(di+r)*nd+(di+c)] = Ic[i][r*6+c] + (r==c ? pm->arm[i] : 0.0);
            }
        }
        d_chol_fac(M, L, nd);
        double rhs_a[64], ya[64];
        for (uint32_t d=0u;d<nd;d++) rhs_a[d] = (double)tau_in[d] - bias[d];
        d_chol_sl(L, rhs_a, ya, nd);
        d_chol_slt(L, ya, qdd, nd);
        for (uint32_t d=0u;d<nd;d++) qds[d] = qdc[d] + (double)cp->dt * qdd[d];

        uint32_t n_act = 0u, act_idx[16];
        double act_phi[16], act_mu[16], act_pk[16][3];
        for (uint32_t s = 0u; s < cp->n_spheres; s++) {
            uint32_t li = cp->spheres[s].link_idx;
            double lp[3] = {cp->spheres[s].local_pos[0], cp->spheres[s].local_pos[1], cp->spheres[s].local_pos[2]};
            double lw[3], pc[3];
            d_m3v(Rw[li], lp, lw);
            for (int k=0;k<3;k++) pc[k] = pw[li][k] + lw[k];
            double phi = n_p[0]*pc[0] + n_p[1]*pc[1] + n_p[2]*pc[2] - cp->plane_offset - cp->spheres[s].radius;
            if (phi <= cp->contact_margin) {
                act_idx[n_act] = s; act_phi[n_act] = phi; act_mu[n_act] = cp->spheres[s].mu;
                for (int k=0;k<3;k++) act_pk[n_act][k] = pc[k] - cp->spheres[s].radius * n_p[k];
                n_act++;
            }
        }
        if (n_act > 0u) {
            uint32_t nc3 = n_act * 3u;
            memset(Jc, 0, (size_t)nc3 * nd * sizeof(double));
            for (uint32_t a_i = 0u; a_i < n_act; a_i++) {
                uint32_t li = cp->spheres[act_idx[a_i]].link_idx;
                uint32_t r0 = a_i * 3u;
                int cur = (int)li;
                while (cur >= 0) {
                    uint32_t k = (uint32_t)cur, jt = pm->joint[k]; int dk = pm->dof[k];
                    if (jt <= 2u) {
                        double aw[3] = {Rw[k][jt], Rw[k][3+jt], Rw[k][6+jt]};
                        double rv[3] = {act_pk[a_i][0]-pw[k][0], act_pk[a_i][1]-pw[k][1], act_pk[a_i][2]-pw[k][2]};
                        double vl[3]; d_c3(aw, rv, vl);
                        Jc[(r0+0)*nd+dk]=n_p[0]*vl[0]+n_p[1]*vl[1]+n_p[2]*vl[2];
                        Jc[(r0+1)*nd+dk]=t1[0]*vl[0]+t1[1]*vl[1]+t1[2]*vl[2];
                        Jc[(r0+2)*nd+dk]=t2[0]*vl[0]+t2[1]*vl[1]+t2[2]*vl[2];
                    } else if (jt == 7u) {
                        double rv[3] = {act_pk[a_i][0]-pw[k][0], act_pk[a_i][1]-pw[k][1], act_pk[a_i][2]-pw[k][2]};
                        for (int ax=0;ax<3;ax++) {
                            double col[3] = {Rw[k][ax], Rw[k][3+ax], Rw[k][6+ax]}, vl[3];
                            d_c3(col, rv, vl);
                            Jc[(r0+0)*nd+dk+ax]=n_p[0]*vl[0]+n_p[1]*vl[1]+n_p[2]*vl[2];
                            Jc[(r0+1)*nd+dk+ax]=t1[0]*vl[0]+t1[1]*vl[1]+t1[2]*vl[2];
                            Jc[(r0+2)*nd+dk+ax]=t2[0]*vl[0]+t2[1]*vl[1]+t2[2]*vl[2];
                            Jc[(r0+0)*nd+dk+3+ax]=n_p[0]*col[0]+n_p[1]*col[1]+n_p[2]*col[2];
                            Jc[(r0+1)*nd+dk+3+ax]=t1[0]*col[0]+t1[1]*col[1]+t1[2]*col[2];
                            Jc[(r0+2)*nd+dk+3+ax]=t2[0]*col[0]+t2[1]*col[1]+t2[2]*col[2];
                        }
                    }
                    cur = pm->parent[k];
                }
            }
            for (uint32_t r = 0u; r < nc3; r++) {
                d_chol_sl(L, Jc + r*nd, Y + r*nd, nd);
                double vf = 0.0;
                for (uint32_t d=0u;d<nd;d++) vf += Jc[r*nd+d]*qds[d];
                if ((r % 3u) == 0u) {
                    uint32_t a_i = r / 3u;
                    double vp = 0.0; for (uint32_t d=0u;d<nd;d++) vp += Jc[r*nd+d]*qdc[d];
                    double bias_c = 0.0;
                    if (act_phi[a_i] < 0.0 && cp->erp > 0.0f) bias_c += ((double)cp->erp / cp->dt) * act_phi[a_i];
                    if (vp < -(double)cp->restitution_thresh && cp->spheres[act_idx[a_i]].restitution > 0.0f)
                        bias_c += (double)cp->spheres[act_idx[a_i]].restitution * vp;
                    vf += bias_c;
                }
                rhs[r] = vf; lam[r] = 0.0;
            }
            for (uint32_t r=0u;r<nc3;r++) for (uint32_t c=0u;c<=r;c++) {
                double s = (r==c) ? (double)cp->cfm : 0.0;
                for (uint32_t d=0u;d<nd;d++) s += Y[r*nd+d]*Y[c*nd+d];
                W[r*nc3+c] = W[c*nc3+r] = s;
            }
            for (uint32_t it=0u;it<cp->pgs_iters;it++) {
                for (uint32_t a_i=0u;a_i<n_act;a_i++) {
                    uint32_t r0 = a_i*3u;
                    if (W[r0*nc3+r0] > 1e-12) {
                        double res = rhs[r0];
                        for (uint32_t j=0u;j<nc3;j++) res += W[r0*nc3+j]*lam[j];
                        lam[r0] = fmax(0.0, lam[r0] - res/W[r0*nc3+r0]);
                    }
                    double lim = act_mu[a_i] * lam[r0];
                    if (lim <= 0.0) { lam[r0+1]=0.0; lam[r0+2]=0.0; }
                    else {
                        uint32_t r1=r0+1u, r2=r0+2u;
                        if (W[r1*nc3+r1] > 1e-12) {
                            double res1=rhs[r1]; for(uint32_t j=0u;j<nc3;j++) res1+=W[r1*nc3+j]*lam[j];
                            lam[r1] -= res1 / W[r1*nc3+r1];
                        }
                        if (W[r2*nc3+r2] > 1e-12) {
                            double res2=rhs[r2]; for(uint32_t j=0u;j<nc3;j++) res2+=W[r2*nc3+j]*lam[j];
                            lam[r2] -= res2 / W[r2*nc3+r2];
                        }
                        double mag = hypot(lam[r1], lam[r2]);
                        if (mag > lim) { lam[r1]*=lim/mag; lam[r2]*=lim/mag; }
                    }
                }
            }
            double ti[64] = {0}, y2[64], dqd[64];
            for (uint32_t r=0u;r<nc3;r++) for(uint32_t d=0u;d<nd;d++) ti[d]+=Jc[r*nd+d]*lam[r];
            d_chol_sl(L, ti, y2, nd); d_chol_slt(L, y2, dqd, nd);
            for (uint32_t d=0u;d<nd;d++) qdc[d] = qds[d] + dqd[d];
        } else {
            memcpy(qdc, qds, nd*sizeof(double));
        }
        for (uint32_t i=0u;i<nl;i++) {
            uint32_t jt = pm->joint[i]; int d = pm->dof[i];
            if (jt <= 5u) qc[d] += (double)cp->dt * qdc[d];
            else if (jt == 7u) {
                double RJ[9], dR[9], Rn[9], wdt[3] = {cp->dt*qdc[d], cp->dt*qdc[d+1], cp->dt*qdc[d+2]}, vw[3];
                d_exp3(qc+d, RJ); d_exp3(wdt, dR); d_m3m(RJ, dR, Rn); d_log3(Rn, qc+d);
                d_m3v(RJ, qdc+d+3, vw);
                qc[d+3]+=cp->dt*vw[0]; qc[d+4]+=cp->dt*vw[1]; qc[d+5]+=cp->dt*vw[2];
            }
        }
        (void)qf; (void)qdf;
    }
    memcpy(q_out, qc, nd*sizeof(double));
    memcpy(qd_out, qdc, nd*sizeof(double));
}

static void ref_ilqr_d(const bm_robotics_ilqr_params *ip, const float *Af,
                       const float *Bf, const float *df, const float *Qf,
                       const float *Rf, const float *Qff, const float *x0f,
                       const float *xrf, const float *uif, const float *uminf,
                       const float *umaxf, double *xo, double *uo, double *ws)
{
    const uint32_t nx = ip->n_x, nu = ip->n_u, T = ip->horizon;
    const uint32_t h_nx = nx >> 1;
    const int is_nl = (ip->dyn_type == BM_ROBOTICS_ILQR_DYN_NONLINEAR);
    double A[32*32], B[32*16], dv[32], Q[32], R[16], Qfv[32], umin[16], umax[16];
    for (uint32_t k=0u;k<nx*nx;k++) A[k]=Af[k];
    for (uint32_t k=0u;k<nx*nu;k++) B[k]=Bf[k];
    for (uint32_t i=0u;i<nx;i++) { dv[i]=df?df[i]:0.0; Q[i]=Qf[i]; Qfv[i]=Qff[i]; }
    for (uint32_t m=0u;m<nu;m++) { R[m]=Rf[m]; umin[m]=uminf?uminf[m]:-1e30; umax[m]=umaxf?umaxf[m]:1e30; }

    double *uc = ws, *xc = uc + T*nu, *ut = xc + (T+1u)*nx, *xt = ut + T*nu;
    double *ks = xt + (T+1u)*nx, *Ks = ks + T*nu;
    for (uint32_t i=0u;i<nx;i++) xc[i] = x0f[i];
    double Jc = 0.0;
    for (uint32_t t=0u;t<T;t++) {
        for (uint32_t m=0u;m<nu;m++) {
            double v = uif[t*nu+m];
            if (uminf) v = fmax(umin[m], fmin(umax[m], v));
            uc[t*nu+m] = v; Jc += 0.5*R[m]*v*v;
        }
        for (uint32_t i=0u;i<nx;i++) {
            double e = xc[t*nx+i] - (xrf ? (double)xrf[t*nx+i] : 0.0);
            Jc += 0.5*Q[i]*e*e;
            double s = dv[i];
            for (uint32_t j=0u;j<nx;j++) s += A[i*nx+j]*xc[t*nx+j];
            for (uint32_t m=0u;m<nu;m++) s += B[i*nu+m]*uc[t*nu+m];
            if (is_nl) s += ip->g_nl*sin(xc[t*nx+((i+h_nx)%nx)]) + ip->c_nl*tanh(xc[t*nx+i]);
            xc[(t+1u)*nx+i] = s;
        }
    }
    for (uint32_t i=0u;i<nx;i++) {
        double e = xc[T*nx+i] - (xrf ? (double)xrf[T*nx+i] : 0.0);
        Jc += 0.5*Qfv[i]*e*e;
    }

    double reg = ip->reg_init;
    double Vx[32], Vxx[32*32], Fx[32*32], txx[32*32], tux[16*32];
    double Qx[32], Qu[16], Qxx[32*32], Qux[16*32], Quu[16*16], Qeff[16*16], Lu[16*16];
    static const double alphas[6] = {1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125};
    for (uint32_t iter = 0u; iter < ip->max_iters; iter++) {
        int ok = 0;
        for (uint32_t r = 0u; r < 8u; r++) {
            memset(Vxx, 0, sizeof Vxx);
            for (uint32_t i=0u;i<nx;i++) {
                Vx[i] = Qfv[i]*(xc[T*nx+i] - (xrf?(double)xrf[T*nx+i]:0.0));
                Vxx[i*nx+i] = Qfv[i];
            }
            ok = 1;
            for (int tt=(int)T-1; tt>=0; tt--) {
                uint32_t t = (uint32_t)tt;
                memcpy(Fx, A, nx*nx*sizeof(double));
                if (is_nl) {
                    for (uint32_t i=0u;i<nx;i++) {
                        uint32_t p = (i+h_nx)%nx;
                        Fx[i*nx+p] += ip->g_nl * cos(xc[t*nx+p]);
                        double th = tanh(xc[t*nx+i]);
                        Fx[i*nx+i] += ip->c_nl * (1.0 - th*th);
                    }
                }
                for (uint32_t j=0u;j<nx;j++) {
                    double s = Q[j]*(xc[t*nx+j] - (xrf?(double)xrf[t*nx+j]:0.0));
                    for (uint32_t i=0u;i<nx;i++) s += Fx[i*nx+j]*Vx[i];
                    Qx[j] = s;
                }
                for (uint32_t m=0u;m<nu;m++) {
                    double s = R[m]*uc[t*nu+m];
                    for (uint32_t i=0u;i<nx;i++) s += B[i*nu+m]*Vx[i];
                    Qu[m] = s;
                }
                for (uint32_t i=0u;i<nx;i++) for (uint32_t j=0u;j<nx;j++) {
                    double s=0.0; for (uint32_t k=0u;k<nx;k++) s+=Vxx[i*nx+k]*Fx[k*nx+j];
                    txx[i*nx+j]=s;
                }
                for (uint32_t i=0u;i<nx;i++) for (uint32_t j=0u;j<=i;j++) {
                    double s=(i==j)?Q[i]:0.0; for(uint32_t k=0u;k<nx;k++) s+=Fx[k*nx+i]*txx[k*nx+j];
                    Qxx[i*nx+j]=Qxx[j*nx+i]=s;
                }
                for (uint32_t m=0u;m<nu;m++) for (uint32_t j=0u;j<nx;j++) {
                    double s=0.0; for(uint32_t k=0u;k<nx;k++) s+=B[k*nu+m]*txx[k*nx+j];
                    Qux[m*nx+j]=s;
                    double s2=0.0; for(uint32_t k=0u;k<nx;k++) s2+=B[k*nu+m]*Vxx[k*nx+j];
                    tux[m*nx+j]=s2;
                }
                for (uint32_t m=0u;m<nu;m++) for (uint32_t l=0u;l<=m;l++) {
                    double s=(m==l)?R[m]:0.0; for(uint32_t k=0u;k<nx;k++) s+=tux[m*nx+k]*B[k*nu+l];
                    Quu[m*nu+l]=Quu[l*nu+m]=s;
                }
                uint32_t cm = 0u;
                if (uminf) {
                    for (uint32_t m=0u;m<nu;m++)
                        if ((uc[t*nu+m]<=umin[m]+1e-6 && Qu[m]>0.0) || (uc[t*nu+m]>=umax[m]-1e-6 && Qu[m]<0.0))
                            cm |= (1u<<m);
                }
                for (uint32_t m=0u;m<nu;m++) for (uint32_t l=0u;l<nu;l++)
                    Qeff[m*nu+l] = (((cm>>m)|(cm>>l))&1u) ? (m==l?1.0:0.0) : (Quu[m*nu+l]+(m==l?reg:0.0));
                int c_ok = 1;
                for (uint32_t i=0u;i<nu && c_ok;i++) {
                    for (uint32_t j=0u;j<=i;j++) {
                        double s=Qeff[i*nu+j]; for(uint32_t k=0u;k<j;k++) s-=Lu[i*nu+k]*Lu[j*nu+k];
                        if (i==j) { if (!(s>1e-12)) { c_ok=0; break; } Lu[i*nu+j]=sqrt(s); }
                        else Lu[i*nu+j]=s/Lu[j*nu+j];
                    }
                    for (uint32_t j=i+1u;j<nu;j++) Lu[i*nu+j]=0.0;
                }
                if (!c_ok) { ok = 0; break; }
                double rhs[16], yv[16], sv[16];
                double *kt = ks + t*nu, *Kt = Ks + t*nu*nx;
                for (uint32_t m=0u;m<nu;m++) rhs[m] = ((cm>>m)&1u)?0.0:-Qu[m];
                d_chol_sl(Lu, rhs, yv, nu); d_chol_slt(Lu, yv, kt, nu);
                for (uint32_t j=0u;j<nx;j++) {
                    for (uint32_t m=0u;m<nu;m++) rhs[m] = ((cm>>m)&1u)?0.0:-Qux[m*nx+j];
                    d_chol_sl(Lu, rhs, yv, nu); d_chol_slt(Lu, yv, sv, nu);
                    for (uint32_t m=0u;m<nu;m++) Kt[m*nx+j] = sv[m];
                }
                double Qk[16], QK[16*32];
                for (uint32_t m=0u;m<nu;m++) {
                    double s=Qu[m]; for(uint32_t l=0u;l<nu;l++) s+=Quu[m*nu+l]*kt[l];
                    Qk[m]=s;
                    for (uint32_t j=0u;j<nx;j++) {
                        double s2=0.0; for(uint32_t l=0u;l<nu;l++) s2+=Quu[m*nu+l]*Kt[l*nx+j];
                        QK[m*nx+j]=s2;
                    }
                }
                for (uint32_t i=0u;i<nx;i++) {
                    double s=Qx[i]; for(uint32_t m=0u;m<nu;m++) s+=Kt[m*nx+i]*Qk[m]+Qux[m*nx+i]*kt[m];
                    Vx[i]=s;
                }
                for (uint32_t i=0u;i<nx;i++) for (uint32_t j=0u;j<=i;j++) {
                    double s=Qxx[i*nx+j];
                    for (uint32_t m=0u;m<nu;m++)
                        s += Kt[m*nx+i]*QK[m*nx+j] + Kt[m*nx+i]*Qux[m*nx+j] + Qux[m*nx+i]*Kt[m*nx+j];
                    Vxx[i*nx+j]=Vxx[j*nx+i]=s;
                }
            }
            if (ok) break;
            reg = fmax(reg*10.0, fmax((double)ip->reg_min, 1e-4));
            if (reg > ip->reg_max) break;
        }
        if (!ok) break;
        int acc = 0; double Jp = Jc;
        for (int ai=0;ai<6;ai++) {
            double al = alphas[ai], Jn = 0.0;
            for (uint32_t i=0u;i<nx;i++) xt[i] = x0f[i];
            for (uint32_t t=0u;t<T;t++) {
                for (uint32_t m=0u;m<nu;m++) {
                    double v = uc[t*nu+m] + al*ks[t*nu+m];
                    for (uint32_t j=0u;j<nx;j++) v += Ks[(t*nu+m)*nx+j]*(xt[t*nx+j]-xc[t*nx+j]);
                    if (uminf) v = fmax(umin[m], fmin(umax[m], v));
                    ut[t*nu+m] = v; Jn += 0.5*R[m]*v*v;
                }
                for (uint32_t i=0u;i<nx;i++) {
                    double e = xt[t*nx+i] - (xrf?(double)xrf[t*nx+i]:0.0);
                    Jn += 0.5*Q[i]*e*e;
                    double s = dv[i];
                    for (uint32_t j=0u;j<nx;j++) s += A[i*nx+j]*xt[t*nx+j];
                    for (uint32_t m=0u;m<nu;m++) s += B[i*nu+m]*ut[t*nu+m];
                    if (is_nl) s += ip->g_nl*sin(xt[t*nx+((i+h_nx)%nx)]) + ip->c_nl*tanh(xt[t*nx+i]);
                    xt[(t+1u)*nx+i] = s;
                }
            }
            for (uint32_t i=0u;i<nx;i++) {
                double e = xt[T*nx+i] - (xrf?(double)xrf[T*nx+i]:0.0);
                Jn += 0.5*Qfv[i]*e*e;
            }
            if (Jn <= Jc) {
                memcpy(xc, xt, (T+1u)*nx*sizeof(double));
                memcpy(uc, ut, T*nu*sizeof(double));
                Jc = Jn; acc = 1; reg = fmax(reg*0.25, (double)ip->reg_min); break;
            }
        }
        if (acc) { if (fabs(Jp - Jc) <= ip->tol*(1.0 + fabs(Jc))) break; }
        else { reg = fmax(reg*10.0, fmax((double)ip->reg_min, 1e-4)); if (reg >= ip->reg_max) break; }
    }
    memcpy(xo, xc, (T+1u)*nx*sizeof(double));
    memcpy(uo, uc, T*nu*sizeof(double));
}


// ---------------------------------------------------------------------------
// Zero-Malloc Float32 CPU / GCD-10C / Accelerate-$NEWLAPACK Baselines
// ---------------------------------------------------------------------------

static inline void f_c3(const float a[3], const float b[3], float o[3])
{
    o[0] = a[1]*b[2] - a[2]*b[1];
    o[1] = a[2]*b[0] - a[0]*b[2];
    o[2] = a[0]*b[1] - a[1]*b[0];
}
static inline void f_m3v(const float R[9], const float v[3], float o[3])
{
    o[0] = R[0]*v[0] + R[1]*v[1] + R[2]*v[2];
    o[1] = R[3]*v[0] + R[4]*v[1] + R[5]*v[2];
    o[2] = R[6]*v[0] + R[7]*v[1] + R[8]*v[2];
}
static inline void f_m3tv(const float R[9], const float v[3], float o[3])
{
    o[0] = R[0]*v[0] + R[3]*v[1] + R[6]*v[2];
    o[1] = R[1]*v[0] + R[4]*v[1] + R[7]*v[2];
    o[2] = R[2]*v[0] + R[5]*v[1] + R[8]*v[2];
}
static inline void f_m3m(const float A[9], const float B[9], float C[9])
{
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            C[r*3+c] = A[r*3]*B[c] + A[r*3+1]*B[3+c] + A[r*3+2]*B[6+c];
        }
    }
}
static inline void f_exp3(const float r[3], float R[9])
{
    float th2 = r[0]*r[0] + r[1]*r[1] + r[2]*r[2];
    float th = sqrtf(th2);
    float A = th2 < 1e-6f ? (1.0f - th2 / 6.0f) : sinf(th) / th;
    float B = th2 < 1e-6f ? (0.5f - th2 / 24.0f) : (1.0f - cosf(th)) / th2;
    float xx = r[0]*r[0], yy = r[1]*r[1], zz = r[2]*r[2];
    float xy = r[0]*r[1], xz = r[0]*r[2], yz = r[1]*r[2];
    R[0] = 1.0f - B*(yy+zz); R[1] = B*xy - A*r[2]; R[2] = B*xz + A*r[1];
    R[3] = B*xy + A*r[2]; R[4] = 1.0f - B*(xx+zz); R[5] = B*yz - A*r[0];
    R[6] = B*xz - A*r[1]; R[7] = B*yz + A*r[0]; R[8] = 1.0f - B*(xx+yy);
}
static inline void f_log3(const float R[9], float r[3])
{
    float c = 0.5f * (R[0] + R[4] + R[8] - 1.0f);
    if (c > 1.0f) c = 1.0f;
    if (c < -1.0f) c = -1.0f;
    float th = acosf(c);
    float sc = th < 1e-4f ? (0.5f + th*th / 12.0f) : (th / (2.0f * sinf(th)));
    r[0] = sc * (R[7] - R[5]);
    r[1] = sc * (R[2] - R[6]);
    r[2] = sc * (R[3] - R[1]);
}
static void f_rel_pose(const rvs_prep_f *p, uint32_t i, const float *q,
                       float Rr[9], float pr[3])
{
    uint32_t jt = p->joint[i];
    int d = p->dof[i];
    if (jt <= 2u) {
        float c = cosf(q[d]), s = sinf(q[d]), RJ[9] = {0};
        if (jt == 0u) { RJ[0]=1; RJ[4]=c; RJ[5]=-s; RJ[7]=s; RJ[8]=c; }
        else if (jt == 1u) { RJ[0]=c; RJ[2]=s; RJ[4]=1; RJ[6]=-s; RJ[8]=c; }
        else { RJ[0]=c; RJ[1]=-s; RJ[3]=s; RJ[4]=c; RJ[8]=1; }
        f_m3m(p->RT[i], RJ, Rr);
        memcpy(pr, p->pT[i], 3 * sizeof(float));
    } else if (jt <= 5u) {
        int ax = (int)jt - 3;
        memcpy(Rr, p->RT[i], 9 * sizeof(float));
        for (int r = 0; r < 3; r++) pr[r] = p->pT[i][r] + p->RT[i][r*3+ax]*q[d];
    } else if (jt == 7u) {
        float RJ[9], rp[3];
        f_exp3(q + d, RJ);
        f_m3m(p->RT[i], RJ, Rr);
        f_m3v(p->RT[i], q + d + 3, rp);
        for (int r = 0; r < 3; r++) pr[r] = p->pT[i][r] + rp[r];
    } else {
        memcpy(Rr, p->RT[i], 9 * sizeof(float));
        memcpy(pr, p->pT[i], 3 * sizeof(float));
    }
}
static inline void f_xm(const float R[9], const float p[3], const float vp[6], float vc[6])
{
    float pxw[3], us[3];
    f_c3(p, vp, pxw);
    us[0] = vp[3] - pxw[0]; us[1] = vp[4] - pxw[1]; us[2] = vp[5] - pxw[2];
    f_m3tv(R, vp, vc);
    f_m3tv(R, us, vc + 3);
}
static inline void f_xf(const float R[9], const float p[3], const float fc[6], float fp[6])
{
    float rn[3], rl[3], pxl[3];
    f_m3v(R, fc, rn);
    f_m3v(R, fc + 3, rl);
    f_c3(p, rl, pxl);
    fp[0] = rn[0] + pxl[0]; fp[1] = rn[1] + pxl[1]; fp[2] = rn[2] + pxl[2];
    fp[3] = rl[0]; fp[4] = rl[1]; fp[5] = rl[2];
}
static inline void f_crm6(const float a[6], const float b[6], float o[6])
{
    float c0[3], c1[3], c2[3];
    f_c3(a, b, c0); f_c3(a, b + 3, c1); f_c3(a + 3, b, c2);
    o[0] = c0[0]; o[1] = c0[1]; o[2] = c0[2];
    o[3] = c1[0] + c2[0]; o[4] = c1[1] + c2[1]; o[5] = c1[2] + c2[2];
}
static inline void f_crf6(const float v[6], const float f[6], float o[6])
{
    float c0[3], c1[3], c2[3];
    f_c3(v, f, c0); f_c3(v + 3, f + 3, c1); f_c3(v, f + 3, c2);
    o[0] = c0[0] + c1[0]; o[1] = c0[1] + c1[1]; o[2] = c0[2] + c1[2];
    o[3] = c2[0]; o[4] = c2[1]; o[5] = c2[2];
}
static inline void f_i6v(const float I6[36], const float v[6], float o[6])
{
    for (int r = 0; r < 6; r++) {
        o[r] = I6[r*6]*v[0] + I6[r*6+1]*v[1] + I6[r*6+2]*v[2] +
               I6[r*6+3]*v[3] + I6[r*6+4]*v[4] + I6[r*6+5]*v[5];
    }
}
static void f_xform_I6_add(const float R[9], const float p[3],
                           const float Ic[36], float Ip[36])
{
    float X[36] = {0}, px[9] = {0,-p[2],p[1], p[2],0,-p[0], -p[1],p[0],0}, Rt[9], bl[9];
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) Rt[r*3+c] = R[c*3+r];
    f_m3m(Rt, px, bl);
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) {
        X[r*6+c] = Rt[r*3+c];
        X[(r+3)*6+c] = -bl[r*3+c];
        X[(r+3)*6+c+3] = Rt[r*3+c];
    }
    float T[36] = {0};
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++) {
            float s = 0.0f;
            for (int k = 0; k < 6; k++) s += Ic[r*6+k] * X[k*6+c];
            T[r*6+c] = s;
        }
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++) {
            float s = 0.0f;
            for (int k = 0; k < 6; k++) s += X[k*6+r] * T[k*6+c];
            Ip[r*6+c] += s;
        }
}
static void f_chol_fac(const float *A, float *L, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            float s = A[i*n+j];
            for (uint32_t k = 0u; k < j; k++) s -= L[i*n+k] * L[j*n+k];
            L[i*n+j] = (i == j) ? sqrtf(fmaxf(s, 1e-12f)) : (s / L[j*n+j]);
        }
        for (uint32_t j = i + 1u; j < n; j++) L[i*n+j] = 0.0f;
    }
}
static void f_chol_sl(const float *L, const float *b, float *y, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        float s = b[i];
        for (uint32_t k = 0u; k < i; k++) s -= L[i*n+k] * y[k];
        y[i] = s / L[i*n+i];
    }
}
static void f_chol_slt(const float *L, const float *y, float *x, uint32_t n)
{
    for (int i = (int)n - 1; i >= 0; i--) {
        float s = y[i];
        for (uint32_t k = (uint32_t)i + 1u; k < n; k++) s -= L[k*n+i] * x[k];
        x[i] = s / L[i*n+i];
    }
}

static void base_rnea_one(const rvs_prep_f *pm, const float *q, const float *qd,
                          const float *qdd, float *tau)
{
    const uint32_t nl = pm->nl;
    float Rr[64][9], pr[64][3], v[64][6], a[64][6], f[64][6];
    float a0[6] = {0, 0, 0, -pm->grav[0], -pm->grav[1], -pm->grav[2]};
    for (uint32_t i = 0u; i < nl; i++) {
        f_rel_pose(pm, i, q, Rr[i], pr[i]);
        int p = pm->parent[i], d = pm->dof[i];
        uint32_t jt = pm->joint[i];
        float vj[6] = {0}, aj[6] = {0};
        if (jt <= 5u) { vj[jt] = qd[d]; aj[jt] = qdd[d]; }
        else if (jt == 7u) { for (int k = 0; k < 6; k++) { vj[k] = qd[d+k]; aj[k] = qdd[d+k]; } }
        if (p < 0) {
            memcpy(v[i], vj, 6 * sizeof(float));
            f_xm(Rr[i], pr[i], a0, a[i]);
            for (int k = 0; k < 6; k++) a[i][k] += aj[k];
        } else {
            float vp[6], ap[6], cx[6];
            f_xm(Rr[i], pr[i], v[p], vp);
            for (int k = 0; k < 6; k++) v[i][k] = vp[k] + vj[k];
            f_xm(Rr[i], pr[i], a[p], ap);
            f_crm6(v[i], vj, cx);
            for (int k = 0; k < 6; k++) a[i][k] = ap[k] + cx[k] + aj[k];
        }
        float Ia[6], Iv[6], vxIv[6];
        f_i6v(pm->I6[i], a[i], Ia);
        f_i6v(pm->I6[i], v[i], Iv);
        f_crf6(v[i], Iv, vxIv);
        for (int k = 0; k < 6; k++) f[i][k] = Ia[k] + vxIv[k];
    }
    for (int i = (int)nl - 1; i >= 0; i--) {
        uint32_t jt = pm->joint[i]; int d = pm->dof[i];
        if (jt <= 5u) tau[d] = f[i][jt] + pm->arm[i]*qdd[d] + pm->damp[i]*qd[d];
        else if (jt == 7u)
            for (int k = 0; k < 6; k++)
                tau[d+k] = f[i][k] + pm->arm[i]*qdd[d+k] + pm->damp[i]*qd[d+k];
        int p = pm->parent[i];
        if (p >= 0) {
            float fp[6]; f_xf(Rr[i], pr[i], f[i], fp);
            for (int k = 0; k < 6; k++) f[p][k] += fp[k];
        }
    }
}

static void base_crba_one(const rvs_prep_f *pm, const float *q, float *M)
{
    const uint32_t nl = pm->nl, nd = pm->nd;
    float Rr[64][9], pr[64][3], Ic[64][36];
    for (uint32_t i = 0u; i < nl; i++) {
        f_rel_pose(pm, i, q, Rr[i], pr[i]);
        memcpy(Ic[i], pm->I6[i], 36 * sizeof(float));
    }
    memset(M, 0, (size_t)nd * nd * sizeof(float));
    for (int i = (int)nl - 1; i >= 0; i--) {
        int p = pm->parent[i];
        if (p >= 0) f_xform_I6_add(Rr[i], pr[i], Ic[i], Ic[p]);
    }
    for (uint32_t i = 0u; i < nl; i++) {
        uint32_t jt = pm->joint[i]; int di = pm->dof[i];
        if (jt <= 5u) {
            float F[6];
            for (int r = 0; r < 6; r++) F[r] = Ic[i][r*6+jt];
            M[di*nd+di] = F[jt] + pm->arm[i];
            int j = (int)i;
            while (pm->parent[j] >= 0) {
                float Fp[6]; f_xf(Rr[j], pr[j], F, Fp); memcpy(F, Fp, 6 * sizeof(float));
                j = pm->parent[j]; uint32_t jtj = pm->joint[j]; int dj = pm->dof[j];
                if (jtj <= 5u) M[di*nd+dj] = M[dj*nd+di] = F[jtj];
                else if (jtj == 7u)
                    for (int k = 0; k < 6; k++)
                        M[di*nd+dj+k] = M[(dj+k)*nd+di] = F[k];
            }
        } else if (jt == 7u) {
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 6; c++)
                    M[(di+r)*nd+(di+c)] = Ic[i][r*6+c] + (r == c ? pm->arm[i] : 0.0f);
        }
    }
}

static void base_aba_featherstone_one(const rvs_prep_f *pm, const float *q,
                                      const float *qd, const float *tau,
                                      float *qdd)
{
    const uint32_t nl = pm->nl;
    float Rr[64][9], pr[64][3], v[64][6], c[64][6], IA[64][36], pA[64][6];
    float U[64][6], D[64], u_s[64], L6[64][36], u6[64][6], a[64][6];
    float a0[6] = {0, 0, 0, -pm->grav[0], -pm->grav[1], -pm->grav[2]};
    for (uint32_t i = 0u; i < nl; i++) {
        f_rel_pose(pm, i, q, Rr[i], pr[i]);
        int p = pm->parent[i], d = pm->dof[i];
        uint32_t jt = pm->joint[i];
        float vj[6] = {0};
        if (jt <= 5u) vj[jt] = qd[d];
        else if (jt == 7u) for (int k = 0; k < 6; k++) vj[k] = qd[d+k];
        if (p < 0) {
            memcpy(v[i], vj, 6 * sizeof(float));
            memset(c[i], 0, 6 * sizeof(float));
        } else {
            float vp[6]; f_xm(Rr[i], pr[i], v[p], vp);
            for (int k = 0; k < 6; k++) v[i][k] = vp[k] + vj[k];
            f_crm6(v[i], vj, c[i]);
        }
        memcpy(IA[i], pm->I6[i], 36 * sizeof(float));
        float Iv[6]; f_i6v(pm->I6[i], v[i], Iv);
        f_crf6(v[i], Iv, pA[i]);
    }
    for (int i = (int)nl - 1; i >= 0; i--) {
        uint32_t jt = pm->joint[i]; int d = pm->dof[i], p = pm->parent[i];
        if (jt <= 5u) {
            for (int r = 0; r < 6; r++) U[i][r] = IA[i][r*6+jt];
            D[i] = U[i][jt] + pm->arm[i];
            u_s[i] = tau[d] - pm->damp[i]*qd[d] - pA[i][jt];
            if (p >= 0) {
                float invD = 1.0f / D[i], Ia[36], pa[6], Iac[6];
                for (int r = 0; r < 6; r++)
                    for (int col = 0; col < 6; col++)
                        Ia[r*6+col] = IA[i][r*6+col] - U[i][r]*U[i][col]*invD;
                f_i6v(Ia, c[i], Iac);
                for (int r = 0; r < 6; r++) pa[r] = pA[i][r] + Iac[r] + U[i][r]*(u_s[i]*invD);
                f_xform_I6_add(Rr[i], pr[i], Ia, IA[p]);
                float fp[6]; f_xf(Rr[i], pr[i], pa, fp);
                for (int r = 0; r < 6; r++) pA[p][r] += fp[r];
            }
        } else if (jt == 7u) {
            float Ireg[36];
            memcpy(Ireg, IA[i], 36 * sizeof(float));
            for (int k = 0; k < 6; k++) {
                Ireg[k*6+k] += pm->arm[i];
                u6[i][k] = tau[d+k] - pm->damp[i]*qd[d+k] - pA[i][k];
            }
            f_chol_fac(Ireg, L6[i], 6u);
            if (p >= 0) {
                float y[6], x[6], Ia[36], Iinv[36];
                for (int col = 0; col < 6; col++) {
                    float e[6] = {0}; e[col] = 1.0f;
                    f_chol_sl(L6[i], e, y, 6u); f_chol_slt(L6[i], y, x, 6u);
                    for (int r = 0; r < 6; r++) Iinv[r*6+col] = x[r];
                }
                float T1[36] = {0};
                for (int r = 0; r < 6; r++) for (int col = 0; col < 6; col++)
                    for (int k = 0; k < 6; k++) T1[r*6+col] += IA[i][r*6+k]*Iinv[k*6+col];
                for (int r = 0; r < 6; r++) for (int col = 0; col < 6; col++) {
                    float s = 0.0f;
                    for (int k = 0; k < 6; k++) s += T1[r*6+k]*IA[i][k*6+col];
                    Ia[r*6+col] = IA[i][r*6+col] - s;
                }
                f_chol_sl(L6[i], u6[i], y, 6u); f_chol_slt(L6[i], y, x, 6u);
                float Iax[6], Iac[6], pa[6];
                f_i6v(IA[i], x, Iax); f_i6v(Ia, c[i], Iac);
                for (int r = 0; r < 6; r++) pa[r] = pA[i][r] + Iac[r] + Iax[r];
                f_xform_I6_add(Rr[i], pr[i], Ia, IA[p]);
                float fp[6]; f_xf(Rr[i], pr[i], pa, fp);
                for (int r = 0; r < 6; r++) pA[p][r] += fp[r];
            }
        } else if (p >= 0) {
            float Iac[6], pa[6], fp[6];
            f_i6v(IA[i], c[i], Iac);
            for (int r = 0; r < 6; r++) pa[r] = pA[i][r] + Iac[r];
            f_xform_I6_add(Rr[i], pr[i], IA[i], IA[p]);
            f_xf(Rr[i], pr[i], pa, fp);
            for (int r = 0; r < 6; r++) pA[p][r] += fp[r];
        }
    }
    for (uint32_t i = 0u; i < nl; i++) {
        int p = pm->parent[i], d = pm->dof[i];
        uint32_t jt = pm->joint[i];
        float ap[6];
        if (p < 0) f_xm(Rr[i], pr[i], a0, ap);
        else {
            f_xm(Rr[i], pr[i], a[p], ap);
            for (int k = 0; k < 6; k++) ap[k] += c[i][k];
        }
        if (jt <= 5u) {
            float ua = 0.0f;
            for (int k = 0; k < 6; k++) ua += U[i][k]*ap[k];
            float qdd_i = (u_s[i] - ua) / D[i];
            qdd[d] = qdd_i;
            memcpy(a[i], ap, 6 * sizeof(float));
            a[i][jt] += qdd_i;
        } else if (jt == 7u) {
            float Ia_ap[6], rhs[6], y[6], q6[6];
            f_i6v(IA[i], ap, Ia_ap);
            for (int k = 0; k < 6; k++) rhs[k] = u6[i][k] - Ia_ap[k];
            f_chol_sl(L6[i], rhs, y, 6u);
            f_chol_slt(L6[i], y, q6, 6u);
            for (int k = 0; k < 6; k++) { qdd[d+k] = q6[k]; a[i][k] = ap[k] + q6[k]; }
        } else {
            memcpy(a[i], ap, 6 * sizeof(float));
        }
    }
}

// Accelerate $NEWLAPACK (spotrf_ + spotrs_) CRBA + RNEA(0) + Cholesky ABA
static void base_aba_accel_one(const rvs_prep_f *pm, const float *q,
                               const float *qd, const float *tau, float *qdd,
                               float *M_ws)
{
    const uint32_t nd = pm->nd;
    float zeros[64] = {0}, bias[64];
    base_rnea_one(pm, q, qd, zeros, bias);
    base_crba_one(pm, q, M_ws);
    for (uint32_t d = 0u; d < nd; d++) qdd[d] = tau[d] - bias[d];
    __LAPACK_int n = (__LAPACK_int)nd, nrhs = 1, info = 0;
    char uplo = 'U';
    spotrf_(&uplo, &n, M_ws, &n, &info);
    spotrs_(&uplo, &n, &nrhs, M_ws, &n, qdd, &n, &info);
}

static void base_contact_one(const rvs_prep_f *pm,
                             const bm_robotics_contact_params *cp,
                             const float *q_in, const float *qd_in,
                             const float *tau_in, float *q_out, float *qd_out,
                             int use_accel, float *ws)
{
    const uint32_t nl = pm->nl, nd = pm->nd;
    float qc[64], qdc[64], qdd[64], qds[64];
    memcpy(qc, q_in, nd * sizeof(float));
    memcpy(qdc, qd_in, nd * sizeof(float));
    float Rw[64][9], pw[64][3];
    float *M = ws;
    float *L = M + 64 * 64;
    float *Jc = L + 64 * 64;
    float *Y = Jc + 48 * 64;
    float *W = Y + 48 * 64;
    const float n_p[3] = {cp->plane_normal[0], cp->plane_normal[1], cp->plane_normal[2]};
    float ref_v[3] = {fabsf(n_p[0]) < 0.9f ? 1.0f : 0.0f, fabsf(n_p[0]) < 0.9f ? 0.0f : 1.0f, 0.0f};
    float t1[3], t2[3];
    f_c3(ref_v, n_p, t1);
    float tl = sqrtf(t1[0]*t1[0] + t1[1]*t1[1] + t1[2]*t1[2]);
    t1[0] /= tl; t1[1] /= tl; t1[2] /= tl;
    f_c3(n_p, t1, t2);
    char uplo = 'U';
    __LAPACK_int lnd = (__LAPACK_int)nd, nrhs1 = 1, info = 0;

    for (uint32_t step = 0u; step < cp->n_steps; step++) {
        float Rr[64][9], pr[64][3], v[64][6], a[64][6], f[64][6], Ic[64][36], bias[64];
        float a0[6] = {0, 0, 0, -pm->grav[0], -pm->grav[1], -pm->grav[2]};
        for (uint32_t i = 0u; i < nl; i++) {
            f_rel_pose(pm, i, qc, Rr[i], pr[i]);
            int p = pm->parent[i], d = pm->dof[i];
            if (p < 0) { memcpy(Rw[i], Rr[i], 9*sizeof(float)); memcpy(pw[i], pr[i], 3*sizeof(float)); }
            else {
                f_m3m(Rw[p], Rr[i], Rw[i]);
                float rp[3]; f_m3v(Rw[p], pr[i], rp);
                for (int k = 0; k < 3; k++) pw[i][k] = pw[p][k] + rp[k];
            }
            uint32_t jt = pm->joint[i];
            float vj[6] = {0};
            if (jt <= 5u) vj[jt] = qdc[d];
            else if (jt == 7u) for (int k = 0; k < 6; k++) vj[k] = qdc[d+k];
            if (p < 0) { memcpy(v[i], vj, 6*sizeof(float)); f_xm(Rr[i], pr[i], a0, a[i]); }
            else {
                float vp[6], ap[6], cx[6];
                f_xm(Rr[i], pr[i], v[p], vp); for (int k = 0; k < 6; k++) v[i][k] = vp[k] + vj[k];
                f_xm(Rr[i], pr[i], a[p], ap); f_crm6(v[i], vj, cx);
                for (int k = 0; k < 6; k++) a[i][k] = ap[k] + cx[k];
            }
            float Ia[6], Iv[6], vxIv[6];
            f_i6v(pm->I6[i], a[i], Ia); f_i6v(pm->I6[i], v[i], Iv); f_crf6(v[i], Iv, vxIv);
            for (int k = 0; k < 6; k++) f[i][k] = Ia[k] + vxIv[k];
            memcpy(Ic[i], pm->I6[i], 36 * sizeof(float));
        }
        for (int i = (int)nl - 1; i >= 0; i--) {
            uint32_t jt = pm->joint[i]; int d = pm->dof[i];
            if (jt <= 5u) bias[d] = f[i][jt] + pm->damp[i]*qdc[d];
            else if (jt == 7u) for (int k = 0; k < 6; k++) bias[d+k] = f[i][k] + pm->damp[i]*qdc[d+k];
            int p = pm->parent[i];
            if (p >= 0) {
                float fp[6]; f_xf(Rr[i], pr[i], f[i], fp);
                for (int k = 0; k < 6; k++) f[p][k] += fp[k];
                f_xform_I6_add(Rr[i], pr[i], Ic[i], Ic[p]);
            }
        }
        memset(M, 0, (size_t)nd * nd * sizeof(float));
        for (uint32_t i = 0u; i < nl; i++) {
            uint32_t jt = pm->joint[i]; int di = pm->dof[i];
            if (jt <= 5u) {
                float F[6]; for (int r = 0; r < 6; r++) F[r] = Ic[i][r*6+jt];
                M[di*nd+di] = F[jt] + pm->arm[i];
                int j = (int)i;
                while (pm->parent[j] >= 0) {
                    float Fp[6]; f_xf(Rr[j], pr[j], F, Fp); memcpy(F, Fp, 6*sizeof(float));
                    j = pm->parent[j]; uint32_t jtj = pm->joint[j]; int dj = pm->dof[j];
                    if (jtj <= 5u) M[di*nd+dj] = M[dj*nd+di] = F[jtj];
                    else if (jtj == 7u) for (int k = 0; k < 6; k++) M[di*nd+dj+k] = M[(dj+k)*nd+di] = F[k];
                }
            } else if (jt == 7u) {
                for (int r = 0; r < 6; r++)
                    for (int c = 0; c < 6; c++)
                        M[(di+r)*nd+(di+c)] = Ic[i][r*6+c] + (r == c ? pm->arm[i] : 0.0f);
            }
        }
        for (uint32_t d = 0u; d < nd; d++) qdd[d] = tau_in[d] - bias[d];
        if (use_accel) {
            memcpy(L, M, (size_t)nd * nd * sizeof(float));
            spotrf_(&uplo, &lnd, L, &lnd, &info);
            spotrs_(&uplo, &lnd, &nrhs1, L, &lnd, qdd, &lnd, &info);
        } else {
            float ya[64];
            f_chol_fac(M, L, nd);
            f_chol_sl(L, qdd, ya, nd);
            f_chol_slt(L, ya, qdd, nd);
        }
        for (uint32_t d = 0u; d < nd; d++) qds[d] = qdc[d] + cp->dt * qdd[d];

        uint32_t n_act = 0u, act_idx[16];
        float act_phi[16], act_mu[16], act_pk[16][3];
        for (uint32_t s = 0u; s < cp->n_spheres; s++) {
            uint32_t li = cp->spheres[s].link_idx;
            float lw[3], pc[3];
            f_m3v(Rw[li], cp->spheres[s].local_pos, lw);
            for (int k = 0; k < 3; k++) pc[k] = pw[li][k] + lw[k];
            float phi = n_p[0]*pc[0] + n_p[1]*pc[1] + n_p[2]*pc[2] - cp->plane_offset - cp->spheres[s].radius;
            if (phi <= cp->contact_margin) {
                act_idx[n_act] = s; act_phi[n_act] = phi; act_mu[n_act] = cp->spheres[s].mu;
                for (int k = 0; k < 3; k++) act_pk[n_act][k] = pc[k] - cp->spheres[s].radius * n_p[k];
                n_act++;
            }
        }
        if (n_act > 0u) {
            uint32_t nc3 = n_act * 3u;
            memset(Jc, 0, (size_t)nc3 * nd * sizeof(float));
            for (uint32_t a_i = 0u; a_i < n_act; a_i++) {
                uint32_t li = cp->spheres[act_idx[a_i]].link_idx, r0 = a_i * 3u;
                int cur = (int)li;
                while (cur >= 0) {
                    uint32_t k = (uint32_t)cur, jt = pm->joint[k]; int dk = pm->dof[k];
                    if (jt <= 2u) {
                        float aw[3] = {Rw[k][jt], Rw[k][3+jt], Rw[k][6+jt]};
                        float rv[3] = {act_pk[a_i][0]-pw[k][0], act_pk[a_i][1]-pw[k][1], act_pk[a_i][2]-pw[k][2]};
                        float vl[3]; f_c3(aw, rv, vl);
                        Jc[(r0+0)*nd+dk] = n_p[0]*vl[0] + n_p[1]*vl[1] + n_p[2]*vl[2];
                        Jc[(r0+1)*nd+dk] = t1[0]*vl[0] + t1[1]*vl[1] + t1[2]*vl[2];
                        Jc[(r0+2)*nd+dk] = t2[0]*vl[0] + t2[1]*vl[1] + t2[2]*vl[2];
                    } else if (jt == 7u) {
                        float rv[3] = {act_pk[a_i][0]-pw[k][0], act_pk[a_i][1]-pw[k][1], act_pk[a_i][2]-pw[k][2]};
                        for (int ax = 0; ax < 3; ax++) {
                            float col[3] = {Rw[k][ax], Rw[k][3+ax], Rw[k][6+ax]}, vl[3];
                            f_c3(col, rv, vl);
                            Jc[(r0+0)*nd+dk+ax] = n_p[0]*vl[0] + n_p[1]*vl[1] + n_p[2]*vl[2];
                            Jc[(r0+1)*nd+dk+ax] = t1[0]*vl[0] + t1[1]*vl[1] + t1[2]*vl[2];
                            Jc[(r0+2)*nd+dk+ax] = t2[0]*vl[0] + t2[1]*vl[1] + t2[2]*vl[2];
                            Jc[(r0+0)*nd+dk+3+ax] = n_p[0]*col[0] + n_p[1]*col[1] + n_p[2]*col[2];
                            Jc[(r0+1)*nd+dk+3+ax] = t1[0]*col[0] + t1[1]*col[1] + t1[2]*col[2];
                            Jc[(r0+2)*nd+dk+3+ax] = t2[0]*col[0] + t2[1]*col[1] + t2[2]*col[2];
                        }
                    }
                    cur = pm->parent[k];
                }
            }
            float rhs[48], lam[48];
            if (use_accel) {
                memcpy(Y, Jc, (size_t)nc3 * nd * sizeof(float));
                // Row-major lower L == col-major upper L; solve Y * L^T = Jc -> strsm Right Lower Trans
                cblas_strsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans,
                            CblasNonUnit, (int)nc3, (int)nd, 1.0f, L, (int)nd, Y, (int)nd);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)nc3,
                            (int)nc3, (int)nd, 1.0f, Y, (int)nd, Y, (int)nd,
                            0.0f, W, (int)nc3);
                for (uint32_t r = 0u; r < nc3; r++) W[r*nc3+r] += cp->cfm;
            } else {
                for (uint32_t r = 0u; r < nc3; r++) f_chol_sl(L, Jc + r*nd, Y + r*nd, nd);
                for (uint32_t r = 0u; r < nc3; r++)
                    for (uint32_t c = 0u; c <= r; c++) {
                        float s = (r == c) ? cp->cfm : 0.0f;
                        for (uint32_t d = 0u; d < nd; d++) s += Y[r*nd+d]*Y[c*nd+d];
                        W[r*nc3+c] = W[c*nc3+r] = s;
                    }
            }
            for (uint32_t r = 0u; r < nc3; r++) {
                float vf = 0.0f;
                for (uint32_t d = 0u; d < nd; d++) vf += Jc[r*nd+d]*qds[d];
                if ((r % 3u) == 0u) {
                    uint32_t a_i = r / 3u;
                    float vp = 0.0f;
                    for (uint32_t d = 0u; d < nd; d++) vp += Jc[r*nd+d]*qdc[d];
                    float bias_c = 0.0f;
                    if (act_phi[a_i] < 0.0f && cp->erp > 0.0f) bias_c += (cp->erp / cp->dt) * act_phi[a_i];
                    if (vp < -cp->restitution_thresh && cp->spheres[act_idx[a_i]].restitution > 0.0f)
                        bias_c += cp->spheres[act_idx[a_i]].restitution * vp;
                    vf += bias_c;
                }
                rhs[r] = vf; lam[r] = 0.0f;
            }
            for (uint32_t it = 0u; it < cp->pgs_iters; it++) {
                for (uint32_t a_i = 0u; a_i < n_act; a_i++) {
                    uint32_t r0 = a_i * 3u;
                    if (W[r0*nc3+r0] > 1e-12f) {
                        float res = rhs[r0];
                        for (uint32_t j = 0u; j < nc3; j++) res += W[r0*nc3+j]*lam[j];
                        lam[r0] = fmaxf(0.0f, lam[r0] - res / W[r0*nc3+r0]);
                    }
                    float lim = act_mu[a_i] * lam[r0];
                    if (lim <= 0.0f) { lam[r0+1] = 0.0f; lam[r0+2] = 0.0f; }
                    else {
                        uint32_t r1 = r0 + 1u, r2 = r0 + 2u;
                        if (W[r1*nc3+r1] > 1e-12f) {
                            float res1 = rhs[r1];
                            for (uint32_t j = 0u; j < nc3; j++) res1 += W[r1*nc3+j]*lam[j];
                            lam[r1] -= res1 / W[r1*nc3+r1];
                        }
                        if (W[r2*nc3+r2] > 1e-12f) {
                            float res2 = rhs[r2];
                            for (uint32_t j = 0u; j < nc3; j++) res2 += W[r2*nc3+j]*lam[j];
                            lam[r2] -= res2 / W[r2*nc3+r2];
                        }
                        float mag = hypotf(lam[r1], lam[r2]);
                        if (mag > lim) { float sc = lim / mag; lam[r1] *= sc; lam[r2] *= sc; }
                    }
                }
            }
            float ti[64] = {0}, y2[64], dqd[64];
            for (uint32_t r = 0u; r < nc3; r++)
                for (uint32_t d = 0u; d < nd; d++) ti[d] += Jc[r*nd+d]*lam[r];
            if (use_accel) {
                memcpy(dqd, ti, nd * sizeof(float));
                spotrs_(&uplo, &lnd, &nrhs1, L, &lnd, dqd, &lnd, &info);
            } else {
                f_chol_sl(L, ti, y2, nd);
                f_chol_slt(L, y2, dqd, nd);
            }
            for (uint32_t d = 0u; d < nd; d++) qdc[d] = qds[d] + dqd[d];
        } else {
            memcpy(qdc, qds, nd * sizeof(float));
        }
        for (uint32_t i = 0u; i < nl; i++) {
            uint32_t jt = pm->joint[i]; int d = pm->dof[i];
            if (jt <= 5u) qc[d] += cp->dt * qdc[d];
            else if (jt == 7u) {
                float RJ[9], dR[9], Rn[9], wdt[3] = {cp->dt*qdc[d], cp->dt*qdc[d+1], cp->dt*qdc[d+2]}, vw[3];
                f_exp3(qc + d, RJ); f_exp3(wdt, dR); f_m3m(RJ, dR, Rn); f_log3(Rn, qc + d);
                f_m3v(RJ, qdc + d + 3, vw);
                qc[d+3] += cp->dt*vw[0]; qc[d+4] += cp->dt*vw[1]; qc[d+5] += cp->dt*vw[2];
            }
        }
    }
    memcpy(q_out, qc, nd * sizeof(float));
    memcpy(qd_out, qdc, nd * sizeof(float));
}

static void base_ilqr_one(const bm_robotics_ilqr_params *ip, const float *A,
                          const float *Bmat, const float *dv, const float *Q,
                          const float *R, const float *Qfv, const float *x0,
                          const float *xr, const float *uinit,
                          const float *umin, const float *umax, float *xo,
                          float *uo, int use_accel, float *ws)
{
    const uint32_t nx = ip->n_x, nu = ip->n_u, T = ip->horizon;
    const uint32_t h_nx = nx >> 1;
    const int is_nl = (ip->dyn_type == BM_ROBOTICS_ILQR_DYN_NONLINEAR);
    float *uc = ws, *xc = uc + T*nu, *ut = xc + (T+1u)*nx, *xt = ut + T*nu;
    float *ks = xt + (T+1u)*nx, *Ks = ks + T*nu;
    memcpy(xc, x0, nx * sizeof(float));
    float Jc = 0.0f;
    for (uint32_t t = 0u; t < T; t++) {
        for (uint32_t m = 0u; m < nu; m++) {
            float v = uinit[t*nu+m];
            if (umin) v = fmaxf(umin[m], fminf(umax[m], v));
            uc[t*nu+m] = v; Jc += 0.5f * R[m] * v * v;
        }
        for (uint32_t i = 0u; i < nx; i++) {
            float e = xc[t*nx+i] - (xr ? xr[t*nx+i] : 0.0f);
            Jc += 0.5f * Q[i] * e * e;
            float s = dv ? dv[i] : 0.0f;
            for (uint32_t j = 0u; j < nx; j++) s += A[i*nx+j]*xc[t*nx+j];
            for (uint32_t m = 0u; m < nu; m++) s += Bmat[i*nu+m]*uc[t*nu+m];
            if (is_nl) s += ip->g_nl*sinf(xc[t*nx+((i+h_nx)%nx)]) + ip->c_nl*tanhf(xc[t*nx+i]);
            xc[(t+1u)*nx+i] = s;
        }
    }
    for (uint32_t i = 0u; i < nx; i++) {
        float e = xc[T*nx+i] - (xr ? xr[T*nx+i] : 0.0f);
        Jc += 0.5f * Qfv[i] * e * e;
    }

    float reg = ip->reg_init;
    float Vx[32], Vxx[32*32], Fx[32*32], txx[32*32], tux[16*32];
    float Qx[32], Qu[16], Qxx[32*32], Qux[16*32], Quu[16*16], Qeff[16*16], Lu[16*16];
    float Qk[16], QK[16*32];
    static const float alphas[6] = {1.0f, 0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f};
    char uplo = 'U';
    __LAPACK_int lnu = (__LAPACK_int)nu, lnx = (__LAPACK_int)nx, nrhs1 = 1, info = 0;

    for (uint32_t iter = 0u; iter < ip->max_iters; iter++) {
        int ok = 0;
        for (uint32_t r = 0u; r < 8u; r++) {
            memset(Vxx, 0, (size_t)nx * nx * sizeof(float));
            for (uint32_t i = 0u; i < nx; i++) {
                Vx[i] = Qfv[i] * (xc[T*nx+i] - (xr ? xr[T*nx+i] : 0.0f));
                Vxx[i*nx+i] = Qfv[i];
            }
            ok = 1;
            for (int tt = (int)T - 1; tt >= 0; tt--) {
                uint32_t t = (uint32_t)tt;
                memcpy(Fx, A, (size_t)nx * nx * sizeof(float));
                if (is_nl) {
                    for (uint32_t i = 0u; i < nx; i++) {
                        uint32_t p = (i + h_nx) % nx;
                        Fx[i*nx+p] += ip->g_nl * cosf(xc[t*nx+p]);
                        float th = tanhf(xc[t*nx+i]);
                        Fx[i*nx+i] += ip->c_nl * (1.0f - th*th);
                    }
                }
                if (use_accel) {
                    for (uint32_t j = 0u; j < nx; j++) Qx[j] = Q[j]*(xc[t*nx+j] - (xr ? xr[t*nx+j] : 0.0f));
                    cblas_sgemv(CblasRowMajor, CblasTrans, (int)nx, (int)nx, 1.0f, Fx, (int)nx, Vx, 1, 1.0f, Qx, 1);
                    for (uint32_t m = 0u; m < nu; m++) Qu[m] = R[m]*uc[t*nu+m];
                    cblas_sgemv(CblasRowMajor, CblasTrans, (int)nx, (int)nu, 1.0f, Bmat, (int)nu, Vx, 1, 1.0f, Qu, 1);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)nx, (int)nx, (int)nx,
                                1.0f, Vxx, (int)nx, Fx, (int)nx, 0.0f, txx, (int)nx);
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nx, (int)nx, (int)nx,
                                1.0f, Fx, (int)nx, txx, (int)nx, 0.0f, Qxx, (int)nx);
                    for (uint32_t i = 0u; i < nx; i++) Qxx[i*nx+i] += Q[i];
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nu, (int)nx, (int)nx,
                                1.0f, Bmat, (int)nu, txx, (int)nx, 0.0f, Qux, (int)nx);
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nu, (int)nx, (int)nx,
                                1.0f, Bmat, (int)nu, Vxx, (int)nx, 0.0f, tux, (int)nx);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)nu, (int)nu, (int)nx,
                                1.0f, tux, (int)nx, Bmat, (int)nu, 0.0f, Quu, (int)nu);
                    for (uint32_t m = 0u; m < nu; m++) Quu[m*nu+m] += R[m];
                } else {
                    for (uint32_t j = 0u; j < nx; j++) {
                        float s = Q[j]*(xc[t*nx+j] - (xr ? xr[t*nx+j] : 0.0f));
                        for (uint32_t i = 0u; i < nx; i++) s += Fx[i*nx+j]*Vx[i];
                        Qx[j] = s;
                    }
                    for (uint32_t m = 0u; m < nu; m++) {
                        float s = R[m]*uc[t*nu+m];
                        for (uint32_t i = 0u; i < nx; i++) s += Bmat[i*nu+m]*Vx[i];
                        Qu[m] = s;
                    }
                    for (uint32_t i = 0u; i < nx; i++) for (uint32_t j = 0u; j < nx; j++) {
                        float s = 0.0f; for (uint32_t k = 0u; k < nx; k++) s += Vxx[i*nx+k]*Fx[k*nx+j];
                        txx[i*nx+j] = s;
                    }
                    for (uint32_t i = 0u; i < nx; i++) for (uint32_t j = 0u; j <= i; j++) {
                        float s = (i == j) ? Q[i] : 0.0f;
                        for (uint32_t k = 0u; k < nx; k++) s += Fx[k*nx+i]*txx[k*nx+j];
                        Qxx[i*nx+j] = Qxx[j*nx+i] = s;
                    }
                    for (uint32_t m = 0u; m < nu; m++) for (uint32_t j = 0u; j < nx; j++) {
                        float s = 0.0f, s2 = 0.0f;
                        for (uint32_t k = 0u; k < nx; k++) {
                            s += Bmat[k*nu+m]*txx[k*nx+j];
                            s2 += Bmat[k*nu+m]*Vxx[k*nx+j];
                        }
                        Qux[m*nx+j] = s; tux[m*nx+j] = s2;
                    }
                    for (uint32_t m = 0u; m < nu; m++) for (uint32_t l = 0u; l <= m; l++) {
                        float s = (m == l) ? R[m] : 0.0f;
                        for (uint32_t k = 0u; k < nx; k++) s += tux[m*nx+k]*Bmat[k*nu+l];
                        Quu[m*nu+l] = Quu[l*nu+m] = s;
                    }
                }
                uint32_t cm = 0u;
                if (umin) {
                    for (uint32_t m = 0u; m < nu; m++)
                        if ((uc[t*nu+m] <= umin[m] + 1e-6f && Qu[m] > 0.0f) ||
                            (uc[t*nu+m] >= umax[m] - 1e-6f && Qu[m] < 0.0f))
                            cm |= (1u << m);
                }
                for (uint32_t m = 0u; m < nu; m++) for (uint32_t l = 0u; l < nu; l++)
                    Qeff[m*nu+l] = (((cm>>m)|(cm>>l))&1u) ? (m == l ? 1.0f : 0.0f) : (Quu[m*nu+l] + (m == l ? reg : 0.0f));
                float *kt = ks + t*nu, *Kt = Ks + t*nu*nx;
                if (use_accel) {
                    memcpy(Lu, Qeff, (size_t)nu * nu * sizeof(float));
                    spotrf_(&uplo, &lnu, Lu, &lnu, &info);
                    if (info != 0) { ok = 0; break; }
                    for (uint32_t m = 0u; m < nu; m++) kt[m] = ((cm>>m)&1u) ? 0.0f : -Qu[m];
                    spotrs_(&uplo, &lnu, &nrhs1, Lu, &lnu, kt, &lnu, &info);
                    // Kt is [nu x nx] row-major; solve Qeff * Kt = -Qux_free -> transpose or strsm Left Lower!
                    for (uint32_t m = 0u; m < nu; m++)
                        for (uint32_t j = 0u; j < nx; j++)
                            Kt[m*nx+j] = ((cm>>m)&1u) ? 0.0f : -Qux[m*nx+j];
                    cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans,
                                CblasNonUnit, (int)nu, (int)nx, 1.0f, Lu, (int)nu, Kt, (int)nx);
                    cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasTrans,
                                CblasNonUnit, (int)nu, (int)nx, 1.0f, Lu, (int)nu, Kt, (int)nx);
                    memcpy(Qk, Qu, nu * sizeof(float));
                    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)nu, (int)nu, 1.0f, Quu, (int)nu, kt, 1, 1.0f, Qk, 1);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)nu, (int)nx, (int)nu,
                                1.0f, Quu, (int)nu, Kt, (int)nx, 0.0f, QK, (int)nx);
                    memcpy(Vx, Qx, nx * sizeof(float));
                    cblas_sgemv(CblasRowMajor, CblasTrans, (int)nu, (int)nx, 1.0f, Kt, (int)nx, Qk, 1, 1.0f, Vx, 1);
                    cblas_sgemv(CblasRowMajor, CblasTrans, (int)nu, (int)nx, 1.0f, Qux, (int)nx, kt, 1, 1.0f, Vx, 1);
                    memcpy(Vxx, Qxx, (size_t)nx * nx * sizeof(float));
                    // Vxx += Kt^T * (QK + Qux) + Qux^T * Kt
                    for (uint32_t k = 0u; k < nu * nx; k++) QK[k] += Qux[k];
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nx, (int)nx, (int)nu,
                                1.0f, Kt, (int)nx, QK, (int)nx, 1.0f, Vxx, (int)nx);
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nx, (int)nx, (int)nu,
                                1.0f, Qux, (int)nx, Kt, (int)nx, 1.0f, Vxx, (int)nx);
                    for (uint32_t i = 0u; i < nx; i++)
                        for (uint32_t j = i + 1u; j < nx; j++) {
                            float s = 0.5f * (Vxx[i*nx+j] + Vxx[j*nx+i]);
                            Vxx[i*nx+j] = Vxx[j*nx+i] = s;
                        }
                } else {
                    int c_ok = 1;
                    for (uint32_t i = 0u; i < nu && c_ok; i++) {
                        for (uint32_t j = 0u; j <= i; j++) {
                            float s = Qeff[i*nu+j];
                            for (uint32_t k = 0u; k < j; k++) s -= Lu[i*nu+k]*Lu[j*nu+k];
                            if (i == j) { if (!(s > 1e-12f)) { c_ok = 0; break; } Lu[i*nu+j] = sqrtf(s); }
                            else Lu[i*nu+j] = s / Lu[j*nu+j];
                        }
                        for (uint32_t j = i + 1u; j < nu; j++) Lu[i*nu+j] = 0.0f;
                    }
                    if (!c_ok) { ok = 0; break; }
                    float rhs[16], yv[16], sv[16];
                    for (uint32_t m = 0u; m < nu; m++) rhs[m] = ((cm>>m)&1u) ? 0.0f : -Qu[m];
                    f_chol_sl(Lu, rhs, yv, nu); f_chol_slt(Lu, yv, kt, nu);
                    for (uint32_t j = 0u; j < nx; j++) {
                        for (uint32_t m = 0u; m < nu; m++) rhs[m] = ((cm>>m)&1u) ? 0.0f : -Qux[m*nx+j];
                        f_chol_sl(Lu, rhs, yv, nu); f_chol_slt(Lu, yv, sv, nu);
                        for (uint32_t m = 0u; m < nu; m++) Kt[m*nx+j] = sv[m];
                    }
                    for (uint32_t m = 0u; m < nu; m++) {
                        float s = Qu[m]; for (uint32_t l = 0u; l < nu; l++) s += Quu[m*nu+l]*kt[l];
                        Qk[m] = s;
                        for (uint32_t j = 0u; j < nx; j++) {
                            float s2 = 0.0f; for (uint32_t l = 0u; l < nu; l++) s2 += Quu[m*nu+l]*Kt[l*nx+j];
                            QK[m*nx+j] = s2;
                        }
                    }
                    for (uint32_t i = 0u; i < nx; i++) {
                        float s = Qx[i]; for (uint32_t m = 0u; m < nu; m++) s += Kt[m*nx+i]*Qk[m] + Qux[m*nx+i]*kt[m];
                        Vx[i] = s;
                    }
                    for (uint32_t i = 0u; i < nx; i++) for (uint32_t j = 0u; j <= i; j++) {
                        float s = Qxx[i*nx+j];
                        for (uint32_t m = 0u; m < nu; m++)
                            s += Kt[m*nx+i]*QK[m*nx+j] + Kt[m*nx+i]*Qux[m*nx+j] + Qux[m*nx+i]*Kt[m*nx+j];
                        Vxx[i*nx+j] = Vxx[j*nx+i] = s;
                    }
                }
            }
            if (ok) break;
            reg = fmaxf(reg * 10.0f, fmaxf(ip->reg_min, 1e-4f));
            if (reg > ip->reg_max) break;
        }
        if (!ok) break;
        int acc = 0; float Jp = Jc;
        for (int ai = 0; ai < 6; ai++) {
            float al = alphas[ai], Jn = 0.0f;
            memcpy(xt, x0, nx * sizeof(float));
            for (uint32_t t = 0u; t < T; t++) {
                for (uint32_t m = 0u; m < nu; m++) {
                    float v = uc[t*nu+m] + al*ks[t*nu+m];
                    for (uint32_t j = 0u; j < nx; j++) v += Ks[(t*nu+m)*nx+j]*(xt[t*nx+j] - xc[t*nx+j]);
                    if (umin) v = fmaxf(umin[m], fminf(umax[m], v));
                    ut[t*nu+m] = v; Jn += 0.5f * R[m] * v * v;
                }
                for (uint32_t i = 0u; i < nx; i++) {
                    float e = xt[t*nx+i] - (xr ? xr[t*nx+i] : 0.0f);
                    Jn += 0.5f * Q[i] * e * e;
                    float s = dv ? dv[i] : 0.0f;
                    for (uint32_t j = 0u; j < nx; j++) s += A[i*nx+j]*xt[t*nx+j];
                    for (uint32_t m = 0u; m < nu; m++) s += Bmat[i*nu+m]*ut[t*nu+m];
                    if (is_nl) s += ip->g_nl*sinf(xt[t*nx+((i+h_nx)%nx)]) + ip->c_nl*tanhf(xt[t*nx+i]);
                    xt[(t+1u)*nx+i] = s;
                }
            }
            for (uint32_t i = 0u; i < nx; i++) {
                float e = xt[T*nx+i] - (xr ? xr[T*nx+i] : 0.0f);
                Jn += 0.5f * Qfv[i] * e * e;
            }
            if (Jn <= Jc) {
                memcpy(xc, xt, (T+1u)*nx*sizeof(float));
                memcpy(uc, ut, T*nu*sizeof(float));
                Jc = Jn; acc = 1; reg = fmaxf(reg * 0.25f, ip->reg_min); break;
            }
        }
        if (acc) { if (fabsf(Jp - Jc) <= ip->tol * (1.0f + fabsf(Jc))) break; }
        else { reg = fmaxf(reg * 10.0f, fmaxf(ip->reg_min, 1e-4f)); if (reg >= ip->reg_max) break; }
    }
    (void)lnx;
    memcpy(xo, xc, (T+1u)*nx*sizeof(float));
    memcpy(uo, uc, T*nu*sizeof(float));
}

// ---------------------------------------------------------------------------
// MPSGraph Executable Bundle Helpers (L1 / L0 / exL1 / exL0 + .ev)
// ---------------------------------------------------------------------------

typedef struct rvs_mps_bundle {
    MPSGraph *g;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
} rvs_mps_bundle;

typedef struct rvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} rvs_mps_args;

static void rvs_bundle_clear(rvs_mps_bundle *b)
{
    b->g = nil; b->ed_l1 = nil; b->ed_l0 = nil;
    b->ex_l1 = nil; b->ex_l0 = nil;
    b->feed_order = nil; b->target_order = nil;
}

static void rvs_args_clear(rvs_mps_args *a)
{
    a->feeds = nil; a->results = nil;
    a->ex_l1_in = nil; a->ex_l1_out = nil;
    a->ex_l0_in = nil; a->ex_l0_out = nil;
}

static int rvs_bundle_compile(rvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    b->g = g;
    b->feed_order = feeds;
    b->target_order = targets;
    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    b->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l1.compilationDescriptor = cd1;
    b->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l0.compilationDescriptor = cd0;

    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fdict =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) fdict[feeds[i]] = feed_types[i];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_rvs_dev];
    b->ex_l1 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                   targetOperations:nil compilationDescriptor:cd1];
    b->ex_l0 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                   targetOperations:nil compilationDescriptor:cd0];
    return (b->g != nil);
}

static NSArray<MPSGraphTensorData *> *rvs_map_order(
    NSArray<MPSGraphTensor *> *want, NSArray<MPSGraphTensor *> *src_t,
    NSArray<MPSGraphTensorData *> *src_d)
{
    NSMutableArray<MPSGraphTensorData *> *out =
        [NSMutableArray arrayWithCapacity:want.count];
    for (MPSGraphTensor *wt in want) {
        MPSGraphTensorData *found = nil;
        for (NSUInteger i = 0u; i < src_t.count; i++) {
            if (src_t[i] == wt) { found = src_d[i]; break; }
        }
        if (found == nil) return nil;
        [out addObject:found];
    }
    return out;
}

static void rvs_build_args(const rvs_mps_bundle *b,
                           NSArray<MPSGraphTensorData *> *in_vals,
                           NSArray<MPSGraphTensorData *> *out_vals,
                           rvs_mps_args *dst)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) fd[b->feed_order[i]] = in_vals[i];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) rd[b->target_order[i]] = out_vals[i];
    dst->feeds = fd;
    dst->results = rd;
    dst->ex_l1_in = b->ex_l1 ? rvs_map_order(b->ex_l1.feedTensors, b->feed_order, in_vals) : nil;
    dst->ex_l1_out = b->ex_l1 ? rvs_map_order(b->ex_l1.targetTensors, b->target_order, out_vals) : nil;
    dst->ex_l0_in = b->ex_l0 ? rvs_map_order(b->ex_l0.feedTensors, b->feed_order, in_vals) : nil;
    dst->ex_l0_out = b->ex_l0 ? rvs_map_order(b->ex_l0.targetTensors, b->target_order, out_vals) : nil;
}

static bm_status rvs_encode_bundle(MPSCommandBuffer *mcb, const rvs_mps_bundle *b,
                                   const rvs_mps_args *a, robvs_cand c)
{
    if (c == RC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l1];
        return BM_OK;
    }
    if (c == RC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l0];
        return BM_OK;
    }
    if (c == RC_MPSG_EX_L1) {
        if (!b->ex_l1 || !a->ex_l1_in || !a->ex_l1_out) return BM_ERR_UNSUPPORTED;
        [b->ex_l1 encodeToCommandBuffer:mcb inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out executionDescriptor:nil];
        return BM_OK;
    }
    if (!b->ex_l0 || !a->ex_l0_in || !a->ex_l0_out) return BM_ERR_UNSUPPORTED;
    [b->ex_l0 encodeToCommandBuffer:mcb inputsArray:a->ex_l0_in
                       resultsArray:a->ex_l0_out executionDescriptor:nil];
    return BM_OK;
}

// MPSGraph Batched Spatial Algebra Helpers (tensors have leading dim B)
static MPSGraphTensor *mg_const_f32(MPSGraph *g, const float *vals,
                                    NSArray<NSNumber *> *shape)
{
    size_t n = 1u;
    for (NSNumber *d in shape) n *= d.unsignedLongValue;
    NSData *data = [NSData dataWithBytes:vals length:n * sizeof(float)];
    return [g constantWithData:data shape:shape dataType:MPSDataTypeFloat32];
}

static MPSGraphTensor *mg_sl1(MPSGraph *g, MPSGraphTensor *x, NSInteger idx,
                              NSInteger axis)
{
    return [g sliceTensor:x dimension:axis start:idx length:1 name:nil];
}

static MPSGraphTensor *mg_c3(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    MPSGraphTensor *a0 = mg_sl1(g, a, 0, 1), *a1 = mg_sl1(g, a, 1, 1), *a2 = mg_sl1(g, a, 2, 1);
    MPSGraphTensor *b0 = mg_sl1(g, b, 0, 1), *b1 = mg_sl1(g, b, 1, 1), *b2 = mg_sl1(g, b, 2, 1);
    MPSGraphTensor *o0 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:a1 secondaryTensor:b2 name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:a2 secondaryTensor:b1 name:nil] name:nil];
    MPSGraphTensor *o1 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:a2 secondaryTensor:b0 name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:a0 secondaryTensor:b2 name:nil] name:nil];
    MPSGraphTensor *o2 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:a0 secondaryTensor:b1 name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:a1 secondaryTensor:b0 name:nil] name:nil];
    return [g concatTensors:@[o0, o1, o2] dimension:1 name:nil];
}

static MPSGraphTensor *mg_m3v(MPSGraph *g, MPSGraphTensor *R, MPSGraphTensor *v,
                              uint32_t B)
{
    MPSGraphTensor *vc = [g reshapeTensor:v withShape:@[@(B), @3, @1] name:nil];
    MPSGraphTensor *o = [g matrixMultiplicationWithPrimaryTensor:R secondaryTensor:vc name:nil];
    return [g reshapeTensor:o withShape:@[@(B), @3] name:nil];
}

static MPSGraphTensor *mg_m3tv(MPSGraph *g, MPSGraphTensor *R, MPSGraphTensor *v,
                               uint32_t B)
{
    MPSGraphTensor *Rt = [g transposeTensor:R dimension:1 withDimension:2 name:nil];
    return mg_m3v(g, Rt, v, B);
}

static void mg_rel_pose(MPSGraph *g, const rvs_prep_f *pm, uint32_t i,
                        MPSGraphTensor *q, uint32_t B,
                        MPSGraphTensor *z1, MPSGraphTensor *o1,
                        MPSGraphTensor * __strong *Rr_out,
                        MPSGraphTensor * __strong *pr_out)
{
    uint32_t jt = pm->joint[i];
    int d = pm->dof[i];
    MPSGraphTensor *RT = mg_const_f32(g, pm->RT[i], @[@1, @3, @3]);
    MPSGraphTensor *pT = [g broadcastTensor:mg_const_f32(g, pm->pT[i], @[@1, @3])
                                    toShape:@[@(B), @3] name:nil];
    if (jt <= 2u) {
        MPSGraphTensor *qd = mg_sl1(g, q, d, 1);
        MPSGraphTensor *c = [g cosWithTensor:qd name:nil];
        MPSGraphTensor *s = [g sinWithTensor:qd name:nil];
        MPSGraphTensor *ns = [g negativeWithTensor:s name:nil];
        NSArray<MPSGraphTensor *> *els;
        if (jt == 0u) els = @[o1, z1, z1, z1, c, ns, z1, s, c];
        else if (jt == 1u) els = @[c, z1, s, z1, o1, z1, ns, z1, c];
        else els = @[c, ns, z1, s, c, z1, z1, z1, o1];
        MPSGraphTensor *RJ = [g reshapeTensor:[g concatTensors:els dimension:1 name:nil]
                                    withShape:@[@(B), @3, @3] name:nil];
        *Rr_out = [g matrixMultiplicationWithPrimaryTensor:RT secondaryTensor:RJ name:nil];
        *pr_out = pT;
    } else if (jt <= 5u) {
        int ax = (int)jt - 3;
        float col[3] = {pm->RT[i][ax], pm->RT[i][3+ax], pm->RT[i][6+ax]};
        MPSGraphTensor *qd = mg_sl1(g, q, d, 1);
        MPSGraphTensor *col_t = mg_const_f32(g, col, @[@1, @3]);
        *Rr_out = [g broadcastTensor:RT toShape:@[@(B), @3, @3] name:nil];
        *pr_out = [g additionWithPrimaryTensor:pT
                               secondaryTensor:[g multiplicationWithPrimaryTensor:qd secondaryTensor:col_t name:nil] name:nil];
    } else if (jt == 7u) {
        MPSGraphTensor *r0 = mg_sl1(g, q, d, 1), *r1 = mg_sl1(g, q, d+1, 1), *r2 = mg_sl1(g, q, d+2, 1);
        MPSGraphTensor *xx = [g multiplicationWithPrimaryTensor:r0 secondaryTensor:r0 name:nil];
        MPSGraphTensor *yy = [g multiplicationWithPrimaryTensor:r1 secondaryTensor:r1 name:nil];
        MPSGraphTensor *zz = [g multiplicationWithPrimaryTensor:r2 secondaryTensor:r2 name:nil];
        MPSGraphTensor *xy = [g multiplicationWithPrimaryTensor:r0 secondaryTensor:r1 name:nil];
        MPSGraphTensor *xz = [g multiplicationWithPrimaryTensor:r0 secondaryTensor:r2 name:nil];
        MPSGraphTensor *yz = [g multiplicationWithPrimaryTensor:r1 secondaryTensor:r2 name:nil];
        MPSGraphTensor *th2 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:xx secondaryTensor:yy name:nil]
                                           secondaryTensor:zz name:nil];
        MPSGraphTensor *eps = [g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *sm = [g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *th2s = [g maximumWithPrimaryTensor:th2 secondaryTensor:eps name:nil];
        MPSGraphTensor *th = [g squareRootWithTensor:th2s name:nil];
        MPSGraphTensor *pred = [g lessThanWithPrimaryTensor:th2 secondaryTensor:sm name:nil];
        MPSGraphTensor *A_sm = [g subtractionWithPrimaryTensor:o1
            secondaryTensor:[g multiplicationWithPrimaryTensor:th2 secondaryTensor:[g constantWithScalar:(1.0/6.0) dataType:MPSDataTypeFloat32] name:nil] name:nil];
        MPSGraphTensor *A_lg = [g divisionWithPrimaryTensor:[g sinWithTensor:th name:nil] secondaryTensor:th name:nil];
        MPSGraphTensor *At = [g selectWithPredicateTensor:pred truePredicateTensor:A_sm falsePredicateTensor:A_lg name:nil];
        MPSGraphTensor *B_sm = [g subtractionWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
            secondaryTensor:[g multiplicationWithPrimaryTensor:th2 secondaryTensor:[g constantWithScalar:(1.0/24.0) dataType:MPSDataTypeFloat32] name:nil] name:nil];
        MPSGraphTensor *B_lg = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:o1 secondaryTensor:[g cosWithTensor:th name:nil] name:nil]
                                            secondaryTensor:th2s name:nil];
        MPSGraphTensor *Bt = [g selectWithPredicateTensor:pred truePredicateTensor:B_sm falsePredicateTensor:B_lg name:nil];
        MPSGraphTensor *Ar0 = [g multiplicationWithPrimaryTensor:At secondaryTensor:r0 name:nil];
        MPSGraphTensor *Ar1 = [g multiplicationWithPrimaryTensor:At secondaryTensor:r1 name:nil];
        MPSGraphTensor *Ar2 = [g multiplicationWithPrimaryTensor:At secondaryTensor:r2 name:nil];
        MPSGraphTensor *Bxy = [g multiplicationWithPrimaryTensor:Bt secondaryTensor:xy name:nil];
        MPSGraphTensor *Bxz = [g multiplicationWithPrimaryTensor:Bt secondaryTensor:xz name:nil];
        MPSGraphTensor *Byz = [g multiplicationWithPrimaryTensor:Bt secondaryTensor:yz name:nil];
        MPSGraphTensor *R00 = [g subtractionWithPrimaryTensor:o1 secondaryTensor:[g multiplicationWithPrimaryTensor:Bt secondaryTensor:[g additionWithPrimaryTensor:yy secondaryTensor:zz name:nil] name:nil] name:nil];
        MPSGraphTensor *R11 = [g subtractionWithPrimaryTensor:o1 secondaryTensor:[g multiplicationWithPrimaryTensor:Bt secondaryTensor:[g additionWithPrimaryTensor:xx secondaryTensor:zz name:nil] name:nil] name:nil];
        MPSGraphTensor *R22 = [g subtractionWithPrimaryTensor:o1 secondaryTensor:[g multiplicationWithPrimaryTensor:Bt secondaryTensor:[g additionWithPrimaryTensor:xx secondaryTensor:yy name:nil] name:nil] name:nil];
        NSArray<MPSGraphTensor *> *els = @[
            R00,
            [g subtractionWithPrimaryTensor:Bxy secondaryTensor:Ar2 name:nil],
            [g additionWithPrimaryTensor:Bxz secondaryTensor:Ar1 name:nil],
            [g additionWithPrimaryTensor:Bxy secondaryTensor:Ar2 name:nil],
            R11,
            [g subtractionWithPrimaryTensor:Byz secondaryTensor:Ar0 name:nil],
            [g subtractionWithPrimaryTensor:Bxz secondaryTensor:Ar1 name:nil],
            [g additionWithPrimaryTensor:Byz secondaryTensor:Ar0 name:nil],
            R22,
        ];
        MPSGraphTensor *RJ = [g reshapeTensor:[g concatTensors:els dimension:1 name:nil]
                                    withShape:@[@(B), @3, @3] name:nil];
        *Rr_out = [g matrixMultiplicationWithPrimaryTensor:RT secondaryTensor:RJ name:nil];
        MPSGraphTensor *pos_q = [g sliceTensor:q dimension:1 start:d + 3 length:3 name:nil];
        MPSGraphTensor *rp = mg_m3v(g, [g broadcastTensor:RT toShape:@[@(B), @3, @3] name:nil], pos_q, B);
        *pr_out = [g additionWithPrimaryTensor:pT secondaryTensor:rp name:nil];
    } else {
        *Rr_out = [g broadcastTensor:RT toShape:@[@(B), @3, @3] name:nil];
        *pr_out = pT;
    }
}

static MPSGraphTensor *mg_xm(MPSGraph *g, MPSGraphTensor *R, MPSGraphTensor *p,
                             MPSGraphTensor *vp, uint32_t B)
{
    MPSGraphTensor *w = [g sliceTensor:vp dimension:1 start:0 length:3 name:nil];
    MPSGraphTensor *u = [g sliceTensor:vp dimension:1 start:3 length:3 name:nil];
    MPSGraphTensor *us = [g subtractionWithPrimaryTensor:u secondaryTensor:mg_c3(g, p, w) name:nil];
    return [g concatTensors:@[mg_m3tv(g, R, w, B), mg_m3tv(g, R, us, B)] dimension:1 name:nil];
}

static MPSGraphTensor *mg_xf(MPSGraph *g, MPSGraphTensor *R, MPSGraphTensor *p,
                             MPSGraphTensor *fc, uint32_t B)
{
    MPSGraphTensor *fn = [g sliceTensor:fc dimension:1 start:0 length:3 name:nil];
    MPSGraphTensor *fl = [g sliceTensor:fc dimension:1 start:3 length:3 name:nil];
    MPSGraphTensor *rn = mg_m3v(g, R, fn, B);
    MPSGraphTensor *rl = mg_m3v(g, R, fl, B);
    MPSGraphTensor *top = [g additionWithPrimaryTensor:rn secondaryTensor:mg_c3(g, p, rl) name:nil];
    return [g concatTensors:@[top, rl] dimension:1 name:nil];
}

static MPSGraphTensor *mg_crm6(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    MPSGraphTensor *aw = [g sliceTensor:a dimension:1 start:0 length:3 name:nil];
    MPSGraphTensor *av = [g sliceTensor:a dimension:1 start:3 length:3 name:nil];
    MPSGraphTensor *bw = [g sliceTensor:b dimension:1 start:0 length:3 name:nil];
    MPSGraphTensor *bv = [g sliceTensor:b dimension:1 start:3 length:3 name:nil];
    MPSGraphTensor *top = mg_c3(g, aw, bw);
    MPSGraphTensor *bot = [g additionWithPrimaryTensor:mg_c3(g, aw, bv)
                                       secondaryTensor:mg_c3(g, av, bw) name:nil];
    return [g concatTensors:@[top, bot] dimension:1 name:nil];
}

static MPSGraphTensor *mg_crf6(MPSGraph *g, MPSGraphTensor *v, MPSGraphTensor *f)
{
    MPSGraphTensor *vw = [g sliceTensor:v dimension:1 start:0 length:3 name:nil];
    MPSGraphTensor *vv = [g sliceTensor:v dimension:1 start:3 length:3 name:nil];
    MPSGraphTensor *fn = [g sliceTensor:f dimension:1 start:0 length:3 name:nil];
    MPSGraphTensor *fl = [g sliceTensor:f dimension:1 start:3 length:3 name:nil];
    MPSGraphTensor *top = [g additionWithPrimaryTensor:mg_c3(g, vw, fn)
                                       secondaryTensor:mg_c3(g, vv, fl) name:nil];
    MPSGraphTensor *bot = mg_c3(g, vw, fl);
    return [g concatTensors:@[top, bot] dimension:1 name:nil];
}

static MPSGraphTensor *mg_build_X6(MPSGraph *g, MPSGraphTensor *R,
                                   MPSGraphTensor *p, uint32_t B,
                                   MPSGraphTensor *z1, MPSGraphTensor *z33)
{
    MPSGraphTensor *Rt = [g transposeTensor:R dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *p0 = mg_sl1(g, p, 0, 1), *p1 = mg_sl1(g, p, 1, 1), *p2 = mg_sl1(g, p, 2, 1);
    MPSGraphTensor *np0 = [g negativeWithTensor:p0 name:nil];
    MPSGraphTensor *np1 = [g negativeWithTensor:p1 name:nil];
    MPSGraphTensor *np2 = [g negativeWithTensor:p2 name:nil];
    MPSGraphTensor *px = [g reshapeTensor:[g concatTensors:@[z1, np2, p1, p2, z1, np0, np1, p0, z1] dimension:1 name:nil]
                                withShape:@[@(B), @3, @3] name:nil];
    MPSGraphTensor *bl = [g negativeWithTensor:[g matrixMultiplicationWithPrimaryTensor:Rt secondaryTensor:px name:nil] name:nil];
    MPSGraphTensor *top = [g concatTensors:@[Rt, z33] dimension:2 name:nil];
    MPSGraphTensor *bot = [g concatTensors:@[bl, Rt] dimension:2 name:nil];
    return [g concatTensors:@[top, bot] dimension:1 name:nil];
}

// Batched unrolled Cholesky solve for small SPD [B, n, n] * X [B, n, m] = RHS [B, n, m]
static MPSGraphTensor *mg_chol_solve_small(MPSGraph *g, MPSGraphTensor *A,
                                           MPSGraphTensor *RHS, uint32_t B,
                                           uint32_t n, uint32_t m)
{
    MPSGraphTensor *L[16][16];
    memset(L, 0, sizeof L);
    MPSGraphTensor *eps = [g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            MPSGraphTensor *s = [g sliceTensor:[g sliceTensor:A dimension:1 start:(NSInteger)i length:1 name:nil]
                                     dimension:2 start:(NSInteger)j length:1 name:nil];
            for (uint32_t k = 0u; k < j; k++) {
                s = [g subtractionWithPrimaryTensor:s
                                    secondaryTensor:[g multiplicationWithPrimaryTensor:L[i][k] secondaryTensor:L[j][k] name:nil] name:nil];
            }
            if (i == j) {
                L[i][i] = [g squareRootWithTensor:[g maximumWithPrimaryTensor:s secondaryTensor:eps name:nil] name:nil];
            } else {
                L[i][j] = [g divisionWithPrimaryTensor:s secondaryTensor:L[j][j] name:nil];
            }
        }
    }
    MPSGraphTensor *Y[16];
    for (uint32_t i = 0u; i < n; i++) {
        MPSGraphTensor *s = [g sliceTensor:RHS dimension:1 start:(NSInteger)i length:1 name:nil];
        for (uint32_t k = 0u; k < i; k++) {
            s = [g subtractionWithPrimaryTensor:s
                                secondaryTensor:[g multiplicationWithPrimaryTensor:L[i][k] secondaryTensor:Y[k] name:nil] name:nil];
        }
        Y[i] = [g divisionWithPrimaryTensor:s secondaryTensor:L[i][i] name:nil];
    }
    MPSGraphTensor *X[16];
    for (int i = (int)n - 1; i >= 0; i--) {
        MPSGraphTensor *s = Y[i];
        for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
            s = [g subtractionWithPrimaryTensor:s
                                secondaryTensor:[g multiplicationWithPrimaryTensor:L[k][i] secondaryTensor:X[k] name:nil] name:nil];
        }
        X[i] = [g divisionWithPrimaryTensor:s secondaryTensor:L[i][i] name:nil];
    }
    NSMutableArray<MPSGraphTensor *> *rows = [NSMutableArray arrayWithCapacity:n];
    for (uint32_t i = 0u; i < n; i++) [rows addObject:X[i]];
    (void)B; (void)m;
    return [g concatTensors:rows dimension:1 name:nil];
}

static int build_mpsg_rnea(const rvs_prep_f *pm, uint32_t B,
                           id<MTLBuffer> bq, id<MTLBuffer> bqd,
                           id<MTLBuffer> bqdd, id<MTLBuffer> btau,
                           rvs_mps_bundle *bun, rvs_mps_args *args)
{
    if (pm->nl > 32u) return 0;
    const uint32_t nl = pm->nl, nd = pm->nd;
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh = @[@(B), @(nd)];
    MPSGraphTensor *pq = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"q"];
    MPSGraphTensor *pqd = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"qd"];
    MPSGraphTensor *pqdd = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"qdd"];
    MPSGraphTensor *z1 = [g broadcastTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] toShape:@[@(B), @1] name:nil];
    MPSGraphTensor *o1 = [g broadcastTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32] toShape:@[@(B), @1] name:nil];
    float a0v[6] = {0, 0, 0, -pm->grav[0], -pm->grav[1], -pm->grav[2]};
    MPSGraphTensor *a0 = [g broadcastTensor:mg_const_f32(g, a0v, @[@1, @6]) toShape:@[@(B), @6] name:nil];

    MPSGraphTensor *Rr[64], *pr[64], *v[64], *a[64], *f[64];
    for (uint32_t i = 0u; i < nl; i++) {
        mg_rel_pose(g, pm, i, pq, B, z1, o1, &Rr[i], &pr[i]);
        int p = pm->parent[i], d = pm->dof[i];
        uint32_t jt = pm->joint[i];
        MPSGraphTensor *vj = nil, *aj = nil;
        if (jt <= 5u) {
            NSMutableArray<MPSGraphTensor *> *vjl = [NSMutableArray arrayWithCapacity:6];
            NSMutableArray<MPSGraphTensor *> *ajl = [NSMutableArray arrayWithCapacity:6];
            MPSGraphTensor *qdi = mg_sl1(g, pqd, d, 1);
            MPSGraphTensor *qddi = mg_sl1(g, pqdd, d, 1);
            for (uint32_t k = 0u; k < 6u; k++) {
                [vjl addObject:(k == jt ? qdi : z1)];
                [ajl addObject:(k == jt ? qddi : z1)];
            }
            vj = [g concatTensors:vjl dimension:1 name:nil];
            aj = [g concatTensors:ajl dimension:1 name:nil];
        } else if (jt == 7u) {
            vj = [g sliceTensor:pqd dimension:1 start:d length:6 name:nil];
            aj = [g sliceTensor:pqdd dimension:1 start:d length:6 name:nil];
        } else {
            vj = [g concatTensors:@[z1, z1, z1, z1, z1, z1] dimension:1 name:nil];
            aj = vj;
        }
        if (p < 0) {
            v[i] = vj;
            a[i] = [g additionWithPrimaryTensor:mg_xm(g, Rr[i], pr[i], a0, B) secondaryTensor:aj name:nil];
        } else {
            v[i] = [g additionWithPrimaryTensor:mg_xm(g, Rr[i], pr[i], v[p], B) secondaryTensor:vj name:nil];
            MPSGraphTensor *ap = mg_xm(g, Rr[i], pr[i], a[p], B);
            a[i] = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:ap secondaryTensor:mg_crm6(g, v[i], vj) name:nil]
                                secondaryTensor:aj name:nil];
        }
        MPSGraphTensor *I6 = mg_const_f32(g, pm->I6[i], @[@1, @6, @6]);
        MPSGraphTensor *Ia = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:I6
            secondaryTensor:[g reshapeTensor:a[i] withShape:@[@(B), @6, @1] name:nil] name:nil] withShape:@[@(B), @6] name:nil];
        MPSGraphTensor *Iv = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:I6
            secondaryTensor:[g reshapeTensor:v[i] withShape:@[@(B), @6, @1] name:nil] name:nil] withShape:@[@(B), @6] name:nil];
        f[i] = [g additionWithPrimaryTensor:Ia secondaryTensor:mg_crf6(g, v[i], Iv) name:nil];
    }
    MPSGraphTensor *tau_cols[64];
    memset(tau_cols, 0, sizeof tau_cols);
    for (int i = (int)nl - 1; i >= 0; i--) {
        uint32_t jt = pm->joint[i]; int d = pm->dof[i];
        MPSGraphTensor *arm_c = [g constantWithScalar:(double)pm->arm[i] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *dmp_c = [g constantWithScalar:(double)pm->damp[i] dataType:MPSDataTypeFloat32];
        if (jt <= 5u) {
            MPSGraphTensor *t = [g additionWithPrimaryTensor:mg_sl1(g, f[i], (NSInteger)jt, 1)
                secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:arm_c secondaryTensor:mg_sl1(g, pqdd, d, 1) name:nil]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:dmp_c secondaryTensor:mg_sl1(g, pqd, d, 1) name:nil] name:nil] name:nil];
            tau_cols[d] = t;
        } else if (jt == 7u) {
            for (int k = 0; k < 6; k++) {
                MPSGraphTensor *t = [g additionWithPrimaryTensor:mg_sl1(g, f[i], k, 1)
                    secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:arm_c secondaryTensor:mg_sl1(g, pqdd, d+k, 1) name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:dmp_c secondaryTensor:mg_sl1(g, pqd, d+k, 1) name:nil] name:nil] name:nil];
                tau_cols[d+k] = t;
            }
        }
        int p = pm->parent[i];
        if (p >= 0) {
            f[p] = [g additionWithPrimaryTensor:f[p] secondaryTensor:mg_xf(g, Rr[i], pr[i], f[i], B) name:nil];
        }
    }
    NSMutableArray<MPSGraphTensor *> *tarr = [NSMutableArray arrayWithCapacity:nd];
    for (uint32_t d = 0u; d < nd; d++) [tarr addObject:(tau_cols[d] ? tau_cols[d] : z1)];
    MPSGraphTensor *out_tau = [g concatTensors:tarr dimension:1 name:nil];

    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
    if (!rvs_bundle_compile(bun, g, @[pq, pqd, pqdd], @[st, st, st], @[out_tau])) return 0;
    MPSGraphTensorData *dq = [[MPSGraphTensorData alloc] initWithMTLBuffer:bq shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dqd = [[MPSGraphTensorData alloc] initWithMTLBuffer:bqd shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dqdd = [[MPSGraphTensorData alloc] initWithMTLBuffer:bqdd shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dtau = [[MPSGraphTensorData alloc] initWithMTLBuffer:btau shape:sh dataType:MPSDataTypeFloat32];
    rvs_build_args(bun, @[dq, dqd, dqdd], @[dtau], args);
    return 1;
}

static int build_mpsg_crba(const rvs_prep_f *pm, uint32_t B,
                           id<MTLBuffer> bq, id<MTLBuffer> bM,
                           rvs_mps_bundle *bun, rvs_mps_args *args)
{
    if (pm->nl > 32u || pm->nd > 32u) return 0;
    const uint32_t nl = pm->nl, nd = pm->nd;
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_q = @[@(B), @(nd)];
    NSArray<NSNumber *> *sh_M = @[@(B), @(nd * nd)];
    MPSGraphTensor *pq = [g placeholderWithShape:sh_q dataType:MPSDataTypeFloat32 name:@"q"];
    MPSGraphTensor *z1 = [g broadcastTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] toShape:@[@(B), @1] name:nil];
    MPSGraphTensor *o1 = [g broadcastTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32] toShape:@[@(B), @1] name:nil];
    MPSGraphTensor *z33 = [g broadcastTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] toShape:@[@(B), @3, @3] name:nil];

    MPSGraphTensor *Rr[64], *pr[64], *X[64], *Xt[64], *Ic[64];
    for (uint32_t i = 0u; i < nl; i++) {
        mg_rel_pose(g, pm, i, pq, B, z1, o1, &Rr[i], &pr[i]);
        X[i] = mg_build_X6(g, Rr[i], pr[i], B, z1, z33);
        Xt[i] = [g transposeTensor:X[i] dimension:1 withDimension:2 name:nil];
        Ic[i] = [g broadcastTensor:mg_const_f32(g, pm->I6[i], @[@1, @6, @6])
                           toShape:@[@(B), @6, @6] name:nil];
    }
    for (int i = (int)nl - 1; i >= 0; i--) {
        int p = pm->parent[i];
        if (p >= 0) {
            MPSGraphTensor *T = [g matrixMultiplicationWithPrimaryTensor:Ic[i] secondaryTensor:X[i] name:nil];
            MPSGraphTensor *Ip = [g matrixMultiplicationWithPrimaryTensor:Xt[i] secondaryTensor:T name:nil];
            Ic[p] = [g additionWithPrimaryTensor:Ic[p] secondaryTensor:Ip name:nil];
        }
    }
    MPSGraphTensor *Mcell[32][32];
    memset(Mcell, 0, sizeof Mcell);
    for (uint32_t i = 0u; i < nl; i++) {
        uint32_t jt = pm->joint[i]; int di = pm->dof[i];
        MPSGraphTensor *arm_c = [g constantWithScalar:(double)pm->arm[i] dataType:MPSDataTypeFloat32];
        if (jt <= 5u) {
            MPSGraphTensor *F = [g sliceTensor:Ic[i] dimension:2 start:(NSInteger)jt length:1 name:nil];
            MPSGraphTensor *diag = [g reshapeTensor:[g sliceTensor:F dimension:1 start:(NSInteger)jt length:1 name:nil]
                                          withShape:@[@(B), @1] name:nil];
            Mcell[di][di] = [g additionWithPrimaryTensor:diag secondaryTensor:arm_c name:nil];
            int j = (int)i;
            while (pm->parent[j] >= 0) {
                F = [g matrixMultiplicationWithPrimaryTensor:Xt[j] secondaryTensor:F name:nil];
                j = pm->parent[j]; uint32_t jtj = pm->joint[j]; int dj = pm->dof[j];
                if (jtj <= 5u) {
                    MPSGraphTensor *el = [g reshapeTensor:[g sliceTensor:F dimension:1 start:(NSInteger)jtj length:1 name:nil]
                                                withShape:@[@(B), @1] name:nil];
                    Mcell[di][dj] = Mcell[dj][di] = el;
                } else if (jtj == 7u) {
                    for (int k = 0; k < 6; k++) {
                        MPSGraphTensor *el = [g reshapeTensor:[g sliceTensor:F dimension:1 start:k length:1 name:nil]
                                                    withShape:@[@(B), @1] name:nil];
                        Mcell[di][dj+k] = Mcell[dj+k][di] = el;
                    }
                }
            }
        } else if (jt == 7u) {
            for (int r = 0; r < 6; r++) {
                for (int c = 0; c < 6; c++) {
                    MPSGraphTensor *el = [g reshapeTensor:[g sliceTensor:[g sliceTensor:Ic[i] dimension:1 start:r length:1 name:nil]
                                                               dimension:2 start:c length:1 name:nil]
                                                withShape:@[@(B), @1] name:nil];
                    Mcell[di+r][di+c] = (r == c) ? [g additionWithPrimaryTensor:el secondaryTensor:arm_c name:nil] : el;
                }
            }
        }
    }
    NSMutableArray<MPSGraphTensor *> *rows = [NSMutableArray arrayWithCapacity:nd];
    for (uint32_t r = 0u; r < nd; r++) {
        NSMutableArray<MPSGraphTensor *> *cols = [NSMutableArray arrayWithCapacity:nd];
        for (uint32_t c = 0u; c < nd; c++) [cols addObject:(Mcell[r][c] ? Mcell[r][c] : z1)];
        [rows addObject:[g concatTensors:cols dimension:1 name:nil]];
    }
    MPSGraphTensor *out_M = [g concatTensors:rows dimension:1 name:nil];

    MPSGraphShapedType *st_q = [[MPSGraphShapedType alloc] initWithShape:sh_q dataType:MPSDataTypeFloat32];
    if (!rvs_bundle_compile(bun, g, @[pq], @[st_q], @[out_M])) return 0;
    MPSGraphTensorData *dq = [[MPSGraphTensorData alloc] initWithMTLBuffer:bq shape:sh_q dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dM = [[MPSGraphTensorData alloc] initWithMTLBuffer:bM shape:sh_M dataType:MPSDataTypeFloat32];
    rvs_build_args(bun, @[dq], @[dM], args);
    return 1;
}

static int build_mpsg_aba(const rvs_prep_f *pm, uint32_t B,
                          id<MTLBuffer> bq, id<MTLBuffer> bqd,
                          id<MTLBuffer> btau, id<MTLBuffer> bqdd,
                          rvs_mps_bundle *bun, rvs_mps_args *args)
{
    if (pm->nl > 32u || pm->nd > 32u) return 0;
    for (uint32_t i = 0u; i < pm->nl; i++) {
        if (pm->joint[i] == 7u && pm->parent[i] >= 0) return 0;
    }
    const uint32_t nl = pm->nl, nd = pm->nd;
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh = @[@(B), @(nd)];
    MPSGraphTensor *pq = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"q"];
    MPSGraphTensor *pqd = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"qd"];
    MPSGraphTensor *ptau = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"tau"];
    MPSGraphTensor *z1 = [g broadcastTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] toShape:@[@(B), @1] name:nil];
    MPSGraphTensor *o1 = [g broadcastTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32] toShape:@[@(B), @1] name:nil];
    MPSGraphTensor *z33 = [g broadcastTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] toShape:@[@(B), @3, @3] name:nil];
    MPSGraphTensor *z6 = [g broadcastTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] toShape:@[@(B), @6] name:nil];
    float a0v[6] = {0, 0, 0, -pm->grav[0], -pm->grav[1], -pm->grav[2]};
    MPSGraphTensor *a0 = [g broadcastTensor:mg_const_f32(g, a0v, @[@1, @6]) toShape:@[@(B), @6] name:nil];
    float eye6[36] = {0}; for (int k = 0; k < 6; k++) eye6[k*6+k] = 1.0f;
    MPSGraphTensor *I6_id = mg_const_f32(g, eye6, @[@1, @6, @6]);

    MPSGraphTensor *Rr[64], *pr[64], *X[64], *Xt[64], *v[64], *c[64], *IA[64], *pA[64];
    MPSGraphTensor *U[64], *D[64], *us[64], *Ireg6[64], *u6[64], *a[64];
    for (uint32_t i = 0u; i < nl; i++) {
        mg_rel_pose(g, pm, i, pq, B, z1, o1, &Rr[i], &pr[i]);
        X[i] = mg_build_X6(g, Rr[i], pr[i], B, z1, z33);
        Xt[i] = [g transposeTensor:X[i] dimension:1 withDimension:2 name:nil];
        int p = pm->parent[i], d = pm->dof[i];
        uint32_t jt = pm->joint[i];
        MPSGraphTensor *vj = z6;
        if (jt <= 5u) {
            NSMutableArray<MPSGraphTensor *> *vjl = [NSMutableArray arrayWithCapacity:6];
            MPSGraphTensor *qdi = mg_sl1(g, pqd, d, 1);
            for (uint32_t k = 0u; k < 6u; k++) [vjl addObject:(k == jt ? qdi : z1)];
            vj = [g concatTensors:vjl dimension:1 name:nil];
        } else if (jt == 7u) {
            vj = [g sliceTensor:pqd dimension:1 start:d length:6 name:nil];
        }
        if (p < 0) { v[i] = vj; c[i] = z6; }
        else {
            v[i] = [g additionWithPrimaryTensor:mg_xm(g, Rr[i], pr[i], v[p], B) secondaryTensor:vj name:nil];
            c[i] = mg_crm6(g, v[i], vj);
        }
        MPSGraphTensor *I6 = mg_const_f32(g, pm->I6[i], @[@1, @6, @6]);
        IA[i] = [g broadcastTensor:I6 toShape:@[@(B), @6, @6] name:nil];
        MPSGraphTensor *Iv = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:I6
            secondaryTensor:[g reshapeTensor:v[i] withShape:@[@(B), @6, @1] name:nil] name:nil] withShape:@[@(B), @6] name:nil];
        pA[i] = mg_crf6(g, v[i], Iv);
    }
    for (int i = (int)nl - 1; i >= 0; i--) {
        uint32_t jt = pm->joint[i]; int d = pm->dof[i], p = pm->parent[i];
        MPSGraphTensor *arm_c = [g constantWithScalar:(double)pm->arm[i] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *dmp_c = [g constantWithScalar:(double)pm->damp[i] dataType:MPSDataTypeFloat32];
        if (jt <= 5u) {
            U[i] = [g sliceTensor:IA[i] dimension:2 start:(NSInteger)jt length:1 name:nil]; // [B,6,1]
            MPSGraphTensor *ujt = [g sliceTensor:U[i] dimension:1 start:(NSInteger)jt length:1 name:nil]; // [B,1,1]
            D[i] = [g additionWithPrimaryTensor:ujt secondaryTensor:arm_c name:nil];
            MPSGraphTensor *tau_d = [g reshapeTensor:mg_sl1(g, ptau, d, 1) withShape:@[@(B), @1, @1] name:nil];
            MPSGraphTensor *qd_d = [g reshapeTensor:mg_sl1(g, pqd, d, 1) withShape:@[@(B), @1, @1] name:nil];
            MPSGraphTensor *pAjt = [g reshapeTensor:mg_sl1(g, pA[i], (NSInteger)jt, 1) withShape:@[@(B), @1, @1] name:nil];
            us[i] = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:tau_d
                secondaryTensor:[g multiplicationWithPrimaryTensor:dmp_c secondaryTensor:qd_d name:nil] name:nil]
                secondaryTensor:pAjt name:nil];
            if (p >= 0) {
                MPSGraphTensor *Ut = [g transposeTensor:U[i] dimension:1 withDimension:2 name:nil];
                MPSGraphTensor *UU = [g matrixMultiplicationWithPrimaryTensor:U[i] secondaryTensor:Ut name:nil];
                MPSGraphTensor *Ia = [g subtractionWithPrimaryTensor:IA[i]
                    secondaryTensor:[g divisionWithPrimaryTensor:UU secondaryTensor:D[i] name:nil] name:nil];
                MPSGraphTensor *Iac = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:Ia
                    secondaryTensor:[g reshapeTensor:c[i] withShape:@[@(B), @6, @1] name:nil] name:nil] withShape:@[@(B), @6] name:nil];
                MPSGraphTensor *UuD = [g reshapeTensor:[g multiplicationWithPrimaryTensor:U[i]
                    secondaryTensor:[g divisionWithPrimaryTensor:us[i] secondaryTensor:D[i] name:nil] name:nil] withShape:@[@(B), @6] name:nil];
                MPSGraphTensor *pa = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:pA[i] secondaryTensor:Iac name:nil]
                                                  secondaryTensor:UuD name:nil];
                MPSGraphTensor *Ip = [g matrixMultiplicationWithPrimaryTensor:Xt[i]
                    secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:Ia secondaryTensor:X[i] name:nil] name:nil];
                IA[p] = [g additionWithPrimaryTensor:IA[p] secondaryTensor:Ip name:nil];
                pA[p] = [g additionWithPrimaryTensor:pA[p] secondaryTensor:mg_xf(g, Rr[i], pr[i], pa, B) name:nil];
            }
        } else if (jt == 7u) {
            Ireg6[i] = [g additionWithPrimaryTensor:IA[i]
                secondaryTensor:[g multiplicationWithPrimaryTensor:arm_c secondaryTensor:I6_id name:nil] name:nil];
            MPSGraphTensor *t6 = [g sliceTensor:ptau dimension:1 start:d length:6 name:nil];
            MPSGraphTensor *q6 = [g sliceTensor:pqd dimension:1 start:d length:6 name:nil];
            u6[i] = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:t6
                secondaryTensor:[g multiplicationWithPrimaryTensor:dmp_c secondaryTensor:q6 name:nil] name:nil]
                secondaryTensor:pA[i] name:nil];
        } else if (p >= 0) {
            MPSGraphTensor *Iac = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:IA[i]
                secondaryTensor:[g reshapeTensor:c[i] withShape:@[@(B), @6, @1] name:nil] name:nil] withShape:@[@(B), @6] name:nil];
            MPSGraphTensor *pa = [g additionWithPrimaryTensor:pA[i] secondaryTensor:Iac name:nil];
            MPSGraphTensor *Ip = [g matrixMultiplicationWithPrimaryTensor:Xt[i]
                secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:IA[i] secondaryTensor:X[i] name:nil] name:nil];
            IA[p] = [g additionWithPrimaryTensor:IA[p] secondaryTensor:Ip name:nil];
            pA[p] = [g additionWithPrimaryTensor:pA[p] secondaryTensor:mg_xf(g, Rr[i], pr[i], pa, B) name:nil];
        }
    }
    MPSGraphTensor *qdd_cols[64];
    memset(qdd_cols, 0, sizeof qdd_cols);
    for (uint32_t i = 0u; i < nl; i++) {
        int p = pm->parent[i], d = pm->dof[i];
        uint32_t jt = pm->joint[i];
        MPSGraphTensor *ap = (p < 0)
            ? mg_xm(g, Rr[i], pr[i], a0, B)
            : [g additionWithPrimaryTensor:mg_xm(g, Rr[i], pr[i], a[p], B) secondaryTensor:c[i] name:nil];
        if (jt <= 5u) {
            MPSGraphTensor *Ut = [g transposeTensor:U[i] dimension:1 withDimension:2 name:nil];
            MPSGraphTensor *ua = [g matrixMultiplicationWithPrimaryTensor:Ut
                secondaryTensor:[g reshapeTensor:ap withShape:@[@(B), @6, @1] name:nil] name:nil];
            MPSGraphTensor *qi = [g reshapeTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:us[i] secondaryTensor:ua name:nil]
                                                               secondaryTensor:D[i] name:nil] withShape:@[@(B), @1] name:nil];
            qdd_cols[d] = qi;
            NSMutableArray<MPSGraphTensor *> *ajl = [NSMutableArray arrayWithCapacity:6];
            for (uint32_t k = 0u; k < 6u; k++) [ajl addObject:(k == jt ? qi : z1)];
            a[i] = [g additionWithPrimaryTensor:ap secondaryTensor:[g concatTensors:ajl dimension:1 name:nil] name:nil];
        } else if (jt == 7u) {
            MPSGraphTensor *Ia_ap = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:IA[i]
                secondaryTensor:[g reshapeTensor:ap withShape:@[@(B), @6, @1] name:nil] name:nil] withShape:@[@(B), @6] name:nil];
            MPSGraphTensor *rhs = [g reshapeTensor:[g subtractionWithPrimaryTensor:u6[i] secondaryTensor:Ia_ap name:nil]
                                         withShape:@[@(B), @6, @1] name:nil];
            MPSGraphTensor *q6 = [g reshapeTensor:mg_chol_solve_small(g, Ireg6[i], rhs, B, 6u, 1u)
                                        withShape:@[@(B), @6] name:nil];
            for (int k = 0; k < 6; k++) qdd_cols[d+k] = mg_sl1(g, q6, k, 1);
            a[i] = [g additionWithPrimaryTensor:ap secondaryTensor:q6 name:nil];
        } else {
            a[i] = ap;
        }
    }
    NSMutableArray<MPSGraphTensor *> *qarr = [NSMutableArray arrayWithCapacity:nd];
    for (uint32_t d = 0u; d < nd; d++) [qarr addObject:(qdd_cols[d] ? qdd_cols[d] : z1)];
    MPSGraphTensor *out_qdd = [g concatTensors:qarr dimension:1 name:nil];

    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
    if (!rvs_bundle_compile(bun, g, @[pq, pqd, ptau], @[st, st, st], @[out_qdd])) return 0;
    MPSGraphTensorData *dq = [[MPSGraphTensorData alloc] initWithMTLBuffer:bq shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dqd = [[MPSGraphTensorData alloc] initWithMTLBuffer:bqd shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dtau = [[MPSGraphTensorData alloc] initWithMTLBuffer:btau shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dqdd = [[MPSGraphTensorData alloc] initWithMTLBuffer:bqdd shape:sh dataType:MPSDataTypeFloat32];
    rvs_build_args(bun, @[dq, dqd, dtau], @[dqdd], args);
    return 1;
}

// Reusable 1-step MPSGraph bundles for batched nonlinear Riccati iLQR:
//   - init_rollout_step: x_{t+1} = f(x_t, u_t)
//   - bwd_step: Riccati backward step with box active-set + Cholesky solve
//   - fwd_step: Closed-loop forward rollout step (alpha = 1.0)
//   - pack_out: Transposes T+1 [B, nx] / T [B, nu] slices to [B, T+1, nx] / [B, T, nu]
static int build_mpsg_ilqr_bundles(const bm_robotics_ilqr_params *ip,
                                   uint32_t B, rvs_mps_bundle *b_init,
                                   rvs_mps_bundle *b_term,
                                   rvs_mps_bundle *b_bwd,
                                   rvs_mps_bundle *b_fwd,
                                   rvs_mps_bundle *b_pack_x,
                                   rvs_mps_bundle *b_pack_u)
{
    const uint32_t nx = ip->n_x, nu = ip->n_u, T = ip->horizon;
    if (nu > 12u || T > 64u) return 0;
    const uint32_t h_nx = nx >> 1;
    const int is_nl = (ip->dyn_type == BM_ROBOTICS_ILQR_DYN_NONLINEAR);

    float eye_nx[32*32] = {0}, eye_nu[16*16] = {0}, perm_nx[32*32] = {0};
    for (uint32_t i = 0u; i < nx; i++) {
        eye_nx[i*nx+i] = 1.0f;
        perm_nx[i*nx+((i + h_nx) % nx)] = 1.0f;
    }
    for (uint32_t m = 0u; m < nu; m++) eye_nu[m*nu+m] = 1.0f;

    NSArray<NSNumber *> *sh_A = @[@(B), @(nx), @(nx)];
    NSArray<NSNumber *> *sh_B = @[@(B), @(nx), @(nu)];
    NSArray<NSNumber *> *sh_x = @[@(B), @(nx)];
    NSArray<NSNumber *> *sh_u = @[@(B), @(nu)];
    NSArray<NSNumber *> *sh_K = @[@(B), @(nu), @(nx)];
    MPSGraphShapedType *st_A = [[MPSGraphShapedType alloc] initWithShape:sh_A dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_B = [[MPSGraphShapedType alloc] initWithShape:sh_B dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_x = [[MPSGraphShapedType alloc] initWithShape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_u = [[MPSGraphShapedType alloc] initWithShape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_K = [[MPSGraphShapedType alloc] initWithShape:sh_K dataType:MPSDataTypeFloat32];

    // 1. init_step: (A, B, d, x_t, u_t, umin, umax) -> (u_clamped, x_{t+1})
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *pA = [g placeholderWithShape:sh_A dataType:MPSDataTypeFloat32 name:@"A"];
        MPSGraphTensor *pB = [g placeholderWithShape:sh_B dataType:MPSDataTypeFloat32 name:@"B"];
        MPSGraphTensor *pd = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"d"];
        MPSGraphTensor *px = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"x"];
        MPSGraphTensor *pu = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"u"];
        MPSGraphTensor *pmin = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"umin"];
        MPSGraphTensor *pmax = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"umax"];
        MPSGraphTensor *uc = [g clampWithTensor:pu minValueTensor:pmin maxValueTensor:pmax name:nil];
        MPSGraphTensor *Ax = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:pA
            secondaryTensor:[g reshapeTensor:px withShape:@[@(B), @(nx), @1] name:nil] name:nil] withShape:sh_x name:nil];
        MPSGraphTensor *Bu = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:pB
            secondaryTensor:[g reshapeTensor:uc withShape:@[@(B), @(nu), @1] name:nil] name:nil] withShape:sh_x name:nil];
        MPSGraphTensor *xn = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:Ax secondaryTensor:Bu name:nil]
                                          secondaryTensor:pd name:nil];
        if (is_nl) {
            MPSGraphTensor *P = mg_const_f32(g, perm_nx, @[@1, @(nx), @(nx)]);
            MPSGraphTensor *xp = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:P
                secondaryTensor:[g reshapeTensor:px withShape:@[@(B), @(nx), @1] name:nil] name:nil] withShape:sh_x name:nil];
            MPSGraphTensor *nl1 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)ip->g_nl dataType:MPSDataTypeFloat32]
                                                     secondaryTensor:[g sinWithTensor:xp name:nil] name:nil];
            MPSGraphTensor *nl2 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)ip->c_nl dataType:MPSDataTypeFloat32]
                                                     secondaryTensor:[g tanhWithTensor:px name:nil] name:nil];
            xn = [g additionWithPrimaryTensor:xn secondaryTensor:[g additionWithPrimaryTensor:nl1 secondaryTensor:nl2 name:nil] name:nil];
        }
        if (!rvs_bundle_compile(b_init, g, @[pA, pB, pd, px, pu, pmin, pmax],
                                @[st_A, st_B, st_x, st_x, st_u, st_u, st_u],
                                @[uc, xn])) return 0;
    }

    // 2. term_init: (Qf, x_T, xr_T) -> (Vx, Vxx)
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *pQf = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"Qf"];
        MPSGraphTensor *px = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"xT"];
        MPSGraphTensor *pxr = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"xrT"];
        MPSGraphTensor *Vx = [g multiplicationWithPrimaryTensor:pQf
            secondaryTensor:[g subtractionWithPrimaryTensor:px secondaryTensor:pxr name:nil] name:nil];
        MPSGraphTensor *Inx = mg_const_f32(g, eye_nx, @[@1, @(nx), @(nx)]);
        MPSGraphTensor *Vxx = [g multiplicationWithPrimaryTensor:[g reshapeTensor:pQf withShape:@[@(B), @(nx), @1] name:nil]
                                                 secondaryTensor:Inx name:nil];
        if (!rvs_bundle_compile(b_term, g, @[pQf, px, pxr], @[st_x, st_x, st_x], @[Vx, Vxx])) return 0;
    }

    // 3. bwd_step: (A, B, Q, R, x_t, xr_t, u_t, umin, umax, Vx, Vxx) -> (k_t, K_t, Vx_out, Vxx_out)
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *pA = [g placeholderWithShape:sh_A dataType:MPSDataTypeFloat32 name:@"A"];
        MPSGraphTensor *pB = [g placeholderWithShape:sh_B dataType:MPSDataTypeFloat32 name:@"B"];
        MPSGraphTensor *pQ = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"Q"];
        MPSGraphTensor *pR = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"R"];
        MPSGraphTensor *px = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"x"];
        MPSGraphTensor *pxr = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"xr"];
        MPSGraphTensor *pu = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"u"];
        MPSGraphTensor *pmin = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"umin"];
        MPSGraphTensor *pmax = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"umax"];
        MPSGraphTensor *pVx = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"Vx"];
        MPSGraphTensor *pVxx = [g placeholderWithShape:sh_A dataType:MPSDataTypeFloat32 name:@"Vxx"];

        MPSGraphTensor *Inx = mg_const_f32(g, eye_nx, @[@1, @(nx), @(nx)]);
        MPSGraphTensor *Inu = mg_const_f32(g, eye_nu, @[@1, @(nu), @(nu)]);
        MPSGraphTensor *Fx = pA;
        if (is_nl) {
            MPSGraphTensor *P = mg_const_f32(g, perm_nx, @[@1, @(nx), @(nx)]);
            MPSGraphTensor *xp = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:P
                secondaryTensor:[g reshapeTensor:px withShape:@[@(B), @(nx), @1] name:nil] name:nil] withShape:sh_x name:nil];
            MPSGraphTensor *dc = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)ip->g_nl dataType:MPSDataTypeFloat32]
                                                    secondaryTensor:[g cosWithTensor:xp name:nil] name:nil];
            MPSGraphTensor *th = [g tanhWithTensor:px name:nil];
            MPSGraphTensor *dt = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)ip->c_nl dataType:MPSDataTypeFloat32]
                secondaryTensor:[g subtractionWithPrimaryTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32]
                                                secondaryTensor:[g multiplicationWithPrimaryTensor:th secondaryTensor:th name:nil] name:nil] name:nil];
            Fx = [g additionWithPrimaryTensor:Fx secondaryTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:dc withShape:@[@(B), @(nx), @1] name:nil] secondaryTensor:P name:nil] name:nil];
            Fx = [g additionWithPrimaryTensor:Fx secondaryTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:dt withShape:@[@(B), @(nx), @1] name:nil] secondaryTensor:Inx name:nil] name:nil];
        }
        MPSGraphTensor *Fxt = [g transposeTensor:Fx dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *Bt = [g transposeTensor:pB dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *Vxc = [g reshapeTensor:pVx withShape:@[@(B), @(nx), @1] name:nil];

        MPSGraphTensor *Qx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pQ secondaryTensor:[g subtractionWithPrimaryTensor:px secondaryTensor:pxr name:nil] name:nil]
            secondaryTensor:[g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:Fxt secondaryTensor:Vxc name:nil] withShape:sh_x name:nil] name:nil];
        MPSGraphTensor *Qu = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pR secondaryTensor:pu name:nil]
            secondaryTensor:[g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:Bt secondaryTensor:Vxc name:nil] withShape:sh_u name:nil] name:nil];

        MPSGraphTensor *txx = [g matrixMultiplicationWithPrimaryTensor:pVxx secondaryTensor:Fx name:nil];
        MPSGraphTensor *Qxx = [g additionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:Fxt secondaryTensor:txx name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:pQ withShape:@[@(B), @(nx), @1] name:nil] secondaryTensor:Inx name:nil] name:nil];
        MPSGraphTensor *Qux = [g matrixMultiplicationWithPrimaryTensor:Bt secondaryTensor:txx name:nil];
        MPSGraphTensor *tux = [g matrixMultiplicationWithPrimaryTensor:Bt secondaryTensor:pVxx name:nil];
        MPSGraphTensor *Quu = [g additionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:tux secondaryTensor:pB name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:pR withShape:@[@(B), @(nu), @1] name:nil] secondaryTensor:Inu name:nil] name:nil];

        // Box active-set clamp mask
        MPSGraphTensor *tol_b = [g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *z0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *lo_hit = [g logicalANDWithPrimaryTensor:[g lessThanOrEqualToWithPrimaryTensor:pu secondaryTensor:[g additionWithPrimaryTensor:pmin secondaryTensor:tol_b name:nil] name:nil]
                                                secondaryTensor:[g greaterThanWithPrimaryTensor:Qu secondaryTensor:z0 name:nil] name:nil];
        MPSGraphTensor *hi_hit = [g logicalANDWithPrimaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:pu secondaryTensor:[g subtractionWithPrimaryTensor:pmax secondaryTensor:tol_b name:nil] name:nil]
                                                secondaryTensor:[g lessThanWithPrimaryTensor:Qu secondaryTensor:z0 name:nil] name:nil];
        MPSGraphTensor *clamped = [g logicalORWithPrimaryTensor:lo_hit secondaryTensor:hi_hit name:nil]; // [B, nu] bool
        MPSGraphTensor *cm_row = [g reshapeTensor:clamped withShape:@[@(B), @(nu), @1] name:nil];
        MPSGraphTensor *cm_col = [g reshapeTensor:clamped withShape:@[@(B), @1, @(nu)] name:nil];
        MPSGraphTensor *cm_mat = [g logicalORWithPrimaryTensor:cm_row secondaryTensor:cm_col name:nil];
        MPSGraphTensor *reg_c = [g constantWithScalar:(double)ip->reg_min dataType:MPSDataTypeFloat32];
        MPSGraphTensor *Qreg = [g additionWithPrimaryTensor:Quu secondaryTensor:[g multiplicationWithPrimaryTensor:reg_c secondaryTensor:Inu name:nil] name:nil];
        MPSGraphTensor *Qeff = [g selectWithPredicateTensor:cm_mat truePredicateTensor:[g broadcastTensor:Inu toShape:@[@(B), @(nu), @(nu)] name:nil] falsePredicateTensor:Qreg name:nil];

        MPSGraphTensor *neg_Qu = [g selectWithPredicateTensor:cm_row truePredicateTensor:[g broadcastTensor:z0 toShape:@[@(B), @(nu), @1] name:nil]
            falsePredicateTensor:[g negativeWithTensor:[g reshapeTensor:Qu withShape:@[@(B), @(nu), @1] name:nil] name:nil] name:nil];
        MPSGraphTensor *neg_Qux = [g selectWithPredicateTensor:cm_row truePredicateTensor:[g broadcastTensor:z0 toShape:sh_K name:nil]
            falsePredicateTensor:[g negativeWithTensor:Qux name:nil] name:nil];
        MPSGraphTensor *rhs = [g concatTensors:@[neg_Qu, neg_Qux] dimension:2 name:nil];
        MPSGraphTensor *sol = mg_chol_solve_small(g, Qeff, rhs, B, nu, 1u + nx);
        MPSGraphTensor *kt = [g reshapeTensor:[g sliceTensor:sol dimension:2 start:0 length:1 name:nil] withShape:sh_u name:nil];
        MPSGraphTensor *Kt = [g sliceTensor:sol dimension:2 start:1 length:(NSInteger)nx name:nil];

        MPSGraphTensor *Ktt = [g transposeTensor:Kt dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *Quxt = [g transposeTensor:Qux dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *ktc = [g reshapeTensor:kt withShape:@[@(B), @(nu), @1] name:nil];
        MPSGraphTensor *Qk = [g additionWithPrimaryTensor:[g reshapeTensor:Qu withShape:@[@(B), @(nu), @1] name:nil]
            secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:Quu secondaryTensor:ktc name:nil] name:nil];
        MPSGraphTensor *QK = [g matrixMultiplicationWithPrimaryTensor:Quu secondaryTensor:Kt name:nil];
        MPSGraphTensor *Vx_o = [g additionWithPrimaryTensor:Qx
            secondaryTensor:[g reshapeTensor:[g additionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:Ktt secondaryTensor:Qk name:nil]
                                                          secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:Quxt secondaryTensor:ktc name:nil] name:nil] withShape:sh_x name:nil] name:nil];
        MPSGraphTensor *Vxx_o = [g additionWithPrimaryTensor:Qxx
            secondaryTensor:[g additionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:Ktt secondaryTensor:[g additionWithPrimaryTensor:QK secondaryTensor:Qux name:nil] name:nil]
                                         secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:Quxt secondaryTensor:Kt name:nil] name:nil] name:nil];
        Vxx_o = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
            secondaryTensor:[g additionWithPrimaryTensor:Vxx_o secondaryTensor:[g transposeTensor:Vxx_o dimension:1 withDimension:2 name:nil] name:nil] name:nil];

        if (!rvs_bundle_compile(b_bwd, g,
                                @[pA, pB, pQ, pR, px, pxr, pu, pmin, pmax, pVx, pVxx],
                                @[st_A, st_B, st_x, st_u, st_x, st_x, st_u, st_u, st_u, st_x, st_A],
                                @[kt, Kt, Vx_o, Vxx_o])) return 0;
    }

    // 4. fwd_step: (A, B, d, x_cur, x_new, u_cur, k_t, K_t, umin, umax) -> (u_new, x_next)
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *pA = [g placeholderWithShape:sh_A dataType:MPSDataTypeFloat32 name:@"A"];
        MPSGraphTensor *pB = [g placeholderWithShape:sh_B dataType:MPSDataTypeFloat32 name:@"B"];
        MPSGraphTensor *pd = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"d"];
        MPSGraphTensor *pxc = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"xc"];
        MPSGraphTensor *pxn = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"xn"];
        MPSGraphTensor *puc = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"uc"];
        MPSGraphTensor *pk = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"k"];
        MPSGraphTensor *pK = [g placeholderWithShape:sh_K dataType:MPSDataTypeFloat32 name:@"K"];
        MPSGraphTensor *pmin = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"umin"];
        MPSGraphTensor *pmax = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"umax"];

        MPSGraphTensor *dx = [g reshapeTensor:[g subtractionWithPrimaryTensor:pxn secondaryTensor:pxc name:nil]
                                    withShape:@[@(B), @(nx), @1] name:nil];
        MPSGraphTensor *Kdx = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:pK secondaryTensor:dx name:nil]
                                     withShape:sh_u name:nil];
        MPSGraphTensor *un = [g clampWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:puc secondaryTensor:pk name:nil] secondaryTensor:Kdx name:nil]
                                 minValueTensor:pmin maxValueTensor:pmax name:nil];
        MPSGraphTensor *Ax = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:pA
            secondaryTensor:[g reshapeTensor:pxn withShape:@[@(B), @(nx), @1] name:nil] name:nil] withShape:sh_x name:nil];
        MPSGraphTensor *Bu = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:pB
            secondaryTensor:[g reshapeTensor:un withShape:@[@(B), @(nu), @1] name:nil] name:nil] withShape:sh_x name:nil];
        MPSGraphTensor *xnext = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:Ax secondaryTensor:Bu name:nil]
                                             secondaryTensor:pd name:nil];
        if (is_nl) {
            MPSGraphTensor *P = mg_const_f32(g, perm_nx, @[@1, @(nx), @(nx)]);
            MPSGraphTensor *xp = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:P
                secondaryTensor:[g reshapeTensor:pxn withShape:@[@(B), @(nx), @1] name:nil] name:nil] withShape:sh_x name:nil];
            MPSGraphTensor *nl1 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)ip->g_nl dataType:MPSDataTypeFloat32]
                                                     secondaryTensor:[g sinWithTensor:xp name:nil] name:nil];
            MPSGraphTensor *nl2 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)ip->c_nl dataType:MPSDataTypeFloat32]
                                                     secondaryTensor:[g tanhWithTensor:pxn name:nil] name:nil];
            xnext = [g additionWithPrimaryTensor:xnext secondaryTensor:[g additionWithPrimaryTensor:nl1 secondaryTensor:nl2 name:nil] name:nil];
        }
        if (!rvs_bundle_compile(b_fwd, g,
                                @[pA, pB, pd, pxc, pxn, puc, pk, pK, pmin, pmax],
                                @[st_A, st_B, st_x, st_x, st_x, st_u, st_u, st_K, st_u, st_u],
                                @[un, xnext])) return 0;
    }

    // 5. pack_x: stack T+1 [B, nx] -> [B, T+1, nx]
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSMutableArray<MPSGraphTensor *> *feeds = [NSMutableArray arrayWithCapacity:T + 1u];
        NSMutableArray<MPSGraphShapedType *> *fts = [NSMutableArray arrayWithCapacity:T + 1u];
        for (uint32_t t = 0u; t <= T; t++) {
            [feeds addObject:[g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:nil]];
            [fts addObject:st_x];
        }
        MPSGraphTensor *out_x = [g stackTensors:feeds axis:1 name:nil];
        if (!rvs_bundle_compile(b_pack_x, g, feeds, fts, @[out_x])) return 0;
    }

    // 6. pack_u: stack T [B, nu] -> [B, T, nu]
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSMutableArray<MPSGraphTensor *> *feeds = [NSMutableArray arrayWithCapacity:T];
        NSMutableArray<MPSGraphShapedType *> *fts = [NSMutableArray arrayWithCapacity:T];
        for (uint32_t t = 0u; t < T; t++) {
            [feeds addObject:[g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:nil]];
            [fts addObject:st_u];
        }
        MPSGraphTensor *out_u = [g stackTensors:feeds axis:1 name:nil];
        if (!rvs_bundle_compile(b_pack_u, g, feeds, fts, @[out_u])) return 0;
    }
    return 1;
}


// ---------------------------------------------------------------------------
// Benchmark State, Execution, Strict Verification & Cleanup
// ---------------------------------------------------------------------------

typedef struct robvs_state {
    robvs_kind kind;
    robvs_cand base_cand;

    uint32_t B;
    uint32_t nd;      // n_dof (dynamics/contact) or n_x (ilqr)
    uint32_t nu;      // n_u (ilqr)
    uint32_t n_steps; // n_steps (contact) or horizon T (ilqr)

    bm_robotics_model model;
    rvs_prep_d prep_d;
    rvs_prep_f prep_f;
    bm_robotics_contact_params cp;
    bm_robotics_ilqr_params ip;

    bm_gpu_robotics *eng;

    // OURS Metal buffers (disjoint from BASE)
    id<MTLBuffer> o_q, o_qd, o_qdd, o_tau, o_M, o_qo, o_qdo, o_sum;
    id<MTLBuffer> o_A, o_B, o_d, o_Q, o_R, o_Qf, o_x0, o_xr, o_ui, o_umin, o_umax, o_xo, o_uo;

    // BASE CPU / Accelerate buffers (disjoint from OURS, zero malloc in timing)
    float *b_q, *b_qd, *b_qdd, *b_tau, *b_M, *b_qo, *b_qdo;
    float *b_A, *b_B, *b_d, *b_Q, *b_R, *b_Qf, *b_x0, *b_xr, *b_ui, *b_umin, *b_umax, *b_xo, *b_uo;
    float *b_ws;
    size_t b_ws_stride;

    // BASE MPSGraph state (disjoint from OURS & CPU BASE)
    int has_mpsg;
    id<MTLBuffer> mg_q, mg_qd, mg_qdd, mg_tau, mg_M;
    rvs_mps_bundle mg_bun;
    rvs_mps_args mg_args;

    // MPSGraph iLQR reusable bundles + pre-built args
    rvs_mps_bundle mg_il_init, mg_il_term, mg_il_bwd, mg_il_fwd, mg_il_px, mg_il_pu;
    rvs_mps_args mg_il_a_init[64];
    rvs_mps_args mg_il_a_term[2];
    rvs_mps_args mg_il_a_bwd[2][64];
    rvs_mps_args mg_il_a_fwd[2][64];
    rvs_mps_args mg_il_a_px[2];
    rvs_mps_args mg_il_a_pu[2];
    NSMutableArray<id<MTLBuffer>> *mg_keep;
    id<MTLBuffer> mg_xo, mg_uo;
} robvs_state;

static void robvs_release(void *ptr)
{
    robvs_state *st = (robvs_state *)ptr;
    if (!st) return;
    @autoreleasepool {
        bm_gpu_robotics_free(st->eng);
        st->o_q = nil; st->o_qd = nil; st->o_qdd = nil; st->o_tau = nil;
        st->o_M = nil; st->o_qo = nil; st->o_qdo = nil; st->o_sum = nil;
        st->o_A = nil; st->o_B = nil; st->o_d = nil; st->o_Q = nil;
        st->o_R = nil; st->o_Qf = nil; st->o_x0 = nil; st->o_xr = nil;
        st->o_ui = nil; st->o_umin = nil; st->o_umax = nil;
        st->o_xo = nil; st->o_uo = nil;

        free(st->b_q); free(st->b_qd); free(st->b_qdd); free(st->b_tau);
        free(st->b_M); free(st->b_qo); free(st->b_qdo);
        free(st->b_A); free(st->b_B); free(st->b_d); free(st->b_Q);
        free(st->b_R); free(st->b_Qf); free(st->b_x0); free(st->b_xr);
        free(st->b_ui); free(st->b_umin); free(st->b_umax);
        free(st->b_xo); free(st->b_uo); free(st->b_ws);

        st->mg_q = nil; st->mg_qd = nil; st->mg_qdd = nil;
        st->mg_tau = nil; st->mg_M = nil;
        rvs_args_clear(&st->mg_args);
        rvs_bundle_clear(&st->mg_bun);

        for (uint32_t t = 0u; t < 64u; t++) {
            rvs_args_clear(&st->mg_il_a_init[t]);
            rvs_args_clear(&st->mg_il_a_bwd[0][t]);
            rvs_args_clear(&st->mg_il_a_bwd[1][t]);
            rvs_args_clear(&st->mg_il_a_fwd[0][t]);
            rvs_args_clear(&st->mg_il_a_fwd[1][t]);
        }
        for (int p = 0; p < 2; p++) {
            rvs_args_clear(&st->mg_il_a_term[p]);
            rvs_args_clear(&st->mg_il_a_px[p]);
            rvs_args_clear(&st->mg_il_a_pu[p]);
        }
        rvs_bundle_clear(&st->mg_il_init);
        rvs_bundle_clear(&st->mg_il_term);
        rvs_bundle_clear(&st->mg_il_bwd);
        rvs_bundle_clear(&st->mg_il_fwd);
        rvs_bundle_clear(&st->mg_il_px);
        rvs_bundle_clear(&st->mg_il_pu);
        st->mg_keep = nil;
        st->mg_xo = nil;
        st->mg_uo = nil;
        free(st);
    }
}

static const char *robvs_cand_name(robvs_kind k, robvs_cand c)
{
    switch (c) {
    case RC_GCD_10C:   return "gcd.10c";
    case RC_ACCEL_10C: return (k == RVS_GPU_ABA || k == RVS_HETERO_ABA)
                                  ? "accel.lapack.10c" : "accel.10c";
    case RC_CPU_1T:    return "cpu.1t";
    case RC_MPSG_L1:   return "mpsg.L1.ev";
    case RC_MPSG_L0:   return "mpsg.L0.ev";
    case RC_MPSG_EX_L1:return "mpsg.exL1.ev";
    case RC_MPSG_EX_L0:return "mpsg.exL0.ev";
    }
    return "unknown";
}

static bm_status run_ours_once(robvs_state *st)
{
    switch (st->kind) {
    case RVS_HETERO_RNEA: {
        bm_robotics_rnea_params rp = {st->B, 0u, 0u};
        return bm_gpu_robotics_rnea_f32(
            st->eng, &st->model, (__bridge void *)st->o_q,
            (__bridge void *)st->o_qd, (__bridge void *)st->o_qdd, NULL,
            (__bridge void *)st->o_tau, &rp, NULL);
    }
    case RVS_GPU_CRBA: {
        bm_robotics_crba_params crp = {st->B, 0u, 0u};
        return bm_gpu_robotics_crba_f32(st->eng, &st->model,
                                        (__bridge void *)st->o_q,
                                        (__bridge void *)st->o_M, &crp, NULL);
    }
    case RVS_GPU_ABA:
    case RVS_HETERO_ABA: {
        bm_robotics_aba_params ap = {st->B, 0u, 0u};
        return bm_gpu_robotics_aba_f32(
            st->eng, &st->model, (__bridge void *)st->o_q,
            (__bridge void *)st->o_qd, (__bridge void *)st->o_tau, NULL,
            (__bridge void *)st->o_qdd, &ap, NULL);
    }
    case RVS_GPU_CONTACT:
        return bm_gpu_robotics_step_contact_f32(
            st->eng, &st->model, (__bridge void *)st->o_q,
            (__bridge void *)st->o_qd, (__bridge void *)st->o_tau, NULL,
            (__bridge void *)st->o_qo, (__bridge void *)st->o_qdo, NULL, NULL,
            &st->cp, NULL);
    case RVS_GPU_ILQR:
        return bm_gpu_robotics_ilqr_f32(
            st->eng, (__bridge void *)st->o_A, (__bridge void *)st->o_B,
            (__bridge void *)st->o_d, (__bridge void *)st->o_Q,
            (__bridge void *)st->o_R, (__bridge void *)st->o_Qf,
            (__bridge void *)st->o_x0, (__bridge void *)st->o_xr,
            (__bridge void *)st->o_ui, (__bridge void *)st->o_umin,
            (__bridge void *)st->o_umax, (__bridge void *)st->o_xo,
            (__bridge void *)st->o_uo, NULL, &st->ip, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(robvs_state *st, robvs_cand c)
{
    if (is_mpsg_cand(c)) {
        if (!st->has_mpsg) return BM_ERR_UNSUPPORTED;
        @autoreleasepool {
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_rvs_q];
            if (!mcb) return BM_ERR_METAL;
            if (st->kind == RVS_GPU_ILQR) {
                const uint32_t T = st->n_steps;
                for (uint32_t t = 0u; t < T; t++) {
                    bm_status s = rvs_encode_bundle(mcb, &st->mg_il_init, &st->mg_il_a_init[t], c);
                    if (s != BM_OK) return s;
                }
                for (uint32_t it = 0u; it < st->ip.max_iters; it++) {
                    int p = (int)(it & 1u);
                    bm_status s = rvs_encode_bundle(mcb, &st->mg_il_term, &st->mg_il_a_term[p], c);
                    if (s != BM_OK) return s;
                    for (int tt = (int)T - 1; tt >= 0; tt--) {
                        s = rvs_encode_bundle(mcb, &st->mg_il_bwd, &st->mg_il_a_bwd[p][tt], c);
                        if (s != BM_OK) return s;
                    }
                    for (uint32_t t = 0u; t < T; t++) {
                        s = rvs_encode_bundle(mcb, &st->mg_il_fwd, &st->mg_il_a_fwd[p][t], c);
                        if (s != BM_OK) return s;
                    }
                }
                int pf = (int)(st->ip.max_iters & 1u);
                bm_status s = rvs_encode_bundle(mcb, &st->mg_il_px, &st->mg_il_a_px[pf], c);
                if (s != BM_OK) return s;
                s = rvs_encode_bundle(mcb, &st->mg_il_pu, &st->mg_il_a_pu[pf], c);
                if (s != BM_OK) return s;
            } else {
                bm_status s = rvs_encode_bundle(mcb, &st->mg_bun, &st->mg_args, c);
                if (s != BM_OK) return s;
            }
            return wait_mps_cb(mcb);
        }
    }

    const uint32_t B = st->B, nd = st->nd;
    const uint32_t nthr = (c == RC_CPU_1T) ? 1u : ROBVS_CPU_THREADS;
    const int use_accel = (c == RC_ACCEL_10C);
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    if (st->kind == RVS_HETERO_RNEA) {
        if (nthr == 1u) {
            for (uint32_t b = 0u; b < B; b++)
                base_rnea_one(&st->prep_f, st->b_q + (size_t)b*nd,
                              st->b_qd + (size_t)b*nd, st->b_qdd + (size_t)b*nd,
                              st->b_tau + (size_t)b*nd);
        } else {
            dispatch_apply(nthr, dq, ^(size_t part) {
                uint32_t b0 = (uint32_t)(((uint64_t)B * part) / nthr);
                uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / nthr);
                for (uint32_t b = b0; b < b1; b++)
                    base_rnea_one(&st->prep_f, st->b_q + (size_t)b*nd,
                                  st->b_qd + (size_t)b*nd, st->b_qdd + (size_t)b*nd,
                                  st->b_tau + (size_t)b*nd);
            });
        }
    } else if (st->kind == RVS_GPU_CRBA) {
        const size_t nn = (size_t)nd * nd;
        if (nthr == 1u) {
            for (uint32_t b = 0u; b < B; b++)
                base_crba_one(&st->prep_f, st->b_q + (size_t)b*nd, st->b_M + (size_t)b*nn);
        } else {
            dispatch_apply(nthr, dq, ^(size_t part) {
                uint32_t b0 = (uint32_t)(((uint64_t)B * part) / nthr);
                uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / nthr);
                for (uint32_t b = b0; b < b1; b++)
                    base_crba_one(&st->prep_f, st->b_q + (size_t)b*nd, st->b_M + (size_t)b*nn);
            });
        }
    } else if (st->kind == RVS_GPU_ABA || st->kind == RVS_HETERO_ABA) {
        if (nthr == 1u) {
            for (uint32_t b = 0u; b < B; b++)
                base_aba_featherstone_one(&st->prep_f, st->b_q + (size_t)b*nd,
                                          st->b_qd + (size_t)b*nd,
                                          st->b_tau + (size_t)b*nd,
                                          st->b_qdd + (size_t)b*nd);
        } else {
            dispatch_apply(nthr, dq, ^(size_t part) {
                uint32_t b0 = (uint32_t)(((uint64_t)B * part) / nthr);
                uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / nthr);
                float *ws = st->b_ws + part * st->b_ws_stride;
                for (uint32_t b = b0; b < b1; b++) {
                    if (use_accel) {
                        base_aba_accel_one(&st->prep_f, st->b_q + (size_t)b*nd,
                                           st->b_qd + (size_t)b*nd,
                                           st->b_tau + (size_t)b*nd,
                                           st->b_qdd + (size_t)b*nd, ws);
                    } else {
                        base_aba_featherstone_one(&st->prep_f, st->b_q + (size_t)b*nd,
                                                  st->b_qd + (size_t)b*nd,
                                                  st->b_tau + (size_t)b*nd,
                                                  st->b_qdd + (size_t)b*nd);
                    }
                }
            });
        }
    } else if (st->kind == RVS_GPU_CONTACT) {
        if (nthr == 1u) {
            for (uint32_t b = 0u; b < B; b++)
                base_contact_one(&st->prep_f, &st->cp, st->b_q + (size_t)b*nd,
                                 st->b_qd + (size_t)b*nd, st->b_tau + (size_t)b*nd,
                                 st->b_qo + (size_t)b*nd, st->b_qdo + (size_t)b*nd,
                                 0, st->b_ws);
        } else {
            dispatch_apply(nthr, dq, ^(size_t part) {
                uint32_t b0 = (uint32_t)(((uint64_t)B * part) / nthr);
                uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / nthr);
                float *ws = st->b_ws + part * st->b_ws_stride;
                for (uint32_t b = b0; b < b1; b++)
                    base_contact_one(&st->prep_f, &st->cp, st->b_q + (size_t)b*nd,
                                     st->b_qd + (size_t)b*nd, st->b_tau + (size_t)b*nd,
                                     st->b_qo + (size_t)b*nd, st->b_qdo + (size_t)b*nd,
                                     use_accel, ws);
            });
        }
    } else {
        const uint32_t nx = st->nd, nu = st->nu, T = st->n_steps;
        const size_t sA = (size_t)nx*nx, sB = (size_t)nx*nu;
        const size_t sX = (size_t)(T + 1u)*nx, sU = (size_t)T*nu;
        if (nthr == 1u) {
            for (uint32_t b = 0u; b < B; b++)
                base_ilqr_one(&st->ip, st->b_A + b*sA, st->b_B + b*sB,
                              st->b_d + b*nx, st->b_Q + b*nx, st->b_R + b*nu,
                              st->b_Qf + b*nx, st->b_x0 + b*nx, st->b_xr + b*sX,
                              st->b_ui + b*sU, st->b_umin + b*nu, st->b_umax + b*nu,
                              st->b_xo + b*sX, st->b_uo + b*sU, 0, st->b_ws);
        } else {
            dispatch_apply(nthr, dq, ^(size_t part) {
                uint32_t b0 = (uint32_t)(((uint64_t)B * part) / nthr);
                uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / nthr);
                float *ws = st->b_ws + part * st->b_ws_stride;
                for (uint32_t b = b0; b < b1; b++)
                    base_ilqr_one(&st->ip, st->b_A + b*sA, st->b_B + b*sB,
                                  st->b_d + b*nx, st->b_Q + b*nx, st->b_R + b*nu,
                                  st->b_Qf + b*nx, st->b_x0 + b*nx, st->b_xr + b*sX,
                                  st->b_ui + b*sU, st->b_umin + b*nu, st->b_umax + b*nu,
                                  st->b_xo + b*sX, st->b_uo + b*sU, use_accel, ws);
            });
        }
    }
    return BM_OK;
}

static bm_status robvs_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    robvs_state *st = (robvs_state *)ctx;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void verify_rob_outputs(const robvs_state *st, const float *out0,
                               const float *out1, const double *ref0,
                               const double *ref1, int *pass, char *chk,
                               size_t chk_sz)
{
    double r0 = 0.0, m0 = 0.0, r1 = 0.0, m1 = 0.0;
    int p0 = 0, p1 = 1;
    if (st->kind == RVS_HETERO_RNEA || st->kind == RVS_GPU_ABA ||
        st->kind == RVS_HETERO_ABA) {
        size_t n = (size_t)st->B * st->nd;
        double trel = (st->kind == RVS_HETERO_RNEA) ? 1e-4 : 5e-4;
        double tabs = (st->kind == RVS_HETERO_RNEA) ? 5e-4 : 2e-3;
        check_f32_strict(out0, ref0, n, trel, tabs, &p0, &r0, &m0);
        *pass = p0;
        snprintf(chk, chk_sz, "rel_l2=%.2e max=%.2e (100%% of %zu)", r0, m0, n);
    } else if (st->kind == RVS_GPU_CRBA) {
        size_t n = (size_t)st->B * st->nd * st->nd;
        check_f32_strict(out0, ref0, n, 1e-4, 5e-4, &p0, &r0, &m0);
        *pass = p0;
        snprintf(chk, chk_sz, "rel_l2=%.2e max=%.2e (100%% of %zu)", r0, m0, n);
    } else if (st->kind == RVS_GPU_CONTACT) {
        size_t n = (size_t)st->B * st->nd;
        check_f32_strict(out0, ref0, n, 5e-3, 1e-2, &p0, &r0, &m0);
        check_f32_strict(out1, ref1, n, 5e-3, 2e-2, &p1, &r1, &m1);
        *pass = p0 && p1;
        snprintf(chk, chk_sz, "q=%.2e/%.2e qd=%.2e/%.2e", r0, m0, r1, m1);
    } else {
        size_t nx_tot = (size_t)st->B * (st->n_steps + 1u) * st->nd;
        size_t nu_tot = (size_t)st->B * st->n_steps * st->nu;
        check_f32_strict(out0, ref0, nx_tot, 1e-3, 5e-3, &p0, &r0, &m0);
        check_f32_strict(out1, ref1, nu_tot, 1e-3, 5e-3, &p1, &r1, &m1);
        *pass = p0 && p1;
        snprintf(chk, chk_sz, "x=%.2e/%.2e u=%.2e/%.2e", r0, m0, r1, m1);
    }
}

static int setup_mpsg_ilqr_args(robvs_state *st)
{
    const uint32_t B = st->B, nx = st->nd, nu = st->nu, T = st->n_steps;
    if (!build_mpsg_ilqr_bundles(&st->ip, B, &st->mg_il_init, &st->mg_il_term,
                                 &st->mg_il_bwd, &st->mg_il_fwd, &st->mg_il_px,
                                 &st->mg_il_pu)) return 0;

    st->mg_keep = [NSMutableArray array];
    NSArray<NSNumber *> *sh_A = @[@(B), @(nx), @(nx)];
    NSArray<NSNumber *> *sh_B = @[@(B), @(nx), @(nu)];
    NSArray<NSNumber *> *sh_x = @[@(B), @(nx)];
    NSArray<NSNumber *> *sh_u = @[@(B), @(nu)];
    NSArray<NSNumber *> *sh_K = @[@(B), @(nu), @(nx)];
    NSArray<NSNumber *> *sh_xo = @[@(B), @(T + 1u), @(nx)];
    NSArray<NSNumber *> *sh_uo = @[@(B), @(T), @(nu)];

    id<MTLBuffer> bA = alloc_shared((size_t)B*nx*nx*sizeof(float));
    id<MTLBuffer> bB = alloc_shared((size_t)B*nx*nu*sizeof(float));
    id<MTLBuffer> bd = alloc_shared((size_t)B*nx*sizeof(float));
    id<MTLBuffer> bQ = alloc_shared((size_t)B*nx*sizeof(float));
    id<MTLBuffer> bR = alloc_shared((size_t)B*nu*sizeof(float));
    id<MTLBuffer> bQf = alloc_shared((size_t)B*nx*sizeof(float));
    id<MTLBuffer> bx0 = alloc_shared((size_t)B*nx*sizeof(float));
    id<MTLBuffer> bmin = alloc_shared((size_t)B*nu*sizeof(float));
    id<MTLBuffer> bmax = alloc_shared((size_t)B*nu*sizeof(float));
    st->mg_xo = alloc_shared((size_t)B*(T+1u)*nx*sizeof(float));
    st->mg_uo = alloc_shared((size_t)B*T*nu*sizeof(float));
    if (!bA || !bB || !bd || !bQ || !bR || !bQf || !bx0 || !bmin || !bmax ||
        !st->mg_xo || !st->mg_uo) return 0;

    memcpy(bA.contents, st->b_A, (size_t)B*nx*nx*sizeof(float));
    memcpy(bB.contents, st->b_B, (size_t)B*nx*nu*sizeof(float));
    memcpy(bd.contents, st->b_d, (size_t)B*nx*sizeof(float));
    memcpy(bQ.contents, st->b_Q, (size_t)B*nx*sizeof(float));
    memcpy(bR.contents, st->b_R, (size_t)B*nu*sizeof(float));
    memcpy(bQf.contents, st->b_Qf, (size_t)B*nx*sizeof(float));
    memcpy(bx0.contents, st->b_x0, (size_t)B*nx*sizeof(float));
    memcpy(bmin.contents, st->b_umin, (size_t)B*nu*sizeof(float));
    memcpy(bmax.contents, st->b_umax, (size_t)B*nu*sizeof(float));
    [st->mg_keep addObjectsFromArray:@[bA, bB, bd, bQ, bR, bQf, bx0, bmin, bmax]];

    MPSGraphTensorData *dA = [[MPSGraphTensorData alloc] initWithMTLBuffer:bA shape:sh_A dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dB = [[MPSGraphTensorData alloc] initWithMTLBuffer:bB shape:sh_B dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dd = [[MPSGraphTensorData alloc] initWithMTLBuffer:bd shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dQ = [[MPSGraphTensorData alloc] initWithMTLBuffer:bQ shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dR = [[MPSGraphTensorData alloc] initWithMTLBuffer:bR shape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dQf = [[MPSGraphTensorData alloc] initWithMTLBuffer:bQf shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dx0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:bx0 shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dmin = [[MPSGraphTensorData alloc] initWithMTLBuffer:bmin shape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dmax = [[MPSGraphTensorData alloc] initWithMTLBuffer:bmax shape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dxo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_xo shape:sh_xo dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *duo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_uo shape:sh_uo dataType:MPSDataTypeFloat32];

    MPSGraphTensorData *dx_buf[2][65], *du_buf[2][64], *dxr_s[65], *dui_s[64], *dk_s[64], *dK_s[64];
    dx_buf[0][0] = dx0;
    dx_buf[1][0] = dx0;
    for (uint32_t t = 0u; t <= T; t++) {
        id<MTLBuffer> bxr = alloc_shared((size_t)B*nx*sizeof(float));
        if (!bxr) return 0;
        float *dst = (float *)bxr.contents;
        for (uint32_t b = 0u; b < B; b++)
            memcpy(dst + (size_t)b*nx, st->b_xr + ((size_t)b*(T+1u) + t)*nx, nx*sizeof(float));
        [st->mg_keep addObject:bxr];
        dxr_s[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bxr shape:sh_x dataType:MPSDataTypeFloat32];
        if (t > 0u) {
            for (int p = 0; p < 2; p++) {
                id<MTLBuffer> bx = alloc_shared((size_t)B*nx*sizeof(float));
                if (!bx) return 0;
                [st->mg_keep addObject:bx];
                dx_buf[p][t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bx shape:sh_x dataType:MPSDataTypeFloat32];
            }
        }
    }
    for (uint32_t t = 0u; t < T; t++) {
        id<MTLBuffer> bui = alloc_shared((size_t)B*nu*sizeof(float));
        id<MTLBuffer> bk = alloc_shared((size_t)B*nu*sizeof(float));
        id<MTLBuffer> bK = alloc_shared((size_t)B*nu*nx*sizeof(float));
        if (!bui || !bk || !bK) return 0;
        float *dst = (float *)bui.contents;
        for (uint32_t b = 0u; b < B; b++)
            memcpy(dst + (size_t)b*nu, st->b_ui + ((size_t)b*T + t)*nu, nu*sizeof(float));
        [st->mg_keep addObjectsFromArray:@[bui, bk, bK]];
        dui_s[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bui shape:sh_u dataType:MPSDataTypeFloat32];
        dk_s[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bk shape:sh_u dataType:MPSDataTypeFloat32];
        dK_s[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bK shape:sh_K dataType:MPSDataTypeFloat32];
        for (int p = 0; p < 2; p++) {
            id<MTLBuffer> bu = alloc_shared((size_t)B*nu*sizeof(float));
            if (!bu) return 0;
            [st->mg_keep addObject:bu];
            du_buf[p][t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bu shape:sh_u dataType:MPSDataTypeFloat32];
        }
    }
    MPSGraphTensorData *dvx[2], *dvxx[2];
    for (int p = 0; p < 2; p++) {
        id<MTLBuffer> bvx = alloc_shared((size_t)B*nx*sizeof(float));
        id<MTLBuffer> bvxx = alloc_shared((size_t)B*nx*nx*sizeof(float));
        if (!bvx || !bvxx) return 0;
        [st->mg_keep addObjectsFromArray:@[bvx, bvxx]];
        dvx[p] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bvx shape:sh_x dataType:MPSDataTypeFloat32];
        dvxx[p] = [[MPSGraphTensorData alloc] initWithMTLBuffer:bvxx shape:sh_A dataType:MPSDataTypeFloat32];
    }

    for (uint32_t t = 0u; t < T; t++) {
        rvs_build_args(&st->mg_il_init, @[dA, dB, dd, dx_buf[0][t], dui_s[t], dmin, dmax],
                       @[du_buf[0][t], dx_buf[0][t+1]], &st->mg_il_a_init[t]);
    }
    for (int p = 0; p < 2; p++) {
        int pn = p ^ 1;
        rvs_build_args(&st->mg_il_term, @[dQf, dx_buf[p][T], dxr_s[T]], @[dvx[0], dvxx[0]],
                       &st->mg_il_a_term[p]);
        for (int tt = (int)T - 1; tt >= 0; tt--) {
            int vi = (int)((T - 1u - (uint32_t)tt) & 1u), vo = vi ^ 1;
            rvs_build_args(&st->mg_il_bwd,
                           @[dA, dB, dQ, dR, dx_buf[p][tt], dxr_s[tt], du_buf[p][tt],
                             dmin, dmax, dvx[vi], dvxx[vi]],
                           @[dk_s[tt], dK_s[tt], dvx[vo], dvxx[vo]],
                           &st->mg_il_a_bwd[p][tt]);
        }
        for (uint32_t t = 0u; t < T; t++) {
            rvs_build_args(&st->mg_il_fwd,
                           @[dA, dB, dd, dx_buf[p][t], dx_buf[pn][t], du_buf[p][t],
                             dk_s[t], dK_s[t], dmin, dmax],
                           @[du_buf[pn][t], dx_buf[pn][t+1]],
                           &st->mg_il_a_fwd[p][t]);
        }
        NSMutableArray<MPSGraphTensorData *> *px_in = [NSMutableArray arrayWithCapacity:T + 1u];
        for (uint32_t t = 0u; t <= T; t++) [px_in addObject:dx_buf[p][t]];
        rvs_build_args(&st->mg_il_px, px_in, @[dxo], &st->mg_il_a_px[p]);
        NSMutableArray<MPSGraphTensorData *> *pu_in = [NSMutableArray arrayWithCapacity:T];
        for (uint32_t t = 0u; t < T; t++) [pu_in addObject:du_buf[p][t]];
        rvs_build_args(&st->mg_il_pu, pu_in, @[duo], &st->mg_il_a_pu[p]);
    }
    return 1;
}

bm_status vs_robotics_prepare(const vs_request *request, vs_pair *pair,
                              char *message, size_t message_size)
{
    @autoreleasepool {
        memset(pair, 0, sizeof *pair);
        robvs_kind kind;
        if (strcmp(request->name, "robotics.hetero.rnea.f32") == 0) kind = RVS_HETERO_RNEA;
        else if (strcmp(request->name, "gpu.robotics.crba.f32") == 0) kind = RVS_GPU_CRBA;
        else if (strcmp(request->name, "gpu.robotics.aba.f32") == 0) kind = RVS_GPU_ABA;
        else if (strcmp(request->name, "robotics.hetero.aba.f32") == 0) kind = RVS_HETERO_ABA;
        else if (strcmp(request->name, "gpu.robotics.contact_rollout.f32") == 0) kind = RVS_GPU_CONTACT;
        else if (strcmp(request->name, "gpu.robotics.ilqr.f32") == 0) kind = RVS_GPU_ILQR;
        else {
            snprintf(message, message_size, "unknown robotics vs case %s", request->name);
            return BM_ERR_ARG;
        }

        uint32_t B = 0u, nd = 0u, nu = 0u, n_steps = 0u;
        if (kind == RVS_GPU_ILQR) {
            if (request->dim_count != 4) {
                snprintf(message, message_size, "expected BxnxXnuXT");
                return BM_ERR_ARG;
            }
            B = (uint32_t)request->dims[0];
            nd = (uint32_t)request->dims[1];
            nu = (uint32_t)request->dims[2];
            n_steps = (uint32_t)request->dims[3];
            if (B == 0u || nd == 0u || nd > 32u || nu == 0u || nu > 16u ||
                n_steps == 0u || n_steps > 128u) {
                snprintf(message, message_size, "iLQR dims out of range");
                return BM_ERR_ARG;
            }
        } else if (kind == RVS_GPU_CONTACT) {
            if (request->dim_count != 3) {
                snprintf(message, message_size, "expected BxNdofxNsteps");
                return BM_ERR_ARG;
            }
            B = (uint32_t)request->dims[0];
            nd = (uint32_t)request->dims[1];
            n_steps = (uint32_t)request->dims[2];
            if (B == 0u || nd == 0u || nd > 64u || n_steps == 0u || n_steps > 256u) {
                snprintf(message, message_size, "contact dims out of range");
                return BM_ERR_ARG;
            }
        } else {
            if (request->dim_count != 2) {
                snprintf(message, message_size, "expected BxNdof");
                return BM_ERR_ARG;
            }
            B = (uint32_t)request->dims[0];
            nd = (uint32_t)request->dims[1];
            if (B == 0u || nd == 0u || nd > 64u) {
                snprintf(message, message_size, "dynamics dims out of range");
                return BM_ERR_ARG;
            }
        }

        // Strict <= 6 GiB memory cap check before allocating anything!
        uint64_t est_bytes = 0u;
        if (kind == RVS_GPU_CRBA) {
            est_bytes = (uint64_t)B * ((uint64_t)nd * nd * 24ull + (uint64_t)nd * 16ull);
        } else if (kind == RVS_GPU_ILQR) {
            uint64_t per_b = ((uint64_t)nd * nd + (uint64_t)nd * nu +
                              (uint64_t)(n_steps + 1u) * nd * 4ull +
                              (uint64_t)n_steps * nu * 4ull +
                              (uint64_t)n_steps * nd * nu) * 16ull;
            est_bytes = (uint64_t)B * per_b;
        } else {
            est_bytes = (uint64_t)B * (uint64_t)nd * 80ull;
        }
        if (est_bytes > ROBVS_MAX_RAM_BYTES) {
            snprintf(message, message_size,
                     "estimated %.2f GiB exceeds 6 GiB cap",
                     (double)est_bytes / (double)(1ull << 30));
            return BM_ERR_MEMORY;
        }

        bm_status ms = rvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        robvs_state *st = (robvs_state *)calloc(1u, sizeof *st);
        if (!st) {
            snprintf(message, message_size, "OOM allocating benchmark state");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        st->B = B; st->nd = nd; st->nu = nu; st->n_steps = n_steps;

        bm_robotics_mode eng_mode =
            (kind == RVS_HETERO_RNEA || kind == RVS_HETERO_ABA)
                ? BM_ROBOTICS_HETERO
                : BM_ROBOTICS_GPU;
        ms = bm_gpu_robotics_create((__bridge void *)g_rvs_dev, NULL, eng_mode,
                                    &st->eng, message, message_size);
        if (ms != BM_OK) {
            robvs_release(st);
            return ms;
        }

        dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        double *ref0 = NULL, *ref1 = NULL;
        __block int ref_oom = 0;

        if (kind == RVS_GPU_ILQR) {
            st->ip.batch = B;
            st->ip.n_x = nd;
            st->ip.n_u = nu;
            st->ip.horizon = n_steps;
            st->ip.max_iters = ROBVS_ILQR_MAX_ITERS;
            st->ip.dyn_type = BM_ROBOTICS_ILQR_DYN_NONLINEAR;
            st->ip.g_nl = 0.05f;
            st->ip.c_nl = -0.02f;
            st->ip.reg_init = 1e-4f;
            st->ip.reg_min = 1e-4f;
            st->ip.reg_max = 1e4f;
            st->ip.tol = 1e-6f;

            const size_t sA = (size_t)B * nd * nd;
            const size_t sB = (size_t)B * nd * nu;
            const size_t sx = (size_t)B * nd;
            const size_t su = (size_t)B * nu;
            const size_t sX = (size_t)B * (n_steps + 1u) * nd;
            const size_t sU = (size_t)B * n_steps * nu;

            st->o_A = alloc_shared(sA * sizeof(float));
            st->o_B = alloc_shared(sB * sizeof(float));
            st->o_d = alloc_shared(sx * sizeof(float));
            st->o_Q = alloc_shared(sx * sizeof(float));
            st->o_R = alloc_shared(su * sizeof(float));
            st->o_Qf = alloc_shared(sx * sizeof(float));
            st->o_x0 = alloc_shared(sx * sizeof(float));
            st->o_xr = alloc_shared(sX * sizeof(float));
            st->o_ui = alloc_shared(sU * sizeof(float));
            st->o_umin = alloc_shared(su * sizeof(float));
            st->o_umax = alloc_shared(su * sizeof(float));
            st->o_xo = alloc_shared(sX * sizeof(float));
            st->o_uo = alloc_shared(sU * sizeof(float));
            st->o_sum = alloc_shared(BM_ROBOTICS_SUMMARY_FLOATS * sizeof(float));

            st->b_A = (float *)malloc(sA * sizeof(float));
            st->b_B = (float *)malloc(sB * sizeof(float));
            st->b_d = (float *)malloc(sx * sizeof(float));
            st->b_Q = (float *)malloc(sx * sizeof(float));
            st->b_R = (float *)malloc(su * sizeof(float));
            st->b_Qf = (float *)malloc(sx * sizeof(float));
            st->b_x0 = (float *)malloc(sx * sizeof(float));
            st->b_xr = (float *)malloc(sX * sizeof(float));
            st->b_ui = (float *)malloc(sU * sizeof(float));
            st->b_umin = (float *)malloc(su * sizeof(float));
            st->b_umax = (float *)malloc(su * sizeof(float));
            st->b_xo = (float *)malloc(sX * sizeof(float));
            st->b_uo = (float *)malloc(sU * sizeof(float));
            st->b_ws_stride = (size_t)(2u * (n_steps + 1u) * nd + 3u * n_steps * nu + n_steps * nu * nd);
            st->b_ws = (float *)malloc(ROBVS_CPU_THREADS * st->b_ws_stride * sizeof(float));
            ref0 = (double *)malloc(sX * sizeof(double));
            ref1 = (double *)malloc(sU * sizeof(double));

            if (!st->o_A || !st->o_B || !st->o_d || !st->o_Q || !st->o_R ||
                !st->o_Qf || !st->o_x0 || !st->o_xr || !st->o_ui || !st->o_umin ||
                !st->o_umax || !st->o_xo || !st->o_uo || !st->o_sum || !st->b_A ||
                !st->b_B || !st->b_d || !st->b_Q || !st->b_R || !st->b_Qf ||
                !st->b_x0 || !st->b_xr || !st->b_ui || !st->b_umin || !st->b_umax ||
                !st->b_xo || !st->b_uo || !st->b_ws || !ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "OOM allocating iLQR buffers");
                robvs_release(st);
                return BM_ERR_MEMORY;
            }

            // Shared diagonal costs & box bounds (matching robotics.h contract)
            uint64_t sh_seed = 0x1240A000ull;
            for (uint32_t i = 0u; i < nd; i++) {
                float qv = (float)(2.0 + 0.4 * fabs(rng_sym(&sh_seed)));
                float qfv = (float)(5.0 + 0.8 * fabs(rng_sym(&sh_seed)));
                for (uint32_t b = 0u; b < B; b++) {
                    st->b_Q[(size_t)b * nd + i] = qv;
                    st->b_Qf[(size_t)b * nd + i] = qfv;
                }
            }
            for (uint32_t m = 0u; m < nu; m++) {
                float rv = (float)(0.5 + 0.15 * fabs(rng_sym(&sh_seed)));
                for (uint32_t b = 0u; b < B; b++) {
                    st->b_R[(size_t)b * nu + m] = rv;
                    st->b_umin[(size_t)b * nu + m] = -4.0f;
                    st->b_umax[(size_t)b * nu + m] = 4.0f;
                }
            }

            dispatch_apply(ROBVS_CPU_THREADS, dq, ^(size_t part) {
                uint32_t b0 = (uint32_t)(((uint64_t)B * part) / ROBVS_CPU_THREADS);
                uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / ROBVS_CPU_THREADS);
                double *ws = (double *)malloc(st->b_ws_stride * sizeof(double));
                if (!ws) { __atomic_store_n(&ref_oom, 1, __ATOMIC_RELAXED); return; }
                const double inv_sn = 1.0 / sqrt((double)nd);
                for (uint32_t b = b0; b < b1; b++) {
                    uint64_t seed = 0x1240A001ull ^ ((uint64_t)b * 0x9E3779B97F4A7C15ull);
                    float *Ab = st->b_A + (size_t)b * nd * nd;
                    float *Bb = st->b_B + (size_t)b * nd * nu;
                    float *db = st->b_d + (size_t)b * nd;
                    float *x0b = st->b_x0 + (size_t)b * nd;
                    float *xrb = st->b_xr + (size_t)b * (n_steps + 1u) * nd;
                    float *uib = st->b_ui + (size_t)b * n_steps * nu;
                    for (uint32_t i = 0u; i < nd; i++) {
                        for (uint32_t j = 0u; j < nd; j++) {
                            Ab[i*nd+j] = (float)((i == j ? 0.88 : 0.0) + 0.04 * inv_sn * rng_sym(&seed));
                        }
                        for (uint32_t m = 0u; m < nu; m++) {
                            Bb[i*nu+m] = (float)(((i % nu) == m ? 0.16 : 0.0) + 0.05 * inv_sn * rng_sym(&seed));
                        }
                        db[i] = (float)(0.015 * rng_sym(&seed));
                        x0b[i] = (float)(0.35 * rng_sym(&seed));
                    }
                    for (uint32_t t = 0u; t <= n_steps; t++) {
                        double phase = 6.283185307179586 * (double)t / (double)n_steps;
                        for (uint32_t i = 0u; i < nd; i++) {
                            xrb[t*nd+i] = (float)(0.22 * sin(phase + 0.3 * (double)i));
                        }
                    }
                    memset(uib, 0, (size_t)n_steps * nu * sizeof(float));
                    ref_ilqr_d(&st->ip, Ab, Bb, db, st->b_Q, st->b_R, st->b_Qf,
                               x0b, xrb, uib, st->b_umin, st->b_umax,
                               ref0 + (size_t)b*(n_steps+1u)*nd,
                               ref1 + (size_t)b*n_steps*nu, ws);
                }
                free(ws);
            });
            if (__atomic_load_n(&ref_oom, __ATOMIC_RELAXED)) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "OOM in iLQR double reference");
                robvs_release(st);
                return BM_ERR_MEMORY;
            }
            memcpy(st->o_A.contents, st->b_A, sA * sizeof(float));
            memcpy(st->o_B.contents, st->b_B, sB * sizeof(float));
            memcpy(st->o_d.contents, st->b_d, sx * sizeof(float));
            memcpy(st->o_Q.contents, st->b_Q, sx * sizeof(float));
            memcpy(st->o_R.contents, st->b_R, su * sizeof(float));
            memcpy(st->o_Qf.contents, st->b_Qf, sx * sizeof(float));
            memcpy(st->o_x0.contents, st->b_x0, sx * sizeof(float));
            memcpy(st->o_xr.contents, st->b_xr, sX * sizeof(float));
            memcpy(st->o_ui.contents, st->b_ui, sU * sizeof(float));
            memcpy(st->o_umin.contents, st->b_umin, su * sizeof(float));
            memcpy(st->o_umax.contents, st->b_umax, su * sizeof(float));

            st->has_mpsg = setup_mpsg_ilqr_args(st);
        } else {
            uint32_t leaf_links[4] = {0}, n_leaves = 0u;
            build_bench_model(nd, &st->model, leaf_links, &n_leaves);
            build_prep(&st->model, &st->prep_d, &st->prep_f);

            if (kind == RVS_GPU_CONTACT) {
                memset(&st->cp, 0, sizeof st->cp);
                st->cp.batch = B;
                st->cp.n_steps = n_steps;
                st->cp.dt = 0.002f;
                st->cp.pgs_iters = ROBVS_CONTACT_PGS_ITERS;
                st->cp.cfm = 1e-4f;
                st->cp.erp = 0.25f;
                st->cp.restitution_thresh = 0.5f;
                st->cp.contact_margin = 0.005f;
                st->cp.terrain = BM_ROBOTICS_TERRAIN_PLANE;
                st->cp.plane_normal[2] = 1.0f;
                st->cp.plane_offset = 0.0f;
                st->cp.n_spheres = n_leaves > 0u ? n_leaves : 1u;
                for (uint32_t s = 0u; s < st->cp.n_spheres; s++) {
                    st->cp.spheres[s].link_idx = leaf_links[s];
                    st->cp.spheres[s].local_pos[2] = -0.18f;
                    st->cp.spheres[s].radius = 0.04f;
                    st->cp.spheres[s].mu = 0.75f;
                    st->cp.spheres[s].restitution = 0.1f;
                }
            }

            const size_t n_vec = (size_t)B * nd;
            const size_t n_mat = (size_t)B * nd * nd;
            st->o_q = alloc_shared(n_vec * sizeof(float));
            st->o_sum = alloc_shared(BM_ROBOTICS_SUMMARY_FLOATS * sizeof(float));
            st->b_q = (float *)malloc(n_vec * sizeof(float));
            if (kind == RVS_GPU_CRBA) {
                st->o_M = alloc_shared(n_mat * sizeof(float));
                st->b_M = (float *)malloc(n_mat * sizeof(float));
                ref0 = (double *)malloc(n_mat * sizeof(double));
            } else {
                st->o_qd = alloc_shared(n_vec * sizeof(float));
                st->o_qdd = alloc_shared(n_vec * sizeof(float));
                st->o_tau = alloc_shared(n_vec * sizeof(float));
                st->b_qd = (float *)malloc(n_vec * sizeof(float));
                st->b_qdd = (float *)malloc(n_vec * sizeof(float));
                st->b_tau = (float *)malloc(n_vec * sizeof(float));
                if (kind == RVS_GPU_CONTACT) {
                    st->o_qo = alloc_shared(n_vec * sizeof(float));
                    st->o_qdo = alloc_shared(n_vec * sizeof(float));
                    st->b_qo = (float *)malloc(n_vec * sizeof(float));
                    st->b_qdo = (float *)malloc(n_vec * sizeof(float));
                    st->b_ws_stride = (size_t)(64*64*2 + 48*64*2 + 48*48);
                    st->b_ws = (float *)malloc(ROBVS_CPU_THREADS * st->b_ws_stride * sizeof(float));
                    ref0 = (double *)malloc(n_vec * sizeof(double));
                    ref1 = (double *)malloc(n_vec * sizeof(double));
                } else {
                    if (kind == RVS_GPU_ABA || kind == RVS_HETERO_ABA) {
                        st->b_ws_stride = (size_t)64 * 64;
                        st->b_ws = (float *)malloc(ROBVS_CPU_THREADS * st->b_ws_stride * sizeof(float));
                    }
                    ref0 = (double *)malloc(n_vec * sizeof(double));
                }
            }
            if (!st->o_q || !st->o_sum || !st->b_q || !ref0 ||
                (kind == RVS_GPU_CRBA && (!st->o_M || !st->b_M)) ||
                (kind != RVS_GPU_CRBA && (!st->o_qd || !st->o_qdd || !st->o_tau || !st->b_qd || !st->b_qdd || !st->b_tau)) ||
                (kind == RVS_GPU_CONTACT && (!st->o_qo || !st->o_qdo || !st->b_qo || !st->b_qdo || !st->b_ws || !ref1)) ||
                ((kind == RVS_GPU_ABA || kind == RVS_HETERO_ABA) && !st->b_ws)) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "OOM allocating dynamics buffers");
                robvs_release(st);
                return BM_ERR_MEMORY;
            }

            const int has_free_root = (st->model.links[0].joint == BM_ROBOTICS_JOINT_FREE);
            dispatch_apply(ROBVS_CPU_THREADS, dq, ^(size_t part) {
                uint32_t b0 = (uint32_t)(((uint64_t)B * part) / ROBVS_CPU_THREADS);
                uint32_t b1 = (uint32_t)(((uint64_t)B * (part + 1u)) / ROBVS_CPU_THREADS);
                for (uint32_t b = b0; b < b1; b++) {
                    uint64_t seed = 0x1240C003ull ^ ((uint64_t)b * 0x9E3779B97F4A7C15ull);
                    float *qb = st->b_q + (size_t)b * nd;
                    for (uint32_t d = 0u; d < nd; d++) qb[d] = (float)(0.45 * rng_sym(&seed));
                    if (kind == RVS_GPU_CONTACT) {
                        if (has_free_root) {
                            qb[0] *= 0.25f; qb[1] *= 0.25f; qb[2] *= 0.25f;
                            qb[3] *= 0.2f; qb[4] *= 0.2f;
                            qb[5] = (float)(0.41 + 0.04 * rng_sym(&seed));
                        } else {
                            for (uint32_t d = 0u; d < nd; d++) qb[d] *= 0.35f;
                        }
                    }
                    if (kind != RVS_GPU_CRBA) {
                        float *qdb = st->b_qd + (size_t)b * nd;
                        float *qddb = st->b_qdd + (size_t)b * nd;
                        float *taub = st->b_tau + (size_t)b * nd;
                        for (uint32_t d = 0u; d < nd; d++) {
                            qdb[d] = (float)((kind == RVS_GPU_CONTACT ? 0.3 : 1.0) * rng_sym(&seed));
                            qddb[d] = (float)(1.8 * rng_sym(&seed));
                            taub[d] = (float)((kind == RVS_GPU_CONTACT ? 2.5 : 8.0) * rng_sym(&seed));
                        }
                        if (kind == RVS_GPU_CONTACT && has_free_root) {
                            qdb[5] = (float)(-0.35 - 0.2 * fabs(rng_sym(&seed)));
                            for (int k = 0; k < 6; k++) taub[k] = 0.0f;
                        }
                    }
                    if (kind == RVS_HETERO_RNEA) {
                        ref_rnea_d(&st->prep_d, qb, st->b_qd + (size_t)b*nd,
                                   st->b_qdd + (size_t)b*nd, ref0 + (size_t)b*nd);
                    } else if (kind == RVS_GPU_CRBA) {
                        ref_crba_d(&st->prep_d, qb, ref0 + (size_t)b*nd*nd);
                    } else if (kind == RVS_GPU_ABA || kind == RVS_HETERO_ABA) {
                        ref_aba_d(&st->prep_d, qb, st->b_qd + (size_t)b*nd,
                                  st->b_tau + (size_t)b*nd, ref0 + (size_t)b*nd);
                    } else {
                        ref_contact_d(&st->prep_d, &st->cp, qb, st->b_qd + (size_t)b*nd,
                                      st->b_tau + (size_t)b*nd, ref0 + (size_t)b*nd,
                                      ref1 + (size_t)b*nd);
                    }
                }
            });

            memcpy(st->o_q.contents, st->b_q, n_vec * sizeof(float));
            if (kind != RVS_GPU_CRBA) {
                memcpy(st->o_qd.contents, st->b_qd, n_vec * sizeof(float));
                memcpy(st->o_qdd.contents, st->b_qdd, n_vec * sizeof(float));
                memcpy(st->o_tau.contents, st->b_tau, n_vec * sizeof(float));
            }

            // Build Apple MPSGraph baselines for RNEA, CRBA, and ABA!
            if (kind == RVS_HETERO_RNEA) {
                st->mg_q = alloc_shared(n_vec * sizeof(float));
                st->mg_qd = alloc_shared(n_vec * sizeof(float));
                st->mg_qdd = alloc_shared(n_vec * sizeof(float));
                st->mg_tau = alloc_shared(n_vec * sizeof(float));
                if (st->mg_q && st->mg_qd && st->mg_qdd && st->mg_tau) {
                    memcpy(st->mg_q.contents, st->b_q, n_vec * sizeof(float));
                    memcpy(st->mg_qd.contents, st->b_qd, n_vec * sizeof(float));
                    memcpy(st->mg_qdd.contents, st->b_qdd, n_vec * sizeof(float));
                    st->has_mpsg = build_mpsg_rnea(&st->prep_f, B, st->mg_q, st->mg_qd,
                                                   st->mg_qdd, st->mg_tau, &st->mg_bun,
                                                   &st->mg_args);
                }
            } else if (kind == RVS_GPU_CRBA) {
                st->mg_q = alloc_shared(n_vec * sizeof(float));
                st->mg_M = alloc_shared(n_mat * sizeof(float));
                if (st->mg_q && st->mg_M) {
                    memcpy(st->mg_q.contents, st->b_q, n_vec * sizeof(float));
                    st->has_mpsg = build_mpsg_crba(&st->prep_f, B, st->mg_q, st->mg_M,
                                                   &st->mg_bun, &st->mg_args);
                }
            } else if (kind == RVS_GPU_ABA || kind == RVS_HETERO_ABA) {
                st->mg_q = alloc_shared(n_vec * sizeof(float));
                st->mg_qd = alloc_shared(n_vec * sizeof(float));
                st->mg_tau = alloc_shared(n_vec * sizeof(float));
                st->mg_qdd = alloc_shared(n_vec * sizeof(float));
                if (st->mg_q && st->mg_qd && st->mg_tau && st->mg_qdd) {
                    memcpy(st->mg_q.contents, st->b_q, n_vec * sizeof(float));
                    memcpy(st->mg_qd.contents, st->b_qd, n_vec * sizeof(float));
                    memcpy(st->mg_tau.contents, st->b_tau, n_vec * sizeof(float));
                    st->has_mpsg = build_mpsg_aba(&st->prep_f, B, st->mg_q, st->mg_qd,
                                                  st->mg_tau, st->mg_qdd, &st->mg_bun,
                                                  &st->mg_args);
                }
            }
        }

        // Run OURS once and verify 100% of elements against pure-double reference.
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1);
            snprintf(message, message_size, "ours execution failed (%d)", (int)ms);
            robvs_release(st);
            return ms;
        }
        float *oo0 = NULL, *oo1 = NULL;
        if (kind == RVS_HETERO_RNEA) oo0 = (float *)st->o_tau.contents;
        else if (kind == RVS_GPU_CRBA) oo0 = (float *)st->o_M.contents;
        else if (kind == RVS_GPU_ABA || kind == RVS_HETERO_ABA) oo0 = (float *)st->o_qdd.contents;
        else if (kind == RVS_GPU_CONTACT) { oo0 = (float *)st->o_qo.contents; oo1 = (float *)st->o_qdo.contents; }
        else { oo0 = (float *)st->o_xo.contents; oo1 = (float *)st->o_uo.contents; }

        if (request->corrupt == VS_OURS && oo0) oo0[0] = NAN;
        verify_rob_outputs(st, oo0, oo1, ref0, ref1, &pair->check_pass[VS_OURS],
                           pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Enumerate, verify, and trial all base candidates; pick fastest passing.
        robvs_cand cands[ROBVS_MAX_CANDS];
        int ncands = 0;
        cands[ncands++] = RC_GCD_10C;
        if (kind == RVS_GPU_ABA || kind == RVS_HETERO_ABA ||
            kind == RVS_GPU_CONTACT || kind == RVS_GPU_ILQR) {
            cands[ncands++] = RC_ACCEL_10C;
        }
        cands[ncands++] = RC_CPU_1T;
        if (st->has_mpsg) {
            cands[ncands++] = RC_MPSG_L1;
            cands[ncands++] = RC_MPSG_L0;
            cands[ncands++] = RC_MPSG_EX_L1;
            cands[ncands++] = RC_MPSG_EX_L0;
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            robvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                float *bo0 = NULL, *bo1 = NULL;
                if (is_mpsg_cand(c)) {
                    if (kind == RVS_HETERO_RNEA) bo0 = (float *)st->mg_tau.contents;
                    else if (kind == RVS_GPU_CRBA) bo0 = (float *)st->mg_M.contents;
                    else if (kind == RVS_GPU_ABA || kind == RVS_HETERO_ABA) bo0 = (float *)st->mg_qdd.contents;
                    else { bo0 = (float *)st->mg_xo.contents; bo1 = (float *)st->mg_uo.contents; }
                } else {
                    if (kind == RVS_HETERO_RNEA) bo0 = st->b_tau;
                    else if (kind == RVS_GPU_CRBA) bo0 = st->b_M;
                    else if (kind == RVS_GPU_ABA || kind == RVS_HETERO_ABA) bo0 = st->b_qdd;
                    else if (kind == RVS_GPU_CONTACT) { bo0 = st->b_qo; bo1 = st->b_qdo; }
                    else { bo0 = st->b_xo; bo1 = st->b_uo; }
                }
                if (request->corrupt == VS_BASE && bo0) bo0[0] = NAN;
                verify_rob_outputs(st, bo0, bo1, ref0, ref1, &c_pass, c_chk, sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 ||
                           (bm_cpu_now_ns() - w0 < ROBVS_TRIAL_WARM_NS && w_runs < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[ROBVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < ROBVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, ROBVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
                        med_ns = samples[ROBVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = robvs_cand_name(kind, c);
            if (tpos + 32u < sizeof pair->trials) {
                int nwr = snprintf(pair->trials + tpos, sizeof pair->trials - tpos,
                                   "%s%s=%.4g", tpos > 0u ? " " : "", cname,
                                   isfinite(med_ns) ? med_ns : INFINITY);
                if (nwr > 0) tpos += (size_t)nwr;
            }
            double sh = isfinite(med_ns) ? shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        free(ref0);
        free(ref1);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            robvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 robvs_cand_name(kind, st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Honest problem-minimum bytes & arithmetic FLOPs.
        const double dB = (double)B, dN = (double)nd;
        if (kind == RVS_HETERO_RNEA) {
            pair->bytes = dB * 4.0 * dN * 4.0;
            pair->flops = dB * (double)st->model.n_links * 260.0;
        } else if (kind == RVS_GPU_CRBA) {
            pair->bytes = dB * (dN + dN * dN) * 4.0;
            pair->flops = dB * ((double)st->model.n_links * 460.0 + dN * dN * 24.0);
        } else if (kind == RVS_GPU_ABA || kind == RVS_HETERO_ABA) {
            pair->bytes = dB * 4.0 * dN * 4.0;
            pair->flops = dB * (double)st->model.n_links * 620.0;
        } else if (kind == RVS_GPU_CONTACT) {
            pair->bytes = dB * 5.0 * dN * 4.0;
            pair->flops = dB * (double)n_steps *
                          ((double)st->model.n_links * 750.0 +
                           dN * dN * dN / 3.0 + 12.0 * dN * dN +
                           288.0 * (double)ROBVS_CONTACT_PGS_ITERS);
        } else {
            const double dU = (double)nu, dT = (double)n_steps;
            pair->bytes = dB * (dN*dN + dN*dU + 4.0*dN + 3.0*dU +
                                2.0*((dT + 1.0)*dN + dT*dU)) * 4.0;
            pair->flops = dB * (double)st->ip.max_iters * dT *
                          (4.0*dN*dN*dN + 8.0*dN*dN*dU + 4.0*dN*dU*dU + dU*dU*dU / 3.0);
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = robvs_sample;
        pair->release = robvs_release;
        return BM_OK;
    }
}
