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
#include <baremetal/status.h>

static int g_fails = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double rng_sym(uint64_t *s)
{
    return 2.0 * ((double)(rng_next(s) >> 11) * 0x1.0p-53) - 1.0;
}

static double rel_l2_f32_d(const float *got, const double *ref, size_t n,
                           double *max_abs_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite((double)got[i]) || !isfinite(ref[i])) {
            if (max_abs_out) *max_abs_out = INFINITY;
            return INFINITY;
        }
        double d = fabs((double)got[i] - ref[i]);
        e2 += d * d;
        r2 += ref[i] * ref[i];
        if (d > ma) ma = d;
    }
    if (max_abs_out) *max_abs_out = ma;
    return sqrt(e2) / (sqrt(r2) + 1e-12);
}

static double rel_l2_f32_f32(const float *a, const float *b, size_t n)
{
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite((double)a[i]) || !isfinite((double)b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        e2 += d * d;
        r2 += (double)b[i] * (double)b[i];
    }
    return sqrt(e2) / (sqrt(r2) + 1e-12);
}

// ---------------------------------------------------------------------------
// Deterministic Model Builders (1-DOF, Quadruped 18-DOF, Humanoid 28-DOF, 40-DOF)
// ---------------------------------------------------------------------------

static void set_rot_z(float R[9], double ang)
{
    double c = cos(ang), s = sin(ang);
    R[0] = (float)c; R[1] = (float)(-s); R[2] = 0.0f;
    R[3] = (float)s; R[4] = (float)c;    R[5] = 0.0f;
    R[6] = 0.0f;     R[7] = 0.0f;        R[8] = 1.0f;
}

static void set_rot_eye(float R[9])
{
    R[0]=1; R[1]=0; R[2]=0; R[3]=0; R[4]=1; R[5]=0; R[6]=0; R[7]=0; R[8]=1;
}

static void make_link(bm_robotics_link *L, int32_t parent,
                      bm_robotics_joint_type jt, float px, float py, float pz,
                      float mass, float cx, float cy, float cz, float ixx,
                      float iyy, float izz, float arm, float damp)
{
    memset(L, 0, sizeof *L);
    L->parent = parent;
    L->joint = jt;
    set_rot_eye(L->parent_rot);
    L->parent_pos[0] = px; L->parent_pos[1] = py; L->parent_pos[2] = pz;
    L->mass = mass;
    L->com[0] = cx; L->com[1] = cy; L->com[2] = cz;
    L->inertia_com[0] = ixx; L->inertia_com[1] = iyy; L->inertia_com[2] = izz;
    L->inertia_com[3] = 0.02f * fminf(ixx, iyy);
    L->inertia_com[4] = -0.01f * fminf(ixx, izz);
    L->inertia_com[5] = 0.015f * fminf(iyy, izz);
    L->armature = arm;
    L->damping = damp;
}

static void build_single_pendulum(bm_robotics_model *m)
{
    memset(m, 0, sizeof *m);
    m->n_links = 1u;
    m->n_dof = 1u;
    m->gravity[0] = 0.0f; m->gravity[1] = 0.0f; m->gravity[2] = -9.81f;
    make_link(&m->links[0], -1, BM_ROBOTICS_JOINT_REVOLUTE_Y, 0.0f, 0.0f, 0.5f,
              2.0f, 0.0f, 0.0f, -0.25f, 0.08f, 0.09f, 0.05f, 0.01f, 0.02f);
}

static void build_free_body(bm_robotics_model *m, int zero_g)
{
    memset(m, 0, sizeof *m);
    m->n_links = 1u;
    m->n_dof = 6u;
    m->gravity[0] = 0.0f;
    m->gravity[1] = 0.0f;
    m->gravity[2] = zero_g ? 0.0f : -9.81f;
    make_link(&m->links[0], -1, BM_ROBOTICS_JOINT_FREE, 0.0f, 0.0f, 0.0f, 3.5f,
              0.0f, 0.0f, 0.0f, 0.5f, 1.2f, 2.0f, 0.0f, 0.0f);
    // Pure principal inertia about COM for clean Euler tumbling proof.
    m->links[0].inertia_com[3] = 0.0f;
    m->links[0].inertia_com[4] = 0.0f;
    m->links[0].inertia_com[5] = 0.0f;
}

// Branching 18-DOF floating-base quadruped (6 FREE torso + 4 legs x 3 rev + 1 fixed sensor).
static void build_quadruped_18(bm_robotics_model *m)
{
    memset(m, 0, sizeof *m);
    m->gravity[0] = 0.0f; m->gravity[1] = 0.0f; m->gravity[2] = -9.81f;
    uint32_t idx = 0u;
    make_link(&m->links[idx++], -1, BM_ROBOTICS_JOINT_FREE, 0.0f, 0.0f, 0.0f,
              6.5f, 0.01f, -0.005f, 0.02f, 0.12f, 0.25f, 0.30f, 0.01f, 0.02f);
    const float hx[4] = {0.25f, 0.25f, -0.25f, -0.25f};
    const float hy[4] = {0.15f, -0.15f, 0.15f, -0.15f};
    for (int leg = 0; leg < 4; leg++) {
        uint32_t hip = idx;
        make_link(&m->links[idx++], 0, BM_ROBOTICS_JOINT_REVOLUTE_X, hx[leg],
                  hy[leg], -0.05f, 0.8f, 0.0f, 0.02f * (leg & 1 ? -1 : 1),
                  -0.02f, 0.015f, 0.018f, 0.014f, 0.005f, 0.01f);
        uint32_t thigh = idx;
        make_link(&m->links[idx++], (int32_t)hip, BM_ROBOTICS_JOINT_REVOLUTE_Y,
                  0.0f, 0.05f * (leg & 1 ? -1 : 1), 0.0f, 1.1f, 0.0f, 0.0f,
                  -0.12f, 0.025f, 0.026f, 0.012f, 0.005f, 0.01f);
        make_link(&m->links[idx++], (int32_t)thigh, BM_ROBOTICS_JOINT_REVOLUTE_Y,
                  0.0f, 0.0f, -0.24f, 0.6f, 0.0f, 0.0f, -0.11f, 0.014f, 0.015f,
                  0.008f, 0.005f, 0.01f);
    }
    // Add a fixed head camera link attached to torso.
    make_link(&m->links[idx++], 0, BM_ROBOTICS_JOINT_FIXED, 0.30f, 0.0f, 0.08f,
              0.35f, 0.02f, 0.0f, 0.01f, 0.004f, 0.005f, 0.004f, 0.0f, 0.0f);
    m->n_links = idx;
    m->n_dof = 18u;
}

// Branching 28-DOF fixed/mixed tree (revolute + prismatic + fixed links).
static void build_humanoid_28(bm_robotics_model *m)
{
    memset(m, 0, sizeof *m);
    m->gravity[0] = 0.0f; m->gravity[1] = 0.0f; m->gravity[2] = -9.81f;
    uint32_t idx = 0u;
    // Root FREE pelvis (6 DOF)
    make_link(&m->links[idx++], -1, BM_ROBOTICS_JOINT_FREE, 0.0f, 0.0f, 0.0f,
              8.0f, 0.0f, 0.0f, 0.03f, 0.18f, 0.20f, 0.22f, 0.02f, 0.02f);
    // Torso chain: 3 joints (Z, Y, X)
    make_link(&m->links[idx++], 0, BM_ROBOTICS_JOINT_REVOLUTE_Z, 0.0f, 0.0f,
              0.12f, 4.0f, 0.0f, 0.0f, 0.08f, 0.09f, 0.10f, 0.08f, 0.01f, 0.02f);
    make_link(&m->links[idx++], 1, BM_ROBOTICS_JOINT_REVOLUTE_Y, 0.0f, 0.0f,
              0.15f, 3.5f, 0.0f, 0.0f, 0.08f, 0.08f, 0.09f, 0.07f, 0.01f, 0.02f);
    uint32_t chest = idx;
    make_link(&m->links[idx++], 2, BM_ROBOTICS_JOINT_REVOLUTE_X, 0.0f, 0.0f,
              0.15f, 5.0f, 0.01f, 0.0f, 0.10f, 0.12f, 0.14f, 0.11f, 0.01f, 0.02f);
    set_rot_z(m->links[chest].parent_rot, 0.12);
    // 2 arms (5 joints each from chest = 10 DOF, including 1 prismatic slider)
    for (int side = 0; side < 2; side++) {
        float sy = side == 0 ? 0.22f : -0.22f;
        uint32_t p = chest;
        bm_robotics_joint_type jts[5] = {
            BM_ROBOTICS_JOINT_REVOLUTE_Y, BM_ROBOTICS_JOINT_REVOLUTE_X,
            BM_ROBOTICS_JOINT_REVOLUTE_Z, BM_ROBOTICS_JOINT_REVOLUTE_Y,
            BM_ROBOTICS_JOINT_PRISMATIC_Z};
        for (int j = 0; j < 5; j++) {
            make_link(&m->links[idx], (int32_t)p, jts[j], 0.0f, j == 0 ? sy : 0.0f,
                      j == 0 ? 0.12f : -0.18f, 0.9f, 0.0f, 0.0f, -0.07f,
                      0.015f, 0.016f, 0.012f, 0.005f, 0.01f);
            p = idx++;
        }
    }
    // 2 legs (4 joints each from pelvis = 8 DOF)
    for (int side = 0; side < 2; side++) {
        float sy = side == 0 ? 0.12f : -0.12f;
        uint32_t p = 0u;
        bm_robotics_joint_type jts[4] = {
            BM_ROBOTICS_JOINT_REVOLUTE_X, BM_ROBOTICS_JOINT_REVOLUTE_Y,
            BM_ROBOTICS_JOINT_REVOLUTE_Y, BM_ROBOTICS_JOINT_REVOLUTE_Y};
        for (int j = 0; j < 4; j++) {
            make_link(&m->links[idx], (int32_t)p, jts[j], 0.0f, j == 0 ? sy : 0.0f,
                      j == 0 ? -0.08f : -0.28f, 1.8f, 0.0f, 0.0f, -0.12f,
                      0.03f, 0.032f, 0.018f, 0.008f, 0.015f);
            p = idx++;
        }
    }
    // Head joint (1 DOF) -> 6 + 3 + 10 + 8 + 1 = 28 DOF!
    make_link(&m->links[idx++], (int32_t)chest, BM_ROBOTICS_JOINT_REVOLUTE_Z,
              0.0f, 0.0f, 0.22f, 1.5f, 0.01f, 0.0f, 0.06f, 0.02f, 0.02f, 0.018f,
              0.005f, 0.01f);
    m->n_links = idx;
    m->n_dof = 28u;
}

// 40-DOF serial chain (> 32 links to exercise t1 / general GPU kernels!).
static void build_serial_chain(bm_robotics_model *m, uint32_t n)
{
    memset(m, 0, sizeof *m);
    m->n_links = n;
    m->n_dof = n;
    m->gravity[0] = 0.0f; m->gravity[1] = 0.0f; m->gravity[2] = -9.81f;
    for (uint32_t i = 0u; i < n; i++) {
        bm_robotics_joint_type jt = (bm_robotics_joint_type)(i % 6u);
        make_link(&m->links[i], (int32_t)i - 1, jt, 0.08f, 0.01f * (float)(i & 1u),
                  0.04f, 0.5f + 0.02f * (float)i, 0.03f, 0.0f, 0.01f, 0.012f,
                  0.014f, 0.011f, 0.004f, 0.005f);
    }
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Featherstone Dynamics & iLQR
// ---------------------------------------------------------------------------

static void d_cross3(const double a[3], const double b[3], double o[3])
{
    o[0] = a[1]*b[2] - a[2]*b[1];
    o[1] = a[2]*b[0] - a[0]*b[2];
    o[2] = a[0]*b[1] - a[1]*b[0];
}

static void d_m3_v(const double R[9], const double v[3], double o[3])
{
    o[0] = R[0]*v[0] + R[1]*v[1] + R[2]*v[2];
    o[1] = R[3]*v[0] + R[4]*v[1] + R[5]*v[2];
    o[2] = R[6]*v[0] + R[7]*v[1] + R[8]*v[2];
}

static void d_m3t_v(const double R[9], const double v[3], double o[3])
{
    o[0] = R[0]*v[0] + R[3]*v[1] + R[6]*v[2];
    o[1] = R[1]*v[0] + R[4]*v[1] + R[7]*v[2];
    o[2] = R[2]*v[0] + R[5]*v[1] + R[8]*v[2];
}

static void d_m3_m3(const double A[9], const double B[9], double C[9])
{
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            C[r*3+c] = A[r*3]*B[c] + A[r*3+1]*B[3+c] + A[r*3+2]*B[6+c];
}

static void d_so3_exp(const double r[3], double R[9])
{
    double th2 = r[0]*r[0] + r[1]*r[1] + r[2]*r[2];
    double A = (th2 < 1e-12) ? (1.0 - th2/6.0) : (sin(sqrt(th2))/sqrt(th2));
    double B = (th2 < 1e-12) ? (0.5 - th2/24.0) : ((1.0 - cos(sqrt(th2)))/th2);
    double xx = r[0]*r[0], yy = r[1]*r[1], zz = r[2]*r[2];
    double xy = r[0]*r[1], xz = r[0]*r[2], yz = r[1]*r[2];
    R[0] = 1 - B*(yy+zz); R[1] = B*xy - A*r[2]; R[2] = B*xz + A*r[1];
    R[3] = B*xy + A*r[2]; R[4] = 1 - B*(xx+zz); R[5] = B*yz - A*r[0];
    R[6] = B*xz - A*r[1]; R[7] = B*yz + A*r[0]; R[8] = 1 - B*(xx+yy);
}

static void d_build_spatial_inertia(const bm_robotics_link *L, double I6[36])
{
    memset(I6, 0, 36 * sizeof(double));
    double m = (double)L->mass;
    double cx = L->com[0], cy = L->com[1], cz = L->com[2];
    double c2 = cx*cx + cy*cy + cz*cz;
    I6[0*6+0] = L->inertia_com[0] + m*(c2 - cx*cx);
    I6[1*6+1] = L->inertia_com[1] + m*(c2 - cy*cy);
    I6[2*6+2] = L->inertia_com[2] + m*(c2 - cz*cz);
    I6[0*6+1] = I6[1*6+0] = L->inertia_com[3] - m*cx*cy;
    I6[0*6+2] = I6[2*6+0] = L->inertia_com[4] - m*cx*cz;
    I6[1*6+2] = I6[2*6+1] = L->inertia_com[5] - m*cy*cz;
    // H = m*[c]_x
    I6[0*6+4] = -m*cz; I6[0*6+5] =  m*cy;
    I6[1*6+3] =  m*cz; I6[1*6+5] = -m*cx;
    I6[2*6+3] = -m*cy; I6[2*6+4] =  m*cx;
    // H^T
    I6[3*6+1] =  m*cz; I6[3*6+2] = -m*cy;
    I6[4*6+0] = -m*cz; I6[4*6+2] =  m*cx;
    I6[5*6+0] =  m*cy; I6[5*6+1] = -m*cx;
    I6[3*6+3] = I6[4*6+4] = I6[5*6+5] = m;
}

static void d_link_rel(const bm_robotics_link *L, int dof, const double *q,
                       double Rr[9], double pr[3])
{
    double RT[9], pT[3];
    for (int k = 0; k < 9; k++) RT[k] = (double)L->parent_rot[k];
    for (int k = 0; k < 3; k++) pT[k] = (double)L->parent_pos[k];
    if (L->joint <= BM_ROBOTICS_JOINT_REVOLUTE_Z) {
        double c = cos(q[dof]), s = sin(q[dof]), RJ[9] = {0};
        if (L->joint == BM_ROBOTICS_JOINT_REVOLUTE_X) { RJ[0]=1;RJ[4]=c;RJ[5]=-s;RJ[7]=s;RJ[8]=c; }
        else if (L->joint == BM_ROBOTICS_JOINT_REVOLUTE_Y) { RJ[0]=c;RJ[2]=s;RJ[4]=1;RJ[6]=-s;RJ[8]=c; }
        else { RJ[0]=c;RJ[1]=-s;RJ[3]=s;RJ[4]=c;RJ[8]=1; }
        d_m3_m3(RT, RJ, Rr);
        memcpy(pr, pT, 3 * sizeof(double));
    } else if (L->joint <= BM_ROBOTICS_JOINT_PRISMATIC_Z) {
        int ax = (int)L->joint - 3;
        memcpy(Rr, RT, 9 * sizeof(double));
        for (int r = 0; r < 3; r++) pr[r] = pT[r] + RT[r*3+ax] * q[dof];
    } else if (L->joint == BM_ROBOTICS_JOINT_FREE) {
        double RJ[9], rp[3];
        d_so3_exp(q + dof, RJ);
        d_m3_m3(RT, RJ, Rr);
        d_m3_v(RT, q + dof + 3, rp);
        for (int r = 0; r < 3; r++) pr[r] = pT[r] + rp[r];
    } else {
        memcpy(Rr, RT, 9 * sizeof(double));
        memcpy(pr, pT, 3 * sizeof(double));
    }
}

static void d_plucker_X(const double R[9], const double p[3], double X[36])
{
    memset(X, 0, 36 * sizeof(double));
    // X = [R^T, 0; -R^T [p]_x, R^T]
    double px[9] = {0, -p[2], p[1], p[2], 0, -p[0], -p[1], p[0], 0};
    double Rt[9];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) Rt[r*3+c] = R[c*3+r];
    double bl[9];
    d_m3_m3(Rt, px, bl);
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            X[r*6+c] = Rt[r*3+c];
            X[(r+3)*6+c] = -bl[r*3+c];
            X[(r+3)*6+(c+3)] = Rt[r*3+c];
        }
    }
}

static void d_m6_v6(const double M[36], const double v[6], double o[6])
{
    for (int r = 0; r < 6; r++) {
        double s = 0.0;
        for (int c = 0; c < 6; c++) s += M[r*6+c] * v[c];
        o[r] = s;
    }
}

static void d_m6t_v6(const double M[36], const double v[6], double o[6])
{
    for (int r = 0; r < 6; r++) {
        double s = 0.0;
        for (int c = 0; c < 6; c++) s += M[c*6+r] * v[c];
        o[r] = s;
    }
}

static void d_crm(const double v1[6], const double v2[6], double o[6])
{
    double c0[3], c1[3], c2[3];
    d_cross3(v1, v2, c0);
    d_cross3(v1, v2+3, c1);
    d_cross3(v1+3, v2, c2);
    o[0]=c0[0]; o[1]=c0[1]; o[2]=c0[2];
    o[3]=c1[0]+c2[0]; o[4]=c1[1]+c2[1]; o[5]=c1[2]+c2[2];
}

static void d_crf(const double v[6], const double f[6], double o[6])
{
    double c0[3], c1[3], c2[3];
    d_cross3(v, f, c0);
    d_cross3(v+3, f+3, c1);
    d_cross3(v, f+3, c2);
    o[0]=c0[0]+c1[0]; o[1]=c0[1]+c1[1]; o[2]=c0[2]+c1[2];
    o[3]=c2[0]; o[4]=c2[1]; o[5]=c2[2];
}

static void ref_fk_one_d(const bm_robotics_model *m, const double *q,
                         double Rw[][9], double pw[][3])
{
    int dof = 0;
    for (uint32_t i = 0u; i < m->n_links; i++) {
        double Rr[9], pr[3];
        d_link_rel(&m->links[i], dof, q, Rr, pr);
        dof += (m->links[i].joint == BM_ROBOTICS_JOINT_FIXED)
                   ? 0
                   : ((m->links[i].joint == BM_ROBOTICS_JOINT_FREE) ? 6 : 1);
        int p = m->links[i].parent;
        if (p < 0) {
            memcpy(Rw[i], Rr, 9 * sizeof(double));
            memcpy(pw[i], pr, 3 * sizeof(double));
        } else {
            d_m3_m3(Rw[p], Rr, Rw[i]);
            double rp[3];
            d_m3_v(Rw[p], pr, rp);
            for (int k = 0; k < 3; k++) pw[i][k] = pw[p][k] + rp[k];
        }
    }
}

static void ref_rnea_one_d(const bm_robotics_model *m, const double *q,
                           const double *qd, const double *qdd,
                           const double *f_ext, double *tau_out)
{
    double X[BM_ROBOTICS_MAX_LINKS][36];
    double v[BM_ROBOTICS_MAX_LINKS][6], a[BM_ROBOTICS_MAX_LINKS][6],
        f[BM_ROBOTICS_MAX_LINKS][6];
    int dofs[BM_ROBOTICS_MAX_LINKS];
    double a0[6] = {0, 0, 0, -m->gravity[0], -m->gravity[1], -m->gravity[2]};
    int dof = 0;
    for (uint32_t i = 0u; i < m->n_links; i++) {
        dofs[i] = dof;
        double Rr[9], pr[3], I6[36];
        d_link_rel(&m->links[i], dof, q, Rr, pr);
        d_plucker_X(Rr, pr, X[i]);
        d_build_spatial_inertia(&m->links[i], I6);
        double vj[6] = {0}, aj[6] = {0};
        bm_robotics_joint_type jt = m->links[i].joint;
        if (jt <= BM_ROBOTICS_JOINT_PRISMATIC_Z) { vj[jt]=qd[dof]; aj[jt]=qdd[dof]; dof+=1; }
        else if (jt == BM_ROBOTICS_JOINT_FREE) {
            for (int k=0;k<6;k++){ vj[k]=qd[dof+k]; aj[k]=qdd[dof+k]; }
            dof += 6;
        }
        int p = m->links[i].parent;
        if (p < 0) {
            memcpy(v[i], vj, 6*sizeof(double));
            d_m6_v6(X[i], a0, a[i]);
            for (int k=0;k<6;k++) a[i][k] += aj[k];
        } else {
            double vp[6], ap[6], cx[6];
            d_m6_v6(X[i], v[p], vp);
            for (int k=0;k<6;k++) v[i][k] = vp[k] + vj[k];
            d_m6_v6(X[i], a[p], ap);
            d_crm(v[i], vj, cx);
            for (int k=0;k<6;k++) a[i][k] = ap[k] + cx[k] + aj[k];
        }
        double Ia[6], Iv[6], vxIv[6];
        d_m6_v6(I6, a[i], Ia);
        d_m6_v6(I6, v[i], Iv);
        d_crf(v[i], Iv, vxIv);
        for (int k=0;k<6;k++) {
            f[i][k] = Ia[k] + vxIv[k] - (f_ext ? f_ext[i*6u+k] : 0.0);
        }
    }
    for (int i = (int)m->n_links - 1; i >= 0; i--) {
        bm_robotics_joint_type jt = m->links[i].joint;
        int d = dofs[i];
        if (jt <= BM_ROBOTICS_JOINT_PRISMATIC_Z) {
            tau_out[d] = f[i][jt] + (double)m->links[i].armature * qdd[d] +
                         (double)m->links[i].damping * qd[d];
        } else if (jt == BM_ROBOTICS_JOINT_FREE) {
            for (int k=0;k<6;k++) {
                tau_out[d+k] = f[i][k] + (double)m->links[i].armature * qdd[d+k] +
                               (double)m->links[i].damping * qd[d+k];
            }
        }
        int p = m->links[i].parent;
        if (p >= 0) {
            double fp[6];
            d_m6t_v6(X[i], f[i], fp);
            for (int k=0;k<6;k++) f[p][k] += fp[k];
        }
    }
}

static void ref_crba_one_d(const bm_robotics_model *m, const double *q,
                           double *M_out)
{
    uint32_t nd = m->n_dof;
    memset(M_out, 0, (size_t)nd * nd * sizeof(double));
    double X[BM_ROBOTICS_MAX_LINKS][36], Ic[BM_ROBOTICS_MAX_LINKS][36];
    int dofs[BM_ROBOTICS_MAX_LINKS];
    int dof = 0;
    for (uint32_t i = 0u; i < m->n_links; i++) {
        dofs[i] = dof;
        double Rr[9], pr[3];
        d_link_rel(&m->links[i], dof, q, Rr, pr);
        d_plucker_X(Rr, pr, X[i]);
        d_build_spatial_inertia(&m->links[i], Ic[i]);
        dof += (m->links[i].joint == BM_ROBOTICS_JOINT_FIXED)
                   ? 0
                   : ((m->links[i].joint == BM_ROBOTICS_JOINT_FREE) ? 6 : 1);
    }
    for (int i = (int)m->n_links - 1; i >= 0; i--) {
        int p = m->links[i].parent;
        if (p >= 0) {
            // Ic[p] += X[i]^T * Ic[i] * X[i] via explicit 6x6 product.
            double tmp[36] = {0};
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 6; c++)
                    for (int k = 0; k < 6; k++) tmp[r*6+c] += Ic[i][r*6+k] * X[i][k*6+c];
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 6; c++)
                    for (int k = 0; k < 6; k++) Ic[p][r*6+c] += X[i][k*6+r] * tmp[k*6+c];
        }
    }
    for (uint32_t i = 0u; i < m->n_links; i++) {
        bm_robotics_joint_type jt = m->links[i].joint;
        int di = dofs[i];
        if (jt <= BM_ROBOTICS_JOINT_PRISMATIC_Z) {
            double F[6];
            for (int r = 0; r < 6; r++) F[r] = Ic[i][r*6 + jt];
            M_out[di*nd + di] = F[jt] + (double)m->links[i].armature;
            int j = (int)i;
            while (m->links[j].parent >= 0) {
                double Fp[6];
                d_m6t_v6(X[j], F, Fp);
                memcpy(F, Fp, 6*sizeof(double));
                j = m->links[j].parent;
                bm_robotics_joint_type jtj = m->links[j].joint;
                int dj = dofs[j];
                if (jtj <= BM_ROBOTICS_JOINT_PRISMATIC_Z) {
                    M_out[di*nd + dj] = M_out[dj*nd + di] = F[jtj];
                } else if (jtj == BM_ROBOTICS_JOINT_FREE) {
                    for (int k = 0; k < 6; k++) {
                        M_out[di*nd + dj + k] = M_out[(dj + k)*nd + di] = F[k];
                    }
                }
            }
        } else if (jt == BM_ROBOTICS_JOINT_FREE) {
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 6; c++)
                    M_out[(di+r)*nd + (di+c)] =
                        Ic[i][r*6+c] + (r == c ? (double)m->links[i].armature : 0.0);
        }
    }
}

static int d_chol_solve(const double *A, const double *b, double *x, uint32_t n)
{
    double *L = (double *)calloc((size_t)n * n, sizeof(double));
    double *y = (double *)calloc(n, sizeof(double));
    int ok = 1;
    for (uint32_t i = 0u; i < n && ok; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = A[i*n+j];
            for (uint32_t k = 0u; k < j; k++) s -= L[i*n+k] * L[j*n+k];
            if (i == j) {
                if (!(s > 1e-14)) { ok = 0; break; }
                L[i*n+j] = sqrt(s);
            } else {
                L[i*n+j] = s / L[j*n+j];
            }
        }
    }
    if (ok) {
        for (uint32_t i = 0u; i < n; i++) {
            double s = b[i];
            for (uint32_t k = 0u; k < i; k++) s -= L[i*n+k] * y[k];
            y[i] = s / L[i*n+i];
        }
        for (int i = (int)n - 1; i >= 0; i--) {
            double s = y[i];
            for (uint32_t k = (uint32_t)i + 1u; k < n; k++) s -= L[k*n+i] * x[k];
            x[i] = s / L[i*n+i];
        }
    }
    free(L);
    free(y);
    return ok;
}

// Reference forward dynamics via CRBA M(q) and RNEA bias C+g (independent of ABA!).
static int ref_aba_via_crba_rnea_d(const bm_robotics_model *m, const double *q,
                                   const double *qd, const double *tau,
                                   const double *f_ext, double *qdd_out)
{
    uint32_t nd = m->n_dof;
    double zeros[BM_ROBOTICS_MAX_DOF] = {0};
    double bias[BM_ROBOTICS_MAX_DOF], rhs[BM_ROBOTICS_MAX_DOF];
    double M[BM_ROBOTICS_MAX_DOF * BM_ROBOTICS_MAX_DOF];
    ref_rnea_one_d(m, q, qd, zeros, f_ext, bias);
    ref_crba_one_d(m, q, M);
    for (uint32_t i = 0u; i < nd; i++) rhs[i] = tau[i] - bias[i];
    return d_chol_solve(M, rhs, qdd_out, nd);
}

// Exact finite-horizon discrete LQR backward Riccati reference (pure double).
static void ref_lqr_riccati_d(const double *A, const double *B, const double *d,
                              const double *Q, const double *R,
                              const double *Qf, const double *x0,
                              const double *xref, uint32_t nx, uint32_t nu,
                              uint32_t T, double *x_out, double *u_out,
                              double *cost_out)
{
    double P[32*32], p[32];
    double *K_all = (double *)calloc((size_t)T * nu * nx, sizeof(double));
    double *k_all = (double *)calloc((size_t)T * nu, sizeof(double));
    memset(P, 0, sizeof P);
    for (uint32_t i = 0u; i < nx; i++) {
        P[i*nx+i] = Qf[i];
        p[i] = Qf[i] * (xref ? -xref[T*nx+i] : 0.0);
    }
    for (int tt = (int)T - 1; tt >= 0; tt--) {
        uint32_t t = (uint32_t)tt;
        double PA[32*32] = {0}, PB[32*16] = {0}, Pd[32] = {0};
        for (uint32_t i = 0u; i < nx; i++) {
            for (uint32_t k = 0u; k < nx; k++) Pd[i] += P[i*nx+k] * (d ? d[k] : 0.0);
            for (uint32_t j = 0u; j < nx; j++)
                for (uint32_t k = 0u; k < nx; k++) PA[i*nx+j] += P[i*nx+k] * A[k*nx+j];
            for (uint32_t m = 0u; m < nu; m++)
                for (uint32_t k = 0u; k < nx; k++) PB[i*nu+m] += P[i*nx+k] * B[k*nu+m];
        }
        double S[16*16] = {0}, BtPA[16*32] = {0}, BtPd[16] = {0};
        for (uint32_t m = 0u; m < nu; m++) {
            for (uint32_t l = 0u; l < nu; l++) {
                double s = (m == l) ? R[m] : 0.0;
                for (uint32_t i = 0u; i < nx; i++) s += B[i*nu+m] * PB[i*nu+l];
                S[m*nu+l] = s;
            }
            for (uint32_t j = 0u; j < nx; j++)
                for (uint32_t i = 0u; i < nx; i++) BtPA[m*nx+j] += B[i*nu+m] * PA[i*nx+j];
            for (uint32_t i = 0u; i < nx; i++) BtPd[m] += B[i*nu+m] * (Pd[i] + p[i]);
        }
        double *Kt = K_all + (size_t)t * nu * nx;
        double *kt = k_all + (size_t)t * nu;
        double nrhs[16], sol[16];
        for (uint32_t m = 0u; m < nu; m++) nrhs[m] = -BtPd[m];
        d_chol_solve(S, nrhs, kt, nu);
        for (uint32_t j = 0u; j < nx; j++) {
            for (uint32_t m = 0u; m < nu; m++) nrhs[m] = -BtPA[m*nx+j];
            d_chol_solve(S, nrhs, sol, nu);
            for (uint32_t m = 0u; m < nu; m++) Kt[m*nx+j] = sol[m];
        }
        // Update P_new = Q + A^T P A + (BtPA)^T K, p_new = q_lin + A^T (P d + p) + (BtPA)^T k
        double Pn[32*32] = {0}, pn[32] = {0};
        for (uint32_t i = 0u; i < nx; i++) {
            double s = Q[i] * (xref ? -xref[t*nx+i] : 0.0);
            for (uint32_t k = 0u; k < nx; k++) s += A[k*nx+i] * (Pd[k] + p[k]);
            for (uint32_t m = 0u; m < nu; m++) s += BtPA[m*nx+i] * kt[m];
            pn[i] = s;
            for (uint32_t j = 0u; j < nx; j++) {
                double sp = (i == j) ? Q[i] : 0.0;
                for (uint32_t k = 0u; k < nx; k++) sp += A[k*nx+i] * PA[k*nx+j];
                for (uint32_t m = 0u; m < nu; m++) sp += BtPA[m*nx+i] * Kt[m*nx+j];
                Pn[i*nx+j] = sp;
            }
        }
        memcpy(P, Pn, (size_t)nx * nx * sizeof(double));
        memcpy(p, pn, nx * sizeof(double));
    }
    memcpy(x_out, x0, nx * sizeof(double));
    double J = 0.0;
    for (uint32_t t = 0u; t < T; t++) {
        const double *xt = x_out + t * nx;
        double *ut = u_out + t * nu;
        const double *Kt = K_all + (size_t)t * nu * nx;
        const double *kt = k_all + (size_t)t * nu;
        for (uint32_t m = 0u; m < nu; m++) {
            double s = kt[m];
            for (uint32_t j = 0u; j < nx; j++) s += Kt[m*nx+j] * xt[j];
            ut[m] = s;
            J += 0.5 * R[m] * s * s;
        }
        for (uint32_t i = 0u; i < nx; i++) {
            double e = xt[i] - (xref ? xref[t*nx+i] : 0.0);
            J += 0.5 * Q[i] * e * e;
            double xn = d ? d[i] : 0.0;
            for (uint32_t j = 0u; j < nx; j++) xn += A[i*nx+j] * xt[j];
            for (uint32_t m = 0u; m < nu; m++) xn += B[i*nu+m] * ut[m];
            x_out[(t + 1u)*nx + i] = xn;
        }
    }
    for (uint32_t i = 0u; i < nx; i++) {
        double e = x_out[T*nx+i] - (xref ? xref[T*nx+i] : 0.0);
        J += 0.5 * Qf[i] * e * e;
    }
    *cost_out = J;
    free(K_all);
    free(k_all);
}

// ---------------------------------------------------------------------------
// Non-HW Tests: Validation, Analytical Proofs, Invariants, & CPU Concurrency
// ---------------------------------------------------------------------------

static void test_validation_and_guards(void)
{
    bm_robotics_model m;
    build_quadruped_18(&m);
    CHECK(bm_robotics_model_check(&m) == BM_OK, "valid quadruped model");

    uint32_t nd = 0u;
    CHECK(bm_robotics_model_dof_count(&m, &nd) == BM_OK && nd == 18u,
          "dof count == 18");
    CHECK(bm_robotics_model_check(NULL) == BM_ERR_ARG, "NULL model");

    bm_robotics_model bad = m;
    bad.n_links = 0u;
    CHECK(bm_robotics_model_check(&bad) == BM_ERR_RANGE, "n_links == 0");

    bad = m;
    bad.links[0].mass = 0.0f;
    CHECK(bm_robotics_model_check(&bad) == BM_ERR_RANGE, "zero mass");
    bad.links[0].mass = -1.0f;
    CHECK(bm_robotics_model_check(&bad) == BM_ERR_RANGE, "negative mass");
    bad.links[0].mass = NAN;
    CHECK(bm_robotics_model_check(&bad) == BM_ERR_NONFINITE, "NaN mass");

    bad = m;
    bad.links[0].mass = 1.0e5f;
    bad.links[1].mass = 1.0e-5f;
    CHECK(bm_robotics_model_check(&bad) == BM_ERR_RANGE,
          "extreme mass ratio > 1e8");

    bad = m;
    bad.links[1].inertia_com[0] = 0.0f;
    CHECK(bm_robotics_model_check(&bad) == BM_ERR_RANGE, "zero inertia diag");
    bad = m;
    bad.links[1].inertia_com[3] = 10.0f; // violates SPD Schur complement
    CHECK(bm_robotics_model_check(&bad) == BM_ERR_RANGE, "non-SPD inertia");

    bad = m;
    bad.links[1].parent_rot[0] = -1.0f; // det == -1 reflection
    CHECK(bm_robotics_model_check(&bad) == BM_ERR_RANGE, "reflection rot");

    bad = m;
    bad.links[2].joint = BM_ROBOTICS_JOINT_FREE; // FREE on non-root
    CHECK(bm_robotics_model_check(&bad) == BM_ERR_ARG, "FREE on child link");

    bad = m;
    bad.links[1].armature = -0.1f;
    CHECK(bm_robotics_model_check(&bad) == BM_ERR_RANGE, "negative armature");

    bm_robotics_contact_params cp;
    memset(&cp, 0, sizeof cp);
    cp.batch = 4u; cp.n_steps = 2u; cp.pgs_iters = 10u;
    cp.terrain = BM_ROBOTICS_TERRAIN_PLANE;
    cp.plane_normal[2] = 1.0f;
    cp.dt = 1.0e-39f; // subnormal -> 1/dt overflows
    CHECK(bm_robotics_contact_params_check(&m, &cp) == BM_ERR_RANGE,
          "subnormal dt");
    cp.dt = 0.002f;
    cp.plane_normal[2] = 2.0f; // unnormalized normal
    CHECK(bm_robotics_contact_params_check(&m, &cp) == BM_ERR_RANGE,
          "unnormalized plane normal");

    bm_robotics_ilqr_params ip;
    memset(&ip, 0, sizeof ip);
    ip.batch = 2u; ip.n_x = 4u; ip.n_u = 2u; ip.horizon = 5u;
    ip.max_iters = 5u; ip.reg_max = 1e4f;
    CHECK(bm_robotics_ilqr_params_check(&ip) == BM_OK, "valid ilqr params");
    ip.n_x = 33u;
    CHECK(bm_robotics_ilqr_params_check(&ip) == BM_ERR_RANGE, "n_x > 32");
    ip.n_x = 4u; ip.n_u = 17u;
    CHECK(bm_robotics_ilqr_params_check(&ip) == BM_ERR_RANGE, "n_u > 16");

    // CPU aliasing & NaN alongside finite companion checks.
    float q[36] = {0}, qd[36] = {0}, qdd[36] = {0}, tau[36] = {0};
    bm_robotics_rnea_params rp = {2u, 0u, 0u};
    CHECK(bm_cpu_robotics_rnea_f32(&m, q, qd, qdd, NULL, q, &rp, NULL) ==
              BM_ERR_ARG,
          "rnea output aliases input");
    q[0] = 0.25f;
    q[18] = NAN; // NaN alongside finite env 0!
    CHECK(bm_cpu_robotics_rnea_f32(&m, q, qd, qdd, NULL, tau, &rp, NULL) ==
              BM_ERR_NONFINITE,
          "rnea NaN alongside finite -> BM_ERR_NONFINITE");
    q[18] = 1.0e20f;
    CHECK(bm_cpu_robotics_rnea_f32(&m, q, qd, qdd, NULL, tau, &rp, NULL) ==
              BM_ERR_RANGE,
          "rnea extreme state -> BM_ERR_RANGE");

    // iLQR u_min > u_max and r_diag ratio checks.
    float A[32] = {0}, B[16] = {0}, Q[4] = {1,1,1,1}, R[2] = {1.0f, 1.0e-9f};
    float x0[8] = {0}, ui[20] = {0}, xo[48] = {0}, uo[20] = {0};
    float umin[2] = {1.0f, -1.0f}, umax[2] = {-1.0f, 1.0f};
    ip.n_u = 2u;
    CHECK(bm_cpu_robotics_ilqr_f32(A, B, NULL, Q, R, Q, x0, NULL, ui, NULL,
                                   NULL, xo, uo, NULL, &ip, NULL) ==
              BM_ERR_RANGE,
          "ilqr extreme r_diag ratio");
    R[1] = 1.0f;
    CHECK(bm_cpu_robotics_ilqr_f32(A, B, NULL, Q, R, Q, x0, NULL, ui, umin,
                                   umax, xo, uo, NULL, &ip, NULL) ==
              BM_ERR_RANGE,
          "ilqr u_min > u_max");
}

static void test_fk_jacobian_and_rnea_cpu(void)
{
    bm_robotics_model models[4];
    build_single_pendulum(&models[0]);
    build_quadruped_18(&models[1]);
    build_humanoid_28(&models[2]);
    build_serial_chain(&models[3], 40u);

    uint64_t seed = 0x124001ull;
    for (int mi = 0; mi < 4; mi++) {
        const bm_robotics_model *m = &models[mi];
        const uint32_t B = (mi == 0) ? 1u : 17u;
        const uint32_t nl = m->n_links, nd = m->n_dof;
        float *q = (float *)calloc((size_t)B * nd, sizeof(float));
        float *qd = (float *)calloc((size_t)B * nd, sizeof(float));
        float *qdd = (float *)calloc((size_t)B * nd, sizeof(float));
        float *fext = (float *)calloc((size_t)B * nl * 6u, sizeof(float));
        float *pos = (float *)calloc((size_t)B * nl * 3u, sizeof(float));
        float *rot = (float *)calloc((size_t)B * nl * 9u, sizeof(float));
        float *vel = (float *)calloc((size_t)B * nl * 6u, sizeof(float));
        float *jac = (float *)calloc((size_t)B * 6u * nd, sizeof(float));
        float *tau = (float *)calloc((size_t)B * nd, sizeof(float));
        for (size_t i = 0u; i < (size_t)B * nd; i++) {
            q[i] = (float)(0.6 * rng_sym(&seed));
            qd[i] = (float)(1.2 * rng_sym(&seed));
            qdd[i] = (float)(2.0 * rng_sym(&seed));
        }
        for (size_t i = 0u; i < (size_t)B * nl * 6u; i++) {
            fext[i] = (float)(0.5 * rng_sym(&seed));
        }

        bm_robotics_fk_jac_params fp = {B, nl - 1u, {0.07f, -0.04f, 0.11f},
                                        0u, 0u};
        bm_robotics_rnea_params rp = {B, 0u, 0u};
        CHECK(bm_cpu_robotics_fk_jac_f32(m, q, qd, pos, rot, vel, jac, &fp,
                                         NULL) == BM_OK,
              "cpu fk_jac model %d", mi);
        CHECK(bm_cpu_robotics_rnea_f32(m, q, qd, qdd, fext, tau, &rp, NULL) ==
                  BM_OK,
              "cpu rnea model %d", mi);

        // Pure-double parity for FK poses & RNEA torques.
        double qd_buf[64], qdd_buf[64], q_buf[64], f_buf[64 * 6], tau_ref[64];
        double Rw_ref[64][9], pw_ref[64][3];
        double max_rnea_rel = 0.0, max_fk_rel = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t d = 0u; d < nd; d++) {
                q_buf[d] = (double)q[b * nd + d];
                qd_buf[d] = (double)qd[b * nd + d];
                qdd_buf[d] = (double)qdd[b * nd + d];
            }
            for (uint32_t k = 0u; k < nl * 6u; k++) {
                f_buf[k] = (double)fext[b * nl * 6u + k];
            }
            ref_fk_one_d(m, q_buf, Rw_ref, pw_ref);
            ref_rnea_one_d(m, q_buf, qd_buf, qdd_buf, f_buf, tau_ref);
            double r = rel_l2_f32_d(tau + b * nd, tau_ref, nd, NULL);
            if (r > max_rnea_rel) max_rnea_rel = r;
            double flat_p[64 * 3];
            for (uint32_t l = 0u; l < nl; l++) {
                flat_p[l * 3u + 0u] = pw_ref[l][0];
                flat_p[l * 3u + 1u] = pw_ref[l][1];
                flat_p[l * 3u + 2u] = pw_ref[l][2];
            }
            double rf = rel_l2_f32_d(pos + b * nl * 3u, flat_p, nl * 3u, NULL);
            if (rf > max_fk_rel) max_fk_rel = rf;
        }
        CHECK(max_fk_rel < 1e-5, "fk parity model %d rel=%.3e", mi, max_fk_rel);
        CHECK(max_rnea_rel < 1e-5, "rnea parity model %d rel=%.3e", mi,
              max_rnea_rel);

        // Velocity consistency J_ee * qd == world spatial velocity at ee_off.
        for (uint32_t b = 0u; b < B; b++) {
            const float *Jb = jac + (size_t)b * 6u * nd;
            const float *qdb = qd + (size_t)b * nd;
            double jv[6] = {0};
            for (uint32_t r = 0u; r < 6u; r++)
                for (uint32_t c = 0u; c < nd; c++) jv[r] += (double)Jb[r*nd+c] * qdb[c];
            const float *Ree = rot + (size_t)b * nl * 9u + fp.ee_link * 9u;
            const float *vee = vel + (size_t)b * nl * 6u + fp.ee_link * 6u;
            double Rd[9], wb[3] = {vee[0], vee[1], vee[2]},
                          ub[3] = {vee[3], vee[4], vee[5]};
            double eo[3] = {fp.ee_offset[0], fp.ee_offset[1], fp.ee_offset[2]};
            double wxe[3], u_pt[3], ww[3], vw[3];
            for (int k = 0; k < 9; k++) Rd[k] = Ree[k];
            d_cross3(wb, eo, wxe);
            for (int k = 0; k < 3; k++) u_pt[k] = ub[k] + wxe[k];
            d_m3_v(Rd, wb, ww);
            d_m3_v(Rd, u_pt, vw);
            double err2 = 0.0, ref2 = 0.0;
            for (int k = 0; k < 3; k++) {
                double dw = jv[k] - ww[k], dv = jv[k+3] - vw[k];
                err2 += dw*dw + dv*dv;
                ref2 += ww[k]*ww[k] + vw[k]*vw[k];
            }
            CHECK(sqrt(err2) / (sqrt(ref2) + 1e-9) < 1e-5,
                  "J*qd == v_ee model %d b=%u", mi, b);
        }

        // Central finite-difference Jacobian proof (h = 1e-6) on all 1-DOF joints!
        {
            double q0[64], R0[64][9], p0[64][3], Rp[64][9], pp[64][3],
                Rm[64][9], pm_[64][3];
            for (uint32_t d = 0u; d < nd; d++) q0[d] = (double)q[d];
            ref_fk_one_d(m, q0, R0, p0);
            const uint32_t ee = fp.ee_link;
            const double eo[3] = {fp.ee_offset[0], fp.ee_offset[1],
                                  fp.ee_offset[2]};
            const double h = 1.0e-6;
            uint32_t dof = 0u;
            for (uint32_t li = 0u; li < nl; li++) {
                bm_robotics_joint_type jt = m->links[li].joint;
                if (jt == BM_ROBOTICS_JOINT_FIXED) continue;
                if (jt == BM_ROBOTICS_JOINT_FREE) { dof += 6u; continue; }
                double qp[64], qm[64];
                memcpy(qp, q0, nd * sizeof(double));
                memcpy(qm, q0, nd * sizeof(double));
                qp[dof] += h; qm[dof] -= h;
                ref_fk_one_d(m, qp, Rp, pp);
                ref_fk_one_d(m, qm, Rm, pm_);
                double ep[3], em[3], dp[3];
                d_m3_v(Rp[ee], eo, ep); d_m3_v(Rm[ee], eo, em);
                for (int k = 0; k < 3; k++) {
                    dp[k] = ((pp[ee][k] + ep[k]) - (pm_[ee][k] + em[k])) / (2.0 * h);
                }
                // Angular: [w]_x = (dR/dq) * R^T
                double dR[9], W[9];
                for (int k = 0; k < 9; k++) dR[k] = (Rp[ee][k] - Rm[ee][k]) / (2.0 * h);
                for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++)
                        W[r*3+c] = dR[r*3]*R0[ee][c*3] + dR[r*3+1]*R0[ee][c*3+1] + dR[r*3+2]*R0[ee][c*3+2];
                double fd_col[6] = {0.5*(W[7]-W[5]), 0.5*(W[2]-W[6]), 0.5*(W[3]-W[1]),
                                    dp[0], dp[1], dp[2]};
                double got_col[6];
                for (int r = 0; r < 6; r++) got_col[r] = (double)jac[r * nd + dof];
                double e2 = 0.0, r2 = 0.0;
                for (int r = 0; r < 6; r++) {
                    double df = got_col[r] - fd_col[r];
                    e2 += df*df; r2 += fd_col[r]*fd_col[r];
                }
                CHECK(sqrt(e2) / (sqrt(r2) + 1.0) < 1e-5,
                      "FD Jacobian model %d dof %u err=%.3e", mi, dof,
                      sqrt(e2) / (sqrt(r2) + 1.0));
                dof++;
            }
        }
        free(q); free(qd); free(qdd); free(fext);
        free(pos); free(rot); free(vel); free(jac); free(tau);
    }
}

static void test_crba_aba_identities_cpu(void)
{
    bm_robotics_model models[4];
    build_single_pendulum(&models[0]);
    build_quadruped_18(&models[1]);
    build_humanoid_28(&models[2]);
    build_serial_chain(&models[3], 40u);

    uint64_t seed = 0x124002ull;
    for (int mi = 0; mi < 4; mi++) {
        const bm_robotics_model *m = &models[mi];
        const uint32_t B = (mi == 0) ? 1u : 16u;
        const uint32_t nl = m->n_links, nd = m->n_dof;
        float *q = (float *)calloc((size_t)B * nd, sizeof(float));
        float *qd = (float *)calloc((size_t)B * nd, sizeof(float));
        float *tau = (float *)calloc((size_t)B * nd, sizeof(float));
        float *fext = (float *)calloc((size_t)B * nl * 6u, sizeof(float));
        float *M = (float *)calloc((size_t)B * nd * nd, sizeof(float));
        float *qdd = (float *)calloc((size_t)B * nd, sizeof(float));
        float *tau_chk = (float *)calloc((size_t)B * nd, sizeof(float));
        float *zeros = (float *)calloc((size_t)B * nd, sizeof(float));
        float *bias = (float *)calloc((size_t)B * nd, sizeof(float));
        for (size_t i = 0u; i < (size_t)B * nd; i++) {
            q[i] = (float)(0.7 * rng_sym(&seed));
            qd[i] = (float)(1.0 * rng_sym(&seed));
            tau[i] = (float)((mi == 3 ? 50.0 : 15.0) * rng_sym(&seed));
        }
        for (size_t i = 0u; i < (size_t)B * nl * 6u; i++) {
            fext[i] = (float)(0.4 * rng_sym(&seed));
        }

        bm_robotics_crba_params cp = {B, 0u, 0u};
        bm_robotics_aba_params ap = {B, 0u, 0u};
        bm_robotics_rnea_params rp = {B, 0u, 0u};
        CHECK(bm_cpu_robotics_crba_f32(m, q, M, &cp, NULL) == BM_OK,
              "cpu crba model %d", mi);
        CHECK(bm_cpu_robotics_aba_f32(m, q, qd, tau, fext, qdd, &ap, NULL) ==
                  BM_OK,
              "cpu aba model %d", mi);
        // Identity 1: RNEA(q, qd, ABA(q, qd, tau)) == tau
        CHECK(bm_cpu_robotics_rnea_f32(m, q, qd, qdd, fext, tau_chk, &rp,
                                       NULL) == BM_OK,
              "cpu rnea(aba) model %d", mi);
        CHECK(rel_l2_f32_f32(tau_chk, tau, (size_t)B * nd) < 1e-5,
              "RNEA(ABA(tau)) == tau model %d rel=%.3e", mi,
              rel_l2_f32_f32(tau_chk, tau, (size_t)B * nd));
        // Identity 2: M(q) * ABA(q, qd, tau) + RNEA(q, qd, 0) == tau
        CHECK(bm_cpu_robotics_rnea_f32(m, q, qd, zeros, fext, bias, &rp,
                                       NULL) == BM_OK,
              "cpu bias model %d", mi);
        for (uint32_t b = 0u; b < B; b++) {
            const float *Mb = M + (size_t)b * nd * nd;
            // Symmetry & SPD check on M(q).
            double Md[64 * 64], b1[64], x1[64];
            double sym_err = 0.0;
            for (uint32_t r = 0u; r < nd; r++) {
                b1[r] = 1.0;
                for (uint32_t c = 0u; c < nd; c++) {
                    double df = fabs((double)Mb[r*nd+c] - (double)Mb[c*nd+r]);
                    if (df > sym_err) sym_err = df;
                    Md[r*nd+c] = (double)Mb[r*nd+c];
                }
            }
            CHECK(sym_err < 1e-6, "M symmetry model %d b=%u err=%.3e", mi, b,
                  sym_err);
            CHECK(d_chol_solve(Md, b1, x1, nd) == 1, "M SPD model %d b=%u", mi,
                  b);

            float lhs[64];
            for (uint32_t r = 0u; r < nd; r++) {
                double s = (double)bias[b * nd + r];
                for (uint32_t c = 0u; c < nd; c++) {
                    s += (double)Mb[r*nd+c] * (double)qdd[b * nd + c];
                }
                lhs[r] = (float)s;
            }
            double err2 = 0.0, t2 = 0.0, b2 = 0.0, m_frob2 = 0.0, qdd2 = 0.0;
            for (uint32_t r = 0u; r < nd; r++) {
                double df = (double)lhs[r] - (double)tau[b * nd + r];
                err2 += df * df;
                t2 += (double)tau[b * nd + r] * (double)tau[b * nd + r];
                b2 += (double)bias[b * nd + r] * (double)bias[b * nd + r];
                qdd2 += (double)qdd[b * nd + r] * (double)qdd[b * nd + r];
                for (uint32_t c = 0u; c < nd; c++) {
                    m_frob2 += (double)Mb[r * nd + c] * (double)Mb[r * nd + c];
                }
            }
            double id2_tau = sqrt(err2) / (sqrt(t2) + 1e-12);
            double id2_bwd = sqrt(err2) /
                             (sqrt(m_frob2) * sqrt(qdd2) + sqrt(b2) + sqrt(t2) + 1e-12);
            CHECK(id2_bwd < 1e-6 && (mi < 3 ? id2_tau < 1e-5 : id2_tau < 1e-3),
                  "M*ABA + bias == tau model %d b=%u rel_tau=%.3e rel_bwd=%.3e",
                  mi, b, id2_tau, id2_bwd);

            // Pure-double CRBA & ABA parity!
            double q_d[64], qd_d[64], tau_d[64], f_d[64*6], M_ref[64*64],
                qdd_ref[64];
            for (uint32_t d = 0u; d < nd; d++) {
                q_d[d] = q[b*nd+d]; qd_d[d] = qd[b*nd+d]; tau_d[d] = tau[b*nd+d];
            }
            for (uint32_t k = 0u; k < nl * 6u; k++) f_d[k] = fext[b*nl*6u+k];
            ref_crba_one_d(m, q_d, M_ref);
            CHECK(ref_aba_via_crba_rnea_d(m, q_d, qd_d, tau_d, f_d, qdd_ref) ==
                      1,
                  "double aba ref");
            CHECK(rel_l2_f32_d(Mb, M_ref, (size_t)nd * nd, NULL) < 1e-5,
                  "CRBA double parity model %d b=%u", mi, b);
            CHECK(rel_l2_f32_d(qdd + b * nd, qdd_ref, nd, NULL) < 1e-5,
                  "ABA double parity model %d b=%u", mi, b);
        }
        free(q); free(qd); free(tau); free(fext);
        free(M); free(qdd); free(tau_chk); free(zeros); free(bias);
    }
}

static void test_contact_invariants_and_conservation_cpu(void)
{
    // 1. Exact Signorini complementarity & Coulomb friction-cone proof on tilted plane.
    {
        bm_robotics_model m;
        build_quadruped_18(&m);
        const uint32_t nd = m.n_dof;
        bm_robotics_contact_params cp;
        memset(&cp, 0, sizeof cp);
        cp.batch = 4u;
        cp.n_steps = 1u;
        cp.pgs_iters = 80u;
        cp.n_spheres = 4u;
        const uint32_t foot_links[4] = {3u, 6u, 9u, 12u};
        const float mus[4] = {0.0f, 0.3f, 0.6f, 0.8f};
        for (uint32_t s = 0u; s < 4u; s++) {
            cp.spheres[s].link_idx = foot_links[s];
            cp.spheres[s].local_pos[2] = -0.22f;
            cp.spheres[s].radius = 0.04f;
            cp.spheres[s].mu = mus[s];
            cp.spheres[s].restitution = 0.0f;
        }
        cp.terrain = BM_ROBOTICS_TERRAIN_PLANE;
        double ang = 0.12;
        cp.plane_normal[0] = (float)sin(ang);
        cp.plane_normal[1] = 0.0f;
        cp.plane_normal[2] = (float)cos(ang);
        cp.plane_offset = 0.0f;
        cp.dt = 0.002f;
        cp.erp = 0.0f; // Pure velocity-level Signorini complementarity!
        cp.cfm = 0.0f;
        cp.contact_margin = 0.0f;
        cp.restitution_thresh = 0.1f;

        float q[4 * 18] = {0}, qd[4 * 18] = {0}, tau[4 * 18] = {0};
        float qo[4 * 18], qdo[4 * 18], lam[4 * 12];
        uint32_t act[4] = {0};
        for (uint32_t b = 0u; b < 4u; b++) {
            q[b * nd + 5u] = 0.40f + 0.01f * (float)b; // feet touch/penetrate z=0
            qd[b * nd + 3u] = 1.5f;   // lateral sliding velocity
            qd[b * nd + 4u] = -0.8f;
            qd[b * nd + 5u] = -2.0f;  // downward impact velocity
        }
        CHECK(bm_cpu_robotics_step_contact_f32(&m, q, qd, tau, NULL, qo, qdo,
                                               lam, act, &cp, NULL) == BM_OK,
              "cpu contact Signorini step");
        // Verify Signorini & Coulomb cone on every contact sphere!
        for (uint32_t b = 0u; b < 4u; b++) {
            CHECK(act[b] > 0u, "active contacts expected b=%u", b);
            // Compute link world poses at initial q to evaluate post-impulse normal velocity.
            bm_robotics_fk_jac_params fp = {1u, 0u, {0,0,0}, 1u, 0u};
            float pos_l[BM_ROBOTICS_MAX_LINKS * 3u];
            float rot_l[BM_ROBOTICS_MAX_LINKS * 9u];
            float vel_l[BM_ROBOTICS_MAX_LINKS * 6u];
            float jac_l[6u * 18u];
            CHECK(bm_cpu_robotics_fk_jac_f32(&m, q + b * nd, qdo + b * nd,
                                             pos_l, rot_l, vel_l, jac_l, &fp,
                                             NULL) == BM_OK,
                  "fk at post-impulse vel");
            for (uint32_t s = 0u; s < 4u; s++) {
                float ln = lam[b * 12u + s * 3u + 0u];
                float lt1 = lam[b * 12u + s * 3u + 1u];
                float lt2 = lam[b * 12u + s * 3u + 2u];
                CHECK(ln >= 0.0f, "lambda_n >= 0 b=%u s=%u ln=%g", b, s, ln);
                float tmag = hypotf(lt1, lt2);
                CHECK(tmag <= mus[s] * ln + 1e-4f,
                      "Coulomb cone ||lt|| <= mu*ln: %.6f vs %.6f", tmag,
                      mus[s] * ln);
                // Check post-impulse normal velocity v_n >= 0 and ln * v_n == 0!
                uint32_t li = cp.spheres[s].link_idx;
                double Rl[9], wb[3], ub[3], lp[3], pc[3], p_w[3], r_loc[3];
                for (int k = 0; k < 9; k++) Rl[k] = rot_l[li * 9u + k];
                for (int k = 0; k < 3; k++) {
                    wb[k] = vel_l[li * 6u + k];
                    ub[k] = vel_l[li * 6u + 3u + k];
                    lp[k] = cp.spheres[s].local_pos[k];
                    p_w[k] = pos_l[li * 3u + k];
                }
                d_m3_v(Rl, lp, r_loc);
                for (int k = 0; k < 3; k++) pc[k] = p_w[k] + r_loc[k];
                double phi = cp.plane_normal[0]*pc[0] + cp.plane_normal[1]*pc[1] +
                             cp.plane_normal[2]*pc[2] - cp.plane_offset -
                             cp.spheres[s].radius;
                if (phi <= 0.0) {
                    // Contact point offset in body frame = local_pos - radius * R^T * n
                    double n_w[3] = {cp.plane_normal[0], cp.plane_normal[1],
                                     cp.plane_normal[2]};
                    double n_b[3], off_b[3], wxo[3], v_b[3], v_w[3];
                    d_m3t_v(Rl, n_w, n_b);
                    for (int k = 0; k < 3; k++) off_b[k] = lp[k] - cp.spheres[s].radius * n_b[k];
                    d_cross3(wb, off_b, wxo);
                    for (int k = 0; k < 3; k++) v_b[k] = ub[k] + wxo[k];
                    d_m3_v(Rl, v_b, v_w);
                    double vn = n_w[0]*v_w[0] + n_w[1]*v_w[1] + n_w[2]*v_w[2];
                    CHECK(vn >= -1e-3, "Signorini non-penetration v_n >= 0: %.4e", vn);
                    CHECK(fabs((double)ln * vn) < 2e-3,
                          "Signorini complementarity |ln*vn|==0: %.4e",
                          fabs((double)ln * vn));
                }
            }
        }

        // Exact in-place test on step_contact.
        float qi[4 * 18], qdi[4 * 18];
        memcpy(qi, q, sizeof qi);
        memcpy(qdi, qd, sizeof qdi);
        CHECK(bm_cpu_robotics_step_contact_f32(&m, qi, qdi, tau, NULL, qi, qdi,
                                               NULL, NULL, &cp, NULL) == BM_OK,
              "cpu contact in-place");
        CHECK(rel_l2_f32_f32(qi, qo, 4u * nd) == 0.0 &&
                  rel_l2_f32_f32(qdi, qdo, 4u * nd) == 0.0,
              "cpu contact in-place bit-exact");
    }

    // 2. Zero-gravity conservation of energy, linear & angular momentum for free-floating body!
    {
        bm_robotics_model fb;
        build_free_body(&fb, 1);
        bm_robotics_contact_params cp;
        memset(&cp, 0, sizeof cp);
        cp.batch = 1u; cp.n_steps = 100u; cp.pgs_iters = 1u;
        cp.n_spheres = 0u;
        cp.terrain = BM_ROBOTICS_TERRAIN_PLANE;
        cp.plane_normal[2] = 1.0f;
        cp.dt = 1.0e-3f;
        float q0[6] = {0.2f, -0.3f, 0.4f, 1.0f, -2.0f, 0.5f};
        float qd0[6] = {1.1f, -0.7f, 0.9f, 0.6f, -0.4f, 0.8f};
        float tau0[6] = {0};
        float q1[6], qd1[6];
        CHECK(bm_cpu_robotics_step_contact_f32(&fb, q0, qd0, tau0, NULL, q1,
                                               qd1, NULL, NULL, &cp, NULL) ==
                  BM_OK,
              "zero-g free body rollout");
        // Compute initial & final kinetic energy E, world linear momentum P, world angular momentum L.
        double m = 3.5, I[3] = {0.5, 1.2, 2.0};
        double R0[9], R1[9];
        double r0[3] = {q0[0], q0[1], q0[2]}, r1[3] = {q1[0], q1[1], q1[2]};
        d_so3_exp(r0, R0); d_so3_exp(r1, R1);
        double w0[3] = {qd0[0], qd0[1], qd0[2]}, v0[3] = {qd0[3], qd0[4], qd0[5]};
        double w1[3] = {qd1[0], qd1[1], qd1[2]}, v1[3] = {qd1[3], qd1[4], qd1[5]};
        double E0 = 0.5*(I[0]*w0[0]*w0[0] + I[1]*w0[1]*w0[1] + I[2]*w0[2]*w0[2] +
                         m*(v0[0]*v0[0] + v0[1]*v0[1] + v0[2]*v0[2]));
        double E1 = 0.5*(I[0]*w1[0]*w1[0] + I[1]*w1[1]*w1[1] + I[2]*w1[2]*w1[2] +
                         m*(v1[0]*v1[0] + v1[1]*v1[1] + v1[2]*v1[2]));
        double Iw0[3] = {I[0]*w0[0], I[1]*w0[1], I[2]*w0[2]};
        double Iw1[3] = {I[0]*w1[0], I[1]*w1[1], I[2]*w1[2]};
        double L0[3], L1[3], P0[3], P1[3];
        d_m3_v(R0, Iw0, L0); d_m3_v(R1, Iw1, L1);
        d_m3_v(R0, v0, P0);  d_m3_v(R1, v1, P1);
        for (int k = 0; k < 3; k++) { P0[k] *= m; P1[k] *= m; }
        double dE = fabs(E1 - E0) / E0;
        double dL = sqrt((L1[0]-L0[0])*(L1[0]-L0[0]) + (L1[1]-L0[1])*(L1[1]-L0[1]) +
                         (L1[2]-L0[2])*(L1[2]-L0[2])) /
                    sqrt(L0[0]*L0[0] + L0[1]*L0[1] + L0[2]*L0[2]);
        double dP = sqrt((P1[0]-P0[0])*(P1[0]-P0[0]) + (P1[1]-P0[1])*(P1[1]-P0[1]) +
                         (P1[2]-P0[2])*(P1[2]-P0[2])) /
                    sqrt(P0[0]*P0[0] + P0[1]*P0[1] + P0[2]*P0[2]);
        CHECK(dE < 5e-4, "free-body energy drift %.3e", dE);
        CHECK(dL < 5e-4, "free-body angular momentum drift %.3e", dL);
        CHECK(dP < 5e-4, "free-body linear momentum drift %.3e", dP);
    }

    // 3. Heightfield terrain rollout check.
    {
        bm_robotics_model m;
        build_quadruped_18(&m);
        bm_robotics_contact_params cp;
        memset(&cp, 0, sizeof cp);
        cp.batch = 2u; cp.n_steps = 5u; cp.pgs_iters = 20u; cp.n_spheres = 4u;
        const uint32_t fl[4] = {3u, 6u, 9u, 12u};
        for (uint32_t s = 0u; s < 4u; s++) {
            cp.spheres[s].link_idx = fl[s];
            cp.spheres[s].local_pos[2] = -0.22f;
            cp.spheres[s].radius = 0.04f;
            cp.spheres[s].mu = 0.6f;
        }
        cp.terrain = BM_ROBOTICS_TERRAIN_HEIGHTFIELD;
        cp.hf_nx = 16u; cp.hf_ny = 16u;
        cp.hf_x0 = -2.0f; cp.hf_y0 = -2.0f; cp.hf_dx = 0.25f; cp.hf_dy = 0.25f;
        cp.dt = 0.002f; cp.erp = 0.2f; cp.cfm = 1e-6f;
        float hf[256];
        for (uint32_t y = 0u; y < 16u; y++)
            for (uint32_t x = 0u; x < 16u; x++)
                hf[y * 16u + x] = 0.03f * sinf(0.4f * (float)x) * cosf(0.4f * (float)y);
        float q[36] = {0}, qd[36] = {0}, tau[36] = {0}, qo[36], qdo[36];
        q[5] = 0.42f; q[18 + 5] = 0.40f;
        CHECK(bm_cpu_robotics_step_contact_f32(&m, q, qd, tau, hf, qo, qdo,
                                               NULL, NULL, &cp, NULL) == BM_OK,
              "heightfield rollout");
    }
}

static void test_ilqr_optimality_and_box_cpu(void)
{
    uint64_t seed = 0x124003ull;
    // 1. Exact unconstrained finite-horizon LQR optimality vs pure-double Riccati!
    {
        const uint32_t B = 4u, nx = 8u, nu = 3u, T = 25u;
        float *A = (float *)calloc((size_t)B * nx * nx, sizeof(float));
        float *Bm = (float *)calloc((size_t)B * nx * nu, sizeof(float));
        float *dv = (float *)calloc((size_t)B * nx, sizeof(float));
        float *Q = (float *)calloc(nx, sizeof(float));
        float *R = (float *)calloc(nu, sizeof(float));
        float *Qf = (float *)calloc(nx, sizeof(float));
        float *x0 = (float *)calloc((size_t)B * nx, sizeof(float));
        float *xref = (float *)calloc((size_t)B * (T + 1u) * nx, sizeof(float));
        float *ui = (float *)calloc((size_t)B * T * nu, sizeof(float));
        float *xo = (float *)calloc((size_t)B * (T + 1u) * nx, sizeof(float));
        float *uo = (float *)calloc((size_t)B * T * nu, sizeof(float));
        float *co = (float *)calloc(B, sizeof(float));
        for (uint32_t i = 0u; i < nx; i++) { Q[i] = 1.5f + 0.2f * i; Qf[i] = 4.0f + 0.3f * i; }
        for (uint32_t m = 0u; m < nu; m++) R[m] = 0.5f + 0.1f * m;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t i = 0u; i < nx; i++) {
                A[(b*nx+i)*nx+i] = 0.92f;
                for (uint32_t j = 0u; j < nx; j++) {
                    if (i != j) A[(b*nx+i)*nx+j] = (float)(0.05 * rng_sym(&seed));
                }
                for (uint32_t m = 0u; m < nu; m++) {
                    Bm[(b*nx+i)*nu+m] = (float)(0.25 * rng_sym(&seed));
                }
                dv[b*nx+i] = (float)(0.05 * rng_sym(&seed));
                x0[b*nx+i] = (float)(0.8 * rng_sym(&seed));
            }
            for (uint32_t k = 0u; k < (T + 1u) * nx; k++) {
                xref[b*(T+1u)*nx+k] = (float)(0.3 * rng_sym(&seed));
            }
            for (uint32_t k = 0u; k < T * nu; k++) {
                ui[b*T*nu+k] = (float)(0.2 * rng_sym(&seed));
            }
        }
        bm_robotics_ilqr_params ip = {B, nx, nu, T, 5u, BM_ROBOTICS_ILQR_DYN_LINEAR,
                                      0.0f, 0.0f, 0.0f, 0.0f, 1e6f, 1e-7f, 0u, 0u};
        bm_robotics_info info;
        CHECK(bm_cpu_robotics_ilqr_f32(A, Bm, dv, Q, R, Qf, x0, xref, ui, NULL,
                                       NULL, xo, uo, co, &ip, &info) == BM_OK,
              "cpu linear iLQR");

        for (uint32_t b = 0u; b < B; b++) {
            double Ad[64], Bd[24], dd[8], Qd[8], Rd[3], Qfd[8], x0d[8];
            double xrd[26*8], x_ref_o[26*8], u_ref_o[25*3], c_ref = 0.0;
            for (uint32_t k=0u;k<nx*nx;k++) Ad[k] = A[b*nx*nx+k];
            for (uint32_t k=0u;k<nx*nu;k++) Bd[k] = Bm[b*nx*nu+k];
            for (uint32_t k=0u;k<nx;k++) { dd[k]=dv[b*nx+k]; Qd[k]=Q[k]; Qfd[k]=Qf[k]; x0d[k]=x0[b*nx+k]; }
            for (uint32_t k=0u;k<nu;k++) Rd[k] = R[k];
            for (uint32_t k=0u;k<(T+1u)*nx;k++) xrd[k] = xref[b*(T+1u)*nx+k];
            ref_lqr_riccati_d(Ad, Bd, dd, Qd, Rd, Qfd, x0d, xrd, nx, nu, T,
                              x_ref_o, u_ref_o, &c_ref);
            double ur = rel_l2_f32_d(uo + b*T*nu, u_ref_o, T*nu, NULL);
            double xr = rel_l2_f32_d(xo + b*(T+1u)*nx, x_ref_o, (T+1u)*nx, NULL);
            double cr = fabs((double)co[b] - c_ref) / (fabs(c_ref) + 1e-12);
            CHECK(ur < 1e-5, "exact LQR u parity b=%u rel=%.3e", b, ur);
            CHECK(xr < 1e-5, "exact LQR x parity b=%u rel=%.3e", b, xr);
            CHECK(cr < 1e-5, "exact LQR cost parity b=%u rel=%.3e", b, cr);

            // Check Pontryagin / KKT optimality gradient grad_u == 0!
            double lam_t[8];
            for (uint32_t i=0u;i<nx;i++) {
                lam_t[i] = Qfd[i] * ((double)xo[(b*(T+1u)+T)*nx+i] - xrd[T*nx+i]);
            }
            double g2 = 0.0, u2 = 0.0;
            for (int tt = (int)T - 1; tt >= 0; tt--) {
                uint32_t t = (uint32_t)tt;
                for (uint32_t m=0u;m<nu;m++) {
                    double gm = Rd[m] * (double)uo[(b*T+t)*nu+m];
                    for (uint32_t i=0u;i<nx;i++) gm += Bd[i*nu+m] * lam_t[i];
                    g2 += gm*gm;
                    double um = (double)uo[(b*T+t)*nu+m];
                    u2 += um*um;
                }
                double lam_prev[8];
                for (uint32_t i=0u;i<nx;i++) {
                    double s = Qd[i] * ((double)xo[(b*(T+1u)+t)*nx+i] - xrd[t*nx+i]);
                    for (uint32_t j=0u;j<nx;j++) s += Ad[j*nx+i] * lam_t[j];
                    lam_prev[i] = s;
                }
                memcpy(lam_t, lam_prev, sizeof lam_t);
            }
            CHECK(sqrt(g2) / (sqrt(u2) + 1.0) < 1e-5,
                  "LQR KKT grad_u == 0 b=%u rel=%.3e", b,
                  sqrt(g2) / (sqrt(u2) + 1.0));
        }

        // 2. Nonlinear box-constrained iLQR: monotonic cost decrease + strict box feasibility!
        float umin[3] = {-0.35f, -0.35f, -0.35f};
        float umax[3] = {0.35f, 0.35f, 0.35f};
        bm_robotics_ilqr_params ip_nl = {B, nx, nu, T, 25u,
                                         BM_ROBOTICS_ILQR_DYN_NONLINEAR,
                                         0.18f, -0.08f, 1e-4f, 1e-6f, 1e6f,
                                         1e-6f, 0u, 0u};
        // Compute initial cost via 0-iter equivalent (or direct rollout).
        bm_robotics_ilqr_params ip_1 = ip_nl;
        ip_1.max_iters = 1u;
        float *co_init = (float *)calloc(B, sizeof(float));
        CHECK(bm_cpu_robotics_ilqr_f32(A, Bm, dv, Q, R, Qf, x0, xref, ui, umin,
                                       umax, xo, uo, co, &ip_nl, &info) == BM_OK,
              "cpu nonlinear box iLQR");
        for (uint32_t b = 0u; b < B; b++) {
            // Compute exact initial cost at clamped u_init.
            double xc[8], xn[8];
            for (uint32_t i=0u;i<nx;i++) xc[i] = x0[b*nx+i];
            double J0 = 0.0;
            for (uint32_t t=0u;t<T;t++) {
                double uc[3];
                for (uint32_t m=0u;m<nu;m++) {
                    double v = ui[(b*T+t)*nu+m];
                    if (v < umin[m]) v = umin[m];
                    if (v > umax[m]) v = umax[m];
                    uc[m] = v;
                    J0 += 0.5 * R[m] * v * v;
                }
                for (uint32_t i=0u;i<nx;i++) {
                    double e = xc[i] - xref[(b*(T+1u)+t)*nx+i];
                    J0 += 0.5 * Q[i] * e * e;
                    double s = dv[b*nx+i];
                    for (uint32_t j=0u;j<nx;j++) s += A[(b*nx+i)*nx+j] * xc[j];
                    for (uint32_t m=0u;m<nu;m++) s += Bm[(b*nx+i)*nu+m] * uc[m];
                    uint32_t p = (i + (nx >> 1)) % nx;
                    s += ip_nl.g_nl * sin(xc[p]) + ip_nl.c_nl * tanh(xc[i]);
                    xn[i] = s;
                }
                memcpy(xc, xn, nx * sizeof(double));
            }
            for (uint32_t i=0u;i<nx;i++) {
                double e = xc[i] - xref[(b*(T+1u)+T)*nx+i];
                J0 += 0.5 * Qf[i] * e * e;
            }
            CHECK((double)co[b] <= J0 + 1e-5, "iLQR J_final <= J_init: %.4f vs %.4f",
                  co[b], J0);
            CHECK((double)co[b] < 0.85 * J0, "iLQR substantial decrease: %.4f vs %.4f",
                  co[b], J0);
            for (uint32_t t=0u;t<T;t++) {
                for (uint32_t m=0u;m<nu;m++) {
                    float v = uo[(b*T+t)*nu+m];
                    CHECK(v >= umin[m] - 1e-6f && v <= umax[m] + 1e-6f,
                          "box feasible u=%.6f", v);
                }
            }
        }
        // In-place u_out == u_init test.
        float *u_ip = (float *)calloc((size_t)B * T * nu, sizeof(float));
        float *x_ip = (float *)calloc((size_t)B * (T + 1u) * nx, sizeof(float));
        memcpy(u_ip, ui, (size_t)B * T * nu * sizeof(float));
        CHECK(bm_cpu_robotics_ilqr_f32(A, Bm, dv, Q, R, Qf, x0, xref, u_ip, umin,
                                       umax, x_ip, u_ip, co_init, &ip_nl,
                                       NULL) == BM_OK,
              "cpu ilqr in-place");
        CHECK(rel_l2_f32_f32(u_ip, uo, (size_t)B * T * nu) == 0.0,
              "cpu ilqr in-place bit-exact");

        free(A); free(Bm); free(dv); free(Q); free(R); free(Qf);
        free(x0); free(xref); free(ui); free(xo); free(uo); free(co);
        free(co_init); free(u_ip); free(x_ip);
    }
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *p)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)p;
    bm_robotics_model m;
    build_quadruped_18(&m);
    const uint32_t B = 8u, nd = 18u, nl = m.n_links;
    float q[8 * 18] = {0}, qd[8 * 18] = {0}, tau[8 * 18] = {0},
          qdd[8 * 18] = {0}, M[8 * 18 * 18] = {0}, qo[8 * 18], qdo[8 * 18];
    float pos[8 * 14 * 3], rot[8 * 14 * 9], jac[8 * 6 * 18];
    for (uint32_t i = 0u; i < B * nd; i++) {
        q[i] = 0.1f * sinf((float)(i + a->tid * 7u));
        qd[i] = 0.2f * cosf((float)(i + a->tid * 5u));
        tau[i] = 0.5f * sinf((float)(i + a->tid * 3u));
    }
    bm_robotics_fk_jac_params fp = {B, nl - 1u, {0,0,0}, 2u, 0u};
    bm_robotics_aba_params ap = {B, 2u, 0u};
    bm_robotics_rnea_params rp = {B, 2u, 0u};
    bm_robotics_crba_params crp = {B, 2u, 0u};
    bm_robotics_contact_params cp;
    memset(&cp, 0, sizeof cp);
    cp.batch = B; cp.n_steps = 2u; cp.pgs_iters = 8u; cp.n_spheres = 2u;
    cp.spheres[0].link_idx = 3u; cp.spheres[0].radius = 0.04f; cp.spheres[0].mu = 0.5f;
    cp.spheres[1].link_idx = 6u; cp.spheres[1].radius = 0.04f; cp.spheres[1].mu = 0.5f;
    cp.terrain = BM_ROBOTICS_TERRAIN_PLANE; cp.plane_normal[2] = 1.0f;
    cp.dt = 0.002f; cp.threads = 2u;
    for (int r = 0; r < 4; r++) {
        if (bm_cpu_robotics_fk_jac_f32(&m, q, NULL, pos, rot, NULL, jac, &fp, NULL) != BM_OK) a->fails++;
        if (bm_cpu_robotics_aba_f32(&m, q, qd, tau, NULL, qdd, &ap, NULL) != BM_OK) a->fails++;
        if (bm_cpu_robotics_rnea_f32(&m, q, qd, qdd, NULL, qo, &rp, NULL) != BM_OK) a->fails++;
        if (bm_cpu_robotics_crba_f32(&m, q, M, &crp, NULL) != BM_OK) a->fails++;
        if (bm_cpu_robotics_step_contact_f32(&m, q, qd, tau, NULL, qo, qdo, NULL, NULL, &cp, NULL) != BM_OK) a->fails++;
    }
    return NULL;
}

static void test_cpu_concurrency_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i; args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan worker %u fails=%d", i, args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// HW Tests: Metal GPU Parity, Private Matrix, Extreme Hetero, _encode, & TSan
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 16u ? bytes : 16u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_priv(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 16u ? bytes : 16u)
                            options:MTLResourceStorageModePrivate];
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src, size_t soff,
                      id<MTLBuffer> dst, size_t doff, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:soff toBuffer:dst destinationOffset:doff size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static void fill_canary(id<MTLBuffer> buf)
{
    memset(buf.contents, 0xA5, buf.length);
}

static void check_canary(id<MTLBuffer> buf, size_t off, size_t doc_bytes,
                         const char *tag)
{
    const uint8_t *p = (const uint8_t *)buf.contents;
    size_t bad = 0u;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) bad++;
    }
    for (size_t i = off + doc_bytes; i < buf.length; i++) {
        if (p[i] != 0xA5u) bad++;
    }
    CHECK(bad == 0u, "canary %s off=%zu doc=%zu bad=%zu", tag, off, doc_bytes,
          bad);
}

static void test_gpu_parity_and_error_codes_hw(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_robotics *gpu = NULL;
    CHECK(bm_gpu_robotics_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_ROBOTICS_GPU, &gpu, msg, sizeof msg) ==
              BM_OK,
          "create GPU ctx: %s", msg);
    if (gpu == NULL) return;

    bm_robotics_model models[4];
    build_single_pendulum(&models[0]); // nl=1, nd=1
    build_quadruped_18(&models[1]);    // branching nl=14, nd=18 (sg32)
    build_humanoid_28(&models[2]);     // branching nl=23, nd=28 (sg32)
    build_serial_chain(&models[3], 40u); // nl=40, nd=40 (t1 fallback)

    const uint32_t batches[4] = {1u, 33u, 193u, 7u};
    uint64_t seed = 0x124100ull;

    for (int mi = 0; mi < 4; mi++) {
        const bm_robotics_model *m = &models[mi];
        const uint32_t B = batches[mi], nl = m->n_links, nd = m->n_dof;
        id<MTLBuffer> bq = mk_sh(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> bqd = mk_sh(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> btau = mk_sh(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> bfext = mk_sh(dev, (size_t)B * nl * 6u * 4u);
        id<MTLBuffer> bpos = mk_sh(dev, (size_t)B * nl * 3u * 4u);
        id<MTLBuffer> brot = mk_sh(dev, (size_t)B * nl * 9u * 4u);
        id<MTLBuffer> bvel = mk_sh(dev, (size_t)B * nl * 6u * 4u);
        id<MTLBuffer> bjac = mk_sh(dev, (size_t)B * 6u * nd * 4u);
        id<MTLBuffer> bM = mk_sh(dev, (size_t)B * nd * nd * 4u);
        id<MTLBuffer> bqdd = mk_sh(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> btau2 = mk_sh(dev, (size_t)B * nd * 4u);

        float *fq = (float *)bq.contents, *fqd = (float *)bqd.contents,
              *ftau = (float *)btau.contents, *ff = (float *)bfext.contents;
        for (size_t i = 0u; i < (size_t)B * nd; i++) {
            fq[i] = (float)(0.5 * rng_sym(&seed));
            fqd[i] = (float)(0.8 * rng_sym(&seed));
            ftau[i] = (float)(2.0 * rng_sym(&seed));
        }
        for (size_t i = 0u; i < (size_t)B * nl * 6u; i++) {
            ff[i] = (float)(0.3 * rng_sym(&seed));
        }

        bm_robotics_fk_jac_params fp = {B, nl - 1u, {0.05f, -0.02f, 0.08f}, 0u, 0u};
        bm_robotics_crba_params crp = {B, 0u, 0u};
        bm_robotics_aba_params ap = {B, 0u, 0u};
        bm_robotics_rnea_params rp = {B, 0u, 0u};
        bm_robotics_info info;

        CHECK(bm_gpu_robotics_fk_jac_f32(gpu, m, (__bridge void *)bq,
                                         (__bridge void *)bqd,
                                         (__bridge void *)bpos,
                                         (__bridge void *)brot,
                                         (__bridge void *)bvel,
                                         (__bridge void *)bjac, &fp, &info) ==
                  BM_OK,
              "gpu fk_jac mi=%d", mi);
        CHECK(bm_gpu_robotics_crba_f32(gpu, m, (__bridge void *)bq,
                                       (__bridge void *)bM, &crp, &info) ==
                  BM_OK,
              "gpu crba mi=%d", mi);
        CHECK(bm_gpu_robotics_aba_f32(gpu, m, (__bridge void *)bq,
                                      (__bridge void *)bqd,
                                      (__bridge void *)btau,
                                      (__bridge void *)bfext,
                                      (__bridge void *)bqdd, &ap, &info) ==
                  BM_OK,
              "gpu aba mi=%d", mi);
        CHECK(bm_gpu_robotics_rnea_f32(gpu, m, (__bridge void *)bq,
                                       (__bridge void *)bqd,
                                       (__bridge void *)bqdd,
                                       (__bridge void *)bfext,
                                       (__bridge void *)btau2, &rp, &info) ==
                  BM_OK,
              "gpu rnea(aba) mi=%d", mi);

        // Compare GPU against CPU across 100% of elements.
        float *cpos = (float *)calloc((size_t)B * nl * 3u, 4u);
        float *crot = (float *)calloc((size_t)B * nl * 9u, 4u);
        float *cvel = (float *)calloc((size_t)B * nl * 6u, 4u);
        float *cjac = (float *)calloc((size_t)B * 6u * nd, 4u);
        float *cM = (float *)calloc((size_t)B * nd * nd, 4u);
        float *cqdd = (float *)calloc((size_t)B * nd, 4u);
        CHECK(bm_cpu_robotics_fk_jac_f32(m, fq, fqd, cpos, crot, cvel, cjac, &fp, NULL) == BM_OK, "cpu fk");
        CHECK(bm_cpu_robotics_crba_f32(m, fq, cM, &crp, NULL) == BM_OK, "cpu crba");
        CHECK(bm_cpu_robotics_aba_f32(m, fq, fqd, ftau, ff, cqdd, &ap, NULL) == BM_OK, "cpu aba");

        CHECK(rel_l2_f32_f32((float *)bpos.contents, cpos, (size_t)B * nl * 3u) < 1e-5, "gpu/cpu pos mi=%d", mi);
        CHECK(rel_l2_f32_f32((float *)bjac.contents, cjac, (size_t)B * 6u * nd) < 1e-5, "gpu/cpu jac mi=%d", mi);
        CHECK(rel_l2_f32_f32((float *)bM.contents, cM, (size_t)B * nd * nd) < 1e-5, "gpu/cpu crba mi=%d", mi);
        CHECK(rel_l2_f32_f32((float *)bqdd.contents, cqdd, (size_t)B * nd) < 1e-5, "gpu/cpu aba mi=%d", mi);
        CHECK(rel_l2_f32_f32((float *)btau2.contents, ftau, (size_t)B * nd) < 1e-5, "gpu RNEA(ABA)==tau mi=%d", mi);

        free(cpos); free(crot); free(cvel); free(cjac); free(cM); free(cqdd);
    }

    // Contact GPU parity: sg32 (plane B=1, heightfield B=15), gen (10 spheres > 8), and AoSoA-32 t1 (B=97 >= 64)!
    for (int mode = 0; mode < 4; mode++) {
        bm_robotics_model m;
        build_quadruped_18(&m);
        const uint32_t B = (mode == 0) ? 1u : (mode == 3 ? 97u : 15u);
        const uint32_t nd = m.n_dof;
        bm_robotics_contact_params cp;
        memset(&cp, 0, sizeof cp);
        cp.batch = B; cp.n_steps = 6u; cp.pgs_iters = 20u;
        cp.n_spheres = (mode == 2) ? 10u : 4u; // mode 2 forces contact_gen (> 8 spheres)!
        const uint32_t fl[4] = {3u, 6u, 9u, 12u};
        for (uint32_t s = 0u; s < cp.n_spheres; s++) {
            cp.spheres[s].link_idx = fl[s % 4u];
            cp.spheres[s].local_pos[2] = -0.22f + 0.01f * (float)(s / 4u);
            cp.spheres[s].radius = 0.04f;
            cp.spheres[s].mu = 0.5f;
            cp.spheres[s].restitution = 0.1f;
        }
        id<MTLBuffer> bhf = nil;
        if (mode == 1) {
            cp.terrain = BM_ROBOTICS_TERRAIN_HEIGHTFIELD;
            cp.hf_nx = 16u; cp.hf_ny = 16u;
            cp.hf_x0 = -2.0f; cp.hf_y0 = -2.0f; cp.hf_dx = 0.25f; cp.hf_dy = 0.25f;
            bhf = mk_sh(dev, 256u * 4u);
            float *hf = (float *)bhf.contents;
            for (uint32_t y = 0u; y < 16u; y++)
                for (uint32_t x = 0u; x < 16u; x++)
                    hf[y * 16u + x] = 0.02f * sinf(0.3f * (float)x) + 0.01f * cosf(0.3f * (float)y);
        } else {
            cp.terrain = BM_ROBOTICS_TERRAIN_PLANE;
            cp.plane_normal[2] = 1.0f;
        }
        cp.dt = 0.002f; cp.erp = 0.15f; cp.cfm = 1e-6f;
        id<MTLBuffer> bq = mk_sh(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> bqd = mk_sh(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> btau = mk_sh(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> bqo = mk_sh(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> bqdo = mk_sh(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> blam = mk_sh(dev, (size_t)B * cp.n_spheres * 3u * 4u);
        id<MTLBuffer> bact = mk_sh(dev, (size_t)B * 4u);
        memset(bq.contents, 0, (size_t)B * nd * 4u);
        memset(bqd.contents, 0, (size_t)B * nd * 4u);
        memset(btau.contents, 0, (size_t)B * nd * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            ((float *)bq.contents)[b * nd + 5u] = 0.41f + 0.005f * (float)b;
            ((float *)bqd.contents)[b * nd + 3u] = 0.5f;
            ((float *)bqd.contents)[b * nd + 5u] = -0.8f;
        }
        bm_robotics_info info;
        CHECK(bm_gpu_robotics_step_contact_f32(
                  gpu, &m, (__bridge void *)bq, (__bridge void *)bqd,
                  (__bridge void *)btau, (__bridge void *)bhf,
                  (__bridge void *)bqo, (__bridge void *)bqdo,
                  (__bridge void *)blam, (__bridge void *)bact, &cp, &info) ==
                  BM_OK,
              "gpu step_contact mode=%d", mode);
        float *cqo = (float *)calloc((size_t)B * nd, 4u);
        float *cqdo = (float *)calloc((size_t)B * nd, 4u);
        float *clam = (float *)calloc((size_t)B * cp.n_spheres * 3u, 4u);
        uint32_t *cact = (uint32_t *)calloc(B, 4u);
        CHECK(bm_cpu_robotics_step_contact_f32(
                  &m, (float *)bq.contents, (float *)bqd.contents,
                  (float *)btau.contents,
                  bhf != nil ? (float *)bhf.contents : NULL, cqo, cqdo, clam,
                  cact, &cp, NULL) == BM_OK,
              "cpu step_contact mode=%d", mode);
        CHECK(rel_l2_f32_f32((float *)bqo.contents, cqo, (size_t)B * nd) < 1e-4,
              "gpu/cpu contact q mode=%d rel=%.3e", mode,
              rel_l2_f32_f32((float *)bqo.contents, cqo, (size_t)B * nd));
        CHECK(rel_l2_f32_f32((float *)bqdo.contents, cqdo, (size_t)B * nd) < 1e-4,
              "gpu/cpu contact qd mode=%d rel=%.3e", mode,
              rel_l2_f32_f32((float *)bqdo.contents, cqdo, (size_t)B * nd));
        free(cqo); free(cqdo); free(clam); free(cact);
    }

    // iLQR GPU parity: nx=1,nu=1 (B=1), sgm16 (12x4), sgm24 (20x6), and full (28x12)!
    const uint32_t ilqr_cfg[4][4] = {
        {1u, 1u, 1u, 8u},
        {11u, 12u, 4u, 20u},
        {7u, 20u, 6u, 16u},
        {5u, 28u, 12u, 16u},
    };
    for (int ci = 0; ci < 4; ci++) {
        const uint32_t B = ilqr_cfg[ci][0], nx = ilqr_cfg[ci][1],
                       nu = ilqr_cfg[ci][2], T = ilqr_cfg[ci][3];
        id<MTLBuffer> bA = mk_sh(dev, (size_t)B * nx * nx * 4u);
        id<MTLBuffer> bB = mk_sh(dev, (size_t)B * nx * nu * 4u);
        id<MTLBuffer> bD = mk_sh(dev, (size_t)B * nx * 4u);
        id<MTLBuffer> bQ = mk_sh(dev, nx * 4u);
        id<MTLBuffer> bR = mk_sh(dev, nu * 4u);
        id<MTLBuffer> bQf = mk_sh(dev, nx * 4u);
        id<MTLBuffer> bx0 = mk_sh(dev, (size_t)B * nx * 4u);
        id<MTLBuffer> bxr = mk_sh(dev, (size_t)B * (T + 1u) * nx * 4u);
        id<MTLBuffer> bui = mk_sh(dev, (size_t)B * T * nu * 4u);
        id<MTLBuffer> bumin = mk_sh(dev, nu * 4u);
        id<MTLBuffer> bumax = mk_sh(dev, nu * 4u);
        id<MTLBuffer> bxo = mk_sh(dev, (size_t)B * (T + 1u) * nx * 4u);
        id<MTLBuffer> buo = mk_sh(dev, (size_t)B * T * nu * 4u);
        id<MTLBuffer> bco = mk_sh(dev, B * 4u);
        float *fA = (float *)bA.contents, *fB = (float *)bB.contents,
              *fD = (float *)bD.contents, *fQ = (float *)bQ.contents,
              *fR = (float *)bR.contents, *fQf = (float *)bQf.contents,
              *fx0 = (float *)bx0.contents, *fxr = (float *)bxr.contents,
              *fui = (float *)bui.contents, *flo = (float *)bumin.contents,
              *fhi = (float *)bumax.contents;
        for (uint32_t i = 0u; i < nx; i++) { fQ[i] = 1.5f; fQf[i] = 3.0f; }
        for (uint32_t m = 0u; m < nu; m++) { fR[m] = 0.6f; flo[m] = -0.6f; fhi[m] = 0.6f; }
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t i = 0u; i < nx; i++) {
                for (uint32_t j = 0u; j < nx; j++) {
                    fA[(b*nx+i)*nx+j] = (i == j) ? 0.90f : (float)(0.02 * rng_sym(&seed));
                }
                for (uint32_t m = 0u; m < nu; m++) {
                    fB[(b*nx+i)*nu+m] = (float)(0.18 * rng_sym(&seed));
                }
                fD[b*nx+i] = (float)(0.03 * rng_sym(&seed));
                fx0[b*nx+i] = (float)(0.5 * rng_sym(&seed));
            }
            for (uint32_t k = 0u; k < (T + 1u) * nx; k++) fxr[b*(T+1u)*nx+k] = (float)(0.15 * rng_sym(&seed));
            for (uint32_t k = 0u; k < T * nu; k++) fui[b*T*nu+k] = (float)(0.1 * rng_sym(&seed));
        }
        bm_robotics_ilqr_params ip = {B, nx, nu, T, 15u,
                                      BM_ROBOTICS_ILQR_DYN_NONLINEAR,
                                      0.12f, -0.05f, 1e-4f, 1e-6f, 1e6f, 1e-6f,
                                      0u, 0u};
        bm_robotics_info info;
        CHECK(bm_gpu_robotics_ilqr_f32(
                  gpu, (__bridge void *)bA, (__bridge void *)bB,
                  (__bridge void *)bD, (__bridge void *)bQ, (__bridge void *)bR,
                  (__bridge void *)bQf, (__bridge void *)bx0,
                  (__bridge void *)bxr, (__bridge void *)bui,
                  (__bridge void *)bumin, (__bridge void *)bumax,
                  (__bridge void *)bxo, (__bridge void *)buo,
                  (__bridge void *)bco, &ip, &info) == BM_OK,
              "gpu ilqr ci=%d", ci);
        float *cxo = (float *)calloc((size_t)B * (T + 1u) * nx, 4u);
        float *cuo = (float *)calloc((size_t)B * T * nu, 4u);
        float *cco = (float *)calloc(B, 4u);
        CHECK(bm_cpu_robotics_ilqr_f32(fA, fB, fD, fQ, fR, fQf, fx0, fxr, fui,
                                       flo, fhi, cxo, cuo, cco, &ip, NULL) ==
                  BM_OK,
              "cpu ilqr ci=%d", ci);
        CHECK(rel_l2_f32_f32((float *)buo.contents, cuo, (size_t)B * T * nu) < 1e-4,
              "gpu/cpu ilqr u ci=%d rel=%.3e", ci,
              rel_l2_f32_f32((float *)buo.contents, cuo, (size_t)B * T * nu));
        CHECK(rel_l2_f32_f32((float *)bco.contents, cco, B) < 1e-4,
              "gpu/cpu ilqr cost ci=%d rel=%.3e", ci,
              rel_l2_f32_f32((float *)bco.contents, cco, B));
        free(cxo); free(cuo); free(cco);
    }

    // Distinct summary_out[3] error codes on GPU: NaN alongside finite -> BM_ERR_NONFINITE,
    // extreme float -> BM_ERR_RANGE!
    {
        bm_robotics_model m;
        build_quadruped_18(&m);
        id<MTLBuffer> bq = mk_sh(dev, 4u * 18u * 4u);
        id<MTLBuffer> bqd = mk_sh(dev, 4u * 18u * 4u);
        id<MTLBuffer> btau = mk_sh(dev, 4u * 18u * 4u);
        id<MTLBuffer> bqdd = mk_sh(dev, 4u * 18u * 4u);
        memset(bq.contents, 0, 4u * 18u * 4u);
        memset(bqd.contents, 0, 4u * 18u * 4u);
        memset(btau.contents, 0, 4u * 18u * 4u);
        ((float *)bq.contents)[0] = 0.25f; // finite companion
        ((float *)bq.contents)[18] = NAN;  // NaN in env 1
        bm_robotics_aba_params ap = {4u, 0u, 0u};
        CHECK(bm_gpu_robotics_aba_f32(gpu, &m, (__bridge void *)bq,
                                      (__bridge void *)bqd,
                                      (__bridge void *)btau, NULL,
                                      (__bridge void *)bqdd, &ap, NULL) ==
                  BM_ERR_NONFINITE,
              "GPU NaN alongside finite -> BM_ERR_NONFINITE");
        ((float *)bq.contents)[18] = 1.0e20f;
        CHECK(bm_gpu_robotics_aba_f32(gpu, &m, (__bridge void *)bq,
                                      (__bridge void *)bqd,
                                      (__bridge void *)btau, NULL,
                                      (__bridge void *)bqdd, &ap, NULL) ==
                  BM_ERR_RANGE,
              "GPU extreme state -> BM_ERR_RANGE");
    }

    bm_gpu_robotics_free(gpu);
}

static void test_private_buffer_matrix_hw(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_robotics *c_cpu = NULL, *c_het = NULL, *c_gpu = NULL, *c_auto = NULL;
    CHECK(bm_gpu_robotics_create((__bridge void *)dev, (__bridge void *)q, BM_ROBOTICS_CPU, &c_cpu, msg, sizeof msg) == BM_OK, "cpu ctx");
    CHECK(bm_gpu_robotics_create((__bridge void *)dev, (__bridge void *)q, BM_ROBOTICS_HETERO, &c_het, msg, sizeof msg) == BM_OK, "het ctx");
    CHECK(bm_gpu_robotics_create((__bridge void *)dev, (__bridge void *)q, BM_ROBOTICS_GPU, &c_gpu, msg, sizeof msg) == BM_OK, "gpu ctx");
    CHECK(bm_gpu_robotics_create((__bridge void *)dev, (__bridge void *)q, BM_ROBOTICS_AUTO, &c_auto, msg, sizeof msg) == BM_OK, "auto ctx");

    bm_robotics_model m;
    build_quadruped_18(&m);
    const uint32_t nl = m.n_links, nd = m.n_dof;

    // Test minimal B = 1 (and B = 33) with ALL buffers MTLStorageModePrivate under GPU & AUTO!
    const uint32_t test_bs[2] = {1u, 33u};
    for (int bi = 0; bi < 2; bi++) {
        const uint32_t B = test_bs[bi];
        id<MTLBuffer> sq = mk_sh(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> sqd = mk_sh(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> stau = mk_sh(dev, (size_t)B * nd * 4u);
        for (size_t i = 0u; i < (size_t)B * nd; i++) {
            ((float *)sq.contents)[i] = 0.1f * sinf((float)i);
            ((float *)sqd.contents)[i] = 0.2f * cosf((float)i);
            ((float *)stau.contents)[i] = 5.0f * sinf((float)(i + 1u));
        }
        id<MTLBuffer> pq = mk_priv(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> pqd = mk_priv(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> ptau = mk_priv(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> pqdd = mk_priv(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> pM = mk_priv(dev, (size_t)B * nd * nd * 4u);
        id<MTLBuffer> ppos = mk_priv(dev, (size_t)B * nl * 3u * 4u);
        id<MTLBuffer> prot = mk_priv(dev, (size_t)B * nl * 9u * 4u);
        id<MTLBuffer> pjac = mk_priv(dev, (size_t)B * 6u * nd * 4u);
        id<MTLBuffer> pqo = mk_priv(dev, (size_t)B * nd * 4u);
        id<MTLBuffer> pqdo = mk_priv(dev, (size_t)B * nd * 4u);
        blit_copy(q, sq, 0u, pq, 0u, (size_t)B * nd * 4u);
        blit_copy(q, sqd, 0u, pqd, 0u, (size_t)B * nd * 4u);
        blit_copy(q, stau, 0u, ptau, 0u, (size_t)B * nd * 4u);

        bm_robotics_fk_jac_params fp = {B, nl - 1u, {0,0,0}, 0u, 0u};
        bm_robotics_aba_params ap = {B, 0u, 0u};
        bm_robotics_rnea_params rp = {B, 0u, 0u};
        bm_robotics_crba_params crp = {B, 0u, 0u};
        bm_robotics_contact_params cp;
        memset(&cp, 0, sizeof cp);
        cp.batch = B; cp.n_steps = 2u; cp.pgs_iters = 8u; cp.n_spheres = 2u;
        cp.spheres[0].link_idx = 3u; cp.spheres[0].radius = 0.04f; cp.spheres[0].mu = 0.5f;
        cp.spheres[1].link_idx = 6u; cp.spheres[1].radius = 0.04f; cp.spheres[1].mu = 0.5f;
        cp.terrain = BM_ROBOTICS_TERRAIN_PLANE; cp.plane_normal[2] = 1.0f; cp.dt = 0.002f;

        // GPU and AUTO must BOTH succeed cleanly on ALL-Private buffers (even B = 1!).
        bm_gpu_robotics *ok_ctxs[2] = {c_gpu, c_auto};
        for (int ci = 0; ci < 2; ci++) {
            CHECK(bm_gpu_robotics_fk_jac_f32(ok_ctxs[ci], &m, (__bridge void *)pq, NULL,
                                             (__bridge void *)ppos, (__bridge void *)prot, NULL,
                                             (__bridge void *)pjac, &fp, NULL) == BM_OK,
                  "priv fk_jac B=%u ci=%d", B, ci);
            CHECK(bm_gpu_robotics_crba_f32(ok_ctxs[ci], &m, (__bridge void *)pq,
                                           (__bridge void *)pM, &crp, NULL) == BM_OK,
                  "priv crba B=%u ci=%d", B, ci);
            CHECK(bm_gpu_robotics_aba_f32(ok_ctxs[ci], &m, (__bridge void *)pq,
                                          (__bridge void *)pqd, (__bridge void *)ptau, NULL,
                                          (__bridge void *)pqdd, &ap, NULL) == BM_OK,
                  "priv aba B=%u ci=%d", B, ci);
            CHECK(bm_gpu_robotics_rnea_f32(ok_ctxs[ci], &m, (__bridge void *)pq,
                                           (__bridge void *)pqd, (__bridge void *)pqdd, NULL,
                                           (__bridge void *)pqo, &rp, NULL) == BM_OK,
                  "priv rnea B=%u ci=%d", B, ci);
            CHECK(bm_gpu_robotics_step_contact_f32(
                      ok_ctxs[ci], &m, (__bridge void *)pq, (__bridge void *)pqd,
                      (__bridge void *)ptau, NULL, (__bridge void *)pqo,
                      (__bridge void *)pqdo, NULL, NULL, &cp, NULL) == BM_OK,
                  "priv contact B=%u ci=%d", B, ci);
        }
        // Verify private RNEA(ABA(tau)) == tau!
        id<MTLBuffer> back = mk_sh(dev, (size_t)B * nd * 4u);
        blit_copy(q, pqo, 0u, back, 0u, (size_t)B * nd * 4u);
        // Re-run ABA->RNEA into pqo cleanly to check readback parity.
        CHECK(bm_gpu_robotics_aba_f32(c_auto, &m, (__bridge void *)pq, (__bridge void *)pqd,
                                      (__bridge void *)ptau, NULL, (__bridge void *)pqdd, &ap, NULL) == BM_OK, "priv auto aba");
        CHECK(bm_gpu_robotics_rnea_f32(c_auto, &m, (__bridge void *)pq, (__bridge void *)pqd,
                                       (__bridge void *)pqdd, NULL, (__bridge void *)pqo, &rp, NULL) == BM_OK, "priv auto rnea");
        blit_copy(q, pqo, 0u, back, 0u, (size_t)B * nd * 4u);
        double r_priv = rel_l2_f32_f32((float *)back.contents, (float *)stau.contents, (size_t)B * nd);
        CHECK(r_priv < 1e-5,
              "priv AUTO RNEA(ABA)==tau B=%u rel=%.3e got[0..2]=%.6f,%.6f,%.6f exp=%.6f,%.6f,%.6f",
              B, r_priv, ((float *)back.contents)[0], ((float *)back.contents)[1], ((float *)back.contents)[2],
              ((float *)stau.contents)[0], ((float *)stau.contents)[1], ((float *)stau.contents)[2]);
    }

    // Full per-slot rejection matrix under CPU and HETERO!
    {
        const uint32_t B = 8u;
        id<MTLBuffer> sh[6], pr[6];
        for (int i = 0; i < 6; i++) {
            sh[i] = mk_sh(dev, 65536u);
            pr[i] = mk_priv(dev, 65536u);
            memset(sh[i].contents, 0, 65536u);
        }
        bm_robotics_aba_params ap = {B, 0u, 0u};
        bm_robotics_crba_params crp = {B, 0u, 0u};
        bm_robotics_fk_jac_params fp = {B, nl - 1u, {0,0,0}, 0u, 0u};
        bm_gpu_robotics *rej_ctxs[2] = {c_cpu, c_het};
        for (int ci = 0; ci < 2; ci++) {
            // Every active slot of ABA (q, qd, tau, fext, qdd)
            for (int slot = 0; slot < 5; slot++) {
                void *args[5] = {(__bridge void *)sh[0], (__bridge void *)sh[1],
                                 (__bridge void *)sh[2], (__bridge void *)sh[3],
                                 (__bridge void *)sh[4]};
                args[slot] = (__bridge void *)pr[slot];
                CHECK(bm_gpu_robotics_aba_f32(rej_ctxs[ci], &m, args[0], args[1],
                                              args[2], args[3], args[4], &ap,
                                              NULL) == BM_ERR_ARG,
                      "reject priv ABA slot=%d ci=%d", slot, ci);
            }
            // Every active slot of CRBA (q, m_out)
            CHECK(bm_gpu_robotics_crba_f32(rej_ctxs[ci], &m, (__bridge void *)pr[0],
                                           (__bridge void *)sh[1], &crp, NULL) == BM_ERR_ARG,
                  "reject priv CRBA slot=0 ci=%d", ci);
            CHECK(bm_gpu_robotics_crba_f32(rej_ctxs[ci], &m, (__bridge void *)sh[0],
                                           (__bridge void *)pr[1], &crp, NULL) == BM_ERR_ARG,
                  "reject priv CRBA slot=1 ci=%d", ci);
            // Every active slot of FK_JAC (q, qd, pos, rot, vel, jac)
            for (int slot = 0; slot < 6; slot++) {
                void *args[6] = {(__bridge void *)sh[0], (__bridge void *)sh[1],
                                 (__bridge void *)sh[2], (__bridge void *)sh[3],
                                 (__bridge void *)sh[4], (__bridge void *)sh[5]};
                args[slot] = (__bridge void *)pr[slot];
                CHECK(bm_gpu_robotics_fk_jac_f32(rej_ctxs[ci], &m, args[0], args[1],
                                                 args[2], args[3], args[4], args[5],
                                                 &fp, NULL) == BM_ERR_ARG,
                      "reject priv FK slot=%d ci=%d", slot, ci);
            }
        }
        // iLQR ALL-Private at B = 1 under GPU & AUTO + single-slot rejection under CPU/HETERO.
        bm_robotics_ilqr_params ip = {1u, 4u, 2u, 6u, 5u, BM_ROBOTICS_ILQR_DYN_LINEAR,
                                      0, 0, 1e-4f, 1e-6f, 1e6f, 1e-6f, 0u, 0u};
        id<MTLBuffer> sA = mk_sh(dev, 64u), sB = mk_sh(dev, 32u), sQ = mk_sh(dev, 16u),
                      sR = mk_sh(dev, 8u), sx0 = mk_sh(dev, 16u), sui = mk_sh(dev, 48u);
        memset(sA.contents, 0, 64u); memset(sB.contents, 0, 32u);
        memset(sx0.contents, 0, 16u); memset(sui.contents, 0, 48u);
        for (int i = 0; i < 4; i++) { ((float *)sA.contents)[i*4+i] = 0.9f; ((float *)sQ.contents)[i] = 1.0f; ((float *)sx0.contents)[i] = 0.5f; }
        for (int m_i = 0; m_i < 2; m_i++) { ((float *)sR.contents)[m_i] = 0.5f; ((float *)sB.contents)[m_i*2+m_i] = 0.3f; }
        id<MTLBuffer> pA = mk_priv(dev, 64u), pB = mk_priv(dev, 32u), pQ = mk_priv(dev, 16u),
                      pR = mk_priv(dev, 8u), px0 = mk_priv(dev, 16u), pui = mk_priv(dev, 48u),
                      pxo = mk_priv(dev, 112u), puo = mk_priv(dev, 48u), pco = mk_priv(dev, 16u);
        blit_copy(q, sA, 0u, pA, 0u, 64u); blit_copy(q, sB, 0u, pB, 0u, 32u);
        blit_copy(q, sQ, 0u, pQ, 0u, 16u); blit_copy(q, sR, 0u, pR, 0u, 8u);
        blit_copy(q, sx0, 0u, px0, 0u, 16u); blit_copy(q, sui, 0u, pui, 0u, 48u);
        CHECK(bm_gpu_robotics_ilqr_f32(c_auto, (__bridge void *)pA, (__bridge void *)pB, NULL,
                                       (__bridge void *)pQ, (__bridge void *)pR, (__bridge void *)pQ,
                                       (__bridge void *)px0, NULL, (__bridge void *)pui, NULL, NULL,
                                       (__bridge void *)pxo, (__bridge void *)puo, (__bridge void *)pco,
                                       &ip, NULL) == BM_OK,
              "priv AUTO iLQR B=1");
        CHECK(bm_gpu_robotics_ilqr_f32(c_het, (__bridge void *)pA, (__bridge void *)sB, NULL,
                                       (__bridge void *)sQ, (__bridge void *)sR, (__bridge void *)sQ,
                                       (__bridge void *)sx0, NULL, (__bridge void *)sui, NULL, NULL,
                                       (__bridge void *)sh[0], (__bridge void *)sh[1], NULL,
                                       &ip, NULL) == BM_ERR_ARG,
              "reject priv HETERO iLQR");
    }

    bm_gpu_robotics_free(c_cpu);
    bm_gpu_robotics_free(c_het);
    bm_gpu_robotics_free(c_gpu);
    bm_gpu_robotics_free(c_auto);
}

static void test_hetero_extreme_splits_and_recal_hw(id<MTLDevice> dev,
                                                    id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_robotics *het = NULL;
    CHECK(bm_gpu_robotics_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_ROBOTICS_HETERO, &het, msg, sizeof msg) ==
              BM_OK,
          "create HETERO ctx");
    if (het == NULL) return;

    bm_robotics_model m;
    build_quadruped_18(&m);
    const uint32_t nd = m.n_dof;
    uint64_t seed = 0x124200ull;

    // Shape-key recalibration sequence: odd/prime batch sizes 257 -> 513 -> 129,
    // plus extreme 0.01f and 0.99f splits!
    const uint32_t bs[3] = {257u, 513u, 129u};
    const float splits[3] = {0.0f, 0.01f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_robotics_set_split(het, splits[si]) == BM_OK, "set_split");
        for (int bi = 0; bi < 3; bi++) {
            const uint32_t B = bs[bi];
            id<MTLBuffer> bq = mk_sh(dev, (size_t)B * nd * 4u);
            id<MTLBuffer> bqd = mk_sh(dev, (size_t)B * nd * 4u);
            id<MTLBuffer> btau = mk_sh(dev, (size_t)B * nd * 4u);
            id<MTLBuffer> bqdd = mk_sh(dev, (size_t)B * nd * 4u);
            id<MTLBuffer> btau_o = mk_sh(dev, (size_t)B * nd * 4u);
            id<MTLBuffer> bM = mk_sh(dev, (size_t)B * nd * nd * 4u);
            for (size_t i = 0u; i < (size_t)B * nd; i++) {
                ((float *)bq.contents)[i] = (float)(0.5 * rng_sym(&seed));
                ((float *)bqd.contents)[i] = (float)(0.8 * rng_sym(&seed));
                ((float *)btau.contents)[i] = (float)(2.0 * rng_sym(&seed));
            }
            bm_robotics_aba_params ap = {B, 0u, 0u};
            bm_robotics_rnea_params rp = {B, 0u, 0u};
            bm_robotics_crba_params crp = {B, 0u, 0u};
            bm_robotics_info info;
            CHECK(bm_gpu_robotics_aba_f32(het, &m, (__bridge void *)bq,
                                          (__bridge void *)bqd,
                                          (__bridge void *)btau, NULL,
                                          (__bridge void *)bqdd, &ap, &info) ==
                      BM_OK,
                  "hetero aba split=%.2f B=%u", splits[si], B);
            CHECK(bm_gpu_robotics_rnea_f32(het, &m, (__bridge void *)bq,
                                           (__bridge void *)bqd,
                                           (__bridge void *)bqdd, NULL,
                                           (__bridge void *)btau_o, &rp,
                                           &info) == BM_OK,
                  "hetero rnea split=%.2f B=%u", splits[si], B);
            CHECK(bm_gpu_robotics_crba_f32(het, &m, (__bridge void *)bq,
                                           (__bridge void *)bM, &crp, &info) ==
                      BM_OK,
                  "hetero crba split=%.2f B=%u", splits[si], B);

            CHECK(rel_l2_f32_f32((float *)btau_o.contents,
                                 (float *)btau.contents, (size_t)B * nd) < 1e-5,
                  "hetero RNEA(ABA)==tau split=%.2f B=%u", splits[si], B);
            float *cM = (float *)calloc((size_t)B * nd * nd, 4u);
            CHECK(bm_cpu_robotics_crba_f32(&m, (float *)bq.contents, cM, &crp,
                                           NULL) == BM_OK,
                  "cpu crba ref");
            CHECK(rel_l2_f32_f32((float *)bM.contents, cM,
                                 (size_t)B * nd * nd) < 1e-5,
                  "hetero crba parity split=%.2f B=%u", splits[si], B);
            free(cM);
        }
    }
    bm_gpu_robotics_free(het);
}

static void test_single_cb_encode_canaries_hw(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_robotics *gpu = NULL;
    CHECK(bm_gpu_robotics_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_ROBOTICS_GPU, &gpu, msg, sizeof msg) ==
              BM_OK,
          "create GPU ctx for encode");
    if (gpu == NULL) return;

    bm_robotics_model m;
    build_quadruped_18(&m);
    const uint32_t B = 8u, nl = m.n_links, nd = m.n_dof;
    const size_t offs[2] = {4u, 16u}; // Explicitly verify off = 4u AND off = 16u!

    for (int oi = 0; oi < 2; oi++) {
        const size_t off = offs[oi];
        const size_t pad = 64u;
        const size_t v_b = (size_t)B * nd * 4u;
        const size_t m_b = (size_t)B * nd * nd * 4u;
        const size_t pos_b = (size_t)B * nl * 3u * 4u;
        const size_t rot_b = (size_t)B * nl * 9u * 4u;
        const size_t jac_b = (size_t)B * 6u * nd * 4u;
        const size_t sum_b = BM_ROBOTICS_SUMMARY_FLOATS * 4u;

        id<MTLBuffer> bq = mk_sh(dev, off + v_b + pad);
        id<MTLBuffer> bqd = mk_sh(dev, off + v_b + pad);
        id<MTLBuffer> btau = mk_sh(dev, off + v_b + pad);
        id<MTLBuffer> bqdd = mk_sh(dev, off + v_b + pad);
        id<MTLBuffer> btau2 = mk_sh(dev, off + v_b + pad);
        id<MTLBuffer> bM = mk_sh(dev, off + m_b + pad);
        id<MTLBuffer> bpos = mk_sh(dev, off + pos_b + pad);
        id<MTLBuffer> brot = mk_sh(dev, off + rot_b + pad);
        id<MTLBuffer> bjac = mk_sh(dev, off + jac_b + pad);
        id<MTLBuffer> bqo = mk_sh(dev, off + v_b + pad);
        id<MTLBuffer> bqdo = mk_sh(dev, off + v_b + pad);
        id<MTLBuffer> blam = mk_sh(dev, off + (size_t)B * 2u * 3u * 4u + pad);
        id<MTLBuffer> bact = mk_sh(dev, off + (size_t)B * 4u + pad);
        id<MTLBuffer> bsum1 = mk_sh(dev, off + sum_b + pad);
        id<MTLBuffer> bsum2 = mk_sh(dev, off + sum_b + pad);
        id<MTLBuffer> bsum3 = mk_sh(dev, off + sum_b + pad);

        fill_canary(bqdd); fill_canary(btau2); fill_canary(bM);
        fill_canary(bpos); fill_canary(brot); fill_canary(bjac);
        fill_canary(bqo); fill_canary(bqdo); fill_canary(blam); fill_canary(bact);
        fill_canary(bsum1); fill_canary(bsum2); fill_canary(bsum3);

        float *fq = (float *)((uint8_t *)bq.contents + off);
        float *fqd = (float *)((uint8_t *)bqd.contents + off);
        float *ftau = (float *)((uint8_t *)btau.contents + off);
        for (uint32_t i = 0u; i < B * nd; i++) {
            fq[i] = 0.15f * sinf((float)i);
            fqd[i] = 0.25f * cosf((float)i);
            ftau[i] = 1.2f * sinf((float)(i + 2u));
        }

        bm_robotics_fk_jac_params fp = {B, nl - 1u, {0,0,0}, 0u, 0u};
        bm_robotics_crba_params crp = {B, 0u, 0u};
        bm_robotics_aba_params ap = {B, 0u, 0u};
        bm_robotics_rnea_params rp = {B, 0u, 0u};
        bm_robotics_contact_params cp;
        memset(&cp, 0, sizeof cp);
        cp.batch = B; cp.n_steps = 3u; cp.pgs_iters = 10u; cp.n_spheres = 2u;
        cp.spheres[0].link_idx = 3u; cp.spheres[0].radius = 0.04f; cp.spheres[0].mu = 0.5f;
        cp.spheres[1].link_idx = 6u; cp.spheres[1].radius = 0.04f; cp.spheres[1].mu = 0.5f;
        cp.terrain = BM_ROBOTICS_TERRAIN_PLANE; cp.plane_normal[2] = 1.0f; cp.dt = 0.002f;

        // Chain 5 encoders inside ONE single MTLCommandBuffer (including ABA -> RNEA)!
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_robotics_fk_jac_f32_encode(
                  gpu, (__bridge void *)cb, &m, (__bridge void *)bq, off, NULL, 0u,
                  (__bridge void *)bpos, off, (__bridge void *)brot, off, NULL, 0u,
                  (__bridge void *)bjac, off, (__bridge void *)bsum1, off, &fp) == BM_OK,
              "encode fk off=%zu", off);
        CHECK(bm_gpu_robotics_crba_f32_encode(
                  gpu, (__bridge void *)cb, &m, (__bridge void *)bq, off,
                  (__bridge void *)bM, off, NULL, 0u, &crp) == BM_OK,
              "encode crba off=%zu", off);
        CHECK(bm_gpu_robotics_aba_f32_encode(
                  gpu, (__bridge void *)cb, &m, (__bridge void *)bq, off,
                  (__bridge void *)bqd, off, (__bridge void *)btau, off, NULL, 0u,
                  (__bridge void *)bqdd, off, NULL, 0u, &ap) == BM_OK,
              "encode aba off=%zu", off);
        CHECK(bm_gpu_robotics_rnea_f32_encode(
                  gpu, (__bridge void *)cb, &m, (__bridge void *)bq, off,
                  (__bridge void *)bqd, off, (__bridge void *)bqdd, off, NULL, 0u,
                  (__bridge void *)btau2, off, (__bridge void *)bsum2, off, &rp) == BM_OK,
              "encode rnea(aba) off=%zu", off);
        CHECK(bm_gpu_robotics_step_contact_f32_encode(
                  gpu, (__bridge void *)cb, &m, (__bridge void *)bq, off,
                  (__bridge void *)bqd, off, (__bridge void *)btau, off, NULL, 0u,
                  (__bridge void *)bqo, off, (__bridge void *)bqdo, off,
                  (__bridge void *)blam, off, (__bridge void *)bact, off,
                  (__bridge void *)bsum3, off, &cp) == BM_OK,
              "encode contact off=%zu", off);

        // Also chain iLQR inside the SAME command buffer with off = 4u/16u!
        const uint32_t iB = 4u, nx = 6u, nu = 2u, T = 10u;
        const size_t x_b = (size_t)iB * (T + 1u) * nx * 4u;
        const size_t u_b = (size_t)iB * T * nu * 4u;
        id<MTLBuffer> bA = mk_sh(dev, off + (size_t)iB * nx * nx * 4u + pad);
        id<MTLBuffer> bBm = mk_sh(dev, off + (size_t)iB * nx * nu * 4u + pad);
        id<MTLBuffer> bQ = mk_sh(dev, off + nx * 4u + pad);
        id<MTLBuffer> bR = mk_sh(dev, off + nu * 4u + pad);
        id<MTLBuffer> bx0 = mk_sh(dev, off + (size_t)iB * nx * 4u + pad);
        id<MTLBuffer> bui = mk_sh(dev, off + u_b + pad);
        id<MTLBuffer> bxo = mk_sh(dev, off + x_b + pad);
        id<MTLBuffer> buo = mk_sh(dev, off + u_b + pad);
        id<MTLBuffer> bco = mk_sh(dev, off + (size_t)iB * 4u + pad);
        id<MTLBuffer> bsum4 = mk_sh(dev, off + sum_b + pad);
        fill_canary(bxo); fill_canary(buo); fill_canary(bco); fill_canary(bsum4);
        memset((uint8_t *)bA.contents + off, 0, (size_t)iB * nx * nx * 4u);
        memset((uint8_t *)bBm.contents + off, 0, (size_t)iB * nx * nu * 4u);
        memset((uint8_t *)bui.contents + off, 0, u_b);
        float *fA = (float *)((uint8_t *)bA.contents + off);
        float *fBm = (float *)((uint8_t *)bBm.contents + off);
        float *fQ = (float *)((uint8_t *)bQ.contents + off);
        float *fR = (float *)((uint8_t *)bR.contents + off);
        float *fx0 = (float *)((uint8_t *)bx0.contents + off);
        for (uint32_t i = 0u; i < nx; i++) fQ[i] = 1.0f;
        for (uint32_t k = 0u; k < nu; k++) fR[k] = 0.5f;
        for (uint32_t b = 0u; b < iB; b++) {
            for (uint32_t i = 0u; i < nx; i++) {
                fA[(b*nx+i)*nx+i] = 0.9f;
                fx0[b*nx+i] = 0.3f * (float)(i + 1u);
                for (uint32_t k = 0u; k < nu; k++) fBm[(b*nx+i)*nu+k] = 0.1f;
            }
        }
        bm_robotics_ilqr_params ip = {iB, nx, nu, T, 6u, BM_ROBOTICS_ILQR_DYN_LINEAR,
                                      0, 0, 1e-4f, 1e-6f, 1e6f, 1e-6f, 0u, 0u};
        CHECK(bm_gpu_robotics_ilqr_f32_encode(
                  gpu, (__bridge void *)cb, (__bridge void *)bA, off,
                  (__bridge void *)bBm, off, NULL, 0u, (__bridge void *)bQ, off,
                  (__bridge void *)bR, off, (__bridge void *)bQ, off,
                  (__bridge void *)bx0, off, NULL, 0u, (__bridge void *)bui, off,
                  NULL, 0u, NULL, 0u, (__bridge void *)bxo, off,
                  (__bridge void *)buo, off, (__bridge void *)bco, off,
                  (__bridge void *)bsum4, off, &ip) == BM_OK,
              "encode ilqr off=%zu", off);

        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB 6-encoder status");

        // Verify exact ABA->RNEA identity & zero canary corruption on EVERY output buffer!
        const float *ftau2 = (const float *)((uint8_t *)btau2.contents + off);
        CHECK(rel_l2_f32_f32(ftau2, ftau, (size_t)B * nd) < 1e-5,
              "single-CB ABA->RNEA identity off=%zu", off);
        check_canary(bqdd, off, v_b, "qdd");
        check_canary(btau2, off, v_b, "tau2");
        check_canary(bM, off, m_b, "M");
        check_canary(bpos, off, pos_b, "pos");
        check_canary(brot, off, rot_b, "rot");
        check_canary(bjac, off, jac_b, "jac");
        check_canary(bqo, off, v_b, "qo");
        check_canary(bqdo, off, v_b, "qdo");
        check_canary(blam, off, (size_t)B * 2u * 3u * 4u, "lam");
        check_canary(bact, off, (size_t)B * 4u, "act");
        check_canary(bsum1, off, sum_b, "sum1");
        check_canary(bsum2, off, sum_b, "sum2");
        check_canary(bsum3, off, sum_b, "sum3");
        check_canary(bxo, off, x_b, "ilqr_xo");
        check_canary(buo, off, u_b, "ilqr_uo");
        check_canary(bco, off, (size_t)iB * 4u, "ilqr_co");
        check_canary(bsum4, off, sum_b, "sum4");
    }

    // Negative _encode checks: unaligned offset (2u), undersized buffer, summary overlap.
    {
        id<MTLBuffer> buf = mk_sh(dev, 65536u);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        bm_robotics_crba_params crp = {4u, 0u, 0u};
        CHECK(bm_gpu_robotics_crba_f32_encode(gpu, (__bridge void *)cb, &m,
                                              (__bridge void *)buf, 2u,
                                              (__bridge void *)buf, 4096u, NULL,
                                              0u, &crp) == BM_ERR_ARG,
              "unaligned off=2u rejected");
        CHECK(bm_gpu_robotics_crba_f32_encode(gpu, (__bridge void *)cb, &m,
                                              (__bridge void *)buf, 0u,
                                              (__bridge void *)buf, 16u, NULL,
                                              0u, &crp) == BM_ERR_ARG,
              "overlapping crba buffers rejected");
        CHECK(bm_gpu_robotics_crba_f32_encode(gpu, (__bridge void *)cb, &m,
                                              (__bridge void *)buf, 0u,
                                              (__bridge void *)buf, 1024u,
                                              (__bridge void *)buf, 1024u,
                                              &crp) == BM_ERR_ARG,
              "summary overlapping output rejected");
    }

    bm_gpu_robotics_free(gpu);
}

typedef struct gpu_tsan_arg {
    bm_gpu_robotics *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
    int fails;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *p)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)p;
        bm_robotics_model m;
        build_quadruped_18(&m);
        const uint32_t B = 64u, nd = 18u;
        id<MTLBuffer> bq = mk_sh(a->dev, (size_t)B * nd * 4u);
        id<MTLBuffer> bqd = mk_sh(a->dev, (size_t)B * nd * 4u);
        id<MTLBuffer> btau = mk_sh(a->dev, (size_t)B * nd * 4u);
        id<MTLBuffer> bqdd = mk_sh(a->dev, (size_t)B * nd * 4u);
        id<MTLBuffer> bM = mk_sh(a->dev, (size_t)B * nd * nd * 4u);
        for (uint32_t i = 0u; i < B * nd; i++) {
            ((float *)bq.contents)[i] = 0.1f * sinf((float)(i + a->tid));
            ((float *)bqd.contents)[i] = 0.2f * cosf((float)(i + a->tid));
            ((float *)btau.contents)[i] = 0.5f * sinf((float)(i + a->tid));
        }
        bm_robotics_aba_params ap = {B, 2u, 0u};
        bm_robotics_crba_params crp = {B, 2u, 0u};
        for (int r = 0; r < 3; r++) {
            if (bm_gpu_robotics_aba_f32(a->ctx, &m, (__bridge void *)bq,
                                        (__bridge void *)bqd,
                                        (__bridge void *)btau, NULL,
                                        (__bridge void *)bqdd, &ap, NULL) !=
                BM_OK) {
                a->fails++;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_robotics_crba_f32_encode(a->ctx, (__bridge void *)cb, &m,
                                                (__bridge void *)bq, 0u,
                                                (__bridge void *)bM, 0u, NULL,
                                                0u, &crp) != BM_OK) {
                a->fails++;
            } else {
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) a->fails++;
            }
        }
    }
    return NULL;
}

static void test_gpu_hetero_tsan_hw(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_robotics *het = NULL;
    CHECK(bm_gpu_robotics_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_ROBOTICS_HETERO, &het, msg, sizeof msg) ==
              BM_OK,
          "create shared HETERO ctx for TSan");
    if (het == NULL) return;
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (gpu_tsan_arg){het, dev, q, i, 0};
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "gpu tsan caller %u fails=%d", i, args[i].fails);
    }
    bm_gpu_robotics_free(het);
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        test_validation_and_guards();
        test_fk_jacobian_and_rnea_cpu();
        test_crba_aba_identities_cpu();
        test_contact_invariants_and_conservation_cpu();
        test_ilqr_optimality_and_box_cpu();
        test_cpu_concurrency_tsan();
        if (g_fails == 0) printf("test_robotics: PASS\n");
        return g_fails == 0 ? 0 : 1;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "no Metal device available\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            fprintf(stderr, "failed to create MTLCommandQueue\n");
            return 1;
        }
        test_gpu_parity_and_error_codes_hw(dev, q);
        test_private_buffer_matrix_hw(dev, q);
        test_hetero_extreme_splits_and_recal_hw(dev, q);
        test_single_cb_encode_canaries_hw(dev, q);
        test_gpu_hetero_tsan_hw(dev, q);
        if (g_fails == 0) printf("test_robotics hw: PASS\n");
        return g_fails == 0 ? 0 : 1;
    }
}
