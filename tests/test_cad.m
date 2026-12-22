// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/cad.h>

static _Atomic int g_failures = 0;
static _Atomic int g_pass = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            atomic_fetch_add(&g_failures, 1);                                  \
        } else {                                                               \
            atomic_fetch_add(&g_pass, 1);                                      \
        }                                                                      \
    } while (0)

#define CHECK_OK(st, fmt, ...)                                                 \
    do {                                                                       \
        bm_status _s = (st);                                                   \
        if (_s != BM_OK) {                                                     \
            fprintf(stderr, "FAIL [%s:%d]: " fmt " returned %d\n", __FILE__,   \
                    __LINE__, ##__VA_ARGS__, (int)_s);                         \
            atomic_fetch_add(&g_failures, 1);                                  \
        } else {                                                               \
            atomic_fetch_add(&g_pass, 1);                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Deterministic PRNG & Independent Pure-Double Reference Evaluators
// ---------------------------------------------------------------------------

typedef struct rng64 {
    uint64_t s;
} rng64;

static uint64_t rng_u64(rng64 *r)
{
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ull;
}

static double rng_u01(rng64 *r)
{
    return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static float rng_sym(rng64 *r) { return (float)(2.0 * rng_u01(r) - 1.0); }

static uint32_t ref_find_span_d(uint32_t n_ctrl, uint32_t p, double u,
                                const float *U)
{
    if (u >= (double)U[n_ctrl]) {
        uint32_t s = n_ctrl - 1u;
        while (s > p && (double)U[s] >= (double)U[n_ctrl]) s--;
        return s;
    }
    if (u <= (double)U[p]) {
        uint32_t s = p;
        while (s + 1u < n_ctrl && (double)U[s + 1u] <= (double)U[p]) s++;
        return s;
    }
    uint32_t lo = p, hi = n_ctrl, mid = (lo + hi) >> 1;
    while (u < (double)U[mid] || u >= (double)U[mid + 1u]) {
        if (u < (double)U[mid]) hi = mid;
        else lo = mid;
        mid = (lo + hi) >> 1;
    }
    return mid;
}

static void ref_basis_ders_d(uint32_t span, double u, uint32_t p,
                             uint32_t max_der, const float *U,
                             double ders[4][8])
{
    double ndu[8][8], left[8], right[8];
    ndu[0][0] = 1.0;
    for (uint32_t j = 1u; j <= p; j++) {
        left[j] = u - (double)U[span + 1u - j];
        right[j] = (double)U[span + j] - u;
        double saved = 0.0;
        for (uint32_t r = 0u; r < j; r++) {
            ndu[j][r] = right[r + 1u] + left[j - r];
            double temp = ndu[r][j - 1u] / ndu[j][r];
            ndu[r][j] = saved + right[r + 1u] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }
    for (uint32_t j = 0u; j <= p; j++) ders[0][j] = ndu[j][p];
    const uint32_t nd = max_der < p ? max_der : p;
    for (uint32_t k = 1u; k <= max_der; k++)
        for (uint32_t j = 0u; j <= p; j++) ders[k][j] = 0.0;
    if (nd == 0u) return;
    double a[2][4];
    for (uint32_t r = 0u; r <= p; r++) {
        uint32_t s1 = 0u, s2 = 1u;
        a[0][0] = 1.0;
        for (uint32_t k = 1u; k <= nd; k++) {
            double d = 0.0;
            int rk = (int)r - (int)k;
            int pk = (int)p - (int)k;
            if ((int)r >= (int)k) {
                a[s2][0] = a[s1][0] / ndu[pk + 1][rk];
                d = a[s2][0] * ndu[rk][pk];
            }
            int j1 = (rk >= -1) ? 1 : -rk;
            int j2 = ((int)r - 1 <= pk) ? (int)k - 1 : (int)p - (int)r;
            for (int j = j1; j <= j2; j++) {
                a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j];
                d += a[s2][j] * ndu[rk + j][pk];
            }
            if ((int)r <= pk) {
                a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
                d += a[s2][k] * ndu[r][pk];
            }
            ders[k][r] = d;
            uint32_t tmp = s1; s1 = s2; s2 = tmp;
        }
    }
    double fac = (double)p;
    for (uint32_t k = 1u; k <= nd; k++) {
        for (uint32_t j = 0u; j <= p; j++) ders[k][j] *= fac;
        fac *= (double)(p - k);
    }
}

static void ref_curve_eval_d(uint32_t n_ctrl, uint32_t p, const float *ctrl,
                             const float *U, double u, double C[4][3],
                             double T[3], double *kappa, double *tau)
{
    const uint32_t s = ref_find_span_d(n_ctrl, p, u, U);
    double ders[4][8];
    ref_basis_ders_d(s, u, p, 3u, U, ders);
    double A[4][3] = {{0}}, W[4] = {0};
    for (uint32_t k = 0u; k < 4u; k++) {
        for (uint32_t j = 0u; j <= p; j++) {
            const float *cp = ctrl + (size_t)(s - p + j) * 4u;
            const double wj = (double)cp[3];
            const double b = ders[k][j] * wj;
            A[k][0] += b * (double)cp[0];
            A[k][1] += b * (double)cp[1];
            A[k][2] += b * (double)cp[2];
            W[k] += b;
        }
    }
    for (int c = 0; c < 3; c++) {
        C[0][c] = A[0][c] / W[0];
        C[1][c] = (A[1][c] - W[1] * C[0][c]) / W[0];
        C[2][c] = (A[2][c] - 2.0 * W[1] * C[1][c] - W[2] * C[0][c]) / W[0];
        C[3][c] = (A[3][c] - 3.0 * W[1] * C[2][c] - 3.0 * W[2] * C[1][c] -
                   W[3] * C[0][c]) / W[0];
    }
    const double l1 = sqrt(C[1][0]*C[1][0] + C[1][1]*C[1][1] + C[1][2]*C[1][2]);
    for (int c = 0; c < 3; c++) T[c] = l1 > 0.0 ? C[1][c] / l1 : 0.0;
    const double bx = C[1][1]*C[2][2] - C[1][2]*C[2][1];
    const double by = C[1][2]*C[2][0] - C[1][0]*C[2][2];
    const double bz = C[1][0]*C[2][1] - C[1][1]*C[2][0];
    const double lb = sqrt(bx*bx + by*by + bz*bz);
    *kappa = (l1 > 0.0) ? (lb / (l1 * l1 * l1)) : 0.0;
    const double l2 = sqrt(C[2][0]*C[2][0] + C[2][1]*C[2][1] + C[2][2]*C[2][2]);
    *tau = (lb > 1e-12 * l1 * (l2 + 1e-30))
               ? ((bx*C[3][0] + by*C[3][1] + bz*C[3][2]) / (lb * lb))
               : 0.0;
}

static void ref_surf_eval_d(uint32_t nuc, uint32_t nvc, uint32_t pu,
                            uint32_t pv, const float *ctrl, const float *ku,
                            const float *kv, double u, double v, double S[3],
                            double Su[3], double Sv[3], double Suu[3],
                            double Suv[3], double Svv[3], double nhat[3],
                            double ff[6], double curv[4])
{
    const uint32_t su = ref_find_span_d(nuc, pu, u, ku);
    const uint32_t sv = ref_find_span_d(nvc, pv, v, kv);
    double du[4][8], dv[4][8];
    ref_basis_ders_d(su, u, pu, 2u, ku, du);
    ref_basis_ders_d(sv, v, pv, 2u, kv, dv);
    double A[3][3][3] = {{{0}}}, W[3][3] = {{0}};
    for (uint32_t i = 0u; i <= pu; i++) {
        for (uint32_t j = 0u; j <= pv; j++) {
            const float *cp = ctrl + ((size_t)(su - pu + i) * nvc + (sv - pv + j)) * 4u;
            const double w = (double)cp[3];
            for (uint32_t k = 0u; k <= 2u; k++) {
                for (uint32_t l = 0u; k + l <= 2u; l++) {
                    const double b = du[k][i] * dv[l][j] * w;
                    A[k][l][0] += b * (double)cp[0];
                    A[k][l][1] += b * (double)cp[1];
                    A[k][l][2] += b * (double)cp[2];
                    W[k][l] += b;
                }
            }
        }
    }
    const double w00 = W[0][0];
    for (int c = 0; c < 3; c++) {
        S[c] = A[0][0][c] / w00;
        Su[c] = (A[1][0][c] - W[1][0] * S[c]) / w00;
        Sv[c] = (A[0][1][c] - W[0][1] * S[c]) / w00;
        Suu[c] = (A[2][0][c] - 2.0 * W[1][0] * Su[c] - W[2][0] * S[c]) / w00;
        Suv[c] = (A[1][1][c] - W[1][0] * Sv[c] - W[0][1] * Su[c] - W[1][1] * S[c]) / w00;
        Svv[c] = (A[0][2][c] - 2.0 * W[0][1] * Sv[c] - W[0][2] * S[c]) / w00;
    }
    const double nx = Su[1]*Sv[2] - Su[2]*Sv[1];
    const double ny = Su[2]*Sv[0] - Su[0]*Sv[2];
    const double nz = Su[0]*Sv[1] - Su[1]*Sv[0];
    const double nl = sqrt(nx*nx + ny*ny + nz*nz);
    nhat[0] = nl > 0.0 ? nx / nl : 0.0;
    nhat[1] = nl > 0.0 ? ny / nl : 0.0;
    nhat[2] = nl > 0.0 ? nz / nl : 0.0;
    const double E = Su[0]*Su[0] + Su[1]*Su[1] + Su[2]*Su[2];
    const double F = Su[0]*Sv[0] + Su[1]*Sv[1] + Su[2]*Sv[2];
    const double G = Sv[0]*Sv[0] + Sv[1]*Sv[1] + Sv[2]*Sv[2];
    const double L = Suu[0]*nhat[0] + Suu[1]*nhat[1] + Suu[2]*nhat[2];
    const double M = Suv[0]*nhat[0] + Suv[1]*nhat[1] + Suv[2]*nhat[2];
    const double N = Svv[0]*nhat[0] + Svv[1]*nhat[1] + Svv[2]*nhat[2];
    ff[0] = E; ff[1] = F; ff[2] = G; ff[3] = L; ff[4] = M; ff[5] = N;
    const double det1 = nl * nl;
    const double K = det1 > 0.0 ? (L * N - M * M) / det1 : 0.0;
    const double H = det1 > 0.0 ? (E * N - 2.0 * F * M + G * L) / (2.0 * det1) : 0.0;
    const double rd = sqrt(fmax(0.0, H * H - K));
    curv[0] = K; curv[1] = H; curv[2] = H + rd; curv[3] = H - rd;
}

static double ref_csg_sdf_d(uint32_t n_ops, const bm_cad_csg_op *ops,
                            double px, double py, double pz)
{
    double vs[32], ps[8][3], ss[8];
    int sp = 0, xp = 0;
    double x = px, y = py, z = pz;
    for (uint32_t i = 0u; i < n_ops; i++) {
        const float *a = ops[i].params;
        switch ((bm_cad_csg_opcode)ops[i].opcode) {
        case BM_CAD_CSG_SPHERE: {
            double qx = x - a[4], qy = y - a[5], qz = z - a[6];
            vs[sp++] = sqrt(qx*qx + qy*qy + qz*qz) - (double)a[0];
            break;
        }
        case BM_CAD_CSG_BOX: {
            double dx = fabs(x - a[4]) - a[0], dy = fabs(y - a[5]) - a[1], dz = fabs(z - a[6]) - a[2];
            double mx = fmax(dx, 0.0), my = fmax(dy, 0.0), mz = fmax(dz, 0.0);
            vs[sp++] = sqrt(mx*mx + my*my + mz*mz) + fmin(fmax(dx, fmax(dy, dz)), 0.0);
            break;
        }
        case BM_CAD_CSG_ROUNDED_BOX: {
            double dx = fabs(x - a[4]) - a[0], dy = fabs(y - a[5]) - a[1], dz = fabs(z - a[6]) - a[2];
            double mx = fmax(dx, 0.0), my = fmax(dy, 0.0), mz = fmax(dz, 0.0);
            vs[sp++] = sqrt(mx*mx + my*my + mz*mz) + fmin(fmax(dx, fmax(dy, dz)), 0.0) - (double)a[3];
            break;
        }
        case BM_CAD_CSG_CYLINDER: {
            double qx = x - a[4], qy = y - a[5], qz = z - a[6];
            double dx = hypot(qx, qy) - a[0], dy = fabs(qz) - a[1];
            vs[sp++] = hypot(fmax(dx, 0.0), fmax(dy, 0.0)) + fmin(fmax(dx, dy), 0.0);
            break;
        }
        case BM_CAD_CSG_CONE: {
            double qx = hypot(x - a[4], y - a[5]), qy = z - a[6];
            double r = a[0], hh = 0.5 * a[1];
            double cax = qx - fmin(qx, qy < 0.0 ? r : 0.0), cay = fabs(qy) - hh;
            double k2x = -r, k2y = 2.0 * hh;
            double tb = ((0.0 - qx) * k2x + (hh - qy) * k2y) / (k2x*k2x + k2y*k2y);
            if (tb < 0.0) tb = 0.0;
            if (tb > 1.0) tb = 1.0;
            double cbx = qx + k2x * tb, cby = qy - hh + k2y * tb;
            double sgn = (cbx < 0.0 && cay < 0.0) ? -1.0 : 1.0;
            vs[sp++] = sgn * fmin(hypot(cax, cay), hypot(cbx, cby));
            break;
        }
        case BM_CAD_CSG_TORUS: {
            double qx = hypot(x - a[4], y - a[5]) - a[0], qz = z - a[6];
            vs[sp++] = hypot(qx, qz) - a[1];
            break;
        }
        case BM_CAD_CSG_CAPSULE: {
            double qx = x - a[4], qy = y - a[5], qz = z - a[6];
            double cl = qz < -a[1] ? -a[1] : (qz > a[1] ? a[1] : qz);
            double dz = qz - cl;
            vs[sp++] = sqrt(qx*qx + qy*qy + dz*dz) - a[0];
            break;
        }
        case BM_CAD_CSG_PLANE: {
            double nl = sqrt((double)a[0]*a[0] + (double)a[1]*a[1] + (double)a[2]*a[2]);
            vs[sp++] = ((double)a[0]*x + (double)a[1]*y + (double)a[2]*z) / nl + a[3];
            break;
        }
        case BM_CAD_CSG_UNION: { double b = vs[--sp]; vs[sp-1] = fmin(vs[sp-1], b); break; }
        case BM_CAD_CSG_INTERSECT: { double b = vs[--sp]; vs[sp-1] = fmax(vs[sp-1], b); break; }
        case BM_CAD_CSG_DIFF: { double b = vs[--sp]; vs[sp-1] = fmax(vs[sp-1], -b); break; }
        case BM_CAD_CSG_SMOOTH_UNION: {
            double b = vs[--sp], v0 = vs[sp-1], k = a[0];
            double h = fmax(k - fabs(v0 - b), 0.0) / k;
            vs[sp-1] = fmin(v0, b) - 0.25 * h * h * k;
            break;
        }
        case BM_CAD_CSG_SMOOTH_INTER: {
            double b = vs[--sp], v0 = vs[sp-1], k = a[0];
            double h = fmax(k - fabs(v0 - b), 0.0) / k;
            vs[sp-1] = fmax(v0, b) + 0.25 * h * h * k;
            break;
        }
        case BM_CAD_CSG_SMOOTH_DIFF: {
            double b = -vs[--sp], v0 = vs[sp-1], k = a[0];
            double h = fmax(k - fabs(v0 - b), 0.0) / k;
            vs[sp-1] = fmax(v0, b) + 0.25 * h * h * k;
            break;
        }
        case BM_CAD_CSG_PUSH_XFORM: {
            ps[xp][0] = x; ps[xp][1] = y; ps[xp][2] = z;
            ss[xp] = a[12] > 0.0f ? (double)a[12] : 1.0;
            xp++;
            double nx = a[0]*x + a[1]*y + a[2]*z + a[3];
            double ny = a[4]*x + a[5]*y + a[6]*z + a[7];
            double nz = a[8]*x + a[9]*y + a[10]*z + a[11];
            x = nx; y = ny; z = nz;
            break;
        }
        case BM_CAD_CSG_POP_XFORM: {
            xp--;
            x = ps[xp][0]; y = ps[xp][1]; z = ps[xp][2];
            vs[sp-1] *= ss[xp];
            break;
        }
        }
    }
    return vs[0];
}

// Helper: clamped uniform knot vector
static void make_clamped_knots(uint32_t n_ctrl, uint32_t p, float *U)
{
    const uint32_t m = n_ctrl + p;
    for (uint32_t i = 0u; i <= p; i++) U[i] = 0.0f;
    const uint32_t n_int = n_ctrl - p - 1u;
    for (uint32_t i = 1u; i <= n_int; i++) {
        U[p + i] = (float)i / (float)(n_int + 1u);
    }
    for (uint32_t i = n_ctrl; i <= m; i++) U[i] = 1.0f;
}

// Helper: exact closed-manifold topology & geometry audit (Euler chi = V - E + F)
typedef struct uedge_key {
    uint32_t a, b;
} uedge_key;

typedef struct hedge_key {
    uint32_t u, v;
} hedge_key;

static int cmp_uedge(const void *p, const void *q)
{
    const uedge_key *x = (const uedge_key *)p, *y = (const uedge_key *)q;
    if (x->a != y->a) return x->a < y->a ? -1 : 1;
    if (x->b != y->b) return x->b < y->b ? -1 : 1;
    return 0;
}

static int cmp_hedge(const void *p, const void *q)
{
    const hedge_key *x = (const hedge_key *)p, *y = (const hedge_key *)q;
    if (x->u != y->u) return x->u < y->u ? -1 : 1;
    if (x->v != y->v) return x->v < y->v ? -1 : 1;
    return 0;
}

static void audit_closed_manifold(uint32_t n_verts, uint32_t n_tris,
                                  const float *verts, const uint32_t *indices,
                                  int *chi_out, uint32_t *bad_he_out,
                                  double *area_out, double *vol_out)
{
    const size_t nh = (size_t)n_tris * 3u;
    uedge_key *ue = (uedge_key *)malloc(nh * sizeof(uedge_key));
    hedge_key *he = (hedge_key *)malloc(nh * sizeof(hedge_key));
    double area = 0.0, vol = 0.0;
    for (uint32_t t = 0u; t < n_tris; t++) {
        const uint32_t i0 = indices[t * 3u + 0u];
        const uint32_t i1 = indices[t * 3u + 1u];
        const uint32_t i2 = indices[t * 3u + 2u];
        const uint32_t pairs[3][2] = {{i0, i1}, {i1, i2}, {i2, i0}};
        for (int e = 0; e < 3; e++) {
            const uint32_t u = pairs[e][0], v = pairs[e][1];
            he[t * 3u + e] = (hedge_key){u, v};
            ue[t * 3u + e] = (uedge_key){u < v ? u : v, u < v ? v : u};
        }
        const float *p0 = verts + (size_t)i0 * 4u;
        const float *p1 = verts + (size_t)i1 * 4u;
        const float *p2 = verts + (size_t)i2 * 4u;
        const double x0 = p0[0], y0 = p0[1], z0 = p0[2];
        const double x1 = p1[0], y1 = p1[1], z1 = p1[2];
        const double x2 = p2[0], y2 = p2[1], z2 = p2[2];
        const double cx = y1*z2 - z1*y2, cy = z1*x2 - x1*z2, cz = x1*y2 - y1*x2;
        vol += (x0*cx + y0*cy + z0*cz) / 6.0;
        const double e1x = x1-x0, e1y = y1-y0, e1z = z1-z0;
        const double e2x = x2-x0, e2y = y2-y0, e2z = z2-z0;
        const double nx = e1y*e2z - e1z*e2y;
        const double ny = e1z*e2x - e1x*e2z;
        const double nz = e1x*e2y - e1y*e2x;
        area += 0.5 * sqrt(nx*nx + ny*ny + nz*nz);
    }
    qsort(ue, nh, sizeof(uedge_key), cmp_uedge);
    qsort(he, nh, sizeof(hedge_key), cmp_hedge);
    uint32_t n_edges = 0u;
    uint32_t bad = 0u;
    for (size_t i = 0u; i < nh;) {
        size_t j = i + 1u;
        while (j < nh && ue[j].a == ue[i].a && ue[j].b == ue[i].b) j++;
        if (j - i != 2u) bad++;
        n_edges++;
        i = j;
    }
    // Check no duplicate directed half-edges (guarantees opposite orientations!)
    for (size_t i = 1u; i < nh; i++) {
        if (he[i].u == he[i - 1u].u && he[i].v == he[i - 1u].v) bad++;
    }
    free(ue);
    free(he);
    *chi_out = (int)n_verts - (int)n_edges + (int)n_tris;
    *bad_he_out = bad;
    *area_out = area;
    *vol_out = vol;
}

// Helper: exact double-precision quartic real root solver (companion/Durand-Kerner)
// for analytical Ray-Torus intersection: (|o + t d|^2 + R^2 - r^2)^2 = 4 R^2 ((ox+tdx)^2 + (oy+tdy)^2)
static double exact_ray_torus_t_d(const double o[3], const double d[3],
                                  double R, double r, double tmin, double tmax)
{
    const double dd = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
    const double od = o[0]*d[0] + o[1]*d[1] + o[2]*d[2];
    const double oo = o[0]*o[0] + o[1]*o[1] + o[2]*o[2];
    const double K = oo + R*R - r*r;
    const double dxy2 = d[0]*d[0] + d[1]*d[1];
    const double oxy = o[0]*d[0] + o[1]*d[1];
    const double oxy2 = o[0]*o[0] + o[1]*o[1];

    // c4 t^4 + c3 t^3 + c2 t^2 + c1 t + c0 = 0
    const double c4 = dd * dd;
    const double c3 = 4.0 * dd * od;
    const double c2 = 2.0 * dd * K + 4.0 * od * od - 4.0 * R * R * dxy2;
    const double c1 = 4.0 * od * K - 8.0 * R * R * oxy;
    const double c0 = K * K - 4.0 * R * R * oxy2;
    const double a3 = c3 / c4, a2 = c2 / c4, a1 = c1 / c4, a0 = c0 / c4;

    // Durand-Kerner complex root finder (4 roots, converges in < 30 steps to 1e-14!)
    double zr[4] = {1.0, -0.4, -0.9, 0.3};
    double zi[4] = {0.2, 0.9, -0.3, -0.8};
    for (int it = 0; it < 200; it++) {
        double max_d = 0.0;
        for (int i = 0; i < 4; i++) {
            // p(z) via Horner
            double pr = 1.0, pi = 0.0;
            const double cs[4] = {a3, a2, a1, a0};
            for (int k = 0; k < 4; k++) {
                double nr = pr * zr[i] - pi * zi[i] + cs[k];
                double ni = pr * zi[i] + pi * zr[i];
                pr = nr; pi = ni;
            }
            double dr = 1.0, di = 0.0;
            for (int j = 0; j < 4; j++) {
                if (j == i) continue;
                double xr = zr[i] - zr[j], xi = zi[i] - zi[j];
                double nr = dr * xr - di * xi;
                double ni = dr * xi + di * xr;
                dr = nr; di = ni;
            }
            double dm = dr*dr + di*di;
            if (dm < 1e-30) continue;
            double sr = (pr * dr + pi * di) / dm;
            double si = (pi * dr - pr * di) / dm;
            zr[i] -= sr; zi[i] -= si;
            double mv = hypot(sr, si);
            if (mv > max_d) max_d = mv;
        }
        if (max_d < 1e-14) break;
    }
    double best = -1.0;
    for (int i = 0; i < 4; i++) {
        if (fabs(zi[i]) < 1e-7 && zr[i] >= tmin && zr[i] <= tmax) {
            // 2 real Newton polish steps
            double t = zr[i];
            for (int k = 0; k < 4; k++) {
                double f = (((t + a3)*t + a2)*t + a1)*t + a0;
                double df = ((4.0*t + 3.0*a3)*t + 2.0*a2)*t + a1;
                if (fabs(df) > 1e-15) t -= f / df;
            }
            if (t >= tmin && t <= tmax && (best < 0.0 || t < best)) best = t;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// CPU Tests
// ---------------------------------------------------------------------------

static void test_cpu_validation_and_priority(void)
{
    bm_cad_params bad_p = {BM_CAD_MAX_THREADS + 1u, 0u};
    CHECK(bm_cad_params_check(&bad_p) == BM_ERR_RANGE, "bad threads");
    bm_cad_params bad_f = {0u, 1u};
    CHECK(bm_cad_params_check(&bad_f) == BM_ERR_RANGE, "bad flags");

    // Curve validation: NONFINITE outranks RANGE (w <= 0 + NaN u -> NONFINITE!)
    float ctrl[9 * 4], knots[12];
    const float c0[3] = {0, 0, 0};
    CHECK_OK(bm_cad_make_circle_f32(c0, 1.0f, ctrl, knots), "make_circle");
    ctrl[3] = -1.0f; // RANGE error
    float u_arr[2] = {0.5f, NAN}; // NONFINITE error
    float pos[8];
    bm_cad_curve_desc cd = {1u, 9u, 2u, 2u, 0u};
    CHECK(bm_cpu_cad_curve_eval_f32(&cd, ctrl, knots, u_arr, NULL, pos, NULL,
                                    NULL, NULL, NULL, NULL, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "curve NONFINITE > RANGE");
    u_arr[1] = 0.5f;
    CHECK(bm_cpu_cad_curve_eval_f32(&cd, ctrl, knots, u_arr, NULL, pos, NULL,
                                    NULL, NULL, NULL, NULL, NULL, NULL) ==
              BM_ERR_RANGE,
          "curve w <= 0 -> RANGE");
    ctrl[3] = 1.0f;
    // Overlap check -> BM_ERR_ARG
    CHECK(bm_cpu_cad_curve_eval_f32(&cd, ctrl, knots, u_arr, NULL, ctrl, NULL,
                                    NULL, NULL, NULL, NULL, NULL, NULL) ==
              BM_ERR_ARG,
          "curve overlap -> ARG");

    // CSG op validation: NONFINITE > RANGE
    bm_cad_csg_op ops[2];
    memset(ops, 0, sizeof ops);
    ops[0].opcode = BM_CAD_CSG_SPHERE;
    ops[0].params[0] = -1.0f; // RANGE
    ops[0].params[1] = NAN;   // NONFINITE
    CHECK(bm_cad_csg_ops_check(1u, ops) == BM_ERR_NONFINITE,
          "csg NONFINITE > RANGE");
    ops[0].params[1] = 0.0f;
    CHECK(bm_cad_csg_ops_check(1u, ops) == BM_ERR_RANGE, "csg r<=0 -> RANGE");
}

static void test_cpu_pillar1_curves(void)
{
    rng64 rng = {16101ull};

    // 1. Cox-de Boor partition of unity across degrees p = 1..7 + repeated knots
    for (uint32_t p = 1u; p <= 7u; p++) {
        const uint32_t nc = p + 6u;
        float knots[32];
        make_clamped_knots(nc, p, knots);
        if (p >= 2u) knots[p + 2u] = knots[p + 1u]; // interior repeated knot
        for (int k = 0; k <= 20; k++) {
            const float u = (float)k / 20.0f;
            uint32_t span = 0u;
            float ders[4 * 8];
            CHECK_OK(bm_cad_bspline_basis_f32(p, nc, knots, u, 3u, &span, ders),
                     "bspline_basis");
            double sum = 0.0;
            for (uint32_t j = 0u; j <= p; j++) {
                CHECK(ders[j] >= -1e-6f && ders[j] <= 1.0f + 1e-6f,
                      "basis non-negative p=%u", p);
                sum += ders[j];
            }
            CHECK(fabs(sum - 1.0) < 1e-6, "partition of unity p=%u sum=%g", p, sum);
        }
    }

    // 2. Pure-double parity across EVERY degree p = 1..7 on rational curves
    for (uint32_t p = 1u; p <= 7u; p++) {
        const uint32_t nc = p + 5u;
        const uint32_t ne = 64u;
        float ctrl[16 * 4], knots[32], u_arr[64];
        make_clamped_knots(nc, p, knots);
        for (uint32_t i = 0u; i < nc; i++) {
            const double ang = 2.0 * M_PI * (double)i / (double)nc;
            ctrl[i * 4 + 0] = (float)(2.0 * cos(ang) + 0.3 * rng_sym(&rng));
            ctrl[i * 4 + 1] = (float)(2.0 * sin(ang) + 0.3 * rng_sym(&rng));
            ctrl[i * 4 + 2] = (float)(0.4 * (double)i + 0.2 * rng_sym(&rng));
            ctrl[i * 4 + 3] = (float)(0.6 + 0.8 * rng_u01(&rng));
        }
        for (uint32_t k = 0u; k < ne; k++) {
            u_arr[k] = (float)(0.02 + 0.96 * (double)k / (double)(ne - 1u));
        }
        float pos[64 * 4], d1[64 * 4], d2[64 * 4], tanv[64 * 4], kap[64], tau[64];
        bm_cad_curve_desc cd = {1u, nc, p, ne, 0u};
        bm_cad_params p1 = {1u, 0u};
        CHECK_OK(bm_cpu_cad_curve_eval_f32(&cd, ctrl, knots, u_arr, NULL, pos,
                                           d1, d2, tanv, kap, tau, &p1, NULL),
                 "curve_eval p");
        double ep = 0, np = 0, ed1 = 0, nd1 = 0, ed2 = 0, nd2 = 0;
        double ek = 0, nk = 0, et = 0, nt = 0;
        for (uint32_t k = 0u; k < ne; k++) {
            double C[4][3], T[3], rk, rt;
            ref_curve_eval_d(nc, p, ctrl, knots, (double)u_arr[k], C, T, &rk, &rt);
            for (int c = 0; c < 3; c++) {
                double dp = pos[k*4+c] - C[0][c]; ep += dp*dp; np += C[0][c]*C[0][c];
                double dd1 = d1[k*4+c] - C[1][c]; ed1 += dd1*dd1; nd1 += C[1][c]*C[1][c];
                double dd2 = d2[k*4+c] - C[2][c]; ed2 += dd2*dd2; nd2 += C[2][c]*C[2][c];
            }
            double dk = kap[k] - rk; ek += dk*dk; nk += rk*rk;
            double dt = tau[k] - rt; et += dt*dt; nt += rt*rt;
        }
        CHECK(sqrt(ep / fmax(np, 1e-30)) < 1e-5, "p=%u pos rel_l2", p);
        CHECK(sqrt(ed1 / fmax(nd1, 1e-30)) < 1e-5, "p=%u d1 rel_l2", p);
        if (p >= 2u) {
            CHECK(sqrt(ed2 / fmax(nd2, 1e-30)) < 1e-5, "p=%u d2 rel_l2", p);
            CHECK(sqrt(ek / fmax(nk, 1e-30)) < 1e-5, "p=%u kappa rel_l2", p);
        }
        if (p >= 3u) {
            CHECK(sqrt(et / fmax(nt, 1e-30)) < 1e-5, "p=%u tau rel_l2=%g", p,
                  sqrt(et / fmax(nt, 1e-30)));
        }
    }

    // 3. Exact 9-point rational NURBS circle + Boehm knot insertion invariance
    {
        float ctrl[9 * 4], knots[12];
        const float ctr[3] = {1.5f, -0.75f, 0.25f};
        const float R = 2.75f;
        CHECK_OK(bm_cad_make_circle_f32(ctr, R, ctrl, knots), "circle");
        const uint32_t ne = 128u;
        float u[128], pos[128*4], d1[128*4], d2[128*4], tanv[128*4], kap[128], tau[128];
        for (uint32_t k = 0u; k < ne; k++) u[k] = (float)k / (float)(ne - 1u);
        bm_cad_curve_desc cd = {1u, 9u, 2u, ne, 0u};
        bm_cad_params p10 = {10u, 0u};
        CHECK_OK(bm_cpu_cad_curve_eval_f32(&cd, ctrl, knots, u, NULL, pos, d1,
                                           d2, tanv, kap, tau, &p10, NULL),
                 "circle eval");
        double max_r_err = 0.0, max_k_err = 0.0, max_t_err = 0.0;
        for (uint32_t k = 0u; k < ne; k++) {
            double dx = pos[k*4+0] - ctr[0], dy = pos[k*4+1] - ctr[1], dz = pos[k*4+2] - ctr[2];
            double rr = sqrt(dx*dx + dy*dy + dz*dz);
            max_r_err = fmax(max_r_err, fabs(rr - R) / R);
            max_k_err = fmax(max_k_err, fabs(kap[k] - 1.0 / R) * R);
            max_t_err = fmax(max_t_err, fabs(tau[k]));
        }
        CHECK(max_r_err < 1e-6, "circle radius err=%g", max_r_err);
        CHECK(max_k_err < 1e-5, "circle kappa err=%g", max_k_err);
        CHECK(max_t_err < 1e-5, "circle tau err=%g", max_t_err);

        // Boehm knot insertion: insert 3 knots into circle and verify invariance!
        float c1[10*4], k1[13], c2[11*4], k2[14], c3[12*4], k3[15];
        CHECK_OK(bm_cad_curve_insert_knot_f32(2u, 9u, ctrl, knots, 0.13f, c1, k1), "ins1");
        CHECK_OK(bm_cad_curve_insert_knot_f32(2u, 10u, c1, k1, 0.37f, c2, k2), "ins2");
        CHECK_OK(bm_cad_curve_insert_knot_f32(2u, 11u, c2, k2, 0.81f, c3, k3), "ins3");
        float pos2[128*4], d1_2[128*4], d2_2[128*4], kap2[128];
        bm_cad_curve_desc cd2 = {1u, 12u, 2u, ne, 0u};
        CHECK_OK(bm_cpu_cad_curve_eval_f32(&cd2, c3, k3, u, NULL, pos2, d1_2,
                                           d2_2, NULL, kap2, NULL, NULL, NULL),
                 "boehm eval");
        double max_dp = 0.0, max_dd1 = 0.0, max_dd2 = 0.0;
        for (uint32_t k = 0u; k < ne; k++) {
            for (int c = 0; c < 3; c++) {
                max_dp = fmax(max_dp, fabs(pos2[k*4+c] - pos[k*4+c]));
                max_dd1 = fmax(max_dd1, fabs(d1_2[k*4+c] - d1[k*4+c]));
                max_dd2 = fmax(max_dd2, fabs(d2_2[k*4+c] - d2[k*4+c]));
            }
        }
        CHECK(max_dp < 1e-5 && max_dd1 < 1e-4 && max_dd2 < 1e-3,
              "Boehm invariance dp=%g dd1=%g dd2=%g", max_dp, max_dd1, max_dd2);
    }

    // 4. Cylindrical helix constant curvature kappa = R/(R^2+h^2), tau = h/(R^2+h^2)
    //    Build an exact degree-7 clamped B-spline interpolating a cylindrical helix!
    {
        const double R = 1.5, h = 0.6;
        const uint32_t p = 7u, nc = 32u;
        float knots[40];
        make_clamped_knots(nc, p, knots);
        // Solve exact collocation system at Greville abscissae in double precision!
        double A[32][32], bx[32], by[32], bz[32];
        const double t_span = 2.0 * M_PI;
        for (uint32_t i = 0u; i < nc; i++) {
            double g = 0.0;
            for (uint32_t j = 1u; j <= p; j++) g += knots[i + j];
            g /= (double)p;
            const double ang = g * t_span;
            bx[i] = R * cos(ang);
            by[i] = R * sin(ang);
            bz[i] = h * ang;
            for (uint32_t c = 0u; c < nc; c++) A[i][c] = 0.0;
            uint32_t sp = ref_find_span_d(nc, p, g, knots);
            double ders[4][8];
            ref_basis_ders_d(sp, g, p, 0u, knots, ders);
            for (uint32_t j = 0u; j <= p; j++) A[i][sp - p + j] = ders[0][j];
        }
        for (uint32_t i = 0u; i < nc; i++) {
            uint32_t piv = i;
            for (uint32_t r = i + 1u; r < nc; r++)
                if (fabs(A[r][i]) > fabs(A[piv][i])) piv = r;
            if (piv != i) {
                for (uint32_t c = i; c < nc; c++) { double t = A[i][c]; A[i][c] = A[piv][c]; A[piv][c] = t; }
                double t;
                t = bx[i]; bx[i] = bx[piv]; bx[piv] = t;
                t = by[i]; by[i] = by[piv]; by[piv] = t;
                t = bz[i]; bz[i] = bz[piv]; bz[piv] = t;
            }
            for (uint32_t r = i + 1u; r < nc; r++) {
                double f = A[r][i] / A[i][i];
                for (uint32_t c = i; c < nc; c++) A[r][c] -= f * A[i][c];
                bx[r] -= f * bx[i]; by[r] -= f * by[i]; bz[r] -= f * bz[i];
            }
        }
        float ctrl[32 * 4];
        for (int i = (int)nc - 1; i >= 0; i--) {
            double sx = bx[i], sy = by[i], sz = bz[i];
            for (uint32_t c = (uint32_t)i + 1u; c < nc; c++) {
                sx -= A[i][c] * ctrl[c * 4 + 0];
                sy -= A[i][c] * ctrl[c * 4 + 1];
                sz -= A[i][c] * ctrl[c * 4 + 2];
            }
            ctrl[i * 4 + 0] = (float)(sx / A[i][i]);
            ctrl[i * 4 + 1] = (float)(sy / A[i][i]);
            ctrl[i * 4 + 2] = (float)(sz / A[i][i]);
            ctrl[i * 4 + 3] = 1.0f;
        }
        const uint32_t ne = 64u;
        float u[64], pos[64*4], kap[64], tau[64];
        for (uint32_t k = 0u; k < ne; k++) u[k] = (float)(0.1 + 0.8 * k / (ne - 1u));
        bm_cad_curve_desc cd = {1u, nc, p, ne, 0u};
        CHECK_OK(bm_cpu_cad_curve_eval_f32(&cd, ctrl, knots, u, NULL, pos, NULL,
                                           NULL, NULL, kap, tau, NULL, NULL),
                 "helix eval");
        const double kap_ex = R / (R * R + h * h);
        const double tau_ex = h / (R * R + h * h);
        double mk = 0.0, mt = 0.0;
        for (uint32_t k = 0u; k < ne; k++) {
            mk = fmax(mk, fabs(kap[k] - kap_ex) / kap_ex);
            mt = fmax(mt, fabs(tau[k] - tau_ex) / tau_ex);
        }
        CHECK(mk < 1e-4 && mt < 5e-4, "helix kappa err=%g tau err=%g", mk, mt);
    }

    // 5. Extreme scale (1e-18f and 1e18f) rational circle
    const float scales[2] = {1.0e-18f, 1.0e18f};
    for (int si = 0; si < 2; si++) {
        const float R = scales[si];
        float ctrl[9 * 4], knots[12];
        const float ctr[3] = {0.0f, 0.0f, 0.0f};
        CHECK_OK(bm_cad_make_circle_f32(ctr, R, ctrl, knots), "ext circle");
        float u[8] = {0.05f, 0.17f, 0.31f, 0.44f, 0.58f, 0.72f, 0.86f, 0.95f};
        float pos[8*4], tanv[8*4], kap[8], tau[8];
        bm_cad_curve_desc cd = {1u, 9u, 2u, 8u, 0u};
        CHECK_OK(bm_cpu_cad_curve_eval_f32(&cd, ctrl, knots, u, NULL, pos, NULL,
                                           NULL, tanv, kap, tau, NULL, NULL),
                 "ext circle eval");
        for (int k = 0; k < 8; k++) {
            double r = sqrt((double)pos[k*4+0]*pos[k*4+0] +
                            (double)pos[k*4+1]*pos[k*4+1] +
                            (double)pos[k*4+2]*pos[k*4+2]);
            CHECK(isfinite(kap[k]) && fabs(r / (double)R - 1.0) < 1e-5,
                  "ext circle R=%g r/R=%g", (double)R, r / (double)R);
            CHECK(fabs((double)kap[k] * (double)R - 1.0) < 1e-5,
                  "ext circle R=%g kap*R=%g", (double)R, (double)kap[k] * (double)R);
        }
    }
}

static void test_cpu_pillar2_surfaces(void)
{
    // 1. Exact 6-patch Cobb rational sphere (R = 2.5) + Gauss-Bonnet integral = 4*pi
    {
        const float ctr[3] = {0.5f, -0.25f, 1.0f};
        const float R = 2.5f;
        float ctrl[6 * 25 * 4], knots[10];
        CHECK_OK(bm_cad_make_sphere_cube6_f32(ctr, R, ctrl, knots), "sphere6");
        const uint32_t g = 32u;
        const uint32_t ne = 6u * g * g;
        float *uv = (float *)malloc((size_t)ne * 2u * sizeof(float));
        float *pos = (float *)malloc((size_t)ne * 4u * sizeof(float));
        float *nrm = (float *)malloc((size_t)ne * 4u * sizeof(float));
        float *curv = (float *)malloc((size_t)ne * 4u * sizeof(float));
        bm_cad_surf_ff *ff = (bm_cad_surf_ff *)malloc((size_t)ne * sizeof(bm_cad_surf_ff));
        for (uint32_t p = 0u; p < 6u; p++) {
            for (uint32_t iu = 0u; iu < g; iu++) {
                for (uint32_t iv = 0u; iv < g; iv++) {
                    const size_t k = (size_t)(p * g * g + iu * g + iv);
                    uv[k * 2u + 0u] = ((float)iu + 0.5f) / (float)g;
                    uv[k * 2u + 1u] = ((float)iv + 0.5f) / (float)g;
                }
            }
        }
        bm_cad_surf_desc sd = {6u, 5u, 5u, 4u, 4u, ne, BM_CAD_FLAG_SHARED_KNOTS};
        CHECK_OK(bm_cpu_cad_surf_eval_f32(&sd, ctrl, knots, knots, uv, NULL,
                                          pos, nrm, NULL, NULL, NULL, NULL,
                                          NULL, ff, curv, NULL, NULL),
                 "sphere eval");
        double max_r = 0.0, max_n = 0.0, max_K = 0.0, max_H = 0.0, gb = 0.0;
        const double h2 = (1.0 / (double)g) * (1.0 / (double)g);
        for (uint32_t k = 0u; k < ne; k++) {
            double dx = pos[k*4+0] - ctr[0], dy = pos[k*4+1] - ctr[1], dz = pos[k*4+2] - ctr[2];
            double r = sqrt(dx*dx + dy*dy + dz*dz);
            max_r = fmax(max_r, fabs(r - R) / R);
            double nd = sqrt(pow(nrm[k*4+0] - dx/r, 2) + pow(nrm[k*4+1] - dy/r, 2) + pow(nrm[k*4+2] - dz/r, 2));
            max_n = fmax(max_n, nd);
            max_K = fmax(max_K, fabs(curv[k*4+0] - 1.0 / (R * R)) * R * R);
            max_H = fmax(max_H, fabs(curv[k*4+1] + 1.0 / R) * R);
            CHECK(fabs(curv[k*4+2] - curv[k*4+3]) * R < 1e-4, "sphere k1==k2");
            double dA = sqrt(fmax(0.0, (double)ff[k].E * ff[k].G - (double)ff[k].F * ff[k].F)) * h2;
            gb += (double)curv[k*4+0] * dA;
        }
        CHECK(max_r < 1e-5, "sphere r err=%g", max_r);
        CHECK(max_n < 1e-5, "sphere n err=%g", max_n);
        CHECK(max_K < 1e-5, "sphere K err=%g", max_K);
        CHECK(max_H < 1e-5, "sphere H err=%g", max_H);
        CHECK(fabs(gb - 4.0 * M_PI) < 2e-3, "sphere Gauss-Bonnet=%g (4pi=%g)", gb, 4.0 * M_PI);
        free(uv); free(pos); free(nrm); free(curv); free(ff);
    }

    // 2. Exact 9x9 rational torus (R = 3.0, r = 1.0) + Gauss-Bonnet integral = 0
    {
        const float ctr[3] = {0.0f, 0.0f, 0.0f};
        const float R = 3.0f, r = 1.0f;
        float ctrl[81 * 4], ku[12], kv[12];
        CHECK_OK(bm_cad_make_torus_f32(ctr, R, r, ctrl, ku, kv), "torus");
        const uint32_t g = 32u;
        const uint32_t ne = g * g;
        float *uv = (float *)malloc((size_t)ne * 2u * sizeof(float));
        float *pos = (float *)malloc((size_t)ne * 4u * sizeof(float));
        float *nrm = (float *)malloc((size_t)ne * 4u * sizeof(float));
        float *curv = (float *)malloc((size_t)ne * 4u * sizeof(float));
        bm_cad_surf_ff *ff = (bm_cad_surf_ff *)malloc((size_t)ne * sizeof(bm_cad_surf_ff));
        for (uint32_t iu = 0u; iu < g; iu++) {
            for (uint32_t iv = 0u; iv < g; iv++) {
                const size_t k = (size_t)(iu * g + iv);
                uv[k * 2u + 0u] = ((float)iu + 0.5f) / (float)g;
                uv[k * 2u + 1u] = ((float)iv + 0.5f) / (float)g;
            }
        }
        bm_cad_surf_desc sd = {1u, 9u, 9u, 2u, 2u, ne, 0u};
        CHECK_OK(bm_cpu_cad_surf_eval_f32(&sd, ctrl, ku, kv, uv, NULL, pos, nrm,
                                          NULL, NULL, NULL, NULL, NULL, ff,
                                          curv, NULL, NULL),
                 "torus eval");
        double max_K = 0.0, max_H = 0.0, gb = 0.0;
        const double h2 = (1.0 / (double)g) * (1.0 / (double)g);
        for (uint32_t k = 0u; k < ne; k++) {
            const double rho = hypot((double)pos[k*4+0], (double)pos[k*4+1]);
            const double cphi = (rho - R) / r;
            const double K_ex = cphi / (r * (R + r * cphi));
            const double H_ex = -(R + 2.0 * r * cphi) / (2.0 * r * (R + r * cphi));
            max_K = fmax(max_K, fabs((double)curv[k*4+0] - K_ex));
            max_H = fmax(max_H, fabs((double)curv[k*4+1] - H_ex));
            double dA = sqrt(fmax(0.0, (double)ff[k].E * ff[k].G - (double)ff[k].F * ff[k].F)) * h2;
            gb += (double)curv[k*4+0] * dA;
        }
        CHECK(max_K < 1e-5, "torus K err=%g", max_K);
        CHECK(max_H < 1e-5, "torus H err=%g", max_H);
        CHECK(fabs(gb) < 1e-3, "torus Gauss-Bonnet=%g", gb);
        free(uv); free(pos); free(nrm); free(curv); free(ff);
    }

    // 3. Extreme dynamic range (1e-18f and 1e18f) rational sphere
    const float scales[2] = {1.0e-18f, 1.0e18f};
    for (int si = 0; si < 2; si++) {
        const float R = scales[si];
        float ctrl[6 * 25 * 4], knots[10];
        const float ctr[3] = {0.0f, 0.0f, 0.0f};
        CHECK_OK(bm_cad_make_sphere_cube6_f32(ctr, R, ctrl, knots), "ext sph");
        float uv[12] = {0.2f, 0.3f, 0.7f, 0.4f, 0.5f, 0.5f,
                        0.1f, 0.8f, 0.6f, 0.2f, 0.4f, 0.9f};
        float pos[6*4], nrm[6*4], curv[6*4];
        bm_cad_surf_ff ff[6];
        bm_cad_surf_desc sd = {6u, 5u, 5u, 4u, 4u, 6u, BM_CAD_FLAG_SHARED_KNOTS};
        CHECK_OK(bm_cpu_cad_surf_eval_f32(&sd, ctrl, knots, knots, uv, NULL,
                                          pos, nrm, NULL, NULL, NULL, NULL,
                                          NULL, ff, curv, NULL, NULL),
                 "ext sph eval");
        for (int k = 0; k < 6; k++) {
            double rx = pos[k*4+0], ry = pos[k*4+1], rz = pos[k*4+2];
            double r = sqrt(rx*rx + ry*ry + rz*rz);
            CHECK(isfinite(curv[k*4+0]) && isfinite(curv[k*4+1]), "ext sph finite");
            CHECK(fabs(r / (double)R - 1.0) < 1e-5, "ext sph R=%g r/R=%g", (double)R, r / (double)R);
            CHECK(fabs((double)curv[k*4+0] * (double)R * (double)R - 1.0) < 1e-4,
                  "ext sph K*R^2=%g", (double)curv[k*4+0] * (double)R * (double)R);
            CHECK(fabs((double)curv[k*4+1] * (double)R + 1.0) < 1e-4,
                  "ext sph H*R=%g", (double)curv[k*4+1] * (double)R);
        }
    }

    // 4. Pure-double reference parity on high-degree (5x3 and 7x7) rational patches
    {
        rng64 rng = {16102ull};
        const uint32_t degs[2][2] = {{5u, 3u}, {7u, 7u}};
        for (int di = 0; di < 2; di++) {
            const uint32_t pu = degs[di][0], pv = degs[di][1];
            const uint32_t nuc = pu + 3u, nvc = pv + 3u;
            float ctrl[10 * 10 * 4], ku[20], kv[20];
            make_clamped_knots(nuc, pu, ku);
            make_clamped_knots(nvc, pv, kv);
            for (uint32_t i = 0u; i < nuc; i++) {
                for (uint32_t j = 0u; j < nvc; j++) {
                    float *q = ctrl + (size_t)(i * nvc + j) * 4u;
                    q[0] = (float)i + 0.1f * rng_sym(&rng);
                    q[1] = (float)j + 0.1f * rng_sym(&rng);
                    q[2] = 0.5f * sinf((float)i * 0.6f) * cosf((float)j * 0.6f);
                    q[3] = 0.7f + 0.6f * (float)rng_u01(&rng);
                }
            }
            const uint32_t ne = 32u;
            float uv[32*2], pos[32*4], nrm[32*4], du[32*4], dv[32*4], duu[32*4], duv[32*4], dvv[32*4], curv[32*4];
            bm_cad_surf_ff ff[32];
            for (uint32_t k = 0u; k < ne; k++) {
                uv[k*2+0] = (float)(0.05 + 0.9 * rng_u01(&rng));
                uv[k*2+1] = (float)(0.05 + 0.9 * rng_u01(&rng));
            }
            bm_cad_surf_desc sd = {1u, nuc, nvc, pu, pv, ne, 0u};
            CHECK_OK(bm_cpu_cad_surf_eval_f32(&sd, ctrl, ku, kv, uv, NULL, pos,
                                              nrm, du, dv, duu, duv, dvv, ff,
                                              curv, NULL, NULL),
                     "highdeg surf");
            double ep = 0, np = 0, ek = 0, nk = 0;
            for (uint32_t k = 0u; k < ne; k++) {
                double rS[3], rSu[3], rSv[3], rSuu[3], rSuv[3], rSvv[3], rN[3], rFF[6], rC[4];
                ref_surf_eval_d(nuc, nvc, pu, pv, ctrl, ku, kv, uv[k*2], uv[k*2+1],
                                rS, rSu, rSv, rSuu, rSuv, rSvv, rN, rFF, rC);
                for (int c = 0; c < 3; c++) {
                    double d = pos[k*4+c] - rS[c]; ep += d*d; np += rS[c]*rS[c];
                }
                for (int c = 0; c < 4; c++) {
                    double d = curv[k*4+c] - rC[c]; ek += d*d; nk += rC[c]*rC[c];
                }
            }
            CHECK(sqrt(ep / np) < 1e-5 && sqrt(ek / fmax(nk, 1e-30)) < 1e-4,
                  "surf (%u,%u) pos=%g curv=%g", pu, pv, sqrt(ep/np), sqrt(ek/fmax(nk,1e-30)));
        }
    }
}

static void test_cpu_pillar3_tessellate(void)
{
    const float ctr[3] = {0.0f, 0.0f, 0.0f};
    const float R = 2.0f;
    float ctrl[6 * 25 * 4], knots[10];
    CHECK_OK(bm_cad_make_sphere_cube6_f32(ctr, R, ctrl, knots), "tess sph");

    const float tols[2] = {0.02f, 0.005f};
    double prev_v_err = 1e9, prev_a_err = 1e9;
    const double exact_a = 4.0 * M_PI * R * R;
    const double exact_v = (4.0 / 3.0) * M_PI * R * R * R;
    for (int ti = 0; ti < 2; ti++) {
        const uint32_t max_v = 100000u, max_t = 200000u;
        float *verts = (float *)malloc((size_t)max_v * 4u * sizeof(float));
        float *nrms = (float *)malloc((size_t)max_v * 4u * sizeof(float));
        float *uvs = (float *)malloc((size_t)max_v * 2u * sizeof(float));
        uint32_t *idx = (uint32_t *)malloc((size_t)max_t * 3u * sizeof(uint32_t));
        uint32_t pdivs[12], cnts[2], cnts1[2];
        bm_cad_tess_desc td = {6u, 5u, 5u, 4u, 4u, tols[ti], 2u, 256u, max_v, max_t,
                               BM_CAD_FLAG_SHARED_KNOTS};
        bm_cad_params p10 = {10u, 0u}, p1 = {1u, 0u};
        CHECK_OK(bm_cpu_cad_surf_tessellate_f32(&td, ctrl, knots, knots, verts,
                                                nrms, uvs, idx, pdivs, cnts,
                                                &p10, NULL),
                 "tess 10T");
        // Verify exact 1T == 10T counts
        float *v1 = (float *)malloc((size_t)cnts[0] * 4u * sizeof(float));
        float *n1 = (float *)malloc((size_t)cnts[0] * 4u * sizeof(float));
        uint32_t *i1 = (uint32_t *)malloc((size_t)cnts[1] * 3u * sizeof(uint32_t));
        bm_cad_tess_desc td1 = td;
        td1.max_verts = cnts[0]; td1.max_tris = cnts[1];
        CHECK_OK(bm_cpu_cad_surf_tessellate_f32(&td1, ctrl, knots, knots, v1, n1,
                                                NULL, i1, NULL, cnts1, &p1, NULL),
                 "tess 1T");
        CHECK(cnts1[0] == cnts[0] && cnts1[1] == cnts[1], "tess 1T==10T counts");
        CHECK(memcmp(i1, idx, (size_t)cnts[1] * 3u * sizeof(uint32_t)) == 0,
              "tess 1T==10T indices");
        free(v1); free(n1); free(i1);

        // Verify chordal error <= chord_tol, non-degenerate, outward normals, area & volume!
        double max_chord = 0.0, area = 0.0, vol = 0.0;
        uint32_t bad_wind = 0u, degen = 0u;
        for (uint32_t t = 0u; t < cnts[1]; t++) {
            const uint32_t i0 = idx[t*3+0], i1v = idx[t*3+1], i2 = idx[t*3+2];
            const float *p0 = verts + (size_t)i0 * 4u;
            const float *p1p = verts + (size_t)i1v * 4u;
            const float *p2 = verts + (size_t)i2 * 4u;
            // Edge midpoints and centroid deviation from exact sphere of radius R:
            const double mids[4][3] = {
                {0.5*(p0[0]+p1p[0]), 0.5*(p0[1]+p1p[1]), 0.5*(p0[2]+p1p[2])},
                {0.5*(p1p[0]+p2[0]), 0.5*(p1p[1]+p2[1]), 0.5*(p1p[2]+p2[2])},
                {0.5*(p2[0]+p0[0]), 0.5*(p2[1]+p0[1]), 0.5*(p2[2]+p0[2])},
                {(p0[0]+p1p[0]+p2[0])/3.0, (p0[1]+p1p[1]+p2[1])/3.0, (p0[2]+p1p[2]+p2[2])/3.0}};
            for (int m = 0; m < 4; m++) {
                double rm = sqrt(mids[m][0]*mids[m][0] + mids[m][1]*mids[m][1] + mids[m][2]*mids[m][2]);
                max_chord = fmax(max_chord, fabs(rm - R));
            }
            const double e1x = p1p[0]-p0[0], e1y = p1p[1]-p0[1], e1z = p1p[2]-p0[2];
            const double e2x = p2[0]-p0[0], e2y = p2[1]-p0[1], e2z = p2[2]-p0[2];
            const double nx = e1y*e2z - e1z*e2y, ny = e1z*e2x - e1x*e2z, nz = e1x*e2y - e1y*e2x;
            const double nl = sqrt(nx*nx + ny*ny + nz*nz);
            if (!(nl > 1e-12)) degen++;
            const float *sn0 = nrms + (size_t)i0 * 4u;
            if (nx*sn0[0] + ny*sn0[1] + nz*sn0[2] <= 0.0) bad_wind++;
            area += 0.5 * nl;
            const double cx = (double)p1p[1]*p2[2] - (double)p1p[2]*p2[1];
            const double cy = (double)p1p[2]*p2[0] - (double)p1p[0]*p2[2];
            const double cz = (double)p1p[0]*p2[1] - (double)p1p[1]*p2[0];
            vol += ((double)p0[0]*cx + (double)p0[1]*cy + (double)p0[2]*cz) / 6.0;
        }
        CHECK(degen == 0u && bad_wind == 0u, "tess degen=%u bad_wind=%u", degen, bad_wind);
        CHECK(max_chord <= tols[ti], "tess max_chord=%g > tol=%g", max_chord, tols[ti]);
        const double a_err = fabs(area - exact_a) / exact_a;
        const double v_err = fabs(vol - exact_v) / exact_v;
        CHECK(a_err < prev_a_err && v_err < prev_v_err,
              "tess monotonic convergence a_err=%g v_err=%g", a_err, v_err);
        prev_a_err = a_err; prev_v_err = v_err;
        free(verts); free(nrms); free(uvs); free(idx);
    }
    CHECK(prev_a_err < 2e-3 && prev_v_err < 4e-3, "tess fine sphere a=%g v=%g",
          prev_a_err, prev_v_err);
}

static void test_cpu_pillar4_closest_point(void)
{
    rng64 rng = {16104ull};
    // 1. Exact analytical projection onto 6-patch rational sphere (inside + outside)
    {
        const float ctr[3] = {0.0f, 0.0f, 0.0f};
        const float R = 2.0f;
        float ctrl[6 * 25 * 4], knots[10];
        CHECK_OK(bm_cad_make_sphere_cube6_f32(ctr, R, ctrl, knots), "cp sph");
        const uint32_t nq = 64u;
        float q[64 * 4], uv[64 * 2], pos[64 * 4], nrm[64 * 4];
        uint32_t pid[64], iters[64];
        for (uint32_t k = 0u; k < nq; k++) {
            double x = rng_sym(&rng), y = rng_sym(&rng), z = rng_sym(&rng);
            double l = sqrt(x*x + y*y + z*z) + 1e-6;
            double rad = (k & 1u) ? (R * 1.65) : (R * 0.55);
            q[k*4+0] = (float)(rad * x / l);
            q[k*4+1] = (float)(rad * y / l);
            q[k*4+2] = (float)(rad * z / l);
            q[k*4+3] = 0.0f;
        }
        bm_cad_closest_desc d = {6u, 5u, 5u, 4u, 4u, nq, 5u, 24u, 1e-6f, BM_CAD_FLAG_SHARED_KNOTS};
        CHECK_OK(bm_cpu_cad_closest_point_f32(&d, ctrl, knots, knots, q, NULL,
                                              uv, pos, nrm, pid, iters, NULL, NULL),
                 "cp sph solve");
        double max_pe = 0.0, max_de = 0.0;
        for (uint32_t k = 0u; k < nq; k++) {
            double ql = sqrt((double)q[k*4]*q[k*4] + (double)q[k*4+1]*q[k*4+1] + (double)q[k*4+2]*q[k*4+2]);
            double ex[3] = {R * q[k*4]/ql, R * q[k*4+1]/ql, R * q[k*4+2]/ql};
            double pe = sqrt(pow(pos[k*4]-ex[0],2)+pow(pos[k*4+1]-ex[1],2)+pow(pos[k*4+2]-ex[2],2));
            max_pe = fmax(max_pe, pe);
            max_de = fmax(max_de, fabs((double)pos[k*4+3] - fabs(ql - R)));
        }
        CHECK(max_pe < 1e-4 && max_de < 1e-5, "cp sphere pe=%g de=%g", max_pe, max_de);
    }

    // 2. Exact analytical projection onto 9x9 rational torus + KKT orthogonality
    {
        const float ctr[3] = {0, 0, 0};
        const float R = 3.0f, r = 1.0f;
        float ctrl[81 * 4], ku[12], kv[12];
        CHECK_OK(bm_cad_make_torus_f32(ctr, R, r, ctrl, ku, kv), "cp torus");
        const uint32_t nq = 48u;
        float q[48 * 4], uv[48 * 2], pos[48 * 4];
        for (uint32_t k = 0u; k < nq; k++) {
            double th = 2.0 * M_PI * rng_u01(&rng);
            double ph = 2.0 * M_PI * rng_u01(&rng);
            double dr = r + (k & 1u ? 0.6 : -0.45);
            double rho = R + dr * cos(ph);
            q[k*4+0] = (float)(rho * cos(th));
            q[k*4+1] = (float)(rho * sin(th));
            q[k*4+2] = (float)(dr * sin(ph));
            q[k*4+3] = 0.0f;
        }
        bm_cad_closest_desc d = {1u, 9u, 9u, 2u, 2u, nq, 9u, 28u, 1e-6f, 0u};
        CHECK_OK(bm_cpu_cad_closest_point_f32(&d, ctrl, ku, kv, q, NULL, uv, pos,
                                              NULL, NULL, NULL, NULL, NULL),
                 "cp torus solve");
        double max_de = 0.0, max_kkt = 0.0;
        for (uint32_t k = 0u; k < nq; k++) {
            double rho = hypot((double)q[k*4], (double)q[k*4+1]);
            double ex_d = fabs(hypot(rho - R, (double)q[k*4+2]) - r);
            max_de = fmax(max_de, fabs((double)pos[k*4+3] - ex_d));
            double rS[3], rSu[3], rSv[3], a1[3], a2[3], a3[3], n1[3], ff[6], cv[4];
            ref_surf_eval_d(9u, 9u, 2u, 2u, ctrl, ku, kv, uv[k*2], uv[k*2+1],
                            rS, rSu, rSv, a1, a2, a3, n1, ff, cv);
            double rx = rS[0] - q[k*4], ry = rS[1] - q[k*4+1], rz = rS[2] - q[k*4+2];
            double gu = rx*rSu[0] + ry*rSu[1] + rz*rSu[2];
            double gv = rx*rSv[0] + ry*rSv[1] + rz*rSv[2];
            if (uv[k*2] > 1e-4f && uv[k*2] < 1.0f - 1e-4f) max_kkt = fmax(max_kkt, fabs(gu));
            if (uv[k*2+1] > 1e-4f && uv[k*2+1] < 1.0f - 1e-4f) max_kkt = fmax(max_kkt, fabs(gv));
        }
        CHECK(max_de < 1e-5 && max_kkt < 1e-4, "cp torus de=%g kkt=%g", max_de, max_kkt);
    }

    // 3. Global optimality vs brute-force 64x64 grid on wavy bicubic patch
    {
        float ctrl[6 * 6 * 4], ku[10], kv[10];
        make_clamped_knots(6u, 3u, ku);
        make_clamped_knots(6u, 3u, kv);
        for (uint32_t i = 0u; i < 6u; i++) {
            for (uint32_t j = 0u; j < 6u; j++) {
                float *p = ctrl + (size_t)(i * 6u + j) * 4u;
                p[0] = (float)i * 0.6f;
                p[1] = (float)j * 0.6f;
                p[2] = 0.8f * sinf((float)i * 1.4f) * cosf((float)j * 1.4f);
                p[3] = 1.0f;
            }
        }
        const uint32_t nq = 32u;
        float q[32 * 4], uv[32 * 2], pos[32 * 4];
        for (uint32_t k = 0u; k < nq; k++) {
            q[k*4+0] = (float)(3.5 * rng_u01(&rng) - 0.25);
            q[k*4+1] = (float)(3.5 * rng_u01(&rng) - 0.25);
            q[k*4+2] = (float)(1.8 * rng_sym(&rng));
            q[k*4+3] = 0.0f;
        }
        bm_cad_closest_desc d = {1u, 6u, 6u, 3u, 3u, nq, 9u, 28u, 1e-6f, 0u};
        CHECK_OK(bm_cpu_cad_closest_point_f32(&d, ctrl, ku, kv, q, NULL, uv, pos,
                                              NULL, NULL, NULL, NULL, NULL),
                 "cp wavy");
        for (uint32_t k = 0u; k < nq; k++) {
            double best_brute = 1e30;
            for (int iu = 0; iu <= 64; iu++) {
                for (int iv = 0; iv <= 64; iv++) {
                    double rS[3], s1[3], s2[3], s3[3], s4[3], s5[3], n1[3], ff[6], cv[4];
                    ref_surf_eval_d(6u, 6u, 3u, 3u, ctrl, ku, kv, iu / 64.0, iv / 64.0,
                                    rS, s1, s2, s3, s4, s5, n1, ff, cv);
                    double dd = sqrt(pow(rS[0]-q[k*4],2)+pow(rS[1]-q[k*4+1],2)+pow(rS[2]-q[k*4+2],2));
                    if (dd < best_brute) best_brute = dd;
                }
            }
            CHECK((double)pos[k*4+3] <= best_brute + 1e-4,
                  "cp wavy global opt k=%u ours=%g brute=%g", k, pos[k*4+3], best_brute);
        }
    }
}

static void test_cpu_pillar5_ray_nurbs(void)
{
    rng64 rng = {16105ull};
    // 1. Exact analytical Ray-Sphere against closed-form quadratic root
    {
        const float ctr[3] = {0.0f, 0.0f, 0.0f};
        const float R = 1.75f;
        float ctrl[6 * 25 * 4], knots[10];
        CHECK_OK(bm_cad_make_sphere_cube6_f32(ctr, R, ctrl, knots), "ray sph");
        const uint32_t nr = 64u;
        bm_cad_ray rays[64];
        bm_cad_ray_hit hits[64];
        for (uint32_t r = 0u; r < nr; r++) {
            const float ox = -5.0f;
            const float oy = 2.4f * rng_sym(&rng);
            const float oz = 2.4f * rng_sym(&rng);
            rays[r].org[0] = ox; rays[r].org[1] = oy; rays[r].org[2] = oz;
            rays[r].dir[0] = 1.0f;
            rays[r].dir[1] = (r < 8u) ? 0.0f : 0.08f * rng_sym(&rng); // include exact axis-aligned rays!
            rays[r].dir[2] = (r < 8u) ? 0.0f : 0.08f * rng_sym(&rng);
            rays[r].tmin = 1e-4f;
            rays[r].tmax = 100.0f;
        }
        // Add explicit -Inf slab edge cases: axis-aligned rays starting past the sphere!
        rays[0].org[0] = 5.0f; rays[0].org[1] = 0.0f; rays[0].org[2] = 0.0f;
        rays[0].dir[0] = 1.0f; rays[0].dir[1] = 0.0f; rays[0].dir[2] = 0.0f;
        rays[1].org[0] = 0.0f; rays[1].org[1] = 3.0f; rays[1].org[2] = 0.0f;
        rays[1].dir[0] = 0.0f; rays[1].dir[1] = 1.0f; rays[1].dir[2] = 0.0f;

        bm_cad_ray_desc rd = {6u, 5u, 5u, 4u, 4u, nr, 4u, 24u, 1e-5f, BM_CAD_FLAG_SHARED_KNOTS};
        CHECK_OK(bm_cpu_cad_ray_nurbs_f32(&rd, ctrl, knots, knots, rays, hits, NULL, NULL),
                 "ray sph trace");
        CHECK(hits[0].patch == BM_CAD_INVALID && hits[1].patch == BM_CAD_INVALID,
              "axis-aligned -Inf slab rays must miss");
        double max_dt = 0.0, max_dn = 0.0, max_res = 0.0;
        for (uint32_t r = 0u; r < nr; r++) {
            double o[3] = {rays[r].org[0], rays[r].org[1], rays[r].org[2]};
            double d[3] = {rays[r].dir[0], rays[r].dir[1], rays[r].dir[2]};
            double A = d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
            double B = 2.0*(o[0]*d[0]+o[1]*d[1]+o[2]*d[2]);
            double C = o[0]*o[0]+o[1]*o[1]+o[2]*o[2] - (double)R*R;
            double disc = B*B - 4.0*A*C;
            double t_ex = -1.0;
            if (disc >= 0.0) {
                double t0 = (-B - sqrt(disc)) / (2.0 * A);
                double t1 = (-B + sqrt(disc)) / (2.0 * A);
                if (t0 >= rays[r].tmin && t0 <= rays[r].tmax) t_ex = t0;
                else if (t1 >= rays[r].tmin && t1 <= rays[r].tmax) t_ex = t1;
            }
            // Skip razor-thin grazing within 1e-3 of silhouette
            if (disc > -1e-2 && disc < 1e-2) continue;
            if (t_ex < 0.0) {
                CHECK(hits[r].patch == BM_CAD_INVALID, "ray %u false hit", r);
            } else {
                CHECK(hits[r].patch != BM_CAD_INVALID, "ray %u missed sphere", r);
                if (hits[r].patch != BM_CAD_INVALID) {
                    max_dt = fmax(max_dt, fabs((double)hits[r].t - t_ex));
                    double px = o[0]+t_ex*d[0], py = o[1]+t_ex*d[1], pz = o[2]+t_ex*d[2];
                    double dn = sqrt(pow(hits[r].normal[0]-px/R,2)+pow(hits[r].normal[1]-py/R,2)+pow(hits[r].normal[2]-pz/R,2));
                    max_dn = fmax(max_dn, dn);
                    double res = sqrt(pow(o[0]+hits[r].t*d[0]-hits[r].pos[0],2)+
                                      pow(o[1]+hits[r].t*d[1]-hits[r].pos[1],2)+
                                      pow(o[2]+hits[r].t*d[2]-hits[r].pos[2],2));
                    max_res = fmax(max_res, res);
                }
            }
        }
        CHECK(max_dt < 1e-5 && max_dn < 1e-5 && max_res < 1e-5,
              "ray sphere dt=%g dn=%g res=%g", max_dt, max_dn, max_res);
    }

    // 2. Exact analytical Ray-Torus (4-root piercing + center hole miss!)
    {
        const float ctr[3] = {0, 0, 0};
        const float R = 2.5f, rm = 0.8f;
        float ctrl[81 * 4], ku[12], kv[12];
        CHECK_OK(bm_cad_make_torus_f32(ctr, R, rm, ctrl, ku, kv), "ray torus");
        bm_cad_ray rays[16];
        bm_cad_ray_hit hits[16];
        // Ray 0: straight through center hole along Z -> MUST MISS
        rays[0] = (bm_cad_ray){{0.0f, 0.0f, -5.0f}, 1e-4f, {0.0f, 0.0f, 1.0f}, 100.0f};
        // Rays 1..15: piercing rays hitting torus (including 4-root horizontal rays!)
        for (uint32_t r = 1u; r < 16u; r++) {
            double ang = 0.35 * (double)r;
            rays[r].org[0] = (float)(-6.0 * cos(ang));
            rays[r].org[1] = (float)(-6.0 * sin(ang));
            rays[r].org[2] = (float)(0.45 * sin((double)r));
            rays[r].dir[0] = (float)cos(ang);
            rays[r].dir[1] = (float)sin(ang);
            rays[r].dir[2] = (float)(-0.05 * sin((double)r));
            rays[r].tmin = 1e-4f;
            rays[r].tmax = 100.0f;
        }
        bm_cad_ray_desc rd = {1u, 9u, 9u, 2u, 2u, 16u, 8u, 28u, 1e-5f, 0u};
        CHECK_OK(bm_cpu_cad_ray_nurbs_f32(&rd, ctrl, ku, kv, rays, hits, NULL, NULL),
                 "ray torus trace");
        CHECK(hits[0].patch == BM_CAD_INVALID, "torus hole ray must miss");
        double max_dt = 0.0, max_res = 0.0;
        for (uint32_t r = 1u; r < 16u; r++) {
            double o[3] = {rays[r].org[0], rays[r].org[1], rays[r].org[2]};
            double d[3] = {rays[r].dir[0], rays[r].dir[1], rays[r].dir[2]};
            double t_ex = exact_ray_torus_t_d(o, d, R, rm, rays[r].tmin, rays[r].tmax);
            CHECK(t_ex > 0.0 && hits[r].patch == 0u, "torus ray %u hit", r);
            if (hits[r].patch == 0u && t_ex > 0.0) {
                max_dt = fmax(max_dt, fabs((double)hits[r].t - t_ex));
                double res = sqrt(pow(o[0]+hits[r].t*d[0]-hits[r].pos[0],2)+
                                  pow(o[1]+hits[r].t*d[1]-hits[r].pos[1],2)+
                                  pow(o[2]+hits[r].t*d[2]-hits[r].pos[2],2));
                max_res = fmax(max_res, res);
            }
        }
        CHECK(max_dt < 1e-5 && max_res < 1e-5, "ray torus dt=%g res=%g", max_dt, max_res);
    }
}

static void test_cpu_pillar6_csg_mc(void)
{
    // 1. Sphere (R=0.85) -> chi == 2, zero bad half-edges, |SDF(v)| < 1e-3 h, O(h^2) volume!
    {
        bm_cad_csg_op op;
        memset(&op, 0, sizeof op);
        op.opcode = BM_CAD_CSG_SPHERE;
        op.params[0] = 0.85f;
        const uint32_t dims[2] = {24u, 48u};
        double prev_ve = 1e9;
        for (int di = 0; di < 2; di++) {
            const uint32_t n = dims[di];
            const float h = 2.4f / (float)(n - 1u);
            const uint32_t mv = 200000u, mt = 400000u;
            float *sdf = (float *)malloc((size_t)n * n * n * sizeof(float));
            float *verts = (float *)malloc((size_t)mv * 4u * sizeof(float));
            float *nrms = (float *)malloc((size_t)mv * 4u * sizeof(float));
            uint32_t *idx = (uint32_t *)malloc((size_t)mt * 3u * sizeof(uint32_t));
            uint32_t cnts[2];
            bm_cad_csg_desc d = {n, n, n, 1u, {-1.2f, -1.2f, -1.2f}, {h, h, h},
                                 0.0f, mv, mt, 0u};
            CHECK_OK(bm_cpu_cad_csg_sdf_mc_f32(&d, &op, sdf, verts, nrms, idx,
                                               cnts, NULL, NULL),
                     "csg sphere");
            // Exact SDF parity vs double
            double max_sdf_e = 0.0;
            for (uint32_t iz = 0u; iz < n; iz++)
                for (uint32_t iy = 0u; iy < n; iy++)
                    for (uint32_t ix = 0u; ix < n; ix++) {
                        double ex = ref_csg_sdf_d(1u, &op, -1.2 + ix*h, -1.2 + iy*h, -1.2 + iz*h);
                        max_sdf_e = fmax(max_sdf_e, fabs((double)sdf[(iz*n+iy)*n+ix] - ex));
                    }
            CHECK(max_sdf_e < 1e-5, "csg sphere sdf err=%g", max_sdf_e);
            // Zero-crossing check
            double max_zc = 0.0;
            for (uint32_t v = 0u; v < cnts[0]; v++) {
                double sv = ref_csg_sdf_d(1u, &op, verts[v*4], verts[v*4+1], verts[v*4+2]);
                max_zc = fmax(max_zc, fabs(sv));
            }
            CHECK(max_zc < 1e-3 * h, "csg sphere zero-cross=%g (h=%g)", max_zc, h);
            int chi = 0; uint32_t bad_he = 0u; double area = 0.0, vol = 0.0;
            audit_closed_manifold(cnts[0], cnts[1], verts, idx, &chi, &bad_he, &area, &vol);
            CHECK(bad_he == 0u && chi == 2, "csg sphere manifold bad=%u chi=%d", bad_he, chi);
            const double ex_v = (4.0 / 3.0) * M_PI * pow(0.85, 3);
            const double ve = fabs(vol - ex_v) / ex_v;
            CHECK(ve < prev_ve, "csg sphere volume O(h^2) convergence ve=%g", ve);
            prev_ve = ve;
            free(sdf); free(verts); free(nrms); free(idx);
        }
        CHECK(prev_ve < 2e-3, "csg 40^3 sphere vol err=%g", prev_ve);
    }

    // 2. Torus -> chi == 0, AND complex RPN CSG tree with all primitives, Booleans & affine xform!
    {
        bm_cad_csg_op top;
        memset(&top, 0, sizeof top);
        top.opcode = BM_CAD_CSG_TORUS;
        top.params[0] = 0.75f; top.params[1] = 0.28f;
        const uint32_t n = 40u;
        const float h = 2.6f / (float)(n - 1u);
        const uint32_t mv = 100000u, mt = 200000u;
        float *verts = (float *)malloc((size_t)mv * 4u * sizeof(float));
        float *nrms = (float *)malloc((size_t)mv * 4u * sizeof(float));
        uint32_t *idx = (uint32_t *)malloc((size_t)mt * 3u * sizeof(uint32_t));
        uint32_t cnts[2];
        bm_cad_csg_desc d = {n, n, n, 1u, {-1.3f, -1.3f, -1.3f}, {h, h, h},
                             0.0f, mv, mt, 0u};
        CHECK_OK(bm_cpu_cad_csg_sdf_mc_f32(&d, &top, NULL, verts, nrms, idx,
                                           cnts, NULL, NULL),
                 "csg torus");
        int chi = 0; uint32_t bad_he = 0u; double area = 0.0, vol = 0.0;
        audit_closed_manifold(cnts[0], cnts[1], verts, idx, &chi, &bad_he, &area, &vol);
        CHECK(bad_he == 0u && chi == 0, "csg torus bad=%u chi=%d", bad_he, chi);
        const double ex_v = 2.0 * M_PI * M_PI * 0.75 * 0.28 * 0.28;
        CHECK(fabs(vol - ex_v) / ex_v < 1e-2, "csg torus vol=%g ex=%g", vol, ex_v);

        // Complex CSG: (sphere SMOOTH_UNION rotated rounded_box) DIFF cylinder,
        // plus test every primitive SDF against pure-double!
        bm_cad_csg_op ops[16];
        memset(ops, 0, sizeof ops);
        uint32_t k = 0u;
        ops[k].opcode = BM_CAD_CSG_SPHERE; ops[k].params[0] = 0.8f; k++;
        // Push 45-deg Z rotation + uniform scale 0.9
        const float cs = 0.70710678f;
        ops[k].opcode = BM_CAD_CSG_PUSH_XFORM;
        ops[k].params[0] = cs;  ops[k].params[1] = cs;  ops[k].params[2] = 0.0f; ops[k].params[3] = 0.0f;
        ops[k].params[4] = -cs; ops[k].params[5] = cs;  ops[k].params[6] = 0.0f; ops[k].params[7] = 0.0f;
        ops[k].params[8] = 0.0f;ops[k].params[9] = 0.0f;ops[k].params[10] = 1.0f;ops[k].params[11] = 0.0f;
        ops[k].params[12] = 0.9f; k++;
        ops[k].opcode = BM_CAD_CSG_ROUNDED_BOX;
        ops[k].params[0] = 0.45f; ops[k].params[1] = 0.45f; ops[k].params[2] = 0.45f; ops[k].params[3] = 0.1f; k++;
        ops[k].opcode = BM_CAD_CSG_POP_XFORM; k++;
        ops[k].opcode = BM_CAD_CSG_SMOOTH_UNION; ops[k].params[0] = 0.15f; k++;
        ops[k].opcode = BM_CAD_CSG_CYLINDER; ops[k].params[0] = 0.35f; ops[k].params[1] = 1.5f; k++;
        ops[k].opcode = BM_CAD_CSG_DIFF; k++;
        // Add capsule, cone, box, plane via smooth/exact Booleans
        ops[k].opcode = BM_CAD_CSG_CAPSULE; ops[k].params[0] = 0.15f; ops[k].params[1] = 0.3f; ops[k].params[4] = 0.6f; k++;
        ops[k].opcode = BM_CAD_CSG_UNION; k++;
        ops[k].opcode = BM_CAD_CSG_CONE; ops[k].params[0] = 0.3f; ops[k].params[1] = 0.6f; ops[k].params[5] = -0.6f; k++;
        ops[k].opcode = BM_CAD_CSG_SMOOTH_DIFF; ops[k].params[0] = 0.05f; k++;
        ops[k].opcode = BM_CAD_CSG_PLANE; ops[k].params[2] = 1.0f; ops[k].params[3] = -0.95f; k++;
        ops[k].opcode = BM_CAD_CSG_SMOOTH_INTER; ops[k].params[0] = 0.05f; k++;

        const uint32_t nc = 20u;
        const float hc = 2.6f / (float)(nc - 1u);
        float *sdfc = (float *)malloc((size_t)nc * nc * nc * sizeof(float));
        bm_cad_csg_desc dc = {nc, nc, nc, k, {-1.3f, -1.3f, -1.3f}, {hc, hc, hc},
                              0.0f, mv, mt, 0u};
        bm_cad_params p1 = {1u, 0u}, p10 = {10u, 0u};
        uint32_t c1[2], c10[2];
        CHECK_OK(bm_cpu_cad_csg_sdf_mc_f32(&dc, ops, sdfc, verts, nrms, idx, c10, &p10, NULL), "csg complex 10T");
        float *v1 = (float *)malloc((size_t)mv * 4u * sizeof(float));
        float *n1 = (float *)malloc((size_t)mv * 4u * sizeof(float));
        uint32_t *i1 = (uint32_t *)malloc((size_t)mt * 3u * sizeof(uint32_t));
        CHECK_OK(bm_cpu_cad_csg_sdf_mc_f32(&dc, ops, NULL, v1, n1, i1, c1, &p1, NULL), "csg complex 1T");
        CHECK(c1[0] == c10[0] && c1[1] == c10[1], "csg 1T==10T counts");
        CHECK(memcmp(i1, idx, (size_t)c1[1] * 3u * sizeof(uint32_t)) == 0, "csg 1T==10T indices");
        double max_se = 0.0;
        for (uint32_t iz = 0u; iz < nc; iz++)
            for (uint32_t iy = 0u; iy < nc; iy++)
                for (uint32_t ix = 0u; ix < nc; ix++) {
                    double ex = ref_csg_sdf_d(k, ops, -1.3 + ix*hc, -1.3 + iy*hc, -1.3 + iz*hc);
                    max_se = fmax(max_se, fabs((double)sdfc[(iz*nc+iy)*nc+ix] - ex));
                }
        CHECK(max_se < 1e-5, "csg complex sdf err=%g", max_se);
        free(sdfc); free(v1); free(n1); free(i1); free(verts); free(nrms); free(idx);
    }
}

typedef struct cpu_tsan_arg {
    int tid;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    const int tid = ((cpu_tsan_arg *)arg)->tid;
    const float ctr[3] = {0, 0, 0};
    float c_ctrl[9*4], c_kn[12], s_ctrl[6*25*4], s_kn[10];
    (void)bm_cad_make_circle_f32(ctr, 1.5f + 0.1f * tid, c_ctrl, c_kn);
    (void)bm_cad_make_sphere_cube6_f32(ctr, 1.2f, s_ctrl, s_kn);
    float u[32], pos[32*4], uv[32*2], q[32*4];
    for (int i = 0; i < 32; i++) {
        u[i] = (float)(i + 1) / 34.0f;
        uv[i*2] = u[i]; uv[i*2+1] = 1.0f - u[i];
        q[i*4] = 2.0f * cosf((float)i); q[i*4+1] = 2.0f * sinf((float)i);
        q[i*4+2] = 0.5f; q[i*4+3] = 0.0f;
    }
    bm_cad_curve_desc cd = {1u, 9u, 2u, 32u, 0u};
    bm_cad_surf_desc sd = {6u, 5u, 5u, 4u, 4u, 30u, BM_CAD_FLAG_SHARED_KNOTS};
    bm_cad_closest_desc cpd = {6u, 5u, 5u, 4u, 4u, 16u, 4u, 16u, 1e-5f, BM_CAD_FLAG_SHARED_KNOTS};
    bm_cad_params p2 = {2u, 0u};
    for (int it = 0; it < 4; it++) {
        CHECK_OK(bm_cpu_cad_curve_eval_f32(&cd, c_ctrl, c_kn, u, NULL, pos,
                                           NULL, NULL, NULL, NULL, NULL, &p2, NULL),
                 "tsan cpu curve");
        CHECK_OK(bm_cpu_cad_surf_eval_f32(&sd, s_ctrl, s_kn, s_kn, uv, NULL,
                                          pos, NULL, NULL, NULL, NULL, NULL,
                                          NULL, NULL, NULL, &p2, NULL),
                 "tsan cpu surf");
        CHECK_OK(bm_cpu_cad_closest_point_f32(&cpd, s_ctrl, s_kn, s_kn, q, NULL,
                                              uv, pos, NULL, NULL, NULL, &p2, NULL),
                 "tsan cpu cp");
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0,
              "pthread_create cpu");
    }
    for (int i = 0; i < 4; i++) (void)pthread_join(th[i], NULL);
}

static void test_cpu_audit_hardening(void)
{
    // 1. Descriptor NONFINITE > RANGE priority across tess, closest, ray, csg
    {
        bm_cad_tess_desc td = {0u, 5u, 5u, 4u, 4u, NAN, 2u, 64u, 100u, 100u, 0u};
        CHECK(bm_cad_tess_desc_check(&td) == BM_ERR_NONFINITE, "tess desc NONFINITE > RANGE");
        bm_cad_closest_desc cpd = {0u, 5u, 5u, 4u, 4u, 0u, 4u, 16u, NAN, 0u};
        CHECK(bm_cad_closest_desc_check(&cpd) == BM_ERR_NONFINITE, "cp desc NONFINITE > RANGE");
        bm_cad_ray_desc rd = {0u, 5u, 5u, 4u, 4u, 0u, 4u, 16u, NAN, 0u};
        CHECK(bm_cad_ray_desc_check(&rd) == BM_ERR_NONFINITE, "ray desc NONFINITE > RANGE");
        bm_cad_csg_desc csg = {1u, 1u, 1u, 0u, {0.0f, 0.0f, 0.0f}, {-1.0f, 1.0f, 1.0f}, NAN, 0u, 0u, 0u};
        CHECK(bm_cad_csg_desc_check(&csg) == BM_ERR_NONFINITE, "csg desc NONFINITE > RANGE");
    }

    // 2. Extreme knot domains [0, 1e10] and [0, 1e-10] on rational circle & sphere
    const float kscales[2] = {1.0e10f, 1.0e-10f};
    for (int ki = 0; ki < 2; ki++) {
        const float ks = kscales[ki];
        const float z3[3] = {0.0f, 0.0f, 0.0f};
        float ctrl[9 * 4], kn[12];
        CHECK_OK(bm_cad_make_circle_f32(z3, 2.0f, ctrl, kn), "kscale circ");
        for (int i = 0; i < 12; i++) kn[i] *= ks;
        float u[4] = {0.1f * ks, 0.35f * ks, 0.65f * ks, 0.9f * ks};
        float pos[16], kap[4];
        bm_cad_curve_desc cd = {1u, 9u, 2u, 4u, 0u};
        CHECK_OK(bm_cpu_cad_curve_eval_f32(&cd, ctrl, kn, u, NULL, pos, NULL,
                                           NULL, NULL, kap, NULL, NULL, NULL),
                 "kscale circ eval");
        for (int i = 0; i < 4; i++) {
            CHECK(isfinite(kap[i]) && fabs((double)kap[i] - 0.5) < 1e-4,
                  "kscale=%g circ kap=%g", (double)ks, (double)kap[i]);
        }

        float sctrl[6 * 25 * 4], skn[10];
        CHECK_OK(bm_cad_make_sphere_cube6_f32(z3, 2.0f, sctrl, skn), "kscale sph");
        for (int i = 0; i < 10; i++) skn[i] *= ks;
        float uv[12] = {0.3f * ks, 0.4f * ks, 0.6f * ks, 0.5f * ks, 0.5f * ks, 0.5f * ks,
                        0.2f * ks, 0.7f * ks, 0.7f * ks, 0.3f * ks, 0.4f * ks, 0.6f * ks};
        float spos[24], snrm[24], scurv[24];
        bm_cad_surf_desc sd = {6u, 5u, 5u, 4u, 4u, 6u, BM_CAD_FLAG_SHARED_KNOTS};
        CHECK_OK(bm_cpu_cad_surf_eval_f32(&sd, sctrl, skn, skn, uv, NULL, spos,
                                          snrm, NULL, NULL, NULL, NULL, NULL,
                                          NULL, scurv, NULL, NULL),
                 "kscale sph eval");
        for (int i = 0; i < 6; i++) {
            CHECK(isfinite(scurv[i * 4]) && isfinite(scurv[i * 4 + 1]) &&
                      fabs((double)scurv[i * 4] - 0.25) < 1e-4 &&
                      fabs((double)scurv[i * 4 + 1] + 0.5) < 1e-4,
                  "kscale=%g sph K=%g H=%g", (double)ks, (double)scurv[i * 4],
                  (double)scurv[i * 4 + 1]);
        }
    }

    // 3. Wide weight ratio across single span (w0 = 1e-20f, w1..w3 = 1e20f) at u=0
    {
        float ctrl[4 * 4] = {
            1.0f, 2.0f, 3.0f, 1.0e-20f,
            2.0f, 0.0f, 0.0f, 1.0e20f,
            3.0f, 1.0f, 0.0f, 1.0e20f,
            4.0f, 0.0f, 1.0f, 1.0e20f};
        float kn[8] = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        float u[2] = {0.0f, 1.0f};
        float pos[8];
        bm_cad_curve_desc cd = {1u, 4u, 3u, 2u, 0u};
        CHECK_OK(bm_cpu_cad_curve_eval_f32(&cd, ctrl, kn, u, NULL, pos, NULL,
                                           NULL, NULL, NULL, NULL, NULL, NULL),
                 "wide weight curve eval");
        CHECK(fabsf(pos[0] - 1.0f) < 1e-5f && fabsf(pos[1] - 2.0f) < 1e-5f &&
                  fabsf(pos[2] - 3.0f) < 1e-5f,
              "wide weight curve u=0 pos=(%g,%g,%g)", pos[0], pos[1], pos[2]);

        float sctrl[16 * 4];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                float *q = sctrl + (i * 4 + j) * 4;
                q[0] = (float)i + 1.0f; q[1] = (float)j + 2.0f; q[2] = 3.0f;
                q[3] = (i == 0 && j == 0) ? 1.0e-20f : 1.0e20f;
            }
        }
        float uv[4] = {0.0f, 0.0f, 1.0f, 1.0f};
        bm_cad_surf_desc sd = {1u, 4u, 4u, 3u, 3u, 2u, 0u};
        CHECK_OK(bm_cpu_cad_surf_eval_f32(&sd, sctrl, kn, kn, uv, NULL, pos,
                                          NULL, NULL, NULL, NULL, NULL, NULL,
                                          NULL, NULL, NULL, NULL),
                 "wide weight surf eval");
        CHECK(fabsf(pos[0] - 1.0f) < 1e-5f && fabsf(pos[1] - 2.0f) < 1e-5f &&
                  fabsf(pos[2] - 3.0f) < 1e-5f,
              "wide weight surf uv=(0,0) pos=(%g,%g,%g)", pos[0], pos[1], pos[2]);
    }

    // 4. Extreme-scale CSG cone (r = 1e-18f and 1e18f) — no k2x^2 + k2y^2 overflow/underflow
    const float cscales[2] = {1.0e-18f, 1.0e18f};
    for (int ci = 0; ci < 2; ci++) {
        const float sc = cscales[ci];
        bm_cad_csg_op op;
        memset(&op, 0, sizeof op);
        op.opcode = BM_CAD_CSG_CONE;
        op.params[0] = 0.6f * sc;
        op.params[1] = 1.2f * sc;
        const float h = 2.0f * sc / 7.0f;
        float sdf[8 * 8 * 8];
        float verts[4096 * 4], nrms[4096 * 4];
        uint32_t idx[8192 * 3], cnts[2];
        bm_cad_csg_desc d = {8u, 8u, 8u, 1u, {-sc, -sc, -sc}, {h, h, h},
                             0.0f, 4096u, 8192u, 0u};
        CHECK_OK(bm_cpu_cad_csg_sdf_mc_f32(&d, &op, sdf, verts, nrms, idx,
                                           cnts, NULL, NULL),
                 "ext cone sc=%g", (double)sc);
        CHECK(cnts[0] > 0u && cnts[1] > 0u, "ext cone mesh non-empty");
        for (int k = 0; k < 512; k++) CHECK(isfinite(sdf[k]), "ext cone sdf finite");
    }

    // 5. Adversarial exponentially clustered 256-patch Ray-NURBS BVH (guarantees depth < 64)
    {
        const uint32_t np = 256u;
        float *ctrl = (float *)malloc((size_t)np * 16u * 4u * sizeof(float));
        float kn[8] = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        for (uint32_t p = 0u; p < np; p++) {
            const float ox = (p < 80u) ? ldexpf(1.0f, (int)p - 60) : (float)p * 0.001f;
            for (uint32_t i = 0u; i < 4u; i++) {
                for (uint32_t j = 0u; j < 4u; j++) {
                    float *q = ctrl + ((size_t)p * 16u + i * 4u + j) * 4u;
                    q[0] = ox + (float)i * 0.0001f;
                    q[1] = (float)j * 0.5f;
                    q[2] = (float)p * 0.1f;
                    q[3] = 1.0f;
                }
            }
        }
        bm_cad_ray rays[2];
        // Hit patch 0 (deepest clustered patch at ox = 2^-60) and patch 255!
        rays[0] = (bm_cad_ray){{ldexpf(1.0f, -60) + 0.00015f, 0.75f, -1.0f},
                               1e-4f, {0.0f, 0.0f, 1.0f}, 100.0f};
        rays[1] = (bm_cad_ray){{255.0f * 0.001f + 0.00015f, 0.75f, 30.0f},
                               1e-4f, {0.0f, 0.0f, -1.0f}, 100.0f};
        bm_cad_ray_hit hits[2];
        bm_cad_ray_desc rd = {np, 4u, 4u, 3u, 3u, 2u, 2u, 16u, 1e-5f,
                              BM_CAD_FLAG_SHARED_KNOTS};
        CHECK_OK(bm_cpu_cad_ray_nurbs_f32(&rd, ctrl, kn, kn, rays, hits, NULL, NULL),
                 "adversarial bvh cpu");
        CHECK(hits[0].patch == 0u && hits[1].patch == 255u,
              "adversarial bvh hits (%u, %u)", hits[0].patch, hits[1].patch);
        free(ctrl);
    }
}


// ---------------------------------------------------------------------------
// Hardware GPU / AUTO / HETERO Test Suite (`test_cad hw`)
// ---------------------------------------------------------------------------

static id<MTLBuffer> hw_new_sh(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> hw_new_sh_copy(id<MTLDevice> dev, const void *src, size_t bytes)
{
    id<MTLBuffer> b = hw_new_sh(dev, bytes);
    if (b != nil && src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    return b;
}

static id<MTLBuffer> hw_new_priv(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                            options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> hw_upload_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    const void *src, size_t bytes)
{
    id<MTLBuffer> st = hw_new_sh_copy(dev, src, bytes);
    id<MTLBuffer> pr = hw_new_priv(dev, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:st sourceOffset:0 toBuffer:pr destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return pr;
}

static void hw_readback_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> pr, void *dst, size_t bytes)
{
    id<MTLBuffer> st = hw_new_sh(dev, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pr sourceOffset:0 toBuffer:st destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, st.contents, bytes);
}

static id<MTLBuffer> hw_new_guarded(id<MTLDevice> dev, size_t off, size_t pay,
                                    size_t tail, const void *init_src)
{
    id<MTLBuffer> b = hw_new_sh(dev, off + pay + tail);
    memset(b.contents, 0xA5, off + pay + tail);
    if (init_src != NULL && pay > 0u) {
        memcpy((uint8_t *)b.contents + off, init_src, pay);
    }
    return b;
}

static void hw_check_guarded(id<MTLBuffer> b, size_t off, size_t pay,
                             size_t tail, const char *tag)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) {
            CHECK(0, "%s leading canary byte %zu corrupted (0x%02x)", tag, i, p[i]);
            return;
        }
    }
    for (size_t i = 0u; i < tail; i++) {
        if (p[off + pay + i] != 0xA5u) {
            CHECK(0, "%s trailing canary byte %zu corrupted (0x%02x)", tag, i,
                  p[off + pay + i]);
            return;
        }
    }
}

static void test_hw_create_and_validation(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *ctx = NULL;
    CHECK_OK(bm_gpu_cad_create(NULL, (__bridge void *)q, BM_CAD_GPU, &ctx, msg, sizeof msg),
             "create default dev");
    bm_gpu_cad_free(ctx); ctx = NULL;
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, NULL, BM_CAD_GPU, &ctx, msg, sizeof msg),
             "create default queue");
    bm_gpu_cad_free(ctx); ctx = NULL;
    CHECK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_GPU, NULL, msg, sizeof msg) == BM_ERR_ARG,
          "create null out");
    CHECK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, (bm_cad_mode)99, &ctx, msg, sizeof msg) == BM_ERR_ARG,
          "create bad mode");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_HETERO, &ctx, msg, sizeof msg),
             "create hetero");
    CHECK(bm_gpu_cad_set_split(NULL, 0.5f) == BM_ERR_ARG, "set_split null");
    CHECK(bm_gpu_cad_set_split(ctx, -0.1f) == BM_ERR_ARG, "set_split neg");
    CHECK(bm_gpu_cad_set_split(ctx, 1.0f) == BM_ERR_ARG, "set_split one");
    CHECK(bm_gpu_cad_set_split(ctx, NAN) == BM_ERR_ARG, "set_split nan");
    CHECK_OK(bm_gpu_cad_set_split(ctx, 0.5f), "set_split 0.5");
    CHECK_OK(bm_gpu_cad_set_split(ctx, 0.0f), "set_split 0.0 auto");
    bm_gpu_cad_free(ctx);
    bm_gpu_cad_free(NULL);
}

static void test_hw_pillar1_curves(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *g_gpu = NULL, *g_auto = NULL, *g_het = NULL, *g_cpu = NULL;
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_GPU, &g_gpu, msg, sizeof msg), "gpu");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_AUTO, &g_auto, msg, sizeof msg), "auto");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_HETERO, &g_het, msg, sizeof msg), "het");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_CPU, &g_cpu, msg, sizeof msg), "cpu");

    // 1. Degree 1..7 batched rational curve parity across CPU / GPU / AUTO / HETERO (0.01/0.5/0.99)
    rng64 rng = {16111ull};
    const uint32_t ne = 256u;
    const uint32_t p = 5u, nc = 10u, ncurv = 4u;
    float *ctrl = (float *)malloc((size_t)ncurv * nc * 4u * sizeof(float));
    float *kn = (float *)malloc((size_t)(nc + p + 1u) * sizeof(float));
    float *u = (float *)malloc((size_t)ne * sizeof(float));
    make_clamped_knots(nc, p, kn);
    for (uint32_t c = 0u; c < ncurv; c++) {
        for (uint32_t i = 0u; i < nc; i++) {
            float *pt = ctrl + (size_t)(c * nc + i) * 4u;
            pt[0] = (float)i * 0.5f + 0.1f * (float)c;
            pt[1] = sinf((float)i * 0.7f + (float)c) * 1.4f;
            pt[2] = cosf((float)i * 0.5f - (float)c) * 1.2f;
            pt[3] = 0.6f + 0.8f * (float)rng_u01(&rng);
        }
    }
    for (uint32_t k = 0u; k < ne; k++) u[k] = (float)(0.02 + 0.96 * rng_u01(&rng));

    float *ref_pos = (float *)malloc((size_t)ne * 4u * sizeof(float));
    float *ref_d1 = (float *)malloc((size_t)ne * 4u * sizeof(float));
    float *ref_d2 = (float *)malloc((size_t)ne * 4u * sizeof(float));
    float *ref_t = (float *)malloc((size_t)ne * 4u * sizeof(float));
    float *ref_k = (float *)malloc((size_t)ne * sizeof(float));
    float *ref_tau = (float *)malloc((size_t)ne * sizeof(float));
    bm_cad_curve_desc cd = {ncurv, nc, p, ne, BM_CAD_FLAG_SHARED_KNOTS};
    CHECK_OK(bm_cpu_cad_curve_eval_f32(&cd, ctrl, kn, u, NULL, ref_pos, ref_d1,
                                       ref_d2, ref_t, ref_k, ref_tau, NULL, NULL),
             "hw curve cpu ref");

    id<MTLBuffer> b_ctrl = hw_new_sh_copy(dev, ctrl, (size_t)ncurv * nc * 16u);
    id<MTLBuffer> b_kn = hw_new_sh_copy(dev, kn, (size_t)(nc + p + 1u) * 4u);
    id<MTLBuffer> b_u = hw_new_sh_copy(dev, u, (size_t)ne * 4u);
    id<MTLBuffer> b_pos = hw_new_sh(dev, (size_t)ne * 16u);
    id<MTLBuffer> b_d1 = hw_new_sh(dev, (size_t)ne * 16u);
    id<MTLBuffer> b_d2 = hw_new_sh(dev, (size_t)ne * 16u);
    id<MTLBuffer> b_t = hw_new_sh(dev, (size_t)ne * 16u);
    id<MTLBuffer> b_k = hw_new_sh(dev, (size_t)ne * 4u);
    id<MTLBuffer> b_tau = hw_new_sh(dev, (size_t)ne * 4u);

    bm_gpu_cad *ctxs[6] = {g_cpu, g_gpu, g_auto, g_het, g_het, g_het};
    const float splits[6] = {0.0f, 0.0f, 0.0f, 0.01f, 0.50f, 0.99f};
    for (int m = 0; m < 6; m++) {
        if (m >= 3) CHECK_OK(bm_gpu_cad_set_split(g_het, splits[m]), "curve split");
        memset(b_pos.contents, 0, (size_t)ne * 16u);
        bm_cad_info inf;
        CHECK_OK(bm_gpu_cad_curve_eval_f32(
                     ctxs[m], &cd, (__bridge void *)b_ctrl, (__bridge void *)b_kn,
                     (__bridge void *)b_u, NULL, (__bridge void *)b_pos,
                     (__bridge void *)b_d1, (__bridge void *)b_d2,
                     (__bridge void *)b_t, (__bridge void *)b_k,
                     (__bridge void *)b_tau, NULL, &inf),
                 "hw curve eval m=%d", m);
        CHECK(isfinite(inf.output_rms) && isfinite(inf.output_peak), "hw curve info finite");
        const float *gp = (const float *)b_pos.contents;
        const float *gk = (const float *)b_k.contents;
        const float *gt = (const float *)b_tau.contents;
        double ep = 0, np = 0, ek = 0, nk = 0, et = 0, nt = 0;
        for (uint32_t k = 0u; k < ne; k++) {
            for (int c = 0; c < 3; c++) {
                double d = gp[k*4+c] - ref_pos[k*4+c]; ep += d*d; np += ref_pos[k*4+c]*ref_pos[k*4+c];
            }
            double dk = gk[k] - ref_k[k]; ek += dk*dk; nk += ref_k[k]*ref_k[k];
            double dt = gt[k] - ref_tau[k]; et += dt*dt; nt += ref_tau[k]*ref_tau[k];
        }
        CHECK(sqrt(ep / fmax(np, 1e-30)) < 1e-5 &&
              sqrt(ek / fmax(nk, 1e-30)) < 1e-5 &&
              sqrt(et / fmax(nt, 1e-30)) < 1e-4,
              "hw curve m=%d parity pos=%g k=%g tau=%g", m,
              sqrt(ep/fmax(np,1e-30)), sqrt(ek/fmax(nk,1e-30)), sqrt(et/fmax(nt,1e-30)));
    }

    // Unaligned tiny count on HETERO -> clean whole-device fallback (n = 5)
    {
        bm_cad_curve_desc cd_sm = {1u, nc, p, 5u, BM_CAD_FLAG_SHARED_KNOTS};
        CHECK_OK(bm_gpu_cad_set_split(g_het, 0.5f), "curve sm split");
        CHECK_OK(bm_gpu_cad_curve_eval_f32(
                     g_het, &cd_sm, (__bridge void *)b_ctrl, (__bridge void *)b_kn,
                     (__bridge void *)b_u, NULL, (__bridge void *)b_pos,
                     NULL, NULL, NULL, (__bridge void *)b_k, NULL, NULL, NULL),
                 "hw curve het unaligned");
        const float *gp = (const float *)b_pos.contents;
        for (uint32_t k = 0u; k < 5u; k++)
            for (int c = 0; c < 3; c++)
                CHECK(fabsf(gp[k*4+c] - ref_pos[k*4+c]) < 1e-4f, "curve sm match");
    }

    // Extreme scale (1e-18f and 1e18f) on Metal GPU
    const float scales[2] = {1.0e-18f, 1.0e18f};
    for (int si = 0; si < 2; si++) {
        const float R = scales[si];
        float c9[9*4], k12[12], ue[8] = {0.05f, 0.17f, 0.31f, 0.44f, 0.58f, 0.72f, 0.86f, 0.95f};
        const float z3[3] = {0, 0, 0};
        CHECK_OK(bm_cad_make_circle_f32(z3, R, c9, k12), "hw ext circ");
        id<MTLBuffer> bc = hw_new_sh_copy(dev, c9, sizeof c9);
        id<MTLBuffer> bk = hw_new_sh_copy(dev, k12, sizeof k12);
        id<MTLBuffer> bu = hw_new_sh_copy(dev, ue, sizeof ue);
        id<MTLBuffer> bp = hw_new_sh(dev, 8u * 16u);
        id<MTLBuffer> bkap = hw_new_sh(dev, 8u * 4u);
        bm_cad_curve_desc cde = {1u, 9u, 2u, 8u, 0u};
        bm_cad_info inf;
        CHECK_OK(bm_gpu_cad_curve_eval_f32(
                     g_gpu, &cde, (__bridge void *)bc, (__bridge void *)bk,
                     (__bridge void *)bu, NULL, (__bridge void *)bp, NULL, NULL,
                     NULL, (__bridge void *)bkap, NULL, NULL, &inf),
                 "hw ext circ gpu");
        CHECK(isfinite(inf.output_rms) && isfinite(inf.output_peak), "hw ext circ info");
        const float *gp = (const float *)bp.contents;
        const float *gk = (const float *)bkap.contents;
        for (int k = 0; k < 8; k++) {
            double r = sqrt((double)gp[k*4]*gp[k*4] + (double)gp[k*4+1]*gp[k*4+1] + (double)gp[k*4+2]*gp[k*4+2]);
            CHECK(isfinite(gk[k]) && fabs(r / (double)R - 1.0) < 1e-5,
                  "hw ext circ R=%g r/R=%g", (double)R, r / (double)R);
            CHECK(fabs((double)gk[k] * (double)R - 1.0) < 1e-5,
                  "hw ext circ R=%g kap*R=%g", (double)R, (double)gk[k] * (double)R);
        }
    }

    free(ctrl); free(kn); free(u); free(ref_pos); free(ref_d1); free(ref_d2);
    free(ref_t); free(ref_k); free(ref_tau);
    bm_gpu_cad_free(g_gpu); bm_gpu_cad_free(g_auto); bm_gpu_cad_free(g_het); bm_gpu_cad_free(g_cpu);
}

static void test_hw_pillar2_surfaces(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *g_gpu = NULL, *g_auto = NULL, *g_het = NULL, *g_cpu = NULL;
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_GPU, &g_gpu, msg, sizeof msg), "surf gpu");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_AUTO, &g_auto, msg, sizeof msg), "surf auto");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_HETERO, &g_het, msg, sizeof msg), "surf het");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_CPU, &g_cpu, msg, sizeof msg), "surf cpu");

    // 6-patch Cobb rational sphere (R=2.5) across CPU, GPU, AUTO, HETERO (0.01/0.5/0.99)
    const float ctr[3] = {0.5f, -0.25f, 1.0f};
    const float R = 2.5f;
    float ctrl[6 * 25 * 4], kn[10];
    CHECK_OK(bm_cad_make_sphere_cube6_f32(ctr, R, ctrl, kn), "hw surf sph");
    const uint32_t ne = 384u;
    float *uv = (float *)malloc((size_t)ne * 2u * sizeof(float));
    rng64 rng = {16122ull};
    for (uint32_t k = 0u; k < ne; k++) {
        uv[k*2+0] = (float)(0.05 + 0.9 * rng_u01(&rng));
        uv[k*2+1] = (float)(0.05 + 0.9 * rng_u01(&rng));
    }
    float *rpos = (float *)malloc((size_t)ne * 4u * sizeof(float));
    float *rnrm = (float *)malloc((size_t)ne * 4u * sizeof(float));
    float *rcurv = (float *)malloc((size_t)ne * 4u * sizeof(float));
    bm_cad_surf_ff *rff = (bm_cad_surf_ff *)malloc((size_t)ne * sizeof(bm_cad_surf_ff));
    bm_cad_surf_desc sd = {6u, 5u, 5u, 4u, 4u, ne, BM_CAD_FLAG_SHARED_KNOTS};
    CHECK_OK(bm_cpu_cad_surf_eval_f32(&sd, ctrl, kn, kn, uv, NULL, rpos, rnrm,
                                      NULL, NULL, NULL, NULL, NULL, rff, rcurv,
                                      NULL, NULL),
             "hw surf cpu ref");

    id<MTLBuffer> b_ctrl = hw_new_sh_copy(dev, ctrl, sizeof ctrl);
    id<MTLBuffer> b_kn = hw_new_sh_copy(dev, kn, sizeof kn);
    id<MTLBuffer> b_uv = hw_new_sh_copy(dev, uv, (size_t)ne * 8u);
    id<MTLBuffer> b_pos = hw_new_sh(dev, (size_t)ne * 16u);
    id<MTLBuffer> b_nrm = hw_new_sh(dev, (size_t)ne * 16u);
    id<MTLBuffer> b_ff = hw_new_sh(dev, (size_t)ne * sizeof(bm_cad_surf_ff));
    id<MTLBuffer> b_curv = hw_new_sh(dev, (size_t)ne * 16u);

    bm_gpu_cad *ctxs[6] = {g_cpu, g_gpu, g_auto, g_het, g_het, g_het};
    const float splits[6] = {0.0f, 0.0f, 0.0f, 0.01f, 0.50f, 0.99f};
    for (int m = 0; m < 6; m++) {
        if (m >= 3) CHECK_OK(bm_gpu_cad_set_split(g_het, splits[m]), "surf split");
        bm_cad_info inf;
        CHECK_OK(bm_gpu_cad_surf_eval_f32(
                     ctxs[m], &sd, (__bridge void *)b_ctrl, (__bridge void *)b_kn,
                     (__bridge void *)b_kn, (__bridge void *)b_uv, NULL,
                     (__bridge void *)b_pos, (__bridge void *)b_nrm, NULL, NULL,
                     NULL, NULL, NULL, (__bridge void *)b_ff,
                     (__bridge void *)b_curv, NULL, &inf),
                 "hw surf eval m=%d", m);
        const float *gp = (const float *)b_pos.contents;
        const float *gn = (const float *)b_nrm.contents;
        const float *gc = (const float *)b_curv.contents;
        double ep = 0, np = 0, en = 0, ec = 0, nc = 0;
        for (uint32_t k = 0u; k < ne; k++) {
            for (int c = 0; c < 3; c++) {
                double d = gp[k*4+c] - rpos[k*4+c]; ep += d*d; np += rpos[k*4+c]*rpos[k*4+c];
                double dn = gn[k*4+c] - rnrm[k*4+c]; en += dn*dn;
            }
            for (int c = 0; c < 4; c++) {
                double dc = gc[k*4+c] - rcurv[k*4+c]; ec += dc*dc; nc += rcurv[k*4+c]*rcurv[k*4+c];
            }
        }
        CHECK(sqrt(ep / np) < 1e-5 && sqrt(en / ne) < 1e-5 && sqrt(ec / nc) < 1e-5,
              "hw surf m=%d parity pos=%g nrm=%g curv=%g", m,
              sqrt(ep/np), sqrt(en/ne), sqrt(ec/nc));
    }

    // Extreme scale (1e-18f and 1e18f) rational sphere on GPU
    const float scales[2] = {1.0e-18f, 1.0e18f};
    for (int si = 0; si < 2; si++) {
        const float Re = scales[si];
        const float z3[3] = {0, 0, 0};
        float ec[6*25*4], ek[10], euv[12] = {0.2f, 0.3f, 0.7f, 0.4f, 0.5f, 0.5f,
                                             0.1f, 0.8f, 0.6f, 0.2f, 0.4f, 0.9f};
        CHECK_OK(bm_cad_make_sphere_cube6_f32(z3, Re, ec, ek), "hw ext sph");
        id<MTLBuffer> bc = hw_new_sh_copy(dev, ec, sizeof ec);
        id<MTLBuffer> bk = hw_new_sh_copy(dev, ek, sizeof ek);
        id<MTLBuffer> bu = hw_new_sh_copy(dev, euv, sizeof euv);
        id<MTLBuffer> bp = hw_new_sh(dev, 6u * 16u);
        id<MTLBuffer> bn = hw_new_sh(dev, 6u * 16u);
        id<MTLBuffer> bcv = hw_new_sh(dev, 6u * 16u);
        bm_cad_surf_desc sde = {6u, 5u, 5u, 4u, 4u, 6u, BM_CAD_FLAG_SHARED_KNOTS};
        bm_cad_info inf;
        CHECK_OK(bm_gpu_cad_surf_eval_f32(
                     g_gpu, &sde, (__bridge void *)bc, (__bridge void *)bk,
                     (__bridge void *)bk, (__bridge void *)bu, NULL,
                     (__bridge void *)bp, (__bridge void *)bn, NULL, NULL, NULL,
                     NULL, NULL, NULL, (__bridge void *)bcv, NULL, &inf),
                 "hw ext sph gpu");
        CHECK(isfinite(inf.output_rms) && isfinite(inf.output_peak), "hw ext sph info");
        const float *gp = (const float *)bp.contents;
        const float *gc = (const float *)bcv.contents;
        for (int k = 0; k < 6; k++) {
            double r = sqrt((double)gp[k*4]*gp[k*4]+(double)gp[k*4+1]*gp[k*4+1]+(double)gp[k*4+2]*gp[k*4+2]);
            CHECK(isfinite(gc[k*4]) && isfinite(gc[k*4+1]), "hw ext sph finite");
            CHECK(fabs(r / (double)Re - 1.0) < 1e-5, "hw ext sph r/R");
            CHECK(fabs((double)gc[k*4] * (double)Re * (double)Re - 1.0) < 1e-4, "hw ext sph K*R^2");
            CHECK(fabs((double)gc[k*4+1] * (double)Re + 1.0) < 1e-4, "hw ext sph H*R");
        }
    }

    free(uv); free(rpos); free(rnrm); free(rcurv); free(rff);
    bm_gpu_cad_free(g_gpu); bm_gpu_cad_free(g_auto); bm_gpu_cad_free(g_het); bm_gpu_cad_free(g_cpu);
}

static void test_hw_pillar3_tessellate(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *g_gpu = NULL, *g_auto = NULL;
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_GPU, &g_gpu, msg, sizeof msg), "tess gpu");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_AUTO, &g_auto, msg, sizeof msg), "tess auto");

    const float ctr[3] = {0, 0, 0};
    const float R = 2.0f;
    float ctrl[6 * 25 * 4], kn[10];
    CHECK_OK(bm_cad_make_sphere_cube6_f32(ctr, R, ctrl, kn), "hw tess sph");

    const uint32_t mv = 100000u, mt = 200000u;
    float *cv = (float *)malloc((size_t)mv * 16u);
    float *cn = (float *)malloc((size_t)mv * 16u);
    uint32_t *ci = (uint32_t *)malloc((size_t)mt * 12u);
    uint32_t ccnt[2];
    bm_cad_tess_desc td = {6u, 5u, 5u, 4u, 4u, 0.01f, 2u, 256u, mv, mt, BM_CAD_FLAG_SHARED_KNOTS};
    CHECK_OK(bm_cpu_cad_surf_tessellate_f32(&td, ctrl, kn, kn, cv, cn, NULL, ci, NULL, ccnt, NULL, NULL),
             "hw tess cpu");

    id<MTLBuffer> b_ctrl = hw_new_sh_copy(dev, ctrl, sizeof ctrl);
    id<MTLBuffer> b_kn = hw_new_sh_copy(dev, kn, sizeof kn);
    id<MTLBuffer> b_v = hw_new_sh(dev, (size_t)mv * 16u);
    id<MTLBuffer> b_n = hw_new_sh(dev, (size_t)mv * 16u);
    id<MTLBuffer> b_uv = hw_new_sh(dev, (size_t)mv * 8u);
    id<MTLBuffer> b_i = hw_new_sh(dev, (size_t)mt * 12u);
    id<MTLBuffer> b_pd = hw_new_sh(dev, 6u * 8u);
    id<MTLBuffer> b_cnt = hw_new_sh(dev, 8u);

    bm_gpu_cad *ctxs[2] = {g_gpu, g_auto};
    for (int m = 0; m < 2; m++) {
        bm_cad_info inf;
        CHECK_OK(bm_gpu_cad_surf_tessellate_f32(
                     ctxs[m], &td, (__bridge void *)b_ctrl, (__bridge void *)b_kn,
                     (__bridge void *)b_kn, (__bridge void *)b_v, (__bridge void *)b_n,
                     (__bridge void *)b_uv, (__bridge void *)b_i, (__bridge void *)b_pd,
                     (__bridge void *)b_cnt, NULL, &inf),
                 "hw tess m=%d", m);
        const uint32_t *gc = (const uint32_t *)b_cnt.contents;
        CHECK(gc[0] == ccnt[0] && gc[1] == ccnt[1],
              "hw tess m=%d counts gpu=(%u,%u) cpu=(%u,%u)", m, gc[0], gc[1], ccnt[0], ccnt[1]);
        CHECK(memcmp(b_i.contents, ci, (size_t)ccnt[1] * 12u) == 0, "hw tess m=%d indices exact", m);
        const float *gv = (const float *)b_v.contents;
        const float *gn = (const float *)b_n.contents;
        double ev = 0, nv = 0, en = 0;
        for (uint32_t k = 0u; k < ccnt[0]; k++) {
            for (int c = 0; c < 3; c++) {
                double d = gv[k*4+c] - cv[k*4+c]; ev += d*d; nv += cv[k*4+c]*cv[k*4+c];
                double dn = gn[k*4+c] - cn[k*4+c]; en += dn*dn;
            }
        }
        CHECK(sqrt(ev / nv) < 1e-5 && sqrt(en / ccnt[0]) < 1e-5,
              "hw tess m=%d parity v=%g n=%g", m, sqrt(ev/nv), sqrt(en/ccnt[0]));
    }

    free(cv); free(cn); free(ci);
    bm_gpu_cad_free(g_gpu); bm_gpu_cad_free(g_auto);
}

static void test_hw_pillar4_closest_point(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *g_gpu = NULL, *g_auto = NULL, *g_het = NULL;
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_GPU, &g_gpu, msg, sizeof msg), "cp gpu");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_AUTO, &g_auto, msg, sizeof msg), "cp auto");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_HETERO, &g_het, msg, sizeof msg), "cp het");

    const float ctr[3] = {0, 0, 0};
    const float R = 3.0f, r = 1.0f;
    float ctrl[81 * 4], ku[12], kv[12];
    CHECK_OK(bm_cad_make_torus_f32(ctr, R, r, ctrl, ku, kv), "hw cp torus");
    const uint32_t nq = 128u;
    float *qq = (float *)malloc((size_t)nq * 4u * sizeof(float));
    rng64 rng = {16144ull};
    for (uint32_t k = 0u; k < nq; k++) {
        double th = 2.0 * M_PI * rng_u01(&rng);
        double ph = 2.0 * M_PI * rng_u01(&rng);
        double dr = r + ((k & 1u) ? 0.55 : -0.45);
        double rho = R + dr * cos(ph);
        qq[k*4+0] = (float)(rho * cos(th));
        qq[k*4+1] = (float)(rho * sin(th));
        qq[k*4+2] = (float)(dr * sin(ph));
        qq[k*4+3] = 0.0f;
    }
    float *rpos = (float *)malloc((size_t)nq * 4u * sizeof(float));
    float *ruv = (float *)malloc((size_t)nq * 2u * sizeof(float));
    bm_cad_closest_desc cd = {1u, 9u, 9u, 2u, 2u, nq, 9u, 28u, 1e-6f, 0u};
    CHECK_OK(bm_cpu_cad_closest_point_f32(&cd, ctrl, ku, kv, qq, NULL, ruv, rpos,
                                          NULL, NULL, NULL, NULL, NULL),
             "hw cp cpu");

    id<MTLBuffer> b_ctrl = hw_new_sh_copy(dev, ctrl, sizeof ctrl);
    id<MTLBuffer> b_ku = hw_new_sh_copy(dev, ku, sizeof ku);
    id<MTLBuffer> b_kv = hw_new_sh_copy(dev, kv, sizeof kv);
    id<MTLBuffer> b_q = hw_new_sh_copy(dev, qq, (size_t)nq * 16u);
    id<MTLBuffer> b_uv = hw_new_sh(dev, (size_t)nq * 8u);
    id<MTLBuffer> b_pos = hw_new_sh(dev, (size_t)nq * 16u);
    id<MTLBuffer> b_nrm = hw_new_sh(dev, (size_t)nq * 16u);
    id<MTLBuffer> b_po = hw_new_sh(dev, (size_t)nq * 4u);
    id<MTLBuffer> b_it = hw_new_sh(dev, (size_t)nq * 4u);

    bm_gpu_cad *ctxs[5] = {g_gpu, g_auto, g_het, g_het, g_het};
    const float splits[5] = {0.0f, 0.0f, 0.01f, 0.50f, 0.99f};
    for (int m = 0; m < 5; m++) {
        if (m >= 2) CHECK_OK(bm_gpu_cad_set_split(g_het, splits[m]), "cp split");
        bm_cad_info inf;
        CHECK_OK(bm_gpu_cad_closest_point_f32(
                     ctxs[m], &cd, (__bridge void *)b_ctrl, (__bridge void *)b_ku,
                     (__bridge void *)b_kv, (__bridge void *)b_q, NULL,
                     (__bridge void *)b_uv, (__bridge void *)b_pos,
                     (__bridge void *)b_nrm, (__bridge void *)b_po,
                     (__bridge void *)b_it, NULL, &inf),
                 "hw cp m=%d", m);
        const float *gp = (const float *)b_pos.contents;
        double max_de = 0.0;
        for (uint32_t k = 0u; k < nq; k++) {
            double rho = hypot((double)qq[k*4], (double)qq[k*4+1]);
            double ex_d = fabs(hypot(rho - R, (double)qq[k*4+2]) - r);
            max_de = fmax(max_de, fabs((double)gp[k*4+3] - ex_d));
        }
        CHECK(max_de < 1e-4, "hw cp m=%d torus dist err=%g", m, max_de);
    }

    free(qq); free(rpos); free(ruv);
    bm_gpu_cad_free(g_gpu); bm_gpu_cad_free(g_auto); bm_gpu_cad_free(g_het);
}

static void test_hw_pillar5_ray_nurbs(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *g_gpu = NULL, *g_auto = NULL, *g_het = NULL;
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_GPU, &g_gpu, msg, sizeof msg), "ray gpu");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_AUTO, &g_auto, msg, sizeof msg), "ray auto");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_HETERO, &g_het, msg, sizeof msg), "ray het");

    const float ctr[3] = {0, 0, 0};
    const float R = 1.75f;
    float ctrl[6 * 25 * 4], kn[10];
    CHECK_OK(bm_cad_make_sphere_cube6_f32(ctr, R, ctrl, kn), "hw ray sph");
    const uint32_t nr = 128u;
    bm_cad_ray *rays = (bm_cad_ray *)malloc((size_t)nr * sizeof(bm_cad_ray));
    bm_cad_ray_hit *rhits = (bm_cad_ray_hit *)malloc((size_t)nr * sizeof(bm_cad_ray_hit));
    rng64 rng = {16155ull};
    for (uint32_t r = 0u; r < nr; r++) {
        rays[r].org[0] = -5.0f;
        rays[r].org[1] = 2.4f * rng_sym(&rng);
        rays[r].org[2] = 2.4f * rng_sym(&rng);
        rays[r].dir[0] = 1.0f;
        rays[r].dir[1] = (r < 8u) ? 0.0f : 0.07f * rng_sym(&rng);
        rays[r].dir[2] = (r < 8u) ? 0.0f : 0.07f * rng_sym(&rng);
        rays[r].tmin = 1e-4f;
        rays[r].tmax = 100.0f;
    }
    rays[0] = (bm_cad_ray){{5.0f, 0.0f, 0.0f}, 1e-4f, {1.0f, 0.0f, 0.0f}, 100.0f};
    rays[1] = (bm_cad_ray){{0.0f, 3.0f, 0.0f}, 1e-4f, {0.0f, 1.0f, 0.0f}, 100.0f};

    bm_cad_ray_desc rd = {6u, 5u, 5u, 4u, 4u, nr, 4u, 24u, 1e-5f, BM_CAD_FLAG_SHARED_KNOTS};
    CHECK_OK(bm_cpu_cad_ray_nurbs_f32(&rd, ctrl, kn, kn, rays, rhits, NULL, NULL), "hw ray cpu");

    id<MTLBuffer> b_ctrl = hw_new_sh_copy(dev, ctrl, sizeof ctrl);
    id<MTLBuffer> b_kn = hw_new_sh_copy(dev, kn, sizeof kn);
    id<MTLBuffer> b_rays = hw_new_sh_copy(dev, rays, (size_t)nr * sizeof(bm_cad_ray));
    id<MTLBuffer> b_hits = hw_new_sh(dev, (size_t)nr * sizeof(bm_cad_ray_hit));

    bm_gpu_cad *ctxs[5] = {g_gpu, g_auto, g_het, g_het, g_het};
    const float splits[5] = {0.0f, 0.0f, 0.01f, 0.50f, 0.99f};
    for (int m = 0; m < 5; m++) {
        if (m >= 2) CHECK_OK(bm_gpu_cad_set_split(g_het, splits[m]), "ray split");
        bm_cad_info inf;
        CHECK_OK(bm_gpu_cad_ray_nurbs_f32(
                     ctxs[m], &rd, (__bridge void *)b_ctrl, (__bridge void *)b_kn,
                     (__bridge void *)b_kn, (__bridge void *)b_rays,
                     (__bridge void *)b_hits, NULL, &inf),
                 "hw ray m=%d", m);
        const bm_cad_ray_hit *gh = (const bm_cad_ray_hit *)b_hits.contents;
        CHECK(gh[0].patch == BM_CAD_INVALID && gh[1].patch == BM_CAD_INVALID,
              "hw ray m=%d -Inf axis slab miss", m);
        double max_dt = 0.0;
        for (uint32_t r = 0u; r < nr; r++) {
            CHECK((gh[r].patch == BM_CAD_INVALID) == (rhits[r].patch == BM_CAD_INVALID),
                  "hw ray m=%d ray %u hit/miss mismatch", m, r);
            if (gh[r].patch != BM_CAD_INVALID && rhits[r].patch != BM_CAD_INVALID) {
                max_dt = fmax(max_dt, fabs((double)gh[r].t - (double)rhits[r].t));
            }
        }
        CHECK(max_dt < 1e-4, "hw ray m=%d dt=%g", m, max_dt);
    }

    free(rays); free(rhits);
    bm_gpu_cad_free(g_gpu); bm_gpu_cad_free(g_auto); bm_gpu_cad_free(g_het);
}

static void test_hw_pillar6_csg_mc(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *g_gpu = NULL, *g_auto = NULL;
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_GPU, &g_gpu, msg, sizeof msg), "csg gpu");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_AUTO, &g_auto, msg, sizeof msg), "csg auto");

    bm_cad_csg_op ops[5];
    memset(ops, 0, sizeof ops);
    ops[0].opcode = BM_CAD_CSG_SPHERE; ops[0].params[0] = 0.85f;
    ops[1].opcode = BM_CAD_CSG_CYLINDER; ops[1].params[0] = 0.35f; ops[1].params[1] = 1.5f;
    ops[2].opcode = BM_CAD_CSG_DIFF;
    const uint32_t n = 32u;
    const float h = 2.4f / (float)(n - 1u);
    const uint32_t mv = 200000u, mt = 400000u;
    float *csdf = (float *)malloc((size_t)n * n * n * sizeof(float));
    float *cv = (float *)malloc((size_t)mv * 16u);
    float *cn = (float *)malloc((size_t)mv * 16u);
    uint32_t *ci = (uint32_t *)malloc((size_t)mt * 12u);
    uint32_t ccnt[2];
    bm_cad_csg_desc d = {n, n, n, 3u, {-1.2f, -1.2f, -1.2f}, {h, h, h}, 0.0f, mv, mt, 0u};
    CHECK_OK(bm_cpu_cad_csg_sdf_mc_f32(&d, ops, csdf, cv, cn, ci, ccnt, NULL, NULL), "hw csg cpu");

    id<MTLBuffer> b_ops = hw_new_sh_copy(dev, ops, 3u * sizeof(bm_cad_csg_op));
    id<MTLBuffer> b_sdf = hw_new_sh(dev, (size_t)n * n * n * 4u);
    id<MTLBuffer> b_v = hw_new_sh(dev, (size_t)mv * 16u);
    id<MTLBuffer> b_n = hw_new_sh(dev, (size_t)mv * 16u);
    id<MTLBuffer> b_i = hw_new_sh(dev, (size_t)mt * 12u);
    id<MTLBuffer> b_cnt = hw_new_sh(dev, 8u);

    bm_gpu_cad *ctxs[2] = {g_gpu, g_auto};
    for (int m = 0; m < 2; m++) {
        bm_cad_info inf;
        CHECK_OK(bm_gpu_cad_csg_sdf_mc_f32(
                     ctxs[m], &d, (__bridge void *)b_ops, (__bridge void *)b_sdf,
                     (__bridge void *)b_v, (__bridge void *)b_n, (__bridge void *)b_i,
                     (__bridge void *)b_cnt, NULL, &inf),
                 "hw csg m=%d", m);
        const uint32_t *gc = (const uint32_t *)b_cnt.contents;
        CHECK(gc[0] == ccnt[0] && gc[1] == ccnt[1],
              "hw csg m=%d exact counts gpu=(%u,%u) cpu=(%u,%u)", m, gc[0], gc[1], ccnt[0], ccnt[1]);
        CHECK(memcmp(b_i.contents, ci, (size_t)ccnt[1] * 12u) == 0, "hw csg m=%d exact indices", m);
        const float *gsdf = (const float *)b_sdf.contents;
        double msdf = 0.0;
        for (size_t k = 0u; k < (size_t)n * n * n; k++)
            msdf = fmax(msdf, fabs((double)gsdf[k] - (double)csdf[k]));
        CHECK(msdf < 1e-5, "hw csg m=%d sdf diff=%g", m, msdf);
        int chi = 0; uint32_t bad = 0u; double area = 0.0, vol = 0.0;
        audit_closed_manifold(gc[0], gc[1], (const float *)b_v.contents,
                              (const uint32_t *)b_i.contents, &chi, &bad, &area, &vol);
        CHECK(bad == 0u && chi == 0, "hw csg m=%d sphere-minus-cyl bad=%u chi=%d", m, bad, chi);
    }

    free(csdf); free(cv); free(cn); free(ci);
    bm_gpu_cad_free(g_gpu); bm_gpu_cad_free(g_auto);
}


static void test_hw_status_priority(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *ctxs[3] = {NULL, NULL, NULL};
    const bm_cad_mode modes[3] = {BM_CAD_GPU, BM_CAD_AUTO, BM_CAD_HETERO};
    for (int i = 0; i < 3; i++) {
        CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, modes[i], &ctxs[i], msg, sizeof msg),
                 "prio create %d", i);
    }

    const float z3[3] = {0, 0, 0};
    float ctrl[9 * 4], kn[12], u[64];
    CHECK_OK(bm_cad_make_circle_f32(z3, 1.0f, ctrl, kn), "prio circ");
    for (int i = 0; i < 64; i++) u[i] = (float)i / 63.0f;

    // 1. Both non-finite (NaN in u) AND range error (w <= 0) -> MUST return BM_ERR_NONFINITE!
    float ctrl_both[9 * 4], u_both[64];
    memcpy(ctrl_both, ctrl, sizeof ctrl);
    memcpy(u_both, u, sizeof u);
    ctrl_both[0 * 4 + 3] = -1.0f; // RANGE
    u_both[5] = NAN;              // NONFINITE

    // 2. Only range error (w <= 0) -> MUST return BM_ERR_RANGE!
    id<MTLBuffer> b_cb = hw_new_sh_copy(dev, ctrl_both, sizeof ctrl_both);
    id<MTLBuffer> b_kn = hw_new_sh_copy(dev, kn, sizeof kn);
    id<MTLBuffer> b_ub = hw_new_sh_copy(dev, u_both, sizeof u_both);
    id<MTLBuffer> b_uok = hw_new_sh_copy(dev, u, sizeof u);
    id<MTLBuffer> b_pos = hw_new_sh(dev, 64u * 16u);
    bm_cad_curve_desc cd = {1u, 9u, 2u, 64u, 0u};

    for (int i = 0; i < 3; i++) {
        for (int with_info = 0; with_info < 2; with_info++) {
            bm_cad_info inf;
            bm_cad_info *ip = with_info ? &inf : NULL;
            CHECK(bm_gpu_cad_curve_eval_f32(
                      ctxs[i], &cd, (__bridge void *)b_cb, (__bridge void *)b_kn,
                      (__bridge void *)b_ub, NULL, (__bridge void *)b_pos,
                      NULL, NULL, NULL, NULL, NULL, NULL, ip) == BM_ERR_NONFINITE,
                  "hw prio mode=%d info=%d nonfinite>range", i, with_info);
            CHECK(bm_gpu_cad_curve_eval_f32(
                      ctxs[i], &cd, (__bridge void *)b_cb, (__bridge void *)b_kn,
                      (__bridge void *)b_uok, NULL, (__bridge void *)b_pos,
                      NULL, NULL, NULL, NULL, NULL, NULL, ip) == BM_ERR_RANGE,
                  "hw prio mode=%d info=%d range", i, with_info);
        }
    }

    // 3. Also test via _encode summary_buf status_code (1.0f == NONFINITE, 2.0f == RANGE)!
    {
        id<MTLBuffer> b_sum1 = hw_new_sh(dev, 16u);
        id<MTLBuffer> b_sum2 = hw_new_sh(dev, 16u);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK_OK(bm_gpu_cad_curve_eval_f32_encode(
                     ctxs[0], (__bridge void *)cb, &cd, (__bridge void *)b_cb, 0u,
                     (__bridge void *)b_kn, 0u, (__bridge void *)b_ub, 0u, NULL, 0u,
                     (__bridge void *)b_pos, 0u, NULL, 0u, NULL, 0u, NULL, 0u,
                     NULL, 0u, NULL, 0u, (__bridge void *)b_sum1, 0u),
                 "enc prio 1");
        CHECK_OK(bm_gpu_cad_curve_eval_f32_encode(
                     ctxs[0], (__bridge void *)cb, &cd, (__bridge void *)b_cb, 0u,
                     (__bridge void *)b_kn, 0u, (__bridge void *)b_uok, 0u, NULL, 0u,
                     (__bridge void *)b_pos, 0u, NULL, 0u, NULL, 0u, NULL, 0u,
                     NULL, 0u, NULL, 0u, (__bridge void *)b_sum2, 0u),
                 "enc prio 2");
        [cb commit];
        [cb waitUntilCompleted];
        const float *s1 = (const float *)b_sum1.contents;
        const float *s2 = (const float *)b_sum2.contents;
        CHECK(s1[3] == 1.0f && s2[3] == 2.0f, "enc summary status s1=%g s2=%g",
              (double)s1[3], (double)s2[3]);
    }

    for (int i = 0; i < 3; i++) bm_gpu_cad_free(ctxs[i]);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *ctxs[4] = {NULL, NULL, NULL, NULL};
    const bm_cad_mode modes[4] = {BM_CAD_CPU, BM_CAD_HETERO, BM_CAD_GPU, BM_CAD_AUTO};
    for (int i = 0; i < 4; i++) {
        CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, modes[i], &ctxs[i], msg, sizeof msg),
                 "priv create %d", i);
    }

    const float z3[3] = {0, 0, 0};
    // Curve data
    float c_ctrl[9*4], c_kn[12], c_u[32];
    CHECK_OK(bm_cad_make_circle_f32(z3, 2.0f, c_ctrl, c_kn), "priv circ");
    for (int i = 0; i < 32; i++) c_u[i] = (float)i / 31.0f;
    id<MTLBuffer> pc_ctrl = hw_upload_priv(dev, q, c_ctrl, sizeof c_ctrl);
    id<MTLBuffer> pc_kn = hw_upload_priv(dev, q, c_kn, sizeof c_kn);
    id<MTLBuffer> pc_u = hw_upload_priv(dev, q, c_u, sizeof c_u);
    id<MTLBuffer> pc_pos = hw_new_priv(dev, 32u * 16u);
    bm_cad_curve_desc cd = {1u, 9u, 2u, 32u, 0u};

    // Surface / tess / closest / ray data (6-patch sphere)
    float s_ctrl[6*25*4], s_kn[10], s_uv[24], s_q[32];
    CHECK_OK(bm_cad_make_sphere_cube6_f32(z3, 1.5f, s_ctrl, s_kn), "priv sph");
    for (int i = 0; i < 12; i++) { s_uv[i*2] = 0.25f; s_uv[i*2+1] = 0.65f; }
    for (int i = 0; i < 8; i++) {
        s_q[i*4] = 3.0f; s_q[i*4+1] = 0.2f * i; s_q[i*4+2] = 0.1f * i; s_q[i*4+3] = 0.0f;
    }
    bm_cad_ray rays[8];
    for (int i = 0; i < 8; i++) {
        rays[i] = (bm_cad_ray){{-4.0f, 0.1f * i, 0.05f * i}, 1e-4f, {1.0f, 0.0f, 0.0f}, 20.0f};
    }
    id<MTLBuffer> ps_ctrl = hw_upload_priv(dev, q, s_ctrl, sizeof s_ctrl);
    id<MTLBuffer> ps_kn = hw_upload_priv(dev, q, s_kn, sizeof s_kn);
    id<MTLBuffer> ps_uv = hw_upload_priv(dev, q, s_uv, sizeof s_uv);
    id<MTLBuffer> ps_pos = hw_new_priv(dev, 12u * 16u);
    id<MTLBuffer> ps_nrm = hw_new_priv(dev, 12u * 16u);
    bm_cad_surf_desc sd = {6u, 5u, 5u, 4u, 4u, 12u, BM_CAD_FLAG_SHARED_KNOTS};

    id<MTLBuffer> pt_v = hw_new_priv(dev, 8192u * 16u);
    id<MTLBuffer> pt_n = hw_new_priv(dev, 8192u * 16u);
    id<MTLBuffer> pt_i = hw_new_priv(dev, 16384u * 12u);
    id<MTLBuffer> pt_c = hw_new_priv(dev, 8u);
    bm_cad_tess_desc td = {6u, 5u, 5u, 4u, 4u, 0.05f, 2u, 64u, 8192u, 16384u, BM_CAD_FLAG_SHARED_KNOTS};

    id<MTLBuffer> pq_in = hw_upload_priv(dev, q, s_q, sizeof s_q);
    id<MTLBuffer> pq_uv = hw_new_priv(dev, 8u * 8u);
    id<MTLBuffer> pq_pos = hw_new_priv(dev, 8u * 16u);
    bm_cad_closest_desc cpd = {6u, 5u, 5u, 4u, 4u, 8u, 4u, 16u, 1e-5f, BM_CAD_FLAG_SHARED_KNOTS};

    id<MTLBuffer> pr_in = hw_upload_priv(dev, q, rays, sizeof rays);
    id<MTLBuffer> pr_out = hw_new_priv(dev, 8u * sizeof(bm_cad_ray_hit));
    bm_cad_ray_desc rd = {6u, 5u, 5u, 4u, 4u, 8u, 4u, 20u, 1e-5f, BM_CAD_FLAG_SHARED_KNOTS};

    // CSG data
    bm_cad_csg_op op;
    memset(&op, 0, sizeof op);
    op.opcode = BM_CAD_CSG_SPHERE; op.params[0] = 0.7f;
    id<MTLBuffer> pg_op = hw_upload_priv(dev, q, &op, sizeof op);
    id<MTLBuffer> pg_v = hw_new_priv(dev, 16384u * 16u);
    id<MTLBuffer> pg_n = hw_new_priv(dev, 16384u * 16u);
    id<MTLBuffer> pg_i = hw_new_priv(dev, 32768u * 12u);
    id<MTLBuffer> pg_c = hw_new_priv(dev, 8u);
    bm_cad_csg_desc csg = {16u, 16u, 16u, 1u, {-1.0f, -1.0f, -1.0f},
                           {2.0f/15.0f, 2.0f/15.0f, 2.0f/15.0f}, 0.0f, 16384u, 32768u, 0u};

    for (int m = 0; m < 4; m++) {
        const bm_status expect = (m < 2) ? BM_ERR_ARG : BM_OK;
        bm_cad_info inf;
        CHECK(bm_gpu_cad_curve_eval_f32(
                  ctxs[m], &cd, (__bridge void *)pc_ctrl, (__bridge void *)pc_kn,
                  (__bridge void *)pc_u, NULL, (__bridge void *)pc_pos, NULL, NULL,
                  NULL, NULL, NULL, NULL, &inf) == expect,
              "priv curve m=%d", m);
        CHECK(bm_gpu_cad_surf_eval_f32(
                  ctxs[m], &sd, (__bridge void *)ps_ctrl, (__bridge void *)ps_kn,
                  (__bridge void *)ps_kn, (__bridge void *)ps_uv, NULL,
                  (__bridge void *)ps_pos, (__bridge void *)ps_nrm, NULL, NULL,
                  NULL, NULL, NULL, NULL, NULL, NULL, &inf) == expect,
              "priv surf m=%d", m);
        CHECK(bm_gpu_cad_surf_tessellate_f32(
                  ctxs[m], &td, (__bridge void *)ps_ctrl, (__bridge void *)ps_kn,
                  (__bridge void *)ps_kn, (__bridge void *)pt_v, (__bridge void *)pt_n,
                  NULL, (__bridge void *)pt_i, NULL, (__bridge void *)pt_c, NULL, &inf) == expect,
              "priv tess m=%d", m);
        CHECK(bm_gpu_cad_closest_point_f32(
                  ctxs[m], &cpd, (__bridge void *)ps_ctrl, (__bridge void *)ps_kn,
                  (__bridge void *)ps_kn, (__bridge void *)pq_in, NULL,
                  (__bridge void *)pq_uv, (__bridge void *)pq_pos, NULL, NULL,
                  NULL, NULL, &inf) == expect,
              "priv cp m=%d", m);
        CHECK(bm_gpu_cad_ray_nurbs_f32(
                  ctxs[m], &rd, (__bridge void *)ps_ctrl, (__bridge void *)ps_kn,
                  (__bridge void *)ps_kn, (__bridge void *)pr_in,
                  (__bridge void *)pr_out, NULL, &inf) == expect,
              "priv ray m=%d", m);
        CHECK(bm_gpu_cad_csg_sdf_mc_f32(
                  ctxs[m], &csg, (__bridge void *)pg_op, NULL, (__bridge void *)pg_v,
                  (__bridge void *)pg_n, (__bridge void *)pg_i, (__bridge void *)pg_c,
                  NULL, &inf) == expect,
              "priv csg m=%d", m);
        if (expect == BM_OK) {
            float pos_rb[32 * 4];
            hw_readback_priv(dev, q, pc_pos, pos_rb, sizeof pos_rb);
            double r0 = hypot(pos_rb[0], pos_rb[1]);
            CHECK(fabs(r0 - 2.0) < 1e-4, "priv readback circle r=%g", r0);
            uint32_t cnt_rb[2];
            hw_readback_priv(dev, q, pg_c, cnt_rb, sizeof cnt_rb);
            CHECK(cnt_rb[0] > 50u && cnt_rb[1] > 100u, "priv readback csg counts (%u,%u)",
                  cnt_rb[0], cnt_rb[1]);
            CHECK(inf.total_verts == cnt_rb[0] && inf.total_tris == cnt_rb[1],
                  "priv csg info exact counts info=(%u,%u) rb=(%u,%u)",
                  inf.total_verts, inf.total_tris, cnt_rb[0], cnt_rb[1]);
            uint32_t tcnt_rb[2];
            hw_readback_priv(dev, q, pt_c, tcnt_rb, sizeof tcnt_rb);
            bm_cad_info tinf;
            CHECK_OK(bm_gpu_cad_surf_tessellate_f32(
                         ctxs[m], &td, (__bridge void *)ps_ctrl, (__bridge void *)ps_kn,
                         (__bridge void *)ps_kn, (__bridge void *)pt_v, (__bridge void *)pt_n,
                         NULL, (__bridge void *)pt_i, NULL, (__bridge void *)pt_c, NULL, &tinf),
                     "priv tess info recheck m=%d", m);
            CHECK(tinf.total_verts == tcnt_rb[0] && tinf.total_tris == tcnt_rb[1] &&
                      tinf.total_verts > 0u,
                  "priv tess info exact counts info=(%u,%u) rb=(%u,%u)",
                  tinf.total_verts, tinf.total_tris, tcnt_rb[0], tcnt_rb[1]);
        }
    }

    for (int i = 0; i < 4; i++) bm_gpu_cad_free(ctxs[i]);
}

static void test_hw_single_cb_encode_and_inflight(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *ctx = NULL;
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_GPU, &ctx, msg, sizeof msg), "enc create");

    const size_t off4 = 4u;
    const size_t tail = 64u;
    const float z3[3] = {0, 0, 0};

    // Prepare all 6 ops at off4=4u between 0xA5 guard canaries!
    float c_ctrl[9*4], c_kn[12], c_u[32];
    CHECK_OK(bm_cad_make_circle_f32(z3, 2.0f, c_ctrl, c_kn), "enc circ");
    for (int i = 0; i < 32; i++) c_u[i] = (float)i / 31.0f;
    id<MTLBuffer> b_cctrl = hw_new_guarded(dev, off4, sizeof c_ctrl, tail, c_ctrl);
    id<MTLBuffer> b_ckn = hw_new_guarded(dev, off4, sizeof c_kn, tail, c_kn);
    id<MTLBuffer> b_cu = hw_new_guarded(dev, off4, sizeof c_u, tail, c_u);
    id<MTLBuffer> b_cpos = hw_new_guarded(dev, off4, 32u * 16u, tail, NULL);
    id<MTLBuffer> b_ckap = hw_new_guarded(dev, off4, 32u * 4u, tail, NULL);
    id<MTLBuffer> b_csum = hw_new_guarded(dev, off4, 16u, tail, NULL);
    bm_cad_curve_desc cd = {1u, 9u, 2u, 32u, 0u};

    float s_ctrl[6*25*4], s_kn[10], s_uv[24], s_q[32];
    CHECK_OK(bm_cad_make_sphere_cube6_f32(z3, 1.5f, s_ctrl, s_kn), "enc sph");
    for (int i = 0; i < 12; i++) { s_uv[i*2] = 0.3f; s_uv[i*2+1] = 0.6f; }
    for (int i = 0; i < 8; i++) {
        s_q[i*4] = 3.0f; s_q[i*4+1] = 0.2f * i; s_q[i*4+2] = 0.0f; s_q[i*4+3] = 0.0f;
    }
    bm_cad_ray rays[8];
    for (int i = 0; i < 8; i++)
        rays[i] = (bm_cad_ray){{-4.0f, 0.1f * i, 0.0f}, 1e-4f, {1.0f, 0.0f, 0.0f}, 20.0f};

    id<MTLBuffer> b_sctrl = hw_new_guarded(dev, off4, sizeof s_ctrl, tail, s_ctrl);
    id<MTLBuffer> b_skn = hw_new_guarded(dev, off4, sizeof s_kn, tail, s_kn);
    id<MTLBuffer> b_suv = hw_new_guarded(dev, off4, sizeof s_uv, tail, s_uv);
    id<MTLBuffer> b_spos = hw_new_guarded(dev, off4, 12u * 16u, tail, NULL);
    id<MTLBuffer> b_snrm = hw_new_guarded(dev, off4, 12u * 16u, tail, NULL);
    id<MTLBuffer> b_scurv = hw_new_guarded(dev, off4, 12u * 16u, tail, NULL);
    id<MTLBuffer> b_ssum = hw_new_guarded(dev, off4, 16u, tail, NULL);
    bm_cad_surf_desc sd = {6u, 5u, 5u, 4u, 4u, 12u, BM_CAD_FLAG_SHARED_KNOTS};

    id<MTLBuffer> b_tv = hw_new_guarded(dev, off4, 8192u * 16u, tail, NULL);
    id<MTLBuffer> b_tn = hw_new_guarded(dev, off4, 8192u * 16u, tail, NULL);
    id<MTLBuffer> b_ti = hw_new_guarded(dev, off4, 16384u * 12u, tail, NULL);
    id<MTLBuffer> b_tc = hw_new_guarded(dev, off4, 8u, tail, NULL);
    id<MTLBuffer> b_tsum = hw_new_guarded(dev, off4, 16u, tail, NULL);
    bm_cad_tess_desc td = {6u, 5u, 5u, 4u, 4u, 0.05f, 2u, 64u, 8192u, 16384u, BM_CAD_FLAG_SHARED_KNOTS};

    id<MTLBuffer> b_qin = hw_new_guarded(dev, off4, sizeof s_q, tail, s_q);
    id<MTLBuffer> b_quv = hw_new_guarded(dev, off4, 8u * 8u, tail, NULL);
    id<MTLBuffer> b_qpos = hw_new_guarded(dev, off4, 8u * 16u, tail, NULL);
    id<MTLBuffer> b_qsum = hw_new_guarded(dev, off4, 16u, tail, NULL);
    bm_cad_closest_desc cpd = {6u, 5u, 5u, 4u, 4u, 8u, 4u, 16u, 1e-5f, BM_CAD_FLAG_SHARED_KNOTS};

    id<MTLBuffer> b_rin = hw_new_guarded(dev, off4, sizeof rays, tail, rays);
    id<MTLBuffer> b_rout = hw_new_guarded(dev, off4, 8u * sizeof(bm_cad_ray_hit), tail, NULL);
    id<MTLBuffer> b_rsum = hw_new_guarded(dev, off4, 16u, tail, NULL);
    bm_cad_ray_desc rd = {6u, 5u, 5u, 4u, 4u, 8u, 4u, 20u, 1e-5f, BM_CAD_FLAG_SHARED_KNOTS};

    bm_cad_csg_op op;
    memset(&op, 0, sizeof op);
    op.opcode = BM_CAD_CSG_SPHERE; op.params[0] = 0.75f;
    id<MTLBuffer> b_gop = hw_new_guarded(dev, off4, sizeof op, tail, &op);
    id<MTLBuffer> b_gsdf = hw_new_guarded(dev, off4, 16u*16u*16u*4u, tail, NULL);
    id<MTLBuffer> b_gv = hw_new_guarded(dev, off4, 16384u * 16u, tail, NULL);
    id<MTLBuffer> b_gn = hw_new_guarded(dev, off4, 16384u * 16u, tail, NULL);
    id<MTLBuffer> b_gi = hw_new_guarded(dev, off4, 32768u * 12u, tail, NULL);
    id<MTLBuffer> b_gc = hw_new_guarded(dev, off4, 8u, tail, NULL);
    id<MTLBuffer> b_gsum = hw_new_guarded(dev, off4, 16u, tail, NULL);
    bm_cad_csg_desc csg = {16u, 16u, 16u, 1u, {-1.0f, -1.0f, -1.0f},
                           {2.0f/15.0f, 2.0f/15.0f, 2.0f/15.0f}, 0.0f, 16384u, 32768u, 0u};

    // Chain ALL 6 _encode ops + a pre-encoder rejected bad call inside ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK_OK(bm_gpu_cad_curve_eval_f32_encode(
                 ctx, (__bridge void *)cb, &cd, (__bridge void *)b_cctrl, off4,
                 (__bridge void *)b_ckn, off4, (__bridge void *)b_cu, off4, NULL, 0u,
                 (__bridge void *)b_cpos, off4, NULL, 0u, NULL, 0u, NULL, 0u,
                 (__bridge void *)b_ckap, off4, NULL, 0u, (__bridge void *)b_csum, off4),
             "single-cb 1 curve");
    // Atomicity check: unaligned offset (off=2u) MUST fail BEFORE opening any encoder!
    CHECK(bm_gpu_cad_surf_eval_f32_encode(
              ctx, (__bridge void *)cb, &sd, (__bridge void *)b_sctrl, 2u,
              (__bridge void *)b_skn, off4, (__bridge void *)b_skn, off4,
              (__bridge void *)b_suv, off4, NULL, 0u, (__bridge void *)b_spos, off4,
              NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u,
              NULL, 0u, NULL, 0u) == BM_ERR_ARG,
          "single-cb pre-encoder atomicity rejection");
    CHECK_OK(bm_gpu_cad_surf_eval_f32_encode(
                 ctx, (__bridge void *)cb, &sd, (__bridge void *)b_sctrl, off4,
                 (__bridge void *)b_skn, off4, (__bridge void *)b_skn, off4,
                 (__bridge void *)b_suv, off4, NULL, 0u, (__bridge void *)b_spos, off4,
                 (__bridge void *)b_snrm, off4, NULL, 0u, NULL, 0u, NULL, 0u,
                 NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)b_scurv, off4,
                 (__bridge void *)b_ssum, off4),
             "single-cb 2 surf");
    CHECK_OK(bm_gpu_cad_surf_tessellate_f32_encode(
                 ctx, (__bridge void *)cb, &td, (__bridge void *)b_sctrl, off4,
                 (__bridge void *)b_skn, off4, (__bridge void *)b_skn, off4,
                 (__bridge void *)b_tv, off4, (__bridge void *)b_tn, off4, NULL, 0u,
                 (__bridge void *)b_ti, off4, NULL, 0u, (__bridge void *)b_tc, off4,
                 (__bridge void *)b_tsum, off4),
             "single-cb 3 tess");
    CHECK_OK(bm_gpu_cad_closest_point_f32_encode(
                 ctx, (__bridge void *)cb, &cpd, (__bridge void *)b_sctrl, off4,
                 (__bridge void *)b_skn, off4, (__bridge void *)b_skn, off4,
                 (__bridge void *)b_qin, off4, NULL, 0u, (__bridge void *)b_quv, off4,
                 (__bridge void *)b_qpos, off4, NULL, 0u, NULL, 0u, NULL, 0u,
                 (__bridge void *)b_qsum, off4),
             "single-cb 4 cp");
    CHECK_OK(bm_gpu_cad_ray_nurbs_f32_encode(
                 ctx, (__bridge void *)cb, &rd, (__bridge void *)b_sctrl, off4,
                 (__bridge void *)b_skn, off4, (__bridge void *)b_skn, off4,
                 (__bridge void *)b_rin, off4, (__bridge void *)b_rout, off4,
                 (__bridge void *)b_rsum, off4),
             "single-cb 5 ray");
    CHECK_OK(bm_gpu_cad_csg_sdf_mc_f32_encode(
                 ctx, (__bridge void *)cb, &csg, (__bridge void *)b_gop, off4,
                 (__bridge void *)b_gsdf, off4, (__bridge void *)b_gv, off4,
                 (__bridge void *)b_gn, off4, (__bridge void *)b_gi, off4,
                 (__bridge void *)b_gc, off4, (__bridge void *)b_gsum, off4),
             "single-cb 6 csg");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-cb completed");

    // Verify all 0xA5 canaries intact and all 6 outputs valid!
    hw_check_guarded(b_cpos, off4, 32u * 16u, tail, "enc cpos");
    hw_check_guarded(b_ckap, off4, 32u * 4u, tail, "enc ckap");
    hw_check_guarded(b_csum, off4, 16u, tail, "enc csum");
    hw_check_guarded(b_spos, off4, 12u * 16u, tail, "enc spos");
    hw_check_guarded(b_snrm, off4, 12u * 16u, tail, "enc snrm");
    hw_check_guarded(b_scurv, off4, 12u * 16u, tail, "enc scurv");
    hw_check_guarded(b_ssum, off4, 16u, tail, "enc ssum");
    hw_check_guarded(b_tv, off4, 8192u * 16u, tail, "enc tv");
    hw_check_guarded(b_tn, off4, 8192u * 16u, tail, "enc tn");
    hw_check_guarded(b_ti, off4, 16384u * 12u, tail, "enc ti");
    hw_check_guarded(b_tc, off4, 8u, tail, "enc tc");
    hw_check_guarded(b_tsum, off4, 16u, tail, "enc tsum");
    hw_check_guarded(b_quv, off4, 8u * 8u, tail, "enc quv");
    hw_check_guarded(b_qpos, off4, 8u * 16u, tail, "enc qpos");
    hw_check_guarded(b_qsum, off4, 16u, tail, "enc qsum");
    hw_check_guarded(b_rout, off4, 8u * sizeof(bm_cad_ray_hit), tail, "enc rout");
    hw_check_guarded(b_rsum, off4, 16u, tail, "enc rsum");
    hw_check_guarded(b_gsdf, off4, 16u*16u*16u*4u, tail, "enc gsdf");
    hw_check_guarded(b_gv, off4, 16384u * 16u, tail, "enc gv");
    hw_check_guarded(b_gn, off4, 16384u * 16u, tail, "enc gn");
    hw_check_guarded(b_gi, off4, 32768u * 12u, tail, "enc gi");
    hw_check_guarded(b_gc, off4, 8u, tail, "enc gc");
    hw_check_guarded(b_gsum, off4, 16u, tail, "enc gsum");

    const float *cpos = (const float *)((const uint8_t *)b_cpos.contents + off4);
    const float *scurv = (const float *)((const uint8_t *)b_scurv.contents + off4);
    const uint32_t *tc = (const uint32_t *)((const uint8_t *)b_tc.contents + off4);
    const float *qpos = (const float *)((const uint8_t *)b_qpos.contents + off4);
    const bm_cad_ray_hit *rh = (const bm_cad_ray_hit *)((const uint8_t *)b_rout.contents + off4);
    const uint32_t *gc = (const uint32_t *)((const uint8_t *)b_gc.contents + off4);
    CHECK(fabs(hypot(cpos[0], cpos[1]) - 2.0) < 1e-4, "enc curve r");
    CHECK(fabs((double)scurv[0] - 1.0 / (1.5 * 1.5)) < 1e-4, "enc surf K");
    CHECK(tc[0] > 50u && tc[1] > 100u, "enc tess counts (%u,%u)", tc[0], tc[1]);
    CHECK(fabs((double)qpos[3] - 1.5) < 1e-4, "enc cp dist=%g", (double)qpos[3]);
    CHECK(rh[0].patch != BM_CAD_INVALID && fabs((double)rh[0].t - 2.5) < 1e-4,
          "enc ray t=%g", (double)rh[0].t);
    CHECK(gc[0] > 50u && gc[1] > 100u, "enc csg counts (%u,%u)", gc[0], gc[1]);

    // 10 concurrent in-flight CBs (committed back-to-back before waiting on any)
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> outs[10];
    for (int i = 0; i < 10; i++) {
        outs[i] = hw_new_sh(dev, 32u * 16u);
        cbs[i] = [q commandBuffer];
        CHECK_OK(bm_gpu_cad_curve_eval_f32_encode(
                     ctx, (__bridge void *)cbs[i], &cd, (__bridge void *)b_cctrl, off4,
                     (__bridge void *)b_ckn, off4, (__bridge void *)b_cu, off4, NULL, 0u,
                     (__bridge void *)outs[i], 0u, NULL, 0u, NULL, 0u, NULL, 0u,
                     NULL, 0u, NULL, 0u, NULL, 0u),
                 "inflight %d", i);
        [cbs[i] commit];
    }
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted, "inflight %d ok", i);
        const float *p = (const float *)outs[i].contents;
        CHECK(fabs(hypot(p[0], p[1]) - 2.0) < 1e-4, "inflight %d val", i);
    }

    bm_gpu_cad_free(ctx);
}

static void test_hw_hetero_recal_66(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *ctx = NULL;
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_HETERO, &ctx, msg, sizeof msg),
             "recal create");
    CHECK_OK(bm_gpu_cad_set_split(ctx, 0.0f), "recal auto split");

    const float z3[3] = {0, 0, 0};
    float ctrl[9 * 4], kn[12];
    CHECK_OK(bm_cad_make_circle_f32(z3, 2.25f, ctrl, kn), "recal circ");
    const uint32_t ne = 4096u;
    float *u = (float *)malloc((size_t)ne * sizeof(float));
    for (uint32_t k = 0u; k < ne; k++) u[k] = (float)k / (float)(ne - 1u);
    id<MTLBuffer> b_ctrl = hw_new_sh_copy(dev, ctrl, sizeof ctrl);
    id<MTLBuffer> b_kn = hw_new_sh_copy(dev, kn, sizeof kn);
    id<MTLBuffer> b_u = hw_new_sh_copy(dev, u, (size_t)ne * 4u);
    id<MTLBuffer> b_pos = hw_new_sh(dev, (size_t)ne * 16u);
    bm_cad_curve_desc cd = {1u, 9u, 2u, ne, 0u};

    // 66 steady calls with info == NULL (covers initial calibration + 64-call periodic recal!)
    for (int it = 0; it < 66; it++) {
        CHECK_OK(bm_gpu_cad_curve_eval_f32(
                     ctx, &cd, (__bridge void *)b_ctrl, (__bridge void *)b_kn,
                     (__bridge void *)b_u, NULL, (__bridge void *)b_pos,
                     NULL, NULL, NULL, NULL, NULL, NULL, NULL),
                 "recal iter %d", it);
    }
    bm_cad_info inf;
    CHECK_OK(bm_gpu_cad_curve_eval_f32(
                 ctx, &cd, (__bridge void *)b_ctrl, (__bridge void *)b_kn,
                 (__bridge void *)b_u, NULL, (__bridge void *)b_pos,
                 NULL, NULL, NULL, NULL, NULL, NULL, &inf),
             "recal final info");
    const float *gp = (const float *)b_pos.contents;
    double max_re = 0.0;
    for (uint32_t k = 0u; k < ne; k++) {
        double r = hypot(gp[k*4], gp[k*4+1]);
        max_re = fmax(max_re, fabs(r - 2.25));
    }
    CHECK(max_re < 1e-4, "recal66 max_re=%g", max_re);
    CHECK(inf.gpu_items + inf.cpu_items == ne, "recal66 split sum=%llu",
          (unsigned long long)(inf.gpu_items + inf.cpu_items));

    free(u);
    bm_gpu_cad_free(ctx);
}

typedef struct hw_tsan_arg {
    bm_gpu_cad *ctx;
    id<MTLDevice> dev;
    int tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *arg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)arg;
    @autoreleasepool {
        const float z3[3] = {0, 0, 0};
        float c_ctrl[9*4], c_kn[12], c_u[64];
        (void)bm_cad_make_circle_f32(z3, 1.5f + 0.25f * a->tid, c_ctrl, c_kn);
        for (int i = 0; i < 64; i++) c_u[i] = (float)i / 63.0f;
        id<MTLBuffer> bc = hw_new_sh_copy(a->dev, c_ctrl, sizeof c_ctrl);
        id<MTLBuffer> bk = hw_new_sh_copy(a->dev, c_kn, sizeof c_kn);
        id<MTLBuffer> bu = hw_new_sh_copy(a->dev, c_u, sizeof c_u);
        id<MTLBuffer> bp = hw_new_sh(a->dev, 64u * 16u);
        bm_cad_curve_desc cd = {1u, 9u, 2u, 64u, 0u};

        float s_ctrl[6*25*4], s_kn[10], s_uv[64*2];
        (void)bm_cad_make_sphere_cube6_f32(z3, 1.2f, s_ctrl, s_kn);
        for (int i = 0; i < 64; i++) { s_uv[i*2] = 0.2f; s_uv[i*2+1] = 0.7f; }
        id<MTLBuffer> bsc = hw_new_sh_copy(a->dev, s_ctrl, sizeof s_ctrl);
        id<MTLBuffer> bsk = hw_new_sh_copy(a->dev, s_kn, sizeof s_kn);
        id<MTLBuffer> bsu = hw_new_sh_copy(a->dev, s_uv, sizeof s_uv);
        id<MTLBuffer> bsp = hw_new_sh(a->dev, 64u * 16u);
        bm_cad_surf_desc sd = {6u, 5u, 5u, 4u, 4u, 60u, BM_CAD_FLAG_SHARED_KNOTS};

        for (int it = 0; it < 4; it++) {
            CHECK_OK(bm_gpu_cad_curve_eval_f32(
                         a->ctx, &cd, (__bridge void *)bc, (__bridge void *)bk,
                         (__bridge void *)bu, NULL, (__bridge void *)bp, NULL, NULL,
                         NULL, NULL, NULL, NULL, NULL),
                     "hw tsan curve");
            CHECK_OK(bm_gpu_cad_surf_eval_f32(
                         a->ctx, &sd, (__bridge void *)bsc, (__bridge void *)bsk,
                         (__bridge void *)bsk, (__bridge void *)bsu, NULL,
                         (__bridge void *)bsp, NULL, NULL, NULL, NULL, NULL, NULL,
                         NULL, NULL, NULL, NULL),
                     "hw tsan surf");
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    const bm_cad_mode modes[2] = {BM_CAD_GPU, BM_CAD_HETERO};
    for (int m = 0; m < 2; m++) {
        bm_gpu_cad *ctx = NULL;
        CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, modes[m], &ctx, msg, sizeof msg),
                 "hw tsan create %d", m);
        pthread_t th[4];
        hw_tsan_arg args[4];
        for (int i = 0; i < 4; i++) {
            args[i] = (hw_tsan_arg){ctx, dev, i};
            CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0,
                  "hw tsan pthread");
        }
        for (int i = 0; i < 4; i++) (void)pthread_join(th[i], NULL);
        bm_gpu_cad_free(ctx);
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_cad *g_gpu = NULL, *g_het = NULL;
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_GPU, &g_gpu, msg, sizeof msg), "hard gpu");
    CHECK_OK(bm_gpu_cad_create((__bridge void *)dev, (__bridge void *)q, BM_CAD_HETERO, &g_het, msg, sizeof msg), "hard het");

    // 1. Extreme knot domains [0, 1e10] and [0, 1e-10] on GPU curve + surface
    const float kscales[2] = {1.0e10f, 1.0e-10f};
    for (int ki = 0; ki < 2; ki++) {
        const float ks = kscales[ki];
        const float z3[3] = {0.0f, 0.0f, 0.0f};
        float ctrl[9 * 4], kn[12];
        CHECK_OK(bm_cad_make_circle_f32(z3, 2.0f, ctrl, kn), "hw kscale circ");
        for (int i = 0; i < 12; i++) kn[i] *= ks;
        float u[4] = {0.1f * ks, 0.35f * ks, 0.65f * ks, 0.9f * ks};
        id<MTLBuffer> bc = hw_new_sh_copy(dev, ctrl, sizeof ctrl);
        id<MTLBuffer> bk = hw_new_sh_copy(dev, kn, sizeof kn);
        id<MTLBuffer> bu = hw_new_sh_copy(dev, u, sizeof u);
        id<MTLBuffer> bp = hw_new_sh(dev, 4u * 16u);
        id<MTLBuffer> bkap = hw_new_sh(dev, 4u * 4u);
        bm_cad_curve_desc cd = {1u, 9u, 2u, 4u, 0u};
        CHECK_OK(bm_gpu_cad_curve_eval_f32(
                     g_gpu, &cd, (__bridge void *)bc, (__bridge void *)bk,
                     (__bridge void *)bu, NULL, (__bridge void *)bp, NULL, NULL,
                     NULL, (__bridge void *)bkap, NULL, NULL, NULL),
                 "hw kscale circ eval");
        const float *gk = (const float *)bkap.contents;
        for (int i = 0; i < 4; i++) {
            CHECK(isfinite(gk[i]) && fabs((double)gk[i] - 0.5) < 1e-4,
                  "hw kscale=%g circ kap=%g", (double)ks, (double)gk[i]);
        }

        float sctrl[6 * 25 * 4], skn[10];
        CHECK_OK(bm_cad_make_sphere_cube6_f32(z3, 2.0f, sctrl, skn), "hw kscale sph");
        for (int i = 0; i < 10; i++) skn[i] *= ks;
        float uv[12] = {0.3f * ks, 0.4f * ks, 0.6f * ks, 0.5f * ks, 0.5f * ks, 0.5f * ks,
                        0.2f * ks, 0.7f * ks, 0.7f * ks, 0.3f * ks, 0.4f * ks, 0.6f * ks};
        id<MTLBuffer> bsc = hw_new_sh_copy(dev, sctrl, sizeof sctrl);
        id<MTLBuffer> bsk = hw_new_sh_copy(dev, skn, sizeof skn);
        id<MTLBuffer> bsuv = hw_new_sh_copy(dev, uv, sizeof uv);
        id<MTLBuffer> bsp = hw_new_sh(dev, 6u * 16u);
        id<MTLBuffer> bsn = hw_new_sh(dev, 6u * 16u);
        id<MTLBuffer> bscv = hw_new_sh(dev, 6u * 16u);
        bm_cad_surf_desc sd = {6u, 5u, 5u, 4u, 4u, 6u, BM_CAD_FLAG_SHARED_KNOTS};
        CHECK_OK(bm_gpu_cad_surf_eval_f32(
                     g_gpu, &sd, (__bridge void *)bsc, (__bridge void *)bsk,
                     (__bridge void *)bsk, (__bridge void *)bsuv, NULL,
                     (__bridge void *)bsp, (__bridge void *)bsn, NULL, NULL,
                     NULL, NULL, NULL, NULL, (__bridge void *)bscv, NULL, NULL),
                 "hw kscale sph eval");
        const float *gcv = (const float *)bscv.contents;
        for (int i = 0; i < 6; i++) {
            CHECK(isfinite(gcv[i * 4]) && isfinite(gcv[i * 4 + 1]) &&
                      fabs((double)gcv[i * 4] - 0.25) < 1e-4 &&
                      fabs((double)gcv[i * 4 + 1] + 0.5) < 1e-4,
                  "hw kscale=%g sph K=%g H=%g", (double)ks, (double)gcv[i * 4],
                  (double)gcv[i * 4 + 1]);
        }
    }

    // 2. Wide weight ratio (1e-20f .. 1e20f) on GPU curve & surface
    {
        float ctrl[4 * 4] = {
            1.0f, 2.0f, 3.0f, 1.0e-20f,
            2.0f, 0.0f, 0.0f, 1.0e20f,
            3.0f, 1.0f, 0.0f, 1.0e20f,
            4.0f, 0.0f, 1.0f, 1.0e20f};
        float kn[8] = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        float u[2] = {0.0f, 1.0f};
        id<MTLBuffer> bc = hw_new_sh_copy(dev, ctrl, sizeof ctrl);
        id<MTLBuffer> bk = hw_new_sh_copy(dev, kn, sizeof kn);
        id<MTLBuffer> bu = hw_new_sh_copy(dev, u, sizeof u);
        id<MTLBuffer> bp = hw_new_sh(dev, 2u * 16u);
        bm_cad_curve_desc cd = {1u, 4u, 3u, 2u, 0u};
        CHECK_OK(bm_gpu_cad_curve_eval_f32(
                     g_gpu, &cd, (__bridge void *)bc, (__bridge void *)bk,
                     (__bridge void *)bu, NULL, (__bridge void *)bp, NULL, NULL,
                     NULL, NULL, NULL, NULL, NULL),
                 "hw wide weight curve");
        const float *gp = (const float *)bp.contents;
        CHECK(fabsf(gp[0] - 1.0f) < 1e-5f && fabsf(gp[1] - 2.0f) < 1e-5f &&
                  fabsf(gp[2] - 3.0f) < 1e-5f,
              "hw wide weight curve pos");

        float sctrl[16 * 4];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                float *p = sctrl + (i * 4 + j) * 4;
                p[0] = (float)i + 1.0f; p[1] = (float)j + 2.0f; p[2] = 3.0f;
                p[3] = (i == 0 && j == 0) ? 1.0e-20f : 1.0e20f;
            }
        }
        float uv[4] = {0.0f, 0.0f, 1.0f, 1.0f};
        id<MTLBuffer> bsc = hw_new_sh_copy(dev, sctrl, sizeof sctrl);
        id<MTLBuffer> bsuv = hw_new_sh_copy(dev, uv, sizeof uv);
        bm_cad_surf_desc sd = {1u, 4u, 4u, 3u, 3u, 2u, 0u};
        CHECK_OK(bm_gpu_cad_surf_eval_f32(
                     g_gpu, &sd, (__bridge void *)bsc, (__bridge void *)bk,
                     (__bridge void *)bk, (__bridge void *)bsuv, NULL,
                     (__bridge void *)bp, NULL, NULL, NULL, NULL, NULL, NULL,
                     NULL, NULL, NULL, NULL),
                 "hw wide weight surf");
        CHECK(fabsf(gp[0] - 1.0f) < 1e-5f && fabsf(gp[1] - 2.0f) < 1e-5f &&
                  fabsf(gp[2] - 3.0f) < 1e-5f,
              "hw wide weight surf pos");
    }

    // 3. Extreme-scale CSG cone (1e-18f and 1e18f) on Metal GPU
    const float cscales[2] = {1.0e-18f, 1.0e18f};
    for (int ci = 0; ci < 2; ci++) {
        const float sc = cscales[ci];
        bm_cad_csg_op op;
        memset(&op, 0, sizeof op);
        op.opcode = BM_CAD_CSG_CONE;
        op.params[0] = 0.6f * sc;
        op.params[1] = 1.2f * sc;
        const float h = 2.0f * sc / 7.0f;
        id<MTLBuffer> bop = hw_new_sh_copy(dev, &op, sizeof op);
        id<MTLBuffer> bsdf = hw_new_sh(dev, 8u * 8u * 8u * 4u);
        id<MTLBuffer> bv = hw_new_sh(dev, 4096u * 16u);
        id<MTLBuffer> bn = hw_new_sh(dev, 4096u * 16u);
        id<MTLBuffer> bi = hw_new_sh(dev, 8192u * 12u);
        id<MTLBuffer> bc = hw_new_sh(dev, 8u);
        bm_cad_csg_desc d = {8u, 8u, 8u, 1u, {-sc, -sc, -sc}, {h, h, h},
                             0.0f, 4096u, 8192u, 0u};
        bm_cad_info inf;
        CHECK_OK(bm_gpu_cad_csg_sdf_mc_f32(
                     g_gpu, &d, (__bridge void *)bop, (__bridge void *)bsdf,
                     (__bridge void *)bv, (__bridge void *)bn, (__bridge void *)bi,
                     (__bridge void *)bc, NULL, &inf),
                 "hw ext cone sc=%g", (double)sc);
        CHECK(inf.total_verts > 0u && inf.total_tris > 0u, "hw ext cone non-empty");
        const float *gs = (const float *)bsdf.contents;
        for (int k = 0; k < 512; k++) CHECK(isfinite(gs[k]), "hw ext cone sdf finite");
    }

    // 4. Adversarial exponentially clustered 256-patch Ray-NURBS BVH on GPU & HETERO
    {
        const uint32_t np = 256u;
        float *ctrl = (float *)malloc((size_t)np * 16u * 4u * sizeof(float));
        float kn[8] = {0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        for (uint32_t p = 0u; p < np; p++) {
            const float ox = (p < 80u) ? ldexpf(1.0f, (int)p - 60) : (float)p * 0.001f;
            for (uint32_t i = 0u; i < 4u; i++) {
                for (uint32_t j = 0u; j < 4u; j++) {
                    float *p4 = ctrl + ((size_t)p * 16u + i * 4u + j) * 4u;
                    p4[0] = ox + (float)i * 0.0001f;
                    p4[1] = (float)j * 0.5f;
                    p4[2] = (float)p * 0.1f;
                    p4[3] = 1.0f;
                }
            }
        }
        bm_cad_ray rays[16];
        for (int r = 0; r < 16; r++) {
            if ((r & 1) == 0) {
                rays[r] = (bm_cad_ray){{ldexpf(1.0f, -60) + 0.00015f, 0.75f, -1.0f},
                                       1e-4f, {0.0f, 0.0f, 1.0f}, 100.0f};
            } else {
                rays[r] = (bm_cad_ray){{255.0f * 0.001f + 0.00015f, 0.75f, 30.0f},
                                       1e-4f, {0.0f, 0.0f, -1.0f}, 100.0f};
            }
        }
        id<MTLBuffer> bctrl = hw_new_sh_copy(dev, ctrl, (size_t)np * 16u * 16u);
        id<MTLBuffer> bkn = hw_new_sh_copy(dev, kn, sizeof kn);
        id<MTLBuffer> brays = hw_new_sh_copy(dev, rays, sizeof rays);
        id<MTLBuffer> bhits = hw_new_sh(dev, 16u * sizeof(bm_cad_ray_hit));
        bm_cad_ray_desc rd = {np, 4u, 4u, 3u, 3u, 16u, 2u, 16u, 1e-5f,
                              BM_CAD_FLAG_SHARED_KNOTS};
        CHECK_OK(bm_gpu_cad_set_split(g_het, 0.5f), "adv bvh split");
        bm_gpu_cad *cs[2] = {g_gpu, g_het};
        for (int ci = 0; ci < 2; ci++) {
            CHECK_OK(bm_gpu_cad_ray_nurbs_f32(
                         cs[ci], &rd, (__bridge void *)bctrl, (__bridge void *)bkn,
                         (__bridge void *)bkn, (__bridge void *)brays,
                         (__bridge void *)bhits, NULL, NULL),
                     "hw adv bvh ci=%d", ci);
            const bm_cad_ray_hit *gh = (const bm_cad_ray_hit *)bhits.contents;
            for (int r = 0; r < 16; r++) {
                CHECK(gh[r].patch == ((r & 1) == 0 ? 0u : 255u),
                      "hw adv bvh ci=%d r=%d patch=%u", ci, r, gh[r].patch);
            }
        }
        free(ctrl);
    }

    bm_gpu_cad_free(g_gpu);
    bm_gpu_cad_free(g_het);
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "Metal device");
        if (dev == nil) return;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "Metal queue");
        if (q == nil) return;

        test_hw_create_and_validation(dev, q);
        test_hw_pillar1_curves(dev, q);
        test_hw_pillar2_surfaces(dev, q);
        test_hw_pillar3_tessellate(dev, q);
        test_hw_pillar4_closest_point(dev, q);
        test_hw_pillar5_ray_nurbs(dev, q);
        test_hw_pillar6_csg_mc(dev, q);
        test_hw_status_priority(dev, q);
        test_hw_private_matrix(dev, q);
        test_hw_single_cb_encode_and_inflight(dev, q);
        test_hw_hetero_recal_66(dev, q);
        test_hw_tsan_stress(dev, q);
        test_hw_audit_hardening(dev, q);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_cpu_validation_and_priority();
        test_cpu_pillar1_curves();
        test_cpu_pillar2_surfaces();
        test_cpu_pillar3_tessellate();
        test_cpu_pillar4_closest_point();
        test_cpu_pillar5_ray_nurbs();
        test_cpu_pillar6_csg_mc();
        test_cpu_tsan_stress();
        test_cpu_audit_hardening();
    }
    const int f = atomic_load(&g_failures);
    const int p = atomic_load(&g_pass);
    printf("test_cad%s: %d passed, %d failed\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? " hw" : "", p, f);
    return f == 0 ? 0 : 1;
}
