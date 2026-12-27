// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/mesh.h>
#include <baremetal/status.h>

#define PI_D 3.14159265358979323846264338327950288
#define TWO_PI_D 6.28318530717958647692528676655900576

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

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_sym(uint64_t *s)
{
    return ((double)(sm64(s) >> 11) * 0x1.0p-53) * 2.0 - 1.0;
}

static double rel_l2_f32_vs_f64(const float *got, const double *ref, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) return 1.0e30;
        double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return sqrt(num) / (den > 1.0e-30 ? sqrt(den) : 1.0);
}

static double rel_l2_f32_vs_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return 1.0e30;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num) / (den > 1.0e-30 ? sqrt(den) : 1.0);
}

// ---------------------------------------------------------------------------
// Deterministic Analytical Mesh Generators (Icosphere, Torus, Planar Grid)
// ---------------------------------------------------------------------------

typedef struct test_mesh {
    uint32_t nv;
    uint32_t nf;
    float *verts;
    uint32_t *faces;
    bm_mesh_topo topo;
} test_mesh;

static void test_mesh_free(test_mesh *m)
{
    if (m == NULL) return;
    free(m->verts);
    free(m->faces);
    bm_mesh_topo_free(&m->topo);
    memset(m, 0, sizeof *m);
}

typedef struct edge_mid_slot {
    uint64_t key;
    uint32_t val;
} edge_mid_slot;

static uint32_t get_or_add_mid(edge_mid_slot *ht, uint32_t mask, uint32_t a,
                               uint32_t b, double *vx, double *vy, double *vz,
                               uint32_t *nv_io, double radius)
{
    const uint32_t lo = a < b ? a : b;
    const uint32_t hi = a < b ? b : a;
    const uint64_t key = (((uint64_t)lo + 1ull) << 32) | ((uint64_t)hi + 1ull);
    uint32_t s = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 32) & mask;
    while (ht[s].key != 0ull) {
        if (ht[s].key == key) return ht[s].val;
        s = (s + 1u) & mask;
    }
    const uint32_t nid = (*nv_io)++;
    double mx = 0.5 * (vx[a] + vx[b]);
    double my = 0.5 * (vy[a] + vy[b]);
    double mz = 0.5 * (vz[a] + vz[b]);
    double len = sqrt(mx * mx + my * my + mz * mz);
    vx[nid] = mx * (radius / len);
    vy[nid] = my * (radius / len);
    vz[nid] = mz * (radius / len);
    ht[s].key = key;
    ht[s].val = nid;
    return nid;
}

static void build_icosphere(uint32_t level, double radius, test_mesh *out)
{
    memset(out, 0, sizeof *out);
    uint32_t nf_max = 20u;
    for (uint32_t l = 0u; l < level; l++) nf_max *= 4u;
    const uint32_t nv_max = nf_max / 2u + 2u;

    double *vx = (double *)malloc((size_t)nv_max * sizeof(double));
    double *vy = (double *)malloc((size_t)nv_max * sizeof(double));
    double *vz = (double *)malloc((size_t)nv_max * sizeof(double));
    uint32_t *f_cur = (uint32_t *)malloc(3u * (size_t)nf_max * sizeof(uint32_t));
    uint32_t *f_nxt = (uint32_t *)malloc(3u * (size_t)nf_max * sizeof(uint32_t));

    const double phi = 0.5 * (1.0 + sqrt(5.0));
    const double base_v[12][3] = {
        {-1,  phi,  0}, { 1,  phi,  0}, {-1, -phi,  0}, { 1, -phi,  0},
        { 0, -1,  phi}, { 0,  1,  phi}, { 0, -1, -phi}, { 0,  1, -phi},
        { phi,  0, -1}, { phi,  0,  1}, {-phi,  0, -1}, {-phi,  0,  1}
    };
    for (uint32_t i = 0u; i < 12u; i++) {
        double l = sqrt(base_v[i][0] * base_v[i][0] +
                        base_v[i][1] * base_v[i][1] +
                        base_v[i][2] * base_v[i][2]);
        vx[i] = base_v[i][0] * (radius / l);
        vy[i] = base_v[i][1] * (radius / l);
        vz[i] = base_v[i][2] * (radius / l);
    }
    const uint32_t base_f[20][3] = {
        {0, 11, 5},  {0, 5, 1},   {0, 1, 7},   {0, 7, 10},  {0, 10, 11},
        {1, 5, 9},   {5, 11, 4},  {11, 10, 2}, {10, 7, 6},  {7, 1, 8},
        {3, 9, 4},   {3, 4, 2},   {3, 2, 6},   {3, 6, 8},   {3, 8, 9},
        {4, 9, 5},   {2, 4, 11},  {6, 2, 10},  {8, 6, 7},   {9, 8, 1}
    };
    memcpy(f_cur, base_f, sizeof base_f);
    uint32_t nv = 12u, nf = 20u;

    for (uint32_t l = 0u; l < level; l++) {
        uint32_t cap = 64u;
        while (cap < nf * 4u) cap <<= 1u;
        edge_mid_slot *ht =
            (edge_mid_slot *)calloc((size_t)cap, sizeof(edge_mid_slot));
        uint32_t nf2 = 0u;
        for (uint32_t f = 0u; f < nf; f++) {
            const uint32_t a = f_cur[3u * f + 0u];
            const uint32_t b = f_cur[3u * f + 1u];
            const uint32_t c = f_cur[3u * f + 2u];
            const uint32_t ab = get_or_add_mid(ht, cap - 1u, a, b, vx, vy, vz,
                                               &nv, radius);
            const uint32_t bc = get_or_add_mid(ht, cap - 1u, b, c, vx, vy, vz,
                                               &nv, radius);
            const uint32_t ca = get_or_add_mid(ht, cap - 1u, c, a, vx, vy, vz,
                                               &nv, radius);
            const uint32_t t[4][3] = {
                {a, ab, ca}, {b, bc, ab}, {c, ca, bc}, {ab, bc, ca}};
            for (int k = 0; k < 4; k++) {
                f_nxt[3u * nf2 + 0u] = t[k][0];
                f_nxt[3u * nf2 + 1u] = t[k][1];
                f_nxt[3u * nf2 + 2u] = t[k][2];
                nf2++;
            }
        }
        free(ht);
        uint32_t *tmp = f_cur;
        f_cur = f_nxt;
        f_nxt = tmp;
        nf = nf2;
    }

    out->nv = nv;
    out->nf = nf;
    out->verts = (float *)malloc(3u * (size_t)nv * sizeof(float));
    out->faces = f_cur;
    for (uint32_t i = 0u; i < nv; i++) {
        out->verts[3u * i + 0u] = (float)vx[i];
        out->verts[3u * i + 1u] = (float)vy[i];
        out->verts[3u * i + 2u] = (float)vz[i];
    }
    free(vx); free(vy); free(vz); free(f_nxt);
    bm_status st = bm_mesh_topo_build(nv, nf, out->faces, &out->topo);
    CHECK(st == BM_OK, "icosphere topo_build failed: %d", (int)st);
}

static void build_torus(uint32_t nu, uint32_t nv_r, double R, double r,
                        test_mesh *out)
{
    memset(out, 0, sizeof *out);
    const uint32_t nverts = nu * nv_r;
    const uint32_t nfaces = 2u * nu * nv_r;
    out->nv = nverts;
    out->nf = nfaces;
    out->verts = (float *)malloc(3u * (size_t)nverts * sizeof(float));
    out->faces = (uint32_t *)malloc(3u * (size_t)nfaces * sizeof(uint32_t));
    for (uint32_t iu = 0u; iu < nu; iu++) {
        double u = TWO_PI_D * (double)iu / (double)nu;
        double cu = cos(u), su = sin(u);
        for (uint32_t iv = 0u; iv < nv_r; iv++) {
            double v = TWO_PI_D * (double)iv / (double)nv_r;
            double cv = cos(v), sv = sin(v);
            uint32_t idx = iu * nv_r + iv;
            out->verts[3u * idx + 0u] = (float)((R + r * cv) * cu);
            out->verts[3u * idx + 1u] = (float)((R + r * cv) * su);
            out->verts[3u * idx + 2u] = (float)(r * sv);
        }
    }
    uint32_t f = 0u;
    for (uint32_t iu = 0u; iu < nu; iu++) {
        uint32_t iu1 = (iu + 1u) % nu;
        for (uint32_t iv = 0u; iv < nv_r; iv++) {
            uint32_t iv1 = (iv + 1u) % nv_r;
            uint32_t a = iu * nv_r + iv;
            uint32_t b = iu1 * nv_r + iv;
            uint32_t c = iu1 * nv_r + iv1;
            uint32_t d = iu * nv_r + iv1;
            out->faces[3u * f + 0u] = a;
            out->faces[3u * f + 1u] = b;
            out->faces[3u * f + 2u] = c;
            f++;
            out->faces[3u * f + 0u] = a;
            out->faces[3u * f + 1u] = c;
            out->faces[3u * f + 2u] = d;
            f++;
        }
    }
    bm_status st = bm_mesh_topo_build(nverts, nfaces, out->faces, &out->topo);
    CHECK(st == BM_OK, "torus topo_build failed: %d", (int)st);
}

static void build_planar_grid(uint32_t nx, uint32_t ny, double lx, double ly,
                              double z_bump, test_mesh *out)
{
    memset(out, 0, sizeof *out);
    const uint32_t nverts = nx * ny;
    const uint32_t nfaces = 2u * (nx - 1u) * (ny - 1u);
    out->nv = nverts;
    out->nf = nfaces;
    out->verts = (float *)malloc(3u * (size_t)nverts * sizeof(float));
    out->faces = (uint32_t *)malloc(3u * (size_t)nfaces * sizeof(uint32_t));
    for (uint32_t iy = 0u; iy < ny; iy++) {
        double y = ly * (double)iy / (double)(ny - 1u);
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double x = lx * (double)ix / (double)(nx - 1u);
            uint32_t idx = iy * nx + ix;
            double z = z_bump * sin(PI_D * x / lx) * sin(PI_D * y / ly);
            out->verts[3u * idx + 0u] = (float)x;
            out->verts[3u * idx + 1u] = (float)y;
            out->verts[3u * idx + 2u] = (float)z;
        }
    }
    uint32_t f = 0u;
    for (uint32_t iy = 0u; iy + 1u < ny; iy++) {
        for (uint32_t ix = 0u; ix + 1u < nx; ix++) {
            uint32_t a = iy * nx + ix;
            uint32_t b = iy * nx + (ix + 1u);
            uint32_t c = (iy + 1u) * nx + (ix + 1u);
            uint32_t d = (iy + 1u) * nx + ix;
            out->faces[3u * f + 0u] = a;
            out->faces[3u * f + 1u] = b;
            out->faces[3u * f + 2u] = c;
            f++;
            out->faces[3u * f + 0u] = a;
            out->faces[3u * f + 1u] = c;
            out->faces[3u * f + 2u] = d;
            f++;
        }
    }
    bm_status st = bm_mesh_topo_build(nverts, nfaces, out->faces, &out->topo);
    CHECK(st == BM_OK, "grid topo_build failed: %d", (int)st);
}

// ---------------------------------------------------------------------------
// Pure-Double Reference Implementations (Independent of Engine Internals)
// ---------------------------------------------------------------------------

static void ref_ddg_f64(const bm_mesh_topo *t, const float *verts,
                        double cot_clamp, int bnd_pi, double *ew_out,
                        double *diag_out, double *area_out, double *norm_out,
                        double *h_out, double *k_out, double *lx_out)
{
    const uint32_t nv = t->n_verts;
    const uint32_t nf = t->n_faces;
    memset(ew_out, 0, (size_t)t->nnz_off * sizeof(double));
    memset(diag_out, 0, (size_t)nv * sizeof(double));
    memset(area_out, 0, (size_t)nv * sizeof(double));
    memset(norm_out, 0, 3u * (size_t)nv * sizeof(double));
    double *theta_sum = (double *)calloc((size_t)nv, sizeof(double));

    for (uint32_t f = 0u; f < nf; f++) {
        uint32_t idx[3] = {t->faces[3u * f], t->faces[3u * f + 1u],
                           t->faces[3u * f + 2u]};
        double p[3][3];
        for (int c = 0; c < 3; c++) {
            p[c][0] = (double)verts[3u * idx[c] + 0u];
            p[c][1] = (double)verts[3u * idx[c] + 1u];
            p[c][2] = (double)verts[3u * idx[c] + 2u];
        }
        double e01[3] = {p[1][0] - p[0][0], p[1][1] - p[0][1],
                         p[1][2] - p[0][2]};
        double e02[3] = {p[2][0] - p[0][0], p[2][1] - p[0][1],
                         p[2][2] - p[0][2]};
        double nf_v[3] = {e01[1] * e02[2] - e01[2] * e02[1],
                          e01[2] * e02[0] - e01[0] * e02[2],
                          e01[0] * e02[1] - e01[1] * e02[0]};
        double da = sqrt(nf_v[0] * nf_v[0] + nf_v[1] * nf_v[1] +
                         nf_v[2] * nf_v[2]);

        for (int c = 0; c < 3; c++) {
            uint32_t vi = idx[c];
            uint32_t vj = idx[(c + 1) % 3];
            uint32_t vk = idx[(c + 2) % 3];
            double u[3] = {p[(c + 1) % 3][0] - p[c][0],
                           p[(c + 1) % 3][1] - p[c][1],
                           p[(c + 1) % 3][2] - p[c][2]};
            double v[3] = {p[(c + 2) % 3][0] - p[c][0],
                           p[(c + 2) % 3][1] - p[c][1],
                           p[(c + 2) % 3][2] - p[c][2]};
            double w[3] = {p[(c + 2) % 3][0] - p[(c + 1) % 3][0],
                           p[(c + 2) % 3][1] - p[(c + 1) % 3][1],
                           p[(c + 2) % 3][2] - p[(c + 1) % 3][2]};
            double di = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
            double dj = -(u[0] * w[0] + u[1] * w[1] + u[2] * w[2]);
            double dk = v[0] * w[0] + v[1] * w[1] + v[2] * w[2];
            double cot_j = dj / da;
            double cot_k = dk / da;
            double af;
            if (di >= 0.0 && dj >= 0.0 && dk >= 0.0) {
                double lu2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                double lv2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                af = 0.125 * (lu2 * cot_k + lv2 * cot_j);
            } else if (di < 0.0) {
                af = 0.25 * da;
            } else {
                af = 0.125 * da;
            }
            area_out[vi] += af;
            norm_out[3u * vi + 0u] += nf_v[0];
            norm_out[3u * vi + 1u] += nf_v[1];
            norm_out[3u * vi + 2u] += nf_v[2];
            theta_sum[vi] += atan2(da, di);

            for (uint32_t e = t->adj_ptr[vi]; e < t->adj_ptr[vi + 1u]; e++) {
                if (t->adj_col[e] == vj) ew_out[e] += 0.5 * cot_k;
                if (t->adj_col[e] == vk) ew_out[e] += 0.5 * cot_j;
            }
        }
    }

    for (uint32_t i = 0u; i < nv; i++) {
        double dg = 0.0, l0 = 0.0, l1 = 0.0, l2 = 0.0;
        double pi0 = (double)verts[3u * i + 0u];
        double pi1 = (double)verts[3u * i + 1u];
        double pi2 = (double)verts[3u * i + 2u];
        for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
            double we = ew_out[e];
            if (we < 0.0) we = 0.0;
            if (we > cot_clamp) we = cot_clamp;
            ew_out[e] = we;
            dg += we;
            uint32_t j = t->adj_col[e];
            l0 += we * (pi0 - (double)verts[3u * j + 0u]);
            l1 += we * (pi1 - (double)verts[3u * j + 1u]);
            l2 += we * (pi2 - (double)verts[3u * j + 2u]);
        }
        diag_out[i] = dg;
        lx_out[3u * i + 0u] = l0;
        lx_out[3u * i + 1u] = l1;
        lx_out[3u * i + 2u] = l2;
        double nl = sqrt(norm_out[3u * i] * norm_out[3u * i] +
                         norm_out[3u * i + 1u] * norm_out[3u * i + 1u] +
                         norm_out[3u * i + 2u] * norm_out[3u * i + 2u]);
        if (nl > 1.0e-30) {
            norm_out[3u * i + 0u] /= nl;
            norm_out[3u * i + 1u] /= nl;
            norm_out[3u * i + 2u] /= nl;
        }
        h_out[i] = sqrt(l0 * l0 + l1 * l1 + l2 * l2) / (2.0 * area_out[i]);
        double tang = (bnd_pi && t->is_boundary[i]) ? PI_D : TWO_PI_D;
        k_out[i] = (tang - theta_sum[i]) / area_out[i];
    }
    free(theta_sum);
}

static void ref_pcg_f64(const bm_mesh_topo *t, const double *ew,
                        const double *dg, const double *ar, const uint8_t *fx,
                        uint32_t pin_v, uint32_t ch, double am, double bl,
                        const double *rhs, double *x, uint32_t max_it,
                        double rtol)
{
    const uint32_t nv = t->n_verts;
    const size_t n = (size_t)nv * ch;
    double *r = (double *)calloc(n, sizeof(double));
    double *p = (double *)calloc(n, sizeof(double));
    double *q = (double *)calloc(n, sizeof(double));
    double *id = (double *)calloc(nv, sizeof(double));
    for (uint32_t i = 0u; i < nv; i++) {
        if (i == pin_v || (fx != NULL && fx[i])) {
            id[i] = 0.0;
        } else {
            double d = (am != 0.0 && ar != NULL ? am * ar[i] : 0.0) + bl * dg[i];
            id[i] = d > 1.0e-30 ? 1.0 / d : 0.0;
        }
    }
    double b2[3] = {0}, r2[3] = {0}, rz[3] = {0};
    for (uint32_t i = 0u; i < nv; i++) {
        if (i == pin_v || (fx != NULL && fx[i])) continue;
        for (uint32_t c = 0u; c < ch; c++) {
            double s = 0.0;
            for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                uint32_t nb = t->adj_col[e];
                if (nb == pin_v || (fx != NULL && fx[nb])) continue;
                s += ew[e] * x[(size_t)nb * ch + c];
            }
            double xi = x[(size_t)i * ch + c];
            double qi = (am != 0.0 && ar != NULL ? am * ar[i] * xi : 0.0) +
                        bl * (dg[i] * xi - s);
            double bi = rhs[(size_t)i * ch + c];
            double ri = bi - qi;
            r[(size_t)i * ch + c] = ri;
            p[(size_t)i * ch + c] = id[i] * ri;
            b2[c] += bi * bi;
            r2[c] += ri * ri;
            rz[c] += ri * id[i] * ri;
        }
    }
    double tol2[3] = {0};
    int done[3] = {1, 1, 1};
    for (uint32_t c = 0u; c < ch; c++) {
        tol2[c] = rtol * rtol * (b2[c] > 0.0 ? b2[c] : 1.0);
        done[c] = r2[c] <= tol2[c];
    }
    for (uint32_t it = 0u; it < max_it && !(done[0] && done[1] && done[2]);
         it++) {
        double pq[3] = {0};
        for (uint32_t i = 0u; i < nv; i++) {
            if (i == pin_v || (fx != NULL && fx[i])) continue;
            for (uint32_t c = 0u; c < ch; c++) {
                double s = 0.0;
                for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                    s += ew[e] * p[(size_t)t->adj_col[e] * ch + c];
                }
                double pi = p[(size_t)i * ch + c];
                double qi = (am != 0.0 && ar != NULL ? am * ar[i] * pi : 0.0) +
                            bl * (dg[i] * pi - s);
                q[(size_t)i * ch + c] = qi;
                pq[c] += pi * qi;
            }
        }
        double a[3] = {0};
        for (uint32_t c = 0u; c < ch; c++) {
            if (!done[c] && pq[c] > 0.0) a[c] = rz[c] / pq[c];
        }
        double r2n[3] = {0}, rzn[3] = {0};
        for (uint32_t i = 0u; i < nv; i++) {
            for (uint32_t c = 0u; c < ch; c++) {
                size_t k = (size_t)i * ch + c;
                x[k] += a[c] * p[k];
                r[k] -= a[c] * q[k];
                r2n[c] += r[k] * r[k];
                rzn[c] += r[k] * r[k] * id[i];
            }
        }
        double b[3] = {0};
        for (uint32_t c = 0u; c < ch; c++) {
            r2[c] = r2n[c];
            if (r2n[c] <= tol2[c]) {
                done[c] = 1;
            } else if (rzn[c] > 0.0 && rz[c] > 0.0) {
                b[c] = rzn[c] / rz[c];
                rz[c] = rzn[c];
            }
        }
        for (uint32_t i = 0u; i < nv; i++) {
            for (uint32_t c = 0u; c < ch; c++) {
                size_t k = (size_t)i * ch + c;
                p[k] = id[i] * r[k] + b[c] * p[k];
            }
        }
    }
    free(r); free(p); free(q); free(id);
}

static void ref_geodesic_f64(const bm_mesh_topo *t, const float *verts,
                             uint32_t n_sources, const uint32_t *sources,
                             double time_scale, double *dist_out)
{
    const uint32_t nv = t->n_verts;
    const uint32_t nf = t->n_faces;
    double *ew = (double *)malloc((size_t)t->nnz_off * sizeof(double));
    double *dg = (double *)malloc((size_t)nv * sizeof(double));
    double *ar = (double *)malloc((size_t)nv * sizeof(double));
    double *nm = (double *)malloc(3u * (size_t)nv * sizeof(double));
    double *mh = (double *)malloc((size_t)nv * sizeof(double));
    double *gk = (double *)malloc((size_t)nv * sizeof(double));
    double *lp = (double *)malloc(3u * (size_t)nv * sizeof(double));
    ref_ddg_f64(t, verts, BM_MESH_DEFAULT_COT_CLAMP, 0, ew, dg, ar, nm, mh, gk,
                lp);

    double esum = 0.0;
    for (uint32_t i = 0u; i < nv; i++) {
        for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
            uint32_t j = t->adj_col[e];
            double dx = (double)verts[3u * j + 0u] - (double)verts[3u * i + 0u];
            double dy = (double)verts[3u * j + 1u] - (double)verts[3u * i + 1u];
            double dz = (double)verts[3u * j + 2u] - (double)verts[3u * i + 2u];
            esum += sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    const double h_mean = esum / (double)t->nnz_off;
    const double dt = time_scale * h_mean * h_mean;

    double *u = (double *)calloc(nv, sizeof(double));
    double *rhs = (double *)calloc(nv, sizeof(double));
    for (uint32_t k = 0u; k < n_sources; k++) rhs[sources[k]] = 1.0;
    ref_pcg_f64(t, ew, dg, ar, NULL, UINT32_MAX, 1u, 1.0, dt, rhs, u, 2000u,
                1.0e-12);

    double *fg = (double *)calloc(3u * (size_t)nf, sizeof(double));
    for (uint32_t f = 0u; f < nf; f++) {
        uint32_t i0 = t->faces[3u * f + 0u];
        uint32_t i1 = t->faces[3u * f + 1u];
        uint32_t i2 = t->faces[3u * f + 2u];
        double e01x = (double)verts[3u * i1 + 0u] - (double)verts[3u * i0 + 0u];
        double e01y = (double)verts[3u * i1 + 1u] - (double)verts[3u * i0 + 1u];
        double e01z = (double)verts[3u * i1 + 2u] - (double)verts[3u * i0 + 2u];
        double e02x = (double)verts[3u * i2 + 0u] - (double)verts[3u * i0 + 0u];
        double e02y = (double)verts[3u * i2 + 1u] - (double)verts[3u * i0 + 1u];
        double e02z = (double)verts[3u * i2 + 2u] - (double)verts[3u * i0 + 2u];
        double nx = e01y * e02z - e01z * e02y;
        double ny = e01z * e02x - e01x * e02z;
        double nz = e01x * e02y - e01y * e02x;
        double da = sqrt(nx * nx + ny * ny + nz * nz);
        if (da <= 1.0e-30) continue;
        nx /= da; ny /= da; nz /= da;
        double du1 = u[i1] - u[i0];
        double du2 = u[i2] - u[i0];
        double r1x = ny * (-e02z) - nz * (-e02y);
        double r1y = nz * (-e02x) - nx * (-e02z);
        double r1z = nx * (-e02y) - ny * (-e02x);
        double r2x = ny * e01z - nz * e01y;
        double r2y = nz * e01x - nx * e01z;
        double r2z = nx * e01y - ny * e01x;
        double gx = (du1 * r1x + du2 * r2x) / da;
        double gy = (du1 * r1y + du2 * r2y) / da;
        double gz = (du1 * r1z + du2 * r2z) / da;
        double gn = sqrt(gx * gx + gy * gy + gz * gz);
        if (gn > 1.0e-30) {
            fg[3u * f + 0u] = -gx / gn;
            fg[3u * f + 1u] = -gy / gn;
            fg[3u * f + 2u] = -gz / gn;
        }
    }

    const uint32_t pin = sources[0];
    memset(rhs, 0, (size_t)nv * sizeof(double));
    const double cc = (double)BM_MESH_DEFAULT_COT_CLAMP;
    for (uint32_t i = 0u; i < nv; i++) {
        if (i == pin) continue;
        double dv = 0.0;
        for (uint32_t idx = t->vf_ptr[i]; idx < t->vf_ptr[i + 1u]; idx++) {
            uint32_t fc = t->vf_fc[idx];
            uint32_t f = fc >> 2;
            uint32_t c = fc & 3u;
            uint32_t j = t->faces[3u * f + (c + 1u) % 3u];
            uint32_t k = t->faces[3u * f + (c + 2u) % 3u];
            double e1x = (double)verts[3u * j + 0u] - (double)verts[3u * i + 0u];
            double e1y = (double)verts[3u * j + 1u] - (double)verts[3u * i + 1u];
            double e1z = (double)verts[3u * j + 2u] - (double)verts[3u * i + 2u];
            double e2x = (double)verts[3u * k + 0u] - (double)verts[3u * i + 0u];
            double e2y = (double)verts[3u * k + 1u] - (double)verts[3u * i + 1u];
            double e2z = (double)verts[3u * k + 2u] - (double)verts[3u * i + 2u];
            double e3x = (double)verts[3u * k + 0u] - (double)verts[3u * j + 0u];
            double e3y = (double)verts[3u * k + 1u] - (double)verts[3u * j + 1u];
            double e3z = (double)verts[3u * k + 2u] - (double)verts[3u * j + 2u];
            double nx = e1y * e2z - e1z * e2y;
            double ny = e1z * e2x - e1x * e2z;
            double nz = e1x * e2y - e1y * e2x;
            double da = sqrt(nx * nx + ny * ny + nz * nz);
            if (da <= 1.0e-30) continue;
            double cj = -(e1x * e3x + e1y * e3y + e1z * e3z) / da;
            double ck = (e2x * e3x + e2y * e3y + e2z * e3z) / da;
            if (cj < -cc) cj = -cc; else if (cj > cc) cj = cc;
            if (ck < -cc) ck = -cc; else if (ck > cc) ck = cc;
            double xfx = fg[3u * f + 0u], xfy = fg[3u * f + 1u], xfz = fg[3u * f + 2u];
            dv += 0.5 * (ck * (e1x * xfx + e1y * xfy + e1z * xfz) +
                         cj * (e2x * xfx + e2y * xfy + e2z * xfz));
        }
        rhs[i] = -dv;
    }

    memset(dist_out, 0, (size_t)nv * sizeof(double));
    ref_pcg_f64(t, ew, dg, ar, NULL, pin, 1u, 0.0, 1.0, rhs, dist_out, 4000u,
                1.0e-12);
    double mins = dist_out[sources[0]];
    for (uint32_t k = 1u; k < n_sources; k++) {
        if (dist_out[sources[k]] < mins) mins = dist_out[sources[k]];
    }
    for (uint32_t i = 0u; i < nv; i++) dist_out[i] -= mins;

    free(ew); free(dg); free(ar); free(nm); free(mh); free(gk); free(lp);
    free(u); free(rhs); free(fg);
}

static void ref_polar_svd3_f64(const double S_in[9], double R_out[9])
{
    double sc = 0.0;
    for (int i = 0; i < 9; i++) {
        if (fabs(S_in[i]) > sc) sc = fabs(S_in[i]);
    }
    if (!(sc > 1.0e-30)) {
        for (int i = 0; i < 9; i++) R_out[i] = (i % 4 == 0) ? 1.0 : 0.0;
        return;
    }
    double S[9];
    for (int i = 0; i < 9; i++) S[i] = S_in[i] / sc;
    double a00 = S[0] * S[0] + S[3] * S[3] + S[6] * S[6];
    double a01 = S[0] * S[1] + S[3] * S[4] + S[6] * S[7];
    double a02 = S[0] * S[2] + S[3] * S[5] + S[6] * S[8];
    double a11 = S[1] * S[1] + S[4] * S[4] + S[7] * S[7];
    double a12 = S[1] * S[2] + S[4] * S[5] + S[7] * S[8];
    double a22 = S[2] * S[2] + S[5] * S[5] + S[8] * S[8];
    double V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sw = 0; sw < 12; sw++) {
        if (fabs(a01) > 1.0e-15) {
            double tau = (a11 - a00) / (2.0 * a01);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            double na00 = c * c * a00 - 2.0 * s * c * a01 + s * s * a11;
            double na11 = s * s * a00 + 2.0 * s * c * a01 + c * c * a11;
            double na02 = c * a02 - s * a12, na12 = s * a02 + c * a12;
            a00 = na00; a11 = na11; a01 = 0.0; a02 = na02; a12 = na12;
            for (int r = 0; r < 3; r++) {
                double v0 = V[0][r], v1 = V[1][r];
                V[0][r] = c * v0 - s * v1; V[1][r] = s * v0 + c * v1;
            }
        }
        if (fabs(a02) > 1.0e-15) {
            double tau = (a22 - a00) / (2.0 * a02);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            double na00 = c * c * a00 - 2.0 * s * c * a02 + s * s * a22;
            double na22 = s * s * a00 + 2.0 * s * c * a02 + c * c * a22;
            double na01 = c * a01 - s * a12, na12 = s * a01 + c * a12;
            a00 = na00; a22 = na22; a02 = 0.0; a01 = na01; a12 = na12;
            for (int r = 0; r < 3; r++) {
                double v0 = V[0][r], v2 = V[2][r];
                V[0][r] = c * v0 - s * v2; V[2][r] = s * v0 + c * v2;
            }
        }
        if (fabs(a12) > 1.0e-15) {
            double tau = (a22 - a11) / (2.0 * a12);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            double na11 = c * c * a11 - 2.0 * s * c * a12 + s * s * a22;
            double na22 = s * s * a11 + 2.0 * s * c * a12 + c * c * a22;
            double na01 = c * a01 - s * a02, na02 = s * a01 + c * a02;
            a11 = na11; a22 = na22; a12 = 0.0; a01 = na01; a02 = na02;
            for (int r = 0; r < 3; r++) {
                double v1 = V[1][r], v2 = V[2][r];
                V[1][r] = c * v1 - s * v2; V[2][r] = s * v1 + c * v2;
            }
        }
    }
    double ev[3] = {a00, a11, a22};
    for (int p = 0; p < 2; p++) {
        int b = p;
        for (int q = p + 1; q < 3; q++) if (ev[q] > ev[b]) b = q;
        if (b != p) {
            double te = ev[p]; ev[p] = ev[b]; ev[b] = te;
            for (int r = 0; r < 3; r++) {
                double tv = V[p][r]; V[p][r] = V[b][r]; V[b][r] = -tv;
            }
        }
    }
    double b0[3], b1[3];
    for (int r = 0; r < 3; r++) {
        b0[r] = S[r * 3 + 0] * V[0][0] + S[r * 3 + 1] * V[0][1] + S[r * 3 + 2] * V[0][2];
        b1[r] = S[r * 3 + 0] * V[1][0] + S[r * 3 + 1] * V[1][1] + S[r * 3 + 2] * V[1][2];
    }
    double n0 = sqrt(b0[0] * b0[0] + b0[1] * b0[1] + b0[2] * b0[2]);
    if (n0 <= 1.0e-15) {
        for (int i = 0; i < 9; i++) R_out[i] = (i % 4 == 0) ? 1.0 : 0.0;
        return;
    }
    double u0[3] = {b0[0] / n0, b0[1] / n0, b0[2] / n0};
    double d01 = b1[0] * u0[0] + b1[1] * u0[1] + b1[2] * u0[2];
    b1[0] -= d01 * u0[0]; b1[1] -= d01 * u0[1]; b1[2] -= d01 * u0[2];
    double n1 = sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]);
    double u1[3];
    if (n1 > 1.0e-12) {
        u1[0] = b1[0] / n1; u1[1] = b1[1] / n1; u1[2] = b1[2] / n1;
    } else {
        double e[3] = {0, 0, 0};
        if (fabs(u0[0]) <= fabs(u0[1]) && fabs(u0[0]) <= fabs(u0[2])) e[0] = 1.0;
        else if (fabs(u0[1]) <= fabs(u0[2])) e[1] = 1.0;
        else e[2] = 1.0;
        u1[0] = u0[1] * e[2] - u0[2] * e[1];
        u1[1] = u0[2] * e[0] - u0[0] * e[2];
        u1[2] = u0[0] * e[1] - u0[1] * e[0];
        double nl = sqrt(u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]);
        u1[0] /= nl; u1[1] /= nl; u1[2] /= nl;
    }
    double u2[3] = {u0[1] * u1[2] - u0[2] * u1[1],
                    u0[2] * u1[0] - u0[0] * u1[2],
                    u0[0] * u1[1] - u0[1] * u1[0]};
    V[2][0] = V[0][1] * V[1][2] - V[0][2] * V[1][1];
    V[2][1] = V[0][2] * V[1][0] - V[0][0] * V[1][2];
    V[2][2] = V[0][0] * V[1][1] - V[0][1] * V[1][0];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            R_out[r * 3 + c] = V[0][r] * u0[c] + V[1][r] * u1[c] + V[2][r] * u2[c];
        }
    }
}

static void ref_arap_f64(const bm_mesh_topo *t, const float *verts_rest,
                         const uint8_t *fx, const float *hpos, uint32_t n_iters,
                         double *v_out)
{
    const uint32_t nv = t->n_verts;
    double *ew = (double *)malloc((size_t)t->nnz_off * sizeof(double));
    double *dg = (double *)malloc((size_t)nv * sizeof(double));
    double *ar = (double *)malloc((size_t)nv * sizeof(double));
    double *nm = (double *)malloc(3u * (size_t)nv * sizeof(double));
    double *mh = (double *)malloc((size_t)nv * sizeof(double));
    double *gk = (double *)malloc((size_t)nv * sizeof(double));
    double *lp = (double *)malloc(3u * (size_t)nv * sizeof(double));
    ref_ddg_f64(t, verts_rest, BM_MESH_DEFAULT_COT_CLAMP, 0, ew, dg, ar, nm, mh,
                gk, lp);

    double *rots = (double *)malloc(9u * (size_t)nv * sizeof(double));
    double *rhs = (double *)calloc(3u * (size_t)nv, sizeof(double));
    for (uint32_t i = 0u; i < nv; i++) {
        for (int c = 0; c < 3; c++) {
            v_out[3u * i + c] = fx[i] ? (double)hpos[3u * i + c]
                                      : (double)verts_rest[3u * i + c];
        }
    }
    for (uint32_t it = 0u; it < n_iters; it++) {
        for (uint32_t i = 0u; i < nv; i++) {
            double S[9] = {0};
            for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                uint32_t j = t->adj_col[e];
                double w = ew[e];
                double dp[3] = {(double)verts_rest[3u * i + 0u] - verts_rest[3u * j + 0u],
                                (double)verts_rest[3u * i + 1u] - verts_rest[3u * j + 1u],
                                (double)verts_rest[3u * i + 2u] - verts_rest[3u * j + 2u]};
                double dq[3] = {v_out[3u * i + 0u] - v_out[3u * j + 0u],
                                v_out[3u * i + 1u] - v_out[3u * j + 1u],
                                v_out[3u * i + 2u] - v_out[3u * j + 2u]};
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) S[r * 3 + c] += w * dp[r] * dq[c];
                }
            }
            ref_polar_svd3_f64(S, rots + 9u * (size_t)i);
        }
        memset(rhs, 0, 3u * (size_t)nv * sizeof(double));
        for (uint32_t i = 0u; i < nv; i++) {
            if (fx[i]) continue;
            const double *Ri = rots + 9u * (size_t)i;
            double bx = 0.0, by = 0.0, bz = 0.0;
            for (uint32_t e = t->adj_ptr[i]; e < t->adj_ptr[i + 1u]; e++) {
                uint32_t j = t->adj_col[e];
                double w = ew[e];
                const double *Rj = rots + 9u * (size_t)j;
                double dp[3] = {(double)verts_rest[3u * i + 0u] - verts_rest[3u * j + 0u],
                                (double)verts_rest[3u * i + 1u] - verts_rest[3u * j + 1u],
                                (double)verts_rest[3u * i + 2u] - verts_rest[3u * j + 2u]};
                double hw = 0.5 * w;
                bx += hw * ((Ri[0] + Rj[0]) * dp[0] + (Ri[1] + Rj[1]) * dp[1] + (Ri[2] + Rj[2]) * dp[2]);
                by += hw * ((Ri[3] + Rj[3]) * dp[0] + (Ri[4] + Rj[4]) * dp[1] + (Ri[5] + Rj[5]) * dp[2]);
                bz += hw * ((Ri[6] + Rj[6]) * dp[0] + (Ri[7] + Rj[7]) * dp[1] + (Ri[8] + Rj[8]) * dp[2]);
                if (fx[j]) {
                    bx += w * (double)hpos[3u * j + 0u];
                    by += w * (double)hpos[3u * j + 1u];
                    bz += w * (double)hpos[3u * j + 2u];
                }
            }
            rhs[3u * i + 0u] = bx; rhs[3u * i + 1u] = by; rhs[3u * i + 2u] = bz;
        }
        ref_pcg_f64(t, ew, dg, ar, fx, UINT32_MAX, 3u, 0.0, 1.0, rhs, v_out,
                    2000u, 1.0e-12);
    }
    free(ew); free(dg); free(ar); free(nm); free(mh); free(gk); free(lp);
    free(rots); free(rhs);
}

// ---------------------------------------------------------------------------
// Non-HW CPU Verification Tests
// ---------------------------------------------------------------------------

static void test_validation_and_edge_cases(void)
{
    bm_mesh_topo t;
    const uint32_t tri_ok[3] = {0, 1, 2};
    const uint32_t tri_oob[3] = {0, 1, 3};
    const uint32_t tri_dup[3] = {0, 1, 1};
    CHECK(bm_mesh_topo_build(3u, 1u, NULL, &t) == BM_ERR_ARG, "null faces");
    CHECK(bm_mesh_topo_build(2u, 1u, tri_ok, &t) == BM_ERR_RANGE, "nv<3");
    CHECK(bm_mesh_topo_build(3u, 0u, tri_ok, &t) == BM_ERR_RANGE, "nf==0");
    CHECK(bm_mesh_topo_build(3u, 1u, tri_oob, &t) == BM_ERR_RANGE, "oob face");
    CHECK(bm_mesh_topo_build(3u, 1u, tri_dup, &t) == BM_ERR_RANGE, "dup face");
    CHECK(bm_mesh_topo_build(3u, 1u, tri_ok, &t) == BM_OK, "single tri build");
    CHECK(bm_mesh_topo_check(&t) == BM_OK, "single tri check");
    CHECK(t.n_edges == 3u && t.nnz_off == 6u, "single tri edges");

    // Parameter checks
    bm_mesh_params mp = {0};
    mp.flags = 1u << 10;
    CHECK(bm_mesh_params_check(&mp, 0u) == BM_ERR_ARG, "bad mesh flag");
    mp.flags = 0u;
    mp.cot_clamp = -1.0f;
    CHECK(bm_mesh_params_check(&mp, 0u) == BM_ERR_ARG, "neg cot_clamp");
    mp.cot_clamp = 0.0f;
    mp.threads = BM_MESH_MAX_THREADS + 1u;
    CHECK(bm_mesh_params_check(&mp, 0u) == BM_ERR_RANGE, "too many threads");

    bm_mesh_spmv_params sp = {0};
    sp.channels = 2u;
    CHECK(bm_mesh_spmv_params_check(&sp) == BM_ERR_ARG, "ch=2 invalid");
    sp.channels = 3u;
    sp.alpha = NAN;
    CHECK(bm_mesh_spmv_params_check(&sp) == BM_ERR_NONFINITE, "nan alpha");

    bm_mesh_smooth_params smp = {0};
    smp.method = BM_MESH_SMOOTH_TAUBIN;
    smp.lambda = 1.5f;
    CHECK(bm_mesh_smooth_params_check(&smp) == BM_ERR_RANGE, "lam>=1");
    smp.method = BM_MESH_SMOOTH_IMPLICIT;
    smp.dt = -0.1f;
    CHECK(bm_mesh_smooth_params_check(&smp) == BM_ERR_RANGE, "dt<=0");

    bm_mesh_geodesic_params gp = {0};
    gp.rtol = 1.5;
    CHECK(bm_mesh_geodesic_params_check(&gp) == BM_ERR_RANGE, "geo rtol>=1");

    bm_mesh_arap_params ap = {0};
    ap.energy_rtol = -1.0;
    CHECK(bm_mesh_arap_params_check(&ap) == BM_ERR_RANGE, "neg en_rtol");

    // Degenerate collinear triangle & NaN vertex & overlap checks
    float v_col[9] = {0, 0, 0, 1, 0, 0, 2, 0, 0};
    float v_nan[9] = {0, 0, 0, 1, 0, 0, 0, NAN, 0};
    float v_ok[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    float ew[6], dg[3], ar[3];
    CHECK(bm_cpu_mesh_cotan_laplacian_f32(&t, v_col, ew, dg, ar, NULL, NULL) ==
              BM_ERR_RANGE,
          "degenerate tri -> BM_ERR_RANGE");
    CHECK(bm_cpu_mesh_cotan_laplacian_f32(&t, v_nan, ew, dg, ar, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "NaN vertex -> BM_ERR_NONFINITE");
    CHECK(bm_cpu_mesh_cotan_laplacian_f32(&t, v_ok, ew, dg, dg, NULL, NULL) ==
              BM_ERR_ARG,
          "output overlap -> BM_ERR_ARG");
    CHECK(bm_cpu_mesh_cotan_laplacian_f32(&t, v_ok, ew, dg, ar, NULL, NULL) ==
              BM_OK,
          "single tri ok");
    CHECK(fabsf(ar[0] + ar[1] + ar[2] - 0.5f) < 1e-6f,
          "single tri mixed Voronoi sum == 0.5 (got %g)",
          ar[0] + ar[1] + ar[2]);

    // OOB geodesic source & zero ARAP pins
    uint32_t bad_src = 3u;
    float dist[3];
    CHECK(bm_cpu_mesh_geodesic_heat_f32(&t, v_ok, ew, dg, ar, 1u, &bad_src,
                                        dist, NULL, NULL) == BM_ERR_RANGE,
          "oob source -> BM_ERR_RANGE");
    uint8_t no_fx[3] = {0, 0, 0};
    float vo[9];
    CHECK(bm_cpu_mesh_arap_f32(&t, v_ok, NULL, ew, dg, no_fx, v_ok, vo, NULL,
                               NULL, NULL) == BM_ERR_RANGE,
          "zero ARAP handles -> BM_ERR_RANGE");

    bm_mesh_topo_free(&t);
}

static void test_analytical_ddg_and_gauss_bonnet(void)
{
    // 1. Subdivided icosphere (R = 2.5, genus 0, chi = 2 => Gauss-Bonnet = 4*pi)
    test_mesh sph;
    const double R = 2.5;
    build_icosphere(3u, R, &sph); // V = 642, F = 1280, E = 1920
    CHECK((int)sph.nv - (int)sph.topo.n_edges + (int)sph.nf == 2,
          "sphere Euler char == 2");

    float *ew = (float *)malloc((size_t)sph.topo.nnz_off * sizeof(float));
    float *dg = (float *)malloc((size_t)sph.nv * sizeof(float));
    float *ar = (float *)malloc((size_t)sph.nv * sizeof(float));
    float *ar2 = (float *)malloc((size_t)sph.nv * sizeof(float));
    float *nm = (float *)malloc(3u * (size_t)sph.nv * sizeof(float));
    float *mh = (float *)malloc((size_t)sph.nv * sizeof(float));
    float *gk = (float *)malloc((size_t)sph.nv * sizeof(float));
    float *lp = (float *)malloc(3u * (size_t)sph.nv * sizeof(float));

    double *r_ew = (double *)malloc((size_t)sph.topo.nnz_off * sizeof(double));
    double *r_dg = (double *)malloc((size_t)sph.nv * sizeof(double));
    double *r_ar = (double *)malloc((size_t)sph.nv * sizeof(double));
    double *r_nm = (double *)malloc(3u * (size_t)sph.nv * sizeof(double));
    double *r_h = (double *)malloc((size_t)sph.nv * sizeof(double));
    double *r_k = (double *)malloc((size_t)sph.nv * sizeof(double));
    double *r_lp = (double *)malloc(3u * (size_t)sph.nv * sizeof(double));

    ref_ddg_f64(&sph.topo, sph.verts, BM_MESH_DEFAULT_COT_CLAMP, 0, r_ew, r_dg,
                r_ar, r_nm, r_h, r_k, r_lp);

    bm_mesh_info ci = {0}, ki = {0};
    CHECK(bm_cpu_mesh_cotan_laplacian_f32(&sph.topo, sph.verts, ew, dg, ar,
                                          NULL, &ci) == BM_OK,
          "cpu cotan sphere");
    CHECK(bm_cpu_mesh_curvature_f32(&sph.topo, sph.verts, ar2, nm, mh, gk, lp,
                                    NULL, &ki) == BM_OK,
          "cpu curvature sphere");

    CHECK(rel_l2_f32_vs_f64(ew, r_ew, sph.topo.nnz_off) < 1e-5, "ew rel_l2");
    CHECK(rel_l2_f32_vs_f64(dg, r_dg, sph.nv) < 1e-5, "dg rel_l2");
    CHECK(rel_l2_f32_vs_f64(ar, r_ar, sph.nv) < 1e-5, "ar rel_l2");
    CHECK(rel_l2_f32_vs_f64(nm, r_nm, 3u * sph.nv) < 1e-5, "nm rel_l2");
    CHECK(rel_l2_f32_vs_f64(mh, r_h, sph.nv) < 1e-5, "H rel_l2");
    CHECK(rel_l2_f32_vs_f64(gk, r_k, sph.nv) < 1e-5, "K rel_l2");
    CHECK(rel_l2_f32_vs_f64(lp, r_lp, 3u * sph.nv) < 1e-5, "Lx rel_l2");

    // Exact symmetry L == L^T and exact zero row sums L * 1 == 0
    float max_asym = 0.0f;
    for (uint32_t i = 0u; i < sph.nv; i++) {
        double rsum = 0.0;
        for (uint32_t e = sph.topo.adj_ptr[i]; e < sph.topo.adj_ptr[i + 1u];
             e++) {
            uint32_t j = sph.topo.adj_col[e];
            rsum += (double)ew[e];
            float wji = -1.0f;
            for (uint32_t e2 = sph.topo.adj_ptr[j];
                 e2 < sph.topo.adj_ptr[j + 1u]; e2++) {
                if (sph.topo.adj_col[e2] == i) {
                    wji = ew[e2];
                    break;
                }
            }
            float d = fabsf(ew[e] - wji);
            if (d > max_asym) max_asym = d;
        }
        CHECK(fabs((double)dg[i] - rsum) < 1e-5 * fmax(1.0, rsum),
              "zero row sum at v=%u", i);
    }
    CHECK(max_asym < 1e-6f, "exact L == L^T max_asym=%g", max_asym);

    // Analytical sphere curvatures H = 1/R, K = 1/R^2, Gauss-Bonnet = 4*pi
    double gb_sph = 0.0, h_err_sum = 0.0, k_err_sum = 0.0, area_sum = 0.0;
    const double H_exact = 1.0 / R;
    const double K_exact = 1.0 / (R * R);
    for (uint32_t i = 0u; i < sph.nv; i++) {
        gb_sph += (double)gk[i] * (double)ar2[i];
        area_sum += (double)ar2[i];
        h_err_sum += fabs((double)mh[i] - H_exact) / H_exact;
        k_err_sum += fabs((double)gk[i] - K_exact) / K_exact;
        double nlen = sqrt((double)nm[3u * i] * nm[3u * i] +
                           (double)nm[3u * i + 1u] * nm[3u * i + 1u] +
                           (double)nm[3u * i + 2u] * nm[3u * i + 2u]);
        CHECK(fabs(nlen - 1.0) < 1e-5, "normalized normal at %u", i);
    }
    CHECK(fabs(gb_sph - 4.0 * PI_D) < 1e-3,
          "Sphere Gauss-Bonnet sum(K*A)=%.6f vs 4*pi=%.6f", gb_sph, 4.0 * PI_D);
    CHECK(h_err_sum / (double)sph.nv < 0.01,
          "Sphere H=1/R mean rel err=%.5f", h_err_sum / (double)sph.nv);
    CHECK(k_err_sum / (double)sph.nv < 0.02,
          "Sphere K=1/R^2 mean rel err=%.5f", k_err_sum / (double)sph.nv);
    CHECK(fabs(area_sum - 4.0 * PI_D * R * R) / (4.0 * PI_D * R * R) < 0.01,
          "Sphere surface area=%.4f vs %.4f", area_sum, 4.0 * PI_D * R * R);

    // SpMV L * 1 == 0 and L * X == lp
    float *ones = (float *)malloc((size_t)sph.nv * sizeof(float));
    float *y1 = (float *)malloc((size_t)sph.nv * sizeof(float));
    float *y3 = (float *)malloc(3u * (size_t)sph.nv * sizeof(float));
    for (uint32_t i = 0u; i < sph.nv; i++) ones[i] = 1.0f;
    bm_mesh_spmv_params sp1 = {1u, 0.0f, 1.0f, 0u, 0u};
    CHECK(bm_cpu_mesh_laplacian_spmv_f32(&sph.topo, ew, dg, NULL, ones, y1,
                                         &sp1, NULL) == BM_OK,
          "spmv 1ch");
    double max_l1 = 0.0;
    for (uint32_t i = 0u; i < sph.nv; i++) {
        if (fabs((double)y1[i]) > max_l1) max_l1 = fabs((double)y1[i]);
    }
    CHECK(max_l1 < 1e-5, "L * 1 == 0 max=%g", max_l1);
    bm_mesh_spmv_params sp3 = {3u, 0.0f, 1.0f, 0u, 0u};
    CHECK(bm_cpu_mesh_laplacian_spmv_f32(&sph.topo, ew, dg, NULL, sph.verts, y3,
                                         &sp3, NULL) == BM_OK,
          "spmv 3ch");
    CHECK(rel_l2_f32_vs_f32(y3, lp, 3u * sph.nv) < 1e-5, "SpMV L*X == lp");

    free(ones); free(y1); free(y3);
    free(ew); free(dg); free(ar); free(ar2); free(nm); free(mh); free(gk);
    free(lp); free(r_ew); free(r_dg); free(r_ar); free(r_nm); free(r_h);
    free(r_k); free(r_lp);
    test_mesh_free(&sph);

    // 2. Closed genus-1 torus (chi = 0 => Gauss-Bonnet sum(K * A) == 0.0!)
    test_mesh tor;
    build_torus(24u, 16u, 2.0, 0.7, &tor);
    CHECK((int)tor.nv - (int)tor.topo.n_edges + (int)tor.nf == 0,
          "torus Euler char == 0");
    float *tar = (float *)malloc((size_t)tor.nv * sizeof(float));
    float *tgk = (float *)malloc((size_t)tor.nv * sizeof(float));
    bm_mesh_info ti = {0};
    CHECK(bm_cpu_mesh_curvature_f32(&tor.topo, tor.verts, tar, NULL, NULL, tgk,
                                    NULL, NULL, &ti) == BM_OK,
          "cpu curvature torus");
    double gb_tor = 0.0;
    for (uint32_t i = 0u; i < tor.nv; i++) gb_tor += (double)tgk[i] * tar[i];
    CHECK(fabs(gb_tor) < 1e-3, "Torus Gauss-Bonnet sum(K*A)=%.6f vs 0.0",
          gb_tor);
    free(tar); free(tgk);
    test_mesh_free(&tor);

    // 3. Non-manifold 3-face-edge mesh + obtuse triangle fallback verification
    const uint32_t nm_faces[9] = {0, 1, 2, 0, 1, 3, 0, 1, 4};
    const float nm_verts[15] = {
        0.0f, 0.0f, 0.0f,
        2.0f, 0.0f, 0.0f,
        -0.5f, 1.0f, 0.0f,  // obtuse at vertex 0!
        1.0f, 0.0f, 1.2f,
        1.0f, -1.0f, 0.4f
    };
    bm_mesh_topo nmt;
    CHECK(bm_mesh_topo_build(5u, 3u, nm_faces, &nmt) == BM_OK, "nm build");
    CHECK(nmt.has_non_manifold == 1u, "detected non-manifold edge");
    float *n_ew = (float *)malloc((size_t)nmt.nnz_off * sizeof(float));
    float n_dg[5], n_ar[5], n_nm[15], n_h[5], n_k[5], n_lp[15];
    double *rn_ew = (double *)malloc((size_t)nmt.nnz_off * sizeof(double));
    double rn_dg[5], rn_ar[5], rn_nm[15], rn_h[5], rn_k[5], rn_lp[15];
    ref_ddg_f64(&nmt, nm_verts, BM_MESH_DEFAULT_COT_CLAMP, 0, rn_ew, rn_dg,
                rn_ar, rn_nm, rn_h, rn_k, rn_lp);
    CHECK(bm_cpu_mesh_cotan_laplacian_f32(&nmt, nm_verts, n_ew, n_dg, n_ar,
                                          NULL, NULL) == BM_OK,
          "nm cotan");
    CHECK(bm_cpu_mesh_curvature_f32(&nmt, nm_verts, n_ar, n_nm, n_h, n_k, n_lp,
                                    NULL, NULL) == BM_OK,
          "nm curv");
    CHECK(rel_l2_f32_vs_f64(n_ew, rn_ew, nmt.nnz_off) < 1e-5, "nm ew parity");
    CHECK(rel_l2_f32_vs_f64(n_ar, rn_ar, 5u) < 1e-5, "nm area parity");
    CHECK(rel_l2_f32_vs_f64(n_h, rn_h, 5u) < 1e-5, "nm H parity");
    CHECK(rel_l2_f32_vs_f64(n_k, rn_k, 5u) < 1e-5, "nm K parity");
    free(n_ew); free(rn_ew);
    bm_mesh_topo_free(&nmt);
}

static void test_cpu_smoothing_geodesic_arap(void)
{
    // --- Pillar 2: Taubin non-shrinking fairing & Implicit MCF PCG ---
    test_mesh sph;
    build_icosphere(3u, 1.0, &sph); // V = 642
    float *noisy = (float *)malloc(3u * (size_t)sph.nv * sizeof(float));
    float *out_t = (float *)malloc(3u * (size_t)sph.nv * sizeof(float));
    float *out_i = (float *)malloc(3u * (size_t)sph.nv * sizeof(float));
    uint64_t seed = 13101ull;
    double var_in = 0.0, r_in_mean = 0.0;
    for (uint32_t i = 0u; i < sph.nv; i++) {
        double dr = 0.06 * rng_sym(&seed);
        double s = 1.0 + dr;
        noisy[3u * i + 0u] = (float)((double)sph.verts[3u * i + 0u] * s);
        noisy[3u * i + 1u] = (float)((double)sph.verts[3u * i + 1u] * s);
        noisy[3u * i + 2u] = (float)((double)sph.verts[3u * i + 2u] * s);
        r_in_mean += s;
        var_in += dr * dr;
    }
    r_in_mean /= (double)sph.nv;
    var_in /= (double)sph.nv;

    bm_mesh_smooth_params tp = {0};
    tp.method = BM_MESH_SMOOTH_TAUBIN;
    tp.n_iters = 20u;
    tp.lambda = 0.5f;
    tp.mu = -0.53f;
    CHECK(bm_cpu_mesh_smooth_f32(&sph.topo, noisy, NULL, NULL, NULL, NULL, NULL,
                                 out_t, &tp, NULL) == BM_OK,
          "cpu taubin");
    double r_out_mean = 0.0, var_out = 0.0;
    for (uint32_t i = 0u; i < sph.nv; i++) {
        double r = sqrt((double)out_t[3u * i] * out_t[3u * i] +
                        (double)out_t[3u * i + 1u] * out_t[3u * i + 1u] +
                        (double)out_t[3u * i + 2u] * out_t[3u * i + 2u]);
        r_out_mean += r;
        var_out += (r - 1.0) * (r - 1.0);
    }
    r_out_mean /= (double)sph.nv;
    var_out /= (double)sph.nv;
    CHECK(fabs(r_out_mean - r_in_mean) < 0.015,
          "Taubin preserves radius: %.5f vs %.5f", r_out_mean, r_in_mean);
    CHECK(var_out < var_in * 0.15,
          "Taubin removes noise: var %.6f -> %.6f", var_in, var_out);

    // Implicit MCF PCG vs pure-double reference
    double *r_ew = (double *)malloc((size_t)sph.topo.nnz_off * sizeof(double));
    double *r_dg = (double *)malloc((size_t)sph.nv * sizeof(double));
    double *r_ar = (double *)malloc((size_t)sph.nv * sizeof(double));
    double *r_nm = (double *)malloc(3u * (size_t)sph.nv * sizeof(double));
    double *r_h = (double *)malloc((size_t)sph.nv * sizeof(double));
    double *r_k = (double *)malloc((size_t)sph.nv * sizeof(double));
    double *r_lp = (double *)malloc(3u * (size_t)sph.nv * sizeof(double));
    ref_ddg_f64(&sph.topo, noisy, BM_MESH_DEFAULT_COT_CLAMP, 0, r_ew, r_dg,
                r_ar, r_nm, r_h, r_k, r_lp);

    uint8_t *fx = (uint8_t *)calloc(sph.nv, 1u);
    fx[0] = 1u; fx[1] = 1u;
    double *rhs64 = (double *)calloc(3u * (size_t)sph.nv, sizeof(double));
    double *x64 = (double *)malloc(3u * (size_t)sph.nv * sizeof(double));
    const double dt_imp = 0.01;
    for (uint32_t i = 0u; i < sph.nv; i++) {
        for (int c = 0; c < 3; c++) x64[3u * i + c] = (double)noisy[3u * i + c];
        if (!fx[i]) {
            for (int c = 0; c < 3; c++) {
                double b = r_ar[i] * (double)noisy[3u * i + c];
                for (uint32_t e = sph.topo.adj_ptr[i];
                     e < sph.topo.adj_ptr[i + 1u]; e++) {
                    uint32_t nb = sph.topo.adj_col[e];
                    if (fx[nb]) b += dt_imp * r_ew[e] * (double)noisy[3u * nb + c];
                }
                rhs64[3u * i + c] = b;
            }
        }
    }
    ref_pcg_f64(&sph.topo, r_ew, r_dg, r_ar, fx, UINT32_MAX, 3u, 1.0, dt_imp,
                rhs64, x64, 300u, 1.0e-10);
    bm_mesh_smooth_params ip = {0};
    ip.method = BM_MESH_SMOOTH_IMPLICIT;
    ip.n_iters = 1u;
    ip.dt = (float)dt_imp;
    ip.max_pcg_iters = 300u;
    ip.pcg_rtol = 1.0e-6;
    bm_mesh_info si = {0};
    CHECK(bm_cpu_mesh_smooth_f32(&sph.topo, noisy, NULL, NULL, NULL, fx, NULL,
                                 out_i, &ip, &si) == BM_OK,
          "cpu implicit smooth");
    CHECK(si.converged == 1 && si.rel_residual <= 1.0e-5,
          "implicit PCG converged=%d res=%g", si.converged, si.rel_residual);
    CHECK(rel_l2_f32_vs_f64(out_i, x64, 3u * sph.nv) < 1e-4,
          "implicit smooth vs f64 rel_l2=%g",
          rel_l2_f32_vs_f64(out_i, x64, 3u * sph.nv));
    free(noisy); free(out_t); free(out_i); free(fx); free(rhs64); free(x64);
    free(r_ew); free(r_dg); free(r_ar); free(r_nm); free(r_h); free(r_k);
    free(r_lp);
    test_mesh_free(&sph);

    // --- Pillar 3: Crane Geodesics-in-Heat (f64 Parity, Sphere & Planar) ---
    // (a) Default t = h_mean^2 (time_scale = 1.0) on V = 162 icosphere vs f64
    test_mesh sph_s;
    build_icosphere(2u, 1.5, &sph_s);
    float *gd_s = (float *)malloc((size_t)sph_s.nv * sizeof(float));
    double *gd_s64 = (double *)malloc((size_t)sph_s.nv * sizeof(double));
    uint32_t src0 = 0u;
    bm_mesh_geodesic_params gp_def = {0};
    gp_def.time_scale = 1.0f;
    gp_def.max_heat_iters = 200u;
    gp_def.max_poisson_iters = 800u;
    gp_def.rtol = 1.0e-6;
    bm_mesh_info gis = {0};
    CHECK(bm_cpu_mesh_geodesic_heat_f32(&sph_s.topo, sph_s.verts, NULL, NULL,
                                        NULL, 1u, &src0, gd_s, &gp_def,
                                        &gis) == BM_OK,
          "cpu geodesic default t=h^2");
    ref_geodesic_f64(&sph_s.topo, sph_s.verts, 1u, &src0, 1.0, gd_s64);
    CHECK(rel_l2_f32_vs_f64(gd_s, gd_s64, sph_s.nv) < 1e-4,
          "geodesic default t=h^2 vs f64 rel_l2=%.3e",
          rel_l2_f32_vs_f64(gd_s, gd_s64, sph_s.nv));
    free(gd_s); free(gd_s64);
    test_mesh_free(&sph_s);

    // (b) Subdivided sphere V = 2562: great-circle geodesic + pure-f64 parity
    test_mesh sph4;
    const double Rs = 2.0;
    build_icosphere(4u, Rs, &sph4); // V = 2562
    float *gdist = (float *)malloc((size_t)sph4.nv * sizeof(float));
    double *gdist64 = (double *)malloc((size_t)sph4.nv * sizeof(double));
    bm_mesh_geodesic_params gp = {0};
    gp.time_scale = 25.0f;
    gp.max_heat_iters = 300u;
    gp.max_poisson_iters = 800u;
    gp.rtol = 1.0e-6;
    bm_mesh_info gi = {0};
    CHECK(bm_cpu_mesh_geodesic_heat_f32(&sph4.topo, sph4.verts, NULL, NULL,
                                        NULL, 1u, &src0, gdist, &gp, &gi) ==
              BM_OK,
          "cpu geodesic sphere");
    CHECK(gi.converged == 1 && fabsf(gdist[src0]) < 1e-6f,
          "geodesic sphere conv=%d src_dist=%g", gi.converged, gdist[src0]);
    ref_geodesic_f64(&sph4.topo, sph4.verts, 1u, &src0, 25.0, gdist64);
    CHECK(rel_l2_f32_vs_f64(gdist, gdist64, sph4.nv) < 1e-4,
          "Sphere geodesic vs f64 rel_l2=%.3e",
          rel_l2_f32_vs_f64(gdist, gdist64, sph4.nv));
    double s_num = 0.0, s_den = 0.0;
    const double sx = sph4.verts[3u * src0 + 0u];
    const double sy = sph4.verts[3u * src0 + 1u];
    const double sz = sph4.verts[3u * src0 + 2u];
    for (uint32_t i = 0u; i < sph4.nv; i++) {
        double dotv = ((double)sph4.verts[3u * i + 0u] * sx +
                       (double)sph4.verts[3u * i + 1u] * sy +
                       (double)sph4.verts[3u * i + 2u] * sz) /
                      (Rs * Rs);
        if (dotv > 1.0) dotv = 1.0;
        if (dotv < -1.0) dotv = -1.0;
        double exact = Rs * acos(dotv);
        double d = (double)gdist[i] - exact;
        s_num += d * d;
        s_den += exact * exact;
    }
    const double sph_geo_err = sqrt(s_num / s_den);
    CHECK(sph_geo_err < 0.015,
          "Sphere great-circle geodesic rel_l2=%.5f", sph_geo_err);
    free(gdist); free(gdist64);
    test_mesh_free(&sph4);

    // (c) Planar Euclidean distance check + pure-f64 parity
    test_mesh grid;
    build_planar_grid(33u, 33u, 4.0, 4.0, 0.0, &grid);
    float *pdist = (float *)malloc((size_t)grid.nv * sizeof(float));
    double *pdist64 = (double *)malloc((size_t)grid.nv * sizeof(double));
    uint32_t psrc = 16u * 33u + 16u; // center (2.0, 2.0, 0.0)
    bm_mesh_geodesic_params gp_pl = gp;
    gp_pl.time_scale = 3.5f;
    bm_mesh_info pgi = {0};
    CHECK(bm_cpu_mesh_geodesic_heat_f32(&grid.topo, grid.verts, NULL, NULL,
                                        NULL, 1u, &psrc, pdist, &gp_pl,
                                        &pgi) == BM_OK,
          "cpu geodesic planar");
    ref_geodesic_f64(&grid.topo, grid.verts, 1u, &psrc, 3.5, pdist64);
    CHECK(rel_l2_f32_vs_f64(pdist, pdist64, grid.nv) < 1e-4,
          "Planar geodesic vs f64 rel_l2=%.3e",
          rel_l2_f32_vs_f64(pdist, pdist64, grid.nv));
    double p_num = 0.0, p_den = 0.0;
    for (uint32_t i = 0u; i < grid.nv; i++) {
        double dx = (double)grid.verts[3u * i + 0u] - 2.0;
        double dy = (double)grid.verts[3u * i + 1u] - 2.0;
        double exact = sqrt(dx * dx + dy * dy);
        double d = (double)pdist[i] - exact;
        p_num += d * d;
        p_den += exact * exact;
    }
    const double plane_geo_err = sqrt(p_num / p_den);
    CHECK(plane_geo_err < 0.03,
          "Planar Euclidean geodesic rel_l2=%.5f", plane_geo_err);
    free(pdist); free(pdist64);

    // --- Pillar 4: ARAP Exact Rigid Invariance, SO(3), & Monotonic Energy ---
    // (a) Arbitrary 3D rotation Q in SO(3) + translation t => E_ARAP == 0!
    test_mesh sph2;
    build_icosphere(2u, 1.5, &sph2); // V = 162
    // Build exact rotation Q = Rz(0.7) * Ry(-0.5) * Rx(1.1)
    double ax = 1.1, ay = -0.5, az = 0.7;
    double cx = cos(ax), sx_ = sin(ax), cy = cos(ay), sy_ = sin(ay),
           cz = cos(az), sz_ = sin(az);
    double Q[9] = {
        cz * cy, cz * sy_ * sx_ - sz_ * cx, cz * sy_ * cx + sz_ * sx_,
        sz_ * cy, sz_ * sy_ * sx_ + cz * cx, sz_ * sy_ * cx - cz * sx_,
        -sy_, cy * sx_, cy * cx
    };
    double tr[3] = {1.25, -2.5, 0.75};
    float *rigid_pose = (float *)malloc(3u * (size_t)sph2.nv * sizeof(float));
    float *vout = (float *)malloc(3u * (size_t)sph2.nv * sizeof(float));
    float *rots = (float *)malloc(9u * (size_t)sph2.nv * sizeof(float));
    uint8_t *afix = (uint8_t *)calloc(sph2.nv, 1u);
    for (uint32_t i = 0u; i < sph2.nv; i++) {
        double px = sph2.verts[3u * i + 0u];
        double py = sph2.verts[3u * i + 1u];
        double pz = sph2.verts[3u * i + 2u];
        rigid_pose[3u * i + 0u] = (float)(Q[0] * px + Q[1] * py + Q[2] * pz + tr[0]);
        rigid_pose[3u * i + 1u] = (float)(Q[3] * px + Q[4] * py + Q[5] * pz + tr[1]);
        rigid_pose[3u * i + 2u] = (float)(Q[6] * px + Q[7] * py + Q[8] * pz + tr[2]);
        if (i < 6u) afix[i] = 1u;
    }
    bm_mesh_arap_params ap = {0};
    ap.n_iters = 5u;
    ap.max_pcg_iters = 200u;
    ap.pcg_rtol = 1.0e-6;
    bm_mesh_info ai = {0};
    CHECK(bm_cpu_mesh_arap_f32(&sph2.topo, sph2.verts, rigid_pose, NULL, NULL,
                               afix, rigid_pose, vout, rots, &ap, &ai) == BM_OK,
          "cpu ARAP rigid");
    CHECK(ai.energy < 1e-8, "ARAP rigid invariance E=%.3e", ai.energy);
    CHECK(rel_l2_f32_vs_f32(vout, rigid_pose, 3u * sph2.nv) < 1e-5,
          "ARAP rigid pose exact");
    // Verify EVERY R_i has R_i^T R_i == I and det(R_i) == +1
    for (uint32_t i = 0u; i < sph2.nv; i++) {
        const float *R = rots + 9u * (size_t)i;
        double det = (double)R[0] * ((double)R[4] * R[8] - (double)R[5] * R[7]) -
                     (double)R[1] * ((double)R[3] * R[8] - (double)R[5] * R[6]) +
                     (double)R[2] * ((double)R[3] * R[7] - (double)R[4] * R[6]);
        CHECK(fabs(det - 1.0) < 1e-4, "ARAP det(R_%u)=%.6f", i, det);
        double oerr = 0.0;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                double s = 0.0;
                for (int k = 0; k < 3; k++) s += (double)R[k * 3 + r] * R[k * 3 + c];
                double d = s - (r == c ? 1.0 : 0.0);
                if (fabs(d) > oerr) oerr = fabs(d);
            }
        }
        CHECK(oerr < 1e-4, "ARAP R_%u^T R_%u == I err=%g", i, i, oerr);
    }

    // (b) Non-rigid bending deformation on planar grid: strict monotonic E decrease
    //     + rank-2 flat-mesh SO(3) check!
    uint8_t *gfix = (uint8_t *)calloc(grid.nv, 1u);
    float *ghp = (float *)malloc(3u * (size_t)grid.nv * sizeof(float));
    float *gvout = (float *)malloc(3u * (size_t)grid.nv * sizeof(float));
    float *grots = (float *)malloc(9u * (size_t)grid.nv * sizeof(float));
    memcpy(ghp, grid.verts, 3u * (size_t)grid.nv * sizeof(float));
    for (uint32_t iy = 0u; iy < 33u; iy++) {
        gfix[iy * 33u + 0u] = 1u;
        uint32_t ir = iy * 33u + 32u;
        gfix[ir] = 1u;
        ghp[3u * ir + 0u] = 3.2f;
        ghp[3u * ir + 2u] = 1.4f;
    }
    double prev_e = 1.0e30;
    for (uint32_t k = 1u; k <= 6u; k++) {
        bm_mesh_arap_params apk = {k, 400u, 1.0e-6, 0.0, 0.0f, 0u, 0u};
        bm_mesh_info aik = {0};
        CHECK(bm_cpu_mesh_arap_f32(&grid.topo, grid.verts, NULL, NULL, NULL,
                                   gfix, ghp, gvout, grots, &apk, &aik) ==
                  BM_OK,
              "cpu ARAP grid iter=%u", k);
        CHECK(aik.energy <= prev_e + 1e-5,
              "ARAP monotonic energy iter=%u: %.6f > %.6f", k, aik.energy,
              prev_e);
        prev_e = aik.energy;
    }
    // Check det(R) == +1 on flat rank-2 mesh
    for (uint32_t i = 0u; i < grid.nv; i++) {
        const float *R = grots + 9u * (size_t)i;
        double det = (double)R[0] * ((double)R[4] * R[8] - (double)R[5] * R[7]) -
                     (double)R[1] * ((double)R[3] * R[8] - (double)R[5] * R[6]) +
                     (double)R[2] * ((double)R[3] * R[7] - (double)R[4] * R[6]);
        CHECK(fabs(det - 1.0) < 1e-4, "flat ARAP det(R_%u)=%.6f", i, det);
    }

    // (c) Non-rigid ARAP on sphere vs pure-double reference (rel_l2 < 1e-4)
    float *sph_hp = (float *)malloc(3u * (size_t)sph2.nv * sizeof(float));
    double *sph_ar64 = (double *)malloc(3u * (size_t)sph2.nv * sizeof(double));
    memcpy(sph_hp, sph2.verts, 3u * (size_t)sph2.nv * sizeof(float));
    memset(afix, 0, sph2.nv);
    for (uint32_t i = 0u; i < 6u; i++) {
        afix[i] = 1u;
        sph_hp[3u * i + 2u] += 0.35f;
    }
    for (uint32_t i = sph2.nv - 6u; i < sph2.nv; i++) {
        afix[i] = 1u;
        sph_hp[3u * i + 2u] -= 0.35f;
    }
    bm_mesh_arap_params ap64 = {6u, 500u, 1.0e-6, 0.0, 0.0f, 0u, 0u};
    CHECK(bm_cpu_mesh_arap_f32(&sph2.topo, sph2.verts, NULL, NULL, NULL, afix,
                               sph_hp, vout, rots, &ap64, &ai) == BM_OK,
          "cpu ARAP non-rigid sphere");
    ref_arap_f64(&sph2.topo, sph2.verts, afix, sph_hp, 6u, sph_ar64);
    CHECK(rel_l2_f32_vs_f64(vout, sph_ar64, 3u * sph2.nv) < 1e-4,
          "ARAP vs pure-f64 rel_l2=%.3e",
          rel_l2_f32_vs_f64(vout, sph_ar64, 3u * sph2.nv));
    free(sph_hp); free(sph_ar64);

    free(rigid_pose); free(vout); free(rots); free(afix);
    free(gfix); free(ghp); free(gvout); free(grots);
    test_mesh_free(&sph2);
    test_mesh_free(&grid);
}

typedef struct cpu_tsan_arg {
    const test_mesh *m;
    const float *ew;
    const float *dg;
    const float *ar;
    int tid;
    int err;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *raw)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)raw;
    const test_mesh *m = a->m;
    const uint32_t nv = m->nv;
    float *ew = (float *)malloc((size_t)m->topo.nnz_off * sizeof(float));
    float *dg = (float *)malloc((size_t)nv * sizeof(float));
    float *ar = (float *)malloc((size_t)nv * sizeof(float));
    float *h = (float *)malloc((size_t)nv * sizeof(float));
    float *y = (float *)malloc(3u * (size_t)nv * sizeof(float));
    float *vout = (float *)malloc(3u * (size_t)nv * sizeof(float));
    float *dist = (float *)malloc((size_t)nv * sizeof(float));
    uint8_t *fx = (uint8_t *)calloc(nv, 1u);
    fx[0] = 1u; fx[1] = 1u;
    uint32_t src = (uint32_t)(a->tid % 4);
    bm_mesh_params mp = {0.0f, 2u, 0u};
    bm_mesh_spmv_params sp = {3u, 0.0f, 1.0f, 2u, 0u};
    bm_mesh_smooth_params smp = {BM_MESH_SMOOTH_TAUBIN, 3u, 0.5f, -0.53f,
                                 0.0f, 0u, 0.0, 0.0f, 2u, 0u};
    bm_mesh_geodesic_params gp = {1.0f, 0.0f, 0.0f, 40u, 80u, 1e-4, 0.0f, 2u,
                                  0u};
    bm_mesh_arap_params ap = {2u, 40u, 1e-4, 0.0, 0.0f, 2u, 0u};
    for (int rep = 0; rep < 3; rep++) {
        if (bm_cpu_mesh_cotan_laplacian_f32(&m->topo, m->verts, ew, dg, ar, &mp,
                                            NULL) != BM_OK ||
            bm_cpu_mesh_curvature_f32(&m->topo, m->verts, ar, NULL, h, NULL,
                                      NULL, &mp, NULL) != BM_OK ||
            bm_cpu_mesh_laplacian_spmv_f32(&m->topo, a->ew, a->dg, NULL,
                                           m->verts, y, &sp, NULL) != BM_OK ||
            bm_cpu_mesh_smooth_f32(&m->topo, m->verts, a->ew, a->dg, NULL, NULL,
                                   NULL, vout, &smp, NULL) != BM_OK ||
            bm_cpu_mesh_geodesic_heat_f32(&m->topo, m->verts, a->ew, a->dg,
                                          a->ar, 1u, &src, dist, &gp, NULL) !=
                BM_OK ||
            bm_cpu_mesh_arap_f32(&m->topo, m->verts, NULL, a->ew, a->dg, fx,
                                 m->verts, vout, NULL, &ap, NULL) != BM_OK) {
            a->err = 1;
            break;
        }
    }
    free(ew); free(dg); free(ar); free(h); free(y); free(vout); free(dist);
    free(fx);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    test_mesh m;
    build_icosphere(2u, 1.0, &m);
    float *ew = (float *)malloc((size_t)m.topo.nnz_off * sizeof(float));
    float *dg = (float *)malloc((size_t)m.nv * sizeof(float));
    float *ar = (float *)malloc((size_t)m.nv * sizeof(float));
    CHECK(bm_cpu_mesh_cotan_laplacian_f32(&m.topo, m.verts, ew, dg, ar, NULL,
                                          NULL) == BM_OK,
          "tsan prep");
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].m = &m; args[i].ew = ew; args[i].dg = dg; args[i].ar = ar;
        args[i].tid = i; args[i].err = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].err == 0, "cpu tsan worker %d failed", i);
    }
    free(ew); free(dg); free(ar);
    test_mesh_free(&m);
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU & Whole-Machine HETERO Tests (test_mesh hw)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, const void *src,
                                     size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    if (b != nil) {
        memset(b.contents, 0, sz);
        if (src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    }
    return b;
}

static id<MTLBuffer> make_priv_from(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    const void *src, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> p = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModePrivate];
    if (p == nil) return nil;
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg = make_shared_buf(dev, src, bytes);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg
              sourceOffset:0u
                  toBuffer:p
         destinationOffset:0u
                      size:sz];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return p;
}

static void readback_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                          id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg = make_shared_buf(dev, NULL, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv
          sourceOffset:0u
              toBuffer:stg
     destinationOffset:0u
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t off,
                                     size_t doc_bytes, size_t tail)
{
    size_t total = off + doc_bytes + tail;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    return b;
}

static void check_canaries(id<MTLBuffer> b, size_t off, size_t doc_bytes,
                           size_t tail, const char *label)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) {
            CHECK(0, "%s pre-canary corrupted at byte %zu (got 0x%02x)", label,
                  i, p[i]);
            return;
        }
    }
    for (size_t i = 0u; i < tail; i++) {
        if (p[off + doc_bytes + i] != 0xA5u) {
            CHECK(0, "%s post-canary corrupted at +%zu (got 0x%02x)", label, i,
                  p[off + doc_bytes + i]);
            return;
        }
    }
}

static void test_hw_parity_and_modes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    test_mesh m;
    build_icosphere(3u, 1.8, &m); // V = 642, F = 1280
    const uint32_t nv = m.nv;
    const size_t v_b = (size_t)nv * 3u * sizeof(float);
    const size_t w_b = (size_t)m.topo.nnz_off * sizeof(float);
    const size_t s_b = (size_t)nv * sizeof(float);
    const size_t r_b = (size_t)nv * 9u * sizeof(float);

    // Build noisy coordinates, pinned mask, handle targets, multi-sources.
    float *noisy = (float *)malloc(v_b);
    float *hpos = (float *)malloc(v_b);
    uint8_t *fx = (uint8_t *)calloc(nv, 1u);
    uint64_t seed = 13199ull;
    for (uint32_t i = 0u; i < nv; i++) {
        double s = 1.0 + 0.05 * rng_sym(&seed);
        noisy[3u * i + 0u] = (float)(m.verts[3u * i + 0u] * s);
        noisy[3u * i + 1u] = (float)(m.verts[3u * i + 1u] * s);
        noisy[3u * i + 2u] = (float)(m.verts[3u * i + 2u] * s);
        hpos[3u * i + 0u] = m.verts[3u * i + 0u];
        hpos[3u * i + 1u] = m.verts[3u * i + 1u];
        hpos[3u * i + 2u] = m.verts[3u * i + 2u];
        if (i < 8u) {
            fx[i] = 1u;
            hpos[3u * i + 2u] += 0.25f;
        } else if (i >= nv - 8u) {
            fx[i] = 1u;
            hpos[3u * i + 2u] -= 0.25f;
        }
    }
    uint32_t srcs[2] = {0u, 17u};

    // CPU reference outputs
    float *c_ew = (float *)malloc(w_b);
    float *c_dg = (float *)malloc(s_b);
    float *c_ar = (float *)malloc(s_b);
    float *c_nm = (float *)malloc(v_b);
    float *c_mh = (float *)malloc(s_b);
    float *c_gk = (float *)malloc(s_b);
    float *c_lp = (float *)malloc(v_b);
    float *c_sp = (float *)malloc(v_b);
    float *c_tb = (float *)malloc(v_b);
    float *c_im = (float *)malloc(v_b);
    float *c_gd = (float *)malloc(s_b);
    float *c_ap = (float *)malloc(v_b);
    float *c_rt = (float *)malloc(r_b);

    bm_mesh_spmv_params sp = {3u, 0.25f, 1.0f, 0u, 0u};
    bm_mesh_smooth_params tp = {BM_MESH_SMOOTH_TAUBIN, 8u, 0.5f, -0.53f,
                                0.0f, 0u, 0.0, 0.0f, 0u, 0u};
    bm_mesh_smooth_params ip = {BM_MESH_SMOOTH_IMPLICIT, 1u, 0.0f, 0.0f,
                                0.01f, 200u, 1.0e-6, 0.0f, 0u, 0u};
    bm_mesh_geodesic_params gp = {10.0f, 0.0f, 0.0f, 160u, 500u, 1.0e-5, 0.0f,
                                  0u, 0u};
    bm_mesh_arap_params ap = {5u, 200u, 1.0e-5, 0.0, 0.0f, 0u, 0u};

    CHECK(bm_cpu_mesh_cotan_laplacian_f32(&m.topo, m.verts, c_ew, c_dg, c_ar,
                                          NULL, NULL) == BM_OK,
          "hw ref cotan");
    CHECK(bm_cpu_mesh_curvature_f32(&m.topo, m.verts, c_ar, c_nm, c_mh, c_gk,
                                    c_lp, NULL, NULL) == BM_OK,
          "hw ref curv");
    CHECK(bm_cpu_mesh_laplacian_spmv_f32(&m.topo, c_ew, c_dg, c_ar, noisy, c_sp,
                                         &sp, NULL) == BM_OK,
          "hw ref spmv");
    CHECK(bm_cpu_mesh_smooth_f32(&m.topo, noisy, c_ew, c_dg, NULL, fx, hpos,
                                 c_tb, &tp, NULL) == BM_OK,
          "hw ref taubin");
    CHECK(bm_cpu_mesh_smooth_f32(&m.topo, noisy, c_ew, c_dg, c_ar, fx, hpos,
                                 c_im, &ip, NULL) == BM_OK,
          "hw ref implicit");
    CHECK(bm_cpu_mesh_geodesic_heat_f32(&m.topo, m.verts, c_ew, c_dg, c_ar, 2u,
                                        srcs, c_gd, &gp, NULL) == BM_OK,
          "hw ref geo");
    CHECK(bm_cpu_mesh_arap_f32(&m.topo, m.verts, NULL, c_ew, c_dg, fx, hpos,
                               c_ap, c_rt, &ap, NULL) == BM_OK,
          "hw ref arap");

    id<MTLBuffer> vb = make_shared_buf(dev, m.verts, v_b);
    id<MTLBuffer> nb = make_shared_buf(dev, noisy, v_b);
    id<MTLBuffer> hpb = make_shared_buf(dev, hpos, v_b);
    id<MTLBuffer> fxb = make_shared_buf(dev, fx, nv);
    id<MTLBuffer> srcb = make_shared_buf(dev, srcs, sizeof srcs);
    id<MTLBuffer> ewb = make_shared_buf(dev, NULL, w_b);
    id<MTLBuffer> dgb = make_shared_buf(dev, NULL, s_b);
    id<MTLBuffer> arb = make_shared_buf(dev, NULL, s_b);
    id<MTLBuffer> nmb = make_shared_buf(dev, NULL, v_b);
    id<MTLBuffer> mhb = make_shared_buf(dev, NULL, s_b);
    id<MTLBuffer> gkb = make_shared_buf(dev, NULL, s_b);
    id<MTLBuffer> lpb = make_shared_buf(dev, NULL, v_b);
    id<MTLBuffer> yb = make_shared_buf(dev, NULL, v_b);
    id<MTLBuffer> vob = make_shared_buf(dev, NULL, v_b);
    id<MTLBuffer> db = make_shared_buf(dev, NULL, s_b);
    id<MTLBuffer> rotb = make_shared_buf(dev, NULL, r_b);

    const bm_mesh_mode modes[4] = {BM_MESH_GPU, BM_MESH_AUTO, BM_MESH_CPU,
                                   BM_MESH_HETERO};
    for (int mi = 0; mi < 4; mi++) {
        bm_gpu_mesh *ctx = NULL;
        bm_gpu_mesh_topo *gt = NULL;
        char msg[256];
        CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                                 modes[mi], &ctx, msg, sizeof msg) == BM_OK,
              "create mode %d: %s", mi, msg);
        CHECK(bm_gpu_mesh_topo_create(ctx, &m.topo, &gt) == BM_OK,
              "topo_create mode %d", mi);

        bm_mesh_info info = {0};
        CHECK(bm_gpu_mesh_cotan_laplacian_f32(
                  ctx, gt, (__bridge void *)vb, (__bridge void *)ewb,
                  (__bridge void *)dgb, (__bridge void *)arb, NULL, &info) ==
                  BM_OK,
              "cotan mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)ewb.contents, c_ew,
                                m.topo.nnz_off) < 1e-5,
              "cotan ew parity mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)dgb.contents, c_dg, nv) < 1e-5,
              "cotan dg parity mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)arb.contents, c_ar, nv) < 1e-5,
              "cotan ar parity mode %d", mi);

        CHECK(bm_gpu_mesh_curvature_f32(
                  ctx, gt, (__bridge void *)vb, (__bridge void *)arb,
                  (__bridge void *)nmb, (__bridge void *)mhb,
                  (__bridge void *)gkb, (__bridge void *)lpb, NULL, &info) ==
                  BM_OK,
              "curv mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)nmb.contents, c_nm, 3u * nv) <
                  1e-5,
              "curv nm parity mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)mhb.contents, c_mh, nv) < 1e-5,
              "curv H parity mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)gkb.contents, c_gk, nv) < 1e-5,
              "curv K parity mode %d", mi);

        CHECK(bm_gpu_mesh_laplacian_spmv_f32(
                  ctx, gt, (__bridge void *)ewb, (__bridge void *)dgb,
                  (__bridge void *)arb, (__bridge void *)nb,
                  (__bridge void *)yb, &sp, &info) == BM_OK,
              "spmv mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)yb.contents, c_sp, 3u * nv) <
                  1e-5,
              "spmv parity mode %d", mi);

        CHECK(bm_gpu_mesh_smooth_f32(
                  ctx, gt, (__bridge void *)nb, (__bridge void *)ewb,
                  (__bridge void *)dgb, NULL, (__bridge void *)fxb,
                  (__bridge void *)hpb, (__bridge void *)vob, &tp, &info) ==
                  BM_OK,
              "taubin mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)vob.contents, c_tb, 3u * nv) <
                  1e-4,
              "taubin parity mode %d", mi);

        CHECK(bm_gpu_mesh_smooth_f32(
                  ctx, gt, (__bridge void *)nb, (__bridge void *)ewb,
                  (__bridge void *)dgb, (__bridge void *)arb,
                  (__bridge void *)fxb, (__bridge void *)hpb,
                  (__bridge void *)vob, &ip, &info) == BM_OK,
              "implicit mode %d", mi);
        CHECK(info.converged == 1, "implicit converged mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)vob.contents, c_im, 3u * nv) <
                  1e-4,
              "implicit parity mode %d", mi);

        CHECK(bm_gpu_mesh_geodesic_heat_f32(
                  ctx, gt, (__bridge void *)vb, (__bridge void *)ewb,
                  (__bridge void *)dgb, (__bridge void *)arb, 2u,
                  (__bridge void *)srcb, (__bridge void *)db, &gp, &info) ==
                  BM_OK,
              "geo mode %d", mi);
        CHECK(info.converged == 1, "geo converged mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)db.contents, c_gd, nv) < 1e-4,
              "geo parity mode %d", mi);

        CHECK(bm_gpu_mesh_arap_f32(
                  ctx, gt, (__bridge void *)vb, NULL, (__bridge void *)ewb,
                  (__bridge void *)dgb, (__bridge void *)fxb,
                  (__bridge void *)hpb, (__bridge void *)vob,
                  (__bridge void *)rotb, &ap, &info) == BM_OK,
              "arap mode %d", mi);
        CHECK(info.converged == 1, "arap converged mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)vob.contents, c_ap, 3u * nv) <
                  1e-4,
              "arap verts parity mode %d", mi);
        CHECK(rel_l2_f32_vs_f32((const float *)rotb.contents, c_rt, 9u * nv) <
                  1e-3,
              "arap rots parity mode %d", mi);

        // Early energy_rtol ARAP, multi-step implicit PCG stats, & fixed-iters PCG parity
        if (modes[mi] == BM_MESH_GPU) {
            bm_mesh_arap_params ap_early = {20u, 200u, 1.0e-5, 0.05, 0.0f, 0u,
                                            0u};
            bm_mesh_info ie = {0};
            CHECK(bm_gpu_mesh_arap_f32(
                      ctx, gt, (__bridge void *)vb, NULL, (__bridge void *)ewb,
                      (__bridge void *)dgb, (__bridge void *)fxb,
                      (__bridge void *)hpb, (__bridge void *)vob,
                      (__bridge void *)rotb, &ap_early, &ie) == BM_OK,
                  "arap early stop");
            CHECK(ie.converged == 1 && ie.iters < 20u && ie.energy > 0.0,
                  "arap early stop fired cleanly: iters=%u E=%g", ie.iters,
                  ie.energy);

            // Multi-step implicit smooth (n_iters=2) total PCG iters parity
            bm_mesh_smooth_params ip1 = {BM_MESH_SMOOTH_IMPLICIT, 1u, 0.0f,
                                         0.0f, 0.01f, 200u, 1.0e-6, 0.0f, 0u,
                                         0u};
            bm_mesh_smooth_params ip2 = ip1;
            ip2.n_iters = 2u;
            bm_mesh_info g1 = {0}, g2 = {0}, c2 = {0};
            float *c_im2 = (float *)malloc(v_b);
            CHECK(bm_cpu_mesh_smooth_f32(&m.topo, noisy, c_ew, c_dg, c_ar, fx,
                                         hpos, c_im2, &ip2, &c2) == BM_OK,
                  "cpu implicit 2-step");
            CHECK(bm_gpu_mesh_smooth_f32(
                      ctx, gt, (__bridge void *)nb, (__bridge void *)ewb,
                      (__bridge void *)dgb, (__bridge void *)arb,
                      (__bridge void *)fxb, (__bridge void *)hpb,
                      (__bridge void *)vob, &ip1, &g1) == BM_OK,
                  "gpu implicit 1-step");
            CHECK(bm_gpu_mesh_smooth_f32(
                      ctx, gt, (__bridge void *)nb, (__bridge void *)ewb,
                      (__bridge void *)dgb, (__bridge void *)arb,
                      (__bridge void *)fxb, (__bridge void *)hpb,
                      (__bridge void *)vob, &ip2, &g2) == BM_OK,
                  "gpu implicit 2-step");
            CHECK(g2.converged == 1 && g2.iters > g1.iters &&
                      (g2.iters + 2u >= c2.iters) &&
                      (c2.iters + 2u >= g2.iters),
                  "gpu implicit 2-step summed iters: g1=%u g2=%u cpu=%u",
                  g1.iters, g2.iters, c2.iters);
            CHECK(rel_l2_f32_vs_f32((const float *)vob.contents, c_im2,
                                    3u * nv) < 1e-4,
                  "gpu implicit 2-step parity");
            free(c_im2);

            // Fixed-iters PCG flag parity on CPU & GPU: must preserve solution & report converged==1
            bm_mesh_smooth_params ip_fx = ip1;
            ip_fx.max_pcg_iters = g1.iters + 10u;
            ip_fx.flags = BM_MESH_FLAG_PCG_FIXED_ITERS;
            bm_mesh_info cfx = {0}, gfx = {0};
            float *c_im_fx = (float *)malloc(v_b);
            CHECK(bm_cpu_mesh_smooth_f32(&m.topo, noisy, c_ew, c_dg, c_ar, fx,
                                         hpos, c_im_fx, &ip_fx, &cfx) == BM_OK,
                  "cpu implicit fixed-iters");
            CHECK(cfx.iters == ip_fx.max_pcg_iters && cfx.converged == 1,
                  "cpu fixed-iters parity: iters=%u/%u conv=%d", cfx.iters,
                  ip_fx.max_pcg_iters, cfx.converged);
            CHECK(rel_l2_f32_vs_f32(c_im_fx, c_im, 3u * nv) < 1e-5,
                  "cpu fixed-iters solution preserved");
            CHECK(bm_gpu_mesh_smooth_f32(
                      ctx, gt, (__bridge void *)nb, (__bridge void *)ewb,
                      (__bridge void *)dgb, (__bridge void *)arb,
                      (__bridge void *)fxb, (__bridge void *)hpb,
                      (__bridge void *)vob, &ip_fx, &gfx) == BM_OK,
                  "gpu implicit fixed-iters");
            CHECK(gfx.iters == ip_fx.max_pcg_iters && gfx.converged == 1,
                  "gpu fixed-iters parity: iters=%u/%u conv=%d", gfx.iters,
                  ip_fx.max_pcg_iters, gfx.converged);
            CHECK(rel_l2_f32_vs_f32((const float *)vob.contents, c_im,
                                    3u * nv) < 1e-4,
                  "gpu fixed-iters solution preserved");
            free(c_im_fx);
        }

        bm_gpu_mesh_topo_free(gt);
        bm_gpu_mesh_free(ctx);
    }

    free(noisy); free(hpos); free(fx);
    free(c_ew); free(c_dg); free(c_ar); free(c_nm); free(c_mh); free(c_gk);
    free(c_lp); free(c_sp); free(c_tb); free(c_im); free(c_gd); free(c_ap);
    free(c_rt);
    test_mesh_free(&m);
}

// Geodesic heat and ARAP are iterative solves and the CPU engine is 1.3-4.8x
// faster than the GPU below their cuts, so AUTO must keep such a mesh on the CPU
// and return the CPU engine's own output; at the cut it must use the GPU.
static void test_hw_auto_solve_cuts(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_mesh_geodesic_params gp = {0};
    gp.max_heat_iters = 160u;
    const uint32_t src[1] = {0u};
    char msg[256];

    // 1. Below the cut (V = 10242): AUTO routes to the CPU engine.
    test_mesh m;
    build_icosphere(5u, 1.8, &m);
    const uint32_t nv = m.nv;
    CHECK(nv >= 4096u && nv < 65536u, "below-cut mesh has %u verts", nv);
    const size_t v_b = (size_t)nv * 3u * sizeof(float);
    const size_t s_b = (size_t)nv * sizeof(float);
    float *c_gd = (float *)malloc(s_b);
    bm_mesh_info ci = {0};
    CHECK(bm_cpu_mesh_geodesic_heat_f32(&m.topo, m.verts, NULL, NULL, NULL, 1u,
                                        src, c_gd, &gp, &ci) == BM_OK,
          "geo cpu reference");
    CHECK(ci.gpu_verts == 0u, "cpu reference touched the GPU");

    id<MTLBuffer> vb = make_shared_buf(dev, m.verts, v_b);
    id<MTLBuffer> srcb = make_shared_buf(dev, src, sizeof src);
    id<MTLBuffer> db = make_shared_buf(dev, NULL, s_b);
    bm_gpu_mesh *ctx = NULL;
    bm_gpu_mesh_topo *gt = NULL;
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_AUTO, &ctx, msg, sizeof msg) == BM_OK,
          "auto create: %s", msg);
    CHECK(bm_gpu_mesh_topo_create(ctx, &m.topo, &gt) == BM_OK, "auto topo");
    bm_mesh_info ai = {0};
    CHECK(bm_gpu_mesh_geodesic_heat_f32(
              ctx, gt, (__bridge void *)vb, NULL, NULL, NULL, 1u,
              (__bridge void *)srcb, (__bridge void *)db, &gp, &ai) == BM_OK,
          "auto geo below the cut");
    CHECK(ai.gpu_verts == 0u, "AUTO put %u of %u verts on the GPU", ai.gpu_verts,
          nv);
    CHECK(ai.cpu_verts == nv, "AUTO cpu_verts %u != %u", ai.cpu_verts, nv);
    CHECK(memcmp(db.contents, c_gd, s_b) == 0,
          "AUTO geodesic output is not the CPU engine's output");
    bm_gpu_mesh_topo_free(gt);
    bm_gpu_mesh_free(ctx);

    // 2. The same mesh under BM_MESH_GPU still runs on the GPU, so the routing
    //    above is a decision and not a missing kernel path.
    ctx = NULL;
    gt = NULL;
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_GPU, &ctx, msg, sizeof msg) == BM_OK,
          "gpu create: %s", msg);
    CHECK(bm_gpu_mesh_topo_create(ctx, &m.topo, &gt) == BM_OK, "gpu topo");
    bm_mesh_info gi = {0};
    CHECK(bm_gpu_mesh_geodesic_heat_f32(
              ctx, gt, (__bridge void *)vb, NULL, NULL, NULL, 1u,
              (__bridge void *)srcb, (__bridge void *)db, &gp, &gi) == BM_OK,
          "gpu geo");
    CHECK(gi.gpu_verts == nv, "GPU mode kept %u of %u verts on the CPU",
          nv - gi.gpu_verts, nv);
    CHECK(rel_l2_f32_vs_f32((const float *)db.contents, c_gd, nv) < 1e-4,
          "gpu geodesic parity");
    bm_gpu_mesh_topo_free(gt);
    bm_gpu_mesh_free(ctx);
    test_mesh_free(&m);
    free(c_gd);

    // 3. ARAP below the cut (V = 10242) also stays on the CPU.
    test_mesh a;
    build_icosphere(5u, 1.8, &a);
    const uint32_t anv = a.nv;
    const size_t av_b = (size_t)anv * 3u * sizeof(float);
    uint8_t *afx = (uint8_t *)calloc(anv, 1u);
    float *ahp = (float *)malloc(av_b);
    memcpy(ahp, a.verts, av_b);
    for (uint32_t i = 0u; i < 8u; i++) {
        afx[i] = 1u;
        ahp[3u * i + 2u] += 0.25f;
    }
    float *c_ap = (float *)malloc(av_b);
    bm_mesh_arap_params ap = {0};
    bm_mesh_info ac = {0};
    CHECK(bm_cpu_mesh_arap_f32(&a.topo, a.verts, NULL, NULL, NULL, afx, ahp, c_ap, NULL,
                               &ap, &ac) == BM_OK,
          "arap cpu reference");
    CHECK(ac.gpu_verts == 0u, "arap cpu reference touched the GPU");
    id<MTLBuffer> avb = make_shared_buf(dev, a.verts, av_b);
    id<MTLBuffer> afb = make_shared_buf(dev, afx, anv);
    id<MTLBuffer> ahb = make_shared_buf(dev, ahp, av_b);
    id<MTLBuffer> aob = make_shared_buf(dev, NULL, av_b);
    ctx = NULL;
    gt = NULL;
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_AUTO, &ctx, msg, sizeof msg) == BM_OK,
          "arap auto create: %s", msg);
    CHECK(bm_gpu_mesh_topo_create(ctx, &a.topo, &gt) == BM_OK, "arap auto topo");
    bm_mesh_info ai2 = {0};
    CHECK(bm_gpu_mesh_arap_f32(ctx, gt, (__bridge void *)avb, NULL, NULL, NULL,
                               (__bridge void *)afb, (__bridge void *)ahb,
                               (__bridge void *)aob, NULL, &ap, &ai2) == BM_OK,
          "auto arap below the cut");
    CHECK(ai2.gpu_verts == 0u, "AUTO put %u of %u arap verts on the GPU",
          ai2.gpu_verts, anv);
    CHECK(ai2.cpu_verts == anv, "AUTO arap cpu_verts %u != %u", ai2.cpu_verts, anv);
    CHECK(memcmp(aob.contents, c_ap, av_b) == 0,
          "AUTO ARAP output is not the CPU engine's output");
    bm_gpu_mesh_topo_free(gt);
    bm_gpu_mesh_free(ctx);
    ctx = NULL;
    gt = NULL;
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_GPU, &ctx, msg, sizeof msg) == BM_OK,
          "arap gpu create: %s", msg);
    CHECK(bm_gpu_mesh_topo_create(ctx, &a.topo, &gt) == BM_OK, "arap gpu topo");
    bm_mesh_info ag = {0};
    CHECK(bm_gpu_mesh_arap_f32(ctx, gt, (__bridge void *)avb, NULL, NULL, NULL,
                               (__bridge void *)afb, (__bridge void *)ahb,
                               (__bridge void *)aob, NULL, &ap, &ag) == BM_OK,
          "gpu arap");
    CHECK(ag.gpu_verts == anv, "GPU mode kept %u of %u arap verts on the CPU",
          anv - ag.gpu_verts, anv);
    CHECK(rel_l2_f32_vs_f32((const float *)aob.contents, c_ap, 3u * anv) < 1e-4,
          "gpu arap parity");
    bm_gpu_mesh_topo_free(gt);
    bm_gpu_mesh_free(ctx);
    free(afx);
    free(ahp);
    free(c_ap);
    test_mesh_free(&a);

    // 4. At the geodesic cut (V = 48000) AUTO hands the solve to the GPU.
    test_mesh g;
    build_planar_grid(400u, 120u, 1.0, 1.0, 0.5, &g);
    CHECK(g.nv == 48000u, "cut mesh has %u verts", g.nv);
    const size_t gv_b = (size_t)g.nv * 3u * sizeof(float);
    const size_t gs_b = (size_t)g.nv * sizeof(float);
    id<MTLBuffer> gvb = make_shared_buf(dev, g.verts, gv_b);
    id<MTLBuffer> gdb = make_shared_buf(dev, NULL, gs_b);
    ctx = NULL;
    gt = NULL;
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_AUTO, &ctx, msg, sizeof msg) == BM_OK,
          "auto create at the cut: %s", msg);
    CHECK(bm_gpu_mesh_topo_create(ctx, &g.topo, &gt) == BM_OK, "auto topo at the cut");
    bm_mesh_info bi = {0};
    CHECK(bm_gpu_mesh_geodesic_heat_f32(
              ctx, gt, (__bridge void *)gvb, NULL, NULL, NULL, 1u,
              (__bridge void *)srcb, (__bridge void *)gdb, &gp, &bi) == BM_OK,
          "auto geo at the cut");
    CHECK(bi.gpu_verts == g.nv, "AUTO kept %u of %u verts on the CPU at the cut",
          g.nv - bi.gpu_verts, g.nv);
    bm_gpu_mesh_topo_free(gt);
    bm_gpu_mesh_free(ctx);
    test_mesh_free(&g);

    // 5. At the ARAP cut (V = 32000) AUTO also hands the solve to the GPU.
    test_mesh h;
    build_planar_grid(320u, 100u, 1.0, 1.0, 0.5, &h);
    CHECK(h.nv == 32000u, "arap cut mesh has %u verts", h.nv);
    const size_t hv_b = (size_t)h.nv * 3u * sizeof(float);
    uint8_t *hfx = (uint8_t *)calloc(h.nv, 1u);
    float *hhp = (float *)malloc(hv_b);
    memcpy(hhp, h.verts, hv_b);
    for (uint32_t i = 0u; i < 8u; i++) {
        hfx[i] = 1u;
        hhp[3u * i + 2u] += 0.25f;
    }
    id<MTLBuffer> hvb = make_shared_buf(dev, h.verts, hv_b);
    id<MTLBuffer> hfb = make_shared_buf(dev, hfx, h.nv);
    id<MTLBuffer> hhb = make_shared_buf(dev, hhp, hv_b);
    id<MTLBuffer> hob = make_shared_buf(dev, NULL, hv_b);
    ctx = NULL;
    gt = NULL;
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_AUTO, &ctx, msg, sizeof msg) == BM_OK,
          "arap cut create: %s", msg);
    CHECK(bm_gpu_mesh_topo_create(ctx, &h.topo, &gt) == BM_OK, "arap cut topo");
    bm_mesh_info hi = {0};
    CHECK(bm_gpu_mesh_arap_f32(ctx, gt, (__bridge void *)hvb, NULL, NULL, NULL,
                               (__bridge void *)hfb, (__bridge void *)hhb,
                               (__bridge void *)hob, NULL, &ap, &hi) == BM_OK,
          "auto arap at the cut");
    CHECK(hi.gpu_verts == h.nv, "AUTO kept %u of %u arap verts on the CPU at the cut",
          h.nv - hi.gpu_verts, h.nv);
    bm_gpu_mesh_topo_free(gt);
    bm_gpu_mesh_free(ctx);
    free(hfx);
    free(hhp);
    test_mesh_free(&h);
}

static void test_hw_status_and_private_matrix(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    // Minimal single-triangle mesh V = 3, F = 1 + full-slot private buffer matrix!
    const uint32_t tri_f[3] = {0, 1, 2};
    const float tri_v[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const float tri_col[9] = {0, 0, 0, 1, 0, 0, 2, 0, 0};
    const float tri_nan[9] = {0, 0, 0, NAN, 0, 0, 0, 1, 0};
    const uint8_t tri_fx[3] = {1, 0, 0};
    const uint8_t tri_nofx[3] = {0, 0, 0};
    const uint32_t tri_src[1] = {0u};
    const uint32_t tri_bad_src[1] = {3u};

    bm_mesh_topo t1;
    CHECK(bm_mesh_topo_build(3u, 1u, tri_f, &t1) == BM_OK, "t1 build");

    bm_gpu_mesh *ctx_gpu = NULL, *ctx_auto = NULL, *ctx_cpu = NULL,
                *ctx_het = NULL;
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_GPU, &ctx_gpu, NULL, 0u) == BM_OK,
          "create gpu");
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_AUTO, &ctx_auto, NULL, 0u) == BM_OK,
          "create auto");
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_CPU, &ctx_cpu, NULL, 0u) == BM_OK,
          "create cpu");
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_HETERO, &ctx_het, NULL, 0u) == BM_OK,
          "create het");
    bm_gpu_mesh_topo *gt = NULL;
    CHECK(bm_gpu_mesh_topo_create(ctx_gpu, &t1, &gt) == BM_OK, "gt1 create");

    // 1. Distinct GPU status codes (BM_ERR_NONFINITE vs BM_ERR_RANGE) on private & shared
    id<MTLBuffer> p_nan = make_priv_from(dev, q, tri_nan, sizeof tri_nan);
    id<MTLBuffer> p_col = make_priv_from(dev, q, tri_col, sizeof tri_col);
    id<MTLBuffer> p_v = make_priv_from(dev, q, tri_v, sizeof tri_v);
    id<MTLBuffer> p_ew = make_priv_from(dev, q, NULL, 6u * sizeof(float));
    id<MTLBuffer> p_dg = make_priv_from(dev, q, NULL, 3u * sizeof(float));
    id<MTLBuffer> p_ar = make_priv_from(dev, q, NULL, 3u * sizeof(float));
    id<MTLBuffer> p_nm = make_priv_from(dev, q, NULL, 9u * sizeof(float));
    id<MTLBuffer> p_mh = make_priv_from(dev, q, NULL, 3u * sizeof(float));
    id<MTLBuffer> p_gk = make_priv_from(dev, q, NULL, 3u * sizeof(float));
    id<MTLBuffer> p_lp = make_priv_from(dev, q, NULL, 9u * sizeof(float));
    id<MTLBuffer> p_y = make_priv_from(dev, q, NULL, 9u * sizeof(float));
    id<MTLBuffer> p_vo = make_priv_from(dev, q, NULL, 9u * sizeof(float));
    id<MTLBuffer> p_fx = make_priv_from(dev, q, tri_fx, 3u);
    id<MTLBuffer> p_nofx = make_priv_from(dev, q, tri_nofx, 3u);
    id<MTLBuffer> p_src = make_priv_from(dev, q, tri_src, 4u);
    id<MTLBuffer> p_bsrc = make_priv_from(dev, q, tri_bad_src, 4u);
    id<MTLBuffer> p_dist = make_priv_from(dev, q, NULL, 3u * sizeof(float));
    id<MTLBuffer> p_rot = make_priv_from(dev, q, NULL, 27u * sizeof(float));

    CHECK(bm_gpu_mesh_cotan_laplacian_f32(
              ctx_gpu, gt, (__bridge void *)p_nan, (__bridge void *)p_ew,
              (__bridge void *)p_dg, (__bridge void *)p_ar, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "GPU private NaN -> BM_ERR_NONFINITE");
    CHECK(bm_gpu_mesh_cotan_laplacian_f32(
              ctx_gpu, gt, (__bridge void *)p_col, (__bridge void *)p_ew,
              (__bridge void *)p_dg, (__bridge void *)p_ar, NULL, NULL) ==
              BM_ERR_RANGE,
          "GPU private degenerate -> BM_ERR_RANGE");

    // 2. ALL-PRIVATE minimal V=3, F=1 under BOTH BM_MESH_GPU and BM_MESH_AUTO!
    bm_gpu_mesh *priv_ok_ctxs[2] = {ctx_gpu, ctx_auto};
    for (int ci = 0; ci < 2; ci++) {
        bm_gpu_mesh *c = priv_ok_ctxs[ci];
        CHECK(bm_gpu_mesh_cotan_laplacian_f32(
                  c, gt, (__bridge void *)p_v, (__bridge void *)p_ew,
                  (__bridge void *)p_dg, (__bridge void *)p_ar, NULL, NULL) ==
                  BM_OK,
              "all-priv V=3 cotan ci=%d", ci);
        float rb_ar[3];
        readback_priv(dev, q, p_ar, rb_ar, sizeof rb_ar);
        CHECK(fabsf(rb_ar[0] + rb_ar[1] + rb_ar[2] - 0.5f) < 1e-5f,
              "all-priv V=3 area sum == 0.5");

        CHECK(bm_gpu_mesh_curvature_f32(
                  c, gt, (__bridge void *)p_v, (__bridge void *)p_ar,
                  (__bridge void *)p_nm, (__bridge void *)p_mh,
                  (__bridge void *)p_gk, (__bridge void *)p_lp, NULL, NULL) ==
                  BM_OK,
              "all-priv V=3 curv ci=%d", ci);
        CHECK(bm_gpu_mesh_laplacian_spmv_f32(
                  c, gt, (__bridge void *)p_ew, (__bridge void *)p_dg,
                  (__bridge void *)p_ar, (__bridge void *)p_v,
                  (__bridge void *)p_y, NULL, NULL) == BM_OK,
              "all-priv V=3 spmv ci=%d", ci);
        bm_mesh_smooth_params sp_t = {BM_MESH_SMOOTH_TAUBIN, 2u, 0.5f, -0.53f,
                                      0.0f, 0u, 0.0, 0.0f, 0u, 0u};
        CHECK(bm_gpu_mesh_smooth_f32(
                  c, gt, (__bridge void *)p_v, (__bridge void *)p_ew,
                  (__bridge void *)p_dg, NULL, (__bridge void *)p_fx,
                  (__bridge void *)p_v, (__bridge void *)p_vo, &sp_t, NULL) ==
                  BM_OK,
              "all-priv V=3 taubin ci=%d", ci);
        bm_mesh_smooth_params sp_i = {BM_MESH_SMOOTH_IMPLICIT, 1u, 0.0f, 0.0f,
                                      0.01f, 30u, 1e-5, 0.0f, 0u, 0u};
        CHECK(bm_gpu_mesh_smooth_f32(
                  c, gt, (__bridge void *)p_v, (__bridge void *)p_ew,
                  (__bridge void *)p_dg, (__bridge void *)p_ar,
                  (__bridge void *)p_fx, (__bridge void *)p_v,
                  (__bridge void *)p_vo, &sp_i, NULL) == BM_OK,
              "all-priv V=3 implicit ci=%d", ci);
        CHECK(bm_gpu_mesh_geodesic_heat_f32(
                  c, gt, (__bridge void *)p_v, (__bridge void *)p_ew,
                  (__bridge void *)p_dg, (__bridge void *)p_ar, 1u,
                  (__bridge void *)p_src, (__bridge void *)p_dist, NULL,
                  NULL) == BM_OK,
              "all-priv V=3 geo ci=%d", ci);
        CHECK(bm_gpu_mesh_geodesic_heat_f32(
                  c, gt, (__bridge void *)p_v, (__bridge void *)p_ew,
                  (__bridge void *)p_dg, (__bridge void *)p_ar, 1u,
                  (__bridge void *)p_bsrc, (__bridge void *)p_dist, NULL,
                  NULL) == BM_ERR_RANGE,
              "all-priv V=3 bad src -> BM_ERR_RANGE");
        bm_mesh_arap_params ap1 = {2u, 30u, 1e-5, 0.0, 0.0f, 0u, 0u};
        CHECK(bm_gpu_mesh_arap_f32(
                  c, gt, (__bridge void *)p_v, NULL, (__bridge void *)p_ew,
                  (__bridge void *)p_dg, (__bridge void *)p_fx,
                  (__bridge void *)p_v, (__bridge void *)p_vo,
                  (__bridge void *)p_rot, &ap1, NULL) == BM_OK,
              "all-priv V=3 arap ci=%d", ci);
        CHECK(bm_gpu_mesh_arap_f32(
                  c, gt, (__bridge void *)p_v, NULL, (__bridge void *)p_ew,
                  (__bridge void *)p_dg, (__bridge void *)p_nofx,
                  (__bridge void *)p_v, (__bridge void *)p_vo,
                  (__bridge void *)p_rot, &ap1, NULL) == BM_ERR_RANGE,
              "all-priv V=3 zero pins -> BM_ERR_RANGE");
        // Poison private scratch W1 with NaN via smooth, then verify ARAP zero pins
        // still returns exact BM_ERR_RANGE (indirect guard prevents reading stale rhs_b).
        CHECK(bm_gpu_mesh_smooth_f32(
                  c, gt, (__bridge void *)p_nan, (__bridge void *)p_ew,
                  (__bridge void *)p_dg, (__bridge void *)p_ar,
                  (__bridge void *)p_fx, (__bridge void *)p_v,
                  (__bridge void *)p_vo, &sp_i, NULL) == BM_ERR_NONFINITE,
              "all-priv V=3 smooth NaN -> BM_ERR_NONFINITE");
        CHECK(bm_gpu_mesh_arap_f32(
                  c, gt, (__bridge void *)p_v, NULL, (__bridge void *)p_ew,
                  (__bridge void *)p_dg, (__bridge void *)p_nofx,
                  (__bridge void *)p_v, (__bridge void *)p_vo,
                  (__bridge void *)p_rot, &ap1, NULL) == BM_ERR_RANGE,
              "all-priv V=3 zero pins post-NaN -> BM_ERR_RANGE");
    }

    // 3. Per-slot private rejection matrix under BM_MESH_CPU and BM_MESH_HETERO
    id<MTLBuffer> s_v = make_shared_buf(dev, tri_v, sizeof tri_v);
    id<MTLBuffer> s_ew = make_shared_buf(dev, NULL, 6u * sizeof(float));
    id<MTLBuffer> s_dg = make_shared_buf(dev, NULL, 3u * sizeof(float));
    id<MTLBuffer> s_ar = make_shared_buf(dev, NULL, 3u * sizeof(float));
    id<MTLBuffer> s_nm = make_shared_buf(dev, NULL, 9u * sizeof(float));
    id<MTLBuffer> s_mh = make_shared_buf(dev, NULL, 3u * sizeof(float));
    id<MTLBuffer> s_gk = make_shared_buf(dev, NULL, 3u * sizeof(float));
    id<MTLBuffer> s_lp = make_shared_buf(dev, NULL, 9u * sizeof(float));
    id<MTLBuffer> s_y = make_shared_buf(dev, NULL, 9u * sizeof(float));
    id<MTLBuffer> s_vo = make_shared_buf(dev, NULL, 9u * sizeof(float));
    id<MTLBuffer> s_fx = make_shared_buf(dev, tri_fx, 3u);
    id<MTLBuffer> s_src = make_shared_buf(dev, tri_src, 4u);
    id<MTLBuffer> s_dist = make_shared_buf(dev, NULL, 3u * sizeof(float));
    id<MTLBuffer> s_rot = make_shared_buf(dev, NULL, 27u * sizeof(float));
    id<MTLBuffer> s_vi = make_shared_buf(dev, tri_v, sizeof tri_v);
    id<MTLBuffer> s_hp = make_shared_buf(dev, tri_v, sizeof tri_v);
    // Populate shared weights first
    CHECK(bm_gpu_mesh_cotan_laplacian_f32(
              ctx_cpu, gt, (__bridge void *)s_v, (__bridge void *)s_ew,
              (__bridge void *)s_dg, (__bridge void *)s_ar, NULL, NULL) ==
              BM_OK,
          "init shared weights");

    bm_gpu_mesh *rej_ctxs[2] = {ctx_cpu, ctx_het};
    for (int ci = 0; ci < 2; ci++) {
        bm_gpu_mesh *c = rej_ctxs[ci];
        // cotan: 4 slots
        for (int sl = 0; sl < 4; sl++) {
            CHECK(bm_gpu_mesh_cotan_laplacian_f32(
                      c, gt, (__bridge void *)(sl == 0 ? p_v : s_v),
                      (__bridge void *)(sl == 1 ? p_ew : s_ew),
                      (__bridge void *)(sl == 2 ? p_dg : s_dg),
                      (__bridge void *)(sl == 3 ? p_ar : s_ar), NULL, NULL) ==
                      BM_ERR_ARG,
                  "reject priv cotan ci=%d slot=%d", ci, sl);
        }
        // curvature: 6 slots
        for (int sl = 0; sl < 6; sl++) {
            CHECK(bm_gpu_mesh_curvature_f32(
                      c, gt, (__bridge void *)(sl == 0 ? p_v : s_v),
                      (__bridge void *)(sl == 1 ? p_ar : s_ar),
                      (__bridge void *)(sl == 2 ? p_nm : s_nm),
                      (__bridge void *)(sl == 3 ? p_mh : s_mh),
                      (__bridge void *)(sl == 4 ? p_gk : s_gk),
                      (__bridge void *)(sl == 5 ? p_lp : s_lp), NULL, NULL) ==
                      BM_ERR_ARG,
                  "reject priv curv ci=%d slot=%d", ci, sl);
        }
        // spmv: 5 slots
        bm_mesh_spmv_params sp_a = {3u, 1.0f, 1.0f, 0u, 0u};
        for (int sl = 0; sl < 5; sl++) {
            CHECK(bm_gpu_mesh_laplacian_spmv_f32(
                      c, gt, (__bridge void *)(sl == 0 ? p_ew : s_ew),
                      (__bridge void *)(sl == 1 ? p_dg : s_dg),
                      (__bridge void *)(sl == 2 ? p_ar : s_ar),
                      (__bridge void *)(sl == 3 ? p_v : s_v),
                      (__bridge void *)(sl == 4 ? p_y : s_y), &sp_a, NULL) ==
                      BM_ERR_ARG,
                  "reject priv spmv ci=%d slot=%d", ci, sl);
        }
        // smooth implicit: 7 slots
        bm_mesh_smooth_params sp_i = {BM_MESH_SMOOTH_IMPLICIT, 1u, 0.0f, 0.0f,
                                      0.01f, 20u, 1e-5, 0.0f, 0u, 0u};
        for (int sl = 0; sl < 7; sl++) {
            CHECK(bm_gpu_mesh_smooth_f32(
                      c, gt, (__bridge void *)(sl == 0 ? p_v : s_v),
                      (__bridge void *)(sl == 1 ? p_ew : s_ew),
                      (__bridge void *)(sl == 2 ? p_dg : s_dg),
                      (__bridge void *)(sl == 3 ? p_ar : s_ar),
                      (__bridge void *)(sl == 4 ? p_fx : s_fx),
                      (__bridge void *)(sl == 5 ? p_vo : s_hp),
                      (__bridge void *)(sl == 6 ? p_y : s_vo), &sp_i, NULL) ==
                      BM_ERR_ARG,
                  "reject priv smooth ci=%d slot=%d", ci, sl);
        }
        // geodesic: 6 slots
        for (int sl = 0; sl < 6; sl++) {
            CHECK(bm_gpu_mesh_geodesic_heat_f32(
                      c, gt, (__bridge void *)(sl == 0 ? p_v : s_v),
                      (__bridge void *)(sl == 1 ? p_ew : s_ew),
                      (__bridge void *)(sl == 2 ? p_dg : s_dg),
                      (__bridge void *)(sl == 3 ? p_ar : s_ar), 1u,
                      (__bridge void *)(sl == 4 ? p_src : s_src),
                      (__bridge void *)(sl == 5 ? p_dist : s_dist), NULL,
                      NULL) == BM_ERR_ARG,
                  "reject priv geo ci=%d slot=%d", ci, sl);
        }
        // arap: 8 slots
        bm_mesh_arap_params ap1 = {2u, 20u, 1e-5, 0.0, 0.0f, 0u, 0u};
        for (int sl = 0; sl < 8; sl++) {
            CHECK(bm_gpu_mesh_arap_f32(
                      c, gt, (__bridge void *)(sl == 0 ? p_v : s_v),
                      (__bridge void *)(sl == 1 ? p_y : s_vi),
                      (__bridge void *)(sl == 2 ? p_ew : s_ew),
                      (__bridge void *)(sl == 3 ? p_dg : s_dg),
                      (__bridge void *)(sl == 4 ? p_fx : s_fx),
                      (__bridge void *)(sl == 5 ? p_vo : s_hp),
                      (__bridge void *)(sl == 6 ? p_lp : s_vo),
                      (__bridge void *)(sl == 7 ? p_rot : s_rot), &ap1, NULL) ==
                      BM_ERR_ARG,
                  "reject priv arap ci=%d slot=%d", ci, sl);
        }
    }

    bm_gpu_mesh_topo_free(gt);
    bm_gpu_mesh_free(ctx_gpu);
    bm_gpu_mesh_free(ctx_auto);
    bm_gpu_mesh_free(ctx_cpu);
    bm_gpu_mesh_free(ctx_het);
    bm_mesh_topo_free(&t1);
}

static void test_hw_hetero_extremes_and_66_recal(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    test_mesh m;
    build_icosphere(3u, 1.5, &m); // V = 642 (not multiple of 32 -> tests tail!)
    const uint32_t nv = m.nv;
    const size_t v_b = (size_t)nv * 3u * sizeof(float);
    const size_t w_b = (size_t)m.topo.nnz_off * sizeof(float);
    const size_t s_b = (size_t)nv * sizeof(float);
    const size_t r_b = (size_t)nv * 9u * sizeof(float);

    bm_gpu_mesh *ctx = NULL;
    bm_gpu_mesh_topo *gt = NULL;
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_HETERO, &ctx, NULL, 0u) == BM_OK,
          "het create");
    CHECK(bm_gpu_mesh_topo_create(ctx, &m.topo, &gt) == BM_OK, "het gt");

    float *c_ew = (float *)malloc(w_b);
    float *c_dg = (float *)malloc(s_b);
    float *c_ar = (float *)malloc(s_b);
    float *c_mh = (float *)malloc(s_b);
    float *c_sp = (float *)malloc(v_b);
    float *c_tb = (float *)malloc(v_b);
    float *c_im = (float *)malloc(v_b);
    float *c_gd = (float *)malloc(s_b);
    float *c_ap = (float *)malloc(v_b);
    uint8_t *fx = (uint8_t *)calloc(nv, 1u);
    fx[0] = 1u; fx[1] = 1u; fx[2] = 1u;
    uint32_t src = 0u;
    bm_mesh_smooth_params tp = {BM_MESH_SMOOTH_TAUBIN, 3u, 0.5f, -0.53f,
                                0.0f, 0u, 0.0, 0.0f, 0u, 0u};
    bm_mesh_smooth_params ip = {BM_MESH_SMOOTH_IMPLICIT, 2u, 0.0f, 0.0f,
                                0.01f, 80u, 1e-5, 0.0f, 0u, 0u};
    bm_mesh_geodesic_params gp = {1.0f, 0.0f, 0.0f, 80u, 250u, 1e-5, 0.0f, 0u,
                                  0u};
    bm_mesh_arap_params ap = {3u, 80u, 1e-5, 0.0, 0.0f, 0u, 0u};

    CHECK(bm_cpu_mesh_cotan_laplacian_f32(&m.topo, m.verts, c_ew, c_dg, c_ar,
                                          NULL, NULL) == BM_OK,
          "het ref cotan");
    CHECK(bm_cpu_mesh_curvature_f32(&m.topo, m.verts, c_ar, NULL, c_mh, NULL,
                                    NULL, NULL, NULL) == BM_OK,
          "het ref curv");
    CHECK(bm_cpu_mesh_laplacian_spmv_f32(&m.topo, c_ew, c_dg, NULL, m.verts,
                                         c_sp, NULL, NULL) == BM_OK,
          "het ref spmv");
    CHECK(bm_cpu_mesh_smooth_f32(&m.topo, m.verts, c_ew, c_dg, NULL, fx,
                                 m.verts, c_tb, &tp, NULL) == BM_OK,
          "het ref taubin");
    CHECK(bm_cpu_mesh_smooth_f32(&m.topo, m.verts, c_ew, c_dg, c_ar, fx,
                                 m.verts, c_im, &ip, NULL) == BM_OK,
          "het ref implicit");
    CHECK(bm_cpu_mesh_geodesic_heat_f32(&m.topo, m.verts, c_ew, c_dg, c_ar, 1u,
                                        &src, c_gd, &gp, NULL) == BM_OK,
          "het ref geo");
    CHECK(bm_cpu_mesh_arap_f32(&m.topo, m.verts, NULL, c_ew, c_dg, fx, m.verts,
                               c_ap, NULL, &ap, NULL) == BM_OK,
          "het ref arap");

    id<MTLBuffer> vb = make_shared_buf(dev, m.verts, v_b);
    id<MTLBuffer> ewb = make_shared_buf(dev, NULL, w_b);
    id<MTLBuffer> dgb = make_shared_buf(dev, NULL, s_b);
    id<MTLBuffer> arb = make_shared_buf(dev, NULL, s_b);
    id<MTLBuffer> mhb = make_shared_buf(dev, NULL, s_b);
    id<MTLBuffer> yb = make_shared_buf(dev, NULL, v_b);
    id<MTLBuffer> vob = make_shared_buf(dev, NULL, v_b);
    id<MTLBuffer> fxb = make_shared_buf(dev, fx, nv);
    id<MTLBuffer> srcb = make_shared_buf(dev, &src, 4u);
    id<MTLBuffer> db = make_shared_buf(dev, NULL, s_b);
    id<MTLBuffer> rotb = make_shared_buf(dev, NULL, r_b);

    // Extreme splits 0.01 and 0.99 across all 6 operations!
    const float splits[2] = {0.01f, 0.99f};
    for (int si = 0; si < 2; si++) {
        CHECK(bm_gpu_mesh_set_split(ctx, splits[si]) == BM_OK, "set_split");
        CHECK(bm_gpu_mesh_cotan_laplacian_f32(
                  ctx, gt, (__bridge void *)vb, (__bridge void *)ewb,
                  (__bridge void *)dgb, (__bridge void *)arb, NULL, NULL) ==
                  BM_OK,
              "het cotan split=%.2f", splits[si]);
        CHECK(rel_l2_f32_vs_f32((const float *)ewb.contents, c_ew,
                                m.topo.nnz_off) < 1e-5,
              "het cotan ew split=%.2f", splits[si]);
        CHECK(bm_gpu_mesh_curvature_f32(ctx, gt, (__bridge void *)vb,
                                        (__bridge void *)arb, NULL,
                                        (__bridge void *)mhb, NULL, NULL, NULL,
                                        NULL) == BM_OK,
              "het curv split=%.2f", splits[si]);
        CHECK(rel_l2_f32_vs_f32((const float *)mhb.contents, c_mh, nv) < 1e-5,
              "het curv H split=%.2f", splits[si]);
        CHECK(bm_gpu_mesh_laplacian_spmv_f32(
                  ctx, gt, (__bridge void *)ewb, (__bridge void *)dgb, NULL,
                  (__bridge void *)vb, (__bridge void *)yb, NULL, NULL) ==
                  BM_OK,
              "het spmv split=%.2f", splits[si]);
        CHECK(rel_l2_f32_vs_f32((const float *)yb.contents, c_sp, 3u * nv) <
                  1e-5,
              "het spmv parity split=%.2f", splits[si]);
        CHECK(bm_gpu_mesh_smooth_f32(
                  ctx, gt, (__bridge void *)vb, (__bridge void *)ewb,
                  (__bridge void *)dgb, NULL, (__bridge void *)fxb,
                  (__bridge void *)vb, (__bridge void *)vob, &tp, NULL) ==
                  BM_OK,
              "het taubin split=%.2f", splits[si]);
        CHECK(rel_l2_f32_vs_f32((const float *)vob.contents, c_tb, 3u * nv) <
                  1e-4,
              "het taubin parity split=%.2f", splits[si]);
        CHECK(bm_gpu_mesh_smooth_f32(
                  ctx, gt, (__bridge void *)vb, (__bridge void *)ewb,
                  (__bridge void *)dgb, (__bridge void *)arb,
                  (__bridge void *)fxb, (__bridge void *)vb,
                  (__bridge void *)vob, &ip, NULL) == BM_OK,
              "het implicit 2-step split=%.2f", splits[si]);
        CHECK(rel_l2_f32_vs_f32((const float *)vob.contents, c_im, 3u * nv) <
                  1e-4,
              "het implicit parity split=%.2f", splits[si]);
        CHECK(bm_gpu_mesh_geodesic_heat_f32(
                  ctx, gt, (__bridge void *)vb, (__bridge void *)ewb,
                  (__bridge void *)dgb, (__bridge void *)arb, 1u,
                  (__bridge void *)srcb, (__bridge void *)db, &gp, NULL) ==
                  BM_OK,
              "het geo split=%.2f", splits[si]);
        CHECK(rel_l2_f32_vs_f32((const float *)db.contents, c_gd, nv) < 1e-4,
              "het geo parity split=%.2f", splits[si]);
        CHECK(bm_gpu_mesh_arap_f32(
                  ctx, gt, (__bridge void *)vb, NULL, (__bridge void *)ewb,
                  (__bridge void *)dgb, (__bridge void *)fxb,
                  (__bridge void *)vb, (__bridge void *)vob,
                  (__bridge void *)rotb, &ap, NULL) == BM_OK,
              "het arap split=%.2f", splits[si]);
        CHECK(rel_l2_f32_vs_f32((const float *)vob.contents, c_ap, 3u * nv) <
                  1e-4,
              "het arap parity split=%.2f", splits[si]);
    }

    // 66-call back-to-back adaptive periodic recalibration test with info == NULL!
    CHECK(bm_gpu_mesh_set_split(ctx, 0.0f) == BM_OK, "restore adaptive split");
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_mesh_curvature_f32(ctx, gt, (__bridge void *)vb,
                                        (__bridge void *)arb, NULL,
                                        (__bridge void *)mhb, NULL, NULL, NULL,
                                        NULL) == BM_OK,
              "adaptive 66-call curv iter=%d", call);
        CHECK(bm_gpu_mesh_laplacian_spmv_f32(
                  ctx, gt, (__bridge void *)ewb, (__bridge void *)dgb, NULL,
                  (__bridge void *)vb, (__bridge void *)yb, NULL, NULL) ==
                  BM_OK,
              "adaptive 66-call spmv iter=%d", call);
    }
    CHECK(rel_l2_f32_vs_f32((const float *)mhb.contents, c_mh, nv) < 1e-5,
          "post-66-call curv exact");
    CHECK(rel_l2_f32_vs_f32((const float *)yb.contents, c_sp, 3u * nv) < 1e-5,
          "post-66-call spmv exact");

    free(c_ew); free(c_dg); free(c_ar); free(c_mh); free(c_sp); free(c_tb);
    free(c_im); free(c_gd); free(c_ap); free(fx);
    bm_gpu_mesh_topo_free(gt);
    bm_gpu_mesh_free(ctx);
    test_mesh_free(&m);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    test_mesh m;
    build_icosphere(2u, 1.2, &m); // V = 162, F = 320
    const uint32_t nv = m.nv;
    const size_t off4 = 4u;
    const size_t tail = 64u;
    const size_t v_b = (size_t)nv * 3u * sizeof(float);
    const size_t w_b = (size_t)m.topo.nnz_off * sizeof(float);
    const size_t s_b = (size_t)nv * sizeof(float);
    const size_t r_b = (size_t)nv * 9u * sizeof(float);
    const size_t sum_b = BM_MESH_SUMMARY_FLOATS * sizeof(float);

    bm_gpu_mesh *ctx = NULL;
    bm_gpu_mesh_topo *gt = NULL;
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_GPU, &ctx, NULL, 0u) == BM_OK,
          "enc create");
    CHECK(bm_gpu_mesh_topo_create(ctx, &m.topo, &gt) == BM_OK, "enc gt");

    uint8_t *fx = (uint8_t *)calloc(nv, 1u);
    fx[0] = 1u; fx[1] = 1u;
    uint32_t src = 0u;

    // Input buffers placed at off4 = 4u!
    id<MTLBuffer> vb = make_canary_buf(dev, off4, v_b, tail);
    memcpy((uint8_t *)vb.contents + off4, m.verts, v_b);
    id<MTLBuffer> fxb = make_canary_buf(dev, 1u, nv, tail);
    memcpy((uint8_t *)fxb.contents + 1u, fx, nv);
    id<MTLBuffer> srcb = make_canary_buf(dev, off4, 4u, tail);
    memcpy((uint8_t *)srcb.contents + off4, &src, 4u);

    // Output & summary buffers all placed at off4 = 4u with 0xA5 canaries!
    id<MTLBuffer> ewb = make_canary_buf(dev, off4, w_b, tail);
    id<MTLBuffer> dgb = make_canary_buf(dev, off4, s_b, tail);
    id<MTLBuffer> arb = make_canary_buf(dev, off4, s_b, tail);
    id<MTLBuffer> nmb = make_canary_buf(dev, off4, v_b, tail);
    id<MTLBuffer> mhb = make_canary_buf(dev, off4, s_b, tail);
    id<MTLBuffer> gkb = make_canary_buf(dev, off4, s_b, tail);
    id<MTLBuffer> lpb = make_canary_buf(dev, off4, v_b, tail);
    id<MTLBuffer> yb = make_canary_buf(dev, off4, v_b, tail);
    id<MTLBuffer> sm_b = make_canary_buf(dev, off4, v_b, tail);
    id<MTLBuffer> distb = make_canary_buf(dev, off4, s_b, tail);
    id<MTLBuffer> arap_v = make_canary_buf(dev, off4, v_b, tail);
    id<MTLBuffer> arap_r = make_canary_buf(dev, off4, r_b, tail);
    id<MTLBuffer> s1 = make_canary_buf(dev, off4, sum_b, tail);
    id<MTLBuffer> s2 = make_canary_buf(dev, off4, sum_b, tail);
    id<MTLBuffer> s3 = make_canary_buf(dev, off4, sum_b, tail);
    id<MTLBuffer> s4 = make_canary_buf(dev, off4, sum_b, tail);
    id<MTLBuffer> s5 = make_canary_buf(dev, off4, sum_b, tail);
    id<MTLBuffer> s6 = make_canary_buf(dev, off4, sum_b, tail);

    // Chain ALL 6 _encode APIs inside ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_mesh_cotan_laplacian_f32_encode(
              ctx, (__bridge void *)cb, gt, (__bridge void *)vb, off4,
              (__bridge void *)ewb, off4, (__bridge void *)dgb, off4,
              (__bridge void *)arb, off4, (__bridge void *)s1, off4, NULL) ==
              BM_OK,
          "chain 1: cotan");
    CHECK(bm_gpu_mesh_curvature_f32_encode(
              ctx, (__bridge void *)cb, gt, (__bridge void *)vb, off4, NULL, 0u,
              (__bridge void *)nmb, off4, (__bridge void *)mhb, off4,
              (__bridge void *)gkb, off4, (__bridge void *)lpb, off4,
              (__bridge void *)s2, off4, NULL) == BM_OK,
          "chain 2: curv");
    CHECK(bm_gpu_mesh_laplacian_spmv_f32_encode(
              ctx, (__bridge void *)cb, gt, (__bridge void *)ewb, off4,
              (__bridge void *)dgb, off4, NULL, 0u, (__bridge void *)vb, off4,
              (__bridge void *)yb, off4, (__bridge void *)s3, off4, NULL) ==
              BM_OK,
          "chain 3: spmv");
    bm_mesh_smooth_params imp = {BM_MESH_SMOOTH_IMPLICIT, 1u, 0.0f, 0.0f,
                                 0.005f, 80u, 1e-5, 0.0f, 0u, 0u};
    CHECK(bm_gpu_mesh_smooth_f32_encode(
              ctx, (__bridge void *)cb, gt, (__bridge void *)vb, off4,
              (__bridge void *)ewb, off4, (__bridge void *)dgb, off4,
              (__bridge void *)arb, off4, (__bridge void *)fxb, 1u,
              (__bridge void *)vb, off4, (__bridge void *)sm_b, off4,
              (__bridge void *)s4, off4, &imp) == BM_OK,
          "chain 4: smooth");
    bm_mesh_geodesic_params gp = {1.0f, 0.0f, 0.0f, 60u, 200u, 1e-5, 0.0f, 0u,
                                  0u};
    CHECK(bm_gpu_mesh_geodesic_heat_f32_encode(
              ctx, (__bridge void *)cb, gt, (__bridge void *)sm_b, off4,
              (__bridge void *)ewb, off4, (__bridge void *)dgb, off4,
              (__bridge void *)arb, off4, 1u, (__bridge void *)srcb, off4,
              (__bridge void *)distb, off4, (__bridge void *)s5, off4, &gp) ==
              BM_OK,
          "chain 5: geo");
    bm_mesh_arap_params ap = {3u, 80u, 1e-5, 0.0, 0.0f, 0u, 0u};
    CHECK(bm_gpu_mesh_arap_f32_encode(
              ctx, (__bridge void *)cb, gt, (__bridge void *)vb, off4,
              (__bridge void *)sm_b, off4, (__bridge void *)ewb, off4,
              (__bridge void *)dgb, off4, (__bridge void *)fxb, 1u,
              (__bridge void *)vb, off4, (__bridge void *)arap_v, off4,
              (__bridge void *)arap_r, off4, (__bridge void *)s6, off4, &ap) ==
              BM_OK,
          "chain 6: arap");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained CB completed");

    check_canaries(ewb, off4, w_b, tail, "ewb");
    check_canaries(dgb, off4, s_b, tail, "dgb");
    check_canaries(arb, off4, s_b, tail, "arb");
    check_canaries(nmb, off4, v_b, tail, "nmb");
    check_canaries(mhb, off4, s_b, tail, "mhb");
    check_canaries(gkb, off4, s_b, tail, "gkb");
    check_canaries(lpb, off4, v_b, tail, "lpb");
    check_canaries(yb, off4, v_b, tail, "yb");
    check_canaries(sm_b, off4, v_b, tail, "sm_b");
    check_canaries(distb, off4, s_b, tail, "distb");
    check_canaries(arap_v, off4, v_b, tail, "arap_v");
    check_canaries(arap_r, off4, r_b, tail, "arap_r");
    check_canaries(s1, off4, sum_b, tail, "s1");
    check_canaries(s2, off4, sum_b, tail, "s2");
    check_canaries(s3, off4, sum_b, tail, "s3");
    check_canaries(s4, off4, sum_b, tail, "s4");
    check_canaries(s5, off4, sum_b, tail, "s5");
    check_canaries(s6, off4, sum_b, tail, "s6");

    // Verify every summary status code == 0.0f and converged == 1.0f
    id<MTLBuffer> sums[6] = {s1, s2, s3, s4, s5, s6};
    for (int i = 0; i < 6; i++) {
        float sf[4];
        memcpy(sf, (const uint8_t *)sums[i].contents + off4, sizeof sf);
        CHECK(sf[3] == 0.0f && sf[2] == 1.0f,
              "chain summary %d: conv=%g err=%g", i + 1, sf[2], sf[3]);
    }

    free(fx);
    bm_gpu_mesh_topo_free(gt);
    bm_gpu_mesh_free(ctx);
    test_mesh_free(&m);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_mesh *ctx_gpu;
    bm_gpu_mesh *ctx_het;
    const bm_gpu_mesh_topo *gt;
    const test_mesh *m;
    int tid;
    int err;
} hw_tsan_arg;

static void *hw_tsan_worker(void *raw)
{
    hw_tsan_arg *a = (hw_tsan_arg *)raw;
    @autoreleasepool {
        const uint32_t nv = a->m->nv;
        const size_t v_b = (size_t)nv * 3u * sizeof(float);
        const size_t w_b = (size_t)a->m->topo.nnz_off * sizeof(float);
        const size_t s_b = (size_t)nv * sizeof(float);
        id<MTLBuffer> vb = make_shared_buf(a->dev, a->m->verts, v_b);
        id<MTLBuffer> ewb = make_shared_buf(a->dev, NULL, w_b);
        id<MTLBuffer> dgb = make_shared_buf(a->dev, NULL, s_b);
        id<MTLBuffer> arb = make_shared_buf(a->dev, NULL, s_b);
        id<MTLBuffer> mhb = make_shared_buf(a->dev, NULL, s_b);
        id<MTLBuffer> yb = make_shared_buf(a->dev, NULL, v_b);
        uint32_t src = (uint32_t)(a->tid % 4);
        id<MTLBuffer> srcb = make_shared_buf(a->dev, &src, 4u);
        id<MTLBuffer> db = make_shared_buf(a->dev, NULL, s_b);
        bm_mesh_geodesic_params gp = {1.0f, 0.0f, 0.0f, 40u, 80u, 1e-4, 0.0f,
                                      2u, 0u};

        for (int rep = 0; rep < 3; rep++) {
            bm_gpu_mesh *c = ((a->tid + rep) & 1) ? a->ctx_het : a->ctx_gpu;
            if (bm_gpu_mesh_cotan_laplacian_f32(
                    c, a->gt, (__bridge void *)vb, (__bridge void *)ewb,
                    (__bridge void *)dgb, (__bridge void *)arb, NULL, NULL) !=
                    BM_OK ||
                bm_gpu_mesh_curvature_f32(c, a->gt, (__bridge void *)vb,
                                          (__bridge void *)arb, NULL,
                                          (__bridge void *)mhb, NULL, NULL,
                                          NULL, NULL) != BM_OK ||
                bm_gpu_mesh_laplacian_spmv_f32(
                    c, a->gt, (__bridge void *)ewb, (__bridge void *)dgb, NULL,
                    (__bridge void *)vb, (__bridge void *)yb, NULL, NULL) !=
                    BM_OK) {
                a->err = 1;
                return NULL;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_mesh_geodesic_heat_f32_encode(
                    a->ctx_gpu, (__bridge void *)cb, a->gt, (__bridge void *)vb,
                    0u, (__bridge void *)ewb, 0u, (__bridge void *)dgb, 0u,
                    (__bridge void *)arb, 0u, 1u, (__bridge void *)srcb, 0u,
                    (__bridge void *)db, 0u, NULL, 0u, &gp) != BM_OK) {
                a->err = 1;
                return NULL;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                a->err = 1;
                return NULL;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    test_mesh m;
    build_icosphere(2u, 1.0, &m);
    bm_gpu_mesh *ctx_gpu = NULL, *ctx_het = NULL;
    bm_gpu_mesh_topo *gt = NULL;
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_GPU, &ctx_gpu, NULL, 0u) == BM_OK,
          "tsan gpu");
    CHECK(bm_gpu_mesh_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MESH_HETERO, &ctx_het, NULL, 0u) == BM_OK,
          "tsan het");
    CHECK(bm_gpu_mesh_topo_create(ctx_gpu, &m.topo, &gt) == BM_OK, "tsan gt");

    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev; args[i].q = q;
        args[i].ctx_gpu = ctx_gpu; args[i].ctx_het = ctx_het;
        args[i].gt = gt; args[i].m = &m; args[i].tid = i; args[i].err = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].err == 0, "hw tsan worker %d failed", i);
    }
    bm_gpu_mesh_topo_free(gt);
    bm_gpu_mesh_free(ctx_gpu);
    bm_gpu_mesh_free(ctx_het);
    test_mesh_free(&m);
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    @autoreleasepool {
        if (!hw) {
            test_validation_and_edge_cases();
            test_analytical_ddg_and_gauss_bonnet();
            test_cpu_smoothing_geodesic_arap();
            test_cpu_tsan_stress();
        } else {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil, "newCommandQueue");
            test_hw_parity_and_modes(dev, q);
            test_hw_auto_solve_cuts(dev, q);
            test_hw_status_and_private_matrix(dev, q);
            test_hw_hetero_extremes_and_66_recal(dev, q);
            test_hw_single_cb_encode_canaries(dev, q);
            test_hw_tsan_stress(dev, q);
        }
    }
    if (g_fails != 0) {
        fprintf(stderr, "test_mesh%s FAILED (%d failures)\n",
                hw ? " hw" : "", g_fails);
        return 1;
    }
    printf("test_mesh%s PASS\n", hw ? " hw" : "");
    return 0;
}
