// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/splat.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static inline float rng_range(uint64_t *s, double lo, double hi)
{
    return (float)(lo + (hi - lo) * rng_u01(s));
}

// ---------------------------------------------------------------------------
// Test Scene Generator (Realistic Rotated Camera + Multi-Depth 3D Gaussians)
// ---------------------------------------------------------------------------

static bm_splat_camera make_test_camera(uint32_t w, uint32_t h, int rotated)
{
    bm_splat_camera cam;
    memset(&cam, 0, sizeof cam);
    if (!rotated) {
        cam.view[0] = 1.0f;
        cam.view[5] = 1.0f;
        cam.view[10] = 1.0f;
        cam.view[15] = 1.0f;
        cam.view[11] = 4.0f;
    } else {
        // Proper orthonormal rotation (yaw + pitch + roll) + translation.
        double a = 0.27, b = -0.19, c = 0.13;
        double ca = cos(a), sa = sin(a);
        double cb = cos(b), sb = sin(b);
        double cc = cos(c), sc = sin(c);
        double r00 = ca * cb;
        double r01 = ca * sb * sc - sa * cc;
        double r02 = ca * sb * cc + sa * sc;
        double r10 = sa * cb;
        double r11 = sa * sb * sc + ca * cc;
        double r12 = sa * sb * cc - ca * sc;
        double r20 = -sb;
        double r21 = cb * sc;
        double r22 = cb * cc;
        cam.view[0] = (float)r00;
        cam.view[1] = (float)r01;
        cam.view[2] = (float)r02;
        cam.view[3] = 0.35f;
        cam.view[4] = (float)r10;
        cam.view[5] = (float)r11;
        cam.view[6] = (float)r12;
        cam.view[7] = -0.25f;
        cam.view[8] = (float)r20;
        cam.view[9] = (float)r21;
        cam.view[10] = (float)r22;
        cam.view[11] = 5.0f;
        cam.view[15] = 1.0f;
    }
    cam.fx = (float)w * 0.9f;
    cam.fy = (float)h * 0.9f;
    cam.cx = (float)w * 0.5f;
    cam.cy = (float)h * 0.5f;
    cam.width = w;
    cam.height = h;
    cam.near_z = 0.2f;
    cam.tile_size = 16u;
    return cam;
}

typedef struct test_scene {
    uint32_t N;
    uint32_t sh_deg;
    uint32_t K;
    float *means3d;
    float *quats;
    float *scales;
    float *opacities;
    float *sh_coeffs;
} test_scene;

static void scene_free(test_scene *sc)
{
    free(sc->means3d);
    free(sc->quats);
    free(sc->scales);
    free(sc->opacities);
    free(sc->sh_coeffs);
    memset(sc, 0, sizeof *sc);
}

static void scene_init(test_scene *sc, uint32_t N, uint32_t sh_deg,
                       uint64_t seed, int include_culled)
{
    memset(sc, 0, sizeof *sc);
    sc->N = N;
    sc->sh_deg = sh_deg;
    sc->K = bm_splat_sh_basis_count(sh_deg);
    sc->means3d = (float *)malloc((size_t)N * 3u * sizeof(float));
    sc->quats = (float *)malloc((size_t)N * 4u * sizeof(float));
    sc->scales = (float *)malloc((size_t)N * 3u * sizeof(float));
    sc->opacities = (float *)malloc((size_t)N * sizeof(float));
    sc->sh_coeffs = (float *)malloc((size_t)N * sc->K * 3u * sizeof(float));

    uint64_t rng = seed;
    for (uint32_t i = 0u; i < N; i++) {
        // Place Gaussians across world [-2.2, 2.2] x [-2.2, 2.2] x [-3.0, 3.0]
        float x = rng_range(&rng, -2.0, 2.0);
        float y = rng_range(&rng, -2.0, 2.0);
        float z = rng_range(&rng, -2.5, 3.0);
        float op = rng_range(&rng, 0.12, 0.92);
        if (include_culled && (i % 19u) == 0u) {
            z = -8.0f; // behind camera near plane
        } else if (include_culled && (i % 23u) == 0u) {
            x = 40.0f; // outside frustum
        } else if (include_culled && (i % 29u) == 0u) {
            op = 0.001f; // below 1/255 alpha threshold
        }
        sc->means3d[3u * i + 0u] = x;
        sc->means3d[3u * i + 1u] = y;
        sc->means3d[3u * i + 2u] = z;

        // Deliberately non-normalized quaternions (including zero-norm edge).
        if (include_culled && i == 7u) {
            sc->quats[4u * i + 0u] = 0.0f;
            sc->quats[4u * i + 1u] = 0.0f;
            sc->quats[4u * i + 2u] = 0.0f;
            sc->quats[4u * i + 3u] = 0.0f;
        } else {
            sc->quats[4u * i + 0u] = rng_range(&rng, -2.0, 2.0);
            sc->quats[4u * i + 1u] = rng_range(&rng, -2.0, 2.0);
            sc->quats[4u * i + 2u] = rng_range(&rng, -2.0, 2.0);
            sc->quats[4u * i + 3u] = rng_range(&rng, -2.0, 2.0);
        }

        sc->scales[3u * i + 0u] = rng_range(&rng, 0.04, 0.22);
        sc->scales[3u * i + 1u] = rng_range(&rng, 0.04, 0.22);
        sc->scales[3u * i + 2u] = rng_range(&rng, 0.04, 0.22);
        sc->opacities[i] = op;

        for (uint32_t k = 0u; k < sc->K * 3u; k++) {
            sc->sh_coeffs[(size_t)i * sc->K * 3u + k] =
                rng_range(&rng, -0.6, 0.6);
        }
        // Bias DC term slightly positive so most colors are non-zero.
        sc->sh_coeffs[(size_t)i * sc->K * 3u + 0u] = rng_range(&rng, 0.0, 1.2);
        sc->sh_coeffs[(size_t)i * sc->K * 3u + 1u] = rng_range(&rng, 0.0, 1.2);
        sc->sh_coeffs[(size_t)i * sc->K * 3u + 2u] = rng_range(&rng, 0.0, 1.2);
    }
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementations
// ---------------------------------------------------------------------------

static void ref_project_f64(const bm_splat_project_desc *desc,
                            const bm_splat_project_cpu_in *in,
                            double *mean2d_out, double *conic_out,
                            double *rgb_out, double *depths_out,
                            uint32_t *radii_out,
                            bm_splat_tile_bbox *bboxes_out,
                            uint32_t *touched_out)
{
    const double SH0 = 0.28209479177387814;
    const double SH1 = 0.4886025119029199;
    const double SH2[5] = {1.0925484305920792, -1.0925484305920792,
                           0.31539156525252005, -1.0925484305920792,
                           0.5462742152960396};
    const double SH3[7] = {-0.5900435899266435, 2.890611442640554,
                           -0.4570457994644658, 0.3731763325901154,
                           -0.4570457994644658, 1.445305721320277,
                           -0.5900435899266435};

    double V[16];
    for (int k = 0; k < 16; k++) V[k] = (double)desc->cam.view[k];
    double fx = desc->cam.fx, fy = desc->cam.fy;
    double cx = desc->cam.cx, cy = desc->cam.cy;
    double near_z = desc->cam.near_z;
    double lim_xt = 1.3 * (0.5 * (double)desc->cam.width / fx);
    double lim_yt = 1.3 * (0.5 * (double)desc->cam.height / fy);
    double cam_x = -(V[0] * V[3] + V[4] * V[7] + V[8] * V[11]);
    double cam_y = -(V[1] * V[3] + V[5] * V[7] + V[9] * V[11]);
    double cam_z = -(V[2] * V[3] + V[6] * V[7] + V[10] * V[11]);
    uint32_t gx = bm_splat_grid_x(desc->cam.width);
    uint32_t gy = bm_splat_grid_y(desc->cam.height);
    uint32_t K = bm_splat_sh_basis_count(desc->sh_degree);

    for (uint32_t i = 0u; i < desc->n_gaussians; i++) {
        double px = in->means3d[3u * i + 0u];
        double py = in->means3d[3u * i + 1u];
        double pz = in->means3d[3u * i + 2u];
        double op = in->opacities[i];
        double tx = V[0] * px + V[1] * py + V[2] * pz + V[3];
        double ty = V[4] * px + V[5] * py + V[6] * pz + V[7];
        double tz = V[8] * px + V[9] * py + V[10] * pz + V[11];

        mean2d_out[2u * i] = mean2d_out[2u * i + 1u] = 0.0;
        conic_out[3u * i] = conic_out[3u * i + 1u] = conic_out[3u * i + 2u] = 0.0;
        rgb_out[3u * i] = rgb_out[3u * i + 1u] = rgb_out[3u * i + 2u] = 0.0;
        depths_out[i] = 0.0;
        radii_out[i] = 0u;
        bboxes_out[i] = (bm_splat_tile_bbox){0u, 0u, 0u, 0u};
        touched_out[i] = 0u;

        if (!(tz > near_z) || !(op >= (double)BM_SPLAT_ALPHA_MIN)) continue;

        double qw = in->quats[4u * i + 0u];
        double qx = in->quats[4u * i + 1u];
        double qy = in->quats[4u * i + 2u];
        double qz = in->quats[4u * i + 3u];
        double n2 = qw * qw + qx * qx + qy * qy + qz * qz;
        if (n2 > 1e-24) {
            double inv = 1.0 / sqrt(n2);
            qw *= inv; qx *= inv; qy *= inv; qz *= inv;
        } else {
            qw = 1.0; qx = qy = qz = 0.0;
        }
        double R[3][3] = {
            {1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz),
             2.0 * (qx * qz + qw * qy)},
            {2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz),
             2.0 * (qy * qz - qw * qx)},
            {2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx),
             1.0 - 2.0 * (qx * qx + qy * qy)},
        };
        double sc[3] = {in->scales[3u * i], in->scales[3u * i + 1u],
                        in->scales[3u * i + 2u]};
        // Explicitly form 3x3 Sigma = R * S * S^T * R^T (unfactored reference).
        double M[3][3], Sig[3][3];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) M[r][c] = R[r][c] * sc[c];
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                Sig[r][c] = M[r][0] * M[c][0] + M[r][1] * M[c][1] +
                            M[r][2] * M[c][2];

        double txc = fmax(-lim_xt * tz, fmin(lim_xt * tz, tx));
        double tyc = fmax(-lim_yt * tz, fmin(lim_yt * tz, ty));
        double J[2][3] = {
            {fx / tz, 0.0, -fx * txc / (tz * tz)},
            {0.0, fy / tz, -fy * tyc / (tz * tz)},
        };
        double W[3][3] = {
            {V[0], V[1], V[2]}, {V[4], V[5], V[6]}, {V[8], V[9], V[10]}};
        double T[2][3] = {{0}};
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < 3; c++)
                for (int k = 0; k < 3; k++) T[r][c] += J[r][k] * W[k][c];
        double TS[2][3] = {{0}};
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < 3; c++)
                for (int k = 0; k < 3; k++) TS[r][c] += T[r][k] * Sig[k][c];
        double c00 = TS[0][0] * T[0][0] + TS[0][1] * T[0][1] +
                     TS[0][2] * T[0][2] + 0.3;
        double c01 =
            TS[0][0] * T[1][0] + TS[0][1] * T[1][1] + TS[0][2] * T[1][2];
        double c11 = TS[1][0] * T[1][0] + TS[1][1] * T[1][1] +
                     TS[1][2] * T[1][2] + 0.3;

        double det = c00 * c11 - c01 * c01;
        if (!(det > 0.0) || !isfinite(det)) continue;

        double u = fx * tx / tz + cx;
        double v = fy * ty / tz + cy;
        double mid = 0.5 * (c00 + c11);
        double lmax = mid + sqrt(fmax(0.0, mid * mid - det));
        double rad = ceil(3.0 * sqrt(lmax));
        double max_r = (double)(desc->cam.width + desc->cam.height);
        if (rad > max_r) rad = max_r;

        if (!isfinite(u) || !isfinite(v)) continue;
        double gxd = (double)gx;
        double gyd = (double)gy;
        int txmin = (int)fmax(0.0, fmin(gxd, floor((u - rad) / 16.0)));
        int tymin = (int)fmax(0.0, fmin(gyd, floor((v - rad) / 16.0)));
        int txmax = (int)fmax(0.0, fmin(gxd, ceil((u + rad) / 16.0)));
        int tymax = (int)fmax(0.0, fmin(gyd, ceil((v + rad) / 16.0)));
        if (txmin >= txmax || tymin >= tymax) continue;

        mean2d_out[2u * i + 0u] = u;
        mean2d_out[2u * i + 1u] = v;
        conic_out[3u * i + 0u] = c11 / det;
        conic_out[3u * i + 1u] = -c01 / det;
        conic_out[3u * i + 2u] = c00 / det;
        depths_out[i] = tz;
        radii_out[i] = (uint32_t)rad;
        bboxes_out[i] = (bm_splat_tile_bbox){
            (uint32_t)txmin, (uint32_t)tymin, (uint32_t)txmax, (uint32_t)tymax};
        touched_out[i] = (uint32_t)(txmax - txmin) * (uint32_t)(tymax - tymin);

        double dx = px - cam_x, dy = py - cam_y, dz = pz - cam_z;
        double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > 1e-24) {
            double id = 1.0 / sqrt(d2);
            dx *= id; dy *= id; dz *= id;
        } else {
            dx = 0.0; dy = 0.0; dz = 1.0;
        }
        double b[16] = {0};
        b[0] = SH0;
        if (desc->sh_degree >= 1u) {
            b[1] = -SH1 * dy; b[2] = SH1 * dz; b[3] = -SH1 * dx;
        }
        if (desc->sh_degree >= 2u) {
            double xx = dx * dx, yy = dy * dy, zz = dz * dz;
            b[4] = SH2[0] * dx * dy;
            b[5] = SH2[1] * dy * dz;
            b[6] = SH2[2] * (2.0 * zz - xx - yy);
            b[7] = SH2[3] * dx * dz;
            b[8] = SH2[4] * (xx - yy);
            if (desc->sh_degree >= 3u) {
                b[9] = SH3[0] * dy * (3.0 * xx - yy);
                b[10] = SH3[1] * dx * dy * dz;
                b[11] = SH3[2] * dy * (4.0 * zz - xx - yy);
                b[12] = SH3[3] * dz * (2.0 * zz - 3.0 * xx - 3.0 * yy);
                b[13] = SH3[4] * dx * (4.0 * zz - xx - yy);
                b[14] = SH3[5] * dz * (xx - yy);
                b[15] = SH3[6] * dx * (xx - 3.0 * yy);
            }
        }
        const float *sh = in->sh_coeffs + (size_t)i * K * 3u;
        for (int ch = 0; ch < 3; ch++) {
            double acc = 0.5;
            for (uint32_t k = 0u; k < K; k++) acc += b[k] * (double)sh[3u * k + ch];
            rgb_out[3u * i + ch] = acc > 0.0 ? acc : 0.0;
        }
    }
}

static void ref_raster_fwd_f64(const bm_splat_raster_desc *desc,
                               const double *mean2d, const double *conic,
                               const double *rgb, const double *opacities,
                               const uint32_t *sorted_vals,
                               const bm_splat_tile_range *tile_ranges,
                               double *out_rgb, double *final_T,
                               uint32_t *n_contrib)
{
    uint32_t W = desc->width, H = desc->height;
    uint32_t gx = bm_splat_grid_x(W);
    for (uint32_t py = 0u; py < H; py++) {
        for (uint32_t px = 0u; px < W; px++) {
            uint32_t tid = (py / 16u) * gx + (px / 16u);
            bm_splat_tile_range rng = tile_ranges[tid];
            uint32_t rs = rng.start < desc->n_isects ? rng.start : desc->n_isects;
            uint32_t re = rng.end < desc->n_isects ? rng.end : desc->n_isects;
            if (re < rs) re = rs;
            double x = (double)px + 0.5, y = (double)py + 0.5;
            double cr = 0.0, cg = 0.0, cb = 0.0, T = 1.0;
            uint32_t lc = 0u;
            for (uint32_t k = 0u; k < re - rs; k++) {
                uint32_t gid = sorted_vals[rs + k];
                double dx = x - mean2d[2u * gid];
                double dy = y - mean2d[2u * gid + 1u];
                double ca = conic[3u * gid], cbb = conic[3u * gid + 1u],
                       cc = conic[3u * gid + 2u];
                double pwr = -0.5 * (ca * dx * dx + 2.0 * cbb * dx * dy +
                                     cc * dy * dy);
                if (pwr > 0.0) continue;
                double a = opacities[gid] * exp(pwr);
                if (a > (double)BM_SPLAT_ALPHA_MAX) a = (double)BM_SPLAT_ALPHA_MAX;
                if (a < (double)BM_SPLAT_ALPHA_MIN) continue;
                double w = a * T;
                cr += rgb[3u * gid + 0u] * w;
                cg += rgb[3u * gid + 1u] * w;
                cb += rgb[3u * gid + 2u] * w;
                T *= (1.0 - a);
                lc = k + 1u;
                if (T < (double)BM_SPLAT_T_MIN) break;
            }
            size_t pidx = (size_t)py * W + px;
            out_rgb[3u * pidx + 0u] = cr + T * (double)desc->bg_rgb[0];
            out_rgb[3u * pidx + 1u] = cg + T * (double)desc->bg_rgb[1];
            out_rgb[3u * pidx + 2u] = cb + T * (double)desc->bg_rgb[2];
            if (final_T != NULL) final_T[pidx] = T;
            if (n_contrib != NULL) n_contrib[pidx] = lc;
        }
    }
}

static void ref_raster_bwd_f64(const bm_splat_raster_desc *desc,
                               const bm_splat_raster_bwd_cpu_in *in,
                               double *d_rgb, double *d_op, double *d_m2d,
                               double *d_con)
{
    uint32_t N = desc->n_gaussians, W = desc->width, H = desc->height;
    uint32_t gx = bm_splat_grid_x(W);
    memset(d_rgb, 0, (size_t)N * 3u * sizeof(double));
    memset(d_op, 0, (size_t)N * sizeof(double));
    memset(d_m2d, 0, (size_t)N * 2u * sizeof(double));
    memset(d_con, 0, (size_t)N * 3u * sizeof(double));

    for (uint32_t py = 0u; py < H; py++) {
        for (uint32_t px = 0u; px < W; px++) {
            uint32_t tid = (py / 16u) * gx + (px / 16u);
            bm_splat_tile_range rng = in->tile_ranges[tid];
            uint32_t rs = rng.start < desc->n_isects ? rng.start : desc->n_isects;
            uint32_t re = rng.end < desc->n_isects ? rng.end : desc->n_isects;
            if (re <= rs) continue;
            size_t pidx = (size_t)py * W + px;
            uint32_t nc = in->n_contrib[pidx];
            if (nc > re - rs) nc = re - rs;
            if (nc == 0u) continue;

            double x = (double)px + 0.5, y = (double)py + 0.5;
            double T = in->final_T[pidx];
            double sr = desc->bg_rgb[0], sg = desc->bg_rgb[1],
                   sb = desc->bg_rgb[2];
            double dr = in->dL_dout[3u * pidx + 0u];
            double dg = in->dL_dout[3u * pidx + 1u];
            double db = in->dL_dout[3u * pidx + 2u];

            for (uint32_t step = nc; step > 0u; step--) {
                uint32_t gid = in->sorted_vals[rs + step - 1u];
                double dx = x - (double)in->mean2d[2u * gid];
                double dy = y - (double)in->mean2d[2u * gid + 1u];
                double ca = in->conic[3u * gid], cbb = in->conic[3u * gid + 1u],
                       cc = in->conic[3u * gid + 2u];
                double pwr = -0.5 * (ca * dx * dx + 2.0 * cbb * dx * dy +
                                     cc * dy * dy);
                if (pwr > 0.0) continue;
                double G = exp(pwr);
                double raw_a = (double)in->opacities[gid] * G;
                double a = raw_a > (double)BM_SPLAT_ALPHA_MAX
                               ? (double)BM_SPLAT_ALPHA_MAX
                               : raw_a;
                if (a < (double)BM_SPLAT_ALPHA_MIN) continue;

                T = T / (1.0 - a);
                double w = T * a;
                d_rgb[3u * gid + 0u] += w * dr;
                d_rgb[3u * gid + 1u] += w * dg;
                d_rgb[3u * gid + 2u] += w * db;
                double cr = in->rgb[3u * gid + 0u];
                double cg = in->rgb[3u * gid + 1u];
                double cb = in->rgb[3u * gid + 2u];
                if (raw_a < (double)BM_SPLAT_ALPHA_MAX) {
                    double dL_da = T * (dr * (cr - sr) + dg * (cg - sg) +
                                        db * (cb - sb));
                    d_op[gid] += dL_da * G;
                    double dL_dp = dL_da * a;
                    d_m2d[2u * gid + 0u] += dL_dp * (ca * dx + cbb * dy);
                    d_m2d[2u * gid + 1u] += dL_dp * (cbb * dx + cc * dy);
                    d_con[3u * gid + 0u] += -0.5 * dx * dx * dL_dp;
                    d_con[3u * gid + 1u] += -dx * dy * dL_dp;
                    d_con[3u * gid + 2u] += -0.5 * dy * dy * dL_dp;
                }
                sr = a * cr + (1.0 - a) * sr;
                sg = a * cg + (1.0 - a) * sg;
                sb = a * cb + (1.0 - a) * sb;
            }
        }
    }
}

static double eval_loss_f64(const bm_splat_raster_desc *desc,
                            const double *mean2d, const double *conic,
                            const double *rgb, const double *opacities,
                            const uint32_t *sorted_vals,
                            const bm_splat_tile_range *tile_ranges,
                            const float *dL_dout, double *tmp_rgb)
{
    ref_raster_fwd_f64(desc, mean2d, conic, rgb, opacities, sorted_vals,
                       tile_ranges, tmp_rgb, NULL, NULL);
    size_t n = (size_t)desc->width * desc->height * 3u;
    double L = 0.0;
    for (size_t i = 0u; i < n; i++) {
        L += tmp_rgb[i] * (double)dL_dout[i];
    }
    return L;
}

static double max_rel_err_f32_f64(const float *got, const double *ref, size_t n)
{
    double worst = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = fabs((double)got[i] - ref[i]);
        double denom = fmax(1.0, fabs(ref[i]));
        double rel = d / denom;
        if (!isfinite((double)got[i]) || rel > worst) {
            worst = isfinite((double)got[i]) ? rel : 1e30;
        }
    }
    return worst;
}

static double max_rel_err_f32_f32(const float *a, const float *b, size_t n)
{
    double worst = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        double denom = fmax(1.0, fmax(fabs((double)a[i]), fabs((double)b[i])));
        double rel = d / denom;
        if (!isfinite((double)a[i]) || !isfinite((double)b[i]) || rel > worst) {
            worst = (isfinite((double)a[i]) && isfinite((double)b[i])) ? rel
                                                                        : 1e30;
        }
    }
    return worst;
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    CHECK(bm_splat_sh_basis_count(0u) == 1u, "sh0");
    CHECK(bm_splat_sh_basis_count(1u) == 4u, "sh1");
    CHECK(bm_splat_sh_basis_count(2u) == 9u, "sh2");
    CHECK(bm_splat_sh_basis_count(3u) == 16u, "sh3");
    CHECK(bm_splat_sh_basis_count(4u) == 0u, "sh4");
    CHECK(bm_splat_grid_x(0u) == 0u && bm_splat_grid_x(1u) == 1u &&
              bm_splat_grid_x(16u) == 1u && bm_splat_grid_x(17u) == 2u &&
              bm_splat_grid_x(16385u) == 0u,
          "grid_x bounds");
    CHECK(bm_splat_num_tiles(1280u, 720u) == 80u * 45u, "720p tiles");

    float depths[] = {-INFINITY, -100.0f, -1.0f, -1e-20f, -0.0f,
                      0.0f,      1e-20f,  0.01f, 1.0f,    100.0f, INFINITY};
    for (size_t i = 0u; i + 1u < sizeof depths / sizeof depths[0]; i++) {
        CHECK(bm_splat_depth_to_ordered_u32(depths[i]) <
                  bm_splat_depth_to_ordered_u32(depths[i + 1u]),
              "depth ordering at %zu", i);
    }

    bm_splat_camera cam = make_test_camera(64u, 64u, 0);
    CHECK(bm_splat_camera_check(&cam) == BM_OK, "valid cam");
    bm_splat_camera bad = cam;
    bad.tile_size = 8u;
    CHECK(bm_splat_camera_check(&bad) == BM_ERR_ARG, "bad tile_size");
    bad = cam;
    bad.near_z = 0.0f;
    CHECK(bm_splat_camera_check(&bad) == BM_ERR_ARG, "bad near_z");
    bad = cam;
    bad.fx = -1.0f;
    CHECK(bm_splat_camera_check(&bad) == BM_ERR_ARG, "bad fx");
    bad = cam;
    bad.view[3] = NAN;
    CHECK(bm_splat_camera_check(&bad) == BM_ERR_ARG, "nan view");

    bm_splat_project_desc pd = {.n_gaussians = 4u, .sh_degree = 3u, .cam = cam};
    CHECK(bm_splat_project_desc_check(&pd) == BM_OK, "valid proj desc");
    pd.sh_degree = 4u;
    CHECK(bm_splat_project_desc_check(&pd) == BM_ERR_ARG, "bad sh_degree");
    pd.sh_degree = 3u;
    CHECK(bm_cpu_splat_project_f32(&pd, NULL, NULL, 0u) == BM_ERR_ARG,
          "null proj bufs");
    CHECK(bm_cpu_splat_project_f32(&pd, NULL, NULL, BM_SPLAT_MAX_THREADS + 1u) ==
              BM_ERR_RANGE,
          "too many threads");

    bm_splat_raster_desc rd = {.n_gaussians = 4u,
                               .n_isects = 0u,
                               .width = 64u,
                               .height = 64u,
                               .tile_size = 16u,
                               .bg_rgb = {0.0f, NAN, 0.0f}};
    CHECK(bm_splat_raster_desc_check(&rd) == BM_ERR_ARG, "nan bg_rgb");
}

static void test_cpu_project_all_degrees(void)
{
    bm_splat_camera cam = make_test_camera(137u, 91u, 1);
    for (uint32_t deg = 0u; deg <= 3u; deg++) {
        uint32_t N = 517u; // prime -> exercises NEON + scalar tail
        test_scene sc;
        scene_init(&sc, N, deg, 0x1120001ull + deg, 1);
        bm_splat_project_desc desc = {
            .n_gaussians = N, .sh_degree = deg, .cam = cam};
        bm_splat_project_cpu_in in = {sc.means3d, sc.quats, sc.scales,
                                      sc.opacities, sc.sh_coeffs};

        float *m2 = (float *)malloc((size_t)N * 2u * sizeof(float));
        float *cn = (float *)malloc((size_t)N * 3u * sizeof(float));
        float *rgb = (float *)malloc((size_t)N * 3u * sizeof(float));
        float *dep = (float *)malloc((size_t)N * sizeof(float));
        uint32_t *rad = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
        bm_splat_tile_bbox *bb =
            (bm_splat_tile_bbox *)malloc((size_t)N * sizeof *bb);
        uint32_t *tt = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
        bm_splat_project_cpu_out out = {m2, cn, rgb, dep, rad, bb, tt};

        double *rm2 = (double *)malloc((size_t)N * 2u * sizeof(double));
        double *rcn = (double *)malloc((size_t)N * 3u * sizeof(double));
        double *rrgb = (double *)malloc((size_t)N * 3u * sizeof(double));
        double *rdep = (double *)malloc((size_t)N * sizeof(double));
        uint32_t *rrad = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
        bm_splat_tile_bbox *rbb =
            (bm_splat_tile_bbox *)malloc((size_t)N * sizeof *rbb);
        uint32_t *rtt = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));

        CHECK(bm_cpu_splat_project_f32(&desc, &in, &out, 0u) == BM_OK,
              "cpu project deg=%u", deg);
        ref_project_f64(&desc, &in, rm2, rcn, rrgb, rdep, rrad, rbb, rtt);

        double em2 = max_rel_err_f32_f64(m2, rm2, (size_t)N * 2u);
        double ecn = max_rel_err_f32_f64(cn, rcn, (size_t)N * 3u);
        double ergb = max_rel_err_f32_f64(rgb, rrgb, (size_t)N * 3u);
        double edep = max_rel_err_f32_f64(dep, rdep, N);
        CHECK(em2 < 1e-5, "proj deg=%u mean2d err=%g", deg, em2);
        CHECK(ecn < 2e-5, "proj deg=%u conic err=%g", deg, ecn);
        CHECK(ergb < 1e-5, "proj deg=%u rgb err=%g", deg, ergb);
        CHECK(edep < 1e-5, "proj deg=%u depth err=%g", deg, edep);
        uint32_t vis = 0u, culled = 0u;
        for (uint32_t i = 0u; i < N; i++) {
            CHECK(rad[i] == rrad[i], "deg=%u rad[%u] %u != %u", deg, i, rad[i],
                  rrad[i]);
            CHECK(tt[i] == rtt[i], "deg=%u tt[%u] %u != %u", deg, i, tt[i],
                  rtt[i]);
            CHECK(memcmp(&bb[i], &rbb[i], sizeof bb[i]) == 0,
                  "deg=%u bbox[%u]", deg, i);
            if (tt[i] > 0u) vis++;
            else culled++;
        }
        CHECK(vis > 100u && culled > 30u, "deg=%u vis=%u culled=%u", deg, vis,
              culled);

        // Verify 1-thread vs multi-thread exact parity.
        float *rgb1 = (float *)malloc((size_t)N * 3u * sizeof(float));
        bm_splat_project_cpu_out out1 = {m2, cn, rgb1, dep, rad, bb, tt};
        CHECK(bm_cpu_splat_project_f32(&desc, &in, &out1, 1u) == BM_OK,
              "cpu project 1T");
        CHECK(max_rel_err_f32_f32(rgb, rgb1, (size_t)N * 3u) < 1e-6,
              "proj 1T vs 10T");

        free(rgb1);
        free(m2); free(cn); free(rgb); free(dep); free(rad); free(bb); free(tt);
        free(rm2); free(rcn); free(rrgb); free(rdep); free(rrad); free(rbb);
        free(rtt);
        scene_free(&sc);
    }

    // Extreme off-frustum Gaussians with visible depth (tx -> |u| > INT_MAX
    // and +/-Inf): exercises both NEON 4-wide vector (i=0..3) and scalar tail
    // (i=4..6) without float-to-int overflow UB.
    {
        bm_splat_camera id_cam = make_test_camera(137u, 91u, 0);
        const uint32_t N = 7u;
        float m3[7 * 3] = {
            1e12f,  0.0f,   -2.0f,
            -1e12f, 0.0f,   -2.0f,
            0.0f,   1e12f,  -2.0f,
            1e35f,  0.0f,   -2.0f,
            -1e35f, 0.0f,   -2.0f,
            0.0f,   0.0f,   -2.0f,
            0.2f,   -0.1f,  -1.5f,
        };
        float q[7 * 4], sc3[7 * 3], op[7], sh[7 * 3];
        for (uint32_t i = 0u; i < N; i++) {
            q[4u * i + 0u] = 1.0f; q[4u * i + 1u] = 0.0f;
            q[4u * i + 2u] = 0.0f; q[4u * i + 3u] = 0.0f;
            sc3[3u * i + 0u] = 0.05f; sc3[3u * i + 1u] = 0.05f;
            sc3[3u * i + 2u] = 0.05f;
            op[i] = 0.8f;
            sh[3u * i + 0u] = 0.5f; sh[3u * i + 1u] = 0.5f;
            sh[3u * i + 2u] = 0.5f;
        }
        bm_splat_project_desc desc = {N, 0u, id_cam};
        bm_splat_project_cpu_in in = {m3, q, sc3, op, sh};
        float m2[7 * 2], cn[7 * 3], rgb[7 * 3], dep[7];
        uint32_t rad[7], tt[7];
        bm_splat_tile_bbox bb[7];
        bm_splat_project_cpu_out out = {m2, cn, rgb, dep, rad, bb, tt};
        double rm2[7 * 2], rcn[7 * 3], rrgb[7 * 3], rdep[7];
        uint32_t rrad[7], rtt[7];
        bm_splat_tile_bbox rbb[7];
        CHECK(bm_cpu_splat_project_f32(&desc, &in, &out, 1u) == BM_OK,
              "cpu extreme off-frustum project");
        ref_project_f64(&desc, &in, rm2, rcn, rrgb, rdep, rrad, rbb, rtt);
        for (uint32_t i = 0u; i < 5u; i++) {
            CHECK(tt[i] == 0u && rad[i] == 0u && rtt[i] == 0u,
                  "cpu extreme off-frustum [%u] culled", i);
        }
        for (uint32_t i = 5u; i < N; i++) {
            CHECK(tt[i] > 0u && tt[i] == rtt[i] && rad[i] == rrad[i],
                  "cpu extreme in-frustum [%u] visible", i);
        }
    }
}

static void test_cpu_bin_sort_and_stability(void)
{
    // Test both <= 256 tiles (5 passes) and > 256 tiles (6 passes) + ties.
    const uint32_t dims[2][2] = {{128u, 128u}, {320u, 272u}};
    for (int d = 0; d < 2; d++) {
        uint32_t W = dims[d][0], H = dims[d][1];
        uint32_t gx = bm_splat_grid_x(W), gy = bm_splat_grid_y(H);
        uint32_t nt = gx * gy;
        uint32_t N = 2003u;
        float *dep = (float *)malloc((size_t)N * sizeof(float));
        bm_splat_tile_bbox *bb =
            (bm_splat_tile_bbox *)malloc((size_t)N * sizeof *bb);
        uint32_t *tt = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
        uint64_t rng = 0x112BEEFull + (uint64_t)d;
        uint32_t total = 0u;
        for (uint32_t i = 0u; i < N; i++) {
            // Intentional duplicate depths (quantized to 64 levels) to stress stability.
            dep[i] = 1.0f + 0.125f * (float)(sm64(&rng) % 64u);
            if ((i % 7u) == 0u) {
                bb[i] = (bm_splat_tile_bbox){0u, 0u, 0u, 0u};
                tt[i] = 0u;
            } else {
                uint32_t tx0 = (uint32_t)(sm64(&rng) % gx);
                uint32_t ty0 = (uint32_t)(sm64(&rng) % gy);
                uint32_t tw = 1u + (uint32_t)(sm64(&rng) % 3u);
                uint32_t th = 1u + (uint32_t)(sm64(&rng) % 3u);
                uint32_t tx1 = tx0 + tw <= gx ? tx0 + tw : gx;
                uint32_t ty1 = ty0 + th <= gy ? ty0 + th : gy;
                bb[i] = (bm_splat_tile_bbox){tx0, ty0, tx1, ty1};
                tt[i] = (tx1 - tx0) * (ty1 - ty0);
                total += tt[i];
            }
        }

        // 1. Capacity rejection (max_isects = total - 1 -> BM_ERR_RANGE).
        bm_splat_bin_sort_desc bdesc = {N, W, H, 16u, total - 1u};
        bm_splat_bin_sort_cpu_in bin = {dep, bb, tt};
        uint64_t *sk = (uint64_t *)malloc((size_t)total * sizeof(uint64_t));
        uint32_t *sv = (uint32_t *)malloc((size_t)total * sizeof(uint32_t));
        bm_splat_tile_range *tr =
            (bm_splat_tile_range *)malloc((size_t)nt * sizeof *tr);
        memset(sv, 0xA5, (size_t)total * sizeof(uint32_t));
        bm_splat_bin_sort_cpu_out bout = {sk, sv, tr};
        uint32_t M_out = 0u;
        CHECK(bm_cpu_splat_bin_sort(&bdesc, &bin, &bout, &M_out, 0u) ==
                  BM_ERR_RANGE,
              "bin_sort range reject d=%d", d);
        CHECK(M_out == total, "bin_sort reported M=%u want=%u", M_out, total);
        CHECK(sv[0] == 0xA5A5A5A5u, "bin_sort untouched on range error");

        // 2. Full sort with exact capacity.
        bdesc.max_isects = total;
        CHECK(bm_cpu_splat_bin_sort(&bdesc, &bin, &bout, &M_out, 0u) == BM_OK,
              "bin_sort ok d=%d", d);
        CHECK(M_out == total, "M exact");
        for (uint32_t i = 1u; i < total; i++) {
            CHECK(sk[i - 1u] <= sk[i], "non-decreasing key at %u", i);
            if (sk[i - 1u] == sk[i]) {
                CHECK(sv[i - 1u] < sv[i], "stability violation at %u", i);
            }
        }
        uint32_t sum_r = 0u;
        for (uint32_t t = 0u; t < nt; t++) {
            CHECK(tr[t].start <= tr[t].end && tr[t].end <= total,
                  "tile range bounds t=%u", t);
            sum_r += tr[t].end - tr[t].start;
            for (uint32_t j = tr[t].start; j < tr[t].end; j++) {
                CHECK((uint32_t)(sk[j] >> 32) == t, "tile_id match");
            }
        }
        CHECK(sum_r == total, "tile ranges partition M");

        // 3. Empty scene (M == 0, max_isects == 0, sorted_vals == NULL).
        memset(tt, 0, (size_t)N * sizeof(uint32_t));
        bdesc.max_isects = 0u;
        bm_splat_bin_sort_cpu_out bout0 = {NULL, NULL, tr};
        CHECK(bm_cpu_splat_bin_sort(&bdesc, &bin, &bout0, &M_out, 0u) == BM_OK,
              "empty bin_sort");
        CHECK(M_out == 0u && tr[0].start == 0u && tr[0].end == 0u,
              "empty ranges");

        free(dep); free(bb); free(tt); free(sk); free(sv); free(tr);
    }
}

static void test_cpu_raster_fwd_bwd_and_fd(void)
{
    // A. Central finite-difference + pure-double analytical backward proof on
    //    a rich overlapping multi-tile scene (40x36, odd non-16x16 edges,
    //    non-zero bg, anisotropic conics, including a 0.99-clamped splat and
    //    early-T termination stack!).
    const uint32_t W = 41u, H = 35u, N = 28u;
    const uint32_t nt = bm_splat_num_tiles(W, H);
    float m2[28 * 2], cn[28 * 3], rgb[28 * 3], op[28], dep[28];
    bm_splat_tile_bbox bb[28];
    uint32_t tt[28];
    uint64_t rng = 0x112FD01ull;
    uint32_t gx = bm_splat_grid_x(W), gy = bm_splat_grid_y(H);
    uint32_t M_est = 0u;

    for (uint32_t i = 0u; i < N; i++) {
        m2[2u * i + 0u] = rng_range(&rng, 4.0, (double)W - 4.0);
        m2[2u * i + 1u] = rng_range(&rng, 4.0, (double)H - 4.0);
        // SPD 2x2 conic with non-zero off-diagonal b.
        float l1 = rng_range(&rng, 0.03, 0.14);
        float l2 = rng_range(&rng, 0.03, 0.14);
        float ang = rng_range(&rng, -1.5, 1.5);
        float cs = cosf(ang), sn = sinf(ang);
        cn[3u * i + 0u] = l1 * cs * cs + l2 * sn * sn;
        cn[3u * i + 1u] = (l1 - l2) * cs * sn;
        cn[3u * i + 2u] = l1 * sn * sn + l2 * cs * cs;
        rgb[3u * i + 0u] = rng_range(&rng, 0.1, 0.95);
        rgb[3u * i + 1u] = rng_range(&rng, 0.1, 0.95);
        rgb[3u * i + 2u] = rng_range(&rng, 0.1, 0.95);
        // Keep opacities comfortably inside (0.15, 0.85) so finite differences
        // don't straddle the 0.99 or 1/255 kink; set splat 0 to 0.995 (clamped
        // at center) to test clamp branch separately against analytical ref.
        op[i] = (i == 0u) ? 0.995f : rng_range(&rng, 0.18, 0.78);
        dep[i] = 1.0f + 0.25f * (float)i;
        bb[i] = (bm_splat_tile_bbox){0u, 0u, gx, gy};
        tt[i] = nt;
        M_est += nt;
    }

    uint32_t *sv = (uint32_t *)malloc((size_t)M_est * sizeof(uint32_t));
    bm_splat_tile_range *tr =
        (bm_splat_tile_range *)malloc((size_t)nt * sizeof *tr);
    bm_splat_bin_sort_desc bdesc = {N, W, H, 16u, M_est};
    bm_splat_bin_sort_cpu_in bin = {dep, bb, tt};
    bm_splat_bin_sort_cpu_out bout = {NULL, sv, tr};
    uint32_t M = 0u;
    CHECK(bm_cpu_splat_bin_sort(&bdesc, &bin, &bout, &M, 0u) == BM_OK,
          "fd bin_sort");

    bm_splat_raster_desc rdesc = {N, M, W, H, 16u, {0.15f, 0.25f, 0.35f}};
    size_t pix = (size_t)W * H;
    float *out_rgb = (float *)malloc(pix * 3u * sizeof(float));
    float *fin_T = (float *)malloc(pix * sizeof(float));
    uint32_t *nc = (uint32_t *)malloc(pix * sizeof(uint32_t));
    bm_splat_raster_fwd_cpu_in fin = {m2, cn, rgb, op, sv, tr};
    bm_splat_raster_fwd_cpu_out fout = {out_rgb, fin_T, nc};
    CHECK(bm_cpu_splat_raster_fwd_f32(&rdesc, &fin, &fout, 0u) == BM_OK,
          "fd raster_fwd");

    double dm2[28 * 2], dcn[28 * 3], drgb[28 * 3], dop[28];
    for (uint32_t i = 0u; i < N * 2u; i++) dm2[i] = m2[i];
    for (uint32_t i = 0u; i < N * 3u; i++) {
        dcn[i] = cn[i];
        drgb[i] = rgb[i];
    }
    for (uint32_t i = 0u; i < N; i++) dop[i] = op[i];
    double *ref_rgb = (double *)malloc(pix * 3u * sizeof(double));
    double *ref_T = (double *)malloc(pix * sizeof(double));
    uint32_t *ref_nc = (uint32_t *)malloc(pix * sizeof(uint32_t));
    ref_raster_fwd_f64(&rdesc, dm2, dcn, drgb, dop, sv, tr, ref_rgb, ref_T,
                       ref_nc);

    CHECK(max_rel_err_f32_f64(out_rgb, ref_rgb, pix * 3u) < 2e-5,
          "cpu raster_fwd rgb vs f64: %g",
          max_rel_err_f32_f64(out_rgb, ref_rgb, pix * 3u));
    CHECK(max_rel_err_f32_f64(fin_T, ref_T, pix) < 2e-5,
          "cpu raster_fwd T vs f64");
    for (size_t p = 0u; p < pix; p++) {
        CHECK(nc[p] == ref_nc[p], "n_contrib mismatch at %zu: %u != %u", p,
              nc[p], ref_nc[p]);
    }

    // Upstream gradients dL_dout.
    float *dL = (float *)malloc(pix * 3u * sizeof(float));
    for (size_t i = 0u; i < pix * 3u; i++) {
        dL[i] = rng_range(&rng, -1.0, 1.0);
    }

    // Pre-poison gradient outputs with NaN to verify internal zeroing.
    float g_rgb[28 * 3], g_op[28], g_m2[28 * 2], g_cn[28 * 3];
    for (uint32_t i = 0u; i < N * 3u; i++) { g_rgb[i] = NAN; g_cn[i] = NAN; }
    for (uint32_t i = 0u; i < N * 2u; i++) g_m2[i] = NAN;
    for (uint32_t i = 0u; i < N; i++) g_op[i] = NAN;

    bm_splat_raster_bwd_cpu_in bwin = {m2, cn, rgb, op, sv, tr, fin_T, nc, dL};
    bm_splat_raster_bwd_cpu_out bwout = {g_rgb, g_op, g_m2, g_cn};
    CHECK(bm_cpu_splat_raster_bwd_f32(&rdesc, &bwin, &bwout, 0u) == BM_OK,
          "cpu raster_bwd");

    // Check 1: Pure-double analytical backward parity (including splat 0 clamp!).
    double r_grgb[28 * 3], r_gop[28], r_gm2[28 * 2], r_gcn[28 * 3];
    ref_raster_bwd_f64(&rdesc, &bwin, r_grgb, r_gop, r_gm2, r_gcn);
    CHECK(max_rel_err_f32_f64(g_rgb, r_grgb, N * 3u) < 5e-5,
          "bwd d_rgb vs f64: %g", max_rel_err_f32_f64(g_rgb, r_grgb, N * 3u));
    CHECK(max_rel_err_f32_f64(g_op, r_gop, N) < 5e-5,
          "bwd d_op vs f64: %g", max_rel_err_f32_f64(g_op, r_gop, N));
    CHECK(max_rel_err_f32_f64(g_m2, r_gm2, N * 2u) < 5e-5,
          "bwd d_m2 vs f64: %g", max_rel_err_f32_f64(g_m2, r_gm2, N * 2u));
    CHECK(max_rel_err_f32_f64(g_cn, r_gcn, N * 3u) < 5e-5,
          "bwd d_conic vs f64: %g", max_rel_err_f32_f64(g_cn, r_gcn, N * 3u));

    // Check 2: Central finite differences (f(x+h)-f(x-h))/(2h) across ALL 4
    // parameter groups on splats 1..N-1 (away from hard 0.99 clamp kink).
    // Use a tiny step h = 1e-6 so no pixel crosses the 1/255 alpha cutoff.
    const double h = 1e-6;
    double *tmp_rgb = (double *)malloc(pix * 3u * sizeof(double));
    uint32_t fd_checked = 0u;
    for (uint32_t i = 1u; i < N; i++) {
        // 1. rgb[3]
        for (int c = 0; c < 3; c++) {
            double orig = drgb[3u * i + c];
            drgb[3u * i + c] = orig + h;
            double lp = eval_loss_f64(&rdesc, dm2, dcn, drgb, dop, sv, tr, dL, tmp_rgb);
            drgb[3u * i + c] = orig - h;
            double lm = eval_loss_f64(&rdesc, dm2, dcn, drgb, dop, sv, tr, dL, tmp_rgb);
            drgb[3u * i + c] = orig;
            double fd = (lp - lm) / (2.0 * h);
            double rel = fabs((double)g_rgb[3u * i + c] - fd) / fmax(1.0, fabs(fd));
            CHECK(rel < 2e-4, "FD d_rgb[%u,%d] got=%g fd=%g rel=%g", i, c,
                  g_rgb[3u * i + c], fd, rel);
            fd_checked++;
        }
        // 2. opacity
        {
            double orig = dop[i];
            dop[i] = orig + h;
            double lp = eval_loss_f64(&rdesc, dm2, dcn, drgb, dop, sv, tr, dL, tmp_rgb);
            dop[i] = orig - h;
            double lm = eval_loss_f64(&rdesc, dm2, dcn, drgb, dop, sv, tr, dL, tmp_rgb);
            dop[i] = orig;
            double fd = (lp - lm) / (2.0 * h);
            double rel = fabs((double)g_op[i] - fd) / fmax(1.0, fabs(fd));
            CHECK(rel < 2e-4, "FD d_op[%u] got=%g fd=%g rel=%g", i, g_op[i],
                  fd, rel);
            fd_checked++;
        }
        // 3. mean2d[2]
        for (int c = 0; c < 2; c++) {
            double orig = dm2[2u * i + c];
            dm2[2u * i + c] = orig + h;
            double lp = eval_loss_f64(&rdesc, dm2, dcn, drgb, dop, sv, tr, dL, tmp_rgb);
            dm2[2u * i + c] = orig - h;
            double lm = eval_loss_f64(&rdesc, dm2, dcn, drgb, dop, sv, tr, dL, tmp_rgb);
            dm2[2u * i + c] = orig;
            double fd = (lp - lm) / (2.0 * h);
            double rel = fabs((double)g_m2[2u * i + c] - fd) / fmax(1.0, fabs(fd));
            CHECK(rel < 5e-4, "FD d_m2[%u,%d] got=%g fd=%g rel=%g", i, c,
                  g_m2[2u * i + c], fd, rel);
            fd_checked++;
        }
        // 4. conic[3]
        for (int c = 0; c < 3; c++) {
            double orig = dcn[3u * i + c];
            dcn[3u * i + c] = orig + h;
            double lp = eval_loss_f64(&rdesc, dm2, dcn, drgb, dop, sv, tr, dL, tmp_rgb);
            dcn[3u * i + c] = orig - h;
            double lm = eval_loss_f64(&rdesc, dm2, dcn, drgb, dop, sv, tr, dL, tmp_rgb);
            dcn[3u * i + c] = orig;
            double fd = (lp - lm) / (2.0 * h);
            double rel = fabs((double)g_cn[3u * i + c] - fd) / fmax(1.0, fabs(fd));
            CHECK(rel < 5e-4, "FD d_conic[%u,%d] got=%g fd=%g rel=%g", i, c,
                  g_cn[3u * i + c], fd, rel);
            fd_checked++;
        }
    }
    CHECK(fd_checked == (N - 1u) * 9u, "FD checked all 9 params per splat");

    // Verify early-T termination specifically (stack 25 opaque splats at center).
    {
        uint32_t Ns = 25u;
        float sm2[25 * 2], scn[25 * 3], srgb[25 * 3], sop[25];
        uint32_t ssv[25];
        bm_splat_tile_range str[1] = {{0u, 25u}};
        for (uint32_t i = 0u; i < Ns; i++) {
            sm2[2u * i] = 8.0f; sm2[2u * i + 1u] = 8.0f;
            scn[3u * i] = 0.01f; scn[3u * i + 1u] = 0.0f; scn[3u * i + 2u] = 0.01f;
            srgb[3u * i] = 0.3f; srgb[3u * i + 1u] = 0.6f; srgb[3u * i + 2u] = 0.9f;
            sop[i] = 0.7f;
            ssv[i] = i;
        }
        bm_splat_raster_desc sd = {Ns, Ns, 16u, 16u, 16u, {0.0f, 0.0f, 0.0f}};
        float s_out[256 * 3], s_T[256];
        uint32_t s_nc[256];
        bm_splat_raster_fwd_cpu_in sfin = {sm2, scn, srgb, sop, ssv, str};
        bm_splat_raster_fwd_cpu_out sfout = {s_out, s_T, s_nc};
        CHECK(bm_cpu_splat_raster_fwd_f32(&sd, &sfin, &sfout, 0u) == BM_OK,
              "early-T cpu fwd");
        // At pixel (8, 8): 0.3^k < 1e-4 at k = 8 (0.3^8 = 6.56e-5), so nc < 25!
        CHECK(s_nc[8 * 16 + 8] > 0u && s_nc[8 * 16 + 8] < Ns,
              "early-T terminated early: nc=%u", s_nc[8 * 16 + 8]);
        CHECK(s_T[8 * 16 + 8] < BM_SPLAT_T_MIN, "final_T < 1e-4: %g",
              s_T[8 * 16 + 8]);
    }

    // Verify empty backward zeroes poisoned gradient outputs.
    {
        bm_splat_raster_desc ed = rdesc;
        ed.n_isects = 0u;
        bm_splat_raster_bwd_cpu_in ein = bwin;
        ein.sorted_vals = NULL;
        for (uint32_t i = 0u; i < N; i++) g_op[i] = 42.0f;
        CHECK(bm_cpu_splat_raster_bwd_f32(&ed, &ein, &bwout, 0u) == BM_OK,
              "empty bwd");
        for (uint32_t i = 0u; i < N; i++) {
            CHECK(g_op[i] == 0.0f, "empty bwd zeroed g_op");
        }
    }

    // Verify large-N striped-lock CPU backward path (N = 35000 > 32768).
    {
        const uint32_t NL = 35000u;
        test_scene lsc;
        scene_init(&lsc, NL, 0u, 0x112555ull, 0);
        bm_splat_camera lcam = make_test_camera(64u, 64u, 0);
        bm_splat_project_desc lpd = {NL, 0u, lcam};
        bm_splat_project_cpu_in lpin = {lsc.means3d, lsc.quats, lsc.scales,
                                        lsc.opacities, lsc.sh_coeffs};
        float *lm2 = (float *)malloc((size_t)NL * 2u * sizeof(float));
        float *lcn = (float *)malloc((size_t)NL * 3u * sizeof(float));
        float *lrgb = (float *)malloc((size_t)NL * 3u * sizeof(float));
        float *ldep = (float *)malloc((size_t)NL * sizeof(float));
        uint32_t *lrad = (uint32_t *)malloc((size_t)NL * sizeof(uint32_t));
        bm_splat_tile_bbox *lbb =
            (bm_splat_tile_bbox *)malloc((size_t)NL * sizeof *lbb);
        uint32_t *ltt = (uint32_t *)malloc((size_t)NL * sizeof(uint32_t));
        bm_splat_project_cpu_out lpout = {lm2, lcn, lrgb, ldep, lrad, lbb, ltt};
        CHECK(bm_cpu_splat_project_f32(&lpd, &lpin, &lpout, 0u) == BM_OK,
              "large-N proj");
        uint32_t lM_tot = 0u;
        for (uint32_t i = 0u; i < NL; i++) lM_tot += ltt[i];
        uint32_t *lsv = (uint32_t *)malloc((size_t)lM_tot * sizeof(uint32_t));
        bm_splat_tile_range ltr[16];
        bm_splat_bin_sort_desc lbd = {NL, 64u, 64u, 16u, lM_tot};
        bm_splat_bin_sort_cpu_in lbin = {ldep, lbb, ltt};
        bm_splat_bin_sort_cpu_out lbout = {NULL, lsv, ltr};
        uint32_t lM = 0u;
        CHECK(bm_cpu_splat_bin_sort(&lbd, &lbin, &lbout, &lM, 0u) == BM_OK,
              "large-N bin");
        bm_splat_raster_desc lrd = {NL, lM, 64u, 64u, 16u, {0.0f, 0.0f, 0.0f}};
        float *lo = (float *)malloc(64u * 64u * 3u * sizeof(float));
        float *lT = (float *)malloc(64u * 64u * sizeof(float));
        uint32_t *lnc = (uint32_t *)malloc(64u * 64u * sizeof(uint32_t));
        float *ldL = (float *)malloc(64u * 64u * 3u * sizeof(float));
        for (size_t i = 0u; i < 64u * 64u * 3u; i++) ldL[i] = 0.01f;
        bm_splat_raster_fwd_cpu_in lrfin = {lm2, lcn, lrgb, lsc.opacities, lsv,
                                            ltr};
        bm_splat_raster_fwd_cpu_out lrfout = {lo, lT, lnc};
        CHECK(bm_cpu_splat_raster_fwd_f32(&lrd, &lrfin, &lrfout, 0u) == BM_OK,
              "large-N fwd");
        float *lg_r1 = (float *)malloc((size_t)NL * 3u * sizeof(float));
        float *lg_o1 = (float *)malloc((size_t)NL * sizeof(float));
        float *lg_m1 = (float *)malloc((size_t)NL * 2u * sizeof(float));
        float *lg_c1 = (float *)malloc((size_t)NL * 3u * sizeof(float));
        float *lg_r10 = (float *)malloc((size_t)NL * 3u * sizeof(float));
        float *lg_o10 = (float *)malloc((size_t)NL * sizeof(float));
        float *lg_m10 = (float *)malloc((size_t)NL * 2u * sizeof(float));
        float *lg_c10 = (float *)malloc((size_t)NL * 3u * sizeof(float));
        bm_splat_raster_bwd_cpu_in lrbin = {lm2, lcn, lrgb, lsc.opacities, lsv,
                                            ltr, lT,  lnc,  ldL};
        bm_splat_raster_bwd_cpu_out lrb1 = {lg_r1, lg_o1, lg_m1, lg_c1};
        bm_splat_raster_bwd_cpu_out lrb10 = {lg_r10, lg_o10, lg_m10, lg_c10};
        CHECK(bm_cpu_splat_raster_bwd_f32(&lrd, &lrbin, &lrb1, 1u) == BM_OK,
              "large-N bwd 1T");
        CHECK(bm_cpu_splat_raster_bwd_f32(&lrd, &lrbin, &lrb10, 0u) == BM_OK,
              "large-N bwd 10T");
        CHECK(max_rel_err_f32_f32(lg_r1, lg_r10, (size_t)NL * 3u) < 2e-5,
              "large-N bwd d_rgb 1T vs 10T");
        CHECK(max_rel_err_f32_f32(lg_o1, lg_o10, NL) < 2e-5,
              "large-N bwd d_op 1T vs 10T");
        CHECK(max_rel_err_f32_f32(lg_m1, lg_m10, (size_t)NL * 2u) < 2e-5,
              "large-N bwd d_m2 1T vs 10T");
        CHECK(max_rel_err_f32_f32(lg_c1, lg_c10, (size_t)NL * 3u) < 2e-5,
              "large-N bwd d_con 1T vs 10T");
        free(lm2); free(lcn); free(lrgb); free(ldep); free(lrad); free(lbb);
        free(ltt); free(lsv); free(lo); free(lT); free(lnc); free(ldL);
        free(lg_r1); free(lg_o1); free(lg_m1); free(lg_c1);
        free(lg_r10); free(lg_o10); free(lg_m10); free(lg_c10);
        scene_free(&lsc);
    }

    free(tmp_rgb); free(dL); free(ref_rgb); free(ref_T); free(ref_nc);
    free(out_rgb); free(fin_T); free(nc); free(sv); free(tr);
}

static void test_cpu_render_e2e(void)
{
    uint32_t N = 256u, W = 73u, H = 59u;
    test_scene sc;
    scene_init(&sc, N, 3u, 0x112E2Eull, 1);
    bm_splat_camera cam = make_test_camera(W, H, 1);
    bm_splat_render_desc rd = {N, 3u, 0u, cam, {0.1f, 0.2f, 0.3f}};
    bm_splat_project_cpu_in pin = {sc.means3d, sc.quats, sc.scales,
                                   sc.opacities, sc.sh_coeffs};
    size_t pix = (size_t)W * H;
    float *o1 = (float *)malloc(pix * 3u * sizeof(float));
    float *t1 = (float *)malloc(pix * sizeof(float));
    uint32_t *nc1 = (uint32_t *)malloc(pix * sizeof(uint32_t));
    bm_splat_raster_fwd_cpu_out fout1 = {o1, t1, nc1};
    uint32_t M1 = 0u;
    CHECK(bm_cpu_splat_render_f32(&rd, &pin, &fout1, &M1, 0u) == BM_OK,
          "cpu render ok");
    CHECK(M1 > 0u, "cpu render M1=%u", M1);

    // Explicit insufficient max_isects must return BM_ERR_RANGE.
    rd.max_isects = M1 - 1u;
    uint32_t M2 = 0u;
    CHECK(bm_cpu_splat_render_f32(&rd, &pin, &fout1, &M2, 0u) == BM_ERR_RANGE,
          "cpu render range reject");
    CHECK(M2 == M1, "cpu render range reports exact M");

    free(o1); free(t1); free(nc1);
    scene_free(&sc);
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int failed;
} cpu_tsan_arg;

static void *cpu_tsan_thread(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    uint32_t N = 160u, W = 48u, H = 48u;
    test_scene sc;
    scene_init(&sc, N, 2u, 0x1127540ull + a->tid, 1);
    bm_splat_camera cam = make_test_camera(W, H, 1);
    bm_splat_render_desc rd = {N, 2u, 0u, cam, {0.0f, 0.0f, 0.0f}};
    bm_splat_project_cpu_in pin = {sc.means3d, sc.quats, sc.scales,
                                   sc.opacities, sc.sh_coeffs};
    float *o1 = (float *)malloc((size_t)W * H * 3u * sizeof(float));
    float *o2 = (float *)malloc((size_t)W * H * 3u * sizeof(float));
    bm_splat_raster_fwd_cpu_out fout1 = {o1, NULL, NULL};
    bm_splat_raster_fwd_cpu_out fout2 = {o2, NULL, NULL};
    uint32_t M1 = 0u, M2 = 0u;
    if (bm_cpu_splat_render_f32(&rd, &pin, &fout1, &M1, 2u) != BM_OK ||
        bm_cpu_splat_render_f32(&rd, &pin, &fout2, &M2, 1u) != BM_OK ||
        M1 != M2 ||
        max_rel_err_f32_f32(o1, o2, (size_t)W * H * 3u) > 1e-5) {
        a->failed = 1;
    }
    free(o1); free(o2);
    scene_free(&sc);
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (cpu_tsan_arg){i, 0};
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_thread, &args[i]) == 0,
              "create cpu tsan thread");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].failed == 0, "cpu tsan thread %u failed", i);
    }
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, HETERO, _encode Canary, Private Matrix, & TSan Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t len)
{
    return [dev newBufferWithLength:(len > 0u ? len : 16u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_private(id<MTLDevice> dev, size_t len)
{
    return [dev newBufferWithLength:(len > 0u ? len : 16u)
                            options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> mk_canary_buf(id<MTLDevice> dev, size_t off,
                                   size_t doc_bytes, size_t tail)
{
    id<MTLBuffer> b = mk_shared(dev, off + doc_bytes + tail);
    memset(b.contents, 0xA5, b.length);
    return b;
}

static void check_canary_buf(id<MTLBuffer> b, size_t off, size_t doc_bytes,
                             size_t tail, const char *label)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) {
            CHECK(0, "%s leading canary clobbered at %zu (got 0x%02x)", label,
                  i, p[i]);
            return;
        }
    }
    for (size_t i = 0u; i < tail; i++) {
        if (p[off + doc_bytes + i] != 0xA5u) {
            CHECK(0, "%s trailing canary clobbered at +%zu (got 0x%02x)", label,
                  i, p[off + doc_bytes + i]);
            return;
        }
    }
}

static void test_gpu_parity_and_fd(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_splat *eng_gpu = NULL;
    bm_gpu_splat *eng_cpu = NULL;
    bm_gpu_splat *eng_auto = NULL;
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_GPU, &eng_gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_CPU, &eng_cpu, msg, sizeof msg) == BM_OK,
          "create cpu: %s", msg);
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_AUTO, &eng_auto, msg, sizeof msg) ==
              BM_OK,
          "create auto: %s", msg);
    CHECK(bm_gpu_splat_set_split(eng_gpu, -0.1f) == BM_ERR_ARG, "neg split");
    CHECK(bm_gpu_splat_set_split(eng_gpu, 1.0f) == BM_ERR_ARG, "split == 1");
    CHECK(bm_gpu_splat_set_split(eng_gpu, NAN) == BM_ERR_ARG, "nan split");
    CHECK(bm_gpu_splat_set_split(eng_gpu, 0.5f) == BM_OK, "split 0.5");
    CHECK(bm_gpu_splat_set_split(eng_gpu, 0.0f) == BM_OK, "split auto");

    // 1. Project parity across SH degrees 0..3 + frustum culling.
    for (uint32_t deg = 0u; deg <= 3u; deg++) {
        uint32_t N = 2053u, W = 257u, H = 193u;
        test_scene sc;
        scene_init(&sc, N, deg, 0x112A001ull + deg, 1);
        bm_splat_camera cam = make_test_camera(W, H, 1);
        bm_splat_project_desc pd = {N, deg, cam};

        id<MTLBuffer> b_m3 = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> b_q = mk_shared(dev, (size_t)N * 16u);
        id<MTLBuffer> b_sc = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> b_op = mk_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> b_sh = mk_shared(dev, (size_t)N * sc.K * 12u);
        memcpy(b_m3.contents, sc.means3d, (size_t)N * 12u);
        memcpy(b_q.contents, sc.quats, (size_t)N * 16u);
        memcpy(b_sc.contents, sc.scales, (size_t)N * 12u);
        memcpy(b_op.contents, sc.opacities, (size_t)N * 4u);
        memcpy(b_sh.contents, sc.sh_coeffs, (size_t)N * sc.K * 12u);

        id<MTLBuffer> b_m2 = mk_shared(dev, (size_t)N * 8u);
        id<MTLBuffer> b_cn = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> b_rgb = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> b_dep = mk_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> b_rad = mk_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> b_bb = mk_shared(dev, (size_t)N * 16u);
        id<MTLBuffer> b_tt = mk_shared(dev, (size_t)N * 4u);

        bm_splat_project_gpu_bufs pb = {
            .means3d = (__bridge void *)b_m3,
            .quats = (__bridge void *)b_q,
            .scales = (__bridge void *)b_sc,
            .opacities = (__bridge void *)b_op,
            .sh_coeffs = (__bridge void *)b_sh,
            .mean2d = (__bridge void *)b_m2,
            .conic = (__bridge void *)b_cn,
            .rgb = (__bridge void *)b_rgb,
            .depths = (__bridge void *)b_dep,
            .radii = (__bridge void *)b_rad,
            .tile_bboxes = (__bridge void *)b_bb,
            .tiles_touched = (__bridge void *)b_tt,
        };
        double gns = 0.0;
        CHECK(bm_gpu_splat_project_f32(eng_gpu, &pd, &pb, &gns) == BM_OK,
              "gpu project deg=%u", deg);

        double *rm2 = (double *)malloc((size_t)N * 2u * sizeof(double));
        double *rcn = (double *)malloc((size_t)N * 3u * sizeof(double));
        double *rrgb = (double *)malloc((size_t)N * 3u * sizeof(double));
        double *rdep = (double *)malloc((size_t)N * sizeof(double));
        uint32_t *rrad = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
        bm_splat_tile_bbox *rbb =
            (bm_splat_tile_bbox *)malloc((size_t)N * sizeof *rbb);
        uint32_t *rtt = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
        bm_splat_project_cpu_in cin = {sc.means3d, sc.quats, sc.scales,
                                       sc.opacities, sc.sh_coeffs};
        ref_project_f64(&pd, &cin, rm2, rcn, rrgb, rdep, rrad, rbb, rtt);

        double gm2_err =
            max_rel_err_f32_f64((const float *)b_m2.contents, rm2, N * 2u);
        CHECK(gm2_err < 1e-4, "gpu proj deg=%u mean2d err=%g", deg, gm2_err);
        CHECK(max_rel_err_f32_f64((const float *)b_cn.contents, rcn, N * 3u) <
                  2e-5,
              "gpu proj deg=%u conic", deg);
        CHECK(max_rel_err_f32_f64((const float *)b_rgb.contents, rrgb, N * 3u) <
                  1e-5,
              "gpu proj deg=%u rgb", deg);
        CHECK(memcmp(b_tt.contents, rtt, (size_t)N * 4u) == 0,
              "gpu proj deg=%u tiles_touched exact", deg);
        CHECK(memcmp(b_bb.contents, rbb, (size_t)N * 16u) == 0,
              "gpu proj deg=%u bboxes exact", deg);

        if (deg == 3u) {
            // 2. Stage 2 GPU bin_sort vs CPU bin_sort + range rejection.
            uint32_t M_exp = 0u;
            for (uint32_t i = 0u; i < N; i++) M_exp += rtt[i];
            uint32_t nt = bm_splat_num_tiles(W, H);
            id<MTLBuffer> b_sk = mk_shared(dev, (size_t)M_exp * 8u);
            id<MTLBuffer> b_sv = mk_shared(dev, (size_t)M_exp * 4u);
            id<MTLBuffer> b_tr = mk_shared(dev, (size_t)nt * 8u);
            id<MTLBuffer> b_ic = mk_shared(dev, 4u);

            bm_splat_bin_sort_desc bd = {N, W, H, 16u, M_exp - 1u};
            bm_splat_bin_sort_gpu_bufs bb_gpu = {
                .depths = (__bridge void *)b_dep,
                .tile_bboxes = (__bridge void *)b_bb,
                .tiles_touched = (__bridge void *)b_tt,
                .sorted_keys = (__bridge void *)b_sk,
                .sorted_vals = (__bridge void *)b_sv,
                .tile_ranges = (__bridge void *)b_tr,
                .isect_count = (__bridge void *)b_ic,
            };
            uint32_t M_got = 0u;
            CHECK(bm_gpu_splat_bin_sort(eng_gpu, &bd, &bb_gpu, &M_got, NULL) ==
                      BM_ERR_RANGE,
                  "gpu bin_sort range reject");
            CHECK(M_got == M_exp &&
                      *(const uint32_t *)b_ic.contents == M_exp,
                  "gpu bin_sort range M=%u want=%u", M_got, M_exp);

            bd.max_isects = M_exp;
            CHECK(bm_gpu_splat_bin_sort(eng_gpu, &bd, &bb_gpu, &M_got, &gns) ==
                      BM_OK,
                  "gpu bin_sort ok");
            CHECK(M_got == M_exp, "gpu bin_sort M exact");

            uint64_t *c_sk = (uint64_t *)malloc((size_t)M_exp * 8u);
            uint32_t *c_sv = (uint32_t *)malloc((size_t)M_exp * 4u);
            bm_splat_tile_range *c_tr =
                (bm_splat_tile_range *)malloc((size_t)nt * 8u);
            bm_splat_bin_sort_cpu_in cbin = {(const float *)b_dep.contents,
                                             (const bm_splat_tile_bbox *)b_bb.contents,
                                             (const uint32_t *)b_tt.contents};
            bm_splat_bin_sort_cpu_out cbout = {c_sk, c_sv, c_tr};
            uint32_t cM = 0u;
            CHECK(bm_cpu_splat_bin_sort(&bd, &cbin, &cbout, &cM, 0u) == BM_OK,
                  "cpu bin_sort ref");
            CHECK(cM == M_exp &&
                      memcmp(b_sk.contents, c_sk, (size_t)M_exp * 8u) == 0 &&
                      memcmp(b_sv.contents, c_sv, (size_t)M_exp * 4u) == 0 &&
                      memcmp(b_tr.contents, c_tr, (size_t)nt * 8u) == 0,
                  "gpu vs cpu bin_sort 100%% bit-exact");

            // 3. Stage 3 GPU raster_fwd vs CPU & pure-double + Stage 5 render.
            size_t pix = (size_t)W * H;
            id<MTLBuffer> b_out = mk_shared(dev, pix * 12u);
            id<MTLBuffer> b_T = mk_shared(dev, pix * 4u);
            id<MTLBuffer> b_nc = mk_shared(dev, pix * 4u);
            bm_splat_raster_desc rd = {
                N, M_exp, W, H, 16u, {0.12f, 0.24f, 0.36f}};
            bm_splat_raster_fwd_gpu_bufs rfb = {
                .mean2d = (__bridge void *)b_m2,
                .conic = (__bridge void *)b_cn,
                .rgb = (__bridge void *)b_rgb,
                .opacities = (__bridge void *)b_op,
                .sorted_vals = (__bridge void *)b_sv,
                .tile_ranges = (__bridge void *)b_tr,
                .out_rgb = (__bridge void *)b_out,
                .final_T = (__bridge void *)b_T,
                .n_contrib = (__bridge void *)b_nc,
            };
            CHECK(bm_gpu_splat_raster_fwd_f32(eng_gpu, &rd, &rfb, &gns) ==
                      BM_OK,
                  "gpu raster_fwd");

            float *c_out = (float *)malloc(pix * 12u);
            float *c_T = (float *)malloc(pix * 4u);
            uint32_t *c_nc = (uint32_t *)malloc(pix * 4u);
            bm_splat_raster_fwd_cpu_in crin = {
                (const float *)b_m2.contents, (const float *)b_cn.contents,
                (const float *)b_rgb.contents, sc.opacities, c_sv, c_tr};
            bm_splat_raster_fwd_cpu_out crout = {c_out, c_T, c_nc};
            CHECK(bm_cpu_splat_raster_fwd_f32(&rd, &crin, &crout, 0u) == BM_OK,
                  "cpu raster_fwd");
            CHECK(max_rel_err_f32_f32((const float *)b_out.contents, c_out,
                                      pix * 3u) < 2e-5,
                  "gpu vs cpu raster_fwd rgb: %g",
                  max_rel_err_f32_f32((const float *)b_out.contents, c_out,
                                      pix * 3u));
            CHECK(max_rel_err_f32_f32((const float *)b_T.contents, c_T, pix) <
                      2e-5,
                  "gpu vs cpu raster_fwd T");
            CHECK(memcmp(b_nc.contents, c_nc, pix * 4u) == 0,
                  "gpu vs cpu raster_fwd n_contrib exact");

            // 4. Stage 4 GPU raster_bwd (with NaN-poisoned outputs!) vs pure-double.
            id<MTLBuffer> b_dL = mk_shared(dev, pix * 12u);
            float *dLp = (float *)b_dL.contents;
            uint64_t grng = 0x112B7Dull;
            for (size_t i = 0u; i < pix * 3u; i++) {
                dLp[i] = rng_range(&grng, -1.0, 1.0);
            }
            id<MTLBuffer> b_drgb = mk_shared(dev, (size_t)N * 12u);
            id<MTLBuffer> b_dop = mk_shared(dev, (size_t)N * 4u);
            id<MTLBuffer> b_dm2 = mk_shared(dev, (size_t)N * 8u);
            id<MTLBuffer> b_dcn = mk_shared(dev, (size_t)N * 12u);
            memset(b_drgb.contents, 0xFF, b_drgb.length); // NaN poison!
            memset(b_dop.contents, 0xFF, b_dop.length);
            memset(b_dm2.contents, 0xFF, b_dm2.length);
            memset(b_dcn.contents, 0xFF, b_dcn.length);

            bm_splat_raster_bwd_gpu_bufs rbb_gpu = {
                .mean2d = (__bridge void *)b_m2,
                .conic = (__bridge void *)b_cn,
                .rgb = (__bridge void *)b_rgb,
                .opacities = (__bridge void *)b_op,
                .sorted_vals = (__bridge void *)b_sv,
                .tile_ranges = (__bridge void *)b_tr,
                .final_T = (__bridge void *)b_T,
                .n_contrib = (__bridge void *)b_nc,
                .dL_dout = (__bridge void *)b_dL,
                .d_rgb = (__bridge void *)b_drgb,
                .d_opacity = (__bridge void *)b_dop,
                .d_mean2d = (__bridge void *)b_dm2,
                .d_conic = (__bridge void *)b_dcn,
            };
            CHECK(bm_gpu_splat_raster_bwd_f32(eng_gpu, &rd, &rbb_gpu, &gns) ==
                      BM_OK,
                  "gpu raster_bwd");

            bm_splat_raster_bwd_cpu_in cbwin = {
                (const float *)b_m2.contents, (const float *)b_cn.contents,
                (const float *)b_rgb.contents, sc.opacities, c_sv, c_tr,
                (const float *)b_T.contents, (const uint32_t *)b_nc.contents,
                dLp};
            double *rgr = (double *)malloc((size_t)N * 3u * sizeof(double));
            double *rgo = (double *)malloc((size_t)N * sizeof(double));
            double *rgm = (double *)malloc((size_t)N * 2u * sizeof(double));
            double *rgc = (double *)malloc((size_t)N * 3u * sizeof(double));
            ref_raster_bwd_f64(&rd, &cbwin, rgr, rgo, rgm, rgc);

            CHECK(max_rel_err_f32_f64((const float *)b_drgb.contents, rgr,
                                      N * 3u) < 1e-4,
                  "gpu bwd d_rgb vs f64: %g",
                  max_rel_err_f32_f64((const float *)b_drgb.contents, rgr,
                                      N * 3u));
            CHECK(max_rel_err_f32_f64((const float *)b_dop.contents, rgo, N) <
                      1e-4,
                  "gpu bwd d_op vs f64: %g",
                  max_rel_err_f32_f64((const float *)b_dop.contents, rgo, N));
            CHECK(max_rel_err_f32_f64((const float *)b_dm2.contents, rgm,
                                      N * 2u) < 1e-4,
                  "gpu bwd d_m2 vs f64: %g",
                  max_rel_err_f32_f64((const float *)b_dm2.contents, rgm,
                                      N * 2u));
            CHECK(max_rel_err_f32_f64((const float *)b_dcn.contents, rgc,
                                      N * 3u) < 1e-4,
                  "gpu bwd d_con vs f64: %g",
                  max_rel_err_f32_f64((const float *)b_dcn.contents, rgc,
                                      N * 3u));

            // 5. Single-CB bm_gpu_splat_render_f32 vs staged output + auto-grow.
            id<MTLBuffer> b_e2e = mk_shared(dev, pix * 12u);
            bm_splat_render_desc end_d = {
                N, 3u, 0u, cam, {0.12f, 0.24f, 0.36f}};
            bm_splat_render_gpu_bufs end_b = {
                .means3d = (__bridge void *)b_m3,
                .quats = (__bridge void *)b_q,
                .scales = (__bridge void *)b_sc,
                .opacities = (__bridge void *)b_op,
                .sh_coeffs = (__bridge void *)b_sh,
                .out_rgb = (__bridge void *)b_e2e,
                .final_T = NULL,
                .n_contrib = NULL,
            };
            uint32_t M_e2e = 0u;
            CHECK(bm_gpu_splat_render_f32(eng_gpu, &end_d, &end_b, &M_e2e,
                                          &gns) == BM_OK,
                  "gpu render_f32 single-CB");
            CHECK(M_e2e == M_exp, "gpu render M=%u want=%u", M_e2e, M_exp);
            CHECK(memcmp(b_e2e.contents, b_out.contents, pix * 12u) == 0,
                  "gpu render_f32 bit-exact with staged pipeline");

            end_d.max_isects = M_exp - 1u;
            CHECK(bm_gpu_splat_render_f32(eng_gpu, &end_d, &end_b, &M_e2e,
                                          NULL) == BM_ERR_RANGE,
                  "gpu render_f32 explicit range reject");
            CHECK(M_e2e == M_exp, "gpu render range reports exact M");

            free(rgr); free(rgo); free(rgm); free(rgc);
            free(c_out); free(c_T); free(c_nc);
            free(c_sk); free(c_sv); free(c_tr);
        }

        free(rm2); free(rcn); free(rrgb); free(rdep); free(rrad); free(rbb);
        free(rtt);
        scene_free(&sc);
    }

    // 6. GPU raster_bwd direct Central Finite-Difference verification!
    {
        const uint32_t W = 33u, H = 33u, N = 12u;
        const uint32_t gx = bm_splat_grid_x(W), gy = bm_splat_grid_y(H);
        const uint32_t nt = gx * gy;
        uint32_t M = N * nt;
        id<MTLBuffer> bm2 = mk_shared(dev, N * 8u);
        id<MTLBuffer> bcn = mk_shared(dev, N * 12u);
        id<MTLBuffer> brgb = mk_shared(dev, N * 12u);
        id<MTLBuffer> bop = mk_shared(dev, N * 4u);
        id<MTLBuffer> bsv = mk_shared(dev, M * 4u);
        id<MTLBuffer> btr = mk_shared(dev, nt * 8u);
        float *m2 = (float *)bm2.contents, *cn = (float *)bcn.contents;
        float *rgb = (float *)brgb.contents, *op = (float *)bop.contents;
        uint32_t *sv = (uint32_t *)bsv.contents;
        bm_splat_tile_range *tr = (bm_splat_tile_range *)btr.contents;
        uint64_t rng = 0x11260FDull;
        for (uint32_t i = 0u; i < N; i++) {
            m2[2u * i] = rng_range(&rng, 5.0, 28.0);
            m2[2u * i + 1u] = rng_range(&rng, 5.0, 28.0);
            cn[3u * i] = rng_range(&rng, 0.04, 0.12);
            cn[3u * i + 1u] = rng_range(&rng, -0.02, 0.02);
            cn[3u * i + 2u] = rng_range(&rng, 0.04, 0.12);
            rgb[3u * i] = rng_range(&rng, 0.1, 0.9);
            rgb[3u * i + 1u] = rng_range(&rng, 0.1, 0.9);
            rgb[3u * i + 2u] = rng_range(&rng, 0.1, 0.9);
            op[i] = rng_range(&rng, 0.2, 0.75);
        }
        for (uint32_t t = 0u; t < nt; t++) {
            tr[t] = (bm_splat_tile_range){t * N, (t + 1u) * N};
            for (uint32_t i = 0u; i < N; i++) sv[t * N + i] = i;
        }
        size_t pix = (size_t)W * H;
        id<MTLBuffer> bout = mk_shared(dev, pix * 12u);
        id<MTLBuffer> bT = mk_shared(dev, pix * 4u);
        id<MTLBuffer> bnc = mk_shared(dev, pix * 4u);
        id<MTLBuffer> bdL = mk_shared(dev, pix * 12u);
        float *dL = (float *)bdL.contents;
        for (size_t i = 0u; i < pix * 3u; i++) dL[i] = rng_range(&rng, -1.0, 1.0);
        bm_splat_raster_desc rd = {N, M, W, H, 16u, {0.2f, 0.3f, 0.4f}};
        bm_splat_raster_fwd_gpu_bufs rfb = {
            .mean2d = (__bridge void *)bm2, .conic = (__bridge void *)bcn,
            .rgb = (__bridge void *)brgb, .opacities = (__bridge void *)bop,
            .sorted_vals = (__bridge void *)bsv, .tile_ranges = (__bridge void *)btr,
            .out_rgb = (__bridge void *)bout, .final_T = (__bridge void *)bT,
            .n_contrib = (__bridge void *)bnc,
        };
        CHECK(bm_gpu_splat_raster_fwd_f32(eng_gpu, &rd, &rfb, NULL) == BM_OK,
              "gpu fd fwd");
        id<MTLBuffer> bgr = mk_shared(dev, N * 12u);
        id<MTLBuffer> bgo = mk_shared(dev, N * 4u);
        id<MTLBuffer> bgm = mk_shared(dev, N * 8u);
        id<MTLBuffer> bgc = mk_shared(dev, N * 12u);
        bm_splat_raster_bwd_gpu_bufs rbb_g = {
            .mean2d = (__bridge void *)bm2, .conic = (__bridge void *)bcn,
            .rgb = (__bridge void *)brgb, .opacities = (__bridge void *)bop,
            .sorted_vals = (__bridge void *)bsv, .tile_ranges = (__bridge void *)btr,
            .final_T = (__bridge void *)bT, .n_contrib = (__bridge void *)bnc,
            .dL_dout = (__bridge void *)bdL, .d_rgb = (__bridge void *)bgr,
            .d_opacity = (__bridge void *)bgo, .d_mean2d = (__bridge void *)bgm,
            .d_conic = (__bridge void *)bgc,
        };
        CHECK(bm_gpu_splat_raster_bwd_f32(eng_gpu, &rd, &rbb_g, NULL) == BM_OK,
              "gpu fd bwd");

        double dm2[24], dcn[36], drgb[36], dop[12];
        for (uint32_t i = 0u; i < N * 2u; i++) dm2[i] = m2[i];
        for (uint32_t i = 0u; i < N * 3u; i++) { dcn[i] = cn[i]; drgb[i] = rgb[i]; }
        for (uint32_t i = 0u; i < N; i++) dop[i] = op[i];
        double *tmp = (double *)malloc(pix * 3u * sizeof(double));
        const double h = 1e-6;
        const float *gr = (const float *)bgr.contents;
        const float *go = (const float *)bgo.contents;
        const float *gm = (const float *)bgm.contents;
        const float *gc = (const float *)bgc.contents;
        for (uint32_t i = 0u; i < N; i++) {
            for (int c = 0; c < 3; c++) {
                double o0 = drgb[3u * i + c];
                drgb[3u * i + c] = o0 + h;
                double lp = eval_loss_f64(&rd, dm2, dcn, drgb, dop, sv, tr, dL, tmp);
                drgb[3u * i + c] = o0 - h;
                double lm = eval_loss_f64(&rd, dm2, dcn, drgb, dop, sv, tr, dL, tmp);
                drgb[3u * i + c] = o0;
                double fd = (lp - lm) / (2.0 * h);
                CHECK(fabs((double)gr[3u * i + c] - fd) / fmax(1.0, fabs(fd)) < 3e-4,
                      "gpu FD d_rgb[%u,%d]", i, c);
            }
            {
                double o0 = dop[i];
                dop[i] = o0 + h;
                double lp = eval_loss_f64(&rd, dm2, dcn, drgb, dop, sv, tr, dL, tmp);
                dop[i] = o0 - h;
                double lm = eval_loss_f64(&rd, dm2, dcn, drgb, dop, sv, tr, dL, tmp);
                dop[i] = o0;
                double fd = (lp - lm) / (2.0 * h);
                CHECK(fabs((double)go[i] - fd) / fmax(1.0, fabs(fd)) < 3e-4,
                      "gpu FD d_op[%u]", i);
            }
            for (int c = 0; c < 2; c++) {
                double o0 = dm2[2u * i + c];
                dm2[2u * i + c] = o0 + h;
                double lp = eval_loss_f64(&rd, dm2, dcn, drgb, dop, sv, tr, dL, tmp);
                dm2[2u * i + c] = o0 - h;
                double lm = eval_loss_f64(&rd, dm2, dcn, drgb, dop, sv, tr, dL, tmp);
                dm2[2u * i + c] = o0;
                double fd = (lp - lm) / (2.0 * h);
                CHECK(fabs((double)gm[2u * i + c] - fd) / fmax(1.0, fabs(fd)) < 5e-4,
                      "gpu FD d_m2[%u,%d]", i, c);
            }
            for (int c = 0; c < 3; c++) {
                double o0 = dcn[3u * i + c];
                dcn[3u * i + c] = o0 + h;
                double lp = eval_loss_f64(&rd, dm2, dcn, drgb, dop, sv, tr, dL, tmp);
                dcn[3u * i + c] = o0 - h;
                double lm = eval_loss_f64(&rd, dm2, dcn, drgb, dop, sv, tr, dL, tmp);
                dcn[3u * i + c] = o0;
                double fd = (lp - lm) / (2.0 * h);
                CHECK(fabs((double)gc[3u * i + c] - fd) / fmax(1.0, fabs(fd)) < 5e-4,
                      "gpu FD d_con[%u,%d]", i, c);
            }
        }
        free(tmp);
    }

    // 7. GPU extreme off-frustum Gaussians (visible depth, |u| > INT_MAX & +/-Inf).
    {
        bm_splat_camera id_cam = make_test_camera(137u, 91u, 0);
        const uint32_t N = 7u;
        float m3[7 * 3] = {
            1e12f,  0.0f,   -2.0f,
            -1e12f, 0.0f,   -2.0f,
            0.0f,   1e12f,  -2.0f,
            1e35f,  0.0f,   -2.0f,
            -1e35f, 0.0f,   -2.0f,
            0.0f,   0.0f,   -2.0f,
            0.2f,   -0.1f,  -1.5f,
        };
        float q[7 * 4], sc3[7 * 3], op[7], sh[7 * 3];
        for (uint32_t i = 0u; i < N; i++) {
            q[4u * i + 0u] = 1.0f; q[4u * i + 1u] = 0.0f;
            q[4u * i + 2u] = 0.0f; q[4u * i + 3u] = 0.0f;
            sc3[3u * i + 0u] = 0.05f; sc3[3u * i + 1u] = 0.05f;
            sc3[3u * i + 2u] = 0.05f;
            op[i] = 0.8f;
            sh[3u * i + 0u] = 0.5f; sh[3u * i + 1u] = 0.5f;
            sh[3u * i + 2u] = 0.5f;
        }
        id<MTLBuffer> bm3 = mk_shared(dev, sizeof m3);
        id<MTLBuffer> bq = mk_shared(dev, sizeof q);
        id<MTLBuffer> bsc = mk_shared(dev, sizeof sc3);
        id<MTLBuffer> bop = mk_shared(dev, sizeof op);
        id<MTLBuffer> bsh = mk_shared(dev, sizeof sh);
        memcpy(bm3.contents, m3, sizeof m3);
        memcpy(bq.contents, q, sizeof q);
        memcpy(bsc.contents, sc3, sizeof sc3);
        memcpy(bop.contents, op, sizeof op);
        memcpy(bsh.contents, sh, sizeof sh);
        id<MTLBuffer> bm2 = mk_shared(dev, N * 8u);
        id<MTLBuffer> bcn = mk_shared(dev, N * 12u);
        id<MTLBuffer> brgb = mk_shared(dev, N * 12u);
        id<MTLBuffer> bdep = mk_shared(dev, N * 4u);
        id<MTLBuffer> brad = mk_shared(dev, N * 4u);
        id<MTLBuffer> bbb = mk_shared(dev, N * 16u);
        id<MTLBuffer> btt = mk_shared(dev, N * 4u);
        bm_splat_project_desc desc = {N, 0u, id_cam};
        bm_splat_project_gpu_bufs pb = {
            .means3d = (__bridge void *)bm3, .quats = (__bridge void *)bq,
            .scales = (__bridge void *)bsc, .opacities = (__bridge void *)bop,
            .sh_coeffs = (__bridge void *)bsh, .mean2d = (__bridge void *)bm2,
            .conic = (__bridge void *)bcn, .rgb = (__bridge void *)brgb,
            .depths = (__bridge void *)bdep, .radii = (__bridge void *)brad,
            .tile_bboxes = (__bridge void *)bbb,
            .tiles_touched = (__bridge void *)btt,
        };
        CHECK(bm_gpu_splat_project_f32(eng_gpu, &desc, &pb, NULL) == BM_OK,
              "gpu extreme off-frustum project");
        const uint32_t *gtt = (const uint32_t *)btt.contents;
        const uint32_t *grad = (const uint32_t *)brad.contents;
        for (uint32_t i = 0u; i < 5u; i++) {
            CHECK(gtt[i] == 0u && grad[i] == 0u,
                  "gpu extreme off-frustum [%u] culled", i);
        }
        for (uint32_t i = 5u; i < N; i++) {
            CHECK(gtt[i] > 0u && grad[i] > 0u,
                  "gpu extreme in-frustum [%u] visible", i);
        }
    }

    bm_gpu_splat_free(eng_gpu);
    bm_gpu_splat_free(eng_cpu);
    bm_gpu_splat_free(eng_auto);
}

static void test_gpu_hetero_extreme_splits(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_splat *eng_h = NULL;
    bm_gpu_splat *eng_g = NULL;
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_HETERO, &eng_h, msg, sizeof msg) ==
              BM_OK,
          "create hetero: %s", msg);
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_GPU, &eng_g, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);

    // Test two distinct odd/prime shapes on the SAME hetero handle to exercise
    // 128B aligned max_g clamps AND shape-key-aware cal_wait transitions!
    const uint32_t shapes[2][3] = {{1009u, 137u, 91u}, {4099u, 257u, 193u}};
    const float splits[3] = {0.01f, 0.99f, 0.0f};

    for (int sh = 0; sh < 2; sh++) {
        uint32_t N = shapes[sh][0], W = shapes[sh][1], H = shapes[sh][2];
        test_scene sc;
        scene_init(&sc, N, 3u, 0x1124E70ull + (uint64_t)sh, 1);
        bm_splat_camera cam = make_test_camera(W, H, 1);
        bm_splat_project_desc pd = {N, 3u, cam};

        id<MTLBuffer> bm3 = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> bq = mk_shared(dev, (size_t)N * 16u);
        id<MTLBuffer> bsc = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> bop = mk_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> bsh = mk_shared(dev, (size_t)N * 16u * 12u);
        memcpy(bm3.contents, sc.means3d, (size_t)N * 12u);
        memcpy(bq.contents, sc.quats, (size_t)N * 16u);
        memcpy(bsc.contents, sc.scales, (size_t)N * 12u);
        memcpy(bop.contents, sc.opacities, (size_t)N * 4u);
        memcpy(bsh.contents, sc.sh_coeffs, (size_t)N * 16u * 12u);

        id<MTLBuffer> gm2 = mk_shared(dev, (size_t)N * 8u);
        id<MTLBuffer> gcn = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> grgb = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> gdep = mk_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> grad = mk_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> gbb = mk_shared(dev, (size_t)N * 16u);
        id<MTLBuffer> gtt = mk_shared(dev, (size_t)N * 4u);
        bm_splat_project_gpu_bufs gpb = {
            .means3d = (__bridge void *)bm3, .quats = (__bridge void *)bq,
            .scales = (__bridge void *)bsc, .opacities = (__bridge void *)bop,
            .sh_coeffs = (__bridge void *)bsh, .mean2d = (__bridge void *)gm2,
            .conic = (__bridge void *)gcn, .rgb = (__bridge void *)grgb,
            .depths = (__bridge void *)gdep, .radii = (__bridge void *)grad,
            .tile_bboxes = (__bridge void *)gbb,
            .tiles_touched = (__bridge void *)gtt,
        };
        CHECK(bm_gpu_splat_project_f32(eng_g, &pd, &gpb, NULL) == BM_OK,
              "ref gpu proj");

        uint32_t M = 0u;
        const uint32_t *ttp = (const uint32_t *)gtt.contents;
        for (uint32_t i = 0u; i < N; i++) M += ttp[i];
        uint32_t nt = bm_splat_num_tiles(W, H);
        id<MTLBuffer> bsv = mk_shared(dev, (size_t)M * 4u);
        id<MTLBuffer> btr = mk_shared(dev, (size_t)nt * 8u);
        bm_splat_bin_sort_desc bd = {N, W, H, 16u, M};
        bm_splat_bin_sort_gpu_bufs bbu = {
            .depths = (__bridge void *)gdep, .tile_bboxes = (__bridge void *)gbb,
            .tiles_touched = (__bridge void *)gtt, .sorted_vals = (__bridge void *)bsv,
            .tile_ranges = (__bridge void *)btr,
        };
        CHECK(bm_gpu_splat_bin_sort(eng_g, &bd, &bbu, NULL, NULL) == BM_OK,
              "ref gpu bin");

        size_t pix = (size_t)W * H;
        id<MTLBuffer> go_rgb = mk_shared(dev, pix * 12u);
        id<MTLBuffer> go_T = mk_shared(dev, pix * 4u);
        id<MTLBuffer> go_nc = mk_shared(dev, pix * 4u);
        id<MTLBuffer> bdL = mk_shared(dev, pix * 12u);
        uint64_t rng = 0x55AA112ull;
        float *dLp = (float *)bdL.contents;
        for (size_t i = 0u; i < pix * 3u; i++) dLp[i] = rng_range(&rng, -1.0, 1.0);
        bm_splat_raster_desc rd = {N, M, W, H, 16u, {0.1f, 0.2f, 0.3f}};
        bm_splat_raster_fwd_gpu_bufs grfb = {
            .mean2d = (__bridge void *)gm2, .conic = (__bridge void *)gcn,
            .rgb = (__bridge void *)grgb, .opacities = (__bridge void *)bop,
            .sorted_vals = (__bridge void *)bsv, .tile_ranges = (__bridge void *)btr,
            .out_rgb = (__bridge void *)go_rgb, .final_T = (__bridge void *)go_T,
            .n_contrib = (__bridge void *)go_nc,
        };
        CHECK(bm_gpu_splat_raster_fwd_f32(eng_g, &rd, &grfb, NULL) == BM_OK,
              "ref gpu fwd");

        id<MTLBuffer> gdr = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> gdo = mk_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> gdm = mk_shared(dev, (size_t)N * 8u);
        id<MTLBuffer> gdc = mk_shared(dev, (size_t)N * 12u);
        bm_splat_raster_bwd_gpu_bufs grbb = {
            .mean2d = (__bridge void *)gm2, .conic = (__bridge void *)gcn,
            .rgb = (__bridge void *)grgb, .opacities = (__bridge void *)bop,
            .sorted_vals = (__bridge void *)bsv, .tile_ranges = (__bridge void *)btr,
            .final_T = (__bridge void *)go_T, .n_contrib = (__bridge void *)go_nc,
            .dL_dout = (__bridge void *)bdL, .d_rgb = (__bridge void *)gdr,
            .d_opacity = (__bridge void *)gdo, .d_mean2d = (__bridge void *)gdm,
            .d_conic = (__bridge void *)gdc,
        };
        CHECK(bm_gpu_splat_raster_bwd_f32(eng_g, &rd, &grbb, NULL) == BM_OK,
              "ref gpu bwd");

        // Hetero buffers
        id<MTLBuffer> hm2 = mk_shared(dev, (size_t)N * 8u);
        id<MTLBuffer> hcn = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> hrgb = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> hdep = mk_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> hrad = mk_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> hbb = mk_shared(dev, (size_t)N * 16u);
        id<MTLBuffer> htt = mk_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> ho_rgb = mk_shared(dev, pix * 12u);
        id<MTLBuffer> ho_T = mk_shared(dev, pix * 4u);
        id<MTLBuffer> ho_nc = mk_shared(dev, pix * 4u);
        id<MTLBuffer> hdr = mk_shared(dev, (size_t)N * 12u);
        id<MTLBuffer> hdo = mk_shared(dev, (size_t)N * 4u);
        id<MTLBuffer> hdm = mk_shared(dev, (size_t)N * 8u);
        id<MTLBuffer> hdc = mk_shared(dev, (size_t)N * 12u);

        for (int sp = 0; sp < 3; sp++) {
            CHECK(bm_gpu_splat_set_split(eng_h, splits[sp]) == BM_OK,
                  "set_split %g", splits[sp]);
            int reps = (splits[sp] == 0.0f) ? 6 : 1;
            for (int r = 0; r < reps; r++) {
                bm_splat_project_gpu_bufs hpb = {
                    .means3d = (__bridge void *)bm3, .quats = (__bridge void *)bq,
                    .scales = (__bridge void *)bsc, .opacities = (__bridge void *)bop,
                    .sh_coeffs = (__bridge void *)bsh, .mean2d = (__bridge void *)hm2,
                    .conic = (__bridge void *)hcn, .rgb = (__bridge void *)hrgb,
                    .depths = (__bridge void *)hdep, .radii = (__bridge void *)hrad,
                    .tile_bboxes = (__bridge void *)hbb,
                    .tiles_touched = (__bridge void *)htt,
                };
                CHECK(bm_gpu_splat_project_f32(eng_h, &pd, &hpb, NULL) == BM_OK,
                      "hetero proj sh=%d sp=%d", sh, sp);
                bm_splat_raster_fwd_gpu_bufs hrfb = grfb;
                hrfb.out_rgb = (__bridge void *)ho_rgb;
                hrfb.final_T = (__bridge void *)ho_T;
                hrfb.n_contrib = (__bridge void *)ho_nc;
                CHECK(bm_gpu_splat_raster_fwd_f32(eng_h, &rd, &hrfb, NULL) ==
                          BM_OK,
                      "hetero fwd sh=%d sp=%d", sh, sp);
                bm_splat_raster_bwd_gpu_bufs hrbb = grbb;
                hrbb.d_rgb = (__bridge void *)hdr;
                hrbb.d_opacity = (__bridge void *)hdo;
                hrbb.d_mean2d = (__bridge void *)hdm;
                hrbb.d_conic = (__bridge void *)hdc;
                CHECK(bm_gpu_splat_raster_bwd_f32(eng_h, &rd, &hrbb, NULL) ==
                          BM_OK,
                      "hetero bwd sh=%d sp=%d", sh, sp);
            }
            CHECK(max_rel_err_f32_f32((const float *)hm2.contents,
                                      (const float *)gm2.contents, N * 2u) <
                      1e-5,
                  "hetero proj m2 sh=%d sp=%d", sh, sp);
            CHECK(max_rel_err_f32_f32((const float *)hrgb.contents,
                                      (const float *)grgb.contents, N * 3u) < 1e-5,
                  "hetero proj rgb sh=%d sp=%d", sh, sp);
            CHECK(memcmp(htt.contents, gtt.contents, (size_t)N * 4u) == 0,
                  "hetero proj tt exact sh=%d sp=%d", sh, sp);
            CHECK(max_rel_err_f32_f32((const float *)ho_rgb.contents,
                                      (const float *)go_rgb.contents,
                                      pix * 3u) < 2e-5,
                  "hetero fwd rgb sh=%d sp=%d", sh, sp);
            CHECK(memcmp(ho_nc.contents, go_nc.contents, pix * 4u) == 0,
                  "hetero fwd nc exact sh=%d sp=%d", sh, sp);
            CHECK(max_rel_err_f32_f32((const float *)hdr.contents,
                                      (const float *)gdr.contents, N * 3u) < 1e-4,
                  "hetero bwd d_rgb sh=%d sp=%d", sh, sp);
            CHECK(max_rel_err_f32_f32((const float *)hdo.contents,
                                      (const float *)gdo.contents, N) < 1e-4,
                  "hetero bwd d_op sh=%d sp=%d", sh, sp);
            CHECK(max_rel_err_f32_f32((const float *)hdm.contents,
                                      (const float *)gdm.contents, N * 2u) < 1e-4,
                  "hetero bwd d_m2 sh=%d sp=%d", sh, sp);
            double hc_err = max_rel_err_f32_f32((const float *)hdc.contents,
                                                (const float *)gdc.contents,
                                                N * 3u);
            CHECK(hc_err < 5e-4, "hetero bwd d_con sh=%d sp=%d err=%g", sh, sp,
                  hc_err);
        }
        scene_free(&sc);
    }

    bm_gpu_splat_free(eng_h);
    bm_gpu_splat_free(eng_g);
}

static void test_gpu_encode_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_splat *eng = NULL;
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_GPU, &eng, msg, sizeof msg) == BM_OK,
          "create gpu for encode: %s", msg);

    const uint32_t N = 513u, W = 97u, H = 71u;
    const uint32_t nt = bm_splat_num_tiles(W, H);
    const size_t pix = (size_t)W * H;
    const uint32_t max_isects = N * 16u;
    test_scene sc;
    scene_init(&sc, N, 3u, 0x112CA4Aull, 1);
    bm_splat_camera cam = make_test_camera(W, H, 1);

    // Non-zero aligned offsets + 0xA5 guard bytes right at off + documented_bytes!
    const size_t off4 = 68u, off8 = 72u, tail = 64u;
    id<MTLBuffer> bm3 = mk_shared(dev, off4 + (size_t)N * 12u + tail);
    id<MTLBuffer> bq = mk_shared(dev, off4 + (size_t)N * 16u + tail);
    id<MTLBuffer> bsc = mk_shared(dev, off4 + (size_t)N * 12u + tail);
    id<MTLBuffer> bop = mk_shared(dev, off4 + (size_t)N * 4u + tail);
    id<MTLBuffer> bsh = mk_shared(dev, off4 + (size_t)N * 16u * 12u + tail);
    id<MTLBuffer> bdL = mk_shared(dev, off4 + pix * 12u + tail);
    memcpy((uint8_t *)bm3.contents + off4, sc.means3d, (size_t)N * 12u);
    memcpy((uint8_t *)bq.contents + off4, sc.quats, (size_t)N * 16u);
    memcpy((uint8_t *)bsc.contents + off4, sc.scales, (size_t)N * 12u);
    memcpy((uint8_t *)bop.contents + off4, sc.opacities, (size_t)N * 4u);
    memcpy((uint8_t *)bsh.contents + off4, sc.sh_coeffs, (size_t)N * 16u * 12u);
    float *dLp = (float *)((uint8_t *)bdL.contents + off4);
    for (size_t i = 0u; i < pix * 3u; i++) dLp[i] = 0.25f;

    // All 18 public output buffers wrapped with 0xA5 canaries!
    id<MTLBuffer> bm2 = mk_canary_buf(dev, off4, (size_t)N * 8u, tail);
    id<MTLBuffer> bcn = mk_canary_buf(dev, off4, (size_t)N * 12u, tail);
    id<MTLBuffer> brgb = mk_canary_buf(dev, off4, (size_t)N * 12u, tail);
    id<MTLBuffer> bdep = mk_canary_buf(dev, off4, (size_t)N * 4u, tail);
    id<MTLBuffer> brad = mk_canary_buf(dev, off4, (size_t)N * 4u, tail);
    id<MTLBuffer> bbb = mk_canary_buf(dev, off4, (size_t)N * 16u, tail);
    id<MTLBuffer> btt = mk_canary_buf(dev, off4, (size_t)N * 4u, tail);
    id<MTLBuffer> bsk = mk_canary_buf(dev, off8, (size_t)max_isects * 8u, tail);
    id<MTLBuffer> bsv = mk_canary_buf(dev, off4, (size_t)max_isects * 4u, tail);
    id<MTLBuffer> btr = mk_canary_buf(dev, off4, (size_t)nt * 8u, tail);
    id<MTLBuffer> bic = mk_canary_buf(dev, off4, 4u, tail);
    id<MTLBuffer> bout = mk_canary_buf(dev, off4, pix * 12u, tail);
    id<MTLBuffer> bT = mk_canary_buf(dev, off4, pix * 4u, tail);
    id<MTLBuffer> bnc = mk_canary_buf(dev, off4, pix * 4u, tail);
    id<MTLBuffer> bdr = mk_canary_buf(dev, off4, (size_t)N * 12u, tail);
    id<MTLBuffer> bdo = mk_canary_buf(dev, off4, (size_t)N * 4u, tail);
    id<MTLBuffer> bdm = mk_canary_buf(dev, off4, (size_t)N * 8u, tail);
    id<MTLBuffer> bdc = mk_canary_buf(dev, off4, (size_t)N * 12u, tail);

    bm_splat_project_desc pd = {N, 3u, cam};
    bm_splat_bin_sort_desc bd = {N, W, H, 16u, max_isects};
    bm_splat_raster_desc rd = {N, max_isects, W, H, 16u, {0.05f, 0.1f, 0.15f}};

    bm_splat_project_gpu_bufs pb = {
        (__bridge void *)bm3, off4, (__bridge void *)bq, off4,
        (__bridge void *)bsc, off4, (__bridge void *)bop, off4,
        (__bridge void *)bsh, off4, (__bridge void *)bm2, off4,
        (__bridge void *)bcn, off4, (__bridge void *)brgb, off4,
        (__bridge void *)bdep, off4, (__bridge void *)brad, off4,
        (__bridge void *)bbb, off4, (__bridge void *)btt, off4,
    };
    bm_splat_bin_sort_gpu_bufs bbu = {
        (__bridge void *)bdep, off4, (__bridge void *)bbb, off4,
        (__bridge void *)btt, off4, (__bridge void *)bsk, off8,
        (__bridge void *)bsv, off4, (__bridge void *)btr, off4,
        (__bridge void *)bic, off4,
    };
    bm_splat_raster_fwd_gpu_bufs rfb = {
        (__bridge void *)bm2, off4, (__bridge void *)bcn, off4,
        (__bridge void *)brgb, off4, (__bridge void *)bop, off4,
        (__bridge void *)bsv, off4, (__bridge void *)btr, off4,
        (__bridge void *)bout, off4, (__bridge void *)bT, off4,
        (__bridge void *)bnc, off4,
    };
    bm_splat_raster_bwd_gpu_bufs rbb = {
        (__bridge void *)bm2, off4, (__bridge void *)bcn, off4,
        (__bridge void *)brgb, off4, (__bridge void *)bop, off4,
        (__bridge void *)bsv, off4, (__bridge void *)btr, off4,
        (__bridge void *)bT, off4, (__bridge void *)bnc, off4,
        (__bridge void *)bdL, off4, (__bridge void *)bdr, off4,
        (__bridge void *)bdo, off4, (__bridge void *)bdm, off4,
        (__bridge void *)bdc, off4,
    };

    // Chain ALL 4 _encode stages into ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_splat_project_f32_encode(eng, (__bridge void *)cb, &pd, &pb) ==
              BM_OK,
          "encode project");
    CHECK(bm_gpu_splat_bin_sort_encode(eng, (__bridge void *)cb, &bd, &bbu) ==
              BM_OK,
          "encode bin_sort");
    CHECK(bm_gpu_splat_raster_fwd_f32_encode(eng, (__bridge void *)cb, &rd,
                                             &rfb) == BM_OK,
          "encode raster_fwd");
    CHECK(bm_gpu_splat_raster_bwd_f32_encode(eng, (__bridge void *)cb, &rd,
                                             &rbb) == BM_OK,
          "encode raster_bwd");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained CB completed");

    uint32_t M = *(const uint32_t *)((const uint8_t *)bic.contents + off4);
    CHECK(M > 0u && M <= max_isects, "chained M=%u <= %u", M, max_isects);

    // Check EVERY SINGLE 0xA5 guard canary right at off + documented_bytes!
    check_canary_buf(bm2, off4, (size_t)N * 8u, tail, "mean2d");
    check_canary_buf(bcn, off4, (size_t)N * 12u, tail, "conic");
    check_canary_buf(brgb, off4, (size_t)N * 12u, tail, "rgb");
    check_canary_buf(bdep, off4, (size_t)N * 4u, tail, "depths");
    check_canary_buf(brad, off4, (size_t)N * 4u, tail, "radii");
    check_canary_buf(bbb, off4, (size_t)N * 16u, tail, "tile_bboxes");
    check_canary_buf(btt, off4, (size_t)N * 4u, tail, "tiles_touched");
    check_canary_buf(bsk, off8, (size_t)M * 8u,
                     (size_t)(max_isects - M) * 8u + tail, "sorted_keys");
    check_canary_buf(bsv, off4, (size_t)M * 4u,
                     (size_t)(max_isects - M) * 4u + tail, "sorted_vals");
    check_canary_buf(btr, off4, (size_t)nt * 8u, tail, "tile_ranges");
    check_canary_buf(bic, off4, 4u, tail, "isect_count");
    check_canary_buf(bout, off4, pix * 12u, tail, "out_rgb");
    check_canary_buf(bT, off4, pix * 4u, tail, "final_T");
    check_canary_buf(bnc, off4, pix * 4u, tail, "n_contrib");
    check_canary_buf(bdr, off4, (size_t)N * 12u, tail, "d_rgb");
    check_canary_buf(bdo, off4, (size_t)N * 4u, tail, "d_opacity");
    check_canary_buf(bdm, off4, (size_t)N * 8u, tail, "d_mean2d");
    check_canary_buf(bdc, off4, (size_t)N * 12u, tail, "d_conic");

    // Cross-check chained result against CPU end-to-end.
    float *c_out = (float *)malloc(pix * 12u);
    bm_splat_render_desc end_d = {N, 3u, 0u, cam, {0.05f, 0.1f, 0.15f}};
    bm_splat_project_cpu_in cpin = {sc.means3d, sc.quats, sc.scales,
                                    sc.opacities, sc.sh_coeffs};
    bm_splat_raster_fwd_cpu_out cfout = {c_out, NULL, NULL};
    uint32_t cM = 0u;
    CHECK(bm_cpu_splat_render_f32(&end_d, &cpin, &cfout, &cM, 0u) == BM_OK,
          "cpu e2e ref");
    CHECK(cM == M, "chained M == cpu M");
    CHECK(max_rel_err_f32_f32((const float *)((const uint8_t *)bout.contents +
                                              off4),
                              c_out, pix * 3u) < 2e-5,
          "chained single-CB RGB vs cpu");

    // Also test bin_sort_encode capacity overflow safety (M > max_isects):
    // must write exact M to isect_count, zero tile_ranges, and never touch sv!
    {
        uint32_t small_cap = M / 2u;
        id<MTLBuffer> s_sv = mk_canary_buf(dev, off4, (size_t)small_cap * 4u, tail);
        id<MTLBuffer> s_tr = mk_canary_buf(dev, off4, (size_t)nt * 8u, tail);
        id<MTLBuffer> s_ic = mk_canary_buf(dev, off4, 4u, tail);
        bm_splat_bin_sort_desc sbd = {N, W, H, 16u, small_cap};
        bm_splat_bin_sort_gpu_bufs sbb = bbu;
        sbb.sorted_keys = NULL;
        sbb.sorted_keys_off = 0u;
        sbb.sorted_vals = (__bridge void *)s_sv;
        sbb.tile_ranges = (__bridge void *)s_tr;
        sbb.isect_count = (__bridge void *)s_ic;
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        CHECK(bm_gpu_splat_bin_sort_encode(eng, (__bridge void *)cb2, &sbd,
                                           &sbb) == BM_OK,
              "overflow bin_sort_encode");
        [cb2 commit];
        [cb2 waitUntilCompleted];
        CHECK(cb2.status == MTLCommandBufferStatusCompleted, "cb2 completed");
        uint32_t gotM = *(const uint32_t *)((const uint8_t *)s_ic.contents + off4);
        CHECK(gotM == M, "overflow encode exact M=%u want=%u", gotM, M);
        check_canary_buf(s_sv, off4, 0u, (size_t)small_cap * 4u + tail,
                         "overflow sorted_vals untouched");
        check_canary_buf(s_tr, off4, (size_t)nt * 8u, tail, "overflow tr");
        check_canary_buf(s_ic, off4, 4u, tail, "overflow ic");
    }

    free(c_out);
    scene_free(&sc);
    bm_gpu_splat_free(eng);
}

static void test_gpu_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_splat *e_cpu = NULL, *e_het = NULL, *e_gpu = NULL, *e_auto = NULL;
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_CPU, &e_cpu, msg, sizeof msg) == BM_OK,
          "priv cpu");
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_HETERO, &e_het, msg, sizeof msg) == BM_OK,
          "priv het");
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_GPU, &e_gpu, msg, sizeof msg) == BM_OK,
          "priv gpu");
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_AUTO, &e_auto, msg, sizeof msg) == BM_OK,
          "priv auto");

    const uint32_t N = 128u, W = 64u, H = 64u;
    const uint32_t nt = bm_splat_num_tiles(W, H);
    const size_t pix = (size_t)W * H;
    const uint32_t max_i = N * nt;
    test_scene sc;
    scene_init(&sc, N, 3u, 0x1129817ull, 0);
    bm_splat_camera cam = make_test_camera(W, H, 0);

    // Allocate shared + matching private buffers for EVERY slot.
    size_t sz[19] = {
        N * 12u, N * 16u, N * 12u, N * 4u, N * 16u * 12u, // 0..4: proj inputs
        N * 8u,  N * 12u, N * 12u, N * 4u, N * 4u, N * 16u, N * 4u, // 5..11: proj outs
        max_i * 8u, max_i * 4u, nt * 8u, 4u, // 12..15: bin outs
        pix * 12u, pix * 4u, pix * 4u,       // 16..18: raster fwd outs
    };
    id<MTLBuffer> sh[19], pr[19];
    for (int i = 0; i < 19; i++) {
        sh[i] = mk_shared(dev, sz[i]);
        pr[i] = mk_private(dev, sz[i]);
    }
    memcpy(sh[0].contents, sc.means3d, sz[0]);
    memcpy(sh[1].contents, sc.quats, sz[1]);
    memcpy(sh[2].contents, sc.scales, sz[2]);
    memcpy(sh[3].contents, sc.opacities, sz[3]);
    memcpy(sh[4].contents, sc.sh_coeffs, sz[4]);

    id<MTLBuffer> sh_dL = mk_shared(dev, pix * 12u), pr_dL = mk_private(dev, pix * 12u);
    id<MTLBuffer> sh_dr = mk_shared(dev, N * 12u), pr_dr = mk_private(dev, N * 12u);
    id<MTLBuffer> sh_do = mk_shared(dev, N * 4u),  pr_do = mk_private(dev, N * 4u);
    id<MTLBuffer> sh_dm = mk_shared(dev, N * 8u),  pr_dm = mk_private(dev, N * 8u);
    id<MTLBuffer> sh_dc = mk_shared(dev, N * 12u), pr_dc = mk_private(dev, N * 12u);
    for (size_t i = 0u; i < pix * 3u; i++) ((float *)sh_dL.contents)[i] = 0.5f;

    // Upload inputs into private buffers via blit.
    id<MTLCommandBuffer> ucb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [ucb blitCommandEncoder];
    for (int i = 0; i < 5; i++) {
        [bl copyFromBuffer:sh[i] sourceOffset:0 toBuffer:pr[i] destinationOffset:0 size:sz[i]];
    }
    [bl copyFromBuffer:sh_dL sourceOffset:0 toBuffer:pr_dL destinationOffset:0 size:pix * 12u];
    [bl endEncoding];
    [ucb commit];
    [ucb waitUntilCompleted];

    // 1. Project: every single one of 12 slots private -> CPU & HETERO reject!
    bm_splat_project_desc pd = {N, 3u, cam};
    for (int slot = 0; slot < 12; slot++) {
        bm_splat_project_gpu_bufs pb = {
            .means3d = (__bridge void *)(slot == 0 ? pr[0] : sh[0]),
            .quats = (__bridge void *)(slot == 1 ? pr[1] : sh[1]),
            .scales = (__bridge void *)(slot == 2 ? pr[2] : sh[2]),
            .opacities = (__bridge void *)(slot == 3 ? pr[3] : sh[3]),
            .sh_coeffs = (__bridge void *)(slot == 4 ? pr[4] : sh[4]),
            .mean2d = (__bridge void *)(slot == 5 ? pr[5] : sh[5]),
            .conic = (__bridge void *)(slot == 6 ? pr[6] : sh[6]),
            .rgb = (__bridge void *)(slot == 7 ? pr[7] : sh[7]),
            .depths = (__bridge void *)(slot == 8 ? pr[8] : sh[8]),
            .radii = (__bridge void *)(slot == 9 ? pr[9] : sh[9]),
            .tile_bboxes = (__bridge void *)(slot == 10 ? pr[10] : sh[10]),
            .tiles_touched = (__bridge void *)(slot == 11 ? pr[11] : sh[11]),
        };
        CHECK(bm_gpu_splat_project_f32(e_cpu, &pd, &pb, NULL) == BM_ERR_ARG,
              "proj cpu priv slot %d", slot);
        CHECK(bm_gpu_splat_project_f32(e_het, &pd, &pb, NULL) == BM_ERR_ARG,
              "proj het priv slot %d", slot);
    }

    // All-private project succeeds on GPU and AUTO.
    bm_splat_project_gpu_bufs pb_pr = {
        .means3d = (__bridge void *)pr[0], .quats = (__bridge void *)pr[1],
        .scales = (__bridge void *)pr[2], .opacities = (__bridge void *)pr[3],
        .sh_coeffs = (__bridge void *)pr[4], .mean2d = (__bridge void *)pr[5],
        .conic = (__bridge void *)pr[6], .rgb = (__bridge void *)pr[7],
        .depths = (__bridge void *)pr[8], .radii = (__bridge void *)pr[9],
        .tile_bboxes = (__bridge void *)pr[10],
        .tiles_touched = (__bridge void *)pr[11],
    };
    CHECK(bm_gpu_splat_project_f32(e_gpu, &pd, &pb_pr, NULL) == BM_OK,
          "proj all-private gpu");
    CHECK(bm_gpu_splat_project_f32(e_auto, &pd, &pb_pr, NULL) == BM_OK,
          "proj all-private auto");

    // 2. Bin-sort: every single one of 7 slots private -> CPU & HETERO reject!
    bm_splat_bin_sort_desc bd = {N, W, H, 16u, max_i};
    for (int slot = 0; slot < 7; slot++) {
        bm_splat_bin_sort_gpu_bufs bb = {
            .depths = (__bridge void *)(slot == 0 ? pr[8] : sh[8]),
            .tile_bboxes = (__bridge void *)(slot == 1 ? pr[10] : sh[10]),
            .tiles_touched = (__bridge void *)(slot == 2 ? pr[11] : sh[11]),
            .sorted_keys = (__bridge void *)(slot == 3 ? pr[12] : sh[12]),
            .sorted_vals = (__bridge void *)(slot == 4 ? pr[13] : sh[13]),
            .tile_ranges = (__bridge void *)(slot == 5 ? pr[14] : sh[14]),
            .isect_count = (__bridge void *)(slot == 6 ? pr[15] : sh[15]),
        };
        CHECK(bm_gpu_splat_bin_sort(e_cpu, &bd, &bb, NULL, NULL) == BM_ERR_ARG,
              "bin cpu priv slot %d", slot);
        CHECK(bm_gpu_splat_bin_sort(e_het, &bd, &bb, NULL, NULL) == BM_ERR_ARG,
              "bin het priv slot %d", slot);
    }
    bm_splat_bin_sort_gpu_bufs bb_pr = {
        .depths = (__bridge void *)pr[8], .tile_bboxes = (__bridge void *)pr[10],
        .tiles_touched = (__bridge void *)pr[11],
        .sorted_keys = (__bridge void *)pr[12],
        .sorted_vals = (__bridge void *)pr[13],
        .tile_ranges = (__bridge void *)pr[14],
        .isect_count = (__bridge void *)pr[15],
    };
    uint32_t pr_M = 0u;
    CHECK(bm_gpu_splat_bin_sort(e_auto, &bd, &bb_pr, &pr_M, NULL) == BM_OK,
          "bin all-private auto");

    // 3. Raster fwd: every single one of 9 slots private -> CPU & HETERO reject!
    bm_splat_raster_desc rd = {N, pr_M, W, H, 16u, {0.1f, 0.2f, 0.3f}};
    for (int slot = 0; slot < 9; slot++) {
        bm_splat_raster_fwd_gpu_bufs rfb = {
            .mean2d = (__bridge void *)(slot == 0 ? pr[5] : sh[5]),
            .conic = (__bridge void *)(slot == 1 ? pr[6] : sh[6]),
            .rgb = (__bridge void *)(slot == 2 ? pr[7] : sh[7]),
            .opacities = (__bridge void *)(slot == 3 ? pr[3] : sh[3]),
            .sorted_vals = (__bridge void *)(slot == 4 ? pr[13] : sh[13]),
            .tile_ranges = (__bridge void *)(slot == 5 ? pr[14] : sh[14]),
            .out_rgb = (__bridge void *)(slot == 6 ? pr[16] : sh[16]),
            .final_T = (__bridge void *)(slot == 7 ? pr[17] : sh[17]),
            .n_contrib = (__bridge void *)(slot == 8 ? pr[18] : sh[18]),
        };
        CHECK(bm_gpu_splat_raster_fwd_f32(e_cpu, &rd, &rfb, NULL) == BM_ERR_ARG,
              "fwd cpu priv slot %d", slot);
        CHECK(bm_gpu_splat_raster_fwd_f32(e_het, &rd, &rfb, NULL) == BM_ERR_ARG,
              "fwd het priv slot %d", slot);
    }
    bm_splat_raster_fwd_gpu_bufs rfb_pr = {
        .mean2d = (__bridge void *)pr[5], .conic = (__bridge void *)pr[6],
        .rgb = (__bridge void *)pr[7], .opacities = (__bridge void *)pr[3],
        .sorted_vals = (__bridge void *)pr[13],
        .tile_ranges = (__bridge void *)pr[14],
        .out_rgb = (__bridge void *)pr[16], .final_T = (__bridge void *)pr[17],
        .n_contrib = (__bridge void *)pr[18],
    };
    CHECK(bm_gpu_splat_raster_fwd_f32(e_auto, &rd, &rfb_pr, NULL) == BM_OK,
          "fwd all-private auto");

    // 4. Raster bwd: every single one of 13 slots private -> CPU & HETERO reject!
    for (int slot = 0; slot < 13; slot++) {
        bm_splat_raster_bwd_gpu_bufs rbb = {
            .mean2d = (__bridge void *)(slot == 0 ? pr[5] : sh[5]),
            .conic = (__bridge void *)(slot == 1 ? pr[6] : sh[6]),
            .rgb = (__bridge void *)(slot == 2 ? pr[7] : sh[7]),
            .opacities = (__bridge void *)(slot == 3 ? pr[3] : sh[3]),
            .sorted_vals = (__bridge void *)(slot == 4 ? pr[13] : sh[13]),
            .tile_ranges = (__bridge void *)(slot == 5 ? pr[14] : sh[14]),
            .final_T = (__bridge void *)(slot == 6 ? pr[17] : sh[17]),
            .n_contrib = (__bridge void *)(slot == 7 ? pr[18] : sh[18]),
            .dL_dout = (__bridge void *)(slot == 8 ? pr_dL : sh_dL),
            .d_rgb = (__bridge void *)(slot == 9 ? pr_dr : sh_dr),
            .d_opacity = (__bridge void *)(slot == 10 ? pr_do : sh_do),
            .d_mean2d = (__bridge void *)(slot == 11 ? pr_dm : sh_dm),
            .d_conic = (__bridge void *)(slot == 12 ? pr_dc : sh_dc),
        };
        CHECK(bm_gpu_splat_raster_bwd_f32(e_cpu, &rd, &rbb, NULL) == BM_ERR_ARG,
              "bwd cpu priv slot %d", slot);
        CHECK(bm_gpu_splat_raster_bwd_f32(e_het, &rd, &rbb, NULL) == BM_ERR_ARG,
              "bwd het priv slot %d", slot);
    }
    bm_splat_raster_bwd_gpu_bufs rbb_pr = {
        .mean2d = (__bridge void *)pr[5], .conic = (__bridge void *)pr[6],
        .rgb = (__bridge void *)pr[7], .opacities = (__bridge void *)pr[3],
        .sorted_vals = (__bridge void *)pr[13],
        .tile_ranges = (__bridge void *)pr[14],
        .final_T = (__bridge void *)pr[17], .n_contrib = (__bridge void *)pr[18],
        .dL_dout = (__bridge void *)pr_dL, .d_rgb = (__bridge void *)pr_dr,
        .d_opacity = (__bridge void *)pr_do, .d_mean2d = (__bridge void *)pr_dm,
        .d_conic = (__bridge void *)pr_dc,
    };
    CHECK(bm_gpu_splat_raster_bwd_f32(e_auto, &rd, &rbb_pr, NULL) == BM_OK,
          "bwd all-private auto");

    // 5. Render e2e: every single one of 8 slots private -> CPU & HETERO reject!
    bm_splat_render_desc end_d = {N, 3u, 0u, cam, {0.1f, 0.2f, 0.3f}};
    for (int slot = 0; slot < 8; slot++) {
        bm_splat_render_gpu_bufs eb = {
            .means3d = (__bridge void *)(slot == 0 ? pr[0] : sh[0]),
            .quats = (__bridge void *)(slot == 1 ? pr[1] : sh[1]),
            .scales = (__bridge void *)(slot == 2 ? pr[2] : sh[2]),
            .opacities = (__bridge void *)(slot == 3 ? pr[3] : sh[3]),
            .sh_coeffs = (__bridge void *)(slot == 4 ? pr[4] : sh[4]),
            .out_rgb = (__bridge void *)(slot == 5 ? pr[16] : sh[16]),
            .final_T = (__bridge void *)(slot == 6 ? pr[17] : sh[17]),
            .n_contrib = (__bridge void *)(slot == 7 ? pr[18] : sh[18]),
        };
        CHECK(bm_gpu_splat_render_f32(e_cpu, &end_d, &eb, NULL, NULL) ==
                  BM_ERR_ARG,
              "render cpu priv slot %d", slot);
        CHECK(bm_gpu_splat_render_f32(e_het, &end_d, &eb, NULL, NULL) ==
                  BM_ERR_ARG,
              "render het priv slot %d", slot);
    }
    bm_splat_render_gpu_bufs eb_pr = {
        .means3d = (__bridge void *)pr[0], .quats = (__bridge void *)pr[1],
        .scales = (__bridge void *)pr[2], .opacities = (__bridge void *)pr[3],
        .sh_coeffs = (__bridge void *)pr[4], .out_rgb = (__bridge void *)pr[16],
        .final_T = (__bridge void *)pr[17],
        .n_contrib = (__bridge void *)pr[18],
    };
    CHECK(bm_gpu_splat_render_f32(e_auto, &end_d, &eb_pr, NULL, NULL) == BM_OK,
          "render all-private auto");

    // Read back all-private output and verify parity against CPU!
    id<MTLCommandBuffer> dcb = [q commandBuffer];
    id<MTLBlitCommandEncoder> dbl = [dcb blitCommandEncoder];
    [dbl copyFromBuffer:pr[16] sourceOffset:0 toBuffer:sh[16] destinationOffset:0 size:pix * 12u];
    [dbl endEncoding];
    [dcb commit];
    [dcb waitUntilCompleted];

    float *c_out = (float *)malloc(pix * 12u);
    bm_splat_project_cpu_in cpin = {sc.means3d, sc.quats, sc.scales,
                                    sc.opacities, sc.sh_coeffs};
    bm_splat_raster_fwd_cpu_out cfout = {c_out, NULL, NULL};
    CHECK(bm_cpu_splat_render_f32(&end_d, &cpin, &cfout, NULL, 0u) == BM_OK,
          "priv cpu ref");
    CHECK(max_rel_err_f32_f32((const float *)sh[16].contents, c_out, pix * 3u) <
              2e-5,
          "all-private GPU output matches CPU");

    free(c_out);
    scene_free(&sc);
    bm_gpu_splat_free(e_cpu);
    bm_gpu_splat_free(e_het);
    bm_gpu_splat_free(e_gpu);
    bm_gpu_splat_free(e_auto);
}

typedef struct gpu_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_splat *eng_het;
    bm_gpu_splat *eng_gpu;
    uint32_t tid;
    int failed;
} gpu_tsan_arg;

static void *gpu_tsan_thread(void *varg)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
        uint32_t N = 256u, W = 64u, H = 64u;
        size_t pix = (size_t)W * H;
        test_scene sc;
        scene_init(&sc, N, 2u, 0x1129900ull + a->tid, 1);
        bm_splat_camera cam = make_test_camera(W, H, 1);

        id<MTLBuffer> bm3 = mk_shared(a->dev, N * 12u);
        id<MTLBuffer> bq = mk_shared(a->dev, N * 16u);
        id<MTLBuffer> bsc = mk_shared(a->dev, N * 12u);
        id<MTLBuffer> bop = mk_shared(a->dev, N * 4u);
        id<MTLBuffer> bsh = mk_shared(a->dev, N * 9u * 12u);
        memcpy(bm3.contents, sc.means3d, N * 12u);
        memcpy(bq.contents, sc.quats, N * 16u);
        memcpy(bsc.contents, sc.scales, N * 12u);
        memcpy(bop.contents, sc.opacities, N * 4u);
        memcpy(bsh.contents, sc.sh_coeffs, N * 9u * 12u);

        id<MTLBuffer> bm2 = mk_shared(a->dev, N * 8u);
        id<MTLBuffer> bcn = mk_shared(a->dev, N * 12u);
        id<MTLBuffer> brgb = mk_shared(a->dev, N * 12u);
        id<MTLBuffer> bdep = mk_shared(a->dev, N * 4u);
        id<MTLBuffer> brad = mk_shared(a->dev, N * 4u);
        id<MTLBuffer> bbb = mk_shared(a->dev, N * 16u);
        id<MTLBuffer> btt = mk_shared(a->dev, N * 4u);
        id<MTLBuffer> bsv = mk_shared(a->dev, N * 16u * 4u);
        id<MTLBuffer> btr = mk_shared(a->dev, 16u * 8u);
        id<MTLBuffer> bic = mk_shared(a->dev, 4u);
        id<MTLBuffer> bout = mk_shared(a->dev, pix * 12u);

        bm_splat_project_desc pd = {N, 2u, cam};
        bm_splat_project_gpu_bufs pb = {
            .means3d = (__bridge void *)bm3, .quats = (__bridge void *)bq,
            .scales = (__bridge void *)bsc, .opacities = (__bridge void *)bop,
            .sh_coeffs = (__bridge void *)bsh, .mean2d = (__bridge void *)bm2,
            .conic = (__bridge void *)bcn, .rgb = (__bridge void *)brgb,
            .depths = (__bridge void *)bdep, .radii = (__bridge void *)brad,
            .tile_bboxes = (__bridge void *)bbb,
            .tiles_touched = (__bridge void *)btt,
        };
        bm_splat_bin_sort_desc bd = {N, W, H, 16u, N * 16u};
        bm_splat_bin_sort_gpu_bufs bbu = {
            .depths = (__bridge void *)bdep, .tile_bboxes = (__bridge void *)bbb,
            .tiles_touched = (__bridge void *)btt, .sorted_vals = (__bridge void *)bsv,
            .tile_ranges = (__bridge void *)btr, .isect_count = (__bridge void *)bic,
        };
        bm_splat_raster_desc rd = {N, N * 16u, W, H, 16u, {0.0f, 0.0f, 0.0f}};
        bm_splat_raster_fwd_gpu_bufs rfb = {
            .mean2d = (__bridge void *)bm2, .conic = (__bridge void *)bcn,
            .rgb = (__bridge void *)brgb, .opacities = (__bridge void *)bop,
            .sorted_vals = (__bridge void *)bsv, .tile_ranges = (__bridge void *)btr,
            .out_rgb = (__bridge void *)bout,
        };

        for (int it = 0; it < 3; it++) {
            // Alternate blocking HETERO and composable single-CB _encode!
            if (bm_gpu_splat_project_f32(a->eng_het, &pd, &pb, NULL) != BM_OK ||
                bm_gpu_splat_bin_sort(a->eng_gpu, &bd, &bbu, NULL, NULL) != BM_OK ||
                bm_gpu_splat_raster_fwd_f32(a->eng_het, &rd, &rfb, NULL) != BM_OK) {
                a->failed = 1;
                break;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_splat_project_f32_encode(a->eng_gpu, (__bridge void *)cb, &pd, &pb) != BM_OK ||
                bm_gpu_splat_bin_sort_encode(a->eng_gpu, (__bridge void *)cb, &bd, &bbu) != BM_OK ||
                bm_gpu_splat_raster_fwd_f32_encode(a->eng_gpu, (__bridge void *)cb, &rd, &rfb) != BM_OK) {
                a->failed = 1;
                break;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                a->failed = 1;
                break;
            }
        }
        scene_free(&sc);
    }
    return NULL;
}

static void test_gpu_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_splat *eng_h = NULL, *eng_g = NULL;
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_HETERO, &eng_h, msg, sizeof msg) == BM_OK,
          "tsan het");
    CHECK(bm_gpu_splat_create((__bridge void *)dev, (__bridge void *)q,
                              BM_SPLAT_GPU, &eng_g, msg, sizeof msg) == BM_OK,
          "tsan gpu");

    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (gpu_tsan_arg){dev, q, eng_h, eng_g, i, 0};
        CHECK(pthread_create(&th[i], NULL, gpu_tsan_thread, &args[i]) == 0,
              "create gpu tsan thread");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].failed == 0, "gpu tsan thread %u failed", i);
    }
    bm_gpu_splat_free(eng_h);
    bm_gpu_splat_free(eng_g);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil, "newCommandQueue");
            if (q != nil) {
                test_gpu_parity_and_fd(dev, q);
                test_gpu_hetero_extreme_splits(dev, q);
                test_gpu_encode_canaries(dev, q);
                test_gpu_private_matrix(dev, q);
                test_gpu_tsan(dev, q);
            }
        } else {
            test_cpu_validation();
            test_cpu_project_all_degrees();
            test_cpu_bin_sort_and_stability();
            test_cpu_raster_fwd_bwd_and_fd();
            test_cpu_render_e2e();
            test_cpu_tsan();
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "%d splat check(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
