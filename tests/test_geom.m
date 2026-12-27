// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/geom.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline float rng_f(uint64_t *s, float lo, float hi)
{
    double u = (double)(splitmix64(s) >> 11) * 0x1.0p-53;
    return (float)(lo + u * (hi - lo));
}

// ---------------------------------------------------------------------------
// Pure-Double Brute-Force References
// ---------------------------------------------------------------------------

static bm_geom_hit ref_raycast_d(const bm_geom_tri *tris, uint32_t n_tris,
                                 const bm_geom_ray *r, int cull_backface)
{
    bm_geom_hit out;
    out.t = r->t_max;
    out.u = 0.0f;
    out.v = 0.0f;
    out.tri_idx = BM_GEOM_INVALID_IDX;

    if (!isfinite(r->origin[0]) || !isfinite(r->origin[1]) ||
        !isfinite(r->origin[2]) || !isfinite(r->dir[0]) ||
        !isfinite(r->dir[1]) || !isfinite(r->dir[2]) || !isfinite(r->t_min) ||
        !isfinite(r->t_max) ||
        (r->dir[0] == 0.0f && r->dir[1] == 0.0f && r->dir[2] == 0.0f) ||
        !(r->t_min <= r->t_max)) {
        return out;
    }

    const double ox = r->origin[0], oy = r->origin[1], oz = r->origin[2];
    const double dx = r->dir[0], dy = r->dir[1], dz = r->dir[2];
    const double tmin = r->t_min;
    double best_t = r->t_max;
    double best_u = 0.0, best_v = 0.0;
    uint32_t best_idx = BM_GEOM_INVALID_IDX;

    for (uint32_t i = 0u; i < n_tris; i++) {
        const double v0x = tris[i].v0[0], v0y = tris[i].v0[1],
                     v0z = tris[i].v0[2];
        const double e1x = (double)tris[i].v1[0] - v0x;
        const double e1y = (double)tris[i].v1[1] - v0y;
        const double e1z = (double)tris[i].v1[2] - v0z;
        const double e2x = (double)tris[i].v2[0] - v0x;
        const double e2y = (double)tris[i].v2[1] - v0y;
        const double e2z = (double)tris[i].v2[2] - v0z;

        const double px = dy * e2z - dz * e2y;
        const double py = dz * e2x - dx * e2z;
        const double pz = dx * e2y - dy * e2x;
        const double det = e1x * px + e1y * py + e1z * pz;
        if (cull_backface ? (det <= 0.0) : (det == 0.0)) {
            continue;
        }
        const double inv_det = 1.0 / det;
        const double tx = ox - v0x, ty = oy - v0y, tz = oz - v0z;
        const double u = (tx * px + ty * py + tz * pz) * inv_det;
        if (u < 0.0 || u > 1.0) {
            continue;
        }
        const double qx = ty * e1z - tz * e1y;
        const double qy = tz * e1x - tx * e1z;
        const double qz = tx * e1y - ty * e1x;
        const double v = (dx * qx + dy * qy + dz * qz) * inv_det;
        if (v < 0.0 || u + v > 1.0) {
            continue;
        }
        const double t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
        if (t >= tmin &&
            (t < best_t || (t == best_t && i < best_idx))) {
            best_t = t;
            best_u = u;
            best_v = v;
            best_idx = i;
        }
    }
    out.t = (float)best_t;
    out.u = (float)best_u;
    out.v = (float)best_v;
    out.tri_idx = best_idx;
    return out;
}

static void ref_point_nn_d(const float *pts3, uint32_t m, const float q[3],
                           uint32_t *idx_out, double *d2_out)
{
    double bd2 = INFINITY;
    uint32_t bidx = BM_GEOM_INVALID_IDX;
    for (uint32_t i = 0u; i < m; i++) {
        const double dx = (double)pts3[3u * i + 0u] - (double)q[0];
        const double dy = (double)pts3[3u * i + 1u] - (double)q[1];
        const double dz = (double)pts3[3u * i + 2u] - (double)q[2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bd2 || (d2 == bd2 && i < bidx)) {
            bd2 = d2;
            bidx = i;
        }
    }
    *idx_out = bidx;
    *d2_out = bd2;
}

static uint32_t ref_radius_count_d(const float *pts3, uint32_t m,
                                   const float q[3], float radius)
{
    const double r2 = (double)radius * (double)radius;
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < m; i++) {
        const double dx = (double)pts3[3u * i + 0u] - (double)q[0];
        const double dy = (double)pts3[3u * i + 1u] - (double)q[1];
        const double dz = (double)pts3[3u * i + 2u] - (double)q[2];
        if (dx * dx + dy * dy + dz * dz <= r2) {
            cnt++;
        }
    }
    return cnt;
}

static double det3x3_f(const float R[9])
{
    double m[3][3];
    for (int i = 0; i < 9; i++) {
        m[i / 3][i % 3] = (double)R[i];
    }
    return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
           m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
           m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

static void gen_mesh_tris(uint32_t n_tris, uint64_t seed, bm_geom_tri *tris)
{
    uint64_t s = seed | 1ull;
    for (uint32_t i = 0u; i < n_tris; i++) {
        float cx = rng_f(&s, -10.0f, 10.0f);
        float cy = rng_f(&s, -10.0f, 10.0f);
        float cz = rng_f(&s, -10.0f, 10.0f);
        tris[i].v0[0] = cx + rng_f(&s, -0.5f, 0.5f);
        tris[i].v0[1] = cy + rng_f(&s, -0.5f, 0.5f);
        tris[i].v0[2] = cz + rng_f(&s, -0.5f, 0.5f);
        tris[i].v1[0] = cx + rng_f(&s, -0.5f, 0.5f);
        tris[i].v1[1] = cy + rng_f(&s, -0.5f, 0.5f);
        tris[i].v1[2] = cz + rng_f(&s, -0.5f, 0.5f);
        tris[i].v2[0] = cx + rng_f(&s, -0.5f, 0.5f);
        tris[i].v2[1] = cy + rng_f(&s, -0.5f, 0.5f);
        tris[i].v2[2] = cz + rng_f(&s, -0.5f, 0.5f);
    }
}

static void gen_rays(uint32_t n_rays, uint64_t seed, bm_geom_ray *rays)
{
    uint64_t s = seed | 1ull;
    for (uint32_t i = 0u; i < n_rays; i++) {
        rays[i].origin[0] = rng_f(&s, -12.0f, 12.0f);
        rays[i].origin[1] = rng_f(&s, -12.0f, 12.0f);
        rays[i].origin[2] = rng_f(&s, -12.0f, 12.0f);
        float dx = rng_f(&s, -1.0f, 1.0f);
        float dy = rng_f(&s, -1.0f, 1.0f);
        float dz = rng_f(&s, -1.0f, 1.0f);
        float len = sqrtf(dx * dx + dy * dy + dz * dz);
        if (len < 1e-4f) {
            dx = 0.0f;
            dy = 0.0f;
            dz = 1.0f;
            len = 1.0f;
        }
        rays[i].dir[0] = dx / len;
        rays[i].dir[1] = dy / len;
        rays[i].dir[2] = dz / len;
        rays[i].t_min = 0.001f;
        rays[i].t_max = 50.0f;
    }
}

static void make_rot_zyx(double rz, double ry, double rx, float R[9])
{
    const double cz = cos(rz), sz = sin(rz);
    const double cy = cos(ry), sy = sin(ry);
    const double cx = cos(rx), sx = sin(rx);
    R[0] = (float)(cz * cy);
    R[1] = (float)(cz * sy * sx - sz * cx);
    R[2] = (float)(cz * sy * cx + sz * sx);
    R[3] = (float)(sz * cy);
    R[4] = (float)(sz * sy * sx + cz * cx);
    R[5] = (float)(sz * sy * cx - cz * sx);
    R[6] = (float)(-sy);
    R[7] = (float)(cy * sx);
    R[8] = (float)(cy * cx);
}

// ---------------------------------------------------------------------------
// CPU Non-HW Test Suite
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_geom_bvh_desc_check(NULL) == BM_ERR_ARG, "null desc");
    bm_geom_bvh_desc d = {.kind = BM_GEOM_PRIM_TRIS, .n_prims = 0u};
    CHECK(bm_geom_bvh_desc_check(&d) == BM_ERR_ARG, "zero prims");
    d.n_prims = BM_GEOM_MAX_PRIMS + 1u;
    CHECK(bm_geom_bvh_desc_check(&d) == BM_ERR_ARG, "too many prims");
    d.n_prims = 10u;
    d.kind = (bm_geom_prim_kind)99;
    CHECK(bm_geom_bvh_desc_check(&d) == BM_ERR_ARG, "bad kind");
    d.kind = BM_GEOM_PRIM_INDEXED_TRIS;
    d.n_vertices = 2u;
    CHECK(bm_geom_bvh_desc_check(&d) == BM_ERR_ARG, "few vertices");
    d.n_vertices = 10u;
    d.vertex_stride = 5u;
    CHECK(bm_geom_bvh_desc_check(&d) == BM_ERR_ARG, "bad vertex_stride");
    d.vertex_stride = 3u;
    d.leaf_size = BM_GEOM_MAX_LEAF_SIZE + 1u;
    CHECK(bm_geom_bvh_desc_check(&d) == BM_ERR_ARG, "bad leaf_size");
    d.leaf_size = 4u;
    d.threads = BM_GEOM_MAX_THREADS + 1u;
    CHECK(bm_geom_bvh_desc_check(&d) == BM_ERR_RANGE, "bad threads");
    d.threads = 0u;
    CHECK(bm_geom_bvh_desc_check(&d) == BM_OK, "valid desc");

    CHECK(bm_geom_ray_params_check(NULL) == BM_OK, "null ray params");
    bm_geom_ray_params rp = {.threads = 0u, .flags = 0x80u};
    CHECK(bm_geom_ray_params_check(&rp) == BM_ERR_ARG, "bad ray flags");
    rp.flags = 0u;
    rp.threads = 32u;
    CHECK(bm_geom_ray_params_check(&rp) == BM_ERR_RANGE, "bad ray threads");

    CHECK(bm_geom_query_params_check(NULL) == BM_OK, "null query params");
    bm_geom_query_params qp = {.threads = 0u, .flags = 1u};
    CHECK(bm_geom_query_params_check(&qp) == BM_ERR_ARG, "bad query flags");

    CHECK(bm_geom_icp_params_check(NULL) == BM_OK, "null icp params");
    bm_geom_icp_params ip = {.max_dist = NAN};
    CHECK(bm_geom_icp_params_check(&ip) == BM_ERR_ARG, "nan max_dist");
    ip.max_dist = 1.0f;
    ip.tol = -1.0;
    CHECK(bm_geom_icp_params_check(&ip) == BM_ERR_ARG, "neg tol");
    ip.tol = 0.0;
    ip.flags = 0x10u;
    CHECK(bm_geom_icp_params_check(&ip) == BM_ERR_ARG, "bad icp flags");

    // Non-finite triangle and out-of-range index checks.
    bm_geom_tri bad_tri = {{0, 0, 0}, {1, NAN, 0}, {0, 1, 0}};
    bm_geom_bvh_desc td = {.kind = BM_GEOM_PRIM_TRIS, .n_prims = 1u};
    bm_cpu_geom_bvh *bvh = NULL;
    CHECK(bm_cpu_geom_bvh_create(&td, &bad_tri, NULL, &bvh, NULL) ==
              BM_ERR_NONFINITE,
          "nan tri rejected");
    CHECK(bvh == NULL, "out untouched on failure");

    float verts[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    uint32_t bad_idx[3] = {0, 1, 5};
    bm_geom_bvh_desc id = {.kind = BM_GEOM_PRIM_INDEXED_TRIS,
                           .n_prims = 1u,
                           .n_vertices = 3u,
                           .vertex_stride = 3u};
    CHECK(bm_cpu_geom_bvh_create(&id, verts, bad_idx, &bvh, NULL) ==
              BM_ERR_RANGE,
          "oob index rejected");

    // Kind mismatch & overlap checks.
    bm_geom_tri good_tri = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
    CHECK(bm_cpu_geom_bvh_create(&td, &good_tri, NULL, &bvh, NULL) == BM_OK,
          "good tri create");
    float q3[3] = {0, 0, 0};
    uint32_t uout = 0u;
    CHECK(bm_cpu_geom_point_nn(bvh, 1u, q3, BM_GEOM_PRIM_POINTS_F3, &uout, NULL,
                               NULL, NULL) == BM_ERR_ARG,
          "point_nn on tri bvh rejected");
    CHECK(bm_cpu_geom_radius_count(bvh, 1u, q3, BM_GEOM_PRIM_POINTS_F3, 1.0f,
                                   &uout, NULL, NULL) == BM_ERR_ARG,
          "radius on tri bvh rejected");
    bm_geom_icp_info iinfo;
    CHECK(bm_cpu_geom_icp_step(bvh, 1u, q3, NULL, NULL, NULL, &iinfo) ==
              BM_ERR_ARG,
          "icp on tri bvh rejected");
    bm_geom_ray ray_buf[2];
    memset(ray_buf, 0, sizeof ray_buf);
    CHECK(bm_cpu_geom_raycast(bvh, 1u, ray_buf, (bm_geom_hit *)ray_buf, NULL,
                              NULL) == BM_ERR_ARG,
          "ray/hit overlap rejected");
    bm_cpu_geom_bvh_free(bvh);
    bm_cpu_geom_bvh_free(NULL);
}

static void test_cpu_raycast_adversarial_and_random(void)
{
    // 1. Hand-crafted adversarial scene:
    //    - tri 0: degenerate collinear
    //    - tri 1, 2: coplanar overlapping at z = 5.0 (must pick tri 1!)
    //    - tri 3: closer triangle at z = 2.0 (backfacing if culled)
    //    - tri 4: axis-aligned triangle in y=0 plane
    bm_geom_tri adv[5] = {
        {{0, 0, 1}, {1, 0, 1}, {2, 0, 1}},
        {{-2, -2, 5}, {2, -2, 5}, {0, 2, 5}},
        {{-2, -2, 5}, {2, -2, 5}, {0, 2, 5}},
        {{-1, -1, 2}, {0, 1, 2}, {1, -1, 2}}, // CW -> negative det for +Z ray
        {{-1, 0, 3}, {1, 0, 3}, {0, 0, 4}},
    };
    bm_geom_ray adv_rays[9] = {
        {{0, 0, 0}, 0.0f, {0, 0, 1}, 100.0f},   // hits tri 3 (z=2), or tri 1 if culled!
        {{0, 1.5f, 0}, 0.0f, {0, 0, 1}, 100.0f}, // misses tri 3, exact tie tri 1 vs 2 -> tri 1!
        {{0, 0, 0}, 2.5f, {0, 0, 1}, 100.0f},   // t_min=2.5 skips tri 3 -> tie tri 1!
        {{0, 0, 0}, 0.0f, {0, 0, 0}, 100.0f},   // zero-dir ray -> miss
        {{0, 0, 0}, 10.0f, {0, 0, 1}, 5.0f},    // t_min > t_max -> miss
        {{0, 0, 0}, 0.0f, {1, 0, 0}, 100.0f},   // parallel to z=2,5 and coplanar to tri 4
        {{0, 2.0f, 3.5f}, 0.0f, {0, -1, 0}, 10.0f}, // exact -Y axis ray hits tri 4 at t=2
        {{NAN, 0, 0}, 0.0f, {0, 0, 1}, 10.0f},  // NaN origin -> safe miss
        {{0, 0, 10}, 0.0f, {0, 0, -1}, 100.0f}, // reverse -Z ray hits tri 1 at t=5 (tie 1 vs 2)
    };

    for (uint32_t lsz = 1u; lsz <= 8u; lsz *= 4u) {
        bm_geom_bvh_desc d = {.kind = BM_GEOM_PRIM_TRIS,
                              .n_prims = 5u,
                              .leaf_size = lsz};
        bm_cpu_geom_bvh *bvh = NULL;
        CHECK(bm_cpu_geom_bvh_create(&d, adv, NULL, &bvh, NULL) == BM_OK,
              "adv create lsz=%u", lsz);

        for (int cull = 0; cull <= 1; cull++) {
            bm_geom_ray_params rp = {
                .threads = 0u,
                .flags = cull ? BM_GEOM_RAY_BACKFACE_CULL : 0u};
            bm_geom_hit hits[9];
            uint32_t mask[9];
            CHECK(bm_cpu_geom_raycast(bvh, 9u, adv_rays, hits, &rp, NULL) ==
                      BM_OK,
                  "adv raycast");
            CHECK(bm_cpu_geom_anyhit(bvh, 9u, adv_rays, mask, &rp, NULL) ==
                      BM_OK,
                  "adv anyhit");
            for (uint32_t r = 0u; r < 9u; r++) {
                bm_geom_hit ref = ref_raycast_d(adv, 5u, &adv_rays[r], cull);
                CHECK(hits[r].tri_idx == ref.tri_idx,
                      "adv r=%u cull=%d lsz=%u got=%u ref=%u", r, cull, lsz,
                      hits[r].tri_idx, ref.tri_idx);
                CHECK(mask[r] == (ref.tri_idx != BM_GEOM_INVALID_IDX ? 1u : 0u),
                      "adv anyhit r=%u cull=%d", r, cull);
                if (ref.tri_idx != BM_GEOM_INVALID_IDX) {
                    CHECK(fabsf(hits[r].t - ref.t) < 1e-5f, "adv t r=%u", r);
                    CHECK(fabsf(hits[r].u - ref.u) < 1e-5f, "adv u r=%u", r);
                    CHECK(fabsf(hits[r].v - ref.v) < 1e-5f, "adv v r=%u", r);
                }
            }
        }
        bm_cpu_geom_bvh_free(bvh);
    }

    // 2. Random meshes across odd and multi-threaded sizes (incl. N=1 and 5000)
    //    plus indexed stride=3/4 and refit verification.
    const uint32_t sizes[] = {1u, 2u, 17u, 257u, 4500u};
    for (size_t si = 0u; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        const uint32_t nt = sizes[si];
        const uint32_t nr = (nt >= 4000u) ? 400u : 512u;
        bm_geom_tri *tris = (bm_geom_tri *)malloc((size_t)nt * sizeof(*tris));
        bm_geom_ray *rays = (bm_geom_ray *)malloc((size_t)nr * sizeof(*rays));
        bm_geom_hit *hits = (bm_geom_hit *)malloc((size_t)nr * sizeof(*hits));
        uint32_t *mask = (uint32_t *)malloc((size_t)nr * sizeof(*mask));
        gen_mesh_tris(nt, 1000ull + nt, tris);
        gen_rays(nr, 2000ull + nt, rays);

        bm_geom_bvh_desc d = {.kind = BM_GEOM_PRIM_TRIS, .n_prims = nt};
        bm_cpu_geom_bvh *bvh = NULL;
        bm_geom_info info;
        CHECK(bm_cpu_geom_bvh_create(&d, tris, NULL, &bvh, &info) == BM_OK,
              "create nt=%u", nt);
        CHECK(info.n_prims == nt, "info n_prims");
        CHECK(bm_cpu_geom_raycast(bvh, nr, rays, hits, NULL, NULL) == BM_OK,
              "raycast nt=%u", nt);
        CHECK(bm_cpu_geom_anyhit(bvh, nr, rays, mask, NULL, NULL) == BM_OK,
              "anyhit nt=%u", nt);

        for (uint32_t r = 0u; r < nr; r++) {
            bm_geom_hit ref = ref_raycast_d(tris, nt, &rays[r], 0);
            CHECK(hits[r].tri_idx == ref.tri_idx,
                  "rand nt=%u r=%u got=%u ref=%u", nt, r, hits[r].tri_idx,
                  ref.tri_idx);
            CHECK(mask[r] == (ref.tri_idx != BM_GEOM_INVALID_IDX ? 1u : 0u),
                  "rand anyhit nt=%u r=%u", nt, r);
            if (ref.tri_idx != BM_GEOM_INVALID_IDX) {
                CHECK(fabsf(hits[r].t - ref.t) <= 1e-4f * (1.0f + fabsf(ref.t)),
                      "rand t nt=%u r=%u", nt, r);
            }
        }

        // Refit translated mesh and re-verify.
        for (uint32_t i = 0u; i < nt; i++) {
            for (int a = 0; a < 3; a++) {
                tris[i].v0[a] += 1.25f;
                tris[i].v1[a] += 1.25f;
                tris[i].v2[a] += 1.25f;
            }
        }
        CHECK(bm_cpu_geom_bvh_refit(bvh, tris, NULL, NULL) == BM_OK,
              "refit nt=%u", nt);
        CHECK(bm_cpu_geom_raycast(bvh, nr, rays, hits, NULL, NULL) == BM_OK,
              "raycast after refit nt=%u", nt);
        for (uint32_t r = 0u; r < nr; r++) {
            bm_geom_hit ref = ref_raycast_d(tris, nt, &rays[r], 0);
            CHECK(hits[r].tri_idx == ref.tri_idx,
                  "refit nt=%u r=%u got=%u ref=%u", nt, r, hits[r].tri_idx,
                  ref.tri_idx);
        }

        // Indexed stride=4 parity check on nt=257.
        if (nt == 257u) {
            float *v4 = (float *)malloc((size_t)nt * 3u * 4u * sizeof(float));
            uint32_t *idx =
                (uint32_t *)malloc((size_t)nt * 3u * sizeof(uint32_t));
            for (uint32_t i = 0u; i < nt; i++) {
                for (int k = 0; k < 3; k++) {
                    const float *src =
                        (k == 0) ? tris[i].v0
                                 : (k == 1 ? tris[i].v1 : tris[i].v2);
                    uint32_t vi = i * 3u + (uint32_t)k;
                    v4[vi * 4u + 0u] = src[0];
                    v4[vi * 4u + 1u] = src[1];
                    v4[vi * 4u + 2u] = src[2];
                    v4[vi * 4u + 3u] = 999.0f;
                    idx[vi] = vi;
                }
            }
            bm_geom_bvh_desc id = {.kind = BM_GEOM_PRIM_INDEXED_TRIS,
                                   .n_prims = nt,
                                   .n_vertices = nt * 3u,
                                   .vertex_stride = 4u};
            bm_cpu_geom_bvh *ibvh = NULL;
            bm_geom_hit *ihits =
                (bm_geom_hit *)malloc((size_t)nr * sizeof(*ihits));
            CHECK(bm_cpu_geom_bvh_create(&id, v4, idx, &ibvh, NULL) == BM_OK,
                  "indexed create");
            CHECK(bm_cpu_geom_raycast(ibvh, nr, rays, ihits, NULL, NULL) ==
                      BM_OK,
                  "indexed raycast");
            CHECK(memcmp(hits, ihits, (size_t)nr * sizeof(bm_geom_hit)) == 0,
                  "indexed stride=4 matches packed tris bit-for-bit");
            bm_cpu_geom_bvh_free(ibvh);
            free(ihits);
            free(v4);
            free(idx);
        }

        bm_cpu_geom_bvh_free(bvh);
        free(tris);
        free(rays);
        free(hits);
        free(mask);
    }

    // 3. Duplicate-Morton stress: 1024 triangles all sharing identical centroid!
    {
        const uint32_t nt = 1024u;
        bm_geom_tri *dup = (bm_geom_tri *)malloc((size_t)nt * sizeof(*dup));
        for (uint32_t i = 0u; i < nt; i++) {
            float z = 1.0f + (float)i * 0.01f;
            // All triangles share the exact same AABB midpoint (0, 0, 5.0)!
            // Wait: to share identical centroid, vary xy radius symmetrically!
            float s = 0.2f + (float)(i & 15u) * 0.05f;
            dup[i].v0[0] = -s; dup[i].v0[1] = -s; dup[i].v0[2] = 5.0f;
            dup[i].v1[0] =  s; dup[i].v1[1] = -s; dup[i].v1[2] = 5.0f;
            dup[i].v2[0] =  0; dup[i].v2[1] =  s; dup[i].v2[2] = 5.0f;
            (void)z;
        }
        bm_geom_bvh_desc d = {.kind = BM_GEOM_PRIM_TRIS,
                              .n_prims = nt,
                              .leaf_size = 1u};
        bm_cpu_geom_bvh *bvh = NULL;
        CHECK(bm_cpu_geom_bvh_create(&d, dup, NULL, &bvh, NULL) == BM_OK,
              "dup morton create");
        bm_geom_ray r0 = {{0, 0, 0}, 0.0f, {0, 0, 1}, 20.0f};
        bm_geom_hit h0;
        CHECK(bm_cpu_geom_raycast(bvh, 1u, &r0, &h0, NULL, NULL) == BM_OK,
              "dup morton raycast");
        CHECK(h0.tri_idx == 0u && fabsf(h0.t - 5.0f) < 1e-5f,
              "dup morton lowest tri_idx tie-break got=%u t=%f", h0.tri_idx,
              h0.t);
        bm_cpu_geom_bvh_free(bvh);
        free(dup);
    }
}

static void test_cpu_points_and_icp(void)
{
    // 1. Point-cloud 1-NN & radius count across N=1, 7, 65, 513, 4500 (F3 & F4)
    const uint32_t sizes[] = {1u, 7u, 65u, 513u, 4500u};
    for (size_t si = 0u; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        const uint32_t m = sizes[si];
        const uint32_t qn = (m >= 4000u) ? 256u : 300u;
        float *pts3 = (float *)malloc((size_t)m * 3u * sizeof(float));
        bm_geom_vec4f *pts4 =
            (bm_geom_vec4f *)malloc((size_t)m * sizeof(*pts4));
        float *qs3 = (float *)malloc((size_t)qn * 3u * sizeof(float));
        bm_geom_vec4f *qs4 =
            (bm_geom_vec4f *)malloc((size_t)qn * sizeof(*qs4));
        uint64_t s = 5000ull + m;
        for (uint32_t i = 0u; i < m; i++) {
            float x = rng_f(&s, -5.0f, 5.0f);
            float y = rng_f(&s, -5.0f, 5.0f);
            float z = rng_f(&s, -5.0f, 5.0f);
            // Force exact duplicate points at indices 0 and 1 when m >= 7.
            if (m >= 7u && i == 1u) {
                x = pts3[0];
                y = pts3[1];
                z = pts3[2];
            }
            pts3[3u * i + 0u] = x;
            pts3[3u * i + 1u] = y;
            pts3[3u * i + 2u] = z;
            pts4[i] = (bm_geom_vec4f){x, y, z, -123.0f};
        }
        for (uint32_t i = 0u; i < qn; i++) {
            float x = (i == 0u) ? pts3[0] : rng_f(&s, -5.5f, 5.5f);
            float y = (i == 0u) ? pts3[1] : rng_f(&s, -5.5f, 5.5f);
            float z = (i == 0u) ? pts3[2] : rng_f(&s, -5.5f, 5.5f);
            qs3[3u * i + 0u] = x;
            qs3[3u * i + 1u] = y;
            qs3[3u * i + 2u] = z;
            qs4[i] = (bm_geom_vec4f){x, y, z, 777.0f};
        }

        bm_geom_bvh_desc d3 = {.kind = BM_GEOM_PRIM_POINTS_F3, .n_prims = m};
        bm_geom_bvh_desc d4 = {.kind = BM_GEOM_PRIM_POINTS_F4, .n_prims = m};
        bm_cpu_geom_bvh *b3 = NULL, *b4 = NULL;
        CHECK(bm_cpu_geom_bvh_create(&d3, pts3, NULL, &b3, NULL) == BM_OK,
              "pt bvh f3 m=%u", m);
        CHECK(bm_cpu_geom_bvh_create(&d4, pts4, NULL, &b4, NULL) == BM_OK,
              "pt bvh f4 m=%u", m);

        uint32_t *idx3 = (uint32_t *)malloc((size_t)qn * sizeof(uint32_t));
        uint32_t *idx4 = (uint32_t *)malloc((size_t)qn * sizeof(uint32_t));
        float *d2_3 = (float *)malloc((size_t)qn * sizeof(float));
        uint32_t *cnt3 = (uint32_t *)malloc((size_t)qn * sizeof(uint32_t));
        uint32_t *cnt4 = (uint32_t *)malloc((size_t)qn * sizeof(uint32_t));

        CHECK(bm_cpu_geom_point_nn(b3, qn, qs3, BM_GEOM_PRIM_POINTS_F3, idx3,
                                   d2_3, NULL, NULL) == BM_OK,
              "nn f3 m=%u", m);
        CHECK(bm_cpu_geom_point_nn(b4, qn, qs4, BM_GEOM_PRIM_POINTS_F4, idx4,
                                   NULL, NULL, NULL) == BM_OK,
              "nn f4 m=%u", m);
        CHECK(memcmp(idx3, idx4, (size_t)qn * sizeof(uint32_t)) == 0,
              "f3 vs f4 nn parity m=%u", m);
        if (m >= 7u) {
            CHECK(idx3[0] == 0u && d2_3[0] == 0.0f,
                  "coincident tie-break picks idx 0");
        }

        for (uint32_t q = 0u; q < qn; q++) {
            uint32_t ridx = 0u;
            double rd2 = 0.0;
            ref_point_nn_d(pts3, m, &qs3[3u * q], &ridx, &rd2);
            CHECK(idx3[q] == ridx, "nn m=%u q=%u got=%u ref=%u", m, q, idx3[q],
                  ridx);
            CHECK(fabs((double)d2_3[q] - rd2) <= 1e-4 * (1.0 + rd2),
                  "nn d2 m=%u q=%u", m, q);
        }

        const float radii[4] = {0.0f, 0.75f, 3.0f, 50.0f};
        for (int ri = 0; ri < 4; ri++) {
            CHECK(bm_cpu_geom_radius_count(b3, qn, qs3, BM_GEOM_PRIM_POINTS_F3,
                                           radii[ri], cnt3, NULL,
                                           NULL) == BM_OK,
                  "rad f3");
            CHECK(bm_cpu_geom_radius_count(b4, qn, qs4, BM_GEOM_PRIM_POINTS_F4,
                                           radii[ri], cnt4, NULL,
                                           NULL) == BM_OK,
                  "rad f4");
            CHECK(memcmp(cnt3, cnt4, (size_t)qn * sizeof(uint32_t)) == 0,
                  "rad f3==f4");
            for (uint32_t q = 0u; q < qn; q++) {
                uint32_t rcnt = ref_radius_count_d(pts3, m, &qs3[3u * q],
                                                   radii[ri]);
                CHECK(cnt3[q] == rcnt, "rad m=%u r=%.2f q=%u got=%u ref=%u", m,
                      radii[ri], q, cnt3[q], rcnt);
            }
        }

        bm_cpu_geom_bvh_free(b3);
        bm_cpu_geom_bvh_free(b4);
        free(pts3);
        free(pts4);
        free(qs3);
        free(qs4);
        free(idx3);
        free(idx4);
        free(d2_3);
        free(cnt3);
        free(cnt4);
    }

    // 2. Degenerate point clouds: a 2e-4 blob (every interior 30-bit Morton
    //    code is equal, so the 1-NN tree has to re-key the run) plus outliers,
    //    and a cloud where every point is identical. Results must stay exact.
    {
        const uint32_t m = 4200u, n_blob = 4000u, qn = 256u;
        float *pts = (float *)malloc((size_t)m * 3u * sizeof(float));
        float *qs = (float *)malloc((size_t)qn * 3u * sizeof(float));
        uint32_t *idx = (uint32_t *)malloc((size_t)qn * sizeof(uint32_t));
        float *d2 = (float *)malloc((size_t)qn * sizeof(float));
        uint64_t s = 9001ull;
        for (uint32_t i = 0u; i < m; i++) {
            if (i < n_blob) {
                pts[3u * i + 0u] = 0.5f + rng_f(&s, 0.0f, 2e-4f);
                pts[3u * i + 1u] = 0.5f + rng_f(&s, 0.0f, 2e-4f);
                pts[3u * i + 2u] = 0.5f + rng_f(&s, 0.0f, 2e-4f);
            } else {
                pts[3u * i + 0u] = rng_f(&s, 0.0f, 1.0f);
                pts[3u * i + 1u] = rng_f(&s, 0.0f, 1.0f);
                pts[3u * i + 2u] = rng_f(&s, 0.0f, 1.0f);
            }
        }
        for (uint32_t q = 0u; q < qn; q++) {
            const uint32_t k = (q * 7919u) % n_blob;
            qs[3u * q + 0u] = pts[3u * k + 0u];
            qs[3u * q + 1u] = pts[3u * k + 1u];
            qs[3u * q + 2u] = pts[3u * k + 2u];
        }
        bm_geom_bvh_desc bd = {.kind = BM_GEOM_PRIM_POINTS_F3, .n_prims = m};
        bm_cpu_geom_bvh *bb = NULL;
        CHECK(bm_cpu_geom_bvh_create(&bd, pts, NULL, &bb, NULL) == BM_OK,
              "blob bvh");
        CHECK(bm_cpu_geom_point_nn(bb, qn, qs, BM_GEOM_PRIM_POINTS_F3, idx, d2,
                                   NULL, NULL) == BM_OK,
              "blob nn");
        for (uint32_t q = 0u; q < qn; q++) {
            CHECK(d2[q] == 0.0f, "blob nn q=%u d2=%g", q, (double)d2[q]);
            CHECK(pts[3u * idx[q] + 0u] == qs[3u * q + 0u] &&
                      pts[3u * idx[q] + 1u] == qs[3u * q + 1u] &&
                      pts[3u * idx[q] + 2u] == qs[3u * q + 2u],
                  "blob nn q=%u got=%u", q, idx[q]);
        }
        bm_cpu_geom_bvh_free(bb);

        for (uint32_t i = 0u; i < m; i++) {
            pts[3u * i + 0u] = 0.25f;
            pts[3u * i + 1u] = -0.75f;
            pts[3u * i + 2u] = 0.125f;
        }
        for (uint32_t q = 0u; q < qn; q++) {
            qs[3u * q + 0u] = 0.25f;
            qs[3u * q + 1u] = -0.75f;
            qs[3u * q + 2u] = 0.125f;
        }
        bb = NULL;
        CHECK(bm_cpu_geom_bvh_create(&bd, pts, NULL, &bb, NULL) == BM_OK,
              "dup bvh");
        CHECK(bm_cpu_geom_point_nn(bb, qn, qs, BM_GEOM_PRIM_POINTS_F3, idx, d2,
                                   NULL, NULL) == BM_OK,
              "dup nn");
        for (uint32_t q = 0u; q < qn; q++) {
            CHECK(idx[q] == 0u && d2[q] == 0.0f, "dup nn q=%u got=%u", q,
                  idx[q]);
        }
        bm_cpu_geom_bvh_free(bb);
        free(pts);
        free(qs);
        free(idx);
        free(d2);
    }

    // 3. Known rigid (R, t) ICP recovery with large offset + outlier rejection.
    {
        const uint32_t n = 1024u;
        const float off[3] = {10000.0f, -20000.0f, 30000.0f};
        float *src = (float *)malloc((size_t)n * 3u * sizeof(float));
        float *dst = (float *)malloc((size_t)n * 3u * sizeof(float));
        float R_true[9];
        make_rot_zyx(0.22, -0.18, 0.15, R_true);
        const float t_true[3] = {0.4f, -0.3f, 0.5f};

        uint64_t s = 9090ull;
        for (uint32_t i = 0u; i < n; i++) {
            // Well-separated structured 3D cloud for clean ICP basin.
            float x = rng_f(&s, -5.0f, 5.0f);
            float y = rng_f(&s, -5.0f, 5.0f);
            float z = rng_f(&s, -5.0f, 5.0f);
            src[3u * i + 0u] = off[0] + x;
            src[3u * i + 1u] = off[1] + y;
            src[3u * i + 2u] = off[2] + z;
            float rx = R_true[0] * x + R_true[1] * y + R_true[2] * z;
            float ry = R_true[3] * x + R_true[4] * y + R_true[5] * z;
            float rz = R_true[6] * x + R_true[7] * y + R_true[8] * z;
            dst[3u * i + 0u] = off[0] + rx + t_true[0];
            dst[3u * i + 1u] = off[1] + ry + t_true[1];
            dst[3u * i + 2u] = off[2] + rz + t_true[2];
        }
        // Expected global translation: t_glob = off + t_true - R_true * off.
        double t_exp[3];
        for (int a = 0; a < 3; a++) {
            t_exp[a] = (double)off[a] + (double)t_true[a] -
                       ((double)R_true[a * 3 + 0] * off[0] +
                        (double)R_true[a * 3 + 1] * off[1] +
                        (double)R_true[a * 3 + 2] * off[2]);
        }

        bm_geom_bvh_desc td = {.kind = BM_GEOM_PRIM_POINTS_F3, .n_prims = n};
        bm_cpu_geom_bvh *tbvh = NULL;
        CHECK(bm_cpu_geom_bvh_create(&td, dst, NULL, &tbvh, NULL) == BM_OK,
              "icp tbvh");

        bm_geom_icp_params ip = {.max_iters = 40u, .tol = 1e-7};
        bm_geom_icp_info res;
        CHECK(bm_cpu_geom_icp_fit(tbvh, n, src, NULL, NULL, &ip, &res) == BM_OK,
              "icp fit");
        CHECK(fabs(det3x3_f(res.R) - 1.0) < 1e-5, "icp det(R)==+1 got=%f",
              det3x3_f(res.R));
        CHECK(res.rmse < 1e-2, "icp large-offset rmse=%g", res.rmse);
        for (int i = 0; i < 9; i++) {
            CHECK(fabsf(res.R[i] - R_true[i]) < 2e-3f,
                  "icp R[%d] got=%f exp=%f", i, res.R[i], R_true[i]);
        }
        for (int a = 0; a < 3; a++) {
            CHECK(fabs((double)res.t[a] - t_exp[a]) < 2.0,
                  "icp t[%d] got=%f exp=%f", a, res.t[a], t_exp[a]);
        }

        // Reflection trap: mirrored cloud MUST still produce det(R) == +1!
        float *mir = (float *)malloc((size_t)n * 3u * sizeof(float));
        for (uint32_t i = 0u; i < n; i++) {
            mir[3u * i + 0u] = -(dst[3u * i + 0u] - off[0]);
            mir[3u * i + 1u] = (dst[3u * i + 1u] - off[1]);
            mir[3u * i + 2u] = (dst[3u * i + 2u] - off[2]);
        }
        bm_geom_icp_info mres;
        CHECK(bm_cpu_geom_icp_step(tbvh, n, mir, NULL, NULL, NULL, &mres) ==
                  BM_OK,
              "icp mirror step");
        CHECK(fabs(det3x3_f(mres.R) - 1.0) < 1e-5,
              "icp mirror NEVER reflects det=%f", det3x3_f(mres.R));

        // 0-inlier max_dist rejection returns cleanly with inliers==0.
        bm_geom_icp_params z_ip = {.max_iters = 5u, .max_dist = 1e-9f};
        bm_geom_icp_info zres;
        CHECK(bm_cpu_geom_icp_fit(tbvh, n, mir, NULL, NULL, &z_ip, &zres) ==
                  BM_OK,
              "icp zero inliers");
        CHECK(zres.inliers == 0u && zres.rmse == 0.0, "icp zero inliers clean");

        bm_cpu_geom_bvh_free(tbvh);
        free(src);
        free(dst);
        free(mir);
    }
}

typedef struct cpu_tsan_arg {
    const bm_cpu_geom_bvh *tri_bvh;
    const bm_cpu_geom_bvh *pt_bvh;
    const bm_geom_ray *rays;
    const float *queries;
    uint32_t nr;
    uint32_t nq;
    int tid;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *v)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)v;
    bm_geom_hit *hits = (bm_geom_hit *)malloc((size_t)a->nr * sizeof(*hits));
    uint32_t *mask = (uint32_t *)malloc((size_t)a->nr * sizeof(*mask));
    uint32_t *idx = (uint32_t *)malloc((size_t)a->nq * sizeof(*idx));
    float *d2 = (float *)malloc((size_t)a->nq * sizeof(*d2));
    uint32_t *cnt = (uint32_t *)malloc((size_t)a->nq * sizeof(*cnt));
    for (int it = 0; it < 3; it++) {
        CHECK(bm_cpu_geom_raycast(a->tri_bvh, a->nr, a->rays, hits, NULL,
                                  NULL) == BM_OK,
              "tsan cpu raycast");
        CHECK(bm_cpu_geom_anyhit(a->tri_bvh, a->nr, a->rays, mask, NULL,
                                 NULL) == BM_OK,
              "tsan cpu anyhit");
        CHECK(bm_cpu_geom_point_nn(a->pt_bvh, a->nq, a->queries,
                                   BM_GEOM_PRIM_POINTS_F3, idx, d2, NULL,
                                   NULL) == BM_OK,
              "tsan cpu nn");
        CHECK(bm_cpu_geom_radius_count(a->pt_bvh, a->nq, a->queries,
                                       BM_GEOM_PRIM_POINTS_F3, 2.0f, cnt, NULL,
                                       NULL) == BM_OK,
              "tsan cpu radius");
        bm_geom_icp_params ip = {.max_iters = 2u,
                                 .flags = BM_GEOM_ICP_FIXED_ITERS};
        bm_geom_icp_info ires;
        CHECK(bm_cpu_geom_icp_fit(a->pt_bvh, a->nq, a->queries, NULL, NULL, &ip,
                                  &ires) == BM_OK,
              "tsan cpu icp");
    }
    free(hits);
    free(mask);
    free(idx);
    free(d2);
    free(cnt);
    return NULL;
}

static void test_cpu_tsan_4thread(void)
{
    const uint32_t nt = 1024u, nr = 512u, np = 1024u, nq = 512u;
    bm_geom_tri *tris = (bm_geom_tri *)malloc((size_t)nt * sizeof(*tris));
    bm_geom_ray *rays = (bm_geom_ray *)malloc((size_t)nr * sizeof(*rays));
    float *pts = (float *)malloc((size_t)np * 3u * sizeof(float));
    float *qs = (float *)malloc((size_t)nq * 3u * sizeof(float));
    gen_mesh_tris(nt, 777ull, tris);
    gen_rays(nr, 888ull, rays);
    uint64_t s = 999ull;
    for (uint32_t i = 0u; i < np * 3u; i++) {
        pts[i] = rng_f(&s, -5.0f, 5.0f);
    }
    for (uint32_t i = 0u; i < nq * 3u; i++) {
        qs[i] = rng_f(&s, -5.0f, 5.0f);
    }
    bm_geom_bvh_desc td = {.kind = BM_GEOM_PRIM_TRIS, .n_prims = nt};
    bm_geom_bvh_desc pd = {.kind = BM_GEOM_PRIM_POINTS_F3, .n_prims = np};
    bm_cpu_geom_bvh *tbvh = NULL, *pbvh = NULL;
    CHECK(bm_cpu_geom_bvh_create(&td, tris, NULL, &tbvh, NULL) == BM_OK,
          "tsan tbvh");
    CHECK(bm_cpu_geom_bvh_create(&pd, pts, NULL, &pbvh, NULL) == BM_OK,
          "tsan pbvh");

    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (cpu_tsan_arg){tbvh, pbvh, rays, qs, nr, nq, i};
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
    }
    bm_cpu_geom_bvh_free(tbvh);
    bm_cpu_geom_bvh_free(pbvh);
    free(tris);
    free(rays);
    free(pts);
    free(qs);
}

// ---------------------------------------------------------------------------
// Hardware GPU, Hetero, Private-Buffer, Offset Canary, & TSan Suite
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes,
                                 const void *init)
{
    id<MTLBuffer> b = [dev newBufferWithLength:(bytes > 0u ? bytes : 16u)
                                       options:MTLResourceStorageModeShared];
    if (init != NULL && bytes > 0u) {
        memcpy(b.contents, init, bytes);
    }
    return b;
}

static id<MTLBuffer> make_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  size_t bytes, const void *init)
{
    id<MTLBuffer> p = [dev newBufferWithLength:(bytes > 0u ? bytes : 16u)
                                       options:MTLResourceStorageModePrivate];
    if (init != NULL && bytes > 0u) {
        id<MTLBuffer> s = make_shared(dev, bytes, init);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:s
              sourceOffset:0
                  toBuffer:p
         destinationOffset:0
                      size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return p;
}

static void readback_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> priv, size_t off, void *dst,
                             size_t bytes)
{
    id<MTLBuffer> s = [dev newBufferWithLength:bytes
                                       options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv
          sourceOffset:off
              toBuffer:s
     destinationOffset:0
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, s.contents, bytes);
}

static void test_hw_gpu_hetero_parity_and_splits(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_geom *g_gpu = NULL, *g_het = NULL, *g_cpu = NULL, *g_auto = NULL;
    CHECK(bm_gpu_geom_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GEOM_GPU, &g_gpu, msg, sizeof msg) == BM_OK,
          "create GPU: %s", msg);
    CHECK(bm_gpu_geom_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GEOM_HETERO, &g_het, msg, sizeof msg) == BM_OK,
          "create HETERO: %s", msg);
    CHECK(bm_gpu_geom_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GEOM_CPU, &g_cpu, msg, sizeof msg) == BM_OK,
          "create CPU: %s", msg);
    CHECK(bm_gpu_geom_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GEOM_AUTO, &g_auto, msg, sizeof msg) == BM_OK,
          "create AUTO: %s", msg);

    // 1. Triangle BVH build/rebuild/refit + raycast/anyhit across odd sizes
    //    and extreme pinned hetero splits (0.01 / 0.99) + adaptive reuse.
    const uint32_t nt = 8193u;
    const uint32_t odd_rays[] = {1u, 7u, 15u, 31u, 65u, 131u, 1023u, 4099u};
    bm_geom_tri *tris = (bm_geom_tri *)malloc((size_t)nt * sizeof(*tris));
    gen_mesh_tris(nt, 31415ull, tris);
    id<MTLBuffer> tris_b = make_shared(dev, (size_t)nt * sizeof(*tris), tris);

    bm_geom_bvh_desc td = {.kind = BM_GEOM_PRIM_TRIS, .n_prims = nt};
    bm_gpu_geom_bvh *tb_gpu = NULL, *tb_het = NULL, *tb_cpu = NULL,
                    *tb_auto = NULL;
    bm_geom_info ginfo;
    CHECK(bm_gpu_geom_bvh_create(g_gpu, &td, (__bridge void *)tris_b, NULL,
                                 &tb_gpu, &ginfo) == BM_OK,
          "gpu tri bvh create");
    CHECK(ginfo.gpu_ns > 0.0 && ginfo.n_prims == nt, "gpu bvh info");
    CHECK(bm_gpu_geom_bvh_create(g_het, &td, (__bridge void *)tris_b, NULL,
                                 &tb_het, NULL) == BM_OK,
          "het tri bvh create");
    CHECK(bm_gpu_geom_bvh_create(g_cpu, &td, (__bridge void *)tris_b, NULL,
                                 &tb_cpu, NULL) == BM_OK,
          "cpu tri bvh create");
    CHECK(bm_gpu_geom_bvh_create(g_auto, &td, (__bridge void *)tris_b, NULL,
                                 &tb_auto, NULL) == BM_OK,
          "auto tri bvh create");

    // Verify rebuild & refit on GPU.
    CHECK(bm_gpu_geom_bvh_rebuild(g_gpu, tb_gpu, (__bridge void *)tris_b, NULL,
                                  NULL) == BM_OK,
          "gpu tri bvh rebuild");

    for (size_t ri = 0u; ri < sizeof(odd_rays) / sizeof(odd_rays[0]); ri++) {
        const uint32_t nr = odd_rays[ri];
        bm_geom_ray *rays = (bm_geom_ray *)malloc((size_t)nr * sizeof(*rays));
        gen_rays(nr, 40000ull + nr, rays);
        id<MTLBuffer> rays_b =
            make_shared(dev, (size_t)nr * sizeof(*rays), rays);
        id<MTLBuffer> hits_cpu_b =
            make_shared(dev, (size_t)nr * sizeof(bm_geom_hit), NULL);
        id<MTLBuffer> hits_gpu_b =
            make_shared(dev, (size_t)nr * sizeof(bm_geom_hit), NULL);
        id<MTLBuffer> hits_het_b =
            make_shared(dev, (size_t)nr * sizeof(bm_geom_hit), NULL);
        id<MTLBuffer> mask_cpu_b =
            make_shared(dev, (size_t)nr * sizeof(uint32_t), NULL);
        id<MTLBuffer> mask_het_b =
            make_shared(dev, (size_t)nr * sizeof(uint32_t), NULL);

        CHECK(bm_gpu_geom_raycast(g_cpu, tb_cpu, nr, (__bridge void *)rays_b,
                                  (__bridge void *)hits_cpu_b, NULL,
                                  NULL) == BM_OK,
              "cpu raycast nr=%u", nr);
        CHECK(bm_gpu_geom_raycast(g_gpu, tb_gpu, nr, (__bridge void *)rays_b,
                                  (__bridge void *)hits_gpu_b, NULL,
                                  NULL) == BM_OK,
              "gpu raycast nr=%u", nr);
        CHECK(bm_gpu_geom_anyhit(g_cpu, tb_cpu, nr, (__bridge void *)rays_b,
                                 (__bridge void *)mask_cpu_b, NULL,
                                 NULL) == BM_OK,
              "cpu anyhit nr=%u", nr);

        const bm_geom_hit *hc = (const bm_geom_hit *)hits_cpu_b.contents;
        const bm_geom_hit *hg = (const bm_geom_hit *)hits_gpu_b.contents;
        for (uint32_t r = 0u; r < nr; r++) {
            CHECK(hg[r].tri_idx == hc[r].tri_idx,
                  "gpu==cpu raycast nr=%u r=%u gpu=%u cpu=%u", nr, r,
                  hg[r].tri_idx, hc[r].tri_idx);
            if (hc[r].tri_idx != BM_GEOM_INVALID_IDX) {
                CHECK(fabsf(hg[r].t - hc[r].t) <= 1e-4f * (1.0f + fabsf(hc[r].t)),
                      "gpu==cpu t nr=%u r=%u", nr, r);
            }
        }

        // Test extreme pinned splits 0.01 and 0.99 plus adaptive cal_wait.
        const float splits[3] = {0.01f, 0.99f, 0.0f};
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_geom_set_split(g_het, splits[si]) == BM_OK,
                  "set split %.2f", splits[si]);
            const int reps = (splits[si] == 0.0f && nr >= 1023u) ? 6 : 1;
            for (int rep = 0; rep < reps; rep++) {
                memset(hits_het_b.contents, 0xCC,
                       (size_t)nr * sizeof(bm_geom_hit));
                memset(mask_het_b.contents, 0xCC,
                       (size_t)nr * sizeof(uint32_t));
                CHECK(bm_gpu_geom_raycast(g_het, tb_het, nr,
                                          (__bridge void *)rays_b,
                                          (__bridge void *)hits_het_b, NULL,
                                          NULL) == BM_OK,
                      "het raycast nr=%u sp=%.2f", nr, splits[si]);
                CHECK(bm_gpu_geom_anyhit(g_het, tb_het, nr,
                                         (__bridge void *)rays_b,
                                         (__bridge void *)mask_het_b, NULL,
                                         NULL) == BM_OK,
                      "het anyhit nr=%u sp=%.2f", nr, splits[si]);
                const bm_geom_hit *hh =
                    (const bm_geom_hit *)hits_het_b.contents;
                for (uint32_t r = 0u; r < nr; r++) {
                    CHECK(hh[r].tri_idx == hc[r].tri_idx,
                          "het==cpu ray nr=%u sp=%.2f r=%u", nr, splits[si], r);
                }
                CHECK(memcmp(mask_het_b.contents, mask_cpu_b.contents,
                             (size_t)nr * sizeof(uint32_t)) == 0,
                      "het==cpu anyhit nr=%u sp=%.2f", nr, splits[si]);
            }
        }
        free(rays);
    }

    // 2. Point-cloud 1-NN, radius_count, & ICP GPU/CPU/HETERO parity + splits.
    const uint32_t np = 8193u;
    const uint32_t nq = 4099u;
    float *pts = (float *)malloc((size_t)np * 3u * sizeof(float));
    float *qs = (float *)malloc((size_t)nq * 3u * sizeof(float));
    uint64_t s = 55555ull;
    for (uint32_t i = 0u; i < np * 3u; i++) {
        pts[i] = rng_f(&s, -8.0f, 8.0f);
    }
    for (uint32_t i = 0u; i < nq * 3u; i++) {
        qs[i] = rng_f(&s, -8.5f, 8.5f);
    }
    id<MTLBuffer> pts_b = make_shared(dev, (size_t)np * 3u * 4u, pts);
    id<MTLBuffer> qs_b = make_shared(dev, (size_t)nq * 3u * 4u, qs);
    id<MTLBuffer> idx_cpu_b = make_shared(dev, (size_t)nq * 4u, NULL);
    id<MTLBuffer> idx_gpu_b = make_shared(dev, (size_t)nq * 4u, NULL);
    id<MTLBuffer> idx_het_b = make_shared(dev, (size_t)nq * 4u, NULL);
    id<MTLBuffer> d2_cpu_b = make_shared(dev, (size_t)nq * 4u, NULL);
    id<MTLBuffer> d2_gpu_b = make_shared(dev, (size_t)nq * 4u, NULL);
    id<MTLBuffer> d2_het_b = make_shared(dev, (size_t)nq * 4u, NULL);
    id<MTLBuffer> cnt_cpu_b = make_shared(dev, (size_t)nq * 4u, NULL);
    id<MTLBuffer> cnt_gpu_b = make_shared(dev, (size_t)nq * 4u, NULL);
    id<MTLBuffer> cnt_het_b = make_shared(dev, (size_t)nq * 4u, NULL);

    bm_geom_bvh_desc pd = {.kind = BM_GEOM_PRIM_POINTS_F3, .n_prims = np};
    bm_gpu_geom_bvh *pb_gpu = NULL, *pb_het = NULL, *pb_cpu = NULL;
    CHECK(bm_gpu_geom_bvh_create(g_gpu, &pd, (__bridge void *)pts_b, NULL,
                                 &pb_gpu, NULL) == BM_OK,
          "gpu pt bvh");
    CHECK(bm_gpu_geom_bvh_create(g_het, &pd, (__bridge void *)pts_b, NULL,
                                 &pb_het, NULL) == BM_OK,
          "het pt bvh");
    CHECK(bm_gpu_geom_bvh_create(g_cpu, &pd, (__bridge void *)pts_b, NULL,
                                 &pb_cpu, NULL) == BM_OK,
          "cpu pt bvh");

    CHECK(bm_gpu_geom_point_nn(g_cpu, pb_cpu, nq, (__bridge void *)qs_b,
                               BM_GEOM_PRIM_POINTS_F3,
                               (__bridge void *)idx_cpu_b,
                               (__bridge void *)d2_cpu_b, NULL, NULL) == BM_OK,
          "cpu nn");
    CHECK(bm_gpu_geom_point_nn(g_gpu, pb_gpu, nq, (__bridge void *)qs_b,
                               BM_GEOM_PRIM_POINTS_F3,
                               (__bridge void *)idx_gpu_b,
                               (__bridge void *)d2_gpu_b, NULL, NULL) == BM_OK,
          "gpu nn");
    CHECK(memcmp(idx_cpu_b.contents, idx_gpu_b.contents, (size_t)nq * 4u) == 0,
          "gpu==cpu point_nn bit-exact idx");
    // Also test best_dist_sq == NULL path on GPU.
    CHECK(bm_gpu_geom_point_nn(g_gpu, pb_gpu, nq, (__bridge void *)qs_b,
                               BM_GEOM_PRIM_POINTS_F3,
                               (__bridge void *)idx_gpu_b, NULL, NULL,
                               NULL) == BM_OK,
          "gpu nn dist=NULL");
    CHECK(memcmp(idx_cpu_b.contents, idx_gpu_b.contents, (size_t)nq * 4u) == 0,
          "gpu nn dist=NULL bit-exact");

    CHECK(bm_gpu_geom_radius_count(g_cpu, pb_cpu, nq, (__bridge void *)qs_b,
                                   BM_GEOM_PRIM_POINTS_F3, 2.5f,
                                   (__bridge void *)cnt_cpu_b, NULL,
                                   NULL) == BM_OK,
          "cpu rad");
    CHECK(bm_gpu_geom_radius_count(g_gpu, pb_gpu, nq, (__bridge void *)qs_b,
                                   BM_GEOM_PRIM_POINTS_F3, 2.5f,
                                   (__bridge void *)cnt_gpu_b, NULL,
                                   NULL) == BM_OK,
          "gpu rad");
    CHECK(memcmp(cnt_cpu_b.contents, cnt_gpu_b.contents, (size_t)nq * 4u) == 0,
          "gpu==cpu radius_count bit-exact");

    const float psplits[3] = {0.01f, 0.99f, 0.0f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_geom_set_split(g_het, psplits[si]) == BM_OK, "set psplit");
        const int reps = (psplits[si] == 0.0f) ? 6 : 1;
        for (int rep = 0; rep < reps; rep++) {
            CHECK(bm_gpu_geom_point_nn(g_het, pb_het, nq, (__bridge void *)qs_b,
                                       BM_GEOM_PRIM_POINTS_F3,
                                       (__bridge void *)idx_het_b,
                                       (__bridge void *)d2_het_b, NULL,
                                       NULL) == BM_OK,
                  "het nn");
            CHECK(memcmp(idx_cpu_b.contents, idx_het_b.contents,
                         (size_t)nq * 4u) == 0,
                  "het==cpu nn sp=%.2f", psplits[si]);
            CHECK(bm_gpu_geom_radius_count(
                      g_het, pb_het, nq, (__bridge void *)qs_b,
                      BM_GEOM_PRIM_POINTS_F3, 2.5f, (__bridge void *)cnt_het_b,
                      NULL, NULL) == BM_OK,
                  "het rad");
            CHECK(memcmp(cnt_cpu_b.contents, cnt_het_b.contents,
                         (size_t)nq * 4u) == 0,
                  "het==cpu rad sp=%.2f", psplits[si]);
        }
    }

    // 3. GPU & HETERO ICP recovery parity.
    {
        float R_true[9];
        make_rot_zyx(0.18, -0.14, 0.12, R_true);
        const float t_true[3] = {0.35f, -0.25f, 0.45f};
        float *dst = (float *)malloc((size_t)nq * 3u * 4u);
        for (uint32_t i = 0u; i < nq; i++) {
            float x = qs[3u * i + 0u], y = qs[3u * i + 1u], z = qs[3u * i + 2u];
            dst[3u * i + 0u] = R_true[0] * x + R_true[1] * y + R_true[2] * z + t_true[0];
            dst[3u * i + 1u] = R_true[3] * x + R_true[4] * y + R_true[5] * z + t_true[1];
            dst[3u * i + 2u] = R_true[6] * x + R_true[7] * y + R_true[8] * z + t_true[2];
        }
        id<MTLBuffer> dst_b = make_shared(dev, (size_t)nq * 3u * 4u, dst);
        bm_geom_bvh_desc idesc = {.kind = BM_GEOM_PRIM_POINTS_F3, .n_prims = nq};
        bm_gpu_geom_bvh *ib_gpu = NULL, *ib_het = NULL;
        CHECK(bm_gpu_geom_bvh_create(g_gpu, &idesc, (__bridge void *)dst_b,
                                     NULL, &ib_gpu, NULL) == BM_OK,
              "icp gpu tbvh");
        CHECK(bm_gpu_geom_bvh_create(g_het, &idesc, (__bridge void *)dst_b,
                                     NULL, &ib_het, NULL) == BM_OK,
              "icp het tbvh");

        bm_geom_icp_params ip = {.max_iters = 25u,
                                 .flags = BM_GEOM_ICP_FIXED_ITERS};
        bm_geom_icp_info rg, rh, rc;
        CHECK(bm_gpu_geom_icp_fit(g_gpu, ib_gpu, nq, (__bridge void *)qs_b,
                                  NULL, NULL, &ip, &rg) == BM_OK,
              "gpu icp fit");
        CHECK(bm_gpu_geom_set_split(g_het, 0.0f) == BM_OK, "het icp auto");
        CHECK(bm_gpu_geom_icp_fit(g_het, ib_het, nq, (__bridge void *)qs_b,
                                  NULL, NULL, &ip, &rh) == BM_OK,
              "het icp fit");
        CHECK(bm_gpu_geom_icp_fit(g_cpu, ib_het, nq, (__bridge void *)qs_b,
                                  NULL, NULL, &ip, &rc) == BM_OK,
              "cpu icp fit");
        CHECK(fabs(det3x3_f(rg.R) - 1.0) < 1e-5 && rg.rmse < 1e-3,
              "gpu icp exact det=%f rmse=%g", det3x3_f(rg.R), rg.rmse);
        CHECK(fabs(det3x3_f(rh.R) - 1.0) < 1e-5 && rh.rmse < 1e-3,
              "het icp exact det=%f rmse=%g", det3x3_f(rh.R), rh.rmse);
        for (int i = 0; i < 9; i++) {
            CHECK(fabsf(rg.R[i] - rc.R[i]) < 1e-4f, "gpu==cpu icp R[%d]", i);
            CHECK(fabsf(rh.R[i] - rc.R[i]) < 1e-4f, "het==cpu icp R[%d]", i);
        }
        bm_gpu_geom_bvh_free(ib_gpu);
        bm_gpu_geom_bvh_free(ib_het);
        free(dst);
    }

    // 4. GPU Duplicate-Morton stress (N = 4097 identical centroids).
    {
        const uint32_t nd = 4097u;
        float *dp = (float *)calloc((size_t)nd * 3u, sizeof(float));
        id<MTLBuffer> dp_b = make_shared(dev, (size_t)nd * 3u * 4u, dp);
        bm_geom_bvh_desc dd = {.kind = BM_GEOM_PRIM_POINTS_F3,
                               .n_prims = nd,
                               .leaf_size = 1u};
        bm_gpu_geom_bvh *db = NULL;
        CHECK(bm_gpu_geom_bvh_create(g_gpu, &dd, (__bridge void *)dp_b, NULL,
                                     &db, NULL) == BM_OK,
              "gpu dup morton bvh");
        float q0[3] = {1.0f, 0.0f, 0.0f};
        id<MTLBuffer> q0_b = make_shared(dev, 12u, q0);
        id<MTLBuffer> i0_b = make_shared(dev, 4u, NULL);
        id<MTLBuffer> c0_b = make_shared(dev, 4u, NULL);
        CHECK(bm_gpu_geom_point_nn(g_gpu, db, 1u, (__bridge void *)q0_b,
                                   BM_GEOM_PRIM_POINTS_F3,
                                   (__bridge void *)i0_b, NULL, NULL,
                                   NULL) == BM_OK,
              "gpu dup nn");
        CHECK(bm_gpu_geom_radius_count(g_gpu, db, 1u, (__bridge void *)q0_b,
                                       BM_GEOM_PRIM_POINTS_F3, 1.5f,
                                       (__bridge void *)c0_b, NULL,
                                       NULL) == BM_OK,
              "gpu dup rad");
        CHECK(*(const uint32_t *)i0_b.contents == 0u,
              "gpu dup nn lowest idx tie-break");
        CHECK(*(const uint32_t *)c0_b.contents == nd,
              "gpu dup rad count == %u", nd);
        bm_gpu_geom_bvh_free(db);
        free(dp);
    }

    bm_gpu_geom_bvh_free(tb_gpu);
    bm_gpu_geom_bvh_free(tb_het);
    bm_gpu_geom_bvh_free(tb_cpu);
    bm_gpu_geom_bvh_free(tb_auto);
    bm_gpu_geom_bvh_free(pb_gpu);
    bm_gpu_geom_bvh_free(pb_het);
    bm_gpu_geom_bvh_free(pb_cpu);
    bm_gpu_geom_free(g_gpu);
    bm_gpu_geom_free(g_het);
    bm_gpu_geom_free(g_cpu);
    bm_gpu_geom_free(g_auto);
    free(tris);
    free(pts);
    free(qs);
}

static void test_hw_encode_canaries_and_private_matrix(id<MTLDevice> dev,
                                                       id<MTLCommandQueue> q)
{
    bm_gpu_geom *g_gpu = NULL, *g_het = NULL, *g_cpu = NULL, *g_auto = NULL;
    CHECK(bm_gpu_geom_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GEOM_GPU, &g_gpu, NULL, 0u) == BM_OK,
          "enc create gpu");
    CHECK(bm_gpu_geom_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GEOM_HETERO, &g_het, NULL, 0u) == BM_OK,
          "enc create het");
    CHECK(bm_gpu_geom_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GEOM_CPU, &g_cpu, NULL, 0u) == BM_OK,
          "enc create cpu");
    CHECK(bm_gpu_geom_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GEOM_AUTO, &g_auto, NULL, 0u) == BM_OK,
          "enc create auto");

    const uint32_t nt = 128u, nr = 97u, np = 128u, nq = 97u;
    bm_geom_tri *tris = (bm_geom_tri *)malloc((size_t)nt * sizeof(*tris));
    bm_geom_ray *rays = (bm_geom_ray *)malloc((size_t)nr * sizeof(*rays));
    float *pts = (float *)malloc((size_t)np * 3u * 4u);
    float *qs = (float *)malloc((size_t)nq * 3u * 4u);
    gen_mesh_tris(nt, 1234ull, tris);
    gen_rays(nr, 5678ull, rays);
    uint64_t s = 9999ull;
    for (uint32_t i = 0u; i < np * 3u; i++) {
        pts[i] = rng_f(&s, -4.0f, 4.0f);
    }
    for (uint32_t i = 0u; i < nq * 3u; i++) {
        qs[i] = rng_f(&s, -4.0f, 4.0f);
    }

    // 1. Single-CB chained _encode with non-zero byte offsets & 0xA5 canaries.
    const size_t pad = 256u;
    id<MTLBuffer> t_buf = make_shared(dev, pad + nt * sizeof(*tris) + pad, NULL);
    memset(t_buf.contents, 0xA5, t_buf.length);
    memcpy((uint8_t *)t_buf.contents + pad, tris, nt * sizeof(*tris));

    id<MTLBuffer> r_buf = make_shared(dev, pad + nr * sizeof(*rays) + pad, NULL);
    memset(r_buf.contents, 0xA5, r_buf.length);
    memcpy((uint8_t *)r_buf.contents + pad, rays, nr * sizeof(*rays));

    id<MTLBuffer> h_buf =
        make_shared(dev, pad + nr * sizeof(bm_geom_hit) + pad, NULL);
    memset(h_buf.contents, 0xA5, h_buf.length);

    id<MTLBuffer> m_buf =
        make_shared(dev, pad + nr * sizeof(uint32_t) + pad, NULL);
    memset(m_buf.contents, 0xA5, m_buf.length);

    id<MTLBuffer> t_plain = make_shared(dev, nt * sizeof(*tris), tris);
    bm_geom_bvh_desc td = {.kind = BM_GEOM_PRIM_TRIS, .n_prims = nt};
    bm_gpu_geom_bvh *tb = NULL;
    CHECK(bm_gpu_geom_bvh_create(g_gpu, &td, (__bridge void *)t_plain, NULL,
                                 &tb, NULL) == BM_OK,
          "canary tri bvh");

    // Shift tris in t_buf + pad, chain refit_encode + raycast_encode + anyhit_encode!
    bm_geom_tri *tris_shift = (bm_geom_tri *)malloc((size_t)nt * sizeof(*tris));
    for (uint32_t i = 0u; i < nt; i++) {
        tris_shift[i] = tris[i];
        for (int a = 0; a < 3; a++) {
            tris_shift[i].v0[a] += 0.5f;
            tris_shift[i].v1[a] += 0.5f;
            tris_shift[i].v2[a] += 0.5f;
        }
    }
    memcpy((uint8_t *)t_buf.contents + pad, tris_shift, nt * sizeof(*tris));

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_geom_bvh_refit_encode(g_gpu, (__bridge void *)cb, tb,
                                       (__bridge void *)t_buf, pad, NULL,
                                       0u) == BM_OK,
          "chain refit_encode");
    CHECK(bm_gpu_geom_raycast_encode(g_gpu, (__bridge void *)cb, tb, nr,
                                     (__bridge void *)r_buf, pad,
                                     (__bridge void *)h_buf, pad,
                                     NULL) == BM_OK,
          "chain raycast_encode");
    CHECK(bm_gpu_geom_anyhit_encode(g_gpu, (__bridge void *)cb, tb, nr,
                                    (__bridge void *)r_buf, pad,
                                    (__bridge void *)m_buf, pad,
                                    NULL) == BM_OK,
          "chain anyhit_encode");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained tri CB ok");

    const uint8_t *hb = (const uint8_t *)h_buf.contents;
    const uint8_t *mb = (const uint8_t *)m_buf.contents;
    for (size_t i = 0u; i < pad; i++) {
        CHECK(hb[i] == 0xA5u && hb[pad + nr * sizeof(bm_geom_hit) + i] == 0xA5u,
              "hits canary untouched");
        CHECK(mb[i] == 0xA5u && mb[pad + nr * sizeof(uint32_t) + i] == 0xA5u,
              "mask canary untouched");
    }
    const bm_geom_hit *hout = (const bm_geom_hit *)(hb + pad);
    const uint32_t *mout = (const uint32_t *)(mb + pad);
    for (uint32_t r = 0u; r < nr; r++) {
        bm_geom_hit ref = ref_raycast_d(tris_shift, nt, &rays[r], 0);
        CHECK(hout[r].tri_idx == ref.tri_idx, "chained ray r=%u", r);
        CHECK(mout[r] == (ref.tri_idx != BM_GEOM_INVALID_IDX ? 1u : 0u),
              "chained anyhit r=%u", r);
    }

    // Point-cloud single-CB chaining with 0xA5 canaries.
    id<MTLBuffer> p_plain = make_shared(dev, np * 3u * 4u, pts);
    id<MTLBuffer> q_buf = make_shared(dev, pad + nq * 3u * 4u + pad, NULL);
    memset(q_buf.contents, 0xA5, q_buf.length);
    memcpy((uint8_t *)q_buf.contents + pad, qs, nq * 3u * 4u);
    id<MTLBuffer> i_buf = make_shared(dev, pad + nq * 4u + pad, NULL);
    id<MTLBuffer> d_buf = make_shared(dev, pad + nq * 4u + pad, NULL);
    id<MTLBuffer> c_buf = make_shared(dev, pad + nq * 4u + pad, NULL);
    memset(i_buf.contents, 0xA5, i_buf.length);
    memset(d_buf.contents, 0xA5, d_buf.length);
    memset(c_buf.contents, 0xA5, c_buf.length);

    bm_geom_bvh_desc pd = {.kind = BM_GEOM_PRIM_POINTS_F3, .n_prims = np};
    bm_gpu_geom_bvh *pb = NULL;
    CHECK(bm_gpu_geom_bvh_create(g_gpu, &pd, (__bridge void *)p_plain, NULL,
                                 &pb, NULL) == BM_OK,
          "canary pt bvh");
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_geom_point_nn_encode(
              g_gpu, (__bridge void *)cb2, pb, nq, (__bridge void *)q_buf, pad,
              BM_GEOM_PRIM_POINTS_F3, (__bridge void *)i_buf, pad,
              (__bridge void *)d_buf, pad, NULL) == BM_OK,
          "chain nn_encode");
    CHECK(bm_gpu_geom_radius_count_encode(
              g_gpu, (__bridge void *)cb2, pb, nq, (__bridge void *)q_buf, pad,
              BM_GEOM_PRIM_POINTS_F3, 2.0f, (__bridge void *)c_buf, pad,
              NULL) == BM_OK,
          "chain rad_encode");
    [cb2 commit];
    [cb2 waitUntilCompleted];
    CHECK(cb2.status == MTLCommandBufferStatusCompleted, "chained pt CB ok");

    const uint8_t *ib = (const uint8_t *)i_buf.contents;
    const uint8_t *db = (const uint8_t *)d_buf.contents;
    const uint8_t *cb_u = (const uint8_t *)c_buf.contents;
    for (size_t i = 0u; i < pad; i++) {
        CHECK(ib[i] == 0xA5u && ib[pad + nq * 4u + i] == 0xA5u, "idx canary");
        CHECK(db[i] == 0xA5u && db[pad + nq * 4u + i] == 0xA5u, "dist canary");
        CHECK(cb_u[i] == 0xA5u && cb_u[pad + nq * 4u + i] == 0xA5u,
              "cnt canary");
    }
    const uint32_t *iout = (const uint32_t *)(ib + pad);
    const uint32_t *cout = (const uint32_t *)(cb_u + pad);
    for (uint32_t qi = 0u; qi < nq; qi++) {
        uint32_t ridx = 0u;
        double rd2 = 0.0;
        ref_point_nn_d(pts, np, &qs[3u * qi], &ridx, &rd2);
        CHECK(iout[qi] == ridx, "chain nn qi=%u", qi);
        CHECK(cout[qi] == ref_radius_count_d(pts, np, &qs[3u * qi], 2.0f),
              "chain rad qi=%u", qi);
    }

    // 2. Every-slot MTLStorageModePrivate matrix:
    //    CPU & HETERO MUST reject private on EVERY active slot (BM_ERR_ARG).
    //    GPU, AUTO, & _encode MUST accept private on EVERY active slot (BM_OK).
    id<MTLBuffer> priv_tris = make_private(dev, q, nt * sizeof(*tris), tris);
    id<MTLBuffer> priv_rays = make_private(dev, q, nr * sizeof(*rays), rays);
    id<MTLBuffer> priv_hits = make_private(dev, q, nr * sizeof(bm_geom_hit), NULL);
    id<MTLBuffer> priv_mask = make_private(dev, q, nr * sizeof(uint32_t), NULL);
    id<MTLBuffer> priv_pts = make_private(dev, q, np * 3u * 4u, pts);
    id<MTLBuffer> priv_qs = make_private(dev, q, nq * 3u * 4u, qs);
    id<MTLBuffer> priv_idx = make_private(dev, q, nq * 4u, NULL);
    id<MTLBuffer> priv_d2 = make_private(dev, q, nq * 4u, NULL);
    id<MTLBuffer> priv_cnt = make_private(dev, q, nq * 4u, NULL);

    id<MTLBuffer> sh_rays = make_shared(dev, nr * sizeof(*rays), rays);
    id<MTLBuffer> sh_hits = make_shared(dev, nr * sizeof(bm_geom_hit), NULL);
    id<MTLBuffer> sh_mask = make_shared(dev, nr * sizeof(uint32_t), NULL);
    id<MTLBuffer> sh_qs = make_shared(dev, nq * 3u * 4u, qs);
    id<MTLBuffer> sh_idx = make_shared(dev, nq * 4u, NULL);
    id<MTLBuffer> sh_d2 = make_shared(dev, nq * 4u, NULL);
    id<MTLBuffer> sh_cnt = make_shared(dev, nq * 4u, NULL);

    // Indexed private buffers too.
    float *iv = (float *)malloc((size_t)nt * 9u * 4u);
    uint32_t *ii = (uint32_t *)malloc((size_t)nt * 3u * 4u);
    for (uint32_t i = 0u; i < nt; i++) {
        memcpy(iv + i * 9u, &tris[i], 36u);
        ii[i * 3u + 0u] = i * 3u + 0u;
        ii[i * 3u + 1u] = i * 3u + 1u;
        ii[i * 3u + 2u] = i * 3u + 2u;
    }
    bm_geom_bvh_desc idesc = {.kind = BM_GEOM_PRIM_INDEXED_TRIS,
                              .n_prims = nt,
                              .n_vertices = nt * 3u,
                              .vertex_stride = 3u};
    id<MTLBuffer> sh_iv = make_shared(dev, nt * 9u * 4u, iv);
    id<MTLBuffer> sh_ii = make_shared(dev, nt * 3u * 4u, ii);
    id<MTLBuffer> priv_iv = make_private(dev, q, nt * 9u * 4u, iv);
    id<MTLBuffer> priv_ii = make_private(dev, q, nt * 3u * 4u, ii);

    bm_gpu_geom *reject_ctxs[2] = {g_cpu, g_het};
    for (int ci = 0; ci < 2; ci++) {
        bm_gpu_geom *c = reject_ctxs[ci];
        bm_gpu_geom_bvh *tmp = NULL;
        CHECK(bm_gpu_geom_bvh_create(c, &td, (__bridge void *)priv_tris, NULL,
                                     &tmp, NULL) == BM_ERR_ARG,
              "priv geom rejected ci=%d", ci);
        CHECK(bm_gpu_geom_bvh_create(c, &idesc, (__bridge void *)priv_iv,
                                     (__bridge void *)sh_ii, &tmp,
                                     NULL) == BM_ERR_ARG,
              "priv iv rejected ci=%d", ci);
        CHECK(bm_gpu_geom_bvh_create(c, &idesc, (__bridge void *)sh_iv,
                                     (__bridge void *)priv_ii, &tmp,
                                     NULL) == BM_ERR_ARG,
              "priv ii rejected ci=%d", ci);

        bm_gpu_geom_bvh *tb_ok = NULL, *pb_ok = NULL;
        CHECK(bm_gpu_geom_bvh_create(c, &td, (__bridge void *)t_plain, NULL,
                                     &tb_ok, NULL) == BM_OK,
              "shared tri bvh ci=%d", ci);
        CHECK(bm_gpu_geom_bvh_create(c, &pd, (__bridge void *)p_plain, NULL,
                                     &pb_ok, NULL) == BM_OK,
              "shared pt bvh ci=%d", ci);

        CHECK(bm_gpu_geom_bvh_refit(c, tb_ok, (__bridge void *)priv_tris, NULL,
                                    NULL) == BM_ERR_ARG,
              "priv refit rejected ci=%d", ci);
        CHECK(bm_gpu_geom_raycast(c, tb_ok, nr, (__bridge void *)priv_rays,
                                  (__bridge void *)sh_hits, NULL,
                                  NULL) == BM_ERR_ARG,
              "priv rays rejected ci=%d", ci);
        CHECK(bm_gpu_geom_raycast(c, tb_ok, nr, (__bridge void *)sh_rays,
                                  (__bridge void *)priv_hits, NULL,
                                  NULL) == BM_ERR_ARG,
              "priv hits rejected ci=%d", ci);
        CHECK(bm_gpu_geom_anyhit(c, tb_ok, nr, (__bridge void *)priv_rays,
                                 (__bridge void *)sh_mask, NULL,
                                 NULL) == BM_ERR_ARG,
              "priv anyhit rays rejected ci=%d", ci);
        CHECK(bm_gpu_geom_anyhit(c, tb_ok, nr, (__bridge void *)sh_rays,
                                 (__bridge void *)priv_mask, NULL,
                                 NULL) == BM_ERR_ARG,
              "priv anyhit mask rejected ci=%d", ci);
        CHECK(bm_gpu_geom_point_nn(c, pb_ok, nq, (__bridge void *)priv_qs,
                                   BM_GEOM_PRIM_POINTS_F3,
                                   (__bridge void *)sh_idx,
                                   (__bridge void *)sh_d2, NULL,
                                   NULL) == BM_ERR_ARG,
              "priv nn queries rejected ci=%d", ci);
        CHECK(bm_gpu_geom_point_nn(c, pb_ok, nq, (__bridge void *)sh_qs,
                                   BM_GEOM_PRIM_POINTS_F3,
                                   (__bridge void *)priv_idx,
                                   (__bridge void *)sh_d2, NULL,
                                   NULL) == BM_ERR_ARG,
              "priv nn idx rejected ci=%d", ci);
        CHECK(bm_gpu_geom_point_nn(c, pb_ok, nq, (__bridge void *)sh_qs,
                                   BM_GEOM_PRIM_POINTS_F3,
                                   (__bridge void *)sh_idx,
                                   (__bridge void *)priv_d2, NULL,
                                   NULL) == BM_ERR_ARG,
              "priv nn d2 rejected ci=%d", ci);
        CHECK(bm_gpu_geom_radius_count(c, pb_ok, nq, (__bridge void *)priv_qs,
                                       BM_GEOM_PRIM_POINTS_F3, 2.0f,
                                       (__bridge void *)sh_cnt, NULL,
                                       NULL) == BM_ERR_ARG,
              "priv rad queries rejected ci=%d", ci);
        CHECK(bm_gpu_geom_radius_count(c, pb_ok, nq, (__bridge void *)sh_qs,
                                       BM_GEOM_PRIM_POINTS_F3, 2.0f,
                                       (__bridge void *)priv_cnt, NULL,
                                       NULL) == BM_ERR_ARG,
              "priv rad cnt rejected ci=%d", ci);
        bm_geom_icp_info ires;
        CHECK(bm_gpu_geom_icp_step(c, pb_ok, nq, (__bridge void *)priv_qs, NULL,
                                   NULL, NULL, &ires) == BM_ERR_ARG,
              "priv icp src rejected ci=%d", ci);
        bm_gpu_geom_bvh_free(tb_ok);
        bm_gpu_geom_bvh_free(pb_ok);
    }

    // GPU and AUTO accept MTLStorageModePrivate cleanly on EVERY active slot!
    bm_gpu_geom *accept_ctxs[2] = {g_gpu, g_auto};
    for (int ci = 0; ci < 2; ci++) {
        bm_gpu_geom *c = accept_ctxs[ci];
        bm_gpu_geom_bvh *tb_p = NULL, *pb_p = NULL;
        CHECK(bm_gpu_geom_bvh_create(c, &td, (__bridge void *)priv_tris, NULL,
                                     &tb_p, NULL) == BM_OK,
              "priv tri create ok ci=%d", ci);
        CHECK(bm_gpu_geom_bvh_refit(c, tb_p, (__bridge void *)priv_tris, NULL,
                                    NULL) == BM_OK,
              "priv tri refit ok ci=%d", ci);
        CHECK(bm_gpu_geom_raycast(c, tb_p, nr, (__bridge void *)priv_rays,
                                  (__bridge void *)priv_hits, NULL,
                                  NULL) == BM_OK,
              "priv raycast ok ci=%d", ci);
        CHECK(bm_gpu_geom_anyhit(c, tb_p, nr, (__bridge void *)priv_rays,
                                 (__bridge void *)priv_mask, NULL,
                                 NULL) == BM_OK,
              "priv anyhit ok ci=%d", ci);

        bm_geom_hit *rb_hits =
            (bm_geom_hit *)malloc((size_t)nr * sizeof(*rb_hits));
        readback_private(dev, q, priv_hits, 0u, rb_hits,
                         nr * sizeof(*rb_hits));
        for (uint32_t r = 0u; r < nr; r++) {
            bm_geom_hit ref = ref_raycast_d(tris, nt, &rays[r], 0);
            CHECK(rb_hits[r].tri_idx == ref.tri_idx, "priv ray rb ci=%d r=%u",
                  ci, r);
        }
        free(rb_hits);

        CHECK(bm_gpu_geom_bvh_create(c, &pd, (__bridge void *)priv_pts, NULL,
                                     &pb_p, NULL) == BM_OK,
              "priv pt create ok ci=%d", ci);
        CHECK(bm_gpu_geom_point_nn(c, pb_p, nq, (__bridge void *)priv_qs,
                                   BM_GEOM_PRIM_POINTS_F3,
                                   (__bridge void *)priv_idx,
                                   (__bridge void *)priv_d2, NULL,
                                   NULL) == BM_OK,
              "priv nn ok ci=%d", ci);
        CHECK(bm_gpu_geom_radius_count(c, pb_p, nq, (__bridge void *)priv_qs,
                                       BM_GEOM_PRIM_POINTS_F3, 2.0f,
                                       (__bridge void *)priv_cnt, NULL,
                                       NULL) == BM_OK,
              "priv rad ok ci=%d", ci);
        bm_geom_icp_info ires;
        CHECK(bm_gpu_geom_icp_step(c, pb_p, nq, (__bridge void *)priv_qs, NULL,
                                   NULL, NULL, &ires) == BM_OK,
              "priv icp ok ci=%d", ci);
        CHECK(fabs(det3x3_f(ires.R) - 1.0) < 1e-5 && ires.inliers == nq,
              "priv icp valid ci=%d", ci);

        uint32_t *rb_idx = (uint32_t *)malloc((size_t)nq * 4u);
        readback_private(dev, q, priv_idx, 0u, rb_idx, nq * 4u);
        for (uint32_t qi = 0u; qi < nq; qi++) {
            uint32_t ridx = 0u;
            double rd2 = 0.0;
            ref_point_nn_d(pts, np, &qs[3u * qi], &ridx, &rd2);
            CHECK(rb_idx[qi] == ridx, "priv nn rb ci=%d qi=%u", ci, qi);
        }
        free(rb_idx);
        bm_gpu_geom_bvh_free(tb_p);
        bm_gpu_geom_bvh_free(pb_p);
    }

    // Dual AUTO BVH rebuilt/refit with private buffers drops stale CPU BVH,
    // and CPU-only BVH rejects private GPU rebuild cleanly with BM_ERR_ARG.
    {
        bm_gpu_geom_bvh *tb_cpu_only = NULL;
        CHECK(bm_gpu_geom_bvh_create(g_cpu, &td, (__bridge void *)t_plain, NULL,
                                     &tb_cpu_only, NULL) == BM_OK,
              "cpu-only bvh for priv rebuild check");
        CHECK(bm_gpu_geom_bvh_rebuild(g_gpu, tb_cpu_only,
                                      (__bridge void *)priv_tris, NULL,
                                      NULL) == BM_ERR_ARG,
              "gpu priv rebuild on cpu-only bvh rejected");
        bm_gpu_geom_bvh_free(tb_cpu_only);

        bm_gpu_geom_bvh *tb_dual = NULL;
        CHECK(bm_gpu_geom_bvh_create(g_auto, &td, (__bridge void *)t_plain,
                                     NULL, &tb_dual, NULL) == BM_OK,
              "auto dual bvh create");
        id<MTLBuffer> priv_shift =
            make_private(dev, q, nt * sizeof(*tris_shift), tris_shift);
        CHECK(bm_gpu_geom_bvh_refit(g_auto, tb_dual,
                                    (__bridge void *)priv_shift, NULL,
                                    NULL) == BM_OK,
              "auto dual bvh priv refit");
        // Subsequent small-ray AUTO query must route to updated GPU BVH, NOT
        // stale CPU BVH!
        CHECK(bm_gpu_geom_raycast(g_auto, tb_dual, nr, (__bridge void *)sh_rays,
                                  (__bridge void *)sh_hits, NULL,
                                  NULL) == BM_OK,
              "auto raycast after priv refit");
        const bm_geom_hit *ah = (const bm_geom_hit *)sh_hits.contents;
        for (uint32_t r = 0u; r < nr; r++) {
            bm_geom_hit ref = ref_raycast_d(tris_shift, nt, &rays[r], 0);
            CHECK(ah[r].tri_idx == ref.tri_idx,
                  "auto raycast post-priv-refit r=%u got=%u ref=%u", r,
                  ah[r].tri_idx, ref.tri_idx);
        }
        CHECK(bm_gpu_geom_bvh_rebuild(g_auto, tb_dual,
                                      (__bridge void *)priv_tris, NULL,
                                      NULL) == BM_OK,
              "auto bvh priv rebuild");
        CHECK(bm_gpu_geom_raycast(g_auto, tb_dual, nr, (__bridge void *)sh_rays,
                                  (__bridge void *)sh_hits, NULL,
                                  NULL) == BM_OK,
              "auto raycast after priv rebuild");
        for (uint32_t r = 0u; r < nr; r++) {
            bm_geom_hit ref = ref_raycast_d(tris, nt, &rays[r], 0);
            CHECK(ah[r].tri_idx == ref.tri_idx,
                  "auto raycast post-priv-rebuild r=%u got=%u ref=%u", r,
                  ah[r].tri_idx, ref.tri_idx);
        }
        bm_gpu_geom_bvh_free(tb_dual);
    }

    bm_gpu_geom_bvh_free(tb);
    bm_gpu_geom_bvh_free(pb);
    bm_gpu_geom_free(g_gpu);
    bm_gpu_geom_free(g_het);
    bm_gpu_geom_free(g_cpu);
    bm_gpu_geom_free(g_auto);
    free(tris);
    free(tris_shift);
    free(rays);
    free(pts);
    free(qs);
    free(iv);
    free(ii);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_geom *g_gpu;
    bm_gpu_geom *g_het;
    const bm_gpu_geom_bvh *tb;
    const bm_gpu_geom_bvh *pb;
    id<MTLBuffer> rays_b;
    id<MTLBuffer> qs_b;
    uint32_t nr;
    uint32_t nq;
} hw_tsan_arg;

static void *hw_tsan_worker(void *v)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)v;
        id<MTLBuffer> h_b =
            make_shared(a->dev, (size_t)a->nr * sizeof(bm_geom_hit), NULL);
        id<MTLBuffer> m_b =
            make_shared(a->dev, (size_t)a->nr * sizeof(uint32_t), NULL);
        id<MTLBuffer> i_b =
            make_shared(a->dev, (size_t)a->nq * sizeof(uint32_t), NULL);
        id<MTLBuffer> c_b =
            make_shared(a->dev, (size_t)a->nq * sizeof(uint32_t), NULL);

        for (int it = 0; it < 3; it++) {
            CHECK(bm_gpu_geom_raycast(a->g_het, a->tb, a->nr,
                                      (__bridge void *)a->rays_b,
                                      (__bridge void *)h_b, NULL,
                                      NULL) == BM_OK,
                  "hw tsan het raycast");
            CHECK(bm_gpu_geom_anyhit(a->g_gpu, a->tb, a->nr,
                                     (__bridge void *)a->rays_b,
                                     (__bridge void *)m_b, NULL,
                                     NULL) == BM_OK,
                  "hw tsan gpu anyhit");
            CHECK(bm_gpu_geom_point_nn(
                      a->g_het, a->pb, a->nq, (__bridge void *)a->qs_b,
                      BM_GEOM_PRIM_POINTS_F3, (__bridge void *)i_b, NULL, NULL,
                      NULL) == BM_OK,
                  "hw tsan het nn");
            CHECK(bm_gpu_geom_radius_count(
                      a->g_het, a->pb, a->nq, (__bridge void *)a->qs_b,
                      BM_GEOM_PRIM_POINTS_F3, 2.0f, (__bridge void *)c_b, NULL,
                      NULL) == BM_OK,
                  "hw tsan het rad");
            bm_geom_icp_params ip = {.max_iters = 2u,
                                     .flags = BM_GEOM_ICP_FIXED_ITERS};
            bm_geom_icp_info ires;
            CHECK(bm_gpu_geom_icp_fit(a->g_het, a->pb, a->nq,
                                      (__bridge void *)a->qs_b, NULL, NULL, &ip,
                                      &ires) == BM_OK,
                  "hw tsan het icp");
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            CHECK(bm_gpu_geom_raycast_encode(
                      a->g_gpu, (__bridge void *)cb, a->tb, a->nr,
                      (__bridge void *)a->rays_b, 0u, (__bridge void *)h_b, 0u,
                      NULL) == BM_OK,
                  "hw tsan encode raycast");
            CHECK(bm_gpu_geom_point_nn_encode(
                      a->g_gpu, (__bridge void *)cb, a->pb, a->nq,
                      (__bridge void *)a->qs_b, 0u, BM_GEOM_PRIM_POINTS_F3,
                      (__bridge void *)i_b, 0u, NULL, 0u, NULL) == BM_OK,
                  "hw tsan encode nn");
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    return NULL;
}

static void test_hw_tsan_4caller(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_geom *g_gpu = NULL, *g_het = NULL;
    CHECK(bm_gpu_geom_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GEOM_GPU, &g_gpu, NULL, 0u) == BM_OK,
          "hw tsan gpu");
    CHECK(bm_gpu_geom_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GEOM_HETERO, &g_het, NULL, 0u) == BM_OK,
          "hw tsan het");

    const uint32_t nt = 1024u, nr = 513u, np = 1024u, nq = 513u;
    bm_geom_tri *tris = (bm_geom_tri *)malloc((size_t)nt * sizeof(*tris));
    bm_geom_ray *rays = (bm_geom_ray *)malloc((size_t)nr * sizeof(*rays));
    float *pts = (float *)malloc((size_t)np * 3u * 4u);
    float *qs = (float *)malloc((size_t)nq * 3u * 4u);
    gen_mesh_tris(nt, 111ull, tris);
    gen_rays(nr, 222ull, rays);
    uint64_t s = 333ull;
    for (uint32_t i = 0u; i < np * 3u; i++) {
        pts[i] = rng_f(&s, -5.0f, 5.0f);
    }
    for (uint32_t i = 0u; i < nq * 3u; i++) {
        qs[i] = rng_f(&s, -5.0f, 5.0f);
    }
    id<MTLBuffer> tb_in = make_shared(dev, nt * sizeof(*tris), tris);
    id<MTLBuffer> rb_in = make_shared(dev, nr * sizeof(*rays), rays);
    id<MTLBuffer> pb_in = make_shared(dev, np * 3u * 4u, pts);
    id<MTLBuffer> qb_in = make_shared(dev, nq * 3u * 4u, qs);

    bm_geom_bvh_desc td = {.kind = BM_GEOM_PRIM_TRIS, .n_prims = nt};
    bm_geom_bvh_desc pd = {.kind = BM_GEOM_PRIM_POINTS_F3, .n_prims = np};
    bm_gpu_geom_bvh *tb = NULL, *pb = NULL;
    CHECK(bm_gpu_geom_bvh_create(g_het, &td, (__bridge void *)tb_in, NULL, &tb,
                                 NULL) == BM_OK,
          "hw tsan tb");
    CHECK(bm_gpu_geom_bvh_create(g_het, &pd, (__bridge void *)pb_in, NULL, &pb,
                                 NULL) == BM_OK,
          "hw tsan pb");

    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] =
            (hw_tsan_arg){dev, q, g_gpu, g_het, tb, pb, rb_in, qb_in, nr, nq};
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
    }

    bm_gpu_geom_bvh_free(tb);
    bm_gpu_geom_bvh_free(pb);
    bm_gpu_geom_free(g_gpu);
    bm_gpu_geom_free(g_het);
    free(tris);
    free(rays);
    free(pts);
    free(qs);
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
            test_hw_gpu_hetero_parity_and_splits(dev, q);
            test_hw_encode_canaries_and_private_matrix(dev, q);
            test_hw_tsan_4caller(dev, q);
            if (g_failures != 0) {
                fprintf(stderr, "geom_hw FAILED (%d failures)\n", g_failures);
                return 1;
            }
            printf("geom_hw OK\n");
            return 0;
        }

        test_validation();
        test_cpu_raycast_adversarial_and_random();
        test_cpu_points_and_icp();
        test_cpu_tsan_4thread();
        if (g_failures != 0) {
            fprintf(stderr, "test_geom FAILED (%d failures)\n", g_failures);
            return 1;
        }
        printf("test_geom OK\n");
        return 0;
    }
}
