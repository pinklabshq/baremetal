// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/pbr.h>

static int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static float rng_f01(uint64_t *s)
{
    return (float)(rng_next(s) >> 40) * (1.0f / 16777216.0f);
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n > 0u ? n : 1u);
    if (p == NULL) {
        fprintf(stderr, "test_pbr: out of memory (%zu bytes)\n", n);
        exit(2);
    }
    return p;
}

static void *xcalloc(size_t count, size_t size)
{
    void *p = calloc(count > 0u ? count : 1u, size > 0u ? size : 1u);
    if (p == NULL) {
        fprintf(stderr, "test_pbr: out of memory (%zu x %zu)\n", count, size);
        exit(2);
    }
    return p;
}

static bm_pbr_material mk_lambert(float r, float g, float b, float er, float eg,
                                  float eb)
{
    bm_pbr_material m;
    memset(&m, 0, sizeof m);
    m.albedo[0] = r;
    m.albedo[1] = g;
    m.albedo[2] = b;
    m.roughness = 0.5f;
    m.emission[0] = er;
    m.emission[1] = eg;
    m.emission[2] = eb;
    m.metallic = 0.0f;
    m.ior = 1.5f;
    m.type = BM_PBR_LAMBERT;
    return m;
}

static bm_pbr_material mk_ggx(float r, float g, float b, float alpha,
                              float metallic, uint32_t flags)
{
    bm_pbr_material m;
    memset(&m, 0, sizeof m);
    m.albedo[0] = r;
    m.albedo[1] = g;
    m.albedo[2] = b;
    m.roughness = alpha;
    m.metallic = metallic;
    m.ior = 1.5f;
    m.type = BM_PBR_GGX;
    m.flags = flags;
    return m;
}

static bm_pbr_material mk_mirror(float r, float g, float b)
{
    bm_pbr_material m;
    memset(&m, 0, sizeof m);
    m.albedo[0] = r;
    m.albedo[1] = g;
    m.albedo[2] = b;
    m.roughness = BM_PBR_MIN_ROUGHNESS;
    m.metallic = 1.0f;
    m.ior = 1.5f;
    m.type = BM_PBR_MIRROR;
    return m;
}

static bm_pbr_camera mk_cam(float ex, float ey, float ez, float tx, float ty,
                            float tz, float vfov)
{
    bm_pbr_camera c;
    memset(&c, 0, sizeof c);
    c.eye[0] = ex;
    c.eye[1] = ey;
    c.eye[2] = ez;
    c.target[0] = tx;
    c.target[1] = ty;
    c.target[2] = tz;
    c.up[1] = 1.0f;
    c.vfov = vfov;
    return c;
}

static void push_tri(float *tris, uint32_t *mats, uint32_t *cnt,
                     const float a[3], const float b[3], const float c[3],
                     uint32_t mat)
{
    const uint32_t idx = (*cnt)++;
    float *p = tris + (size_t)idx * 9u;
    memcpy(p + 0, a, 12u);
    memcpy(p + 3, b, 12u);
    memcpy(p + 6, c, 12u);
    if (mats != NULL) mats[idx] = mat;
}

static void push_quad(float *tris, uint32_t *mats, uint32_t *cnt,
                      const float a[3], const float b[3], const float c[3],
                      const float d[3], uint32_t mat)
{
    push_tri(tris, mats, cnt, a, b, c, mat);
    push_tri(tris, mats, cnt, a, c, d, mat);
}

static void push_box(float *tris, uint32_t *mats, uint32_t *cnt, float x0,
                     float y0, float z0, float x1, float y1, float z1,
                     uint32_t mat)
{
    const float v000[3] = {x0, y0, z0};
    const float v100[3] = {x1, y0, z0};
    const float v110[3] = {x1, y1, z0};
    const float v010[3] = {x0, y1, z0};
    const float v001[3] = {x0, y0, z1};
    const float v101[3] = {x1, y0, z1};
    const float v111[3] = {x1, y1, z1};
    const float v011[3] = {x0, y1, z1};
    push_quad(tris, mats, cnt, v000, v100, v110, v010, mat);
    push_quad(tris, mats, cnt, v001, v101, v111, v011, mat);
    push_quad(tris, mats, cnt, v000, v100, v101, v001, mat);
    push_quad(tris, mats, cnt, v010, v110, v111, v011, mat);
    push_quad(tris, mats, cnt, v000, v010, v011, v001, mat);
    push_quad(tris, mats, cnt, v100, v110, v111, v101, mat);
}

typedef struct host_scene {
    uint32_t n_tri;
    uint32_t n_nodes;
    uint32_t n_mat;
    uint32_t n_light;
    float *raw_tri;
    uint32_t *raw_mat;
    bm_pbr_bvh_node *nodes;
    bm_pbr_tri *tris;
    uint32_t *perm;
    bm_pbr_material *mats;
    bm_pbr_light *lights;
    float light_power;
    bm_pbr_scene s;
} host_scene;

static void host_scene_free(host_scene *hs)
{
    free(hs->raw_tri);
    free(hs->raw_mat);
    free(hs->nodes);
    free(hs->tris);
    free(hs->perm);
    free(hs->mats);
    free(hs->lights);
    memset(hs, 0, sizeof *hs);
}

static void host_scene_finalize(host_scene *hs, float env_r, float env_g,
                                float env_b)
{
    const uint32_t max_nodes = hs->n_tri > 1u ? hs->n_tri - 1u : 1u;
    hs->nodes = (bm_pbr_bvh_node *)xcalloc(max_nodes, sizeof(bm_pbr_bvh_node));
    hs->tris = (bm_pbr_tri *)xcalloc(hs->n_tri, sizeof(bm_pbr_tri));
    hs->perm = (uint32_t *)xcalloc(hs->n_tri, sizeof(uint32_t));
    CHECK(bm_cpu_pbr_build_bvh_f32(hs->n_tri, hs->raw_tri, hs->raw_mat,
                                   hs->nodes, hs->tris, hs->perm, &hs->n_nodes,
                                   NULL) == BM_OK,
          "finalize build_bvh");
    CHECK(bm_pbr_bvh_check(hs->n_tri, hs->raw_tri, hs->n_nodes, hs->nodes,
                           hs->tris, hs->perm, NULL) == BM_OK,
          "finalize bvh_check");
    uint32_t nl = 0u;
    float pw = 0.0f;
    CHECK(bm_pbr_lights_build(hs->n_tri, hs->raw_tri, hs->raw_mat, hs->n_mat,
                              hs->mats, NULL, 0u, &nl, &pw) == BM_OK,
          "finalize lights query");
    hs->n_light = nl;
    hs->light_power = pw;
    if (nl > 0u) {
        hs->lights = (bm_pbr_light *)xcalloc(nl, sizeof(bm_pbr_light));
        CHECK(bm_pbr_lights_build(hs->n_tri, hs->raw_tri, hs->raw_mat,
                                  hs->n_mat, hs->mats, hs->lights, nl, &nl,
                                  &pw) == BM_OK,
              "finalize lights build");
        hs->light_power = pw;
    }
    hs->s.n_tri = hs->n_tri;
    hs->s.n_nodes = hs->n_nodes;
    hs->s.n_mat = hs->n_mat;
    hs->s.n_light = hs->n_light;
    hs->s.nodes = hs->nodes;
    hs->s.tris = hs->tris;
    hs->s.mats = hs->mats;
    hs->s.lights = hs->lights;
    hs->s.light_power = hs->light_power;
    hs->s.env[0] = env_r;
    hs->s.env[1] = env_g;
    hs->s.env[2] = env_b;
}

// Builds a Cornell-style box with a light on the ceiling and two interior boxes.
static void make_cornell_scene(host_scene *hs, int symmetric, int glossy_box)
{
    memset(hs, 0, sizeof *hs);
    hs->n_mat = 6u;
    hs->mats = (bm_pbr_material *)xcalloc(hs->n_mat, sizeof(bm_pbr_material));
    hs->mats[0] = mk_lambert(0.75f, 0.75f, 0.75f, 0.0f, 0.0f, 0.0f); // white
    hs->mats[1] = symmetric ? mk_lambert(0.70f, 0.25f, 0.20f, 0.0f, 0.0f, 0.0f)
                            : mk_lambert(0.75f, 0.15f, 0.15f, 0.0f, 0.0f, 0.0f);
    hs->mats[2] = symmetric ? mk_lambert(0.70f, 0.25f, 0.20f, 0.0f, 0.0f, 0.0f)
                            : mk_lambert(0.15f, 0.75f, 0.15f, 0.0f, 0.0f, 0.0f);
    hs->mats[3] = mk_lambert(0.0f, 0.0f, 0.0f, 12.0f, 11.0f, 9.0f); // ceiling light
    hs->mats[4] = glossy_box ? mk_ggx(0.9f, 0.75f, 0.5f, 0.25f, 0.8f,
                                      BM_PBR_MAT_MULTISCATTER)
                             : mk_lambert(0.65f, 0.65f, 0.70f, 0.0f, 0.0f, 0.0f);
    hs->mats[5] = mk_ggx(0.8f, 0.8f, 0.85f, 0.35f, 0.0f, 0u);

    const uint32_t cap = 64u;
    hs->raw_tri = (float *)xcalloc((size_t)cap * 9u, sizeof(float));
    hs->raw_mat = (uint32_t *)xcalloc(cap, sizeof(uint32_t));
    uint32_t c = 0u;

    // Room [-1, 1]^3 with open front z = +1.
    const float p000[3] = {-1, -1, -1}, p100[3] = {1, -1, -1};
    const float p110[3] = {1, 1, -1}, p010[3] = {-1, 1, -1};
    const float p001[3] = {-1, -1, 1}, p101[3] = {1, -1, 1};
    const float p111[3] = {1, 1, 1}, p011[3] = {-1, 1, 1};
    push_quad(hs->raw_tri, hs->raw_mat, &c, p000, p100, p101, p001, 0u); // floor
    push_quad(hs->raw_tri, hs->raw_mat, &c, p010, p110, p111, p011, 0u); // ceiling
    push_quad(hs->raw_tri, hs->raw_mat, &c, p000, p100, p110, p010, 0u); // back
    push_quad(hs->raw_tri, hs->raw_mat, &c, p000, p010, p011, p001, 1u); // left
    push_quad(hs->raw_tri, hs->raw_mat, &c, p100, p110, p111, p101, 2u); // right

    // Ceiling area light just below y = 1.
    const float l0[3] = {-0.35f, 0.995f, -0.35f};
    const float l1[3] = {0.35f, 0.995f, -0.35f};
    const float l2[3] = {0.35f, 0.995f, 0.35f};
    const float l3[3] = {-0.35f, 0.995f, 0.35f};
    push_quad(hs->raw_tri, hs->raw_mat, &c, l0, l1, l2, l3, 3u);

    if (symmetric) {
        push_box(hs->raw_tri, hs->raw_mat, &c, -0.55f, -1.0f, -0.45f, -0.15f,
                 -0.25f, 0.15f, 4u);
        push_box(hs->raw_tri, hs->raw_mat, &c, 0.15f, -1.0f, -0.45f, 0.55f,
                 -0.25f, 0.15f, 4u);
    } else {
        push_box(hs->raw_tri, hs->raw_mat, &c, -0.65f, -1.0f, -0.55f, -0.10f,
                 0.10f, -0.05f, 4u);
        push_box(hs->raw_tri, hs->raw_mat, &c, 0.12f, -1.0f, -0.15f, 0.68f,
                 -0.35f, 0.40f, 5u);
    }
    hs->n_tri = c;
    host_scene_finalize(hs, 0.0f, 0.0f, 0.0f);
}

// ---------------------------------------------------------------------------
// Reference Philox-4x32-10 and brute-force O(N_tri) Moller-Trumbore
// ---------------------------------------------------------------------------

static void ref_philox10(const uint32_t ctr[4], const uint32_t key[2],
                         uint32_t out[4])
{
    uint32_t c0 = ctr[0], c1 = ctr[1], c2 = ctr[2], c3 = ctr[3];
    uint32_t k0 = key[0], k1 = key[1];
    for (int i = 0; i < 10; i++) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        c0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        c1 = (uint32_t)p1;
        c2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c3 = (uint32_t)p0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static int ref_trace_brute(uint32_t n_tri, const float *raw_tri,
                           const float org[3], const float dir[3], float tmin,
                           float tmax, uint32_t *out_id, float *out_t,
                           float *out_u, float *out_v)
{
    uint32_t best_id = BM_PBR_INVALID;
    float best_t = tmax, best_u = 0.0f, best_v = 0.0f;
    for (uint32_t i = 0u; i < n_tri; i++) {
        bm_pbr_tri pt;
        bm_pbr_pack_tri(raw_tri + (size_t)i * 9u, i, 0u, &pt);
        float t = 0.0f, u = 0.0f, v = 0.0f;
        if (!bm_pbr_intersect(&pt, org, dir, tmin, best_t, &t, &u, &v)) continue;
        if (t < best_t || i < best_id) {
            best_t = t;
            best_u = u;
            best_v = v;
            best_id = i;
        }
    }
    *out_id = best_id;
    *out_t = best_t;
    *out_u = best_u;
    *out_v = best_v;
    return best_id != BM_PBR_INVALID;
}

// ---------------------------------------------------------------------------
// 1. Pure helpers and CPU status priority
// ---------------------------------------------------------------------------

static void test_cpu_helpers_and_status(void)
{
    // Philox-4x32-10 against independent reference
    const uint32_t ctrs[3][4] = {{0u, 0u, 0u, 0u},
                                 {123u, 456u, 789u, 0xCAFEBABEu},
                                 {0xFFFFFFFFu, 1u, 2u, 3u}};
    const uint32_t keys[3][2] = {{0u, 0u},
                                 {0x12345678u, 0x9ABCDEF0u},
                                 {0xDEADBEEFu, 0x01020304u}};
    for (int i = 0; i < 3; i++) {
        uint32_t got[4], ref[4];
        bm_pbr_philox4x32(ctrs[i], keys[i], got);
        ref_philox10(ctrs[i], keys[i], ref);
        CHECK(memcmp(got, ref, sizeof got) == 0, "philox vector %d", i);
    }

    // GGX albedo table sanity & monotonicity in roughness alpha
    float prev_avg = 1.1f;
    for (int ai = 0; ai < 5; ai++) {
        const float a = 0.05f + 0.22f * (float)ai;
        for (int mi = 0; mi < 6; mi++) {
            const float mu = 0.05f + 0.19f * (float)mi;
            const float e = bm_pbr_ggx_albedo(mu, a);
            CHECK(isfinite(e) && e > 0.0f && e <= 1.0001f,
                  "ggx albedo range a=%.2f mu=%.2f e=%.4f", a, mu, e);
            if (ai > 0 && mi >= 1) {
                const float e_prev = bm_pbr_ggx_albedo(mu, a - 0.22f);
                CHECK(e <= e_prev + 1e-3f,
                      "ggx albedo decreasing in alpha a=%.2f mu=%.2f e=%.4f prev=%.4f",
                      a, mu, e, e_prev);
            }
        }
        const float ea = bm_pbr_ggx_albedo_avg(a);
        CHECK(isfinite(ea) && ea > 0.0f && ea < 1.0f && ea < prev_avg,
              "ggx albedo avg a=%.2f ea=%.4f prev=%.4f", a, ea, prev_avg);
        prev_avg = ea;
    }

    // Parameter and struct checks
    const bm_pbr_params ok_p = {4u, 0u}, bad_t = {BM_PBR_MAX_THREADS + 1u, 0u},
                        bad_f = {1u, 1u};
    CHECK(bm_pbr_params_check(NULL) == BM_OK, "params NULL");
    CHECK(bm_pbr_params_check(&ok_p) == BM_OK, "params ok");
    CHECK(bm_pbr_params_check(&bad_t) == BM_ERR_RANGE, "params threads");
    CHECK(bm_pbr_params_check(&bad_f) == BM_ERR_RANGE, "params flags");

    bm_pbr_material mt = mk_ggx(0.5f, 0.5f, 0.5f, 0.3f, 0.5f, 0u);
    CHECK(bm_pbr_material_check(NULL) == BM_ERR_ARG, "mat NULL");
    CHECK(bm_pbr_material_check(&mt) == BM_OK, "mat ok");
    mt.type = 9u;
    CHECK(bm_pbr_material_check(&mt) == BM_ERR_RANGE, "mat type");
    mt.type = BM_PBR_GGX;
    mt.flags = 2u;
    CHECK(bm_pbr_material_check(&mt) == BM_ERR_RANGE, "mat flags");
    mt.flags = 0u;
    mt.roughness = 0.001f;
    CHECK(bm_pbr_material_check(&mt) == BM_ERR_NONFINITE, "mat rough low");
    mt.roughness = 0.3f;
    mt.albedo[0] = NAN;
    CHECK(bm_pbr_material_check(&mt) == BM_ERR_NONFINITE, "mat nan");

    bm_pbr_restir_cfg rc = bm_pbr_restir_cfg_default();
    CHECK(bm_pbr_restir_cfg_check(NULL) == BM_ERR_ARG, "restir cfg NULL");
    CHECK(bm_pbr_restir_cfg_check(&rc) == BM_OK, "restir cfg default");
    rc.candidates = 0u;
    CHECK(bm_pbr_restir_cfg_check(&rc) == BM_ERR_RANGE, "restir cand 0");
    rc = bm_pbr_restir_cfg_default();
    rc.radius = NAN;
    CHECK(bm_pbr_restir_cfg_check(&rc) == BM_ERR_RANGE, "restir radius nan");

    bm_pbr_svgf_cfg sc = bm_pbr_svgf_cfg_default();
    CHECK(bm_pbr_svgf_cfg_check(NULL) == BM_ERR_ARG, "svgf cfg NULL");
    CHECK(bm_pbr_svgf_cfg_check(&sc) == BM_OK, "svgf cfg default");
    sc.levels = 6u;
    CHECK(bm_pbr_svgf_cfg_check(&sc) == BM_ERR_RANGE, "svgf levels 6");

    bm_pbr_view vw;
    memset(&vw, 0, sizeof vw);
    vw.width = 16u;
    vw.height = 16u;
    vw.cam = mk_cam(0, 0, 3, 0, 0, 0, 1.0f);
    CHECK(bm_pbr_view_check(NULL) == BM_ERR_ARG, "view NULL");
    CHECK(bm_pbr_view_check(&vw) == BM_OK, "view ok");
    vw.cam.target[2] = vw.cam.eye[2];
    CHECK(bm_pbr_view_check(&vw) == BM_ERR_NONFINITE, "view zero look");
    vw.cam = mk_cam(0, 0, 3, 0, 0, 0, 1.0f);
    vw.width = 0u;
    CHECK(bm_pbr_view_check(&vw) == BM_ERR_RANGE, "view w=0");

    // Walker alias table distribution check
    const uint32_t nl = 16u;
    float *ltri = (float *)xcalloc((size_t)(nl + 1u) * 9u, sizeof(float));
    uint32_t *lmat = (uint32_t *)xcalloc(nl + 1u, sizeof(uint32_t));
    bm_pbr_material lmats[17];
    double exp_p[16];
    double tot_w = 0.0;
    for (uint32_t i = 0u; i < nl; i++) {
        const float side = 0.25f + 0.15f * (float)(i % 5u);
        const float em = 0.5f + (float)(i * i + 1u);
        lmats[i] = mk_lambert(0, 0, 0, em, em * 0.7f, em * 0.3f);
        float *p = ltri + (size_t)i * 9u;
        p[0] = (float)i;
        p[3] = (float)i + side;
        p[7] = side;
        lmat[i] = i;
        const double area = 0.5 * (double)side * (double)side;
        const double lumv = 0.2126 * em + 0.7152 * (em * 0.7) + 0.0722 * (em * 0.3);
        exp_p[i] = area * lumv;
        tot_w += exp_p[i];
    }
    // Zero-area emitter must be skipped
    lmats[nl] = mk_lambert(0, 0, 0, 5.0f, 5.0f, 5.0f);
    lmat[nl] = nl;
    uint32_t got_nl = 0u;
    float got_pw = 0.0f;
    bm_pbr_light lights[16];
    CHECK(bm_pbr_lights_build(nl + 1u, ltri, lmat, nl + 1u, lmats, lights, 16u,
                              &got_nl, &got_pw) == BM_OK,
          "lights_build");
    CHECK(got_nl == nl, "lights skip zero-area (%u vs %u)", got_nl, nl);
    CHECK(fabs((double)got_pw - tot_w) / tot_w < 1e-5, "lights power");
    // Sample 200k draws from the alias table and verify histogram
    uint32_t hist[16] = {0};
    uint64_t rs = 0x9911ull;
    const uint32_t ndraw = 200000u;
    for (uint32_t d = 0u; d < ndraw; d++) {
        uint32_t j = (uint32_t)(rng_f01(&rs) * (float)nl);
        if (j >= nl) j = nl - 1u;
        const uint32_t pick = (rng_f01(&rs) < lights[j].q) ? j : lights[j].alias;
        hist[pick]++;
    }
    for (uint32_t i = 0u; i < nl; i++) {
        const double p = exp_p[i] / tot_w;
        const double emp = (double)hist[i] / (double)ndraw;
        const double se = sqrt(p * (1.0 - p) / (double)ndraw);
        CHECK(fabs(emp - p) < 4.5 * se + 1e-4,
              "alias light %u emp=%.5f exp=%.5f", i, emp, p);
    }
    free(ltri);
    free(lmat);

    // CPU status priority checks
    host_scene hs;
    make_cornell_scene(&hs, 0, 0);
    vw.width = 8u;
    vw.height = 8u;
    bm_pbr_gbuffer *gb = (bm_pbr_gbuffer *)xcalloc(64u, sizeof(bm_pbr_gbuffer));
    bm_pbr_reservoir *res =
        (bm_pbr_reservoir *)xcalloc(64u, sizeof(bm_pbr_reservoir));
    bm_pbr_svgf_history *hi =
        (bm_pbr_svgf_history *)xcalloc(64u, sizeof(bm_pbr_svgf_history));
    float *rad = (float *)xcalloc(64u * 4u, sizeof(float));
    uint32_t nn = 0u;

    // build_bvh status priority
    CHECK(bm_cpu_pbr_build_bvh_f32(0u, NULL, NULL, hs.nodes, hs.tris, hs.perm,
                                   &nn, &bad_t) == BM_ERR_ARG,
          "bvh NULL beats range");
    CHECK(bm_cpu_pbr_build_bvh_f32(0u, hs.raw_tri, NULL, hs.nodes, hs.tris,
                                   hs.perm, &nn, NULL) == BM_ERR_RANGE,
          "bvh n_tri=0");
    CHECK(bm_cpu_pbr_build_bvh_f32(1u, hs.raw_tri, NULL,
                                   (bm_pbr_bvh_node *)(void *)hs.raw_tri,
                                   hs.tris, hs.perm, &nn, NULL) == BM_ERR_ARG,
          "bvh overlap");
    float bad_v[9] = {0, 0, 0, 1, 0, 0, 0, NAN, 0};
    CHECK(bm_cpu_pbr_build_bvh_f32(1u, bad_v, NULL, hs.nodes, hs.tris, hs.perm,
                                   &nn, NULL) == BM_ERR_NONFINITE,
          "bvh nan vertex");
    float huge_v[9] = {0, 0, 0, 2e6f, 0, 0, 0, 1, 0};
    CHECK(bm_cpu_pbr_build_bvh_f32(1u, huge_v, NULL, hs.nodes, hs.tris, hs.perm,
                                   &nn, NULL) == BM_ERR_NONFINITE,
          "bvh coord > MAX");

    // trace_primary, direct_mis, restir_di, pathtrace, svgf status checks
    CHECK(bm_cpu_pbr_trace_primary_f32(NULL, &vw, NULL, gb, NULL) == BM_ERR_ARG,
          "primary NULL");
    CHECK(bm_cpu_pbr_trace_primary_f32(&hs.s, &vw, NULL, gb, &bad_t) ==
              BM_ERR_RANGE,
          "primary params");
    CHECK(bm_cpu_pbr_direct_mis_f32(&hs.s, &vw, 0u, BM_PBR_MIS, gb, rad,
                                    NULL) == BM_ERR_RANGE,
          "direct spp=0");
    CHECK(bm_cpu_pbr_direct_mis_f32(&hs.s, &vw, 1u, 9u, gb, rad, NULL) ==
              BM_ERR_RANGE,
          "direct bad strategy");
    CHECK(bm_cpu_pbr_direct_mis_f32(&hs.s, &vw, 1u, BM_PBR_MIS, gb,
                                    (float *)(void *)gb, NULL) == BM_ERR_ARG,
          "direct overlap");
    rc = bm_pbr_restir_cfg_default();
    CHECK(bm_cpu_pbr_restir_di_f32(&hs.s, &vw, &rc, gb, gb, NULL, res, rad,
                                   NULL) == BM_ERR_ARG,
          "restir half prev");
    CHECK(bm_cpu_pbr_restir_di_f32(&hs.s, &vw, &rc, gb, NULL, NULL, res,
                                   (float *)(void *)res, NULL) == BM_ERR_ARG,
          "restir overlap");
    CHECK(bm_cpu_pbr_pathtrace_f32(&hs.s, &vw, 1u, 0u, rad, NULL) ==
              BM_ERR_RANGE,
          "path bounces=0");
    CHECK(bm_cpu_pbr_pathtrace_f32(&hs.s, &vw, 1u, 9u, rad, NULL) ==
              BM_ERR_RANGE,
          "path bounces=9");
    sc = bm_pbr_svgf_cfg_default();
    CHECK(bm_cpu_pbr_svgf_denoise_f32(8u, 8u, &sc, rad, gb, gb, NULL, hi, rad,
                                      NULL) == BM_ERR_ARG,
          "svgf half prev");
    CHECK(bm_cpu_pbr_svgf_denoise_f32(8u, 8u, &sc, rad, gb, NULL, NULL, hi, rad,
                                      NULL) == BM_ERR_ARG,
          "svgf color overlaps out");

    free(gb);
    free(res);
    free(hi);
    free(rad);
    host_scene_free(&hs);
}

// ---------------------------------------------------------------------------
// 2. BVH structural validity, negative checks, and brute-force hit parity
// ---------------------------------------------------------------------------

static void test_cpu_bvh_and_primary(void)
{
    uint64_t rs = 0x5157001ull;
    // Sizes covering 1..4 (single leaf), small, odd, and > PAR_CUT (32768)
    const uint32_t sizes[] = {1u, 2u, 3u, 4u, 5u, 17u, 129u, 2048u, 40000u};
    for (size_t si = 0u; si < sizeof sizes / sizeof sizes[0]; si++) {
        const uint32_t n = sizes[si];
        float *tri = (float *)xmalloc((size_t)n * 9u * sizeof(float));
        uint32_t *tmat = (uint32_t *)xmalloc((size_t)n * sizeof(uint32_t));
        for (uint32_t i = 0u; i < n; i++) {
            const float cx = (rng_f01(&rs) - 0.5f) * 20.0f;
            const float cy = (rng_f01(&rs) - 0.5f) * 20.0f;
            const float cz = (rng_f01(&rs) - 0.5f) * 20.0f;
            float *p = tri + (size_t)i * 9u;
            for (int v = 0; v < 3; v++) {
                p[v * 3 + 0] = cx + (rng_f01(&rs) - 0.5f) * 0.8f;
                p[v * 3 + 1] = cy + (rng_f01(&rs) - 0.5f) * 0.8f;
                p[v * 3 + 2] = cz + (rng_f01(&rs) - 0.5f) * 0.8f;
            }
            tmat[i] = i & 3u;
        }
        const uint32_t maxn = n > 1u ? n - 1u : 1u;
        bm_pbr_bvh_node *nodes =
            (bm_pbr_bvh_node *)xcalloc(maxn, sizeof(bm_pbr_bvh_node));
        bm_pbr_tri *ptris = (bm_pbr_tri *)xcalloc(n, sizeof(bm_pbr_tri));
        uint32_t *perm = (uint32_t *)xcalloc(n, sizeof(uint32_t));
        uint32_t nn = 0u, dep = 0u;
        CHECK(bm_cpu_pbr_build_bvh_f32(n, tri, tmat, nodes, ptris, perm, &nn,
                                       NULL) == BM_OK,
              "build_bvh n=%u", n);
        CHECK(bm_pbr_bvh_check(n, tri, nn, nodes, ptris, perm, &dep) == BM_OK,
              "bvh_check n=%u nn=%u dep=%u", n, nn, dep);
        CHECK(dep >= 2u && dep <= BM_PBR_MAX_DEPTH, "bvh depth n=%u dep=%u", n,
              dep);

        // Verify bvh_check catches corruption (live check proof) on n = 129
        if (n == 129u) {
            bm_pbr_bvh_node saved = nodes[0];
            nodes[0].lmin[0] += 1.0f;
            CHECK(bm_pbr_bvh_check(n, tri, nn, nodes, ptris, perm, NULL) ==
                      BM_ERR_MISMATCH,
                  "bvh_check catches shrunk box");
            nodes[0] = saved;
            const uint32_t sp = perm[0];
            perm[0] = perm[1];
            CHECK(bm_pbr_bvh_check(n, tri, nn, nodes, ptris, perm, NULL) ==
                      BM_ERR_MISMATCH,
                  "bvh_check catches duplicate perm");
            perm[0] = sp;
        }

        // Brute-force O(N_tri) primary ray-hit parity on sizes <= 2048
        if (n <= 2048u) {
            bm_pbr_material mats[4];
            for (int k = 0; k < 4; k++) {
                mats[k] = mk_lambert(0.2f * (float)(k + 1), 0.5f, 0.7f, 0, 0, 0);
            }
            bm_pbr_scene s;
            memset(&s, 0, sizeof s);
            s.n_tri = n;
            s.n_nodes = nn;
            s.n_mat = 4u;
            s.nodes = nodes;
            s.tris = ptris;
            s.mats = mats;

            bm_pbr_view vw;
            memset(&vw, 0, sizeof vw);
            vw.width = 33u;
            vw.height = 25u;
            vw.seed = 42u + n;
            vw.flags = BM_PBR_VIEW_PREV;
            vw.cam = mk_cam(0.0f, 1.5f, 16.0f, 0.0f, 0.0f, 0.0f, 0.9f);
            vw.prev = mk_cam(0.5f, 1.5f, 16.0f, 0.0f, 0.0f, 0.0f, 0.9f);

            const size_t np = (size_t)vw.width * vw.height;
            bm_pbr_gbuffer *gb10 =
                (bm_pbr_gbuffer *)xcalloc(np, sizeof(bm_pbr_gbuffer));
            bm_pbr_gbuffer *gb1 =
                (bm_pbr_gbuffer *)xcalloc(np, sizeof(bm_pbr_gbuffer));
            const bm_pbr_params one = {1u, 0u};
            CHECK(bm_cpu_pbr_trace_primary_f32(&s, &vw, NULL, gb10, NULL) ==
                      BM_OK,
                  "trace_primary 10T n=%u", n);
            CHECK(bm_cpu_pbr_trace_primary_f32(&s, &vw, NULL, gb1, &one) ==
                      BM_OK,
                  "trace_primary 1T n=%u", n);
            CHECK(memcmp(gb10, gb1, np * sizeof(bm_pbr_gbuffer)) == 0,
                  "trace_primary 1T==10T n=%u", n);

            uint32_t bad_hits = 0u;
            for (uint32_t y = 0u; y < vw.height; y++) {
                for (uint32_t x = 0u; x < vw.width; x++) {
                    float org[3], dir[3];
                    CHECK(bm_pbr_camera_ray(&vw, x, y, org, dir) == BM_OK,
                          "camera_ray");
                    uint32_t rid = BM_PBR_INVALID;
                    float rt = 0.0f, ru = 0.0f, rv = 0.0f;
                    const int rh = ref_trace_brute(n, tri, org, dir, 0.0f,
                                                   3.0e38f, &rid, &rt, &ru, &rv);
                    const bm_pbr_gbuffer *g = &gb10[(size_t)y * vw.width + x];
                    if (rh) {
                        if (g->tri_id != rid || fabsf(g->hit_t - rt) > 1e-5f ||
                            fabsf(g->bary[0] - ru) > 1e-5f ||
                            fabsf(g->bary[1] - rv) > 1e-5f) {
                            bad_hits++;
                        }
                        const float n2 = g->normal[0] * g->normal[0] +
                                         g->normal[1] * g->normal[1] +
                                         g->normal[2] * g->normal[2];
                        const float nd = g->normal[0] * dir[0] +
                                         g->normal[1] * dir[1] +
                                         g->normal[2] * dir[2];
                        if (!(fabsf(n2 - 1.0f) < 1e-4f) || !(nd <= 1e-5f)) {
                            bad_hits++;
                        }
                    } else if (g->tri_id != BM_PBR_INVALID ||
                               g->hit_t != -1.0f) {
                        bad_hits++;
                    }
                }
            }
            CHECK(bad_hits == 0u,
                  "trace_primary brute parity n=%u bad=%u", n, bad_hits);
            free(gb10);
            free(gb1);
        }

        free(tri);
        free(tmat);
        free(nodes);
        free(ptris);
        free(perm);
    }

    // Degenerate identical-centroid soup (tests median split fallback)
    const uint32_t dn = 200u;
    float *dtri = (float *)xcalloc((size_t)dn * 9u, sizeof(float));
    for (uint32_t i = 0u; i < dn; i++) {
        float *p = dtri + (size_t)i * 9u;
        p[0] = -1.0f;
        p[1] = 0.0f;
        p[2] = 0.0f;
        p[3] = 1.0f;
        p[4] = 0.0f;
        p[5] = 0.0f;
        p[6] = 0.0f;
        p[7] = 1.0f;
        p[8] = 0.0f;
    }
    bm_pbr_bvh_node *dnodes =
        (bm_pbr_bvh_node *)xcalloc(dn, sizeof(bm_pbr_bvh_node));
    bm_pbr_tri *dpt = (bm_pbr_tri *)xcalloc(dn, sizeof(bm_pbr_tri));
    uint32_t *dperm = (uint32_t *)xcalloc(dn, sizeof(uint32_t));
    uint32_t dnn = 0u;
    CHECK(bm_cpu_pbr_build_bvh_f32(dn, dtri, NULL, dnodes, dpt, dperm, &dnn,
                                   NULL) == BM_OK,
          "degenerate build_bvh");
    CHECK(bm_pbr_bvh_check(dn, dtri, dnn, dnodes, dpt, dperm, NULL) == BM_OK,
          "degenerate bvh_check");

    // Shared-triangle exact lowest-tri_id tie-breaking with caller rays
    bm_pbr_material dm = mk_lambert(0.8f, 0.8f, 0.8f, 0, 0, 0);
    bm_pbr_scene ds;
    memset(&ds, 0, sizeof ds);
    ds.n_tri = dn;
    ds.n_nodes = dnn;
    ds.n_mat = 1u;
    ds.nodes = dnodes;
    ds.tris = dpt;
    ds.mats = &dm;
    bm_pbr_view dv;
    memset(&dv, 0, sizeof dv);
    dv.width = 4u;
    dv.height = 1u;
    dv.cam = mk_cam(0, 0, 2, 0, 0, 0, 1.0f);
    bm_pbr_ray rays[4];
    memset(rays, 0, sizeof rays);
    for (int k = 0; k < 4; k++) {
        rays[k].org[0] = 0.0f;
        rays[k].org[1] = 0.2f;
        rays[k].org[2] = 2.0f;
        rays[k].dir[2] = -1.0f;
        rays[k].tmin = 0.0f;
        rays[k].tmax = 10.0f;
    }
    rays[3].dir[2] = 1.0f; // miss
    bm_pbr_gbuffer dgb[4];
    CHECK(bm_cpu_pbr_trace_primary_f32(&ds, &dv, rays, dgb, NULL) == BM_OK,
          "tie-break caller rays");
    for (int k = 0; k < 3; k++) {
        CHECK(dgb[k].tri_id == 0u && fabsf(dgb[k].hit_t - 2.0f) < 1e-5f,
              "tie-break lowest id k=%d got=%u", k, dgb[k].tri_id);
    }
    CHECK(dgb[3].tri_id == BM_PBR_INVALID, "caller ray miss");

    free(dtri);
    free(dnodes);
    free(dpt);
    free(dperm);
}

// ---------------------------------------------------------------------------
// 3. White Furnace Energy Conservation + Analytical Rectangle Area-Light + MIS
// ---------------------------------------------------------------------------

static void test_cpu_direct_mis(void)
{
    // A. White Furnace: uniform 1.0 env radiance, unoccluded plane, various materials
    // and grazing angles cos(theta_o) in [0.05, 1.0].
    float plane[18] = {-10, 0, -10, 10, 0, -10, 10, 0, 10,
                       -10, 0, -10, 10, 0, 10,  -10, 0, 10};
    bm_pbr_bvh_node pnode[2];
    bm_pbr_tri ptri[2];
    uint32_t pperm[2];
    uint32_t pnn = 0u;
    CHECK(bm_cpu_pbr_build_bvh_f32(2u, plane, NULL, pnode, ptri, pperm, &pnn,
                                   NULL) == BM_OK,
          "wf bvh");

    const uint32_t W = 32u, H = 1u;
    bm_pbr_view vw;
    memset(&vw, 0, sizeof vw);
    vw.width = W;
    vw.height = H;
    vw.seed = 0x15700u;
    vw.cam = mk_cam(0, 2, 2, 0, 0, 0, 1.0f);

    bm_pbr_gbuffer gbuf[32];
    float rad[32 * 4];
    const float cos_vals[5] = {0.05f, 0.2f, 0.5f, 0.85f, 1.0f};
    const float alphas[4] = {0.05f, 0.2f, 0.5f, 1.0f};

    // Lambertian white furnace: exact 1.0000
    {
        bm_pbr_material m = mk_lambert(1.0f, 1.0f, 1.0f, 0, 0, 0);
        bm_pbr_scene s = {2u, pnn, 1u, 0u, pnode, ptri, &m, NULL, 0.0f,
                          {1.0f, 1.0f, 1.0f}};
        for (int ci = 0; ci < 5; ci++) {
            const float mu = cos_vals[ci];
            const float sx = sqrtf(fmaxf(0.0f, 1.0f - mu * mu));
            for (uint32_t i = 0u; i < W; i++) {
                memset(&gbuf[i], 0, sizeof gbuf[i]);
                gbuf[i].pos[0] = 0.0f;
                gbuf[i].pos[1] = 0.0f;
                gbuf[i].pos[2] = 0.0f;
                gbuf[i].hit_t = 1.0f;
                gbuf[i].normal[1] = 1.0f;
                gbuf[i].tri_id = 0u;
                gbuf[i].wo[0] = sx;
                gbuf[i].wo[1] = mu;
                gbuf[i].wo[2] = 0.0f;
            }
            CHECK(bm_cpu_pbr_direct_mis_f32(&s, &vw, 64u, BM_PBR_BSDF_ONLY,
                                            gbuf, rad, NULL) == BM_OK,
                  "wf lambert");
            double mean = 0.0;
            for (uint32_t i = 0u; i < W; i++) mean += rad[i * 4u];
            mean /= (double)W;
            CHECK(fabs(mean - 1.0) < 1e-4, "wf lambert mu=%.2f mean=%.6f", mu,
                  mean);
        }
    }

    // Mirror white furnace: exact 1.0000
    {
        bm_pbr_material m = mk_mirror(1.0f, 1.0f, 1.0f);
        bm_pbr_scene s = {2u, pnn, 1u, 0u, pnode, ptri, &m, NULL, 0.0f,
                          {1.0f, 1.0f, 1.0f}};
        CHECK(bm_cpu_pbr_direct_mis_f32(&s, &vw, 16u, BM_PBR_MIS, gbuf, rad,
                                        NULL) == BM_OK,
              "wf mirror");
        for (uint32_t i = 0u; i < W; i++) {
            CHECK(fabsf(rad[i * 4u] - 1.0f) < 1e-5f, "wf mirror px %u", i);
        }
    }

    // Single-scatter GGX <= 1.0 and Multiscatter GGX ~= 1.000 across alpha & mu
    for (int ai = 0; ai < 4; ai++) {
        const float a = alphas[ai];
        for (int ci = 0; ci < 5; ci++) {
            const float mu = cos_vals[ci];
            const float sx = sqrtf(fmaxf(0.0f, 1.0f - mu * mu));
            for (uint32_t i = 0u; i < W; i++) {
                memset(&gbuf[i], 0, sizeof gbuf[i]);
                gbuf[i].hit_t = 1.0f;
                gbuf[i].normal[1] = 1.0f;
                gbuf[i].tri_id = 0u;
                gbuf[i].wo[0] = sx;
                gbuf[i].wo[1] = mu;
            }
            // Single-scatter conductor
            bm_pbr_material ms1 = mk_ggx(1.0f, 1.0f, 1.0f, a, 1.0f, 0u);
            bm_pbr_scene s1 = {2u, pnn, 1u, 0u, pnode, ptri, &ms1, NULL, 0.0f,
                               {1.0f, 1.0f, 1.0f}};
            CHECK(bm_cpu_pbr_direct_mis_f32(&s1, &vw, 128u, BM_PBR_BSDF_ONLY,
                                            gbuf, rad, NULL) == BM_OK,
                  "wf ggx ss");
            double sum1 = 0.0, sum1_sq = 0.0;
            for (uint32_t i = 0u; i < W; i++) {
                sum1 += rad[i * 4u];
                sum1_sq += (double)rad[i * 4u] * (double)rad[i * 4u];
            }
            const double mean1 = sum1 / (double)W;
            const double se1 = sqrt(fmax(0.0, sum1_sq / (double)W - mean1 * mean1) / (double)W);
            const double tab_ref = bm_pbr_ggx_albedo(mu, a);
            CHECK(mean1 <= 1.005 && fabs(mean1 - tab_ref) < 4.5 * se1 + 0.015,
                  "wf ggx ss a=%.2f mu=%.2f mean=%.4f tab=%.4f se=%.4f", a, mu,
                  mean1, tab_ref, se1);

            // Multiscatter conductor
            bm_pbr_material msm =
                mk_ggx(1.0f, 1.0f, 1.0f, a, 1.0f, BM_PBR_MAT_MULTISCATTER);
            bm_pbr_scene sm = {2u, pnn, 1u, 0u, pnode, ptri, &msm, NULL, 0.0f,
                               {1.0f, 1.0f, 1.0f}};
            CHECK(bm_cpu_pbr_direct_mis_f32(&sm, &vw, 128u, BM_PBR_BSDF_ONLY,
                                            gbuf, rad, NULL) == BM_OK,
                  "wf ggx ms");
            double summ = 0.0, summ_sq = 0.0;
            for (uint32_t i = 0u; i < W; i++) {
                summ += rad[i * 4u];
                summ_sq += (double)rad[i * 4u] * (double)rad[i * 4u];
            }
            const double meanm = summ / (double)W;
            const double sem = sqrt(fmax(0.0, summ_sq / (double)W - meanm * meanm) / (double)W);
            CHECK(fabs(meanm - 1.0) < 4.5 * sem + 0.025,
                  "wf ggx ms a=%.2f mu=%.2f mean=%.4f se=%.4f", a, mu, meanm,
                  sem);
        }
    }

    // B. Exact analytical square area-light irradiance (Nusselt form factor)
    // Square [-a, a] x [-a, a] at y = h above Lambertian receiver at (0, 0, 0).
    const double half_a = 1.2, h_dist = 1.5, le_val = 2.5, rho_val = 0.8;
    const double r_edge = half_a / sqrt(half_a * half_a + h_dist * h_dist);
    const double exact_lo =
        (rho_val * le_val / M_PI) * 4.0 * r_edge * atan(r_edge);

    host_scene hs;
    memset(&hs, 0, sizeof hs);
    hs.n_mat = 2u;
    hs.mats = (bm_pbr_material *)xcalloc(2u, sizeof(bm_pbr_material));
    hs.mats[0] = mk_lambert((float)rho_val, (float)rho_val, (float)rho_val, 0, 0, 0);
    hs.mats[1] = mk_lambert(0, 0, 0, (float)le_val, (float)le_val, (float)le_val);
    hs.raw_tri = (float *)xcalloc(4u * 9u, sizeof(float));
    hs.raw_mat = (uint32_t *)xcalloc(4u, sizeof(uint32_t));
    uint32_t cnt = 0u;
    const float f0[3] = {-5, 0, -5}, f1[3] = {5, 0, -5}, f2[3] = {5, 0, 5},
                f3[3] = {-5, 0, 5};
    push_quad(hs.raw_tri, hs.raw_mat, &cnt, f0, f1, f2, f3, 0u);
    const float a_f = (float)half_a, h_f = (float)h_dist;
    const float q0[3] = {-a_f, h_f, -a_f}, q1[3] = {a_f, h_f, -a_f},
                q2[3] = {a_f, h_f, a_f}, q3[3] = {-a_f, h_f, a_f};
    push_quad(hs.raw_tri, hs.raw_mat, &cnt, q0, q1, q2, q3, 1u);
    hs.n_tri = cnt;
    host_scene_finalize(&hs, 0.0f, 0.0f, 0.0f);

    const uint32_t Npx = 256u;
    bm_pbr_gbuffer *gb2 = (bm_pbr_gbuffer *)xcalloc(Npx, sizeof(bm_pbr_gbuffer));
    float *rad2 = (float *)xcalloc(Npx * 4u, sizeof(float));
    for (uint32_t i = 0u; i < Npx; i++) {
        gb2[i].hit_t = 1.0f;
        gb2[i].normal[1] = 1.0f;
        gb2[i].wo[1] = 1.0f;
        gb2[i].tri_id = 0u;
        gb2[i].mat_id = 0u;
    }
    bm_pbr_view vw2 = vw;
    vw2.width = Npx;
    vw2.height = 1u;
    vw2.seed = 0xBEEF157ull;

    // Check all 3 strategies match analytical integral within 4 sigma
    const uint32_t strats[3] = {BM_PBR_MIS, BM_PBR_NEE_ONLY, BM_PBR_BSDF_ONLY};
    for (int st = 0; st < 3; st++) {
        CHECK(bm_cpu_pbr_direct_mis_f32(&hs.s, &vw2, 64u, strats[st], gb2, rad2,
                                        NULL) == BM_OK,
              "nusselt strat %d", st);
        double sm = 0.0, sm2 = 0.0;
        for (uint32_t i = 0u; i < Npx; i++) {
            sm += rad2[i * 4u];
            sm2 += (double)rad2[i * 4u] * (double)rad2[i * 4u];
        }
        const double mu = sm / (double)Npx;
        const double se =
            sqrt(fmax(0.0, sm2 / (double)Npx - mu * mu) / (double)Npx);
        CHECK(fabs(mu - exact_lo) < 4.0 * se + 1e-4,
              "nusselt strat=%d mu=%.6f exact=%.6f se=%.6f", st, mu, exact_lo,
              se);
    }

    // O(1/sqrt(N)) variance decay across spp = 4, 16, 64, 256
    double stds[4];
    const uint32_t spps[4] = {4u, 16u, 64u, 256u};
    for (int k = 0; k < 4; k++) {
        CHECK(bm_cpu_pbr_direct_mis_f32(&hs.s, &vw2, spps[k], BM_PBR_MIS, gb2,
                                        rad2, NULL) == BM_OK,
              "decay spp=%u", spps[k]);
        double mse = 0.0;
        for (uint32_t i = 0u; i < Npx; i++) {
            const double d = (double)rad2[i * 4u] - exact_lo;
            mse += d * d;
        }
        stds[k] = sqrt(mse / (double)Npx);
    }
    CHECK(stds[0] > stds[1] * 1.4 && stds[1] > stds[2] * 1.4 &&
              stds[2] > stds[3] * 1.4,
          "O(1/sqrt(N)) decay: %.5f %.5f %.5f %.5f", stds[0], stds[1], stds[2],
          stds[3]);
    host_scene_free(&hs);

    // C. Classic Veach MIS scene: small intense light + large dim light on
    // glossy GGX surface -> MIS has strictly lower variance than BOTH pure
    // BSDF and pure NEE.
    memset(&hs, 0, sizeof hs);
    hs.n_mat = 3u;
    hs.mats = (bm_pbr_material *)xcalloc(3u, sizeof(bm_pbr_material));
    hs.mats[0] = mk_ggx(0.9f, 0.9f, 0.9f, 0.06f, 1.0f, 0u); // sharp glossy
    hs.mats[1] = mk_lambert(0, 0, 0, 80.0f, 80.0f, 80.0f);   // small bright
    hs.mats[2] = mk_lambert(0, 0, 0, 1.0f, 1.0f, 1.0f);      // huge dim
    hs.raw_tri = (float *)xcalloc(6u * 9u, sizeof(float));
    hs.raw_mat = (uint32_t *)xcalloc(6u, sizeof(uint32_t));
    cnt = 0u;
    push_quad(hs.raw_tri, hs.raw_mat, &cnt, f0, f1, f2, f3, 0u);
    // Small bright light at grazing reflection direction
    const float s0[3] = {1.8f, 2.0f, -0.08f}, s1[3] = {1.96f, 2.0f, -0.08f},
                s2[3] = {1.96f, 2.0f, 0.08f}, s3[3] = {1.8f, 2.0f, 0.08f};
    push_quad(hs.raw_tri, hs.raw_mat, &cnt, s0, s1, s2, s3, 1u);
    // Huge dim light overhead covering the specular lobe
    const float b0[3] = {-3.0f, 2.1f, -3.0f}, b1[3] = {3.0f, 2.1f, -3.0f},
                b2[3] = {3.0f, 2.1f, 3.0f}, b3[3] = {-3.0f, 2.1f, 3.0f};
    push_quad(hs.raw_tri, hs.raw_mat, &cnt, b0, b1, b2, b3, 2u);
    hs.n_tri = cnt;
    host_scene_finalize(&hs, 0.0f, 0.0f, 0.0f);

    for (uint32_t i = 0u; i < Npx; i++) {
        memset(&gb2[i], 0, sizeof gb2[i]);
        gb2[i].hit_t = 1.0f;
        gb2[i].normal[1] = 1.0f;
        // View direction reflecting directly toward the small + huge lights
        const float invl = 1.0f / sqrtf(1.88f * 1.88f + 2.0f * 2.0f);
        gb2[i].wo[0] = -1.88f * invl;
        gb2[i].wo[1] = 2.0f * invl;
        gb2[i].tri_id = 0u;
        gb2[i].mat_id = 0u;
    }
    double vars[3], means[3];
    for (int st = 0; st < 3; st++) {
        CHECK(bm_cpu_pbr_direct_mis_f32(&hs.s, &vw2, 8u, strats[st], gb2, rad2,
                                        NULL) == BM_OK,
              "veach strat %d", st);
        double sm = 0.0, sm2 = 0.0;
        for (uint32_t i = 0u; i < Npx; i++) {
            sm += rad2[i * 4u];
            sm2 += (double)rad2[i * 4u] * (double)rad2[i * 4u];
        }
        means[st] = sm / (double)Npx;
        vars[st] = fmax(0.0, sm2 / (double)Npx - means[st] * means[st]);
    }
    CHECK(vars[0] < vars[1] && vars[0] < vars[2],
          "MIS strictly lower variance: var(MIS)=%.4f var(NEE)=%.4f var(BSDF)=%.4f",
          vars[0], vars[1], vars[2]);

    free(gb2);
    free(rad2);
    host_scene_free(&hs);
}

// ---------------------------------------------------------------------------
// 4. ReSTIR DI: Unbiasedness with occlusion + >5x MSE drop on 4096-light scene
// ---------------------------------------------------------------------------

static void make_many_light_scene(host_scene *hs, uint32_t grid_n)
{
    memset(hs, 0, sizeof *hs);
    // 2 floor tris + 12 occluder box tris + grid_n * grid_n emissive light tris
    const uint32_t n_lights = grid_n * grid_n;
    const uint32_t cap = 2u + 12u + n_lights;
    hs->n_mat = 4u;
    hs->mats = (bm_pbr_material *)xcalloc(hs->n_mat, sizeof(bm_pbr_material));
    hs->mats[0] = mk_lambert(0.8f, 0.8f, 0.8f, 0, 0, 0); // floor
    hs->mats[1] = mk_lambert(0.5f, 0.5f, 0.5f, 0, 0, 0); // occluder
    hs->mats[2] = mk_lambert(0, 0, 0, 1.5f, 1.4f, 1.2f); // dim light
    hs->mats[3] = mk_lambert(0, 0, 0, 15.0f, 12.0f, 8.0f); // bright light

    hs->raw_tri = (float *)xcalloc((size_t)cap * 9u, sizeof(float));
    hs->raw_mat = (uint32_t *)xcalloc(cap, sizeof(uint32_t));
    uint32_t cnt = 0u;
    const float f0[3] = {-3, 0, -3}, f1[3] = {3, 0, -3}, f2[3] = {3, 0, 3},
                f3[3] = {-3, 0, 3};
    push_quad(hs->raw_tri, hs->raw_mat, &cnt, f0, f1, f2, f3, 0u);
    // Occluder pillar in the center casting a real shadow across the floor
    push_box(hs->raw_tri, hs->raw_mat, &cnt, -0.45f, 0.0f, -0.45f, 0.45f, 0.85f,
             0.45f, 1u);

    const float span = 5.6f;
    const float step = span / (float)grid_n;
    const float sz = step * 0.45f;
    for (uint32_t gy = 0u; gy < grid_n; gy++) {
        for (uint32_t gx = 0u; gx < grid_n; gx++) {
            const float x = -0.5f * span + ((float)gx + 0.5f) * step;
            const float z = -0.5f * span + ((float)gy + 0.5f) * step;
            const float y = 2.0f + 0.08f * sinf((float)(gx + gy));
            const float a[3] = {x - sz, y, z - sz};
            const float b[3] = {x + sz, y, z - sz};
            const float c[3] = {x, y, z + sz};
            const uint32_t mi = ((gx * 7u + gy * 13u) % 19u == 0u) ? 3u : 2u;
            push_tri(hs->raw_tri, hs->raw_mat, &cnt, a, b, c, mi);
        }
    }
    hs->n_tri = cnt;
    host_scene_finalize(hs, 0.0f, 0.0f, 0.0f);
}

static void test_cpu_restir_di(void)
{
    host_scene hs;
    make_many_light_scene(&hs, 64u); // 4,096 lights + occluder!
    CHECK(hs.n_light == 4096u, "4096 lights built (%u)", hs.n_light);

    const uint32_t W = 32u, H = 24u;
    const size_t np = (size_t)W * H;
    bm_pbr_view vw;
    memset(&vw, 0, sizeof vw);
    vw.width = W;
    vw.height = H;
    vw.seed = 0x15799ull;
    vw.flags = BM_PBR_VIEW_PREV;
    vw.cam = mk_cam(0.0f, 3.2f, 4.2f, 0.0f, 0.0f, 0.0f, 0.85f);
    vw.prev = vw.cam;

    bm_pbr_gbuffer *gb = (bm_pbr_gbuffer *)xcalloc(np, sizeof(bm_pbr_gbuffer));
    CHECK(bm_cpu_pbr_trace_primary_f32(&hs.s, &vw, NULL, gb, NULL) == BM_OK,
          "restir primary");

    // Reference ground truth via high-spp NEE (512 spp)
    float *gt = (float *)xcalloc(np * 4u, sizeof(float));
    CHECK(bm_cpu_pbr_direct_mis_f32(&hs.s, &vw, 512u, BM_PBR_NEE_ONLY, gb, gt,
                                    NULL) == BM_OK,
          "restir gt");

    // 1-spp uniform NEE baseline
    float *nee1 = (float *)xcalloc(np * 4u, sizeof(float));
    CHECK(bm_cpu_pbr_direct_mis_f32(&hs.s, &vw, 1u, BM_PBR_NEE_ONLY, gb, nee1,
                                    NULL) == BM_OK,
          "restir nee1");

    // ReSTIR DI: 4 temporal frames with spatial reuse (M=32, n_spatial=3)
    bm_pbr_restir_cfg rc = bm_pbr_restir_cfg_default();
    bm_pbr_reservoir *r0 =
        (bm_pbr_reservoir *)xcalloc(np, sizeof(bm_pbr_reservoir));
    bm_pbr_reservoir *r1 =
        (bm_pbr_reservoir *)xcalloc(np, sizeof(bm_pbr_reservoir));
    float *rst = (float *)xcalloc(np * 4u, sizeof(float));

    for (uint32_t f = 0u; f < 4u; f++) {
        vw.frame = f;
        CHECK(bm_cpu_pbr_restir_di_f32(&hs.s, &vw, &rc, gb, f > 0u ? gb : NULL,
                                       f > 0u ? r0 : NULL, r1, rst, NULL) ==
                  BM_OK,
              "restir frame %u", f);
        bm_pbr_reservoir *tmp = r0;
        r0 = r1;
        r1 = tmp;
    }

    // Verify finiteness, non-negativity, unbiasedness, and >5x MSE drop
    double mse_nee = 0.0, mse_rst = 0.0;
    double mean_gt = 0.0, mean_rst = 0.0;
    uint32_t valid = 0u, bad = 0u;
    for (size_t i = 0u; i < np; i++) {
        for (int c = 0; c < 4; c++) {
            const float v = rst[i * 4u + (size_t)c];
            if (!isfinite(v) || v < 0.0f) bad++;
        }
        if (gb[i].tri_id == BM_PBR_INVALID) continue;
        const double g = gt[i * 4u];
        const double n = nee1[i * 4u];
        const double r = rst[i * 4u];
        mse_nee += (n - g) * (n - g);
        mse_rst += (r - g) * (r - g);
        mean_gt += g;
        mean_rst += r;
        valid++;
    }
    mse_nee /= (double)valid;
    mse_rst /= (double)valid;
    mean_gt /= (double)valid;
    mean_rst /= (double)valid;
    CHECK(bad == 0u, "restir finite & nonneg (bad=%u)", bad);
    CHECK(fabs(mean_rst - mean_gt) / (mean_gt + 1e-6) < 0.06,
          "restir unbiased mean_rst=%.4f mean_gt=%.4f", mean_rst, mean_gt);
    CHECK(mse_nee > 5.0 * mse_rst,
          "restir >5x MSE drop: mse_nee=%.5f mse_rst=%.5f ratio=%.2fx", mse_nee,
          mse_rst, mse_nee / (mse_rst + 1e-12));

    // Also test 1T == 10T determinism
    float *rst1 = (float *)xcalloc(np * 4u, sizeof(float));
    const bm_pbr_params one = {1u, 0u};
    vw.frame = 0u;
    CHECK(bm_cpu_pbr_restir_di_f32(&hs.s, &vw, &rc, gb, NULL, NULL, r0, rst,
                                   NULL) == BM_OK,
          "restir 10T");
    CHECK(bm_cpu_pbr_restir_di_f32(&hs.s, &vw, &rc, gb, NULL, NULL, r1, rst1,
                                   &one) == BM_OK,
          "restir 1T");
    CHECK(memcmp(rst, rst1, np * 16u) == 0 &&
              memcmp(r0, r1, np * sizeof(bm_pbr_reservoir)) == 0,
          "restir 1T==10T");

    free(gb);
    free(gt);
    free(nee1);
    free(r0);
    free(r1);
    free(rst);
    free(rst1);
    host_scene_free(&hs);
}

// ---------------------------------------------------------------------------
// 5. Multi-bounce Path Tracer: White Furnace, Parallel-Plane Radiosity,
//    Exact Mirror, and Cornell-Box Symmetry
// ---------------------------------------------------------------------------

static void test_cpu_pathtrace(void)
{
    // A. Closed White Furnace Enclosure (all walls emit 1, inner box white
    // Lambertian albedo 1) -> mean radiance == 1.0 across bounces 1, 2, 4, 8
    {
        host_scene hs;
        memset(&hs, 0, sizeof hs);
        hs.n_mat = 2u;
        hs.mats = (bm_pbr_material *)xcalloc(2u, sizeof(bm_pbr_material));
        hs.mats[0] = mk_lambert(0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f); // walls
        hs.mats[1] = mk_lambert(1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f); // white box
        hs.raw_tri = (float *)xcalloc(32u * 9u, sizeof(float));
        hs.raw_mat = (uint32_t *)xcalloc(32u, sizeof(uint32_t));
        uint32_t c = 0u;
        push_box(hs.raw_tri, hs.raw_mat, &c, -4, -4, -4, 4, 4, 4, 0u);
        push_box(hs.raw_tri, hs.raw_mat, &c, -0.6f, -0.6f, -0.6f, 0.6f, 0.6f,
                 0.6f, 1u);
        hs.n_tri = c;
        host_scene_finalize(&hs, 0.0f, 0.0f, 0.0f);

        bm_pbr_view vw;
        memset(&vw, 0, sizeof vw);
        vw.width = 16u;
        vw.height = 16u;
        vw.seed = 0xCAFE157ull;
        vw.cam = mk_cam(0, 0, 2.5f, 0, 0, 0, 0.9f);
        float *rad = (float *)xcalloc(256u * 4u, sizeof(float));
        const uint32_t bounces[4] = {1u, 2u, 4u, 8u};
        for (int bi = 0; bi < 4; bi++) {
            CHECK(bm_cpu_pbr_pathtrace_f32(&hs.s, &vw, 64u, bounces[bi], rad,
                                           NULL) == BM_OK,
                  "furnace b=%u", bounces[bi]);
            double mean = 0.0;
            for (uint32_t i = 0u; i < 256u; i++) mean += rad[i * 4u];
            mean /= 256.0;
            CHECK(fabs(mean - 1.0) < 0.025,
                  "furnace enclosure b=%u mean=%.5f", bounces[bi], mean);
        }
        free(rad);
        host_scene_free(&hs);
    }

    // B. Exact Analytical Parallel-Plane Radiosity Series:
    // Two huge parallel diffuse planes (y = 0 and y = 1, span [-200, 200]^2):
    //   Case B1: both emit Le = 1 with albedo rho = 0.6 -> sum_{k=0}^B rho^k Le
    //   Case B2: bottom emits Le = 1, top emits 0, both albedo rho = 0.6 ->
    //            sum_{m=0}^{floor(B/2)} rho^{2m} Le
    const float rho = 0.6f, le = 1.0f;
    for (int mode = 0; mode < 2; mode++) {
        host_scene hs;
        memset(&hs, 0, sizeof hs);
        hs.n_mat = 2u;
        hs.mats = (bm_pbr_material *)xcalloc(2u, sizeof(bm_pbr_material));
        hs.mats[0] = mk_lambert(rho, rho, rho, le, le, le);
        hs.mats[1] = (mode == 0) ? mk_lambert(rho, rho, rho, le, le, le)
                                 : mk_lambert(rho, rho, rho, 0, 0, 0);
        hs.raw_tri = (float *)xcalloc(4u * 9u, sizeof(float));
        hs.raw_mat = (uint32_t *)xcalloc(4u, sizeof(uint32_t));
        uint32_t c = 0u;
        const float L = 200.0f;
        const float b0[3] = {-L, 0, -L}, b1[3] = {L, 0, -L}, b2[3] = {L, 0, L},
                    b3[3] = {-L, 0, L};
        const float t0[3] = {-L, 1, -L}, t1[3] = {L, 1, -L}, t2[3] = {L, 1, L},
                    t3[3] = {-L, 1, L};
        push_quad(hs.raw_tri, hs.raw_mat, &c, b0, b1, b2, b3, 0u);
        push_quad(hs.raw_tri, hs.raw_mat, &c, t0, t1, t2, t3, 1u);
        hs.n_tri = c;
        host_scene_finalize(&hs, 0.0f, 0.0f, 0.0f);

        bm_pbr_view vw;
        memset(&vw, 0, sizeof vw);
        vw.width = 16u;
        vw.height = 16u;
        vw.seed = 0x777700ull + (uint64_t)mode;
        // Camera between the two planes looking down at bottom plane (y = 0)
        vw.cam = mk_cam(0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.01f, 0.4f);
        float *rad = (float *)xcalloc(256u * 4u, sizeof(float));
        const uint32_t b_list[4] = {1u, 2u, 4u, 8u};
        for (int bi = 0; bi < 4; bi++) {
            const uint32_t B = b_list[bi];
            CHECK(bm_cpu_pbr_pathtrace_f32(&hs.s, &vw, 128u, B, rad, NULL) ==
                      BM_OK,
                  "radiosity mode=%d B=%u", mode, B);
            double mean = 0.0, mean2 = 0.0;
            for (uint32_t i = 0u; i < 256u; i++) {
                mean += rad[i * 4u];
                mean2 += (double)rad[i * 4u] * (double)rad[i * 4u];
            }
            mean /= 256.0;
            const double se = sqrt(fmax(0.0, mean2 / 256.0 - mean * mean) / 256.0);
            double exact = 0.0;
            if (mode == 0) {
                double pk = 1.0;
                for (uint32_t k = 0u; k <= B; k++) {
                    exact += pk * le;
                    pk *= rho;
                }
            } else {
                double pk = 1.0;
                for (uint32_t k = 0u; k <= B; k += 2u) {
                    exact += pk * le;
                    pk *= (double)rho * (double)rho;
                }
            }
            CHECK(fabs(mean - exact) < 5.0 * se + 0.025,
                  "radiosity mode=%d B=%u mean=%.5f exact=%.5f se=%.5f", mode,
                  B, mean, exact, se);
        }
        free(rad);
        host_scene_free(&hs);
    }

    // C. Exact Specular Mirror Reflection
    {
        host_scene hs;
        memset(&hs, 0, sizeof hs);
        hs.n_mat = 2u;
        hs.mats = (bm_pbr_material *)xcalloc(2u, sizeof(bm_pbr_material));
        hs.mats[0] = mk_mirror(1.0f, 1.0f, 1.0f);
        hs.mats[1] = mk_lambert(0, 0, 0, 3.0f, 1.5f, 0.5f); // target emitter
        hs.raw_tri = (float *)xcalloc(4u * 9u, sizeof(float));
        hs.raw_mat = (uint32_t *)xcalloc(4u, sizeof(uint32_t));
        uint32_t c = 0u;
        // Mirror on z = 0 plane, emitter behind camera at z = 4
        const float m0[3] = {-2, -2, 0}, m1[3] = {2, -2, 0}, m2[3] = {2, 2, 0},
                    m3[3] = {-2, 2, 0};
        const float e0[3] = {-3, -3, 4}, e1[3] = {3, -3, 4}, e2[3] = {3, 3, 4},
                    e3[3] = {-3, 3, 4};
        push_quad(hs.raw_tri, hs.raw_mat, &c, m0, m1, m2, m3, 0u);
        push_quad(hs.raw_tri, hs.raw_mat, &c, e0, e1, e2, e3, 1u);
        hs.n_tri = c;
        host_scene_finalize(&hs, 0.0f, 0.0f, 0.0f);

        bm_pbr_view vw;
        memset(&vw, 0, sizeof vw);
        vw.width = 8u;
        vw.height = 8u;
        vw.cam = mk_cam(0, 0, 2, 0, 0, 0, 0.6f);
        float *rad = (float *)xcalloc(64u * 4u, sizeof(float));
        CHECK(bm_cpu_pbr_pathtrace_f32(&hs.s, &vw, 4u, 2u, rad, NULL) == BM_OK,
              "mirror pathtrace");
        for (uint32_t i = 0u; i < 64u; i++) {
            CHECK(fabsf(rad[i * 4u + 0u] - 3.0f) < 1e-4f &&
                      fabsf(rad[i * 4u + 1u] - 1.5f) < 1e-4f &&
                      fabsf(rad[i * 4u + 2u] - 0.5f) < 1e-4f,
                  "mirror reflected color px=%u (%.3f %.3f %.3f)", i,
                  rad[i * 4u], rad[i * 4u + 1u], rad[i * 4u + 2u]);
        }
        free(rad);
        host_scene_free(&hs);
    }

    // D. Symmetric Cornell-Box Left/Right Parity & Non-Negativity
    {
        host_scene hs;
        make_cornell_scene(&hs, 1, 1);
        const uint32_t W = 32u, H = 32u;
        bm_pbr_view vw;
        memset(&vw, 0, sizeof vw);
        vw.width = W;
        vw.height = H;
        vw.seed = 0xC04E11ull;
        vw.cam = mk_cam(0.0f, 0.0f, 2.7f, 0.0f, 0.0f, 0.0f, 0.85f);
        float *rad = (float *)xcalloc((size_t)W * H * 4u, sizeof(float));
        CHECK(bm_cpu_pbr_pathtrace_f32(&hs.s, &vw, 64u, 4u, rad, NULL) == BM_OK,
              "cornell symmetric");
        double left_sum = 0.0, right_sum = 0.0;
        uint32_t bad = 0u;
        for (uint32_t y = 0u; y < H; y++) {
            for (uint32_t x = 0u; x < W; x++) {
                const float *p = rad + ((size_t)y * W + x) * 4u;
                for (int k = 0; k < 4; k++) {
                    if (!isfinite(p[k]) || p[k] < 0.0f) bad++;
                }
                if (x < W / 2u) {
                    left_sum += p[0] + p[1] + p[2];
                } else {
                    right_sum += p[0] + p[1] + p[2];
                }
            }
        }
        CHECK(bad == 0u, "cornell finite nonneg (bad=%u)", bad);
        CHECK(fabs(left_sum - right_sum) / (left_sum + right_sum + 1e-6) < 0.03,
              "cornell L/R symmetry L=%.2f R=%.2f", left_sum, right_sum);
        free(rad);
        host_scene_free(&hs);
    }
}

// ---------------------------------------------------------------------------
// 6. 5-Level A-Trous SVGF Denoiser Proofs
// ---------------------------------------------------------------------------

static void test_cpu_svgf(void)
{
    const uint32_t W = 64u, H = 64u;
    const size_t np = (size_t)W * H;
    bm_pbr_gbuffer *gb = (bm_pbr_gbuffer *)xcalloc(np, sizeof(bm_pbr_gbuffer));
    bm_pbr_svgf_history *h0 =
        (bm_pbr_svgf_history *)xcalloc(np, sizeof(bm_pbr_svgf_history));
    bm_pbr_svgf_history *h1 =
        (bm_pbr_svgf_history *)xcalloc(np, sizeof(bm_pbr_svgf_history));
    float *col = (float *)xcalloc(np * 4u, sizeof(float));
    float *out = (float *)xcalloc(np * 4u, sizeof(float));
    float *out1 = (float *)xcalloc(np * 4u, sizeof(float));
    bm_pbr_svgf_cfg cfg = bm_pbr_svgf_cfg_default();

    // A. Exact constant-signal preservation across levels 1..5
    for (size_t i = 0u; i < np; i++) {
        gb[i].hit_t = 3.0f;
        gb[i].normal[2] = 1.0f;
        gb[i].tri_id = 0u;
        col[i * 4u + 0u] = 0.7f;
        col[i * 4u + 1u] = 0.4f;
        col[i * 4u + 2u] = 0.2f;
        col[i * 4u + 3u] = 1.0f;
    }
    for (uint32_t lv = 1u; lv <= 5u; lv++) {
        cfg.levels = lv;
        CHECK(bm_cpu_pbr_svgf_denoise_f32(W, H, &cfg, col, gb, NULL, NULL, h0,
                                          out, NULL) == BM_OK,
              "svgf const lv=%u", lv);
        float max_err = 0.0f;
        for (size_t i = 0u; i < np; i++) {
            max_err = fmaxf(max_err, fabsf(out[i * 4u + 0u] - 0.7f));
            max_err = fmaxf(max_err, fabsf(out[i * 4u + 1u] - 0.4f));
            max_err = fmaxf(max_err, fabsf(out[i * 4u + 2u] - 0.2f));
            max_err = fmaxf(max_err, fabsf(out[i * 4u + 3u] - 1.0f));
        }
        CHECK(max_err < 1e-6f, "svgf const preserve lv=%u err=%.3e", lv,
              max_err);
    }

    // B. Strict zero-bleeding edge preservation across normal step AND depth step
    cfg = bm_pbr_svgf_cfg_default();
    for (int edge_kind = 0; edge_kind < 2; edge_kind++) {
        for (uint32_t y = 0u; y < H; y++) {
            for (uint32_t x = 0u; x < W; x++) {
                const size_t i = (size_t)y * W + x;
                memset(&gb[i], 0, sizeof gb[i]);
                gb[i].tri_id = x < W / 2u ? 0u : 1u;
                if (x < W / 2u) {
                    gb[i].hit_t = 2.0f;
                    gb[i].normal[2] = 1.0f;
                    col[i * 4u + 0u] = 1.0f;
                    col[i * 4u + 1u] = 0.0f;
                    col[i * 4u + 2u] = 0.0f;
                } else {
                    gb[i].hit_t = (edge_kind == 0) ? 2.0f : 12.0f;
                    gb[i].normal[edge_kind == 0 ? 1 : 2] = 1.0f;
                    col[i * 4u + 0u] = 0.0f;
                    col[i * 4u + 1u] = 0.0f;
                    col[i * 4u + 2u] = 1.0f;
                }
                col[i * 4u + 3u] = 1.0f;
            }
        }
        CHECK(bm_cpu_pbr_svgf_denoise_f32(W, H, &cfg, col, gb, NULL, NULL, h0,
                                          out, NULL) == BM_OK,
              "svgf edge %d", edge_kind);
        float max_bleed = 0.0f;
        for (uint32_t y = 0u; y < H; y++) {
            for (uint32_t x = 0u; x < W; x++) {
                const size_t i = (size_t)y * W + x;
                if (x < W / 2u) {
                    max_bleed = fmaxf(max_bleed, fabsf(out[i * 4u + 2u]));
                } else {
                    max_bleed = fmaxf(max_bleed, fabsf(out[i * 4u + 0u]));
                }
            }
        }
        CHECK(max_bleed < 1e-5f, "svgf edge zero bleed kind=%d bleed=%.3e",
              edge_kind, max_bleed);
    }

    // C. Variance reduction >4x MSE drop on noisy MC input (temporal + spatial)
    uint64_t rs = 0x56F0157ull;
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            const size_t i = (size_t)y * W + x;
            memset(&gb[i], 0, sizeof gb[i]);
            gb[i].hit_t = 3.0f;
            gb[i].normal[2] = 1.0f;
            gb[i].pos[0] = (float)x * 0.05f;
            gb[i].pos[1] = (float)y * 0.05f;
            gb[i].tri_id = 0u;
        }
    }
    double mse_in = 0.0, mse_out = 0.0;
    for (int f = 0; f < 5; f++) {
        mse_in = 0.0;
        for (size_t i = 0u; i < np; i++) {
            const float n0 = (rng_f01(&rs) - 0.5f) * 0.6f;
            const float n1 = (rng_f01(&rs) - 0.5f) * 0.6f;
            const float n2 = (rng_f01(&rs) - 0.5f) * 0.6f;
            col[i * 4u + 0u] = fmaxf(0.0f, 0.5f + n0);
            col[i * 4u + 1u] = fmaxf(0.0f, 0.5f + n1);
            col[i * 4u + 2u] = fmaxf(0.0f, 0.5f + n2);
            col[i * 4u + 3u] = 1.0f;
            const double d = (double)col[i * 4u + 0u] - 0.5;
            mse_in += d * d;
        }
        CHECK(bm_cpu_pbr_svgf_denoise_f32(W, H, &cfg, col, gb,
                                          f > 0 ? gb : NULL, f > 0 ? h0 : NULL,
                                          h1, out, NULL) == BM_OK,
              "svgf noisy frame %d", f);
        bm_pbr_svgf_history *tmp = h0;
        h0 = h1;
        h1 = tmp;
    }
    for (size_t i = 0u; i < np; i++) {
        const double d = (double)out[i * 4u + 0u] - 0.5;
        mse_out += d * d;
    }
    mse_in /= (double)np;
    mse_out /= (double)np;
    CHECK(mse_in > 4.0 * mse_out,
          "svgf >4x MSE drop: mse_in=%.5f mse_out=%.5f ratio=%.2fx", mse_in,
          mse_out, mse_in / (mse_out + 1e-12));

    // 1T == 10T bit-exact parity
    const bm_pbr_params one = {1u, 0u};
    CHECK(bm_cpu_pbr_svgf_denoise_f32(W, H, &cfg, col, gb, NULL, NULL, h0, out,
                                      NULL) == BM_OK,
          "svgf 10T");
    CHECK(bm_cpu_pbr_svgf_denoise_f32(W, H, &cfg, col, gb, NULL, NULL, h1, out1,
                                      &one) == BM_OK,
          "svgf 1T");
    CHECK(memcmp(out, out1, np * 16u) == 0 &&
              memcmp(h0, h1, np * sizeof(bm_pbr_svgf_history)) == 0,
          "svgf 1T==10T");

    free(gb);
    free(h0);
    free(h1);
    free(col);
    free(out);
    free(out1);
}

// ---------------------------------------------------------------------------
// 7. 4-Thread CPU TSan Stress (also exercises pthread_key_t TLS destructor)
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    int tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    host_scene hs;
    make_cornell_scene(&hs, a->tid & 1, 1);
    const uint32_t W = 24u, H = 16u;
    const size_t np = (size_t)W * H;
    bm_pbr_view vw;
    memset(&vw, 0, sizeof vw);
    vw.width = W;
    vw.height = H;
    vw.seed = 1000u + (uint64_t)a->tid * 97u;
    vw.cam = mk_cam(0, 0, 2.7f, 0, 0, 0, 0.9f);
    const bm_pbr_params p = {2u + (uint32_t)(a->tid & 1), 0u};

    bm_pbr_gbuffer *gb = (bm_pbr_gbuffer *)xcalloc(np, sizeof(bm_pbr_gbuffer));
    bm_pbr_reservoir *ro =
        (bm_pbr_reservoir *)xcalloc(np, sizeof(bm_pbr_reservoir));
    bm_pbr_svgf_history *ho =
        (bm_pbr_svgf_history *)xcalloc(np, sizeof(bm_pbr_svgf_history));
    float *rad = (float *)xcalloc(np * 4u, sizeof(float));
    float *den = (float *)xcalloc(np * 4u, sizeof(float));
    const bm_pbr_restir_cfg rc = bm_pbr_restir_cfg_default();
    const bm_pbr_svgf_cfg sc = bm_pbr_svgf_cfg_default();

    for (int it = 0; it < 2; it++) {
        if (bm_cpu_pbr_trace_primary_f32(&hs.s, &vw, NULL, gb, &p) != BM_OK)
            a->fails++;
        if (bm_cpu_pbr_direct_mis_f32(&hs.s, &vw, 2u, BM_PBR_MIS, gb, rad,
                                      &p) != BM_OK)
            a->fails++;
        if (bm_cpu_pbr_restir_di_f32(&hs.s, &vw, &rc, gb, NULL, NULL, ro, rad,
                                     &p) != BM_OK)
            a->fails++;
        if (bm_cpu_pbr_pathtrace_f32(&hs.s, &vw, 2u, 2u, rad, &p) != BM_OK)
            a->fails++;
        if (bm_cpu_pbr_svgf_denoise_f32(W, H, &sc, rad, gb, NULL, NULL, ho, den,
                                        &p) != BM_OK)
            a->fails++;
    }
    free(gb);
    free(ro);
    free(ho);
    free(rad);
    free(den);
    host_scene_free(&hs);
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0,
              "cpu tsan create %d", i);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan worker %d fails=%d", i,
              args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// 8. Axis-aligned slab culling, tiny/extreme normal scaling, HDR SVGF, lights
// ---------------------------------------------------------------------------

static void test_cpu_hardening(void)
{
    // A. Off-axis triangles + axis-aligned rays hitting tfr == -INFINITY
    // and tnr == +INFINITY in both scalar slab() and NEON 4-ray pkt_box().
    float raw[4 * 9] = {
        2.0f, 2.0f, 0.0f, 3.0f, 2.0f, 0.0f, 2.0f, 3.0f, 0.0f,
        2.0f, 2.0f, -1.0f, 3.0f, 2.0f, -1.0f, 2.0f, 3.0f, -1.0f,
        -3.0f, -3.0f, 0.0f, -2.0f, -3.0f, 0.0f, -3.0f, -2.0f, 0.0f,
        // Tiny triangle: |e1 x e2| = 1e-20 (d2 = 1e-40 flushes on FTZ GPU)
        0.0f, 0.0f, 0.0f, 1.0e-10f, 0.0f, 0.0f, 0.0f, 1.0e-10f, 0.0f,
    };
    bm_pbr_bvh_node nodes[4];
    bm_pbr_tri ptris[4];
    uint32_t perm[4];
    uint32_t nn = 0u;
    CHECK(bm_cpu_pbr_build_bvh_f32(4u, raw, NULL, nodes, ptris, perm, &nn,
                                   NULL) == BM_OK,
          "hardening build_bvh");
    bm_pbr_material mat = mk_lambert(0.8f, 0.8f, 0.8f, 0.0f, 0.0f, 0.0f);
    bm_pbr_scene sc = {4u, nn, 1u, 0u, nodes, ptris, &mat, NULL, 0.0f,
                       {1.0f, 1.0f, 1.0f}};

    // 8 caller rays -> exercises NEON 4-wide packet path twice.
    bm_pbr_ray rays[8];
    memset(rays, 0, sizeof rays);
    for (int k = 0; k < 8; k++) {
        rays[k].tmin = 0.0f;
        rays[k].tmax = 20.0f;
    }
    // Rays 0..3: strict off-axis misses with exact 0 components (tfr == -Inf
    // when origin > box.hi and d = (0,0,-1); tnr == +Inf when origin < box.lo).
    rays[0].org[0] = 5.0f;
    rays[0].org[1] = 5.0f;
    rays[0].org[2] = 5.0f;
    rays[0].dir[2] = -1.0f;
    rays[1].org[0] = -5.0f;
    rays[1].org[1] = -5.0f;
    rays[1].org[2] = 5.0f;
    rays[1].dir[2] = -1.0f;
    rays[2].org[0] = 5.0f;
    rays[2].org[1] = 0.5f;
    rays[2].org[2] = 5.0f;
    rays[2].dir[0] = -1.0f;
    rays[3].org[0] = 0.5f;
    rays[3].org[1] = 5.0f;
    rays[3].org[2] = 5.0f;
    rays[3].dir[1] = -1.0f;
    // Ray 4: axis-aligned hit on triangle 0 at t = 5
    rays[4].org[0] = 2.25f;
    rays[4].org[1] = 2.25f;
    rays[4].org[2] = 5.0f;
    rays[4].dir[2] = -1.0f;
    // Ray 5: hit on tiny triangle 3 with unit axis-aligned ray
    rays[5].org[0] = 0.2e-10f;
    rays[5].org[1] = 0.2e-10f;
    rays[5].org[2] = 1.0f;
    rays[5].dir[2] = -1.0f;
    // Ray 6: hit on tiny triangle 3 with 1e25 unnormalized caller ray
    rays[6].org[0] = 0.2e-10f;
    rays[6].org[1] = 0.2e-10f;
    rays[6].org[2] = 1.0f;
    rays[6].dir[2] = -1.0e25f;
    // Ray 7: off-axis miss with 1e25 unnormalized caller ray
    rays[7].org[0] = 5.0f;
    rays[7].org[1] = 5.0f;
    rays[7].org[2] = 5.0f;
    rays[7].dir[2] = -1.0e25f;

    bm_pbr_view vw;
    memset(&vw, 0, sizeof vw);
    vw.width = 8u;
    vw.height = 1u;
    vw.cam = mk_cam(0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.8f);
    bm_pbr_gbuffer gb[8];
    CHECK(bm_cpu_pbr_trace_primary_f32(&sc, &vw, rays, gb, NULL) == BM_OK,
          "hardening trace caller rays");
    for (int k = 0; k < 4; k++) {
        CHECK(gb[k].tri_id == BM_PBR_INVALID,
              "hardening off-axis miss k=%d got=%u", k, gb[k].tri_id);
    }
    CHECK(gb[7].tri_id == BM_PBR_INVALID,
          "hardening 1e25 miss got=%u", gb[7].tri_id);
    CHECK(gb[4].tri_id == 0u && fabsf(gb[4].hit_t - 5.0f) < 1e-5f,
          "hardening axis hit tri=%u t=%.5f", gb[4].tri_id, gb[4].hit_t);
    for (int k = 5; k <= 6; k++) {
        const float exp_t = (k == 5) ? 1.0f : 1.0e-25f;
        CHECK(gb[k].tri_id == 3u &&
                  fabsf(gb[k].hit_t - exp_t) <= 1.0e-5f * exp_t &&
                  isfinite(gb[k].normal[0]) && isfinite(gb[k].normal[1]) &&
                  fabsf(gb[k].normal[2] - 1.0f) < 1e-5f &&
                  fabsf(gb[k].wo[2] - 1.0f) < 1e-5f,
              "hardening tiny tri k=%d id=%u t=%.3e n=(%.3f,%.3f,%.3f) wo=(%.3f,%.3f,%.3f)",
              k, gb[k].tri_id, gb[k].hit_t, gb[k].normal[0], gb[k].normal[1],
              gb[k].normal[2], gb[k].wo[0], gb[k].wo[1], gb[k].wo[2]);
    }

    // B. Extreme cam.up scales (1e-8 and 1e25) match unit cam.up = (0,1,0).
    bm_pbr_gbuffer gb_ref[8], gb_up[8];
    CHECK(bm_cpu_pbr_trace_primary_f32(&sc, &vw, NULL, gb_ref, NULL) == BM_OK,
          "hardening cam ref");
    const float up_scales[2] = {1.0e-8f, 1.0e25f};
    for (int ui = 0; ui < 2; ui++) {
        bm_pbr_view vu = vw;
        vu.cam.up[1] = up_scales[ui];
        CHECK(bm_cpu_pbr_trace_primary_f32(&sc, &vu, NULL, gb_up, NULL) ==
                  BM_OK,
              "hardening cam up=%.1e", up_scales[ui]);
        CHECK(memcmp(gb_ref, gb_up, sizeof gb_ref) == 0,
              "hardening cam up=%.1e exact parity", up_scales[ui]);
    }

    // C. Extreme gbuffer normal/wo scales (1e-20 and 1e25) in direct_mis.
    bm_pbr_gbuffer ngb[4];
    float rad_ref[16], rad_ext[16];
    memset(ngb, 0, sizeof ngb);
    for (int k = 0; k < 4; k++) {
        ngb[k].hit_t = 1.0f;
        ngb[k].tri_id = 0u;
        ngb[k].normal[2] = 1.0f;
        ngb[k].wo[2] = 1.0f;
    }
    vw.width = 4u;
    CHECK(bm_cpu_pbr_direct_mis_f32(&sc, &vw, 8u, BM_PBR_BSDF_ONLY, ngb,
                                    rad_ref, NULL) == BM_OK,
          "hardening direct ref");
    const float n_scales[2] = {1.0e-20f, 1.0e25f};
    for (int ni = 0; ni < 2; ni++) {
        for (int k = 0; k < 4; k++) {
            ngb[k].normal[2] = n_scales[ni];
            ngb[k].wo[2] = n_scales[ni];
        }
        CHECK(bm_cpu_pbr_direct_mis_f32(&sc, &vw, 8u, BM_PBR_BSDF_ONLY, ngb,
                                        rad_ext, NULL) == BM_OK,
              "hardening direct n=%.1e", n_scales[ni]);
        for (int i = 0; i < 16; i++) {
            CHECK(isfinite(rad_ext[i]) &&
                      fabsf(rad_ext[i] - rad_ref[i]) < 1e-5f,
                  "hardening direct n=%.1e i=%d got=%.4f ref=%.4f",
                  n_scales[ni], i, rad_ext[i], rad_ref[i]);
        }
    }

    // D. Finite 1e20 HDR 2-frame SVGF keeps hist_out and out finite.
    const uint32_t SW = 16u, SH = 16u;
    const size_t snp = (size_t)SW * SH;
    bm_pbr_gbuffer *sgb =
        (bm_pbr_gbuffer *)xcalloc(snp, sizeof(bm_pbr_gbuffer));
    bm_pbr_svgf_history *sh0 =
        (bm_pbr_svgf_history *)xcalloc(snp, sizeof(bm_pbr_svgf_history));
    bm_pbr_svgf_history *sh1 =
        (bm_pbr_svgf_history *)xcalloc(snp, sizeof(bm_pbr_svgf_history));
    float *scol = (float *)xcalloc(snp * 4u, sizeof(float));
    float *sout = (float *)xcalloc(snp * 4u, sizeof(float));
    for (size_t i = 0u; i < snp; i++) {
        sgb[i].hit_t = 2.0f;
        sgb[i].normal[2] = 1.0f;
        sgb[i].tri_id = 0u;
        scol[i * 4u + 0u] = 1.0e20f;
        scol[i * 4u + 1u] = 1.0e20f;
        scol[i * 4u + 2u] = 1.0e20f;
        scol[i * 4u + 3u] = 1.0f;
    }
    const bm_pbr_svgf_cfg scfg = bm_pbr_svgf_cfg_default();
    CHECK(bm_cpu_pbr_svgf_denoise_f32(SW, SH, &scfg, scol, sgb, NULL, NULL, sh0,
                                      sout, NULL) == BM_OK,
          "hardening svgf hdr f0");
    CHECK(bm_cpu_pbr_svgf_denoise_f32(SW, SH, &scfg, scol, sgb, sgb, sh0, sh1,
                                      sout, NULL) == BM_OK,
          "hardening svgf hdr f1");
    uint32_t nonfin = 0u;
    for (size_t i = 0u; i < snp; i++) {
        for (int k = 0; k < 4; k++) {
            if (!isfinite(sh1[i].color[k]) || !isfinite(sh1[i].moments[k]) ||
                !isfinite(sout[i * 4u + (size_t)k])) {
                nonfin++;
            }
        }
    }
    CHECK(nonfin == 0u, "hardening svgf hdr finite (bad=%u)", nonfin);
    free(sgb);
    free(sh0);
    free(sh1);
    free(scol);
    free(sout);

    // E. bm_pbr_lights_build overlap rejection & query-mode power overflow.
    bm_pbr_material huge_em = mk_lambert(0.0f, 0.0f, 0.0f, 1e30f, 1e30f, 1e30f);
    float huge_tri[9] = {0.0f, 0.0f, 0.0f, 1e6f, 0.0f, 0.0f, 0.0f, 1e6f, 0.0f};
    uint32_t nl = 0u;
    float pwr = 0.0f;
    CHECK(bm_pbr_lights_build(1u, huge_tri, NULL, 1u, &huge_em, NULL, 0u, &nl,
                              &pwr) == BM_ERR_NONFINITE,
          "hardening lights query overflow");
    bm_pbr_light lbuf[2];
    memset(lbuf, 0x5A, sizeof lbuf);
    CHECK(bm_pbr_lights_build(1u, huge_tri, NULL, 1u, &huge_em, lbuf, 2u, &nl,
                              &pwr) == BM_ERR_NONFINITE,
          "hardening lights build overflow");
    CHECK(((const uint8_t *)lbuf)[0] == 0x5Au,
          "hardening lights overflow atomic");
    // Overlap between out and tri/mats must return BM_ERR_ARG
    bm_pbr_material ok_em = mk_lambert(0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
    bm_pbr_light aliased[2];
    memcpy(aliased, raw, 9u * sizeof(float));
    CHECK(bm_pbr_lights_build(1u, (const float *)aliased, NULL, 1u, &ok_em,
                              aliased, 1u, &nl, &pwr) == BM_ERR_ARG,
          "hardening lights overlap tri");
}

// ---------------------------------------------------------------------------
// Metal GPU and Whole-Machine HETERO Tests (hw)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t n)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:(n > 0u ? n : 64u)
                         options:MTLResourceStorageModeShared];
    CHECK(b != nil, "alloc shared %zu", n);
    return b;
}

static id<MTLBuffer> mk_private(id<MTLDevice> dev, size_t n)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:(n > 0u ? n : 64u)
                         options:MTLResourceStorageModePrivate];
    CHECK(b != nil, "alloc private %zu", n);
    return b;
}

static id<MTLBuffer> mk_canary_buf(id<MTLDevice> dev, size_t payload,
                                   size_t off, const void *src)
{
    const size_t total = off + payload + 64u;
    id<MTLBuffer> b = mk_shared(dev, total);
    memset(b.contents, 0xA5, total);
    if (src != NULL) memcpy((uint8_t *)b.contents + off, src, payload);
    return b;
}

static int check_canaries(id<MTLBuffer> b, size_t payload, size_t off)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    for (size_t i = off + payload; i < off + payload + 64u; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    return 1;
}

static float max_abs_f32(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static int gbuf_close(const bm_pbr_gbuffer *a, const bm_pbr_gbuffer *b,
                      size_t np, float tol)
{
    for (size_t i = 0u; i < np; i++) {
        if (a[i].tri_id != b[i].tri_id || a[i].mat_id != b[i].mat_id) return 0;
        if (fabsf(a[i].hit_t - b[i].hit_t) > tol) return 0;
        for (int k = 0; k < 3; k++) {
            if (fabsf(a[i].pos[k] - b[i].pos[k]) > tol ||
                fabsf(a[i].normal[k] - b[i].normal[k]) > tol ||
                fabsf(a[i].wo[k] - b[i].wo[k]) > tol) {
                return 0;
            }
        }
        for (int k = 0; k < 2; k++) {
            if (fabsf(a[i].bary[k] - b[i].bary[k]) > tol ||
                fabsf(a[i].motion[k] - b[i].motion[k]) > tol) {
                return 0;
            }
        }
    }
    return 1;
}

typedef struct gpu_scene_bufs {
    id<MTLBuffer> nodes;
    id<MTLBuffer> tris;
    id<MTLBuffer> mats;
    id<MTLBuffer> lights;
    bm_pbr_gpu_scene gs;
} gpu_scene_bufs;

static gpu_scene_bufs upload_scene(id<MTLDevice> dev, const host_scene *hs)
{
    gpu_scene_bufs g;
    g.nodes = mk_shared(dev, (size_t)hs->n_nodes * sizeof(bm_pbr_bvh_node));
    g.tris = mk_shared(dev, (size_t)hs->n_tri * sizeof(bm_pbr_tri));
    g.mats = mk_shared(dev, (size_t)hs->n_mat * sizeof(bm_pbr_material));
    g.lights = hs->n_light > 0u
                   ? mk_shared(dev, (size_t)hs->n_light * sizeof(bm_pbr_light))
                   : nil;
    memcpy(g.nodes.contents, hs->nodes,
           (size_t)hs->n_nodes * sizeof(bm_pbr_bvh_node));
    memcpy(g.tris.contents, hs->tris, (size_t)hs->n_tri * sizeof(bm_pbr_tri));
    memcpy(g.mats.contents, hs->mats,
           (size_t)hs->n_mat * sizeof(bm_pbr_material));
    if (hs->n_light > 0u) {
        memcpy(g.lights.contents, hs->lights,
               (size_t)hs->n_light * sizeof(bm_pbr_light));
    }
    memset(&g.gs, 0, sizeof g.gs);
    g.gs.n_tri = hs->n_tri;
    g.gs.n_nodes = hs->n_nodes;
    g.gs.n_mat = hs->n_mat;
    g.gs.n_light = hs->n_light;
    g.gs.nodes = (__bridge void *)g.nodes;
    g.gs.tris = (__bridge void *)g.tris;
    g.gs.mats = (__bridge void *)g.mats;
    g.gs.lights = (__bridge void *)g.lights;
    g.gs.light_power = hs->light_power;
    memcpy(g.gs.env, hs->s.env, sizeof g.gs.env);
    return g;
}

static void test_gpu_bvh(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_pbr *ctx_gpu = NULL, *ctx_cpu = NULL, *ctx_het = NULL;
    CHECK(bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PBR_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PBR_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK,
          "create cpu: %s", msg);
    CHECK(bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PBR_HETERO, &ctx_het, msg, sizeof msg) == BM_OK,
          "create hetero: %s", msg);

    uint64_t rs = 0x157B74ull;
    const uint32_t sizes[] = {1u, 2u, 3u, 17u, 257u, 4096u, 65536u};
    for (size_t si = 0u; si < sizeof sizes / sizeof sizes[0]; si++) {
        const uint32_t n = sizes[si];
        const uint32_t maxn = n > 1u ? n - 1u : 1u;
        id<MTLBuffer> btri = mk_shared(dev, (size_t)n * 36u);
        id<MTLBuffer> bmat = mk_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bnd = mk_shared(dev, (size_t)maxn * sizeof(bm_pbr_bvh_node));
        id<MTLBuffer> bpt = mk_shared(dev, (size_t)n * sizeof(bm_pbr_tri));
        id<MTLBuffer> bpr = mk_shared(dev, (size_t)n * 4u);
        float *ft = (float *)btri.contents;
        uint32_t *fm = (uint32_t *)bmat.contents;
        for (uint32_t i = 0u; i < n; i++) {
            const float cx = (rng_f01(&rs) - 0.5f) * 30.0f;
            const float cy = (rng_f01(&rs) - 0.5f) * 30.0f;
            const float cz = (rng_f01(&rs) - 0.5f) * 30.0f;
            for (int v = 0; v < 3; v++) {
                ft[i * 9u + v * 3 + 0] = cx + (rng_f01(&rs) - 0.5f);
                ft[i * 9u + v * 3 + 1] = cy + (rng_f01(&rs) - 0.5f);
                ft[i * 9u + v * 3 + 2] = cz + (rng_f01(&rs) - 0.5f);
            }
            fm[i] = i & 3u;
        }
        uint32_t nn = 0u;
        bm_pbr_info info;
        CHECK(bm_gpu_pbr_build_bvh_f32(
                  ctx_gpu, n, (__bridge void *)btri, (__bridge void *)bmat,
                  (__bridge void *)bnd, (__bridge void *)bpt,
                  (__bridge void *)bpr, &nn, NULL, &info) == BM_OK,
              "gpu build_bvh n=%u", n);
        CHECK(nn == maxn && info.gpu_items == n && info.cpu_items == 0u,
              "gpu build_bvh info n=%u nn=%u", n, nn);
        CHECK(bm_pbr_bvh_check(n, ft, nn, (const bm_pbr_bvh_node *)bnd.contents,
                               (const bm_pbr_tri *)bpt.contents,
                               (const uint32_t *)bpr.contents, NULL) == BM_OK,
              "gpu bvh_check n=%u", n);

        // Verify GPU LBVH traces identical primary hits to CPU SAH BVH!
        if (n <= 4096u) {
            bm_pbr_bvh_node *cnd =
                (bm_pbr_bvh_node *)xcalloc(maxn, sizeof(bm_pbr_bvh_node));
            bm_pbr_tri *cpt = (bm_pbr_tri *)xcalloc(n, sizeof(bm_pbr_tri));
            uint32_t *cpr = (uint32_t *)xcalloc(n, sizeof(uint32_t));
            uint32_t cnn = 0u;
            CHECK(bm_cpu_pbr_build_bvh_f32(n, ft, fm, cnd, cpt, cpr, &cnn,
                                           NULL) == BM_OK,
                  "cpu ref bvh n=%u", n);
            bm_pbr_material mats[4];
            for (int k = 0; k < 4; k++) {
                mats[k] = mk_lambert(0.5f, 0.5f, 0.5f, 0, 0, 0);
            }
            bm_pbr_scene cs = {n, cnn, 4u, 0u, cnd, cpt, mats, NULL, 0.0f, {0}};
            bm_pbr_scene gs = {n,
                               nn,
                               4u,
                               0u,
                               (const bm_pbr_bvh_node *)bnd.contents,
                               (const bm_pbr_tri *)bpt.contents,
                               mats,
                               NULL,
                               0.0f,
                               {0}};
            bm_pbr_view vw;
            memset(&vw, 0, sizeof vw);
            vw.width = 32u;
            vw.height = 24u;
            vw.cam = mk_cam(0, 2, 22, 0, 0, 0, 0.9f);
            bm_pbr_gbuffer *ga =
                (bm_pbr_gbuffer *)xcalloc(768u, sizeof(bm_pbr_gbuffer));
            bm_pbr_gbuffer *gb =
                (bm_pbr_gbuffer *)xcalloc(768u, sizeof(bm_pbr_gbuffer));
            CHECK(bm_cpu_pbr_trace_primary_f32(&cs, &vw, NULL, ga, NULL) ==
                      BM_OK,
                  "trace cpu sah");
            CHECK(bm_cpu_pbr_trace_primary_f32(&gs, &vw, NULL, gb, NULL) ==
                      BM_OK,
                  "trace gpu lbvh");
            CHECK(gbuf_close(ga, gb, 768u, 1e-5f),
                  "gpu lbvh == cpu sah primary hits n=%u", n);
            free(cnd);
            free(cpt);
            free(cpr);
            free(ga);
            free(gb);
        }

        // Non-finite vertex check on GPU
        if (n == 17u) {
            ft[5] = NAN;
            CHECK(bm_gpu_pbr_build_bvh_f32(
                      ctx_gpu, n, (__bridge void *)btri, NULL,
                      (__bridge void *)bnd, (__bridge void *)bpt,
                      (__bridge void *)bpr, &nn, NULL, NULL) ==
                      BM_ERR_NONFINITE,
                  "gpu build_bvh nan");
        }
    }

    bm_gpu_pbr_free(ctx_gpu);
    bm_gpu_pbr_free(ctx_cpu);
    bm_gpu_pbr_free(ctx_het);
}

static void test_gpu_parity_and_modes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    host_scene hs;
    make_cornell_scene(&hs, 0, 1);
    gpu_scene_bufs gsb = upload_scene(dev, &hs);

    const bm_pbr_mode modes[4] = {BM_PBR_GPU, BM_PBR_CPU, BM_PBR_AUTO,
                                  BM_PBR_HETERO};
    bm_gpu_pbr *ctxs[4] = {NULL, NULL, NULL, NULL};
    char msg[256] = "";
    for (int m = 0; m < 4; m++) {
        CHECK(bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                                modes[m], &ctxs[m], msg, sizeof msg) == BM_OK,
              "create mode %d: %s", m, msg);
    }

    // Shapes: aligned (64x48), odd width (33x32 -> step=8 for rad, 4 for gbuf),
    // and tiny height (17x3 -> step >= h fallback to whole GPU under HETERO).
    const uint32_t shapes[3][2] = {{64u, 48u}, {33u, 32u}, {17u, 3u}};
    const bm_pbr_restir_cfg rcfg = bm_pbr_restir_cfg_default();
    const bm_pbr_svgf_cfg scfg = bm_pbr_svgf_cfg_default();

    for (int si = 0; si < 3; si++) {
        const uint32_t W = shapes[si][0], H = shapes[si][1];
        const size_t np = (size_t)W * H;
        bm_pbr_view vw;
        memset(&vw, 0, sizeof vw);
        vw.width = W;
        vw.height = H;
        vw.seed = 0x157ABCull + (uint64_t)si;
        vw.flags = BM_PBR_VIEW_PREV;
        vw.cam = mk_cam(0, 0, 2.7f, 0, 0, 0, 0.9f);
        vw.prev = mk_cam(0.05f, 0, 2.7f, 0, 0, 0, 0.9f);

        // CPU references for all 5 row operations
        bm_pbr_gbuffer *ref_gb =
            (bm_pbr_gbuffer *)xcalloc(np, sizeof(bm_pbr_gbuffer));
        float *ref_dir = (float *)xcalloc(np * 4u, sizeof(float));
        bm_pbr_reservoir *ref_r0 =
            (bm_pbr_reservoir *)xcalloc(np, sizeof(bm_pbr_reservoir));
        bm_pbr_reservoir *ref_r1 =
            (bm_pbr_reservoir *)xcalloc(np, sizeof(bm_pbr_reservoir));
        float *ref_rst = (float *)xcalloc(np * 4u, sizeof(float));
        float *ref_pt = (float *)xcalloc(np * 4u, sizeof(float));
        bm_pbr_svgf_history *ref_h0 =
            (bm_pbr_svgf_history *)xcalloc(np, sizeof(bm_pbr_svgf_history));
        bm_pbr_svgf_history *ref_h1 =
            (bm_pbr_svgf_history *)xcalloc(np, sizeof(bm_pbr_svgf_history));
        float *ref_sv = (float *)xcalloc(np * 4u, sizeof(float));

        CHECK(bm_cpu_pbr_trace_primary_f32(&hs.s, &vw, NULL, ref_gb, NULL) ==
                  BM_OK,
              "ref primary");
        CHECK(bm_cpu_pbr_direct_mis_f32(&hs.s, &vw, 4u, BM_PBR_MIS, ref_gb,
                                        ref_dir, NULL) == BM_OK,
              "ref direct");
        CHECK(bm_cpu_pbr_restir_di_f32(&hs.s, &vw, &rcfg, ref_gb, NULL, NULL,
                                       ref_r0, ref_rst, NULL) == BM_OK,
              "ref restir f0");
        vw.frame = 1u;
        CHECK(bm_cpu_pbr_restir_di_f32(&hs.s, &vw, &rcfg, ref_gb, ref_gb,
                                       ref_r0, ref_r1, ref_rst, NULL) == BM_OK,
              "ref restir f1");
        vw.frame = 0u;
        CHECK(bm_cpu_pbr_pathtrace_f32(&hs.s, &vw, 4u, 3u, ref_pt, NULL) ==
                  BM_OK,
              "ref pathtrace");
        CHECK(bm_cpu_pbr_svgf_denoise_f32(W, H, &scfg, ref_pt, ref_gb, NULL,
                                          NULL, ref_h0, ref_sv, NULL) == BM_OK,
              "ref svgf f0");
        CHECK(bm_cpu_pbr_svgf_denoise_f32(W, H, &scfg, ref_dir, ref_gb, ref_gb,
                                          ref_h0, ref_h1, ref_sv, NULL) ==
                  BM_OK,
              "ref svgf f1");

        id<MTLBuffer> bgb = mk_shared(dev, np * sizeof(bm_pbr_gbuffer));
        id<MTLBuffer> bdir = mk_shared(dev, np * 16u);
        id<MTLBuffer> br0 = mk_shared(dev, np * sizeof(bm_pbr_reservoir));
        id<MTLBuffer> br1 = mk_shared(dev, np * sizeof(bm_pbr_reservoir));
        id<MTLBuffer> brst = mk_shared(dev, np * 16u);
        id<MTLBuffer> bpt = mk_shared(dev, np * 16u);
        id<MTLBuffer> bh0 = mk_shared(dev, np * sizeof(bm_pbr_svgf_history));
        id<MTLBuffer> bh1 = mk_shared(dev, np * sizeof(bm_pbr_svgf_history));
        id<MTLBuffer> bsv = mk_shared(dev, np * 16u);

        for (int m = 0; m < 4; m++) {
            const float splits[3] = {0.01f, 0.5f, 0.99f};
            const int nsp = (modes[m] == BM_PBR_HETERO && si < 2) ? 3 : 1;
            for (int sp_i = 0; sp_i < nsp; sp_i++) {
                if (modes[m] == BM_PBR_HETERO && si < 2) {
                    CHECK(bm_gpu_pbr_set_split(ctxs[m], splits[sp_i]) == BM_OK,
                          "set_split");
                } else if (modes[m] == BM_PBR_HETERO) {
                    CHECK(bm_gpu_pbr_set_split(ctxs[m], 0.0f) == BM_OK,
                          "reset_split");
                }
                bm_pbr_info info;
                memset(bgb.contents, 0, np * sizeof(bm_pbr_gbuffer));
                CHECK(bm_gpu_pbr_trace_primary_f32(
                          ctxs[m], &gsb.gs, &vw, NULL, (__bridge void *)bgb,
                          NULL, &info) == BM_OK,
                      "primary m=%d si=%d", m, si);
                CHECK(gbuf_close((const bm_pbr_gbuffer *)bgb.contents, ref_gb,
                                 np, 1e-5f),
                      "primary parity m=%d si=%d sp=%d", m, si, sp_i);
                if (modes[m] == BM_PBR_HETERO && si < 2) {
                    CHECK(info.gpu_items + info.cpu_items == H &&
                              info.gpu_items > 0u && info.cpu_items > 0u &&
                              ((info.gpu_items * W * sizeof(bm_pbr_gbuffer)) &
                               127u) == 0u,
                          "primary hetero 128B split m=%d si=%d gi=%llu ci=%llu",
                          m, si, (unsigned long long)info.gpu_items,
                          (unsigned long long)info.cpu_items);
                }

                CHECK(bm_gpu_pbr_direct_mis_f32(
                          ctxs[m], &gsb.gs, &vw, 4u, BM_PBR_MIS,
                          (__bridge void *)bgb, (__bridge void *)bdir, NULL,
                          &info) == BM_OK,
                      "direct m=%d si=%d", m, si);
                CHECK(max_abs_f32((const float *)bdir.contents, ref_dir,
                                  np * 4u) < 1e-5f,
                      "direct parity m=%d si=%d sp=%d err=%.3e", m, si, sp_i,
                      max_abs_f32((const float *)bdir.contents, ref_dir,
                                  np * 4u));
                if (modes[m] == BM_PBR_HETERO && si < 2) {
                    CHECK(info.gpu_items + info.cpu_items == H &&
                              ((info.gpu_items * W * 16u) & 127u) == 0u,
                          "direct hetero 128B split");
                }

                // ReSTIR frame 0 + frame 1 (temporal + spatial)
                vw.frame = 0u;
                CHECK(bm_gpu_pbr_restir_di_f32(
                          ctxs[m], &gsb.gs, &vw, &rcfg, (__bridge void *)bgb,
                          NULL, NULL, (__bridge void *)br0,
                          (__bridge void *)brst, NULL, NULL) == BM_OK,
                      "restir f0 m=%d si=%d", m, si);
                vw.frame = 1u;
                CHECK(bm_gpu_pbr_restir_di_f32(
                          ctxs[m], &gsb.gs, &vw, &rcfg, (__bridge void *)bgb,
                          (__bridge void *)bgb, (__bridge void *)br0,
                          (__bridge void *)br1, (__bridge void *)brst, NULL,
                          &info) == BM_OK,
                      "restir f1 m=%d si=%d", m, si);
                vw.frame = 0u;
                CHECK(max_abs_f32((const float *)brst.contents, ref_rst,
                                  np * 4u) < 1e-4f,
                      "restir parity m=%d si=%d sp=%d err=%.3e", m, si, sp_i,
                      max_abs_f32((const float *)brst.contents, ref_rst,
                                  np * 4u));
                if (modes[m] == BM_PBR_HETERO && si < 2) {
                    CHECK(info.gpu_items + info.cpu_items == H &&
                              ((info.gpu_items * W * 16u) & 127u) == 0u &&
                              ((info.gpu_items * W *
                                sizeof(bm_pbr_reservoir)) &
                               127u) == 0u,
                          "restir hetero 128B split");
                }

                CHECK(bm_gpu_pbr_pathtrace_f32(
                          ctxs[m], &gsb.gs, &vw, 4u, 3u, (__bridge void *)bpt,
                          NULL, &info) == BM_OK,
                      "pathtrace m=%d si=%d", m, si);
                CHECK(max_abs_f32((const float *)bpt.contents, ref_pt,
                                  np * 4u) < 1e-4f,
                      "pathtrace parity m=%d si=%d sp=%d err=%.3e", m, si, sp_i,
                      max_abs_f32((const float *)bpt.contents, ref_pt,
                                  np * 4u));

                // SVGF frame 0 + frame 1 (temporal + 5-level a-trous)
                CHECK(bm_gpu_pbr_svgf_denoise_f32(
                          ctxs[m], W, H, &scfg, (__bridge void *)bpt,
                          (__bridge void *)bgb, NULL, NULL,
                          (__bridge void *)bh0, (__bridge void *)bsv, NULL,
                          NULL) == BM_OK,
                      "svgf f0 m=%d si=%d", m, si);
                CHECK(bm_gpu_pbr_svgf_denoise_f32(
                          ctxs[m], W, H, &scfg, (__bridge void *)bdir,
                          (__bridge void *)bgb, (__bridge void *)bgb,
                          (__bridge void *)bh0, (__bridge void *)bh1,
                          (__bridge void *)bsv, NULL, &info) == BM_OK,
                      "svgf f1 m=%d si=%d", m, si);
                CHECK(max_abs_f32((const float *)bsv.contents, ref_sv,
                                  np * 4u) < 1e-5f,
                      "svgf parity m=%d si=%d sp=%d err=%.3e", m, si, sp_i,
                      max_abs_f32((const float *)bsv.contents, ref_sv,
                                  np * 4u));
                if (modes[m] == BM_PBR_HETERO && si < 2) {
                    CHECK(info.gpu_items + info.cpu_items == H &&
                              ((info.gpu_items * W * 16u) & 127u) == 0u &&
                              ((info.gpu_items * W *
                                sizeof(bm_pbr_svgf_history)) &
                               127u) == 0u,
                          "svgf hetero 128B split");
                }
            }
        }

        free(ref_gb);
        free(ref_dir);
        free(ref_r0);
        free(ref_r1);
        free(ref_rst);
        free(ref_pt);
        free(ref_h0);
        free(ref_h1);
        free(ref_sv);
    }

    for (int m = 0; m < 4; m++) bm_gpu_pbr_free(ctxs[m]);
    host_scene_free(&hs);
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src,
                      id<MTLBuffer> dst, size_t n)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src
             sourceOffset:0
                 toBuffer:dst
        destinationOffset:0
                     size:n];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "blit copy");
}

static void test_gpu_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    host_scene hs;
    make_cornell_scene(&hs, 0, 0);
    gpu_scene_bufs sh = upload_scene(dev, &hs);

    const uint32_t W = 16u, H = 16u;
    const size_t np = (size_t)W * H;
    bm_pbr_view vw;
    memset(&vw, 0, sizeof vw);
    vw.width = W;
    vw.height = H;
    vw.seed = 0x999u;
    vw.cam = mk_cam(0, 0, 2.7f, 0, 0, 0, 0.9f);
    const bm_pbr_restir_cfg rcfg = bm_pbr_restir_cfg_default();
    const bm_pbr_svgf_cfg scfg = bm_pbr_svgf_cfg_default();

    // Upload private copies of scene and inputs
    id<MTLBuffer> p_raw = mk_private(dev, (size_t)hs.n_tri * 36u);
    id<MTLBuffer> s_raw = mk_shared(dev, (size_t)hs.n_tri * 36u);
    memcpy(s_raw.contents, hs.raw_tri, (size_t)hs.n_tri * 36u);
    blit_copy(q, s_raw, p_raw, (size_t)hs.n_tri * 36u);

    const uint32_t maxn = hs.n_tri > 1u ? hs.n_tri - 1u : 1u;
    id<MTLBuffer> p_nodes = mk_private(dev, (size_t)maxn * sizeof(bm_pbr_bvh_node));
    id<MTLBuffer> p_tris = mk_private(dev, (size_t)hs.n_tri * sizeof(bm_pbr_tri));
    id<MTLBuffer> p_perm = mk_private(dev, (size_t)hs.n_tri * 4u);
    id<MTLBuffer> p_mats = mk_private(dev, (size_t)hs.n_mat * sizeof(bm_pbr_material));
    id<MTLBuffer> p_lights = mk_private(dev, (size_t)hs.n_light * sizeof(bm_pbr_light));
    blit_copy(q, sh.nodes, p_nodes, (size_t)hs.n_nodes * sizeof(bm_pbr_bvh_node));
    blit_copy(q, sh.tris, p_tris, (size_t)hs.n_tri * sizeof(bm_pbr_tri));
    blit_copy(q, sh.mats, p_mats, (size_t)hs.n_mat * sizeof(bm_pbr_material));
    blit_copy(q, sh.lights, p_lights, (size_t)hs.n_light * sizeof(bm_pbr_light));

    bm_pbr_gpu_scene pgs = sh.gs;
    pgs.nodes = (__bridge void *)p_nodes;
    pgs.tris = (__bridge void *)p_tris;
    pgs.mats = (__bridge void *)p_mats;
    pgs.lights = (__bridge void *)p_lights;

    id<MTLBuffer> p_gb = mk_private(dev, np * sizeof(bm_pbr_gbuffer));
    id<MTLBuffer> p_rad = mk_private(dev, np * 16u);
    id<MTLBuffer> p_res = mk_private(dev, np * sizeof(bm_pbr_reservoir));
    id<MTLBuffer> p_hist = mk_private(dev, np * sizeof(bm_pbr_svgf_history));
    id<MTLBuffer> p_out = mk_private(dev, np * 16u);

    id<MTLBuffer> s_gb = mk_shared(dev, np * sizeof(bm_pbr_gbuffer));
    id<MTLBuffer> s_rad = mk_shared(dev, np * 16u);
    id<MTLBuffer> s_res = mk_shared(dev, np * sizeof(bm_pbr_reservoir));
    id<MTLBuffer> s_hist = mk_shared(dev, np * sizeof(bm_pbr_svgf_history));
    id<MTLBuffer> s_out = mk_shared(dev, np * 16u);
    id<MTLBuffer> s_nd = mk_shared(dev, (size_t)maxn * sizeof(bm_pbr_bvh_node));
    id<MTLBuffer> s_tr = mk_shared(dev, (size_t)hs.n_tri * sizeof(bm_pbr_tri));
    id<MTLBuffer> s_pr = mk_shared(dev, (size_t)hs.n_tri * 4u);

    const bm_pbr_mode modes[4] = {BM_PBR_GPU, BM_PBR_AUTO, BM_PBR_CPU,
                                  BM_PBR_HETERO};
    char msg[256] = "";
    for (int m = 0; m < 4; m++) {
        bm_gpu_pbr *ctx = NULL;
        CHECK(bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                                modes[m], &ctx, msg, sizeof msg) == BM_OK,
              "priv create m=%d", m);
        const bm_status want =
            (modes[m] == BM_PBR_GPU || modes[m] == BM_PBR_AUTO) ? BM_OK
                                                                : BM_ERR_ARG;
        uint32_t nn = 0u;
        // Private output / private input on all 6 ops
        CHECK(bm_gpu_pbr_build_bvh_f32(
                  ctx, hs.n_tri, (__bridge void *)p_raw, NULL,
                  (__bridge void *)p_nodes, (__bridge void *)p_tris,
                  (__bridge void *)p_perm, &nn, NULL, NULL) == want,
              "priv build_bvh m=%d", m);
        if (want == BM_OK) {
            // Re-copy original CPU BVH scene for consistent scene tests below
            blit_copy(q, sh.nodes, p_nodes,
                      (size_t)hs.n_nodes * sizeof(bm_pbr_bvh_node));
            blit_copy(q, sh.tris, p_tris, (size_t)hs.n_tri * sizeof(bm_pbr_tri));
        }
        CHECK(bm_gpu_pbr_trace_primary_f32(ctx, &pgs, &vw, NULL,
                                           (__bridge void *)p_gb, NULL,
                                           NULL) == want,
              "priv primary m=%d", m);
        CHECK(bm_gpu_pbr_direct_mis_f32(ctx, &pgs, &vw, 2u, BM_PBR_MIS,
                                        (__bridge void *)p_gb,
                                        (__bridge void *)p_rad, NULL,
                                        NULL) == want,
              "priv direct m=%d", m);
        CHECK(bm_gpu_pbr_restir_di_f32(ctx, &pgs, &vw, &rcfg,
                                       (__bridge void *)p_gb, NULL, NULL,
                                       (__bridge void *)p_res,
                                       (__bridge void *)p_rad, NULL,
                                       NULL) == want,
              "priv restir m=%d", m);
        CHECK(bm_gpu_pbr_pathtrace_f32(ctx, &pgs, &vw, 2u, 2u,
                                       (__bridge void *)p_rad, NULL,
                                       NULL) == want,
              "priv pathtrace m=%d", m);
        CHECK(bm_gpu_pbr_svgf_denoise_f32(ctx, W, H, &scfg,
                                          (__bridge void *)p_rad,
                                          (__bridge void *)p_gb, NULL, NULL,
                                          (__bridge void *)p_hist,
                                          (__bridge void *)p_out, NULL,
                                          NULL) == want,
              "priv svgf m=%d", m);

        // Also check single private buffer mixed with shared buffers fails
        // under CPU and HETERO!
        if (want == BM_ERR_ARG) {
            CHECK(bm_gpu_pbr_build_bvh_f32(
                      ctx, hs.n_tri, (__bridge void *)s_raw, NULL,
                      (__bridge void *)p_nodes, (__bridge void *)s_tr,
                      (__bridge void *)s_pr, &nn, NULL, NULL) == BM_ERR_ARG,
                  "priv mixed build_bvh m=%d", m);
            CHECK(bm_gpu_pbr_trace_primary_f32(ctx, &sh.gs, &vw, NULL,
                                               (__bridge void *)p_gb, NULL,
                                               NULL) == BM_ERR_ARG,
                  "priv mixed primary out m=%d", m);
            CHECK(bm_gpu_pbr_direct_mis_f32(ctx, &sh.gs, &vw, 1u, BM_PBR_MIS,
                                            (__bridge void *)p_gb,
                                            (__bridge void *)s_rad, NULL,
                                            NULL) == BM_ERR_ARG,
                  "priv mixed direct in m=%d", m);
            CHECK(bm_gpu_pbr_svgf_denoise_f32(ctx, W, H, &scfg,
                                              (__bridge void *)s_rad,
                                              (__bridge void *)s_gb, NULL, NULL,
                                              (__bridge void *)s_hist,
                                              (__bridge void *)p_out, NULL,
                                              NULL) == BM_ERR_ARG,
                  "priv mixed svgf out m=%d", m);
        } else if (modes[m] == BM_PBR_GPU) {
            // Verify private GPU output matches CPU reference via blit readback
            blit_copy(q, p_out, s_out, np * 16u);
            bm_pbr_gbuffer *cgb =
                (bm_pbr_gbuffer *)xcalloc(np, sizeof(bm_pbr_gbuffer));
            float *cpt = (float *)xcalloc(np * 4u, sizeof(float));
            float *csv = (float *)xcalloc(np * 4u, sizeof(float));
            bm_pbr_svgf_history *ch =
                (bm_pbr_svgf_history *)xcalloc(np, sizeof(bm_pbr_svgf_history));
            CHECK(bm_cpu_pbr_trace_primary_f32(&hs.s, &vw, NULL, cgb, NULL) ==
                      BM_OK,
                  "priv verify primary");
            CHECK(bm_cpu_pbr_pathtrace_f32(&hs.s, &vw, 2u, 2u, cpt, NULL) ==
                      BM_OK,
                  "priv verify path");
            CHECK(bm_cpu_pbr_svgf_denoise_f32(W, H, &scfg, cpt, cgb, NULL, NULL,
                                              ch, csv, NULL) == BM_OK,
                  "priv verify svgf");
            CHECK(max_abs_f32((const float *)s_out.contents, csv, np * 4u) <
                      1e-4f,
                  "priv GPU readback matches CPU");
            free(cgb);
            free(cpt);
            free(csv);
            free(ch);
        }
        bm_gpu_pbr_free(ctx);
    }
    (void)s_nd;
    (void)s_res;
    host_scene_free(&hs);
}

static void test_gpu_hetero_recal(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    host_scene hs;
    make_cornell_scene(&hs, 0, 1);
    gpu_scene_bufs gsb = upload_scene(dev, &hs);

    char msg[256] = "";
    bm_gpu_pbr *ctx = NULL;
    CHECK(bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PBR_HETERO, &ctx, msg, sizeof msg) == BM_OK,
          "recal create");

    // set_split validation
    CHECK(bm_gpu_pbr_set_split(NULL, 0.5f) == BM_ERR_ARG, "split NULL");
    CHECK(bm_gpu_pbr_set_split(ctx, -0.1f) == BM_ERR_ARG, "split neg");
    CHECK(bm_gpu_pbr_set_split(ctx, 1.0f) == BM_ERR_ARG, "split 1.0");
    CHECK(bm_gpu_pbr_set_split(ctx, NAN) == BM_ERR_ARG, "split nan");
    CHECK(bm_gpu_pbr_set_split(ctx, 0.0f) == BM_OK, "split adaptive");

    const uint32_t W = 64u, H = 48u;
    const size_t np = (size_t)W * H;
    bm_pbr_view vw;
    memset(&vw, 0, sizeof vw);
    vw.width = W;
    vw.height = H;
    vw.seed = 0x4ECA1u;
    vw.cam = mk_cam(0, 0, 2.7f, 0, 0, 0, 0.9f);

    bm_pbr_gbuffer *ref_gb =
        (bm_pbr_gbuffer *)xcalloc(np, sizeof(bm_pbr_gbuffer));
    float *ref_sv = (float *)xcalloc(np * 4u, sizeof(float));
    float *ref_col = (float *)xcalloc(np * 4u, sizeof(float));
    bm_pbr_svgf_history *ref_h =
        (bm_pbr_svgf_history *)xcalloc(np, sizeof(bm_pbr_svgf_history));
    const bm_pbr_svgf_cfg scfg = bm_pbr_svgf_cfg_default();

    CHECK(bm_cpu_pbr_trace_primary_f32(&hs.s, &vw, NULL, ref_gb, NULL) == BM_OK,
          "recal ref primary");
    CHECK(bm_cpu_pbr_direct_mis_f32(&hs.s, &vw, 2u, BM_PBR_MIS, ref_gb, ref_col,
                                    NULL) == BM_OK,
          "recal ref col");
    CHECK(bm_cpu_pbr_svgf_denoise_f32(W, H, &scfg, ref_col, ref_gb, NULL, NULL,
                                      ref_h, ref_sv, NULL) == BM_OK,
          "recal ref svgf");

    id<MTLBuffer> bgb = mk_shared(dev, np * sizeof(bm_pbr_gbuffer));
    id<MTLBuffer> bcol = mk_shared(dev, np * 16u);
    id<MTLBuffer> bh = mk_shared(dev, np * sizeof(bm_pbr_svgf_history));
    id<MTLBuffer> bout = mk_shared(dev, np * 16u);
    memcpy(bcol.contents, ref_col, np * 16u);

    // 66 consecutive calls with info == NULL steady so job_key stays constant
    // and tr->calls hits call 32 (alone_probe) and call 64 (recal)!
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_pbr_trace_primary_f32(ctx, &gsb.gs, &vw, NULL,
                                           (__bridge void *)bgb, NULL,
                                           NULL) == BM_OK,
              "recal primary call=%d", call);
        CHECK(bm_gpu_pbr_svgf_denoise_f32(
                  ctx, W, H, &scfg, (__bridge void *)bcol, (__bridge void *)bgb,
                  NULL, NULL, (__bridge void *)bh, (__bridge void *)bout, NULL,
                  NULL) == BM_OK,
              "recal svgf call=%d", call);
        if (call == 0 || call == 4 || call == 31 || call == 32 || call == 63 ||
            call == 64 || call == 65) {
            CHECK(gbuf_close((const bm_pbr_gbuffer *)bgb.contents, ref_gb, np,
                             1e-5f),
                  "recal primary parity call=%d", call);
            CHECK(max_abs_f32((const float *)bout.contents, ref_sv, np * 4u) <
                      1e-5f,
                  "recal svgf parity call=%d", call);
        }
    }

    // Separate &info check on a distinct height to verify split reporting
    vw.height = 40u;
    bm_pbr_info info;
    CHECK(bm_gpu_pbr_trace_primary_f32(ctx, &gsb.gs, &vw, NULL,
                                       (__bridge void *)bgb, NULL,
                                       &info) == BM_OK,
          "recal separate info");
    CHECK(info.gpu_items + info.cpu_items == 40u && info.bytes_out > 0u,
          "recal info items=%llu+%llu", (unsigned long long)info.gpu_items,
          (unsigned long long)info.cpu_items);

    free(ref_gb);
    free(ref_sv);
    free(ref_col);
    free(ref_h);
    bm_gpu_pbr_free(ctx);
    host_scene_free(&hs);
}

static void test_gpu_encode_chain_canaries(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    host_scene hs;
    make_cornell_scene(&hs, 0, 1);

    char msg[256] = "";
    bm_gpu_pbr *ctx = NULL;
    CHECK(bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PBR_GPU, &ctx, msg, sizeof msg) == BM_OK,
          "encode create");

    const size_t off4 = 4u;
    const uint32_t W = 32u, H = 24u;
    const size_t np = (size_t)W * H;
    const uint32_t maxn = hs.n_tri > 1u ? hs.n_tri - 1u : 1u;

    const size_t raw_b = (size_t)hs.n_tri * 36u;
    const size_t rmat_b = (size_t)hs.n_tri * 4u;
    const size_t nd_b = (size_t)maxn * sizeof(bm_pbr_bvh_node);
    const size_t pt_b = (size_t)hs.n_tri * sizeof(bm_pbr_tri);
    const size_t pr_b = (size_t)hs.n_tri * 4u;
    const size_t mt_b = (size_t)hs.n_mat * sizeof(bm_pbr_material);
    const size_t lt_b = (size_t)hs.n_light * sizeof(bm_pbr_light);
    const size_t gb_b = np * sizeof(bm_pbr_gbuffer);
    const size_t rad_b = np * 16u;
    const size_t res_b = np * sizeof(bm_pbr_reservoir);
    const size_t hist_b = np * sizeof(bm_pbr_svgf_history);

    id<MTLBuffer> braw = mk_canary_buf(dev, raw_b, off4, hs.raw_tri);
    id<MTLBuffer> brmat = mk_canary_buf(dev, rmat_b, off4, hs.raw_mat);
    id<MTLBuffer> bnd = mk_canary_buf(dev, nd_b, off4, NULL);
    id<MTLBuffer> bpt = mk_canary_buf(dev, pt_b, off4, NULL);
    id<MTLBuffer> bpr = mk_canary_buf(dev, pr_b, off4, NULL);
    id<MTLBuffer> bmt = mk_canary_buf(dev, mt_b, off4, hs.mats);
    id<MTLBuffer> blt = mk_canary_buf(dev, lt_b, off4, hs.lights);
    id<MTLBuffer> bgb = mk_canary_buf(dev, gb_b, off4, NULL);
    id<MTLBuffer> bdir = mk_canary_buf(dev, rad_b, off4, NULL);
    id<MTLBuffer> bres = mk_canary_buf(dev, res_b, off4, NULL);
    id<MTLBuffer> brst = mk_canary_buf(dev, rad_b, off4, NULL);
    id<MTLBuffer> bpath = mk_canary_buf(dev, rad_b, off4, NULL);
    id<MTLBuffer> bhist = mk_canary_buf(dev, hist_b, off4, NULL);
    id<MTLBuffer> bsv = mk_canary_buf(dev, rad_b, off4, NULL);

    bm_pbr_gpu_scene gs;
    memset(&gs, 0, sizeof gs);
    gs.n_tri = hs.n_tri;
    gs.n_nodes = maxn;
    gs.n_mat = hs.n_mat;
    gs.n_light = hs.n_light;
    gs.nodes = (__bridge void *)bnd;
    gs.nodes_off = off4;
    gs.tris = (__bridge void *)bpt;
    gs.tris_off = off4;
    gs.mats = (__bridge void *)bmt;
    gs.mats_off = off4;
    gs.lights = (__bridge void *)blt;
    gs.lights_off = off4;
    gs.light_power = hs.light_power;

    bm_pbr_view vw;
    memset(&vw, 0, sizeof vw);
    vw.width = W;
    vw.height = H;
    vw.seed = 0xE4C0DEu;
    vw.cam = mk_cam(0, 0, 2.7f, 0, 0, 0, 0.9f);
    const bm_pbr_restir_cfg rcfg = bm_pbr_restir_cfg_default();
    const bm_pbr_svgf_cfg scfg = bm_pbr_svgf_cfg_default();

    // Chain ALL 6 _encode calls into ONE SINGLE MTLCommandBuffer at off4 = 4u!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(cb != nil, "chain cb");
    CHECK(bm_gpu_pbr_build_bvh_f32_encode(
              ctx, (__bridge void *)cb, hs.n_tri, (__bridge void *)braw, off4,
              (__bridge void *)brmat, off4, (__bridge void *)bnd, off4,
              (__bridge void *)bpt, off4, (__bridge void *)bpr, off4) == BM_OK,
          "encode build_bvh");
    CHECK(bm_gpu_pbr_trace_primary_f32_encode(
              ctx, (__bridge void *)cb, &gs, &vw, NULL, 0u,
              (__bridge void *)bgb, off4) == BM_OK,
          "encode primary");
    CHECK(bm_gpu_pbr_direct_mis_f32_encode(
              ctx, (__bridge void *)cb, &gs, &vw, 4u, BM_PBR_MIS,
              (__bridge void *)bgb, off4, (__bridge void *)bdir, off4) == BM_OK,
          "encode direct");
    CHECK(bm_gpu_pbr_restir_di_f32_encode(
              ctx, (__bridge void *)cb, &gs, &vw, &rcfg, (__bridge void *)bgb,
              off4, NULL, 0u, NULL, 0u, (__bridge void *)bres, off4,
              (__bridge void *)brst, off4) == BM_OK,
          "encode restir");
    CHECK(bm_gpu_pbr_pathtrace_f32_encode(
              ctx, (__bridge void *)cb, &gs, &vw, 4u, 3u,
              (__bridge void *)bpath, off4) == BM_OK,
          "encode pathtrace");
    CHECK(bm_gpu_pbr_svgf_denoise_f32_encode(
              ctx, (__bridge void *)cb, W, H, &scfg, (__bridge void *)bpath,
              off4, (__bridge void *)bgb, off4, NULL, 0u, NULL, 0u,
              (__bridge void *)bhist, off4, (__bridge void *)bsv, off4) ==
              BM_OK,
          "encode svgf");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chain cb completed");

    // Verify ZERO guard bytes overwritten across ALL 14 buffers!
    CHECK(check_canaries(braw, raw_b, off4), "canary braw");
    CHECK(check_canaries(brmat, rmat_b, off4), "canary brmat");
    CHECK(check_canaries(bnd, nd_b, off4), "canary bnd");
    CHECK(check_canaries(bpt, pt_b, off4), "canary bpt");
    CHECK(check_canaries(bpr, pr_b, off4), "canary bpr");
    CHECK(check_canaries(bmt, mt_b, off4), "canary bmt");
    CHECK(check_canaries(blt, lt_b, off4), "canary blt");
    CHECK(check_canaries(bgb, gb_b, off4), "canary bgb");
    CHECK(check_canaries(bdir, rad_b, off4), "canary bdir");
    CHECK(check_canaries(bres, res_b, off4), "canary bres");
    CHECK(check_canaries(brst, rad_b, off4), "canary brst");
    CHECK(check_canaries(bpath, rad_b, off4), "canary bpath");
    CHECK(check_canaries(bhist, hist_b, off4), "canary bhist");
    CHECK(check_canaries(bsv, rad_b, off4), "canary bsv");

    // Verify chained outputs against CPU reference built over the same GPU BVH
    const bm_pbr_bvh_node *gn =
        (const bm_pbr_bvh_node *)((const uint8_t *)bnd.contents + off4);
    const bm_pbr_tri *gt =
        (const bm_pbr_tri *)((const uint8_t *)bpt.contents + off4);
    const uint32_t *gp = (const uint32_t *)((const uint8_t *)bpr.contents + off4);
    CHECK(bm_pbr_bvh_check(hs.n_tri, hs.raw_tri, maxn, gn, gt, gp, NULL) ==
              BM_OK,
          "encode bvh_check");
    bm_pbr_scene ref_s = hs.s;
    ref_s.n_nodes = maxn;
    ref_s.nodes = gn;
    ref_s.tris = gt;
    bm_pbr_gbuffer *cgb =
        (bm_pbr_gbuffer *)xcalloc(np, sizeof(bm_pbr_gbuffer));
    float *cdir = (float *)xcalloc(np * 4u, sizeof(float));
    float *crst = (float *)xcalloc(np * 4u, sizeof(float));
    float *cpt = (float *)xcalloc(np * 4u, sizeof(float));
    float *csv = (float *)xcalloc(np * 4u, sizeof(float));
    bm_pbr_reservoir *cro =
        (bm_pbr_reservoir *)xcalloc(np, sizeof(bm_pbr_reservoir));
    bm_pbr_svgf_history *cho =
        (bm_pbr_svgf_history *)xcalloc(np, sizeof(bm_pbr_svgf_history));

    CHECK(bm_cpu_pbr_trace_primary_f32(&ref_s, &vw, NULL, cgb, NULL) == BM_OK,
          "chain ref primary");
    CHECK(bm_cpu_pbr_direct_mis_f32(&ref_s, &vw, 4u, BM_PBR_MIS, cgb, cdir,
                                    NULL) == BM_OK,
          "chain ref direct");
    CHECK(bm_cpu_pbr_restir_di_f32(&ref_s, &vw, &rcfg, cgb, NULL, NULL, cro,
                                   crst, NULL) == BM_OK,
          "chain ref restir");
    CHECK(bm_cpu_pbr_pathtrace_f32(&ref_s, &vw, 4u, 3u, cpt, NULL) == BM_OK,
          "chain ref path");
    CHECK(bm_cpu_pbr_svgf_denoise_f32(W, H, &scfg, cpt, cgb, NULL, NULL, cho,
                                      csv, NULL) == BM_OK,
          "chain ref svgf");

    CHECK(gbuf_close((const bm_pbr_gbuffer *)((const uint8_t *)bgb.contents +
                                              off4),
                     cgb, np, 1e-5f),
          "chain primary parity");
    CHECK(max_abs_f32((const float *)((const uint8_t *)bdir.contents + off4),
                      cdir, np * 4u) < 1e-5f,
          "chain direct parity");
    CHECK(max_abs_f32((const float *)((const uint8_t *)brst.contents + off4),
                      crst, np * 4u) < 1e-4f,
          "chain restir parity");
    CHECK(max_abs_f32((const float *)((const uint8_t *)bpath.contents + off4),
                      cpt, np * 4u) < 1e-4f,
          "chain pathtrace parity");
    CHECK(max_abs_f32((const float *)((const uint8_t *)bsv.contents + off4),
                      csv, np * 4u) < 1e-4f,
          "chain svgf parity");

    // 10 command buffers in flight simultaneously (tests per-slot SharedEvent
    // scratch pool recycling without addCompletedHandler)
    NSMutableArray<id<MTLCommandBuffer>> *cbs =
        [NSMutableArray arrayWithCapacity:10u];
    NSMutableArray<id<MTLBuffer>> *outs =
        [NSMutableArray arrayWithCapacity:10u];
    NSMutableArray<id<MTLBuffer>> *hists =
        [NSMutableArray arrayWithCapacity:10u];
    for (int k = 0; k < 10; k++) {
        id<MTLCommandBuffer> cbi = [q commandBuffer];
        id<MTLBuffer> oi = mk_shared(dev, rad_b);
        id<MTLBuffer> hi = mk_shared(dev, hist_b);
        CHECK(bm_gpu_pbr_svgf_denoise_f32_encode(
                  ctx, (__bridge void *)cbi, W, H, &scfg,
                  (__bridge void *)bpath, off4, (__bridge void *)bgb, off4,
                  NULL, 0u, NULL, 0u, (__bridge void *)hi, 0u,
                  (__bridge void *)oi, 0u) == BM_OK,
              "in-flight %d", k);
        [cbi commit];
        [cbs addObject:cbi];
        [outs addObject:oi];
        [hists addObject:hi];
    }
    for (int k = 0; k < 10; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted,
              "in-flight completed %d", k);
        CHECK(max_abs_f32((const float *)outs[k].contents, csv, np * 4u) <
                  1e-4f,
              "in-flight parity %d", k);
    }

    // Error atomicity: rejected _encode calls leave cb untouched & committable
    id<MTLCommandBuffer> ecb = [q commandBuffer];
    CHECK(bm_gpu_pbr_build_bvh_f32_encode(
              ctx, (__bridge void *)ecb, hs.n_tri, (__bridge void *)braw, 2u,
              NULL, 0u, (__bridge void *)bnd, off4, (__bridge void *)bpt, off4,
              (__bridge void *)bpr, off4) == BM_ERR_ARG,
          "encode misaligned off");
    CHECK(bm_gpu_pbr_direct_mis_f32_encode(
              ctx, (__bridge void *)ecb, &gs, &vw, 1u, BM_PBR_MIS,
              (__bridge void *)bdir, off4, (__bridge void *)bdir, off4) ==
              BM_ERR_ARG,
          "encode overlap");
    CHECK(bm_gpu_pbr_svgf_denoise_f32_encode(
              ctx, (__bridge void *)ecb, W, H, &scfg, (__bridge void *)bpath,
              off4, (__bridge void *)bgb, off4, NULL, 0u, NULL, 0u,
              (__bridge void *)bhist, off4, (__bridge void *)bpath, off4) ==
              BM_ERR_ARG,
          "encode svgf overlap");
    [ecb commit];
    [ecb waitUntilCompleted];
    CHECK(ecb.status == MTLCommandBufferStatusCompleted,
          "error atomicity cb untouched");

    free(cgb);
    free(cdir);
    free(crst);
    free(cpt);
    free(csv);
    free(cro);
    free(cho);
    bm_gpu_pbr_free(ctx);
    host_scene_free(&hs);
}

typedef struct gpu_tsan_arg {
    int tid;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_pbr *ctx_gpu;
    bm_gpu_pbr *ctx_het;
    const host_scene *hs;
    bm_pbr_gpu_scene gs;
    int fails;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
        const uint32_t W = 32u, H = 24u;
        const size_t np = (size_t)W * H;
        bm_pbr_view vw;
        memset(&vw, 0, sizeof vw);
        vw.width = W;
        vw.height = H;
        vw.seed = 0x75A400u + (uint64_t)a->tid;
        vw.cam = mk_cam(0, 0, 2.7f, 0, 0, 0, 0.9f);
        const bm_pbr_restir_cfg rcfg = bm_pbr_restir_cfg_default();
        const bm_pbr_svgf_cfg scfg = bm_pbr_svgf_cfg_default();

        id<MTLBuffer> bgb = mk_shared(a->dev, np * sizeof(bm_pbr_gbuffer));
        id<MTLBuffer> brad = mk_shared(a->dev, np * 16u);
        id<MTLBuffer> bres = mk_shared(a->dev, np * sizeof(bm_pbr_reservoir));
        id<MTLBuffer> bhist =
            mk_shared(a->dev, np * sizeof(bm_pbr_svgf_history));
        id<MTLBuffer> bout = mk_shared(a->dev, np * 16u);

        bm_gpu_pbr *both[2] = {a->ctx_gpu, a->ctx_het};
        for (int c = 0; c < 2; c++) {
            bm_gpu_pbr *ctx = both[c];
            if (bm_gpu_pbr_trace_primary_f32(ctx, &a->gs, &vw, NULL,
                                             (__bridge void *)bgb, NULL,
                                             NULL) != BM_OK)
                a->fails++;
            if (bm_gpu_pbr_direct_mis_f32(ctx, &a->gs, &vw, 2u, BM_PBR_MIS,
                                          (__bridge void *)bgb,
                                          (__bridge void *)brad, NULL,
                                          NULL) != BM_OK)
                a->fails++;
            if (bm_gpu_pbr_restir_di_f32(ctx, &a->gs, &vw, &rcfg,
                                         (__bridge void *)bgb, NULL, NULL,
                                         (__bridge void *)bres,
                                         (__bridge void *)brad, NULL,
                                         NULL) != BM_OK)
                a->fails++;
            if (bm_gpu_pbr_pathtrace_f32(ctx, &a->gs, &vw, 2u, 2u,
                                         (__bridge void *)brad, NULL,
                                         NULL) != BM_OK)
                a->fails++;
            if (bm_gpu_pbr_svgf_denoise_f32(ctx, W, H, &scfg,
                                            (__bridge void *)brad,
                                            (__bridge void *)bgb, NULL, NULL,
                                            (__bridge void *)bhist,
                                            (__bridge void *)bout, NULL,
                                            NULL) != BM_OK)
                a->fails++;
        }
        // Also run an _encode on the shared GPU context concurrently
        id<MTLCommandBuffer> cb = [a->q commandBuffer];
        if (cb == nil ||
            bm_gpu_pbr_pathtrace_f32_encode(a->ctx_gpu, (__bridge void *)cb,
                                            &a->gs, &vw, 1u, 2u,
                                            (__bridge void *)brad, 0u) != BM_OK) {
            a->fails++;
        } else {
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) a->fails++;
        }
    }
    return NULL;
}

static void test_gpu_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    host_scene hs;
    make_cornell_scene(&hs, 0, 1);
    gpu_scene_bufs gsb = upload_scene(dev, &hs);

    char msg[256] = "";
    bm_gpu_pbr *ctx_gpu = NULL, *ctx_het = NULL;
    CHECK(bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PBR_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK,
          "tsan create gpu");
    CHECK(bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PBR_HETERO, &ctx_het, msg, sizeof msg) == BM_OK,
          "tsan create het");

    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].dev = dev;
        args[i].q = q;
        args[i].ctx_gpu = ctx_gpu;
        args[i].ctx_het = ctx_het;
        args[i].hs = &hs;
        args[i].gs = gsb.gs;
        args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]) == 0,
              "gpu tsan create %d", i);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "gpu tsan worker %d fails=%d", i,
              args[i].fails);
    }

    bm_gpu_pbr_free(ctx_gpu);
    bm_gpu_pbr_free(ctx_het);
    host_scene_free(&hs);
}

static void test_hw_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_pbr *ctx_gpu = NULL, *ctx_het = NULL;
    CHECK(bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PBR_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK,
          "hw hardening create gpu: %s", msg);
    CHECK(bm_gpu_pbr_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PBR_HETERO, &ctx_het, msg, sizeof msg) == BM_OK,
          "hw hardening create het: %s", msg);

    // A. Off-axis tfr == -INFINITY rays + tiny 1e-10 triangle (G16 FTZ) +
    // 1e25 unnormalized caller rays on GPU & HETERO vs CPU reference.
    float raw[4 * 9] = {
        2.0f, 2.0f, 0.0f, 3.0f, 2.0f, 0.0f, 2.0f, 3.0f, 0.0f,
        2.0f, 2.0f, -1.0f, 3.0f, 2.0f, -1.0f, 2.0f, 3.0f, -1.0f,
        -3.0f, -3.0f, 0.0f, -2.0f, -3.0f, 0.0f, -3.0f, -2.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0e-10f, 0.0f, 0.0f, 0.0f, 1.0e-10f, 0.0f,
    };
    host_scene hs;
    memset(&hs, 0, sizeof hs);
    hs.n_tri = 4u;
    hs.n_mat = 1u;
    hs.mats = (bm_pbr_material *)xcalloc(1u, sizeof(bm_pbr_material));
    hs.mats[0] = mk_lambert(0.8f, 0.8f, 0.8f, 0.0f, 0.0f, 0.0f);
    hs.raw_tri = (float *)xcalloc(4u * 9u, sizeof(float));
    hs.raw_mat = (uint32_t *)xcalloc(4u, sizeof(uint32_t));
    memcpy(hs.raw_tri, raw, sizeof raw);
    host_scene_finalize(&hs, 1.0f, 1.0f, 1.0f);
    gpu_scene_bufs gsb = upload_scene(dev, &hs);

    const uint32_t RW = 8u, RH = 8u;
    const size_t rnp = (size_t)RW * RH;
    bm_pbr_ray *rays = (bm_pbr_ray *)xcalloc(rnp, sizeof(bm_pbr_ray));
    for (size_t i = 0u; i < rnp; i++) {
        rays[i].tmin = 0.0f;
        rays[i].tmax = 20.0f;
        switch (i & 7u) {
        case 0u:
            rays[i].org[0] = 5.0f;
            rays[i].org[1] = 5.0f;
            rays[i].org[2] = 5.0f;
            rays[i].dir[2] = -1.0f;
            break;
        case 1u:
            rays[i].org[0] = -5.0f;
            rays[i].org[1] = -5.0f;
            rays[i].org[2] = 5.0f;
            rays[i].dir[2] = -1.0f;
            break;
        case 2u:
            rays[i].org[0] = 5.0f;
            rays[i].org[1] = 0.5f;
            rays[i].org[2] = 5.0f;
            rays[i].dir[0] = -1.0f;
            break;
        case 3u:
            rays[i].org[0] = 0.5f;
            rays[i].org[1] = 5.0f;
            rays[i].org[2] = 5.0f;
            rays[i].dir[1] = -1.0f;
            break;
        case 4u:
            rays[i].org[0] = 2.25f;
            rays[i].org[1] = 2.25f;
            rays[i].org[2] = 5.0f;
            rays[i].dir[2] = -1.0f;
            break;
        case 5u:
            rays[i].org[0] = 0.2e-10f;
            rays[i].org[1] = 0.2e-10f;
            rays[i].org[2] = 1.0f;
            rays[i].dir[2] = -1.0f;
            break;
        case 6u:
            rays[i].org[0] = 0.2e-10f;
            rays[i].org[1] = 0.2e-10f;
            rays[i].org[2] = 1.0f;
            rays[i].dir[2] = -1.0e25f;
            break;
        default:
            rays[i].org[0] = 5.0f;
            rays[i].org[1] = 5.0f;
            rays[i].org[2] = 5.0f;
            rays[i].dir[2] = -1.0e25f;
            break;
        }
    }
    bm_pbr_view rvw;
    memset(&rvw, 0, sizeof rvw);
    rvw.width = RW;
    rvw.height = RH;
    rvw.cam = mk_cam(0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 0.0f, 0.8f);
    bm_pbr_gbuffer *ref_gb =
        (bm_pbr_gbuffer *)xcalloc(rnp, sizeof(bm_pbr_gbuffer));
    CHECK(bm_cpu_pbr_trace_primary_f32(&hs.s, &rvw, rays, ref_gb, NULL) ==
              BM_OK,
          "hw hardening cpu ref");

    id<MTLBuffer> brays = mk_shared(dev, rnp * sizeof(bm_pbr_ray));
    id<MTLBuffer> bgb = mk_shared(dev, rnp * sizeof(bm_pbr_gbuffer));
    memcpy(brays.contents, rays, rnp * sizeof(bm_pbr_ray));

    CHECK(bm_gpu_pbr_set_split(ctx_het, 0.5f) == BM_OK, "hw hardening split");
    bm_gpu_pbr *ctxs[2] = {ctx_gpu, ctx_het};
    for (int ci = 0; ci < 2; ci++) {
        memset(bgb.contents, 0, rnp * sizeof(bm_pbr_gbuffer));
        CHECK(bm_gpu_pbr_trace_primary_f32(ctxs[ci], &gsb.gs, &rvw,
                                           (__bridge void *)brays,
                                           (__bridge void *)bgb, NULL, NULL) ==
                  BM_OK,
              "hw hardening primary ci=%d", ci);
        CHECK(gbuf_close((const bm_pbr_gbuffer *)bgb.contents, ref_gb, rnp,
                         1e-5f),
              "hw hardening primary parity ci=%d", ci);
    }

    // B. Exact SVGF HETERO parity across ALL levels = 1..5 on H=64 (levels 1..3
    // split; 4..5 fallback) and H=140 (ALL levels 1..5 actively split with
    // exact halo = 2*(2^levels - 1) + 1 <= 63). Also test 1e20 HDR finiteness.
    const uint32_t SW = 32u;
    const uint32_t heights[2] = {64u, 140u};
    for (int hi = 0; hi < 2; hi++) {
        const uint32_t SH = heights[hi];
        const size_t snp = (size_t)SW * SH;
        bm_pbr_gbuffer *sgb =
            (bm_pbr_gbuffer *)xcalloc(snp, sizeof(bm_pbr_gbuffer));
        float *scol = (float *)xcalloc(snp * 4u, sizeof(float));
        float *sref = (float *)xcalloc(snp * 4u, sizeof(float));
        bm_pbr_svgf_history *sh_ref =
            (bm_pbr_svgf_history *)xcalloc(snp, sizeof(bm_pbr_svgf_history));
        uint64_t rs = 0x56F140ull + (uint64_t)hi;
        for (uint32_t y = 0u; y < SH; y++) {
            for (uint32_t x = 0u; x < SW; x++) {
                const size_t idx = (size_t)y * SW + x;
                sgb[idx].tri_id = (x < SW / 2u) ? 0u : 1u;
                sgb[idx].hit_t = (x < SW / 2u) ? 2.5f : 5.0f;
                sgb[idx].normal[2] = 1.0f;
                scol[idx * 4u + 0u] = 0.2f + 0.6f * rng_f01(&rs);
                scol[idx * 4u + 1u] = 0.1f + 0.5f * rng_f01(&rs);
                scol[idx * 4u + 2u] = 0.3f + 0.4f * rng_f01(&rs);
                scol[idx * 4u + 3u] = 1.0f;
            }
        }
        id<MTLBuffer> bsgb = mk_shared(dev, snp * sizeof(bm_pbr_gbuffer));
        id<MTLBuffer> bscol = mk_shared(dev, snp * 16u);
        id<MTLBuffer> bsh0 = mk_shared(dev, snp * sizeof(bm_pbr_svgf_history));
        id<MTLBuffer> bsh1 = mk_shared(dev, snp * sizeof(bm_pbr_svgf_history));
        id<MTLBuffer> bsout = mk_shared(dev, snp * 16u);
        memcpy(bsgb.contents, sgb, snp * sizeof(bm_pbr_gbuffer));
        memcpy(bscol.contents, scol, snp * 16u);

        for (uint32_t lv = 1u; lv <= 5u; lv++) {
            bm_pbr_svgf_cfg scfg = bm_pbr_svgf_cfg_default();
            scfg.levels = lv;
            CHECK(bm_cpu_pbr_svgf_denoise_f32(SW, SH, &scfg, scol, sgb, NULL,
                                              NULL, sh_ref, sref, NULL) ==
                      BM_OK,
                  "hw hardening svgf ref H=%u lv=%u", SH, lv);
            bm_pbr_info info;
            CHECK(bm_gpu_pbr_svgf_denoise_f32(
                      ctx_het, SW, SH, &scfg, (__bridge void *)bscol,
                      (__bridge void *)bsgb, NULL, NULL, (__bridge void *)bsh0,
                      (__bridge void *)bsout, NULL, &info) == BM_OK,
                  "hw hardening svgf het H=%u lv=%u", SH, lv);
            CHECK(max_abs_f32((const float *)bsout.contents, sref, snp * 4u) <
                      1e-5f,
                  "hw hardening svgf parity H=%u lv=%u err=%.3e", SH, lv,
                  max_abs_f32((const float *)bsout.contents, sref, snp * 4u));
            const int expect_split = (SH == 140u) || (lv <= 3u);
            if (expect_split) {
                CHECK(info.gpu_items > 0u && info.cpu_items > 0u &&
                          info.gpu_items + info.cpu_items == SH,
                      "hw hardening svgf split H=%u lv=%u gi=%llu ci=%llu", SH,
                      lv, (unsigned long long)info.gpu_items,
                      (unsigned long long)info.cpu_items);
            }
        }

        // 1e20 HDR 2-frame finiteness on GPU + HETERO (SH == 64)
        if (SH == 64u) {
            float *hc = (float *)bscol.contents;
            for (size_t i = 0u; i < snp; i++) {
                hc[i * 4u + 0u] = 1.0e20f;
                hc[i * 4u + 1u] = 1.0e20f;
                hc[i * 4u + 2u] = 1.0e20f;
                hc[i * 4u + 3u] = 1.0f;
            }
            const bm_pbr_svgf_cfg scfg = bm_pbr_svgf_cfg_default();
            for (int ci = 0; ci < 2; ci++) {
                CHECK(bm_gpu_pbr_svgf_denoise_f32(
                          ctxs[ci], SW, SH, &scfg, (__bridge void *)bscol,
                          (__bridge void *)bsgb, NULL, NULL,
                          (__bridge void *)bsh0, (__bridge void *)bsout, NULL,
                          NULL) == BM_OK,
                      "hw hardening hdr f0 ci=%d", ci);
                CHECK(bm_gpu_pbr_svgf_denoise_f32(
                          ctxs[ci], SW, SH, &scfg, (__bridge void *)bscol,
                          (__bridge void *)bsgb, (__bridge void *)bsgb,
                          (__bridge void *)bsh0, (__bridge void *)bsh1,
                          (__bridge void *)bsout, NULL, NULL) == BM_OK,
                      "hw hardening hdr f1 ci=%d", ci);
                const bm_pbr_svgf_history *ho =
                    (const bm_pbr_svgf_history *)bsh1.contents;
                const float *oo = (const float *)bsout.contents;
                uint32_t bad = 0u;
                for (size_t i = 0u; i < snp; i++) {
                    for (int k = 0; k < 4; k++) {
                        if (!isfinite(ho[i].color[k]) ||
                            !isfinite(ho[i].moments[k]) ||
                            !isfinite(oo[i * 4u + (size_t)k])) {
                            bad++;
                        }
                    }
                }
                CHECK(bad == 0u, "hw hardening hdr finite ci=%d bad=%u", ci,
                      bad);
            }
        }

        free(sgb);
        free(scol);
        free(sref);
        free(sh_ref);
    }

    free(rays);
    free(ref_gb);
    bm_gpu_pbr_free(ctx_gpu);
    bm_gpu_pbr_free(ctx_het);
    host_scene_free(&hs);
}

static int run_hw(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "test_pbr hw: no Metal device, skipping\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "create Metal queue");
        if (q == nil) return 1;

        test_gpu_bvh(dev, q);
        test_gpu_parity_and_modes(dev, q);
        test_gpu_private_matrix(dev, q);
        test_gpu_hetero_recal(dev, q);
        test_gpu_encode_chain_canaries(dev, q);
        test_gpu_tsan(dev, q);
        test_hw_hardening(dev, q);
    }
    return g_failures == 0 ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        const int rc = run_hw();
        if (rc == 0) printf("test_pbr hw: PASS\n");
        return rc;
    }
    test_cpu_helpers_and_status();
    test_cpu_bvh_and_primary();
    test_cpu_direct_mis();
    test_cpu_restir_di();
    test_cpu_pathtrace();
    test_cpu_svgf();
    test_cpu_tsan();
    test_cpu_hardening();
    if (g_failures == 0) printf("test_pbr: PASS\n");
    return g_failures == 0 ? 0 : 1;
}
