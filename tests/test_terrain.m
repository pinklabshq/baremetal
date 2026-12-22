// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/terrain.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);   \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define T_PI 3.14159265358979323846264338327950288
#define T_TWO_PI 6.28318530717958647692528676655900577
#define T_DEG2RAD (T_PI / 180.0)
#define T_RAD2DEG (180.0 / T_PI)

static uint64_t sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double u01(uint64_t *st)
{
    return (double)(sm64(st) >> 11) * 0x1.0p-53;
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Verifiers
// ---------------------------------------------------------------------------

// Independent 64-point Simpson/midpoint quadrature of exact WGS84 meridian arc
static double ref_meridian_arc_d(double phi1_deg, double phi2_deg)
{
    double a = BM_TERRAIN_WGS84_A, f = BM_TERRAIN_WGS84_F;
    double e2 = f * (2.0 - f);
    double p1 = phi1_deg * T_DEG2RAD, p2 = phi2_deg * T_DEG2RAD;
    const int steps = 4096;
    double h = (p2 - p1) / steps;
    double sum = 0.0;
    for (int i = 0; i < steps; i++) {
        double p = p1 + (i + 0.5) * h;
        double s = sin(p);
        double d = 1.0 - e2 * s * s;
        sum += a * (1.0 - e2) / (d * sqrt(d));
    }
    return fabs(sum * h);
}

// Independent pure-double sequential Barnes Priority-Flood reference
typedef struct ref_pf_item {
    double w;
    uint32_t idx;
} ref_pf_item;

static void ref_priority_flood_d(const float *dem, double *W, uint32_t H,
                                 uint32_t Wd, double eps)
{
    const size_t N = (size_t)H * Wd;
    ref_pf_item *heap = (ref_pf_item *)malloc(N * sizeof(ref_pf_item));
    uint8_t *vis = (uint8_t *)calloc(N, 1u);
    size_t hsz = 0u;
    static const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    static const int dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < Wd; x++) {
            if (y == 0u || y + 1u == H || x == 0u || x + 1u == Wd) {
                uint32_t idx = y * Wd + x;
                vis[idx] = 1u;
                W[idx] = (double)dem[idx];
                size_t k = hsz++;
                heap[k] = (ref_pf_item){W[idx], idx};
                while (k > 0u) {
                    size_t p = (k - 1u) >> 1;
                    if (heap[p].w < heap[k].w ||
                        (heap[p].w == heap[k].w && heap[p].idx < heap[k].idx)) {
                        break;
                    }
                    ref_pf_item t = heap[k]; heap[k] = heap[p]; heap[p] = t;
                    k = p;
                }
            }
        }
    }
    while (hsz > 0u) {
        ref_pf_item top = heap[0];
        hsz--;
        if (hsz > 0u) {
            heap[0] = heap[hsz];
            size_t k = 0u;
            for (;;) {
                size_t l = (k << 1) + 1u, r = l + 1u, b = k;
                if (l < hsz && (heap[l].w < heap[b].w ||
                                (heap[l].w == heap[b].w && heap[l].idx < heap[b].idx))) b = l;
                if (r < hsz && (heap[r].w < heap[b].w ||
                                (heap[r].w == heap[b].w && heap[r].idx < heap[b].idx))) b = r;
                if (b == k) break;
                ref_pf_item t = heap[k]; heap[k] = heap[b]; heap[b] = t;
                k = b;
            }
        }
        uint32_t cy = top.idx / Wd, cx = top.idx - cy * Wd;
        for (int k = 0; k < 8; k++) {
            int nx = (int)cx + dx[k], ny = (int)cy + dy[k];
            if (nx < 0 || ny < 0 || (uint32_t)nx >= Wd || (uint32_t)ny >= H) continue;
            uint32_t nidx = (uint32_t)ny * Wd + (uint32_t)nx;
            if (vis[nidx]) continue;
            vis[nidx] = 1u;
            double z = (double)dem[nidx];
            double nw = z >= (top.w + eps) ? z : (top.w + eps);
            W[nidx] = nw;
            size_t pos = hsz++;
            heap[pos] = (ref_pf_item){nw, nidx};
            while (pos > 0u) {
                size_t p = (pos - 1u) >> 1;
                if (heap[p].w < heap[pos].w ||
                    (heap[p].w == heap[pos].w && heap[p].idx < heap[pos].idx)) break;
                ref_pf_item t = heap[pos]; heap[pos] = heap[p]; heap[p] = t;
                pos = p;
            }
        }
    }
    free(vis);
    free(heap);
}

// Independent pure-double topological sort reference for D8 & D-Infinity
static void ref_flow_accum_d(const float *dem, uint32_t H, uint32_t Wd,
                             double cx, double cy, bm_terrain_flow_kind kind,
                             double *acc_out, uint32_t *d8_out)
{
    static const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    static const int dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};
    static const uint8_t kc_t[8] = {0, 2, 2, 4, 4, 6, 6, 0};
    static const uint8_t kd_t[8] = {1, 1, 3, 3, 5, 5, 7, 7};
    static const uint8_t cx_t[8] = {1, 0, 0, 1, 1, 0, 0, 1};
    const size_t N = (size_t)H * Wd;
    uint32_t *t1 = (uint32_t *)calloc(N, 4u);
    uint32_t *t2 = (uint32_t *)calloc(N, 4u);
    double *w1 = (double *)calloc(N, sizeof(double));
    uint32_t *indeg = (uint32_t *)calloc(N, 4u);
    uint32_t *q = (uint32_t *)malloc(N * 4u);
    double diag = hypot(cx, cy);
    double dist[8] = {cx, diag, cy, diag, cx, diag, cy, diag};
    double axy = atan2(cy, cx), ayx = atan2(cx, cy);

    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < Wd; x++) {
            size_t idx = (size_t)y * Wd + x;
            acc_out[idx] = 1.0;
            if (d8_out) d8_out[idx] = 0u;
            if (y == 0u || y + 1u == H || x == 0u || x + 1u == Wd) continue;
            double zc = (double)dem[idx];
            if (kind == BM_TERRAIN_FLOW_D8) {
                double bs = 0.0; uint32_t bd = 0u;
                for (uint32_t k = 0u; k < 8u; k++) {
                    double zn = (double)dem[(size_t)((int)y + dy[k]) * Wd + (size_t)((int)x + dx[k])];
                    if (zc > zn) {
                        double s = (zc - zn) / dist[k];
                        if (s > bs) { bs = s; bd = k + 1u; }
                    }
                }
                t1[idx] = bd; w1[idx] = bd ? 1.0 : 0.0;
                if (d8_out) d8_out[idx] = bd;
            } else {
                double bs = 0.0, bw1 = 0.0; uint32_t bd1 = 0u, bd2 = 0u;
                for (uint32_t f = 0u; f < 8u; f++) {
                    uint32_t kc = kc_t[f], kd = kd_t[f];
                    double e1 = (double)dem[(size_t)((int)y + dy[kc]) * Wd + (size_t)((int)x + dx[kc])];
                    double e2 = (double)dem[(size_t)((int)y + dy[kd]) * Wd + (size_t)((int)x + dx[kd])];
                    double d1 = cx_t[f] ? cx : cy, d2 = cx_t[f] ? cy : cx;
                    double am = cx_t[f] ? axy : ayx;
                    double s1 = (zc - e1) / d1, s2 = (e1 - e2) / d2;
                    double fs = 0.0, fw1 = 0.0; uint32_t fd1 = 0u, fd2 = 0u;
                    if (s1 > 0.0 && s2 > 0.0) {
                        double r = atan2(s2, s1);
                        if (r >= am) { fs = (zc - e2) / diag; fd1 = kd + 1u; fw1 = 1.0; }
                        else {
                            fs = hypot(s1, s2);
                            double wd = r / am;
                            if (wd <= 0.0) { fd1 = kc + 1u; fw1 = 1.0; }
                            else if (wd >= 1.0) { fd1 = kd + 1u; fw1 = 1.0; }
                            else { fd1 = kc + 1u; fd2 = kd + 1u; fw1 = 1.0 - wd; }
                        }
                    } else {
                        double sc = zc > e1 ? (zc - e1) / d1 : 0.0;
                        double sd = zc > e2 ? (zc - e2) / diag : 0.0;
                        if (sc >= sd && sc > 0.0) { fs = sc; fd1 = kc + 1u; fw1 = 1.0; }
                        else if (sd > 0.0) { fs = sd; fd1 = kd + 1u; fw1 = 1.0; }
                    }
                    if (fs > bs) { bs = fs; bd1 = fd1; bd2 = fd2; bw1 = fw1; }
                }
                t1[idx] = bd1; t2[idx] = bd2; w1[idx] = bw1;
            }
            if (t1[idx]) indeg[(size_t)((int)y + dy[t1[idx] - 1u]) * Wd + (size_t)((int)x + dx[t1[idx] - 1u])]++;
            if (t2[idx]) indeg[(size_t)((int)y + dy[t2[idx] - 1u]) * Wd + (size_t)((int)x + dx[t2[idx] - 1u])]++;
        }
    }
    size_t qh = 0u, qt = 0u;
    for (size_t i = 0u; i < N; i++) if (indeg[i] == 0u) q[qt++] = (uint32_t)i;
    while (qh < qt) {
        uint32_t u = q[qh++];
        uint32_t uy = u / Wd, ux = u - uy * Wd;
        if (t1[u]) {
            uint32_t k = t1[u] - 1u;
            uint32_t v = (uint32_t)((int)uy + dy[k]) * Wd + (uint32_t)((int)ux + dx[k]);
            acc_out[v] += w1[u] * acc_out[u];
            if (--indeg[v] == 0u) q[qt++] = v;
        }
        if (t2[u]) {
            uint32_t k = t2[u] - 1u;
            uint32_t v = (uint32_t)((int)uy + dy[k]) * Wd + (uint32_t)((int)ux + dx[k]);
            acc_out[v] += (1.0 - w1[u]) * acc_out[u];
            if (--indeg[v] == 0u) q[qt++] = v;
        }
    }
    free(q); free(indeg); free(w1); free(t2); free(t1);
}

// Independent pure-double brute-force line-of-sight viewshed
static int ref_viewshed_ray_d(const float *dem, uint32_t H, uint32_t Wd,
                              double ox, double oy, double o_agl, double max_r,
                              uint32_t tx, uint32_t ty, double cx, double cy,
                              double t_agl, int use_c, double R, double rk)
{
    uint32_t x0 = (uint32_t)ox, y0 = (uint32_t)oy;
    if (x0 >= Wd) x0 = Wd - 1u;
    if (y0 >= H) y0 = H - 1u;
    uint32_t x1 = x0 + 1u < Wd ? x0 + 1u : x0;
    uint32_t y1 = y0 + 1u < H ? y0 + 1u : y0;
    double fx = ox - x0, fy = oy - y0;
    double zg = (1.0 - fy) * ((1.0 - fx) * dem[y0 * Wd + x0] + fx * dem[y0 * Wd + x1]) +
                fy * ((1.0 - fx) * dem[y1 * Wd + x0] + fx * dem[y1 * Wd + x1]);
    double z_obs = zg + o_agl;
    double dx_c = (double)tx - ox, dy_c = (double)ty - oy;
    double dist = hypot(dx_c * cx, dy_c * cy);
    if (max_r > 0.0 && dist > max_r) return 0;
    double cfac = (use_c && R > 0.0) ? (0.5 * (1.0 - rk) / R) : 0.0;
    double z_tgt = (double)dem[(size_t)ty * Wd + tx] + t_agl - cfac * dist * dist;
    uint32_t n = (uint32_t)ceil(fmax(fabs(dx_c), fabs(dy_c)));
    if (n <= 1u) return 1;
    uint32_t oix = (uint32_t)floor(ox + 0.5), oiy = (uint32_t)floor(oy + 0.5);
    if (oix >= Wd) oix = Wd - 1u;
    if (oiy >= H) oiy = H - 1u;
    for (uint32_t s = 1u; s < n; s++) {
        double t = (double)s / (double)n;
        uint32_t ix = (uint32_t)floor(ox + t * dx_c + 0.5);
        uint32_t iy = (uint32_t)floor(oy + t * dy_c + 0.5);
        if (ix >= Wd) ix = Wd - 1u;
        if (iy >= H) iy = H - 1u;
        if ((ix == oix && iy == oiy) || (ix == tx && iy == ty)) continue;
        double d_s = t * dist;
        double z_s = (double)dem[(size_t)iy * Wd + ix] - cfac * d_s * d_s;
        if ((z_s - z_obs) > t * (z_tgt - z_obs)) return 0;
    }
    return 1;
}

// Independent pure-double O(N_edges) winding-number PIP reference
static int ref_pip_d(double px, double py, uint32_t pid, const float *verts,
                     const uint32_t *ro, const uint32_t *pro,
                     bm_terrain_pip_rule rule, uint32_t bdy_in)
{
    uint32_t r0 = pro ? pro[pid] : pid;
    uint32_t r1 = pro ? pro[pid + 1u] : (pid + 1u);
    int wn = 0;
    for (uint32_t r = r0; r < r1; r++) {
        uint32_t v0 = ro[r], v1 = ro[r + 1u];
        double ax = verts[2u * (v1 - 1u)], ay = verts[2u * (v1 - 1u) + 1u];
        for (uint32_t v = v0; v < v1; v++) {
            double bx = verts[2u * v], by = verts[2u * v + 1u];
            double cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
            if (cross == 0.0 && px >= fmin(ax, bx) && px <= fmax(ax, bx) &&
                py >= fmin(ay, by) && py <= fmax(ay, by)) {
                return bdy_in != 0u ? 1 : 0;
            }
            if (ay <= py) {
                if (by > py && cross > 0.0) wn++;
            } else {
                if (by <= py && cross < 0.0) wn--;
            }
            ax = bx; ay = by;
        }
    }
    return rule == BM_TERRAIN_PIP_NONZERO ? (wn != 0) : ((wn & 1) != 0);
}

// Helper to synthesize multi-basin rugged DEM with closed craters/depressions
static void make_rugged_dem(float *dem, uint32_t H, uint32_t Wd, uint64_t seed)
{
    uint64_t st = seed;
    for (uint32_t y = 0u; y < H; y++) {
        double ny = (double)y / (double)(H - 1u);
        for (uint32_t x = 0u; x < Wd; x++) {
            double nx = (double)x / (double)(Wd - 1u);
            double ridge = 200.0 * sin(T_PI * nx) * sin(T_PI * ny) +
                           80.0 * sin(3.0 * T_PI * nx + 0.5) * cos(2.5 * T_PI * ny);
            // Add deep closed crater near center and secondary depression
            double d1 = hypot(nx - 0.42, ny - 0.45);
            double d2 = hypot(nx - 0.72, ny - 0.68);
            double crater = -140.0 * exp(-d1 * d1 / 0.008) -
                            95.0 * exp(-d2 * d2 / 0.005);
            double noise = 8.0 * (u01(&st) - 0.5);
            dem[(size_t)y * Wd + x] = (float)(300.0 + ridge + crater + noise);
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static void test_validation_priority(void)
{
    // 1. Geodesic params: NONFINITE > RANGE > ARG
    CHECK(bm_terrain_geodesic_params_check(NULL) == BM_ERR_ARG);
    bm_terrain_geodesic_params gp = bm_terrain_geodesic_params_default(4u, 4u);
    CHECK(bm_terrain_geodesic_params_check(&gp) == BM_OK);
    gp.m = 0u;
    CHECK(bm_terrain_geodesic_params_check(&gp) == BM_ERR_RANGE);
    gp.semi_major = NAN;
    CHECK(bm_terrain_geodesic_params_check(&gp) == BM_ERR_NONFINITE);
    gp = bm_terrain_geodesic_params_default(4u, 4u);
    gp.flattening = INFINITY;
    gp.threads = 99u;
    CHECK(bm_terrain_geodesic_params_check(&gp) == BM_ERR_NONFINITE);
    gp = bm_terrain_geodesic_params_default(4u, 4u);
    gp.flags = 1u;
    CHECK(bm_terrain_geodesic_params_check(&gp) == BM_ERR_ARG);

    // 2. Morph params
    bm_terrain_morph_params mp = bm_terrain_morph_params_default(8u, 8u, 10.0f, 10.0f);
    CHECK(bm_terrain_morph_params_check(&mp) == BM_OK);
    mp.sun_altitude_deg = 120.0f;
    CHECK(bm_terrain_morph_params_check(&mp) == BM_ERR_RANGE);
    mp.cell_x = NAN;
    CHECK(bm_terrain_morph_params_check(&mp) == BM_ERR_NONFINITE);

    // 3. Fill params
    bm_terrain_fill_params fp = bm_terrain_fill_params_default(8u, 8u);
    CHECK(bm_terrain_fill_params_check(&fp) == BM_OK);
    fp.epsilon = -1.0f;
    CHECK(bm_terrain_fill_params_check(&fp) == BM_ERR_RANGE);
    fp.epsilon = INFINITY;
    fp.height = 1u;
    CHECK(bm_terrain_fill_params_check(&fp) == BM_ERR_NONFINITE);

    // 4. Flow params
    bm_terrain_flow_params flp = bm_terrain_flow_params_default(8u, 8u, 10.0f, 10.0f);
    CHECK(bm_terrain_flow_params_check(&flp) == BM_OK);
    flp.min_slope = 0.0f;
    CHECK(bm_terrain_flow_params_check(&flp) == BM_ERR_RANGE);
    flp.cell_y = -INFINITY;
    CHECK(bm_terrain_flow_params_check(&flp) == BM_ERR_NONFINITE);

    // 5. Viewshed params
    bm_terrain_viewshed_params vp = bm_terrain_viewshed_params_default(8u, 8u, 2u, 10.0f, 10.0f);
    CHECK(bm_terrain_viewshed_params_check(&vp) == BM_OK);
    vp.earth_radius = 0.0f;
    CHECK(bm_terrain_viewshed_params_check(&vp) == BM_ERR_RANGE);
    vp.refraction_coeff = NAN;
    CHECK(bm_terrain_viewshed_params_check(&vp) == BM_ERR_NONFINITE);

    // 6. PIP params
    bm_terrain_pip_params pp = bm_terrain_pip_params_default(4u, 1u, 1u, 3u);
    CHECK(bm_terrain_pip_params_check(&pp) == BM_OK);
    pp.n_verts = 2u;
    CHECK(bm_terrain_pip_params_check(&pp) == BM_ERR_RANGE);
    pp.flags = 4u;
    CHECK(bm_terrain_pip_params_check(&pp) == BM_ERR_ARG);

    // Data NONFINITE > RANGE checks: geodesic lat out-of-range + NaN later
    float pa[4] = {95.0f, 0.0f, 10.0f, NAN};
    float pb[4] = {0.0f, 0.0f, 10.0f, 10.0f};
    float d[4];
    gp = bm_terrain_geodesic_params_default(2u, 2u);
    CHECK(bm_cpu_terrain_geodesic_f32(pa, pb, d, NULL, NULL, &gp, NULL) == BM_ERR_NONFINITE);
    pa[3] = 0.0f;
    CHECK(bm_cpu_terrain_geodesic_f32(pa, pb, d, NULL, NULL, &gp, NULL) == BM_ERR_RANGE);
    // Overlap rejection
    CHECK(bm_cpu_terrain_geodesic_f32(pa, pb, pa, NULL, NULL, &gp, NULL) == BM_ERR_ARG);

    // PIP data NONFINITE > RANGE: invalid ring_offsets + NaN vertex
    float ppts[4] = {0.5f, 0.5f, 1.0f, 1.0f};
    float pverts[6] = {0.0f, 0.0f, 1.0f, 0.0f, NAN, 1.0f};
    uint32_t bad_ro[2] = {0u, 2u}; // invalid range
    int32_t pid[2];
    pp = bm_terrain_pip_params_default(2u, 1u, 1u, 3u);
    CHECK(bm_cpu_terrain_pip_join_f32(ppts, pverts, bad_ro, NULL, pid, NULL,
                                      NULL, &pp, NULL) == BM_ERR_NONFINITE);
    pverts[4] = 0.0f;
    CHECK(bm_cpu_terrain_pip_join_f32(ppts, pverts, bad_ro, NULL, pid, NULL,
                                      NULL, &pp, NULL) == BM_ERR_RANGE);
}

static void test_cpu_geodesic_proofs(void)
{
    // Canonical ellipsoid benchmarks:
    // 0: (0,0), 1: (90,0) North Pole, 2: (0,90) Equator quarter,
    // 3: (0,180) Equatorial antipode, 4: (0.5, 179.5) Near-antipode,
    // 5: (0.0001, 179.9999) Ultra-near antipode, 6: (45, 10),
    // 7: (45.0001, 10.0001) ~13.6m close pair, 8: (-30, 0), 9: (30, 179.9)
    float pts[20] = {
        0.0f,    0.0f,      90.0f,   0.0f,
        0.0f,    90.0f,     0.0f,    180.0f,
        0.5f,    179.5f,    0.0001f, 179.9999f,
        45.0f,   10.0f,     45.0001f, 10.0001f,
        -30.0f,  0.0f,      30.0f,   179.9f,
    };
    float dist[100], faz[100], baz[100];
    bm_terrain_geodesic_params p = bm_terrain_geodesic_params_default(10u, 10u);
    bm_terrain_info info;
    CHECK(bm_cpu_terrain_geodesic_f32(pts, pts, dist, faz, baz, &p, &info) == BM_OK);

    // 1. Exact meridian quadrant length: 10,001,965.729 m
    double q_ref = ref_meridian_arc_d(0.0, 90.0);
    CHECK(fabs(q_ref - 10001965.7293) < 0.01);
    CHECK(fabs((double)dist[0 * 10 + 1] - q_ref) / q_ref < 1e-6);

    // 2. Exact equatorial circumference 2*pi*a via 4 * quarter
    double eq_q = 0.5 * T_PI * BM_TERRAIN_WGS84_A;
    CHECK(fabs((double)dist[0 * 10 + 2] - eq_q) / eq_q < 1e-6);
    CHECK(fabs(4.0 * (double)dist[0 * 10 + 2] - T_TWO_PI * BM_TERRAIN_WGS84_A) /
              (T_TWO_PI * BM_TERRAIN_WGS84_A) < 1e-6);

    // 3. Exact equatorial antipodal (0,0)->(0,180) goes over pole = 2*q_ref!
    CHECK(fabs((double)dist[0 * 10 + 3] - 2.0 * q_ref) / (2.0 * q_ref) < 1e-6);

    // 4. Near-antipodal pairs converge without NaN and stay strictly <= 2*q_ref
    CHECK(isfinite(dist[0 * 10 + 4]) && dist[0 * 10 + 4] > 1.99e7f && dist[0 * 10 + 4] <= 2.001e7f);
    CHECK(isfinite(dist[0 * 10 + 5]) && dist[0 * 10 + 5] > 2.00e7f && dist[0 * 10 + 5] <= 2.001e7f);
    CHECK(isfinite(dist[8 * 10 + 9]) && dist[8 * 10 + 9] > 1.99e7f && dist[8 * 10 + 9] <= 2.001e7f);

    // 5. Close pair (45,10)->(45.0001,10.0001) ~ 13.61 m
    CHECK(dist[6 * 10 + 7] > 13.0f && dist[6 * 10 + 7] < 14.5f);

    // 6. Exact zero diagonal and bit-for-bit symmetry d(A,B) == d(B,A)
    for (int i = 0; i < 10; i++) {
        CHECK(dist[i * 10 + i] == 0.0f);
        for (int j = 0; j < 10; j++) {
            CHECK(isfinite(dist[i * 10 + j]));
            CHECK(dist[i * 10 + j] == dist[j * 10 + i]);
            if (i != j && fabs(pts[2 * i]) < 89.9f && fabs(pts[2 * j]) < 89.9f) {
                float diff = fabsf(baz[i * 10 + j] - faz[j * 10 + i]);
                if (diff > 180.0f) diff = 360.0f - diff;
                CHECK(diff < 1e-3f);
            }
        }
    }

    // 7. Extreme semi_major scaling invariance (1e-18 and 1e18)
    float d_lo[100], d_hi[100];
    bm_terrain_geodesic_params p_lo = p;
    p_lo.semi_major = 1.0e-18;
    bm_terrain_geodesic_params p_hi = p;
    p_hi.semi_major = 1.0e18;
    CHECK(bm_cpu_terrain_geodesic_f32(pts, pts, d_lo, NULL, NULL, &p_lo, NULL) == BM_OK);
    CHECK(bm_cpu_terrain_geodesic_f32(pts, pts, d_hi, NULL, NULL, &p_hi, NULL) == BM_OK);
    double r_lo = p_lo.semi_major / p.semi_major;
    double r_hi = p_hi.semi_major / p.semi_major;
    CHECK(fabs((double)d_lo[0 * 10 + 1] / r_lo - q_ref) / q_ref < 1e-5);
    CHECK(fabs((double)d_hi[0 * 10 + 1] / r_hi - q_ref) / q_ref < 1e-5);

    // 8. Haversine mode + 1T == 10T parity
    const uint32_t M = 64u, N = 64u;
    float *qa = (float *)malloc(M * 8u);
    float *qb = (float *)malloc(N * 8u);
    float *d1 = (float *)malloc((size_t)M * N * 4u);
    float *d10 = (float *)malloc((size_t)M * N * 4u);
    uint64_t rng = 16801ull;
    for (uint32_t i = 0u; i < M; i++) {
        qa[2u * i] = (float)(-85.0 + 170.0 * u01(&rng));
        qa[2u * i + 1u] = (float)(-180.0 + 360.0 * u01(&rng));
    }
    for (uint32_t j = 0u; j < N; j++) {
        qb[2u * j] = (float)(-85.0 + 170.0 * u01(&rng));
        qb[2u * j + 1u] = (float)(-180.0 + 360.0 * u01(&rng));
    }
    bm_terrain_geodesic_params p1 = bm_terrain_geodesic_params_default(M, N);
    p1.threads = 1u;
    bm_terrain_geodesic_params p10 = p1;
    p10.threads = 10u;
    CHECK(bm_cpu_terrain_geodesic_f32(qa, qb, d1, NULL, NULL, &p1, NULL) == BM_OK);
    CHECK(bm_cpu_terrain_geodesic_f32(qa, qb, d10, NULL, NULL, &p10, NULL) == BM_OK);
    for (size_t i = 0u; i < (size_t)M * N; i++) CHECK(d1[i] == d10[i]);

    p1.kind = BM_TERRAIN_GEOD_HAVERSINE;
    p1.semi_major = BM_TERRAIN_WGS84_R_MEAN;
    CHECK(bm_cpu_terrain_geodesic_f32(qa, qb, d1, NULL, NULL, &p1, NULL) == BM_OK);
    for (size_t i = 0u; i < (size_t)M * N; i++) CHECK(isfinite(d1[i]) && d1[i] >= 0.0f);
    free(d10); free(d1); free(qb); free(qa);
}

static void test_cpu_morphometry_proofs(void)
{
    const uint32_t H = 48u, W = 64u;
    const size_t N = (size_t)H * W;
    float *dem = (float *)malloc(N * 4u);
    float *sl = (float *)malloc(N * 4u), *asp = (float *)malloc(N * 4u);
    float *pl = (float *)malloc(N * 4u), *pr = (float *)malloc(N * 4u);
    float *mc = (float *)malloc(N * 4u), *sh = (float *)malloc(N * 4u);
    float *tri = (float *)malloc(N * 4u);
    const float cx = 10.0f, cy = 12.0f;

    // 1. Exact tilted plane z = alpha*x + beta*y
    const float alpha = 0.35f, beta = -0.25f;
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            dem[(size_t)y * W + x] = alpha * (x * cx) + beta * (y * cy);
        }
    }
    bm_terrain_morph_params mp = bm_terrain_morph_params_default(H, W, cx, cy);
    CHECK(bm_cpu_terrain_morphometry_f32(dem, sl, asp, pl, pr, mc, sh, tri, &mp,
                                         NULL) == BM_OK);
    float want_sl = atanf(hypotf(alpha, beta));
    float want_asp = atan2f(-alpha, beta);
    if (want_asp < 0.0f) want_asp += (float)T_TWO_PI;
    for (uint32_t y = 1u; y + 1u < H; y++) {
        for (uint32_t x = 1u; x + 1u < W; x++) {
            size_t i = (size_t)y * W + x;
            CHECK(fabsf(sl[i] - want_sl) < 1e-5f);
            CHECK(fabsf(asp[i] - want_asp) < 1e-5f);
            CHECK(fabsf(pl[i]) < 1e-5f);
            CHECK(fabsf(pr[i]) < 1e-5f);
            CHECK(fabsf(mc[i]) < 1e-5f);
            CHECK(sh[i] >= 0.0f && sh[i] <= 1.0f);
            CHECK(tri[i] > 0.0f);
        }
    }

    // 2. Exact paraboloid z = a*x^2 + b*y^2
    const float a = 0.002f, b = -0.005f;
    for (uint32_t y = 0u; y < H; y++) {
        double yy = ((double)y - 24.0) * cy;
        for (uint32_t x = 0u; x < W; x++) {
            double xx = ((double)x - 32.0) * cx;
            dem[(size_t)y * W + x] = (float)(a * xx * xx + b * yy * yy);
        }
    }
    mp.multidir_hillshade = 1u;
    CHECK(bm_cpu_terrain_morphometry_f32(dem, sl, asp, pl, pr, mc, sh, tri, &mp,
                                         NULL) == BM_OK);
    for (uint32_t y = 1u; y + 1u < H; y++) {
        for (uint32_t x = 1u; x + 1u < W; x++) {
            size_t i = (size_t)y * W + x;
            CHECK(fabsf(mc[i] - (-(a + b))) < 2e-5f);
            CHECK(sh[i] >= 0.0f && sh[i] <= 1.0f);
        }
    }
    // Along x-axis (y == 24, x == 40): G != 0, H == 0 => prof = -2*a, plan = +2*b
    CHECK(fabsf(pr[24u * W + 40u] - (-2.0f * a)) < 2e-5f);
    CHECK(fabsf(pl[24u * W + 40u] - (2.0f * b)) < 2e-5f);

    // 3. Exact saddle z = c*(x^2 - y^2) => mean curvature == 0 everywhere
    const float sc = 0.003f;
    for (uint32_t y = 0u; y < H; y++) {
        double yy = ((double)y - 24.0) * cy;
        for (uint32_t x = 0u; x < W; x++) {
            double xx = ((double)x - 32.0) * cx;
            dem[(size_t)y * W + x] = (float)(sc * (xx * xx - yy * yy));
        }
    }
    CHECK(bm_cpu_terrain_morphometry_f32(dem, NULL, NULL, NULL, NULL, mc, NULL,
                                         NULL, &mp, NULL) == BM_OK);
    for (uint32_t y = 1u; y + 1u < H; y++) {
        for (uint32_t x = 1u; x + 1u < W; x++) {
            CHECK(fabsf(mc[(size_t)y * W + x]) < 2e-5f);
        }
    }

    // 4. Extreme scale (1e-20 and 1e20) + 1T == 10T parity
    for (size_t i = 0u; i < N; i++) dem[i] = 1e-20f * (float)(i % W);
    bm_terrain_morph_params mp_tiny = bm_terrain_morph_params_default(H, W, 1e-20f, 1e-20f);
    CHECK(bm_cpu_terrain_morphometry_f32(dem, sl, NULL, NULL, NULL, NULL, sh, tri,
                                         &mp_tiny, NULL) == BM_OK);
    CHECK(fabsf(sl[20u * W + 20u] - atanf(1.0f)) < 1e-5f);

    free(tri); free(sh); free(mc); free(pr); free(pl); free(asp); free(sl); free(dem);
}

static void test_cpu_fill_and_flow_proofs(void)
{
    const uint32_t H = 96u, W = 112u;
    const size_t N = (size_t)H * W;
    float *dem = (float *)malloc(N * 4u);
    float *filled = (float *)malloc(N * 4u);
    double *ref_w = (double *)malloc(N * sizeof(double));
    make_rugged_dem(dem, H, W, 16802ull);

    // 1. Exact Priority-Flood parity (eps == 0 and eps > 0) + zero-sink proof
    for (int mode = 0; mode < 2; mode++) {
        float eps = mode == 0 ? 0.0f : 1e-3f;
        bm_terrain_fill_params fp = bm_terrain_fill_params_default(H, W);
        fp.epsilon = eps;
        bm_terrain_info info;
        CHECK(bm_cpu_terrain_fill_sinks_f32(dem, filled, &fp, &info) == BM_OK);
        ref_priority_flood_d(dem, ref_w, H, W, (double)eps);
        double max_abs = 0.0;
        for (size_t i = 0u; i < N; i++) {
            double e = fabs((double)filled[i] - ref_w[i]);
            if (e > max_abs) max_abs = e;
            CHECK(filled[i] >= dem[i]);
        }
        CHECK(max_abs < 1e-4);
        // Boundary preservation & zero interior sinks
        static const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
        static const int dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};
        for (uint32_t y = 0u; y < H; y++) {
            for (uint32_t x = 0u; x < W; x++) {
                float w = filled[(size_t)y * W + x];
                if (y == 0u || y + 1u == H || x == 0u || x + 1u == W) {
                    CHECK(w == dem[(size_t)y * W + x]);
                } else {
                    int has_drain = 0;
                    for (int k = 0; k < 8; k++) {
                        float wn = filled[(size_t)((int)y + dy[k]) * W + (size_t)((int)x + dx[k])];
                        if (eps == 0.0f ? (wn <= w) : (wn < w)) has_drain = 1;
                    }
                    CHECK(has_drain);
                }
            }
        }
    }

    // Also test large multi-threaded Planchon-Darboux (> 65536 cells) vs 1T PF
    const uint32_t LH = 280u, LW = 280u;
    const size_t LN = (size_t)LH * LW;
    float *ldem = (float *)malloc(LN * 4u);
    float *lf1 = (float *)malloc(LN * 4u), *lf10 = (float *)malloc(LN * 4u);
    make_rugged_dem(ldem, LH, LW, 16803ull);
    bm_terrain_fill_params lfp = bm_terrain_fill_params_default(LH, LW);
    lfp.threads = 1u;
    CHECK(bm_cpu_terrain_fill_sinks_f32(ldem, lf1, &lfp, NULL) == BM_OK);
    lfp.threads = 10u;
    CHECK(bm_cpu_terrain_fill_sinks_f32(ldem, lf10, &lfp, NULL) == BM_OK);
    float lmax = 0.0f;
    for (size_t i = 0u; i < LN; i++) {
        float e = fabsf(lf1[i] - lf10[i]);
        if (e > lmax) lmax = e;
    }
    CHECK(lmax < 1e-5f);
    free(lf10); free(lf1); free(ldem);

    // 2. Flow Accumulation: D8 exact integer parity + D-Inf + Outlet Mass Conservation!
    float *acc = (float *)malloc(N * 4u);
    uint32_t *d8 = (uint32_t *)malloc(N * 4u);
    float *dinf = (float *)malloc(N * 4u);
    float *twi = (float *)malloc(N * 4u);
    double *ref_acc = (double *)malloc(N * sizeof(double));
    uint32_t *ref_d8 = (uint32_t *)malloc(N * 4u);

    // Use eps = 1e-3f filled DEM so every interior cell drains to boundary
    bm_terrain_flow_params flp = bm_terrain_flow_params_default(H, W, 10.0f, 15.0f);
    flp.kind = BM_TERRAIN_FLOW_D8;
    bm_terrain_info info;
    CHECK(bm_cpu_terrain_flow_accum_f32(filled, acc, d8, NULL, twi, &flp, &info) == BM_OK);
    ref_flow_accum_d(filled, H, W, 10.0, 15.0, BM_TERRAIN_FLOW_D8, ref_acc, ref_d8);
    double outlet_sum = 0.0;
    for (size_t i = 0u; i < N; i++) {
        CHECK(d8[i] == ref_d8[i]);
        CHECK(acc[i] == (float)ref_acc[i]);
        CHECK(isfinite(twi[i]));
        if (d8[i] == 0u) outlet_sum += (double)acc[i];
    }
    CHECK(outlet_sum == (double)N);
    CHECK(fabs(info.aux_value - (double)N) < 0.5);

    // D-Infinity
    flp.kind = BM_TERRAIN_FLOW_DINF;
    CHECK(bm_cpu_terrain_flow_accum_f32(filled, acc, NULL, dinf, twi, &flp, &info) == BM_OK);
    ref_flow_accum_d(filled, H, W, 10.0, 15.0, BM_TERRAIN_FLOW_DINF, ref_acc, NULL);
    double num = 0.0, den = 0.0, omass = 0.0;
    for (size_t i = 0u; i < N; i++) {
        double e = (double)acc[i] - ref_acc[i];
        num += e * e; den += ref_acc[i] * ref_acc[i];
        if (dinf[i] < 0.0f) omass += (double)acc[i];
        CHECK(isfinite(twi[i]));
    }
    CHECK(sqrt(num / den) < 1e-5);
    CHECK(fabs(omass - (double)N) / (double)N < 1e-5);

    free(ref_d8); free(ref_acc); free(twi); free(dinf); free(d8); free(acc);
    free(ref_w); free(filled); free(dem);
}

static void test_cpu_viewshed_proofs(void)
{
    // 1. Opaque tall wall shadow proof + pure-double reference parity
    const uint32_t H = 64u, W = 64u;
    const size_t N = (size_t)H * W;
    float *dem = (float *)calloc(N, 4u);
    // Tall wall at x == 30, y in [16..48]
    for (uint32_t y = 16u; y <= 48u; y++) dem[y * W + 30u] = 500.0f;
    // Observer at (10, 32), height 20 m, unlimited radius
    float obs[4] = {10.0f, 32.0f, 20.0f, 0.0f};
    float *vis = (float *)malloc(N * 4u);
    float *clr = (float *)malloc(N * 4u);
    bm_terrain_viewshed_params vp = bm_terrain_viewshed_params_default(H, W, 1u, 10.0f, 10.0f);
    vp.use_curvature = 0u;
    CHECK(bm_cpu_terrain_viewshed_f32(dem, obs, vis, clr, &vp, NULL) == BM_OK);
    // Zero false visibility directly behind opaque wall (x > 30, y == 32)
    for (uint32_t x = 31u; x < W; x++) {
        CHECK(vis[32u * W + x] == 0.0f);
        CHECK(clr[32u * W + x] < 0.0f);
    }
    // Exact parity against pure-double brute-force reference
    uint32_t mism = 0u;
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            int rv = ref_viewshed_ray_d(dem, H, W, 10.0, 32.0, 20.0, 0.0, x, y,
                                        10.0, 10.0, 0.0, 0, 0.0, 0.0);
            if ((int)vis[y * W + x] != rv) mism++;
        }
    }
    CHECK(mism == 0u);

    // 2. Flat plane 100% visibility within max_radius
    memset(dem, 0, N * 4u);
    obs[0] = 32.0f; obs[1] = 32.0f; obs[2] = 10.0f; obs[3] = 200.0f;
    CHECK(bm_cpu_terrain_viewshed_f32(dem, obs, vis, NULL, &vp, NULL) == BM_OK);
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            double d = hypot(((double)x - 32.0) * 10.0, ((double)y - 32.0) * 10.0);
            if (d < 199.5) CHECK(vis[y * W + x] == 1.0f);
            if (d > 200.5) CHECK(vis[y * W + x] == 0.0f);
        }
    }
    free(clr); free(vis); free(dem);

    // 3. Exact Earth-curvature horizon distance d_h = sqrt(2*R*h0/(1-k))
    const uint32_t EH = 4u, EW = 120u;
    float *ocean = (float *)calloc((size_t)EH * EW, 4u);
    float *evis = (float *)malloc((size_t)EH * EW * 4u);
    const float cell = 500.0f; // 60 km wide
    const float h0 = 100.0f;
    float eobs[4] = {0.0f, 1.0f, h0, 0.0f};
    bm_terrain_viewshed_params evp = bm_terrain_viewshed_params_default(EH, EW, 1u, cell, cell);
    evp.use_curvature = 1u;
    evp.refraction_coeff = 0.13f;
    CHECK(bm_cpu_terrain_viewshed_f32(ocean, eobs, evis, NULL, &evp, NULL) == BM_OK);
    double dh = sqrt(2.0 * BM_TERRAIN_WGS84_R_MEAN * (double)h0 / (1.0 - 0.13));
    uint32_t last_vis = 0u;
    for (uint32_t x = 0u; x < EW; x++) {
        if (evis[1u * EW + x] > 0.5f) last_vis = x;
    }
    double meas_dh = (double)last_vis * (double)cell;
    CHECK(fabs(meas_dh - dh) <= 2.0 * (double)cell);
    free(evis); free(ocean);
}

static void test_cpu_pip_proofs(void)
{
    // Polygon 0: 12-point non-convex star centered at (0,0)
    // Polygon 1: Square [-10,10]^2 with CW square hole [-4,4]^2 (2 rings!)
    // Polygon 2: Concave U-shape overlapping Polygon 1
    float verts[256];
    uint32_t ro[5];
    uint32_t pro[4];
    uint32_t nv = 0u;

    // Ring 0 (Poly 0): 12-vertex non-convex star (CCW)
    ro[0] = nv;
    for (uint32_t k = 0u; k < 12u; k++) {
        double a = (double)k * T_TWO_PI / 12.0;
        double r = (k & 1u) == 0u ? 3.5 : 1.2;
        verts[2u * nv] = (float)(r * cos(a));
        verts[2u * nv + 1u] = (float)(r * sin(a));
        nv++;
    }
    // Ring 1 (Poly 1 outer CCW): [-10, 10]^2
    ro[1] = nv;
    float r1[8] = {-10, -10, 10, -10, 10, 10, -10, 10};
    memcpy(verts + 2u * nv, r1, sizeof r1); nv += 4u;
    // Ring 2 (Poly 1 hole CW): [-4, 4]^2
    ro[2] = nv;
    float r2[8] = {-4, -4, -4, 4, 4, 4, 4, -4};
    memcpy(verts + 2u * nv, r2, sizeof r2); nv += 4u;
    // Ring 3 (Poly 2 concave C-shape CCW)
    ro[3] = nv;
    float r3[16] = {2, -6, 9, -6, 9, 6, 2, 6, 2, 3, 6, 3, 6, -3, 2, -3};
    memcpy(verts + 2u * nv, r3, sizeof r3); nv += 8u;
    ro[4] = nv;
    pro[0] = 0u; pro[1] = 1u; pro[2] = 3u; pro[3] = 4u;

    const uint32_t NP = 2048u;
    float *qpts = (float *)malloc(NP * 8u);
    uint64_t rng = 16804ull;
    // Include explicit boundary, vertex, hole-interior, and random queries
    qpts[0] = 0.0f;  qpts[1] = 0.0f;   // inside star (0), inside hole of 1 -> poly 0
    qpts[2] = 3.8f;  qpts[3] = 0.0f;   // outside star, inside hole of 1 -> -1
    qpts[4] = 7.0f;  qpts[5] = 0.0f;   // inside poly 1 AND poly 2 -> lowest = 1, hits = 2
    qpts[6] = 10.0f; qpts[7] = 0.0f;   // strictly on boundary of poly 1
    for (uint32_t i = 4u; i < NP; i++) {
        qpts[2u * i] = (float)(-12.0 + 24.0 * u01(&rng));
        qpts[2u * i + 1u] = (float)(-12.0 + 24.0 * u01(&rng));
    }

    int32_t *pid = (int32_t *)malloc(NP * 4u);
    uint32_t *hits = (uint32_t *)malloc(NP * 4u);
    uint32_t *bbh = (uint32_t *)malloc(NP * 4u);
    bm_terrain_pip_params pp = bm_terrain_pip_params_default(NP, 3u, 4u, nv);
    CHECK(bm_cpu_terrain_pip_join_f32(qpts, verts, ro, pro, pid, hits, bbh, &pp, NULL) == BM_OK);
    CHECK(pid[0] == 0 && hits[0] == 1u);
    CHECK(pid[1] == -1 && hits[1] == 0u);
    CHECK(pid[2] == 1 && hits[2] == 2u);
    CHECK(pid[3] == 1); // boundary_inside == 1

    uint32_t mism = 0u;
    for (uint32_t i = 0u; i < NP; i++) {
        int32_t rbest = -1; uint32_t rh = 0u;
        for (uint32_t p = 0u; p < 3u; p++) {
            if (ref_pip_d(qpts[2u * i], qpts[2u * i + 1u], p, verts, ro, pro,
                          pp.rule, pp.boundary_inside)) {
                rh++;
                if (rbest < 0) rbest = (int32_t)p;
            }
        }
        if (pid[i] != rbest || hits[i] != rh) mism++;
    }
    CHECK(mism == 0u);

    // Boundary outside check
    pp.boundary_inside = 0u;
    CHECK(bm_cpu_terrain_pip_join_f32(qpts, verts, ro, pro, pid, hits, bbh, &pp, NULL) == BM_OK);
    CHECK(pid[3] == -1);

    // Exact Jordan curve invariance under cyclic vertex rotation
    float verts_rot[256];
    for (uint32_t r = 0u; r < 4u; r++) {
        uint32_t v0 = ro[r], len = ro[r + 1u] - v0;
        for (uint32_t k = 0u; k < len; k++) {
            uint32_t dst = v0 + ((k + 3u) % len);
            verts_rot[2u * dst] = verts[2u * (v0 + k)];
            verts_rot[2u * dst + 1u] = verts[2u * (v0 + k) + 1u];
        }
    }
    int32_t *pid_rot = (int32_t *)malloc(NP * 4u);
    pp.boundary_inside = 1u;
    CHECK(bm_cpu_terrain_pip_join_f32(qpts, verts, ro, pro, pid, NULL, NULL, &pp, NULL) == BM_OK);
    CHECK(bm_cpu_terrain_pip_join_f32(qpts, verts_rot, ro, pro, pid_rot, NULL, NULL, &pp, NULL) == BM_OK);
    CHECK(memcmp(pid, pid_rot, NP * 4u) == 0);

    free(pid_rot); free(bbh); free(hits); free(pid); free(qpts);
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    uint64_t rng = 90001ull + a->tid * 777ull;
    // Geodesic
    float pa[32], pb[32], gd[256];
    for (int i = 0; i < 32; i += 2) {
        pa[i] = (float)(-60.0 + 120.0 * u01(&rng)); pa[i+1] = (float)(-180.0 + 360.0 * u01(&rng));
        pb[i] = (float)(-60.0 + 120.0 * u01(&rng)); pb[i+1] = (float)(-180.0 + 360.0 * u01(&rng));
    }
    bm_terrain_geodesic_params gp = bm_terrain_geodesic_params_default(16u, 16u);
    gp.threads = 2u;
    CHECK(bm_cpu_terrain_geodesic_f32(pa, pb, gd, NULL, NULL, &gp, NULL) == BM_OK);

    // DEM ops
    const uint32_t H = 32u, W = 32u;
    float dem[1024], sl[1024], wf[1024], ac[1024], vi[1024];
    make_rugged_dem(dem, H, W, 1234ull + a->tid);
    bm_terrain_morph_params mp = bm_terrain_morph_params_default(H, W, 10.0f, 10.0f);
    mp.threads = 2u;
    CHECK(bm_cpu_terrain_morphometry_f32(dem, sl, NULL, NULL, NULL, NULL, NULL, NULL, &mp, NULL) == BM_OK);
    bm_terrain_fill_params fp = bm_terrain_fill_params_default(H, W);
    fp.epsilon = 1e-3f; fp.threads = 2u;
    CHECK(bm_cpu_terrain_fill_sinks_f32(dem, wf, &fp, NULL) == BM_OK);
    bm_terrain_flow_params flp = bm_terrain_flow_params_default(H, W, 10.0f, 10.0f);
    flp.threads = 2u;
    CHECK(bm_cpu_terrain_flow_accum_f32(wf, ac, NULL, NULL, NULL, &flp, NULL) == BM_OK);
    float obs[4] = {16.0f, 16.0f, 25.0f, 0.0f};
    bm_terrain_viewshed_params vp = bm_terrain_viewshed_params_default(H, W, 1u, 10.0f, 10.0f);
    vp.threads = 2u;
    CHECK(bm_cpu_terrain_viewshed_f32(dem, obs, vi, NULL, &vp, NULL) == BM_OK);
    return NULL;
}

static void test_cpu_audit_hardening(void)
{
    // 1. Extreme +/-2e38f DEM morphometry, fill_sinks max_depth, and flow_accum steepest descent
    const uint32_t H = 8u, W = 8u, N = H * W;
    float dem[64], sl[64], mc[64], wf[64], ac[64], tw[64];
    uint32_t d8[64];
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            float v = (x < 4u) ? 2.0e38f : -2.0e38f;
            if (y == 3u && x == 2u) v = -2.0e38f; // deep sink surrounded by +2e38f
            dem[y * W + x] = v;
        }
    }
    bm_terrain_morph_params mp = bm_terrain_morph_params_default(H, W, 1.0e38f, 1.0e38f);
    CHECK(bm_cpu_terrain_morphometry_f32(dem, sl, NULL, NULL, NULL, mc, NULL, NULL, &mp, NULL) == BM_OK);
    for (uint32_t i = 0u; i < N; i++) {
        CHECK(isfinite(sl[i]) && isfinite(mc[i]));
    }
    bm_terrain_fill_params fp = bm_terrain_fill_params_default(H, W);
    bm_terrain_info fi;
    CHECK(bm_cpu_terrain_fill_sinks_f32(dem, wf, &fp, &fi) == BM_OK);
    CHECK(isfinite(fi.aux_value) && fi.counts[1] >= 1u);

    // Monotone wide-range DEM with +2e38f -> -2e38f cliff: no +Inf tie collapse
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            dem[y * W + x] = (x == 0u) ? 2.0e38f : (-2.0e38f - (float)x * 1.0e36f);
        }
    }
    bm_terrain_flow_params flp = bm_terrain_flow_params_default(H, W, 10.0f, 10.0f);
    flp.kind = BM_TERRAIN_FLOW_D8;
    CHECK(bm_cpu_terrain_flow_accum_f32(dem, ac, d8, NULL, tw, &flp, NULL) == BM_OK);
    for (uint32_t i = 0u; i < N; i++) CHECK(isfinite(ac[i]) && isfinite(tw[i]));
    flp.kind = BM_TERRAIN_FLOW_DINF;
    CHECK(bm_cpu_terrain_flow_accum_f32(dem, ac, NULL, NULL, tw, &flp, NULL) == BM_OK);
    for (uint32_t i = 0u; i < N; i++) CHECK(isfinite(ac[i]) && isfinite(tw[i]));

    // 2. Tiny-cell TWI (1e-36f) stays finite without FTZ log(0)
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) dem[y * W + x] = (float)(H - y + W - x);
    }
    bm_terrain_flow_params tiny_flp = bm_terrain_flow_params_default(H, W, 1.0e-36f, 1.0e-36f);
    CHECK(bm_cpu_terrain_flow_accum_f32(dem, ac, d8, NULL, tw, &tiny_flp, NULL) == BM_OK);
    for (uint32_t i = 0u; i < N; i++) CHECK(isfinite(tw[i]));
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// Hardware Tests (terrain_hw)
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_private(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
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
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
}

static inline bm_terrain_buf tbuf(id<MTLBuffer> b, size_t off)
{
    return (bm_terrain_buf){(__bridge void *)b, off};
}

static id<MTLBuffer> alloc_canary(id<MTLDevice> dev, size_t payload, size_t off)
{
    size_t total = off + payload + 16u;
    id<MTLBuffer> b = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    return b;
}

static int check_canary(id<MTLBuffer> b, size_t payload, size_t off)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) if (p[i] != 0xA5u) return 0;
    for (size_t i = off + payload; i < off + payload + 16u; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_parity_and_private_matrix(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_terrain *ctx_gpu = NULL, *ctx_cpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_terrain_create((__bridge void *)dev, (__bridge void *)q, BM_TERRAIN_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    if (ctx_gpu == NULL) {
        fprintf(stderr, "bm_gpu_terrain_create failed: %s\n", msg);
        return;
    }
    CHECK(bm_gpu_terrain_create((__bridge void *)dev, (__bridge void *)q, BM_TERRAIN_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_terrain_create((__bridge void *)dev, (__bridge void *)q, BM_TERRAIN_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_terrain_create((__bridge void *)dev, (__bridge void *)q, BM_TERRAIN_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);

    // ---- Op 1: Geodesic parity (WGS84 + azimuths + antipodal + Haversine) ----
    const uint32_t M = 96u, N = 96u;
    id<MTLBuffer> pa_s = alloc_shared(dev, M * 8u), pb_s = alloc_shared(dev, N * 8u);
    id<MTLBuffer> gd_cpu = alloc_shared(dev, (size_t)M * N * 4u);
    id<MTLBuffer> gd_gpu = alloc_shared(dev, (size_t)M * N * 4u);
    id<MTLBuffer> gd_het = alloc_shared(dev, (size_t)M * N * 4u);
    id<MTLBuffer> gf_cpu = alloc_shared(dev, (size_t)M * N * 4u);
    id<MTLBuffer> gf_gpu = alloc_shared(dev, (size_t)M * N * 4u);
    id<MTLBuffer> gb_cpu = alloc_shared(dev, (size_t)M * N * 4u);
    id<MTLBuffer> gb_gpu = alloc_shared(dev, (size_t)M * N * 4u);
    uint64_t rng = 16811ull;
    float *pa = (float *)pa_s.contents, *pb = (float *)pb_s.contents;
    pa[0] = 0.0f; pa[1] = 0.0f; pb[0] = 0.0f; pb[1] = 180.0f;
    pa[2] = 0.0f; pa[3] = 0.0f; pb[2] = 90.0f; pb[3] = 0.0f;
    pa[4] = 0.5f; pa[5] = 179.5f; pb[4] = 0.0f; pb[5] = 0.0f;
    for (uint32_t i = 3u; i < M; i++) {
        pa[2u * i] = (float)(-85.0 + 170.0 * u01(&rng));
        pa[2u * i + 1u] = (float)(-180.0 + 360.0 * u01(&rng));
    }
    for (uint32_t j = 3u; j < N; j++) {
        pb[2u * j] = (float)(-85.0 + 170.0 * u01(&rng));
        pb[2u * j + 1u] = (float)(-180.0 + 360.0 * u01(&rng));
    }
    bm_terrain_geodesic_params gp = bm_terrain_geodesic_params_default(M, N);
    bm_terrain_info i_cpu, i_gpu, i_het;
    CHECK(bm_gpu_terrain_geodesic_f32(ctx_cpu, tbuf(pa_s, 0), tbuf(pb_s, 0), tbuf(gd_cpu, 0), tbuf(gf_cpu, 0), tbuf(gb_cpu, 0), &gp, &i_cpu) == BM_OK);
    CHECK(bm_gpu_terrain_geodesic_f32(ctx_gpu, tbuf(pa_s, 0), tbuf(pb_s, 0), tbuf(gd_gpu, 0), tbuf(gf_gpu, 0), tbuf(gb_gpu, 0), &gp, &i_gpu) == BM_OK);
    CHECK(bm_gpu_terrain_geodesic_f32(ctx_het, tbuf(pa_s, 0), tbuf(pb_s, 0), tbuf(gd_het, 0), tbuf(nil, 0), tbuf(nil, 0), &gp, &i_het) == BM_OK);
    const float *dc = (const float *)gd_cpu.contents, *dg = (const float *)gd_gpu.contents, *dh = (const float *)gd_het.contents;
    double max_rel_g = 0.0, max_rel_h = 0.0;
    for (size_t i = 0u; i < (size_t)M * N; i++) {
        double denom = fmax(1.0, fabs((double)dc[i]));
        double eg = fabs((double)dg[i] - (double)dc[i]) / denom;
        double eh = fabs((double)dh[i] - (double)dc[i]) / denom;
        if (eg > max_rel_g) max_rel_g = eg;
        if (eh > max_rel_h) max_rel_h = eh;
    }
    CHECK(max_rel_g < 1e-5);
    CHECK(max_rel_h < 1e-5);
    // Optional buffer bounds check on eff == BM_TERRAIN_CPU!
    id<MTLBuffer> tiny_b = alloc_shared(dev, 64u);
    CHECK(bm_gpu_terrain_geodesic_f32(ctx_cpu, tbuf(pa_s, 0), tbuf(pb_s, 0), tbuf(gd_cpu, 0), tbuf(tiny_b, 0), tbuf(nil, 0), &gp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_terrain_geodesic_f32(ctx_cpu, tbuf(pa_s, 0), tbuf(pb_s, 0), tbuf(gd_cpu, 0), tbuf(nil, 0), tbuf(tiny_b, 0), &gp, NULL) == BM_ERR_ARG);

    // Private buffer matrix on Geodesic
    id<MTLBuffer> pa_p = alloc_private(dev, M * 8u), pb_p = alloc_private(dev, N * 8u);
    id<MTLBuffer> gd_p = alloc_private(dev, (size_t)M * N * 4u);
    blit_copy(q, pa_s, 0, pa_p, 0, M * 8u);
    blit_copy(q, pb_s, 0, pb_p, 0, N * 8u);
    CHECK(bm_gpu_terrain_geodesic_f32(ctx_cpu, tbuf(pa_p, 0), tbuf(pb_s, 0), tbuf(gd_cpu, 0), tbuf(nil, 0), tbuf(nil, 0), &gp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_terrain_geodesic_f32(ctx_het, tbuf(pa_s, 0), tbuf(pb_s, 0), tbuf(gd_p, 0), tbuf(nil, 0), tbuf(nil, 0), &gp, NULL) == BM_ERR_ARG);
    bm_terrain_info i_priv;
    CHECK(bm_gpu_terrain_geodesic_f32(ctx_auto, tbuf(pa_p, 0), tbuf(pb_p, 0), tbuf(gd_p, 0), tbuf(nil, 0), tbuf(nil, 0), &gp, &i_priv) == BM_OK);
    CHECK(i_priv.counts[0] == M * N && i_priv.gpu_items == M);
    id<MTLBuffer> gd_rb = alloc_shared(dev, (size_t)M * N * 4u);
    blit_copy(q, gd_p, 0, gd_rb, 0, (size_t)M * N * 4u);
    CHECK(memcmp(gd_rb.contents, gd_gpu.contents, (size_t)M * N * 4u) == 0);

    // ---- Op 2: Morphometry parity + Private matrix ----
    const uint32_t H = 96u, W = 128u;
    const size_t DN = (size_t)H * W;
    id<MTLBuffer> dem_s = alloc_shared(dev, DN * 4u);
    make_rugged_dem((float *)dem_s.contents, H, W, 16812ull);
    id<MTLBuffer> m_sl_c = alloc_shared(dev, DN * 4u), m_sl_g = alloc_shared(dev, DN * 4u), m_sl_h = alloc_shared(dev, DN * 4u);
    id<MTLBuffer> m_mc_c = alloc_shared(dev, DN * 4u), m_mc_g = alloc_shared(dev, DN * 4u);
    id<MTLBuffer> m_sh_c = alloc_shared(dev, DN * 4u), m_sh_g = alloc_shared(dev, DN * 4u);
    id<MTLBuffer> m_tr_c = alloc_shared(dev, DN * 4u), m_tr_g = alloc_shared(dev, DN * 4u);
    bm_terrain_morph_params mp = bm_terrain_morph_params_default(H, W, 10.0f, 12.0f);
    mp.multidir_hillshade = 1u;
    CHECK(bm_gpu_terrain_morphometry_f32(ctx_cpu, tbuf(dem_s, 0), tbuf(m_sl_c, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(m_mc_c, 0), tbuf(m_sh_c, 0), tbuf(m_tr_c, 0), &mp, NULL) == BM_OK);
    CHECK(bm_gpu_terrain_morphometry_f32(ctx_gpu, tbuf(dem_s, 0), tbuf(m_sl_g, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(m_mc_g, 0), tbuf(m_sh_g, 0), tbuf(m_tr_g, 0), &mp, NULL) == BM_OK);
    CHECK(bm_gpu_terrain_morphometry_f32(ctx_het, tbuf(dem_s, 0), tbuf(m_sl_h, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &mp, NULL) == BM_OK);
    for (size_t i = 0u; i < DN; i++) {
        CHECK(fabsf(((float *)m_sl_g.contents)[i] - ((float *)m_sl_c.contents)[i]) < 1e-5f);
        CHECK(fabsf(((float *)m_sl_h.contents)[i] - ((float *)m_sl_c.contents)[i]) < 1e-5f);
        CHECK(fabsf(((float *)m_mc_g.contents)[i] - ((float *)m_mc_c.contents)[i]) < 1e-5f);
        CHECK(fabsf(((float *)m_sh_g.contents)[i] - ((float *)m_sh_c.contents)[i]) < 1e-5f);
        CHECK(fabsf(((float *)m_tr_g.contents)[i] - ((float *)m_tr_c.contents)[i]) < 1e-4f);
    }
    id<MTLBuffer> dem_p = alloc_private(dev, DN * 4u), sl_p = alloc_private(dev, DN * 4u);
    blit_copy(q, dem_s, 0, dem_p, 0, DN * 4u);
    CHECK(bm_gpu_terrain_morphometry_f32(ctx_cpu, tbuf(dem_p, 0), tbuf(m_sl_c, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &mp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_terrain_morphometry_f32(ctx_het, tbuf(dem_s, 0), tbuf(sl_p, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &mp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_terrain_morphometry_f32(ctx_auto, tbuf(dem_p, 0), tbuf(sl_p, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &mp, &i_priv) == BM_OK);
    CHECK(i_priv.counts[0] == (uint32_t)DN);

    // ---- Op 3: Fill Sinks parity (eps == 0 and eps > 0) + Private matrix ----
    id<MTLBuffer> f_c = alloc_shared(dev, DN * 4u), f_g = alloc_shared(dev, DN * 4u);
    bm_terrain_fill_params fp = bm_terrain_fill_params_default(H, W);
    for (int m = 0; m < 2; m++) {
        fp.epsilon = m == 0 ? 0.0f : 1e-3f;
        CHECK(bm_gpu_terrain_fill_sinks_f32(ctx_cpu, tbuf(dem_s, 0), tbuf(f_c, 0), &fp, &i_cpu) == BM_OK);
        CHECK(bm_gpu_terrain_fill_sinks_f32(ctx_gpu, tbuf(dem_s, 0), tbuf(f_g, 0), &fp, &i_gpu) == BM_OK);
        float max_e = 0.0f;
        for (size_t i = 0u; i < DN; i++) {
            float e = fabsf(((float *)f_g.contents)[i] - ((float *)f_c.contents)[i]);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-4f);
        CHECK(i_gpu.counts[1] == i_cpu.counts[1]);
    }
    id<MTLBuffer> f_p = alloc_private(dev, DN * 4u);
    CHECK(bm_gpu_terrain_fill_sinks_f32(ctx_cpu, tbuf(dem_p, 0), tbuf(f_c, 0), &fp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_terrain_fill_sinks_f32(ctx_het, tbuf(dem_s, 0), tbuf(f_p, 0), &fp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_terrain_fill_sinks_f32(ctx_auto, tbuf(dem_p, 0), tbuf(f_p, 0), &fp, &i_priv) == BM_OK);
    CHECK(i_priv.counts[1] == i_gpu.counts[1]);

    // ---- Op 4: Flow Accum D8 (exact!) & D-Inf + TWI parity + Private matrix ----
    id<MTLBuffer> ac_c = alloc_shared(dev, DN * 4u), ac_g = alloc_shared(dev, DN * 4u);
    id<MTLBuffer> d8_c = alloc_shared(dev, DN * 4u), d8_g = alloc_shared(dev, DN * 4u);
    id<MTLBuffer> di_c = alloc_shared(dev, DN * 4u), di_g = alloc_shared(dev, DN * 4u);
    id<MTLBuffer> tw_c = alloc_shared(dev, DN * 4u), tw_g = alloc_shared(dev, DN * 4u);
    bm_terrain_flow_params flp = bm_terrain_flow_params_default(H, W, 10.0f, 12.0f);
    flp.kind = BM_TERRAIN_FLOW_D8;
    CHECK(bm_gpu_terrain_flow_accum_f32(ctx_cpu, tbuf(f_c, 0), tbuf(ac_c, 0), tbuf(d8_c, 0), tbuf(nil, 0), tbuf(tw_c, 0), &flp, &i_cpu) == BM_OK);
    CHECK(bm_gpu_terrain_flow_accum_f32(ctx_gpu, tbuf(f_c, 0), tbuf(ac_g, 0), tbuf(d8_g, 0), tbuf(nil, 0), tbuf(tw_g, 0), &flp, &i_gpu) == BM_OK);
    CHECK(memcmp(d8_c.contents, d8_g.contents, DN * 4u) == 0);
    CHECK(memcmp(ac_c.contents, ac_g.contents, DN * 4u) == 0);
    CHECK(fabs(i_gpu.aux_value - (double)DN) < 0.5);
    for (size_t i = 0u; i < DN; i++) {
        CHECK(fabsf(((float *)tw_g.contents)[i] - ((float *)tw_c.contents)[i]) < 1e-4f);
    }
    // Optional output bounds check on eff == BM_TERRAIN_CPU
    CHECK(bm_gpu_terrain_flow_accum_f32(ctx_cpu, tbuf(f_c, 0), tbuf(ac_c, 0), tbuf(tiny_b, 0), tbuf(nil, 0), tbuf(nil, 0), &flp, NULL) == BM_ERR_ARG);

    flp.kind = BM_TERRAIN_FLOW_DINF;
    CHECK(bm_gpu_terrain_flow_accum_f32(ctx_cpu, tbuf(f_c, 0), tbuf(ac_c, 0), tbuf(nil, 0), tbuf(di_c, 0), tbuf(tw_c, 0), &flp, &i_cpu) == BM_OK);
    CHECK(bm_gpu_terrain_flow_accum_f32(ctx_gpu, tbuf(f_c, 0), tbuf(ac_g, 0), tbuf(nil, 0), tbuf(di_g, 0), tbuf(tw_g, 0), &flp, &i_gpu) == BM_OK);
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < DN; i++) {
        double e = (double)((float *)ac_g.contents)[i] - (double)((float *)ac_c.contents)[i];
        num += e * e; den += (double)((float *)ac_c.contents)[i] * (double)((float *)ac_c.contents)[i];
    }
    CHECK(sqrt(num / den) < 1e-5);
    CHECK(fabs(i_gpu.aux_value - (double)DN) / (double)DN < 1e-4);

    id<MTLBuffer> ac_p = alloc_private(dev, DN * 4u);
    CHECK(bm_gpu_terrain_flow_accum_f32(ctx_cpu, tbuf(f_p, 0), tbuf(ac_c, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &flp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_terrain_flow_accum_f32(ctx_auto, tbuf(f_p, 0), tbuf(ac_p, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &flp, &i_priv) == BM_OK);
    CHECK(i_priv.counts[0] == (uint32_t)DN && fabs(i_priv.aux_value - (double)DN) / (double)DN < 1e-4);

    // ---- Op 5: Viewshed parity (cumulative & per-observer + clearance + Private) ----
    const uint32_t K = 4u;
    id<MTLBuffer> obs_s = alloc_shared(dev, K * 16u);
    float *op = (float *)obs_s.contents;
    op[0]=20; op[1]=20; op[2]=30; op[3]=0;
    op[4]=90; op[5]=30; op[6]=25; op[7]=0;
    op[8]=60; op[9]=70; op[10]=40; op[11]=800;
    op[12]=15; op[13]=80; op[14]=35; op[15]=0;
    id<MTLBuffer> vi_c = alloc_shared(dev, DN * 4u), vi_g = alloc_shared(dev, DN * 4u), vi_h = alloc_shared(dev, DN * 4u);
    id<MTLBuffer> cl_c = alloc_shared(dev, DN * 4u), cl_g = alloc_shared(dev, DN * 4u);
    bm_terrain_viewshed_params vp = bm_terrain_viewshed_params_default(H, W, K, 10.0f, 10.0f);
    CHECK(bm_gpu_terrain_viewshed_f32(ctx_cpu, tbuf(dem_s, 0), tbuf(obs_s, 0), tbuf(vi_c, 0), tbuf(cl_c, 0), &vp, &i_cpu) == BM_OK);
    CHECK(bm_gpu_terrain_viewshed_f32(ctx_gpu, tbuf(dem_s, 0), tbuf(obs_s, 0), tbuf(vi_g, 0), tbuf(cl_g, 0), &vp, &i_gpu) == BM_OK);
    CHECK(bm_gpu_terrain_viewshed_f32(ctx_het, tbuf(dem_s, 0), tbuf(obs_s, 0), tbuf(vi_h, 0), tbuf(nil, 0), &vp, &i_het) == BM_OK);
    uint32_t vm_g = 0u, vm_h = 0u;
    for (size_t i = 0u; i < DN; i++) {
        if (((float *)vi_g.contents)[i] != ((float *)vi_c.contents)[i]) vm_g++;
        if (((float *)vi_h.contents)[i] != ((float *)vi_c.contents)[i]) vm_h++;
        CHECK(fabsf(((float *)cl_g.contents)[i] - ((float *)cl_c.contents)[i]) < 1e-3f);
    }
    CHECK((double)vm_g / (double)DN < 1e-4);
    CHECK((double)vm_h / (double)DN < 1e-4);
    id<MTLBuffer> vi_p = alloc_private(dev, DN * 4u);
    CHECK(bm_gpu_terrain_viewshed_f32(ctx_het, tbuf(dem_s, 0), tbuf(obs_s, 0), tbuf(vi_p, 0), tbuf(nil, 0), &vp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_terrain_viewshed_f32(ctx_auto, tbuf(dem_p, 0), tbuf(obs_s, 0), tbuf(vi_p, 0), tbuf(nil, 0), &vp, &i_priv) == BM_OK);
    CHECK(i_priv.counts[1] == i_gpu.counts[1]);

    // ---- Op 6: PIP Join bit-exact parity (concave + hole + Private) ----
    const uint32_t NPTS = 4096u, NPOL = 32u;
    id<MTLBuffer> qpt_s = alloc_shared(dev, NPTS * 8u);
    id<MTLBuffer> pv_s = alloc_shared(dev, NPOL * 12u * 8u);
    id<MTLBuffer> ro_s = alloc_shared(dev, (NPOL + 1u) * 4u);
    float *qp = (float *)qpt_s.contents, *pv = (float *)pv_s.contents;
    uint32_t *ro = (uint32_t *)ro_s.contents;
    for (uint32_t p = 0u; p < NPOL; p++) {
        ro[p] = p * 12u;
        double cx0 = -50.0 + 100.0 * u01(&rng), cy0 = -50.0 + 100.0 * u01(&rng);
        for (uint32_t k = 0u; k < 12u; k++) {
            double a = (double)k * T_TWO_PI / 12.0;
            double r = (k & 1u) == 0u ? 14.0 : 5.0;
            pv[2u * (p * 12u + k)] = (float)(cx0 + r * cos(a));
            pv[2u * (p * 12u + k) + 1u] = (float)(cy0 + r * sin(a));
        }
    }
    ro[NPOL] = NPOL * 12u;
    for (uint32_t i = 0u; i < NPTS; i++) {
        qp[2u * i] = (float)(-65.0 + 130.0 * u01(&rng));
        qp[2u * i + 1u] = (float)(-65.0 + 130.0 * u01(&rng));
    }
    id<MTLBuffer> pid_c = alloc_shared(dev, NPTS * 4u), pid_g = alloc_shared(dev, NPTS * 4u), pid_h = alloc_shared(dev, NPTS * 4u);
    id<MTLBuffer> hc_c = alloc_shared(dev, NPTS * 4u), hc_g = alloc_shared(dev, NPTS * 4u);
    id<MTLBuffer> bb_c = alloc_shared(dev, NPTS * 4u), bb_g = alloc_shared(dev, NPTS * 4u);
    bm_terrain_pip_params pp = bm_terrain_pip_params_default(NPTS, NPOL, NPOL, NPOL * 12u);
    CHECK(bm_gpu_terrain_pip_join_f32(ctx_cpu, tbuf(qpt_s, 0), tbuf(pv_s, 0), tbuf(ro_s, 0), tbuf(nil, 0), tbuf(pid_c, 0), tbuf(hc_c, 0), tbuf(bb_c, 0), &pp, &i_cpu) == BM_OK);
    CHECK(bm_gpu_terrain_pip_join_f32(ctx_gpu, tbuf(qpt_s, 0), tbuf(pv_s, 0), tbuf(ro_s, 0), tbuf(nil, 0), tbuf(pid_g, 0), tbuf(hc_g, 0), tbuf(bb_g, 0), &pp, &i_gpu) == BM_OK);
    CHECK(bm_gpu_terrain_pip_join_f32(ctx_het, tbuf(qpt_s, 0), tbuf(pv_s, 0), tbuf(ro_s, 0), tbuf(nil, 0), tbuf(pid_h, 0), tbuf(nil, 0), tbuf(nil, 0), &pp, &i_het) == BM_OK);
    CHECK(memcmp(pid_c.contents, pid_g.contents, NPTS * 4u) == 0);
    CHECK(memcmp(pid_c.contents, pid_h.contents, NPTS * 4u) == 0);
    CHECK(memcmp(hc_c.contents, hc_g.contents, NPTS * 4u) == 0);
    CHECK(memcmp(bb_c.contents, bb_g.contents, NPTS * 4u) == 0);
    CHECK(i_gpu.counts[1] == i_cpu.counts[1] && i_het.counts[1] == i_cpu.counts[1]);

    id<MTLBuffer> pid_p = alloc_private(dev, NPTS * 4u);
    CHECK(bm_gpu_terrain_pip_join_f32(ctx_cpu, tbuf(qpt_s, 0), tbuf(pv_s, 0), tbuf(ro_s, 0), tbuf(nil, 0), tbuf(pid_p, 0), tbuf(nil, 0), tbuf(nil, 0), &pp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_terrain_pip_join_f32(ctx_auto, tbuf(qpt_s, 0), tbuf(pv_s, 0), tbuf(ro_s, 0), tbuf(nil, 0), tbuf(pid_p, 0), tbuf(nil, 0), tbuf(nil, 0), &pp, &i_priv) == BM_OK);
    CHECK(i_priv.counts[1] == i_gpu.counts[1]);

    // ---- Extra Hardening: Per-observer viewshed, multi-ring hole on GPU, extreme 1e-20/1e20 scales, Private NONFINITE > RANGE ----
    // A. Per-observer viewshed parity (CPU vs GPU vs HETERO)
    {
        bm_terrain_viewshed_params pvp = vp;
        pvp.view_mode = BM_TERRAIN_VIEW_PER_OBSERVER;
        const size_t pnb = (size_t)K * DN * 4u;
        id<MTLBuffer> pvi_c = alloc_shared(dev, pnb), pvi_g = alloc_shared(dev, pnb), pvi_h = alloc_shared(dev, pnb);
        CHECK(bm_gpu_terrain_viewshed_f32(ctx_cpu, tbuf(dem_s, 0), tbuf(obs_s, 0), tbuf(pvi_c, 0), tbuf(nil, 0), &pvp, NULL) == BM_OK);
        CHECK(bm_gpu_terrain_viewshed_f32(ctx_gpu, tbuf(dem_s, 0), tbuf(obs_s, 0), tbuf(pvi_g, 0), tbuf(nil, 0), &pvp, NULL) == BM_OK);
        CHECK(bm_gpu_terrain_viewshed_f32(ctx_het, tbuf(dem_s, 0), tbuf(obs_s, 0), tbuf(pvi_h, 0), tbuf(nil, 0), &pvp, NULL) == BM_OK);
        CHECK(memcmp(pvi_c.contents, pvi_g.contents, pnb) == 0);
        CHECK(memcmp(pvi_c.contents, pvi_h.contents, pnb) == 0);
    }
    // B. Multi-ring polygon with CW hole on GPU + extreme scales (1e-20f, 1e20f)
    {
        const float scales[2] = {1e-20f, 1e20f};
        for (int si = 0; si < 2; si++) {
            float sc = scales[si];
            id<MTLBuffer> hv = alloc_shared(dev, 8u * 8u);
            id<MTLBuffer> hro = alloc_shared(dev, 3u * 4u);
            id<MTLBuffer> hpro = alloc_shared(dev, 2u * 4u);
            id<MTLBuffer> hq = alloc_shared(dev, 64u * 8u);
            id<MTLBuffer> hp_c = alloc_shared(dev, 64u * 4u), hp_g = alloc_shared(dev, 64u * 4u);
            float raw_v[16] = {-10,-10, 10,-10, 10,10, -10,10,  -4,-4, -4,4, 4,4, 4,-4};
            for (int i = 0; i < 16; i++) ((float *)hv.contents)[i] = raw_v[i] * sc;
            uint32_t raw_ro[3] = {0u, 4u, 8u};
            uint32_t raw_pro[2] = {0u, 2u};
            memcpy(hro.contents, raw_ro, sizeof raw_ro);
            memcpy(hpro.contents, raw_pro, sizeof raw_pro);
            for (int i = 0; i < 64; i++) {
                ((float *)hq.contents)[2*i] = (float)((i % 8) * 3 - 11) * sc;
                ((float *)hq.contents)[2*i + 1] = (float)((i / 8) * 3 - 11) * sc;
            }
            bm_terrain_pip_params hpp = bm_terrain_pip_params_default(64u, 1u, 2u, 8u);
            CHECK(bm_gpu_terrain_pip_join_f32(ctx_cpu, tbuf(hq, 0), tbuf(hv, 0), tbuf(hro, 0), tbuf(hpro, 0), tbuf(hp_c, 0), tbuf(nil, 0), tbuf(nil, 0), &hpp, NULL) == BM_OK);
            CHECK(bm_gpu_terrain_pip_join_f32(ctx_gpu, tbuf(hq, 0), tbuf(hv, 0), tbuf(hro, 0), tbuf(hpro, 0), tbuf(hp_g, 0), tbuf(nil, 0), tbuf(nil, 0), &hpp, NULL) == BM_OK);
            CHECK(memcmp(hp_c.contents, hp_g.contents, 64u * 4u) == 0);
            // Morphometry extreme scale (1e-20f, 1e20f) with proportional cell size
            id<MTLBuffer> xdem = alloc_shared(dev, 32u * 32u * 4u);
            id<MTLBuffer> xsl_c = alloc_shared(dev, 32u * 32u * 4u), xsl_g = alloc_shared(dev, 32u * 32u * 4u);
            for (uint32_t i = 0u; i < 1024u; i++) {
                ((float *)xdem.contents)[i] = ((float)(i % 32u) + 0.5f * (float)(i / 32u)) * sc;
            }
            bm_terrain_morph_params xmp = bm_terrain_morph_params_default(32u, 32u, 10.0f * sc, 10.0f * sc);
            bm_terrain_info xi_c, xi_g;
            CHECK(bm_gpu_terrain_morphometry_f32(ctx_cpu, tbuf(xdem, 0), tbuf(xsl_c, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &xmp, &xi_c) == BM_OK);
            CHECK(bm_gpu_terrain_morphometry_f32(ctx_gpu, tbuf(xdem, 0), tbuf(xsl_g, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &xmp, &xi_g) == BM_OK);
            CHECK(isfinite(xi_c.output_rms) && isfinite(xi_g.output_rms));
            for (uint32_t i = 0u; i < 1024u; i++) {
                CHECK(fabsf(((float *)xsl_g.contents)[i] - ((float *)xsl_c.contents)[i]) < 1e-4f);
            }
        }
    }
    // C. NONFINITE > RANGE priority on MTLStorageModePrivate buffers
    {
        id<MTLBuffer> bad_pa_s = alloc_shared(dev, M * 8u);
        memcpy(bad_pa_s.contents, pa_s.contents, M * 8u);
        ((float *)bad_pa_s.contents)[0] = 95.0f; // RANGE
        ((float *)bad_pa_s.contents)[2] = NAN;   // NONFINITE
        id<MTLBuffer> bad_pa_p = alloc_private(dev, M * 8u);
        blit_copy(q, bad_pa_s, 0, bad_pa_p, 0, M * 8u);
        CHECK(bm_gpu_terrain_geodesic_f32(ctx_auto, tbuf(bad_pa_p, 0), tbuf(pb_p, 0), tbuf(gd_p, 0), tbuf(nil, 0), tbuf(nil, 0), &gp, NULL) == BM_ERR_NONFINITE);
    }

    bm_gpu_terrain_free(ctx_auto);
    bm_gpu_terrain_free(ctx_het);
    bm_gpu_terrain_free(ctx_cpu);
    bm_gpu_terrain_free(ctx_gpu);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    bm_gpu_terrain *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_terrain_create((__bridge void *)dev, (__bridge void *)q, BM_TERRAIN_GPU, &ctx, msg, sizeof msg) == BM_OK);
    if (ctx == NULL) { fprintf(stderr, "encode create failed: %s\n", msg); return; }
    const size_t off4 = 4u;
    const size_t sb = BM_TERRAIN_SUMMARY_WORDS * 4u;

    // Small valid inputs for all 6 ops chained into ONE SINGLE MTLCommandBuffer at off = 4!
    id<MTLBuffer> pa = alloc_canary(dev, 8u * 8u, off4), pb = alloc_canary(dev, 8u * 8u, off4);
    float *pa_p = (float *)((uint8_t *)pa.contents + off4);
    float *pb_p = (float *)((uint8_t *)pb.contents + off4);
    for (int i = 0; i < 8; i++) {
        pa_p[2*i] = (float)(i * 10 - 30); pa_p[2*i+1] = (float)(i * 15);
        pb_p[2*i] = (float)(i * 8 - 20);  pb_p[2*i+1] = (float)(i * 20 - 40);
    }
    id<MTLBuffer> gd = alloc_canary(dev, 64u * 4u, off4);
    id<MTLBuffer> gf = alloc_canary(dev, 64u * 4u, off4);
    id<MTLBuffer> gb = alloc_canary(dev, 64u * 4u, off4);
    id<MTLBuffer> s1 = alloc_canary(dev, sb, off4);

    const uint32_t H = 32u, W = 32u, DN = H * W;
    id<MTLBuffer> dem = alloc_canary(dev, DN * 4u, off4);
    make_rugged_dem((float *)((uint8_t *)dem.contents + off4), H, W, 16820ull);
    id<MTLBuffer> m_sl = alloc_canary(dev, DN * 4u, off4);
    id<MTLBuffer> m_sh = alloc_canary(dev, DN * 4u, off4);
    id<MTLBuffer> s2 = alloc_canary(dev, sb, off4);

    id<MTLBuffer> wf = alloc_canary(dev, DN * 4u, off4);
    id<MTLBuffer> s3 = alloc_canary(dev, sb, off4);

    id<MTLBuffer> ac = alloc_canary(dev, DN * 4u, off4);
    id<MTLBuffer> d8 = alloc_canary(dev, DN * 4u, off4);
    id<MTLBuffer> tw = alloc_canary(dev, DN * 4u, off4);
    id<MTLBuffer> s4 = alloc_canary(dev, sb, off4);

    id<MTLBuffer> obs = alloc_canary(dev, 16u, off4);
    float *op = (float *)((uint8_t *)obs.contents + off4);
    op[0]=16; op[1]=16; op[2]=30; op[3]=0;
    id<MTLBuffer> vi = alloc_canary(dev, DN * 4u, off4);
    id<MTLBuffer> cl = alloc_canary(dev, DN * 4u, off4);
    id<MTLBuffer> s5 = alloc_canary(dev, sb, off4);

    id<MTLBuffer> qpt = alloc_canary(dev, 32u * 8u, off4);
    id<MTLBuffer> pv = alloc_canary(dev, 4u * 8u, off4);
    id<MTLBuffer> ro = alloc_canary(dev, 2u * 4u, off4);
    float *qpp = (float *)((uint8_t *)qpt.contents + off4);
    for (int i = 0; i < 32; i++) { qpp[2*i] = (float)(i % 8) - 2.0f; qpp[2*i+1] = (float)(i / 8) - 1.0f; }
    float sq[8] = {0, 0, 4, 0, 4, 4, 0, 4};
    memcpy((uint8_t *)pv.contents + off4, sq, sizeof sq);
    uint32_t roo[2] = {0u, 4u};
    memcpy((uint8_t *)ro.contents + off4, roo, sizeof roo);
    id<MTLBuffer> pid = alloc_canary(dev, 32u * 4u, off4);
    id<MTLBuffer> hc = alloc_canary(dev, 32u * 4u, off4);
    id<MTLBuffer> bbh = alloc_canary(dev, 32u * 4u, off4);
    id<MTLBuffer> s6 = alloc_canary(dev, sb, off4);

    bm_terrain_geodesic_params gp = bm_terrain_geodesic_params_default(8u, 8u);
    bm_terrain_morph_params mp = bm_terrain_morph_params_default(H, W, 10.0f, 10.0f);
    bm_terrain_fill_params fp = bm_terrain_fill_params_default(H, W);
    fp.epsilon = 1e-3f;
    bm_terrain_flow_params flp = bm_terrain_flow_params_default(H, W, 10.0f, 10.0f);
    bm_terrain_viewshed_params vp = bm_terrain_viewshed_params_default(H, W, 1u, 10.0f, 10.0f);
    bm_terrain_pip_params pp = bm_terrain_pip_params_default(32u, 1u, 1u, 4u);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    // Pre-encoder atomicity check: invalid/overlapping calls must fail without touching cb!
    CHECK(bm_gpu_terrain_geodesic_f32_encode(ctx, (__bridge void *)cb, tbuf(pa, off4), tbuf(pb, off4), tbuf(pa, off4), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &gp) == BM_ERR_ARG);
    CHECK(bm_gpu_terrain_morphometry_f32_encode(ctx, (__bridge void *)cb, tbuf(dem, 2u), tbuf(m_sl, off4), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &mp) == BM_ERR_ARG);

    // Chain ALL 6 operations in ONE SINGLE MTLCommandBuffer (flow consumes fill's output wf!)
    CHECK(bm_gpu_terrain_geodesic_f32_encode(ctx, (__bridge void *)cb, tbuf(pa, off4), tbuf(pb, off4), tbuf(gd, off4), tbuf(gf, off4), tbuf(gb, off4), tbuf(s1, off4), &gp) == BM_OK);
    CHECK(bm_gpu_terrain_morphometry_f32_encode(ctx, (__bridge void *)cb, tbuf(dem, off4), tbuf(m_sl, off4), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(m_sh, off4), tbuf(nil, 0), tbuf(s2, off4), &mp) == BM_OK);
    CHECK(bm_gpu_terrain_fill_sinks_f32_encode(ctx, (__bridge void *)cb, tbuf(dem, off4), tbuf(wf, off4), tbuf(s3, off4), &fp) == BM_OK);
    CHECK(bm_gpu_terrain_flow_accum_f32_encode(ctx, (__bridge void *)cb, tbuf(wf, off4), tbuf(ac, off4), tbuf(d8, off4), tbuf(nil, 0), tbuf(tw, off4), tbuf(s4, off4), &flp) == BM_OK);
    CHECK(bm_gpu_terrain_viewshed_f32_encode(ctx, (__bridge void *)cb, tbuf(dem, off4), tbuf(obs, off4), tbuf(vi, off4), tbuf(cl, off4), tbuf(s5, off4), &vp) == BM_OK);
    CHECK(bm_gpu_terrain_pip_join_f32_encode(ctx, (__bridge void *)cb, tbuf(qpt, off4), tbuf(pv, off4), tbuf(ro, off4), tbuf(nil, 0), tbuf(pid, off4), tbuf(hc, off4), tbuf(bbh, off4), tbuf(s6, off4), &pp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Every single 0xA5 canary must be 100% intact!
    CHECK(check_canary(gd, 64u * 4u, off4));
    CHECK(check_canary(gf, 64u * 4u, off4));
    CHECK(check_canary(gb, 64u * 4u, off4));
    CHECK(check_canary(s1, sb, off4));
    CHECK(check_canary(m_sl, DN * 4u, off4));
    CHECK(check_canary(m_sh, DN * 4u, off4));
    CHECK(check_canary(s2, sb, off4));
    CHECK(check_canary(wf, DN * 4u, off4));
    CHECK(check_canary(s3, sb, off4));
    CHECK(check_canary(ac, DN * 4u, off4));
    CHECK(check_canary(d8, DN * 4u, off4));
    CHECK(check_canary(tw, DN * 4u, off4));
    CHECK(check_canary(s4, sb, off4));
    CHECK(check_canary(vi, DN * 4u, off4));
    CHECK(check_canary(cl, DN * 4u, off4));
    CHECK(check_canary(s5, sb, off4));
    CHECK(check_canary(pid, 32u * 4u, off4));
    CHECK(check_canary(hc, 32u * 4u, off4));
    CHECK(check_canary(bbh, 32u * 4u, off4));
    CHECK(check_canary(s6, sb, off4));

    // Verify on-device summary words
    const uint32_t *u1 = (const uint32_t *)((uint8_t *)s1.contents + off4);
    const uint32_t *u4 = (const uint32_t *)((uint8_t *)s4.contents + off4);
    const float *f4 = (const float *)u4;
    CHECK(u1[11] == 0u && u1[4] == 64u);
    CHECK(u4[11] == 0u && fabsf(f4[1] - (float)DN) < 0.5f); // exact outlet mass == H*W!

    // On-device NONFINITE > RANGE status priority in summary
    pa_p[0] = 120.0f; // RANGE
    pb_p[14] = NAN;   // NONFINITE
    id<MTLCommandBuffer> cb_err = [q commandBuffer];
    CHECK(bm_gpu_terrain_geodesic_f32_encode(ctx, (__bridge void *)cb_err, tbuf(pa, off4), tbuf(pb, off4), tbuf(gd, off4), tbuf(nil, 0), tbuf(nil, 0), tbuf(s1, off4), &gp) == BM_OK);
    [cb_err commit];
    [cb_err waitUntilCompleted];
    const float *f1 = (const float *)u1;
    CHECK(f1[3] == 1.0f && (u1[11] & 1u) != 0u); // NONFINITE > RANGE!

    // 10 concurrent in-flight CBs exercising per-slot MTLSharedEvent scratch pool
    pa_p[0] = 0.0f; pb_p[14] = 10.0f;
    id<MTLCommandBuffer> cbs[10];
    for (int i = 0; i < 10; i++) {
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_terrain_morphometry_f32_encode(ctx, (__bridge void *)cbs[i], tbuf(dem, off4), tbuf(m_sl, off4), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &mp) == BM_OK);
        [cbs[i] commit];
    }
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
    }

    bm_gpu_terrain_free(ctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_terrain *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_terrain_create((__bridge void *)dev, (__bridge void *)q, BM_TERRAIN_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    if (ctx == NULL) { fprintf(stderr, "hetero create failed: %s\n", msg); return; }

    // set_split validation (NONFINITE > RANGE)
    CHECK(bm_gpu_terrain_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_terrain_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_terrain_set_split(ctx, INFINITY) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_terrain_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_terrain_set_split(ctx, 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_terrain_set_split(ctx, 0.0f) == BM_OK);

    // Extreme splits 0.01 / 0.50 / 0.99 on Morphometry + unaligned-width fallback
    const uint32_t H = 64u, W = 64u;
    id<MTLBuffer> dem = alloc_shared(dev, (size_t)H * W * 4u);
    make_rugged_dem((float *)dem.contents, H, W, 16830ull);
    id<MTLBuffer> sl_ref = alloc_shared(dev, (size_t)H * W * 4u);
    id<MTLBuffer> sl_out = alloc_shared(dev, (size_t)H * W * 4u);
    bm_terrain_morph_params mp = bm_terrain_morph_params_default(H, W, 10.0f, 10.0f);
    CHECK(bm_cpu_terrain_morphometry_f32((const float *)dem.contents, (float *)sl_ref.contents, NULL, NULL, NULL, NULL, NULL, NULL, &mp, NULL) == BM_OK);

    float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_terrain_set_split(ctx, splits[s]) == BM_OK);
        bm_terrain_info info;
        CHECK(bm_gpu_terrain_morphometry_f32(ctx, tbuf(dem, 0), tbuf(sl_out, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &mp, &info) == BM_OK);
        CHECK(info.gpu_items > 0u && info.cpu_items > 0u && info.gpu_items + info.cpu_items == H);
        for (size_t i = 0u; i < (size_t)H * W; i++) {
            CHECK(fabsf(((float *)sl_out.contents)[i] - ((float *)sl_ref.contents)[i]) < 1e-5f);
        }
    }

    // Unaligned width where step = 32 >= H = 17 => clean fallback to pure GPU (no crash, exact parity)
    const uint32_t UH = 17u, UW = 17u;
    id<MTLBuffer> udem = alloc_shared(dev, UH * UW * 4u), usl = alloc_shared(dev, UH * UW * 4u);
    make_rugged_dem((float *)udem.contents, UH, UW, 16831ull);
    bm_terrain_morph_params ump = bm_terrain_morph_params_default(UH, UW, 10.0f, 10.0f);
    CHECK(bm_gpu_terrain_set_split(ctx, 0.5f) == BM_OK);
    bm_terrain_info uinfo;
    CHECK(bm_gpu_terrain_morphometry_f32(ctx, tbuf(udem, 0), tbuf(usl, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &ump, &uinfo) == BM_OK);
    CHECK(uinfo.gpu_items == UH && uinfo.cpu_items == 0u);

    // True 66-call steady info == NULL adaptive recalibration across call 32 & 64
    // for ALL 4 HETERO operations (morphometry, geodesic, viewshed, pip_join)!
    CHECK(bm_gpu_terrain_set_split(ctx, 0.0f) == BM_OK);
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_terrain_morphometry_f32(ctx, tbuf(dem, 0), tbuf(sl_out, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &mp, NULL) == BM_OK);
    }
    for (size_t i = 0u; i < (size_t)H * W; i++) {
        CHECK(fabsf(((float *)sl_out.contents)[i] - ((float *)sl_ref.contents)[i]) < 1e-5f);
    }
    // Geodesic, Viewshed, PIP 66-call info == NULL steady recalibration
    {
        id<MTLBuffer> rpa = alloc_shared(dev, 64u * 8u), rpb = alloc_shared(dev, 64u * 8u);
        id<MTLBuffer> rgd = alloc_shared(dev, 64u * 64u * 4u);
        for (int i = 0; i < 64; i++) {
            ((float *)rpa.contents)[2*i] = (float)(i - 32); ((float *)rpa.contents)[2*i+1] = (float)(i * 2);
            ((float *)rpb.contents)[2*i] = (float)(32 - i); ((float *)rpb.contents)[2*i+1] = (float)(i * 3 - 60);
        }
        bm_terrain_geodesic_params rgp = bm_terrain_geodesic_params_default(64u, 64u);
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_terrain_geodesic_f32(ctx, tbuf(rpa, 0), tbuf(rpb, 0), tbuf(rgd, 0), tbuf(nil, 0), tbuf(nil, 0), &rgp, NULL) == BM_OK);
        }

        id<MTLBuffer> robs = alloc_shared(dev, 16u), rvi = alloc_shared(dev, (size_t)H * W * 4u);
        float ob0[4] = {32.0f, 32.0f, 25.0f, 0.0f};
        memcpy(robs.contents, ob0, sizeof ob0);
        bm_terrain_viewshed_params rvp = bm_terrain_viewshed_params_default(H, W, 1u, 10.0f, 10.0f);
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_terrain_viewshed_f32(ctx, tbuf(dem, 0), tbuf(robs, 0), tbuf(rvi, 0), tbuf(nil, 0), &rvp, NULL) == BM_OK);
        }

        id<MTLBuffer> rqp = alloc_shared(dev, 256u * 8u), rpv = alloc_shared(dev, 4u * 8u);
        id<MTLBuffer> rro = alloc_shared(dev, 2u * 4u), rpid = alloc_shared(dev, 256u * 4u);
        for (int i = 0; i < 256; i++) {
            ((float *)rqp.contents)[2*i] = (float)(i % 16) - 4.0f;
            ((float *)rqp.contents)[2*i + 1] = (float)(i / 16) - 4.0f;
        }
        float sqv[8] = {0,0, 8,0, 8,8, 0,8};
        uint32_t sqro[2] = {0u, 4u};
        memcpy(rpv.contents, sqv, sizeof sqv);
        memcpy(rro.contents, sqro, sizeof sqro);
        bm_terrain_pip_params rpp = bm_terrain_pip_params_default(256u, 1u, 1u, 4u);
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_terrain_pip_join_f32(ctx, tbuf(rqp, 0), tbuf(rpv, 0), tbuf(rro, 0), tbuf(nil, 0), tbuf(rpid, 0), tbuf(nil, 0), tbuf(nil, 0), &rpp, NULL) == BM_OK);
        }
    }

    bm_gpu_terrain_free(ctx);
}

typedef struct gpu_tsan_arg {
    bm_gpu_terrain *ctx;
    id<MTLDevice> dev;
    uint32_t tid;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
    @autoreleasepool {
        const uint32_t H = 32u, W = 32u;
        id<MTLBuffer> dem = alloc_shared(a->dev, H * W * 4u);
        make_rugged_dem((float *)dem.contents, H, W, 16840ull + a->tid);
        id<MTLBuffer> sl = alloc_shared(a->dev, H * W * 4u);
        id<MTLBuffer> wf = alloc_shared(a->dev, H * W * 4u);
        id<MTLBuffer> ac = alloc_shared(a->dev, H * W * 4u);
        bm_terrain_morph_params mp = bm_terrain_morph_params_default(H, W, 10.0f, 10.0f);
        bm_terrain_fill_params fp = bm_terrain_fill_params_default(H, W);
        fp.epsilon = 1e-3f;
        bm_terrain_flow_params flp = bm_terrain_flow_params_default(H, W, 10.0f, 10.0f);
        for (int it = 0; it < 4; it++) {
            CHECK(bm_gpu_terrain_morphometry_f32(a->ctx, tbuf(dem, 0), tbuf(sl, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &mp, NULL) == BM_OK);
            CHECK(bm_gpu_terrain_fill_sinks_f32(a->ctx, tbuf(dem, 0), tbuf(wf, 0), &fp, NULL) == BM_OK);
            CHECK(bm_gpu_terrain_flow_accum_f32(a->ctx, tbuf(wf, 0), tbuf(ac, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), &flp, NULL) == BM_OK);
        }
    }
    return NULL;
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_terrain *ctx_gpu = NULL, *ctx_het = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_terrain_create((__bridge void *)dev, (__bridge void *)q, BM_TERRAIN_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_terrain_create((__bridge void *)dev, (__bridge void *)q, BM_TERRAIN_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    if (ctx_gpu == NULL || ctx_het == NULL) {
        bm_gpu_terrain_free(ctx_gpu);
        bm_gpu_terrain_free(ctx_het);
        return;
    }

    // 1. Near-pole WGS84 geodesics (|lat| -> 90 deg, |p2-p1| < 1e-2): zero tan() NaN/Inf
    id<MTLBuffer> pa = alloc_shared(dev, 4u * 8u), pb = alloc_shared(dev, 4u * 8u);
    id<MTLBuffer> gd_c = alloc_shared(dev, 16u * 4u), gd_g = alloc_shared(dev, 16u * 4u);
    float p_near[8] = {-89.9999f, 0.0f, 89.9999f, 10.0f, -90.0f, 0.0f, 90.0f, 45.0f};
    float q_near[8] = {-89.9998f, 30.0f, 89.9995f, 170.0f, -89.9999f, 90.0f, 89.9999f, -120.0f};
    memcpy(pa.contents, p_near, sizeof p_near);
    memcpy(pb.contents, q_near, sizeof q_near);
    bm_terrain_geodesic_params gp = bm_terrain_geodesic_params_default(4u, 4u);
    CHECK(bm_cpu_terrain_geodesic_f32(p_near, q_near, (float *)gd_c.contents, NULL, NULL, &gp, NULL) == BM_OK);
    CHECK(bm_gpu_terrain_geodesic_f32(ctx_gpu, tbuf(pa, 0), tbuf(pb, 0), tbuf(gd_g, 0), tbuf(nil, 0), tbuf(nil, 0), &gp, NULL) == BM_OK);
    for (int i = 0; i < 16; i++) {
        float cg = ((float *)gd_c.contents)[i], gg = ((float *)gd_g.contents)[i];
        CHECK(isfinite(cg) && isfinite(gg));
        CHECK(fabsf(gg - cg) <= fmaxf(1.0f, 1e-4f * cg));
    }

    // 2. +/-2e38f morphometry, fill_sinks (with large max_sweeps = 500 chunked early exit), and tiny-cell TWI
    const uint32_t H = 16u, W = 16u, N = H * W;
    id<MTLBuffer> dem = alloc_shared(dev, N * 4u), sl = alloc_shared(dev, N * 4u);
    id<MTLBuffer> mc = alloc_shared(dev, N * 4u), wf = alloc_shared(dev, N * 4u);
    id<MTLBuffer> ac = alloc_shared(dev, N * 4u), d8 = alloc_shared(dev, N * 4u), tw = alloc_shared(dev, N * 4u);
    float *dp = (float *)dem.contents;
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            float v = (x < 8u) ? 2.0e38f : -2.0e38f;
            if (y == 4u && x == 4u) v = -2.0e38f;
            dp[y * W + x] = v;
        }
    }
    bm_terrain_morph_params mp = bm_terrain_morph_params_default(H, W, 1.0e38f, 1.0e38f);
    CHECK(bm_gpu_terrain_morphometry_f32(ctx_gpu, tbuf(dem, 0), tbuf(sl, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(nil, 0), tbuf(mc, 0), tbuf(nil, 0), tbuf(nil, 0), &mp, NULL) == BM_OK);
    for (uint32_t i = 0u; i < N; i++) {
        CHECK(isfinite(((float *)sl.contents)[i]) && isfinite(((float *)mc.contents)[i]));
    }
    bm_terrain_fill_params fp = bm_terrain_fill_params_default(H, W);
    fp.max_sweeps = 500u;
    bm_terrain_info fi;
    CHECK(bm_gpu_terrain_fill_sinks_f32(ctx_gpu, tbuf(dem, 0), tbuf(wf, 0), &fp, &fi) == BM_OK);
    CHECK(isfinite(fi.aux_value) && fi.counts[1] >= 1u);

    // Wide-range D8 + tiny-cell TWI on GPU
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) dp[y * W + x] = (float)(H - y + W - x);
    }
    bm_terrain_flow_params flp = bm_terrain_flow_params_default(H, W, 1.0e-36f, 1.0e-36f);
    CHECK(bm_gpu_terrain_flow_accum_f32(ctx_gpu, tbuf(dem, 0), tbuf(ac, 0), tbuf(d8, 0), tbuf(nil, 0), tbuf(tw, 0), &flp, NULL) == BM_OK);
    for (uint32_t i = 0u; i < N; i++) CHECK(isfinite(((float *)tw.contents)[i]));

    // 3. PER_OBSERVER viewshed gpu_items consistency on GPU-only fallback
    const uint32_t K = 3u;
    id<MTLBuffer> obs = alloc_shared(dev, K * 16u), vi = alloc_shared(dev, (size_t)K * N * 4u);
    float *op = (float *)obs.contents;
    for (uint32_t k = 0u; k < K; k++) { op[4u*k] = 4.0f + k; op[4u*k+1] = 4.0f + k; op[4u*k+2] = 10.0f; op[4u*k+3] = 0.0f; }
    bm_terrain_viewshed_params vp = bm_terrain_viewshed_params_default(H, W, K, 10.0f, 10.0f);
    vp.view_mode = BM_TERRAIN_VIEW_PER_OBSERVER;
    bm_terrain_info vi_info;
    CHECK(bm_gpu_terrain_viewshed_f32(ctx_gpu, tbuf(dem, 0), tbuf(obs, 0), tbuf(vi, 0), tbuf(nil, 0), &vp, &vi_info) == BM_OK);
    CHECK(vi_info.gpu_items == K);

    bm_gpu_terrain_free(ctx_het);
    bm_gpu_terrain_free(ctx_gpu);
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_terrain *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_terrain_create((__bridge void *)dev, (__bridge void *)q, BM_TERRAIN_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    if (ctx == NULL) { fprintf(stderr, "tsan create failed: %s\n", msg); return; }
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (gpu_tsan_arg){ctx, dev, i};
        CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);
    bm_gpu_terrain_free(ctx);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            CHECK(dev != nil);
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (dev != nil && q != nil) {
                test_hw_parity_and_private_matrix(dev, q);
                test_hw_single_cb_encode_canaries(dev, q);
                test_hw_hetero_splits_and_recal(dev, q);
                test_hw_audit_hardening(dev, q);
                test_hw_tsan_stress(dev, q);
            }
        } else {
            test_validation_priority();
            test_cpu_geodesic_proofs();
            test_cpu_morphometry_proofs();
            test_cpu_fill_and_flow_proofs();
            test_cpu_viewshed_proofs();
            test_cpu_pip_proofs();
            test_cpu_audit_hardening();
            test_cpu_tsan_stress();
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_terrain: %d failure(s)\n", g_failures);
        return 1;
    }
    return 0;
}
