// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/sph.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SVS_CPU_THREADS 10u
#define SVS_TRIAL_SAMPLES 3
#define SVS_TRIAL_WARM_NS 15000000ull
#define SVS_SPIN_TIMEOUT_NS 60000000000ull
#define SVS_MAX_CANDS 8
#define SVS_MAX_RAM_BYTES (6ull << 30)
#define SVS_PI 3.14159265358979323846264338327950288
#define SVS_VFORCE_CHUNK 256u

typedef enum svs_kind {
    SVS_GPU_BUILD_GRID = 0,
    SVS_HETERO_DENSITY = 1,
    SVS_HETERO_FORCES = 2,
    SVS_GPU_WCSPH = 3,
    SVS_GPU_DFSPH = 4,
    SVS_HETERO_QUERY = 5,
} svs_kind;

typedef enum svs_cand {
    SC_GCD_10C = 0,
    SC_GCD_1T = 1,
    SC_VFORCE_10C = 2,
    SC_VDSP_10C = 3,
    SC_MPSG_L1 = 4,
    SC_MPSG_L0 = 5,
    SC_MPSG_EX_L1 = 6,
    SC_MPSG_EX_L0 = 7,
} svs_cand;

static id<MTLDevice> g_svs_dev;
static id<MTLCommandQueue> g_svs_q;
static id<MTLSharedEvent> g_svs_ev;
static uint64_t g_svs_sig;

static bm_status svs_open_metal(char *message, size_t message_size)
{
    if (g_svs_dev != nil) return BM_OK;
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
    g_svs_dev = dev;
    g_svs_q = q;
    g_svs_ev = ev;
    return BM_OK;
}

static inline int is_mpsg_cand(svs_cand c)
{
    return c >= SC_MPSG_L1 && c <= SC_MPSG_EX_L0;
}

static inline uint64_t svs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double svs_u01(uint64_t *st)
{
    return (double)(svs_sm64(st) >> 11) * 0x1.0p-53;
}

static int svs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double svs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> svs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_svs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status svs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_svs_sig;
    [mcb encodeSignalEvent:g_svs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_svs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > SVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// Exact Bit-Identical Morton & Cell-Coordinate Helpers
// ---------------------------------------------------------------------------

static inline uint32_t svs_split3(uint32_t x)
{
    x &= 0x3FFu;
    x = (x | (x << 16u)) & 0x030000FFu;
    x = (x | (x << 8u)) & 0x0300F00Fu;
    x = (x | (x << 4u)) & 0x030C30C3u;
    x = (x | (x << 2u)) & 0x09249249u;
    return x;
}

static inline uint32_t svs_compact3(uint32_t x)
{
    x &= 0x09249249u;
    x = (x | (x >> 2u)) & 0x030C30C3u;
    x = (x | (x >> 4u)) & 0x0300F00Fu;
    x = (x | (x >> 8u)) & 0x030000FFu;
    x = (x | (x >> 16u)) & 0x000003FFu;
    return x;
}

static inline uint32_t svs_morton3(uint32_t x, uint32_t y, uint32_t z)
{
    return svs_split3(x) | (svs_split3(y) << 1u) | (svs_split3(z) << 2u);
}

static inline uint32_t svs_grid_passes(uint32_t nx, uint32_t ny, uint32_t nz)
{
    uint32_t mx = nx;
    if (ny > mx) mx = ny;
    if (nz > mx) mx = nz;
    if (mx <= 1u) return 1u;
    uint32_t v = mx - 1u, bits = 0u;
    while (v > 0u) {
        bits++;
        v >>= 1u;
    }
    uint32_t p = (bits * 3u + 7u) / 8u;
    return p < 1u ? 1u : p;
}

static inline void svs_cell_coords_f32(float px, float py, float pz, float ox,
                                       float oy, float oz, float inv_cs,
                                       uint32_t nx, uint32_t ny, uint32_t nz,
                                       uint32_t *cx, uint32_t *cy, uint32_t *cz)
{
    float fx = floorf((px - ox) * inv_cs);
    float fy = floorf((py - oy) * inv_cs);
    float fz = floorf((pz - oz) * inv_cs);
    int ix = (int)fx, iy = (int)fy, iz = (int)fz;
    if (ix < 0) ix = 0;
    else if ((uint32_t)ix >= nx) ix = (int)(nx - 1u);
    if (iy < 0) iy = 0;
    else if ((uint32_t)iy >= ny) iy = (int)(ny - 1u);
    if (iz < 0) iz = 0;
    else if ((uint32_t)iz >= nz) iz = (int)(nz - 1u);
    *cx = (uint32_t)ix;
    *cy = (uint32_t)iy;
    *cz = (uint32_t)iz;
}

static inline void svs_cell_coords_f64(double px, double py, double pz,
                                       double ox, double oy, double oz,
                                       double inv_cs, uint32_t nx, uint32_t ny,
                                       uint32_t nz, uint32_t *cx, uint32_t *cy,
                                       uint32_t *cz)
{
    int ix = (int)floor((px - ox) * inv_cs);
    int iy = (int)floor((py - oy) * inv_cs);
    int iz = (int)floor((pz - oz) * inv_cs);
    if (ix < 0) ix = 0;
    else if ((uint32_t)ix >= nx) ix = (int)(nx - 1u);
    if (iy < 0) iy = 0;
    else if ((uint32_t)iy >= ny) iy = (int)(ny - 1u);
    if (iz < 0) iz = 0;
    else if ((uint32_t)iz >= nz) iz = (int)(nz - 1u);
    *cx = (uint32_t)ix;
    *cy = (uint32_t)iy;
    *cz = (uint32_t)iz;
}

// ---------------------------------------------------------------------------
// Realistic 3D Fluid Tank Scene Generator
// ---------------------------------------------------------------------------

static void svs_make_scene(uint32_t n, int shuffle, float *pos_mass, float *vel,
                           bm_sph_grid_desc *grid, bm_sph_bounds *bounds,
                           float *h_out, float *rho0_out, float *cs_out)
{
    const float dx = 0.025f;
    const float h = 2.0f * dx; // 0.05f -> ~30-33 neighbors per interior particle
    const float rho0 = 1000.0f;
    const float mass = rho0 * dx * dx * dx;
    const float cs = 25.0f;

    // Pack N particles into a compact ~cubic fluid block inside a tank with
    // small headroom so dam-break and fluid oscillations stay inside bounds.
    uint32_t side = (uint32_t)ceil(cbrt((double)n));
    if (side < 2u) side = 2u;
    const float block_len = (float)side * dx;
    const float pad = 2.0f * h;
    const float tank_x = block_len + 2.0f * pad;
    const float tank_y = block_len + 2.0f * pad;
    const float tank_z = block_len + 2.0f * pad;

    uint32_t nx = (uint32_t)ceilf(tank_x / h) + 1u;
    uint32_t ny = (uint32_t)ceilf(tank_y / h) + 1u;
    uint32_t nz = (uint32_t)ceilf(tank_z / h) + 1u;
    if (nx < 2u) nx = 2u;
    if (ny < 2u) ny = 2u;
    if (nz < 2u) nz = 2u;

    grid->origin_x = -pad;
    grid->origin_y = -pad;
    grid->origin_z = -pad;
    grid->cell_size = h;
    grid->nx = nx;
    grid->ny = ny;
    grid->nz = nz;

    memset(bounds, 0, sizeof *bounds);
    bounds->min_x = -0.5f * pad;
    bounds->min_y = -0.5f * pad;
    bounds->min_z = -0.5f * pad;
    bounds->max_x = block_len + 0.5f * pad;
    bounds->max_y = block_len + 0.5f * pad;
    bounds->max_z = block_len + 0.5f * pad;
    bounds->restitution = 0.25f;
    bounds->wall_friction = 0.05f;

    *h_out = h;
    *rho0_out = rho0;
    *cs_out = cs;

    // Deterministic parallel fill with gentle jitter & smooth vortex velocity.
    const uint32_t side2 = side * side;
    const double jit = 0.12 * (double)dx;
    dispatch_apply(
        SVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t lo =
                (uint32_t)(((uint64_t)n * tid) / SVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)n * (tid + 1u)) / SVS_CPU_THREADS);
            uint64_t rng = 0x5B4F101Du ^ ((uint64_t)tid * 0x9E3779B97F4A7C15ull) ^
                           ((uint64_t)n * 0xBF58476D1CE4E5B9ull);
            for (uint32_t idx = lo; idx < hi; idx++) {
                // Optional bijective stride permutation so Morton sort actually
                // reorders spatially scrambled inputs.
                uint32_t g = idx;
                if (shuffle) {
                    // Reversible bit-mixed stride mod n using odd step when n
                    // is power-of-two, or affine permutation via simple swap below.
                    g = idx;
                }
                uint32_t iz = g / side2;
                uint32_t rem = g - iz * side2;
                uint32_t iy = rem / side;
                uint32_t ix = rem - iy * side;
                double px = ((double)ix + 0.5) * (double)dx +
                            (2.0 * svs_u01(&rng) - 1.0) * jit;
                double py = ((double)iy + 0.5) * (double)dx +
                            (2.0 * svs_u01(&rng) - 1.0) * jit;
                double pz = ((double)iz + 0.5) * (double)dx +
                            (2.0 * svs_u01(&rng) - 1.0) * jit;
                double mm = (double)mass * (0.95 + 0.10 * svs_u01(&rng));
                pos_mass[4u * idx + 0u] = (float)px;
                pos_mass[4u * idx + 1u] = (float)py;
                pos_mass[4u * idx + 2u] = (float)pz;
                pos_mass[4u * idx + 3u] = (float)mm;
                if (vel != NULL) {
                    double ux = 0.25 * sin(3.0 * py / (double)block_len);
                    double uy = -0.15 * cos(3.0 * px / (double)block_len);
                    double uz = 0.20 * sin(3.0 * pz / (double)block_len);
                    vel[4u * idx + 0u] = (float)ux;
                    vel[4u * idx + 1u] = (float)uy;
                    vel[4u * idx + 2u] = (float)uz;
                    vel[4u * idx + 3u] = 0.0f;
                }
            }
        });

    if (shuffle && n > 1u) {
        uint64_t sr = 0xD1B54A32D192ED03ull ^ (uint64_t)n;
        for (uint32_t i = n - 1u; i > 0u; i--) {
            uint32_t j = (uint32_t)(svs_sm64(&sr) % (uint64_t)(i + 1u));
            for (uint32_t c = 0u; c < 4u; c++) {
                float tp = pos_mass[4u * i + c];
                pos_mass[4u * i + c] = pos_mass[4u * j + c];
                pos_mass[4u * j + c] = tp;
                if (vel != NULL) {
                    float tv = vel[4u * i + c];
                    vel[4u * i + c] = vel[4u * j + c];
                    vel[4u * j + c] = tv;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementations (Outside Timing)
// ---------------------------------------------------------------------------

static inline double ref_wendland_w(double q, double sig3)
{
    double omq = 1.0 - q;
    double omq2 = omq * omq;
    return sig3 * omq2 * omq2 * (4.0 * q + 1.0);
}

static inline double ref_wendland_dw_over_r(double q, double gs)
{
    double omq = 1.0 - q;
    return gs * omq * omq * omq;
}

static inline double ref_akinci_coh(double q, double coh_s)
{
    double omq = 1.0 - q;
    double t = (omq * omq * omq) * (q * q * q);
    if (q <= 0.5) return coh_s * (2.0 * t - 1.0 / 64.0);
    return coh_s * t;
}

static int ref_build_grid_f64(const float *pm_in, const float *vel_in,
                              uint32_t n, const bm_sph_grid_desc *g,
                              uint32_t *keys_sorted_out,
                              uint32_t *cell_ranges_out,
                              uint32_t *orig_sorted_out, double *pm_sorted_out,
                              double *vel_sorted_out)
{
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    const uint32_t ncells = nx * ny * nz;
    const double ox = (double)g->origin_x, oy = (double)g->origin_y,
                 oz = (double)g->origin_z;
    const double inv_cs = 1.0 / (double)g->cell_size;
    uint32_t *k0 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *v0 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *k1 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *v1 = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!k0 || !v0 || !k1 || !v1) {
        free(k0); free(v0); free(k1); free(v1);
        return 0;
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t cx, cy, cz;
        svs_cell_coords_f64((double)pm_in[4u * i], (double)pm_in[4u * i + 1u],
                            (double)pm_in[4u * i + 2u], ox, oy, oz, inv_cs, nx,
                            ny, nz, &cx, &cy, &cz);
        k0[i] = svs_morton3(cx, cy, cz);
        v0[i] = i;
    }
    const uint32_t np = svs_grid_passes(nx, ny, nz);
    uint32_t *ck = k0, *cv = v0, *nk = k1, *nv = v1;
    for (uint32_t pass = 0u; pass < np; pass++) {
        uint32_t cnt[256] = {0};
        uint32_t sh = pass * 8u;
        for (uint32_t i = 0u; i < n; i++) cnt[(ck[i] >> sh) & 0xFFu]++;
        uint32_t sum = 0u;
        for (uint32_t b = 0u; b < 256u; b++) {
            uint32_t c = cnt[b];
            cnt[b] = sum;
            sum += c;
        }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t d = cnt[(ck[i] >> sh) & 0xFFu]++;
            nk[d] = ck[i];
            nv[d] = cv[i];
        }
        uint32_t *tk = ck; ck = nk; nk = tk;
        uint32_t *tv = cv; cv = nv; nv = tv;
    }
    memset(cell_ranges_out, 0, (size_t)ncells * 2u * sizeof(uint32_t));
    for (uint32_t idx = 0u; idx < n; idx++) {
        uint32_t mk = ck[idx], src = cv[idx];
        if (keys_sorted_out) keys_sorted_out[idx] = mk;
        if (orig_sorted_out) orig_sorted_out[idx] = src;
        if (pm_sorted_out) {
            for (uint32_t c = 0u; c < 4u; c++)
                pm_sorted_out[4u * idx + c] = (double)pm_in[4u * src + c];
        }
        if (vel_sorted_out && vel_in) {
            for (uint32_t c = 0u; c < 3u; c++)
                vel_sorted_out[4u * idx + c] = (double)vel_in[4u * src + c];
            vel_sorted_out[4u * idx + 3u] = 0.0;
        }
        if (idx == 0u || ck[idx - 1u] != mk) {
            uint32_t cid = (svs_compact3(mk >> 2u) * ny +
                            svs_compact3(mk >> 1u)) *
                               nx +
                           svs_compact3(mk);
            cell_ranges_out[2u * cid] = idx;
        }
        if (idx + 1u == n || ck[idx + 1u] != mk) {
            uint32_t cid = (svs_compact3(mk >> 2u) * ny +
                            svs_compact3(mk >> 1u)) *
                               nx +
                           svs_compact3(mk);
            cell_ranges_out[2u * cid + 1u] = idx + 1u;
        }
    }
    free(k0); free(v0); free(k1); free(v1);
    return 1;
}

static void ref_density_f64(const float *pm, const uint32_t *cr,
                            const bm_sph_density_params *dp, double *rho_out,
                            double *pres_out)
{
    const uint32_t n = dp->n;
    const uint32_t nx = dp->grid.nx, ny = dp->grid.ny, nz = dp->grid.nz;
    const double ox = (double)dp->grid.origin_x, oy = (double)dp->grid.origin_y,
                 oz = (double)dp->grid.origin_z;
    const double cs_g =
        dp->grid.cell_size > 0.0f ? (double)dp->grid.cell_size : (double)dp->h;
    const double inv_cs = 1.0 / cs_g;
    const double h = (double)dp->h, h2 = h * h, inv_h = 1.0 / h;
    const double sig3 = 21.0 / (2.0 * SVS_PI * h * h * h);
    const double rho0 = (double)dp->rest_density, inv_rho0 = 1.0 / rho0;
    const double gam = dp->gamma > 0.0f ? (double)dp->gamma : 7.0;
    const double B = (rho0 * (double)dp->sound_speed * (double)dp->sound_speed) / gam;
    const int allow_neg = (dp->flags & BM_SPH_FLAG_ALLOW_NEG_PRESSURE) != 0u;

    dispatch_apply(
        SVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t lo =
                (uint32_t)(((uint64_t)n * tid) / SVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)n * (tid + 1u)) / SVS_CPU_THREADS);
            for (uint32_t i = lo; i < hi; i++) {
                double px = (double)pm[4u * i], py = (double)pm[4u * i + 1u],
                       pz = (double)pm[4u * i + 2u];
                uint32_t cx, cy, cz;
                svs_cell_coords_f64(px, py, pz, ox, oy, oz, inv_cs, nx, ny, nz,
                                    &cx, &cy, &cz);
                uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                         x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
                uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                         y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
                uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                         z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
                double acc = 0.0;
                for (uint32_t gz = z0; gz <= z1; gz++) {
                    for (uint32_t gy = y0; gy <= y1; gy++) {
                        uint32_t yb = (gz * ny + gy) * nx;
                        for (uint32_t gx = x0; gx <= x1; gx++) {
                            uint32_t cid = yb + gx;
                            uint32_t beg = cr[2u * cid], end = cr[2u * cid + 1u];
                            for (uint32_t j = beg; j < end; j++) {
                                double dx = px - (double)pm[4u * j];
                                double dy = py - (double)pm[4u * j + 1u];
                                double dz = pz - (double)pm[4u * j + 2u];
                                double r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 < h2) {
                                    double q = sqrt(r2) * inv_h;
                                    acc += (double)pm[4u * j + 3u] *
                                           ref_wendland_w(q, sig3);
                                }
                            }
                        }
                    }
                }
                rho_out[i] = acc;
                if (pres_out) {
                    double ratio = acc * inv_rho0;
                    if (ratio < 0.0) ratio = 0.0;
                    double p = B * (pow(ratio, gam) - 1.0);
                    if (!allow_neg && p < 0.0) p = 0.0;
                    pres_out[i] = p;
                }
            }
        });
}

static int ref_forces_f64(const float *pm, const float *vel, const float *rho,
                          const float *pres, const uint32_t *cr,
                          const bm_sph_forces_params *fp, double *acc_out)
{
    const uint32_t n = fp->n;
    const uint32_t nx = fp->grid.nx, ny = fp->grid.ny, nz = fp->grid.nz;
    const double ox = (double)fp->grid.origin_x, oy = (double)fp->grid.origin_y,
                 oz = (double)fp->grid.origin_z;
    const double cs_g =
        fp->grid.cell_size > 0.0f ? (double)fp->grid.cell_size : (double)fp->h;
    const double inv_cs = 1.0 / cs_g;
    const double h = (double)fp->h, h2 = h * h, inv_h = 1.0 / h;
    const double h5 = h2 * h2 * h;
    const double gs = -210.0 / (SVS_PI * h5);
    const double coh_s = 32.0 / (SVS_PI * h * h * h);
    const double eps_v = 0.01 * h2;
    const double visc = (double)fp->viscosity;
    const double alpha_ch = (double)fp->alpha_visc * (double)fp->sound_speed * h;
    const double st_g = (double)fp->surface_tension;
    const double two_rho0 = 2.0 * (double)fp->rest_density;
    const int do_pres = (pres != NULL);
    const int do_st = (st_g > 0.0);

    double *nrm = do_st ? (double *)calloc((size_t)n * 3u, sizeof(double)) : NULL;
    if (do_st && !nrm) return 0;
    if (do_st) {
        dispatch_apply(
            SVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                const uint32_t lo =
                    (uint32_t)(((uint64_t)n * tid) / SVS_CPU_THREADS);
                const uint32_t hi =
                    (uint32_t)(((uint64_t)n * (tid + 1u)) / SVS_CPU_THREADS);
                for (uint32_t i = lo; i < hi; i++) {
                    double px = (double)pm[4u * i], py = (double)pm[4u * i + 1u],
                           pz = (double)pm[4u * i + 2u];
                    uint32_t cx, cy, cz;
                    svs_cell_coords_f64(px, py, pz, ox, oy, oz, inv_cs, nx, ny,
                                        nz, &cx, &cy, &cz);
                    uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                             x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
                    uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                             y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
                    uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                             z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
                    double nx_a = 0.0, ny_a = 0.0, nz_a = 0.0;
                    for (uint32_t gz = z0; gz <= z1; gz++) {
                        for (uint32_t gy = y0; gy <= y1; gy++) {
                            uint32_t yb = (gz * ny + gy) * nx;
                            for (uint32_t gx = x0; gx <= x1; gx++) {
                                uint32_t cid = yb + gx;
                                for (uint32_t j = cr[2u * cid];
                                     j < cr[2u * cid + 1u]; j++) {
                                    double dx = px - (double)pm[4u * j];
                                    double dy = py - (double)pm[4u * j + 1u];
                                    double dz = pz - (double)pm[4u * j + 2u];
                                    double r2 = dx * dx + dy * dy + dz * dz;
                                    if (r2 > 0.0 && r2 < h2) {
                                        double q = sqrt(r2) * inv_h;
                                        double dw = ref_wendland_dw_over_r(q, gs);
                                        double fac = ((double)pm[4u * j + 3u] /
                                                      (double)rho[j]) *
                                                     dw;
                                        nx_a += fac * dx;
                                        ny_a += fac * dy;
                                        nz_a += fac * dz;
                                    }
                                }
                            }
                        }
                    }
                    nrm[3u * i + 0u] = h * nx_a;
                    nrm[3u * i + 1u] = h * ny_a;
                    nrm[3u * i + 2u] = h * nz_a;
                }
            });
    }

    dispatch_apply(
        SVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t lo =
                (uint32_t)(((uint64_t)n * tid) / SVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)n * (tid + 1u)) / SVS_CPU_THREADS);
            for (uint32_t i = lo; i < hi; i++) {
                double px = (double)pm[4u * i], py = (double)pm[4u * i + 1u],
                       pz = (double)pm[4u * i + 2u], mi = (double)pm[4u * i + 3u];
                double vx = (double)vel[4u * i], vy = (double)vel[4u * i + 1u],
                       vz = (double)vel[4u * i + 2u];
                double ri = (double)rho[i], inv_ri = 1.0 / ri;
                double pr2_i = do_pres ? ((double)pres[i] * inv_ri * inv_ri) : 0.0;
                double nix = do_st ? nrm[3u * i + 0u] : 0.0;
                double niy = do_st ? nrm[3u * i + 1u] : 0.0;
                double niz = do_st ? nrm[3u * i + 2u] : 0.0;
                uint32_t cx, cy, cz;
                svs_cell_coords_f64(px, py, pz, ox, oy, oz, inv_cs, nx, ny, nz,
                                    &cx, &cy, &cz);
                uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                         x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
                uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                         y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
                uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                         z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
                double ax = (double)fp->gx, ay = (double)fp->gy,
                       az = (double)fp->gz;
                for (uint32_t gz = z0; gz <= z1; gz++) {
                    for (uint32_t gy = y0; gy <= y1; gy++) {
                        uint32_t yb = (gz * ny + gy) * nx;
                        for (uint32_t gx = x0; gx <= x1; gx++) {
                            uint32_t cid = yb + gx;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                double dx = px - (double)pm[4u * j];
                                double dy = py - (double)pm[4u * j + 1u];
                                double dz = pz - (double)pm[4u * j + 2u];
                                double r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 > 0.0 && r2 < h2) {
                                    double rj = (double)rho[j],
                                           mj = (double)pm[4u * j + 3u];
                                    double r = sqrt(r2), q = r * inv_h;
                                    double dw = ref_wendland_dw_over_r(q, gs);
                                    double inv_rj = 1.0 / rj;
                                    double radial = 0.0;
                                    if (do_pres) {
                                        double pr2_j = (double)pres[j] * inv_rj * inv_rj;
                                        radial -= mj * (pr2_i + pr2_j) * dw;
                                    }
                                    if (visc > 0.0 || alpha_ch > 0.0) {
                                        double dvx = vx - (double)vel[4u * j];
                                        double dvy = vy - (double)vel[4u * j + 1u];
                                        double dvz = vz - (double)vel[4u * j + 2u];
                                        if (visc > 0.0) {
                                            double vf = visc * mj *
                                                        (inv_ri + inv_rj) *
                                                        ((r2 * dw) / (r2 + eps_v));
                                            ax += vf * dvx;
                                            ay += vf * dvy;
                                            az += vf * dvz;
                                        }
                                        if (alpha_ch > 0.0) {
                                            double vr = dvx * dx + dvy * dy + dvz * dz;
                                            if (vr < 0.0) {
                                                double rbar = 0.5 * (ri + rj);
                                                double pi_ij = -(alpha_ch * vr) /
                                                               (rbar * (r2 + eps_v));
                                                radial -= mj * pi_ij * dw;
                                            }
                                        }
                                    }
                                    if (do_st) {
                                        double kij = two_rho0 / (ri + rj);
                                        double coh = -kij * st_g * mj *
                                                     ref_akinci_coh(q, coh_s);
                                        radial += coh / r;
                                        double mfac = (2.0 * mj) / (mi + mj);
                                        double cf = -kij * st_g * mfac;
                                        ax += cf * (nix - nrm[3u * j + 0u]);
                                        ay += cf * (niy - nrm[3u * j + 1u]);
                                        az += cf * (niz - nrm[3u * j + 2u]);
                                    }
                                    ax += radial * dx;
                                    ay += radial * dy;
                                    az += radial * dz;
                                }
                            }
                        }
                    }
                }
                acc_out[4u * i + 0u] = ax;
                acc_out[4u * i + 1u] = ay;
                acc_out[4u * i + 2u] = az;
                acc_out[4u * i + 3u] = 0.0;
            }
        });
    free(nrm);
    return 1;
}

static void ref_apply_bounds_f64(double *px, double *py, double *pz, double *vx,
                                 double *vy, double *vz, const bm_sph_bounds *b)
{
    double e = (double)b->restitution;
    double damp = 1.0 - (double)b->wall_friction;
    if (*px < (double)b->min_x) {
        *px = (double)b->min_x;
        if (*vx < 0.0) *vx = -e * (*vx);
        *vy *= damp; *vz *= damp;
    } else if (*px > (double)b->max_x) {
        *px = (double)b->max_x;
        if (*vx > 0.0) *vx = -e * (*vx);
        *vy *= damp; *vz *= damp;
    }
    if (*py < (double)b->min_y) {
        *py = (double)b->min_y;
        if (*vy < 0.0) *vy = -e * (*vy);
        *vx *= damp; *vz *= damp;
    } else if (*py > (double)b->max_y) {
        *py = (double)b->max_y;
        if (*vy > 0.0) *vy = -e * (*vy);
        *vx *= damp; *vz *= damp;
    }
    if (*pz < (double)b->min_z) {
        *pz = (double)b->min_z;
        if (*vz < 0.0) *vz = -e * (*vz);
        *vx *= damp; *vy *= damp;
    } else if (*pz > (double)b->max_z) {
        *pz = (double)b->max_z;
        if (*vz > 0.0) *vz = -e * (*vz);
        *vx *= damp; *vy *= damp;
    }
}

static int ref_wcsph_f64(const float *pm_in, const float *vel_in,
                         const bm_sph_wcsph_params *wp, double *pm_out,
                         double *vel_out, double *rho_out)
{
    const uint32_t n = wp->n;
    const uint32_t ncells = wp->grid.nx * wp->grid.ny * wp->grid.nz;
    float *cur_p = (float *)malloc((size_t)n * 4u * sizeof(float));
    float *cur_v = (float *)malloc((size_t)n * 4u * sizeof(float));
    float *srt_p = (float *)malloc((size_t)n * 4u * sizeof(float));
    float *srt_v = (float *)malloc((size_t)n * 4u * sizeof(float));
    float *rho_f = (float *)malloc((size_t)n * sizeof(float));
    float *pres_f = (float *)malloc((size_t)n * sizeof(float));
    uint32_t *cr = (uint32_t *)malloc((size_t)ncells * 2u * sizeof(uint32_t));
    uint32_t *id_cur = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *id_nxt = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    double *rho_d = (double *)malloc((size_t)n * sizeof(double));
    double *pres_d = (double *)malloc((size_t)n * sizeof(double));
    double *acc_d = (double *)malloc((size_t)n * 4u * sizeof(double));
    double *pd_tmp = (double *)malloc((size_t)n * 4u * sizeof(double));
    double *vd_tmp = (double *)malloc((size_t)n * 4u * sizeof(double));
    int ok = (cur_p && cur_v && srt_p && srt_v && rho_f && pres_f && cr &&
              id_cur && id_nxt && rho_d && pres_d && acc_d && pd_tmp &&
              vd_tmp);
    if (!ok) goto cleanup;
    memcpy(cur_p, pm_in, (size_t)n * 4u * sizeof(float));
    memcpy(cur_v, vel_in, (size_t)n * 4u * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) id_cur[i] = i;

    bm_sph_grid_desc gd = wp->grid;
    if (gd.cell_size == 0.0f) gd.cell_size = wp->h;
    bm_sph_density_params dp = {n, gd, wp->kernel, wp->h, wp->rest_density,
                                wp->sound_speed, wp->gamma, 0u,
                                wp->flags & BM_SPH_FLAG_ALLOW_NEG_PRESSURE};
    bm_sph_forces_params fp = {n, gd, wp->kernel, wp->h, wp->rest_density,
                               wp->sound_speed, wp->viscosity, wp->alpha_visc,
                               wp->surface_tension, wp->gx, wp->gy, wp->gz, 0u,
                               0u};
    const double dt = (double)wp->dt;

    for (uint32_t sub = 0u; sub < wp->n_substeps; sub++) {
        if (!ref_build_grid_f64(cur_p, cur_v, n, &gd, NULL, cr, id_nxt, pd_tmp,
                                vd_tmp)) {
            ok = 0;
            goto cleanup;
        }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t src = id_nxt[i];
            id_nxt[i] = id_cur[src];
            for (uint32_t c = 0u; c < 4u; c++) {
                srt_p[4u * i + c] = (float)pd_tmp[4u * i + c];
                srt_v[4u * i + c] = (float)vd_tmp[4u * i + c];
            }
        }
        ref_density_f64(srt_p, cr, &dp, rho_d, pres_d);
        for (uint32_t i = 0u; i < n; i++) {
            rho_f[i] = (float)rho_d[i];
            pres_f[i] = (float)pres_d[i];
        }
        if (!ref_forces_f64(srt_p, srt_v, rho_f, pres_f, cr, &fp, acc_d)) {
            ok = 0;
            goto cleanup;
        }
        for (uint32_t i = 0u; i < n; i++) {
            double px = pd_tmp[4u * i + 0u], py = pd_tmp[4u * i + 1u],
                   pz = pd_tmp[4u * i + 2u];
            double vx = vd_tmp[4u * i + 0u] + dt * acc_d[4u * i + 0u];
            double vy = vd_tmp[4u * i + 1u] + dt * acc_d[4u * i + 1u];
            double vz = vd_tmp[4u * i + 2u] + dt * acc_d[4u * i + 2u];
            px += dt * vx; py += dt * vy; pz += dt * vz;
            ref_apply_bounds_f64(&px, &py, &pz, &vx, &vy, &vz, &wp->bounds);
            cur_p[4u * i + 0u] = (float)px;
            cur_p[4u * i + 1u] = (float)py;
            cur_p[4u * i + 2u] = (float)pz;
            cur_p[4u * i + 3u] = (float)pd_tmp[4u * i + 3u];
            cur_v[4u * i + 0u] = (float)vx;
            cur_v[4u * i + 1u] = (float)vy;
            cur_v[4u * i + 2u] = (float)vz;
            cur_v[4u * i + 3u] = 0.0f;
            pd_tmp[4u * i + 0u] = px; pd_tmp[4u * i + 1u] = py;
            pd_tmp[4u * i + 2u] = pz;
            vd_tmp[4u * i + 0u] = vx; vd_tmp[4u * i + 1u] = vy;
            vd_tmp[4u * i + 2u] = vz;
        }
        memcpy(id_cur, id_nxt, (size_t)n * sizeof(uint32_t));
    }

    for (uint32_t i = 0u; i < n; i++) {
        uint32_t dst = id_cur[i];
        for (uint32_t c = 0u; c < 4u; c++) {
            pm_out[4u * dst + c] = pd_tmp[4u * i + c];
            vel_out[4u * dst + c] = vd_tmp[4u * i + c];
        }
        if (rho_out) rho_out[dst] = rho_d[i];
    }

cleanup:
    free(cur_p); free(cur_v); free(srt_p); free(srt_v);
    free(rho_f); free(pres_f); free(cr); free(id_cur); free(id_nxt);
    free(rho_d); free(pres_d); free(acc_d); free(pd_tmp); free(vd_tmp);
    return ok;
}

static void ref_dfsph_da_f64(const double *pm, const uint32_t *cr, uint32_t n,
                             const bm_sph_grid_desc *gd, double h, double rho0,
                             double *rho_out, double *inv_d_out)
{
    const uint32_t nx = gd->nx, ny = gd->ny, nz = gd->nz;
    const double ox = (double)gd->origin_x, oy = (double)gd->origin_y,
                 oz = (double)gd->origin_z;
    const double inv_cs = 1.0 / (double)gd->cell_size;
    const double h2 = h * h, inv_h = 1.0 / h;
    const double sig3 = 21.0 / (2.0 * SVS_PI * h2 * h);
    const double gs = -210.0 / (SVS_PI * h2 * h2 * h);
    const double eps_a = 1.0e-6 * (rho0 / h) * (rho0 / h);

    dispatch_apply(
        SVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t lo =
                (uint32_t)(((uint64_t)n * tid) / SVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)n * (tid + 1u)) / SVS_CPU_THREADS);
            for (uint32_t i = lo; i < hi; i++) {
                double px = pm[4u * i], py = pm[4u * i + 1u],
                       pz = pm[4u * i + 2u], mi = pm[4u * i + 3u];
                uint32_t cx, cy, cz;
                svs_cell_coords_f64(px, py, pz, ox, oy, oz, inv_cs, nx, ny, nz,
                                    &cx, &cy, &cz);
                uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                         x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
                uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                         y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
                uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                         z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
                double rsum = 0.0, gx = 0.0, gy = 0.0, gz = 0.0, sum2 = 0.0;
                for (uint32_t cz_i = z0; cz_i <= z1; cz_i++) {
                    for (uint32_t cy_i = y0; cy_i <= y1; cy_i++) {
                        uint32_t yb = (cz_i * ny + cy_i) * nx;
                        for (uint32_t cx_i = x0; cx_i <= x1; cx_i++) {
                            uint32_t cid = yb + cx_i;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                double dx = px - pm[4u * j];
                                double dy = py - pm[4u * j + 1u];
                                double dz = pz - pm[4u * j + 2u];
                                double r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 < h2) {
                                    double mj = pm[4u * j + 3u];
                                    double q = sqrt(r2) * inv_h;
                                    rsum += mj * ref_wendland_w(q, sig3);
                                    if (r2 > 0.0) {
                                        double dw = ref_wendland_dw_over_r(q, gs);
                                        double mdw = mj * dw;
                                        gx += mdw * dx;
                                        gy += mdw * dy;
                                        gz += mdw * dz;
                                        sum2 += mi * mj * (dw * dw * r2);
                                    }
                                }
                            }
                        }
                    }
                }
                double D = gx * gx + gy * gy + gz * gz + sum2;
                rho_out[i] = rsum;
                inv_d_out[i] = (D > eps_a) ? (1.0 / D) : 0.0;
            }
        });
}

static void ref_dfsph_jacobi_f64(const double *pm, double *vel,
                                 const double *rho, const double *inv_d,
                                 const uint32_t *cr, double *k_buf, uint32_t n,
                                 const bm_sph_grid_desc *gd, double h,
                                 double dt, double rho0, double omega,
                                 double eta, uint32_t max_it, int is_div,
                                 int fixed_it)
{
    const uint32_t nx = gd->nx, ny = gd->ny, nz = gd->nz;
    const double ox = (double)gd->origin_x, oy = (double)gd->origin_y,
                 oz = (double)gd->origin_z;
    const double inv_cs = 1.0 / (double)gd->cell_size;
    const double h2 = h * h, inv_h = 1.0 / h;
    const double gs = -210.0 / (SVS_PI * h2 * h2 * h);
    const double inv_dt = 1.0 / dt, inv_dt2 = inv_dt * inv_dt;
    const double inv_rho0 = 1.0 / rho0;
    double pmax[SVS_CPU_THREADS];
    double *pmax_p = pmax;

    for (uint32_t it = 0u; it < max_it; it++) {
        dispatch_apply(
            SVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                const uint32_t lo =
                    (uint32_t)(((uint64_t)n * tid) / SVS_CPU_THREADS);
                const uint32_t hi =
                    (uint32_t)(((uint64_t)n * (tid + 1u)) / SVS_CPU_THREADS);
                double lmax = 0.0;
                for (uint32_t i = lo; i < hi; i++) {
                    double px = pm[4u * i], py = pm[4u * i + 1u],
                           pz = pm[4u * i + 2u];
                    double vx = vel[4u * i], vy = vel[4u * i + 1u],
                           vz = vel[4u * i + 2u];
                    uint32_t cx, cy, cz;
                    svs_cell_coords_f64(px, py, pz, ox, oy, oz, inv_cs, nx, ny,
                                        nz, &cx, &cy, &cz);
                    uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                             x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
                    uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                             y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
                    uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                             z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
                    double dr = 0.0;
                    for (uint32_t cz_i = z0; cz_i <= z1; cz_i++) {
                        for (uint32_t cy_i = y0; cy_i <= y1; cy_i++) {
                            uint32_t yb = (cz_i * ny + cy_i) * nx;
                            for (uint32_t cx_i = x0; cx_i <= x1; cx_i++) {
                                uint32_t cid = yb + cx_i;
                                for (uint32_t j = cr[2u * cid];
                                     j < cr[2u * cid + 1u]; j++) {
                                    double dx = px - pm[4u * j];
                                    double dy = py - pm[4u * j + 1u];
                                    double dz = pz - pm[4u * j + 2u];
                                    double r2 = dx * dx + dy * dy + dz * dz;
                                    if (r2 > 0.0 && r2 < h2) {
                                        double q = sqrt(r2) * inv_h;
                                        double dw = ref_wendland_dw_over_r(q, gs);
                                        double dvx = vx - vel[4u * j];
                                        double dvy = vy - vel[4u * j + 1u];
                                        double dvz = vz - vel[4u * j + 2u];
                                        dr += pm[4u * j + 3u] * dw *
                                              (dvx * dx + dvy * dy + dvz * dz);
                                    }
                                }
                            }
                        }
                    }
                    double re = 0.0, ki = 0.0;
                    if (!is_div) {
                        double er = rho[i] + dt * dr - rho0;
                        if (er < 0.0) er = 0.0;
                        re = er * inv_rho0;
                        ki = omega * er * inv_dt2 * inv_d[i];
                    } else {
                        double ed = dr > 0.0 ? dr : 0.0;
                        re = (dt * ed) * inv_rho0;
                        ki = omega * ed * inv_dt * inv_d[i];
                    }
                    if (re > lmax) lmax = re;
                    k_buf[i] = ki;
                }
                pmax_p[tid] = lmax;
            });
        double gmax = 0.0;
        for (uint32_t t = 0u; t < SVS_CPU_THREADS; t++)
            if (pmax[t] > gmax) gmax = pmax[t];
        if (!fixed_it && gmax <= eta) break;

        dispatch_apply(
            SVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                const uint32_t lo =
                    (uint32_t)(((uint64_t)n * tid) / SVS_CPU_THREADS);
                const uint32_t hi =
                    (uint32_t)(((uint64_t)n * (tid + 1u)) / SVS_CPU_THREADS);
                for (uint32_t i = lo; i < hi; i++) {
                    double px = pm[4u * i], py = pm[4u * i + 1u],
                           pz = pm[4u * i + 2u];
                    double ki = k_buf[i];
                    uint32_t cx, cy, cz;
                    svs_cell_coords_f64(px, py, pz, ox, oy, oz, inv_cs, nx, ny,
                                        nz, &cx, &cy, &cz);
                    uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                             x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
                    uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                             y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
                    uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                             z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
                    double ax = 0.0, ay = 0.0, az = 0.0;
                    for (uint32_t cz_i = z0; cz_i <= z1; cz_i++) {
                        for (uint32_t cy_i = y0; cy_i <= y1; cy_i++) {
                            uint32_t yb = (cz_i * ny + cy_i) * nx;
                            for (uint32_t cx_i = x0; cx_i <= x1; cx_i++) {
                                uint32_t cid = yb + cx_i;
                                for (uint32_t j = cr[2u * cid];
                                     j < cr[2u * cid + 1u]; j++) {
                                    double ks = ki + k_buf[j];
                                    if (ks == 0.0) continue;
                                    double dx = px - pm[4u * j];
                                    double dy = py - pm[4u * j + 1u];
                                    double dz = pz - pm[4u * j + 2u];
                                    double r2 = dx * dx + dy * dy + dz * dz;
                                    if (r2 > 0.0 && r2 < h2) {
                                        double q = sqrt(r2) * inv_h;
                                        double dw = ref_wendland_dw_over_r(q, gs);
                                        double fac = pm[4u * j + 3u] * ks * dw;
                                        ax += fac * dx;
                                        ay += fac * dy;
                                        az += fac * dz;
                                    }
                                }
                            }
                        }
                    }
                    vel[4u * i + 0u] -= dt * ax;
                    vel[4u * i + 1u] -= dt * ay;
                    vel[4u * i + 2u] -= dt * az;
                }
            });
    }
}

static int ref_dfsph_f64(const float *pm_in, const float *vel_in,
                         const bm_sph_dfsph_params *dp, double *pm_out,
                         double *vel_out, double *rho_out)
{
    const uint32_t n = dp->n;
    bm_sph_grid_desc gd = dp->grid;
    if (gd.cell_size == 0.0f) gd.cell_size = dp->h;
    const uint32_t ncells = gd.nx * gd.ny * gd.nz;
    const double dt = (double)dp->dt;
    const double h = (double)dp->h, rho0 = (double)dp->rest_density;
    const double omega = dp->omega > 0.0f ? (double)dp->omega : 0.5;
    const double eta_d = dp->eta_density > 0.0f ? (double)dp->eta_density : 1e-3;
    const double eta_v = dp->eta_div > 0.0f ? (double)dp->eta_div : 1e-3;
    const uint32_t max_di = dp->max_dens_iters ? dp->max_dens_iters : 20u;
    const uint32_t max_vi = dp->max_div_iters ? dp->max_div_iters : 15u;
    const int fixed_it = (dp->flags & BM_SPH_FLAG_DFSPH_FIXED_ITERS) != 0u;

    float *cur_p = (float *)malloc((size_t)n * 4u * sizeof(float));
    float *cur_v = (float *)malloc((size_t)n * 4u * sizeof(float));
    float *srt_p = (float *)malloc((size_t)n * 4u * sizeof(float));
    float *srt_v = (float *)malloc((size_t)n * 4u * sizeof(float));
    float *rho_f = (float *)malloc((size_t)n * sizeof(float));
    uint32_t *cr = (uint32_t *)malloc((size_t)ncells * 2u * sizeof(uint32_t));
    uint32_t *id_cur = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *id_nxt = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    double *pd = (double *)malloc((size_t)n * 4u * sizeof(double));
    double *vd = (double *)malloc((size_t)n * 4u * sizeof(double));
    double *rho_d = (double *)malloc((size_t)n * sizeof(double));
    double *inv_d = (double *)malloc((size_t)n * sizeof(double));
    double *k_buf = (double *)malloc((size_t)n * sizeof(double));
    double *acc_d = (double *)malloc((size_t)n * 4u * sizeof(double));
    int ok = (cur_p && cur_v && srt_p && srt_v && rho_f && cr && id_cur &&
              id_nxt && pd && vd && rho_d && inv_d && k_buf && acc_d);
    if (!ok) goto cleanup;
    memcpy(cur_p, pm_in, (size_t)n * 4u * sizeof(float));
    memcpy(cur_v, vel_in, (size_t)n * 4u * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) id_cur[i] = i;

    bm_sph_forces_params fp = {n, gd, dp->kernel, dp->h, dp->rest_density,
                               0.0f, dp->viscosity, 0.0f, dp->surface_tension,
                               dp->gx, dp->gy, dp->gz, 0u, 0u};

    for (uint32_t sub = 0u; sub < dp->n_substeps; sub++) {
        if (!ref_build_grid_f64(cur_p, cur_v, n, &gd, NULL, cr, id_nxt, pd,
                                vd)) {
            ok = 0;
            goto cleanup;
        }
        for (uint32_t i = 0u; i < n; i++) {
            id_nxt[i] = id_cur[id_nxt[i]];
            for (uint32_t c = 0u; c < 4u; c++) {
                srt_p[4u * i + c] = (float)pd[4u * i + c];
                srt_v[4u * i + c] = (float)vd[4u * i + c];
            }
        }
        ref_dfsph_da_f64(pd, cr, n, &gd, h, rho0, rho_d, inv_d);
        for (uint32_t i = 0u; i < n; i++) rho_f[i] = (float)rho_d[i];
        if (!ref_forces_f64(srt_p, srt_v, rho_f, NULL, cr, &fp, acc_d)) {
            ok = 0;
            goto cleanup;
        }
        for (uint32_t i = 0u; i < n; i++) {
            vd[4u * i + 0u] += dt * acc_d[4u * i + 0u];
            vd[4u * i + 1u] += dt * acc_d[4u * i + 1u];
            vd[4u * i + 2u] += dt * acc_d[4u * i + 2u];
            vd[4u * i + 3u] = 0.0;
        }
        ref_dfsph_jacobi_f64(pd, vd, rho_d, inv_d, cr, k_buf, n, &gd, h, dt,
                             rho0, omega, eta_d, max_di, 0, fixed_it);
        for (uint32_t i = 0u; i < n; i++) {
            double px = pd[4u * i + 0u] + dt * vd[4u * i + 0u];
            double py = pd[4u * i + 1u] + dt * vd[4u * i + 1u];
            double pz = pd[4u * i + 2u] + dt * vd[4u * i + 2u];
            double vx = vd[4u * i + 0u], vy = vd[4u * i + 1u],
                   vz = vd[4u * i + 2u];
            ref_apply_bounds_f64(&px, &py, &pz, &vx, &vy, &vz, &dp->bounds);
            cur_p[4u * i + 0u] = (float)px;
            cur_p[4u * i + 1u] = (float)py;
            cur_p[4u * i + 2u] = (float)pz;
            cur_p[4u * i + 3u] = (float)pd[4u * i + 3u];
            cur_v[4u * i + 0u] = (float)vx;
            cur_v[4u * i + 1u] = (float)vy;
            cur_v[4u * i + 2u] = (float)vz;
            cur_v[4u * i + 3u] = 0.0f;
        }
        memcpy(id_cur, id_nxt, (size_t)n * sizeof(uint32_t));
        // Rebuild grid at updated positions and run divergence-free solver
        if (!ref_build_grid_f64(cur_p, cur_v, n, &gd, NULL, cr, id_nxt, pd,
                                vd)) {
            ok = 0;
            goto cleanup;
        }
        for (uint32_t i = 0u; i < n; i++) id_nxt[i] = id_cur[id_nxt[i]];
        ref_dfsph_da_f64(pd, cr, n, &gd, h, rho0, rho_d, inv_d);
        ref_dfsph_jacobi_f64(pd, vd, rho_d, inv_d, cr, k_buf, n, &gd, h, dt,
                             rho0, omega, eta_v, max_vi, 1, fixed_it);
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t c = 0u; c < 4u; c++) {
                cur_p[4u * i + c] = (float)pd[4u * i + c];
                cur_v[4u * i + c] = (float)vd[4u * i + c];
            }
        }
        memcpy(id_cur, id_nxt, (size_t)n * sizeof(uint32_t));
    }

    for (uint32_t i = 0u; i < n; i++) {
        uint32_t dst = id_cur[i];
        for (uint32_t c = 0u; c < 4u; c++) {
            pm_out[4u * dst + c] = pd[4u * i + c];
            vel_out[4u * dst + c] = vd[4u * i + c];
        }
        if (rho_out) rho_out[dst] = rho_d[i];
    }

cleanup:
    free(cur_p); free(cur_v); free(srt_p); free(srt_v); free(rho_f);
    free(cr); free(id_cur); free(id_nxt); free(pd); free(vd);
    free(rho_d); free(inv_d); free(k_buf); free(acc_d);
    return ok;
}

static void ref_query_shepard_f64(const float *pm, const float *rho,
                                  const float *attr_in, const uint32_t *cr,
                                  const bm_sph_query_params *qp,
                                  double *attr_out, uint32_t *cnt_min_out,
                                  uint32_t *cnt_max_out)
{
    const uint32_t n = qp->n, K = qp->n_channels;
    const uint32_t nx = qp->grid.nx, ny = qp->grid.ny, nz = qp->grid.nz;
    const double ox = (double)qp->grid.origin_x, oy = (double)qp->grid.origin_y,
                 oz = (double)qp->grid.origin_z;
    const double cs_g =
        qp->grid.cell_size > 0.0f ? (double)qp->grid.cell_size : (double)qp->h;
    const double inv_cs = 1.0 / cs_g;
    const double h = (double)qp->h, h2 = h * h, inv_h = 1.0 / h;
    const double h2_lo = h2 * (1.0 - 1.0e-5);
    const double h2_hi = h2 * (1.0 + 1.0e-5);
    const double sig3 = 21.0 / (2.0 * SVS_PI * h2 * h);

    dispatch_apply(
        SVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t lo =
                (uint32_t)(((uint64_t)n * tid) / SVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)n * (tid + 1u)) / SVS_CPU_THREADS);
            double acc[BM_SPH_MAX_QUERY_CHANNELS];
            for (uint32_t i = lo; i < hi; i++) {
                double px = (double)pm[4u * i], py = (double)pm[4u * i + 1u],
                       pz = (double)pm[4u * i + 2u];
                uint32_t cx, cy, cz;
                svs_cell_coords_f64(px, py, pz, ox, oy, oz, inv_cs, nx, ny, nz,
                                    &cx, &cy, &cz);
                uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                         x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
                uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                         y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
                uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                         z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
                memset(acc, 0, (size_t)K * sizeof(double));
                double wsum = 0.0;
                uint32_t cmin = 0u, cmax = 0u;
                for (uint32_t gz = z0; gz <= z1; gz++) {
                    for (uint32_t gy = y0; gy <= y1; gy++) {
                        uint32_t yb = (gz * ny + gy) * nx;
                        for (uint32_t gx = x0; gx <= x1; gx++) {
                            uint32_t cid = yb + gx;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                double dx = px - (double)pm[4u * j];
                                double dy = py - (double)pm[4u * j + 1u];
                                double dz = pz - (double)pm[4u * j + 2u];
                                double r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 < h2_lo) cmin++;
                                if (r2 < h2_hi) cmax++;
                                if (r2 < h2) {
                                    double q = sqrt(r2) * inv_h;
                                    double w = ((double)pm[4u * j + 3u] /
                                                (double)rho[j]) *
                                               ref_wendland_w(q, sig3);
                                    wsum += w;
                                    const float *aj = attr_in + (size_t)j * K;
                                    for (uint32_t k = 0u; k < K; k++) {
                                        acc[k] += w * (double)aj[k];
                                    }
                                }
                            }
                        }
                    }
                }
                double inv_w = wsum > 0.0 ? (1.0 / wsum) : 0.0;
                double *dst = attr_out + (size_t)i * K;
                for (uint32_t k = 0u; k < K; k++) dst[k] = acc[k] * inv_w;
                if (cnt_min_out) cnt_min_out[i] = cmin;
                if (cnt_max_out) cnt_max_out[i] = cmax;
            }
        });
}

// ---------------------------------------------------------------------------
// Strict && Verifiers Across 100% of Outputs
// ---------------------------------------------------------------------------

static void svs_check_f32_strict(const float *got, const double *ref, size_t n,
                                 double tol_rel, double tol_abs_scale,
                                 int *pass, double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i], r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *pass = 0;
            *rel_out = INFINITY;
            *max_out = INFINITY;
            return;
        }
        double df = fabs(g - r);
        e2 += df * df;
        r2 += r * r;
        if (df > ma) ma = df;
        double ar = fabs(r);
        if (ar > mr) mr = ar;
    }
    double rl = sqrt(e2) / (sqrt(r2) + 1e-12);
    double lim = tol_abs_scale * (mr > 1.0 ? mr : 1.0);
    *rel_out = rl;
    *max_out = ma;
    *pass = (rl <= tol_rel) && (ma <= lim);
}

// Exact tie-order-invariant verification for Morton grid sort & reorder.
// Checks 100% of sorted keys, exact cell_ranges, exact bijection of orig_id,
// exact attribute match pos_out[i] == pos_in[orig[i]], vel_out[i] == vel_in[orig[i]],
// AND exact (sum, sum_of_squares, xor) multiset per equal-key tie run.
static void svs_verify_grid(const float *pm_in, const float *vel_in,
                            const float *pm_out, const float *vel_out,
                            const uint32_t *orig_out, const uint32_t *cr_out,
                            const uint32_t *ref_keys, const uint32_t *ref_orig,
                            const uint32_t *ref_cr, uint32_t n,
                            const bm_sph_grid_desc *gd, int *pass, char *msg,
                            size_t msg_sz)
{
    const uint32_t nx = gd->nx, ny = gd->ny, nz = gd->nz;
    const uint32_t ncells = nx * ny * nz;
    const float inv_cs = 1.0f / gd->cell_size;

    uint8_t *seen = (uint8_t *)calloc(n, 1u);
    if (!seen) {
        *pass = 0;
        snprintf(msg, msg_sz, "oom in grid verifier");
        return;
    }
    // Check cell_ranges exact match
    for (uint32_t c = 0u; c < 2u * ncells; c++) {
        if (cr_out[c] != ref_cr[c]) {
            free(seen);
            *pass = 0;
            snprintf(msg, msg_sz, "cell_ranges mismatch at %u (%u vs %u)", c,
                     cr_out[c], ref_cr[c]);
            return;
        }
    }
    // Check bijection, exact attributes, sorted Morton key match, and tie-run
    // multiset (sum, sum_of_squares, xor) over orig_id.
    uint32_t i = 0u;
    while (i < n) {
        uint32_t k_run = ref_keys[i];
        uint32_t j = i;
        uint64_t r_sum = 0, r_sq = 0, r_xor = 0;
        uint64_t g_sum = 0, g_sq = 0, g_xor = 0;
        while (j < n && ref_keys[j] == k_run) {
            uint32_t oid = orig_out[j];
            if (oid >= n || seen[oid]) {
                free(seen);
                *pass = 0;
                snprintf(msg, msg_sz, "orig_id bijection broken at %u (oid=%u)",
                         j, oid);
                return;
            }
            seen[oid] = 1u;
            for (uint32_t c = 0u; c < 4u; c++) {
                float gp = pm_out[4u * j + c];
                if (!isfinite(gp) || gp != pm_in[4u * oid + c]) {
                    free(seen);
                    *pass = 0;
                    snprintf(msg, msg_sz, "pos_mass mismatch at %u.%u", j, c);
                    return;
                }
                if (vel_in && vel_out) {
                    float gv = vel_out[4u * j + c];
                    float ev = c < 3u ? vel_in[4u * oid + c] : 0.0f;
                    if (!isfinite(gv) || gv != ev) {
                        free(seen);
                        *pass = 0;
                        snprintf(msg, msg_sz, "vel mismatch at %u.%u", j, c);
                        return;
                    }
                }
            }
            uint32_t cx, cy, cz;
            svs_cell_coords_f32(pm_out[4u * j], pm_out[4u * j + 1u],
                                pm_out[4u * j + 2u], gd->origin_x, gd->origin_y,
                                gd->origin_z, inv_cs, nx, ny, nz, &cx, &cy, &cz);
            uint32_t gk = svs_morton3(cx, cy, cz);
            if (gk != k_run) {
                free(seen);
                *pass = 0;
                snprintf(msg, msg_sz, "morton key mismatch at %u (%u vs %u)", j,
                         gk, k_run);
                return;
            }
            uint64_t go = (uint64_t)oid, ro = (uint64_t)ref_orig[j];
            g_sum += go; g_sq += go * go; g_xor ^= go;
            r_sum += ro; r_sq += ro * ro; r_xor ^= ro;
            j++;
        }
        if (g_sum != r_sum || g_sq != r_sq || g_xor != r_xor) {
            free(seen);
            *pass = 0;
            snprintf(msg, msg_sz, "tie-run multiset mismatch at %u..%u", i, j);
            return;
        }
        i = j;
    }
    free(seen);
    *pass = 1;
    snprintf(msg, msg_sz, "exact Morton grid + cell_ranges + bijection (%u)", n);
}

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers (L1 / L0 / exL1 / exL0 + shared-event spin-wait)
// ---------------------------------------------------------------------------

typedef struct svs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} svs_mps_bundle;

typedef struct svs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} svs_mps_args;

static void svs_mps_bundle_clear(svs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void svs_mps_args_clear(svs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int svs_bundle_compile(svs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    svs_mps_bundle_clear(b);
    b->g = g;
    b->feed_order = feeds;
    b->target_order = targets;
    MPSGraphCompilationDescriptor *cd1 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    b->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l1.compilationDescriptor = cd1;
    b->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l0.compilationDescriptor = cd0;

    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fdict =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) {
        fdict[feeds[i]] = feed_types[i];
    }
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_svs_dev];
    @try {
        b->ex_l1 = [g compileWithDevice:mdev
                                  feeds:fdict
                          targetTensors:targets
                       targetOperations:nil
                  compilationDescriptor:cd1];
        b->ex_l0 = [g compileWithDevice:mdev
                                  feeds:fdict
                          targetTensors:targets
                       targetOperations:nil
                  compilationDescriptor:cd0];
    } @catch (NSException *ex) {
        (void)ex;
        svs_mps_bundle_clear(b);
        return 0;
    }
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        svs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int svs_args_bind(svs_mps_args *a, const svs_mps_bundle *b,
                         NSArray<MPSGraphTensorData *> *feed_td,
                         NSArray<MPSGraphTensorData *> *target_td)
{
    svs_mps_args_clear(a);
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) {
        fd[b->feed_order[i]] = feed_td[i];
    }
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) {
        rd[b->target_order[i]] = target_td[i];
    }
    a->feeds = fd;
    a->results = rd;

    NSMutableArray<MPSGraphTensorData *> *i1 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *o1 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *i0 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *o0 = [NSMutableArray new];
    for (MPSGraphTensor *t in b->ex_l1.feedTensors) {
        MPSGraphTensorData *td = fd[t];
        if (td == nil) return 0;
        [i1 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l1.targetTensors) {
        MPSGraphTensorData *td = rd[t];
        if (td == nil) return 0;
        [o1 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l0.feedTensors) {
        MPSGraphTensorData *td = fd[t];
        if (td == nil) return 0;
        [i0 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l0.targetTensors) {
        MPSGraphTensorData *td = rd[t];
        if (td == nil) return 0;
        [o0 addObject:td];
    }
    a->ex_l1_in = i1;
    a->ex_l1_out = o1;
    a->ex_l0_in = i0;
    a->ex_l0_out = o0;
    return 1;
}

static void svs_bundle_encode(MPSCommandBuffer *mcb, const svs_mps_bundle *b,
                              const svs_mps_args *a, svs_cand c)
{
    if (c == SC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
    } else if (c == SC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
    } else if (c == SC_MPSG_EX_L1) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
    } else {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
    }
}

// ---------------------------------------------------------------------------
// Benchmark State Structure
// ---------------------------------------------------------------------------

typedef struct sph_vs_state {
    svs_kind kind;
    svs_cand base_cand;
    uint32_t n;
    uint32_t aux; // n_substeps or K channels
    uint32_t ncells;
    bm_sph_grid_desc grid;
    bm_sph_bounds bounds;
    bm_sph_build_grid_params gp;
    bm_sph_density_params dp;
    bm_sph_forces_params fp;
    bm_sph_wcsph_params wp;
    bm_sph_dfsph_params dfp;
    bm_sph_query_params qp;

    bm_gpu_sph *eng;

    // OURS Metal shared buffers
    id<MTLBuffer> o_pm_in, o_vel_in, o_rho_in, o_pres_in, o_attr_in, o_cr_in;
    id<MTLBuffer> o_pm_out, o_vel_out, o_rho_out, o_pres_out, o_acc_out;
    id<MTLBuffer> o_orig_out, o_cr_out, o_attr_out, o_cnt_out;

    // BASE independent host arrays (aligned, zero-malloc during timing)
    float *b_pm_in, *b_vel_in, *b_rho_in, *b_pres_in, *b_attr_in;
    uint32_t *b_cr_in;
    float *b_pm_out, *b_vel_out, *b_rho_out, *b_pres_out, *b_acc_out;
    uint32_t *b_orig_out, *b_cr_out, *b_cnt_out;
    float *b_attr_out;

    // Zero-malloc CPU baseline scratch
    uint32_t *sc_k0, *sc_v0, *sc_k1, *sc_v1;
    uint32_t sc_hist[SVS_CPU_THREADS][256];
    float *sc_nrm;
    float *sc_pos_a, *sc_pos_b, *sc_vel_a, *sc_vel_b, *sc_acc;
    float *sc_rho, *sc_pres, *sc_inv_d, *sc_kbuf;
    uint32_t *sc_id_a, *sc_id_b, *sc_cr;
    float *sc_vf; // per-thread vForce scratch: SVS_CPU_THREADS * SVS_VFORCE_CHUNK * 16

    // MPSGraph baseline state (build_grid OR cell-packed 27-neighbor ops)
    int has_mpsg;
    // build_grid single-shot graph
    svs_mps_bundle mg_grid_bun;
    svs_mps_args mg_grid_args;
    id<MTLBuffer> mg_pm_in, mg_vel_in, mg_pm_out, mg_vel_out, mg_orig_out,
        mg_keys_out;

    // Cell-packed 27-neighbor MPSGraph (density, forces, neighbor_query)
    uint32_t cp_mc;     // max particles per cell
    uint32_t cp_ne;     // number of non-empty cells
    uint32_t cp_cblk;   // target cells per chunk
    uint32_t cp_nfull;  // full chunks of size cp_cblk
    uint32_t cp_rem;    // tail chunk size
    uint32_t *cp_ne_cid; // [cp_ne] linear cell id of each non-empty cell
    id<MTLBuffer> cp_all_pm, cp_all_vel, cp_all_rp, cp_all_nrm, cp_all_attr;
    id<MTLBuffer> cp_tgt_tail, cp_nbr_tail;
    id<MTLBuffer> cp_out0_tail, cp_out1_tail;
    NSArray<id<MTLBuffer>> *cp_ch_o0;
    NSArray<id<MTLBuffer>> *cp_ch_o1;
    svs_mps_bundle cp_bun0_full, cp_bun0_tail; // density / normals / query
    svs_mps_bundle cp_bun1_full, cp_bun1_tail; // forces pass 2 (when forces)
    svs_mps_args *cp_args0_full;
    svs_mps_args cp_args0_tail;
    svs_mps_args *cp_args1_full;
    svs_mps_args cp_args1_tail;
} sph_vs_state;

static void svs_release(void *ptr)
{
    sph_vs_state *st = (sph_vs_state *)ptr;
    if (!st) return;
    @autoreleasepool {
        bm_gpu_sph_free(st->eng);
        st->o_pm_in = nil; st->o_vel_in = nil; st->o_rho_in = nil;
        st->o_pres_in = nil; st->o_attr_in = nil; st->o_cr_in = nil;
        st->o_pm_out = nil; st->o_vel_out = nil; st->o_rho_out = nil;
        st->o_pres_out = nil; st->o_acc_out = nil; st->o_orig_out = nil;
        st->o_cr_out = nil; st->o_attr_out = nil; st->o_cnt_out = nil;

        free(st->b_pm_in); free(st->b_vel_in); free(st->b_rho_in);
        free(st->b_pres_in); free(st->b_attr_in); free(st->b_cr_in);
        free(st->b_pm_out); free(st->b_vel_out); free(st->b_rho_out);
        free(st->b_pres_out); free(st->b_acc_out); free(st->b_orig_out);
        free(st->b_cr_out); free(st->b_cnt_out); free(st->b_attr_out);

        free(st->sc_k0); free(st->sc_v0); free(st->sc_k1); free(st->sc_v1);
        free(st->sc_nrm); free(st->sc_pos_a); free(st->sc_pos_b);
        free(st->sc_vel_a); free(st->sc_vel_b); free(st->sc_acc);
        free(st->sc_rho); free(st->sc_pres); free(st->sc_inv_d);
        free(st->sc_kbuf); free(st->sc_id_a); free(st->sc_id_b);
        free(st->sc_cr); free(st->sc_vf);

        svs_mps_bundle_clear(&st->mg_grid_bun);
        svs_mps_args_clear(&st->mg_grid_args);
        st->mg_pm_in = nil; st->mg_vel_in = nil; st->mg_pm_out = nil;
        st->mg_vel_out = nil; st->mg_orig_out = nil; st->mg_keys_out = nil;

        free(st->cp_ne_cid);
        st->cp_all_pm = nil; st->cp_all_vel = nil; st->cp_all_rp = nil;
        st->cp_all_nrm = nil; st->cp_all_attr = nil;
        st->cp_tgt_tail = nil; st->cp_nbr_tail = nil;
        st->cp_out0_tail = nil; st->cp_out1_tail = nil;
        st->cp_ch_o0 = nil; st->cp_ch_o1 = nil;
        svs_mps_bundle_clear(&st->cp_bun0_full);
        svs_mps_bundle_clear(&st->cp_bun0_tail);
        svs_mps_bundle_clear(&st->cp_bun1_full);
        svs_mps_bundle_clear(&st->cp_bun1_tail);
        if (st->cp_args0_full) {
            for (uint32_t c = 0u; c < st->cp_nfull; c++)
                svs_mps_args_clear(&st->cp_args0_full[c]);
            free(st->cp_args0_full);
        }
        svs_mps_args_clear(&st->cp_args0_tail);
        if (st->cp_args1_full) {
            for (uint32_t c = 0u; c < st->cp_nfull; c++)
                svs_mps_args_clear(&st->cp_args1_full[c]);
            free(st->cp_args1_full);
        }
        svs_mps_args_clear(&st->cp_args1_tail);
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Zero-Malloc GCD & Accelerate (vForce / vDSP) CPU Baselines
// ---------------------------------------------------------------------------

static void base_build_grid_cpu(sph_vs_state *st, const float *pm_in,
                                const float *vel_in, const uint32_t *id_in,
                                float *pm_out, float *vel_out,
                                uint32_t *orig_out, uint32_t *cr_out,
                                int threads)
{
    const uint32_t n = st->n;
    const uint32_t nx = st->grid.nx, ny = st->grid.ny, nz = st->grid.nz;
    const uint32_t ncells = st->ncells;
    const float ox = st->grid.origin_x, oy = st->grid.origin_y,
                oz = st->grid.origin_z;
    const float inv_cs = 1.0f / st->grid.cell_size;
    const uint32_t np = threads > 1 ? SVS_CPU_THREADS : 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    uint32_t *k0 = st->sc_k0, *v0 = st->sc_v0;
    uint32_t *k1 = st->sc_k1, *v1 = st->sc_v1;

    void (^hash_fn)(size_t) = ^(size_t pid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
        const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t cx, cy, cz;
            svs_cell_coords_f32(pm_in[4u * i], pm_in[4u * i + 1u],
                                pm_in[4u * i + 2u], ox, oy, oz, inv_cs, nx, ny,
                                nz, &cx, &cy, &cz);
            k0[i] = svs_morton3(cx, cy, cz);
            v0[i] = i;
        }
    };
    if (np == 1u) hash_fn(0u);
    else dispatch_apply(np, dq, hash_fn);

    const uint32_t passes = svs_grid_passes(nx, ny, nz);
    uint32_t *ck = k0, *cv = v0, *nk = k1, *nv = v1;
    for (uint32_t pass = 0u; pass < passes; pass++) {
        const uint32_t sh = pass * 8u;
        uint32_t (*hist)[256] = st->sc_hist;
        void (^h_fn)(size_t) = ^(size_t pid) {
            uint32_t *lh = hist[pid];
            memset(lh, 0, 256u * sizeof(uint32_t));
            const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
            const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
            for (uint32_t i = lo; i < hi; i++) lh[(ck[i] >> sh) & 0xFFu]++;
        };
        if (np == 1u) h_fn(0u);
        else dispatch_apply(np, dq, h_fn);

        uint32_t sum = 0u;
        for (uint32_t b = 0u; b < 256u; b++) {
            for (uint32_t p = 0u; p < np; p++) {
                uint32_t c = hist[p][b];
                hist[p][b] = sum;
                sum += c;
            }
        }
        void (^sc_fn)(size_t) = ^(size_t pid) {
            uint32_t *lh = hist[pid];
            const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
            const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
            for (uint32_t i = lo; i < hi; i++) {
                uint32_t k = ck[i];
                uint32_t d = lh[(k >> sh) & 0xFFu]++;
                nk[d] = k;
                nv[d] = cv[i];
            }
        };
        if (np == 1u) sc_fn(0u);
        else dispatch_apply(np, dq, sc_fn);
        uint32_t *tk = ck; ck = nk; nk = tk;
        uint32_t *tv = cv; cv = nv; nv = tv;
    }

    memset(cr_out, 0, (size_t)ncells * 2u * sizeof(uint32_t));
    void (^reo_fn)(size_t) = ^(size_t pid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
        const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t src = cv[i];
            pm_out[4u * i + 0u] = pm_in[4u * src + 0u];
            pm_out[4u * i + 1u] = pm_in[4u * src + 1u];
            pm_out[4u * i + 2u] = pm_in[4u * src + 2u];
            pm_out[4u * i + 3u] = pm_in[4u * src + 3u];
            if (vel_in && vel_out) {
                vel_out[4u * i + 0u] = vel_in[4u * src + 0u];
                vel_out[4u * i + 1u] = vel_in[4u * src + 1u];
                vel_out[4u * i + 2u] = vel_in[4u * src + 2u];
                vel_out[4u * i + 3u] = 0.0f;
            }
            if (orig_out) orig_out[i] = id_in ? id_in[src] : src;
            uint32_t mk = ck[i];
            if (i == 0u || ck[i - 1u] != mk) {
                uint32_t cid = (svs_compact3(mk >> 2u) * ny +
                                svs_compact3(mk >> 1u)) *
                                   nx +
                               svs_compact3(mk);
                cr_out[2u * cid] = i;
            }
            if (i + 1u == n || ck[i + 1u] != mk) {
                uint32_t cid = (svs_compact3(mk >> 2u) * ny +
                                svs_compact3(mk >> 1u)) *
                                   nx +
                               svs_compact3(mk);
                cr_out[2u * cid + 1u] = i + 1u;
            }
        }
    };
    if (np == 1u) reo_fn(0u);
    else dispatch_apply(np, dq, reo_fn);
}

static inline float svs_tait_f32(float rho, float inv_rho0, float B, float gam,
                                 int allow_neg)
{
    float r = rho * inv_rho0;
    if (r < 0.0f) r = 0.0f;
    float p;
    if (gam == 7.0f) {
        float r2 = r * r;
        float r4 = r2 * r2;
        p = B * (r4 * r2 * r - 1.0f);
    } else {
        p = B * (powf(r, gam) - 1.0f);
    }
    if (!allow_neg && p < 0.0f) p = 0.0f;
    return p;
}

static void base_density_cpu(sph_vs_state *st, const float *pm,
                             const uint32_t *cr, float *rho_out,
                             float *pres_out, int use_vforce, int threads)
{
    const uint32_t n = st->n;
    const uint32_t nx = st->grid.nx, ny = st->grid.ny, nz = st->grid.nz;
    const float ox = st->grid.origin_x, oy = st->grid.origin_y,
                oz = st->grid.origin_z;
    const float inv_cs = 1.0f / st->grid.cell_size;
    const float h = st->dp.h, h2 = h * h, inv_h = 1.0f / h;
    const float sig3 = (float)(21.0 / (2.0 * SVS_PI * (double)h * h * h));
    const float rho0 = st->dp.rest_density, inv_rho0 = 1.0f / rho0;
    const float gam = st->dp.gamma > 0.0f ? st->dp.gamma : 7.0f;
    const float B = (rho0 * st->dp.sound_speed * st->dp.sound_speed) / gam;
    const int allow_neg = (st->dp.flags & BM_SPH_FLAG_ALLOW_NEG_PRESSURE) != 0u;
    const uint32_t np = threads > 1 ? SVS_CPU_THREADS : 1u;
    float *vf_all = st->sc_vf;

    void (^fn)(size_t) = ^(size_t pid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
        const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
        float *r2b = vf_all + pid * (SVS_VFORCE_CHUNK * 16u);
        float *rb = r2b + SVS_VFORCE_CHUNK;
        float *mb = rb + SVS_VFORCE_CHUNK;
        for (uint32_t i = lo; i < hi; i++) {
            float px = pm[4u * i], py = pm[4u * i + 1u], pz = pm[4u * i + 2u];
            uint32_t cx, cy, cz;
            svs_cell_coords_f32(px, py, pz, ox, oy, oz, inv_cs, nx, ny, nz, &cx,
                                &cy, &cz);
            uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                     x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
            uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                     y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
            uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                     z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
            float acc = 0.0f;
            if (use_vforce) {
                uint32_t cnt = 0u;
                for (uint32_t gz = z0; gz <= z1; gz++) {
                    for (uint32_t gy = y0; gy <= y1; gy++) {
                        uint32_t yb = (gz * ny + gy) * nx;
                        for (uint32_t gx = x0; gx <= x1; gx++) {
                            uint32_t cid = yb + gx;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                float dx = px - pm[4u * j];
                                float dy = py - pm[4u * j + 1u];
                                float dz = pz - pm[4u * j + 2u];
                                float r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 < h2) {
                                    r2b[cnt] = r2;
                                    mb[cnt] = pm[4u * j + 3u];
                                    cnt++;
                                    if (cnt == SVS_VFORCE_CHUNK) {
                                        int ci = (int)cnt;
                                        vvsqrtf(rb, r2b, &ci);
                                        for (uint32_t k = 0u; k < cnt; k++) {
                                            float q = rb[k] * inv_h;
                                            float omq = 1.0f - q;
                                            float omq2 = omq * omq;
                                            acc += mb[k] * (omq2 * omq2) *
                                                   (4.0f * q + 1.0f);
                                        }
                                        cnt = 0u;
                                    }
                                }
                            }
                        }
                    }
                }
                if (cnt > 0u) {
                    int ci = (int)cnt;
                    vvsqrtf(rb, r2b, &ci);
                    for (uint32_t k = 0u; k < cnt; k++) {
                        float q = rb[k] * inv_h;
                        float omq = 1.0f - q;
                        float omq2 = omq * omq;
                        acc += mb[k] * (omq2 * omq2) * (4.0f * q + 1.0f);
                    }
                }
            } else {
                for (uint32_t gz = z0; gz <= z1; gz++) {
                    for (uint32_t gy = y0; gy <= y1; gy++) {
                        uint32_t yb = (gz * ny + gy) * nx;
                        for (uint32_t gx = x0; gx <= x1; gx++) {
                            uint32_t cid = yb + gx;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                float dx = px - pm[4u * j];
                                float dy = py - pm[4u * j + 1u];
                                float dz = pz - pm[4u * j + 2u];
                                float r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 < h2) {
                                    float q = sqrtf(r2) * inv_h;
                                    float omq = 1.0f - q;
                                    float omq2 = omq * omq;
                                    acc += pm[4u * j + 3u] * (omq2 * omq2) *
                                           (4.0f * q + 1.0f);
                                }
                            }
                        }
                    }
                }
            }
            float rho = acc * sig3;
            rho_out[i] = rho;
            if (pres_out) {
                pres_out[i] = svs_tait_f32(rho, inv_rho0, B, gam, allow_neg);
            }
        }
    };
    if (np == 1u) fn(0u);
    else dispatch_apply(np,
                        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                        fn);
}

static void base_forces_cpu(sph_vs_state *st, const float *pm, const float *vel,
                            const float *rho, const float *pres,
                            const uint32_t *cr, float *acc_out,
                            const bm_sph_forces_params *fp, int use_vforce,
                            int threads)
{
    const uint32_t n = st->n;
    const uint32_t nx = st->grid.nx, ny = st->grid.ny, nz = st->grid.nz;
    const float ox = st->grid.origin_x, oy = st->grid.origin_y,
                oz = st->grid.origin_z;
    const float inv_cs = 1.0f / st->grid.cell_size;
    const float h = fp->h, h2 = h * h, inv_h = 1.0f / h;
    const double hd = (double)h;
    const float gs = (float)(-210.0 / (SVS_PI * hd * hd * hd * hd * hd));
    const float coh_s = (float)(32.0 / (SVS_PI * hd * hd * hd));
    const float eps_v = 0.01f * h2;
    const float visc = fp->viscosity;
    const float alpha_ch = fp->alpha_visc * fp->sound_speed * h;
    const float st_g = fp->surface_tension;
    const float two_rho0 = 2.0f * fp->rest_density;
    const int do_pres = (pres != NULL);
    const int do_st = (st_g > 0.0f);
    const uint32_t np = threads > 1 ? SVS_CPU_THREADS : 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    float *nrm = st->sc_nrm;
    float *vf_all = st->sc_vf;

    if (do_st) {
        void (^nfn)(size_t) = ^(size_t pid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
            const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
            for (uint32_t i = lo; i < hi; i++) {
                float px = pm[4u * i], py = pm[4u * i + 1u],
                      pz = pm[4u * i + 2u];
                uint32_t cx, cy, cz;
                svs_cell_coords_f32(px, py, pz, ox, oy, oz, inv_cs, nx, ny, nz,
                                    &cx, &cy, &cz);
                uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                         x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
                uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                         y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
                uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                         z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
                float nxa = 0.0f, nya = 0.0f, nza = 0.0f;
                for (uint32_t gz = z0; gz <= z1; gz++) {
                    for (uint32_t gy = y0; gy <= y1; gy++) {
                        uint32_t yb = (gz * ny + gy) * nx;
                        for (uint32_t gx = x0; gx <= x1; gx++) {
                            uint32_t cid = yb + gx;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                float dx = px - pm[4u * j];
                                float dy = py - pm[4u * j + 1u];
                                float dz = pz - pm[4u * j + 2u];
                                float r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 > 0.0f && r2 < h2) {
                                    float q = sqrtf(r2) * inv_h;
                                    float omq = 1.0f - q;
                                    float dw = gs * omq * omq * omq;
                                    float fac = (pm[4u * j + 3u] / rho[j]) * dw;
                                    nxa += fac * dx;
                                    nya += fac * dy;
                                    nza += fac * dz;
                                }
                            }
                        }
                    }
                }
                nrm[4u * i + 0u] = h * nxa;
                nrm[4u * i + 1u] = h * nya;
                nrm[4u * i + 2u] = h * nza;
                nrm[4u * i + 3u] = 0.0f;
            }
        };
        if (np == 1u) nfn(0u);
        else dispatch_apply(np, dq, nfn);
    }

    void (^ffn)(size_t) = ^(size_t pid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
        const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
        float *r2b = vf_all + pid * (SVS_VFORCE_CHUNK * 16u);
        float *rb = r2b + SVS_VFORCE_CHUNK;
        float *dxb = rb + SVS_VFORCE_CHUNK;
        float *dyb = dxb + SVS_VFORCE_CHUNK;
        float *dzb = dyb + SVS_VFORCE_CHUNK;
        uint32_t *jb = (uint32_t *)(dzb + SVS_VFORCE_CHUNK);
        for (uint32_t i = lo; i < hi; i++) {
            float px = pm[4u * i], py = pm[4u * i + 1u], pz = pm[4u * i + 2u],
                  mi = pm[4u * i + 3u];
            float vx = vel[4u * i], vy = vel[4u * i + 1u],
                  vz = vel[4u * i + 2u];
            float ri = rho[i], inv_ri = 1.0f / ri;
            float pr2_i = do_pres ? (pres[i] * inv_ri * inv_ri) : 0.0f;
            float nix = do_st ? nrm[4u * i + 0u] : 0.0f;
            float niy = do_st ? nrm[4u * i + 1u] : 0.0f;
            float niz = do_st ? nrm[4u * i + 2u] : 0.0f;
            uint32_t cx, cy, cz;
            svs_cell_coords_f32(px, py, pz, ox, oy, oz, inv_cs, nx, ny, nz, &cx,
                                &cy, &cz);
            uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                     x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
            uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                     y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
            uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                     z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
            float ax = fp->gx, ay = fp->gy, az = fp->gz;

            if (use_vforce) {
                uint32_t cnt = 0u;
                for (uint32_t gz = z0; gz <= z1; gz++) {
                    for (uint32_t gy = y0; gy <= y1; gy++) {
                        uint32_t yb = (gz * ny + gy) * nx;
                        for (uint32_t gx = x0; gx <= x1; gx++) {
                            uint32_t cid = yb + gx;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                float dx = px - pm[4u * j];
                                float dy = py - pm[4u * j + 1u];
                                float dz = pz - pm[4u * j + 2u];
                                float r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 > 0.0f && r2 < h2) {
                                    r2b[cnt] = r2;
                                    dxb[cnt] = dx;
                                    dyb[cnt] = dy;
                                    dzb[cnt] = dz;
                                    jb[cnt] = j;
                                    cnt++;
                                    if (cnt == SVS_VFORCE_CHUNK) {
                                        int ci = (int)cnt;
                                        vvsqrtf(rb, r2b, &ci);
                                        for (uint32_t k = 0u; k < cnt; k++) {
                                            uint32_t jj = jb[k];
                                            float r = rb[k], r2k = r2b[k];
                                            float dxk = dxb[k], dyk = dyb[k],
                                                  dzk = dzb[k];
                                            float rj = rho[jj],
                                                  mj = pm[4u * jj + 3u];
                                            float inv_rj = 1.0f / rj;
                                            float q = r * inv_h;
                                            float omq = 1.0f - q;
                                            float dw = gs * omq * omq * omq;
                                            float radial = 0.0f;
                                            if (do_pres) {
                                                float pr2_j = pres[jj] * inv_rj *
                                                              inv_rj;
                                                radial -=
                                                    mj * (pr2_i + pr2_j) * dw;
                                            }
                                            if (visc > 0.0f ||
                                                alpha_ch > 0.0f) {
                                                float dvx = vx - vel[4u * jj];
                                                float dvy =
                                                    vy - vel[4u * jj + 1u];
                                                float dvz =
                                                    vz - vel[4u * jj + 2u];
                                                if (visc > 0.0f) {
                                                    float vf =
                                                        visc * mj *
                                                        (inv_ri + inv_rj) *
                                                        ((r2k * dw) /
                                                         (r2k + eps_v));
                                                    ax += vf * dvx;
                                                    ay += vf * dvy;
                                                    az += vf * dvz;
                                                }
                                                if (alpha_ch > 0.0f) {
                                                    float vr = dvx * dxk +
                                                               dvy * dyk +
                                                               dvz * dzk;
                                                    if (vr < 0.0f) {
                                                        float rbar =
                                                            0.5f * (ri + rj);
                                                        float pi_ij =
                                                            -(alpha_ch * vr) /
                                                            (rbar *
                                                             (r2k + eps_v));
                                                        radial -=
                                                            mj * pi_ij * dw;
                                                    }
                                                }
                                            }
                                            if (do_st) {
                                                float kij =
                                                    two_rho0 / (ri + rj);
                                                float t = (omq * omq * omq) *
                                                          (q * q * q);
                                                float cv =
                                                    coh_s *
                                                    (q <= 0.5f
                                                         ? (2.0f * t -
                                                            1.0f / 64.0f)
                                                         : t);
                                                float coh =
                                                    -kij * st_g * mj * cv;
                                                radial += coh / r;
                                                float cf =
                                                    -kij * st_g *
                                                    ((2.0f * mj) / (mi + mj));
                                                ax += cf * (nix - nrm[4u * jj]);
                                                ay += cf * (niy -
                                                            nrm[4u * jj + 1u]);
                                                az += cf * (niz -
                                                            nrm[4u * jj + 2u]);
                                            }
                                            ax += radial * dxk;
                                            ay += radial * dyk;
                                            az += radial * dzk;
                                        }
                                        cnt = 0u;
                                    }
                                }
                            }
                        }
                    }
                }
                if (cnt > 0u) {
                    int ci = (int)cnt;
                    vvsqrtf(rb, r2b, &ci);
                    for (uint32_t k = 0u; k < cnt; k++) {
                        uint32_t jj = jb[k];
                        float r = rb[k], r2k = r2b[k];
                        float dxk = dxb[k], dyk = dyb[k], dzk = dzb[k];
                        float rj = rho[jj], mj = pm[4u * jj + 3u];
                        float inv_rj = 1.0f / rj;
                        float q = r * inv_h;
                        float omq = 1.0f - q;
                        float dw = gs * omq * omq * omq;
                        float radial = 0.0f;
                        if (do_pres) {
                            float pr2_j = pres[jj] * inv_rj * inv_rj;
                            radial -= mj * (pr2_i + pr2_j) * dw;
                        }
                        if (visc > 0.0f || alpha_ch > 0.0f) {
                            float dvx = vx - vel[4u * jj];
                            float dvy = vy - vel[4u * jj + 1u];
                            float dvz = vz - vel[4u * jj + 2u];
                            if (visc > 0.0f) {
                                float vf = visc * mj * (inv_ri + inv_rj) *
                                           ((r2k * dw) / (r2k + eps_v));
                                ax += vf * dvx;
                                ay += vf * dvy;
                                az += vf * dvz;
                            }
                            if (alpha_ch > 0.0f) {
                                float vr = dvx * dxk + dvy * dyk + dvz * dzk;
                                if (vr < 0.0f) {
                                    float rbar = 0.5f * (ri + rj);
                                    float pi_ij = -(alpha_ch * vr) /
                                                  (rbar * (r2k + eps_v));
                                    radial -= mj * pi_ij * dw;
                                }
                            }
                        }
                        if (do_st) {
                            float kij = two_rho0 / (ri + rj);
                            float t = (omq * omq * omq) * (q * q * q);
                            float cv = coh_s *
                                       (q <= 0.5f ? (2.0f * t - 1.0f / 64.0f)
                                                  : t);
                            float coh = -kij * st_g * mj * cv;
                            radial += coh / r;
                            float cf = -kij * st_g * ((2.0f * mj) / (mi + mj));
                            ax += cf * (nix - nrm[4u * jj]);
                            ay += cf * (niy - nrm[4u * jj + 1u]);
                            az += cf * (niz - nrm[4u * jj + 2u]);
                        }
                        ax += radial * dxk;
                        ay += radial * dyk;
                        az += radial * dzk;
                    }
                }
            } else {
                for (uint32_t gz = z0; gz <= z1; gz++) {
                    for (uint32_t gy = y0; gy <= y1; gy++) {
                        uint32_t yb = (gz * ny + gy) * nx;
                        for (uint32_t gx = x0; gx <= x1; gx++) {
                            uint32_t cid = yb + gx;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                float dx = px - pm[4u * j];
                                float dy = py - pm[4u * j + 1u];
                                float dz = pz - pm[4u * j + 2u];
                                float r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 > 0.0f && r2 < h2) {
                                    float rj = rho[j], mj = pm[4u * j + 3u];
                                    float inv_rj = 1.0f / rj;
                                    float r = sqrtf(r2), q = r * inv_h;
                                    float omq = 1.0f - q;
                                    float dw = gs * omq * omq * omq;
                                    float radial = 0.0f;
                                    if (do_pres) {
                                        float pr2_j =
                                            pres[j] * inv_rj * inv_rj;
                                        radial -= mj * (pr2_i + pr2_j) * dw;
                                    }
                                    if (visc > 0.0f || alpha_ch > 0.0f) {
                                        float dvx = vx - vel[4u * j];
                                        float dvy = vy - vel[4u * j + 1u];
                                        float dvz = vz - vel[4u * j + 2u];
                                        if (visc > 0.0f) {
                                            float vf = visc * mj *
                                                       (inv_ri + inv_rj) *
                                                       ((r2 * dw) /
                                                        (r2 + eps_v));
                                            ax += vf * dvx;
                                            ay += vf * dvy;
                                            az += vf * dvz;
                                        }
                                        if (alpha_ch > 0.0f) {
                                            float vr =
                                                dvx * dx + dvy * dy + dvz * dz;
                                            if (vr < 0.0f) {
                                                float rbar = 0.5f * (ri + rj);
                                                float pi_ij =
                                                    -(alpha_ch * vr) /
                                                    (rbar * (r2 + eps_v));
                                                radial -= mj * pi_ij * dw;
                                            }
                                        }
                                    }
                                    if (do_st) {
                                        float kij = two_rho0 / (ri + rj);
                                        float t = (omq * omq * omq) * (q * q * q);
                                        float cv =
                                            coh_s *
                                            (q <= 0.5f
                                                 ? (2.0f * t - 1.0f / 64.0f)
                                                 : t);
                                        float coh = -kij * st_g * mj * cv;
                                        radial += coh / r;
                                        float cf = -kij * st_g *
                                                   ((2.0f * mj) / (mi + mj));
                                        ax += cf * (nix - nrm[4u * j]);
                                        ay += cf * (niy - nrm[4u * j + 1u]);
                                        az += cf * (niz - nrm[4u * j + 2u]);
                                    }
                                    ax += radial * dx;
                                    ay += radial * dy;
                                    az += radial * dz;
                                }
                            }
                        }
                    }
                }
            }
            acc_out[4u * i + 0u] = ax;
            acc_out[4u * i + 1u] = ay;
            acc_out[4u * i + 2u] = az;
            acc_out[4u * i + 3u] = 0.0f;
        }
    };
    if (np == 1u) ffn(0u);
    else dispatch_apply(np, dq, ffn);
}

static inline void svs_apply_bounds_f32(float *px, float *py, float *pz,
                                        float *vx, float *vy, float *vz,
                                        const bm_sph_bounds *b)
{
    float e = b->restitution, damp = 1.0f - b->wall_friction;
    if (*px < b->min_x) {
        *px = b->min_x;
        if (*vx < 0.0f) *vx = -e * (*vx);
        *vy *= damp; *vz *= damp;
    } else if (*px > b->max_x) {
        *px = b->max_x;
        if (*vx > 0.0f) *vx = -e * (*vx);
        *vy *= damp; *vz *= damp;
    }
    if (*py < b->min_y) {
        *py = b->min_y;
        if (*vy < 0.0f) *vy = -e * (*vy);
        *vx *= damp; *vz *= damp;
    } else if (*py > b->max_y) {
        *py = b->max_y;
        if (*vy > 0.0f) *vy = -e * (*vy);
        *vx *= damp; *vz *= damp;
    }
    if (*pz < b->min_z) {
        *pz = b->min_z;
        if (*vz < 0.0f) *vz = -e * (*vz);
        *vx *= damp; *vy *= damp;
    } else if (*pz > b->max_z) {
        *pz = b->max_z;
        if (*vz > 0.0f) *vz = -e * (*vz);
        *vx *= damp; *vy *= damp;
    }
}

static void base_wcsph_cpu(sph_vs_state *st, int use_vforce, int threads)
{
    const uint32_t n = st->n;
    const uint32_t np = threads > 1 ? SVS_CPU_THREADS : 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const float dt = st->wp.dt;
    const bm_sph_bounds b = st->bounds;

    const float *cur_p = st->b_pm_in, *cur_v = st->b_vel_in;
    const uint32_t *cur_id = NULL;
    float *dst_p = st->sc_pos_a, *dst_v = st->sc_vel_a;
    uint32_t *dst_id = st->sc_id_a;

    for (uint32_t sub = 0u; sub < st->wp.n_substeps; sub++) {
        base_build_grid_cpu(st, cur_p, cur_v, cur_id, dst_p, dst_v, dst_id,
                            st->sc_cr, threads);
        base_density_cpu(st, dst_p, st->sc_cr, st->sc_rho, st->sc_pres,
                         use_vforce, threads);
        base_forces_cpu(st, dst_p, dst_v, st->sc_rho, st->sc_pres, st->sc_cr,
                        st->sc_acc, &st->fp, use_vforce, threads);
        float *p_io = dst_p, *v_io = dst_v, *acc_s = st->sc_acc;
        void (^int_fn)(size_t) = ^(size_t pid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
            const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
            for (uint32_t i = lo; i < hi; i++) {
                float px = p_io[4u * i], py = p_io[4u * i + 1u],
                      pz = p_io[4u * i + 2u];
                float vx = v_io[4u * i] + dt * acc_s[4u * i];
                float vy = v_io[4u * i + 1u] + dt * acc_s[4u * i + 1u];
                float vz = v_io[4u * i + 2u] + dt * acc_s[4u * i + 2u];
                px += dt * vx; py += dt * vy; pz += dt * vz;
                svs_apply_bounds_f32(&px, &py, &pz, &vx, &vy, &vz, &b);
                p_io[4u * i + 0u] = px;
                p_io[4u * i + 1u] = py;
                p_io[4u * i + 2u] = pz;
                v_io[4u * i + 0u] = vx;
                v_io[4u * i + 1u] = vy;
                v_io[4u * i + 2u] = vz;
                v_io[4u * i + 3u] = 0.0f;
            }
        };
        if (np == 1u) int_fn(0u);
        else dispatch_apply(np, dq, int_fn);

        cur_p = dst_p; cur_v = dst_v; cur_id = dst_id;
        dst_p = (dst_p == st->sc_pos_a) ? st->sc_pos_b : st->sc_pos_a;
        dst_v = (dst_v == st->sc_vel_a) ? st->sc_vel_b : st->sc_vel_a;
        dst_id = (dst_id == st->sc_id_a) ? st->sc_id_b : st->sc_id_a;
    }

    float *po = st->b_pm_out, *vo = st->b_vel_out, *ro = st->b_rho_out;
    uint32_t *oo = st->b_orig_out;
    float *rs = st->sc_rho;
    void (^sc_fn)(size_t) = ^(size_t pid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
        const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t dst = cur_id[i];
            for (uint32_t c = 0u; c < 4u; c++) {
                po[4u * dst + c] = cur_p[4u * i + c];
                vo[4u * dst + c] = cur_v[4u * i + c];
            }
            if (ro) ro[dst] = rs[i];
            if (oo) oo[dst] = dst;
        }
    };
    if (np == 1u) sc_fn(0u);
    else dispatch_apply(np, dq, sc_fn);
}

static void base_dfsph_da_cpu(sph_vs_state *st, const float *pm,
                              const uint32_t *cr, float *rho_out,
                              float *inv_d_out, int use_vforce, int threads)
{
    const uint32_t n = st->n;
    const uint32_t nx = st->grid.nx, ny = st->grid.ny, nz = st->grid.nz;
    const float ox = st->grid.origin_x, oy = st->grid.origin_y,
                oz = st->grid.origin_z;
    const float inv_cs = 1.0f / st->grid.cell_size;
    const float h = st->dfp.h, h2 = h * h, inv_h = 1.0f / h;
    const double hd = (double)h;
    const float sig3 = (float)(21.0 / (2.0 * SVS_PI * hd * hd * hd));
    const float gs = (float)(-210.0 / (SVS_PI * hd * hd * hd * hd * hd));
    const float rh = st->dfp.rest_density / h;
    const float eps_a = 1.0e-6f * rh * rh;
    const uint32_t np = threads > 1 ? SVS_CPU_THREADS : 1u;
    float *vf_all = st->sc_vf;

    void (^fn)(size_t) = ^(size_t pid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
        const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
        float *r2b = vf_all + pid * (SVS_VFORCE_CHUNK * 16u);
        float *rb = r2b + SVS_VFORCE_CHUNK;
        float *dxb = rb + SVS_VFORCE_CHUNK;
        float *dyb = dxb + SVS_VFORCE_CHUNK;
        float *dzb = dyb + SVS_VFORCE_CHUNK;
        float *mb = dzb + SVS_VFORCE_CHUNK;
        for (uint32_t i = lo; i < hi; i++) {
            float px = pm[4u * i], py = pm[4u * i + 1u], pz = pm[4u * i + 2u],
                  mi = pm[4u * i + 3u];
            uint32_t cx, cy, cz;
            svs_cell_coords_f32(px, py, pz, ox, oy, oz, inv_cs, nx, ny, nz, &cx,
                                &cy, &cz);
            uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                     x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
            uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                     y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
            uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                     z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
            float rsum = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f, sum2 = 0.0f;
            if (use_vforce) {
                uint32_t cnt = 0u;
                for (uint32_t cz_i = z0; cz_i <= z1; cz_i++) {
                    for (uint32_t cy_i = y0; cy_i <= y1; cy_i++) {
                        uint32_t yb = (cz_i * ny + cy_i) * nx;
                        for (uint32_t cx_i = x0; cx_i <= x1; cx_i++) {
                            uint32_t cid = yb + cx_i;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                float dx = px - pm[4u * j];
                                float dy = py - pm[4u * j + 1u];
                                float dz = pz - pm[4u * j + 2u];
                                float r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 < h2) {
                                    r2b[cnt] = r2;
                                    dxb[cnt] = dx;
                                    dyb[cnt] = dy;
                                    dzb[cnt] = dz;
                                    mb[cnt] = pm[4u * j + 3u];
                                    cnt++;
                                    if (cnt == SVS_VFORCE_CHUNK) {
                                        int ci = (int)cnt;
                                        vvsqrtf(rb, r2b, &ci);
                                        for (uint32_t k = 0u; k < cnt; k++) {
                                            float q = rb[k] * inv_h;
                                            float omq = 1.0f - q;
                                            float omq2 = omq * omq;
                                            float omq3 = omq2 * omq;
                                            float mj = mb[k];
                                            rsum += mj * (omq3 * omq) *
                                                    (4.0f * q + 1.0f);
                                            if (r2b[k] > 0.0f) {
                                                float dw = gs * omq3;
                                                float mdw = mj * dw;
                                                gx += mdw * dxb[k];
                                                gy += mdw * dyb[k];
                                                gz += mdw * dzb[k];
                                                sum2 += mi * mj *
                                                        (dw * dw * r2b[k]);
                                            }
                                        }
                                        cnt = 0u;
                                    }
                                }
                            }
                        }
                    }
                }
                if (cnt > 0u) {
                    int ci = (int)cnt;
                    vvsqrtf(rb, r2b, &ci);
                    for (uint32_t k = 0u; k < cnt; k++) {
                        float q = rb[k] * inv_h;
                        float omq = 1.0f - q;
                        float omq2 = omq * omq;
                        float omq3 = omq2 * omq;
                        float mj = mb[k];
                        rsum += mj * (omq3 * omq) * (4.0f * q + 1.0f);
                        if (r2b[k] > 0.0f) {
                            float dw = gs * omq3;
                            float mdw = mj * dw;
                            gx += mdw * dxb[k];
                            gy += mdw * dyb[k];
                            gz += mdw * dzb[k];
                            sum2 += mi * mj * (dw * dw * r2b[k]);
                        }
                    }
                }
            } else {
                for (uint32_t cz_i = z0; cz_i <= z1; cz_i++) {
                    for (uint32_t cy_i = y0; cy_i <= y1; cy_i++) {
                        uint32_t yb = (cz_i * ny + cy_i) * nx;
                        for (uint32_t cx_i = x0; cx_i <= x1; cx_i++) {
                            uint32_t cid = yb + cx_i;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                float dx = px - pm[4u * j];
                                float dy = py - pm[4u * j + 1u];
                                float dz = pz - pm[4u * j + 2u];
                                float r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 < h2) {
                                    float mj = pm[4u * j + 3u];
                                    float q = sqrtf(r2) * inv_h;
                                    float omq = 1.0f - q;
                                    float omq2 = omq * omq;
                                    float omq3 = omq2 * omq;
                                    rsum +=
                                        mj * (omq3 * omq) * (4.0f * q + 1.0f);
                                    if (r2 > 0.0f) {
                                        float dw = gs * omq3;
                                        float mdw = mj * dw;
                                        gx += mdw * dx;
                                        gy += mdw * dy;
                                        gz += mdw * dz;
                                        sum2 += mi * mj * (dw * dw * r2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            float rho = rsum * sig3;
            float D = gx * gx + gy * gy + gz * gz + sum2;
            rho_out[i] = rho;
            inv_d_out[i] = (D > eps_a) ? (1.0f / D) : 0.0f;
        }
    };
    if (np == 1u) fn(0u);
    else dispatch_apply(np,
                        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                        fn);
}

static void base_dfsph_jacobi_cpu(sph_vs_state *st, const float *pm, float *vel,
                                  const float *rho, const float *inv_d,
                                  const uint32_t *cr, float *kbuf, float eta,
                                  uint32_t max_it, int is_div, int threads)
{
    const uint32_t n = st->n;
    const uint32_t nx = st->grid.nx, ny = st->grid.ny, nz = st->grid.nz;
    const float ox = st->grid.origin_x, oy = st->grid.origin_y,
                oz = st->grid.origin_z;
    const float inv_cs = 1.0f / st->grid.cell_size;
    const float h = st->dfp.h, h2 = h * h, inv_h = 1.0f / h;
    const double hd = (double)h;
    const float gs = (float)(-210.0 / (SVS_PI * hd * hd * hd * hd * hd));
    const float dt = st->dfp.dt, inv_dt = 1.0f / dt, inv_dt2 = inv_dt * inv_dt;
    const float rho0 = st->dfp.rest_density, inv_rho0 = 1.0f / rho0;
    const float omega = st->dfp.omega > 0.0f ? st->dfp.omega : 0.5f;
    const int fixed_it =
        (st->dfp.flags & BM_SPH_FLAG_DFSPH_FIXED_ITERS) != 0u;
    const uint32_t np = threads > 1 ? SVS_CPU_THREADS : 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    float pmax[SVS_CPU_THREADS];
    float *pmax_p = pmax;

    for (uint32_t it = 0u; it < max_it; it++) {
        void (^kfn)(size_t) = ^(size_t pid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
            const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
            float lmax = 0.0f;
            for (uint32_t i = lo; i < hi; i++) {
                float px = pm[4u * i], py = pm[4u * i + 1u],
                      pz = pm[4u * i + 2u];
                float vx = vel[4u * i], vy = vel[4u * i + 1u],
                      vz = vel[4u * i + 2u];
                uint32_t cx, cy, cz;
                svs_cell_coords_f32(px, py, pz, ox, oy, oz, inv_cs, nx, ny, nz,
                                    &cx, &cy, &cz);
                uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                         x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
                uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                         y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
                uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                         z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
                float dr = 0.0f;
                for (uint32_t cz_i = z0; cz_i <= z1; cz_i++) {
                    for (uint32_t cy_i = y0; cy_i <= y1; cy_i++) {
                        uint32_t yb = (cz_i * ny + cy_i) * nx;
                        for (uint32_t cx_i = x0; cx_i <= x1; cx_i++) {
                            uint32_t cid = yb + cx_i;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                float dx = px - pm[4u * j];
                                float dy = py - pm[4u * j + 1u];
                                float dz = pz - pm[4u * j + 2u];
                                float r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 > 0.0f && r2 < h2) {
                                    float q = sqrtf(r2) * inv_h;
                                    float omq = 1.0f - q;
                                    float dw = gs * omq * omq * omq;
                                    float dvx = vx - vel[4u * j];
                                    float dvy = vy - vel[4u * j + 1u];
                                    float dvz = vz - vel[4u * j + 2u];
                                    dr += pm[4u * j + 3u] * dw *
                                          (dvx * dx + dvy * dy + dvz * dz);
                                }
                            }
                        }
                    }
                }
                float re = 0.0f, ki = 0.0f;
                if (!is_div) {
                    float er = rho[i] + dt * dr - rho0;
                    if (er < 0.0f) er = 0.0f;
                    re = er * inv_rho0;
                    ki = omega * er * inv_dt2 * inv_d[i];
                } else {
                    float ed = dr > 0.0f ? dr : 0.0f;
                    re = (dt * ed) * inv_rho0;
                    ki = omega * ed * inv_dt * inv_d[i];
                }
                if (re > lmax) lmax = re;
                kbuf[i] = ki;
            }
            pmax_p[pid] = lmax;
        };
        if (np == 1u) kfn(0u);
        else dispatch_apply(np, dq, kfn);
        float gmax = 0.0f;
        for (uint32_t t = 0u; t < np; t++)
            if (pmax[t] > gmax) gmax = pmax[t];
        if (!fixed_it && gmax <= eta) break;

        void (^afn)(size_t) = ^(size_t pid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
            const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
            for (uint32_t i = lo; i < hi; i++) {
                float px = pm[4u * i], py = pm[4u * i + 1u],
                      pz = pm[4u * i + 2u];
                float ki = kbuf[i];
                uint32_t cx, cy, cz;
                svs_cell_coords_f32(px, py, pz, ox, oy, oz, inv_cs, nx, ny, nz,
                                    &cx, &cy, &cz);
                uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                         x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
                uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                         y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
                uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                         z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
                float ax = 0.0f, ay = 0.0f, az = 0.0f;
                for (uint32_t cz_i = z0; cz_i <= z1; cz_i++) {
                    for (uint32_t cy_i = y0; cy_i <= y1; cy_i++) {
                        uint32_t yb = (cz_i * ny + cy_i) * nx;
                        for (uint32_t cx_i = x0; cx_i <= x1; cx_i++) {
                            uint32_t cid = yb + cx_i;
                            for (uint32_t j = cr[2u * cid];
                                 j < cr[2u * cid + 1u]; j++) {
                                float ks = ki + kbuf[j];
                                if (ks == 0.0f) continue;
                                float dx = px - pm[4u * j];
                                float dy = py - pm[4u * j + 1u];
                                float dz = pz - pm[4u * j + 2u];
                                float r2 = dx * dx + dy * dy + dz * dz;
                                if (r2 > 0.0f && r2 < h2) {
                                    float q = sqrtf(r2) * inv_h;
                                    float omq = 1.0f - q;
                                    float dw = gs * omq * omq * omq;
                                    float fac = pm[4u * j + 3u] * ks * dw;
                                    ax += fac * dx;
                                    ay += fac * dy;
                                    az += fac * dz;
                                }
                            }
                        }
                    }
                }
                vel[4u * i + 0u] -= dt * ax;
                vel[4u * i + 1u] -= dt * ay;
                vel[4u * i + 2u] -= dt * az;
            }
        };
        if (np == 1u) afn(0u);
        else dispatch_apply(np, dq, afn);
    }
}

static void base_dfsph_cpu(sph_vs_state *st, int use_vforce, int threads)
{
    const uint32_t n = st->n;
    const uint32_t np = threads > 1 ? SVS_CPU_THREADS : 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const float dt = st->dfp.dt;
    const bm_sph_bounds b = st->bounds;
    const float eta_d = st->dfp.eta_density > 0.0f ? st->dfp.eta_density : 1e-3f;
    const float eta_v = st->dfp.eta_div > 0.0f ? st->dfp.eta_div : 1e-3f;
    const uint32_t max_di = st->dfp.max_dens_iters ? st->dfp.max_dens_iters : 20u;
    const uint32_t max_vi = st->dfp.max_div_iters ? st->dfp.max_div_iters : 15u;

    const float *cur_p = st->b_pm_in, *cur_v = st->b_vel_in;
    const uint32_t *cur_id = NULL;
    float *dst_p = st->sc_pos_a, *dst_v = st->sc_vel_a;
    uint32_t *dst_id = st->sc_id_a;

    for (uint32_t sub = 0u; sub < st->dfp.n_substeps; sub++) {
        base_build_grid_cpu(st, cur_p, cur_v, cur_id, dst_p, dst_v, dst_id,
                            st->sc_cr, threads);
        base_dfsph_da_cpu(st, dst_p, st->sc_cr, st->sc_rho, st->sc_inv_d,
                          use_vforce, threads);
        base_forces_cpu(st, dst_p, dst_v, st->sc_rho, NULL, st->sc_cr,
                        st->sc_acc, &st->fp, use_vforce, threads);
        float *v_io = dst_v, *acc_s = st->sc_acc;
        void (^va_fn)(size_t) = ^(size_t pid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
            const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
            for (uint32_t i = lo; i < hi; i++) {
                v_io[4u * i + 0u] += dt * acc_s[4u * i + 0u];
                v_io[4u * i + 1u] += dt * acc_s[4u * i + 1u];
                v_io[4u * i + 2u] += dt * acc_s[4u * i + 2u];
                v_io[4u * i + 3u] = 0.0f;
            }
        };
        if (np == 1u) va_fn(0u);
        else dispatch_apply(np, dq, va_fn);

        base_dfsph_jacobi_cpu(st, dst_p, dst_v, st->sc_rho, st->sc_inv_d,
                              st->sc_cr, st->sc_kbuf, eta_d, max_di, 0, threads);

        float *p_io = dst_p;
        void (^adv_fn)(size_t) = ^(size_t pid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
            const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
            for (uint32_t i = lo; i < hi; i++) {
                float px = p_io[4u * i] + dt * v_io[4u * i];
                float py = p_io[4u * i + 1u] + dt * v_io[4u * i + 1u];
                float pz = p_io[4u * i + 2u] + dt * v_io[4u * i + 2u];
                float vx = v_io[4u * i], vy = v_io[4u * i + 1u],
                      vz = v_io[4u * i + 2u];
                svs_apply_bounds_f32(&px, &py, &pz, &vx, &vy, &vz, &b);
                p_io[4u * i + 0u] = px;
                p_io[4u * i + 1u] = py;
                p_io[4u * i + 2u] = pz;
                v_io[4u * i + 0u] = vx;
                v_io[4u * i + 1u] = vy;
                v_io[4u * i + 2u] = vz;
                v_io[4u * i + 3u] = 0.0f;
            }
        };
        if (np == 1u) adv_fn(0u);
        else dispatch_apply(np, dq, adv_fn);

        cur_p = dst_p; cur_v = dst_v; cur_id = dst_id;
        dst_p = (dst_p == st->sc_pos_a) ? st->sc_pos_b : st->sc_pos_a;
        dst_v = (dst_v == st->sc_vel_a) ? st->sc_vel_b : st->sc_vel_a;
        dst_id = (dst_id == st->sc_id_a) ? st->sc_id_b : st->sc_id_a;

        base_build_grid_cpu(st, cur_p, cur_v, cur_id, dst_p, dst_v, dst_id,
                            st->sc_cr, threads);
        base_dfsph_da_cpu(st, dst_p, st->sc_cr, st->sc_rho, st->sc_inv_d,
                          use_vforce, threads);
        base_dfsph_jacobi_cpu(st, dst_p, dst_v, st->sc_rho, st->sc_inv_d,
                              st->sc_cr, st->sc_kbuf, eta_v, max_vi, 1, threads);

        cur_p = dst_p; cur_v = dst_v; cur_id = dst_id;
        dst_p = (dst_p == st->sc_pos_a) ? st->sc_pos_b : st->sc_pos_a;
        dst_v = (dst_v == st->sc_vel_a) ? st->sc_vel_b : st->sc_vel_a;
        dst_id = (dst_id == st->sc_id_a) ? st->sc_id_b : st->sc_id_a;
    }

    float *po = st->b_pm_out, *vo = st->b_vel_out, *ro = st->b_rho_out;
    uint32_t *oo = st->b_orig_out;
    float *rs = st->sc_rho;
    void (^sc_fn)(size_t) = ^(size_t pid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
        const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t dst = cur_id[i];
            for (uint32_t c = 0u; c < 4u; c++) {
                po[4u * dst + c] = cur_p[4u * i + c];
                vo[4u * dst + c] = cur_v[4u * i + c];
            }
            if (ro) ro[dst] = rs[i];
            if (oo) oo[dst] = dst;
        }
    };
    if (np == 1u) sc_fn(0u);
    else dispatch_apply(np, dq, sc_fn);
}

static void base_query_cpu(sph_vs_state *st, int use_vdsp, int threads)
{
    const uint32_t n = st->n, K = st->aux;
    const uint32_t nx = st->grid.nx, ny = st->grid.ny, nz = st->grid.nz;
    const float ox = st->grid.origin_x, oy = st->grid.origin_y,
                oz = st->grid.origin_z;
    const float inv_cs = 1.0f / st->grid.cell_size;
    const float h = st->qp.h, h2 = h * h, inv_h = 1.0f / h;
    const double hd = (double)h;
    const float sig3 = (float)(21.0 / (2.0 * SVS_PI * hd * hd * hd));
    const float *pm = st->b_pm_in, *rho = st->b_rho_in,
                *attr_in = st->b_attr_in;
    const uint32_t *cr = st->b_cr_in;
    float *attr_out = st->b_attr_out;
    uint32_t *cnt_out = st->b_cnt_out;
    const uint32_t np = threads > 1 ? SVS_CPU_THREADS : 1u;

    void (^fn)(size_t) = ^(size_t pid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * pid) / np);
        const uint32_t hi = (uint32_t)(((uint64_t)n * (pid + 1u)) / np);
        for (uint32_t i = lo; i < hi; i++) {
            float px = pm[4u * i], py = pm[4u * i + 1u], pz = pm[4u * i + 2u];
            uint32_t cx, cy, cz;
            svs_cell_coords_f32(px, py, pz, ox, oy, oz, inv_cs, nx, ny, nz, &cx,
                                &cy, &cz);
            uint32_t x0 = cx > 0u ? cx - 1u : 0u,
                     x1 = cx + 1u < nx ? cx + 1u : nx - 1u;
            uint32_t y0 = cy > 0u ? cy - 1u : 0u,
                     y1 = cy + 1u < ny ? cy + 1u : ny - 1u;
            uint32_t z0 = cz > 0u ? cz - 1u : 0u,
                     z1 = cz + 1u < nz ? cz + 1u : nz - 1u;
            float *dst = attr_out + (size_t)i * K;
            memset(dst, 0, (size_t)K * sizeof(float));
            float wsum = 0.0f;
            uint32_t cnt = 0u;
            for (uint32_t gz = z0; gz <= z1; gz++) {
                for (uint32_t gy = y0; gy <= y1; gy++) {
                    uint32_t yb = (gz * ny + gy) * nx;
                    for (uint32_t gx = x0; gx <= x1; gx++) {
                        uint32_t cid = yb + gx;
                        for (uint32_t j = cr[2u * cid]; j < cr[2u * cid + 1u];
                             j++) {
                            float dx = px - pm[4u * j];
                            float dy = py - pm[4u * j + 1u];
                            float dz = pz - pm[4u * j + 2u];
                            float r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 < h2) {
                                cnt++;
                                float q = sqrtf(r2) * inv_h;
                                float omq = 1.0f - q;
                                float omq2 = omq * omq;
                                float w = (pm[4u * j + 3u] / rho[j]) * sig3 *
                                          (omq2 * omq2) * (4.0f * q + 1.0f);
                                wsum += w;
                                const float *aj = attr_in + (size_t)j * K;
                                if (use_vdsp) {
                                    vDSP_vsma(aj, 1, &w, dst, 1, dst, 1, K);
                                } else {
                                    for (uint32_t k = 0u; k < K; k++) {
                                        dst[k] += w * aj[k];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            float inv_w = wsum > 0.0f ? (1.0f / wsum) : 0.0f;
            if (use_vdsp) {
                vDSP_vsmul(dst, 1, &inv_w, dst, 1, K);
            } else {
                for (uint32_t k = 0u; k < K; k++) dst[k] *= inv_w;
            }
            cnt_out[i] = cnt;
        }
    };
    if (np == 1u) fn(0u);
    else dispatch_apply(np,
                        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                        fn);
}

// ---------------------------------------------------------------------------
// MPSGraph Baselines (L1 / L0 / exL1 / exL0 + shared-event spin-wait)
// ---------------------------------------------------------------------------

static int build_mpsg_grid(sph_vs_state *st)
{
    @try {
        const NSInteger N = (NSInteger)st->n;
        st->mg_pm_in = svs_alloc_shared((size_t)st->n * 16u);
        st->mg_vel_in = svs_alloc_shared((size_t)st->n * 16u);
        st->mg_pm_out = svs_alloc_shared((size_t)st->n * 16u);
        st->mg_vel_out = svs_alloc_shared((size_t)st->n * 16u);
        st->mg_orig_out = svs_alloc_shared((size_t)st->n * 4u);
        st->mg_keys_out = svs_alloc_shared((size_t)st->n * 4u);
        if (!st->mg_pm_in || !st->mg_vel_in || !st->mg_pm_out ||
            !st->mg_vel_out || !st->mg_orig_out || !st->mg_keys_out) {
            return 0;
        }
        memcpy(st->mg_pm_in.contents, st->b_pm_in, (size_t)st->n * 16u);
        memcpy(st->mg_vel_in.contents, st->b_vel_in, (size_t)st->n * 16u);

        int32_t lut_data[1024];
        for (uint32_t i = 0u; i < 1024u; i++) lut_data[i] = (int32_t)svs_split3(i);

        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *pm = [g placeholderWithShape:@[ @(N), @4 ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"pm"];
        MPSGraphTensor *vl = [g placeholderWithShape:@[ @(N), @4 ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"vel"];
        MPSGraphTensor *lut =
            [g constantWithData:[NSData dataWithBytes:lut_data
                                               length:sizeof lut_data]
                          shape:@[ @1024 ]
                       dataType:MPSDataTypeInt32];

        MPSGraphTensor *x = [g squeezeTensor:[g sliceTensor:pm dimension:1 start:0 length:1 name:nil] axis:1 name:nil];
        MPSGraphTensor *y = [g squeezeTensor:[g sliceTensor:pm dimension:1 start:1 length:1 name:nil] axis:1 name:nil];
        MPSGraphTensor *z = [g squeezeTensor:[g sliceTensor:pm dimension:1 start:2 length:1 name:nil] axis:1 name:nil];

        MPSGraphTensor *cox = [g constantWithScalar:(double)st->grid.origin_x dataType:MPSDataTypeFloat32];
        MPSGraphTensor *coy = [g constantWithScalar:(double)st->grid.origin_y dataType:MPSDataTypeFloat32];
        MPSGraphTensor *coz = [g constantWithScalar:(double)st->grid.origin_z dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cinv = [g constantWithScalar:(double)(1.0f / st->grid.cell_size) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c0f = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cmxx = [g constantWithScalar:(double)(st->grid.nx - 1u) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cmxy = [g constantWithScalar:(double)(st->grid.ny - 1u) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cmxz = [g constantWithScalar:(double)(st->grid.nz - 1u) dataType:MPSDataTypeFloat32];

        MPSGraphTensor *cx = [g castTensor:[g clampWithTensor:[g floorWithTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:x secondaryTensor:cox name:nil] secondaryTensor:cinv name:nil] name:nil] minValueTensor:c0f maxValueTensor:cmxx name:nil] toType:MPSDataTypeInt32 name:nil];
        MPSGraphTensor *cy = [g castTensor:[g clampWithTensor:[g floorWithTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:y secondaryTensor:coy name:nil] secondaryTensor:cinv name:nil] name:nil] minValueTensor:c0f maxValueTensor:cmxy name:nil] toType:MPSDataTypeInt32 name:nil];
        MPSGraphTensor *cz = [g castTensor:[g clampWithTensor:[g floorWithTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:z secondaryTensor:coz name:nil] secondaryTensor:cinv name:nil] name:nil] minValueTensor:c0f maxValueTensor:cmxz name:nil] toType:MPSDataTypeInt32 name:nil];

        MPSGraphTensor *mx = [g gatherWithUpdatesTensor:lut indicesTensor:cx axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *my = [g gatherWithUpdatesTensor:lut indicesTensor:cy axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *mz = [g gatherWithUpdatesTensor:lut indicesTensor:cz axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *c2i = [g constantWithScalar:2.0 dataType:MPSDataTypeInt32];
        MPSGraphTensor *c4i = [g constantWithScalar:4.0 dataType:MPSDataTypeInt32];
        MPSGraphTensor *mk = [g additionWithPrimaryTensor:mx
                                          secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:c2i name:nil]
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:c4i name:nil]
                                                                                  name:nil]
                                                     name:nil];

        MPSGraphTensor *idx = [g argSortWithTensor:mk axis:0 descending:NO name:nil];
        MPSGraphTensor *pmo = [g gatherWithUpdatesTensor:pm indicesTensor:idx axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *vlo = [g gatherWithUpdatesTensor:vl indicesTensor:idx axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *mko = [g gatherWithUpdatesTensor:mk indicesTensor:idx axis:0 batchDimensions:0 name:nil];

        NSArray<MPSGraphTensor *> *f_ord = @[ pm, vl ];
        NSArray<MPSGraphShapedType *> *f_typ = @[
            [[MPSGraphShapedType alloc] initWithShape:@[ @(N), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(N), @4 ] dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensor *> *t_ord = @[ pmo, vlo, idx, mko ];
        if (!svs_bundle_compile(&st->mg_grid_bun, g, f_ord, f_typ, t_ord)) {
            return 0;
        }
        NSArray<MPSGraphTensorData *> *ftd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pm_in shape:@[ @(N), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_vel_in shape:@[ @(N), @4 ] dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensorData *> *ttd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pm_out shape:@[ @(N), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_vel_out shape:@[ @(N), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_orig_out shape:@[ @(N) ] dataType:MPSDataTypeInt32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_keys_out shape:@[ @(N) ] dataType:MPSDataTypeInt32],
        ];
        return svs_args_bind(&st->mg_grid_args, &st->mg_grid_bun, ftd, ttd);
    } @catch (NSException *ex) {
        (void)ex;
        return 0;
    }
}

static bm_status run_mpsg_grid(sph_vs_state *st, svs_cand c)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_svs_q];
        if (mcb == nil) return BM_ERR_METAL;
        svs_bundle_encode(mcb, &st->mg_grid_bun, &st->mg_grid_args, c);
        bm_status ms = svs_wait_mps_cb(mcb);
        if (ms != BM_OK) return ms;

        // Build cell_ranges from sorted Morton keys via zero-malloc 10-core GCD
        const uint32_t n = st->n, nx = st->grid.nx, ny = st->grid.ny;
        const uint32_t *ks = (const uint32_t *)st->mg_keys_out.contents;
        uint32_t *cr = st->b_cr_out;
        memset(cr, 0, (size_t)st->ncells * 2u * sizeof(uint32_t));
        dispatch_apply(
            SVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t pid) {
                const uint32_t lo =
                    (uint32_t)(((uint64_t)n * pid) / SVS_CPU_THREADS);
                const uint32_t hi =
                    (uint32_t)(((uint64_t)n * (pid + 1u)) / SVS_CPU_THREADS);
                for (uint32_t i = lo; i < hi; i++) {
                    uint32_t mk = ks[i];
                    if (i == 0u || ks[i - 1u] != mk) {
                        uint32_t cid = (svs_compact3(mk >> 2u) * ny +
                                        svs_compact3(mk >> 1u)) *
                                           nx +
                                       svs_compact3(mk);
                        cr[2u * cid] = i;
                    }
                    if (i + 1u == n || ks[i + 1u] != mk) {
                        uint32_t cid = (svs_compact3(mk >> 2u) * ny +
                                        svs_compact3(mk >> 1u)) *
                                           nx +
                                       svs_compact3(mk);
                        cr[2u * cid + 1u] = i + 1u;
                    }
                }
            });
        return BM_OK;
    }
}

// Helper: build cell-packed 27-neighbor MPSGraph for density+pressure or query.
// Uses cell index ncells as an empty padding cell for out-of-bounds neighbors.
static int make_cp_density_graph(svs_mps_bundle *bun, uint32_t C_blk,
                                 uint32_t ncells_p1, uint32_t mc,
                                 const bm_sph_density_params *dp)
{
    @try {
        const uint32_t n27 = 27u * mc;
        const float h = dp->h, h2 = h * h, inv_h = 1.0f / h;
        const double hd = (double)h;
        const float sig3 = (float)(21.0 / (2.0 * SVS_PI * hd * hd * hd));
        const float gam = dp->gamma > 0.0f ? dp->gamma : 7.0f;
        const float B = (dp->rest_density * dp->sound_speed * dp->sound_speed) / gam;
        const float inv_r0 = 1.0f / dp->rest_density;

        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *all_pm = [g placeholderWithShape:@[ @(ncells_p1), @(mc), @4 ]
                                                dataType:MPSDataTypeFloat32 name:@"pm"];
        MPSGraphTensor *tgt = [g placeholderWithShape:@[ @(C_blk) ]
                                             dataType:MPSDataTypeInt32 name:@"tgt"];
        MPSGraphTensor *nbr = [g placeholderWithShape:@[ @(C_blk * 27u) ]
                                             dataType:MPSDataTypeInt32 name:@"nbr"];

        MPSGraphTensor *tp = [g gatherWithUpdatesTensor:all_pm indicesTensor:tgt axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *np = [g gatherWithUpdatesTensor:all_pm indicesTensor:nbr axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *tx = [g reshapeTensor:[g sliceTensor:tp dimension:2 start:0 length:3 name:nil]
                                    withShape:@[ @(C_blk), @(mc), @1, @3 ] name:nil];
        MPSGraphTensor *nx_t = [g reshapeTensor:[g sliceTensor:np dimension:2 start:0 length:3 name:nil]
                                      withShape:@[ @(C_blk), @1, @(n27), @3 ] name:nil];
        MPSGraphTensor *nm = [g reshapeTensor:[g sliceTensor:np dimension:2 start:3 length:1 name:nil]
                                    withShape:@[ @(C_blk), @1, @(n27) ] name:nil];

        MPSGraphTensor *d = [g subtractionWithPrimaryTensor:tx secondaryTensor:nx_t name:nil];
        MPSGraphTensor *r2 = [g reshapeTensor:[g reductionSumWithTensor:[g squareWithTensor:d name:nil] axis:3 name:nil]
                                    withShape:@[ @(C_blk), @(mc), @(n27) ] name:nil];

        MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c4 = [g constantWithScalar:4.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ch2 = [g constantWithScalar:(double)h2 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cih = [g constantWithScalar:(double)inv_h dataType:MPSDataTypeFloat32];
        MPSGraphTensor *csig = [g constantWithScalar:(double)sig3 dataType:MPSDataTypeFloat32];

        MPSGraphTensor *lt = [g lessThanWithPrimaryTensor:r2 secondaryTensor:ch2 name:nil];
        MPSGraphTensor *r2s = [g selectWithPredicateTensor:lt truePredicateTensor:r2 falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *q = [g multiplicationWithPrimaryTensor:[g squareRootWithTensor:r2s name:nil] secondaryTensor:cih name:nil];
        MPSGraphTensor *omq = [g subtractionWithPrimaryTensor:c1 secondaryTensor:q name:nil];
        MPSGraphTensor *omq2 = [g squareWithTensor:omq name:nil];
        MPSGraphTensor *w = [g multiplicationWithPrimaryTensor:[g squareWithTensor:omq2 name:nil]
                                               secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c4 secondaryTensor:q name:nil]
                                                                            secondaryTensor:c1 name:nil] name:nil];
        w = [g selectWithPredicateTensor:lt truePredicateTensor:w falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *mw = [g multiplicationWithPrimaryTensor:nm secondaryTensor:w name:nil];
        MPSGraphTensor *rho = [g multiplicationWithPrimaryTensor:[g reshapeTensor:[g reductionSumWithTensor:mw axis:2 name:nil]
                                                                        withShape:@[ @(C_blk), @(mc) ] name:nil]
                                                 secondaryTensor:csig name:nil];
        // Tait EOS pressure: B * ((rho / rho0)^7 - 1), clamped >= 0
        MPSGraphTensor *rat = [g multiplicationWithPrimaryTensor:rho secondaryTensor:[g constantWithScalar:(double)inv_r0 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *rat2 = [g squareWithTensor:rat name:nil];
        MPSGraphTensor *rat4 = [g squareWithTensor:rat2 name:nil];
        MPSGraphTensor *rat7 = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rat4 secondaryTensor:rat2 name:nil] secondaryTensor:rat name:nil];
        MPSGraphTensor *pr = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)B dataType:MPSDataTypeFloat32]
                                                secondaryTensor:[g subtractionWithPrimaryTensor:rat7 secondaryTensor:c1 name:nil] name:nil];
        pr = [g maximumWithPrimaryTensor:pr secondaryTensor:c0 name:nil];

        NSArray<MPSGraphTensor *> *f_ord = @[ all_pm, tgt, nbr ];
        NSArray<MPSGraphShapedType *> *f_typ = @[
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(C_blk) ] dataType:MPSDataTypeInt32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(C_blk * 27u) ] dataType:MPSDataTypeInt32],
        ];
        return svs_bundle_compile(bun, g, f_ord, f_typ, @[ rho, pr ]);
    } @catch (NSException *ex) {
        (void)ex;
        return 0;
    }
}

static int make_cp_query_graph(svs_mps_bundle *bun, uint32_t C_blk,
                               uint32_t ncells_p1, uint32_t mc, uint32_t K,
                               float h)
{
    @try {
        const uint32_t n27 = 27u * mc;
        const float h2 = h * h, inv_h = 1.0f / h;
        const double hd = (double)h;
        const float sig3 = (float)(21.0 / (2.0 * SVS_PI * hd * hd * hd));

        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *all_pm = [g placeholderWithShape:@[ @(ncells_p1), @(mc), @4 ]
                                                dataType:MPSDataTypeFloat32 name:@"pm"];
        MPSGraphTensor *all_at = [g placeholderWithShape:@[ @(ncells_p1), @(mc), @(K) ]
                                                dataType:MPSDataTypeFloat32 name:@"at"];
        MPSGraphTensor *tgt = [g placeholderWithShape:@[ @(C_blk) ]
                                             dataType:MPSDataTypeInt32 name:@"tgt"];
        MPSGraphTensor *nbr = [g placeholderWithShape:@[ @(C_blk * 27u) ]
                                             dataType:MPSDataTypeInt32 name:@"nbr"];

        MPSGraphTensor *tp = [g gatherWithUpdatesTensor:all_pm indicesTensor:tgt axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *np = [g gatherWithUpdatesTensor:all_pm indicesTensor:nbr axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *na = [g gatherWithUpdatesTensor:all_at indicesTensor:nbr axis:0 batchDimensions:0 name:nil];

        MPSGraphTensor *tx = [g reshapeTensor:[g sliceTensor:tp dimension:2 start:0 length:3 name:nil]
                                    withShape:@[ @(C_blk), @(mc), @1, @3 ] name:nil];
        MPSGraphTensor *nx_t = [g reshapeTensor:[g sliceTensor:np dimension:2 start:0 length:3 name:nil]
                                      withShape:@[ @(C_blk), @1, @(n27), @3 ] name:nil];
        // Note: all_pm[..., 3] stores pre-divided m_j / rho_j (0 for empty slots!)
        MPSGraphTensor *nvol = [g reshapeTensor:[g sliceTensor:np dimension:2 start:3 length:1 name:nil]
                                      withShape:@[ @(C_blk), @1, @(n27) ] name:nil];
        MPSGraphTensor *na_m = [g reshapeTensor:na withShape:@[ @(C_blk), @(n27), @(K) ] name:nil];

        MPSGraphTensor *d = [g subtractionWithPrimaryTensor:tx secondaryTensor:nx_t name:nil];
        MPSGraphTensor *r2 = [g reshapeTensor:[g reductionSumWithTensor:[g squareWithTensor:d name:nil] axis:3 name:nil]
                                    withShape:@[ @(C_blk), @(mc), @(n27) ] name:nil];

        MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c4 = [g constantWithScalar:4.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ch2 = [g constantWithScalar:(double)h2 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cih = [g constantWithScalar:(double)inv_h dataType:MPSDataTypeFloat32];
        MPSGraphTensor *csig = [g constantWithScalar:(double)sig3 dataType:MPSDataTypeFloat32];

        MPSGraphTensor *valid = [g logicalANDWithPrimaryTensor:[g lessThanWithPrimaryTensor:r2 secondaryTensor:ch2 name:nil]
                                               secondaryTensor:[g greaterThanWithPrimaryTensor:nvol secondaryTensor:c0 name:nil]
                                                          name:nil];
        MPSGraphTensor *r2s = [g selectWithPredicateTensor:valid truePredicateTensor:r2 falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *q = [g multiplicationWithPrimaryTensor:[g squareRootWithTensor:r2s name:nil] secondaryTensor:cih name:nil];
        MPSGraphTensor *omq = [g subtractionWithPrimaryTensor:c1 secondaryTensor:q name:nil];
        MPSGraphTensor *omq2 = [g squareWithTensor:omq name:nil];
        MPSGraphTensor *w = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g squareWithTensor:omq2 name:nil]
                                                                                  secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c4 secondaryTensor:q name:nil]
                                                                                                               secondaryTensor:c1 name:nil] name:nil]
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:nvol secondaryTensor:csig name:nil] name:nil];
        w = [g selectWithPredicateTensor:valid truePredicateTensor:w falsePredicateTensor:c0 name:nil];

        // Batched matmul: [C_blk, mc, n27] @ [C_blk, n27, K] -> [C_blk, mc, K]
        MPSGraphTensor *num = [g matrixMultiplicationWithPrimaryTensor:w secondaryTensor:na_m name:nil];
        MPSGraphTensor *wsum = [g reductionSumWithTensor:w axis:2 name:nil]; // [C_blk, mc, 1]
        MPSGraphTensor *wpos = [g greaterThanWithPrimaryTensor:wsum secondaryTensor:c0 name:nil];
        MPSGraphTensor *wsafe = [g selectWithPredicateTensor:wpos truePredicateTensor:wsum falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *out_a = [g selectWithPredicateTensor:[g broadcastTensor:wpos toShape:@[ @(C_blk), @(mc), @(K) ] name:nil]
                                         truePredicateTensor:[g divisionWithPrimaryTensor:num secondaryTensor:wsafe name:nil]
                                        falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *cnt_f = [g reshapeTensor:[g reductionSumWithTensor:[g selectWithPredicateTensor:valid truePredicateTensor:c1 falsePredicateTensor:c0 name:nil] axis:2 name:nil]
                                       withShape:@[ @(C_blk), @(mc) ] name:nil];
        MPSGraphTensor *cnt_u = [g castTensor:cnt_f toType:MPSDataTypeUInt32 name:nil];

        NSArray<MPSGraphTensor *> *f_ord = @[ all_pm, all_at, tgt, nbr ];
        NSArray<MPSGraphShapedType *> *f_typ = @[
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @(K) ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(C_blk) ] dataType:MPSDataTypeInt32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(C_blk * 27u) ] dataType:MPSDataTypeInt32],
        ];
        return svs_bundle_compile(bun, g, f_ord, f_typ, @[ out_a, cnt_u ]);
    } @catch (NSException *ex) {
        (void)ex;
        return 0;
    }
}

static int build_cp_mpsg_density_or_query(sph_vs_state *st)
{
    const uint32_t nx = st->grid.nx, ny = st->grid.ny, nz = st->grid.nz;
    const uint32_t ncells = st->ncells;
    const uint32_t *cr = st->b_cr_in;
    uint32_t mc = 0u, ne = 0u;
    for (uint32_t c = 0u; c < ncells; c++) {
        uint32_t cnt = cr[2u * c + 1u] - cr[2u * c];
        if (cnt > 0u) {
            ne++;
            if (cnt > mc) mc = cnt;
        }
    }
    if (ne == 0u || mc == 0u || mc > 24u) return 0;

    // Choose C_blk so [C_blk, mc, 27*mc, 4] stays <= 32 MiB and nchunks <= 256.
    const size_t pair_bytes = (size_t)mc * 27u * mc * 16u;
    uint32_t cblk = (uint32_t)((32u * 1024u * 1024u) / (pair_bytes > 0u ? pair_bytes : 1u));
    if (cblk > 512u) cblk = 512u;
    if (cblk < 32u) cblk = 32u;
    if (cblk > ne) cblk = ne;
    const uint32_t nfull = ne / cblk;
    const uint32_t rem = ne % cblk;
    if (nfull + (rem ? 1u : 0u) > 256u) return 0;

    const uint32_t ncp1 = ncells + 1u;
    const int is_q = (st->kind == SVS_HETERO_QUERY);
    const uint32_t K = is_q ? st->aux : 1u;
    size_t est = (size_t)ncp1 * mc * 16u + (is_q ? (size_t)ncp1 * mc * K * 4u : 0u) +
                 (size_t)ne * mc * (is_q ? (K + 1u) * 4u : 8u) +
                 (size_t)ne * 28u * 4u;
    if (est > (512ull << 20)) return 0;

    st->cp_mc = mc;
    st->cp_ne = ne;
    st->cp_cblk = cblk;
    st->cp_nfull = nfull;
    st->cp_rem = rem;
    st->cp_ne_cid = (uint32_t *)malloc((size_t)ne * sizeof(uint32_t));
    if (!st->cp_ne_cid) return 0;
    uint32_t pos = 0u;
    for (uint32_t c = 0u; c < ncells; c++) {
        if (cr[2u * c + 1u] > cr[2u * c]) st->cp_ne_cid[pos++] = c;
    }

    st->cp_all_pm = svs_alloc_shared((size_t)ncp1 * mc * 16u);
    if (is_q) st->cp_all_attr = svs_alloc_shared((size_t)ncp1 * mc * K * 4u);
    if (rem > 0u) {
        st->cp_tgt_tail = svs_alloc_shared((size_t)rem * 4u);
        st->cp_nbr_tail = svs_alloc_shared((size_t)rem * 27u * 4u);
        st->cp_out0_tail = svs_alloc_shared((size_t)rem * mc * K * 4u);
        st->cp_out1_tail = svs_alloc_shared((size_t)rem * mc * 4u);
    }
    if (!st->cp_all_pm || (is_q && !st->cp_all_attr) ||
        (rem > 0u && (!st->cp_tgt_tail || !st->cp_nbr_tail ||
                      !st->cp_out0_tail || !st->cp_out1_tail))) {
        return 0;
    }

    // Fill static target & 27-neighbor cell index tables (ncells = empty pad cell)
    int32_t *tf = nfull ? (int32_t *)malloc((size_t)nfull * cblk * 4u) : NULL;
    int32_t *nf = nfull ? (int32_t *)malloc((size_t)nfull * cblk * 27u * 4u) : NULL;
    if (nfull > 0u && (!tf || !nf)) {
        free(tf); free(nf);
        return 0;
    }
    int32_t *tt = rem ? (int32_t *)st->cp_tgt_tail.contents : NULL;
    int32_t *nt = rem ? (int32_t *)st->cp_nbr_tail.contents : NULL;
    for (uint32_t u = 0u; u < ne; u++) {
        uint32_t cid = st->cp_ne_cid[u];
        uint32_t cz = cid / (nx * ny);
        uint32_t rem_xy = cid - cz * (nx * ny);
        uint32_t cy = rem_xy / nx;
        uint32_t cx = rem_xy - cy * nx;
        int32_t *tdst = (u < nfull * cblk) ? (tf + u) : (tt + (u - nfull * cblk));
        int32_t *ndst = (u < nfull * cblk) ? (nf + (size_t)u * 27u)
                                           : (nt + (size_t)(u - nfull * cblk) * 27u);
        *tdst = (int32_t)cid;
        uint32_t k = 0u;
        for (int dz = -1; dz <= 1; dz++) {
            int zz = (int)cz + dz;
            for (int dy = -1; dy <= 1; dy++) {
                int yy = (int)cy + dy;
                for (int dx = -1; dx <= 1; dx++) {
                    int xx = (int)cx + dx;
                    if (xx >= 0 && xx < (int)nx && yy >= 0 && yy < (int)ny &&
                        zz >= 0 && zz < (int)nz) {
                        ndst[k++] = (int32_t)(((uint32_t)zz * ny + (uint32_t)yy) * nx +
                                              (uint32_t)xx);
                    } else {
                        ndst[k++] = (int32_t)ncells;
                    }
                }
            }
        }
    }

    if (nfull > 0u) {
        int ok = is_q ? make_cp_query_graph(&st->cp_bun0_full, cblk, ncp1, mc, K, st->qp.h)
                      : make_cp_density_graph(&st->cp_bun0_full, cblk, ncp1, mc, &st->dp);
        if (!ok) { free(tf); free(nf); return 0; }
        st->cp_args0_full = (svs_mps_args *)calloc(nfull, sizeof(svs_mps_args));
        if (!st->cp_args0_full) { free(tf); free(nf); return 0; }
        NSMutableArray<id<MTLBuffer>> *ao0 = [NSMutableArray arrayWithCapacity:nfull];
        NSMutableArray<id<MTLBuffer>> *ao1 = [NSMutableArray arrayWithCapacity:nfull];
        MPSGraphTensorData *td_pm = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_all_pm shape:@[ @(ncp1), @(mc), @4 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_at = is_q ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_all_attr shape:@[ @(ncp1), @(mc), @(K) ] dataType:MPSDataTypeFloat32] : nil;
        for (uint32_t ch = 0u; ch < nfull; ch++) {
            id<MTLBuffer> b_t = svs_alloc_shared((size_t)cblk * 4u);
            id<MTLBuffer> b_n = svs_alloc_shared((size_t)cblk * 27u * 4u);
            id<MTLBuffer> b_o0 = svs_alloc_shared((size_t)cblk * mc * K * 4u);
            id<MTLBuffer> b_o1 = svs_alloc_shared((size_t)cblk * mc * 4u);
            if (!b_t || !b_n || !b_o0 || !b_o1) { free(tf); free(nf); return 0; }
            memcpy(b_t.contents, tf + (size_t)ch * cblk, (size_t)cblk * 4u);
            memcpy(b_n.contents, nf + (size_t)ch * cblk * 27u, (size_t)cblk * 27u * 4u);
            [ao0 addObject:b_o0];
            [ao1 addObject:b_o1];
            MPSGraphTensorData *td_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_t shape:@[ @(cblk) ] dataType:MPSDataTypeInt32];
            MPSGraphTensorData *td_n = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_n shape:@[ @(cblk * 27u) ] dataType:MPSDataTypeInt32];
            MPSGraphTensorData *td_o0 = is_q
                ? [[MPSGraphTensorData alloc] initWithMTLBuffer:b_o0 shape:@[ @(cblk), @(mc), @(K) ] dataType:MPSDataTypeFloat32]
                : [[MPSGraphTensorData alloc] initWithMTLBuffer:b_o0 shape:@[ @(cblk), @(mc) ] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_o1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_o1 shape:@[ @(cblk), @(mc) ] dataType:(is_q ? MPSDataTypeUInt32 : MPSDataTypeFloat32)];
            NSArray *ftd = is_q ? @[ td_pm, td_at, td_t, td_n ] : @[ td_pm, td_t, td_n ];
            if (!svs_args_bind(&st->cp_args0_full[ch], &st->cp_bun0_full, ftd, @[ td_o0, td_o1 ])) {
                free(tf); free(nf);
                return 0;
            }
        }
        st->cp_ch_o0 = ao0;
        st->cp_ch_o1 = ao1;
    }
    free(tf); free(nf);
    if (rem > 0u) {
        int ok = is_q ? make_cp_query_graph(&st->cp_bun0_tail, rem, ncp1, mc, K, st->qp.h)
                      : make_cp_density_graph(&st->cp_bun0_tail, rem, ncp1, mc, &st->dp);
        if (!ok) return 0;
        MPSGraphTensorData *td_pm = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_all_pm shape:@[ @(ncp1), @(mc), @4 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_at = is_q ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_all_attr shape:@[ @(ncp1), @(mc), @(K) ] dataType:MPSDataTypeFloat32] : nil;
        MPSGraphTensorData *td_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_tgt_tail shape:@[ @(rem) ] dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_n = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_nbr_tail shape:@[ @(rem * 27u) ] dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_o0 = is_q
            ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_out0_tail shape:@[ @(rem), @(mc), @(K) ] dataType:MPSDataTypeFloat32]
            : [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_out0_tail shape:@[ @(rem), @(mc) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_o1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_out1_tail shape:@[ @(rem), @(mc) ] dataType:(is_q ? MPSDataTypeUInt32 : MPSDataTypeFloat32)];
        NSArray *ftd = is_q ? @[ td_pm, td_at, td_t, td_n ] : @[ td_pm, td_t, td_n ];
        if (!svs_args_bind(&st->cp_args0_tail, &st->cp_bun0_tail, ftd, @[ td_o0, td_o1 ]))
            return 0;
    }
    return 1;
}

static bm_status run_cp_mpsg_density_or_query(sph_vs_state *st, svs_cand c)
{
    @autoreleasepool {
        const int is_q = (st->kind == SVS_HETERO_QUERY);
        const uint32_t mc = st->cp_mc, ne = st->cp_ne, cblk = st->cp_cblk;
        const uint32_t nfull = st->cp_nfull, rem = st->cp_rem;
        const uint32_t K = is_q ? st->aux : 1u;
        const uint32_t *cr = st->b_cr_in;
        const float *pm = st->b_pm_in;
        const float *rho_in = st->b_rho_in;
        const float *attr_in = st->b_attr_in;
        const uint32_t *ne_cid = st->cp_ne_cid;
        float *all_pm = (float *)st->cp_all_pm.contents;
        float *all_at = is_q ? (float *)st->cp_all_attr.contents : NULL;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        // Zero-pad empty sentinel cell at index ncells
        memset(all_pm + (size_t)st->ncells * mc * 4u, 0, (size_t)mc * 16u);
        if (is_q) memset(all_at + (size_t)st->ncells * mc * K, 0, (size_t)mc * K * 4u);

        // Pack non-empty cells in parallel (zero malloc)
        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t pid) {
            const uint32_t lo = (uint32_t)(((uint64_t)ne * pid) / SVS_CPU_THREADS);
            const uint32_t hi = (uint32_t)(((uint64_t)ne * (pid + 1u)) / SVS_CPU_THREADS);
            for (uint32_t u = lo; u < hi; u++) {
                uint32_t cid = ne_cid[u];
                uint32_t beg = cr[2u * cid], end = cr[2u * cid + 1u];
                uint32_t cnt = end - beg;
                float *dp = all_pm + (size_t)cid * mc * 4u;
                for (uint32_t s = 0u; s < cnt; s++) {
                    uint32_t idx = beg + s;
                    dp[4u * s + 0u] = pm[4u * idx + 0u];
                    dp[4u * s + 1u] = pm[4u * idx + 1u];
                    dp[4u * s + 2u] = pm[4u * idx + 2u];
                    dp[4u * s + 3u] = is_q ? (pm[4u * idx + 3u] / rho_in[idx])
                                           : pm[4u * idx + 3u];
                }
                if (cnt < mc) {
                    memset(dp + (size_t)cnt * 4u, 0, (size_t)(mc - cnt) * 16u);
                }
                if (is_q) {
                    float *da = all_at + (size_t)cid * mc * K;
                    memcpy(da, attr_in + (size_t)beg * K, (size_t)cnt * K * 4u);
                    if (cnt < mc) {
                        memset(da + (size_t)cnt * K, 0, (size_t)(mc - cnt) * K * 4u);
                    }
                }
            }
        });

        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_svs_q];
        if (mcb == nil) return BM_ERR_METAL;
        for (uint32_t ch = 0u; ch < nfull; ch++) {
            svs_bundle_encode(mcb, &st->cp_bun0_full, &st->cp_args0_full[ch], c);
        }
        if (rem > 0u) {
            svs_bundle_encode(mcb, &st->cp_bun0_tail, &st->cp_args0_tail, c);
        }
        bm_status ms = svs_wait_mps_cb(mcb);
        if (ms != BM_OK) return ms;

        // Unpack chunk outputs back into particle order
        for (uint32_t ch = 0u; ch < nfull; ch++) {
            const float *o0 = (const float *)st->cp_ch_o0[ch].contents;
            const void *o1 = st->cp_ch_o1[ch].contents;
            for (uint32_t lc = 0u; lc < cblk; lc++) {
                uint32_t cid = ne_cid[ch * cblk + lc];
                uint32_t beg = cr[2u * cid], cnt = cr[2u * cid + 1u] - beg;
                if (is_q) {
                    memcpy(st->b_attr_out + (size_t)beg * K,
                           o0 + (size_t)lc * mc * K, (size_t)cnt * K * 4u);
                    memcpy(st->b_cnt_out + beg,
                           ((const uint32_t *)o1) + (size_t)lc * mc,
                           (size_t)cnt * 4u);
                } else {
                    memcpy(st->b_rho_out + beg, o0 + (size_t)lc * mc,
                           (size_t)cnt * 4u);
                    memcpy(st->b_pres_out + beg,
                           ((const float *)o1) + (size_t)lc * mc,
                           (size_t)cnt * 4u);
                }
            }
        }
        if (rem > 0u) {
            const float *o0 = (const float *)st->cp_out0_tail.contents;
            const void *o1 = st->cp_out1_tail.contents;
            for (uint32_t lc = 0u; lc < rem; lc++) {
                uint32_t cid = ne_cid[nfull * cblk + lc];
                uint32_t beg = cr[2u * cid], cnt = cr[2u * cid + 1u] - beg;
                if (is_q) {
                    memcpy(st->b_attr_out + (size_t)beg * K,
                           o0 + (size_t)lc * mc * K, (size_t)cnt * K * 4u);
                    memcpy(st->b_cnt_out + beg,
                           ((const uint32_t *)o1) + (size_t)lc * mc,
                           (size_t)cnt * 4u);
                } else {
                    memcpy(st->b_rho_out + beg, o0 + (size_t)lc * mc,
                           (size_t)cnt * 4u);
                    memcpy(st->b_pres_out + beg,
                           ((const float *)o1) + (size_t)lc * mc,
                           (size_t)cnt * 4u);
                }
            }
        }
        return BM_OK;
    }
}

// Cell-packed 27-neighbor 2-pass MPSGraph for sph.hetero.forces.f32
// Pass 1: Akinci surface normals; Pass 2: pressure + Morris visc + Akinci ST + g
static int make_cp_normals_graph(svs_mps_bundle *bun, uint32_t C_blk,
                                 uint32_t ncells_p1, uint32_t mc, float h)
{
    @try {
        const uint32_t n27 = 27u * mc;
        const float h2 = h * h, inv_h = 1.0f / h;
        const double hd = (double)h;
        const float gs = (float)(-210.0 / (SVS_PI * hd * hd * hd * hd * hd));

        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *all_pm = [g placeholderWithShape:@[ @(ncells_p1), @(mc), @4 ] dataType:MPSDataTypeFloat32 name:@"pm"];
        MPSGraphTensor *all_rp = [g placeholderWithShape:@[ @(ncells_p1), @(mc), @2 ] dataType:MPSDataTypeFloat32 name:@"rp"];
        MPSGraphTensor *tgt = [g placeholderWithShape:@[ @(C_blk) ] dataType:MPSDataTypeInt32 name:@"tgt"];
        MPSGraphTensor *nbr = [g placeholderWithShape:@[ @(C_blk * 27u) ] dataType:MPSDataTypeInt32 name:@"nbr"];

        MPSGraphTensor *tp = [g gatherWithUpdatesTensor:all_pm indicesTensor:tgt axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *np = [g gatherWithUpdatesTensor:all_pm indicesTensor:nbr axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *nrp = [g gatherWithUpdatesTensor:all_rp indicesTensor:nbr axis:0 batchDimensions:0 name:nil];

        MPSGraphTensor *tx = [g reshapeTensor:[g sliceTensor:tp dimension:2 start:0 length:3 name:nil] withShape:@[ @(C_blk), @(mc), @1, @3 ] name:nil];
        MPSGraphTensor *nx_t = [g reshapeTensor:[g sliceTensor:np dimension:2 start:0 length:3 name:nil] withShape:@[ @(C_blk), @1, @(n27), @3 ] name:nil];
        MPSGraphTensor *nm = [g reshapeTensor:[g sliceTensor:np dimension:2 start:3 length:1 name:nil] withShape:@[ @(C_blk), @1, @(n27) ] name:nil];
        MPSGraphTensor *nrho = [g reshapeTensor:[g sliceTensor:nrp dimension:2 start:0 length:1 name:nil] withShape:@[ @(C_blk), @1, @(n27) ] name:nil];

        MPSGraphTensor *d = [g subtractionWithPrimaryTensor:tx secondaryTensor:nx_t name:nil];
        MPSGraphTensor *r2 = [g reshapeTensor:[g reductionSumWithTensor:[g squareWithTensor:d name:nil] axis:3 name:nil] withShape:@[ @(C_blk), @(mc), @(n27) ] name:nil];

        MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ch = [g constantWithScalar:(double)h dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ch2 = [g constantWithScalar:(double)h2 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cih = [g constantWithScalar:(double)inv_h dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cgs = [g constantWithScalar:(double)gs dataType:MPSDataTypeFloat32];

        MPSGraphTensor *ok = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:r2 secondaryTensor:c0 name:nil]
                                            secondaryTensor:[g logicalANDWithPrimaryTensor:[g lessThanWithPrimaryTensor:r2 secondaryTensor:ch2 name:nil]
                                                                           secondaryTensor:[g greaterThanWithPrimaryTensor:nrho secondaryTensor:c0 name:nil] name:nil] name:nil];
        MPSGraphTensor *r2s = [g selectWithPredicateTensor:ok truePredicateTensor:r2 falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *rhos = [g selectWithPredicateTensor:ok truePredicateTensor:nrho falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *q = [g multiplicationWithPrimaryTensor:[g squareRootWithTensor:r2s name:nil] secondaryTensor:cih name:nil];
        MPSGraphTensor *omq = [g subtractionWithPrimaryTensor:c1 secondaryTensor:q name:nil];
        MPSGraphTensor *dw = [g multiplicationWithPrimaryTensor:cgs secondaryTensor:[g multiplicationWithPrimaryTensor:[g squareWithTensor:omq name:nil] secondaryTensor:omq name:nil] name:nil];
        MPSGraphTensor *fac = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:nm secondaryTensor:rhos name:nil] secondaryTensor:dw name:nil];
        fac = [g selectWithPredicateTensor:ok truePredicateTensor:fac falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *fac4 = [g reshapeTensor:fac withShape:@[ @(C_blk), @(mc), @(n27), @1 ] name:nil];
        MPSGraphTensor *nrm = [g multiplicationWithPrimaryTensor:ch
                                                 secondaryTensor:[g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:d secondaryTensor:fac4 name:nil] axis:2 name:nil]
                                                                        withShape:@[ @(C_blk), @(mc), @3 ] name:nil] name:nil];

        NSArray<MPSGraphTensor *> *f_ord = @[ all_pm, all_rp, tgt, nbr ];
        NSArray<MPSGraphShapedType *> *f_typ = @[
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @2 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(C_blk) ] dataType:MPSDataTypeInt32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(C_blk * 27u) ] dataType:MPSDataTypeInt32],
        ];
        return svs_bundle_compile(bun, g, f_ord, f_typ, @[ nrm ]);
    } @catch (NSException *ex) {
        (void)ex;
        return 0;
    }
}

static int make_cp_forces_graph(svs_mps_bundle *bun, uint32_t C_blk,
                                uint32_t ncells_p1, uint32_t mc,
                                const bm_sph_forces_params *fp)
{
    @try {
        const uint32_t n27 = 27u * mc;
        const float h = fp->h, h2 = h * h, inv_h = 1.0f / h;
        const double hd = (double)h;
        const float gs = (float)(-210.0 / (SVS_PI * hd * hd * hd * hd * hd));
        const float coh_s = (float)(32.0 / (SVS_PI * hd * hd * hd));
        const float eps_v = 0.01f * h2;
        const float two_r0 = 2.0f * fp->rest_density;

        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *all_pm = [g placeholderWithShape:@[ @(ncells_p1), @(mc), @4 ] dataType:MPSDataTypeFloat32 name:@"pm"];
        MPSGraphTensor *all_vl = [g placeholderWithShape:@[ @(ncells_p1), @(mc), @3 ] dataType:MPSDataTypeFloat32 name:@"vl"];
        MPSGraphTensor *all_rp = [g placeholderWithShape:@[ @(ncells_p1), @(mc), @2 ] dataType:MPSDataTypeFloat32 name:@"rp"];
        MPSGraphTensor *all_nm = [g placeholderWithShape:@[ @(ncells_p1), @(mc), @3 ] dataType:MPSDataTypeFloat32 name:@"nm"];
        MPSGraphTensor *tgt = [g placeholderWithShape:@[ @(C_blk) ] dataType:MPSDataTypeInt32 name:@"tgt"];
        MPSGraphTensor *nbr = [g placeholderWithShape:@[ @(C_blk * 27u) ] dataType:MPSDataTypeInt32 name:@"nbr"];

        MPSGraphTensor *tp = [g gatherWithUpdatesTensor:all_pm indicesTensor:tgt axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *tv = [g gatherWithUpdatesTensor:all_vl indicesTensor:tgt axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *trp = [g gatherWithUpdatesTensor:all_rp indicesTensor:tgt axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *tnm = [g gatherWithUpdatesTensor:all_nm indicesTensor:tgt axis:0 batchDimensions:0 name:nil];

        MPSGraphTensor *np = [g gatherWithUpdatesTensor:all_pm indicesTensor:nbr axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *nv = [g gatherWithUpdatesTensor:all_vl indicesTensor:nbr axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *nrp = [g gatherWithUpdatesTensor:all_rp indicesTensor:nbr axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *nnm = [g gatherWithUpdatesTensor:all_nm indicesTensor:nbr axis:0 batchDimensions:0 name:nil];

        MPSGraphTensor *tx = [g reshapeTensor:[g sliceTensor:tp dimension:2 start:0 length:3 name:nil] withShape:@[ @(C_blk), @(mc), @1, @3 ] name:nil];
        MPSGraphTensor *tm = [g reshapeTensor:[g sliceTensor:tp dimension:2 start:3 length:1 name:nil] withShape:@[ @(C_blk), @(mc), @1 ] name:nil];
        MPSGraphTensor *tv3 = [g reshapeTensor:tv withShape:@[ @(C_blk), @(mc), @1, @3 ] name:nil];
        MPSGraphTensor *tri = [g reshapeTensor:[g sliceTensor:trp dimension:2 start:0 length:1 name:nil] withShape:@[ @(C_blk), @(mc), @1 ] name:nil];
        MPSGraphTensor *tpi = [g reshapeTensor:[g sliceTensor:trp dimension:2 start:1 length:1 name:nil] withShape:@[ @(C_blk), @(mc), @1 ] name:nil];
        MPSGraphTensor *tn3 = [g reshapeTensor:tnm withShape:@[ @(C_blk), @(mc), @1, @3 ] name:nil];

        MPSGraphTensor *nx_t = [g reshapeTensor:[g sliceTensor:np dimension:2 start:0 length:3 name:nil] withShape:@[ @(C_blk), @1, @(n27), @3 ] name:nil];
        MPSGraphTensor *nm = [g reshapeTensor:[g sliceTensor:np dimension:2 start:3 length:1 name:nil] withShape:@[ @(C_blk), @1, @(n27) ] name:nil];
        MPSGraphTensor *nv3 = [g reshapeTensor:nv withShape:@[ @(C_blk), @1, @(n27), @3 ] name:nil];
        MPSGraphTensor *nrj = [g reshapeTensor:[g sliceTensor:nrp dimension:2 start:0 length:1 name:nil] withShape:@[ @(C_blk), @1, @(n27) ] name:nil];
        MPSGraphTensor *npj = [g reshapeTensor:[g sliceTensor:nrp dimension:2 start:1 length:1 name:nil] withShape:@[ @(C_blk), @1, @(n27) ] name:nil];
        MPSGraphTensor *nn3 = [g reshapeTensor:nnm withShape:@[ @(C_blk), @1, @(n27), @3 ] name:nil];

        MPSGraphTensor *d = [g subtractionWithPrimaryTensor:tx secondaryTensor:nx_t name:nil];
        MPSGraphTensor *dv = [g subtractionWithPrimaryTensor:tv3 secondaryTensor:nv3 name:nil];
        MPSGraphTensor *dn = [g subtractionWithPrimaryTensor:tn3 secondaryTensor:nn3 name:nil];
        MPSGraphTensor *r2 = [g reshapeTensor:[g reductionSumWithTensor:[g squareWithTensor:d name:nil] axis:3 name:nil] withShape:@[ @(C_blk), @(mc), @(n27) ] name:nil];

        MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c05 = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c164 = [g constantWithScalar:(1.0 / 64.0) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ch2 = [g constantWithScalar:(double)h2 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cih = [g constantWithScalar:(double)inv_h dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cgs = [g constantWithScalar:(double)gs dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ceps = [g constantWithScalar:(double)eps_v dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cvisc = [g constantWithScalar:(double)fp->viscosity dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cst = [g constantWithScalar:(double)fp->surface_tension dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ccoh = [g constantWithScalar:(double)coh_s dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c2r0 = [g constantWithScalar:(double)two_r0 dataType:MPSDataTypeFloat32];

        MPSGraphTensor *ok = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:r2 secondaryTensor:c0 name:nil]
                                            secondaryTensor:[g logicalANDWithPrimaryTensor:[g lessThanWithPrimaryTensor:r2 secondaryTensor:ch2 name:nil]
                                                                           secondaryTensor:[g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:tri secondaryTensor:c0 name:nil]
                                                                                                          secondaryTensor:[g greaterThanWithPrimaryTensor:nrj secondaryTensor:c0 name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *r2s = [g selectWithPredicateTensor:ok truePredicateTensor:r2 falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *ris = [g selectWithPredicateTensor:ok truePredicateTensor:tri falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *rjs = [g selectWithPredicateTensor:ok truePredicateTensor:nrj falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *mis = [g selectWithPredicateTensor:ok truePredicateTensor:tm falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *mjs = [g selectWithPredicateTensor:ok truePredicateTensor:nm falsePredicateTensor:c1 name:nil];

        MPSGraphTensor *r = [g squareRootWithTensor:r2s name:nil];
        MPSGraphTensor *q = [g multiplicationWithPrimaryTensor:r secondaryTensor:cih name:nil];
        MPSGraphTensor *omq = [g subtractionWithPrimaryTensor:c1 secondaryTensor:q name:nil];
        MPSGraphTensor *omq3 = [g multiplicationWithPrimaryTensor:[g squareWithTensor:omq name:nil] secondaryTensor:omq name:nil];
        MPSGraphTensor *dw = [g multiplicationWithPrimaryTensor:cgs secondaryTensor:omq3 name:nil];

        MPSGraphTensor *iri = [g reciprocalWithTensor:ris name:nil];
        MPSGraphTensor *irj = [g reciprocalWithTensor:rjs name:nil];
        MPSGraphTensor *pr2 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tpi secondaryTensor:[g squareWithTensor:iri name:nil] name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:npj secondaryTensor:[g squareWithTensor:irj name:nil] name:nil] name:nil];
        MPSGraphTensor *radial = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:mjs secondaryTensor:[g multiplicationWithPrimaryTensor:pr2 secondaryTensor:dw name:nil] name:nil] name:nil];

        // Morris viscosity
        MPSGraphTensor *vf = [g multiplicationWithPrimaryTensor:cvisc
                                                secondaryTensor:[g multiplicationWithPrimaryTensor:mjs
                                                                                   secondaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:iri secondaryTensor:irj name:nil]
                                                                                                                      secondaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:r2s secondaryTensor:dw name:nil]
                                                                                                                                                   secondaryTensor:[g additionWithPrimaryTensor:r2s secondaryTensor:ceps name:nil] name:nil] name:nil] name:nil] name:nil];
        vf = [g selectWithPredicateTensor:ok truePredicateTensor:vf falsePredicateTensor:c0 name:nil];

        // Akinci cohesion + curvature surface tension
        MPSGraphTensor *kij = [g divisionWithPrimaryTensor:c2r0 secondaryTensor:[g additionWithPrimaryTensor:ris secondaryTensor:rjs name:nil] name:nil];
        MPSGraphTensor *q3 = [g multiplicationWithPrimaryTensor:[g squareWithTensor:q name:nil] secondaryTensor:q name:nil];
        MPSGraphTensor *tv_c = [g multiplicationWithPrimaryTensor:omq3 secondaryTensor:q3 name:nil];
        MPSGraphTensor *c_lo = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:tv_c name:nil] secondaryTensor:c164 name:nil];
        MPSGraphTensor *cv = [g multiplicationWithPrimaryTensor:ccoh secondaryTensor:[g selectWithPredicateTensor:[g lessThanOrEqualToWithPrimaryTensor:q secondaryTensor:c05 name:nil] truePredicateTensor:c_lo falsePredicateTensor:tv_c name:nil] name:nil];
        MPSGraphTensor *coh = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:kij secondaryTensor:[g multiplicationWithPrimaryTensor:cst secondaryTensor:[g multiplicationWithPrimaryTensor:mjs secondaryTensor:cv name:nil] name:nil] name:nil] name:nil];
        radial = [g additionWithPrimaryTensor:radial secondaryTensor:[g divisionWithPrimaryTensor:coh secondaryTensor:r name:nil] name:nil];
        radial = [g selectWithPredicateTensor:ok truePredicateTensor:radial falsePredicateTensor:c0 name:nil];

        MPSGraphTensor *mfac = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:mjs name:nil] secondaryTensor:[g additionWithPrimaryTensor:mis secondaryTensor:mjs name:nil] name:nil];
        MPSGraphTensor *cf = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:kij secondaryTensor:[g multiplicationWithPrimaryTensor:cst secondaryTensor:mfac name:nil] name:nil] name:nil];
        cf = [g selectWithPredicateTensor:ok truePredicateTensor:cf falsePredicateTensor:c0 name:nil];

        MPSGraphTensor *rad4 = [g reshapeTensor:radial withShape:@[ @(C_blk), @(mc), @(n27), @1 ] name:nil];
        MPSGraphTensor *vf4 = [g reshapeTensor:vf withShape:@[ @(C_blk), @(mc), @(n27), @1 ] name:nil];
        MPSGraphTensor *cf4 = [g reshapeTensor:cf withShape:@[ @(C_blk), @(mc), @(n27), @1 ] name:nil];
        MPSGraphTensor *pair_a = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:d secondaryTensor:rad4 name:nil]
                                                                           secondaryTensor:[g multiplicationWithPrimaryTensor:dv secondaryTensor:vf4 name:nil] name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:dn secondaryTensor:cf4 name:nil] name:nil];
        float gvec[3] = {fp->gx, fp->gy, fp->gz};
        MPSGraphTensor *cg = [g constantWithData:[NSData dataWithBytes:gvec length:sizeof gvec] shape:@[ @1, @1, @3 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *acc = [g additionWithPrimaryTensor:[g reshapeTensor:[g reductionSumWithTensor:pair_a axis:2 name:nil] withShape:@[ @(C_blk), @(mc), @3 ] name:nil]
                                           secondaryTensor:cg name:nil];

        NSArray<MPSGraphTensor *> *f_ord = @[ all_pm, all_vl, all_rp, all_nm, tgt, nbr ];
        NSArray<MPSGraphShapedType *> *f_typ = @[
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @3 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @2 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @3 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(C_blk) ] dataType:MPSDataTypeInt32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(C_blk * 27u) ] dataType:MPSDataTypeInt32],
        ];
        return svs_bundle_compile(bun, g, f_ord, f_typ, @[ acc ]);
    } @catch (NSException *ex) {
        (void)ex;
        return 0;
    }
}

static int build_cp_mpsg_forces(sph_vs_state *st)
{
    const uint32_t nx = st->grid.nx, ny = st->grid.ny, nz = st->grid.nz;
    const uint32_t ncells = st->ncells;
    const uint32_t *cr = st->b_cr_in;
    uint32_t mc = 0u, ne = 0u;
    for (uint32_t c = 0u; c < ncells; c++) {
        uint32_t cnt = cr[2u * c + 1u] - cr[2u * c];
        if (cnt > 0u) {
            ne++;
            if (cnt > mc) mc = cnt;
        }
    }
    if (ne == 0u || mc == 0u || mc > 24u) return 0;

    const size_t pair_bytes = (size_t)mc * 27u * mc * 32u;
    uint32_t cblk = (uint32_t)((32u * 1024u * 1024u) / (pair_bytes > 0u ? pair_bytes : 1u));
    if (cblk > 256u) cblk = 256u;
    if (cblk < 32u) cblk = 32u;
    if (cblk > ne) cblk = ne;
    const uint32_t nfull = ne / cblk;
    const uint32_t rem = ne % cblk;
    if (nfull + (rem ? 1u : 0u) > 256u) return 0;

    const uint32_t ncp1 = ncells + 1u;
    size_t est = (size_t)ncp1 * mc * (16u + 12u + 8u + 12u) +
                 (size_t)ne * mc * 24u;
    if (est > (512ull << 20)) return 0;

    st->cp_mc = mc; st->cp_ne = ne; st->cp_cblk = cblk;
    st->cp_nfull = nfull; st->cp_rem = rem;
    st->cp_ne_cid = (uint32_t *)malloc((size_t)ne * sizeof(uint32_t));
    if (!st->cp_ne_cid) return 0;
    uint32_t pos = 0u;
    for (uint32_t c = 0u; c < ncells; c++)
        if (cr[2u * c + 1u] > cr[2u * c]) st->cp_ne_cid[pos++] = c;

    st->cp_all_pm = svs_alloc_shared((size_t)ncp1 * mc * 16u);
    st->cp_all_vel = svs_alloc_shared((size_t)ncp1 * mc * 12u);
    st->cp_all_rp = svs_alloc_shared((size_t)ncp1 * mc * 8u);
    st->cp_all_nrm = svs_alloc_shared((size_t)ncp1 * mc * 12u);
    if (rem > 0u) {
        st->cp_tgt_tail = svs_alloc_shared((size_t)rem * 4u);
        st->cp_nbr_tail = svs_alloc_shared((size_t)rem * 27u * 4u);
        st->cp_out0_tail = svs_alloc_shared((size_t)rem * mc * 12u);
        st->cp_out1_tail = svs_alloc_shared((size_t)rem * mc * 12u);
    }
    if (!st->cp_all_pm || !st->cp_all_vel || !st->cp_all_rp || !st->cp_all_nrm ||
        (rem > 0u && (!st->cp_tgt_tail || !st->cp_nbr_tail ||
                      !st->cp_out0_tail || !st->cp_out1_tail))) {
        return 0;
    }

    int32_t *tf = nfull ? (int32_t *)malloc((size_t)nfull * cblk * 4u) : NULL;
    int32_t *nf = nfull ? (int32_t *)malloc((size_t)nfull * cblk * 27u * 4u) : NULL;
    if (nfull > 0u && (!tf || !nf)) { free(tf); free(nf); return 0; }
    int32_t *tt = rem ? (int32_t *)st->cp_tgt_tail.contents : NULL;
    int32_t *nt = rem ? (int32_t *)st->cp_nbr_tail.contents : NULL;
    for (uint32_t u = 0u; u < ne; u++) {
        uint32_t cid = st->cp_ne_cid[u];
        uint32_t cz = cid / (nx * ny);
        uint32_t rem_xy = cid - cz * (nx * ny);
        uint32_t cy = rem_xy / nx, cx = rem_xy - cy * nx;
        int32_t *tdst = (u < nfull * cblk) ? (tf + u) : (tt + (u - nfull * cblk));
        int32_t *ndst = (u < nfull * cblk) ? (nf + (size_t)u * 27u)
                                           : (nt + (size_t)(u - nfull * cblk) * 27u);
        *tdst = (int32_t)cid;
        uint32_t k = 0u;
        for (int dz = -1; dz <= 1; dz++) {
            int zz = (int)cz + dz;
            for (int dy = -1; dy <= 1; dy++) {
                int yy = (int)cy + dy;
                for (int dx = -1; dx <= 1; dx++) {
                    int xx = (int)cx + dx;
                    if (xx >= 0 && xx < (int)nx && yy >= 0 && yy < (int)ny &&
                        zz >= 0 && zz < (int)nz)
                        ndst[k++] = (int32_t)(((uint32_t)zz * ny + (uint32_t)yy) * nx + (uint32_t)xx);
                    else
                        ndst[k++] = (int32_t)ncells;
                }
            }
        }
    }

    MPSGraphTensorData *td_pm = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_all_pm shape:@[ @(ncp1), @(mc), @4 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_vl = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_all_vel shape:@[ @(ncp1), @(mc), @3 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rp = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_all_rp shape:@[ @(ncp1), @(mc), @2 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_nm = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_all_nrm shape:@[ @(ncp1), @(mc), @3 ] dataType:MPSDataTypeFloat32];

    if (nfull > 0u) {
        if (!make_cp_normals_graph(&st->cp_bun0_full, cblk, ncp1, mc, st->fp.h) ||
            !make_cp_forces_graph(&st->cp_bun1_full, cblk, ncp1, mc, &st->fp)) {
            free(tf); free(nf); return 0;
        }
        st->cp_args0_full = (svs_mps_args *)calloc(nfull, sizeof(svs_mps_args));
        st->cp_args1_full = (svs_mps_args *)calloc(nfull, sizeof(svs_mps_args));
        if (!st->cp_args0_full || !st->cp_args1_full) { free(tf); free(nf); return 0; }
        NSMutableArray<id<MTLBuffer>> *ao0 = [NSMutableArray arrayWithCapacity:nfull];
        NSMutableArray<id<MTLBuffer>> *ao1 = [NSMutableArray arrayWithCapacity:nfull];
        for (uint32_t ch = 0u; ch < nfull; ch++) {
            id<MTLBuffer> b_t = svs_alloc_shared((size_t)cblk * 4u);
            id<MTLBuffer> b_n = svs_alloc_shared((size_t)cblk * 27u * 4u);
            id<MTLBuffer> b_o0 = svs_alloc_shared((size_t)cblk * mc * 12u);
            id<MTLBuffer> b_o1 = svs_alloc_shared((size_t)cblk * mc * 12u);
            if (!b_t || !b_n || !b_o0 || !b_o1) { free(tf); free(nf); return 0; }
            memcpy(b_t.contents, tf + (size_t)ch * cblk, (size_t)cblk * 4u);
            memcpy(b_n.contents, nf + (size_t)ch * cblk * 27u, (size_t)cblk * 27u * 4u);
            [ao0 addObject:b_o0];
            [ao1 addObject:b_o1];
            MPSGraphTensorData *td_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_t shape:@[ @(cblk) ] dataType:MPSDataTypeInt32];
            MPSGraphTensorData *td_n = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_n shape:@[ @(cblk * 27u) ] dataType:MPSDataTypeInt32];
            MPSGraphTensorData *td_o0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_o0 shape:@[ @(cblk), @(mc), @3 ] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_o1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_o1 shape:@[ @(cblk), @(mc), @3 ] dataType:MPSDataTypeFloat32];
            if (!svs_args_bind(&st->cp_args0_full[ch], &st->cp_bun0_full, @[ td_pm, td_rp, td_t, td_n ], @[ td_o0 ]) ||
                !svs_args_bind(&st->cp_args1_full[ch], &st->cp_bun1_full, @[ td_pm, td_vl, td_rp, td_nm, td_t, td_n ], @[ td_o1 ])) {
                free(tf); free(nf); return 0;
            }
        }
        st->cp_ch_o0 = ao0;
        st->cp_ch_o1 = ao1;
    }
    free(tf); free(nf);
    if (rem > 0u) {
        if (!make_cp_normals_graph(&st->cp_bun0_tail, rem, ncp1, mc, st->fp.h) ||
            !make_cp_forces_graph(&st->cp_bun1_tail, rem, ncp1, mc, &st->fp))
            return 0;
        MPSGraphTensorData *td_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_tgt_tail shape:@[ @(rem) ] dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_n = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_nbr_tail shape:@[ @(rem * 27u) ] dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_o0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_out0_tail shape:@[ @(rem), @(mc), @3 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_o1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_out1_tail shape:@[ @(rem), @(mc), @3 ] dataType:MPSDataTypeFloat32];
        if (!svs_args_bind(&st->cp_args0_tail, &st->cp_bun0_tail, @[ td_pm, td_rp, td_t, td_n ], @[ td_o0 ]) ||
            !svs_args_bind(&st->cp_args1_tail, &st->cp_bun1_tail, @[ td_pm, td_vl, td_rp, td_nm, td_t, td_n ], @[ td_o1 ]))
            return 0;
    }
    return 1;
}

static bm_status run_cp_mpsg_forces(sph_vs_state *st, svs_cand c)
{
    @autoreleasepool {
        const uint32_t mc = st->cp_mc, ne = st->cp_ne, cblk = st->cp_cblk;
        const uint32_t nfull = st->cp_nfull, rem = st->cp_rem;
        const uint32_t *cr = st->b_cr_in, *ne_cid = st->cp_ne_cid;
        const float *pm = st->b_pm_in, *vel = st->b_vel_in,
                    *rho = st->b_rho_in, *pres = st->b_pres_in;
        float *all_pm = (float *)st->cp_all_pm.contents;
        float *all_vl = (float *)st->cp_all_vel.contents;
        float *all_rp = (float *)st->cp_all_rp.contents;
        float *all_nm = (float *)st->cp_all_nrm.contents;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        memset(all_pm + (size_t)st->ncells * mc * 4u, 0, (size_t)mc * 16u);
        memset(all_vl + (size_t)st->ncells * mc * 3u, 0, (size_t)mc * 12u);
        memset(all_rp + (size_t)st->ncells * mc * 2u, 0, (size_t)mc * 8u);
        memset(all_nm + (size_t)st->ncells * mc * 3u, 0, (size_t)mc * 12u);

        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t pid) {
            const uint32_t lo = (uint32_t)(((uint64_t)ne * pid) / SVS_CPU_THREADS);
            const uint32_t hi = (uint32_t)(((uint64_t)ne * (pid + 1u)) / SVS_CPU_THREADS);
            for (uint32_t u = lo; u < hi; u++) {
                uint32_t cid = ne_cid[u];
                uint32_t beg = cr[2u * cid], cnt = cr[2u * cid + 1u] - beg;
                float *dp = all_pm + (size_t)cid * mc * 4u;
                float *dv = all_vl + (size_t)cid * mc * 3u;
                float *dr = all_rp + (size_t)cid * mc * 2u;
                memcpy(dp, pm + (size_t)beg * 4u, (size_t)cnt * 16u);
                for (uint32_t s = 0u; s < cnt; s++) {
                    dv[3u * s + 0u] = vel[4u * (beg + s) + 0u];
                    dv[3u * s + 1u] = vel[4u * (beg + s) + 1u];
                    dv[3u * s + 2u] = vel[4u * (beg + s) + 2u];
                    dr[2u * s + 0u] = rho[beg + s];
                    dr[2u * s + 1u] = pres[beg + s];
                }
                if (cnt < mc) {
                    memset(dp + (size_t)cnt * 4u, 0, (size_t)(mc - cnt) * 16u);
                    memset(dv + (size_t)cnt * 3u, 0, (size_t)(mc - cnt) * 12u);
                    memset(dr + (size_t)cnt * 2u, 0, (size_t)(mc - cnt) * 8u);
                }
            }
        });

        // Pass 1: Normals
        MPSCommandBuffer *mcb1 = [MPSCommandBuffer commandBufferFromCommandQueue:g_svs_q];
        if (mcb1 == nil) return BM_ERR_METAL;
        for (uint32_t ch = 0u; ch < nfull; ch++)
            svs_bundle_encode(mcb1, &st->cp_bun0_full, &st->cp_args0_full[ch], c);
        if (rem > 0u) svs_bundle_encode(mcb1, &st->cp_bun0_tail, &st->cp_args0_tail, c);
        bm_status ms = svs_wait_mps_cb(mcb1);
        if (ms != BM_OK) return ms;

        // Scatter computed normals into cp_all_nrm
        for (uint32_t ch = 0u; ch < nfull; ch++) {
            const float *o0 = (const float *)st->cp_ch_o0[ch].contents;
            for (uint32_t lc = 0u; lc < cblk; lc++) {
                uint32_t cid = ne_cid[ch * cblk + lc];
                memcpy(all_nm + (size_t)cid * mc * 3u, o0 + (size_t)lc * mc * 3u,
                       (size_t)mc * 12u);
            }
        }
        if (rem > 0u) {
            const float *o0 = (const float *)st->cp_out0_tail.contents;
            for (uint32_t lc = 0u; lc < rem; lc++) {
                uint32_t cid = ne_cid[nfull * cblk + lc];
                memcpy(all_nm + (size_t)cid * mc * 3u, o0 + (size_t)lc * mc * 3u,
                       (size_t)mc * 12u);
            }
        }

        // Pass 2: Forces
        MPSCommandBuffer *mcb2 = [MPSCommandBuffer commandBufferFromCommandQueue:g_svs_q];
        if (mcb2 == nil) return BM_ERR_METAL;
        for (uint32_t ch = 0u; ch < nfull; ch++)
            svs_bundle_encode(mcb2, &st->cp_bun1_full, &st->cp_args1_full[ch], c);
        if (rem > 0u) svs_bundle_encode(mcb2, &st->cp_bun1_tail, &st->cp_args1_tail, c);
        ms = svs_wait_mps_cb(mcb2);
        if (ms != BM_OK) return ms;

        float *acc_out = st->b_acc_out;
        for (uint32_t ch = 0u; ch < nfull; ch++) {
            const float *o1 = (const float *)st->cp_ch_o1[ch].contents;
            for (uint32_t lc = 0u; lc < cblk; lc++) {
                uint32_t cid = ne_cid[ch * cblk + lc];
                uint32_t beg = cr[2u * cid], cnt = cr[2u * cid + 1u] - beg;
                for (uint32_t s = 0u; s < cnt; s++) {
                    const float *src = o1 + ((size_t)lc * mc + s) * 3u;
                    acc_out[4u * (beg + s) + 0u] = src[0];
                    acc_out[4u * (beg + s) + 1u] = src[1];
                    acc_out[4u * (beg + s) + 2u] = src[2];
                    acc_out[4u * (beg + s) + 3u] = 0.0f;
                }
            }
        }
        if (rem > 0u) {
            const float *o1 = (const float *)st->cp_out1_tail.contents;
            for (uint32_t lc = 0u; lc < rem; lc++) {
                uint32_t cid = ne_cid[nfull * cblk + lc];
                uint32_t beg = cr[2u * cid], cnt = cr[2u * cid + 1u] - beg;
                for (uint32_t s = 0u; s < cnt; s++) {
                    const float *src = o1 + ((size_t)lc * mc + s) * 3u;
                    acc_out[4u * (beg + s) + 0u] = src[0];
                    acc_out[4u * (beg + s) + 1u] = src[1];
                    acc_out[4u * (beg + s) + 2u] = src[2];
                    acc_out[4u * (beg + s) + 3u] = 0.0f;
                }
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Execution Dispatchers (info == NULL inside timed loops!)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(sph_vs_state *st)
{
    switch (st->kind) {
    case SVS_GPU_BUILD_GRID:
        return bm_gpu_sph_build_grid_f32(
            st->eng, (__bridge void *)st->o_pm_in, (__bridge void *)st->o_vel_in,
            NULL, (__bridge void *)st->o_pm_out, (__bridge void *)st->o_vel_out,
            (__bridge void *)st->o_orig_out, (__bridge void *)st->o_cr_out,
            &st->gp, NULL);
    case SVS_HETERO_DENSITY:
        return bm_gpu_sph_density_pressure_f32(
            st->eng, (__bridge void *)st->o_pm_in, (__bridge void *)st->o_cr_in,
            (__bridge void *)st->o_rho_out, (__bridge void *)st->o_pres_out,
            &st->dp, NULL);
    case SVS_HETERO_FORCES:
        return bm_gpu_sph_forces_f32(
            st->eng, (__bridge void *)st->o_pm_in, (__bridge void *)st->o_vel_in,
            (__bridge void *)st->o_rho_in, (__bridge void *)st->o_pres_in,
            (__bridge void *)st->o_cr_in, (__bridge void *)st->o_acc_out,
            &st->fp, NULL);
    case SVS_GPU_WCSPH:
        return bm_gpu_sph_wcsph_step_f32(
            st->eng, (__bridge void *)st->o_pm_in, (__bridge void *)st->o_vel_in,
            (__bridge void *)st->o_pm_out, (__bridge void *)st->o_vel_out,
            (__bridge void *)st->o_rho_out, (__bridge void *)st->o_orig_out,
            &st->wp, NULL);
    case SVS_GPU_DFSPH:
        return bm_gpu_sph_dfsph_step_f32(
            st->eng, (__bridge void *)st->o_pm_in, (__bridge void *)st->o_vel_in,
            (__bridge void *)st->o_pm_out, (__bridge void *)st->o_vel_out,
            (__bridge void *)st->o_rho_out, (__bridge void *)st->o_orig_out,
            &st->dfp, NULL);
    case SVS_HETERO_QUERY:
        return bm_gpu_sph_neighbor_query_f32(
            st->eng, (__bridge void *)st->o_pm_in, (__bridge void *)st->o_rho_in,
            (__bridge void *)st->o_attr_in, (__bridge void *)st->o_cr_in,
            (__bridge void *)st->o_attr_out, (__bridge void *)st->o_cnt_out,
            &st->qp, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(sph_vs_state *st, svs_cand c)
{
    if (is_mpsg_cand(c)) {
        if (st->kind == SVS_GPU_BUILD_GRID) return run_mpsg_grid(st, c);
        if (st->kind == SVS_HETERO_FORCES) return run_cp_mpsg_forces(st, c);
        return run_cp_mpsg_density_or_query(st, c);
    }
    const int threads = (c == SC_GCD_1T) ? 1 : (int)SVS_CPU_THREADS;
    switch (st->kind) {
    case SVS_GPU_BUILD_GRID:
        base_build_grid_cpu(st, st->b_pm_in, st->b_vel_in, NULL, st->b_pm_out,
                            st->b_vel_out, st->b_orig_out, st->b_cr_out, threads);
        return BM_OK;
    case SVS_HETERO_DENSITY:
        base_density_cpu(st, st->b_pm_in, st->b_cr_in, st->b_rho_out,
                         st->b_pres_out, c == SC_VFORCE_10C, threads);
        return BM_OK;
    case SVS_HETERO_FORCES:
        base_forces_cpu(st, st->b_pm_in, st->b_vel_in, st->b_rho_in,
                        st->b_pres_in, st->b_cr_in, st->b_acc_out, &st->fp,
                        c == SC_VFORCE_10C, threads);
        return BM_OK;
    case SVS_GPU_WCSPH:
        base_wcsph_cpu(st, c == SC_VFORCE_10C, threads);
        return BM_OK;
    case SVS_GPU_DFSPH:
        base_dfsph_cpu(st, c == SC_VFORCE_10C, threads);
        return BM_OK;
    case SVS_HETERO_QUERY:
        base_query_cpu(st, c == SC_VDSP_10C, threads);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static const char *svs_cand_name(svs_cand c)
{
    switch (c) {
    case SC_GCD_10C: return "gcd.10c";
    case SC_GCD_1T: return "gcd.1t";
    case SC_VFORCE_10C: return "vforce.10c";
    case SC_VDSP_10C: return "vdsp.10c";
    case SC_MPSG_L1: return "mpsg.L1.ev";
    case SC_MPSG_L0: return "mpsg.L0.ev";
    case SC_MPSG_EX_L1: return "mpsg.exL1.ev";
    case SC_MPSG_EX_L0: return "mpsg.exL0.ev";
    }
    return "unknown";
}

static bm_status svs_sample(void *ptr, int side, uint32_t calls, uint64_t *ns)
{
    sph_vs_state *st = (sph_vs_state *)ptr;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status ms =
            (side == VS_OURS) ? run_ours_once(st) : run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_sph_prepare
// ---------------------------------------------------------------------------

bm_status vs_sph_prepare(const vs_request *request, vs_pair *pair, char *message,
                         size_t message_size)
{
    @autoreleasepool {
        if (!request || !pair || !request->name) return BM_ERR_ARG;
        memset(pair, 0, sizeof *pair);

        svs_kind kind;
        int want_dims = 1;
        if (strcmp(request->name, "gpu.sph.build_grid.f32") == 0) {
            kind = SVS_GPU_BUILD_GRID;
            want_dims = 1;
        } else if (strcmp(request->name, "sph.hetero.density.f32") == 0) {
            kind = SVS_HETERO_DENSITY;
            want_dims = 1;
        } else if (strcmp(request->name, "sph.hetero.forces.f32") == 0) {
            kind = SVS_HETERO_FORCES;
            want_dims = 1;
        } else if (strcmp(request->name, "gpu.sph.wcsph_step.f32") == 0) {
            kind = SVS_GPU_WCSPH;
            want_dims = 2;
        } else if (strcmp(request->name, "gpu.sph.dfsph_step.f32") == 0) {
            kind = SVS_GPU_DFSPH;
            want_dims = 2;
        } else if (strcmp(request->name, "sph.hetero.neighbor_query.f32") == 0) {
            kind = SVS_HETERO_QUERY;
            want_dims = 2;
        } else {
            snprintf(message, message_size, "unknown sph case %s", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dimension(s)",
                     request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)UINT32_MAX) {
                snprintf(message, message_size, "dimension %d out of uint32 range",
                         i);
                return BM_ERR_RANGE;
            }
        }
        const uint32_t N = (uint32_t)request->dims[0];
        const uint32_t AUX = (want_dims == 2) ? (uint32_t)request->dims[1] : 1u;
        if ((kind == SVS_GPU_WCSPH || kind == SVS_GPU_DFSPH) &&
            AUX > BM_SPH_MAX_SUBSTEPS) {
            snprintf(message, message_size, "substeps %u exceeds max %u", AUX,
                     BM_SPH_MAX_SUBSTEPS);
            return BM_ERR_RANGE;
        }
        if (kind == SVS_HETERO_QUERY && AUX > BM_SPH_MAX_QUERY_CHANNELS) {
            snprintf(message, message_size, "channels %u exceeds max %u", AUX,
                     BM_SPH_MAX_QUERY_CHANNELS);
            return BM_ERR_RANGE;
        }

        // Strict <= 6 GiB RAM cap before any allocation
        uint64_t est_bytes = (uint64_t)N * 512ull;
        if (kind == SVS_HETERO_QUERY) {
            if ((uint64_t)N > SVS_MAX_RAM_BYTES / ((uint64_t)AUX * 32ull)) {
                snprintf(message, message_size,
                         "requested size exceeds 6 GiB memory cap");
                return BM_ERR_RANGE;
            }
            est_bytes += (uint64_t)N * (uint64_t)AUX * 24ull;
        }
        if (est_bytes > SVS_MAX_RAM_BYTES) {
            snprintf(message, message_size,
                     "requested size exceeds 6 GiB memory cap");
            return BM_ERR_RANGE;
        }

        bm_status ms = svs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        sph_vs_state *st = (sph_vs_state *)calloc(1u, sizeof *st);
        if (!st) return BM_ERR_MEMORY;
        st->kind = kind;
        st->n = N;
        st->aux = AUX;

        const bm_sph_mode mode =
            (kind == SVS_HETERO_DENSITY || kind == SVS_HETERO_FORCES ||
             kind == SVS_HETERO_QUERY)
                ? BM_SPH_HETERO
                : BM_SPH_GPU;
        ms = bm_gpu_sph_create((__bridge void *)g_svs_dev,
                               (__bridge void *)g_svs_q, mode, &st->eng, message,
                               message_size);
        if (ms != BM_OK) {
            svs_release(st);
            return ms;
        }

        // Allocate host inputs & generate realistic 3D fluid block
        st->b_pm_in = (float *)malloc((size_t)N * 16u);
        st->b_vel_in = (float *)malloc((size_t)N * 16u);
        if (!st->b_pm_in || !st->b_vel_in) {
            svs_release(st);
            return BM_ERR_MEMORY;
        }
        float h = 0.0f, rho0 = 0.0f, cs = 0.0f;
        svs_make_scene(N, kind == SVS_GPU_BUILD_GRID, st->b_pm_in, st->b_vel_in,
                       &st->grid, &st->bounds, &h, &rho0, &cs);
        st->ncells = st->grid.nx * st->grid.ny * st->grid.nz;
        if ((uint64_t)st->grid.nx * st->grid.ny * st->grid.nz > BM_SPH_MAX_CELLS) {
            snprintf(message, message_size, "grid cells exceed BM_SPH_MAX_CELLS");
            svs_release(st);
            return BM_ERR_RANGE;
        }

        // Populate exact parameter structs
        st->gp = (bm_sph_build_grid_params){N, st->grid, 0u, 0u};
        st->dp = (bm_sph_density_params){N, st->grid, BM_SPH_KERNEL_WENDLAND_C2,
                                         h, rho0, cs, 7.0f, 0u, 0u};
        st->fp = (bm_sph_forces_params){N,
                                        st->grid,
                                        BM_SPH_KERNEL_WENDLAND_C2,
                                        h,
                                        rho0,
                                        cs,
                                        0.01f,
                                        0.0f,
                                        0.05f,
                                        0.0f,
                                        -9.81f,
                                        0.0f,
                                        0u,
                                        0u};
        if (kind == SVS_GPU_DFSPH) {
            st->fp.surface_tension = 0.0f;
            st->fp.sound_speed = 0.0f;
        }
        st->wp = (bm_sph_wcsph_params){N,
                                       AUX,
                                       st->grid,
                                       st->bounds,
                                       BM_SPH_KERNEL_WENDLAND_C2,
                                       h,
                                       0.0005f,
                                       rho0,
                                       cs,
                                       7.0f,
                                       0.01f,
                                       0.0f,
                                       0.02f,
                                       0.0f,
                                       -9.81f,
                                       0.0f,
                                       0u,
                                       0u};
        if (kind == SVS_GPU_WCSPH) {
            st->fp.surface_tension = st->wp.surface_tension;
        }
        st->dfp = (bm_sph_dfsph_params){N,
                                        AUX,
                                        st->grid,
                                        st->bounds,
                                        BM_SPH_KERNEL_WENDLAND_C2,
                                        h,
                                        0.001f,
                                        rho0,
                                        0.01f,
                                        0.0f,
                                        0.0f,
                                        -9.81f,
                                        0.0f,
                                        0.5f,
                                        1.0e-3f,
                                        1.0e-3f,
                                        20u,
                                        10u,
                                        0u,
                                        0u};
        st->qp = (bm_sph_query_params){N,
                                       AUX,
                                       st->grid,
                                       BM_SPH_KERNEL_WENDLAND_C2,
                                       BM_SPH_QUERY_SHEPARD,
                                       h,
                                       0.0f,
                                       0u,
                                       0u};

        // Pre-allocate zero-malloc scratch & buffers per case
        st->sc_vf = (float *)malloc((size_t)SVS_CPU_THREADS *
                                    SVS_VFORCE_CHUNK * 16u * sizeof(float));
        if (!st->sc_vf) { svs_release(st); return BM_ERR_MEMORY; }

        double *ref0 = NULL, *ref1 = NULL;
        uint32_t *ref_u0 = NULL, *ref_u1 = NULL, *ref_u2 = NULL;

        if (kind == SVS_GPU_BUILD_GRID) {
            st->o_pm_in = svs_alloc_shared((size_t)N * 16u);
            st->o_vel_in = svs_alloc_shared((size_t)N * 16u);
            st->o_pm_out = svs_alloc_shared((size_t)N * 16u);
            st->o_vel_out = svs_alloc_shared((size_t)N * 16u);
            st->o_orig_out = svs_alloc_shared((size_t)N * 4u);
            st->o_cr_out = svs_alloc_shared((size_t)st->ncells * 8u);
            st->b_pm_out = (float *)malloc((size_t)N * 16u);
            st->b_vel_out = (float *)malloc((size_t)N * 16u);
            st->b_orig_out = (uint32_t *)malloc((size_t)N * 4u);
            st->b_cr_out = (uint32_t *)malloc((size_t)st->ncells * 8u);
            st->sc_k0 = (uint32_t *)malloc((size_t)N * 4u);
            st->sc_v0 = (uint32_t *)malloc((size_t)N * 4u);
            st->sc_k1 = (uint32_t *)malloc((size_t)N * 4u);
            st->sc_v1 = (uint32_t *)malloc((size_t)N * 4u);
            ref_u0 = (uint32_t *)malloc((size_t)N * 4u);
            ref_u1 = (uint32_t *)malloc((size_t)N * 4u);
            ref_u2 = (uint32_t *)malloc((size_t)st->ncells * 8u);
            if (!st->o_pm_in || !st->o_vel_in || !st->o_pm_out || !st->o_vel_out ||
                !st->o_orig_out || !st->o_cr_out || !st->b_pm_out || !st->b_vel_out ||
                !st->b_orig_out || !st->b_cr_out || !st->sc_k0 || !st->sc_v0 ||
                !st->sc_k1 || !st->sc_v1 || !ref_u0 || !ref_u1 || !ref_u2) {
                free(ref_u0); free(ref_u1); free(ref_u2);
                svs_release(st);
                return BM_ERR_MEMORY;
            }
            memcpy(st->o_pm_in.contents, st->b_pm_in, (size_t)N * 16u);
            memcpy(st->o_vel_in.contents, st->b_vel_in, (size_t)N * 16u);
            if (!ref_build_grid_f64(st->b_pm_in, st->b_vel_in, N, &st->grid,
                                    ref_u0, ref_u2, ref_u1, NULL, NULL)) {
                free(ref_u0); free(ref_u1); free(ref_u2);
                svs_release(st);
                return BM_ERR_MEMORY;
            }
            st->has_mpsg = build_mpsg_grid(st);
        } else if (kind == SVS_HETERO_DENSITY || kind == SVS_HETERO_FORCES ||
                   kind == SVS_HETERO_QUERY) {
            // Sort fluid particles into Morton order first so cell_ranges are valid
            float *pm_s = (float *)malloc((size_t)N * 16u);
            float *vl_s = (float *)malloc((size_t)N * 16u);
            uint32_t *oid_s = (uint32_t *)malloc((size_t)N * 4u);
            st->b_cr_in = (uint32_t *)malloc((size_t)st->ncells * 8u);
            if (!pm_s || !vl_s || !oid_s || !st->b_cr_in) {
                free(pm_s); free(vl_s); free(oid_s);
                svs_release(st);
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_sph_build_grid_f32(st->b_pm_in, st->b_vel_in, NULL, pm_s,
                                           vl_s, oid_s, st->b_cr_in, &st->gp,
                                           NULL);
            if (ms != BM_OK) {
                free(pm_s); free(vl_s); free(oid_s);
                svs_release(st);
                return ms;
            }
            memcpy(st->b_pm_in, pm_s, (size_t)N * 16u);
            memcpy(st->b_vel_in, vl_s, (size_t)N * 16u);
            free(pm_s); free(vl_s); free(oid_s);

            st->o_pm_in = svs_alloc_shared((size_t)N * 16u);
            st->o_cr_in = svs_alloc_shared((size_t)st->ncells * 8u);
            if (!st->o_pm_in || !st->o_cr_in) {
                svs_release(st);
                return BM_ERR_MEMORY;
            }
            memcpy(st->o_pm_in.contents, st->b_pm_in, (size_t)N * 16u);
            memcpy(st->o_cr_in.contents, st->b_cr_in, (size_t)st->ncells * 8u);

            if (kind == SVS_HETERO_DENSITY) {
                st->o_rho_out = svs_alloc_shared((size_t)N * 4u);
                st->o_pres_out = svs_alloc_shared((size_t)N * 4u);
                st->b_rho_out = (float *)malloc((size_t)N * 4u);
                st->b_pres_out = (float *)malloc((size_t)N * 4u);
                ref0 = (double *)malloc((size_t)N * sizeof(double));
                ref1 = (double *)malloc((size_t)N * sizeof(double));
                if (!st->o_rho_out || !st->o_pres_out || !st->b_rho_out ||
                    !st->b_pres_out || !ref0 || !ref1) {
                    free(ref0); free(ref1); svs_release(st);
                    return BM_ERR_MEMORY;
                }
                ref_density_f64(st->b_pm_in, st->b_cr_in, &st->dp, ref0, ref1);
                st->has_mpsg = build_cp_mpsg_density_or_query(st);
            } else if (kind == SVS_HETERO_FORCES) {
                st->b_rho_in = (float *)malloc((size_t)N * 4u);
                st->b_pres_in = (float *)malloc((size_t)N * 4u);
                st->b_acc_out = (float *)malloc((size_t)N * 16u);
                st->sc_nrm = (float *)malloc((size_t)N * 16u);
                st->o_vel_in = svs_alloc_shared((size_t)N * 16u);
                st->o_rho_in = svs_alloc_shared((size_t)N * 4u);
                st->o_pres_in = svs_alloc_shared((size_t)N * 4u);
                st->o_acc_out = svs_alloc_shared((size_t)N * 16u);
                ref0 = (double *)malloc((size_t)N * 4u * sizeof(double));
                if (!st->b_rho_in || !st->b_pres_in || !st->b_acc_out ||
                    !st->sc_nrm || !st->o_vel_in || !st->o_rho_in ||
                    !st->o_pres_in || !st->o_acc_out || !ref0) {
                    free(ref0); svs_release(st); return BM_ERR_MEMORY;
                }
                ms = bm_cpu_sph_density_pressure_f32(st->b_pm_in, st->b_cr_in,
                                                     st->b_rho_in, st->b_pres_in,
                                                     &st->dp, NULL);
                if (ms != BM_OK) {
                    free(ref0); svs_release(st); return ms;
                }
                memcpy(st->o_vel_in.contents, st->b_vel_in, (size_t)N * 16u);
                memcpy(st->o_rho_in.contents, st->b_rho_in, (size_t)N * 4u);
                memcpy(st->o_pres_in.contents, st->b_pres_in, (size_t)N * 4u);
                if (!ref_forces_f64(st->b_pm_in, st->b_vel_in, st->b_rho_in,
                                    st->b_pres_in, st->b_cr_in, &st->fp,
                                    ref0)) {
                    free(ref0); svs_release(st); return BM_ERR_MEMORY;
                }
                st->has_mpsg = build_cp_mpsg_forces(st);
            } else {
                // SVS_HETERO_QUERY
                st->b_rho_in = (float *)malloc((size_t)N * 4u);
                st->b_attr_in = (float *)malloc((size_t)N * AUX * 4u);
                st->b_attr_out = (float *)malloc((size_t)N * AUX * 4u);
                st->b_cnt_out = (uint32_t *)malloc((size_t)N * 4u);
                st->o_rho_in = svs_alloc_shared((size_t)N * 4u);
                st->o_attr_in = svs_alloc_shared((size_t)N * AUX * 4u);
                st->o_attr_out = svs_alloc_shared((size_t)N * AUX * 4u);
                st->o_cnt_out = svs_alloc_shared((size_t)N * 4u);
                ref0 = (double *)malloc((size_t)N * AUX * sizeof(double));
                ref_u0 = (uint32_t *)malloc((size_t)N * 4u);
                ref_u1 = (uint32_t *)malloc((size_t)N * 4u);
                if (!st->b_rho_in || !st->b_attr_in || !st->b_attr_out ||
                    !st->b_cnt_out || !st->o_rho_in || !st->o_attr_in ||
                    !st->o_attr_out || !st->o_cnt_out || !ref0 || !ref_u0 ||
                    !ref_u1) {
                    free(ref0); free(ref_u0); free(ref_u1); svs_release(st);
                    return BM_ERR_MEMORY;
                }
                ms = bm_cpu_sph_density_pressure_f32(st->b_pm_in, st->b_cr_in,
                                                     st->b_rho_in, NULL,
                                                     &st->dp, NULL);
                if (ms != BM_OK) {
                    free(ref0); free(ref_u0); free(ref_u1); svs_release(st);
                    return ms;
                }
                dispatch_apply(
                    SVS_CPU_THREADS,
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    ^(size_t tid) {
                        const uint32_t lo =
                            (uint32_t)(((uint64_t)N * tid) / SVS_CPU_THREADS);
                        const uint32_t hi =
                            (uint32_t)(((uint64_t)N * (tid + 1u)) / SVS_CPU_THREADS);
                        uint64_t rng = 0xA1723456ull ^ (tid * 0x9E3779B97F4A7C15ull);
                        for (uint32_t i = lo; i < hi; i++) {
                            float *dst = st->b_attr_in + (size_t)i * AUX;
                            for (uint32_t k = 0u; k < AUX; k++) {
                                dst[k] = (float)(2.0 * svs_u01(&rng) - 1.0);
                            }
                        }
                    });
                memcpy(st->o_rho_in.contents, st->b_rho_in, (size_t)N * 4u);
                memcpy(st->o_attr_in.contents, st->b_attr_in, (size_t)N * AUX * 4u);
                ref_query_shepard_f64(st->b_pm_in, st->b_rho_in, st->b_attr_in,
                                      st->b_cr_in, &st->qp, ref0, ref_u0, ref_u1);
                st->has_mpsg = build_cp_mpsg_density_or_query(st);
            }
        } else {
            // SVS_GPU_WCSPH or SVS_GPU_DFSPH
            st->o_pm_in = svs_alloc_shared((size_t)N * 16u);
            st->o_vel_in = svs_alloc_shared((size_t)N * 16u);
            st->o_pm_out = svs_alloc_shared((size_t)N * 16u);
            st->o_vel_out = svs_alloc_shared((size_t)N * 16u);
            st->o_rho_out = svs_alloc_shared((size_t)N * 4u);
            st->o_orig_out = svs_alloc_shared((size_t)N * 4u);
            st->b_pm_out = (float *)malloc((size_t)N * 16u);
            st->b_vel_out = (float *)malloc((size_t)N * 16u);
            st->b_rho_out = (float *)malloc((size_t)N * 4u);
            st->b_orig_out = (uint32_t *)malloc((size_t)N * 4u);
            st->sc_k0 = (uint32_t *)malloc((size_t)N * 4u);
            st->sc_v0 = (uint32_t *)malloc((size_t)N * 4u);
            st->sc_k1 = (uint32_t *)malloc((size_t)N * 4u);
            st->sc_v1 = (uint32_t *)malloc((size_t)N * 4u);
            st->sc_pos_a = (float *)malloc((size_t)N * 16u);
            st->sc_pos_b = (float *)malloc((size_t)N * 16u);
            st->sc_vel_a = (float *)malloc((size_t)N * 16u);
            st->sc_vel_b = (float *)malloc((size_t)N * 16u);
            st->sc_acc = (float *)malloc((size_t)N * 16u);
            st->sc_nrm = (float *)malloc((size_t)N * 16u);
            st->sc_rho = (float *)malloc((size_t)N * 4u);
            st->sc_pres = (float *)malloc((size_t)N * 4u);
            st->sc_inv_d = (float *)malloc((size_t)N * 4u);
            st->sc_kbuf = (float *)malloc((size_t)N * 4u);
            st->sc_id_a = (uint32_t *)malloc((size_t)N * 4u);
            st->sc_id_b = (uint32_t *)malloc((size_t)N * 4u);
            st->sc_cr = (uint32_t *)malloc((size_t)st->ncells * 8u);
            ref0 = (double *)malloc((size_t)N * 4u * sizeof(double));
            ref1 = (double *)malloc((size_t)N * 4u * sizeof(double));
            if (!st->o_pm_in || !st->o_vel_in || !st->o_pm_out || !st->o_vel_out ||
                !st->o_rho_out || !st->o_orig_out || !st->b_pm_out ||
                !st->b_vel_out || !st->b_rho_out || !st->b_orig_out ||
                !st->sc_k0 || !st->sc_v0 || !st->sc_k1 || !st->sc_v1 ||
                !st->sc_pos_a || !st->sc_pos_b || !st->sc_vel_a ||
                !st->sc_vel_b || !st->sc_acc || !st->sc_nrm || !st->sc_rho ||
                !st->sc_pres || !st->sc_inv_d || !st->sc_kbuf || !st->sc_id_a ||
                !st->sc_id_b || !st->sc_cr || !ref0 || !ref1) {
                free(ref0); free(ref1); svs_release(st); return BM_ERR_MEMORY;
            }
            memcpy(st->o_pm_in.contents, st->b_pm_in, (size_t)N * 16u);
            memcpy(st->o_vel_in.contents, st->b_vel_in, (size_t)N * 16u);
            int ref_ok = (kind == SVS_GPU_WCSPH)
                             ? ref_wcsph_f64(st->b_pm_in, st->b_vel_in, &st->wp,
                                             ref0, ref1, NULL)
                             : ref_dfsph_f64(st->b_pm_in, st->b_vel_in, &st->dfp,
                                             ref0, ref1, NULL);
            if (!ref_ok) {
                free(ref0); free(ref1); svs_release(st); return BM_ERR_MEMORY;
            }
        }

        // Verification lambda for both OURS and BASE
        void (^verify_side)(int is_ours, int is_mpsg, int *pass_out, char *chk,
                            size_t chk_sz) =
            ^(int is_ours, int is_mpsg, int *pass_out, char *chk, size_t chk_sz) {
                if (kind == SVS_GPU_BUILD_GRID) {
                    float *pmo = is_ours
                                     ? (float *)st->o_pm_out.contents
                                     : (is_mpsg ? (float *)st->mg_pm_out.contents
                                                : st->b_pm_out);
                    float *vlo = is_ours
                                     ? (float *)st->o_vel_out.contents
                                     : (is_mpsg ? (float *)st->mg_vel_out.contents
                                                : st->b_vel_out);
                    uint32_t *oo =
                        is_ours
                            ? (uint32_t *)st->o_orig_out.contents
                            : (is_mpsg ? (uint32_t *)st->mg_orig_out.contents
                                       : st->b_orig_out);
                    uint32_t *cro =
                        is_ours ? (uint32_t *)st->o_cr_out.contents : st->b_cr_out;
                    if ((is_ours && request->corrupt == VS_OURS) ||
                        (!is_ours && request->corrupt == VS_BASE)) {
                        pmo[0] = NAN;
                    }
                    svs_verify_grid(st->b_pm_in, st->b_vel_in, pmo, vlo, oo, cro,
                                    ref_u0, ref_u1, ref_u2, N, &st->grid,
                                    pass_out, chk, chk_sz);
                } else if (kind == SVS_HETERO_DENSITY) {
                    float *ro = is_ours ? (float *)st->o_rho_out.contents
                                        : st->b_rho_out;
                    float *po = is_ours ? (float *)st->o_pres_out.contents
                                        : st->b_pres_out;
                    if ((is_ours && request->corrupt == VS_OURS) ||
                        (!is_ours && request->corrupt == VS_BASE)) {
                        ro[0] = NAN;
                    }
                    int p0 = 0, p1 = 0;
                    double rl0 = 0.0, ma0 = 0.0, rl1 = 0.0, ma1 = 0.0;
                    svs_check_f32_strict(ro, ref0, N, 1e-4, 5e-4, &p0, &rl0, &ma0);
                    svs_check_f32_strict(po, ref1, N, 1e-4, 5e-4, &p1, &rl1, &ma1);
                    *pass_out = p0 && p1;
                    snprintf(chk, chk_sz, "rho rel=%.2e pres rel=%.2e", rl0, rl1);
                } else if (kind == SVS_HETERO_FORCES) {
                    float *ao = is_ours ? (float *)st->o_acc_out.contents
                                        : st->b_acc_out;
                    if ((is_ours && request->corrupt == VS_OURS) ||
                        (!is_ours && request->corrupt == VS_BASE)) {
                        ao[0] = NAN;
                    }
                    double rl = 0.0, ma = 0.0;
                    svs_check_f32_strict(ao, ref0, (size_t)N * 4u, 1e-4, 1e-3,
                                         pass_out, &rl, &ma);
                    snprintf(chk, chk_sz, "acc rel=%.2e max=%.2e", rl, ma);
                } else if (kind == SVS_GPU_WCSPH || kind == SVS_GPU_DFSPH) {
                    float *po = is_ours ? (float *)st->o_pm_out.contents
                                        : st->b_pm_out;
                    float *vo = is_ours ? (float *)st->o_vel_out.contents
                                        : st->b_vel_out;
                    if ((is_ours && request->corrupt == VS_OURS) ||
                        (!is_ours && request->corrupt == VS_BASE)) {
                        po[0] = NAN;
                    }
                    int p0 = 0, p1 = 0;
                    double rl0 = 0.0, ma0 = 0.0, rl1 = 0.0, ma1 = 0.0;
                    svs_check_f32_strict(po, ref0, (size_t)N * 4u, 1e-3, 5e-3,
                                         &p0, &rl0, &ma0);
                    svs_check_f32_strict(vo, ref1, (size_t)N * 4u, 1e-3, 5e-3,
                                         &p1, &rl1, &ma1);
                    *pass_out = p0 && p1;
                    snprintf(chk, chk_sz, "pos rel=%.2e vel rel=%.2e", rl0, rl1);
                } else {
                    // SVS_HETERO_QUERY
                    float *ao = is_ours ? (float *)st->o_attr_out.contents
                                        : st->b_attr_out;
                    uint32_t *co = is_ours ? (uint32_t *)st->o_cnt_out.contents
                                           : st->b_cnt_out;
                    if ((is_ours && request->corrupt == VS_OURS) ||
                        (!is_ours && request->corrupt == VS_BASE)) {
                        ao[0] = NAN;
                    }
                    int p0 = 0, p1 = 1;
                    double rl = 0.0, ma = 0.0;
                    svs_check_f32_strict(ao, ref0, (size_t)N * AUX, 1e-4, 5e-4,
                                         &p0, &rl, &ma);
                    uint32_t bad_cnt = 0u;
                    for (uint32_t i = 0u; i < N; i++) {
                        if (co[i] < ref_u0[i] || co[i] > ref_u1[i]) {
                            p1 = 0;
                            bad_cnt++;
                        }
                    }
                    *pass_out = p0 && p1;
                    snprintf(chk, chk_sz, "attr rel=%.2e bad_cnt=%u", rl, bad_cnt);
                }
            };

        // Run OURS once and verify 100% of outputs
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref_u0); free(ref_u1); free(ref_u2);
            snprintf(message, message_size, "ours execution failed (%d)", (int)ms);
            svs_release(st);
            return ms;
        }
        verify_side(1, 0, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);

        // Enumerate, verify, and trial all baseline candidates; pick fastest passing
        svs_cand cands[SVS_MAX_CANDS];
        int ncands = 0;
        if (kind == SVS_GPU_BUILD_GRID) {
            cands[ncands++] = SC_GCD_10C;
            cands[ncands++] = SC_GCD_1T;
        } else if (kind == SVS_HETERO_QUERY) {
            cands[ncands++] = SC_VDSP_10C;
            cands[ncands++] = SC_GCD_10C;
        } else {
            cands[ncands++] = SC_VFORCE_10C;
            cands[ncands++] = SC_GCD_10C;
            if (N <= 8192u) cands[ncands++] = SC_GCD_1T;
        }
        if (st->has_mpsg) {
            cands[ncands++] = SC_MPSG_L1;
            cands[ncands++] = SC_MPSG_L0;
            cands[ncands++] = SC_MPSG_EX_L1;
            cands[ncands++] = SC_MPSG_EX_L0;
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            svs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                verify_side(0, is_mpsg_cand(c), &c_pass, c_chk, sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 ||
                           (bm_cpu_now_ns() - w0 < SVS_TRIAL_WARM_NS &&
                            w_runs < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[SVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < SVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, SVS_TRIAL_SAMPLES, sizeof(double),
                              svs_cmp_double);
                        med_ns = samples[SVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = svs_cand_name(c);
            if (tpos + 1u < sizeof pair->trials) {
                const size_t rem_sz = sizeof pair->trials - tpos;
                int nwr = snprintf(pair->trials + tpos, rem_sz,
                                   "%s%s=%.4g", tpos > 0u ? " " : "", cname,
                                   isfinite(med_ns) ? med_ns : INFINITY);
                if (nwr > 0) {
                    tpos = ((size_t)nwr < rem_sz)
                               ? (tpos + (size_t)nwr)
                               : (sizeof pair->trials - 1u);
                }
            }
            double sh = isfinite(med_ns) ? svs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
            if (c == SC_MPSG_L1 && request->corrupt != VS_BASE &&
                verify_ns >= 1500000000ull && best_pass &&
                best_shown < (double)verify_ns * 0.05) {
                break;
            }
        }

        free(ref0); free(ref1); free(ref_u0); free(ref_u1); free(ref_u2);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            svs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 svs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);

        // Honest problem-minimum bytes & arithmetic FLOPs
        const double nd = (double)N, ad = (double)AUX, nc = (double)st->ncells;
        if (kind == SVS_GPU_BUILD_GRID) {
            pair->bytes = nd * (16.0 + 16.0 + 16.0 + 16.0 + 4.0) + nc * 8.0;
            pair->flops = nd * 24.0;
        } else if (kind == SVS_HETERO_DENSITY) {
            pair->bytes = nd * (16.0 + 4.0 + 4.0) + nc * 8.0;
            pair->flops = nd * (216.0 * 10.0 + 32.0 * 18.0 + 10.0);
        } else if (kind == SVS_HETERO_FORCES) {
            pair->bytes = nd * (16.0 + 16.0 + 4.0 + 4.0 + 16.0) + nc * 8.0;
            pair->flops = nd * (2.0 * 216.0 * 10.0 + 32.0 * 75.0);
        } else if (kind == SVS_GPU_WCSPH) {
            pair->bytes = ad * (nd * 96.0 + nc * 8.0);
            pair->flops = ad * nd * 6000.0;
        } else if (kind == SVS_GPU_DFSPH) {
            pair->bytes = ad * (nd * 128.0 + nc * 8.0);
            pair->flops = ad * nd * 15000.0;
        } else {
            pair->bytes = nd * (16.0 + 4.0 + 2.0 * ad * 4.0 + 4.0) + nc * 8.0;
            pair->flops = nd * (216.0 * 10.0 + 32.0 * (2.0 * ad + 18.0));
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = svs_sample;
        pair->release = svs_release;
        return BM_OK;
    }
}
