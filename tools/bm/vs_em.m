// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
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

#include <baremetal/em.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define EM_VS_TRIAL_SAMPLES 5
#define EM_VS_TRIAL_WARM_NS 10000000ull
#define EM_VS_SPIN_TIMEOUT_NS 60000000000ull
#define EM_VS_GCD_PARTS 10u
// Keep total per-case allocation safely below half of 24 GiB unified RAM.
#define EM_VS_MAX_MEM_BYTES ((size_t)8u << 30)
#define EM_VS_PI 3.14159265358979323846264338327950288

typedef enum em_vs_case {
    EM_VS_YEE_GPU = 0,
    EM_VS_YEE_HETERO = 1,
    EM_VS_CPML_GPU = 2,
    EM_VS_ADE_GPU = 3,
    EM_VS_DFT_GPU = 4,
    EM_VS_POYNTING_HETERO = 5,
} em_vs_case;

typedef enum em_cand_kind {
    EM_CAND_CPU_1T = 0,
    EM_CAND_GCD_10C = 1,
    EM_CAND_VDSP_GCD10 = 2,
    EM_CAND_CBLAS = 3,
    EM_CAND_MPSGRAPH = 4,
} em_cand_kind;

static id<MTLDevice> g_em_vs_dev;
static id<MTLCommandQueue> g_em_vs_queue;
static id<MTLSharedEvent> g_em_vs_ev;
static uint64_t g_em_vs_sig;

static bm_status open_em_vs_metal(char *message, size_t message_size)
{
    if (g_em_vs_dev != nil) {
        return BM_OK;
    }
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
    g_em_vs_dev = dev;
    g_em_vs_queue = q;
    g_em_vs_ev = ev;
    return BM_OK;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int add_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (b > SIZE_MAX - a) {
        return 1;
    }
    *out = a + b;
    return 0;
}

static inline size_t align128_sz(size_t v)
{
    return (v + 127u) & ~(size_t)127u;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rand_f32(uint64_t *s, float lo, float hi)
{
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (double)(hi - lo));
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_double(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static id<MTLBuffer> new_shared_buf(size_t bytes)
{
    return [g_em_vs_dev newBufferWithLength:bytes > 0u ? bytes : 64u
                                    options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_vs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_em_vs_sig;
        [cb encodeSignalEvent:g_em_vs_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_em_vs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > EM_VS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

typedef struct em_vs_cpml_layout {
    size_t x_off;
    size_t y_off;
    size_t z_off;
    size_t x_slab;
    size_t y_slab;
    size_t z_slab;
    size_t total_floats;
} em_vs_cpml_layout;

static void compute_cpml_layout(const bm_em_cpml_desc *d,
                                em_vs_cpml_layout *L)
{
    const size_t nx = d->fdtd.nx, ny = d->fdtd.ny, nz = d->fdtd.nz;
    L->x_slab = nz * ny * (size_t)(2u * d->pml_x);
    L->y_slab = nz * (size_t)(2u * d->pml_y) * nx;
    L->z_slab = (size_t)(2u * d->pml_z) * ny * nx;
    const size_t xb = align128_sz(4u * L->x_slab * sizeof(float));
    const size_t yb = align128_sz(4u * L->y_slab * sizeof(float));
    const size_t zb = align128_sz(4u * L->z_slab * sizeof(float));
    L->x_off = 0u;
    L->y_off = xb / sizeof(float);
    L->z_off = (xb + yb) / sizeof(float);
    L->total_floats = (xb + yb + zb) / sizeof(float);
}

typedef struct em_vs_ade_c64 {
    double dt_half;
    double ca_ade;
    double cb_ade;
    uint32_t n_poles;
    uint32_t is_lorentz[BM_EM_ADE_MAX_POLES];
    uint32_t plane_off[BM_EM_ADE_MAX_POLES];
    double kp[BM_EM_ADE_MAX_POLES];
    double gp[BM_EM_ADE_MAX_POLES];
    double bp[BM_EM_ADE_MAX_POLES];
    uint32_t total_planes;
} em_vs_ade_c64;

static void compute_ade_c64(const bm_em_ade_desc *desc, em_vs_ade_c64 *C)
{
    memset(C, 0, sizeof *C);
    const double dt = (double)desc->fdtd.dt;
    const double eps0 = (double)desc->eps0;
    C->dt_half = 0.5 * dt;
    C->n_poles = desc->n_poles;
    double sum_bp = 0.0;
    uint32_t cur = 0u;
    for (uint32_t p = 0u; p < desc->n_poles; p++) {
        const bm_em_ade_pole *pl = &desc->poles[p];
        const double gamma = (double)pl->gamma;
        C->plane_off[p] = cur;
        if (pl->kind == BM_EM_POLE_DRUDE) {
            const double wp = (double)pl->omega_p;
            const double beta = eps0 * wp * wp;
            const double dp = 1.0 + 0.5 * gamma * dt;
            C->is_lorentz[p] = 0u;
            C->kp[p] = (1.0 - 0.5 * gamma * dt) / dp;
            C->gp[p] = 0.0;
            C->bp[p] = (0.5 * beta * dt) / dp;
            sum_bp += C->bp[p];
            cur += 3u;
        } else {
            const double w0 = (double)pl->omega_0;
            const double w0sq = w0 * w0;
            const double beta = eps0 * (double)pl->delta_eps * w0sq;
            const double dp = 1.0 + 0.5 * gamma * dt + 0.25 * w0sq * dt * dt;
            C->is_lorentz[p] = 1u;
            C->kp[p] = (1.0 - 0.5 * gamma * dt - 0.25 * w0sq * dt * dt) / dp;
            C->gp[p] = -(w0sq * dt) / dp;
            C->bp[p] = (0.5 * beta * dt) / dp;
            sum_bp += C->bp[p];
            cur += 6u;
        }
    }
    C->total_planes = cur;
    const double c_eps = (eps0 * (double)desc->eps_inf) / dt;
    const double denom = c_eps + 0.5 * (double)desc->sigma_e + 0.5 * sum_bp;
    C->ca_ade = (c_eps - 0.5 * (double)desc->sigma_e - 0.5 * sum_bp) / denom;
    C->cb_ade = 1.0 / denom;
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Parallel Reference Solvers (Outside Timing)
// ---------------------------------------------------------------------------

static void ref_yee_f64(const bm_em_fdtd_desc *d, double *e, double *h,
                        const double *mat_e)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t n = (size_t)nx * ny * nz;
    const double inv_dx = 1.0 / (double)d->dx;
    const double inv_dy = 1.0 / (double)d->dy;
    const double inv_dz = 1.0 / (double)d->dz;
    const double da = (double)d->da, db = (double)d->db;
    const int periodic = (d->bc == BM_EM_BC_PERIODIC);
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t s = 0u; s < d->n_steps; s++) {
        // H^{n+1/2}
        dispatch_apply(nz, q, ^(size_t zi) {
          uint32_t z = (uint32_t)zi;
          uint32_t zp = (z + 1u < nz) ? (z + 1u) : 0u;
          int has_zp = (z + 1u < nz) || periodic;
          const double *ex = e, *ey = e + n, *ez = e + 2u * n;
          double *hx = h, *hy = h + n, *hz = h + 2u * n;
          for (uint32_t y = 0u; y < ny; y++) {
              uint32_t yp = (y + 1u < ny) ? (y + 1u) : 0u;
              int has_yp = (y + 1u < ny) || periodic;
              size_t row = ((size_t)z * ny + y) * nx;
              size_t row_yp = ((size_t)z * ny + yp) * nx;
              size_t row_zp = ((size_t)zp * ny + y) * nx;
              for (uint32_t x = 0u; x < nx; x++) {
                  uint32_t xp = (x + 1u < nx) ? (x + 1u) : 0u;
                  int has_xp = (x + 1u < nx) || periodic;
                  size_t idx = row + x;
                  double ex0 = ex[idx], ey0 = ey[idx], ez0 = ez[idx];
                  double ex_yp = has_yp ? ex[row_yp + x] : 0.0;
                  double ex_zp = has_zp ? ex[row_zp + x] : 0.0;
                  double ey_xp = has_xp ? ey[row + xp] : 0.0;
                  double ey_zp = has_zp ? ey[row_zp + x] : 0.0;
                  double ez_xp = has_xp ? ez[row + xp] : 0.0;
                  double ez_yp = has_yp ? ez[row_yp + x] : 0.0;
                  double curl_x = (ez_yp - ez0) * inv_dy -
                                  (ey_zp - ey0) * inv_dz;
                  double curl_y = (ex_zp - ex0) * inv_dz -
                                  (ez_xp - ez0) * inv_dx;
                  double curl_z = (ey_xp - ey0) * inv_dx -
                                  (ex_yp - ex0) * inv_dy;
                  hx[idx] = da * hx[idx] - db * curl_x;
                  hy[idx] = da * hy[idx] - db * curl_y;
                  hz[idx] = da * hz[idx] - db * curl_z;
              }
          }
        });
        // E^{n+1}
        dispatch_apply(nz, q, ^(size_t zi) {
          uint32_t z = (uint32_t)zi;
          uint32_t zm = (z > 0u) ? (z - 1u) : (nz - 1u);
          int has_zm = (z > 0u) || periodic;
          const double *hx = h, *hy = h + n, *hz = h + 2u * n;
          double *ex = e, *ey = e + n, *ez = e + 2u * n;
          for (uint32_t y = 0u; y < ny; y++) {
              uint32_t ym = (y > 0u) ? (y - 1u) : (ny - 1u);
              int has_ym = (y > 0u) || periodic;
              size_t row = ((size_t)z * ny + y) * nx;
              size_t row_ym = ((size_t)z * ny + ym) * nx;
              size_t row_zm = ((size_t)zm * ny + y) * nx;
              for (uint32_t x = 0u; x < nx; x++) {
                  uint32_t xm = (x > 0u) ? (x - 1u) : (nx - 1u);
                  int has_xm = (x > 0u) || periodic;
                  size_t idx = row + x;
                  double ca = mat_e != NULL ? mat_e[idx] : (double)d->ca;
                  double cb = mat_e != NULL ? mat_e[n + idx] : (double)d->cb;
                  double hx0 = hx[idx], hy0 = hy[idx], hz0 = hz[idx];
                  double hx_ym = has_ym ? hx[row_ym + x] : 0.0;
                  double hx_zm = has_zm ? hx[row_zm + x] : 0.0;
                  double hy_xm = has_xm ? hy[row + xm] : 0.0;
                  double hy_zm = has_zm ? hy[row_zm + x] : 0.0;
                  double hz_xm = has_xm ? hz[row + xm] : 0.0;
                  double hz_ym = has_ym ? hz[row_ym + x] : 0.0;
                  if (!periodic && (y == 0u || z == 0u)) {
                      ex[idx] = 0.0;
                  } else {
                      double cx = (hz0 - hz_ym) * inv_dy -
                                  (hy0 - hy_zm) * inv_dz;
                      ex[idx] = ca * ex[idx] + cb * cx;
                  }
                  if (!periodic && (x == 0u || z == 0u)) {
                      ey[idx] = 0.0;
                  } else {
                      double cy = (hx0 - hx_zm) * inv_dz -
                                  (hz0 - hz_xm) * inv_dx;
                      ey[idx] = ca * ey[idx] + cb * cy;
                  }
                  if (!periodic && (x == 0u || y == 0u)) {
                      ez[idx] = 0.0;
                  } else {
                      double cz = (hy0 - hy_xm) * inv_dx -
                                  (hx0 - hx_ym) * inv_dy;
                      ez[idx] = ca * ez[idx] + cb * cz;
                  }
              }
          }
        });
    }
}

static void ref_cpml_f64(const bm_em_cpml_desc *d, double *e, double *h,
                         const double *j_src, double *psi,
                         const double *coeffs)
{
    const bm_em_fdtd_desc *F = &d->fdtd;
    const uint32_t nx = F->nx, ny = F->ny, nz = F->nz;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const size_t n = (size_t)nx * ny * nz;
    const double inv_dx = 1.0 / (double)F->dx;
    const double inv_dy = 1.0 / (double)F->dy;
    const double inv_dz = 1.0 / (double)F->dz;
    const double ca = (double)F->ca, cb = (double)F->cb;
    const double da = (double)F->da, db = (double)F->db;

    em_vs_cpml_layout L;
    compute_cpml_layout(d, &L);
    const size_t cx_len = 2u * (size_t)px;
    const size_t cy_len = 2u * (size_t)py;
    const size_t cz_len = 2u * (size_t)pz;
    const double *cx_b_e = coeffs;
    const double *cx_c_e = cx_b_e + cx_len;
    const double *cx_k_e = cx_c_e + cx_len;
    const double *cx_b_h = cx_k_e + cx_len;
    const double *cx_c_h = cx_b_h + cx_len;
    const double *cx_k_h = cx_c_h + cx_len;

    const double *cy_b_e = coeffs + 6u * cx_len;
    const double *cy_c_e = cy_b_e + cy_len;
    const double *cy_k_e = cy_c_e + cy_len;
    const double *cy_b_h = cy_k_e + cy_len;
    const double *cy_c_h = cy_b_h + cy_len;
    const double *cy_k_h = cy_c_h + cy_len;

    const double *cz_b_e = cy_b_e + 6u * cy_len;
    const double *cz_c_e = cz_b_e + cz_len;
    const double *cz_k_e = cz_c_e + cz_len;
    const double *cz_b_h = cz_k_e + cz_len;
    const double *cz_c_h = cz_b_h + cz_len;
    const double *cz_k_h = cz_c_h + cz_len;

    double *px0 = psi + L.x_off;
    double *py0 = psi + L.y_off;
    double *pz0 = psi + L.z_off;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t s = 0u; s < F->n_steps; s++) {
        // H + CPML psi_H
        dispatch_apply(nz, q, ^(size_t zi) {
          uint32_t z = (uint32_t)zi;
          int pml_z_i = -1;
          if (z < pz) pml_z_i = (int)z;
          else if (z >= nz - pz) pml_z_i = (int)(pz + (z - (nz - pz)));
          const double *ex = e, *ey = e + n, *ez = e + 2u * n;
          double *hx = h, *hy = h + n, *hz = h + 2u * n;
          for (uint32_t y = 0u; y < ny; y++) {
              int pml_y_i = -1;
              if (y < py) pml_y_i = (int)y;
              else if (y >= ny - py) pml_y_i = (int)(py + (y - (ny - py)));
              size_t row = ((size_t)z * ny + y) * nx;
              size_t row_yp = ((size_t)z * ny + (y + 1u)) * nx;
              size_t row_zp = ((size_t)(z + 1u) * ny + y) * nx;
              for (uint32_t x = 0u; x < nx; x++) {
                  int pml_x_i = -1;
                  if (x < px) pml_x_i = (int)x;
                  else if (x >= nx - px) pml_x_i = (int)(px + (x - (nx - px)));
                  size_t idx = row + x;
                  double ex0 = ex[idx], ey0 = ey[idx], ez0 = ez[idx];
                  double dEz_dy =
                      ((y + 1u < ny ? ez[row_yp + x] : 0.0) - ez0) * inv_dy;
                  double dEy_dz =
                      ((z + 1u < nz ? ey[row_zp + x] : 0.0) - ey0) * inv_dz;
                  double dEx_dz =
                      ((z + 1u < nz ? ex[row_zp + x] : 0.0) - ex0) * inv_dz;
                  double dEz_dx =
                      ((x + 1u < nx ? ez[row + x + 1u] : 0.0) - ez0) * inv_dx;
                  double dEy_dx =
                      ((x + 1u < nx ? ey[row + x + 1u] : 0.0) - ey0) * inv_dx;
                  double dEx_dy =
                      ((y + 1u < ny ? ex[row_yp + x] : 0.0) - ex0) * inv_dy;
                  if (pml_x_i >= 0) {
                      size_t lx = ((size_t)z * ny + y) * cx_len + (size_t)pml_x_i;
                      double pHy = cx_b_h[pml_x_i] * px0[lx] +
                                   cx_c_h[pml_x_i] * dEz_dx;
                      double pHz = cx_b_h[pml_x_i] * px0[L.x_slab + lx] +
                                   cx_c_h[pml_x_i] * dEy_dx;
                      px0[lx] = pHy;
                      px0[L.x_slab + lx] = pHz;
                      dEz_dx = cx_k_h[pml_x_i] * dEz_dx + pHy;
                      dEy_dx = cx_k_h[pml_x_i] * dEy_dx + pHz;
                  }
                  if (pml_y_i >= 0) {
                      size_t ly = ((size_t)z * cy_len + (size_t)pml_y_i) * nx + x;
                      double pHx = cy_b_h[pml_y_i] * py0[ly] +
                                   cy_c_h[pml_y_i] * dEz_dy;
                      double pHz = cy_b_h[pml_y_i] * py0[L.y_slab + ly] +
                                   cy_c_h[pml_y_i] * dEx_dy;
                      py0[ly] = pHx;
                      py0[L.y_slab + ly] = pHz;
                      dEz_dy = cy_k_h[pml_y_i] * dEz_dy + pHx;
                      dEx_dy = cy_k_h[pml_y_i] * dEx_dy + pHz;
                  }
                  if (pml_z_i >= 0) {
                      size_t lz = ((size_t)pml_z_i * ny + y) * nx + x;
                      double pHx = cz_b_h[pml_z_i] * pz0[lz] +
                                   cz_c_h[pml_z_i] * dEy_dz;
                      double pHy = cz_b_h[pml_z_i] * pz0[L.z_slab + lz] +
                                   cz_c_h[pml_z_i] * dEx_dz;
                      pz0[lz] = pHx;
                      pz0[L.z_slab + lz] = pHy;
                      dEy_dz = cz_k_h[pml_z_i] * dEy_dz + pHx;
                      dEx_dz = cz_k_h[pml_z_i] * dEx_dz + pHy;
                  }
                  hx[idx] = da * hx[idx] - db * (dEz_dy - dEy_dz);
                  hy[idx] = da * hy[idx] - db * (dEx_dz - dEz_dx);
                  hz[idx] = da * hz[idx] - db * (dEy_dx - dEx_dy);
              }
          }
        });
        // E + CPML psi_E
        dispatch_apply(nz, q, ^(size_t zi) {
          uint32_t z = (uint32_t)zi;
          int pml_z_i = -1;
          if (z < pz) pml_z_i = (int)z;
          else if (z >= nz - pz) pml_z_i = (int)(pz + (z - (nz - pz)));
          const double *hx = h, *hy = h + n, *hz = h + 2u * n;
          double *ex = e, *ey = e + n, *ez = e + 2u * n;
          const double *jx = j_src, *jy = j_src + n, *jz = j_src + 2u * n;
          for (uint32_t y = 0u; y < ny; y++) {
              int pml_y_i = -1;
              if (y < py) pml_y_i = (int)y;
              else if (y >= ny - py) pml_y_i = (int)(py + (y - (ny - py)));
              size_t row = ((size_t)z * ny + y) * nx;
              size_t row_ym = ((size_t)z * ny + (y > 0u ? y - 1u : 0u)) * nx;
              size_t row_zm = ((size_t)(z > 0u ? z - 1u : 0u) * ny + y) * nx;
              for (uint32_t x = 0u; x < nx; x++) {
                  int pml_x_i = -1;
                  if (x < px) pml_x_i = (int)x;
                  else if (x >= nx - px) pml_x_i = (int)(px + (x - (nx - px)));
                  size_t idx = row + x;
                  double hx0 = hx[idx], hy0 = hy[idx], hz0 = hz[idx];
                  double dHz_dy =
                      (hz0 - (y > 0u ? hz[row_ym + x] : 0.0)) * inv_dy;
                  double dHy_dz =
                      (hy0 - (z > 0u ? hy[row_zm + x] : 0.0)) * inv_dz;
                  double dHx_dz =
                      (hx0 - (z > 0u ? hx[row_zm + x] : 0.0)) * inv_dz;
                  double dHz_dx =
                      (hz0 - (x > 0u ? hz[row + x - 1u] : 0.0)) * inv_dx;
                  double dHy_dx =
                      (hy0 - (x > 0u ? hy[row + x - 1u] : 0.0)) * inv_dx;
                  double dHx_dy =
                      (hx0 - (y > 0u ? hx[row_ym + x] : 0.0)) * inv_dy;
                  if (pml_x_i >= 0) {
                      size_t lx = ((size_t)z * ny + y) * cx_len + (size_t)pml_x_i;
                      if (x > 0u && z > 0u) {
                          double pEy = cx_b_e[pml_x_i] * px0[2u * L.x_slab + lx] +
                                       cx_c_e[pml_x_i] * dHz_dx;
                          px0[2u * L.x_slab + lx] = pEy;
                          dHz_dx = cx_k_e[pml_x_i] * dHz_dx + pEy;
                      }
                      if (x > 0u && y > 0u) {
                          double pEz = cx_b_e[pml_x_i] * px0[3u * L.x_slab + lx] +
                                       cx_c_e[pml_x_i] * dHy_dx;
                          px0[3u * L.x_slab + lx] = pEz;
                          dHy_dx = cx_k_e[pml_x_i] * dHy_dx + pEz;
                      }
                  }
                  if (pml_y_i >= 0) {
                      size_t ly = ((size_t)z * cy_len + (size_t)pml_y_i) * nx + x;
                      if (y > 0u && z > 0u) {
                          double pEx = cy_b_e[pml_y_i] * py0[2u * L.y_slab + ly] +
                                       cy_c_e[pml_y_i] * dHz_dy;
                          py0[2u * L.y_slab + ly] = pEx;
                          dHz_dy = cy_k_e[pml_y_i] * dHz_dy + pEx;
                      }
                      if (x > 0u && y > 0u) {
                          double pEz = cy_b_e[pml_y_i] * py0[3u * L.y_slab + ly] +
                                       cy_c_e[pml_y_i] * dHx_dy;
                          py0[3u * L.y_slab + ly] = pEz;
                          dHx_dy = cy_k_e[pml_y_i] * dHx_dy + pEz;
                      }
                  }
                  if (pml_z_i >= 0) {
                      size_t lz = ((size_t)pml_z_i * ny + y) * nx + x;
                      if (y > 0u && z > 0u) {
                          double pEx = cz_b_e[pml_z_i] * pz0[2u * L.z_slab + lz] +
                                       cz_c_e[pml_z_i] * dHy_dz;
                          pz0[2u * L.z_slab + lz] = pEx;
                          dHy_dz = cz_k_e[pml_z_i] * dHy_dz + pEx;
                      }
                      if (x > 0u && z > 0u) {
                          double pEy = cz_b_e[pml_z_i] * pz0[3u * L.z_slab + lz] +
                                       cz_c_e[pml_z_i] * dHx_dz;
                          pz0[3u * L.z_slab + lz] = pEy;
                          dHx_dz = cz_k_e[pml_z_i] * dHx_dz + pEy;
                      }
                  }
                  ex[idx] = (y == 0u || z == 0u)
                                ? 0.0
                                : (ca * ex[idx] +
                                   cb * ((dHz_dy - dHy_dz) - jx[idx]));
                  ey[idx] = (x == 0u || z == 0u)
                                ? 0.0
                                : (ca * ey[idx] +
                                   cb * ((dHx_dz - dHz_dx) - jy[idx]));
                  ez[idx] = (x == 0u || y == 0u)
                                ? 0.0
                                : (ca * ez[idx] +
                                   cb * ((dHy_dx - dHx_dy) - jz[idx]));
              }
          }
        });
    }
}

static void ref_ade_f64(const bm_em_ade_desc *d, double *e, double *h,
                        double *state)
{
    const bm_em_fdtd_desc *F = &d->fdtd;
    const uint32_t nx = F->nx, ny = F->ny, nz = F->nz;
    const size_t n = (size_t)nx * ny * nz;
    const double inv_dx = 1.0 / (double)F->dx;
    const double inv_dy = 1.0 / (double)F->dy;
    const double inv_dz = 1.0 / (double)F->dz;
    const double da = (double)F->da, db = (double)F->db;
    em_vs_ade_c64 C;
    compute_ade_c64(d, &C);

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t s = 0u; s < F->n_steps; s++) {
        // Periodic H step
        dispatch_apply(nz, q, ^(size_t zi) {
          uint32_t z = (uint32_t)zi;
          uint32_t zp = (z + 1u < nz) ? (z + 1u) : 0u;
          const double *ex = e, *ey = e + n, *ez = e + 2u * n;
          double *hx = h, *hy = h + n, *hz = h + 2u * n;
          for (uint32_t y = 0u; y < ny; y++) {
              uint32_t yp = (y + 1u < ny) ? (y + 1u) : 0u;
              size_t row = ((size_t)z * ny + y) * nx;
              size_t row_yp = ((size_t)z * ny + yp) * nx;
              size_t row_zp = ((size_t)zp * ny + y) * nx;
              for (uint32_t x = 0u; x < nx; x++) {
                  uint32_t xp = (x + 1u < nx) ? (x + 1u) : 0u;
                  size_t idx = row + x;
                  double ex0 = ex[idx], ey0 = ey[idx], ez0 = ez[idx];
                  double cx = (ez[row_yp + x] - ez0) * inv_dy -
                              (ey[row_zp + x] - ey0) * inv_dz;
                  double cy = (ex[row_zp + x] - ex0) * inv_dz -
                              (ez[row + xp] - ez0) * inv_dx;
                  double cz = (ey[row + xp] - ey0) * inv_dx -
                              (ex[row_yp + x] - ex0) * inv_dy;
                  hx[idx] = da * hx[idx] - db * cx;
                  hy[idx] = da * hy[idx] - db * cy;
                  hz[idx] = da * hz[idx] - db * cz;
              }
          }
        });
        // Periodic E + 2-pole Drude-Lorentz ADE step (full volume)
        dispatch_apply(nz, q, ^(size_t zi) {
          uint32_t z = (uint32_t)zi;
          uint32_t zm = (z > 0u) ? (z - 1u) : (nz - 1u);
          const double *hx = h, *hy = h + n, *hz = h + 2u * n;
          double *ex = e, *ey = e + n, *ez = e + 2u * n;
          for (uint32_t y = 0u; y < ny; y++) {
              uint32_t ym = (y > 0u) ? (y - 1u) : (ny - 1u);
              size_t row = ((size_t)z * ny + y) * nx;
              size_t row_ym = ((size_t)z * ny + ym) * nx;
              size_t row_zm = ((size_t)zm * ny + y) * nx;
              for (uint32_t x = 0u; x < nx; x++) {
                  uint32_t xm = (x > 0u) ? (x - 1u) : (nx - 1u);
                  size_t idx = row + x;
                  double hx0 = hx[idx], hy0 = hy[idx], hz0 = hz[idx];
                  double curl[3];
                  curl[0] = (hz0 - hz[row_ym + x]) * inv_dy -
                            (hy0 - hy[row_zm + x]) * inv_dz;
                  curl[1] = (hx0 - hx[row_zm + x]) * inv_dz -
                            (hz0 - hz[row + xm]) * inv_dx;
                  curl[2] = (hy0 - hy[row + xm]) * inv_dx -
                            (hx0 - hx[row_ym + x]) * inv_dy;
                  double *ec[3] = {ex, ey, ez};
                  for (uint32_t c = 0u; c < 3u; c++) {
                      double e_old = ec[c][idx];
                      double j_sum = 0.0;
                      for (uint32_t p = 0u; p < C.n_poles; p++) {
                          uint32_t off = C.plane_off[p];
                          double jp = state[(size_t)(off + c) * n + idx];
                          double pp =
                              C.is_lorentz[p]
                                  ? state[(size_t)(off + 3u + c) * n + idx]
                                  : 0.0;
                          j_sum += 0.5 * ((1.0 + C.kp[p]) * jp + C.gp[p] * pp);
                      }
                      double e_new =
                          C.ca_ade * e_old + C.cb_ade * (curl[c] - j_sum);
                      ec[c][idx] = e_new;
                      double esum = e_new + e_old;
                      for (uint32_t p = 0u; p < C.n_poles; p++) {
                          uint32_t off = C.plane_off[p];
                          double *jp_ptr = state + (size_t)(off + c) * n + idx;
                          double jp = *jp_ptr;
                          if (C.is_lorentz[p]) {
                              double *pp_ptr =
                                  state + (size_t)(off + 3u + c) * n + idx;
                              double pp = *pp_ptr;
                              double jn =
                                  C.kp[p] * jp + C.gp[p] * pp + C.bp[p] * esum;
                              *jp_ptr = jn;
                              *pp_ptr = pp + C.dt_half * (jn + jp);
                          } else {
                              *jp_ptr = C.kp[p] * jp + C.bp[p] * esum;
                          }
                      }
                  }
              }
          }
        });
    }
}

static bm_status ref_dft_f64(const bm_em_dft_desc *d, const float *e,
                             const float *h, const float *freqs,
                             const float *init_re, const float *init_im,
                             double *out_re, double *out_im)
{
    const size_t pix = (size_t)d->width * d->height;
    const size_t n_vol = (size_t)d->nx * d->ny * d->nz;
    const uint32_t F = d->n_freqs;
    const uint32_t S = d->n_steps;
    const double dt = (double)d->dt;
    const double shift = (double)d->h_time_shift;
    __block int ref_oom = 0;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(F, q, ^(size_t fi) {
      if (__atomic_load_n(&ref_oom, __ATOMIC_RELAXED) != 0) {
          return;
      }
      double *ce = (double *)malloc(4u * (size_t)S * sizeof(double));
      if (ce == NULL) {
          __atomic_store_n(&ref_oom, 1, __ATOMIC_RELAXED);
          return;
      }
      double *se = ce + S;
      double *ch = se + S;
      double *sh = ch + S;
      const double w = -2.0 * EM_VS_PI * (double)freqs[fi];
      for (uint32_t s = 0u; s < S; s++) {
          double te = ((double)d->step_start + (double)s) * dt;
          double th = ((double)d->step_start + (double)s + shift) * dt;
          ce[s] = dt * cos(w * te);
          se[s] = dt * sin(w * te);
          ch[s] = dt * cos(w * th);
          sh[s] = dt * sin(w * th);
      }
      for (uint32_t c = 0u; c < 6u; c++) {
          const float *src = (c < 3u) ? (e + (size_t)c * n_vol)
                                      : (h + (size_t)(c - 3u) * n_vol);
          const double *wc = (c < 3u) ? ce : ch;
          const double *ws = (c < 3u) ? se : sh;
          size_t base = ((size_t)c * F + fi) * pix;
          for (size_t p = 0u; p < pix; p++) {
              double ar = d->zero_init ? 0.0 : (double)init_re[base + p];
              double ai = d->zero_init ? 0.0 : (double)init_im[base + p];
              for (uint32_t s = 0u; s < S; s++) {
                  double v = (double)src[(size_t)(d->slice_idx + s) * pix + p];
                  ar += v * wc[s];
                  ai += v * ws[s];
              }
              out_re[base + p] = ar;
              out_im[base + p] = ai;
          }
      }
      free(ce);
    });
    return __atomic_load_n(&ref_oom, __ATOMIC_RELAXED) != 0 ? BM_ERR_MEMORY
                                                            : BM_OK;
}

static void ref_poynting_f64(const bm_em_poynting_desc *d, const float *dft_re,
                             const float *dft_im, double *s_out,
                             double *flux_out)
{
    const size_t pix = (size_t)d->width * d->height;
    const size_t fp = (size_t)d->n_freqs * pix;
    const double area_s = (double)d->normal_sign * (double)d->cell_area;
    const uint32_t naxis = (uint32_t)d->normal_axis;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(d->n_freqs, q, ^(size_t fi) {
      size_t fo = fi * pix;
      const float *exr = dft_re + fo, *exi = dft_im + fo;
      const float *eyr = dft_re + fp + fo, *eyi = dft_im + fp + fo;
      const float *ezr = dft_re + 2u * fp + fo, *ezi = dft_im + 2u * fp + fo;
      const float *hxr = dft_re + 3u * fp + fo, *hxi = dft_im + 3u * fp + fo;
      const float *hyr = dft_re + 4u * fp + fo, *hyi = dft_im + 4u * fp + fo;
      const float *hzr = dft_re + 5u * fp + fo, *hzi = dft_im + 5u * fp + fo;
      double *sx = s_out + fo;
      double *sy = s_out + fp + fo;
      double *sz = s_out + 2u * fp + fo;
      double sum = 0.0;
      for (size_t p = 0u; p < pix; p++) {
          double axr = exr[p], axi = exi[p];
          double ayr = eyr[p], ayi = eyi[p];
          double azr = ezr[p], azi = ezi[p];
          double bxr = hxr[p], bxi = hxi[p];
          double byr = hyr[p], byi = hyi[p];
          double bzr = hzr[p], bzi = hzi[p];
          double vx = 0.5 * ((ayr * bzr + ayi * bzi) - (azr * byr + azi * byi));
          double vy = 0.5 * ((azr * bxr + azi * bxi) - (axr * bzr + axi * bzi));
          double vz = 0.5 * ((axr * byr + axi * byi) - (ayr * bxr + ayi * bxi));
          sx[p] = vx;
          sy[p] = vy;
          sz[p] = vz;
          sum += (naxis == 0u ? vx : (naxis == 1u ? vy : vz));
      }
      flux_out[fi] = area_s * sum;
    });
}

// ---------------------------------------------------------------------------
// Strong Zero-Malloc CPU / Accelerate Baselines (1T, 10-Core GCD, vDSP, cblas)
// ---------------------------------------------------------------------------

static void base_yee_cpu(const bm_em_fdtd_desc *d, float *e, float *h,
                         const float *mat_e, int multi)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t n = (size_t)nx * ny * nz;
    const float inv_dx = 1.0f / d->dx;
    const float inv_dy = 1.0f / d->dy;
    const float inv_dz = 1.0f / d->dz;
    const float da = d->da, db = d->db;
    const int periodic = (d->bc == BM_EM_BC_PERIODIC);
    const uint32_t parts = multi ? (nz < EM_VS_GCD_PARTS ? nz : EM_VS_GCD_PARTS)
                                 : 1u;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t s = 0u; s < d->n_steps; s++) {
        void (^h_blk)(size_t) = ^(size_t part) {
          uint32_t z0 = (uint32_t)((part * nz) / parts);
          uint32_t z1 = (uint32_t)(((part + 1u) * nz) / parts);
          const float *ex = e, *ey = e + n, *ez = e + 2u * n;
          float *hx = h, *hy = h + n, *hz = h + 2u * n;
          for (uint32_t z = z0; z < z1; z++) {
              uint32_t zp = (z + 1u < nz) ? (z + 1u) : 0u;
              int has_zp = (z + 1u < nz) || periodic;
              for (uint32_t y = 0u; y < ny; y++) {
                  uint32_t yp = (y + 1u < ny) ? (y + 1u) : 0u;
                  int has_yp = (y + 1u < ny) || periodic;
                  size_t row = ((size_t)z * ny + y) * nx;
                  size_t row_yp = ((size_t)z * ny + yp) * nx;
                  size_t row_zp = ((size_t)zp * ny + y) * nx;
                  const float *ex_r = ex + row, *ey_r = ey + row,
                              *ez_r = ez + row;
                  float *hx_r = hx + row, *hy_r = hy + row, *hz_r = hz + row;
                  if (has_yp && has_zp) {
                      const float *ex_y = ex + row_yp, *ez_y = ez + row_yp;
                      const float *ex_z = ex + row_zp, *ey_z = ey + row_zp;
                      for (uint32_t x = 0u; x + 1u < nx; x++) {
                          float ex0 = ex_r[x], ey0 = ey_r[x], ez0 = ez_r[x];
                          hx_r[x] = da * hx_r[x] -
                                    db * ((ez_y[x] - ez0) * inv_dy -
                                          (ey_z[x] - ey0) * inv_dz);
                          hy_r[x] = da * hy_r[x] -
                                    db * ((ex_z[x] - ex0) * inv_dz -
                                          (ez_r[x + 1u] - ez0) * inv_dx);
                          hz_r[x] = da * hz_r[x] -
                                    db * ((ey_r[x + 1u] - ey0) * inv_dx -
                                          (ex_y[x] - ex0) * inv_dy);
                      }
                      uint32_t x = nx - 1u;
                      float ex0 = ex_r[x], ey0 = ey_r[x], ez0 = ez_r[x];
                      float ez_xp = periodic ? ez_r[0] : 0.0f;
                      float ey_xp = periodic ? ey_r[0] : 0.0f;
                      hx_r[x] = da * hx_r[x] -
                                db * ((ez_y[x] - ez0) * inv_dy -
                                      (ey_z[x] - ey0) * inv_dz);
                      hy_r[x] = da * hy_r[x] -
                                db * ((ex_z[x] - ex0) * inv_dz -
                                      (ez_xp - ez0) * inv_dx);
                      hz_r[x] = da * hz_r[x] -
                                db * ((ey_xp - ey0) * inv_dx -
                                      (ex_y[x] - ex0) * inv_dy);
                  } else {
                      for (uint32_t x = 0u; x < nx; x++) {
                          uint32_t xp = (x + 1u < nx) ? (x + 1u) : 0u;
                          int has_xp = (x + 1u < nx) || periodic;
                          float ex0 = ex_r[x], ey0 = ey_r[x], ez0 = ez_r[x];
                          float ez_yp = has_yp ? ez[row_yp + x] : 0.0f;
                          float ex_yp = has_yp ? ex[row_yp + x] : 0.0f;
                          float ey_zp = has_zp ? ey[row_zp + x] : 0.0f;
                          float ex_zp = has_zp ? ex[row_zp + x] : 0.0f;
                          float ez_xp = has_xp ? ez_r[xp] : 0.0f;
                          float ey_xp = has_xp ? ey_r[xp] : 0.0f;
                          hx_r[x] = da * hx_r[x] -
                                    db * ((ez_yp - ez0) * inv_dy -
                                          (ey_zp - ey0) * inv_dz);
                          hy_r[x] = da * hy_r[x] -
                                    db * ((ex_zp - ex0) * inv_dz -
                                          (ez_xp - ez0) * inv_dx);
                          hz_r[x] = da * hz_r[x] -
                                    db * ((ey_xp - ey0) * inv_dx -
                                          (ex_yp - ex0) * inv_dy);
                      }
                  }
              }
          }
        };
        if (parts > 1u) dispatch_apply(parts, q, h_blk);
        else h_blk(0u);

        void (^e_blk)(size_t) = ^(size_t part) {
          uint32_t z0 = (uint32_t)((part * nz) / parts);
          uint32_t z1 = (uint32_t)(((part + 1u) * nz) / parts);
          const float *hx = h, *hy = h + n, *hz = h + 2u * n;
          float *ex = e, *ey = e + n, *ez = e + 2u * n;
          const float *ca_p = mat_e, *cb_p = mat_e + n;
          for (uint32_t z = z0; z < z1; z++) {
              uint32_t zm = (z > 0u) ? (z - 1u) : (nz - 1u);
              int has_zm = (z > 0u) || periodic;
              for (uint32_t y = 0u; y < ny; y++) {
                  uint32_t ym = (y > 0u) ? (y - 1u) : (ny - 1u);
                  int has_ym = (y > 0u) || periodic;
                  size_t row = ((size_t)z * ny + y) * nx;
                  size_t row_ym = ((size_t)z * ny + ym) * nx;
                  size_t row_zm = ((size_t)zm * ny + y) * nx;
                  const float *hx_r = hx + row, *hy_r = hy + row,
                              *hz_r = hz + row;
                  float *ex_r = ex + row, *ey_r = ey + row, *ez_r = ez + row;
                  const float *ca_r = ca_p + row, *cb_r = cb_p + row;
                  if (has_ym && has_zm) {
                      const float *hx_y = hx + row_ym, *hz_y = hz + row_ym;
                      const float *hx_z = hx + row_zm, *hy_z = hy + row_zm;
                      // x = 0
                      {
                          float hx0 = hx_r[0], hy0 = hy_r[0], hz0 = hz_r[0];
                          float ca = ca_r[0], cb = cb_r[0];
                          ex_r[0] = ca * ex_r[0] +
                                    cb * ((hz0 - hz_y[0]) * inv_dy -
                                          (hy0 - hy_z[0]) * inv_dz);
                          if (periodic) {
                              ey_r[0] = ca * ey_r[0] +
                                        cb * ((hx0 - hx_z[0]) * inv_dz -
                                              (hz0 - hz_r[nx - 1u]) * inv_dx);
                              ez_r[0] = ca * ez_r[0] +
                                        cb * ((hy0 - hy_r[nx - 1u]) * inv_dx -
                                              (hx0 - hx_y[0]) * inv_dy);
                          } else {
                              ey_r[0] = 0.0f;
                              ez_r[0] = 0.0f;
                          }
                      }
                      for (uint32_t x = 1u; x < nx; x++) {
                          float hx0 = hx_r[x], hy0 = hy_r[x], hz0 = hz_r[x];
                          float ca = ca_r[x], cb = cb_r[x];
                          ex_r[x] = ca * ex_r[x] +
                                    cb * ((hz0 - hz_y[x]) * inv_dy -
                                          (hy0 - hy_z[x]) * inv_dz);
                          ey_r[x] = ca * ey_r[x] +
                                    cb * ((hx0 - hx_z[x]) * inv_dz -
                                          (hz0 - hz_r[x - 1u]) * inv_dx);
                          ez_r[x] = ca * ez_r[x] +
                                    cb * ((hy0 - hy_r[x - 1u]) * inv_dx -
                                          (hx0 - hx_y[x]) * inv_dy);
                      }
                  } else {
                      for (uint32_t x = 0u; x < nx; x++) {
                          uint32_t xm = (x > 0u) ? (x - 1u) : (nx - 1u);
                          int has_xm = (x > 0u) || periodic;
                          float hx0 = hx_r[x], hy0 = hy_r[x], hz0 = hz_r[x];
                          float ca = ca_r[x], cb = cb_r[x];
                          float hz_ym = has_ym ? hz[row_ym + x] : 0.0f;
                          float hx_ym = has_ym ? hx[row_ym + x] : 0.0f;
                          float hy_zm = has_zm ? hy[row_zm + x] : 0.0f;
                          float hx_zm = has_zm ? hx[row_zm + x] : 0.0f;
                          float hz_xm = has_xm ? hz_r[xm] : 0.0f;
                          float hy_xm = has_xm ? hy_r[xm] : 0.0f;
                          ex_r[x] = (!periodic && (y == 0u || z == 0u))
                                        ? 0.0f
                                        : (ca * ex_r[x] +
                                           cb * ((hz0 - hz_ym) * inv_dy -
                                                 (hy0 - hy_zm) * inv_dz));
                          ey_r[x] = (!periodic && (x == 0u || z == 0u))
                                        ? 0.0f
                                        : (ca * ey_r[x] +
                                           cb * ((hx0 - hx_zm) * inv_dz -
                                                 (hz0 - hz_xm) * inv_dx));
                          ez_r[x] = (!periodic && (x == 0u || y == 0u))
                                        ? 0.0f
                                        : (ca * ez_r[x] +
                                           cb * ((hy0 - hy_xm) * inv_dx -
                                                 (hx0 - hx_ym) * inv_dy));
                      }
                  }
              }
          }
        };
        if (parts > 1u) dispatch_apply(parts, q, e_blk);
        else e_blk(0u);
    }
}

// 10-core vDSP/GCD Yee baseline using pre-allocated per-part row scratch.
static void base_yee_vdsp(const bm_em_fdtd_desc *d, float *e, float *h,
                          const float *mat_e, float *scratch)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t n = (size_t)nx * ny * nz;
    const float inv_dx = 1.0f / d->dx;
    const float inv_dy = 1.0f / d->dy;
    const float inv_dz = 1.0f / d->dz;
    const float da = d->da, neg_db = -d->db;
    const int periodic = (d->bc == BM_EM_BC_PERIODIC);
    const uint32_t parts = nz < EM_VS_GCD_PARTS ? nz : EM_VS_GCD_PARTS;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t s = 0u; s < d->n_steps; s++) {
        dispatch_apply(parts, q, ^(size_t part) {
          float *t0 = scratch + part * 3u * nx;
          float *t1 = t0 + nx;
          float *t2 = t1 + nx;
          uint32_t z0 = (uint32_t)((part * nz) / parts);
          uint32_t z1 = (uint32_t)(((part + 1u) * nz) / parts);
          const float *ex = e, *ey = e + n, *ez = e + 2u * n;
          float *hx = h, *hy = h + n, *hz = h + 2u * n;
          for (uint32_t z = z0; z < z1; z++) {
              uint32_t zp = (z + 1u < nz) ? (z + 1u) : 0u;
              int has_zp = (z + 1u < nz) || periodic;
              for (uint32_t y = 0u; y < ny; y++) {
                  uint32_t yp = (y + 1u < ny) ? (y + 1u) : 0u;
                  int has_yp = (y + 1u < ny) || periodic;
                  size_t row = ((size_t)z * ny + y) * nx;
                  size_t row_yp = ((size_t)z * ny + yp) * nx;
                  size_t row_zp = ((size_t)zp * ny + y) * nx;
                  if (has_yp && has_zp && nx > 1u) {
                      const float *ex_r = ex + row, *ey_r = ey + row,
                                  *ez_r = ez + row;
                      // Hx: (ez_yp - ez)*inv_dy - (ey_zp - ey)*inv_dz
                      vDSP_vsub(ez_r, 1, ez + row_yp, 1, t0, 1, nx);
                      vDSP_vsub(ey_r, 1, ey + row_zp, 1, t1, 1, nx);
                      float sc_y = inv_dy, sc_mz = -inv_dz;
                      vDSP_vsmsma(t0, 1, &sc_y, t1, 1, &sc_mz, t2, 1, nx);
                      vDSP_vsmsma(hx + row, 1, &da, t2, 1, &neg_db, hx + row, 1,
                                  nx);
                      // Hy: (ex_zp - ex)*inv_dz - (ez_xp - ez)*inv_dx
                      vDSP_vsub(ex_r, 1, ex + row_zp, 1, t0, 1, nx);
                      vDSP_vsub(ez_r, 1, ez_r + 1u, 1, t1, 1, nx - 1u);
                      t1[nx - 1u] = (periodic ? ez_r[0] : 0.0f) - ez_r[nx - 1u];
                      float sc_z = inv_dz, sc_mx = -inv_dx;
                      vDSP_vsmsma(t0, 1, &sc_z, t1, 1, &sc_mx, t2, 1, nx);
                      vDSP_vsmsma(hy + row, 1, &da, t2, 1, &neg_db, hy + row, 1,
                                  nx);
                      // Hz: (ey_xp - ey)*inv_dx - (ex_yp - ex)*inv_dy
                      vDSP_vsub(ey_r, 1, ey_r + 1u, 1, t0, 1, nx - 1u);
                      t0[nx - 1u] = (periodic ? ey_r[0] : 0.0f) - ey_r[nx - 1u];
                      vDSP_vsub(ex_r, 1, ex + row_yp, 1, t1, 1, nx);
                      float sc_x = inv_dx, sc_my = -inv_dy;
                      vDSP_vsmsma(t0, 1, &sc_x, t1, 1, &sc_my, t2, 1, nx);
                      vDSP_vsmsma(hz + row, 1, &da, t2, 1, &neg_db, hz + row, 1,
                                  nx);
                  } else {
                      for (uint32_t x = 0u; x < nx; x++) {
                          uint32_t xp = (x + 1u < nx) ? (x + 1u) : 0u;
                          int has_xp = (x + 1u < nx) || periodic;
                          size_t idx = row + x;
                          float ex0 = ex[idx], ey0 = ey[idx], ez0 = ez[idx];
                          float ez_yp = has_yp ? ez[row_yp + x] : 0.0f;
                          float ex_yp = has_yp ? ex[row_yp + x] : 0.0f;
                          float ey_zp = has_zp ? ey[row_zp + x] : 0.0f;
                          float ex_zp = has_zp ? ex[row_zp + x] : 0.0f;
                          float ez_xp = has_xp ? ez[row + xp] : 0.0f;
                          float ey_xp = has_xp ? ey[row + xp] : 0.0f;
                          hx[idx] = da * hx[idx] +
                                    neg_db * ((ez_yp - ez0) * inv_dy -
                                              (ey_zp - ey0) * inv_dz);
                          hy[idx] = da * hy[idx] +
                                    neg_db * ((ex_zp - ex0) * inv_dz -
                                              (ez_xp - ez0) * inv_dx);
                          hz[idx] = da * hz[idx] +
                                    neg_db * ((ey_xp - ey0) * inv_dx -
                                              (ex_yp - ex0) * inv_dy);
                      }
                  }
              }
          }
        });
        dispatch_apply(parts, q, ^(size_t part) {
          float *t0 = scratch + part * 3u * nx;
          float *t1 = t0 + nx;
          float *t2 = t1 + nx;
          uint32_t z0 = (uint32_t)((part * nz) / parts);
          uint32_t z1 = (uint32_t)(((part + 1u) * nz) / parts);
          const float *hx = h, *hy = h + n, *hz = h + 2u * n;
          float *ex = e, *ey = e + n, *ez = e + 2u * n;
          const float *ca_p = mat_e, *cb_p = mat_e + n;
          for (uint32_t z = z0; z < z1; z++) {
              uint32_t zm = (z > 0u) ? (z - 1u) : (nz - 1u);
              int has_zm = (z > 0u) || periodic;
              for (uint32_t y = 0u; y < ny; y++) {
                  uint32_t ym = (y > 0u) ? (y - 1u) : (ny - 1u);
                  int has_ym = (y > 0u) || periodic;
                  size_t row = ((size_t)z * ny + y) * nx;
                  size_t row_ym = ((size_t)z * ny + ym) * nx;
                  size_t row_zm = ((size_t)zm * ny + y) * nx;
                  if (has_ym && has_zm && nx > 1u) {
                      const float *hx_r = hx + row, *hy_r = hy + row,
                                  *hz_r = hz + row;
                      const float *ca_r = ca_p + row, *cb_r = cb_p + row;
                      // Ex
                      vDSP_vsub(hz + row_ym, 1, hz_r, 1, t0, 1, nx);
                      vDSP_vsub(hy + row_zm, 1, hy_r, 1, t1, 1, nx);
                      float sc_y = inv_dy, sc_mz = -inv_dz;
                      vDSP_vsmsma(t0, 1, &sc_y, t1, 1, &sc_mz, t2, 1, nx);
                      vDSP_vmma(ex + row, 1, ca_r, 1, t2, 1, cb_r, 1, ex + row,
                                1, nx);
                      // Ey
                      vDSP_vsub(hx + row_zm, 1, hx_r, 1, t0, 1, nx);
                      t1[0] = hz_r[0] - (periodic ? hz_r[nx - 1u] : 0.0f);
                      vDSP_vsub(hz_r, 1, hz_r + 1u, 1, t1 + 1u, 1, nx - 1u);
                      float sc_z = inv_dz, sc_mx = -inv_dx;
                      vDSP_vsmsma(t0, 1, &sc_z, t1, 1, &sc_mx, t2, 1, nx);
                      vDSP_vmma(ey + row, 1, ca_r, 1, t2, 1, cb_r, 1, ey + row,
                                1, nx);
                      if (!periodic) ey[row] = 0.0f;
                      // Ez
                      t0[0] = hy_r[0] - (periodic ? hy_r[nx - 1u] : 0.0f);
                      vDSP_vsub(hy_r, 1, hy_r + 1u, 1, t0 + 1u, 1, nx - 1u);
                      vDSP_vsub(hx + row_ym, 1, hx_r, 1, t1, 1, nx);
                      float sc_x = inv_dx, sc_my = -inv_dy;
                      vDSP_vsmsma(t0, 1, &sc_x, t1, 1, &sc_my, t2, 1, nx);
                      vDSP_vmma(ez + row, 1, ca_r, 1, t2, 1, cb_r, 1, ez + row,
                                1, nx);
                      if (!periodic) ez[row] = 0.0f;
                  } else {
                      for (uint32_t x = 0u; x < nx; x++) {
                          uint32_t xm = (x > 0u) ? (x - 1u) : (nx - 1u);
                          int has_xm = (x > 0u) || periodic;
                          size_t idx = row + x;
                          float hx0 = hx[idx], hy0 = hy[idx], hz0 = hz[idx];
                          float ca = ca_p[idx], cb = cb_p[idx];
                          float hz_ym = has_ym ? hz[row_ym + x] : 0.0f;
                          float hx_ym = has_ym ? hx[row_ym + x] : 0.0f;
                          float hy_zm = has_zm ? hy[row_zm + x] : 0.0f;
                          float hx_zm = has_zm ? hx[row_zm + x] : 0.0f;
                          float hz_xm = has_xm ? hz[row + xm] : 0.0f;
                          float hy_xm = has_xm ? hy[row + xm] : 0.0f;
                          ex[idx] = (!periodic && (y == 0u || z == 0u))
                                        ? 0.0f
                                        : (ca * ex[idx] +
                                           cb * ((hz0 - hz_ym) * inv_dy -
                                                 (hy0 - hy_zm) * inv_dz));
                          ey[idx] = (!periodic && (x == 0u || z == 0u))
                                        ? 0.0f
                                        : (ca * ey[idx] +
                                           cb * ((hx0 - hx_zm) * inv_dz -
                                                 (hz0 - hz_xm) * inv_dx));
                          ez[idx] = (!periodic && (x == 0u || y == 0u))
                                        ? 0.0f
                                        : (ca * ez[idx] +
                                           cb * ((hy0 - hy_xm) * inv_dx -
                                                 (hx0 - hx_ym) * inv_dy));
                      }
                  }
              }
          }
        });
    }
}

static void base_cpml_cpu(const bm_em_cpml_desc *d, float *e, float *h,
                          const float *j_src, float *psi, const float *coeffs,
                          int multi)
{
    const bm_em_fdtd_desc *F = &d->fdtd;
    const uint32_t nx = F->nx, ny = F->ny, nz = F->nz;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const size_t n = (size_t)nx * ny * nz;
    const float inv_dx = 1.0f / F->dx, inv_dy = 1.0f / F->dy,
                inv_dz = 1.0f / F->dz;
    const float ca = F->ca, cb = F->cb, da = F->da, db = F->db;

    em_vs_cpml_layout L;
    compute_cpml_layout(d, &L);
    const size_t cx_len = 2u * (size_t)px;
    const size_t cy_len = 2u * (size_t)py;
    const size_t cz_len = 2u * (size_t)pz;
    const float *cx_b_e = coeffs, *cx_c_e = cx_b_e + cx_len,
                *cx_k_e = cx_c_e + cx_len;
    const float *cx_b_h = cx_k_e + cx_len, *cx_c_h = cx_b_h + cx_len,
                *cx_k_h = cx_c_h + cx_len;
    const float *cy_b_e = coeffs + 6u * cx_len, *cy_c_e = cy_b_e + cy_len,
                *cy_k_e = cy_c_e + cy_len;
    const float *cy_b_h = cy_k_e + cy_len, *cy_c_h = cy_b_h + cy_len,
                *cy_k_h = cy_c_h + cy_len;
    const float *cz_b_e = cy_b_e + 6u * cy_len, *cz_c_e = cz_b_e + cz_len,
                *cz_k_e = cz_c_e + cz_len;
    const float *cz_b_h = cz_k_e + cz_len, *cz_c_h = cz_b_h + cz_len,
                *cz_k_h = cz_c_h + cz_len;
    float *px0 = psi + L.x_off, *py0 = psi + L.y_off, *pz0 = psi + L.z_off;
    const uint32_t parts = multi ? (nz < EM_VS_GCD_PARTS ? nz : EM_VS_GCD_PARTS)
                                 : 1u;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t s = 0u; s < F->n_steps; s++) {
        void (^h_blk)(size_t) = ^(size_t part) {
          uint32_t z0 = (uint32_t)((part * nz) / parts);
          uint32_t z1 = (uint32_t)(((part + 1u) * nz) / parts);
          const float *ex = e, *ey = e + n, *ez = e + 2u * n;
          float *hx = h, *hy = h + n, *hz = h + 2u * n;
          for (uint32_t z = z0; z < z1; z++) {
              int pzi = (z < pz) ? (int)z
                                 : (z >= nz - pz ? (int)(pz + z - (nz - pz)) : -1);
              for (uint32_t y = 0u; y < ny; y++) {
                  int pyi =
                      (y < py) ? (int)y
                               : (y >= ny - py ? (int)(py + y - (ny - py)) : -1);
                  size_t row = ((size_t)z * ny + y) * nx;
                  size_t row_yp = ((size_t)z * ny + (y + 1u)) * nx;
                  size_t row_zp = ((size_t)(z + 1u) * ny + y) * nx;
                  if (pzi < 0 && pyi < 0) {
                      // Interior Y & Z: fast interior X range [px, nx - px)
                      for (uint32_t x = px; x < nx - px; x++) {
                          size_t idx = row + x;
                          float ex0 = ex[idx], ey0 = ey[idx], ez0 = ez[idx];
                          float dEz_dy = (ez[row_yp + x] - ez0) * inv_dy;
                          float dEy_dz = (ey[row_zp + x] - ey0) * inv_dz;
                          float dEx_dz = (ex[row_zp + x] - ex0) * inv_dz;
                          float dEz_dx = (ez[idx + 1u] - ez0) * inv_dx;
                          float dEy_dx = (ey[idx + 1u] - ey0) * inv_dx;
                          float dEx_dy = (ex[row_yp + x] - ex0) * inv_dy;
                          hx[idx] = da * hx[idx] - db * (dEz_dy - dEy_dz);
                          hy[idx] = da * hy[idx] - db * (dEx_dz - dEz_dx);
                          hz[idx] = da * hz[idx] - db * (dEy_dx - dEx_dy);
                      }
                      for (uint32_t side = 0u; side < 2u; side++) {
                          uint32_t xs = side == 0u ? 0u : nx - px;
                          uint32_t xe = side == 0u ? px : nx;
                          for (uint32_t x = xs; x < xe; x++) {
                              int pxi = side == 0u ? (int)x
                                                   : (int)(px + x - (nx - px));
                              size_t idx = row + x;
                              float ex0 = ex[idx], ey0 = ey[idx], ez0 = ez[idx];
                              float dEz_dy = (ez[row_yp + x] - ez0) * inv_dy;
                              float dEy_dz = (ey[row_zp + x] - ey0) * inv_dz;
                              float dEx_dz = (ex[row_zp + x] - ex0) * inv_dz;
                              float dEz_dx =
                                  ((x + 1u < nx ? ez[idx + 1u] : 0.0f) - ez0) *
                                  inv_dx;
                              float dEy_dx =
                                  ((x + 1u < nx ? ey[idx + 1u] : 0.0f) - ey0) *
                                  inv_dx;
                              float dEx_dy = (ex[row_yp + x] - ex0) * inv_dy;
                              size_t lx =
                                  ((size_t)z * ny + y) * cx_len + (size_t)pxi;
                              float pHy = cx_b_h[pxi] * px0[lx] +
                                          cx_c_h[pxi] * dEz_dx;
                              float pHz = cx_b_h[pxi] * px0[L.x_slab + lx] +
                                          cx_c_h[pxi] * dEy_dx;
                              px0[lx] = pHy;
                              px0[L.x_slab + lx] = pHz;
                              dEz_dx = cx_k_h[pxi] * dEz_dx + pHy;
                              dEy_dx = cx_k_h[pxi] * dEy_dx + pHz;
                              hx[idx] = da * hx[idx] - db * (dEz_dy - dEy_dz);
                              hy[idx] = da * hy[idx] - db * (dEx_dz - dEz_dx);
                              hz[idx] = da * hz[idx] - db * (dEy_dx - dEx_dy);
                          }
                      }
                  } else {
                      for (uint32_t x = 0u; x < nx; x++) {
                          int pxi =
                              (x < px) ? (int)x
                                       : (x >= nx - px ? (int)(px + x - (nx - px))
                                                       : -1);
                          size_t idx = row + x;
                          float ex0 = ex[idx], ey0 = ey[idx], ez0 = ez[idx];
                          float dEz_dy =
                              ((y + 1u < ny ? ez[row_yp + x] : 0.0f) - ez0) *
                              inv_dy;
                          float dEy_dz =
                              ((z + 1u < nz ? ey[row_zp + x] : 0.0f) - ey0) *
                              inv_dz;
                          float dEx_dz =
                              ((z + 1u < nz ? ex[row_zp + x] : 0.0f) - ex0) *
                              inv_dz;
                          float dEz_dx =
                              ((x + 1u < nx ? ez[idx + 1u] : 0.0f) - ez0) *
                              inv_dx;
                          float dEy_dx =
                              ((x + 1u < nx ? ey[idx + 1u] : 0.0f) - ey0) *
                              inv_dx;
                          float dEx_dy =
                              ((y + 1u < ny ? ex[row_yp + x] : 0.0f) - ex0) *
                              inv_dy;
                          if (pxi >= 0) {
                              size_t lx =
                                  ((size_t)z * ny + y) * cx_len + (size_t)pxi;
                              float pHy = cx_b_h[pxi] * px0[lx] +
                                          cx_c_h[pxi] * dEz_dx;
                              float pHz = cx_b_h[pxi] * px0[L.x_slab + lx] +
                                          cx_c_h[pxi] * dEy_dx;
                              px0[lx] = pHy;
                              px0[L.x_slab + lx] = pHz;
                              dEz_dx = cx_k_h[pxi] * dEz_dx + pHy;
                              dEy_dx = cx_k_h[pxi] * dEy_dx + pHz;
                          }
                          if (pyi >= 0) {
                              size_t ly =
                                  ((size_t)z * cy_len + (size_t)pyi) * nx + x;
                              float pHx = cy_b_h[pyi] * py0[ly] +
                                          cy_c_h[pyi] * dEz_dy;
                              float pHz = cy_b_h[pyi] * py0[L.y_slab + ly] +
                                          cy_c_h[pyi] * dEx_dy;
                              py0[ly] = pHx;
                              py0[L.y_slab + ly] = pHz;
                              dEz_dy = cy_k_h[pyi] * dEz_dy + pHx;
                              dEx_dy = cy_k_h[pyi] * dEx_dy + pHz;
                          }
                          if (pzi >= 0) {
                              size_t lz = ((size_t)pzi * ny + y) * nx + x;
                              float pHx = cz_b_h[pzi] * pz0[lz] +
                                          cz_c_h[pzi] * dEy_dz;
                              float pHy = cz_b_h[pzi] * pz0[L.z_slab + lz] +
                                          cz_c_h[pzi] * dEx_dz;
                              pz0[lz] = pHx;
                              pz0[L.z_slab + lz] = pHy;
                              dEy_dz = cz_k_h[pzi] * dEy_dz + pHx;
                              dEx_dz = cz_k_h[pzi] * dEx_dz + pHy;
                          }
                          hx[idx] = da * hx[idx] - db * (dEz_dy - dEy_dz);
                          hy[idx] = da * hy[idx] - db * (dEx_dz - dEz_dx);
                          hz[idx] = da * hz[idx] - db * (dEy_dx - dEx_dy);
                      }
                  }
              }
          }
        };
        if (parts > 1u) dispatch_apply(parts, q, h_blk);
        else h_blk(0u);

        void (^e_blk)(size_t) = ^(size_t part) {
          uint32_t z0 = (uint32_t)((part * nz) / parts);
          uint32_t z1 = (uint32_t)(((part + 1u) * nz) / parts);
          const float *hx = h, *hy = h + n, *hz = h + 2u * n;
          float *ex = e, *ey = e + n, *ez = e + 2u * n;
          const float *jx = j_src, *jy = j_src + n, *jz = j_src + 2u * n;
          for (uint32_t z = z0; z < z1; z++) {
              int pzi = (z < pz) ? (int)z
                                 : (z >= nz - pz ? (int)(pz + z - (nz - pz)) : -1);
              for (uint32_t y = 0u; y < ny; y++) {
                  int pyi =
                      (y < py) ? (int)y
                               : (y >= ny - py ? (int)(py + y - (ny - py)) : -1);
                  size_t row = ((size_t)z * ny + y) * nx;
                  size_t row_ym = ((size_t)z * ny + (y > 0u ? y - 1u : 0u)) * nx;
                  size_t row_zm = ((size_t)(z > 0u ? z - 1u : 0u) * ny + y) * nx;
                  if (pzi < 0 && pyi < 0) {
                      for (uint32_t x = px; x < nx - px; x++) {
                          size_t idx = row + x;
                          float hx0 = hx[idx], hy0 = hy[idx], hz0 = hz[idx];
                          float dHz_dy = (hz0 - hz[row_ym + x]) * inv_dy;
                          float dHy_dz = (hy0 - hy[row_zm + x]) * inv_dz;
                          float dHx_dz = (hx0 - hx[row_zm + x]) * inv_dz;
                          float dHz_dx = (hz0 - hz[idx - 1u]) * inv_dx;
                          float dHy_dx = (hy0 - hy[idx - 1u]) * inv_dx;
                          float dHx_dy = (hx0 - hx[row_ym + x]) * inv_dy;
                          ex[idx] = ca * ex[idx] +
                                    cb * ((dHz_dy - dHy_dz) - jx[idx]);
                          ey[idx] = ca * ey[idx] +
                                    cb * ((dHx_dz - dHz_dx) - jy[idx]);
                          ez[idx] = ca * ez[idx] +
                                    cb * ((dHy_dx - dHx_dy) - jz[idx]);
                      }
                      for (uint32_t side = 0u; side < 2u; side++) {
                          uint32_t xs = side == 0u ? 0u : nx - px;
                          uint32_t xe = side == 0u ? px : nx;
                          for (uint32_t x = xs; x < xe; x++) {
                              int pxi = side == 0u ? (int)x
                                                   : (int)(px + x - (nx - px));
                              size_t idx = row + x;
                              float hx0 = hx[idx], hy0 = hy[idx], hz0 = hz[idx];
                              float dHz_dy = (hz0 - hz[row_ym + x]) * inv_dy;
                              float dHy_dz = (hy0 - hy[row_zm + x]) * inv_dz;
                              float dHx_dz = (hx0 - hx[row_zm + x]) * inv_dz;
                              float dHz_dx =
                                  (hz0 - (x > 0u ? hz[idx - 1u] : 0.0f)) *
                                  inv_dx;
                              float dHy_dx =
                                  (hy0 - (x > 0u ? hy[idx - 1u] : 0.0f)) *
                                  inv_dx;
                              float dHx_dy = (hx0 - hx[row_ym + x]) * inv_dy;
                              size_t lx =
                                  ((size_t)z * ny + y) * cx_len + (size_t)pxi;
                              if (x > 0u) {
                                  float pEy = cx_b_e[pxi] * px0[2u * L.x_slab + lx] +
                                              cx_c_e[pxi] * dHz_dx;
                                  float pEz = cx_b_e[pxi] * px0[3u * L.x_slab + lx] +
                                              cx_c_e[pxi] * dHy_dx;
                                  px0[2u * L.x_slab + lx] = pEy;
                                  px0[3u * L.x_slab + lx] = pEz;
                                  dHz_dx = cx_k_e[pxi] * dHz_dx + pEy;
                                  dHy_dx = cx_k_e[pxi] * dHy_dx + pEz;
                              }
                              ex[idx] = ca * ex[idx] +
                                        cb * ((dHz_dy - dHy_dz) - jx[idx]);
                              ey[idx] = x == 0u
                                            ? 0.0f
                                            : (ca * ey[idx] +
                                               cb * ((dHx_dz - dHz_dx) - jy[idx]));
                              ez[idx] = x == 0u
                                            ? 0.0f
                                            : (ca * ez[idx] +
                                               cb * ((dHy_dx - dHx_dy) - jz[idx]));
                          }
                      }
                  } else {
                      for (uint32_t x = 0u; x < nx; x++) {
                          int pxi =
                              (x < px) ? (int)x
                                       : (x >= nx - px ? (int)(px + x - (nx - px))
                                                       : -1);
                          size_t idx = row + x;
                          float hx0 = hx[idx], hy0 = hy[idx], hz0 = hz[idx];
                          float dHz_dy =
                              (hz0 - (y > 0u ? hz[row_ym + x] : 0.0f)) * inv_dy;
                          float dHy_dz =
                              (hy0 - (z > 0u ? hy[row_zm + x] : 0.0f)) * inv_dz;
                          float dHx_dz =
                              (hx0 - (z > 0u ? hx[row_zm + x] : 0.0f)) * inv_dz;
                          float dHz_dx =
                              (hz0 - (x > 0u ? hz[idx - 1u] : 0.0f)) * inv_dx;
                          float dHy_dx =
                              (hy0 - (x > 0u ? hy[idx - 1u] : 0.0f)) * inv_dx;
                          float dHx_dy =
                              (hx0 - (y > 0u ? hx[row_ym + x] : 0.0f)) * inv_dy;
                          if (pxi >= 0) {
                              size_t lx =
                                  ((size_t)z * ny + y) * cx_len + (size_t)pxi;
                              if (x > 0u && z > 0u) {
                                  float pEy = cx_b_e[pxi] * px0[2u * L.x_slab + lx] +
                                              cx_c_e[pxi] * dHz_dx;
                                  px0[2u * L.x_slab + lx] = pEy;
                                  dHz_dx = cx_k_e[pxi] * dHz_dx + pEy;
                              }
                              if (x > 0u && y > 0u) {
                                  float pEz = cx_b_e[pxi] * px0[3u * L.x_slab + lx] +
                                              cx_c_e[pxi] * dHy_dx;
                                  px0[3u * L.x_slab + lx] = pEz;
                                  dHy_dx = cx_k_e[pxi] * dHy_dx + pEz;
                              }
                          }
                          if (pyi >= 0) {
                              size_t ly =
                                  ((size_t)z * cy_len + (size_t)pyi) * nx + x;
                              if (y > 0u && z > 0u) {
                                  float pEx = cy_b_e[pyi] * py0[2u * L.y_slab + ly] +
                                              cy_c_e[pyi] * dHz_dy;
                                  py0[2u * L.y_slab + ly] = pEx;
                                  dHz_dy = cy_k_e[pyi] * dHz_dy + pEx;
                              }
                              if (x > 0u && y > 0u) {
                                  float pEz = cy_b_e[pyi] * py0[3u * L.y_slab + ly] +
                                              cy_c_e[pyi] * dHx_dy;
                                  py0[3u * L.y_slab + ly] = pEz;
                                  dHx_dy = cy_k_e[pyi] * dHx_dy + pEz;
                              }
                          }
                          if (pzi >= 0) {
                              size_t lz = ((size_t)pzi * ny + y) * nx + x;
                              if (y > 0u && z > 0u) {
                                  float pEx = cz_b_e[pzi] * pz0[2u * L.z_slab + lz] +
                                              cz_c_e[pzi] * dHy_dz;
                                  pz0[2u * L.z_slab + lz] = pEx;
                                  dHy_dz = cz_k_e[pzi] * dHy_dz + pEx;
                              }
                              if (x > 0u && z > 0u) {
                                  float pEy = cz_b_e[pzi] * pz0[3u * L.z_slab + lz] +
                                              cz_c_e[pzi] * dHx_dz;
                                  pz0[3u * L.z_slab + lz] = pEy;
                                  dHx_dz = cz_k_e[pzi] * dHx_dz + pEy;
                              }
                          }
                          ex[idx] = (y == 0u || z == 0u)
                                        ? 0.0f
                                        : (ca * ex[idx] +
                                           cb * ((dHz_dy - dHy_dz) - jx[idx]));
                          ey[idx] = (x == 0u || z == 0u)
                                        ? 0.0f
                                        : (ca * ey[idx] +
                                           cb * ((dHx_dz - dHz_dx) - jy[idx]));
                          ez[idx] = (x == 0u || y == 0u)
                                        ? 0.0f
                                        : (ca * ez[idx] +
                                           cb * ((dHy_dx - dHx_dy) - jz[idx]));
                      }
                  }
              }
          }
        };
        if (parts > 1u) dispatch_apply(parts, q, e_blk);
        else e_blk(0u);
    }
}

static void base_ade_cpu(const bm_em_ade_desc *d, float *e, float *h,
                         float *state, int multi)
{
    const bm_em_fdtd_desc *F = &d->fdtd;
    const uint32_t nx = F->nx, ny = F->ny, nz = F->nz;
    const size_t n = (size_t)nx * ny * nz;
    const float inv_dx = 1.0f / F->dx, inv_dy = 1.0f / F->dy,
                inv_dz = 1.0f / F->dz;
    const float da = F->da, db = F->db;
    em_vs_ade_c64 C64;
    compute_ade_c64(d, &C64);
    const float ca = (float)C64.ca_ade, cb = (float)C64.cb_ade;
    const float dt_h = (float)C64.dt_half;
    const float kp0 = (float)C64.kp[0], bp0 = (float)C64.bp[0];
    const float kp1 = (float)C64.kp[1], gp1 = (float)C64.gp[1],
                bp1 = (float)C64.bp[1];
    const float w0 = 0.5f * (1.0f + kp0);
    const float w1j = 0.5f * (1.0f + kp1);
    const float w1p = 0.5f * gp1;
    const uint32_t parts = multi ? (nz < EM_VS_GCD_PARTS ? nz : EM_VS_GCD_PARTS)
                                 : 1u;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t s = 0u; s < F->n_steps; s++) {
        void (^h_blk)(size_t) = ^(size_t part) {
          uint32_t z0 = (uint32_t)((part * nz) / parts);
          uint32_t z1 = (uint32_t)(((part + 1u) * nz) / parts);
          const float *ex = e, *ey = e + n, *ez = e + 2u * n;
          float *hx = h, *hy = h + n, *hz = h + 2u * n;
          for (uint32_t z = z0; z < z1; z++) {
              uint32_t zp = (z + 1u < nz) ? (z + 1u) : 0u;
              for (uint32_t y = 0u; y < ny; y++) {
                  uint32_t yp = (y + 1u < ny) ? (y + 1u) : 0u;
                  size_t row = ((size_t)z * ny + y) * nx;
                  size_t row_yp = ((size_t)z * ny + yp) * nx;
                  size_t row_zp = ((size_t)zp * ny + y) * nx;
                  for (uint32_t x = 0u; x < nx; x++) {
                      uint32_t xp = (x + 1u < nx) ? (x + 1u) : 0u;
                      size_t idx = row + x;
                      float ex0 = ex[idx], ey0 = ey[idx], ez0 = ez[idx];
                      hx[idx] = da * hx[idx] -
                                db * ((ez[row_yp + x] - ez0) * inv_dy -
                                      (ey[row_zp + x] - ey0) * inv_dz);
                      hy[idx] = da * hy[idx] -
                                db * ((ex[row_zp + x] - ex0) * inv_dz -
                                      (ez[row + xp] - ez0) * inv_dx);
                      hz[idx] = da * hz[idx] -
                                db * ((ey[row + xp] - ey0) * inv_dx -
                                      (ex[row_yp + x] - ex0) * inv_dy);
                  }
              }
          }
        };
        if (parts > 1u) dispatch_apply(parts, q, h_blk);
        else h_blk(0u);

        void (^e_blk)(size_t) = ^(size_t part) {
          uint32_t z0 = (uint32_t)((part * nz) / parts);
          uint32_t z1 = (uint32_t)(((part + 1u) * nz) / parts);
          const float *hx = h, *hy = h + n, *hz = h + 2u * n;
          float *ex = e, *ey = e + n, *ez = e + 2u * n;
          float *j0x = state, *j0y = state + n, *j0z = state + 2u * n;
          float *j1x = state + 3u * n, *j1y = state + 4u * n,
                *j1z = state + 5u * n;
          float *p1x = state + 6u * n, *p1y = state + 7u * n,
                *p1z = state + 8u * n;
          for (uint32_t z = z0; z < z1; z++) {
              uint32_t zm = (z > 0u) ? (z - 1u) : (nz - 1u);
              for (uint32_t y = 0u; y < ny; y++) {
                  uint32_t ym = (y > 0u) ? (y - 1u) : (ny - 1u);
                  size_t row = ((size_t)z * ny + y) * nx;
                  size_t row_ym = ((size_t)z * ny + ym) * nx;
                  size_t row_zm = ((size_t)zm * ny + y) * nx;
                  for (uint32_t x = 0u; x < nx; x++) {
                      uint32_t xm = (x > 0u) ? (x - 1u) : (nx - 1u);
                      size_t idx = row + x;
                      float hx0 = hx[idx], hy0 = hy[idx], hz0 = hz[idx];
                      float cx = (hz0 - hz[row_ym + x]) * inv_dy -
                                 (hy0 - hy[row_zm + x]) * inv_dz;
                      float cy = (hx0 - hx[row_zm + x]) * inv_dz -
                                 (hz0 - hz[row + xm]) * inv_dx;
                      float cz = (hy0 - hy[row + xm]) * inv_dx -
                                 (hx0 - hx[row_ym + x]) * inv_dy;
                      // Ex
                      {
                          float eo = ex[idx], j0 = j0x[idx], j1 = j1x[idx],
                                p1 = p1x[idx];
                          float js = w0 * j0 + w1j * j1 + w1p * p1;
                          float en = ca * eo + cb * (cx - js);
                          float es = en + eo;
                          ex[idx] = en;
                          j0x[idx] = kp0 * j0 + bp0 * es;
                          float j1n = kp1 * j1 + gp1 * p1 + bp1 * es;
                          j1x[idx] = j1n;
                          p1x[idx] = p1 + dt_h * (j1n + j1);
                      }
                      // Ey
                      {
                          float eo = ey[idx], j0 = j0y[idx], j1 = j1y[idx],
                                p1 = p1y[idx];
                          float js = w0 * j0 + w1j * j1 + w1p * p1;
                          float en = ca * eo + cb * (cy - js);
                          float es = en + eo;
                          ey[idx] = en;
                          j0y[idx] = kp0 * j0 + bp0 * es;
                          float j1n = kp1 * j1 + gp1 * p1 + bp1 * es;
                          j1y[idx] = j1n;
                          p1y[idx] = p1 + dt_h * (j1n + j1);
                      }
                      // Ez
                      {
                          float eo = ez[idx], j0 = j0z[idx], j1 = j1z[idx],
                                p1 = p1z[idx];
                          float js = w0 * j0 + w1j * j1 + w1p * p1;
                          float en = ca * eo + cb * (cz - js);
                          float es = en + eo;
                          ez[idx] = en;
                          j0z[idx] = kp0 * j0 + bp0 * es;
                          float j1n = kp1 * j1 + gp1 * p1 + bp1 * es;
                          j1z[idx] = j1n;
                          p1z[idx] = p1 + dt_h * (j1n + j1);
                      }
                  }
              }
          }
        };
        if (parts > 1u) dispatch_apply(parts, q, e_blk);
        else e_blk(0u);
    }
}

static void build_dft_phasors_f32(const bm_em_dft_desc *d, const float *freqs,
                                  float *ce, float *se, float *ch, float *sh)
{
    const uint32_t F = d->n_freqs, S = d->n_steps;
    const double dt = (double)d->dt, shift = (double)d->h_time_shift;
    for (uint32_t f = 0u; f < F; f++) {
        double w = -2.0 * EM_VS_PI * (double)freqs[f];
        for (uint32_t s = 0u; s < S; s++) {
            double te = ((double)d->step_start + (double)s) * dt;
            double th = ((double)d->step_start + (double)s + shift) * dt;
            ce[(size_t)f * S + s] = (float)(dt * cos(w * te));
            se[(size_t)f * S + s] = (float)(dt * sin(w * te));
            ch[(size_t)f * S + s] = (float)(dt * cos(w * th));
            sh[(size_t)f * S + s] = (float)(dt * sin(w * th));
        }
    }
}

static void base_dft_cblas(const bm_em_dft_desc *d, const float *e,
                           const float *h, const float *freqs, float *dft_re,
                           float *dft_im, float *phasor_scratch)
{
    const uint32_t F = d->n_freqs, S = d->n_steps;
    const size_t pix = (size_t)d->width * d->height;
    const size_t n_vol = (size_t)d->nx * d->ny * d->nz;
    const size_t fs = (size_t)F * S;
    float *ce = phasor_scratch;
    float *se = ce + fs;
    float *ch = se + fs;
    float *sh = ch + fs;
    build_dft_phasors_f32(d, freqs, ce, se, ch, sh);
    const float beta = d->zero_init ? 0.0f : 1.0f;
    for (uint32_t c = 0u; c < 6u; c++) {
        const float *src = ((c < 3u) ? (e + (size_t)c * n_vol)
                                     : (h + (size_t)(c - 3u) * n_vol)) +
                           (size_t)d->slice_idx * pix;
        const float *wc = (c < 3u) ? ce : ch;
        const float *ws = (c < 3u) ? se : sh;
        float *ore = dft_re + (size_t)c * F * pix;
        float *oim = dft_im + (size_t)c * F * pix;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)F, (int)pix,
                    (int)S, 1.0f, wc, (int)S, src, (int)pix, beta, ore,
                    (int)pix);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)F, (int)pix,
                    (int)S, 1.0f, ws, (int)S, src, (int)pix, beta, oim,
                    (int)pix);
    }
}

static void base_dft_vdsp_gcd10(const bm_em_dft_desc *d, const float *e,
                                const float *h, const float *freqs,
                                float *dft_re, float *dft_im,
                                float *phasor_scratch)
{
    const uint32_t F = d->n_freqs, S = d->n_steps;
    const size_t pix = (size_t)d->width * d->height;
    const size_t n_vol = (size_t)d->nx * d->ny * d->nz;
    const size_t fs = (size_t)F * S;
    float *ce = phasor_scratch;
    float *se = ce + fs;
    float *ch = se + fs;
    float *sh = ch + fs;
    build_dft_phasors_f32(d, freqs, ce, se, ch, sh);
    const uint32_t parts = F < EM_VS_GCD_PARTS ? F : EM_VS_GCD_PARTS;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(parts, q, ^(size_t part) {
      uint32_t f0 = (uint32_t)((part * F) / parts);
      uint32_t f1 = (uint32_t)(((part + 1u) * F) / parts);
      for (uint32_t c = 0u; c < 6u; c++) {
          const float *src = ((c < 3u) ? (e + (size_t)c * n_vol)
                                       : (h + (size_t)(c - 3u) * n_vol)) +
                             (size_t)d->slice_idx * pix;
          const float *wc = (c < 3u) ? ce : ch;
          const float *ws = (c < 3u) ? se : sh;
          for (uint32_t f = f0; f < f1; f++) {
              float *ore = dft_re + ((size_t)c * F + f) * pix;
              float *oim = dft_im + ((size_t)c * F + f) * pix;
              if (d->zero_init) {
                  memset(ore, 0, pix * sizeof(float));
                  memset(oim, 0, pix * sizeof(float));
              }
              for (uint32_t s = 0u; s < S; s++) {
                  const float *row = src + (size_t)s * pix;
                  float rc = wc[(size_t)f * S + s];
                  float rs = ws[(size_t)f * S + s];
                  vDSP_vsma(row, 1, &rc, ore, 1, ore, 1, pix);
                  vDSP_vsma(row, 1, &rs, oim, 1, oim, 1, pix);
              }
          }
      }
    });
}

static void base_poynting_cpu(const bm_em_poynting_desc *d, const float *dft_re,
                              const float *dft_im, float *s_out,
                              float *flux_out, int multi)
{
    const size_t pix = (size_t)d->width * d->height;
    const size_t fp = (size_t)d->n_freqs * pix;
    const uint32_t F = d->n_freqs;
    const double area_s = (double)d->normal_sign * (double)d->cell_area;
    const uint32_t naxis = (uint32_t)d->normal_axis;
    const uint32_t parts = multi ? (F < EM_VS_GCD_PARTS ? F : EM_VS_GCD_PARTS)
                                 : 1u;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    void (^blk)(size_t) = ^(size_t part) {
      uint32_t f0 = (uint32_t)((part * F) / parts);
      uint32_t f1 = (uint32_t)(((part + 1u) * F) / parts);
      for (uint32_t f = f0; f < f1; f++) {
          size_t fo = (size_t)f * pix;
          const float *exr = dft_re + fo, *exi = dft_im + fo;
          const float *eyr = dft_re + fp + fo, *eyi = dft_im + fp + fo;
          const float *ezr = dft_re + 2u * fp + fo, *ezi = dft_im + 2u * fp + fo;
          const float *hxr = dft_re + 3u * fp + fo, *hxi = dft_im + 3u * fp + fo;
          const float *hyr = dft_re + 4u * fp + fo, *hyi = dft_im + 4u * fp + fo;
          const float *hzr = dft_re + 5u * fp + fo, *hzi = dft_im + 5u * fp + fo;
          float *sx = s_out + fo, *sy = s_out + fp + fo,
                *sz = s_out + 2u * fp + fo;
          double sum = 0.0;
          for (size_t p = 0u; p < pix; p++) {
              float vx = 0.5f * ((eyr[p] * hzr[p] + eyi[p] * hzi[p]) -
                                 (ezr[p] * hyr[p] + ezi[p] * hyi[p]));
              float vy = 0.5f * ((ezr[p] * hxr[p] + ezi[p] * hxi[p]) -
                                 (exr[p] * hzr[p] + exi[p] * hzi[p]));
              float vz = 0.5f * ((exr[p] * hyr[p] + exi[p] * hyi[p]) -
                                 (eyr[p] * hxr[p] + eyi[p] * hxi[p]));
              sx[p] = vx;
              sy[p] = vy;
              sz[p] = vz;
              sum += (double)(naxis == 0u ? vx : (naxis == 1u ? vy : vz));
          }
          flux_out[f] = (float)(area_s * sum);
      }
    };
    if (parts > 1u) dispatch_apply(parts, q, blk);
    else blk(0u);
}

static void base_poynting_vdsp_gcd10(const bm_em_poynting_desc *d,
                                     const float *dft_re, const float *dft_im,
                                     float *s_out, float *flux_out,
                                     float *scratch)
{
    const size_t pix = (size_t)d->width * d->height;
    const size_t fp = (size_t)d->n_freqs * pix;
    const uint32_t F = d->n_freqs;
    const float half = 0.5f;
    const float area_s = d->normal_sign * d->cell_area;
    const uint32_t naxis = (uint32_t)d->normal_axis;
    const uint32_t parts = F < EM_VS_GCD_PARTS ? F : EM_VS_GCD_PARTS;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(parts, q, ^(size_t part) {
      float *t0 = scratch + part * 2u * pix;
      float *t1 = t0 + pix;
      uint32_t f0 = (uint32_t)((part * F) / parts);
      uint32_t f1 = (uint32_t)(((part + 1u) * F) / parts);
      for (uint32_t f = f0; f < f1; f++) {
          size_t fo = (size_t)f * pix;
          const float *exr = dft_re + fo, *exi = dft_im + fo;
          const float *eyr = dft_re + fp + fo, *eyi = dft_im + fp + fo;
          const float *ezr = dft_re + 2u * fp + fo, *ezi = dft_im + 2u * fp + fo;
          const float *hxr = dft_re + 3u * fp + fo, *hxi = dft_im + 3u * fp + fo;
          const float *hyr = dft_re + 4u * fp + fo, *hyi = dft_im + 4u * fp + fo;
          const float *hzr = dft_re + 5u * fp + fo, *hzi = dft_im + 5u * fp + fo;
          float *sx = s_out + fo, *sy = s_out + fp + fo,
                *sz = s_out + 2u * fp + fo;
          // Sx = 0.5 * ((eyr*hzr + eyi*hzi) - (ezr*hyr + ezi*hyi))
          vDSP_vmul(eyr, 1, hzr, 1, t0, 1, pix);
          vDSP_vma(eyi, 1, hzi, 1, t0, 1, t0, 1, pix);
          vDSP_vmul(ezr, 1, hyr, 1, t1, 1, pix);
          vDSP_vma(ezi, 1, hyi, 1, t1, 1, t1, 1, pix);
          vDSP_vsub(t1, 1, t0, 1, sx, 1, pix);
          vDSP_vsmul(sx, 1, &half, sx, 1, pix);
          // Sy
          vDSP_vmul(ezr, 1, hxr, 1, t0, 1, pix);
          vDSP_vma(ezi, 1, hxi, 1, t0, 1, t0, 1, pix);
          vDSP_vmul(exr, 1, hzr, 1, t1, 1, pix);
          vDSP_vma(exi, 1, hzi, 1, t1, 1, t1, 1, pix);
          vDSP_vsub(t1, 1, t0, 1, sy, 1, pix);
          vDSP_vsmul(sy, 1, &half, sy, 1, pix);
          // Sz
          vDSP_vmul(exr, 1, hyr, 1, t0, 1, pix);
          vDSP_vma(exi, 1, hyi, 1, t0, 1, t0, 1, pix);
          vDSP_vmul(eyr, 1, hxr, 1, t1, 1, pix);
          vDSP_vma(eyi, 1, hxi, 1, t1, 1, t1, 1, pix);
          vDSP_vsub(t1, 1, t0, 1, sz, 1, pix);
          vDSP_vsmul(sz, 1, &half, sz, 1, pix);
          float sum = 0.0f;
          vDSP_sve(naxis == 0u ? sx : (naxis == 1u ? sy : sz), 1, &sum, pix);
          flux_out[f] = area_s * sum;
      }
    });
}

// ---------------------------------------------------------------------------
// Candidate Object & MPSGraph Builders (L1 / L0 / exL1 / exL0 + .ev)
// ---------------------------------------------------------------------------

@interface BMVsEmCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) em_cand_kind kind;
@property(nonatomic, assign) int useExec;
@property(nonatomic, assign) int useEvent;
@property(nonatomic, assign) uint32_t mpsgSteps;
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds0;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res0;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds1;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res1;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn0;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut0;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn1;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut1;
@end

@implementation BMVsEmCand
@end

typedef struct em_vs_state {
    em_vs_case which;
    int is_hetero;
    uint32_t dims[4];
    bm_em_fdtd_desc fdtd_desc;
    bm_em_cpml_desc cpml_desc;
    bm_em_ade_desc ade_desc;
    bm_em_dft_desc dft_desc;
    bm_em_poynting_desc poy_desc;
    em_vs_cpml_layout cpml_layout;

    bm_gpu_em *ctx;

    // Ours buffers
    id<MTLBuffer> o_e;
    id<MTLBuffer> o_h;
    id<MTLBuffer> o_mate;
    id<MTLBuffer> o_j;
    id<MTLBuffer> o_aux;   // cpml_psi | ade_state | dft_re | s_out
    id<MTLBuffer> o_aux2;  // cpml_coeffs | freqs | dft_im | flux_out
    id<MTLBuffer> o_dft_re_in; // poynting dft_re
    id<MTLBuffer> o_dft_im_in; // poynting dft_im

    // Base buffers (bank 0 + ping-pong bank 1 for MPSGraph)
    id<MTLBuffer> b_e;
    id<MTLBuffer> b_h;
    id<MTLBuffer> b_e_alt;
    id<MTLBuffer> b_h_alt;
    id<MTLBuffer> b_mate;
    id<MTLBuffer> b_j;
    id<MTLBuffer> b_aux;
    id<MTLBuffer> b_aux_alt;
    id<MTLBuffer> b_aux2;
    id<MTLBuffer> b_aux2_alt;
    id<MTLBuffer> b_dft_re_in;
    id<MTLBuffer> b_dft_im_in;
    // Separate CPML psi slab buffers for MPSGraph (bank 0 & bank 1)
    id<MTLBuffer> b_px0, b_py0, b_pz0;
    id<MTLBuffer> b_px1, b_py1, b_pz1;

    uint32_t mpsg_bank;
    float *base_scratch;
    BMVsEmCand *winner;
} em_vs_state;

static BMVsEmCand *make_mpsg_cand_pp(
    NSString *name, MPSGraph *g, uint32_t mpsg_steps,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds0,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res0,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds1,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res1,
    MPSGraphOptimization opt_level, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt_level;
    BMVsEmCand *cand = [BMVsEmCand new];
    cand.name = name;
    cand.kind = EM_CAND_MPSGRAPH;
    cand.useExec = use_exec;
    cand.useEvent = 0;
    cand.mpsgSteps = mpsg_steps;
    cand.graph = g;
    cand.feeds0 = feeds0;
    cand.res0 = res0;
    cand.feeds1 = feeds1 != nil ? feeds1 : feeds0;
    cand.res1 = res1 != nil ? res1 : res0;

    if (use_exec) {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
            [NSMutableDictionary new];
        for (MPSGraphTensor *k in feeds0) {
            MPSGraphTensorData *td = feeds0[k];
            ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                     dataType:td.dataType];
        }
        NSArray<MPSGraphTensor *> *targets = res0.allKeys;
        MPSGraphDevice *gdev =
            [MPSGraphDevice deviceWithMTLDevice:g_em_vs_dev];
        MPSGraphExecutable *exec = nil;
        @try {
            exec = [g compileWithDevice:gdev
                                  feeds:ft
                          targetTensors:targets
                       targetOperations:nil
                  compilationDescriptor:cd];
        } @catch (NSException *ex) {
            (void)ex;
            return nil;
        }
        if (exec == nil) {
            return nil;
        }
        NSMutableArray<MPSGraphTensorData *> *in0 = [NSMutableArray new];
        NSMutableArray<MPSGraphTensorData *> *in1 = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.feedTensors) {
            MPSGraphTensorData *d0 = feeds0[t];
            MPSGraphTensorData *d1 = cand.feeds1[t];
            if (d0 == nil || d1 == nil) {
                return nil;
            }
            [in0 addObject:d0];
            [in1 addObject:d1];
        }
        NSMutableArray<MPSGraphTensorData *> *out0 = [NSMutableArray new];
        NSMutableArray<MPSGraphTensorData *> *out1 = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.targetTensors) {
            MPSGraphTensorData *d0 = res0[t];
            MPSGraphTensorData *d1 = cand.res1[t];
            if (d0 == nil || d1 == nil) {
                return nil;
            }
            [out0 addObject:d0];
            [out1 addObject:d1];
        }
        cand.exec = exec;
        cand.execIn0 = in0;
        cand.execOut0 = out0;
        cand.execIn1 = in1;
        cand.execOut1 = out1;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;
    }
    return cand;
}

static void add_mpsg_variants_pp(
    NSMutableArray<BMVsEmCand *> *list, NSString *prefix, MPSGraph *g,
    uint32_t mpsg_steps,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds0,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res0,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds1,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res1)
{
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSString *nm = [NSString
                stringWithFormat:@"%@.%s%s", prefix, ex ? "ex" : "", olbl[oi]];
            BMVsEmCand *c = make_mpsg_cand_pp(nm, g, mpsg_steps, feeds0, res0,
                                              feeds1, res1, opts[oi], ex);
            if (c != nil) {
                [list addObject:c];
            }
        }
    }
}

static MPSGraphTensor *mpsg_slice_comp(MPSGraph *g, MPSGraphTensor *t,
                                       NSInteger c)
{
    MPSGraphTensor *sl = [g sliceTensor:t
                              dimension:0
                                  start:c
                                 length:1
                                   name:nil];
    return [g squeezeTensor:sl axis:0 name:nil];
}

// 3D tensor shape [nz, ny, nx], axis 0=Z, 1=Y, 2=X.
static MPSGraphTensor *mpsg_shift_fwd(MPSGraph *g, MPSGraphTensor *t,
                                      NSInteger axis, uint32_t n, int periodic,
                                      MPSGraphTensor *zero_slice)
{
    if (n <= 1u) {
        return periodic ? t : zero_slice;
    }
    MPSGraphTensor *hi = [g sliceTensor:t
                              dimension:axis
                                  start:1
                                 length:(NSInteger)(n - 1u)
                                   name:nil];
    MPSGraphTensor *tail =
        periodic ? [g sliceTensor:t dimension:axis start:0 length:1 name:nil]
                 : zero_slice;
    return [g concatTensors:@[ hi, tail ] dimension:axis name:nil];
}

static MPSGraphTensor *mpsg_shift_bwd(MPSGraph *g, MPSGraphTensor *t,
                                      NSInteger axis, uint32_t n, int periodic,
                                      MPSGraphTensor *zero_slice)
{
    if (n <= 1u) {
        return periodic ? t : zero_slice;
    }
    MPSGraphTensor *lo = [g sliceTensor:t
                              dimension:axis
                                  start:0
                                 length:(NSInteger)(n - 1u)
                                   name:nil];
    MPSGraphTensor *head =
        periodic ? [g sliceTensor:t
                        dimension:axis
                            start:(NSInteger)(n - 1u)
                           length:1
                             name:nil]
                 : zero_slice;
    return [g concatTensors:@[ head, lo ] dimension:axis name:nil];
}

static MPSGraphTensor *mpsg_const_vec_f32(MPSGraph *g, const float *vals,
                                          size_t count,
                                          NSArray<NSNumber *> *shape)
{
    NSData *data = [NSData dataWithBytes:vals length:count * sizeof(float)];
    return [g constantWithData:data shape:shape dataType:MPSDataTypeFloat32];
}

static void build_yee_mpsg_cands(em_vs_state *st,
                                 NSMutableArray<BMVsEmCand *> *cands)
{
    const bm_em_fdtd_desc *d = &st->fdtd_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const int periodic = (d->bc == BM_EM_BC_PERIODIC);
    NSArray<NSNumber *> *fshape = @[ @3, @(nz), @(ny), @(nx) ];
    NSArray<NSNumber *> *mshape = @[ @2, @(nz), @(ny), @(nx) ];

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *e_in = [g placeholderWithShape:fshape
                                          dataType:MPSDataTypeFloat32
                                              name:@"e_in"];
    MPSGraphTensor *h_in = [g placeholderWithShape:fshape
                                          dataType:MPSDataTypeFloat32
                                              name:@"h_in"];
    MPSGraphTensor *me_in = [g placeholderWithShape:mshape
                                           dataType:MPSDataTypeFloat32
                                               name:@"me_in"];

    MPSGraphTensor *ex = mpsg_slice_comp(g, e_in, 0);
    MPSGraphTensor *ey = mpsg_slice_comp(g, e_in, 1);
    MPSGraphTensor *ez = mpsg_slice_comp(g, e_in, 2);
    MPSGraphTensor *hx = mpsg_slice_comp(g, h_in, 0);
    MPSGraphTensor *hy = mpsg_slice_comp(g, h_in, 1);
    MPSGraphTensor *hz = mpsg_slice_comp(g, h_in, 2);
    MPSGraphTensor *ca = mpsg_slice_comp(g, me_in, 0);
    MPSGraphTensor *cb = mpsg_slice_comp(g, me_in, 1);

    MPSGraphTensor *zx =
        [g constantWithScalar:0.0
                        shape:@[ @(nz), @(ny), @1 ]
                     dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zy =
        [g constantWithScalar:0.0
                        shape:@[ @(nz), @1, @(nx) ]
                     dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zz =
        [g constantWithScalar:0.0
                        shape:@[ @1, @(ny), @(nx) ]
                     dataType:MPSDataTypeFloat32];

    MPSGraphTensor *idx_c =
        [g constantWithScalar:(double)(1.0f / d->dx) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *idy_c =
        [g constantWithScalar:(double)(1.0f / d->dy) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *idz_c =
        [g constantWithScalar:(double)(1.0f / d->dz) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *da_c =
        [g constantWithScalar:(double)d->da dataType:MPSDataTypeFloat32];
    MPSGraphTensor *db_c =
        [g constantWithScalar:(double)d->db dataType:MPSDataTypeFloat32];

    // Forward differences -> H^{n+1/2}
    MPSGraphTensor *ez_yp = mpsg_shift_fwd(g, ez, 1, ny, periodic, zy);
    MPSGraphTensor *ey_zp = mpsg_shift_fwd(g, ey, 0, nz, periodic, zz);
    MPSGraphTensor *ex_zp = mpsg_shift_fwd(g, ex, 0, nz, periodic, zz);
    MPSGraphTensor *ez_xp = mpsg_shift_fwd(g, ez, 2, nx, periodic, zx);
    MPSGraphTensor *ey_xp = mpsg_shift_fwd(g, ey, 2, nx, periodic, zx);
    MPSGraphTensor *ex_yp = mpsg_shift_fwd(g, ex, 1, ny, periodic, zy);

    MPSGraphTensor *dEz_dy =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:ez_yp
                                                           secondaryTensor:ez
                                                                      name:nil]
                           secondaryTensor:idy_c
                                      name:nil];
    MPSGraphTensor *dEy_dz =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:ey_zp
                                                           secondaryTensor:ey
                                                                      name:nil]
                           secondaryTensor:idz_c
                                      name:nil];
    MPSGraphTensor *dEx_dz =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:ex_zp
                                                           secondaryTensor:ex
                                                                      name:nil]
                           secondaryTensor:idz_c
                                      name:nil];
    MPSGraphTensor *dEz_dx =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:ez_xp
                                                           secondaryTensor:ez
                                                                      name:nil]
                           secondaryTensor:idx_c
                                      name:nil];
    MPSGraphTensor *dEy_dx =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:ey_xp
                                                           secondaryTensor:ey
                                                                      name:nil]
                           secondaryTensor:idx_c
                                      name:nil];
    MPSGraphTensor *dEx_dy =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:ex_yp
                                                           secondaryTensor:ex
                                                                      name:nil]
                           secondaryTensor:idy_c
                                      name:nil];

    MPSGraphTensor *hx_n = [g
        subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:da_c
                                                        secondaryTensor:hx
                                                                   name:nil]
                     secondaryTensor:[g
                         multiplicationWithPrimaryTensor:db_c
                                         secondaryTensor:[g
                                             subtractionWithPrimaryTensor:dEz_dy
                                                          secondaryTensor:dEy_dz
                                                                     name:nil]
                                                    name:nil]
                                name:nil];
    MPSGraphTensor *hy_n = [g
        subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:da_c
                                                        secondaryTensor:hy
                                                                   name:nil]
                     secondaryTensor:[g
                         multiplicationWithPrimaryTensor:db_c
                                         secondaryTensor:[g
                                             subtractionWithPrimaryTensor:dEx_dz
                                                          secondaryTensor:dEz_dx
                                                                     name:nil]
                                                    name:nil]
                                name:nil];
    MPSGraphTensor *hz_n = [g
        subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:da_c
                                                        secondaryTensor:hz
                                                                   name:nil]
                     secondaryTensor:[g
                         multiplicationWithPrimaryTensor:db_c
                                         secondaryTensor:[g
                                             subtractionWithPrimaryTensor:dEy_dx
                                                          secondaryTensor:dEx_dy
                                                                     name:nil]
                                                    name:nil]
                                name:nil];

    // Backward differences -> E^{n+1}
    MPSGraphTensor *hz_ym = mpsg_shift_bwd(g, hz_n, 1, ny, periodic, zy);
    MPSGraphTensor *hy_zm = mpsg_shift_bwd(g, hy_n, 0, nz, periodic, zz);
    MPSGraphTensor *hx_zm = mpsg_shift_bwd(g, hx_n, 0, nz, periodic, zz);
    MPSGraphTensor *hz_xm = mpsg_shift_bwd(g, hz_n, 2, nx, periodic, zx);
    MPSGraphTensor *hy_xm = mpsg_shift_bwd(g, hy_n, 2, nx, periodic, zx);
    MPSGraphTensor *hx_ym = mpsg_shift_bwd(g, hx_n, 1, ny, periodic, zy);

    MPSGraphTensor *dHz_dy =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hz_n
                                                           secondaryTensor:hz_ym
                                                                      name:nil]
                           secondaryTensor:idy_c
                                      name:nil];
    MPSGraphTensor *dHy_dz =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hy_n
                                                           secondaryTensor:hy_zm
                                                                      name:nil]
                           secondaryTensor:idz_c
                                      name:nil];
    MPSGraphTensor *dHx_dz =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hx_n
                                                           secondaryTensor:hx_zm
                                                                      name:nil]
                           secondaryTensor:idz_c
                                      name:nil];
    MPSGraphTensor *dHz_dx =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hz_n
                                                           secondaryTensor:hz_xm
                                                                      name:nil]
                           secondaryTensor:idx_c
                                      name:nil];
    MPSGraphTensor *dHy_dx =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hy_n
                                                           secondaryTensor:hy_xm
                                                                      name:nil]
                           secondaryTensor:idx_c
                                      name:nil];
    MPSGraphTensor *dHx_dy =
        [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hx_n
                                                           secondaryTensor:hx_ym
                                                                      name:nil]
                           secondaryTensor:idy_c
                                      name:nil];

    MPSGraphTensor *ex_n = [g
        additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ca
                                                     secondaryTensor:ex
                                                                name:nil]
                  secondaryTensor:[g
                      multiplicationWithPrimaryTensor:cb
                                      secondaryTensor:[g
                                          subtractionWithPrimaryTensor:dHz_dy
                                                       secondaryTensor:dHy_dz
                                                                  name:nil]
                                                 name:nil]
                             name:nil];
    MPSGraphTensor *ey_n = [g
        additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ca
                                                     secondaryTensor:ey
                                                                name:nil]
                  secondaryTensor:[g
                      multiplicationWithPrimaryTensor:cb
                                      secondaryTensor:[g
                                          subtractionWithPrimaryTensor:dHx_dz
                                                       secondaryTensor:dHz_dx
                                                                  name:nil]
                                                 name:nil]
                             name:nil];
    MPSGraphTensor *ez_n = [g
        additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ca
                                                     secondaryTensor:ez
                                                                name:nil]
                  secondaryTensor:[g
                      multiplicationWithPrimaryTensor:cb
                                      secondaryTensor:[g
                                          subtractionWithPrimaryTensor:dHy_dx
                                                       secondaryTensor:dHx_dy
                                                                  name:nil]
                                                 name:nil]
                             name:nil];

    if (!periodic) {
        float *mx = (float *)malloc((size_t)nx * sizeof(float));
        float *my = (float *)malloc((size_t)ny * sizeof(float));
        float *mz = (float *)malloc((size_t)nz * sizeof(float));
        if (mx == NULL || my == NULL || mz == NULL) {
            free(mx);
            free(my);
            free(mz);
            return;
        }
        for (uint32_t i = 0u; i < nx; i++) mx[i] = i == 0u ? 0.0f : 1.0f;
        for (uint32_t i = 0u; i < ny; i++) my[i] = i == 0u ? 0.0f : 1.0f;
        for (uint32_t i = 0u; i < nz; i++) mz[i] = i == 0u ? 0.0f : 1.0f;
        MPSGraphTensor *mx_t = mpsg_const_vec_f32(g, mx, nx, @[ @1, @1, @(nx) ]);
        MPSGraphTensor *my_t = mpsg_const_vec_f32(g, my, ny, @[ @1, @(ny), @1 ]);
        MPSGraphTensor *mz_t = mpsg_const_vec_f32(g, mz, nz, @[ @(nz), @1, @1 ]);
        free(mx);
        free(my);
        free(mz);
        ex_n = [g multiplicationWithPrimaryTensor:ex_n
                                  secondaryTensor:[g multiplicationWithPrimaryTensor:my_t
                                                                     secondaryTensor:mz_t
                                                                                name:nil]
                                             name:nil];
        ey_n = [g multiplicationWithPrimaryTensor:ey_n
                                  secondaryTensor:[g multiplicationWithPrimaryTensor:mx_t
                                                                     secondaryTensor:mz_t
                                                                                name:nil]
                                             name:nil];
        ez_n = [g multiplicationWithPrimaryTensor:ez_n
                                  secondaryTensor:[g multiplicationWithPrimaryTensor:mx_t
                                                                     secondaryTensor:my_t
                                                                                name:nil]
                                             name:nil];
    }

    MPSGraphTensor *h_out =
        [g stackTensors:@[ hx_n, hy_n, hz_n ] axis:0 name:@"h_out"];
    MPSGraphTensor *e_out =
        [g stackTensors:@[ ex_n, ey_n, ez_n ] axis:0 name:@"e_out"];

    MPSGraphTensorData *td_e0 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_e shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_h0 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_h shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_e1 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_e_alt shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_h1 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_h_alt shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_me = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_mate shape:mshape dataType:MPSDataTypeFloat32];

    NSDictionary *f0 = @{e_in : td_e0, h_in : td_h0, me_in : td_me};
    NSDictionary *r0 = @{e_out : td_e1, h_out : td_h1};
    NSDictionary *f1 = @{e_in : td_e1, h_in : td_h1, me_in : td_me};
    NSDictionary *r1 = @{e_out : td_e0, h_out : td_h0};
    add_mpsg_variants_pp(cands, @"mpsg", g, d->n_steps, f0, r0, f1, r1);
}

static MPSGraphTensor *mpsg_cpml_extract_edge(MPSGraph *g, MPSGraphTensor *t,
                                              NSInteger axis, uint32_t n,
                                              uint32_t pml)
{
    MPSGraphTensor *lo = [g sliceTensor:t
                              dimension:axis
                                  start:0
                                 length:(NSInteger)pml
                                   name:nil];
    MPSGraphTensor *hi = [g sliceTensor:t
                              dimension:axis
                                  start:(NSInteger)(n - pml)
                                 length:(NSInteger)pml
                                   name:nil];
    return [g concatTensors:@[ lo, hi ] dimension:axis name:nil];
}

static MPSGraphTensor *mpsg_cpml_embed_edge(MPSGraph *g, MPSGraphTensor *edge,
                                            NSInteger axis, uint32_t pml,
                                            MPSGraphTensor *mid_zeros)
{
    if (mid_zeros == nil) {
        return edge;
    }
    MPSGraphTensor *lo = [g sliceTensor:edge
                              dimension:axis
                                  start:0
                                 length:(NSInteger)pml
                                   name:nil];
    MPSGraphTensor *hi = [g sliceTensor:edge
                              dimension:axis
                                  start:(NSInteger)pml
                                 length:(NSInteger)pml
                                   name:nil];
    return [g concatTensors:@[ lo, mid_zeros, hi ] dimension:axis name:nil];
}

static void build_cpml_mpsg_cands(em_vs_state *st,
                                  NSMutableArray<BMVsEmCand *> *cands)
{
    const bm_em_cpml_desc *d = &st->cpml_desc;
    const bm_em_fdtd_desc *F = &d->fdtd;
    const uint32_t nx = F->nx, ny = F->ny, nz = F->nz;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const float *cf = (const float *)st->b_aux2.contents;
    const size_t cx_len = 2u * (size_t)px, cy_len = 2u * (size_t)py,
                 cz_len = 2u * (size_t)pz;
    const float *cx_be = cf, *cx_ce = cx_be + cx_len, *cx_ke = cx_ce + cx_len;
    const float *cx_bh = cx_ke + cx_len, *cx_ch = cx_bh + cx_len,
                *cx_kh = cx_ch + cx_len;
    const float *cy_be = cf + 6u * cx_len, *cy_ce = cy_be + cy_len,
                *cy_ke = cy_ce + cy_len;
    const float *cy_bh = cy_ke + cy_len, *cy_ch = cy_bh + cy_len,
                *cy_kh = cy_ch + cy_len;
    const float *cz_be = cy_be + 6u * cy_len, *cz_ce = cz_be + cz_len,
                *cz_ke = cz_ce + cz_len;
    const float *cz_bh = cz_ke + cz_len, *cz_ch = cz_bh + cz_len,
                *cz_kh = cz_ch + cz_len;

    // Build full-axis inv_kappa arrays (1.0 in interior) + PEC masks
    float *ikx_e = (float *)malloc((size_t)nx * sizeof(float));
    float *ikx_h = (float *)malloc((size_t)nx * sizeof(float));
    float *iky_e = (float *)malloc((size_t)ny * sizeof(float));
    float *iky_h = (float *)malloc((size_t)ny * sizeof(float));
    float *ikz_e = (float *)malloc((size_t)nz * sizeof(float));
    float *ikz_h = (float *)malloc((size_t)nz * sizeof(float));
    float *mx = (float *)malloc((size_t)nx * sizeof(float));
    float *my = (float *)malloc((size_t)ny * sizeof(float));
    float *mz = (float *)malloc((size_t)nz * sizeof(float));
    if (!ikx_e || !ikx_h || !iky_e || !iky_h || !ikz_e || !ikz_h || !mx ||
        !my || !mz) {
        free(ikx_e); free(ikx_h); free(iky_e); free(iky_h); free(ikz_e);
        free(ikz_h); free(mx); free(my); free(mz);
        return;
    }
    for (uint32_t i = 0u; i < nx; i++) {
        ikx_e[i] = 1.0f; ikx_h[i] = 1.0f; mx[i] = i == 0u ? 0.0f : 1.0f;
    }
    for (uint32_t i = 0u; i < px; i++) {
        ikx_e[i] = cx_ke[i]; ikx_e[nx - px + i] = cx_ke[px + i];
        ikx_h[i] = cx_kh[i]; ikx_h[nx - px + i] = cx_kh[px + i];
    }
    for (uint32_t i = 0u; i < ny; i++) {
        iky_e[i] = 1.0f; iky_h[i] = 1.0f; my[i] = i == 0u ? 0.0f : 1.0f;
    }
    for (uint32_t i = 0u; i < py; i++) {
        iky_e[i] = cy_ke[i]; iky_e[ny - py + i] = cy_ke[py + i];
        iky_h[i] = cy_kh[i]; iky_h[ny - py + i] = cy_kh[py + i];
    }
    for (uint32_t i = 0u; i < nz; i++) {
        ikz_e[i] = 1.0f; ikz_h[i] = 1.0f; mz[i] = i == 0u ? 0.0f : 1.0f;
    }
    for (uint32_t i = 0u; i < pz; i++) {
        ikz_e[i] = cz_ke[i]; ikz_e[nz - pz + i] = cz_ke[pz + i];
        ikz_h[i] = cz_kh[i]; ikz_h[nz - pz + i] = cz_kh[pz + i];
    }

    NSArray<NSNumber *> *fshape = @[ @3, @(nz), @(ny), @(nx) ];
    NSArray<NSNumber *> *sx_shape = @[ @4, @(nz), @(ny), @(2u * px) ];
    NSArray<NSNumber *> *sy_shape = @[ @4, @(nz), @(2u * py), @(nx) ];
    NSArray<NSNumber *> *sz_shape = @[ @4, @(2u * pz), @(ny), @(nx) ];

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *e_in = [g placeholderWithShape:fshape dataType:MPSDataTypeFloat32 name:@"e_in"];
    MPSGraphTensor *h_in = [g placeholderWithShape:fshape dataType:MPSDataTypeFloat32 name:@"h_in"];
    MPSGraphTensor *j_in = [g placeholderWithShape:fshape dataType:MPSDataTypeFloat32 name:@"j_in"];
    MPSGraphTensor *px_in = [g placeholderWithShape:sx_shape dataType:MPSDataTypeFloat32 name:@"px_in"];
    MPSGraphTensor *py_in = [g placeholderWithShape:sy_shape dataType:MPSDataTypeFloat32 name:@"py_in"];
    MPSGraphTensor *pz_in = [g placeholderWithShape:sz_shape dataType:MPSDataTypeFloat32 name:@"pz_in"];

    MPSGraphTensor *t_ikxe = mpsg_const_vec_f32(g, ikx_e, nx, @[ @1, @1, @(nx) ]);
    MPSGraphTensor *t_ikxh = mpsg_const_vec_f32(g, ikx_h, nx, @[ @1, @1, @(nx) ]);
    MPSGraphTensor *t_ikye = mpsg_const_vec_f32(g, iky_e, ny, @[ @1, @(ny), @1 ]);
    MPSGraphTensor *t_ikyh = mpsg_const_vec_f32(g, iky_h, ny, @[ @1, @(ny), @1 ]);
    MPSGraphTensor *t_ikze = mpsg_const_vec_f32(g, ikz_e, nz, @[ @(nz), @1, @1 ]);
    MPSGraphTensor *t_ikzh = mpsg_const_vec_f32(g, ikz_h, nz, @[ @(nz), @1, @1 ]);
    MPSGraphTensor *mx_t = mpsg_const_vec_f32(g, mx, nx, @[ @1, @1, @(nx) ]);
    MPSGraphTensor *my_t = mpsg_const_vec_f32(g, my, ny, @[ @1, @(ny), @1 ]);
    MPSGraphTensor *mz_t = mpsg_const_vec_f32(g, mz, nz, @[ @(nz), @1, @1 ]);
    free(ikx_e); free(ikx_h); free(iky_e); free(iky_h); free(ikz_e);
    free(ikz_h); free(mx); free(my); free(mz);

    MPSGraphTensor *t_bxe = mpsg_const_vec_f32(g, cx_be, cx_len, @[ @1, @1, @(cx_len) ]);
    MPSGraphTensor *t_cxe = mpsg_const_vec_f32(g, cx_ce, cx_len, @[ @1, @1, @(cx_len) ]);
    MPSGraphTensor *t_bxh = mpsg_const_vec_f32(g, cx_bh, cx_len, @[ @1, @1, @(cx_len) ]);
    MPSGraphTensor *t_cxh = mpsg_const_vec_f32(g, cx_ch, cx_len, @[ @1, @1, @(cx_len) ]);
    MPSGraphTensor *t_bye = mpsg_const_vec_f32(g, cy_be, cy_len, @[ @1, @(cy_len), @1 ]);
    MPSGraphTensor *t_cye = mpsg_const_vec_f32(g, cy_ce, cy_len, @[ @1, @(cy_len), @1 ]);
    MPSGraphTensor *t_byh = mpsg_const_vec_f32(g, cy_bh, cy_len, @[ @1, @(cy_len), @1 ]);
    MPSGraphTensor *t_cyh = mpsg_const_vec_f32(g, cy_ch, cy_len, @[ @1, @(cy_len), @1 ]);
    MPSGraphTensor *t_bze = mpsg_const_vec_f32(g, cz_be, cz_len, @[ @(cz_len), @1, @1 ]);
    MPSGraphTensor *t_cze = mpsg_const_vec_f32(g, cz_ce, cz_len, @[ @(cz_len), @1, @1 ]);
    MPSGraphTensor *t_bzh = mpsg_const_vec_f32(g, cz_bh, cz_len, @[ @(cz_len), @1, @1 ]);
    MPSGraphTensor *t_czh = mpsg_const_vec_f32(g, cz_ch, cz_len, @[ @(cz_len), @1, @1 ]);

    MPSGraphTensor *mid_x =
        nx > 2u * px
            ? [g constantWithScalar:0.0
                              shape:@[ @(nz), @(ny), @(nx - 2u * px) ]
                           dataType:MPSDataTypeFloat32]
            : nil;
    MPSGraphTensor *mid_y =
        ny > 2u * py
            ? [g constantWithScalar:0.0
                              shape:@[ @(nz), @(ny - 2u * py), @(nx) ]
                           dataType:MPSDataTypeFloat32]
            : nil;
    MPSGraphTensor *mid_z =
        nz > 2u * pz
            ? [g constantWithScalar:0.0
                              shape:@[ @(nz - 2u * pz), @(ny), @(nx) ]
                           dataType:MPSDataTypeFloat32]
            : nil;

    MPSGraphTensor *zx = [g constantWithScalar:0.0 shape:@[ @(nz), @(ny), @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zy = [g constantWithScalar:0.0 shape:@[ @(nz), @1, @(nx) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zz = [g constantWithScalar:0.0 shape:@[ @1, @(ny), @(nx) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *idx_c = [g constantWithScalar:(double)(1.0f / F->dx) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *idy_c = [g constantWithScalar:(double)(1.0f / F->dy) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *idz_c = [g constantWithScalar:(double)(1.0f / F->dz) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ca_c = [g constantWithScalar:(double)F->ca dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cb_c = [g constantWithScalar:(double)F->cb dataType:MPSDataTypeFloat32];
    MPSGraphTensor *da_c = [g constantWithScalar:(double)F->da dataType:MPSDataTypeFloat32];
    MPSGraphTensor *db_c = [g constantWithScalar:(double)F->db dataType:MPSDataTypeFloat32];

    MPSGraphTensor *ex = mpsg_slice_comp(g, e_in, 0);
    MPSGraphTensor *ey = mpsg_slice_comp(g, e_in, 1);
    MPSGraphTensor *ez = mpsg_slice_comp(g, e_in, 2);
    MPSGraphTensor *hx = mpsg_slice_comp(g, h_in, 0);
    MPSGraphTensor *hy = mpsg_slice_comp(g, h_in, 1);
    MPSGraphTensor *hz = mpsg_slice_comp(g, h_in, 2);
    MPSGraphTensor *jx = mpsg_slice_comp(g, j_in, 0);
    MPSGraphTensor *jy = mpsg_slice_comp(g, j_in, 1);
    MPSGraphTensor *jz = mpsg_slice_comp(g, j_in, 2);

    // H derivatives
    MPSGraphTensor *dEz_dy = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ez, 1, ny, 0, zy) secondaryTensor:ez name:nil] secondaryTensor:idy_c name:nil];
    MPSGraphTensor *dEy_dz = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ey, 0, nz, 0, zz) secondaryTensor:ey name:nil] secondaryTensor:idz_c name:nil];
    MPSGraphTensor *dEx_dz = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ex, 0, nz, 0, zz) secondaryTensor:ex name:nil] secondaryTensor:idz_c name:nil];
    MPSGraphTensor *dEz_dx = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ez, 2, nx, 0, zx) secondaryTensor:ez name:nil] secondaryTensor:idx_c name:nil];
    MPSGraphTensor *dEy_dx = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ey, 2, nx, 0, zx) secondaryTensor:ey name:nil] secondaryTensor:idx_c name:nil];
    MPSGraphTensor *dEx_dy = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ex, 1, ny, 0, zy) secondaryTensor:ex name:nil] secondaryTensor:idy_c name:nil];

    // CPML H psi updates
    MPSGraphTensor *p_Hy_x = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_bxh secondaryTensor:mpsg_slice_comp(g, px_in, 0) name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_cxh secondaryTensor:mpsg_cpml_extract_edge(g, dEz_dx, 2, nx, px) name:nil] name:nil];
    MPSGraphTensor *p_Hz_x = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_bxh secondaryTensor:mpsg_slice_comp(g, px_in, 1) name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_cxh secondaryTensor:mpsg_cpml_extract_edge(g, dEy_dx, 2, nx, px) name:nil] name:nil];
    MPSGraphTensor *p_Hx_y = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_byh secondaryTensor:mpsg_slice_comp(g, py_in, 0) name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_cyh secondaryTensor:mpsg_cpml_extract_edge(g, dEz_dy, 1, ny, py) name:nil] name:nil];
    MPSGraphTensor *p_Hz_y = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_byh secondaryTensor:mpsg_slice_comp(g, py_in, 1) name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_cyh secondaryTensor:mpsg_cpml_extract_edge(g, dEx_dy, 1, ny, py) name:nil] name:nil];
    MPSGraphTensor *p_Hx_z = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_bzh secondaryTensor:mpsg_slice_comp(g, pz_in, 0) name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_czh secondaryTensor:mpsg_cpml_extract_edge(g, dEy_dz, 0, nz, pz) name:nil] name:nil];
    MPSGraphTensor *p_Hy_z = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_bzh secondaryTensor:mpsg_slice_comp(g, pz_in, 1) name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_czh secondaryTensor:mpsg_cpml_extract_edge(g, dEx_dz, 0, nz, pz) name:nil] name:nil];

    dEz_dx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikxh secondaryTensor:dEz_dx name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Hy_x, 2, px, mid_x) name:nil];
    dEy_dx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikxh secondaryTensor:dEy_dx name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Hz_x, 2, px, mid_x) name:nil];
    dEz_dy = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikyh secondaryTensor:dEz_dy name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Hx_y, 1, py, mid_y) name:nil];
    dEx_dy = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikyh secondaryTensor:dEx_dy name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Hz_y, 1, py, mid_y) name:nil];
    dEy_dz = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikzh secondaryTensor:dEy_dz name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Hx_z, 0, pz, mid_z) name:nil];
    dEx_dz = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikzh secondaryTensor:dEx_dz name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Hy_z, 0, pz, mid_z) name:nil];

    MPSGraphTensor *hx_n = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:da_c secondaryTensor:hx name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:db_c secondaryTensor:[g subtractionWithPrimaryTensor:dEz_dy secondaryTensor:dEy_dz name:nil] name:nil] name:nil];
    MPSGraphTensor *hy_n = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:da_c secondaryTensor:hy name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:db_c secondaryTensor:[g subtractionWithPrimaryTensor:dEx_dz secondaryTensor:dEz_dx name:nil] name:nil] name:nil];
    MPSGraphTensor *hz_n = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:da_c secondaryTensor:hz name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:db_c secondaryTensor:[g subtractionWithPrimaryTensor:dEy_dx secondaryTensor:dEx_dy name:nil] name:nil] name:nil];

    // E derivatives
    MPSGraphTensor *dHz_dy = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hz_n secondaryTensor:mpsg_shift_bwd(g, hz_n, 1, ny, 0, zy) name:nil] secondaryTensor:idy_c name:nil];
    MPSGraphTensor *dHy_dz = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hy_n secondaryTensor:mpsg_shift_bwd(g, hy_n, 0, nz, 0, zz) name:nil] secondaryTensor:idz_c name:nil];
    MPSGraphTensor *dHx_dz = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hx_n secondaryTensor:mpsg_shift_bwd(g, hx_n, 0, nz, 0, zz) name:nil] secondaryTensor:idz_c name:nil];
    MPSGraphTensor *dHz_dx = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hz_n secondaryTensor:mpsg_shift_bwd(g, hz_n, 2, nx, 0, zx) name:nil] secondaryTensor:idx_c name:nil];
    MPSGraphTensor *dHy_dx = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hy_n secondaryTensor:mpsg_shift_bwd(g, hy_n, 2, nx, 0, zx) name:nil] secondaryTensor:idx_c name:nil];
    MPSGraphTensor *dHx_dy = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hx_n secondaryTensor:mpsg_shift_bwd(g, hx_n, 1, ny, 0, zy) name:nil] secondaryTensor:idy_c name:nil];

    // CPML E psi updates (masked off on PEC tangential faces where E == 0)
    MPSGraphTensor *mxe_t = mpsg_cpml_extract_edge(g, mx_t, 2, nx, px);
    MPSGraphTensor *mye_t = mpsg_cpml_extract_edge(g, my_t, 1, ny, py);
    MPSGraphTensor *mze_t = mpsg_cpml_extract_edge(g, mz_t, 0, nz, pz);

    MPSGraphTensor *p_Ey_x = [g multiplicationWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_bxe secondaryTensor:mpsg_slice_comp(g, px_in, 2) name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:t_cxe secondaryTensor:mpsg_cpml_extract_edge(g, dHz_dx, 2, nx, px) name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:mxe_t secondaryTensor:mz_t name:nil] name:nil];
    MPSGraphTensor *p_Ez_x = [g multiplicationWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_bxe secondaryTensor:mpsg_slice_comp(g, px_in, 3) name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:t_cxe secondaryTensor:mpsg_cpml_extract_edge(g, dHy_dx, 2, nx, px) name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:mxe_t secondaryTensor:my_t name:nil] name:nil];
    MPSGraphTensor *p_Ex_y = [g multiplicationWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_bye secondaryTensor:mpsg_slice_comp(g, py_in, 2) name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:t_cye secondaryTensor:mpsg_cpml_extract_edge(g, dHz_dy, 1, ny, py) name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:mye_t secondaryTensor:mz_t name:nil] name:nil];
    MPSGraphTensor *p_Ez_y = [g multiplicationWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_bye secondaryTensor:mpsg_slice_comp(g, py_in, 3) name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:t_cye secondaryTensor:mpsg_cpml_extract_edge(g, dHx_dy, 1, ny, py) name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:mx_t secondaryTensor:mye_t name:nil] name:nil];
    MPSGraphTensor *p_Ex_z = [g multiplicationWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_bze secondaryTensor:mpsg_slice_comp(g, pz_in, 2) name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:t_cze secondaryTensor:mpsg_cpml_extract_edge(g, dHy_dz, 0, nz, pz) name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:my_t secondaryTensor:mze_t name:nil] name:nil];
    MPSGraphTensor *p_Ey_z = [g multiplicationWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_bze secondaryTensor:mpsg_slice_comp(g, pz_in, 3) name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:t_cze secondaryTensor:mpsg_cpml_extract_edge(g, dHx_dz, 0, nz, pz) name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:mx_t secondaryTensor:mze_t name:nil] name:nil];

    dHz_dx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikxe secondaryTensor:dHz_dx name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Ey_x, 2, px, mid_x) name:nil];
    dHy_dx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikxe secondaryTensor:dHy_dx name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Ez_x, 2, px, mid_x) name:nil];
    dHz_dy = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikye secondaryTensor:dHz_dy name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Ex_y, 1, py, mid_y) name:nil];
    dHx_dy = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikye secondaryTensor:dHx_dy name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Ez_y, 1, py, mid_y) name:nil];
    dHy_dz = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikze secondaryTensor:dHy_dz name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Ex_z, 0, pz, mid_z) name:nil];
    dHx_dz = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ikze secondaryTensor:dHx_dz name:nil] secondaryTensor:mpsg_cpml_embed_edge(g, p_Ey_z, 0, pz, mid_z) name:nil];

    MPSGraphTensor *ex_n = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ca_c secondaryTensor:ex name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:cb_c secondaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:dHz_dy secondaryTensor:dHy_dz name:nil] secondaryTensor:jx name:nil] name:nil] name:nil];
    MPSGraphTensor *ey_n = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ca_c secondaryTensor:ey name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:cb_c secondaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:dHx_dz secondaryTensor:dHz_dx name:nil] secondaryTensor:jy name:nil] name:nil] name:nil];
    MPSGraphTensor *ez_n = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ca_c secondaryTensor:ez name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:cb_c secondaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:dHy_dx secondaryTensor:dHx_dy name:nil] secondaryTensor:jz name:nil] name:nil] name:nil];

    ex_n = [g multiplicationWithPrimaryTensor:ex_n secondaryTensor:[g multiplicationWithPrimaryTensor:my_t secondaryTensor:mz_t name:nil] name:nil];
    ey_n = [g multiplicationWithPrimaryTensor:ey_n secondaryTensor:[g multiplicationWithPrimaryTensor:mx_t secondaryTensor:mz_t name:nil] name:nil];
    ez_n = [g multiplicationWithPrimaryTensor:ez_n secondaryTensor:[g multiplicationWithPrimaryTensor:mx_t secondaryTensor:my_t name:nil] name:nil];

    MPSGraphTensor *h_out = [g stackTensors:@[ hx_n, hy_n, hz_n ] axis:0 name:@"h_out"];
    MPSGraphTensor *e_out = [g stackTensors:@[ ex_n, ey_n, ez_n ] axis:0 name:@"e_out"];
    MPSGraphTensor *px_out = [g stackTensors:@[ p_Hy_x, p_Hz_x, p_Ey_x, p_Ez_x ] axis:0 name:@"px_out"];
    MPSGraphTensor *py_out = [g stackTensors:@[ p_Hx_y, p_Hz_y, p_Ex_y, p_Ez_y ] axis:0 name:@"py_out"];
    MPSGraphTensor *pz_out = [g stackTensors:@[ p_Hx_z, p_Hy_z, p_Ex_z, p_Ey_z ] axis:0 name:@"pz_out"];

    MPSGraphTensorData *td_e0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_e shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_h0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_h shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_e1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_e_alt shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_h1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_h_alt shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_j = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_j shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_px0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_px0 shape:sx_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_py0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_py0 shape:sy_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pz0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_pz0 shape:sz_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_px1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_px1 shape:sx_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_py1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_py1 shape:sy_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pz1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_pz1 shape:sz_shape dataType:MPSDataTypeFloat32];

    NSDictionary *f0 = @{e_in : td_e0, h_in : td_h0, j_in : td_j, px_in : td_px0, py_in : td_py0, pz_in : td_pz0};
    NSDictionary *r0 = @{e_out : td_e1, h_out : td_h1, px_out : td_px1, py_out : td_py1, pz_out : td_pz1};
    NSDictionary *f1 = @{e_in : td_e1, h_in : td_h1, j_in : td_j, px_in : td_px1, py_in : td_py1, pz_in : td_pz1};
    NSDictionary *r1 = @{e_out : td_e0, h_out : td_h0, px_out : td_px0, py_out : td_py0, pz_out : td_pz0};
    add_mpsg_variants_pp(cands, @"mpsg", g, F->n_steps, f0, r0, f1, r1);
}

static void build_ade_mpsg_cands(em_vs_state *st,
                                 NSMutableArray<BMVsEmCand *> *cands)
{
    const bm_em_ade_desc *d = &st->ade_desc;
    const bm_em_fdtd_desc *F = &d->fdtd;
    const uint32_t nx = F->nx, ny = F->ny, nz = F->nz;
    em_vs_ade_c64 C;
    compute_ade_c64(d, &C);

    NSArray<NSNumber *> *fshape = @[ @3, @(nz), @(ny), @(nx) ];
    NSArray<NSNumber *> *sshape = @[ @9, @(nz), @(ny), @(nx) ];
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *e_in = [g placeholderWithShape:fshape dataType:MPSDataTypeFloat32 name:@"e_in"];
    MPSGraphTensor *h_in = [g placeholderWithShape:fshape dataType:MPSDataTypeFloat32 name:@"h_in"];
    MPSGraphTensor *st_in = [g placeholderWithShape:sshape dataType:MPSDataTypeFloat32 name:@"st_in"];

    MPSGraphTensor *ex = mpsg_slice_comp(g, e_in, 0);
    MPSGraphTensor *ey = mpsg_slice_comp(g, e_in, 1);
    MPSGraphTensor *ez = mpsg_slice_comp(g, e_in, 2);
    MPSGraphTensor *hx = mpsg_slice_comp(g, h_in, 0);
    MPSGraphTensor *hy = mpsg_slice_comp(g, h_in, 1);
    MPSGraphTensor *hz = mpsg_slice_comp(g, h_in, 2);

    MPSGraphTensor *idx_c = [g constantWithScalar:(double)(1.0f / F->dx) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *idy_c = [g constantWithScalar:(double)(1.0f / F->dy) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *idz_c = [g constantWithScalar:(double)(1.0f / F->dz) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *da_c = [g constantWithScalar:(double)F->da dataType:MPSDataTypeFloat32];
    MPSGraphTensor *db_c = [g constantWithScalar:(double)F->db dataType:MPSDataTypeFloat32];

    MPSGraphTensor *dEz_dy = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ez, 1, ny, 1, nil) secondaryTensor:ez name:nil] secondaryTensor:idy_c name:nil];
    MPSGraphTensor *dEy_dz = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ey, 0, nz, 1, nil) secondaryTensor:ey name:nil] secondaryTensor:idz_c name:nil];
    MPSGraphTensor *dEx_dz = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ex, 0, nz, 1, nil) secondaryTensor:ex name:nil] secondaryTensor:idz_c name:nil];
    MPSGraphTensor *dEz_dx = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ez, 2, nx, 1, nil) secondaryTensor:ez name:nil] secondaryTensor:idx_c name:nil];
    MPSGraphTensor *dEy_dx = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ey, 2, nx, 1, nil) secondaryTensor:ey name:nil] secondaryTensor:idx_c name:nil];
    MPSGraphTensor *dEx_dy = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:mpsg_shift_fwd(g, ex, 1, ny, 1, nil) secondaryTensor:ex name:nil] secondaryTensor:idy_c name:nil];

    MPSGraphTensor *hx_n = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:da_c secondaryTensor:hx name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:db_c secondaryTensor:[g subtractionWithPrimaryTensor:dEz_dy secondaryTensor:dEy_dz name:nil] name:nil] name:nil];
    MPSGraphTensor *hy_n = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:da_c secondaryTensor:hy name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:db_c secondaryTensor:[g subtractionWithPrimaryTensor:dEx_dz secondaryTensor:dEz_dx name:nil] name:nil] name:nil];
    MPSGraphTensor *hz_n = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:da_c secondaryTensor:hz name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:db_c secondaryTensor:[g subtractionWithPrimaryTensor:dEy_dx secondaryTensor:dEx_dy name:nil] name:nil] name:nil];

    MPSGraphTensor *dHz_dy = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hz_n secondaryTensor:mpsg_shift_bwd(g, hz_n, 1, ny, 1, nil) name:nil] secondaryTensor:idy_c name:nil];
    MPSGraphTensor *dHy_dz = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hy_n secondaryTensor:mpsg_shift_bwd(g, hy_n, 0, nz, 1, nil) name:nil] secondaryTensor:idz_c name:nil];
    MPSGraphTensor *dHx_dz = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hx_n secondaryTensor:mpsg_shift_bwd(g, hx_n, 0, nz, 1, nil) name:nil] secondaryTensor:idz_c name:nil];
    MPSGraphTensor *dHz_dx = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hz_n secondaryTensor:mpsg_shift_bwd(g, hz_n, 2, nx, 1, nil) name:nil] secondaryTensor:idx_c name:nil];
    MPSGraphTensor *dHy_dx = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hy_n secondaryTensor:mpsg_shift_bwd(g, hy_n, 2, nx, 1, nil) name:nil] secondaryTensor:idx_c name:nil];
    MPSGraphTensor *dHx_dy = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hx_n secondaryTensor:mpsg_shift_bwd(g, hx_n, 1, ny, 1, nil) name:nil] secondaryTensor:idy_c name:nil];

    MPSGraphTensor *curl_h = [g stackTensors:@[
        [g subtractionWithPrimaryTensor:dHz_dy secondaryTensor:dHy_dz name:nil],
        [g subtractionWithPrimaryTensor:dHx_dz secondaryTensor:dHz_dx name:nil],
        [g subtractionWithPrimaryTensor:dHy_dx secondaryTensor:dHx_dy name:nil]
    ] axis:0 name:nil];

    // Vectorized across all 3 components simultaneously: J0=[0..3), J1=[3..6), P1=[6..9)
    MPSGraphTensor *j0 = [g sliceTensor:st_in dimension:0 start:0 length:3 name:nil];
    MPSGraphTensor *j1 = [g sliceTensor:st_in dimension:0 start:3 length:3 name:nil];
    MPSGraphTensor *p1 = [g sliceTensor:st_in dimension:0 start:6 length:3 name:nil];

    MPSGraphTensor *ca_c = [g constantWithScalar:C.ca_ade dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cb_c = [g constantWithScalar:C.cb_ade dataType:MPSDataTypeFloat32];
    MPSGraphTensor *w0_c = [g constantWithScalar:(0.5 * (1.0 + C.kp[0])) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *w1j_c = [g constantWithScalar:(0.5 * (1.0 + C.kp[1])) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *w1p_c = [g constantWithScalar:(0.5 * C.gp[1]) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *kp0_c = [g constantWithScalar:C.kp[0] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *bp0_c = [g constantWithScalar:C.bp[0] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *kp1_c = [g constantWithScalar:C.kp[1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gp1_c = [g constantWithScalar:C.gp[1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *bp1_c = [g constantWithScalar:C.bp[1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *dth_c = [g constantWithScalar:C.dt_half dataType:MPSDataTypeFloat32];

    MPSGraphTensor *jsum = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w0_c secondaryTensor:j0 name:nil]
                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:w1j_c secondaryTensor:j1 name:nil] name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:w1p_c secondaryTensor:p1 name:nil] name:nil];
    MPSGraphTensor *e_out = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ca_c secondaryTensor:e_in name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:cb_c secondaryTensor:[g subtractionWithPrimaryTensor:curl_h secondaryTensor:jsum name:nil] name:nil] name:@"e_out"];
    MPSGraphTensor *esum = [g additionWithPrimaryTensor:e_out secondaryTensor:e_in name:nil];
    MPSGraphTensor *j0_n = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kp0_c secondaryTensor:j0 name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:bp0_c secondaryTensor:esum name:nil] name:nil];
    MPSGraphTensor *j1_n = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kp1_c secondaryTensor:j1 name:nil]
                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:gp1_c secondaryTensor:p1 name:nil] name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:bp1_c secondaryTensor:esum name:nil] name:nil];
    MPSGraphTensor *p1_n = [g additionWithPrimaryTensor:p1
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:dth_c secondaryTensor:[g additionWithPrimaryTensor:j1_n secondaryTensor:j1 name:nil] name:nil] name:nil];
    MPSGraphTensor *st_out = [g concatTensors:@[ j0_n, j1_n, p1_n ] dimension:0 name:@"st_out"];
    MPSGraphTensor *h_out = [g stackTensors:@[ hx_n, hy_n, hz_n ] axis:0 name:@"h_out"];

    MPSGraphTensorData *td_e0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_e shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_h0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_h shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux shape:sshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_e1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_e_alt shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_h1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_h_alt shape:fshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux_alt shape:sshape dataType:MPSDataTypeFloat32];

    NSDictionary *f0 = @{e_in : td_e0, h_in : td_h0, st_in : td_s0};
    NSDictionary *r0 = @{e_out : td_e1, h_out : td_h1, st_out : td_s1};
    NSDictionary *f1 = @{e_in : td_e1, h_in : td_h1, st_in : td_s1};
    NSDictionary *r1 = @{e_out : td_e0, h_out : td_h0, st_out : td_s0};
    add_mpsg_variants_pp(cands, @"mpsg", g, F->n_steps, f0, r0, f1, r1);
}

static void build_dft_mpsg_cands(em_vs_state *st,
                                 NSMutableArray<BMVsEmCand *> *cands)
{
    const bm_em_dft_desc *d = &st->dft_desc;
    const uint32_t W = d->width, H = d->height, F = d->n_freqs, S = d->n_steps;
    const size_t pix = (size_t)W * H;
    float *te_v = (float *)malloc((size_t)S * sizeof(float));
    float *th_v = (float *)malloc((size_t)S * sizeof(float));
    if (te_v == NULL || th_v == NULL) {
        free(te_v);
        free(th_v);
        return;
    }
    for (uint32_t s = 0u; s < S; s++) {
        te_v[s] = (float)(-2.0 * EM_VS_PI *
                          ((double)d->step_start + (double)s) * (double)d->dt);
        th_v[s] = (float)(-2.0 * EM_VS_PI *
                          ((double)d->step_start + (double)s +
                           (double)d->h_time_shift) *
                          (double)d->dt);
    }

    NSArray<NSNumber *> *eh_shape = @[ @3, @(S), @(pix) ];
    NSArray<NSNumber *> *fr_shape = @[ @(F), @1 ];
    NSArray<NSNumber *> *out_shape = @[ @6, @(F), @(pix) ];

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *e_in = [g placeholderWithShape:eh_shape dataType:MPSDataTypeFloat32 name:@"e_in"];
    MPSGraphTensor *h_in = [g placeholderWithShape:eh_shape dataType:MPSDataTypeFloat32 name:@"h_in"];
    MPSGraphTensor *fr_in = [g placeholderWithShape:fr_shape dataType:MPSDataTypeFloat32 name:@"fr_in"];
    MPSGraphTensor *re_in = [g placeholderWithShape:out_shape dataType:MPSDataTypeFloat32 name:@"re_in"];
    MPSGraphTensor *im_in = [g placeholderWithShape:out_shape dataType:MPSDataTypeFloat32 name:@"im_in"];

    MPSGraphTensor *te_c = mpsg_const_vec_f32(g, te_v, S, @[ @1, @(S) ]);
    MPSGraphTensor *th_c = mpsg_const_vec_f32(g, th_v, S, @[ @1, @(S) ]);
    free(te_v);
    free(th_v);
    MPSGraphTensor *dt_c = [g constantWithScalar:(double)d->dt dataType:MPSDataTypeFloat32];

    MPSGraphTensor *ang_e = [g multiplicationWithPrimaryTensor:fr_in secondaryTensor:te_c name:nil];
    MPSGraphTensor *ang_h = [g multiplicationWithPrimaryTensor:fr_in secondaryTensor:th_c name:nil];
    MPSGraphTensor *ce = [g expandDimsOfTensor:[g multiplicationWithPrimaryTensor:[g cosWithTensor:ang_e name:nil] secondaryTensor:dt_c name:nil] axis:0 name:nil];
    MPSGraphTensor *se = [g expandDimsOfTensor:[g multiplicationWithPrimaryTensor:[g sinWithTensor:ang_e name:nil] secondaryTensor:dt_c name:nil] axis:0 name:nil];
    MPSGraphTensor *ch = [g expandDimsOfTensor:[g multiplicationWithPrimaryTensor:[g cosWithTensor:ang_h name:nil] secondaryTensor:dt_c name:nil] axis:0 name:nil];
    MPSGraphTensor *sh = [g expandDimsOfTensor:[g multiplicationWithPrimaryTensor:[g sinWithTensor:ang_h name:nil] secondaryTensor:dt_c name:nil] axis:0 name:nil];

    MPSGraphTensor *d_ere = [g matrixMultiplicationWithPrimaryTensor:ce secondaryTensor:e_in name:nil];
    MPSGraphTensor *d_hre = [g matrixMultiplicationWithPrimaryTensor:ch secondaryTensor:h_in name:nil];
    MPSGraphTensor *d_eim = [g matrixMultiplicationWithPrimaryTensor:se secondaryTensor:e_in name:nil];
    MPSGraphTensor *d_him = [g matrixMultiplicationWithPrimaryTensor:sh secondaryTensor:h_in name:nil];

    MPSGraphTensor *d_re = [g concatTensors:@[ d_ere, d_hre ] dimension:0 name:nil];
    MPSGraphTensor *d_im = [g concatTensors:@[ d_eim, d_him ] dimension:0 name:nil];
    MPSGraphTensor *re_out = [g additionWithPrimaryTensor:re_in secondaryTensor:d_re name:@"re_out"];
    MPSGraphTensor *im_out = [g additionWithPrimaryTensor:im_in secondaryTensor:d_im name:@"im_out"];

    MPSGraphTensorData *td_e = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_e shape:eh_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_h = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_h shape:eh_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_fr = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mate shape:fr_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_re0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux shape:out_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_im0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux2 shape:out_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_re1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux_alt shape:out_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_im1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux2_alt shape:out_shape dataType:MPSDataTypeFloat32];

    NSDictionary *f0 = @{e_in : td_e, h_in : td_h, fr_in : td_fr, re_in : td_re0, im_in : td_im0};
    NSDictionary *r0 = @{re_out : td_re1, im_out : td_im1};
    NSDictionary *f1 = @{e_in : td_e, h_in : td_h, fr_in : td_fr, re_in : td_re1, im_in : td_im1};
    NSDictionary *r1 = @{re_out : td_re0, im_out : td_im0};
    add_mpsg_variants_pp(cands, @"mpsg", g, 1u, f0, r0, f1, r1);
}

static void build_poynting_mpsg_cands(em_vs_state *st,
                                      NSMutableArray<BMVsEmCand *> *cands)
{
    const bm_em_poynting_desc *d = &st->poy_desc;
    const uint32_t W = d->width, H = d->height, F = d->n_freqs;
    const size_t pix = (size_t)W * H;
    NSArray<NSNumber *> *in_shape = @[ @6, @(F), @(pix) ];
    NSArray<NSNumber *> *s_shape = @[ @3, @(F), @(pix) ];
    NSArray<NSNumber *> *fl_shape = @[ @(F) ];

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *re_in = [g placeholderWithShape:in_shape dataType:MPSDataTypeFloat32 name:@"re_in"];
    MPSGraphTensor *im_in = [g placeholderWithShape:in_shape dataType:MPSDataTypeFloat32 name:@"im_in"];

    MPSGraphTensor *exr = mpsg_slice_comp(g, re_in, 0);
    MPSGraphTensor *eyr = mpsg_slice_comp(g, re_in, 1);
    MPSGraphTensor *ezr = mpsg_slice_comp(g, re_in, 2);
    MPSGraphTensor *hxr = mpsg_slice_comp(g, re_in, 3);
    MPSGraphTensor *hyr = mpsg_slice_comp(g, re_in, 4);
    MPSGraphTensor *hzr = mpsg_slice_comp(g, re_in, 5);
    MPSGraphTensor *exi = mpsg_slice_comp(g, im_in, 0);
    MPSGraphTensor *eyi = mpsg_slice_comp(g, im_in, 1);
    MPSGraphTensor *ezi = mpsg_slice_comp(g, im_in, 2);
    MPSGraphTensor *hxi = mpsg_slice_comp(g, im_in, 3);
    MPSGraphTensor *hyi = mpsg_slice_comp(g, im_in, 4);
    MPSGraphTensor *hzi = mpsg_slice_comp(g, im_in, 5);

    MPSGraphTensor *half_c = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *area_c = [g constantWithScalar:((double)d->normal_sign * (double)d->cell_area) dataType:MPSDataTypeFloat32];

    MPSGraphTensor *sx = [g multiplicationWithPrimaryTensor:half_c
        secondaryTensor:[g subtractionWithPrimaryTensor:
            [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:eyr secondaryTensor:hzr name:nil]
                         secondaryTensor:[g multiplicationWithPrimaryTensor:eyi secondaryTensor:hzi name:nil] name:nil]
            secondaryTensor:
            [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ezr secondaryTensor:hyr name:nil]
                         secondaryTensor:[g multiplicationWithPrimaryTensor:ezi secondaryTensor:hyi name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *sy = [g multiplicationWithPrimaryTensor:half_c
        secondaryTensor:[g subtractionWithPrimaryTensor:
            [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ezr secondaryTensor:hxr name:nil]
                         secondaryTensor:[g multiplicationWithPrimaryTensor:ezi secondaryTensor:hxi name:nil] name:nil]
            secondaryTensor:
            [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:exr secondaryTensor:hzr name:nil]
                         secondaryTensor:[g multiplicationWithPrimaryTensor:exi secondaryTensor:hzi name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *sz = [g multiplicationWithPrimaryTensor:half_c
        secondaryTensor:[g subtractionWithPrimaryTensor:
            [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:exr secondaryTensor:hyr name:nil]
                         secondaryTensor:[g multiplicationWithPrimaryTensor:exi secondaryTensor:hyi name:nil] name:nil]
            secondaryTensor:
            [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:eyr secondaryTensor:hxr name:nil]
                         secondaryTensor:[g multiplicationWithPrimaryTensor:eyi secondaryTensor:hxi name:nil] name:nil] name:nil] name:nil];

    MPSGraphTensor *s_out = [g stackTensors:@[ sx, sy, sz ] axis:0 name:@"s_out"];
    MPSGraphTensor *sn = d->normal_axis == BM_EM_AXIS_X ? sx : (d->normal_axis == BM_EM_AXIS_Y ? sy : sz);
    MPSGraphTensor *sum_sn = [g squeezeTensor:[g reductionSumWithTensor:sn axis:1 name:nil] axis:1 name:nil];
    MPSGraphTensor *fl_out = [g multiplicationWithPrimaryTensor:area_c secondaryTensor:sum_sn name:@"fl_out"];

    MPSGraphTensorData *td_re = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_dft_re_in shape:in_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_im = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_dft_im_in shape:in_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux shape:s_shape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_fl = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux2 shape:fl_shape dataType:MPSDataTypeFloat32];

    NSDictionary *f0 = @{re_in : td_re, im_in : td_im};
    NSDictionary *r0 = @{s_out : td_s, fl_out : td_fl};
    add_mpsg_variants_pp(cands, @"mpsg", g, 1u, f0, r0, f0, r0);
}

// ---------------------------------------------------------------------------
// Execution, Verification (100% Pure-Double Strict &&), Trials & Prepare
// ---------------------------------------------------------------------------

typedef struct em_vs_ref {
    double *out0;
    size_t n0;
    double *out1;
    size_t n1;
    double *out2;
    size_t n2;
} em_vs_ref;

static void ref_free(em_vs_ref *r)
{
    free(r->out0);
    free(r->out1);
    free(r->out2);
    memset(r, 0, sizeof *r);
}

static bm_status run_ours_once(em_vs_state *st)
{
    switch (st->which) {
    case EM_VS_YEE_GPU:
    case EM_VS_YEE_HETERO:
        return bm_gpu_em_fdtd_step_f32(
            st->ctx, &st->fdtd_desc, (__bridge void *)st->o_e,
            (__bridge void *)st->o_h, (__bridge void *)st->o_mate, NULL, NULL,
            NULL, NULL);
    case EM_VS_CPML_GPU:
        return bm_gpu_em_cpml_step_f32(
            st->ctx, &st->cpml_desc, (__bridge void *)st->o_e,
            (__bridge void *)st->o_h, NULL, NULL, (__bridge void *)st->o_j,
            (__bridge void *)st->o_aux, (__bridge void *)st->o_aux2, NULL,
            NULL);
    case EM_VS_ADE_GPU:
        return bm_gpu_em_ade_step_f32(
            st->ctx, &st->ade_desc, (__bridge void *)st->o_e,
            (__bridge void *)st->o_h, NULL, NULL, NULL,
            (__bridge void *)st->o_aux, NULL, NULL, NULL);
    case EM_VS_DFT_GPU:
        return bm_gpu_em_dft_accum_f32(
            st->ctx, &st->dft_desc, (__bridge void *)st->o_e,
            (__bridge void *)st->o_h, (__bridge void *)st->o_mate,
            (__bridge void *)st->o_aux, (__bridge void *)st->o_aux2, NULL,
            NULL);
    case EM_VS_POYNTING_HETERO:
        return bm_gpu_em_poynting_f32(
            st->ctx, &st->poy_desc, (__bridge void *)st->o_dft_re_in,
            (__bridge void *)st->o_dft_im_in, (__bridge void *)st->o_aux,
            (__bridge void *)st->o_aux2, NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_cand_once(em_vs_state *st, BMVsEmCand *cand,
                               int use_event)
{
    if (cand.kind == EM_CAND_MPSGRAPH) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_em_vs_queue];
            if (mcb == nil) {
                return BM_ERR_METAL;
            }
            const uint32_t steps = cand.mpsgSteps > 0u ? cand.mpsgSteps : 1u;
            uint32_t bank = st->mpsg_bank;
            const int pingpong = (st->which != EM_VS_POYNTING_HETERO);
            for (uint32_t s = 0u; s < steps; s++) {
                if (cand.useExec) {
                    [cand.exec encodeToCommandBuffer:mcb
                                         inputsArray:(bank == 0u ? cand.execIn0
                                                                 : cand.execIn1)
                                        resultsArray:(bank == 0u ? cand.execOut0
                                                                 : cand.execOut1)
                                 executionDescriptor:nil];
                } else {
                    [cand.graph
                        encodeToCommandBuffer:mcb
                                        feeds:(bank == 0u ? cand.feeds0
                                                          : cand.feeds1)
                             targetOperations:nil
                            resultsDictionary:(bank == 0u ? cand.res0
                                                          : cand.res1)
                          executionDescriptor:cand.execDesc];
                }
                if (pingpong) {
                    bank ^= 1u;
                }
            }
            st->mpsg_bank = bank;
            return wait_cb_vs(mcb, use_event);
        }
    }
    const int multi = (cand.kind != EM_CAND_CPU_1T) ? 1 : 0;
    switch (st->which) {
    case EM_VS_YEE_GPU:
    case EM_VS_YEE_HETERO:
        if (cand.kind == EM_CAND_VDSP_GCD10) {
            base_yee_vdsp(&st->fdtd_desc, (float *)st->b_e.contents,
                          (float *)st->b_h.contents,
                          (const float *)st->b_mate.contents,
                          st->base_scratch);
        } else {
            base_yee_cpu(&st->fdtd_desc, (float *)st->b_e.contents,
                         (float *)st->b_h.contents,
                         (const float *)st->b_mate.contents, multi);
        }
        return BM_OK;
    case EM_VS_CPML_GPU:
        base_cpml_cpu(&st->cpml_desc, (float *)st->b_e.contents,
                      (float *)st->b_h.contents,
                      (const float *)st->b_j.contents,
                      (float *)st->b_aux.contents,
                      (const float *)st->b_aux2.contents, multi);
        return BM_OK;
    case EM_VS_ADE_GPU:
        base_ade_cpu(&st->ade_desc, (float *)st->b_e.contents,
                     (float *)st->b_h.contents, (float *)st->b_aux.contents,
                     multi);
        return BM_OK;
    case EM_VS_DFT_GPU:
        if (cand.kind == EM_CAND_CBLAS) {
            base_dft_cblas(&st->dft_desc, (const float *)st->b_e.contents,
                           (const float *)st->b_h.contents,
                           (const float *)st->b_mate.contents,
                           (float *)st->b_aux.contents,
                           (float *)st->b_aux2.contents, st->base_scratch);
        } else {
            base_dft_vdsp_gcd10(&st->dft_desc, (const float *)st->b_e.contents,
                                (const float *)st->b_h.contents,
                                (const float *)st->b_mate.contents,
                                (float *)st->b_aux.contents,
                                (float *)st->b_aux2.contents,
                                st->base_scratch);
        }
        return BM_OK;
    case EM_VS_POYNTING_HETERO:
        if (cand.kind == EM_CAND_VDSP_GCD10) {
            base_poynting_vdsp_gcd10(&st->poy_desc,
                                     (const float *)st->b_dft_re_in.contents,
                                     (const float *)st->b_dft_im_in.contents,
                                     (float *)st->b_aux.contents,
                                     (float *)st->b_aux2.contents,
                                     st->base_scratch);
        } else {
            base_poynting_cpu(&st->poy_desc,
                              (const float *)st->b_dft_re_in.contents,
                              (const float *)st->b_dft_im_in.contents,
                              (float *)st->b_aux.contents,
                              (float *)st->b_aux2.contents, multi);
        }
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status trial_cand(em_vs_state *st, BMVsEmCand *cand, int use_event,
                            double *wall_ns_out)
{
    uint64_t t_warm = bm_cpu_now_ns();
    do {
        bm_status rc = run_cand_once(st, cand, use_event);
        if (rc != BM_OK) {
            return rc;
        }
    } while (bm_cpu_now_ns() - t_warm < EM_VS_TRIAL_WARM_NS);

    double samples[EM_VS_TRIAL_SAMPLES];
    for (int i = 0; i < EM_VS_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        samples[i] = (double)(t1 - t0);
    }
    *wall_ns_out = median_double(samples, EM_VS_TRIAL_SAMPLES);
    return BM_OK;
}

static void accum_err_slice(const float *got, const double *ref, size_t n,
                            size_t *nf, double *sum_e2, double *sum_r2,
                            double *max_a, double *max_r)
{
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i];
        double r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            (*nf)++;
            continue;
        }
        double e = fabs(g - r);
        *sum_e2 += e * e;
        *sum_r2 += r * r;
        if (e > *max_a) {
            *max_a = e;
        }
        double ar = fabs(r);
        if (ar > *max_r) {
            *max_r = ar;
        }
    }
}

static void verify_side(em_vs_state *st, const em_vs_ref *ref, int side,
                        int base_is_mpsg, int corrupt, int *pass_out,
                        char *msg, size_t msg_sz)
{
    const int use_alt =
        (side == VS_BASE && base_is_mpsg && st->mpsg_bank == 1u);
    float *p0 = NULL;
    float *p1 = NULL;
    float *p2 = NULL;

    if (st->which == EM_VS_DFT_GPU) {
        p0 = (float *)(side == VS_OURS
                           ? st->o_aux.contents
                           : (use_alt ? st->b_aux_alt.contents
                                      : st->b_aux.contents));
        p1 = (float *)(side == VS_OURS
                           ? st->o_aux2.contents
                           : (use_alt ? st->b_aux2_alt.contents
                                      : st->b_aux2.contents));
    } else if (st->which == EM_VS_POYNTING_HETERO) {
        p0 = (float *)(side == VS_OURS ? st->o_aux.contents
                                       : st->b_aux.contents);
        p1 = (float *)(side == VS_OURS ? st->o_aux2.contents
                                       : st->b_aux2.contents);
    } else {
        p0 = (float *)(side == VS_OURS
                           ? st->o_e.contents
                           : (use_alt ? st->b_e_alt.contents
                                      : st->b_e.contents));
        p1 = (float *)(side == VS_OURS
                           ? st->o_h.contents
                           : (use_alt ? st->b_h_alt.contents
                                      : st->b_h.contents));
        if (st->which == EM_VS_ADE_GPU) {
            p2 = (float *)(side == VS_OURS
                               ? st->o_aux.contents
                               : (use_alt ? st->b_aux_alt.contents
                                          : st->b_aux.contents));
        } else if (st->which == EM_VS_CPML_GPU &&
                   !(side == VS_BASE && base_is_mpsg)) {
            p2 = (float *)(side == VS_OURS ? st->o_aux.contents
                                           : st->b_aux.contents);
        }
    }

    if (corrupt && p0 != NULL && ref->n0 > 0u) {
        p0[0] = NAN;
    }

    // Strict && tolerances per output tensor.
    const double tol_rel =
        (st->which == EM_VS_POYNTING_HETERO) ? 5e-5 : 2e-5;
    const double tol_abs =
        (st->which == EM_VS_POYNTING_HETERO) ? 5e-4 : 2e-5;
    const double tol_rel_flux = 5e-4;
    const double tol_abs_flux = 1e-3;

    size_t nf0 = 0u, nf1 = 0u, nf2 = 0u;
    double e2_0 = 0.0, r2_0 = 0.0, ma0 = 0.0, mr0 = 0.0;
    double e2_1 = 0.0, r2_1 = 0.0, ma1 = 0.0, mr1 = 0.0;
    double e2_2 = 0.0, r2_2 = 0.0, ma2 = 0.0, mr2 = 0.0;

    if (p0 != NULL && ref->out0 != NULL && ref->n0 > 0u) {
        accum_err_slice(p0, ref->out0, ref->n0, &nf0, &e2_0, &r2_0, &ma0, &mr0);
    }
    if (p1 != NULL && ref->out1 != NULL && ref->n1 > 0u) {
        accum_err_slice(p1, ref->out1, ref->n1, &nf1, &e2_1, &r2_1, &ma1, &mr1);
    }
    if (ref->out2 != NULL && ref->n2 > 0u) {
        if (st->which == EM_VS_CPML_GPU && side == VS_BASE && base_is_mpsg) {
            const em_vs_cpml_layout *L = &st->cpml_layout;
            const float *sx = (const float *)(use_alt ? st->b_px1.contents
                                                      : st->b_px0.contents);
            const float *sy = (const float *)(use_alt ? st->b_py1.contents
                                                      : st->b_py0.contents);
            const float *sz = (const float *)(use_alt ? st->b_pz1.contents
                                                      : st->b_pz0.contents);
            accum_err_slice(sx, ref->out2 + L->x_off, 4u * L->x_slab, &nf2,
                            &e2_2, &r2_2, &ma2, &mr2);
            accum_err_slice(sy, ref->out2 + L->y_off, 4u * L->y_slab, &nf2,
                            &e2_2, &r2_2, &ma2, &mr2);
            accum_err_slice(sz, ref->out2 + L->z_off, 4u * L->z_slab, &nf2,
                            &e2_2, &r2_2, &ma2, &mr2);
        } else if (p2 != NULL) {
            accum_err_slice(p2, ref->out2, ref->n2, &nf2, &e2_2, &r2_2, &ma2,
                            &mr2);
        }
    }

    const double rl0 = r2_0 > 0.0 ? sqrt(e2_0 / r2_0) : sqrt(e2_0);
    const double rl1 = r2_1 > 0.0 ? sqrt(e2_1 / r2_1) : sqrt(e2_1);
    const double rl2 = r2_2 > 0.0 ? sqrt(e2_2 / r2_2) : sqrt(e2_2);

    const double t1_rel =
        (st->which == EM_VS_POYNTING_HETERO) ? tol_rel_flux : tol_rel;
    const double t1_abs =
        (st->which == EM_VS_POYNTING_HETERO) ? tol_abs_flux : tol_abs;

    const int ok0 =
        (nf0 == 0u) && (rl0 < tol_rel) && (ma0 < tol_abs + tol_rel * mr0);
    const int ok1 =
        (nf1 == 0u) && (rl1 < t1_rel) && (ma1 < t1_abs + t1_rel * mr1);
    const int ok2 =
        (ref->n2 == 0u) ||
        ((nf2 == 0u) && (rl2 < tol_rel) && (ma2 < tol_abs + tol_rel * mr2));

    const size_t nf = nf0 + nf1 + nf2;
    const double worst_rl = fmax(rl0, fmax(rl1, rl2));
    const double worst_ma = fmax(ma0, fmax(ma1, ma2));
    *pass_out = (ok0 && ok1 && ok2) ? 1 : 0;
    snprintf(msg, msg_sz, "rel_l2=%.3e max_abs=%.3e nf=%zu (r0=%.2e r1=%.2e)",
             worst_rl, worst_ma, nf, rl0, rl1);
}

static void reset_base_state(em_vs_state *st, const float *init_e,
                             const float *init_h, const float *init_aux,
                             const float *init_aux2, size_t f_bytes,
                             size_t aux_bytes, size_t aux2_bytes)
{
    st->mpsg_bank = 0u;
    if (st->which == EM_VS_DFT_GPU) {
        memcpy(st->b_aux.contents, init_aux, aux_bytes);
        memcpy(st->b_aux2.contents, init_aux2, aux2_bytes);
        memset(st->b_aux_alt.contents, 0, aux_bytes);
        memset(st->b_aux2_alt.contents, 0, aux2_bytes);
    } else if (st->which == EM_VS_POYNTING_HETERO) {
        memset(st->b_aux.contents, 0, aux_bytes);
        memset(st->b_aux2.contents, 0, aux2_bytes);
    } else {
        memcpy(st->b_e.contents, init_e, f_bytes);
        memcpy(st->b_h.contents, init_h, f_bytes);
        if (st->b_e_alt != nil) {
            memset(st->b_e_alt.contents, 0, f_bytes);
        }
        if (st->b_h_alt != nil) {
            memset(st->b_h_alt.contents, 0, f_bytes);
        }
        if (st->which == EM_VS_CPML_GPU) {
            memset(st->b_aux.contents, 0, aux_bytes);
            if (st->b_px0 != nil) memset(st->b_px0.contents, 0, st->b_px0.length);
            if (st->b_py0 != nil) memset(st->b_py0.contents, 0, st->b_py0.length);
            if (st->b_pz0 != nil) memset(st->b_pz0.contents, 0, st->b_pz0.length);
            if (st->b_px1 != nil) memset(st->b_px1.contents, 0, st->b_px1.length);
            if (st->b_py1 != nil) memset(st->b_py1.contents, 0, st->b_py1.length);
            if (st->b_pz1 != nil) memset(st->b_pz1.contents, 0, st->b_pz1.length);
        } else if (st->which == EM_VS_ADE_GPU) {
            memcpy(st->b_aux.contents, init_aux, aux_bytes);
            if (st->b_aux_alt != nil) {
                memset(st->b_aux_alt.contents, 0, aux_bytes);
            }
        }
    }
}

static void reset_ours_state(em_vs_state *st, const float *init_e,
                             const float *init_h, const float *init_aux,
                             const float *init_aux2, size_t f_bytes,
                             size_t aux_bytes, size_t aux2_bytes)
{
    if (st->which == EM_VS_DFT_GPU) {
        memcpy(st->o_aux.contents, init_aux, aux_bytes);
        memcpy(st->o_aux2.contents, init_aux2, aux2_bytes);
    } else if (st->which == EM_VS_POYNTING_HETERO) {
        memset(st->o_aux.contents, 0, aux_bytes);
        memset(st->o_aux2.contents, 0, aux2_bytes);
    } else {
        memcpy(st->o_e.contents, init_e, f_bytes);
        memcpy(st->o_h.contents, init_h, f_bytes);
        if (st->which == EM_VS_CPML_GPU) {
            memset(st->o_aux.contents, 0, aux_bytes);
        } else if (st->which == EM_VS_ADE_GPU) {
            memcpy(st->o_aux.contents, init_aux, aux_bytes);
        }
    }
}

static bm_status em_vs_sample(void *state, int side, uint32_t calls,
                              uint64_t *ns)
{
    em_vs_state *st = (em_vs_state *)state;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc =
            (side == VS_OURS)
                ? run_ours_once(st)
                : run_cand_once(st, st->winner, st->winner.useEvent);
        if (rc != BM_OK) {
            return rc;
        }
    }
    uint64_t t1 = bm_cpu_now_ns();
    *ns = t1 - t0;
    return BM_OK;
}

static void em_vs_release(void *state)
{
    if (state == NULL) {
        return;
    }
    em_vs_state *st = (em_vs_state *)state;
    bm_gpu_em_free(st->ctx);
    free(st->base_scratch);
    st->o_e = nil;
    st->o_h = nil;
    st->o_mate = nil;
    st->o_j = nil;
    st->o_aux = nil;
    st->o_aux2 = nil;
    st->o_dft_re_in = nil;
    st->o_dft_im_in = nil;
    st->b_e = nil;
    st->b_h = nil;
    st->b_e_alt = nil;
    st->b_h_alt = nil;
    st->b_mate = nil;
    st->b_j = nil;
    st->b_aux = nil;
    st->b_aux_alt = nil;
    st->b_aux2 = nil;
    st->b_aux2_alt = nil;
    st->b_dft_re_in = nil;
    st->b_dft_im_in = nil;
    st->b_px0 = nil;
    st->b_py0 = nil;
    st->b_pz0 = nil;
    st->b_px1 = nil;
    st->b_py1 = nil;
    st->b_pz1 = nil;
    st->winner = nil;
    free(st);
}

bm_status vs_em_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        snprintf(message, message_size, "vs_em_prepare: null request or pair");
        return BM_ERR_ARG;
    }
    em_vs_case which;
    int expected_dims = 4;
    if (strcmp(request->name, "gpu.em.yee.f32") == 0) {
        which = EM_VS_YEE_GPU;
    } else if (strcmp(request->name, "em.hetero.yee.f32") == 0) {
        which = EM_VS_YEE_HETERO;
    } else if (strcmp(request->name, "gpu.em.cpml.f32") == 0) {
        which = EM_VS_CPML_GPU;
    } else if (strcmp(request->name, "gpu.em.ade.f32") == 0) {
        which = EM_VS_ADE_GPU;
    } else if (strcmp(request->name, "gpu.em.dft.f32") == 0) {
        which = EM_VS_DFT_GPU;
    } else if (strcmp(request->name, "em.hetero.poynting.f32") == 0) {
        which = EM_VS_POYNTING_HETERO;
        expected_dims = 3;
    } else {
        snprintf(message, message_size, "%s: unknown em case", request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != expected_dims) {
        snprintf(message, message_size, "%s: expected %d dimensions, got %d",
                 request->name, expected_dims, request->dim_count);
        return BM_ERR_RANGE;
    }
    uint32_t dims[4] = {1u, 1u, 1u, 1u};
    for (int i = 0; i < expected_dims; i++) {
        if (request->dims[i] == 0u || request->dims[i] > (uint64_t)UINT32_MAX) {
            snprintf(message, message_size,
                     "%s: dimension %d (%llu) out of range", request->name, i,
                     (unsigned long long)request->dims[i]);
            return BM_ERR_RANGE;
        }
        dims[i] = (uint32_t)request->dims[i];
    }

    bm_status rc = open_em_vs_metal(message, message_size);
    if (rc != BM_OK) {
        return rc;
    }

    em_vs_state *st = (em_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory allocating state",
                 request->name);
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->is_hetero =
        (which == EM_VS_YEE_HETERO || which == EM_VS_POYNTING_HETERO) ? 1 : 0;
    memcpy(st->dims, dims, sizeof dims);

    const bm_em_mode mode = st->is_hetero ? BM_EM_HETERO : BM_EM_GPU;
    rc = bm_gpu_em_create((__bridge void *)g_em_vs_dev,
                          (__bridge void *)g_em_vs_queue, mode, &st->ctx,
                          message, message_size);
    if (rc != BM_OK) {
        em_vs_release(st);
        return rc;
    }

    em_vs_ref ref;
    memset(&ref, 0, sizeof ref);
    float *init_e = NULL, *init_h = NULL, *init_aux = NULL, *init_aux2 = NULL;
    size_t f_bytes = 0u, aux_bytes = 0u, aux2_bytes = 0u;
    double ideal_bytes = 0.0, ideal_flops = 0.0;

    @autoreleasepool {
        if (which == EM_VS_YEE_GPU || which == EM_VS_YEE_HETERO) {
            const uint32_t nx = dims[0], ny = dims[1], nz = dims[2],
                           n_steps = dims[3];
            size_t xy = 0u, vol = 0u, est_mem = 0u;
            if (mul_sz_ovf(nx, ny, &xy) || mul_sz_ovf(xy, nz, &vol) ||
                mul_sz_ovf(vol, 3u * sizeof(float), &f_bytes) ||
                mul_sz_ovf(vol, 2u * sizeof(float), &aux_bytes) ||
                mul_sz_ovf(vol, 112u, &est_mem) ||
                est_mem > EM_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape %ux%ux%ux%u exceeds memory budget",
                         request->name, nx, ny, nz, n_steps);
                em_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->fdtd_desc = (bm_em_fdtd_desc){
                nx,
                ny,
                nz,
                n_steps,
                1.0f,
                1.0f,
                1.0f,
                0.45f,
                which == EM_VS_YEE_GPU ? BM_EM_BC_PERIODIC : BM_EM_BC_PEC,
                BM_EM_MAT_ISOTROPIC,
                BM_EM_MAT_UNIFORM,
                BM_EM_SRC_SOFT,
                1.0f,
                0.45f,
                1.0f,
                0.45f};
            rc = bm_em_fdtd_desc_check(&st->fdtd_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: invalid Yee descriptor (%s)", request->name,
                         bm_status_str(rc));
                em_vs_release(st);
                return rc;
            }
            st->o_e = new_shared_buf(f_bytes);
            st->o_h = new_shared_buf(f_bytes);
            st->o_mate = new_shared_buf(aux_bytes);
            st->b_e = new_shared_buf(f_bytes);
            st->b_h = new_shared_buf(f_bytes);
            st->b_e_alt = new_shared_buf(f_bytes);
            st->b_h_alt = new_shared_buf(f_bytes);
            st->b_mate = new_shared_buf(aux_bytes);
            st->base_scratch = (float *)malloc((size_t)EM_VS_GCD_PARTS * 3u *
                                               (size_t)nx * sizeof(float));
            init_e = (float *)malloc(f_bytes);
            init_h = (float *)malloc(f_bytes);
            double *me_d = (double *)malloc(2u * vol * sizeof(double));
            ref.out0 = (double *)malloc(3u * vol * sizeof(double));
            ref.out1 = (double *)malloc(3u * vol * sizeof(double));
            if (!st->o_e || !st->o_h || !st->o_mate || !st->b_e || !st->b_h ||
                !st->b_e_alt || !st->b_h_alt || !st->b_mate ||
                !st->base_scratch || !init_e || !init_h || !me_d || !ref.out0 ||
                !ref.out1) {
                free(me_d);
                free(init_e);
                free(init_h);
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory allocating Yee buffers",
                         request->name);
                em_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *me_f = (float *)st->o_mate.contents;
            dispatch_queue_t q =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            const double inv_nx = 2.0 * EM_VS_PI / (double)nx;
            const double inv_ny = 2.0 * EM_VS_PI / (double)ny;
            const double inv_nz = 2.0 * EM_VS_PI / (double)nz;
            const int pec = (st->fdtd_desc.bc == BM_EM_BC_PEC);
            dispatch_apply(nz, q, ^(size_t zi) {
              uint32_t z = (uint32_t)zi;
              uint64_t rng = 0x512101ull ^ ((uint64_t)z * 0x9e3779b97f4a7c15ull);
              double pz = (double)z * inv_nz;
              for (uint32_t y = 0u; y < ny; y++) {
                  double py = (double)y * inv_ny;
                  size_t row = ((size_t)z * ny + y) * nx;
                  for (uint32_t x = 0u; x < nx; x++) {
                      double px = (double)x * inv_nx;
                      size_t idx = row + x;
                      // Smooth lossless dielectric eps in [1.0, 2.2], Ca=1.0
                      double eps = 1.6 + 0.5 * sin(px) * cos(py) * cos(pz);
                      float ca = 1.0f;
                      float cb = (float)(0.45 / eps);
                      me_f[idx] = ca;
                      me_f[vol + idx] = cb;
                      me_d[idx] = (double)ca;
                      me_d[vol + idx] = (double)cb;
                      float exv = (pec && (y == 0u || z == 0u))
                                      ? 0.0f
                                      : (float)(0.4 * sin(px) * sin(py) * sin(pz) +
                                                (double)rand_f32(&rng, -0.05f, 0.05f));
                      float eyv = (pec && (x == 0u || z == 0u))
                                      ? 0.0f
                                      : (float)(0.35 * cos(px) * sin(py) * sin(pz) +
                                                (double)rand_f32(&rng, -0.05f, 0.05f));
                      float ezv = (pec && (x == 0u || y == 0u))
                                      ? 0.0f
                                      : (float)(-0.3 * sin(px) * cos(py) * sin(pz) +
                                                (double)rand_f32(&rng, -0.05f, 0.05f));
                      float hxv = (float)(0.25 * cos(px) * cos(py) * sin(pz) +
                                          (double)rand_f32(&rng, -0.04f, 0.04f));
                      float hyv = (float)(-0.2 * sin(px) * cos(py) * cos(pz) +
                                          (double)rand_f32(&rng, -0.04f, 0.04f));
                      float hzv = (float)(0.3 * cos(px) * sin(py) * cos(pz) +
                                          (double)rand_f32(&rng, -0.04f, 0.04f));
                      init_e[idx] = exv;
                      init_e[vol + idx] = eyv;
                      init_e[2u * vol + idx] = ezv;
                      init_h[idx] = hxv;
                      init_h[vol + idx] = hyv;
                      init_h[2u * vol + idx] = hzv;
                      ref.out0[idx] = (double)exv;
                      ref.out0[vol + idx] = (double)eyv;
                      ref.out0[2u * vol + idx] = (double)ezv;
                      ref.out1[idx] = (double)hxv;
                      ref.out1[vol + idx] = (double)hyv;
                      ref.out1[2u * vol + idx] = (double)hzv;
                  }
              }
            });
            memcpy(st->b_mate.contents, me_f, aux_bytes);
            ref_yee_f64(&st->fdtd_desc, ref.out0, ref.out1, me_d);
            free(me_d);
            ref.n0 = 3u * vol;
            ref.n1 = 3u * vol;
            ideal_bytes = (double)vol * (double)n_steps * 80.0;
            ideal_flops = (double)vol * (double)n_steps * 48.0;
        } else if (which == EM_VS_CPML_GPU) {
            const uint32_t nx = dims[0], ny = dims[1], nz = dims[2],
                           n_steps = dims[3];
            uint32_t mn = nx < ny ? nx : ny;
            if (nz < mn) mn = nz;
            if (mn < 4u) {
                snprintf(message, message_size,
                         "%s: CPML requires nx, ny, nz >= 4 (got %ux%ux%u)",
                         request->name, nx, ny, nz);
                em_vs_release(st);
                return BM_ERR_RANGE;
            }
            uint32_t pml = mn / 4u;
            if (pml > 10u) pml = 10u;
            float ca = 1.0f, cb = 0.45f;
            bm_em_material_e_coeffs(1.0f, 1e-3f, 0.45f, &ca, &cb);
            st->cpml_desc = (bm_em_cpml_desc){
                {nx, ny, nz, n_steps, 1.0f, 1.0f, 1.0f, 0.45f, BM_EM_BC_CPML,
                 BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM, BM_EM_SRC_SOFT, ca, cb,
                 1.0f, 0.45f},
                pml, pml, pml, 3.0f, 1.0f, 5.0f, 0.8f, 0.8f, 0.8f, 0.05f, 1.0f};
            rc = bm_em_cpml_desc_check(&st->cpml_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: invalid CPML descriptor (%s)", request->name,
                         bm_status_str(rc));
                em_vs_release(st);
                return rc;
            }
            size_t vol = (size_t)nx * ny * nz;
            f_bytes = bm_em_field_bytes(nx, ny, nz);
            aux_bytes = bm_em_cpml_psi_bytes(&st->cpml_desc);
            aux2_bytes = bm_em_cpml_coeffs_bytes(&st->cpml_desc);
            compute_cpml_layout(&st->cpml_desc, &st->cpml_layout);
            size_t est_mem = 0u;
            if (mul_sz_ovf(vol, 160u, &est_mem) ||
                add_sz_ovf(est_mem, aux_bytes * 6u, &est_mem) ||
                est_mem > EM_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape %ux%ux%ux%u exceeds memory budget",
                         request->name, nx, ny, nz, n_steps);
                em_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_e = new_shared_buf(f_bytes);
            st->o_h = new_shared_buf(f_bytes);
            st->o_j = new_shared_buf(f_bytes);
            st->o_aux = new_shared_buf(aux_bytes);
            st->o_aux2 = new_shared_buf(aux2_bytes);
            st->b_e = new_shared_buf(f_bytes);
            st->b_h = new_shared_buf(f_bytes);
            st->b_e_alt = new_shared_buf(f_bytes);
            st->b_h_alt = new_shared_buf(f_bytes);
            st->b_j = new_shared_buf(f_bytes);
            st->b_aux = new_shared_buf(aux_bytes);
            st->b_aux2 = new_shared_buf(aux2_bytes);
            const size_t px_b = 4u * st->cpml_layout.x_slab * sizeof(float);
            const size_t py_b = 4u * st->cpml_layout.y_slab * sizeof(float);
            const size_t pz_b = 4u * st->cpml_layout.z_slab * sizeof(float);
            st->b_px0 = new_shared_buf(px_b);
            st->b_py0 = new_shared_buf(py_b);
            st->b_pz0 = new_shared_buf(pz_b);
            st->b_px1 = new_shared_buf(px_b);
            st->b_py1 = new_shared_buf(py_b);
            st->b_pz1 = new_shared_buf(pz_b);
            init_e = (float *)malloc(f_bytes);
            init_h = (float *)malloc(f_bytes);
            double *j_d = (double *)malloc(3u * vol * sizeof(double));
            double *cf_d = (double *)malloc(aux2_bytes / sizeof(float) * sizeof(double));
            ref.out0 = (double *)malloc(3u * vol * sizeof(double));
            ref.out1 = (double *)malloc(3u * vol * sizeof(double));
            ref.out2 = (double *)calloc(st->cpml_layout.total_floats, sizeof(double));
            if (!st->o_e || !st->o_h || !st->o_j || !st->o_aux || !st->o_aux2 ||
                !st->b_e || !st->b_h || !st->b_e_alt || !st->b_h_alt ||
                !st->b_j || !st->b_aux || !st->b_aux2 || !st->b_px0 ||
                !st->b_py0 || !st->b_pz0 || !st->b_px1 || !st->b_py1 ||
                !st->b_pz1 || !init_e || !init_h || !j_d || !cf_d ||
                !ref.out0 || !ref.out1 || !ref.out2) {
                free(j_d); free(cf_d); free(init_e); free(init_h);
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory allocating CPML buffers",
                         request->name);
                em_vs_release(st);
                return BM_ERR_MEMORY;
            }
            bm_em_cpml_init_coeffs_f32(&st->cpml_desc, (float *)st->o_aux2.contents);
            memcpy(st->b_aux2.contents, st->o_aux2.contents, aux2_bytes);
            const size_t n_cf = aux2_bytes / sizeof(float);
            const float *cf_f = (const float *)st->o_aux2.contents;
            for (size_t i = 0u; i < n_cf; i++) cf_d[i] = (double)cf_f[i];

            float *jf = (float *)st->o_j.contents;
            dispatch_queue_t q =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            const double inv_nx = 2.0 * EM_VS_PI / (double)nx;
            const double inv_ny = 2.0 * EM_VS_PI / (double)ny;
            const double inv_nz = 2.0 * EM_VS_PI / (double)nz;
            dispatch_apply(nz, q, ^(size_t zi) {
              uint32_t z = (uint32_t)zi;
              uint64_t rng = 0x512102ull ^ ((uint64_t)z * 0x9e3779b97f4a7c15ull);
              double pz = (double)z * inv_nz;
              for (uint32_t y = 0u; y < ny; y++) {
                  double py = (double)y * inv_ny;
                  size_t row = ((size_t)z * ny + y) * nx;
                  for (uint32_t x = 0u; x < nx; x++) {
                      double px = (double)x * inv_nx;
                      size_t idx = row + x;
                      float exv = (y == 0u || z == 0u) ? 0.0f : (float)(0.35 * sin(px) * sin(py) * sin(pz));
                      float eyv = (x == 0u || z == 0u) ? 0.0f : (float)(0.30 * cos(px) * sin(py) * sin(pz));
                      float ezv = (x == 0u || y == 0u) ? 0.0f : (float)(-0.25 * sin(px) * cos(py) * sin(pz));
                      float hxv = (float)(0.20 * cos(px) * cos(py) * sin(pz) + (double)rand_f32(&rng, -0.02f, 0.02f));
                      float hyv = (float)(-0.20 * sin(px) * cos(py) * cos(pz) + (double)rand_f32(&rng, -0.02f, 0.02f));
                      float hzv = (float)(0.25 * cos(px) * sin(py) * cos(pz) + (double)rand_f32(&rng, -0.02f, 0.02f));
                      // Small steady-state source keeps fields O(0.1) without subnormals
                      float jxv = (float)(1e-4 * sin(px) * sin(py) * sin(pz));
                      float jyv = (float)(1e-4 * cos(px) * sin(py) * sin(pz));
                      float jzv = (float)(-1e-4 * sin(px) * cos(py) * sin(pz));
                      init_e[idx] = exv; init_e[vol + idx] = eyv; init_e[2u * vol + idx] = ezv;
                      init_h[idx] = hxv; init_h[vol + idx] = hyv; init_h[2u * vol + idx] = hzv;
                      jf[idx] = jxv; jf[vol + idx] = jyv; jf[2u * vol + idx] = jzv;
                      j_d[idx] = (double)jxv; j_d[vol + idx] = (double)jyv; j_d[2u * vol + idx] = (double)jzv;
                      ref.out0[idx] = (double)exv; ref.out0[vol + idx] = (double)eyv; ref.out0[2u * vol + idx] = (double)ezv;
                      ref.out1[idx] = (double)hxv; ref.out1[vol + idx] = (double)hyv; ref.out1[2u * vol + idx] = (double)hzv;
                  }
              }
            });
            memcpy(st->b_j.contents, jf, f_bytes);
            ref_cpml_f64(&st->cpml_desc, ref.out0, ref.out1, j_d, ref.out2, cf_d);
            free(j_d);
            free(cf_d);
            ref.n0 = 3u * vol;
            ref.n1 = 3u * vol;
            ref.n2 = st->cpml_layout.total_floats;
            const double psi_live =
                4.0 * (double)(st->cpml_layout.x_slab + st->cpml_layout.y_slab +
                               st->cpml_layout.z_slab);
            ideal_bytes =
                (double)n_steps * ((double)vol * 84.0 + psi_live * 8.0);
            ideal_flops =
                (double)n_steps * ((double)vol * 51.0 + psi_live * 4.0);
        } else if (which == EM_VS_ADE_GPU) {
            const uint32_t nx = dims[0], ny = dims[1], nz = dims[2],
                           n_steps = dims[3];
            st->ade_desc = (bm_em_ade_desc){
                {nx, ny, nz, n_steps, 1.0f, 1.0f, 1.0f, 0.45f,
                 BM_EM_BC_PERIODIC, BM_EM_MAT_UNIFORM, BM_EM_MAT_UNIFORM,
                 BM_EM_SRC_SOFT, 1.0f, 0.45f, 1.0f, 0.45f},
                1.0f,
                1.5f,
                0.0f,
                2u,
                {{BM_EM_POLE_DRUDE, 0.30f, 0.0f, 0.0f, 0.001f},
                 {BM_EM_POLE_LORENTZ, 0.0f, 0.35f, 0.40f, 0.001f}},
                0u, nx, 0u, ny, 0u, nz};
            rc = bm_em_ade_desc_check(&st->ade_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: invalid ADE descriptor (%s)", request->name,
                         bm_status_str(rc));
                em_vs_release(st);
                return rc;
            }
            size_t vol = (size_t)nx * ny * nz;
            f_bytes = bm_em_field_bytes(nx, ny, nz);
            aux_bytes = bm_em_ade_state_bytes(&st->ade_desc);
            size_t est_mem = 0u;
            if (mul_sz_ovf(vol, 300u, &est_mem) ||
                est_mem > EM_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape %ux%ux%ux%u exceeds memory budget",
                         request->name, nx, ny, nz, n_steps);
                em_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_e = new_shared_buf(f_bytes);
            st->o_h = new_shared_buf(f_bytes);
            st->o_aux = new_shared_buf(aux_bytes);
            st->b_e = new_shared_buf(f_bytes);
            st->b_h = new_shared_buf(f_bytes);
            st->b_e_alt = new_shared_buf(f_bytes);
            st->b_h_alt = new_shared_buf(f_bytes);
            st->b_aux = new_shared_buf(aux_bytes);
            st->b_aux_alt = new_shared_buf(aux_bytes);
            init_e = (float *)malloc(f_bytes);
            init_h = (float *)malloc(f_bytes);
            init_aux = (float *)malloc(aux_bytes);
            ref.out0 = (double *)malloc(3u * vol * sizeof(double));
            ref.out1 = (double *)malloc(3u * vol * sizeof(double));
            ref.out2 = (double *)malloc(9u * vol * sizeof(double));
            if (!st->o_e || !st->o_h || !st->o_aux || !st->b_e || !st->b_h ||
                !st->b_e_alt || !st->b_h_alt || !st->b_aux || !st->b_aux_alt ||
                !init_e || !init_h || !init_aux || !ref.out0 || !ref.out1 ||
                !ref.out2) {
                free(init_e); free(init_h); free(init_aux);
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory allocating ADE buffers",
                         request->name);
                em_vs_release(st);
                return BM_ERR_MEMORY;
            }
            dispatch_queue_t q =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            const double inv_nx = 2.0 * EM_VS_PI / (double)nx;
            const double inv_ny = 2.0 * EM_VS_PI / (double)ny;
            const double inv_nz = 2.0 * EM_VS_PI / (double)nz;
            dispatch_apply(nz, q, ^(size_t zi) {
              uint32_t z = (uint32_t)zi;
              uint64_t rng = 0x512103ull ^ ((uint64_t)z * 0x9e3779b97f4a7c15ull);
              double pz = (double)z * inv_nz;
              for (uint32_t y = 0u; y < ny; y++) {
                  double py = (double)y * inv_ny;
                  size_t row = ((size_t)z * ny + y) * nx;
                  for (uint32_t x = 0u; x < nx; x++) {
                      double px = (double)x * inv_nx;
                      size_t idx = row + x;
                      float exv = (float)(0.40 * sin(px) * cos(py) * sin(pz) + (double)rand_f32(&rng, -0.03f, 0.03f));
                      float eyv = (float)(0.35 * cos(px) * sin(py) * cos(pz) + (double)rand_f32(&rng, -0.03f, 0.03f));
                      float ezv = (float)(-0.30 * sin(px) * sin(py) * cos(pz) + (double)rand_f32(&rng, -0.03f, 0.03f));
                      float hxv = (float)(0.25 * cos(px) * sin(py) * sin(pz) + (double)rand_f32(&rng, -0.03f, 0.03f));
                      float hyv = (float)(-0.20 * sin(px) * cos(py) * sin(pz) + (double)rand_f32(&rng, -0.03f, 0.03f));
                      float hzv = (float)(0.28 * cos(px) * cos(py) * sin(pz) + (double)rand_f32(&rng, -0.03f, 0.03f));
                      init_e[idx] = exv; init_e[vol + idx] = eyv; init_e[2u * vol + idx] = ezv;
                      init_h[idx] = hxv; init_h[vol + idx] = hyv; init_h[2u * vol + idx] = hzv;
                      ref.out0[idx] = (double)exv; ref.out0[vol + idx] = (double)eyv; ref.out0[2u * vol + idx] = (double)ezv;
                      ref.out1[idx] = (double)hxv; ref.out1[vol + idx] = (double)hyv; ref.out1[2u * vol + idx] = (double)hzv;
                      for (uint32_t pl = 0u; pl < 9u; pl++) {
                          float sv = rand_f32(&rng, -0.05f, 0.05f);
                          init_aux[(size_t)pl * vol + idx] = sv;
                          ref.out2[(size_t)pl * vol + idx] = (double)sv;
                      }
                  }
              }
            });
            ref_ade_f64(&st->ade_desc, ref.out0, ref.out1, ref.out2);
            ref.n0 = 3u * vol;
            ref.n1 = 3u * vol;
            ref.n2 = 9u * vol;
            ideal_bytes = (double)vol * (double)n_steps * 144.0;
            ideal_flops = (double)vol * (double)n_steps * 93.0;
        } else if (which == EM_VS_DFT_GPU) {
            const uint32_t W = dims[0], H = dims[1], F = dims[2], S = dims[3];
            st->dft_desc = (bm_em_dft_desc){
                W, H, S, BM_EM_AXIS_Z, 0u, 0u, 0u, W, H, F, 0u, S, 0.05f,
                -0.5f, 0u};
            rc = bm_em_dft_desc_check(&st->dft_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: invalid DFT descriptor (%s)", request->name,
                         bm_status_str(rc));
                em_vs_release(st);
                return rc;
            }
            const size_t pix = (size_t)W * H;
            const size_t n_vol = pix * S;
            f_bytes = bm_em_field_bytes(W, H, S);
            aux_bytes = bm_em_dft_bytes(&st->dft_desc);
            aux2_bytes = aux_bytes;
            const size_t fr_bytes = (size_t)F * sizeof(float);
            size_t est_mem = 0u;
            if (mul_sz_ovf(f_bytes, 4u, &est_mem) ||
                add_sz_ovf(est_mem, aux_bytes * 10u, &est_mem) ||
                est_mem > EM_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape %ux%ux%ux%u exceeds memory budget",
                         request->name, W, H, F, S);
                em_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_e = new_shared_buf(f_bytes);
            st->o_h = new_shared_buf(f_bytes);
            st->o_mate = new_shared_buf(fr_bytes);
            st->o_aux = new_shared_buf(aux_bytes);
            st->o_aux2 = new_shared_buf(aux2_bytes);
            st->b_e = new_shared_buf(f_bytes);
            st->b_h = new_shared_buf(f_bytes);
            st->b_mate = new_shared_buf(fr_bytes);
            st->b_aux = new_shared_buf(aux_bytes);
            st->b_aux2 = new_shared_buf(aux2_bytes);
            st->b_aux_alt = new_shared_buf(aux_bytes);
            st->b_aux2_alt = new_shared_buf(aux2_bytes);
            st->base_scratch = (float *)malloc(4u * (size_t)F * S * sizeof(float));
            init_aux = (float *)malloc(aux_bytes);
            init_aux2 = (float *)malloc(aux2_bytes);
            const size_t n_dft = 6u * (size_t)F * pix;
            ref.out0 = (double *)malloc(n_dft * sizeof(double));
            ref.out1 = (double *)malloc(n_dft * sizeof(double));
            if (!st->o_e || !st->o_h || !st->o_mate || !st->o_aux ||
                !st->o_aux2 || !st->b_e || !st->b_h || !st->b_mate ||
                !st->b_aux || !st->b_aux2 || !st->b_aux_alt ||
                !st->b_aux2_alt || !st->base_scratch || !init_aux ||
                !init_aux2 || !ref.out0 || !ref.out1) {
                free(init_aux); free(init_aux2);
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory allocating DFT buffers",
                         request->name);
                em_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *fr_f = (float *)st->o_mate.contents;
            for (uint32_t f = 0u; f < F; f++) {
                fr_f[f] = 0.02f + 0.18f * (float)f / (float)(F > 1u ? F - 1u : 1u);
            }
            memcpy(st->b_mate.contents, fr_f, fr_bytes);
            float *ef = (float *)st->o_e.contents;
            float *hf = (float *)st->o_h.contents;
            dispatch_queue_t q =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(S, q, ^(size_t si) {
              uint64_t rng = 0x512104ull ^ ((uint64_t)si * 0x9e3779b97f4a7c15ull);
              for (uint32_t c = 0u; c < 3u; c++) {
                  float *er = ef + (size_t)c * n_vol + si * pix;
                  float *hr = hf + (size_t)c * n_vol + si * pix;
                  for (size_t p = 0u; p < pix; p++) {
                      er[p] = rand_f32(&rng, -1.0f, 1.0f);
                      hr[p] = rand_f32(&rng, -1.0f, 1.0f);
                  }
              }
            });
            dispatch_apply(F, q, ^(size_t fi) {
              uint64_t rng = 0x512105ull ^ ((uint64_t)fi * 0x9e3779b97f4a7c15ull);
              for (uint32_t c = 0u; c < 6u; c++) {
                  size_t base = ((size_t)c * F + fi) * pix;
                  for (size_t p = 0u; p < pix; p++) {
                      init_aux[base + p] = rand_f32(&rng, -0.5f, 0.5f);
                      init_aux2[base + p] = rand_f32(&rng, -0.5f, 0.5f);
                  }
              }
            });
            memcpy(st->b_e.contents, ef, f_bytes);
            memcpy(st->b_h.contents, hf, f_bytes);
            rc = ref_dft_f64(&st->dft_desc, ef, hf, fr_f, init_aux, init_aux2,
                             ref.out0, ref.out1);
            if (rc != BM_OK) {
                free(init_aux); free(init_aux2);
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory in pure-double DFT ref",
                         request->name);
                em_vs_release(st);
                return rc;
            }
            ref.n0 = n_dft;
            ref.n1 = n_dft;
            ideal_bytes =
                (double)(6u * (size_t)S * pix + 24u * (size_t)F * pix + F) * 4.0;
            ideal_flops = 24.0 * (double)F * (double)S * (double)pix;
        } else {
            // EM_VS_POYNTING_HETERO
            const uint32_t W = dims[0], H = dims[1], F = dims[2];
            st->poy_desc = (bm_em_poynting_desc){W, H, F, BM_EM_AXIS_Z, 1.0f,
                                                 0.25f};
            rc = bm_em_poynting_desc_check(&st->poy_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: invalid Poynting descriptor (%s)", request->name,
                         bm_status_str(rc));
                em_vs_release(st);
                return rc;
            }
            const size_t pix = (size_t)W * H;
            const size_t fp = (size_t)F * pix;
            const size_t dft_b = 6u * fp * sizeof(float);
            aux_bytes = bm_em_poynting_vec_bytes(&st->poy_desc);
            aux2_bytes = (size_t)F * sizeof(float);
            size_t est_mem = 0u;
            if (mul_sz_ovf(dft_b, 4u, &est_mem) ||
                add_sz_ovf(est_mem, aux_bytes * 5u, &est_mem) ||
                est_mem > EM_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape %ux%ux%u exceeds memory budget",
                         request->name, W, H, F);
                em_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_dft_re_in = new_shared_buf(dft_b);
            st->o_dft_im_in = new_shared_buf(dft_b);
            st->o_aux = new_shared_buf(aux_bytes);
            st->o_aux2 = new_shared_buf(aux2_bytes);
            st->b_dft_re_in = new_shared_buf(dft_b);
            st->b_dft_im_in = new_shared_buf(dft_b);
            st->b_aux = new_shared_buf(aux_bytes);
            st->b_aux2 = new_shared_buf(aux2_bytes);
            st->base_scratch = (float *)malloc((size_t)EM_VS_GCD_PARTS * 2u *
                                               pix * sizeof(float));
            ref.out0 = (double *)malloc(3u * fp * sizeof(double));
            ref.out1 = (double *)malloc((size_t)F * sizeof(double));
            if (!st->o_dft_re_in || !st->o_dft_im_in || !st->o_aux ||
                !st->o_aux2 || !st->b_dft_re_in || !st->b_dft_im_in ||
                !st->b_aux || !st->b_aux2 || !st->base_scratch || !ref.out0 ||
                !ref.out1) {
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory allocating Poynting buffers",
                         request->name);
                em_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *dre = (float *)st->o_dft_re_in.contents;
            float *dim = (float *)st->o_dft_im_in.contents;
            dispatch_queue_t q =
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(F, q, ^(size_t fi) {
              uint64_t rng = 0x512106ull ^ ((uint64_t)fi * 0x9e3779b97f4a7c15ull);
              // Give positive net Z power flux (Ex*Hy > Ey*Hx) so flux != 0
              for (size_t p = 0u; p < pix; p++) {
                  size_t fo = fi * pix + p;
                  float ax = rand_f32(&rng, 0.2f, 1.2f);
                  float ay = rand_f32(&rng, -0.6f, 0.6f);
                  float az = rand_f32(&rng, -0.5f, 0.5f);
                  dre[0u * fp + fo] = ax;
                  dim[0u * fp + fo] = rand_f32(&rng, -0.4f, 0.4f);
                  dre[1u * fp + fo] = ay;
                  dim[1u * fp + fo] = rand_f32(&rng, -0.4f, 0.4f);
                  dre[2u * fp + fo] = az;
                  dim[2u * fp + fo] = rand_f32(&rng, -0.4f, 0.4f);
                  dre[3u * fp + fo] = rand_f32(&rng, -0.5f, 0.5f);
                  dim[3u * fp + fo] = rand_f32(&rng, -0.4f, 0.4f);
                  dre[4u * fp + fo] = ax * 0.8f + rand_f32(&rng, -0.2f, 0.2f);
                  dim[4u * fp + fo] = rand_f32(&rng, -0.4f, 0.4f);
                  dre[5u * fp + fo] = rand_f32(&rng, -0.5f, 0.5f);
                  dim[5u * fp + fo] = rand_f32(&rng, -0.4f, 0.4f);
              }
            });
            memcpy(st->b_dft_re_in.contents, dre, dft_b);
            memcpy(st->b_dft_im_in.contents, dim, dft_b);
            ref_poynting_f64(&st->poy_desc, dre, dim, ref.out0, ref.out1);
            ref.n0 = 3u * fp;
            ref.n1 = F;
            ideal_bytes = (double)(15u * fp + F) * 4.0;
            ideal_flops = 25.0 * (double)fp;
        }

        // Assemble candidate baselines
        NSMutableArray<BMVsEmCand *> *cands = [NSMutableArray new];
        if (which == EM_VS_YEE_GPU || which == EM_VS_YEE_HETERO) {
            BMVsEmCand *cv = [BMVsEmCand new];
            cv.name = @"vdsp.gcd10";
            cv.kind = EM_CAND_VDSP_GCD10;
            [cands addObject:cv];
            BMVsEmCand *c10 = [BMVsEmCand new];
            c10.name = @"gcd.10c";
            c10.kind = EM_CAND_GCD_10C;
            [cands addObject:c10];
            build_yee_mpsg_cands(st, cands);
        } else if (which == EM_VS_CPML_GPU) {
            BMVsEmCand *c10 = [BMVsEmCand new];
            c10.name = @"gcd.10c";
            c10.kind = EM_CAND_GCD_10C;
            [cands addObject:c10];
            BMVsEmCand *c1 = [BMVsEmCand new];
            c1.name = @"cpu.1t";
            c1.kind = EM_CAND_CPU_1T;
            [cands addObject:c1];
            build_cpml_mpsg_cands(st, cands);
        } else if (which == EM_VS_ADE_GPU) {
            BMVsEmCand *c10 = [BMVsEmCand new];
            c10.name = @"gcd.10c";
            c10.kind = EM_CAND_GCD_10C;
            [cands addObject:c10];
            BMVsEmCand *c1 = [BMVsEmCand new];
            c1.name = @"cpu.1t";
            c1.kind = EM_CAND_CPU_1T;
            [cands addObject:c1];
            build_ade_mpsg_cands(st, cands);
        } else if (which == EM_VS_DFT_GPU) {
            BMVsEmCand *cb = [BMVsEmCand new];
            cb.name = @"cblas.sgemm";
            cb.kind = EM_CAND_CBLAS;
            [cands addObject:cb];
            BMVsEmCand *cv = [BMVsEmCand new];
            cv.name = @"vdsp.gcd10";
            cv.kind = EM_CAND_VDSP_GCD10;
            [cands addObject:cv];
            build_dft_mpsg_cands(st, cands);
        } else {
            BMVsEmCand *cv = [BMVsEmCand new];
            cv.name = @"vdsp.gcd10";
            cv.kind = EM_CAND_VDSP_GCD10;
            [cands addObject:cv];
            BMVsEmCand *c10 = [BMVsEmCand new];
            c10.name = @"gcd.10c";
            c10.kind = EM_CAND_GCD_10C;
            [cands addObject:c10];
            build_poynting_mpsg_cands(st, cands);
        }

        // Verify and trial every candidate baseline
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32] = {0};
        int trial_cnt = 0;

        BMVsEmCand *winner = nil;
        NSString *chosen_name = nil;
        int chosen_idx = -1;
        double best_shown = INFINITY, best_wall = INFINITY;

        for (BMVsEmCand *cand in cands) {
            reset_base_state(st, init_e, init_h, init_aux, init_aux2, f_bytes,
                             aux_bytes, aux2_bytes);
            if (run_cand_once(st, cand, 0) != BM_OK) {
                continue;
            }
            int pass = 0;
            char tmp_chk[160] = {0};
            verify_side(st, &ref, VS_BASE, cand.kind == EM_CAND_MPSGRAPH, 0,
                        &pass, tmp_chk, sizeof tmp_chk);
            if (!pass) {
                continue;
            }
            double wns = 0.0;
            if (trial_cand(st, cand, 0, &wns) != BM_OK) {
                continue;
            }
            double sh = shown_4g(wns);
            int idx = trial_cnt;
            if (trial_cnt < 31) {
                [trial_names addObject:cand.name];
                trial_walls[trial_cnt] = wns;
                trial_cnt++;
            } else {
                idx = -1;
            }
            if (sh < best_shown || (sh == best_shown && wns < best_wall)) {
                best_shown = sh;
                best_wall = wns;
                winner = cand;
                chosen_name = cand.name;
                chosen_idx = idx;
            }
        }

        if (winner == nil) {
            free(init_e); free(init_h); free(init_aux); free(init_aux2);
            ref_free(&ref);
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification",
                     request->name);
            em_vs_release(st);
            return BM_ERR_METAL;
        }

        // Trial symmetric MTLSharedEvent spin-wait on winning MPSGraph baseline
        if (winner.kind == EM_CAND_MPSGRAPH) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, &ev_wall) == BM_OK) {
                NSString *ev_nm =
                    [NSString stringWithFormat:@"%@.ev", winner.name];
                double ev_sh = shown_4g(ev_wall);
                int ev_idx = trial_cnt;
                if (trial_cnt < 32) {
                    [trial_names addObject:ev_nm];
                    trial_walls[trial_cnt] = ev_wall;
                    trial_cnt++;
                } else {
                    ev_idx = -1;
                }
                if (ev_sh < best_shown ||
                    (ev_sh == best_shown && ev_wall < best_wall)) {
                    winner.useEvent = 1;
                    chosen_name = ev_nm;
                    chosen_idx = ev_idx;
                    best_shown = ev_sh;
                    best_wall = ev_wall;
                }
            }
        }
        st->winner = winner;

        // Warm up our engine (calibrates adaptive split on HETERO)
        reset_ours_state(st, init_e, init_h, init_aux, init_aux2, f_bytes,
                         aux_bytes, aux2_bytes);
        for (int w = 0; w < (st->is_hetero ? 6 : 2); w++) {
            rc = run_ours_once(st);
            if (rc != BM_OK) {
                free(init_e); free(init_h); free(init_aux); free(init_aux2);
                ref_free(&ref);
                snprintf(message, message_size, "%s: ours warmup failed (%s)",
                         request->name, bm_status_str(rc));
                em_vs_release(st);
                return rc;
            }
        }

        // Clean final verification run on BOTH sides + --corrupt injection
        reset_ours_state(st, init_e, init_h, init_aux, init_aux2, f_bytes,
                         aux_bytes, aux2_bytes);
        reset_base_state(st, init_e, init_h, init_aux, init_aux2, f_bytes,
                         aux_bytes, aux2_bytes);

        rc = run_ours_once(st);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent);
        }
        if (rc != BM_OK) {
            free(init_e); free(init_h); free(init_aux); free(init_aux2);
            ref_free(&ref);
            snprintf(message, message_size, "%s: final check run failed (%s)",
                     request->name, bm_status_str(rc));
            em_vs_release(st);
            return rc;
        }

        verify_side(st, &ref, VS_OURS, 0, request->corrupt == VS_OURS,
                    &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);
        verify_side(st, &ref, VS_BASE, st->winner.kind == EM_CAND_MPSGRAPH,
                    request->corrupt == VS_BASE, &pair->check_pass[VS_BASE],
                    pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Restore pristine initial state before timed sampling
        reset_ours_state(st, init_e, init_h, init_aux, init_aux2, f_bytes,
                         aux_bytes, aux2_bytes);
        reset_base_state(st, init_e, init_h, init_aux, init_aux2, f_bytes,
                         aux_bytes, aux2_bytes);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);

        // Format trials string (winner first, then ascending wall ns)
        pair->trials[0] = '\0';
        int order[32];
        uint8_t used[32] = {0};
        int oc = 0;
        if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
            order[oc++] = chosen_idx;
            used[chosen_idx] = 1u;
        }
        int rem[32], rc_cnt = 0;
        for (int i = 0; i < trial_cnt; i++) {
            if (!used[i]) rem[rc_cnt++] = i;
        }
        for (int a = 0; a < rc_cnt; a++) {
            for (int b = a + 1; b < rc_cnt; b++) {
                if (trial_walls[rem[b]] < trial_walls[rem[a]]) {
                    int t = rem[a]; rem[a] = rem[b]; rem[b] = t;
                }
            }
        }
        for (int k = 0; k < rc_cnt; k++) {
            order[oc++] = rem[k];
        }
        size_t pos = 0u;
        for (int k = 0; k < oc; k++) {
            int idx = order[k];
            char entry[96];
            int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                pos == 0u ? "" : " ",
                                trial_names[(NSUInteger)idx].UTF8String,
                                trial_walls[idx]);
            if (elen > 0 && pos + (size_t)elen < sizeof pair->trials) {
                memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                pos += (size_t)elen;
            }
        }

        pair->state = st;
        pair->sample = em_vs_sample;
        pair->release = em_vs_release;
    }

    free(init_e);
    free(init_h);
    free(init_aux);
    free(init_aux2);
    ref_free(&ref);
    return BM_OK;
}
