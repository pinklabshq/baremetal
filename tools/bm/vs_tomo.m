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

#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/tomo.h>

#define TOMO_VS_TRIAL_SAMPLES 5
#define TOMO_VS_TRIAL_WARM_NS 10000000ull
#define TOMO_VS_SPIN_TIMEOUT_NS 60000000000ull
#define TOMO_VS_GCD_PARTS 10u
#define TOMO_VS_MAX_MEM_BYTES ((size_t)6u << 30)
#define TOMO_VS_PI 3.14159265358979323846264338327950288

typedef enum tomo_vs_case {
    TOMO_VS_RADON2D_GPU = 0,
    TOMO_VS_FBP2D_GPU = 1,
    TOMO_VS_SIRT2D_GPU = 2,
    TOMO_VS_FDK3D_GPU = 3,
    TOMO_VS_FDK3D_HETERO = 4,
    TOMO_VS_TV3D_GPU = 5,
} tomo_vs_case;

typedef enum tomo_cand_kind {
    TOMO_CAND_VDSP_GCD10 = 0,
    TOMO_CAND_GCD10 = 1,
    TOMO_CAND_CPU_1T = 2,
    TOMO_CAND_MPSGRAPH = 3,
} tomo_cand_kind;

static id<MTLDevice> g_tomo_vs_dev;
static id<MTLCommandQueue> g_tomo_vs_queue;
static id<MTLSharedEvent> g_tomo_vs_ev;
static uint64_t g_tomo_vs_sig;

static bm_status open_tomo_vs_metal(char *message, size_t message_size)
{
    if (g_tomo_vs_dev != nil) {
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
    g_tomo_vs_dev = dev;
    g_tomo_vs_queue = q;
    g_tomo_vs_ev = ev;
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

static inline int clamp_floor_i32(float x, int lo, int hi)
{
    float f = floorf(x);
    if (f <= (float)lo) {
        return lo;
    }
    if (f >= (float)hi) {
        return hi;
    }
    return (int)f;
}

static inline int clamp_ceil_i32(float x, int lo, int hi)
{
    float f = ceilf(x);
    if (f <= (float)lo) {
        return lo;
    }
    if (f >= (float)hi) {
        return hi;
    }
    return (int)f;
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
    return [g_tomo_vs_dev newBufferWithLength:bytes > 0u ? bytes : 64u
                                      options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> new_priv_buf(size_t bytes)
{
    return [g_tomo_vs_dev newBufferWithLength:bytes > 0u ? bytes : 64u
                                      options:MTLResourceStorageModePrivate];
}

static bm_status wait_cb_vs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_tomo_vs_sig;
        [cb encodeSignalEvent:g_tomo_vs_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_tomo_vs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > TOMO_VS_SPIN_TIMEOUT_NS) {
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

static uint32_t det_len_for_2d(uint32_t H, uint32_t W)
{
    uint32_t d = (uint32_t)ceil(hypot((double)H, (double)W)) + 4u;
    return (d + 3u) & ~3u;
}

static uint32_t det_len_for_3d(uint32_t n)
{
    uint32_t d = n + (n >> 2u);
    if (d < 8u) {
        d = 8u;
    }
    return (d + 3u) & ~3u;
}

static uint32_t choose_chunk_divisor(uint32_t total, size_t elem_bytes_per_item,
                                     size_t cap_bytes)
{
    uint32_t max_c = 1u;
    if (elem_bytes_per_item > 0u && cap_bytes >= elem_bytes_per_item) {
        size_t q = cap_bytes / elem_bytes_per_item;
        max_c = q > (size_t)total ? total : (uint32_t)q;
    }
    for (uint32_t c = max_c; c >= 1u; c--) {
        if ((total % c) == 0u) {
            return c;
        }
    }
    return 1u;
}

static double ramp_weight_f64(bm_tomo_filter filter, uint32_t k, uint32_t n_fft,
                              double eff_pitch, double cutoff)
{
    if (filter == BM_TOMO_FILTER_NONE) {
        return 1.0;
    }
    if (k == 0u) {
        return 0.0;
    }
    double u = (2.0 * (double)k) / (double)n_fft;
    if (u > cutoff) {
        return 0.0;
    }
    double ramp = (double)k / ((double)n_fft * eff_pitch);
    double v = u / cutoff;
    double w = 1.0;
    if (filter == BM_TOMO_FILTER_SHEPP_LOGAN) {
        double x = 0.5 * TOMO_VS_PI * v;
        w = x > 1e-12 ? (sin(x) / x) : 1.0;
    } else if (filter == BM_TOMO_FILTER_COSINE) {
        w = cos(0.5 * TOMO_VS_PI * v);
    } else if (filter == BM_TOMO_FILTER_HAMMING) {
        w = 0.54 + 0.46 * cos(TOMO_VS_PI * v);
    } else if (filter == BM_TOMO_FILTER_HANN) {
        w = 0.5 * (1.0 + cos(TOMO_VS_PI * v));
    }
    return ramp * w;
}

// ---------------------------------------------------------------------------
// Deterministic Synthetic CT Phantoms (Well-Conditioned, Non-Trivial)
// ---------------------------------------------------------------------------

static void fill_phantom_2d(float *img, uint32_t H, uint32_t W, uint64_t *rng)
{
    const double cx = 0.5 * (double)(W - 1u);
    const double cy = 0.5 * (double)(H - 1u);
    const double rx = 0.5 * (double)W;
    const double ry = 0.5 * (double)H;
    for (uint32_t y = 0u; y < H; y++) {
        double yn = ((double)y - cy) / ry;
        for (uint32_t x = 0u; x < W; x++) {
            double xn = ((double)x - cx) / rx;
            double v = 0.0;
            double r0 = (xn / 0.69) * (xn / 0.69) + (yn / 0.92) * (yn / 0.92);
            if (r0 <= 1.0) {
                v += 1.0;
            }
            double r1 =
                (xn / 0.6624) * (xn / 0.6624) +
                ((yn + 0.0184) / 0.874) * ((yn + 0.0184) / 0.874);
            if (r1 <= 1.0) {
                v -= 0.75;
            }
            double r2 = ((xn - 0.22) / 0.16) * ((xn - 0.22) / 0.16) +
                        ((yn - 0.10) / 0.31) * ((yn - 0.10) / 0.31);
            if (r2 <= 1.0) {
                v += 0.45;
            }
            double r3 = ((xn + 0.20) / 0.18) * ((xn + 0.20) / 0.18) +
                        ((yn + 0.25) / 0.22) * ((yn + 0.25) / 0.22);
            if (r3 <= 1.0) {
                v += 0.35;
            }
            v += 0.08 * exp(-3.5 * (xn * xn + yn * yn));
            v += (double)rand_f32(rng, 0.0f, 0.04f);
            img[(size_t)y * W + x] = (float)v;
        }
    }
}

// Analytical Radon transform of a smooth 3-ellipse phantom for FBP/SIRT input.
static void fill_sino_2d(float *sino, const float *theta, uint32_t n_angles,
                         uint32_t n_det, uint32_t H, uint32_t W, uint64_t *rng)
{
    typedef struct el_spec {
        double a, b, x0, y0, val;
    } el_spec;
    const double R = 0.42 * (double)(H < W ? H : W);
    const el_spec els[4] = {
        {0.72 * R, 0.88 * R, 0.0, 0.0, 1.0},
        {0.64 * R, 0.80 * R, 0.0, 0.02 * R, -0.70},
        {0.22 * R, 0.32 * R, 0.24 * R, -0.10 * R, 0.55},
        {0.18 * R, 0.18 * R, -0.22 * R, 0.18 * R, 0.40},
    };
    const double cd = 0.5 * (double)(n_det - 1u);
    for (uint32_t a = 0u; a < n_angles; a++) {
        double c = cos((double)theta[a]);
        double sn = sin((double)theta[a]);
        float *row = sino + (size_t)a * n_det;
        for (uint32_t u = 0u; u < n_det; u++) {
            double t = (double)u - cd;
            double acc = 0.0;
            for (int e = 0; e < 4; e++) {
                double ts = t - (els[e].x0 * c + els[e].y0 * sn);
                double a2 = els[e].a * els[e].a * c * c +
                            els[e].b * els[e].b * sn * sn;
                if (ts * ts < a2) {
                    acc += els[e].val * (2.0 * els[e].a * els[e].b / a2) *
                           sqrt(a2 - ts * ts);
                }
            }
            acc += (double)rand_f32(rng, 0.0f, 0.02f);
            row[u] = (float)acc;
        }
    }
}

// Smooth cone-beam projections of a 3-sphere phantom for FDK3D input.
static void fill_fdk_proj(float *proj, const float *theta,
                          const bm_tomo_fdk3d_desc *d)
{
    const double R = 0.34 * (double)(d->nx < d->ny ? d->nx : d->ny);
    const double cu = 0.5 * (double)(d->det_u - 1u) + (double)d->det_u_offset;
    const double cv = 0.5 * (double)(d->det_v - 1u) + (double)d->det_v_offset;
    const double sid = (double)d->sid;
    const double sdd = (double)d->sdd;
    const double r0 = R;
    const double r1 = 0.40 * R;
    const double c1x = 0.25 * R, c1y = -0.15 * R, c1z = 0.18 * R;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(d->n_angles, q, ^(size_t ai) {
      uint32_t a = (uint32_t)ai;
      double cb = cos((double)theta[a]);
      double sb = sin((double)theta[a]);
      double sx = sid * cb;
      double sy = sid * sb;
      float *pa = proj + (size_t)a * (size_t)d->det_v * (size_t)d->det_u;
      for (uint32_t iv = 0u; iv < d->det_v; iv++) {
          double vp = ((double)iv - cv) * (double)d->det_v_pitch;
          float *row = pa + (size_t)iv * (size_t)d->det_u;
          for (uint32_t iu = 0u; iu < d->det_u; iu++) {
              double up = ((double)iu - cu) * (double)d->det_u_pitch;
              double rx = -sdd * cb - up * sb;
              double ry = -sdd * sb + up * cb;
              double rz = vp;
              double inv_len = 1.0 / sqrt(rx * rx + ry * ry + rz * rz);
              rx *= inv_len;
              ry *= inv_len;
              rz *= inv_len;
              double val = 0.0;
              double b0 = sx * rx + sy * ry;
              double disc0 = b0 * b0 - (sx * sx + sy * sy - r0 * r0);
              if (disc0 > 0.0) {
                  val += 2.0 * sqrt(disc0);
              }
              double ox = sx - c1x, oy = sy - c1y, oz = -c1z;
              double b1 = ox * rx + oy * ry + oz * rz;
              double disc1 = b1 * b1 - (ox * ox + oy * oy + oz * oz - r1 * r1);
              if (disc1 > 0.0) {
                  val += 1.2 * sqrt(disc1);
              }
              row[iu] = (float)val;
          }
      }
    });
}

static void fill_tv_vol(float *vol, uint32_t nz, uint32_t ny, uint32_t nx,
                        uint64_t seed)
{
    const double cx = 0.5 * (double)(nx - 1u);
    const double cy = 0.5 * (double)(ny - 1u);
    const double cz = 0.5 * (double)(nz - 1u);
    const double inv_r = 2.0 / (double)(nx > ny ? nx : ny);
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(nz, q, ^(size_t zi) {
      uint32_t z = (uint32_t)zi;
      uint64_t rng = seed ^ ((uint64_t)z * 0x9e3779b97f4a7c15ull);
      double dz = ((double)z - cz) * inv_r;
      float *plane = vol + (size_t)z * (size_t)ny * (size_t)nx;
      for (uint32_t y = 0u; y < ny; y++) {
          double dy = ((double)y - cy) * inv_r;
          float *row = plane + (size_t)y * (size_t)nx;
          for (uint32_t x = 0u; x < nx; x++) {
              double dx = ((double)x - cx) * inv_r;
              double r2 = dx * dx + dy * dy + dz * dz;
              double clean = r2 < 0.36 ? 1.0 : (r2 < 0.72 ? 0.35 : 0.05);
              if (dx > 0.1 && dx < 0.4 && dy > -0.2 && dy < 0.25) {
                  clean += 0.45;
              }
              row[x] = (float)(clean + (double)rand_f32(&rng, -0.18f, 0.18f));
          }
      }
    });
}

// ---------------------------------------------------------------------------
// Independent Pure-Double FFT & Reference Solvers (10-Core GCD, Outside Timing)
// ---------------------------------------------------------------------------

static void fft_c128_inplace(double *re, double *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; (j & bit) != 0u; bit >>= 1u) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            double tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            double ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
    }
    const double sgn = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        double ang = sgn * 2.0 * TOMO_VS_PI / (double)len;
        double wlr = cos(ang), wli = sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                uint32_t u = i + j, v = u + half;
                double vr = re[v] * wr - im[v] * wi;
                double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
    if (inv) {
        double scale = 1.0 / (double)n;
        for (uint32_t i = 0u; i < n; i++) {
            re[i] *= scale;
            im[i] *= scale;
        }
    }
}

static double ref_radon_ray_f64(const double *im, uint32_t W, uint32_t H,
                                double cx, double cy, double c, double sn,
                                double t, double ds_p, double ds, int ones_only)
{
    double px0 = cx + t * c;
    double py0 = cy + t * sn;
    double dx = -sn;
    double dy = c;
    double lo = -1e30, hi = 1e30;
    if (fabs(dx) > 1e-12) {
        double t0 = (-1.0 - px0) / dx, t1 = ((double)W - px0) / dx;
        if (t0 > t1) {
            double tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        if (t0 > lo) {
            lo = t0;
        }
        if (t1 < hi) {
            hi = t1;
        }
    } else if (px0 <= -1.0 || px0 >= (double)W) {
        return 0.0;
    }
    if (fabs(dy) > 1e-12) {
        double t0 = (-1.0 - py0) / dy, t1 = ((double)H - py0) / dy;
        if (t0 > t1) {
            double tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        if (t0 > lo) {
            lo = t0;
        }
        if (t1 < hi) {
            hi = t1;
        }
    } else if (py0 <= -1.0 || py0 >= (double)H) {
        return 0.0;
    }
    if (lo > hi) {
        return 0.0;
    }
    int k_lo = (int)floor(lo / ds_p) - 1;
    int k_hi = (int)ceil(hi / ds_p) + 1;
    double acc = 0.0;
    for (int k = k_lo; k <= k_hi; k++) {
        double s = (double)k * ds_p;
        double px = px0 + s * dx;
        double py = py0 + s * dy;
        if (px > -1.0 && px < (double)W && py > -1.0 && py < (double)H) {
            int x0 = (int)floor(px);
            int y0 = (int)floor(py);
            double fx = px - (double)x0;
            double fy = py - (double)y0;
            int x1 = x0 + 1, y1 = y0 + 1;
            int x0_ok = (x0 >= 0 && x0 < (int)W);
            int x1_ok = (x1 >= 0 && x1 < (int)W);
            int y0_ok = (y0 >= 0 && y0 < (int)H);
            int y1_ok = (y1 >= 0 && y1 < (int)H);
            if (ones_only) {
                double wx = (x0_ok ? (1.0 - fx) : 0.0) + (x1_ok ? fx : 0.0);
                double wy = (y0_ok ? (1.0 - fy) : 0.0) + (y1_ok ? fy : 0.0);
                acc += wx * wy;
            } else {
                double v0 = 0.0, v1 = 0.0;
                if (y0_ok) {
                    const double *r0 = im + (size_t)y0 * W;
                    double p00 = x0_ok ? r0[x0] : 0.0;
                    double p10 = x1_ok ? r0[x1] : 0.0;
                    v0 = (1.0 - fx) * p00 + fx * p10;
                }
                if (y1_ok) {
                    const double *r1 = im + (size_t)y1 * W;
                    double p01 = x0_ok ? r1[x0] : 0.0;
                    double p11 = x1_ok ? r1[x1] : 0.0;
                    v1 = (1.0 - fx) * p01 + fx * p11;
                }
                acc += (1.0 - fy) * v0 + fy * v1;
            }
        }
    }
    return ds * acc;
}

static void ref_scatter_bp_f64(const bm_tomo_radon2d_desc *d,
                               const double *sino, const float *theta,
                               double *img_out, double *part_bufs,
                               int ones_only)
{
    const size_t hw = (size_t)d->height * (size_t)d->width;
    const double cx = 0.5 * (double)(d->width - 1u);
    const double cy = 0.5 * (double)(d->height - 1u);
    const double cd = 0.5 * (double)(d->n_det - 1u) + (double)d->det_offset;
    const double pitch_p = (double)d->det_pitch / (double)d->pix_size;
    const double ds_p = (double)d->ds / (double)d->pix_size;
    const double ds = (double)d->ds;
    const uint32_t parts = TOMO_VS_GCD_PARTS;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(parts, q, ^(size_t tid) {
      double *loc = part_bufs + tid * hw;
      memset(loc, 0, hw * sizeof(double));
      uint32_t a0 = (uint32_t)(((uint64_t)tid * d->n_angles) / parts);
      uint32_t a1 = (uint32_t)(((uint64_t)(tid + 1u) * d->n_angles) / parts);
      for (uint32_t a = a0; a < a1; a++) {
          double c = cos((double)theta[a]);
          double sn = sin((double)theta[a]);
          double dx = -sn, dy = c;
          const double *srow = ones_only ? NULL : sino + (size_t)a * d->n_det;
          for (uint32_t u = 0u; u < d->n_det; u++) {
              double yv = ones_only ? 1.0 : srow[u];
              if (yv == 0.0) {
                  continue;
              }
              double t = ((double)u - cd) * pitch_p;
              double px0 = cx + t * c;
              double py0 = cy + t * sn;
              double lo = -1e30, hi = 1e30;
              if (fabs(dx) > 1e-12) {
                  double t0 = (-1.0 - px0) / dx, t1 = ((double)d->width - px0) / dx;
                  if (t0 > t1) {
                      double tmp = t0;
                      t0 = t1;
                      t1 = tmp;
                  }
                  if (t0 > lo) {
                      lo = t0;
                  }
                  if (t1 < hi) {
                      hi = t1;
                  }
              } else if (px0 <= -1.0 || px0 >= (double)d->width) {
                  continue;
              }
              if (fabs(dy) > 1e-12) {
                  double t0 = (-1.0 - py0) / dy, t1 = ((double)d->height - py0) / dy;
                  if (t0 > t1) {
                      double tmp = t0;
                      t0 = t1;
                      t1 = tmp;
                  }
                  if (t0 > lo) {
                      lo = t0;
                  }
                  if (t1 < hi) {
                      hi = t1;
                  }
              } else if (py0 <= -1.0 || py0 >= (double)d->height) {
                  continue;
              }
              if (lo > hi) {
                  continue;
              }
              int k_lo = (int)floor(lo / ds_p) - 1;
              int k_hi = (int)ceil(hi / ds_p) + 1;
              double yv_ds = yv * ds;
              for (int k = k_lo; k <= k_hi; k++) {
                  double s = (double)k * ds_p;
                  double px = px0 + s * dx;
                  double py = py0 + s * dy;
                  if (px > -1.0 && px < (double)d->width && py > -1.0 &&
                      py < (double)d->height) {
                      int x0 = (int)floor(px);
                      int y0 = (int)floor(py);
                      double fx = px - (double)x0;
                      double fy = py - (double)y0;
                      int x1 = x0 + 1, y1 = y0 + 1;
                      int x0_ok = (x0 >= 0 && x0 < (int)d->width);
                      int x1_ok = (x1 >= 0 && x1 < (int)d->width);
                      int y0_ok = (y0 >= 0 && y0 < (int)d->height);
                      int y1_ok = (y1 >= 0 && y1 < (int)d->height);
                      if (y0_ok) {
                          double w0 = (1.0 - fy) * yv_ds;
                          double *r0 = loc + (size_t)y0 * d->width;
                          if (x0_ok) {
                              r0[x0] += (1.0 - fx) * w0;
                          }
                          if (x1_ok) {
                              r0[x1] += fx * w0;
                          }
                      }
                      if (y1_ok) {
                          double w1 = fy * yv_ds;
                          double *r1 = loc + (size_t)y1 * d->width;
                          if (x0_ok) {
                              r1[x0] += (1.0 - fx) * w1;
                          }
                          if (x1_ok) {
                              r1[x1] += fx * w1;
                          }
                      }
                  }
              }
          }
      }
    });
    dispatch_apply(parts, q, ^(size_t tid) {
      size_t i0 = (tid * hw) / parts;
      size_t i1 = ((tid + 1u) * hw) / parts;
      for (size_t i = i0; i < i1; i++) {
          double s = 0.0;
          for (uint32_t p = 0u; p < parts; p++) {
              s += part_bufs[(size_t)p * hw + i];
          }
          img_out[i] = s;
      }
    });
}

// ---------------------------------------------------------------------------
// Candidate Object & MPSGraph Helpers
// ---------------------------------------------------------------------------

@interface BMVsTomoCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) tomo_cand_kind kind;
@property(nonatomic, assign) int useExec;
@property(nonatomic, assign) int useEvent;
@property(nonatomic, assign) uint32_t chunkA;
@property(nonatomic, assign) uint32_t numChunks;
// Primary graph (Radon chunk, FBP FFT filter, or TV dual).
@property(nonatomic, strong) MPSGraph *graph1;
@property(nonatomic, strong) MPSGraphExecutable *exec1;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong)
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *> *feeds1Arr;
@property(nonatomic, strong)
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *>
        *results1Arr;
@property(nonatomic, strong)
    NSArray<NSArray<MPSGraphTensorData *> *> *execIn1Arr;
@property(nonatomic, strong)
    NSArray<NSArray<MPSGraphTensorData *> *> *execOut1Arr;
// Secondary graph (FBP backprojection chunk, or TV primal).
@property(nonatomic, strong) MPSGraph *graph2;
@property(nonatomic, strong) MPSGraphExecutable *exec2;
@property(nonatomic, strong)
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *> *feeds2Arr;
@property(nonatomic, strong)
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *>
        *results2Arr;
@property(nonatomic, strong)
    NSArray<NSArray<MPSGraphTensorData *> *> *execIn2Arr;
@property(nonatomic, strong)
    NSArray<NSArray<MPSGraphTensorData *> *> *execOut2Arr;
@end

@implementation BMVsTomoCand
@end

static int compile_mpsg_step(
    MPSGraph *g,
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *> *feedsArr,
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *> *resultsArr,
    MPSGraphOptimization opt, int use_exec, MPSGraphExecutable **exec_out,
    NSArray<NSArray<MPSGraphTensorData *> *> **ein_out,
    NSArray<NSArray<MPSGraphTensorData *> *> **eout_out)
{
    if (!use_exec) {
        return 1;
    }
    if (feedsArr.count == 0u || resultsArr.count == 0u) {
        return 0;
    }
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *f0 = feedsArr[0];
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *r0 = resultsArr[0];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
        [NSMutableDictionary new];
    for (MPSGraphTensor *k in f0) {
        MPSGraphTensorData *td = f0[k];
        ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                 dataType:td.dataType];
    }
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_tomo_vs_dev];
    MPSGraphExecutable *ex = nil;
    @try {
        ex = [g compileWithDevice:gdev
                            feeds:ft
                    targetTensors:r0.allKeys
                 targetOperations:nil
            compilationDescriptor:cd];
    } @catch (NSException *exc) {
        (void)exc;
        return 0;
    }
    if (ex == nil) {
        return 0;
    }
    NSMutableArray<NSArray<MPSGraphTensorData *> *> *all_in =
        [NSMutableArray arrayWithCapacity:feedsArr.count];
    NSMutableArray<NSArray<MPSGraphTensorData *> *> *all_out =
        [NSMutableArray arrayWithCapacity:resultsArr.count];
    for (NSUInteger i = 0u; i < feedsArr.count; i++) {
        NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fi = feedsArr[i];
        NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *ri =
            resultsArr[i];
        NSMutableArray<MPSGraphTensorData *> *oi = [NSMutableArray new];
        for (MPSGraphTensor *t in ex.feedTensors) {
            MPSGraphTensorData *td = fi[t];
            if (td == nil) {
                return 0;
            }
            [oi addObject:td];
        }
        NSMutableArray<MPSGraphTensorData *> *oo = [NSMutableArray new];
        for (MPSGraphTensor *t in ex.targetTensors) {
            MPSGraphTensorData *td = ri[t];
            if (td == nil) {
                return 0;
            }
            [oo addObject:td];
        }
        [all_in addObject:oi];
        [all_out addObject:oo];
    }
    *exec_out = ex;
    *ein_out = all_in;
    *eout_out = all_out;
    return 1;
}

static void add_mpsg_cands(
    NSMutableArray<BMVsTomoCand *> *list, NSString *prefix, uint32_t chunkA,
    uint32_t numChunks, MPSGraph *g1,
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *> *f1,
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *> *r1,
    MPSGraph *g2,
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *> *f2,
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *> *r2)
{
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ue = 0; ue < 2; ue++) {
            BMVsTomoCand *c = [BMVsTomoCand new];
            c.name = [NSString stringWithFormat:@"%@.%s%s", prefix,
                                                ue ? "ex" : "", olbl[oi]];
            c.kind = TOMO_CAND_MPSGRAPH;
            c.useExec = ue;
            c.useEvent = 0;
            c.chunkA = chunkA;
            c.numChunks = numChunks;
            c.graph1 = g1;
            c.feeds1Arr = f1;
            c.results1Arr = r1;
            c.graph2 = g2;
            c.feeds2Arr = f2;
            c.results2Arr = r2;
            if (!ue) {
                MPSGraphCompilationDescriptor *cd =
                    [MPSGraphCompilationDescriptor new];
                cd.optimizationLevel = opts[oi];
                MPSGraphExecutionDescriptor *ed =
                    [MPSGraphExecutionDescriptor new];
                ed.compilationDescriptor = cd;
                c.execDesc = ed;
                [list addObject:c];
            } else {
                MPSGraphExecutable *ex1 = nil, *ex2 = nil;
                NSArray *in1 = nil, *out1 = nil, *in2 = nil, *out2 = nil;
                int ok1 = compile_mpsg_step(g1, f1, r1, opts[oi], 1, &ex1, &in1,
                                            &out1);
                int ok2 = 1;
                if (ok1 && g2 != nil) {
                    ok2 = compile_mpsg_step(g2, f2, r2, opts[oi], 1, &ex2, &in2,
                                            &out2);
                }
                if (ok1 && ok2) {
                    c.exec1 = ex1;
                    c.execIn1Arr = in1;
                    c.execOut1Arr = out1;
                    c.exec2 = ex2;
                    c.execIn2Arr = in2;
                    c.execOut2Arr = out2;
                    [list addObject:c];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-Allocated Zero-Malloc State for All 6 Tomography Cases
// ---------------------------------------------------------------------------

typedef struct tomo_vs_state {
    tomo_vs_case which;
    int is_hetero;

    bm_gpu_tomo *eng;
    bm_tomo_radon2d_desc radon_desc;
    bm_tomo_fbp2d_desc fbp_desc;
    bm_tomo_sirt2d_desc sirt_desc;
    bm_tomo_fdk3d_desc fdk_desc;
    bm_tomo_tv_desc tv_desc;

    // Independent ours buffers.
    id<MTLBuffer> o_in0; // img / sino / proj / f_in
    id<MTLBuffer> o_in1; // theta (nil for TV)
    id<MTLBuffer> o_out; // sino / img / vol / u_out

    // Independent base buffers.
    id<MTLBuffer> b_in0;
    id<MTLBuffer> b_in1;
    id<MTLBuffer> b_out;

    // Pre-allocated CPU/vDSP zero-malloc baseline scratch.
    FFTSetup vdsp_fft;
    uint32_t n_fft;
    uint32_t log2_nfft;
    float *ramp_w; // [n_fft / 2 + 1]
    float *cos_t;  // [n_angles]
    float *sin_t;  // [n_angles]
    float *vdsp_re[TOMO_VS_GCD_PARTS];
    float *vdsp_im[TOMO_VS_GCD_PARTS];
    float *base_filt;      // filtered sinogram / cone-beam proj
    float *sirt_drow;      // [n_angles * n_det]
    float *sirt_dcol;      // [H * W]
    float *sirt_res;       // [n_angles * n_det]
    float *sirt_part_acc;  // [TOMO_VS_GCD_PARTS * H * W]
    float *tv_px;
    float *tv_py;
    float *tv_pz;
    float *tv_ubar;

    // Pre-allocated MPSGraph helper buffers (retains all backing storage).
    NSMutableArray<id<MTLBuffer>> *mps_bufs;
    id<MTLBuffer> tv_mps_u[2];
    id<MTLBuffer> tv_mps_ubar;
    id<MTLBuffer> tv_mps_px[2];
    id<MTLBuffer> tv_mps_py[2];
    id<MTLBuffer> tv_mps_pz[2];
    id<MTLBuffer> fbp_mps_filt;
    id<MTLBuffer> fbp_mps_acc[2];

    BMVsTomoCand *winner;
} tomo_vs_state;

static void tomo_vs_release(void *p)
{
    tomo_vs_state *st = (tomo_vs_state *)p;
    if (st == NULL) {
        return;
    }
    @autoreleasepool {
        if (st->eng != NULL) {
            bm_gpu_tomo_free(st->eng);
            st->eng = NULL;
        }
        if (st->vdsp_fft != NULL) {
            vDSP_destroy_fftsetup(st->vdsp_fft);
            st->vdsp_fft = NULL;
        }
        free(st->ramp_w);
        free(st->cos_t);
        free(st->sin_t);
        for (uint32_t i = 0u; i < TOMO_VS_GCD_PARTS; i++) {
            free(st->vdsp_re[i]);
            free(st->vdsp_im[i]);
        }
        free(st->base_filt);
        free(st->sirt_drow);
        free(st->sirt_dcol);
        free(st->sirt_res);
        free(st->sirt_part_acc);
        free(st->tv_px);
        free(st->tv_py);
        free(st->tv_pz);
        free(st->tv_ubar);
        st->o_in0 = nil;
        st->o_in1 = nil;
        st->o_out = nil;
        st->b_in0 = nil;
        st->b_in1 = nil;
        st->b_out = nil;
        st->mps_bufs = nil;
        for (int i = 0; i < 2; i++) {
            st->tv_mps_u[i] = nil;
            st->tv_mps_px[i] = nil;
            st->tv_mps_py[i] = nil;
            st->tv_mps_pz[i] = nil;
            st->fbp_mps_acc[i] = nil;
        }
        st->tv_mps_ubar = nil;
        st->fbp_mps_filt = nil;
        st->winner = nil;
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Zero-Malloc 10-Core Accelerate vDSP + GCD Baseline Implementations
// ---------------------------------------------------------------------------

static inline float base_radon_ray_f32(const float *im, uint32_t W, uint32_t H,
                                       float cx, float cy, float c, float sn,
                                       float t, float ds_p, float ds,
                                       int ones_only)
{
    float px0 = fmaf(t, c, cx);
    float py0 = fmaf(t, sn, cy);
    float dx = -sn;
    float dy = c;
    float lo = -1e30f, hi = 1e30f;
    if (fabsf(dx) > 1e-12f) {
        float inv = 1.0f / dx;
        float t0 = (-1.0f - px0) * inv;
        float t1 = ((float)W - px0) * inv;
        if (t0 > t1) {
            float tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        if (t0 > lo) {
            lo = t0;
        }
        if (t1 < hi) {
            hi = t1;
        }
    } else if (px0 <= -1.0f || px0 >= (float)W) {
        return 0.0f;
    }
    if (fabsf(dy) > 1e-12f) {
        float inv = 1.0f / dy;
        float t0 = (-1.0f - py0) * inv;
        float t1 = ((float)H - py0) * inv;
        if (t0 > t1) {
            float tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        if (t0 > lo) {
            lo = t0;
        }
        if (t1 < hi) {
            hi = t1;
        }
    } else if (py0 <= -1.0f || py0 >= (float)H) {
        return 0.0f;
    }
    if (lo > hi) {
        return 0.0f;
    }
    int k_lo = clamp_floor_i32(lo / ds_p, -262144, 262144) - 1;
    int k_hi = clamp_ceil_i32(hi / ds_p, -262144, 262144) + 1;
    float acc = 0.0f;
    for (int k = k_lo; k <= k_hi; k++) {
        float s = (float)k * ds_p;
        float px = fmaf(s, dx, px0);
        float py = fmaf(s, dy, py0);
        if (px > -1.0f && px < (float)W && py > -1.0f && py < (float)H) {
            int x0 = clamp_floor_i32(px, -1, (int)W - 1);
            int y0 = clamp_floor_i32(py, -1, (int)H - 1);
            float fx = px - (float)x0;
            float fy = py - (float)y0;
            int x1 = x0 + 1, y1 = y0 + 1;
            int x0_ok = (x0 >= 0 && x0 < (int)W);
            int x1_ok = (x1 >= 0 && x1 < (int)W);
            int y0_ok = (y0 >= 0 && y0 < (int)H);
            int y1_ok = (y1 >= 0 && y1 < (int)H);
            if (ones_only) {
                float wx = (x0_ok ? (1.0f - fx) : 0.0f) + (x1_ok ? fx : 0.0f);
                float wy = (y0_ok ? (1.0f - fy) : 0.0f) + (y1_ok ? fy : 0.0f);
                acc += wx * wy;
            } else {
                float v0 = 0.0f, v1 = 0.0f;
                if (y0_ok) {
                    const float *r0 = im + (size_t)y0 * W;
                    float p00 = x0_ok ? r0[x0] : 0.0f;
                    float p10 = x1_ok ? r0[x1] : 0.0f;
                    v0 = fmaf(fx, p10 - p00, p00);
                }
                if (y1_ok) {
                    const float *r1 = im + (size_t)y1 * W;
                    float p01 = x0_ok ? r1[x0] : 0.0f;
                    float p11 = x1_ok ? r1[x1] : 0.0f;
                    v1 = fmaf(fx, p11 - p01, p01);
                }
                acc += fmaf(fy, v1 - v0, v0);
            }
        }
    }
    return ds * acc;
}

static void base_radon2d_gcd(tomo_vs_state *st, uint32_t n_parts)
{
    const bm_tomo_radon2d_desc *d = &st->radon_desc;
    const float *img = (const float *)st->b_in0.contents;
    const float *theta = (const float *)st->b_in1.contents;
    float *sino = (float *)st->b_out.contents;
    for (uint32_t a = 0u; a < d->n_angles; a++) {
        st->cos_t[a] = cosf(theta[a]);
        st->sin_t[a] = sinf(theta[a]);
    }
    const float cx = 0.5f * (float)(d->width - 1u);
    const float cy = 0.5f * (float)(d->height - 1u);
    const float cd = 0.5f * (float)(d->n_det - 1u) + d->det_offset;
    const float pitch_p = d->det_pitch / d->pix_size;
    const float ds_p = d->ds / d->pix_size;
    const float *cos_t = st->cos_t;
    const float *sin_t = st->sin_t;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(n_parts, q, ^(size_t tid) {
      uint32_t a0 = (uint32_t)(((uint64_t)tid * d->n_angles) / n_parts);
      uint32_t a1 = (uint32_t)(((uint64_t)(tid + 1u) * d->n_angles) / n_parts);
      for (uint32_t a = a0; a < a1; a++) {
          float c = cos_t[a], sn = sin_t[a];
          float *row = sino + (size_t)a * d->n_det;
          for (uint32_t u = 0u; u < d->n_det; u++) {
              float t = ((float)u - cd) * pitch_p;
              row[u] = base_radon_ray_f32(img, d->width, d->height, cx, cy, c,
                                          sn, t, ds_p, d->ds, 0);
          }
      }
    });
}

static void base_vdsp_filter_rows(tomo_vs_state *st, const float *in,
                                  float *out, uint32_t n_rows, uint32_t n_det,
                                  int fdk_cos, uint32_t det_v, float sdd,
                                  float du_pitch, float dv_pitch, float cu,
                                  float cv, uint32_t n_parts)
{
    const uint32_t n_fft = st->n_fft;
    const uint32_t half_n = n_fft >> 1u;
    const vDSP_Length log2n = (vDSP_Length)st->log2_nfft;
    const float inv_2n = 1.0f / (2.0f * (float)n_fft);
    const FFTSetup setup = st->vdsp_fft;
    const float *rw = st->ramp_w;
    float *const *re_arr = st->vdsp_re;
    float *const *im_arr = st->vdsp_im;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(n_parts, q, ^(size_t tid) {
      uint32_t r0 = (uint32_t)(((uint64_t)tid * n_rows) / n_parts);
      uint32_t r1 = (uint32_t)(((uint64_t)(tid + 1u) * n_rows) / n_parts);
      DSPSplitComplex sc = {re_arr[tid], im_arr[tid]};
      for (uint32_t r = r0; r < r1; r++) {
          const float *src = in + (size_t)r * n_det;
          float *dst = out + (size_t)r * n_det;
          memset(sc.realp, 0, (size_t)half_n * sizeof(float));
          memset(sc.imagp, 0, (size_t)half_n * sizeof(float));
          if (fdk_cos) {
              uint32_t iv = r % det_v;
              float vp = ((float)iv - cv) * dv_pitch;
              float base2 = fmaf(sdd, sdd, vp * vp);
              for (uint32_t iu = 0u; iu < n_det; iu++) {
                  float up = ((float)iu - cu) * du_pitch;
                  float v = src[iu] * (sdd / sqrtf(fmaf(up, up, base2)));
                  if ((iu & 1u) == 0u) {
                      sc.realp[iu >> 1u] = v;
                  } else {
                      sc.imagp[iu >> 1u] = v;
                  }
              }
          } else {
              uint32_t pairs = n_det >> 1u;
              for (uint32_t i = 0u; i < pairs; i++) {
                  sc.realp[i] = src[2u * i];
                  sc.imagp[i] = src[2u * i + 1u];
              }
              if ((n_det & 1u) != 0u) {
                  sc.realp[pairs] = src[n_det - 1u];
              }
          }
          vDSP_fft_zrip(setup, &sc, 1, log2n, FFT_FORWARD);
          sc.realp[0] *= rw[0];
          sc.imagp[0] *= rw[half_n];
          vDSP_vmul(sc.realp + 1, 1, rw + 1, 1, sc.realp + 1, 1,
                    (vDSP_Length)(half_n - 1u));
          vDSP_vmul(sc.imagp + 1, 1, rw + 1, 1, sc.imagp + 1, 1,
                    (vDSP_Length)(half_n - 1u));
          vDSP_fft_zrip(setup, &sc, 1, log2n, FFT_INVERSE);
          uint32_t pairs = n_det >> 1u;
          for (uint32_t i = 0u; i < pairs; i++) {
              dst[2u * i] = sc.realp[i] * inv_2n;
              dst[2u * i + 1u] = sc.imagp[i] * inv_2n;
          }
          if ((n_det & 1u) != 0u) {
              dst[n_det - 1u] = sc.realp[pairs] * inv_2n;
          }
      }
    });
}

static void base_fbp2d_vdsp_gcd(tomo_vs_state *st, uint32_t n_parts)
{
    const bm_tomo_fbp2d_desc *fd = &st->fbp_desc;
    const bm_tomo_radon2d_desc *g = &fd->geom;
    const float *sino = (const float *)st->b_in0.contents;
    const float *theta = (const float *)st->b_in1.contents;
    float *img = (float *)st->b_out.contents;

    base_vdsp_filter_rows(st, sino, st->base_filt, g->n_angles, g->n_det, 0, 1u,
                          1.0f, 1.0f, 1.0f, 0.0f, 0.0f, n_parts);

    const float inv_p = g->pix_size / g->det_pitch;
    for (uint32_t a = 0u; a < g->n_angles; a++) {
        st->cos_t[a] = cosf(theta[a]) * inv_p;
        st->sin_t[a] = sinf(theta[a]) * inv_p;
    }
    const float cx = 0.5f * (float)(g->width - 1u);
    const float cy = 0.5f * (float)(g->height - 1u);
    const float cd = 0.5f * (float)(g->n_det - 1u) + g->det_offset;
    const float max_u = (float)(g->n_det - 1u);
    const int max_u0 = (int)(g->n_det > 1u ? g->n_det - 2u : 0u);
    const float scale = fd->bp_scale > 0.0f
                            ? fd->bp_scale
                            : (float)(TOMO_VS_PI / (double)g->n_angles);
    const float *sf = st->base_filt;
    const float *cos_sc = st->cos_t;
    const float *sin_sc = st->sin_t;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(n_parts, q, ^(size_t tid) {
      uint32_t y0 = (uint32_t)(((uint64_t)tid * g->height) / n_parts);
      uint32_t y1 = (uint32_t)(((uint64_t)(tid + 1u) * g->height) / n_parts);
      for (uint32_t y = y0; y < y1; y++) {
          float dy = (float)y - cy;
          float *out_row = img + (size_t)y * g->width;
          for (uint32_t x = 0u; x < g->width; x++) {
              float dx = (float)x - cx;
              float acc = 0.0f;
              for (uint32_t a = 0u; a < g->n_angles; a++) {
                  float uf = fmaf(dx, cos_sc[a], fmaf(dy, sin_sc[a], cd));
                  if (uf >= 0.0f && uf <= max_u) {
                      const float *sr = sf + (size_t)a * g->n_det;
                      int u0 = clamp_floor_i32(uf, 0, max_u0);
                      float fu = uf - (float)u0;
                      acc += fmaf(fu, sr[u0 + 1] - sr[u0], sr[u0]);
                  }
              }
              out_row[x] = acc * scale;
          }
      }
    });
}

static void base_sirt_scatter_bp(const bm_tomo_radon2d_desc *d,
                                 const float *sino, const float *cos_t,
                                 const float *sin_t, float *part_acc,
                                 uint32_t n_parts, int ones_only)
{
    const size_t hw = (size_t)d->height * (size_t)d->width;
    const float cx = 0.5f * (float)(d->width - 1u);
    const float cy = 0.5f * (float)(d->height - 1u);
    const float cd = 0.5f * (float)(d->n_det - 1u) + d->det_offset;
    const float pitch_p = d->det_pitch / d->pix_size;
    const float ds_p = d->ds / d->pix_size;
    const float ds = d->ds;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(n_parts, q, ^(size_t tid) {
      float *loc = part_acc + tid * hw;
      memset(loc, 0, hw * sizeof(float));
      uint32_t a0 = (uint32_t)(((uint64_t)tid * d->n_angles) / n_parts);
      uint32_t a1 = (uint32_t)(((uint64_t)(tid + 1u) * d->n_angles) / n_parts);
      for (uint32_t a = a0; a < a1; a++) {
          float c = cos_t[a], sn = sin_t[a];
          float dx = -sn, dy = c;
          const float *srow = ones_only ? NULL : sino + (size_t)a * d->n_det;
          for (uint32_t u = 0u; u < d->n_det; u++) {
              float yv = ones_only ? 1.0f : srow[u];
              if (yv == 0.0f) {
                  continue;
              }
              float t = ((float)u - cd) * pitch_p;
              float px0 = fmaf(t, c, cx);
              float py0 = fmaf(t, sn, cy);
              float lo = -1e30f, hi = 1e30f;
              if (fabsf(dx) > 1e-12f) {
                  float inv = 1.0f / dx;
                  float t0 = (-1.0f - px0) * inv;
                  float t1 = ((float)d->width - px0) * inv;
                  if (t0 > t1) {
                      float tmp = t0;
                      t0 = t1;
                      t1 = tmp;
                  }
                  if (t0 > lo) {
                      lo = t0;
                  }
                  if (t1 < hi) {
                      hi = t1;
                  }
              } else if (px0 <= -1.0f || px0 >= (float)d->width) {
                  continue;
              }
              if (fabsf(dy) > 1e-12f) {
                  float inv = 1.0f / dy;
                  float t0 = (-1.0f - py0) * inv;
                  float t1 = ((float)d->height - py0) * inv;
                  if (t0 > t1) {
                      float tmp = t0;
                      t0 = t1;
                      t1 = tmp;
                  }
                  if (t0 > lo) {
                      lo = t0;
                  }
                  if (t1 < hi) {
                      hi = t1;
                  }
              } else if (py0 <= -1.0f || py0 >= (float)d->height) {
                  continue;
              }
              if (lo > hi) {
                  continue;
              }
              int k_lo = clamp_floor_i32(lo / ds_p, -262144, 262144) - 1;
              int k_hi = clamp_ceil_i32(hi / ds_p, -262144, 262144) + 1;
              float yv_ds = yv * ds;
              for (int k = k_lo; k <= k_hi; k++) {
                  float s = (float)k * ds_p;
                  float px = fmaf(s, dx, px0);
                  float py = fmaf(s, dy, py0);
                  if (px > -1.0f && px < (float)d->width && py > -1.0f &&
                      py < (float)d->height) {
                      int x0 = clamp_floor_i32(px, -1, (int)d->width - 1);
                      int y0 = clamp_floor_i32(py, -1, (int)d->height - 1);
                      float fx = px - (float)x0;
                      float fy = py - (float)y0;
                      int x1 = x0 + 1, y1 = y0 + 1;
                      int x0_ok = (x0 >= 0 && x0 < (int)d->width);
                      int x1_ok = (x1 >= 0 && x1 < (int)d->width);
                      int y0_ok = (y0 >= 0 && y0 < (int)d->height);
                      int y1_ok = (y1 >= 0 && y1 < (int)d->height);
                      if (y0_ok) {
                          float w0 = (1.0f - fy) * yv_ds;
                          float *r0 = loc + (size_t)y0 * d->width;
                          if (x0_ok) {
                              r0[x0] = fmaf(1.0f - fx, w0, r0[x0]);
                          }
                          if (x1_ok) {
                              r0[x1] = fmaf(fx, w0, r0[x1]);
                          }
                      }
                      if (y1_ok) {
                          float w1 = fy * yv_ds;
                          float *r1 = loc + (size_t)y1 * d->width;
                          if (x0_ok) {
                              r1[x0] = fmaf(1.0f - fx, w1, r1[x0]);
                          }
                          if (x1_ok) {
                              r1[x1] = fmaf(fx, w1, r1[x1]);
                          }
                      }
                  }
              }
          }
      }
    });
}

static void base_sirt2d_gcd(tomo_vs_state *st, uint32_t n_parts)
{
    const bm_tomo_sirt2d_desc *sd = &st->sirt_desc;
    const bm_tomo_radon2d_desc *d = &sd->geom;
    const float *sino = (const float *)st->b_in0.contents;
    const float *theta = (const float *)st->b_in1.contents;
    float *img = (float *)st->b_out.contents;
    const size_t hw = (size_t)d->height * (size_t)d->width;

    for (uint32_t a = 0u; a < d->n_angles; a++) {
        st->cos_t[a] = cosf(theta[a]);
        st->sin_t[a] = sinf(theta[a]);
    }
    const float *cos_t = st->cos_t;
    const float *sin_t = st->sin_t;
    float *d_row = st->sirt_drow;
    float *d_col = st->sirt_dcol;
    float *res = st->sirt_res;
    float *part_acc = st->sirt_part_acc;
    const float cx = 0.5f * (float)(d->width - 1u);
    const float cy = 0.5f * (float)(d->height - 1u);
    const float cd = 0.5f * (float)(d->n_det - 1u) + d->det_offset;
    const float pitch_p = d->det_pitch / d->pix_size;
    const float ds_p = d->ds / d->pix_size;
    const float floor_d = 0.05f * d->ds;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // Init x_0.
    float x0 = 0.0f;
    if (x0 < sd->box_lo) {
        x0 = sd->box_lo;
    }
    if (x0 > sd->box_hi) {
        x0 = sd->box_hi;
    }
    for (size_t i = 0u; i < hw; i++) {
        img[i] = x0;
    }

    // D_row.
    dispatch_apply(n_parts, q, ^(size_t tid) {
      uint32_t a0 = (uint32_t)(((uint64_t)tid * d->n_angles) / n_parts);
      uint32_t a1 = (uint32_t)(((uint64_t)(tid + 1u) * d->n_angles) / n_parts);
      for (uint32_t a = a0; a < a1; a++) {
          float c = cos_t[a], sn = sin_t[a];
          float *dr = d_row + (size_t)a * d->n_det;
          for (uint32_t u = 0u; u < d->n_det; u++) {
              float t = ((float)u - cd) * pitch_p;
              float r1 = base_radon_ray_f32(NULL, d->width, d->height, cx, cy,
                                            c, sn, t, ds_p, d->ds, 1);
              dr[u] = 1.0f / (r1 > floor_d ? r1 : floor_d);
          }
      }
    });

    // D_col (n_subsets == 1).
    base_sirt_scatter_bp(d, NULL, cos_t, sin_t, part_acc, n_parts, 1);
    dispatch_apply(n_parts, q, ^(size_t tid) {
      size_t i0 = (tid * hw) / n_parts;
      size_t i1 = ((tid + 1u) * hw) / n_parts;
      for (size_t i = i0; i < i1; i++) {
          float c1 = 0.0f;
          for (uint32_t p = 0u; p < n_parts; p++) {
              c1 += part_acc[(size_t)p * hw + i];
          }
          d_col[i] = 1.0f / (c1 > floor_d ? c1 : floor_d);
      }
    });

    // K SIRT iterations (zero malloc).
    for (uint32_t it = 0u; it < sd->n_iters; it++) {
        dispatch_apply(n_parts, q, ^(size_t tid) {
          uint32_t a0 = (uint32_t)(((uint64_t)tid * d->n_angles) / n_parts);
          uint32_t a1 =
              (uint32_t)(((uint64_t)(tid + 1u) * d->n_angles) / n_parts);
          for (uint32_t a = a0; a < a1; a++) {
              float c = cos_t[a], sn = sin_t[a];
              const float *sr = sino + (size_t)a * d->n_det;
              const float *dr = d_row + (size_t)a * d->n_det;
              float *rr = res + (size_t)a * d->n_det;
              for (uint32_t u = 0u; u < d->n_det; u++) {
                  float t = ((float)u - cd) * pitch_p;
                  float rx = base_radon_ray_f32(img, d->width, d->height, cx,
                                                cy, c, sn, t, ds_p, d->ds, 0);
                  rr[u] = dr[u] * (sr[u] - rx);
              }
          }
        });
        base_sirt_scatter_bp(d, res, cos_t, sin_t, part_acc, n_parts, 0);
        dispatch_apply(n_parts, q, ^(size_t tid) {
          size_t i0 = (tid * hw) / n_parts;
          size_t i1 = ((tid + 1u) * hw) / n_parts;
          for (size_t i = i0; i < i1; i++) {
              float acc = 0.0f;
              for (uint32_t p = 0u; p < n_parts; p++) {
                  acc += part_acc[(size_t)p * hw + i];
              }
              float v = fmaf(sd->omega * d_col[i], acc, img[i]);
              if (v < sd->box_lo) {
                  v = sd->box_lo;
              }
              if (v > sd->box_hi) {
                  v = sd->box_hi;
              }
              img[i] = v;
          }
        });
    }
}

static void base_fdk3d_vdsp_gcd(tomo_vs_state *st, uint32_t n_parts)
{
    const bm_tomo_fdk3d_desc *d = &st->fdk_desc;
    const float *proj = (const float *)st->b_in0.contents;
    const float *theta = (const float *)st->b_in1.contents;
    float *vol = (float *)st->b_out.contents;

    const float cu = 0.5f * (float)(d->det_u - 1u) + d->det_u_offset;
    const float cv = 0.5f * (float)(d->det_v - 1u) + d->det_v_offset;
    base_vdsp_filter_rows(st, proj, st->base_filt, d->n_angles * d->det_v,
                          d->det_u, 1, d->det_v, d->sdd, d->det_u_pitch,
                          d->det_v_pitch, cu, cv, n_parts);

    for (uint32_t a = 0u; a < d->n_angles; a++) {
        st->cos_t[a] = cosf(theta[a]);
        st->sin_t[a] = sinf(theta[a]);
    }
    const float *cos_t = st->cos_t;
    const float *sin_t = st->sin_t;
    const float *pf = st->base_filt;
    const float inv_sid = 1.0f / d->sid;
    const float mag_u = (d->sdd / d->sid) / d->det_u_pitch;
    const float mag_v = (d->sdd / d->sid) / d->det_v_pitch;
    const float cx = 0.5f * (float)(d->nx - 1u);
    const float cy = 0.5f * (float)(d->ny - 1u);
    const float cz = 0.5f * (float)(d->nz - 1u);
    const float max_u = (float)(d->det_u - 1u);
    const float max_v = (float)(d->det_v - 1u);
    const int max_u0 = (int)(d->det_u > 1u ? d->det_u - 2u : 0u);
    const int max_v0 = (int)(d->det_v > 1u ? d->det_v - 2u : 0u);
    const float scale = d->bp_scale > 0.0f
                            ? d->bp_scale
                            : (float)(TOMO_VS_PI / (double)d->n_angles);
    const size_t plane = (size_t)d->nx * (size_t)d->ny;
    const size_t p_plane = (size_t)d->det_u * (size_t)d->det_v;
    const uint32_t z_blks = (d->nz + 7u) >> 3u;
    const uint64_t total_tasks = (uint64_t)z_blks * (uint64_t)d->ny;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(n_parts, q, ^(size_t tid) {
      uint64_t t0 = ((uint64_t)tid * total_tasks) / n_parts;
      uint64_t t1 = ((uint64_t)(tid + 1u) * total_tasks) / n_parts;
      for (uint64_t task = t0; task < t1; task++) {
          uint32_t zb = (uint32_t)(task / d->ny);
          uint32_t iy = (uint32_t)(task - (uint64_t)zb * d->ny);
          uint32_t iz0 = zb << 3u;
          uint32_t zc = d->nz - iz0 < 8u ? (d->nz - iz0) : 8u;
          float Y = ((float)iy - cy) * d->vox_y;
          float Z0 = ((float)iz0 - cz) * d->vox_z;
          for (uint32_t ix = 0u; ix < d->nx; ix++) {
              float X = ((float)ix - cx) * d->vox_x;
              float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
              for (uint32_t a = 0u; a < d->n_angles; a++) {
                  float cb = cos_t[a], sb = sin_t[a];
                  float U = 1.0f - fmaf(X, cb, Y * sb) * inv_sid;
                  if (U <= 1e-6f) {
                      continue;
                  }
                  float invU = 1.0f / U;
                  float su = fmaf(-X, sb, Y * cb);
                  float uf = fmaf(su * invU, mag_u, cu);
                  if (uf < 0.0f || uf > max_u) {
                      continue;
                  }
                  float w = invU * invU;
                  int u0 = clamp_floor_i32(uf, 0, max_u0);
                  int u1 = d->det_u > 1u ? u0 + 1 : 0;
                  float fu = d->det_u > 1u ? (uf - (float)u0) : 0.0f;
                  float mv_invU = invU * mag_v;
                  float vf = fmaf(Z0, mv_invU, cv);
                  float dv_dz = mv_invU * d->vox_z;
                  const float *pa = pf + (size_t)a * p_plane;
                  for (uint32_t k = 0u; k < zc; k++, vf += dv_dz) {
                      if (vf >= 0.0f && vf <= max_v) {
                          int v0 = clamp_floor_i32(vf, 0, max_v0);
                          int v1 = d->det_v > 1u ? v0 + 1 : 0;
                          float fv = d->det_v > 1u ? (vf - (float)v0) : 0.0f;
                          const float *r0 = pa + (size_t)v0 * d->det_u;
                          const float *r1 = pa + (size_t)v1 * d->det_u;
                          float s0 = fmaf(fu, r0[u1] - r0[u0], r0[u0]);
                          float s1 = fmaf(fu, r1[u1] - r1[u0], r1[u0]);
                          acc[k] = fmaf(w, fmaf(fv, s1 - s0, s0), acc[k]);
                      }
                  }
              }
              size_t yx = (size_t)iy * d->nx + ix;
              for (uint32_t k = 0u; k < zc; k++) {
                  vol[(size_t)(iz0 + k) * plane + yx] = acc[k] * scale;
              }
          }
      }
    });
}

static void base_tv3d_gcd(tomo_vs_state *st, uint32_t n_parts)
{
    const bm_tomo_tv_desc *d = &st->tv_desc;
    const float *f_in = (const float *)st->b_in0.contents;
    float *u = (float *)st->b_out.contents;
    float *px = st->tv_px;
    float *py = st->tv_py;
    float *pz = st->tv_pz;
    float *u_bar = st->tv_ubar;

    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const size_t plane = (size_t)ny * (size_t)nx;
    const size_t vol = plane * (size_t)nz;
    const float lam = d->lambda;
    const double l2 =
        4.0 * (double)((nx > 1u ? 1u : 0u) + (ny > 1u ? 1u : 0u) +
                       (nz > 1u ? 1u : 0u));
    const double def_s = l2 > 0.0 ? (0.99 / sqrt(l2)) : 0.5;
    float tau = d->tau > 0.0f ? d->tau : (float)def_s;
    float sigma = d->sigma > 0.0f ? d->sigma : (float)def_s;
    float theta = d->theta > 0.0f ? d->theta : 1.0f;

    memcpy(u, f_in, vol * sizeof(float));
    memcpy(u_bar, f_in, vol * sizeof(float));
    memset(px, 0, vol * sizeof(float));
    memset(py, 0, vol * sizeof(float));
    memset(pz, 0, vol * sizeof(float));

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t it = 0u; it < d->n_iters; it++) {
        const float cur_sigma = sigma;
        const float cur_tau = tau;
        const float cur_inv = 1.0f / (1.0f + cur_tau);
        float cur_theta = theta;
        float next_tau = tau, next_sigma = sigma;
        if (d->accelerated != 0u) {
            cur_theta = 1.0f / sqrtf(1.0f + 2.0f * cur_tau);
            next_tau = cur_theta * cur_tau;
            next_sigma = cur_sigma / cur_theta;
        }
        const int is_last = (it + 1u == d->n_iters);

        dispatch_apply(n_parts, q, ^(size_t tid) {
          uint32_t z0 = (uint32_t)(((uint64_t)tid * nz) / n_parts);
          uint32_t z1 = (uint32_t)(((uint64_t)(tid + 1u) * nz) / n_parts);
          for (uint32_t z = z0; z < z1; z++) {
              for (uint32_t y = 0u; y < ny; y++) {
                  size_t row = (size_t)z * plane + (size_t)y * nx;
                  for (uint32_t x = 0u; x < nx; x++) {
                      size_t idx = row + x;
                      float uc = u_bar[idx];
                      float gx = (x + 1u < nx) ? (u_bar[idx + 1u] - uc) : 0.0f;
                      float gy = (y + 1u < ny) ? (u_bar[idx + nx] - uc) : 0.0f;
                      float gz =
                          (z + 1u < nz) ? (u_bar[idx + plane] - uc) : 0.0f;
                      float qx = fmaf(cur_sigma, gx, px[idx]);
                      float qy = fmaf(cur_sigma, gy, py[idx]);
                      float qz = fmaf(cur_sigma, gz, pz[idx]);
                      float n = sqrtf(fmaf(qx, qx, fmaf(qy, qy, qz * qz)));
                      float sc = n > lam ? (lam / n) : 1.0f;
                      px[idx] = qx * sc;
                      py[idx] = qy * sc;
                      pz[idx] = qz * sc;
                  }
              }
          }
        });

        dispatch_apply(n_parts, q, ^(size_t tid) {
          uint32_t z0 = (uint32_t)(((uint64_t)tid * nz) / n_parts);
          uint32_t z1 = (uint32_t)(((uint64_t)(tid + 1u) * nz) / n_parts);
          for (uint32_t z = z0; z < z1; z++) {
              for (uint32_t y = 0u; y < ny; y++) {
                  size_t row = (size_t)z * plane + (size_t)y * nx;
                  for (uint32_t x = 0u; x < nx; x++) {
                      size_t idx = row + x;
                      float dx =
                          (nx == 1u)
                              ? 0.0f
                              : ((x == 0u) ? px[idx]
                                           : ((x + 1u < nx)
                                                  ? (px[idx] - px[idx - 1u])
                                                  : (-px[idx - 1u])));
                      float dy =
                          (ny == 1u)
                              ? 0.0f
                              : ((y == 0u) ? py[idx]
                                           : ((y + 1u < ny)
                                                  ? (py[idx] - py[idx - nx])
                                                  : (-py[idx - nx])));
                      float dz =
                          (nz == 1u)
                              ? 0.0f
                              : ((z == 0u) ? pz[idx]
                                           : ((z + 1u < nz)
                                                  ? (pz[idx] - pz[idx - plane])
                                                  : (-pz[idx - plane])));
                      float uo = u[idx];
                      float un =
                          fmaf(cur_tau, dx + dy + dz + f_in[idx], uo) * cur_inv;
                      u[idx] = un;
                      if (!is_last) {
                          u_bar[idx] = fmaf(cur_theta, un - uo, un);
                      }
                  }
              }
          }
        });

        tau = next_tau;
        sigma = next_sigma;
        theta = cur_theta;
    }
}

// ---------------------------------------------------------------------------
// MPSGraph Baseline Builders (Radon2D, FBP2D, TV3D)
// ---------------------------------------------------------------------------

static void build_mpsg_radon2d_cands(tomo_vs_state *st,
                                     NSMutableArray<BMVsTomoCand *> *cands)
{
    const bm_tomo_radon2d_desc *d = &st->radon_desc;
    const uint32_t H = d->height, W = d->width, A = d->n_angles,
                   n_det = d->n_det;
    const double ds_p = (double)d->ds / (double)d->pix_size;
    const int k_max = (int)ceil(0.5 * hypot((double)H, (double)W) / ds_p) + 2;
    const uint32_t n_steps = (uint32_t)(2 * k_max + 1);
    const size_t coord_per_ang = (size_t)n_det * (size_t)n_steps * 8u;
    if (coord_per_ang > (size_t)96u << 20) {
        return;
    }
    const uint32_t chunk_a =
        choose_chunk_divisor(A, coord_per_ang, (size_t)64u << 20);
    const uint32_t n_chunks = A / chunk_a;

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *t_img =
        [g placeholderWithShape:@[@1, @(H), @(W), @1]
                       dataType:MPSDataTypeFloat32
                           name:@"img"];
    MPSGraphTensor *t_px0 =
        [g placeholderWithShape:@[@(chunk_a), @(n_det), @1]
                       dataType:MPSDataTypeFloat32
                           name:@"px0"];
    MPSGraphTensor *t_py0 =
        [g placeholderWithShape:@[@(chunk_a), @(n_det), @1]
                       dataType:MPSDataTypeFloat32
                           name:@"py0"];
    MPSGraphTensor *t_dx =
        [g placeholderWithShape:@[@(chunk_a), @1, @1]
                       dataType:MPSDataTypeFloat32
                           name:@"dx"];
    MPSGraphTensor *t_dy =
        [g placeholderWithShape:@[@(chunk_a), @1, @1]
                       dataType:MPSDataTypeFloat32
                           name:@"dy"];

    // Constant ray step vector s[1, 1, n_steps].
    float *s_host = (float *)malloc((size_t)n_steps * sizeof(float));
    if (s_host == NULL) {
        return;
    }
    for (uint32_t i = 0u; i < n_steps; i++) {
        s_host[i] = (float)((double)((int)i - k_max) * ds_p);
    }
    NSData *s_data = [NSData dataWithBytes:s_host
                                    length:(size_t)n_steps * sizeof(float)];
    free(s_host);
    MPSGraphTensor *t_s = [g constantWithData:s_data
                                        shape:@[@1, @1, @(n_steps)]
                                     dataType:MPSDataTypeFloat32];

    MPSGraphTensor *px = [g
        additionWithPrimaryTensor:t_px0
                  secondaryTensor:[g multiplicationWithPrimaryTensor:t_s
                                                     secondaryTensor:t_dx
                                                                name:nil]
                             name:nil];
    MPSGraphTensor *py = [g
        additionWithPrimaryTensor:t_py0
                  secondaryTensor:[g multiplicationWithPrimaryTensor:t_s
                                                     secondaryTensor:t_dy
                                                                name:nil]
                             name:nil];
    NSArray<NSNumber *> *c_shape = @[@1, @(chunk_a * n_det), @(n_steps), @1];
    MPSGraphTensor *px4 = [g reshapeTensor:px withShape:c_shape name:nil];
    MPSGraphTensor *py4 = [g reshapeTensor:py withShape:c_shape name:nil];
    MPSGraphTensor *coords =
        [g concatTensors:@[px4, py4] dimension:3 name:nil];
    MPSGraphTensor *samp =
        [g sampleGridWithSourceTensor:t_img
                     coordinateTensor:coords
                               layout:MPSGraphTensorNamedDataLayoutNHWC
                 normalizeCoordinates:NO
                  relativeCoordinates:NO
                         alignCorners:YES
                          paddingMode:MPSGraphPaddingModeConstant
                         samplingMode:MPSGraphResizeBilinear
                        constantValue:0.0
                                 name:nil];
    MPSGraphTensor *samp3 =
        [g reshapeTensor:samp
               withShape:@[@(chunk_a), @(n_det), @(n_steps)]
                    name:nil];
    MPSGraphTensor *summed =
        [g reductionSumWithTensor:samp3 axis:2 name:nil];
    MPSGraphTensor *sum2 =
        [g reshapeTensor:summed withShape:@[@(chunk_a), @(n_det)] name:nil];
    MPSGraphTensor *t_ds = [g constantWithScalar:(double)d->ds
                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensor *out_t = [g multiplicationWithPrimaryTensor:sum2
                                               secondaryTensor:t_ds
                                                          name:nil];

    // Precompute per-chunk px0, py0, dx, dy buffers & TensorData views.
    const float *theta = (const float *)st->b_in1.contents;
    const float cx = 0.5f * (float)(W - 1u);
    const float cy = 0.5f * (float)(H - 1u);
    const float cd = 0.5f * (float)(n_det - 1u) + d->det_offset;
    const float pitch_p = d->det_pitch / d->pix_size;

    id<MTLBuffer> b_px0 = new_shared_buf((size_t)A * n_det * sizeof(float));
    id<MTLBuffer> b_py0 = new_shared_buf((size_t)A * n_det * sizeof(float));
    id<MTLBuffer> b_dx = new_shared_buf((size_t)A * sizeof(float));
    id<MTLBuffer> b_dy = new_shared_buf((size_t)A * sizeof(float));
    if (b_px0 == nil || b_py0 == nil || b_dx == nil || b_dy == nil) {
        return;
    }
    [st->mps_bufs addObjectsFromArray:@[b_px0, b_py0, b_dx, b_dy]];

    float *ppx0 = (float *)b_px0.contents;
    float *ppy0 = (float *)b_py0.contents;
    float *pdx = (float *)b_dx.contents;
    float *pdy = (float *)b_dy.contents;
    for (uint32_t a = 0u; a < A; a++) {
        float c = cosf(theta[a]);
        float sn = sinf(theta[a]);
        pdx[a] = -sn;
        pdy[a] = c;
        for (uint32_t u = 0u; u < n_det; u++) {
            float t = ((float)u - cd) * pitch_p;
            ppx0[(size_t)a * n_det + u] = fmaf(t, c, cx);
            ppy0[(size_t)a * n_det + u] = fmaf(t, sn, cy);
        }
    }

    MPSGraphTensorData *td_img =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                shape:@[@1, @(H), @(W), @1]
                                             dataType:MPSDataTypeFloat32];
    NSMutableArray *feedsArr = [NSMutableArray arrayWithCapacity:n_chunks];
    NSMutableArray *resultsArr = [NSMutableArray arrayWithCapacity:n_chunks];
    // Per-chunk buffers for clean offset-0 MPSGraphTensorData views.
    for (uint32_t ci = 0u; ci < n_chunks; ci++) {
        uint32_t a0 = ci * chunk_a;
        id<MTLBuffer> c_px0 =
            new_shared_buf((size_t)chunk_a * n_det * sizeof(float));
        id<MTLBuffer> c_py0 =
            new_shared_buf((size_t)chunk_a * n_det * sizeof(float));
        id<MTLBuffer> c_dx = new_shared_buf((size_t)chunk_a * sizeof(float));
        id<MTLBuffer> c_dy = new_shared_buf((size_t)chunk_a * sizeof(float));
        id<MTLBuffer> c_out =
            new_shared_buf((size_t)chunk_a * n_det * sizeof(float));
        if (c_px0 == nil || c_py0 == nil || c_dx == nil || c_dy == nil ||
            c_out == nil) {
            return;
        }
        memcpy(c_px0.contents, ppx0 + (size_t)a0 * n_det,
               (size_t)chunk_a * n_det * sizeof(float));
        memcpy(c_py0.contents, ppy0 + (size_t)a0 * n_det,
               (size_t)chunk_a * n_det * sizeof(float));
        memcpy(c_dx.contents, pdx + a0, (size_t)chunk_a * sizeof(float));
        memcpy(c_dy.contents, pdy + a0, (size_t)chunk_a * sizeof(float));
        [st->mps_bufs addObjectsFromArray:@[c_px0, c_py0, c_dx, c_dy, c_out]];

        MPSGraphTensorData *td_px0 = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:c_px0
                        shape:@[@(chunk_a), @(n_det), @1]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_py0 = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:c_py0
                        shape:@[@(chunk_a), @(n_det), @1]
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_dx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:c_dx
                                                    shape:@[@(chunk_a), @1, @1]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_dy =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:c_dy
                                                    shape:@[@(chunk_a), @1, @1]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:c_out
                        shape:@[@(chunk_a), @(n_det)]
                     dataType:MPSDataTypeFloat32];
        [feedsArr addObject:@{
            t_img : td_img,
            t_px0 : td_px0,
            t_py0 : td_py0,
            t_dx : td_dx,
            t_dy : td_dy,
        }];
        [resultsArr addObject:@{out_t : td_out}];
    }
    add_mpsg_cands(cands, @"mpsg", chunk_a, n_chunks, g, feedsArr, resultsArr,
                   nil, nil, nil);
}

static void build_mpsg_fbp2d_cands(tomo_vs_state *st,
                                   NSMutableArray<BMVsTomoCand *> *cands)
{
    const bm_tomo_fbp2d_desc *fd = &st->fbp_desc;
    const bm_tomo_radon2d_desc *d = &fd->geom;
    const uint32_t H = d->height, W = d->width, A = d->n_angles,
                   n_det = d->n_det;
    const uint32_t n_fft = st->n_fft;
    const uint32_t half_p1 = (n_fft >> 1u) + 1u;

    // Graph 1: FFT ramp filter sino[A, n_det] -> sino_filt[A, n_det].
    MPSGraph *g1 = [MPSGraph new];
    MPSGraphTensor *t_sino =
        [g1 placeholderWithShape:@[@(A), @(n_det)]
                        dataType:MPSDataTypeFloat32
                            name:@"sino"];
    MPSGraphTensor *s_pad =
        [g1 padTensor:t_sino
            withPaddingMode:MPSGraphPaddingModeConstant
                leftPadding:@[@0, @0]
               rightPadding:@[@0, @(n_fft - n_det)]
              constantValue:0.0
                       name:nil];
    MPSGraphFFTDescriptor *fwd_d = [MPSGraphFFTDescriptor descriptor];
    fwd_d.inverse = NO;
    fwd_d.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *inv_d = [MPSGraphFFTDescriptor descriptor];
    inv_d.inverse = YES;
    inv_d.scalingMode = MPSGraphFFTScalingModeSize;
    MPSGraphTensor *X = [g1 realToHermiteanFFTWithTensor:s_pad
                                                    axes:@[@1]
                                              descriptor:fwd_d
                                                    name:nil];
    NSData *rw_data = [NSData dataWithBytes:st->ramp_w
                                     length:(size_t)half_p1 * sizeof(float)];
    MPSGraphTensor *t_rw = [g1 constantWithData:rw_data
                                          shape:@[@1, @(half_p1)]
                                       dataType:MPSDataTypeFloat32];
    MPSGraphTensor *Xr = [g1
        multiplicationWithPrimaryTensor:[g1 realPartOfTensor:X name:nil]
                        secondaryTensor:t_rw
                                   name:nil];
    MPSGraphTensor *Xi = [g1
        multiplicationWithPrimaryTensor:[g1 imaginaryPartOfTensor:X name:nil]
                        secondaryTensor:t_rw
                                   name:nil];
    MPSGraphTensor *Y = [g1 complexTensorWithRealTensor:Xr
                                        imaginaryTensor:Xi
                                                   name:nil];
    MPSGraphTensor *sf_pad = [g1 HermiteanToRealFFTWithTensor:Y
                                                         axes:@[@1]
                                                   descriptor:inv_d
                                                         name:nil];
    MPSGraphTensor *t_sf_out = [g1 sliceTensor:sf_pad
                                     dimension:1
                                         start:0
                                        length:(NSInteger)n_det
                                          name:nil];

    st->fbp_mps_filt = new_priv_buf((size_t)A * n_det * sizeof(float));
    st->fbp_mps_acc[0] = new_priv_buf((size_t)H * W * sizeof(float));
    st->fbp_mps_acc[1] = new_priv_buf((size_t)H * W * sizeof(float));
    if (st->fbp_mps_filt == nil || st->fbp_mps_acc[0] == nil ||
        st->fbp_mps_acc[1] == nil) {
        return;
    }

    MPSGraphTensorData *td_sino =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                shape:@[@(A), @(n_det)]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_sf =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->fbp_mps_filt
                                                shape:@[@(A), @(n_det)]
                                             dataType:MPSDataTypeFloat32];
    NSArray *f1 = @[@{t_sino : td_sino}];
    NSArray *r1 = @[@{t_sf_out : td_sf}];

    // Graph 2: Chunked backprojection over chunk_a angles + running accumulate.
    const size_t bp_per_ang = (size_t)H * (size_t)W * 8u;
    if (bp_per_ang > (size_t)96u << 20) {
        return;
    }
    const uint32_t chunk_a =
        choose_chunk_divisor(A, bp_per_ang, (size_t)64u << 20);
    const uint32_t n_chunks = A / chunk_a;

    MPSGraph *g2 = [MPSGraph new];
    MPSGraphTensor *t_sf_src =
        [g2 placeholderWithShape:@[@1, @(A), @(n_det), @1]
                        dataType:MPSDataTypeFloat32
                            name:@"sf_src"];
    MPSGraphTensor *t_acc_in =
        [g2 placeholderWithShape:@[@(H), @(W)]
                        dataType:MPSDataTypeFloat32
                            name:@"acc_in"];
    MPSGraphTensor *t_cs =
        [g2 placeholderWithShape:@[@(chunk_a), @1, @1]
                        dataType:MPSDataTypeFloat32
                            name:@"cos_sc"];
    MPSGraphTensor *t_sn =
        [g2 placeholderWithShape:@[@(chunk_a), @1, @1]
                        dataType:MPSDataTypeFloat32
                            name:@"sin_sc"];
    MPSGraphTensor *t_aidx =
        [g2 placeholderWithShape:@[@(chunk_a), @1, @1]
                        dataType:MPSDataTypeFloat32
                            name:@"aidx"];

    float *dx_h = (float *)malloc((size_t)W * sizeof(float));
    float *dy_h = (float *)malloc((size_t)H * sizeof(float));
    if (dx_h == NULL || dy_h == NULL) {
        free(dx_h);
        free(dy_h);
        return;
    }
    const float cx = 0.5f * (float)(W - 1u);
    const float cy = 0.5f * (float)(H - 1u);
    for (uint32_t x = 0u; x < W; x++) {
        dx_h[x] = (float)x - cx;
    }
    for (uint32_t y = 0u; y < H; y++) {
        dy_h[y] = (float)y - cy;
    }
    MPSGraphTensor *t_dxv = [g2
        constantWithData:[NSData dataWithBytes:dx_h
                                        length:(size_t)W * sizeof(float)]
                   shape:@[@1, @1, @(W)]
                dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_dyv = [g2
        constantWithData:[NSData dataWithBytes:dy_h
                                        length:(size_t)H * sizeof(float)]
                   shape:@[@1, @(H), @1]
                dataType:MPSDataTypeFloat32];
    free(dx_h);
    free(dy_h);

    const float cd = 0.5f * (float)(n_det - 1u) + d->det_offset;
    const float max_u = (float)(n_det - 1u);
    const float scale = fd->bp_scale > 0.0f
                            ? fd->bp_scale
                            : (float)(TOMO_VS_PI / (double)A);
    MPSGraphTensor *t_cd =
        [g2 constantWithScalar:(double)cd dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_zero =
        [g2 constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_maxu =
        [g2 constantWithScalar:(double)max_u dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_sc =
        [g2 constantWithScalar:(double)scale dataType:MPSDataTypeFloat32];

    MPSGraphTensor *uf = [g2
        additionWithPrimaryTensor:[g2 multiplicationWithPrimaryTensor:t_dxv
                                                      secondaryTensor:t_cs
                                                                 name:nil]
                  secondaryTensor:[g2
                                      additionWithPrimaryTensor:
                                          [g2 multiplicationWithPrimaryTensor:
                                                  t_dyv
                                                              secondaryTensor:
                                                                  t_sn
                                                                         name:
                                                                             nil]
                                                secondaryTensor:t_cd
                                                           name:nil]
                             name:nil];
    MPSGraphTensor *vf = [g2 broadcastTensor:t_aidx
                                     toShape:@[@(chunk_a), @(H), @(W)]
                                        name:nil];
    NSArray<NSNumber *> *c_shape = @[@1, @(chunk_a * H), @(W), @1];
    MPSGraphTensor *u4 = [g2 reshapeTensor:uf withShape:c_shape name:nil];
    MPSGraphTensor *v4 = [g2 reshapeTensor:vf withShape:c_shape name:nil];
    MPSGraphTensor *coords =
        [g2 concatTensors:@[u4, v4] dimension:3 name:nil];
    MPSGraphTensor *samp =
        [g2 sampleGridWithSourceTensor:t_sf_src
                      coordinateTensor:coords
                                layout:MPSGraphTensorNamedDataLayoutNHWC
                  normalizeCoordinates:NO
                   relativeCoordinates:NO
                          alignCorners:YES
                           paddingMode:MPSGraphPaddingModeConstant
                          samplingMode:MPSGraphResizeBilinear
                         constantValue:0.0
                                  name:nil];
    MPSGraphTensor *samp3 =
        [g2 reshapeTensor:samp withShape:@[@(chunk_a), @(H), @(W)] name:nil];
    MPSGraphTensor *ge0 =
        [g2 greaterThanOrEqualToWithPrimaryTensor:uf
                                  secondaryTensor:t_zero
                                             name:nil];
    MPSGraphTensor *leM =
        [g2 lessThanOrEqualToWithPrimaryTensor:uf
                               secondaryTensor:t_maxu
                                          name:nil];
    MPSGraphTensor *inb =
        [g2 logicalANDWithPrimaryTensor:ge0 secondaryTensor:leM name:nil];
    MPSGraphTensor *masked = [g2 selectWithPredicateTensor:inb
                                       truePredicateTensor:samp3
                                      falsePredicateTensor:t_zero
                                                      name:nil];
    MPSGraphTensor *part_sum =
        [g2 reductionSumWithTensor:masked axis:0 name:nil];
    MPSGraphTensor *part2 =
        [g2 reshapeTensor:part_sum withShape:@[@(H), @(W)] name:nil];
    MPSGraphTensor *part_sc = [g2 multiplicationWithPrimaryTensor:part2
                                                  secondaryTensor:t_sc
                                                             name:nil];
    MPSGraphTensor *t_acc_out =
        [g2 additionWithPrimaryTensor:t_acc_in
                      secondaryTensor:part_sc
                                 name:nil];

    const float *theta = (const float *)st->b_in1.contents;
    const float inv_p = d->pix_size / d->det_pitch;
    MPSGraphTensorData *td_sf4 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->fbp_mps_filt
                                                shape:@[@1, @(A), @(n_det), @1]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_acc0 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->fbp_mps_acc[0]
                                                shape:@[@(H), @(W)]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_acc1 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->fbp_mps_acc[1]
                                                shape:@[@(H), @(W)]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_final =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out
                                                shape:@[@(H), @(W)]
                                             dataType:MPSDataTypeFloat32];

    NSMutableArray *f2 = [NSMutableArray arrayWithCapacity:n_chunks];
    NSMutableArray *r2 = [NSMutableArray arrayWithCapacity:n_chunks];
    for (uint32_t ci = 0u; ci < n_chunks; ci++) {
        uint32_t a0 = ci * chunk_a;
        id<MTLBuffer> b_cs = new_shared_buf((size_t)chunk_a * sizeof(float));
        id<MTLBuffer> b_sn = new_shared_buf((size_t)chunk_a * sizeof(float));
        id<MTLBuffer> b_ai = new_shared_buf((size_t)chunk_a * sizeof(float));
        if (b_cs == nil || b_sn == nil || b_ai == nil) {
            return;
        }
        for (uint32_t k = 0u; k < chunk_a; k++) {
            ((float *)b_cs.contents)[k] = cosf(theta[a0 + k]) * inv_p;
            ((float *)b_sn.contents)[k] = sinf(theta[a0 + k]) * inv_p;
            ((float *)b_ai.contents)[k] = (float)(a0 + k);
        }
        [st->mps_bufs addObjectsFromArray:@[b_cs, b_sn, b_ai]];
        MPSGraphTensorData *td_cs =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:b_cs
                                                    shape:@[@(chunk_a), @1, @1]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_sn =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:b_sn
                                                    shape:@[@(chunk_a), @1, @1]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_ai =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:b_ai
                                                    shape:@[@(chunk_a), @1, @1]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *ain = ((ci & 1u) == 0u) ? td_acc0 : td_acc1;
        MPSGraphTensorData *aout =
            (ci + 1u == n_chunks) ? td_final
                                  : (((ci & 1u) == 0u) ? td_acc1 : td_acc0);
        [f2 addObject:@{
            t_sf_src : td_sf4,
            t_acc_in : ain,
            t_cs : td_cs,
            t_sn : td_sn,
            t_aidx : td_ai,
        }];
        [r2 addObject:@{t_acc_out : aout}];
    }
    add_mpsg_cands(cands, @"mpsg", chunk_a, n_chunks, g1, f1, r1, g2, f2, r2);
}

static void build_mpsg_tv3d_cands(tomo_vs_state *st,
                                  NSMutableArray<BMVsTomoCand *> *cands)
{
    const bm_tomo_tv_desc *d = &st->tv_desc;
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const size_t vol_bytes =
        (size_t)nz * (size_t)ny * (size_t)nx * sizeof(float);
    NSArray<NSNumber *> *vsh = @[@(nz), @(ny), @(nx)];

    // Pre-allocate ping-pong buffers in Private memory (zero CPU bounce).
    st->tv_mps_u[0] = new_priv_buf(vol_bytes);
    st->tv_mps_u[1] = new_priv_buf(vol_bytes);
    st->tv_mps_ubar = new_priv_buf(vol_bytes);
    st->tv_mps_px[0] = new_priv_buf(vol_bytes);
    st->tv_mps_px[1] = new_priv_buf(vol_bytes);
    st->tv_mps_py[0] = new_priv_buf(vol_bytes);
    st->tv_mps_py[1] = new_priv_buf(vol_bytes);
    st->tv_mps_pz[0] = new_priv_buf(vol_bytes);
    st->tv_mps_pz[1] = new_priv_buf(vol_bytes);
    if (st->tv_mps_u[0] == nil || st->tv_mps_u[1] == nil ||
        st->tv_mps_ubar == nil || st->tv_mps_px[0] == nil ||
        st->tv_mps_px[1] == nil || st->tv_mps_py[0] == nil ||
        st->tv_mps_py[1] == nil || st->tv_mps_pz[0] == nil ||
        st->tv_mps_pz[1] == nil) {
        return;
    }

    // Graph 1: Dual step (u_bar, px_in, py_in, pz_in, sigma) -> (px_o, py_o, pz_o).
    MPSGraph *g1 = [MPSGraph new];
    MPSGraphTensor *t_ub =
        [g1 placeholderWithShape:vsh dataType:MPSDataTypeFloat32 name:@"ubar"];
    MPSGraphTensor *t_pxi =
        [g1 placeholderWithShape:vsh dataType:MPSDataTypeFloat32 name:@"pxi"];
    MPSGraphTensor *t_pyi =
        [g1 placeholderWithShape:vsh dataType:MPSDataTypeFloat32 name:@"pyi"];
    MPSGraphTensor *t_pzi =
        [g1 placeholderWithShape:vsh dataType:MPSDataTypeFloat32 name:@"pzi"];
    MPSGraphTensor *t_sig =
        [g1 placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"sig"];

    MPSGraphTensor *gx = [g1
        padTensor:[g1 subtractionWithPrimaryTensor:[g1 sliceTensor:t_ub
                                                         dimension:2
                                                             start:1
                                                            length:(NSInteger)(nx - 1u)
                                                              name:nil]
                                   secondaryTensor:[g1 sliceTensor:t_ub
                                                         dimension:2
                                                             start:0
                                                            length:(NSInteger)(nx - 1u)
                                                              name:nil]
                                              name:nil]
        withPaddingMode:MPSGraphPaddingModeConstant
            leftPadding:@[@0, @0, @0]
           rightPadding:@[@0, @0, @1]
          constantValue:0.0
                   name:nil];
    MPSGraphTensor *gy = [g1
        padTensor:[g1 subtractionWithPrimaryTensor:[g1 sliceTensor:t_ub
                                                         dimension:1
                                                             start:1
                                                            length:(NSInteger)(ny - 1u)
                                                              name:nil]
                                   secondaryTensor:[g1 sliceTensor:t_ub
                                                         dimension:1
                                                             start:0
                                                            length:(NSInteger)(ny - 1u)
                                                              name:nil]
                                              name:nil]
        withPaddingMode:MPSGraphPaddingModeConstant
            leftPadding:@[@0, @0, @0]
           rightPadding:@[@0, @1, @0]
          constantValue:0.0
                   name:nil];
    MPSGraphTensor *gz = [g1
        padTensor:[g1 subtractionWithPrimaryTensor:[g1 sliceTensor:t_ub
                                                         dimension:0
                                                             start:1
                                                            length:(NSInteger)(nz - 1u)
                                                              name:nil]
                                   secondaryTensor:[g1 sliceTensor:t_ub
                                                         dimension:0
                                                             start:0
                                                            length:(NSInteger)(nz - 1u)
                                                              name:nil]
                                              name:nil]
        withPaddingMode:MPSGraphPaddingModeConstant
            leftPadding:@[@0, @0, @0]
           rightPadding:@[@1, @0, @0]
          constantValue:0.0
                   name:nil];

    MPSGraphTensor *qx = [g1
        additionWithPrimaryTensor:t_pxi
                  secondaryTensor:[g1 multiplicationWithPrimaryTensor:t_sig
                                                      secondaryTensor:gx
                                                                 name:nil]
                             name:nil];
    MPSGraphTensor *qy = [g1
        additionWithPrimaryTensor:t_pyi
                  secondaryTensor:[g1 multiplicationWithPrimaryTensor:t_sig
                                                      secondaryTensor:gy
                                                                 name:nil]
                             name:nil];
    MPSGraphTensor *qz = [g1
        additionWithPrimaryTensor:t_pzi
                  secondaryTensor:[g1 multiplicationWithPrimaryTensor:t_sig
                                                      secondaryTensor:gz
                                                                 name:nil]
                             name:nil];
    MPSGraphTensor *n2 = [g1
        additionWithPrimaryTensor:
            [g1 additionWithPrimaryTensor:[g1 squareWithTensor:qx name:nil]
                          secondaryTensor:[g1 squareWithTensor:qy name:nil]
                                     name:nil]
                  secondaryTensor:[g1 squareWithTensor:qz name:nil]
                             name:nil];
    MPSGraphTensor *norm = [g1 squareRootWithTensor:n2 name:nil];
    MPSGraphTensor *t_lam =
        [g1 constantWithScalar:(double)d->lambda dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_one =
        [g1 constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_eps =
        [g1 constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ratio = [g1
        divisionWithPrimaryTensor:t_lam
                  secondaryTensor:[g1 maximumWithPrimaryTensor:norm
                                               secondaryTensor:t_eps
                                                          name:nil]
                             name:nil];
    MPSGraphTensor *sc = [g1
        selectWithPredicateTensor:[g1 greaterThanWithPrimaryTensor:norm
                                                   secondaryTensor:t_lam
                                                              name:nil]
              truePredicateTensor:ratio
             falsePredicateTensor:t_one
                             name:nil];
    MPSGraphTensor *t_pxo =
        [g1 multiplicationWithPrimaryTensor:qx secondaryTensor:sc name:nil];
    MPSGraphTensor *t_pyo =
        [g1 multiplicationWithPrimaryTensor:qy secondaryTensor:sc name:nil];
    MPSGraphTensor *t_pzo =
        [g1 multiplicationWithPrimaryTensor:qz secondaryTensor:sc name:nil];

    // Graph 2: Primal + extrapolation step.
    MPSGraph *g2 = [MPSGraph new];
    MPSGraphTensor *t_f =
        [g2 placeholderWithShape:vsh dataType:MPSDataTypeFloat32 name:@"f"];
    MPSGraphTensor *t_ui =
        [g2 placeholderWithShape:vsh dataType:MPSDataTypeFloat32 name:@"ui"];
    MPSGraphTensor *t_px2 =
        [g2 placeholderWithShape:vsh dataType:MPSDataTypeFloat32 name:@"px"];
    MPSGraphTensor *t_py2 =
        [g2 placeholderWithShape:vsh dataType:MPSDataTypeFloat32 name:@"py"];
    MPSGraphTensor *t_pz2 =
        [g2 placeholderWithShape:vsh dataType:MPSDataTypeFloat32 name:@"pz"];
    MPSGraphTensor *t_tau =
        [g2 placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"tau"];
    MPSGraphTensor *t_inv =
        [g2 placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"inv"];
    MPSGraphTensor *t_th =
        [g2 placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"th"];

    MPSGraphTensor *pxv = [g2 sliceTensor:t_px2
                                dimension:2
                                    start:0
                                   length:(NSInteger)(nx - 1u)
                                     name:nil];
    MPSGraphTensor *dx = [g2
        subtractionWithPrimaryTensor:[g2 padTensor:pxv
                                         withPaddingMode:MPSGraphPaddingModeConstant
                                             leftPadding:@[@0, @0, @0]
                                            rightPadding:@[@0, @0, @1]
                                           constantValue:0.0
                                                    name:nil]
                     secondaryTensor:[g2 padTensor:pxv
                                         withPaddingMode:MPSGraphPaddingModeConstant
                                             leftPadding:@[@0, @0, @1]
                                            rightPadding:@[@0, @0, @0]
                                           constantValue:0.0
                                                    name:nil]
                                name:nil];
    MPSGraphTensor *pyv = [g2 sliceTensor:t_py2
                                dimension:1
                                    start:0
                                   length:(NSInteger)(ny - 1u)
                                     name:nil];
    MPSGraphTensor *dy = [g2
        subtractionWithPrimaryTensor:[g2 padTensor:pyv
                                         withPaddingMode:MPSGraphPaddingModeConstant
                                             leftPadding:@[@0, @0, @0]
                                            rightPadding:@[@0, @1, @0]
                                           constantValue:0.0
                                                    name:nil]
                     secondaryTensor:[g2 padTensor:pyv
                                         withPaddingMode:MPSGraphPaddingModeConstant
                                             leftPadding:@[@0, @1, @0]
                                            rightPadding:@[@0, @0, @0]
                                           constantValue:0.0
                                                    name:nil]
                                name:nil];
    MPSGraphTensor *pzv = [g2 sliceTensor:t_pz2
                                dimension:0
                                    start:0
                                   length:(NSInteger)(nz - 1u)
                                     name:nil];
    MPSGraphTensor *dz = [g2
        subtractionWithPrimaryTensor:[g2 padTensor:pzv
                                         withPaddingMode:MPSGraphPaddingModeConstant
                                             leftPadding:@[@0, @0, @0]
                                            rightPadding:@[@1, @0, @0]
                                           constantValue:0.0
                                                    name:nil]
                     secondaryTensor:[g2 padTensor:pzv
                                         withPaddingMode:MPSGraphPaddingModeConstant
                                             leftPadding:@[@1, @0, @0]
                                            rightPadding:@[@0, @0, @0]
                                           constantValue:0.0
                                                    name:nil]
                                name:nil];
    MPSGraphTensor *div_f = [g2
        additionWithPrimaryTensor:[g2 additionWithPrimaryTensor:dx
                                                secondaryTensor:dy
                                                           name:nil]
                  secondaryTensor:[g2 additionWithPrimaryTensor:dz
                                                secondaryTensor:t_f
                                                           name:nil]
                             name:nil];
    MPSGraphTensor *t_uo = [g2
        multiplicationWithPrimaryTensor:
            [g2 additionWithPrimaryTensor:t_ui
                          secondaryTensor:[g2 multiplicationWithPrimaryTensor:t_tau
                                                              secondaryTensor:div_f
                                                                         name:nil]
                                     name:nil]
                        secondaryTensor:t_inv
                                   name:nil];
    MPSGraphTensor *t_ubo = [g2
        additionWithPrimaryTensor:t_uo
                  secondaryTensor:
                      [g2 multiplicationWithPrimaryTensor:t_th
                                          secondaryTensor:
                                              [g2 subtractionWithPrimaryTensor:t_uo
                                                               secondaryTensor:t_ui
                                                                          name:nil]
                                                     name:nil]
                             name:nil];

    // Pre-build per-iteration step-size buffers and ping-pong TensorData views.
    const double l2 =
        4.0 * (double)((nx > 1u ? 1u : 0u) + (ny > 1u ? 1u : 0u) +
                       (nz > 1u ? 1u : 0u));
    const double def_s = l2 > 0.0 ? (0.99 / sqrt(l2)) : 0.5;
    float tau = d->tau > 0.0f ? d->tau : (float)def_s;
    float sigma = d->sigma > 0.0f ? d->sigma : (float)def_s;
    float theta = d->theta > 0.0f ? d->theta : 1.0f;

    MPSGraphTensorData *td_f =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                shape:vsh
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_u_out_final =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out
                                                shape:vsh
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_u[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->tv_mps_u[0]
                                                shape:vsh
                                             dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->tv_mps_u[1]
                                                shape:vsh
                                             dataType:MPSDataTypeFloat32],
    };
    MPSGraphTensorData *td_ubar =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->tv_mps_ubar
                                                shape:vsh
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_px[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->tv_mps_px[0]
                                                shape:vsh
                                             dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->tv_mps_px[1]
                                                shape:vsh
                                             dataType:MPSDataTypeFloat32],
    };
    MPSGraphTensorData *td_py[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->tv_mps_py[0]
                                                shape:vsh
                                             dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->tv_mps_py[1]
                                                shape:vsh
                                             dataType:MPSDataTypeFloat32],
    };
    MPSGraphTensorData *td_pz[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->tv_mps_pz[0]
                                                shape:vsh
                                             dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->tv_mps_pz[1]
                                                shape:vsh
                                             dataType:MPSDataTypeFloat32],
    };

    NSMutableArray *f1 = [NSMutableArray arrayWithCapacity:d->n_iters];
    NSMutableArray *r1 = [NSMutableArray arrayWithCapacity:d->n_iters];
    NSMutableArray *f2 = [NSMutableArray arrayWithCapacity:d->n_iters];
    NSMutableArray *r2 = [NSMutableArray arrayWithCapacity:d->n_iters];
    for (uint32_t it = 0u; it < d->n_iters; it++) {
        float cur_sigma = sigma;
        float cur_tau = tau;
        float cur_inv = 1.0f / (1.0f + cur_tau);
        float cur_theta = theta;
        float next_tau = tau, next_sigma = sigma;
        if (d->accelerated != 0u) {
            cur_theta = 1.0f / sqrtf(1.0f + 2.0f * cur_tau);
            next_tau = cur_theta * cur_tau;
            next_sigma = cur_sigma / cur_theta;
        }
        id<MTLBuffer> bs = new_shared_buf(sizeof(float));
        id<MTLBuffer> bt = new_shared_buf(sizeof(float));
        id<MTLBuffer> bi = new_shared_buf(sizeof(float));
        id<MTLBuffer> bth = new_shared_buf(sizeof(float));
        if (bs == nil || bt == nil || bi == nil || bth == nil) {
            return;
        }
        *(float *)bs.contents = cur_sigma;
        *(float *)bt.contents = cur_tau;
        *(float *)bi.contents = cur_inv;
        *(float *)bth.contents = cur_theta;
        [st->mps_bufs addObjectsFromArray:@[bs, bt, bi, bth]];

        MPSGraphTensorData *td_sig =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bs
                                                    shape:@[@1]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_tau =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bt
                                                    shape:@[@1]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_inv =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bi
                                                    shape:@[@1]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_th =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bth
                                                    shape:@[@1]
                                                 dataType:MPSDataTypeFloat32];
        uint32_t p_in = it & 1u;
        uint32_t p_out = p_in ^ 1u;
        MPSGraphTensorData *ub_in = (it == 0u) ? td_f : td_ubar;
        MPSGraphTensorData *u_in = (it == 0u) ? td_f : td_u[p_in];
        MPSGraphTensorData *u_out =
            (it + 1u == d->n_iters) ? td_u_out_final : td_u[p_out];

        [f1 addObject:@{
            t_ub : ub_in,
            t_pxi : td_px[p_in],
            t_pyi : td_py[p_in],
            t_pzi : td_pz[p_in],
            t_sig : td_sig,
        }];
        [r1 addObject:@{
            t_pxo : td_px[p_out],
            t_pyo : td_py[p_out],
            t_pzo : td_pz[p_out],
        }];
        [f2 addObject:@{
            t_f : td_f,
            t_ui : u_in,
            t_px2 : td_px[p_out],
            t_py2 : td_py[p_out],
            t_pz2 : td_pz[p_out],
            t_tau : td_tau,
            t_inv : td_inv,
            t_th : td_th,
        }];
        [r2 addObject:@{
            t_uo : u_out,
            t_ubo : td_ubar,
        }];
        tau = next_tau;
        sigma = next_sigma;
        theta = cur_theta;
    }
    add_mpsg_cands(cands, @"mpsg", 1u, d->n_iters, g1, f1, r1, g2, f2, r2);
}

// ---------------------------------------------------------------------------
// Dispatch Helpers (Ours & Candidates)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(tomo_vs_state *st)
{
    switch (st->which) {
    case TOMO_VS_RADON2D_GPU:
        return bm_gpu_tomo_radon2d_f32(
            st->eng, &st->radon_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_out, NULL);
    case TOMO_VS_FBP2D_GPU:
        return bm_gpu_tomo_fbp2d_f32(
            st->eng, &st->fbp_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_out, NULL);
    case TOMO_VS_SIRT2D_GPU:
        return bm_gpu_tomo_sirt2d_f32(
            st->eng, &st->sirt_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_out, NULL);
    case TOMO_VS_FDK3D_GPU:
    case TOMO_VS_FDK3D_HETERO:
        return bm_gpu_tomo_fdk3d_f32(
            st->eng, &st->fdk_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_out, NULL);
    case TOMO_VS_TV3D_GPU:
        return bm_gpu_tomo_tv_denoise_f32(
            st->eng, &st->tv_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_out, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_cand_once(tomo_vs_state *st, BMVsTomoCand *cand,
                               int use_event)
{
    if (cand.kind == TOMO_CAND_MPSGRAPH) {
        @autoreleasepool {
            @try {
                MPSCommandBuffer *mcb = [MPSCommandBuffer
                    commandBufferFromCommandQueue:g_tomo_vs_queue];
                if (mcb == nil) {
                    return BM_ERR_METAL;
                }
                if (st->which == TOMO_VS_RADON2D_GPU) {
                    for (uint32_t ci = 0u; ci < cand.numChunks; ci++) {
                        if (cand.useExec) {
                            [cand.exec1 encodeToCommandBuffer:mcb
                                                  inputsArray:cand.execIn1Arr[ci]
                                                 resultsArray:cand.execOut1Arr[ci]
                                          executionDescriptor:nil];
                        } else {
                            [cand.graph1 encodeToCommandBuffer:mcb
                                                         feeds:cand.feeds1Arr[ci]
                                              targetOperations:nil
                                             resultsDictionary:cand.results1Arr[ci]
                                           executionDescriptor:cand.execDesc];
                        }
                    }
                    // Blit chunks into contiguous st->b_out inside the same CB.
                    id<MTLBlitCommandEncoder> blit = [mcb blitCommandEncoder];
                    size_t cbytes = (size_t)cand.chunkA *
                                    (size_t)st->radon_desc.n_det * sizeof(float);
                    for (uint32_t ci = 0u; ci < cand.numChunks; ci++) {
                        MPSGraphTensorData *td =
                            cand.results1Arr[ci].allValues.firstObject;
                        // Retrieve the chunk buffer stored at mps_bufs[4 + ci*5 + 4].
                        id<MTLBuffer> src_b =
                            st->mps_bufs[(NSUInteger)(4u + ci * 5u + 4u)];
                        (void)td;
                        [blit copyFromBuffer:src_b
                                sourceOffset:0u
                                    toBuffer:st->b_out
                           destinationOffset:(NSUInteger)ci * cbytes
                                        size:cbytes];
                    }
                    [blit endEncoding];
                } else if (st->which == TOMO_VS_FBP2D_GPU) {
                    // Zero initial accumulator inside the same CB.
                    id<MTLBlitCommandEncoder> blit = [mcb blitCommandEncoder];
                    [blit fillBuffer:st->fbp_mps_acc[0]
                               range:NSMakeRange(0u, st->fbp_mps_acc[0].length)
                               value:0u];
                    [blit endEncoding];
                    if (cand.useExec) {
                        [cand.exec1 encodeToCommandBuffer:mcb
                                              inputsArray:cand.execIn1Arr[0]
                                             resultsArray:cand.execOut1Arr[0]
                                      executionDescriptor:nil];
                        for (uint32_t ci = 0u; ci < cand.numChunks; ci++) {
                            [cand.exec2 encodeToCommandBuffer:mcb
                                                  inputsArray:cand.execIn2Arr[ci]
                                                 resultsArray:cand.execOut2Arr[ci]
                                          executionDescriptor:nil];
                        }
                    } else {
                        [cand.graph1 encodeToCommandBuffer:mcb
                                                     feeds:cand.feeds1Arr[0]
                                          targetOperations:nil
                                         resultsDictionary:cand.results1Arr[0]
                                       executionDescriptor:cand.execDesc];
                        for (uint32_t ci = 0u; ci < cand.numChunks; ci++) {
                            [cand.graph2 encodeToCommandBuffer:mcb
                                                         feeds:cand.feeds2Arr[ci]
                                              targetOperations:nil
                                             resultsDictionary:cand.results2Arr[ci]
                                           executionDescriptor:cand.execDesc];
                        }
                    }
                } else if (st->which == TOMO_VS_TV3D_GPU) {
                    // Zero initial dual fields inside the same CB.
                    id<MTLBlitCommandEncoder> blit = [mcb blitCommandEncoder];
                    [blit fillBuffer:st->tv_mps_px[0]
                               range:NSMakeRange(0u, st->tv_mps_px[0].length)
                               value:0u];
                    [blit fillBuffer:st->tv_mps_py[0]
                               range:NSMakeRange(0u, st->tv_mps_py[0].length)
                               value:0u];
                    [blit fillBuffer:st->tv_mps_pz[0]
                               range:NSMakeRange(0u, st->tv_mps_pz[0].length)
                               value:0u];
                    [blit endEncoding];
                    for (uint32_t it = 0u; it < cand.numChunks; it++) {
                        if (cand.useExec) {
                            [cand.exec1 encodeToCommandBuffer:mcb
                                                  inputsArray:cand.execIn1Arr[it]
                                                 resultsArray:cand.execOut1Arr[it]
                                          executionDescriptor:nil];
                            [cand.exec2 encodeToCommandBuffer:mcb
                                                  inputsArray:cand.execIn2Arr[it]
                                                 resultsArray:cand.execOut2Arr[it]
                                          executionDescriptor:nil];
                        } else {
                            [cand.graph1 encodeToCommandBuffer:mcb
                                                         feeds:cand.feeds1Arr[it]
                                              targetOperations:nil
                                             resultsDictionary:cand.results1Arr[it]
                                           executionDescriptor:cand.execDesc];
                            [cand.graph2 encodeToCommandBuffer:mcb
                                                         feeds:cand.feeds2Arr[it]
                                              targetOperations:nil
                                             resultsDictionary:cand.results2Arr[it]
                                           executionDescriptor:cand.execDesc];
                        }
                    }
                }
                return wait_cb_vs(mcb, use_event);
            } @catch (NSException *ex) {
                (void)ex;
                return BM_ERR_METAL;
            }
        }
    }
    const uint32_t n_parts =
        cand.kind == TOMO_CAND_CPU_1T ? 1u : TOMO_VS_GCD_PARTS;
    switch (st->which) {
    case TOMO_VS_RADON2D_GPU:
        base_radon2d_gcd(st, n_parts);
        return BM_OK;
    case TOMO_VS_FBP2D_GPU:
        base_fbp2d_vdsp_gcd(st, n_parts);
        return BM_OK;
    case TOMO_VS_SIRT2D_GPU:
        base_sirt2d_gcd(st, n_parts);
        return BM_OK;
    case TOMO_VS_FDK3D_GPU:
    case TOMO_VS_FDK3D_HETERO:
        base_fdk3d_vdsp_gcd(st, n_parts);
        return BM_OK;
    case TOMO_VS_TV3D_GPU:
        base_tv3d_gcd(st, n_parts);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status trial_cand(tomo_vs_state *st, BMVsTomoCand *cand,
                            int use_event, double *med_ns_out)
{
    uint64_t t_w0 = bm_cpu_now_ns();
    for (int w = 0; w < 2; w++) {
        bm_status rc = run_cand_once(st, cand, use_event);
        if (rc != BM_OK) {
            return rc;
        }
        if (bm_cpu_now_ns() - t_w0 >= TOMO_VS_TRIAL_WARM_NS) {
            break;
        }
    }
    double samp[TOMO_VS_TRIAL_SAMPLES];
    int n_samp = TOMO_VS_TRIAL_SAMPLES;
    for (int i = 0; i < n_samp; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event);
        uint64_t dt = bm_cpu_now_ns() - t0;
        if (rc != BM_OK) {
            return rc;
        }
        samp[i] = (double)dt;
        // Avoid excessive prepare time when a single baseline call is > 250 ms.
        if (i == 0 && dt > 250000000ull) {
            n_samp = 3;
        }
    }
    *med_ns_out = median_double(samp, n_samp);
    return BM_OK;
}

static bm_status tomo_vs_sample(void *state, int side, uint32_t calls,
                                uint64_t *ns)
{
    tomo_vs_state *st = (tomo_vs_state *)state;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status rc =
            side == VS_OURS
                ? run_ours_once(st)
                : run_cand_once(st, st->winner, st->winner.useEvent);
        if (rc != BM_OK) {
            return rc;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Independent 100%-Element Pure-Double Reference & Strict && Verification
// ---------------------------------------------------------------------------

typedef struct tomo_vs_ref {
    double *out;
    size_t count;
    double tol_rel;
    double tol_abs;
} tomo_vs_ref;

static int build_tomo_ref(tomo_vs_state *st, tomo_vs_ref *ref)
{
    memset(ref, 0, sizeof *ref);
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const uint32_t parts = TOMO_VS_GCD_PARTS;

    if (st->which == TOMO_VS_RADON2D_GPU) {
        const bm_tomo_radon2d_desc *d = &st->radon_desc;
        size_t hw = (size_t)d->height * (size_t)d->width;
        size_t n = (size_t)d->n_angles * (size_t)d->n_det;
        double *im64 = (double *)malloc(hw * sizeof(double));
        double *out = (double *)malloc(n * sizeof(double));
        if (im64 == NULL || out == NULL) {
            free(im64);
            free(out);
            return 0;
        }
        const float *im32 = (const float *)st->o_in0.contents;
        const float *theta = (const float *)st->o_in1.contents;
        for (size_t i = 0u; i < hw; i++) {
            im64[i] = (double)im32[i];
        }
        const double cx = 0.5 * (double)(d->width - 1u);
        const double cy = 0.5 * (double)(d->height - 1u);
        const double cd = 0.5 * (double)(d->n_det - 1u) + (double)d->det_offset;
        const double pitch_p = (double)d->det_pitch / (double)d->pix_size;
        const double ds_p = (double)d->ds / (double)d->pix_size;
        dispatch_apply(parts, q, ^(size_t tid) {
          uint32_t a0 = (uint32_t)(((uint64_t)tid * d->n_angles) / parts);
          uint32_t a1 =
              (uint32_t)(((uint64_t)(tid + 1u) * d->n_angles) / parts);
          for (uint32_t a = a0; a < a1; a++) {
              double c = cos((double)theta[a]);
              double sn = sin((double)theta[a]);
              double *row = out + (size_t)a * d->n_det;
              for (uint32_t u = 0u; u < d->n_det; u++) {
                  double t = ((double)u - cd) * pitch_p;
                  row[u] = ref_radon_ray_f64(im64, d->width, d->height, cx, cy,
                                             c, sn, t, ds_p, (double)d->ds, 0);
              }
          }
        });
        free(im64);
        ref->out = out;
        ref->count = n;
        ref->tol_rel = 3e-4;
        ref->tol_abs = 5e-4;
        return 1;
    }

    if (st->which == TOMO_VS_FBP2D_GPU) {
        const bm_tomo_fbp2d_desc *fd = &st->fbp_desc;
        const bm_tomo_radon2d_desc *g = &fd->geom;
        size_t ad = (size_t)g->n_angles * (size_t)g->n_det;
        size_t hw = (size_t)g->height * (size_t)g->width;
        double *sf = (double *)malloc(ad * sizeof(double));
        double *out = (double *)malloc(hw * sizeof(double));
        if (sf == NULL || out == NULL) {
            free(sf);
            free(out);
            return 0;
        }
        const float *sino = (const float *)st->o_in0.contents;
        const float *theta = (const float *)st->o_in1.contents;
        const uint32_t n_fft = st->n_fft;
        const uint32_t half = n_fft >> 1u;

        __block int ref_oom = 0;
        dispatch_apply(parts, q, ^(size_t tid) {
          uint32_t a0 = (uint32_t)(((uint64_t)tid * g->n_angles) / parts);
          uint32_t a1 =
              (uint32_t)(((uint64_t)(tid + 1u) * g->n_angles) / parts);
          double *re = (double *)malloc((size_t)n_fft * sizeof(double));
          double *im = (double *)malloc((size_t)n_fft * sizeof(double));
          if (re == NULL || im == NULL) {
              __atomic_store_n(&ref_oom, 1, __ATOMIC_RELAXED);
              free(re);
              free(im);
              return;
          }
          for (uint32_t a = a0; a < a1; a++) {
              const float *sr = sino + (size_t)a * g->n_det;
              double *dr = sf + (size_t)a * g->n_det;
              for (uint32_t u = 0u; u < g->n_det; u++) {
                  re[u] = (double)sr[u];
                  im[u] = 0.0;
              }
              for (uint32_t u = g->n_det; u < n_fft; u++) {
                  re[u] = 0.0;
                  im[u] = 0.0;
              }
              fft_c128_inplace(re, im, n_fft, 0);
              for (uint32_t k = 0u; k <= half; k++) {
                  double w = ramp_weight_f64(fd->filter, k, n_fft,
                                             (double)g->det_pitch,
                                             (double)fd->cutoff);
                  re[k] *= w;
                  im[k] *= w;
                  if (k > 0u && k < half) {
                      re[n_fft - k] *= w;
                      im[n_fft - k] *= w;
                  }
              }
              fft_c128_inplace(re, im, n_fft, 1);
              for (uint32_t u = 0u; u < g->n_det; u++) {
                  dr[u] = re[u];
              }
          }
          free(re);
          free(im);
        });
        if (__atomic_load_n(&ref_oom, __ATOMIC_RELAXED) != 0) {
            free(sf);
            free(out);
            return 0;
        }

        const double cx = 0.5 * (double)(g->width - 1u);
        const double cy = 0.5 * (double)(g->height - 1u);
        const double cd = 0.5 * (double)(g->n_det - 1u) + (double)g->det_offset;
        const double inv_p = (double)g->pix_size / (double)g->det_pitch;
        const double scale = fd->bp_scale > 0.0f
                                 ? (double)fd->bp_scale
                                 : (TOMO_VS_PI / (double)g->n_angles);
        double *cs64 = (double *)malloc((size_t)g->n_angles * 2u * sizeof(double));
        if (cs64 == NULL) {
            free(sf);
            free(out);
            return 0;
        }
        for (uint32_t a = 0u; a < g->n_angles; a++) {
            cs64[2u * a] = cos((double)theta[a]) * inv_p;
            cs64[2u * a + 1u] = sin((double)theta[a]) * inv_p;
        }
        dispatch_apply(parts, q, ^(size_t tid) {
          uint32_t y0 = (uint32_t)(((uint64_t)tid * g->height) / parts);
          uint32_t y1 =
              (uint32_t)(((uint64_t)(tid + 1u) * g->height) / parts);
          for (uint32_t y = y0; y < y1; y++) {
              double dy = (double)y - cy;
              double *orow = out + (size_t)y * g->width;
              for (uint32_t x = 0u; x < g->width; x++) {
                  double dx = (double)x - cx;
                  double acc = 0.0;
                  for (uint32_t a = 0u; a < g->n_angles; a++) {
                      double uf = dx * cs64[2u * a] + dy * cs64[2u * a + 1u] + cd;
                      if (uf >= 0.0 && uf <= (double)(g->n_det - 1u)) {
                          const double *sr = sf + (size_t)a * g->n_det;
                          uint32_t u0 = (uint32_t)fmin(floor(uf),
                                                       (double)(g->n_det - 2u));
                          double fu = uf - (double)u0;
                          acc += (1.0 - fu) * sr[u0] + fu * sr[u0 + 1u];
                      }
                  }
                  orow[x] = acc * scale;
              }
          }
        });
        free(cs64);
        free(sf);
        ref->out = out;
        ref->count = hw;
        ref->tol_rel = 1e-3;
        ref->tol_abs = 2e-3;
        return 1;
    }

    if (st->which == TOMO_VS_SIRT2D_GPU) {
        const bm_tomo_sirt2d_desc *sd = &st->sirt_desc;
        const bm_tomo_radon2d_desc *g = &sd->geom;
        size_t hw = (size_t)g->height * (size_t)g->width;
        size_t ad = (size_t)g->n_angles * (size_t)g->n_det;
        double *out = (double *)malloc(hw * sizeof(double));
        double *d_row = (double *)malloc(ad * sizeof(double));
        double *d_col = (double *)malloc(hw * sizeof(double));
        double *res = (double *)malloc(ad * sizeof(double));
        double *upd = (double *)malloc(hw * sizeof(double));
        double *part_bufs = (double *)malloc((size_t)parts * hw * sizeof(double));
        if (out == NULL || d_row == NULL || d_col == NULL || res == NULL ||
            upd == NULL || part_bufs == NULL) {
            free(out);
            free(d_row);
            free(d_col);
            free(res);
            free(upd);
            free(part_bufs);
            return 0;
        }
        const float *sino = (const float *)st->o_in0.contents;
        const float *theta = (const float *)st->o_in1.contents;
        const double cx = 0.5 * (double)(g->width - 1u);
        const double cy = 0.5 * (double)(g->height - 1u);
        const double cd = 0.5 * (double)(g->n_det - 1u) + (double)g->det_offset;
        const double pitch_p = (double)g->det_pitch / (double)g->pix_size;
        const double ds_p = (double)g->ds / (double)g->pix_size;
        const double floor_d = 0.05 * (double)g->ds;

        dispatch_apply(parts, q, ^(size_t tid) {
          uint32_t a0 = (uint32_t)(((uint64_t)tid * g->n_angles) / parts);
          uint32_t a1 =
              (uint32_t)(((uint64_t)(tid + 1u) * g->n_angles) / parts);
          for (uint32_t a = a0; a < a1; a++) {
              double c = cos((double)theta[a]), sn = sin((double)theta[a]);
              for (uint32_t u = 0u; u < g->n_det; u++) {
                  double t = ((double)u - cd) * pitch_p;
                  double r1 = ref_radon_ray_f64(NULL, g->width, g->height, cx,
                                                cy, c, sn, t, ds_p,
                                                (double)g->ds, 1);
                  d_row[(size_t)a * g->n_det + u] =
                      1.0 / (r1 > floor_d ? r1 : floor_d);
              }
          }
        });
        ref_scatter_bp_f64(g, NULL, theta, d_col, part_bufs, 1);
        for (size_t i = 0u; i < hw; i++) {
            d_col[i] = 1.0 / (d_col[i] > floor_d ? d_col[i] : floor_d);
            double x0 = 0.0;
            if (x0 < (double)sd->box_lo) {
                x0 = (double)sd->box_lo;
            }
            if (x0 > (double)sd->box_hi) {
                x0 = (double)sd->box_hi;
            }
            out[i] = x0;
        }
        for (uint32_t it = 0u; it < sd->n_iters; it++) {
            dispatch_apply(parts, q, ^(size_t tid) {
              uint32_t a0 = (uint32_t)(((uint64_t)tid * g->n_angles) / parts);
              uint32_t a1 =
                  (uint32_t)(((uint64_t)(tid + 1u) * g->n_angles) / parts);
              for (uint32_t a = a0; a < a1; a++) {
                  double c = cos((double)theta[a]), sn = sin((double)theta[a]);
                  for (uint32_t u = 0u; u < g->n_det; u++) {
                      double t = ((double)u - cd) * pitch_p;
                      double rx = ref_radon_ray_f64(out, g->width, g->height,
                                                    cx, cy, c, sn, t, ds_p,
                                                    (double)g->ds, 0);
                      size_t idx = (size_t)a * g->n_det + u;
                      res[idx] = d_row[idx] * ((double)sino[idx] - rx);
                  }
              }
            });
            ref_scatter_bp_f64(g, res, theta, upd, part_bufs, 0);
            for (size_t i = 0u; i < hw; i++) {
                double v = out[i] + (double)sd->omega * d_col[i] * upd[i];
                if (v < (double)sd->box_lo) {
                    v = (double)sd->box_lo;
                }
                if (v > (double)sd->box_hi) {
                    v = (double)sd->box_hi;
                }
                out[i] = v;
            }
        }
        free(d_row);
        free(d_col);
        free(res);
        free(upd);
        free(part_bufs);
        ref->out = out;
        ref->count = hw;
        ref->tol_rel = 5e-4;
        ref->tol_abs = 1e-3;
        return 1;
    }

    if (st->which == TOMO_VS_FDK3D_GPU || st->which == TOMO_VS_FDK3D_HETERO) {
        const bm_tomo_fdk3d_desc *d = &st->fdk_desc;
        size_t n_rows = (size_t)d->n_angles * (size_t)d->det_v;
        size_t pn = n_rows * (size_t)d->det_u;
        size_t vn = (size_t)d->nz * (size_t)d->ny * (size_t)d->nx;
        double *pf = (double *)malloc(pn * sizeof(double));
        double *out = (double *)malloc(vn * sizeof(double));
        if (pf == NULL || out == NULL) {
            free(pf);
            free(out);
            return 0;
        }
        const float *proj = (const float *)st->o_in0.contents;
        const float *theta = (const float *)st->o_in1.contents;
        const uint32_t n_fft = st->n_fft;
        const uint32_t half = n_fft >> 1u;
        const double cu =
            0.5 * (double)(d->det_u - 1u) + (double)d->det_u_offset;
        const double cv =
            0.5 * (double)(d->det_v - 1u) + (double)d->det_v_offset;
        const double eff_pitch =
            (double)d->det_u_pitch * ((double)d->sid / (double)d->sdd);

        __block int ref_oom = 0;
        dispatch_apply(parts, q, ^(size_t tid) {
          size_t r0 = (tid * n_rows) / parts;
          size_t r1 = ((tid + 1u) * n_rows) / parts;
          double *re = (double *)malloc((size_t)n_fft * sizeof(double));
          double *im = (double *)malloc((size_t)n_fft * sizeof(double));
          if (re == NULL || im == NULL) {
              __atomic_store_n(&ref_oom, 1, __ATOMIC_RELAXED);
              free(re);
              free(im);
              return;
          }
          for (size_t r = r0; r < r1; r++) {
              uint32_t iv = (uint32_t)(r % d->det_v);
              double vp = ((double)iv - cv) * (double)d->det_v_pitch;
              double base2 = (double)d->sdd * (double)d->sdd + vp * vp;
              const float *sr = proj + r * d->det_u;
              double *dr = pf + r * d->det_u;
              for (uint32_t iu = 0u; iu < d->det_u; iu++) {
                  double up = ((double)iu - cu) * (double)d->det_u_pitch;
                  re[iu] = (double)sr[iu] *
                           ((double)d->sdd / sqrt(base2 + up * up));
                  im[iu] = 0.0;
              }
              for (uint32_t iu = d->det_u; iu < n_fft; iu++) {
                  re[iu] = 0.0;
                  im[iu] = 0.0;
              }
              fft_c128_inplace(re, im, n_fft, 0);
              for (uint32_t k = 0u; k <= half; k++) {
                  double w = ramp_weight_f64(d->filter, k, n_fft, eff_pitch,
                                             (double)d->cutoff);
                  re[k] *= w;
                  im[k] *= w;
                  if (k > 0u && k < half) {
                      re[n_fft - k] *= w;
                      im[n_fft - k] *= w;
                  }
              }
              fft_c128_inplace(re, im, n_fft, 1);
              for (uint32_t iu = 0u; iu < d->det_u; iu++) {
                  dr[iu] = re[iu];
              }
          }
          free(re);
          free(im);
        });
        if (__atomic_load_n(&ref_oom, __ATOMIC_RELAXED) != 0) {
            free(pf);
            free(out);
            return 0;
        }

        double *cs64 =
            (double *)malloc((size_t)d->n_angles * 2u * sizeof(double));
        if (cs64 == NULL) {
            free(pf);
            free(out);
            return 0;
        }
        for (uint32_t a = 0u; a < d->n_angles; a++) {
            cs64[2u * a] = cos((double)theta[a]);
            cs64[2u * a + 1u] = sin((double)theta[a]);
        }
        const double inv_sid = 1.0 / (double)d->sid;
        const double mag_u =
            ((double)d->sdd / (double)d->sid) / (double)d->det_u_pitch;
        const double mag_v =
            ((double)d->sdd / (double)d->sid) / (double)d->det_v_pitch;
        const double cx = 0.5 * (double)(d->nx - 1u);
        const double cy = 0.5 * (double)(d->ny - 1u);
        const double cz = 0.5 * (double)(d->nz - 1u);
        const double scale = d->bp_scale > 0.0f
                                 ? (double)d->bp_scale
                                 : (TOMO_VS_PI / (double)d->n_angles);
        const size_t plane = (size_t)d->nx * (size_t)d->ny;
        const size_t p_plane = (size_t)d->det_u * (size_t)d->det_v;
        const uint32_t z_blks = (d->nz + 7u) >> 3u;
        const uint64_t total_t = (uint64_t)z_blks * (uint64_t)d->ny;

        dispatch_apply(parts, q, ^(size_t tid) {
          uint64_t t0 = ((uint64_t)tid * total_t) / parts;
          uint64_t t1 = ((uint64_t)(tid + 1u) * total_t) / parts;
          for (uint64_t task = t0; task < t1; task++) {
              uint32_t zb = (uint32_t)(task / d->ny);
              uint32_t iy = (uint32_t)(task - (uint64_t)zb * d->ny);
              uint32_t iz0 = zb << 3u;
              uint32_t zc = d->nz - iz0 < 8u ? (d->nz - iz0) : 8u;
              double Y = ((double)iy - cy) * (double)d->vox_y;
              double Z0 = ((double)iz0 - cz) * (double)d->vox_z;
              for (uint32_t ix = 0u; ix < d->nx; ix++) {
                  double X = ((double)ix - cx) * (double)d->vox_x;
                  double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                  for (uint32_t a = 0u; a < d->n_angles; a++) {
                      double cb = cs64[2u * a], sb = cs64[2u * a + 1u];
                      double U = 1.0 - (X * cb + Y * sb) * inv_sid;
                      if (U <= 1e-6) {
                          continue;
                      }
                      double invU = 1.0 / U;
                      double uf = (-X * sb + Y * cb) * invU * mag_u + cu;
                      if (uf < 0.0 || uf > (double)(d->det_u - 1u)) {
                          continue;
                      }
                      double w = invU * invU;
                      uint32_t u0 = (uint32_t)fmin(floor(uf),
                                                   (double)(d->det_u - 2u));
                      double fu = uf - (double)u0;
                      double mv_invU = invU * mag_v;
                      double vf = Z0 * mv_invU + cv;
                      double dv_dz = mv_invU * (double)d->vox_z;
                      const double *pa = pf + (size_t)a * p_plane;
                      for (uint32_t k = 0u; k < zc; k++, vf += dv_dz) {
                          if (vf >= 0.0 && vf <= (double)(d->det_v - 1u)) {
                              uint32_t v0 = (uint32_t)fmin(
                                  floor(vf), (double)(d->det_v - 2u));
                              double fv = vf - (double)v0;
                              const double *r0 = pa + (size_t)v0 * d->det_u;
                              const double *r1 =
                                  pa + (size_t)(v0 + 1u) * d->det_u;
                              double s0 =
                                  (1.0 - fu) * r0[u0] + fu * r0[u0 + 1u];
                              double s1 =
                                  (1.0 - fu) * r1[u0] + fu * r1[u0 + 1u];
                              acc[k] += w * ((1.0 - fv) * s0 + fv * s1);
                          }
                      }
                  }
                  size_t yx = (size_t)iy * d->nx + ix;
                  for (uint32_t k = 0u; k < zc; k++) {
                      out[(size_t)(iz0 + k) * plane + yx] = acc[k] * scale;
                  }
              }
          }
        });
        free(cs64);
        free(pf);
        ref->out = out;
        ref->count = vn;
        ref->tol_rel = 1e-3;
        ref->tol_abs = 1e-2;
        return 1;
    }

    if (st->which == TOMO_VS_TV3D_GPU) {
        const bm_tomo_tv_desc *d = &st->tv_desc;
        const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
        const size_t plane = (size_t)ny * (size_t)nx;
        const size_t vol = plane * (size_t)nz;
        double *u = (double *)malloc(vol * sizeof(double));
        double *u_bar = (double *)malloc(vol * sizeof(double));
        double *px = (double *)calloc(vol, sizeof(double));
        double *py = (double *)calloc(vol, sizeof(double));
        double *pz = (double *)calloc(vol, sizeof(double));
        if (u == NULL || u_bar == NULL || px == NULL || py == NULL ||
            pz == NULL) {
            free(u);
            free(u_bar);
            free(px);
            free(py);
            free(pz);
            return 0;
        }
        const float *f_in = (const float *)st->o_in0.contents;
        for (size_t i = 0u; i < vol; i++) {
            u[i] = (double)f_in[i];
            u_bar[i] = (double)f_in[i];
        }
        const double lam = (double)d->lambda;
        const double l2 =
            4.0 * (double)((nx > 1u ? 1u : 0u) + (ny > 1u ? 1u : 0u) +
                           (nz > 1u ? 1u : 0u));
        const double def_s = l2 > 0.0 ? (0.99 / sqrt(l2)) : 0.5;
        double tau = d->tau > 0.0f ? (double)d->tau : def_s;
        double sigma = d->sigma > 0.0f ? (double)d->sigma : def_s;
        double theta = d->theta > 0.0f ? (double)d->theta : 1.0;

        for (uint32_t it = 0u; it < d->n_iters; it++) {
            const double cur_sigma = sigma;
            const double cur_tau = tau;
            const double cur_inv = 1.0 / (1.0 + cur_tau);
            double cur_theta = theta;
            double next_tau = tau, next_sigma = sigma;
            if (d->accelerated != 0u) {
                cur_theta = 1.0 / sqrt(1.0 + 2.0 * cur_tau);
                next_tau = cur_theta * cur_tau;
                next_sigma = cur_sigma / cur_theta;
            }
            const int is_last = (it + 1u == d->n_iters);
            dispatch_apply(parts, q, ^(size_t tid) {
              uint32_t z0 = (uint32_t)(((uint64_t)tid * nz) / parts);
              uint32_t z1 = (uint32_t)(((uint64_t)(tid + 1u) * nz) / parts);
              for (uint32_t z = z0; z < z1; z++) {
                  for (uint32_t y = 0u; y < ny; y++) {
                      size_t row = (size_t)z * plane + (size_t)y * nx;
                      for (uint32_t x = 0u; x < nx; x++) {
                          size_t idx = row + x;
                          double uc = u_bar[idx];
                          double gx =
                              (x + 1u < nx) ? (u_bar[idx + 1u] - uc) : 0.0;
                          double gy =
                              (y + 1u < ny) ? (u_bar[idx + nx] - uc) : 0.0;
                          double gz =
                              (z + 1u < nz) ? (u_bar[idx + plane] - uc) : 0.0;
                          double qx = px[idx] + cur_sigma * gx;
                          double qy = py[idx] + cur_sigma * gy;
                          double qz = pz[idx] + cur_sigma * gz;
                          double n = sqrt(qx * qx + qy * qy + qz * qz);
                          double sc = n > lam ? (lam / n) : 1.0;
                          px[idx] = qx * sc;
                          py[idx] = qy * sc;
                          pz[idx] = qz * sc;
                      }
                  }
              }
            });
            dispatch_apply(parts, q, ^(size_t tid) {
              uint32_t z0 = (uint32_t)(((uint64_t)tid * nz) / parts);
              uint32_t z1 = (uint32_t)(((uint64_t)(tid + 1u) * nz) / parts);
              for (uint32_t z = z0; z < z1; z++) {
                  for (uint32_t y = 0u; y < ny; y++) {
                      size_t row = (size_t)z * plane + (size_t)y * nx;
                      for (uint32_t x = 0u; x < nx; x++) {
                          size_t idx = row + x;
                          double dx =
                              (nx == 1u)
                                  ? 0.0
                                  : ((x == 0u) ? px[idx]
                                               : ((x + 1u < nx)
                                                      ? (px[idx] - px[idx - 1u])
                                                      : (-px[idx - 1u])));
                          double dy =
                              (ny == 1u)
                                  ? 0.0
                                  : ((y == 0u) ? py[idx]
                                               : ((y + 1u < ny)
                                                      ? (py[idx] - py[idx - nx])
                                                      : (-py[idx - nx])));
                          double dz =
                              (nz == 1u)
                                  ? 0.0
                                  : ((z == 0u)
                                         ? pz[idx]
                                         : ((z + 1u < nz)
                                                ? (pz[idx] - pz[idx - plane])
                                                : (-pz[idx - plane])));
                          double uo = u[idx];
                          double un =
                              (uo + cur_tau * (dx + dy + dz + (double)f_in[idx])) *
                              cur_inv;
                          u[idx] = un;
                          if (!is_last) {
                              u_bar[idx] = un + cur_theta * (un - uo);
                          }
                      }
                  }
              }
            });
            tau = next_tau;
            sigma = next_sigma;
            theta = cur_theta;
        }
        free(u_bar);
        free(px);
        free(py);
        free(pz);
        ref->out = u;
        ref->count = vol;
        ref->tol_rel = 1e-4;
        ref->tol_abs = 2e-4;
        return 1;
    }
    return 0;
}

static void verify_tomo_side(tomo_vs_state *st, const tomo_vs_ref *ref,
                             int side, int corrupt, int *pass_out, char *msg,
                             size_t msg_sz)
{
    id<MTLBuffer> ob = side == VS_OURS ? st->o_out : st->b_out;
    float *got = (float *)ob.contents;
    if (corrupt && ref->count > 0u) {
        got[0] = NAN;
    }
    double sum_e2 = 0.0, sum_r2 = 0.0, max_abs = 0.0, max_ref = 0.0;
    size_t nf = 0u;
    for (size_t i = 0u; i < ref->count; i++) {
        double g = (double)got[i];
        double r = ref->out[i];
        if (!isfinite(g) || !isfinite(r)) {
            nf++;
            continue;
        }
        double d = fabs(g - r);
        sum_e2 += d * d;
        sum_r2 += r * r;
        if (d > max_abs) {
            max_abs = d;
        }
        double ar = fabs(r);
        if (ar > max_ref) {
            max_ref = ar;
        }
    }
    double rel_l2 = sqrt(sum_e2) / (sqrt(sum_r2) + 1e-12);
    double allow_abs = ref->tol_abs + ref->tol_rel * max_ref;
    // Strict && verification: BOTH rel_l2 AND scale-aware max_abs must hold.
    int ok = (nf == 0u && rel_l2 <= ref->tol_rel && max_abs <= allow_abs);
    *pass_out = ok ? 1 : 0;
    snprintf(msg, msg_sz, "n=%zu rel_l2=%.2e max_abs=%.2e nf=%zu", ref->count,
             rel_l2, max_abs, nf);
}

// ---------------------------------------------------------------------------
// Prepare Entry Point
// ---------------------------------------------------------------------------

bm_status vs_tomo_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        if (message != NULL && message_size > 0u) {
            snprintf(message, message_size, "invalid vs_tomo_prepare args");
        }
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);
    if (message != NULL && message_size > 0u) {
        message[0] = '\0';
    }

    tomo_vs_case which;
    int is_hetero = 0;
    int need_dims = 0;
    if (strcmp(request->name, "gpu.tomo.radon2d.f32") == 0) {
        which = TOMO_VS_RADON2D_GPU;
        need_dims = 3;
    } else if (strcmp(request->name, "gpu.tomo.fbp2d.f32") == 0) {
        which = TOMO_VS_FBP2D_GPU;
        need_dims = 3;
    } else if (strcmp(request->name, "gpu.tomo.sirt2d.f32") == 0) {
        which = TOMO_VS_SIRT2D_GPU;
        need_dims = 4;
    } else if (strcmp(request->name, "gpu.tomo.fdk3d.f32") == 0) {
        which = TOMO_VS_FDK3D_GPU;
        need_dims = 4;
    } else if (strcmp(request->name, "tomo.hetero.fdk3d.f32") == 0) {
        which = TOMO_VS_FDK3D_HETERO;
        is_hetero = 1;
        need_dims = 4;
    } else if (strcmp(request->name, "gpu.tomo.tv3d.f32") == 0) {
        which = TOMO_VS_TV3D_GPU;
        need_dims = 4;
    } else {
        snprintf(message, message_size, "unknown tomo vs case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != need_dims) {
        snprintf(message, message_size, "%s wants %d dimensions, got %d",
                 request->name, need_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < need_dims; i++) {
        if (request->dims[i] == 0u || request->dims[i] > 16384u) {
            snprintf(message, message_size, "%s dimension %d out of range",
                     request->name, i);
            return BM_ERR_ARG;
        }
    }

    bm_status rc = open_tomo_vs_metal(message, message_size);
    if (rc != BM_OK) {
        return rc;
    }

    tomo_vs_state *st = (tomo_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: state allocation failed",
                 request->name);
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->is_hetero = is_hetero;

    tomo_vs_ref ref;
    memset(&ref, 0, sizeof ref);

    @autoreleasepool {
        st->mps_bufs = [NSMutableArray new];
        rc = bm_gpu_tomo_create((__bridge void *)g_tomo_vs_dev,
                                (__bridge void *)g_tomo_vs_queue,
                                is_hetero ? BM_TOMO_HETERO : BM_TOMO_GPU,
                                &st->eng, message, message_size);
        if (rc != BM_OK) {
            tomo_vs_release(st);
            return rc;
        }

        double ideal_bytes = 0.0;
        double ideal_flops = 0.0;
        NSMutableArray<BMVsTomoCand *> *cands = [NSMutableArray new];
        uint64_t rng = 0x70A0BEEFCAFE1190ull ^ ((uint64_t)which << 32) ^
                       (request->dims[0] << 16) ^ request->dims[1] ^
                       (request->dims[2] << 8) ^
                       (need_dims == 4 ? request->dims[3] : 0u);

        if (which == TOMO_VS_RADON2D_GPU) {
            uint32_t H = (uint32_t)request->dims[0];
            uint32_t W = (uint32_t)request->dims[1];
            uint32_t A = (uint32_t)request->dims[2];
            uint32_t n_det = det_len_for_2d(H, W);
            st->radon_desc = (bm_tomo_radon2d_desc){
                1u, H, W, A, n_det, 1.0f, 1.0f, 0.0f, 1.0f};
            rc = bm_tomo_radon2d_desc_check(&st->radon_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s: invalid descriptor (%s)",
                         request->name, bm_status_str(rc));
                tomo_vs_release(st);
                return rc;
            }
            size_t im_b = 0u, si_b = 0u, tot = 0u;
            if (mul_sz_ovf((size_t)H * W, 4u, &im_b) ||
                mul_sz_ovf((size_t)A * n_det, 4u, &si_b) ||
                add_sz_ovf(im_b * 2u, si_b * 4u, &tot) ||
                tot > TOMO_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape exceeds 6 GiB memory cap", request->name);
                tomo_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_in0 = new_shared_buf(im_b);
            st->o_in1 = new_shared_buf((size_t)A * 4u);
            st->o_out = new_shared_buf(si_b);
            st->b_in0 = new_shared_buf(im_b);
            st->b_in1 = new_shared_buf((size_t)A * 4u);
            st->b_out = new_shared_buf(si_b);
            st->cos_t = (float *)malloc((size_t)A * sizeof(float));
            st->sin_t = (float *)malloc((size_t)A * sizeof(float));
            if (st->o_in0 == nil || st->o_in1 == nil || st->o_out == nil ||
                st->b_in0 == nil || st->b_in1 == nil || st->b_out == nil ||
                st->cos_t == NULL || st->sin_t == NULL) {
                snprintf(message, message_size, "%s: buffer OOM",
                         request->name);
                tomo_vs_release(st);
                return BM_ERR_MEMORY;
            }
            fill_phantom_2d((float *)st->o_in0.contents, H, W, &rng);
            for (uint32_t a = 0u; a < A; a++) {
                ((float *)st->o_in1.contents)[a] =
                    (float)((double)a * TOMO_VS_PI / (double)A);
            }
            memcpy(st->b_in0.contents, st->o_in0.contents, im_b);
            memcpy(st->b_in1.contents, st->o_in1.contents, (size_t)A * 4u);

            ideal_bytes = (double)im_b + (double)si_b + (double)A * 4.0;
            ideal_flops = 10.0 * (double)A * (double)n_det *
                          (double)(H < W ? H : W);

            BMVsTomoCand *cg = [BMVsTomoCand new];
            cg.name = @"gcd.10c";
            cg.kind = TOMO_CAND_GCD10;
            [cands addObject:cg];
            build_mpsg_radon2d_cands(st, cands);
        } else if (which == TOMO_VS_FBP2D_GPU) {
            uint32_t H = (uint32_t)request->dims[0];
            uint32_t W = (uint32_t)request->dims[1];
            uint32_t A = (uint32_t)request->dims[2];
            uint32_t n_det = det_len_for_2d(H, W);
            bm_tomo_radon2d_desc g = {1u,   H,    W,    A,   n_det,
                                      1.0f, 1.0f, 0.0f, 1.0f};
            st->fbp_desc = (bm_tomo_fbp2d_desc){
                g, BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
            rc = bm_tomo_fbp2d_desc_check(&st->fbp_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s: invalid descriptor (%s)",
                         request->name, bm_status_str(rc));
                tomo_vs_release(st);
                return rc;
            }
            size_t im_b = 0u, si_b = 0u, tot = 0u;
            if (mul_sz_ovf((size_t)H * W, 4u, &im_b) ||
                mul_sz_ovf((size_t)A * n_det, 4u, &si_b) ||
                add_sz_ovf(im_b * 5u, si_b * 5u, &tot) ||
                tot > TOMO_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape exceeds 6 GiB memory cap", request->name);
                tomo_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->n_fft = bm_tomo_filter_fft_len(n_det);
            st->log2_nfft = 0u;
            while ((1u << st->log2_nfft) < st->n_fft) {
                st->log2_nfft++;
            }
            st->vdsp_fft = vDSP_create_fftsetup((vDSP_Length)st->log2_nfft,
                                                FFT_RADIX2);
            st->ramp_w =
                (float *)malloc(((size_t)(st->n_fft >> 1u) + 1u) * sizeof(float));
            st->base_filt = (float *)malloc(si_b);
            st->cos_t = (float *)malloc((size_t)A * sizeof(float));
            st->sin_t = (float *)malloc((size_t)A * sizeof(float));
            st->o_in0 = new_shared_buf(si_b);
            st->o_in1 = new_shared_buf((size_t)A * 4u);
            st->o_out = new_shared_buf(im_b);
            st->b_in0 = new_shared_buf(si_b);
            st->b_in1 = new_shared_buf((size_t)A * 4u);
            st->b_out = new_shared_buf(im_b);
            int scratch_ok = (st->vdsp_fft != NULL && st->ramp_w != NULL &&
                              st->base_filt != NULL && st->cos_t != NULL &&
                              st->sin_t != NULL && st->o_in0 != nil &&
                              st->o_in1 != nil && st->o_out != nil &&
                              st->b_in0 != nil && st->b_in1 != nil &&
                              st->b_out != nil);
            for (uint32_t p = 0u; p < TOMO_VS_GCD_PARTS && scratch_ok; p++) {
                st->vdsp_re[p] =
                    (float *)malloc((size_t)(st->n_fft >> 1u) * sizeof(float));
                st->vdsp_im[p] =
                    (float *)malloc((size_t)(st->n_fft >> 1u) * sizeof(float));
                if (st->vdsp_re[p] == NULL || st->vdsp_im[p] == NULL) {
                    scratch_ok = 0;
                }
            }
            if (!scratch_ok) {
                snprintf(message, message_size, "%s: buffer/FFT OOM",
                         request->name);
                tomo_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t k = 0u; k <= (st->n_fft >> 1u); k++) {
                st->ramp_w[k] = (float)ramp_weight_f64(
                    st->fbp_desc.filter, k, st->n_fft, (double)g.det_pitch,
                    (double)st->fbp_desc.cutoff);
            }
            for (uint32_t a = 0u; a < A; a++) {
                ((float *)st->o_in1.contents)[a] =
                    (float)((double)a * TOMO_VS_PI / (double)A);
            }
            fill_sino_2d((float *)st->o_in0.contents,
                         (const float *)st->o_in1.contents, A, n_det, H, W,
                         &rng);
            memcpy(st->b_in0.contents, st->o_in0.contents, si_b);
            memcpy(st->b_in1.contents, st->o_in1.contents, (size_t)A * 4u);

            ideal_bytes = (double)si_b + (double)im_b + (double)A * 4.0;
            ideal_flops =
                5.0 * (double)A * (double)st->n_fft * (double)st->log2_nfft +
                8.0 * (double)H * (double)W * (double)A;

            BMVsTomoCand *cv = [BMVsTomoCand new];
            cv.name = @"vdsp.gcd10";
            cv.kind = TOMO_CAND_VDSP_GCD10;
            [cands addObject:cv];
            build_mpsg_fbp2d_cands(st, cands);
        } else if (which == TOMO_VS_SIRT2D_GPU) {
            uint32_t H = (uint32_t)request->dims[0];
            uint32_t W = (uint32_t)request->dims[1];
            uint32_t A = (uint32_t)request->dims[2];
            uint32_t K = (uint32_t)request->dims[3];
            uint32_t n_det = det_len_for_2d(H, W);
            bm_tomo_radon2d_desc g = {1u,   H,    W,    A,   n_det,
                                      1.0f, 1.0f, 0.0f, 1.0f};
            st->sirt_desc =
                (bm_tomo_sirt2d_desc){g, K, 1u, 1.0f, 0.0f, 4.0f, 1u};
            rc = bm_tomo_sirt2d_desc_check(&st->sirt_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s: invalid descriptor (%s)",
                         request->name, bm_status_str(rc));
                tomo_vs_release(st);
                return rc;
            }
            size_t im_b = 0u, si_b = 0u, acc_b = 0u, tot = 0u;
            if (mul_sz_ovf((size_t)H * W, 4u, &im_b) ||
                mul_sz_ovf((size_t)A * n_det, 4u, &si_b) ||
                mul_sz_ovf((size_t)TOMO_VS_GCD_PARTS, im_b, &acc_b) ||
                add_sz_ovf(im_b * 4u + acc_b, si_b * 5u, &tot) ||
                tot > TOMO_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape exceeds 6 GiB memory cap", request->name);
                tomo_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_in0 = new_shared_buf(si_b);
            st->o_in1 = new_shared_buf((size_t)A * 4u);
            st->o_out = new_shared_buf(im_b);
            st->b_in0 = new_shared_buf(si_b);
            st->b_in1 = new_shared_buf((size_t)A * 4u);
            st->b_out = new_shared_buf(im_b);
            st->cos_t = (float *)malloc((size_t)A * sizeof(float));
            st->sin_t = (float *)malloc((size_t)A * sizeof(float));
            st->sirt_drow = (float *)malloc(si_b);
            st->sirt_dcol = (float *)malloc(im_b);
            st->sirt_res = (float *)malloc(si_b);
            st->sirt_part_acc = (float *)malloc(acc_b);
            if (st->o_in0 == nil || st->o_in1 == nil || st->o_out == nil ||
                st->b_in0 == nil || st->b_in1 == nil || st->b_out == nil ||
                st->cos_t == NULL || st->sin_t == NULL ||
                st->sirt_drow == NULL || st->sirt_dcol == NULL ||
                st->sirt_res == NULL || st->sirt_part_acc == NULL) {
                snprintf(message, message_size, "%s: buffer OOM",
                         request->name);
                tomo_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t a = 0u; a < A; a++) {
                ((float *)st->o_in1.contents)[a] =
                    (float)((double)a * TOMO_VS_PI / (double)A);
            }
            fill_sino_2d((float *)st->o_in0.contents,
                         (const float *)st->o_in1.contents, A, n_det, H, W,
                         &rng);
            memcpy(st->b_in0.contents, st->o_in0.contents, si_b);
            memcpy(st->b_in1.contents, st->o_in1.contents, (size_t)A * 4u);

            ideal_bytes = (double)si_b + (double)im_b +
                          2.0 * (double)K * ((double)si_b + (double)im_b);
            ideal_flops = 24.0 * (double)K * (double)A * (double)n_det *
                          (double)(H < W ? H : W);

            BMVsTomoCand *cg = [BMVsTomoCand new];
            cg.name = @"gcd.10c";
            cg.kind = TOMO_CAND_GCD10;
            [cands addObject:cg];
        } else if (which == TOMO_VS_FDK3D_GPU ||
                   which == TOMO_VS_FDK3D_HETERO) {
            uint32_t nz = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t nx = (uint32_t)request->dims[2];
            uint32_t A = (uint32_t)request->dims[3];
            uint32_t mxy = nx > ny ? nx : ny;
            uint32_t mxyz = mxy > nz ? mxy : nz;
            uint32_t det_u = det_len_for_3d(mxy);
            uint32_t det_v = det_len_for_3d(nz);
            float sid = 2.5f * (float)mxyz;
            float sdd = 3.75f * (float)mxyz;
            st->fdk_desc = (bm_tomo_fdk3d_desc){
                nx,   ny,   nz,   A,    det_u, det_v, sid,
                sdd,  1.0f, 1.0f, 0.0f, 0.0f,  1.0f,  1.0f,
                1.0f, BM_TOMO_FILTER_RAM_LAK,  1.0f,  0.0f};
            rc = bm_tomo_fdk3d_desc_check(&st->fdk_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s: invalid descriptor (%s)",
                         request->name, bm_status_str(rc));
                tomo_vs_release(st);
                return rc;
            }
            size_t p_b = 0u, v_b = 0u, tot = 0u;
            if (mul_sz_ovf((size_t)A * det_v, (size_t)det_u * 4u, &p_b) ||
                mul_sz_ovf((size_t)nz * ny, (size_t)nx * 4u, &v_b) ||
                add_sz_ovf(p_b * 4u, v_b * 4u, &tot) ||
                tot > TOMO_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape exceeds 6 GiB memory cap", request->name);
                tomo_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->n_fft = bm_tomo_filter_fft_len(det_u);
            st->log2_nfft = 0u;
            while ((1u << st->log2_nfft) < st->n_fft) {
                st->log2_nfft++;
            }
            st->vdsp_fft = vDSP_create_fftsetup((vDSP_Length)st->log2_nfft,
                                                FFT_RADIX2);
            st->ramp_w =
                (float *)malloc(((size_t)(st->n_fft >> 1u) + 1u) * sizeof(float));
            st->base_filt = (float *)malloc(p_b);
            st->cos_t = (float *)malloc((size_t)A * sizeof(float));
            st->sin_t = (float *)malloc((size_t)A * sizeof(float));
            st->o_in0 = new_shared_buf(p_b);
            st->o_in1 = new_shared_buf((size_t)A * 4u);
            st->o_out = new_shared_buf(v_b);
            st->b_in0 = new_shared_buf(p_b);
            st->b_in1 = new_shared_buf((size_t)A * 4u);
            st->b_out = new_shared_buf(v_b);
            int scratch_ok = (st->vdsp_fft != NULL && st->ramp_w != NULL &&
                              st->base_filt != NULL && st->cos_t != NULL &&
                              st->sin_t != NULL && st->o_in0 != nil &&
                              st->o_in1 != nil && st->o_out != nil &&
                              st->b_in0 != nil && st->b_in1 != nil &&
                              st->b_out != nil);
            for (uint32_t p = 0u; p < TOMO_VS_GCD_PARTS && scratch_ok; p++) {
                st->vdsp_re[p] =
                    (float *)malloc((size_t)(st->n_fft >> 1u) * sizeof(float));
                st->vdsp_im[p] =
                    (float *)malloc((size_t)(st->n_fft >> 1u) * sizeof(float));
                if (st->vdsp_re[p] == NULL || st->vdsp_im[p] == NULL) {
                    scratch_ok = 0;
                }
            }
            if (!scratch_ok) {
                snprintf(message, message_size, "%s: buffer/FFT OOM",
                         request->name);
                tomo_vs_release(st);
                return BM_ERR_MEMORY;
            }
            const double eff_pitch =
                (double)st->fdk_desc.det_u_pitch *
                ((double)st->fdk_desc.sid / (double)st->fdk_desc.sdd);
            for (uint32_t k = 0u; k <= (st->n_fft >> 1u); k++) {
                st->ramp_w[k] = (float)ramp_weight_f64(
                    st->fdk_desc.filter, k, st->n_fft, eff_pitch,
                    (double)st->fdk_desc.cutoff);
            }
            for (uint32_t a = 0u; a < A; a++) {
                ((float *)st->o_in1.contents)[a] =
                    (float)((double)a * 2.0 * TOMO_VS_PI / (double)A);
            }
            fill_fdk_proj((float *)st->o_in0.contents,
                          (const float *)st->o_in1.contents, &st->fdk_desc);
            memcpy(st->b_in0.contents, st->o_in0.contents, p_b);
            memcpy(st->b_in1.contents, st->o_in1.contents, (size_t)A * 4u);

            ideal_bytes = (double)p_b + (double)v_b + (double)A * 4.0;
            ideal_flops =
                5.0 * (double)A * (double)det_v * (double)st->n_fft *
                    (double)st->log2_nfft +
                16.0 * (double)nz * (double)ny * (double)nx * (double)A;

            BMVsTomoCand *cv = [BMVsTomoCand new];
            cv.name = @"vdsp.gcd10";
            cv.kind = TOMO_CAND_VDSP_GCD10;
            [cands addObject:cv];
        } else if (which == TOMO_VS_TV3D_GPU) {
            uint32_t nz = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t nx = (uint32_t)request->dims[2];
            uint32_t K = (uint32_t)request->dims[3];
            st->tv_desc =
                (bm_tomo_tv_desc){1u, nz, ny, nx, K, 0.15f, 0.0f, 0.0f, 0.0f, 1u};
            rc = bm_tomo_tv_desc_check(&st->tv_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size, "%s: invalid descriptor (%s)",
                         request->name, bm_status_str(rc));
                tomo_vs_release(st);
                return rc;
            }
            size_t v_b = 0u, tot = 0u;
            if (mul_sz_ovf((size_t)nz * ny, (size_t)nx * 4u, &v_b) ||
                mul_sz_ovf(v_b, 18u, &tot) || tot > TOMO_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape exceeds 6 GiB memory cap", request->name);
                tomo_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->o_in0 = new_shared_buf(v_b);
            st->o_out = new_shared_buf(v_b);
            st->b_in0 = new_shared_buf(v_b);
            st->b_out = new_shared_buf(v_b);
            st->tv_px = (float *)malloc(v_b);
            st->tv_py = (float *)malloc(v_b);
            st->tv_pz = (float *)malloc(v_b);
            st->tv_ubar = (float *)malloc(v_b);
            if (st->o_in0 == nil || st->o_out == nil || st->b_in0 == nil ||
                st->b_out == nil || st->tv_px == NULL || st->tv_py == NULL ||
                st->tv_pz == NULL || st->tv_ubar == NULL) {
                snprintf(message, message_size, "%s: buffer OOM",
                         request->name);
                tomo_vs_release(st);
                return BM_ERR_MEMORY;
            }
            fill_tv_vol((float *)st->o_in0.contents, nz, ny, nx, rng);
            memcpy(st->b_in0.contents, st->o_in0.contents, v_b);

            // Minimum streaming traffic of K primal-dual iterations (dual read
            // u_bar+3p + write 3p = 7V; primal read f+u+3p + write u+u_bar = 7V).
            ideal_bytes = 14.0 * (double)K * (double)v_b;
            ideal_flops = 34.0 * (double)K * (double)nz * (double)ny * (double)nx;

            BMVsTomoCand *cg = [BMVsTomoCand new];
            cg.name = @"gcd.10c";
            cg.kind = TOMO_CAND_GCD10;
            [cands addObject:cg];
            if (nz > 1u && ny > 1u && nx > 1u) {
                build_mpsg_tv3d_cands(st, cands);
            }
        }

        // Build independent pure-double reference for 100%-element checking.
        if (!build_tomo_ref(st, &ref)) {
            free(ref.out);
            snprintf(message, message_size, "%s: pure-double reference OOM",
                     request->name);
            tomo_vs_release(st);
            return BM_ERR_MEMORY;
        }

        // Trial every baseline candidate; keep fastest verified one.
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32];
        double trial_shown[32];
        int trial_cnt = 0;
        BMVsTomoCand *winner = nil;
        NSString *chosen_name = nil;
        int chosen_idx = -1;
        double best_shown = INFINITY, best_wall = INFINITY;
        char last_vmsg[160] = "none";

        for (BMVsTomoCand *cand in cands) {
            memset(st->b_out.contents, 0, st->b_out.length);
            double med_ns = INFINITY;
            if (trial_cand(st, cand, 0, &med_ns) != BM_OK) {
                continue;
            }
            int ok = 0;
            char vmsg[160] = {0};
            verify_tomo_side(st, &ref, VS_BASE, 0, &ok, vmsg, sizeof vmsg);
            if (!ok) {
                snprintf(last_vmsg, sizeof last_vmsg, "%s: %s",
                         cand.name.UTF8String, vmsg);
                continue;
            }
            double sh = shown_4g(med_ns);
            int idx = trial_cnt;
            if (trial_cnt < 32) {
                [trial_names addObject:cand.name];
                trial_walls[trial_cnt] = med_ns;
                trial_shown[trial_cnt] = sh;
                trial_cnt++;
            } else {
                idx = -1;
            }
            if (winner == nil || sh < best_shown ||
                (sh == best_shown && med_ns < best_wall)) {
                winner = cand;
                chosen_name = cand.name;
                chosen_idx = idx;
                best_shown = sh;
                best_wall = med_ns;
            }
        }

        if (winner == nil) {
            free(ref.out);
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification (%s)",
                     request->name, last_vmsg);
            tomo_vs_release(st);
            return BM_ERR_METAL;
        }

        // Symmetric MTLSharedEvent spin-wait trial on winning MPSGraph base.
        if (winner.kind == TOMO_CAND_MPSGRAPH) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, &ev_wall) == BM_OK) {
                NSString *ev_nm =
                    [NSString stringWithFormat:@"%@.ev", winner.name];
                double ev_sh = shown_4g(ev_wall);
                int ev_idx = trial_cnt;
                if (trial_cnt < 32) {
                    [trial_names addObject:ev_nm];
                    trial_walls[trial_cnt] = ev_wall;
                    trial_shown[trial_cnt] = ev_sh;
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

        // Warm our side (calibrates adaptive hetero split before final check).
        const int warm_n = st->is_hetero ? 5 : 2;
        for (int w = 0; w < warm_n; w++) {
            rc = run_ours_once(st);
            if (rc != BM_OK) {
                free(ref.out);
                snprintf(message, message_size, "%s: ours warmup failed (%s)",
                         request->name, bm_status_str(rc));
                tomo_vs_release(st);
                return rc;
            }
        }

        // Clean final verification run on BOTH sides (+ --corrupt injection).
        memset(st->o_out.contents, 0, st->o_out.length);
        memset(st->b_out.contents, 0, st->b_out.length);
        rc = run_ours_once(st);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent);
        }
        if (rc != BM_OK) {
            free(ref.out);
            snprintf(message, message_size, "%s: final check run failed (%s)",
                     request->name, bm_status_str(rc));
            tomo_vs_release(st);
            return rc;
        }

        verify_tomo_side(st, &ref, VS_OURS, request->corrupt == VS_OURS,
                         &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                         sizeof pair->check[VS_OURS]);
        verify_tomo_side(st, &ref, VS_BASE, request->corrupt == VS_BASE,
                         &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                         sizeof pair->check[VS_BASE]);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);

        // Format trials string (winner first, then ascending wall ns).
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
            if (!used[i]) {
                rem[rc_cnt++] = i;
            }
        }
        for (int a = 0; a < rc_cnt; a++) {
            for (int b = a + 1; b < rc_cnt; b++) {
                if (trial_walls[rem[b]] < trial_walls[rem[a]]) {
                    int t = rem[a];
                    rem[a] = rem[b];
                    rem[b] = t;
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
        pair->sample = tomo_vs_sample;
        pair->release = tomo_vs_release;
    }

    free(ref.out);
    return BM_OK;
}
