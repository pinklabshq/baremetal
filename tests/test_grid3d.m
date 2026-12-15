// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/grid3d.h>

#define TEST_PI 3.14159265358979323846264338327950288

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static void fill_f32(float *p, size_t n, uint64_t seed)
{
    uint64_t s = seed;
    for (size_t i = 0u; i < n; i++) {
        int32_t v = (int32_t)(splitmix64(&s) & 2047u) - 1024;
        p[i] = (float)((double)v / 1024.0);
    }
}

static void fill_cfloat(bm_cfloat *p, size_t n, uint64_t seed)
{
    fill_f32((float *)p, n * 2u, seed);
}

static int ref_bc(int i, uint32_t d, bm_grid3d_bc bc)
{
    int id = (int)d;
    if (i >= 0 && i < id) return i;
    if (bc == BM_GRID3D_BC_ZERO) return -1;
    if (bc == BM_GRID3D_BC_CLAMP) return i < 0 ? 0 : (id - 1);
    int r = i % id;
    return r < 0 ? (r + id) : r;
}

static double ref_load3d(const double *in, int z, int y, int x, uint32_t dz,
                         uint32_t dy, uint32_t dx, bm_grid3d_bc bc)
{
    int zi = ref_bc(z, dz, bc);
    int yi = ref_bc(y, dy, bc);
    int xi = ref_bc(x, dx, bc);
    if (zi < 0 || yi < 0 || xi < 0) return 0.0;
    return in[((size_t)zi * dy + (size_t)yi) * dx + (size_t)xi];
}

// Pure-double 1D radix-2 Cooley-Tukey DFT (exact power-of-two reference)
static void ref_fft1d_d(double *re, double *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    double sign = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        double ang = sign * (2.0 * TEST_PI) / (double)len;
        double wlr = cos(ang), wli = sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < len / 2u; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + len / 2u] * wr - im[i + j + len / 2u] * wi;
                double vi = re[i + j + len / 2u] * wi + im[i + j + len / 2u] * wr;
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + len / 2u] = ur - vr;
                im[i + j + len / 2u] = ui - vi;
                double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
}

static void ref_fft3d_c2c_d(const bm_grid3d_fft_desc *d, const bm_cfloat *in,
                            double *out_re, double *out_im)
{
    uint32_t dz = d->dz, dy = d->dy, dx = d->dx;
    size_t vol = (size_t)dz * dy * dx;
    int inv = (d->dir == BM_GRID3D_FFT_INVERSE);
    for (size_t i = 0u; i < vol; i++) {
        out_re[i] = (double)in[i].re;
        out_im[i] = (double)in[i].im;
    }
    double tr[512], ti[512];
    for (uint32_t z = 0u; z < dz; z++) {
        for (uint32_t y = 0u; y < dy; y++) {
            size_t off = ((size_t)z * dy + y) * dx;
            ref_fft1d_d(out_re + off, out_im + off, dx, inv);
        }
    }
    for (uint32_t z = 0u; z < dz; z++) {
        for (uint32_t x = 0u; x < dx; x++) {
            for (uint32_t y = 0u; y < dy; y++) {
                size_t idx = ((size_t)z * dy + y) * dx + x;
                tr[y] = out_re[idx];
                ti[y] = out_im[idx];
            }
            ref_fft1d_d(tr, ti, dy, inv);
            for (uint32_t y = 0u; y < dy; y++) {
                size_t idx = ((size_t)z * dy + y) * dx + x;
                out_re[idx] = tr[y];
                out_im[idx] = ti[y];
            }
        }
    }
    double sc = d->scale == BM_GRID3D_FFT_SCALE_INV_N ? (1.0 / (double)vol) : 1.0;
    for (uint32_t y = 0u; y < dy; y++) {
        for (uint32_t x = 0u; x < dx; x++) {
            for (uint32_t z = 0u; z < dz; z++) {
                size_t idx = ((size_t)z * dy + y) * dx + x;
                tr[z] = out_re[idx];
                ti[z] = out_im[idx];
            }
            ref_fft1d_d(tr, ti, dz, inv);
            for (uint32_t z = 0u; z < dz; z++) {
                size_t idx = ((size_t)z * dy + y) * dx + x;
                out_re[idx] = tr[z] * sc;
                out_im[idx] = ti[z] * sc;
            }
        }
    }
}

static void ref_stencil7_d(const bm_grid3d_stencil_desc *d, const double *in,
                           double *out, const double w[7])
{
    for (uint32_t z = 0u; z < d->dz; z++) {
        for (uint32_t y = 0u; y < d->dy; y++) {
            for (uint32_t x = 0u; x < d->dx; x++) {
                double a = w[0] * ref_load3d(in, (int)z, (int)y, (int)x, d->dz, d->dy, d->dx, d->bc);
                a += w[1] * ref_load3d(in, (int)z, (int)y, (int)x - 1, d->dz, d->dy, d->dx, d->bc);
                a += w[2] * ref_load3d(in, (int)z, (int)y, (int)x + 1, d->dz, d->dy, d->dx, d->bc);
                a += w[3] * ref_load3d(in, (int)z, (int)y - 1, (int)x, d->dz, d->dy, d->dx, d->bc);
                a += w[4] * ref_load3d(in, (int)z, (int)y + 1, (int)x, d->dz, d->dy, d->dx, d->bc);
                a += w[5] * ref_load3d(in, (int)z - 1, (int)y, (int)x, d->dz, d->dy, d->dx, d->bc);
                a += w[6] * ref_load3d(in, (int)z + 1, (int)y, (int)x, d->dz, d->dy, d->dx, d->bc);
                out[((size_t)z * d->dy + y) * d->dx + x] = a;
            }
        }
    }
}

static void ref_stencil27_d(const bm_grid3d_stencil_desc *d, const double *in,
                            double *out, const double w[27])
{
    for (uint32_t z = 0u; z < d->dz; z++) {
        for (uint32_t y = 0u; y < d->dy; y++) {
            for (uint32_t x = 0u; x < d->dx; x++) {
                double a = 0.0;
                for (int kz = -1; kz <= 1; kz++) {
                    for (int ky = -1; ky <= 1; ky++) {
                        for (int kx = -1; kx <= 1; kx++) {
                            double wv = w[(kz + 1) * 9 + (ky + 1) * 3 + (kx + 1)];
                            a += wv * ref_load3d(in, (int)z + kz, (int)y + ky,
                                                 (int)x + kx, d->dz, d->dy,
                                                 d->dx, d->bc);
                        }
                    }
                }
                out[((size_t)z * d->dy + y) * d->dx + x] = a;
            }
        }
    }
}

static void ref_heat_steps_d(const bm_grid3d_heat_desc *d, const float *in_f,
                             double *out)
{
    size_t vol = (size_t)d->dz * d->dy * d->dx;
    double *a = (double *)malloc(vol * sizeof(double));
    double *b = (double *)malloc(vol * sizeof(double));
    for (size_t i = 0u; i < vol; i++) a[i] = (double)in_f[i];
    double al = (double)d->alpha;
    double w[7] = {1.0 - 6.0 * al, al, al, al, al, al, al};
    bm_grid3d_stencil_desc sd = {d->dz, d->dy, d->dx, d->bc};
    for (uint32_t s = 0u; s < d->n_steps; s++) {
        ref_stencil7_d(&sd, a, b, w);
        double *t = a; a = b; b = t;
    }
    memcpy(out, a, vol * sizeof(double));
    free(a);
    free(b);
}

static double ref_pml_d(uint32_t z, uint32_t y, uint32_t x, uint32_t dz,
                        uint32_t dy, uint32_t dx, double damp, uint32_t pml)
{
    if (damp == 0.0) return 0.0;
    if (pml == 0u) return damp;
    uint32_t dbz = z < (dz - 1u - z) ? z : (dz - 1u - z);
    uint32_t dby = y < (dy - 1u - y) ? y : (dy - 1u - y);
    uint32_t dbx = x < (dx - 1u - x) ? x : (dx - 1u - x);
    uint32_t md = dbz < dby ? dbz : dby;
    if (dbx < md) md = dbx;
    if (md >= pml) return 0.0;
    double s = (double)(pml - md) / (double)pml;
    return damp * s * s;
}

static void ref_wave_steps_d(const bm_grid3d_wave_desc *d, const float *up_f,
                             const float *uc_f, double *out_curr,
                             double *out_prev)
{
    size_t vol = (size_t)d->dz * d->dy * d->dx;
    double *p = (double *)malloc(vol * sizeof(double));
    double *c = (double *)malloc(vol * sizeof(double));
    double *n = (double *)malloc(vol * sizeof(double));
    for (size_t i = 0u; i < vol; i++) {
        p[i] = (double)up_f[i];
        c[i] = (double)uc_f[i];
    }
    uint32_t rad = 1u;
    double fd0 = -6.0;
    double fd[4] = {1.0, 0.0, 0.0, 0.0};
    if (d->order == BM_GRID3D_WAVE_ORDER4) {
        rad = 2u; fd0 = -7.5; fd[0] = 4.0 / 3.0; fd[1] = -1.0 / 12.0;
    } else if (d->order == BM_GRID3D_WAVE_ORDER8) {
        rad = 4u; fd0 = -205.0 / 24.0;
        fd[0] = 8.0 / 5.0; fd[1] = -1.0 / 5.0;
        fd[2] = 8.0 / 315.0; fd[3] = -1.0 / 560.0;
    }
    double c2 = (double)d->c2, damp = (double)d->damping;
    for (uint32_t s = 0u; s < d->n_steps; s++) {
        for (uint32_t z = 0u; z < d->dz; z++) {
            for (uint32_t y = 0u; y < d->dy; y++) {
                for (uint32_t x = 0u; x < d->dx; x++) {
                    size_t idx = ((size_t)z * d->dy + y) * d->dx + x;
                    double uc = c[idx], up = p[idx];
                    double lap = fd0 * uc;
                    for (uint32_t m = 0u; m < rad; m++) {
                        int off = (int)(m + 1u);
                        double sm =
                            ref_load3d(c, (int)z, (int)y, (int)x - off, d->dz, d->dy, d->dx, d->bc) +
                            ref_load3d(c, (int)z, (int)y, (int)x + off, d->dz, d->dy, d->dx, d->bc) +
                            ref_load3d(c, (int)z, (int)y - off, (int)x, d->dz, d->dy, d->dx, d->bc) +
                            ref_load3d(c, (int)z, (int)y + off, (int)x, d->dz, d->dy, d->dx, d->bc) +
                            ref_load3d(c, (int)z - off, (int)y, (int)x, d->dz, d->dy, d->dx, d->bc) +
                            ref_load3d(c, (int)z + off, (int)y, (int)x, d->dz, d->dy, d->dx, d->bc);
                        lap += fd[m] * sm;
                    }
                    double g = ref_pml_d(z, y, x, d->dz, d->dy, d->dx, damp,
                                         d->pml_width);
                    n[idx] = (2.0 * uc - (1.0 - g) * up + c2 * lap) / (1.0 + g);
                }
            }
        }
        double *t = p; p = c; c = n; n = t;
    }
    memcpy(out_curr, c, vol * sizeof(double));
    if (out_prev != NULL) memcpy(out_prev, p, vol * sizeof(double));
    free(p); free(c); free(n);
}

static void ref_sep_conv_d(const bm_grid3d_sep_conv_desc *d, const float *in_f,
                           double *out, const float *kz, const float *ky,
                           const float *kx)
{
    size_t vol = (size_t)d->dz * d->dy * d->dx;
    double *t1 = (double *)malloc(vol * sizeof(double));
    double *t2 = (double *)malloc(vol * sizeof(double));
    double *src = (double *)malloc(vol * sizeof(double));
    for (uint32_t ch = 0u; ch < d->channels; ch++) {
        const float *ci = in_f + (size_t)ch * vol;
        double *co = out + (size_t)ch * vol;
        for (size_t i = 0u; i < vol; i++) src[i] = (double)ci[i];
        for (uint32_t z = 0u; z < d->dz; z++) {
            for (uint32_t y = 0u; y < d->dy; y++) {
                for (uint32_t x = 0u; x < d->dx; x++) {
                    double a = 0.0;
                    for (uint32_t k = 0u; k < 2u * d->rx + 1u; k++) {
                        a += (double)kx[k] *
                             ref_load3d(src, (int)z, (int)y,
                                        (int)x + (int)k - (int)d->rx, d->dz,
                                        d->dy, d->dx, d->bc);
                    }
                    t1[((size_t)z * d->dy + y) * d->dx + x] = a;
                }
            }
        }
        for (uint32_t z = 0u; z < d->dz; z++) {
            for (uint32_t y = 0u; y < d->dy; y++) {
                for (uint32_t x = 0u; x < d->dx; x++) {
                    double a = 0.0;
                    for (uint32_t k = 0u; k < 2u * d->ry + 1u; k++) {
                        a += (double)ky[k] *
                             ref_load3d(t1, (int)z,
                                        (int)y + (int)k - (int)d->ry, (int)x,
                                        d->dz, d->dy, d->dx, d->bc);
                    }
                    t2[((size_t)z * d->dy + y) * d->dx + x] = a;
                }
            }
        }
        for (uint32_t z = 0u; z < d->dz; z++) {
            for (uint32_t y = 0u; y < d->dy; y++) {
                for (uint32_t x = 0u; x < d->dx; x++) {
                    double a = 0.0;
                    for (uint32_t k = 0u; k < 2u * d->rz + 1u; k++) {
                        a += (double)kz[k] *
                             ref_load3d(t2, (int)z + (int)k - (int)d->rz,
                                        (int)y, (int)x, d->dz, d->dy, d->dx,
                                        d->bc);
                    }
                    co[((size_t)z * d->dy + y) * d->dx + x] = a;
                }
            }
        }
    }
    free(t1); free(t2); free(src);
}

static void ref_dw_conv3d_d(const bm_grid3d_dw_conv_desc *d, const float *in_f,
                            const float *w_f, const float *b_f, double *out)
{
    size_t vol = (size_t)d->dz * d->dy * d->dx;
    size_t kvol = (size_t)d->ksize * d->ksize * d->ksize;
    int rad = (int)(d->ksize >> 1);
    double *src = (double *)malloc(vol * sizeof(double));
    for (uint32_t b = 0u; b < d->batch; b++) {
        for (uint32_t ch = 0u; ch < d->channels; ch++) {
            size_t bc_off = ((size_t)b * d->channels + ch) * vol;
            for (size_t i = 0u; i < vol; i++) src[i] = (double)in_f[bc_off + i];
            const float *w = w_f + (size_t)ch * kvol;
            double bv = b_f != NULL ? (double)b_f[ch] : 0.0;
            for (uint32_t z = 0u; z < d->dz; z++) {
                for (uint32_t y = 0u; y < d->dy; y++) {
                    for (uint32_t x = 0u; x < d->dx; x++) {
                        double a = bv;
                        for (int kz = -rad; kz <= rad; kz++) {
                            for (int ky = -rad; ky <= rad; ky++) {
                                for (int kx = -rad; kx <= rad; kx++) {
                                    size_t wi =
                                        ((size_t)(kz + rad) * d->ksize +
                                         (size_t)(ky + rad)) *
                                            d->ksize +
                                        (size_t)(kx + rad);
                                    a += (double)w[wi] *
                                         ref_load3d(src, (int)z + kz,
                                                    (int)y + ky, (int)x + kx,
                                                    d->dz, d->dy, d->dx, d->bc);
                                }
                            }
                        }
                        if (d->act == BM_GRID3D_ACT_RELU) {
                            a = a > 0.0 ? a : 0.0;
                        } else if (d->act == BM_GRID3D_ACT_SILU) {
                            a = a / (1.0 + exp(-a));
                        }
                        out[bc_off + ((size_t)z * d->dy + y) * d->dx + x] = a;
                    }
                }
            }
        }
    }
    free(src);
}

static double max_abs_err_f32(const float *got, const double *ref, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) return INFINITY;
        double e = fabs((double)got[i] - ref[i]);
        if (e > mx) mx = e;
    }
    return mx;
}

static double max_abs_err_cfloat(const bm_cfloat *got, const double *rre,
                                 const double *rim, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i].re) || !isfinite(got[i].im)) return INFINITY;
        double er = fabs((double)got[i].re - rre[i]);
        double ei = fabs((double)got[i].im - rim[i]);
        if (er > mx) mx = er;
        if (ei > mx) mx = ei;
    }
    return mx;
}

// ---------------------------------------------------------------------------
// Non-Hardware CPU Tests
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_grid3d_fft_desc_check(NULL) == BM_ERR_ARG);
    bm_grid3d_fft_desc fd = {8u, 8u, 8u, BM_GRID3D_FFT_FORWARD,
                             BM_GRID3D_FFT_SCALE_NONE};
    CHECK(bm_grid3d_fft_desc_check(&fd) == BM_OK);
    CHECK(bm_grid3d_fft_c2c_bytes(&fd) == 512u * sizeof(bm_cfloat));
    CHECK(bm_grid3d_fft_real_bytes(&fd) == 512u * sizeof(float));
    CHECK(bm_grid3d_fft_r2c_bytes(&fd) == 8u * 8u * 5u * sizeof(bm_cfloat));

    bm_grid3d_fft_desc bad_fd = fd;
    bad_fd.dx = 6u; // non power-of-two
    CHECK(bm_grid3d_fft_desc_check(&bad_fd) == BM_ERR_ARG);
    CHECK(bm_grid3d_fft_c2c_bytes(&bad_fd) == 0u);
    bad_fd = fd; bad_fd.dz = 1u;
    CHECK(bm_grid3d_fft_desc_check(&bad_fd) == BM_ERR_ARG);
    bad_fd = fd; bad_fd.dy = 1024u;
    CHECK(bm_grid3d_fft_desc_check(&bad_fd) == BM_ERR_ARG);

    bm_cfloat buf[16];
    float fbuf[16];
    CHECK(bm_cpu_grid3d_fft_c2c(&fd, NULL, buf, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_grid3d_fft_c2c(&fd, buf, buf, 99u) == BM_ERR_RANGE);
    bm_grid3d_fft_desc inv_fd = {2u, 2u, 2u, BM_GRID3D_FFT_INVERSE,
                                 BM_GRID3D_FFT_SCALE_NONE};
    CHECK(bm_cpu_grid3d_fft_r2c(&inv_fd, fbuf, buf, 0u) == BM_ERR_ARG);
    bm_grid3d_fft_desc fwd_fd = {2u, 2u, 2u, BM_GRID3D_FFT_FORWARD,
                                 BM_GRID3D_FFT_SCALE_NONE};
    CHECK(bm_cpu_grid3d_fft_c2r(&fwd_fd, buf, fbuf, 0u) == BM_ERR_ARG);
    // Partial overlap rejected for C2C
    CHECK(bm_cpu_grid3d_fft_c2c(&fwd_fd, buf, buf + 1, 0u) == BM_ERR_ARG);

    bm_grid3d_stencil_desc sd = {4u, 4u, 4u, BM_GRID3D_BC_ZERO};
    CHECK(bm_grid3d_stencil_desc_check(&sd) == BM_OK);
    sd.dx = 0u;
    CHECK(bm_grid3d_stencil_desc_check(&sd) == BM_ERR_RANGE);
    sd.dx = 4u; sd.bc = (bm_grid3d_bc)9;
    CHECK(bm_grid3d_stencil_desc_check(&sd) == BM_ERR_ARG);

    float w7[7] = {-6, 1, 1, 1, 1, 1, 1};
    sd.bc = BM_GRID3D_BC_ZERO;
    sd.dz = sd.dy = sd.dx = 2u;
    CHECK(bm_cpu_grid3d_stencil7(&sd, fbuf, fbuf, w7, 0u) == BM_ERR_ARG);
    w7[0] = NAN;
    CHECK(bm_cpu_grid3d_stencil7(&sd, fbuf, fbuf + 8, w7, 0u) == BM_ERR_RANGE);

    bm_grid3d_heat_desc hd = {4u, 4u, 4u, 0u, 0.1f, BM_GRID3D_BC_ZERO};
    CHECK(bm_grid3d_heat_desc_check(&hd) == BM_ERR_RANGE);
    hd.n_steps = 2u; hd.alpha = INFINITY;
    CHECK(bm_grid3d_heat_desc_check(&hd) == BM_ERR_RANGE);

    bm_grid3d_wave_desc wd = {4u, 4u, 4u, 2u, 0.1f, -0.1f, 0u,
                              BM_GRID3D_WAVE_ORDER2, BM_GRID3D_BC_ZERO};
    CHECK(bm_grid3d_wave_desc_check(&wd) == BM_ERR_RANGE);
    wd.damping = 0.0f; wd.order = (bm_grid3d_wave_order)6;
    CHECK(bm_grid3d_wave_desc_check(&wd) == BM_ERR_ARG);

    bm_grid3d_sep_conv_desc scd = {2u, 4u, 4u, 4u, 8u, 1u, 1u,
                                   BM_GRID3D_BC_CLAMP};
    CHECK(bm_grid3d_sep_conv_desc_check(&scd) == BM_ERR_RANGE);

    bm_grid3d_dw_conv_desc dwd = {1u, 2u, 4u, 4u, 4u, 7u, BM_GRID3D_BC_ZERO,
                                  BM_GRID3D_ACT_NONE};
    CHECK(bm_grid3d_dw_conv_desc_check(&dwd) == BM_ERR_RANGE);
}

static void test_cpu_fft(void)
{
    const uint32_t shapes[][3] = {
        {2, 2, 2}, {4, 2, 8}, {4, 8, 16}, {8, 16, 4}, {16, 16, 16}, {8, 16, 32}
    };
    for (size_t si = 0u; si < sizeof shapes / sizeof shapes[0]; si++) {
        uint32_t dz = shapes[si][0], dy = shapes[si][1], dx = shapes[si][2];
        size_t vol = (size_t)dz * dy * dx;
        bm_cfloat *in = (bm_cfloat *)malloc(vol * sizeof *in);
        bm_cfloat *out = (bm_cfloat *)malloc(vol * sizeof *out);
        bm_cfloat *inv_out = (bm_cfloat *)malloc(vol * sizeof *inv_out);
        double *rre = (double *)malloc(vol * sizeof *rre);
        double *rim = (double *)malloc(vol * sizeof *rim);
        fill_cfloat(in, vol, 1001u + si);

        bm_grid3d_fft_desc fd = {dz, dy, dx, BM_GRID3D_FFT_FORWARD,
                                 BM_GRID3D_FFT_SCALE_NONE};
        CHECK(bm_cpu_grid3d_fft_c2c(&fd, in, out, 0u) == BM_OK);
        ref_fft3d_c2c_d(&fd, in, rre, rim);
        double err = max_abs_err_cfloat(out, rre, rim, vol);
        CHECK(err < 1e-4 * sqrt((double)vol));

        // Parseval energy conservation: sum|X|^2 == V * sum|x|^2
        double e_in = 0.0, e_out = 0.0;
        for (size_t i = 0u; i < vol; i++) {
            e_in += (double)in[i].re * in[i].re + (double)in[i].im * in[i].im;
            e_out += (double)out[i].re * out[i].re + (double)out[i].im * out[i].im;
        }
        CHECK(fabs(e_out - (double)vol * e_in) <= 1e-4 * (double)vol * e_in + 1e-6);

        // In-place C2C parity
        memcpy(inv_out, in, vol * sizeof *in);
        CHECK(bm_cpu_grid3d_fft_c2c(&fd, inv_out, inv_out, 1u) == BM_OK);
        CHECK(max_abs_err_cfloat(inv_out, rre, rim, vol) < 1e-4 * sqrt((double)vol));

        // Inverse with SCALE_INV_N recovers exact input
        bm_grid3d_fft_desc id = {dz, dy, dx, BM_GRID3D_FFT_INVERSE,
                                 BM_GRID3D_FFT_SCALE_INV_N};
        CHECK(bm_cpu_grid3d_fft_c2c(&id, out, inv_out, 0u) == BM_OK);
        double max_rt = 0.0;
        for (size_t i = 0u; i < vol; i++) {
            double er = fabs((double)inv_out[i].re - (double)in[i].re);
            double ei = fabs((double)inv_out[i].im - (double)in[i].im);
            if (er > max_rt) max_rt = er;
            if (ei > max_rt) max_rt = ei;
        }
        CHECK(max_rt < 2e-5);

        // R2C + C2R invertibility & Hermitian half-spectrum match
        float *rin = (float *)malloc(vol * sizeof(float));
        float *rout = (float *)malloc(vol * sizeof(float));
        uint32_t hx = dx / 2u + 1u;
        size_t hvol = (size_t)dz * dy * hx;
        bm_cfloat *hout = (bm_cfloat *)malloc(hvol * sizeof(bm_cfloat));
        fill_f32(rin, vol, 2001u + si);
        for (size_t i = 0u; i < vol; i++) {
            in[i].re = rin[i];
            in[i].im = 0.0f;
        }
        ref_fft3d_c2c_d(&fd, in, rre, rim);
        CHECK(bm_cpu_grid3d_fft_r2c(&fd, rin, hout, 0u) == BM_OK);
        double r2c_err = 0.0;
        for (uint32_t z = 0u; z < dz; z++) {
            for (uint32_t y = 0u; y < dy; y++) {
                for (uint32_t x = 0u; x < hx; x++) {
                    size_t hi = ((size_t)z * dy + y) * hx + x;
                    size_t fi = ((size_t)z * dy + y) * dx + x;
                    double er = fabs((double)hout[hi].re - rre[fi]);
                    double ei = fabs((double)hout[hi].im - rim[fi]);
                    if (er > r2c_err) r2c_err = er;
                    if (ei > r2c_err) r2c_err = ei;
                }
            }
        }
        CHECK(r2c_err < 1e-4 * sqrt((double)vol));

        CHECK(bm_cpu_grid3d_fft_c2r(&id, hout, rout, 0u) == BM_OK);
        double c2r_err = 0.0;
        for (size_t i = 0u; i < vol; i++) {
            double e = fabs((double)rout[i] - (double)rin[i]);
            if (e > c2r_err) c2r_err = e;
        }
        CHECK(c2r_err < 2e-5);

        free(rin); free(rout); free(hout);
        free(in); free(out); free(inv_out); free(rre); free(rim);
    }
}

static void test_cpu_stencils_and_pdes(void)
{
    const uint32_t shapes[][3] = {{1, 1, 1}, {3, 5, 7}, {17, 13, 19}};
    const bm_grid3d_bc bcs[3] = {BM_GRID3D_BC_ZERO, BM_GRID3D_BC_CLAMP,
                                 BM_GRID3D_BC_PERIODIC};
    float w7[7] = {-5.75f, 0.8f, 1.1f, 0.9f, 1.05f, 0.95f, 0.95f};
    double w7d[7];
    for (int i = 0; i < 7; i++) w7d[i] = (double)w7[i];
    float w27[27];
    double w27d[27];
    fill_f32(w27, 27u, 3333u);
    for (int i = 0; i < 27; i++) w27d[i] = (double)w27[i];

    for (size_t si = 0u; si < 3u; si++) {
        uint32_t dz = shapes[si][0], dy = shapes[si][1], dx = shapes[si][2];
        size_t vol = (size_t)dz * dy * dx;
        float *in_f = (float *)malloc(vol * sizeof(float));
        float *out_f = (float *)malloc(vol * sizeof(float));
        double *in_d = (double *)malloc(vol * sizeof(double));
        double *out_d = (double *)malloc(vol * sizeof(double));
        double *ref = (double *)malloc(vol * sizeof(double));
        fill_f32(in_f, vol, 4001u + si);
        for (size_t i = 0u; i < vol; i++) in_d[i] = (double)in_f[i];

        for (int bi = 0; bi < 3; bi++) {
            bm_grid3d_stencil_desc sd = {dz, dy, dx, bcs[bi]};
            ref_stencil7_d(&sd, in_d, ref, w7d);
            CHECK(bm_cpu_grid3d_stencil7(&sd, in_f, out_f, w7, 0u) == BM_OK);
            CHECK(max_abs_err_f32(out_f, ref, vol) < 1e-5);
            CHECK(bm_cpu_grid3d_stencil7_f64(&sd, in_d, out_d, w7d, 0u) == BM_OK);
            double e64 = 0.0;
            for (size_t i = 0u; i < vol; i++) {
                double e = fabs(out_d[i] - ref[i]);
                if (e > e64) e64 = e;
            }
            CHECK(e64 < 1e-13);

            ref_stencil27_d(&sd, in_d, ref, w27d);
            CHECK(bm_cpu_grid3d_stencil27(&sd, in_f, out_f, w27, 0u) == BM_OK);
            CHECK(max_abs_err_f32(out_f, ref, vol) < 2e-5);
            CHECK(bm_cpu_grid3d_stencil27_f64(&sd, in_d, out_d, w27d, 0u) == BM_OK);
            e64 = 0.0;
            for (size_t i = 0u; i < vol; i++) {
                double e = fabs(out_d[i] - ref[i]);
                if (e > e64) e64 = e;
            }
            CHECK(e64 < 1e-13);
        }
        free(in_f); free(out_f); free(in_d); free(out_d); free(ref);
    }

    // Analytical 3D Heat Equation eigenmode decay on periodic 16x16x16
    {
        uint32_t D = 16u;
        size_t vol = (size_t)D * D * D;
        float *u0 = (float *)malloc(vol * sizeof(float));
        float *uT = (float *)malloc(vol * sizeof(float));
        float alpha = 0.1f;
        uint32_t steps = 8u;
        double s_mode = sin(TEST_PI * 1.0 / D);
        double decay = pow(1.0 - 12.0 * (double)alpha * s_mode * s_mode, (double)steps);
        for (uint32_t z = 0u; z < D; z++) {
            for (uint32_t y = 0u; y < D; y++) {
                for (uint32_t x = 0u; x < D; x++) {
                    double v = cos(2.0 * TEST_PI * z / D) *
                               cos(2.0 * TEST_PI * y / D) *
                               cos(2.0 * TEST_PI * x / D);
                    u0[(z * D + y) * D + x] = (float)v;
                }
            }
        }
        bm_grid3d_heat_desc hd = {D, D, D, steps, alpha, BM_GRID3D_BC_PERIODIC};
        CHECK(bm_cpu_grid3d_heat_steps(&hd, u0, uT, 0u) == BM_OK);
        double mx = 0.0;
        for (size_t i = 0u; i < vol; i++) {
            double e = fabs((double)uT[i] - decay * (double)u0[i]);
            if (e > mx) mx = e;
        }
        CHECK(mx < 1e-5);
        free(u0); free(uT);
    }

    // Wave FDTD: Orders 2, 4, 8, n_steps=1..9, damping + PML + discrete energy conservation
    {
        uint32_t dz = 11u, dy = 13u, dx = 15u;
        size_t vol = (size_t)dz * dy * dx;
        float *up = (float *)malloc(vol * sizeof(float));
        float *uc = (float *)malloc(vol * sizeof(float));
        float *oc = (float *)malloc(vol * sizeof(float));
        float *op = (float *)malloc(vol * sizeof(float));
        double *rc = (double *)malloc(vol * sizeof(double));
        double *rp = (double *)malloc(vol * sizeof(double));
        fill_f32(up, vol, 5001u);
        fill_f32(uc, vol, 5002u);

        const bm_grid3d_wave_order ords[3] = {BM_GRID3D_WAVE_ORDER2,
                                              BM_GRID3D_WAVE_ORDER4,
                                              BM_GRID3D_WAVE_ORDER8};
        const uint32_t steps_list[5] = {1u, 2u, 4u, 5u, 9u};
        for (int oi = 0; oi < 3; oi++) {
            for (int si = 0; si < 5; si++) {
                bm_grid3d_wave_desc wd = {
                    dz, dy, dx, steps_list[si], 0.04f,
                    (oi == 1) ? 0.15f : 0.0f, (oi == 1) ? 3u : 0u,
                    ords[oi], bcs[(oi + si) % 3]
                };
                ref_wave_steps_d(&wd, up, uc, rc, rp);
                CHECK(bm_cpu_grid3d_wave_steps(&wd, up, uc, oc, op, 0u) == BM_OK);
                CHECK(max_abs_err_f32(oc, rc, vol) < 5e-5);
                CHECK(max_abs_err_f32(op, rp, vol) < 5e-5);
                // Also verify u_out_prev == NULL
                CHECK(bm_cpu_grid3d_wave_steps(&wd, up, uc, oc, NULL, 0u) == BM_OK);
                CHECK(max_abs_err_f32(oc, rc, vol) < 5e-5);
            }
        }

        // Lossless periodic discrete wave energy conservation:
        // E^n = sum (u^{n+1} - u^n)^2 - c2 * sum u^{n+1} * lap(u^n)
        bm_grid3d_wave_desc ew = {dz, dy, dx, 12u, 0.08f, 0.0f, 0u,
                                  BM_GRID3D_WAVE_ORDER2, BM_GRID3D_BC_PERIODIC};
        CHECK(bm_cpu_grid3d_wave_steps(&ew, up, uc, oc, op, 0u) == BM_OK);
        bm_grid3d_stencil_desc lsd = {dz, dy, dx, BM_GRID3D_BC_PERIODIC};
        float l7[7] = {-6, 1, 1, 1, 1, 1, 1};
        float *lap0 = (float *)malloc(vol * sizeof(float));
        float *lapT = (float *)malloc(vol * sizeof(float));
        CHECK(bm_cpu_grid3d_stencil7(&lsd, up, lap0, l7, 0u) == BM_OK);
        CHECK(bm_cpu_grid3d_stencil7(&lsd, op, lapT, l7, 0u) == BM_OK);
        double e0 = 0.0, eT = 0.0;
        for (size_t i = 0u; i < vol; i++) {
            double d0 = (double)uc[i] - (double)up[i];
            double dT = (double)oc[i] - (double)op[i];
            e0 += d0 * d0 - 0.08 * (double)uc[i] * (double)lap0[i];
            eT += dT * dT - 0.08 * (double)oc[i] * (double)lapT[i];
        }
        CHECK(fabs(eT - e0) <= 1e-4 * fabs(e0));
        free(lap0); free(lapT);
        free(up); free(uc); free(oc); free(op); free(rc); free(rp);
    }
}

static void test_cpu_convs(void)
{
    const bm_grid3d_bc bcs[3] = {BM_GRID3D_BC_ZERO, BM_GRID3D_BC_CLAMP,
                                 BM_GRID3D_BC_PERIODIC};
    // Separable 3D conv across radii 0, 1, 3, 7 and multi-channel odd sizes
    {
        uint32_t C = 2u, dz = 9u, dy = 11u, dx = 13u;
        size_t tot = (size_t)C * dz * dy * dx;
        float *in_f = (float *)malloc(tot * sizeof(float));
        float *out_f = (float *)malloc(tot * sizeof(float));
        double *ref = (double *)malloc(tot * sizeof(double));
        fill_f32(in_f, tot, 6001u);
        float kx[15], ky[15], kz[15];
        fill_f32(kx, 15u, 6002u);
        fill_f32(ky, 15u, 6003u);
        fill_f32(kz, 15u, 6004u);

        const uint32_t rads[][3] = {{0, 0, 0}, {1, 2, 0}, {3, 1, 2}, {7, 4, 3}};
        for (size_t ri = 0u; ri < 4u; ri++) {
            bm_grid3d_sep_conv_desc d = {C, dz, dy, dx, rads[ri][0],
                                         rads[ri][1], rads[ri][2], bcs[ri % 3]};
            ref_sep_conv_d(&d, in_f, ref, kz, ky, kx);
            CHECK(bm_cpu_grid3d_sep_conv(&d, in_f, out_f, kz, ky, kx, 0u) == BM_OK);
            CHECK(max_abs_err_f32(out_f, ref, tot) < 1e-4);
        }
        free(in_f); free(out_f); free(ref);
    }

    // 3D Depthwise conv (ksize=3 & 5, with/without bias, NONE/RELU/SILU, all BCs)
    {
        uint32_t B = 2u, C = 3u, dz = 7u, dy = 9u, dx = 11u;
        size_t tot = (size_t)B * C * dz * dy * dx;
        float *in_f = (float *)malloc(tot * sizeof(float));
        float *out_f = (float *)malloc(tot * sizeof(float));
        double *ref = (double *)malloc(tot * sizeof(double));
        float *w = (float *)malloc((size_t)C * 125u * sizeof(float));
        float *bias = (float *)malloc((size_t)C * sizeof(float));
        fill_f32(in_f, tot, 7001u);
        fill_f32(w, (size_t)C * 125u, 7002u);
        fill_f32(bias, C, 7003u);

        const uint32_t ks_list[2] = {3u, 5u};
        const bm_grid3d_act acts[3] = {BM_GRID3D_ACT_NONE, BM_GRID3D_ACT_RELU,
                                       BM_GRID3D_ACT_SILU};
        for (int ki = 0; ki < 2; ki++) {
            for (int ai = 0; ai < 3; ai++) {
                bm_grid3d_dw_conv_desc d = {B, C, dz, dy, dx, ks_list[ki],
                                            bcs[(ki + ai) % 3], acts[ai]};
                const float *bp = (ai == 0) ? NULL : bias;
                ref_dw_conv3d_d(&d, in_f, w, bp, ref);
                CHECK(bm_cpu_grid3d_dw_conv3d(&d, in_f, w, bp, out_f, 0u) == BM_OK);
                CHECK(max_abs_err_f32(out_f, ref, tot) < 2e-4);
            }
        }
        free(in_f); free(out_f); free(ref); free(w); free(bias);
    }
}

static void *cpu_stress_worker(void *arg)
{
    uint32_t tid = *(uint32_t *)arg;
    size_t vol = 8u * 8u * 8u;
    bm_cfloat *cin = (bm_cfloat *)malloc(vol * sizeof *cin);
    bm_cfloat *cout = (bm_cfloat *)malloc(vol * sizeof *cout);
    float *fin = (float *)malloc(vol * sizeof *fin);
    float *fout = (float *)malloc(vol * sizeof *fout);
    fill_cfloat(cin, vol, 8000u + tid);
    fill_f32(fin, vol, 8100u + tid);
    float w7[7] = {-6, 1, 1, 1, 1, 1, 1};
    bm_grid3d_fft_desc fd = {8u, 8u, 8u, BM_GRID3D_FFT_FORWARD,
                             BM_GRID3D_FFT_SCALE_NONE};
    bm_grid3d_stencil_desc sd = {8u, 8u, 8u, BM_GRID3D_BC_ZERO};
    bm_grid3d_heat_desc hd = {8u, 8u, 8u, 3u, 0.1f, BM_GRID3D_BC_CLAMP};
    for (int it = 0; it < 6; it++) {
        CHECK(bm_cpu_grid3d_fft_c2c(&fd, cin, cout, 2u) == BM_OK);
        CHECK(bm_cpu_grid3d_stencil7(&sd, fin, fout, w7, 2u) == BM_OK);
        CHECK(bm_cpu_grid3d_heat_steps(&hd, fin, fout, 2u) == BM_OK);
    }
    free(cin); free(cout); free(fin); free(fout);
    return NULL;
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    uint32_t ids[4] = {0u, 1u, 2u, 3u};
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, cpu_stress_worker, &ids[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
    }
}

// ---------------------------------------------------------------------------
// Hardware GPU, Whole-Machine HETERO, Composable _encode, Private Buffer,
// Apple MPSGraph/vDSP Parity, & 4-Caller Shared-Handle TSan Stress Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 64u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_priv_buf(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 64u
                            options:MTLResourceStorageModePrivate];
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src, size_t soff,
                      id<MTLBuffer> dst, size_t doff, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src
          sourceOffset:soff
              toBuffer:dst
     destinationOffset:doff
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
}

static int check_canary(const uint8_t *buf, size_t pre, size_t payload,
                        size_t post)
{
    for (size_t i = 0u; i < pre; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    for (size_t i = pre + payload; i < pre + payload + post; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_fft_all_tiers(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  bm_gpu_grid3d *eng_gpu,
                                  bm_gpu_grid3d *eng_het,
                                  bm_gpu_grid3d *eng_auto)
{
    // Covers register-only (2,4,8), multi-row/pencil (16,32,64,128,256,512),
    // fused 64x64 XY slab, and L2-chunked 128x128x128!
    const uint32_t shapes[][3] = {
        {2, 2, 2},     {4, 8, 16},    {32, 16, 8},
        {64, 64, 64},  {8, 16, 256},  {4, 8, 512},
        {32, 64, 128}, {64, 128, 64},
    };
    for (size_t si = 0u; si < sizeof shapes / sizeof shapes[0]; si++) {
        uint32_t dz = shapes[si][0], dy = shapes[si][1], dx = shapes[si][2];
        size_t vol = (size_t)dz * dy * dx;
        uint32_t hx = dx / 2u + 1u;
        size_t hvol = (size_t)dz * dy * hx;

        bm_grid3d_fft_desc fd = {dz, dy, dx, BM_GRID3D_FFT_FORWARD,
                                 BM_GRID3D_FFT_SCALE_NONE};
        bm_grid3d_fft_desc invd = {dz, dy, dx, BM_GRID3D_FFT_INVERSE,
                                   BM_GRID3D_FFT_SCALE_INV_N};
        size_t cbytes = bm_grid3d_fft_c2c_bytes(&fd);
        size_t rbytes = bm_grid3d_fft_real_bytes(&fd);
        size_t hbytes = bm_grid3d_fft_r2c_bytes(&fd);

        id<MTLBuffer> cin = make_shared_buf(dev, cbytes);
        id<MTLBuffer> cout = make_shared_buf(dev, cbytes);
        id<MTLBuffer> cinv = make_shared_buf(dev, cbytes);
        fill_cfloat((bm_cfloat *)cin.contents, vol, 9100u + si);

        bm_cfloat *cpu_ref = (bm_cfloat *)malloc(cbytes);
        CHECK(bm_cpu_grid3d_fft_c2c(&fd, (const bm_cfloat *)cin.contents,
                                    cpu_ref, 0u) == BM_OK);

        double gns = 0.0;
        CHECK(bm_gpu_grid3d_fft_c2c(eng_gpu, &fd, (__bridge void *)cin,
                                    (__bridge void *)cout, &gns) == BM_OK);
        CHECK(gns > 0.0);
        double max_d = 0.0;
        const bm_cfloat *gp = (const bm_cfloat *)cout.contents;
        for (size_t i = 0u; i < vol; i++) {
            double er = fabs((double)gp[i].re - (double)cpu_ref[i].re);
            double ei = fabs((double)gp[i].im - (double)cpu_ref[i].im);
            if (er > max_d) max_d = er;
            if (ei > max_d) max_d = ei;
        }
        CHECK(max_d < 5e-4 * sqrt((double)vol));

        // In-place GPU C2C
        memcpy(cinv.contents, cin.contents, cbytes);
        CHECK(bm_gpu_grid3d_fft_c2c(eng_gpu, &fd, (__bridge void *)cinv,
                                    (__bridge void *)cinv, NULL) == BM_OK);
        max_d = 0.0;
        const bm_cfloat *ip = (const bm_cfloat *)cinv.contents;
        for (size_t i = 0u; i < vol; i++) {
            double er = fabs((double)ip[i].re - (double)cpu_ref[i].re);
            double ei = fabs((double)ip[i].im - (double)cpu_ref[i].im);
            if (er > max_d) max_d = er;
            if (ei > max_d) max_d = ei;
        }
        CHECK(max_d < 5e-4 * sqrt((double)vol));

        // Inverse GPU C2C recovers input
        CHECK(bm_gpu_grid3d_fft_c2c(eng_gpu, &invd, (__bridge void *)cout,
                                    (__bridge void *)cinv, NULL) == BM_OK);
        max_d = 0.0;
        const bm_cfloat *orig = (const bm_cfloat *)cin.contents;
        for (size_t i = 0u; i < vol; i++) {
            double er = fabs((double)ip[i].re - (double)orig[i].re);
            double ei = fabs((double)ip[i].im - (double)orig[i].im);
            if (er > max_d) max_d = er;
            if (ei > max_d) max_d = ei;
        }
        CHECK(max_d < 5e-5);

        // HETERO C2C (run 5 times to exercise cal_wait calls 0..3 + steady state!)
        for (int rep = 0; rep < 5; rep++) {
            memset(cout.contents, 0, cbytes);
            CHECK(bm_gpu_grid3d_fft_c2c(eng_het, &fd, (__bridge void *)cin,
                                        (__bridge void *)cout, NULL) == BM_OK);
        }
        max_d = 0.0;
        for (size_t i = 0u; i < vol; i++) {
            double er = fabs((double)gp[i].re - (double)cpu_ref[i].re);
            double ei = fabs((double)gp[i].im - (double)cpu_ref[i].im);
            if (er > max_d) max_d = er;
            if (ei > max_d) max_d = ei;
        }
        CHECK(max_d < 5e-4 * sqrt((double)vol));

        // R2C -> C2R invertibility on GPU, HETERO, and AUTO
        id<MTLBuffer> rin = make_shared_buf(dev, rbytes);
        id<MTLBuffer> hout = make_shared_buf(dev, hbytes);
        id<MTLBuffer> rout = make_shared_buf(dev, rbytes);
        fill_f32((float *)rin.contents, vol, 9200u + si);

        bm_cfloat *cpu_r2c = (bm_cfloat *)malloc(hbytes);
        CHECK(bm_cpu_grid3d_fft_r2c(&fd, (const float *)rin.contents, cpu_r2c,
                                    0u) == BM_OK);

        bm_gpu_grid3d *engs[3] = {eng_gpu, eng_het, eng_auto};
        for (int ei = 0; ei < 3; ei++) {
            memset(hout.contents, 0, hbytes);
            memset(rout.contents, 0, rbytes);
            CHECK(bm_gpu_grid3d_fft_r2c(engs[ei], &fd, (__bridge void *)rin,
                                        (__bridge void *)hout, NULL) == BM_OK);
            const bm_cfloat *hp = (const bm_cfloat *)hout.contents;
            double rh_err = 0.0;
            for (size_t i = 0u; i < hvol; i++) {
                double e0 = fabs((double)hp[i].re - (double)cpu_r2c[i].re);
                double e1 = fabs((double)hp[i].im - (double)cpu_r2c[i].im);
                if (e0 > rh_err) rh_err = e0;
                if (e1 > rh_err) rh_err = e1;
            }
            CHECK(rh_err < 5e-4 * sqrt((double)vol));

            CHECK(bm_gpu_grid3d_fft_c2r(engs[ei], &invd, (__bridge void *)hout,
                                        (__bridge void *)rout, NULL) == BM_OK);
            const float *rp = (const float *)rout.contents;
            const float *ri = (const float *)rin.contents;
            double rr_err = 0.0;
            for (size_t i = 0u; i < vol; i++) {
                double e = fabs((double)rp[i] - (double)ri[i]);
                if (e > rr_err) rr_err = e;
            }
            CHECK(rr_err < 5e-5);
        }

        // Apple MPSGraph 3D FFT parity on 64x64x64 and 32x64x128
        if ((dz == 64u && dy == 64u && dx == 64u) ||
            (dz == 32u && dy == 64u && dx == 128u)) {
            MPSGraph *g = [MPSGraph new];
            NSArray<NSNumber *> *sh = @[@(dz), @(dy), @(dx)];
            MPSGraphTensor *ti =
                [g placeholderWithShape:sh
                               dataType:MPSDataTypeComplexFloat32
                                   name:@"x"];
            MPSGraphFFTDescriptor *fdesc = [MPSGraphFFTDescriptor descriptor];
            fdesc.inverse = NO;
            fdesc.scalingMode = MPSGraphFFTScalingModeNone;
            MPSGraphTensor *to =
                [g fastFourierTransformWithTensor:ti
                                             axes:@[@0, @1, @2]
                                       descriptor:fdesc
                                             name:@"fft3d"];
            id<MTLBuffer> mout = make_shared_buf(dev, cbytes);
            MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:cin
                            shape:sh
                         dataType:MPSDataTypeComplexFloat32];
            MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:mout
                            shape:sh
                         dataType:MPSDataTypeComplexFloat32];
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:mcb
                               feeds:@{ti : td_in}
                    targetOperations:nil
                   resultsDictionary:@{to : td_out}
                 executionDescriptor:nil];
            [mcb commit];
            [mcb waitUntilCompleted];
            CHECK(mcb.status == MTLCommandBufferStatusCompleted);
            CHECK(bm_gpu_grid3d_fft_c2c(eng_gpu, &fd, (__bridge void *)cin,
                                        (__bridge void *)cout, NULL) == BM_OK);
            const bm_cfloat *mp = (const bm_cfloat *)mout.contents;
            double mdiff = 0.0;
            for (size_t i = 0u; i < vol; i++) {
                double e0 = fabs((double)gp[i].re - (double)mp[i].re);
                double e1 = fabs((double)gp[i].im - (double)mp[i].im);
                if (e0 > mdiff) mdiff = e0;
                if (e1 > mdiff) mdiff = e1;
            }
            CHECK(mdiff < 5e-4 * sqrt((double)vol));
        }
        free(cpu_ref);
        free(cpu_r2c);
    }
}

static void test_hw_volumetric_ops(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   bm_gpu_grid3d *eng_gpu,
                                   bm_gpu_grid3d *eng_het,
                                   bm_gpu_grid3d *eng_cpu,
                                   bm_gpu_grid3d *eng_auto)
{
    const bm_grid3d_bc bcs[3] = {BM_GRID3D_BC_ZERO, BM_GRID3D_BC_CLAMP,
                                 BM_GRID3D_BC_PERIODIC};
    // 1. Stencil 7 & 27 across odd/prime/1-wide shapes, all 3 BCs, all 4 modes
    const uint32_t sshapes[][3] = {{1, 1, 1}, {3, 5, 7}, {33, 19, 41}};
    float w7[7] = {-6.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    double w7d[7] = {-6, 1, 1, 1, 1, 1, 1};
    float w27[27];
    double w27d[27];
    fill_f32(w27, 27u, 9301u);
    for (int i = 0; i < 27; i++) w27d[i] = (double)w27[i];

    bm_gpu_grid3d *modes[4] = {eng_gpu, eng_het, eng_cpu, eng_auto};
    for (size_t si = 0u; si < 3u; si++) {
        uint32_t dz = sshapes[si][0], dy = sshapes[si][1], dx = sshapes[si][2];
        size_t vol = (size_t)dz * dy * dx;
        size_t bytes = vol * sizeof(float);
        id<MTLBuffer> ib = make_shared_buf(dev, bytes);
        id<MTLBuffer> ob = make_shared_buf(dev, bytes);
        fill_f32((float *)ib.contents, vol, 9400u + si);
        double *ind = (double *)malloc(vol * sizeof(double));
        double *ref = (double *)malloc(vol * sizeof(double));
        for (size_t i = 0u; i < vol; i++) ind[i] = (double)((float *)ib.contents)[i];

        for (int bi = 0; bi < 3; bi++) {
            bm_grid3d_stencil_desc sd = {dz, dy, dx, bcs[bi]};
            ref_stencil7_d(&sd, ind, ref, w7d);
            for (int mi = 0; mi < 4; mi++) {
                memset(ob.contents, 0, bytes);
                CHECK(bm_gpu_grid3d_stencil7(modes[mi], &sd, (__bridge void *)ib,
                                             (__bridge void *)ob, w7,
                                             NULL) == BM_OK);
                CHECK(max_abs_err_f32((const float *)ob.contents, ref, vol) < 2e-5);
            }
            ref_stencil27_d(&sd, ind, ref, w27d);
            for (int mi = 0; mi < 4; mi++) {
                memset(ob.contents, 0, bytes);
                CHECK(bm_gpu_grid3d_stencil27(modes[mi], &sd, (__bridge void *)ib,
                                              (__bridge void *)ob, w27,
                                              NULL) == BM_OK);
                CHECK(max_abs_err_f32((const float *)ob.contents, ref, vol) < 5e-5);
            }
        }

        // Apple MPSGraph convolution3D parity on 33x19x41 BC_ZERO (stencil27)
        if (dz == 33u) {
            MPSGraph *g = [MPSGraph new];
            NSArray<NSNumber *> *xsh = @[@1, @1, @(dz), @(dy), @(dx)];
            NSArray<NSNumber *> *wsh = @[@1, @1, @3, @3, @3];
            MPSGraphTensor *tx = [g placeholderWithShape:xsh
                                                dataType:MPSDataTypeFloat32
                                                    name:@"x"];
            MPSGraphTensor *tw = [g placeholderWithShape:wsh
                                                dataType:MPSDataTypeFloat32
                                                    name:@"w"];
            MPSGraphConvolution3DOpDescriptor *cd =
                [MPSGraphConvolution3DOpDescriptor
                    descriptorWithStrideInX:1 strideInY:1 strideInZ:1
                            dilationRateInX:1 dilationRateInY:1 dilationRateInZ:1
                                     groups:1
                               paddingStyle:MPSGraphPaddingStyleExplicit
                                 dataLayout:MPSGraphTensorNamedDataLayoutNCDHW
                              weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
            [cd setExplicitPaddingWithPaddingLeft:1 paddingRight:1
                                       paddingTop:1 paddingBottom:1
                                     paddingFront:1 paddingBack:1];
            MPSGraphTensor *ty = [g convolution3DWithSourceTensor:tx
                                                    weightsTensor:tw
                                                       descriptor:cd
                                                             name:@"c3d"];
            id<MTLBuffer> wb = make_shared_buf(dev, 27u * sizeof(float));
            memcpy(wb.contents, w27, 27u * sizeof(float));
            id<MTLBuffer> mob = make_shared_buf(dev, bytes);
            MPSGraphTensorData *tdx = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:ib shape:xsh dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *tdw = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:wb shape:wsh dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *tdy = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:mob shape:xsh dataType:MPSDataTypeFloat32];
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:mcb
                               feeds:@{tx : tdx, tw : tdw}
                    targetOperations:nil
                   resultsDictionary:@{ty : tdy}
                 executionDescriptor:nil];
            [mcb commit];
            [mcb waitUntilCompleted];
            CHECK(mcb.status == MTLCommandBufferStatusCompleted);
            bm_grid3d_stencil_desc sd0 = {dz, dy, dx, BM_GRID3D_BC_ZERO};
            ref_stencil27_d(&sd0, ind, ref, w27d);
            CHECK(max_abs_err_f32((const float *)mob.contents, ref, vol) < 5e-5);
        }
        free(ind); free(ref);
    }

    // 2. Heat & Wave FDTD (tiny < 8 fallback + >= 8 TB=4, steps 1,4,5,8,12,16,
    //    all 3 BCs, Orders 2/4/8, uniform damping + PML sponge, HETERO + GPU!)
    {
        const uint32_t pshapes[][3] = {{5, 6, 7}, {19, 25, 31}};
        for (size_t si = 0u; si < 2u; si++) {
            uint32_t dz = pshapes[si][0], dy = pshapes[si][1], dx = pshapes[si][2];
            size_t vol = (size_t)dz * dy * dx;
            size_t bytes = vol * sizeof(float);
            id<MTLBuffer> ib = make_shared_buf(dev, bytes);
            id<MTLBuffer> ib2 = make_shared_buf(dev, bytes);
            id<MTLBuffer> ob = make_shared_buf(dev, bytes);
            id<MTLBuffer> ob2 = make_shared_buf(dev, bytes);
            fill_f32((float *)ib.contents, vol, 9500u + si);
            fill_f32((float *)ib2.contents, vol, 9510u + si);
            double *rc = (double *)malloc(vol * sizeof(double));
            double *rp = (double *)malloc(vol * sizeof(double));

            const uint32_t hsteps[4] = {1u, 4u, 5u, 9u};
            for (int hi = 0; hi < 4; hi++) {
                for (int bi = 0; bi < 3; bi++) {
                    bm_grid3d_heat_desc hd = {dz, dy, dx, hsteps[hi], 0.08f,
                                              bcs[bi]};
                    ref_heat_steps_d(&hd, (const float *)ib.contents, rc);
                    CHECK(bm_gpu_grid3d_heat_steps(eng_gpu, &hd,
                                                   (__bridge void *)ib,
                                                   (__bridge void *)ob,
                                                   NULL) == BM_OK);
                    CHECK(max_abs_err_f32((const float *)ob.contents, rc, vol) < 5e-5);
                    if (hi == 2 && bi == 0) {
                        CHECK(bm_gpu_grid3d_heat_steps(eng_het, &hd,
                                                       (__bridge void *)ib,
                                                       (__bridge void *)ob,
                                                       NULL) == BM_OK);
                        CHECK(max_abs_err_f32((const float *)ob.contents, rc,
                                              vol) < 5e-5);
                    }
                }
            }

            const uint32_t wsteps[6] = {1u, 4u, 5u, 8u, 12u, 16u};
            for (int wi = 0; wi < 6; wi++) {
                for (int bi = 0; bi < 3; bi++) {
                    bm_grid3d_wave_desc wd = {
                        dz, dy, dx, wsteps[wi], 0.05f,
                        (wi == 3) ? 0.12f : 0.0f, (wi == 3) ? 3u : 0u,
                        BM_GRID3D_WAVE_ORDER2, bcs[bi]
                    };
                    ref_wave_steps_d(&wd, (const float *)ib.contents,
                                     (const float *)ib2.contents, rc, rp);
                    memset(ob.contents, 0, bytes);
                    memset(ob2.contents, 0, bytes);
                    CHECK(bm_gpu_grid3d_wave_steps(
                              eng_gpu, &wd, (__bridge void *)ib,
                              (__bridge void *)ib2, (__bridge void *)ob,
                              (__bridge void *)ob2, NULL) == BM_OK);
                    CHECK(max_abs_err_f32((const float *)ob.contents, rc, vol) < 1e-4);
                    CHECK(max_abs_err_f32((const float *)ob2.contents, rp, vol) < 1e-4);
                    if (wi == 1 && bi == 0) {
                        CHECK(bm_gpu_grid3d_wave_steps(
                                  eng_het, &wd, (__bridge void *)ib,
                                  (__bridge void *)ib2, (__bridge void *)ob,
                                  (__bridge void *)ob2, NULL) == BM_OK);
                        CHECK(max_abs_err_f32((const float *)ob.contents, rc,
                                              vol) < 1e-4);
                        CHECK(max_abs_err_f32((const float *)ob2.contents, rp,
                                              vol) < 1e-4);
                    }
                }
            }
            // Also verify Orders 4 & 8 on GPU
            const bm_grid3d_wave_order hord[2] = {BM_GRID3D_WAVE_ORDER4,
                                                  BM_GRID3D_WAVE_ORDER8};
            for (int oi = 0; oi < 2; oi++) {
                bm_grid3d_wave_desc wd = {dz, dy, dx, 3u, 0.03f, 0.05f, 0u,
                                          hord[oi], BM_GRID3D_BC_PERIODIC};
                ref_wave_steps_d(&wd, (const float *)ib.contents,
                                 (const float *)ib2.contents, rc, rp);
                CHECK(bm_gpu_grid3d_wave_steps(
                          eng_gpu, &wd, (__bridge void *)ib,
                          (__bridge void *)ib2, (__bridge void *)ob, NULL,
                          NULL) == BM_OK);
                CHECK(max_abs_err_f32((const float *)ob.contents, rc, vol) < 1e-4);
            }
            free(rc); free(rp);
        }
    }

    // 3. Separable Conv3D & Depthwise Conv3D (3x3x3 + 5x5x5 + MPSGraph parity)
    {
        uint32_t C = 3u, dz = 13u, dy = 15u, dx = 19u;
        size_t tot = (size_t)C * dz * dy * dx;
        size_t bytes = tot * sizeof(float);
        id<MTLBuffer> ib = make_shared_buf(dev, bytes);
        id<MTLBuffer> ob = make_shared_buf(dev, bytes);
        fill_f32((float *)ib.contents, tot, 9600u);
        double *ref = (double *)malloc(tot * sizeof(double));
        float kx[15], ky[15], kz[15];
        fill_f32(kx, 15u, 9601u); fill_f32(ky, 15u, 9602u); fill_f32(kz, 15u, 9603u);

        const uint32_t rads[][3] = {{0, 0, 0}, {2, 1, 0}, {5, 3, 2}};
        for (int ri = 0; ri < 3; ri++) {
            bm_grid3d_sep_conv_desc sd = {C, dz, dy, dx, rads[ri][0],
                                          rads[ri][1], rads[ri][2], bcs[ri]};
            ref_sep_conv_d(&sd, (const float *)ib.contents, ref, kz, ky, kx);
            CHECK(bm_gpu_grid3d_sep_conv(eng_gpu, &sd, (__bridge void *)ib,
                                         (__bridge void *)ob, kz, ky, kx,
                                         NULL) == BM_OK);
            CHECK(max_abs_err_f32((const float *)ob.contents, ref, tot) < 2e-4);
            CHECK(bm_gpu_grid3d_sep_conv(eng_het, &sd, (__bridge void *)ib,
                                         (__bridge void *)ob, kz, ky, kx,
                                         NULL) == BM_OK);
            CHECK(max_abs_err_f32((const float *)ob.contents, ref, tot) < 2e-4);
        }

        // Depthwise Conv3D (ksize 3 & 5, bias & NULL bias, NONE/RELU/SILU)
        id<MTLBuffer> wb = make_shared_buf(dev, (size_t)C * 125u * sizeof(float));
        id<MTLBuffer> bb = make_shared_buf(dev, (size_t)C * sizeof(float));
        fill_f32((float *)wb.contents, (size_t)C * 125u, 9610u);
        fill_f32((float *)bb.contents, C, 9611u);
        const bm_grid3d_act acts[3] = {BM_GRID3D_ACT_NONE, BM_GRID3D_ACT_RELU,
                                       BM_GRID3D_ACT_SILU};
        for (int ki = 0; ki < 2; ki++) {
            uint32_t ks = ki == 0 ? 3u : 5u;
            for (int ai = 0; ai < 3; ai++) {
                bm_grid3d_dw_conv_desc dd = {1u, C, dz, dy, dx, ks,
                                             bcs[(ki + ai) % 3], acts[ai]};
                id<MTLBuffer> buse = (ai == 0) ? nil : bb;
                ref_dw_conv3d_d(&dd, (const float *)ib.contents,
                                (const float *)wb.contents,
                                buse != nil ? (const float *)buse.contents : NULL,
                                ref);
                CHECK(bm_gpu_grid3d_dw_conv3d(
                          eng_gpu, &dd, (__bridge void *)ib,
                          (__bridge void *)wb, (__bridge void *)buse,
                          (__bridge void *)ob, NULL) == BM_OK);
                CHECK(max_abs_err_f32((const float *)ob.contents, ref, tot) < 3e-4);
                if (ai == 1) {
                    CHECK(bm_gpu_grid3d_dw_conv3d(
                              eng_het, &dd, (__bridge void *)ib,
                              (__bridge void *)wb, (__bridge void *)buse,
                              (__bridge void *)ob, NULL) == BM_OK);
                    CHECK(max_abs_err_f32((const float *)ob.contents, ref,
                                          tot) < 3e-4);
                }
            }
        }

        // Apple MPSGraph grouped convolution3D parity (ksize=3, bias+ReLU, BC_ZERO)
        {
            bm_grid3d_dw_conv_desc dd = {1u, C, dz, dy, dx, 3u,
                                         BM_GRID3D_BC_ZERO, BM_GRID3D_ACT_RELU};
            ref_dw_conv3d_d(&dd, (const float *)ib.contents,
                            (const float *)wb.contents,
                            (const float *)bb.contents, ref);
            MPSGraph *g = [MPSGraph new];
            NSArray<NSNumber *> *xsh = @[@1, @(C), @(dz), @(dy), @(dx)];
            NSArray<NSNumber *> *wsh = @[@(C), @1, @3, @3, @3];
            NSArray<NSNumber *> *bsh = @[@1, @(C), @1, @1, @1];
            MPSGraphTensor *tx = [g placeholderWithShape:xsh dataType:MPSDataTypeFloat32 name:@"x"];
            MPSGraphTensor *tw = [g placeholderWithShape:wsh dataType:MPSDataTypeFloat32 name:@"w"];
            MPSGraphTensor *tb = [g placeholderWithShape:bsh dataType:MPSDataTypeFloat32 name:@"b"];
            MPSGraphConvolution3DOpDescriptor *cd =
                [MPSGraphConvolution3DOpDescriptor
                    descriptorWithStrideInX:1 strideInY:1 strideInZ:1
                            dilationRateInX:1 dilationRateInY:1 dilationRateInZ:1
                                     groups:C
                               paddingStyle:MPSGraphPaddingStyleExplicit
                                 dataLayout:MPSGraphTensorNamedDataLayoutNCDHW
                              weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
            [cd setExplicitPaddingWithPaddingLeft:1 paddingRight:1
                                       paddingTop:1 paddingBottom:1
                                     paddingFront:1 paddingBack:1];
            MPSGraphTensor *ty = [g convolution3DWithSourceTensor:tx weightsTensor:tw descriptor:cd name:@"dw"];
            ty = [g additionWithPrimaryTensor:ty secondaryTensor:tb name:@"add"];
            ty = [g reLUWithTensor:ty name:@"relu"];
            id<MTLBuffer> mob = make_shared_buf(dev, bytes);
            MPSGraphTensorData *tdx = [[MPSGraphTensorData alloc] initWithMTLBuffer:ib shape:xsh dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *tdw = [[MPSGraphTensorData alloc] initWithMTLBuffer:wb shape:wsh dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *tdb = [[MPSGraphTensorData alloc] initWithMTLBuffer:bb shape:bsh dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *tdy = [[MPSGraphTensorData alloc] initWithMTLBuffer:mob shape:xsh dataType:MPSDataTypeFloat32];
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
            [g encodeToCommandBuffer:mcb feeds:@{tx : tdx, tw : tdw, tb : tdb}
                    targetOperations:nil resultsDictionary:@{ty : tdy}
                 executionDescriptor:nil];
            [mcb commit];
            [mcb waitUntilCompleted];
            CHECK(mcb.status == MTLCommandBufferStatusCompleted);
            CHECK(max_abs_err_f32((const float *)mob.contents, ref, tot) < 3e-4);
        }
        free(ref);
    }
}

static void test_hw_encode_canaries_and_private(id<MTLDevice> dev,
                                                id<MTLCommandQueue> q,
                                                bm_gpu_grid3d *eng_gpu,
                                                bm_gpu_grid3d *eng_het,
                                                bm_gpu_grid3d *eng_cpu,
                                                bm_gpu_grid3d *eng_auto)
{
    // 1. Single-CB composable chaining with non-zero 4/16/64 B offsets & 0xA5 guard canaries
    {
        uint32_t dz = 8u, dy = 8u, dx = 8u;
        size_t vol = (size_t)dz * dy * dx;
        size_t rbytes = vol * sizeof(float);
        size_t hbytes = (size_t)dz * dy * (dx / 2u + 1u) * sizeof(bm_cfloat);
        size_t pre0 = 4u, pre1 = 16u, pre2 = 64u, post = 64u;

        id<MTLBuffer> b0 = make_shared_buf(dev, pre0 + rbytes + post);
        id<MTLBuffer> b1 = make_shared_buf(dev, pre1 + rbytes + post);
        id<MTLBuffer> b2 = make_shared_buf(dev, pre2 + hbytes + post);
        id<MTLBuffer> b3 = make_shared_buf(dev, pre1 + rbytes + post);
        memset(b0.contents, 0xA5, b0.length);
        memset(b1.contents, 0xA5, b1.length);
        memset(b2.contents, 0xA5, b2.length);
        memset(b3.contents, 0xA5, b3.length);
        fill_f32((float *)((uint8_t *)b0.contents + pre0), vol, 9701u);

        bm_grid3d_stencil_desc sd = {dz, dy, dx, BM_GRID3D_BC_CLAMP};
        bm_grid3d_fft_desc fd = {dz, dy, dx, BM_GRID3D_FFT_FORWARD,
                                 BM_GRID3D_FFT_SCALE_NONE};
        bm_grid3d_fft_desc id_ = {dz, dy, dx, BM_GRID3D_FFT_INVERSE,
                                  BM_GRID3D_FFT_SCALE_INV_N};
        float w7[7] = {0.5f, 0.1f, 0.1f, 0.1f, 0.1f, 0.05f, 0.05f};

        // Chain: stencil7(b0@4 -> b1@16) -> r2c(b1@16 -> b2@64) -> c2r(b2@64 -> b3@16)
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_grid3d_stencil7_encode(
                  eng_gpu, (__bridge void *)cb, &sd, (__bridge void *)b0, pre0,
                  (__bridge void *)b1, pre1, w7) == BM_OK);
        CHECK(bm_gpu_grid3d_fft_r2c_encode(
                  eng_gpu, (__bridge void *)cb, &fd, (__bridge void *)b1, pre1,
                  (__bridge void *)b2, pre2) == BM_OK);
        CHECK(bm_gpu_grid3d_fft_c2r_encode(
                  eng_gpu, (__bridge void *)cb, &id_, (__bridge void *)b2, pre2,
                  (__bridge void *)b3, pre1) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);

        CHECK(check_canary((const uint8_t *)b0.contents, pre0, rbytes, post));
        CHECK(check_canary((const uint8_t *)b1.contents, pre1, rbytes, post));
        CHECK(check_canary((const uint8_t *)b2.contents, pre2, hbytes, post));
        CHECK(check_canary((const uint8_t *)b3.contents, pre1, rbytes, post));

        // b3 should match b1 (stencil7 output) after R2C -> C2R
        const float *p1 = (const float *)((const uint8_t *)b1.contents + pre1);
        const float *p3 = (const float *)((const uint8_t *)b3.contents + pre1);
        double diff = 0.0;
        for (size_t i = 0u; i < vol; i++) {
            double e = fabs((double)p1[i] - (double)p3[i]);
            if (e > diff) diff = e;
        }
        CHECK(diff < 5e-5);
    }

    // 2. Strict MTLStorageModePrivate rejection on EVERY active buffer slot
    //    under CPU & HETERO, and full acceptance under GPU, AUTO, & _encode!
    {
        uint32_t dz = 8u, dy = 8u, dx = 8u;
        size_t vol = (size_t)dz * dy * dx;
        size_t fbytes = vol * sizeof(float);
        size_t cbytes = vol * sizeof(bm_cfloat);
        size_t hbytes = (size_t)dz * dy * (dx / 2u + 1u) * sizeof(bm_cfloat);

        id<MTLBuffer> sh0 = make_shared_buf(dev, cbytes);
        id<MTLBuffer> sh1 = make_shared_buf(dev, cbytes);
        id<MTLBuffer> sh2 = make_shared_buf(dev, cbytes);
        id<MTLBuffer> sh3 = make_shared_buf(dev, cbytes);
        id<MTLBuffer> pr0 = make_priv_buf(dev, cbytes);
        id<MTLBuffer> pr1 = make_priv_buf(dev, cbytes);
        id<MTLBuffer> pr2 = make_priv_buf(dev, cbytes);
        id<MTLBuffer> pr3 = make_priv_buf(dev, cbytes);
        fill_f32((float *)sh0.contents, vol * 2u, 9801u);
        fill_f32((float *)sh1.contents, vol * 2u, 9802u);
        blit_copy(q, sh0, 0u, pr0, 0u, cbytes);
        blit_copy(q, sh1, 0u, pr1, 0u, cbytes);

        bm_grid3d_fft_desc fd = {dz, dy, dx, BM_GRID3D_FFT_FORWARD,
                                 BM_GRID3D_FFT_SCALE_NONE};
        bm_grid3d_fft_desc id_ = {dz, dy, dx, BM_GRID3D_FFT_INVERSE,
                                  BM_GRID3D_FFT_SCALE_INV_N};
        bm_grid3d_stencil_desc sd = {dz, dy, dx, BM_GRID3D_BC_ZERO};
        bm_grid3d_heat_desc hd = {dz, dy, dx, 4u, 0.08f, BM_GRID3D_BC_ZERO};
        bm_grid3d_wave_desc wd = {dz, dy, dx, 4u, 0.05f, 0.0f, 0u,
                                  BM_GRID3D_WAVE_ORDER2, BM_GRID3D_BC_ZERO};
        bm_grid3d_sep_conv_desc scd = {1u, dz, dy, dx, 1u, 1u, 1u,
                                       BM_GRID3D_BC_ZERO};
        bm_grid3d_dw_conv_desc dwd = {1u, 1u, dz, dy, dx, 3u, BM_GRID3D_BC_ZERO,
                                      BM_GRID3D_ACT_NONE};
        float w7[7] = {-6, 1, 1, 1, 1, 1, 1};
        float w27[27]; fill_f32(w27, 27u, 9803u);
        float k3[3] = {0.25f, 0.5f, 0.25f};

        bm_gpu_grid3d *reject_engs[2] = {eng_cpu, eng_het};
        for (int ri = 0; ri < 2; ri++) {
            bm_gpu_grid3d *re = reject_engs[ri];
            // FFT C2C/R2C/C2R: both slots
            CHECK(bm_gpu_grid3d_fft_c2c(re, &fd, (__bridge void *)pr0, (__bridge void *)sh1, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_fft_c2c(re, &fd, (__bridge void *)sh0, (__bridge void *)pr1, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_fft_r2c(re, &fd, (__bridge void *)pr0, (__bridge void *)sh1, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_fft_r2c(re, &fd, (__bridge void *)sh0, (__bridge void *)pr1, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_fft_c2r(re, &id_, (__bridge void *)pr0, (__bridge void *)sh1, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_fft_c2r(re, &id_, (__bridge void *)sh0, (__bridge void *)pr1, NULL) == BM_ERR_ARG);
            // Stencil7/27, Heat, SepConv: both slots
            CHECK(bm_gpu_grid3d_stencil7(re, &sd, (__bridge void *)pr0, (__bridge void *)sh1, w7, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_stencil7(re, &sd, (__bridge void *)sh0, (__bridge void *)pr1, w7, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_stencil27(re, &sd, (__bridge void *)pr0, (__bridge void *)sh1, w27, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_stencil27(re, &sd, (__bridge void *)sh0, (__bridge void *)pr1, w27, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_heat_steps(re, &hd, (__bridge void *)pr0, (__bridge void *)sh1, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_heat_steps(re, &hd, (__bridge void *)sh0, (__bridge void *)pr1, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_sep_conv(re, &scd, (__bridge void *)pr0, (__bridge void *)sh1, k3, k3, k3, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_sep_conv(re, &scd, (__bridge void *)sh0, (__bridge void *)pr1, k3, k3, k3, NULL) == BM_ERR_ARG);
            // Wave: all 4 active slots (u_prev, u_curr, u_out_curr, optional u_out_prev)
            CHECK(bm_gpu_grid3d_wave_steps(re, &wd, (__bridge void *)pr0, (__bridge void *)sh1, (__bridge void *)sh2, (__bridge void *)sh3, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_wave_steps(re, &wd, (__bridge void *)sh0, (__bridge void *)pr1, (__bridge void *)sh2, (__bridge void *)sh3, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_wave_steps(re, &wd, (__bridge void *)sh0, (__bridge void *)sh1, (__bridge void *)pr2, (__bridge void *)sh3, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_wave_steps(re, &wd, (__bridge void *)sh0, (__bridge void *)sh1, (__bridge void *)sh2, (__bridge void *)pr3, NULL) == BM_ERR_ARG);
            // DWConv3D: all 4 active slots (in, weights, optional bias, out)
            CHECK(bm_gpu_grid3d_dw_conv3d(re, &dwd, (__bridge void *)pr0, (__bridge void *)sh1, (__bridge void *)sh2, (__bridge void *)sh3, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_dw_conv3d(re, &dwd, (__bridge void *)sh0, (__bridge void *)pr1, (__bridge void *)sh2, (__bridge void *)sh3, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_dw_conv3d(re, &dwd, (__bridge void *)sh0, (__bridge void *)sh1, (__bridge void *)pr2, (__bridge void *)sh3, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_grid3d_dw_conv3d(re, &dwd, (__bridge void *)sh0, (__bridge void *)sh1, (__bridge void *)sh2, (__bridge void *)pr3, NULL) == BM_ERR_ARG);
        }

        // Acceptance on GPU & AUTO (routes private to GPU) across all 9 ops
        bm_gpu_grid3d *accept_engs[2] = {eng_gpu, eng_auto};
        for (int ai = 0; ai < 2; ai++) {
            bm_gpu_grid3d *ae = accept_engs[ai];
            CHECK(bm_gpu_grid3d_fft_c2c(ae, &fd, (__bridge void *)pr0, (__bridge void *)pr1, NULL) == BM_OK);
            CHECK(bm_gpu_grid3d_fft_r2c(ae, &fd, (__bridge void *)pr0, (__bridge void *)pr2, NULL) == BM_OK);
            CHECK(bm_gpu_grid3d_fft_c2r(ae, &id_, (__bridge void *)pr2, (__bridge void *)pr3, NULL) == BM_OK);
            CHECK(bm_gpu_grid3d_stencil7(ae, &sd, (__bridge void *)pr0, (__bridge void *)pr1, w7, NULL) == BM_OK);
            CHECK(bm_gpu_grid3d_stencil27(ae, &sd, (__bridge void *)pr0, (__bridge void *)pr1, w27, NULL) == BM_OK);
            CHECK(bm_gpu_grid3d_heat_steps(ae, &hd, (__bridge void *)pr0, (__bridge void *)pr1, NULL) == BM_OK);
            CHECK(bm_gpu_grid3d_wave_steps(ae, &wd, (__bridge void *)pr0, (__bridge void *)pr1, (__bridge void *)pr2, (__bridge void *)pr3, NULL) == BM_OK);
            CHECK(bm_gpu_grid3d_sep_conv(ae, &scd, (__bridge void *)pr0, (__bridge void *)pr1, k3, k3, k3, NULL) == BM_OK);
            CHECK(bm_gpu_grid3d_dw_conv3d(ae, &dwd, (__bridge void *)pr0, (__bridge void *)pr1, (__bridge void *)pr2, (__bridge void *)pr3, NULL) == BM_OK);
        }
        // Verify private R2C -> C2R result matches sh0 via blit readback
        CHECK(bm_gpu_grid3d_fft_r2c(eng_gpu, &fd, (__bridge void *)pr0, (__bridge void *)pr2, NULL) == BM_OK);
        CHECK(bm_gpu_grid3d_fft_c2r(eng_gpu, &id_, (__bridge void *)pr2, (__bridge void *)pr3, NULL) == BM_OK);
        blit_copy(q, pr3, 0u, sh3, 0u, fbytes);
        const float *orig = (const float *)sh0.contents;
        const float *got = (const float *)sh3.contents;
        double e_priv = 0.0;
        for (size_t i = 0u; i < vol; i++) {
            double e = fabs((double)got[i] - (double)orig[i]);
            if (e > e_priv) e_priv = e;
        }
        CHECK(e_priv < 5e-5);
        (void)hbytes;
    }

    // 3. set_split validation & cacheline-disjoint extreme pinned splits
    CHECK(bm_gpu_grid3d_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_grid3d_set_split(eng_het, -0.1f) == BM_ERR_ARG);
    CHECK(bm_gpu_grid3d_set_split(eng_het, 1.0f) == BM_ERR_ARG);
    CHECK(bm_gpu_grid3d_set_split(eng_het, NAN) == BM_ERR_ARG);
    CHECK(bm_gpu_grid3d_set_split(eng_het, 0.5f) == BM_OK);
    {
        // Odd XY plane (5*7*4 = 140B -> cacheline step = 32 planes; dz = 96 >= 64)
        // exercises real GPU+CPU HETERO with extreme pinned_split 0.01 & 0.99.
        uint32_t dz = 96u, dy = 5u, dx = 7u;
        size_t vol = (size_t)dz * dy * dx;
        size_t fbytes = vol * sizeof(float);
        id<MTLBuffer> ib = make_shared_buf(dev, fbytes);
        id<MTLBuffer> ob = make_shared_buf(dev, fbytes);
        fill_f32((float *)ib.contents, vol, 9850u);
        double *ind = (double *)malloc(vol * sizeof(double));
        double *ref = (double *)malloc(vol * sizeof(double));
        for (size_t i = 0u; i < vol; i++) {
            ind[i] = (double)((const float *)ib.contents)[i];
        }
        bm_grid3d_stencil_desc sd = {dz, dy, dx, BM_GRID3D_BC_CLAMP};
        float w7[7] = {-5.5f, 0.9f, 1.0f, 0.8f, 1.1f, 0.85f, 0.85f};
        double w7d[7];
        for (int i = 0; i < 7; i++) w7d[i] = (double)w7[i];
        ref_stencil7_d(&sd, ind, ref, w7d);

        const float fracs[2] = {0.01f, 0.99f};
        for (int fi = 0; fi < 2; fi++) {
            CHECK(bm_gpu_grid3d_set_split(eng_het, fracs[fi]) == BM_OK);
            memset(ob.contents, 0, fbytes);
            CHECK(bm_gpu_grid3d_stencil7(eng_het, &sd, (__bridge void *)ib,
                                         (__bridge void *)ob, w7,
                                         NULL) == BM_OK);
            CHECK(max_abs_err_f32((const float *)ob.contents, ref, vol) < 2e-5);
        }
        free(ind);
        free(ref);

        // Odd-hx R2C -> C2R HETERO (16x8x16: hx=9, plane_b=576 -> z_step=2)
        bm_grid3d_fft_desc rfd = {16u, 8u, 16u, BM_GRID3D_FFT_FORWARD,
                                  BM_GRID3D_FFT_SCALE_NONE};
        bm_grid3d_fft_desc cid = {16u, 8u, 16u, BM_GRID3D_FFT_INVERSE,
                                  BM_GRID3D_FFT_SCALE_INV_N};
        size_t rvol = 16u * 8u * 16u;
        id<MTLBuffer> rin = make_shared_buf(dev, bm_grid3d_fft_real_bytes(&rfd));
        id<MTLBuffer> hout = make_shared_buf(dev, bm_grid3d_fft_r2c_bytes(&rfd));
        id<MTLBuffer> rout = make_shared_buf(dev, bm_grid3d_fft_real_bytes(&rfd));
        fill_f32((float *)rin.contents, rvol, 9851u);
        for (int fi = 0; fi < 2; fi++) {
            CHECK(bm_gpu_grid3d_set_split(eng_het, fracs[fi]) == BM_OK);
            memset(hout.contents, 0, hout.length);
            memset(rout.contents, 0, rout.length);
            CHECK(bm_gpu_grid3d_fft_r2c(eng_het, &rfd, (__bridge void *)rin,
                                        (__bridge void *)hout, NULL) == BM_OK);
            CHECK(bm_gpu_grid3d_fft_c2r(eng_het, &cid, (__bridge void *)hout,
                                        (__bridge void *)rout, NULL) == BM_OK);
            const float *ri = (const float *)rin.contents;
            const float *ro = (const float *)rout.contents;
            double me = 0.0;
            for (size_t i = 0u; i < rvol; i++) {
                double e = fabs((double)ro[i] - (double)ri[i]);
                if (e > me) me = e;
            }
            CHECK(me < 5e-5);
        }
    }
    CHECK(bm_gpu_grid3d_set_split(eng_het, 0.0f) == BM_OK);
}

typedef struct hw_stress_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_grid3d *eng_gpu;
    bm_gpu_grid3d *eng_het;
    uint32_t tid;
} hw_stress_arg;

static void *hw_stress_worker(void *varg)
{
    @autoreleasepool {
        hw_stress_arg *a = (hw_stress_arg *)varg;
        uint32_t D = 16u;
        size_t vol = (size_t)D * D * D;
        id<MTLBuffer> ib = make_shared_buf(a->dev, vol * sizeof(bm_cfloat));
        id<MTLBuffer> ob = make_shared_buf(a->dev, vol * sizeof(bm_cfloat));
        fill_f32((float *)ib.contents, vol * 2u, 9900u + a->tid);
        bm_grid3d_fft_desc fd = {D, D, D, BM_GRID3D_FFT_FORWARD,
                                 BM_GRID3D_FFT_SCALE_NONE};
        bm_grid3d_stencil_desc sd = {D, D, D, BM_GRID3D_BC_ZERO};
        bm_grid3d_heat_desc hd = {D, D, D, 4u, 0.08f, BM_GRID3D_BC_CLAMP};
        float w7[7] = {-6, 1, 1, 1, 1, 1, 1};

        for (int it = 0; it < 4; it++) {
            CHECK(bm_gpu_grid3d_stencil7(a->eng_het, &sd, (__bridge void *)ib,
                                         (__bridge void *)ob, w7,
                                         NULL) == BM_OK);
            CHECK(bm_gpu_grid3d_fft_c2c(a->eng_het, &fd, (__bridge void *)ib,
                                        (__bridge void *)ob, NULL) == BM_OK);
            // Concurrent composable _encode sharing encode_pool (zero TSan races!)
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            CHECK(bm_gpu_grid3d_fft_c2c_encode(
                      a->eng_gpu, (__bridge void *)cb, &fd, (__bridge void *)ib,
                      0u, (__bridge void *)ob, 0u) == BM_OK);
            CHECK(bm_gpu_grid3d_heat_steps_encode(
                      a->eng_gpu, (__bridge void *)cb, &hd, (__bridge void *)ib,
                      0u, (__bridge void *)ob, 0u) == BM_OK);
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);
        }
    }
    return NULL;
}

static void test_hw_all(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "skip: no Metal device\n");
            exit(77);
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);

        char msg[2048] = "";
        bm_gpu_grid3d *eng_gpu = NULL, *eng_het = NULL;
        bm_gpu_grid3d *eng_cpu = NULL, *eng_auto = NULL;
        bm_status st_create = bm_gpu_grid3d_create(
            (__bridge void *)dev, (__bridge void *)q, BM_GRID3D_GPU, &eng_gpu,
            msg, sizeof msg);
        if (st_create != BM_OK)
            fprintf(stderr, "grid3d create GPU failed (%d): %s\n", st_create,
                    msg);
        CHECK(st_create == BM_OK);
        CHECK(bm_gpu_grid3d_create((__bridge void *)dev, (__bridge void *)q,
                                   BM_GRID3D_HETERO, &eng_het, msg,
                                   sizeof msg) == BM_OK);
        CHECK(bm_gpu_grid3d_create((__bridge void *)dev, (__bridge void *)q,
                                   BM_GRID3D_CPU, &eng_cpu, msg,
                                   sizeof msg) == BM_OK);
        CHECK(bm_gpu_grid3d_create((__bridge void *)dev, (__bridge void *)q,
                                   BM_GRID3D_AUTO, &eng_auto, msg,
                                   sizeof msg) == BM_OK);
        if (!eng_gpu || !eng_het || !eng_cpu || !eng_auto) {
            bm_gpu_grid3d_free(eng_gpu);
            bm_gpu_grid3d_free(eng_het);
            bm_gpu_grid3d_free(eng_cpu);
            bm_gpu_grid3d_free(eng_auto);
            return;
        }

        test_hw_fft_all_tiers(dev, q, eng_gpu, eng_het, eng_auto);
        test_hw_volumetric_ops(dev, q, eng_gpu, eng_het, eng_cpu, eng_auto);
        test_hw_encode_canaries_and_private(dev, q, eng_gpu, eng_het, eng_cpu,
                                            eng_auto);

        // 4-caller shared-handle GPU/HETERO/_encode TSan concurrency stress
        pthread_t th[4];
        hw_stress_arg args[4];
        for (int i = 0; i < 4; i++) {
            args[i].dev = dev;
            args[i].q = q;
            args[i].eng_gpu = eng_gpu;
            args[i].eng_het = eng_het;
            args[i].tid = (uint32_t)i;
            CHECK(pthread_create(&th[i], NULL, hw_stress_worker, &args[i]) == 0);
        }
        for (int i = 0; i < 4; i++) {
            CHECK(pthread_join(th[i], NULL) == 0);
        }

        bm_gpu_grid3d_free(eng_gpu);
        bm_gpu_grid3d_free(eng_het);
        bm_gpu_grid3d_free(eng_cpu);
        bm_gpu_grid3d_free(eng_auto);
        bm_gpu_grid3d_free(NULL);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        test_hw_all();
    } else {
        test_validation();
        test_cpu_fft();
        test_cpu_stencils_and_pdes();
        test_cpu_convs();
        test_cpu_concurrency();
    }
    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    return 0;
}
