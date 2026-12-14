// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/ssm.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SSM_VS_SPIN_TIMEOUT_NS 15000000000ull
#define SSM_VS_MAX_CANDS 10

typedef enum ssm_vs_case {
    SSM_VS_GPU_STEP_F16 = 0,
    SSM_VS_GPU_SSD_F16 = 1,
    SSM_VS_GPU_SSD_F32 = 2,
    SSM_VS_CPU_SSD_F32 = 3,
    SSM_VS_GPU_CONV1D_F16 = 4,
    SSM_VS_HETERO_SSD_F16 = 5,
} ssm_vs_case;

typedef enum ssm_cand_kind {
    SSM_CAND_CBLAS_Q64 = 0,
    SSM_CAND_CBLAS_Q128 = 1,
    SSM_CAND_MPSG_A_L1 = 2,    // Primary graph (step / conv1d / SSD Q0)
    SSM_CAND_MPSG_A_L0 = 3,
    SSM_CAND_MPSG_A_EX_L1 = 4,
    SSM_CAND_MPSG_A_EX_L0 = 5,
    SSM_CAND_MPSG_B_L1 = 6,    // Secondary SSD graph (Q = 128)
    SSM_CAND_MPSG_B_L0 = 7,
    SSM_CAND_MPSG_B_EX_L1 = 8,
    SSM_CAND_MPSG_B_EX_L0 = 9,
} ssm_cand_kind;

static id<MTLDevice> g_ssm_dev;
static id<MTLCommandQueue> g_ssm_queue;
static id<MTLSharedEvent> g_ssm_ev;
static uint64_t g_ssm_sig;

static bm_status open_metal(char *message, size_t message_size)
{
    if (g_ssm_dev != nil) {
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
    g_ssm_dev = dev;
    g_ssm_queue = q;
    g_ssm_ev = ev;
    return BM_OK;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint16_t f32_to_f16_bits(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t b = 0u;
    memcpy(&b, &h, sizeof b);
    return b;
}

static inline float f16_bits_to_f32(uint16_t b)
{
    __fp16 h;
    memcpy(&h, &b, sizeof h);
    return (float)h;
}

static inline double load_elem_f64(const void *p, size_t i, bm_ssm_dtype dt)
{
    return dt == BM_SSM_F16 ? (double)f16_bits_to_f32(((const uint16_t *)p)[i])
                            : (double)((const float *)p)[i];
}

static void fill_rand_dt(void *dst, size_t n, bm_ssm_dtype dt, uint64_t seed,
                         float scale)
{
    const size_t nblk = (n >= 65536u) ? 10u : 1u;
    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            size_t lo = (blk * n) / nblk;
            size_t hi = ((blk + 1u) * n) / nblk;
            uint64_t s =
                seed ^ ((uint64_t)(blk + 1u) * 0xD6E8FEB86659FD93ull);
            if (dt == BM_SSM_F16) {
                uint16_t *p = (uint16_t *)dst;
                for (size_t i = lo; i < hi; i++) {
                    int32_t v = (int32_t)(splitmix64(&s) >> 54) - 512;
                    p[i] = f32_to_f16_bits(((float)v / 512.0f) * scale);
                }
            } else {
                float *p = (float *)dst;
                for (size_t i = lo; i < hi; i++) {
                    int32_t v = (int32_t)(splitmix64(&s) >> 50) - 8192;
                    p[i] = ((float)v / 8192.0f) * scale;
                }
            }
        });
}

static void fill_rand_f32(float *dst, size_t n, uint64_t seed, float lo_v,
                          float hi_v)
{
    uint64_t s = seed;
    for (size_t i = 0u; i < n; i++) {
        double u = (double)(splitmix64(&s) >> 11) * (1.0 / 9007199254740992.0);
        dst[i] = (float)(lo_v + u * (hi_v - lo_v));
    }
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

static bm_status wait_mtl_cb(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_ssm_sig;
        [cb encodeSignalEvent:g_ssm_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_ssm_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > SSM_VS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_ssm_sig;
        [mcb encodeSignalEvent:g_ssm_ev value:sig];
        [mcb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_ssm_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > SSM_VS_SPIN_TIMEOUT_NS) {
                [mcb waitUntilCompleted];
                break;
            }
        }
        return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [mcb commit];
    [mcb waitUntilCompleted];
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static int is_gpu_cand(ssm_cand_kind k)
{
    return k != SSM_CAND_CBLAS_Q64 && k != SSM_CAND_CBLAS_Q128;
}

// ============================================================================
// 100%-Element Pure-Double Sequential Recurrence Reference (NEON f64x2)
// ============================================================================

typedef struct ssm_ref_data {
    double *y_ref;
    float *y_tol;
    size_t y_n;
    double *s_ref;
    float *s_tol;
    size_t s_n;
} ssm_ref_data;

static void free_ref_data(ssm_ref_data *r)
{
    free(r->y_ref);
    free(r->y_tol);
    free(r->s_ref);
    free(r->s_tol);
    memset(r, 0, sizeof *r);
}

static inline double ref_silu_f64(double z)
{
    double e = exp(-fabs(z));
    return z >= 0.0 ? (z / (1.0 + e)) : ((z * e) / (1.0 + e));
}

static bm_status compute_ssd_ref(const bm_ssm_ssd_desc *desc, const void *x,
                                 const float *dt, const float *a, const void *b,
                                 const void *c, const float *d, const void *z,
                                 const float *state_in, ssm_ref_data *ref)
{
    const uint32_t B = desc->batch, L = desc->seq_len, H = desc->nheads;
    const uint32_t P = desc->headdim, N = desc->dstate, G = desc->ngroups;
    const uint32_t Hg = H / G;
    const bm_ssm_dtype dtype = desc->dtype;

    ref->y_n = (size_t)B * L * H * P;
    ref->s_n = (size_t)B * H * P * N;
    ref->y_ref = (double *)malloc(ref->y_n * sizeof(double));
    ref->y_tol = (float *)malloc(ref->y_n * sizeof(float));
    ref->s_ref = (double *)malloc(ref->s_n * sizeof(double));
    ref->s_tol = (float *)malloc(ref->s_n * sizeof(float));
    if (!ref->y_ref || !ref->y_tol || !ref->s_ref || !ref->s_tol) {
        free_ref_data(ref);
        return BM_ERR_MEMORY;
    }

    const double u_acc = ldexp(1.0, -24);
    const double u_out =
        (dtype == BM_SSM_F16) ? ldexp(1.0, -11) : ldexp(1.0, -24);
    const double k_y = (double)(N + L + 16u);
    const double k_s = (double)(L + 16u);
    const size_t total_bh = (size_t)B * H;

    dispatch_apply(
        total_bh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t bh) {
            const uint32_t bi = (uint32_t)(bh / H);
            const uint32_t hi = (uint32_t)(bh % H);
            const uint32_t gi = hi / Hg;
            const double ah = (double)a[hi];
            const double dh = d != NULL ? (double)d[hi] : 0.0;

            double *H_cur = (double *)calloc((size_t)P * N, sizeof(double));
            double *H_ab = (double *)calloc((size_t)P * N, sizeof(double));
            double bv_row[256];
            double cv_row[256];
            double bva_row[256];
            double cva_row[256];

            if (state_in != NULL) {
                const float *si_p = state_in + bh * P * N;
                for (size_t u = 0u; u < (size_t)P * N; u++) {
                    double v = (double)si_p[u];
                    H_cur[u] = v;
                    H_ab[u] = fabs(v);
                }
            }

            for (uint32_t t = 0u; t < L; t++) {
                const double delta = (double)dt[((size_t)bi * L + t) * H + hi];
                const double dec = exp(delta * ah);
                const float64x2_t vdec = vdupq_n_f64(dec);
                const size_t bc_off = (((size_t)bi * L + t) * G + gi) * N;
                const size_t xy_off = (((size_t)bi * L + t) * H + hi) * P;

                for (uint32_t n = 0u; n < N; n++) {
                    double bv = load_elem_f64(b, bc_off + n, dtype);
                    double cv = load_elem_f64(c, bc_off + n, dtype);
                    bv_row[n] = bv;
                    cv_row[n] = cv;
                    bva_row[n] = fabs(bv);
                    cva_row[n] = fabs(cv);
                }

                for (uint32_t p = 0u; p < P; p++) {
                    const double xp = load_elem_f64(x, xy_off + p, dtype);
                    const double dxp = delta * xp;
                    const double dxpa = fabs(dxp);
                    const float64x2_t vdxp = vdupq_n_f64(dxp);
                    const float64x2_t vdxpa = vdupq_n_f64(dxpa);
                    double *hp = H_cur + (size_t)p * N;
                    double *hap = H_ab + (size_t)p * N;

                    float64x2_t vacc = vdupq_n_f64(0.0);
                    float64x2_t vab = vdupq_n_f64(0.0);
                    uint32_t n = 0u;
                    for (; n + 2u <= N; n += 2u) {
                        float64x2_t hn = vfmaq_f64(
                            vmulq_f64(vdec, vld1q_f64(hp + n)), vdxp,
                            vld1q_f64(bv_row + n));
                        float64x2_t ha = vfmaq_f64(
                            vmulq_f64(vdec, vld1q_f64(hap + n)), vdxpa,
                            vld1q_f64(bva_row + n));
                        vst1q_f64(hp + n, hn);
                        vst1q_f64(hap + n, ha);
                        vacc = vfmaq_f64(vacc, vld1q_f64(cv_row + n), hn);
                        vab = vfmaq_f64(vab, vld1q_f64(cva_row + n), ha);
                    }
                    double acc = vaddvq_f64(vacc);
                    double ab = vaddvq_f64(vab);
                    for (; n < N; n++) {
                        double hn = dec * hp[n] + dxp * bv_row[n];
                        double ha = dec * hap[n] + dxpa * bva_row[n];
                        hp[n] = hn;
                        hap[n] = ha;
                        acc += cv_row[n] * hn;
                        ab += cva_row[n] * ha;
                    }
                    if (d != NULL) {
                        acc += dh * xp;
                        ab += fabs(dh * xp);
                    }
                    if (z != NULL) {
                        double gv =
                            ref_silu_f64(load_elem_f64(z, xy_off + p, dtype));
                        acc *= gv;
                        ab *= fabs(gv);
                    }
                    ref->y_ref[xy_off + p] = acc;
                    ref->y_tol[xy_off + p] =
                        (float)(8.0 * k_y * u_acc * ab +
                                2.0 * u_out * fabs(acc) + 1e-6);
                }
            }

            double *sr = ref->s_ref + bh * P * N;
            float *st = ref->s_tol + bh * P * N;
            for (size_t u = 0u; u < (size_t)P * N; u++) {
                double sv = H_cur[u];
                sr[u] = sv;
                st[u] = (float)(8.0 * k_s * u_acc * H_ab[u] +
                                2.0 * u_acc * fabs(sv) + 1e-6);
            }
            free(H_cur);
            free(H_ab);
        });
    return BM_OK;
}

static bm_status compute_conv1d_ref(const bm_ssm_conv1d_desc *desc,
                                    const void *x, const void *w,
                                    const void *bias, ssm_ref_data *ref)
{
    const uint32_t B = desc->batch, L = desc->seq_len, C = desc->channels;
    const uint32_t W = desc->d_conv, Wm1 = W - 1u;
    const bm_ssm_dtype dt = desc->dtype;
    const int do_silu = (desc->flags & BM_SSM_CONV_SILU) != 0u;
    const double u_acc = ldexp(1.0, -24);
    const double u_out = (dt == BM_SSM_F16) ? ldexp(1.0, -11) : ldexp(1.0, -24);

    ref->y_n = (size_t)B * L * C;
    ref->s_n = (size_t)B * C * Wm1;
    ref->y_ref = (double *)malloc(ref->y_n * sizeof(double));
    ref->y_tol = (float *)malloc(ref->y_n * sizeof(float));
    ref->s_ref = (double *)malloc(ref->s_n * sizeof(double));
    ref->s_tol = (float *)malloc(ref->s_n * sizeof(float));
    if (!ref->y_ref || !ref->y_tol || !ref->s_ref || !ref->s_tol) {
        free_ref_data(ref);
        return BM_ERR_MEMORY;
    }

    const size_t nblk = 10u;
    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            size_t tot_bc = (size_t)B * C;
            size_t lo = (blk * tot_bc) / nblk;
            size_t hi = ((blk + 1u) * tot_bc) / nblk;
            for (size_t bc = lo; bc < hi; bc++) {
                uint32_t bi = (uint32_t)(bc / C);
                uint32_t ch = (uint32_t)(bc % C);
                double bv = bias != NULL ? load_elem_f64(bias, ch, dt) : 0.0;
                double wv[8];
                for (uint32_t k = 0u; k < W; k++) {
                    wv[k] = load_elem_f64(w, (size_t)ch * W + k, dt);
                }
                const size_t xb = (size_t)bi * L * C + ch;
                for (uint32_t t = 0u; t < L; t++) {
                    double acc = bv, ab = fabs(bv);
                    for (uint32_t k = 0u; k < W; k++) {
                        int s = (int)t - (int)Wm1 + (int)k;
                        if (s >= 0) {
                            double uv =
                                load_elem_f64(x, xb + (size_t)s * C, dt);
                            acc += wv[k] * uv;
                            ab += fabs(wv[k] * uv);
                        }
                    }
                    if (do_silu) {
                        acc = ref_silu_f64(acc);
                        ab = fabs(acc) + ab * 1.1;
                    }
                    ref->y_ref[xb + (size_t)t * C] = acc;
                    ref->y_tol[xb + (size_t)t * C] =
                        (float)(16.0 * (double)(W + 4u) * u_acc * ab +
                                2.0 * u_out * fabs(acc) + 1e-6);
                }
                const size_t sb = bc * Wm1;
                for (uint32_t r = 0u; r < Wm1; r++) {
                    int s = (int)L - (int)Wm1 + (int)r;
                    double sv =
                        (s >= 0) ? load_elem_f64(x, xb + (size_t)s * C, dt)
                                 : 0.0;
                    ref->s_ref[sb + r] = sv;
                    ref->s_tol[sb + r] = 1e-6f;
                }
            }
        });
    return BM_OK;
}

static void verify_outputs(const ssm_ref_data *ref, const void *y_got,
                           bm_ssm_dtype y_dt, const void *s_got,
                           bm_ssm_dtype s_dt, int *pass, char *txt,
                           size_t txt_sz)
{
    const size_t nblk = (ref->y_n >= 65536u) ? 10u : 1u;
    size_t bad_arr[10] = {0};
    double err_arr[10] = {0.0};
    double rat_arr[10] = {0.0};
    size_t *bad_p = bad_arr;
    double *err_p = err_arr;
    double *rat_p = rat_arr;

    dispatch_apply(
        nblk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t blk) {
            size_t lo = (blk * ref->y_n) / nblk;
            size_t hi = ((blk + 1u) * ref->y_n) / nblk;
            size_t bad = 0u;
            double me = 0.0, mr = 0.0;
            for (size_t i = lo; i < hi; i++) {
                double g = load_elem_f64(y_got, i, y_dt);
                double tol = (double)ref->y_tol[i];
                double err = fabs(g - ref->y_ref[i]);
                if (!isfinite(g) || err > tol) {
                    bad++;
                } else {
                    if (err > me) {
                        me = err;
                    }
                    double r = tol > 0.0 ? err / tol : 0.0;
                    if (r > mr) {
                        mr = r;
                    }
                }
            }
            bad_p[blk] = bad;
            err_p[blk] = me;
            rat_p[blk] = mr;
        });

    size_t bad_tot = 0u;
    double max_err = 0.0, max_rat = 0.0;
    for (size_t b = 0u; b < nblk; b++) {
        bad_tot += bad_arr[b];
        if (err_arr[b] > max_err) {
            max_err = err_arr[b];
        }
        if (rat_arr[b] > max_rat) {
            max_rat = rat_arr[b];
        }
    }

    if (s_got != NULL && ref->s_n > 0u) {
        for (size_t i = 0u; i < ref->s_n; i++) {
            double g = load_elem_f64(s_got, i, s_dt);
            double tol = (double)ref->s_tol[i];
            double err = fabs(g - ref->s_ref[i]);
            if (!isfinite(g) || err > tol) {
                bad_tot++;
            } else {
                if (err > max_err) {
                    max_err = err;
                }
                double r = tol > 0.0 ? err / tol : 0.0;
                if (r > max_rat) {
                    max_rat = r;
                }
            }
        }
    }

    const size_t tot = ref->y_n + (s_got != NULL ? ref->s_n : 0u);
    if (bad_tot != 0u) {
        *pass = 0;
        snprintf(txt, txt_sz,
                 "fail %zu/%zu max_err=%.2e bound=acc_f32 (ratio=%.2f)",
                 bad_tot, tot, max_err, max_rat);
    } else {
        *pass = 1;
        snprintf(txt, txt_sz,
                 "ok %zu/%zu max_err=%.2e bound=acc_f32 (ratio=%.2f)", tot, tot,
                 max_err, max_rat);
    }
}

// ============================================================================
// Apple Accelerate cblas_sgemm + 10-Core GCD/NEON Chunked SSD Baseline
// ============================================================================

static inline float32x4_t vs_neon_expf4(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-87.33654475f);
    const float32x4_t hi = vdupq_n_f32(88.72283905f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.4286067653301870e-6f);
    float32x4_t kf = vrndnq_f32(vmulq_f32(x, inv_ln2));
    int32x4_t ki = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, ln2_hi), kf, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.38888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.66666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.00000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t pow2 = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2));
}

static void run_cblas_ssd_f32(const bm_ssm_ssd_desc *desc, uint32_t Q,
                              const float *x, const float *dt, const float *a,
                              const float *b, const float *c, const float *d,
                              const float *z, float *y, float *state_out,
                              float *cb_scratch, float *b_pack, float *c_pack,
                              float *h_scratch, float *xhat_scratch,
                              float *ybuf_scratch, size_t qp_stride)
{
    const uint32_t B = desc->batch, L = desc->seq_len, H = desc->nheads;
    const uint32_t P = desc->headdim, N = desc->dstate, G = desc->ngroups;
    const uint32_t Hg = H / G;
    const uint32_t NC = (L + Q - 1u) / Q;
    const size_t pn_stride = (size_t)P * N;

    // Pass 1: pack B, C per (b, g, ch) and compute lower-tri CB_g = tril(C @ B^T)
    const size_t total_bgc = (size_t)B * G * NC;
    dispatch_apply(
        total_bgc, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t idx) {
            uint32_t ch = (uint32_t)(idx % NC);
            size_t bg = idx / NC;
            uint32_t bi = (uint32_t)(bg / G);
            uint32_t gi = (uint32_t)(bg % G);
            uint32_t t0 = ch * Q;
            uint32_t Qc = (L - t0 < Q) ? (L - t0) : Q;
            float *bp = b_pack + idx * Q * N;
            float *cp = c_pack + idx * Q * N;
            for (uint32_t j = 0u; j < Qc; j++) {
                size_t off = (((size_t)bi * L + t0 + j) * G + gi) * N;
                memcpy(bp + (size_t)j * N, b + off, (size_t)N * sizeof(float));
                memcpy(cp + (size_t)j * N, c + off, (size_t)N * sizeof(float));
            }
            float *cbg = cb_scratch + idx * Q * Q;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)Qc,
                        (int)Qc, (int)N, 1.0f, cp, (int)N, bp, (int)N, 0.0f,
                        cbg, (int)Qc);
            for (uint32_t i = 0u; i < Qc; i++) {
                for (uint32_t j = i + 1u; j < Qc; j++) {
                    cbg[(size_t)i * Qc + j] = 0.0f;
                }
            }
        });

    // Pass 2: per-(b, h) factorized zero-exp chunked SSD using cblas_sgemm
    const size_t total_bh = (size_t)B * H;
    dispatch_apply(
        total_bh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
        ^(size_t bh) {
            uint32_t bi = (uint32_t)(bh / H);
            uint32_t hi = (uint32_t)(bh % H);
            uint32_t gi = hi / Hg;
            float ah = a[hi];
            float dh = d != NULL ? d[hi] : 0.0f;
            float32x4_t vdh = vdupq_n_f32(dh);

            float *H_cur = h_scratch + bh * pn_stride;
            float *X_hat = xhat_scratch + bh * qp_stride;
            float *Y_buf = ybuf_scratch + bh * qp_stride;
            float cs[128], exp_pos[128], exp_neg[128], dtv[128];

            for (uint32_t ch = 0u; ch < NC; ch++) {
                uint32_t t0 = ch * Q;
                uint32_t Qc = (L - t0 < Q) ? (L - t0) : Q;
                size_t bgc = ((size_t)bi * G + gi) * NC + ch;
                const float *bp = b_pack + bgc * Q * N;
                const float *cp = c_pack + bgc * Q * N;
                const float *cbg = cb_scratch + bgc * Q * Q;

                float acc = 0.0f;
                for (uint32_t i = 0u; i < Qc; i++) {
                    float dv = dt[((size_t)bi * L + t0 + i) * H + hi];
                    dtv[i] = dv;
                    acc += dv * ah;
                    cs[i] = acc;
                }
                for (uint32_t i = 0u; i < Qc; i += 4u) {
                    if (i + 4u <= Qc) {
                        float32x4_t vc = vld1q_f32(cs + i);
                        vst1q_f32(exp_pos + i, vs_neon_expf4(vc));
                        vst1q_f32(exp_neg + i, vs_neon_expf4(vnegq_f32(vc)));
                    } else {
                        for (uint32_t u = i; u < Qc; u++) {
                            exp_pos[u] = expf(cs[u]);
                            exp_neg[u] = expf(-cs[u]);
                        }
                    }
                }
                for (uint32_t j = 0u; j < Qc; j++) {
                    float sc = dtv[j] * exp_neg[j];
                    float32x4_t vsc = vdupq_n_f32(sc);
                    const float *xr =
                        x + (((size_t)bi * L + t0 + j) * H + hi) * P;
                    float *xh = X_hat + (size_t)j * P;
                    uint32_t p = 0u;
                    for (; p + 4u <= P; p += 4u) {
                        vst1q_f32(xh + p, vmulq_f32(vld1q_f32(xr + p), vsc));
                    }
                    for (; p < P; p++) {
                        xh[p] = xr[p] * sc;
                    }
                }

                // Y_buf = C @ H_prev^T + tril(CB_g) @ X_hat
                if (ch > 0u) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                (int)Qc, (int)P, (int)N, 1.0f, cp, (int)N,
                                H_cur, (int)N, 0.0f, Y_buf, (int)P);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)Qc, (int)P, (int)Qc, 1.0f, cbg, (int)Qc,
                                X_hat, (int)P, 1.0f, Y_buf, (int)P);
                } else {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)Qc, (int)P, (int)Qc, 1.0f, cbg, (int)Qc,
                                X_hat, (int)P, 0.0f, Y_buf, (int)P);
                }

                // Epilogue: exp(cs_i) * Y_buf + D * X, optional SiLU(Z)
                for (uint32_t i = 0u; i < Qc; i++) {
                    float32x4_t ve = vdupq_n_f32(exp_pos[i]);
                    const size_t xyo =
                        (((size_t)bi * L + t0 + i) * H + hi) * P;
                    const float *xr = x + xyo;
                    const float *zr = z != NULL ? (z + xyo) : NULL;
                    const float *yr_in = Y_buf + (size_t)i * P;
                    float *yr_out = y + xyo;
                    uint32_t p = 0u;
                    for (; p + 4u <= P; p += 4u) {
                        float32x4_t v = vmulq_f32(vld1q_f32(yr_in + p), ve);
                        if (d != NULL) {
                            v = vfmaq_f32(v, vdh, vld1q_f32(xr + p));
                        }
                        if (zr != NULL) {
                            float32x4_t zv = vld1q_f32(zr + p);
                            float32x4_t ez = vs_neon_expf4(vnegq_f32(zv));
                            float32x4_t silu =
                                vdivq_f32(zv, vaddq_f32(vdupq_n_f32(1.0f), ez));
                            v = vmulq_f32(v, silu);
                        }
                        vst1q_f32(yr_out + p, v);
                    }
                    for (; p < P; p++) {
                        float v = yr_in[p] * exp_pos[i];
                        if (d != NULL) {
                            v = fmaf(dh, xr[p], v);
                        }
                        if (zr != NULL) {
                            float zv = zr[p];
                            v *= zv / (1.0f + expf(-zv));
                        }
                        yr_out[p] = v;
                    }
                }

                // Fused Stage 1 + 2: H_cur = exp(cs_last) * (H_cur + X_hat^T @ B)
                float ec = exp_pos[Qc - 1u];
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)P,
                            (int)N, (int)Qc, ec, X_hat, (int)P, bp, (int)N,
                            ch > 0u ? ec : 0.0f, H_cur, (int)N);
            }

            if (state_out != NULL) {
                memcpy(state_out + bh * pn_stride, H_cur,
                       pn_stride * sizeof(float));
            }
        });
}

// ============================================================================
// MPSGraph Bundle Helper (explicit feedTensors & targetTensors mapping)
// ============================================================================

typedef struct mpsg_bundle {
    MPSGraph *graph;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
    // Auxiliary buffers owned by this graph bundle (masks, etc.)
    NSArray<id<MTLBuffer>> *aux_bufs;
} mpsg_bundle;

static void release_bundle(mpsg_bundle *b)
{
    b->graph = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->feeds = nil;
    b->results = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
    b->ex_l1_in = nil;
    b->ex_l1_out = nil;
    b->ex_l0_in = nil;
    b->ex_l0_out = nil;
    b->aux_bufs = nil;
}

static void compile_bundle(
    mpsg_bundle *b, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results,
    NSArray<MPSGraphTensor *> *targets)
{
    MPSGraphCompilationDescriptor *cd1 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphExecutionDescriptor *ed1 =
        [[MPSGraphExecutionDescriptor alloc] init];
    ed1.compilationDescriptor = cd1;

    MPSGraphCompilationDescriptor *cd0 =
        [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    MPSGraphExecutionDescriptor *ed0 =
        [[MPSGraphExecutionDescriptor alloc] init];
    ed0.compilationDescriptor = cd0;

    b->graph = g;
    b->ed_l1 = ed1;
    b->ed_l0 = ed0;
    b->feeds = feeds;
    b->results = results;

    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ftypes =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (MPSGraphTensor *ft in feeds) {
        MPSGraphTensorData *td = feeds[ft];
        ftypes[ft] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                      dataType:td.dataType];
    }

    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_ssm_dev];
    b->ex_l1 = [g compileWithDevice:mdev
                              feeds:ftypes
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd1];
    b->ex_l0 = [g compileWithDevice:mdev
                              feeds:ftypes
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd0];

    MPSGraphExecutable *exs[2] = {b->ex_l1, b->ex_l0};
    for (int e = 0; e < 2; e++) {
        MPSGraphExecutable *ex = exs[e];
        if (ex == nil) {
            continue;
        }
        NSMutableArray<MPSGraphTensorData *> *ins =
            [NSMutableArray arrayWithCapacity:ex.feedTensors.count];
        NSMutableArray<MPSGraphTensorData *> *outs =
            [NSMutableArray arrayWithCapacity:ex.targetTensors.count];
        int ok = 1;
        for (MPSGraphTensor *ft in ex.feedTensors) {
            MPSGraphTensorData *td = feeds[ft];
            if (td == nil) {
                ok = 0;
                break;
            }
            [ins addObject:td];
        }
        for (MPSGraphTensor *tt in ex.targetTensors) {
            MPSGraphTensorData *td = results[tt];
            if (td == nil) {
                ok = 0;
                break;
            }
            [outs addObject:td];
        }
        if (!ok) {
            if (e == 0) {
                b->ex_l1 = nil;
            } else {
                b->ex_l0 = nil;
            }
        } else if (e == 0) {
            b->ex_l1_in = ins;
            b->ex_l1_out = outs;
        } else {
            b->ex_l0_in = ins;
            b->ex_l0_out = outs;
        }
    }
}

static bm_status run_bundle_once(const mpsg_bundle *b, int mode, int use_event)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_ssm_queue];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }
        if (mode == 0) {
            [b->graph encodeToCommandBuffer:mcb
                                      feeds:b->feeds
                           targetOperations:nil
                          resultsDictionary:b->results
                        executionDescriptor:b->ed_l1];
        } else if (mode == 1) {
            [b->graph encodeToCommandBuffer:mcb
                                      feeds:b->feeds
                           targetOperations:nil
                          resultsDictionary:b->results
                        executionDescriptor:b->ed_l0];
        } else if (mode == 2) {
            [b->ex_l1 encodeToCommandBuffer:mcb
                                inputsArray:b->ex_l1_in
                               resultsArray:b->ex_l1_out
                        executionDescriptor:nil];
        } else {
            [b->ex_l0 encodeToCommandBuffer:mcb
                                inputsArray:b->ex_l0_in
                               resultsArray:b->ex_l0_out
                        executionDescriptor:nil];
        }
        return wait_mps_cb(mcb, use_event);
    }
}

// ============================================================================
// MPSGraph Builders (Step, Causal Conv1d + SiLU, & G-Shared Chunked SSD)
// ============================================================================

static void build_mpsg_step(mpsg_bundle *b, const bm_ssm_ssd_desc *desc,
                            id<MTLBuffer> xb, id<MTLBuffer> dtb,
                            id<MTLBuffer> ab, id<MTLBuffer> bb,
                            id<MTLBuffer> cb, id<MTLBuffer> db,
                            id<MTLBuffer> zb, id<MTLBuffer> sib,
                            id<MTLBuffer> yb, id<MTLBuffer> sob)
{
    const uint32_t B = desc->batch, H = desc->nheads, P = desc->headdim;
    const uint32_t N = desc->dstate, G = desc->ngroups, Hg = H / G;
    const MPSDataType mdt =
        desc->dtype == BM_SSM_F16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *tx = [g placeholderWithShape:@[ @(B), @(H), @(P) ]
                                        dataType:mdt
                                            name:@"x"];
    MPSGraphTensor *tdt = [g placeholderWithShape:@[ @(B), @(H) ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"dt"];
    MPSGraphTensor *ta = [g placeholderWithShape:@[ @(H) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"a"];
    MPSGraphTensor *tb = [g placeholderWithShape:@[ @(B), @(G), @(N) ]
                                        dataType:mdt
                                            name:@"b"];
    MPSGraphTensor *tc = [g placeholderWithShape:@[ @(B), @(G), @(N) ]
                                        dataType:mdt
                                            name:@"c"];
    MPSGraphTensor *td = [g placeholderWithShape:@[ @(H) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"d"];
    MPSGraphTensor *tz = [g placeholderWithShape:@[ @(B), @(H), @(P) ]
                                        dataType:mdt
                                            name:@"z"];
    MPSGraphTensor *ts = [g placeholderWithShape:@[ @(B), @(H), @(P), @(N) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"s"];

    MPSGraphTensor *xf = (mdt == MPSDataTypeFloat16)
                             ? [g castTensor:tx
                                      toType:MPSDataTypeFloat32
                                        name:@"xf"]
                             : tx;
    MPSGraphTensor *bf = (mdt == MPSDataTypeFloat16)
                             ? [g castTensor:tb
                                      toType:MPSDataTypeFloat32
                                        name:@"bf"]
                             : tb;
    MPSGraphTensor *cf = (mdt == MPSDataTypeFloat16)
                             ? [g castTensor:tc
                                      toType:MPSDataTypeFloat32
                                        name:@"cf"]
                             : tc;
    MPSGraphTensor *zf = (mdt == MPSDataTypeFloat16)
                             ? [g castTensor:tz
                                      toType:MPSDataTypeFloat32
                                        name:@"zf"]
                             : tz;

    MPSGraphTensor *ar = [g reshapeTensor:ta
                                withShape:@[ @1, @(H) ]
                                     name:@"ar"];
    MPSGraphTensor *da = [g multiplicationWithPrimaryTensor:tdt
                                            secondaryTensor:ar
                                                       name:@"da"];
    MPSGraphTensor *dec =
        [g exponentWithTensor:[g reshapeTensor:da
                                     withShape:@[ @(B), @(G), @(Hg), @1, @1 ]
                                          name:@"dar"]
                         name:@"dec"];
    MPSGraphTensor *dx = [g
        reshapeTensor:[g multiplicationWithPrimaryTensor:
                             [g reshapeTensor:tdt
                                    withShape:@[ @(B), @(H), @1 ]
                                         name:@"dt3"]
                                         secondaryTensor:xf
                                                    name:@"dx"]
            withShape:@[ @(B), @(G), @(Hg), @(P), @1 ]
                 name:@"dx5"];
    MPSGraphTensor *s5 =
        [g reshapeTensor:ts
               withShape:@[ @(B), @(G), @(Hg), @(P), @(N) ]
                    name:@"s5"];
    MPSGraphTensor *b5 = [g reshapeTensor:bf
                                withShape:@[ @(B), @(G), @1, @1, @(N) ]
                                     name:@"b5"];
    MPSGraphTensor *sn5 =
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dec
                                                        secondaryTensor:s5
                                                                   name:@"ds"]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:dx
                                                        secondaryTensor:b5
                                                                   name:@"dxb"]
                                name:@"sn5"];
    MPSGraphTensor *sn = [g reshapeTensor:sn5
                                withShape:@[ @(B), @(H), @(P), @(N) ]
                                     name:@"sn"];
    MPSGraphTensor *c5 = [g reshapeTensor:cf
                                withShape:@[ @(B), @(G), @1, @(N), @1 ]
                                     name:@"c5"];
    MPSGraphTensor *y5 = [g matrixMultiplicationWithPrimaryTensor:sn5
                                                  secondaryTensor:c5
                                                             name:@"y5"];
    MPSGraphTensor *y3 = [g reshapeTensor:y5
                                withShape:@[ @(B), @(H), @(P) ]
                                     name:@"y3"];
    MPSGraphTensor *yd =
        [g additionWithPrimaryTensor:y3
                     secondaryTensor:
                         [g multiplicationWithPrimaryTensor:
                                [g reshapeTensor:td
                                       withShape:@[ @1, @(H), @1 ]
                                            name:@"d3"]
                                            secondaryTensor:xf
                                                       name:@"dx2"]
                                name:@"yd"];
    MPSGraphTensor *silu =
        [g multiplicationWithPrimaryTensor:zf
                           secondaryTensor:[g sigmoidWithTensor:zf name:@"sig"]
                                      name:@"silu"];
    MPSGraphTensor *yg = [g multiplicationWithPrimaryTensor:yd
                                            secondaryTensor:silu
                                                       name:@"yg"];
    MPSGraphTensor *yout = (mdt == MPSDataTypeFloat16)
                               ? [g castTensor:yg toType:mdt name:@"yout"]
                               : yg;

    NSDictionary *feeds = @{
        tx : [[MPSGraphTensorData alloc] initWithMTLBuffer:xb
                                                     shape:tx.shape
                                                  dataType:mdt],
        tdt : [[MPSGraphTensorData alloc] initWithMTLBuffer:dtb
                                                      shape:tdt.shape
                                                   dataType:MPSDataTypeFloat32],
        ta : [[MPSGraphTensorData alloc] initWithMTLBuffer:ab
                                                     shape:ta.shape
                                                  dataType:MPSDataTypeFloat32],
        tb : [[MPSGraphTensorData alloc] initWithMTLBuffer:bb
                                                     shape:tb.shape
                                                  dataType:mdt],
        tc : [[MPSGraphTensorData alloc] initWithMTLBuffer:cb
                                                     shape:tc.shape
                                                  dataType:mdt],
        td : [[MPSGraphTensorData alloc] initWithMTLBuffer:db
                                                     shape:td.shape
                                                  dataType:MPSDataTypeFloat32],
        tz : [[MPSGraphTensorData alloc] initWithMTLBuffer:zb
                                                     shape:tz.shape
                                                  dataType:mdt],
        ts : [[MPSGraphTensorData alloc] initWithMTLBuffer:sib
                                                     shape:ts.shape
                                                  dataType:MPSDataTypeFloat32],
    };
    NSDictionary *results = @{
        yout : [[MPSGraphTensorData alloc] initWithMTLBuffer:yb
                                                       shape:yout.shape
                                                    dataType:mdt],
        sn : [[MPSGraphTensorData alloc] initWithMTLBuffer:sob
                                                     shape:sn.shape
                                                  dataType:MPSDataTypeFloat32],
    };
    compile_bundle(b, g, feeds, results, @[ yout, sn ]);
}

static void build_mpsg_conv1d(mpsg_bundle *b, const bm_ssm_conv1d_desc *desc,
                              id<MTLBuffer> xb, id<MTLBuffer> wb_hwio,
                              id<MTLBuffer> bib, id<MTLBuffer> yb,
                              id<MTLBuffer> sob)
{
    const uint32_t B = desc->batch, L = desc->seq_len, C = desc->channels;
    const uint32_t W = desc->d_conv, Wm1 = W - 1u;
    const MPSDataType mdt =
        desc->dtype == BM_SSM_F16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *tx = [g placeholderWithShape:@[ @(B), @1, @(L), @(C) ]
                                        dataType:mdt
                                            name:@"x"];
    MPSGraphTensor *tw = [g placeholderWithShape:@[ @1, @(W), @1, @(C) ]
                                        dataType:mdt
                                            name:@"w"];
    MPSGraphTensor *tbi = [g placeholderWithShape:@[ @1, @1, @1, @(C) ]
                                         dataType:mdt
                                             name:@"bi"];

    MPSGraphTensor *xf = (mdt == MPSDataTypeFloat16)
                             ? [g castTensor:tx
                                      toType:MPSDataTypeFloat32
                                        name:@"xf"]
                             : tx;
    MPSGraphTensor *wf = (mdt == MPSDataTypeFloat16)
                             ? [g castTensor:tw
                                      toType:MPSDataTypeFloat32
                                        name:@"wf"]
                             : tw;
    MPSGraphTensor *bf = (mdt == MPSDataTypeFloat16)
                             ? [g castTensor:tbi
                                      toType:MPSDataTypeFloat32
                                        name:@"bf"]
                             : tbi;

    MPSGraphConvolution2DOpDescriptor *cdesc =
        [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:1
                          strideInY:1
                     dilationRateInX:1
                     dilationRateInY:1
                              groups:C
                         paddingLeft:(NSUInteger)Wm1
                        paddingRight:0
                          paddingTop:0
                       paddingBottom:0
                        paddingStyle:MPSGraphPaddingStyleExplicit
                          dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                       weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    MPSGraphTensor *cv = [g convolution2DWithSourceTensor:xf
                                            weightsTensor:wf
                                               descriptor:cdesc
                                                     name:@"cv"];
    MPSGraphTensor *cvb = [g additionWithPrimaryTensor:cv
                                       secondaryTensor:bf
                                                  name:@"cvb"];
    MPSGraphTensor *act =
        [g multiplicationWithPrimaryTensor:cvb
                           secondaryTensor:[g sigmoidWithTensor:cvb name:@"sig"]
                                      name:@"silu"];
    MPSGraphTensor *yout =
        [g reshapeTensor:((mdt == MPSDataTypeFloat16)
                              ? [g castTensor:act toType:mdt name:@"yf16"]
                              : act)
               withShape:@[ @(B), @(L), @(C) ]
                    name:@"yout"];

    MPSGraphTensor *x3 = [g reshapeTensor:tx
                                withShape:@[ @(B), @(L), @(C) ]
                                     name:@"x3"];
    MPSGraphTensor *tail = nil;
    if (L >= Wm1) {
        tail = [g sliceTensor:x3
                    dimension:1
                        start:(NSInteger)(L - Wm1)
                       length:(NSInteger)Wm1
                         name:@"st_sl"];
    } else {
        MPSGraphTensor *zp =
            [g constantWithScalar:0.0
                            shape:@[ @(B), @(Wm1 - L), @(C) ]
                         dataType:mdt];
        tail = [g concatTensors:@[ zp, x3 ] dimension:1 name:@"st_cat"];
    }
    MPSGraphTensor *sout = [g transposeTensor:tail
                                    dimension:1
                                withDimension:2
                                         name:@"sout"];

    NSDictionary *feeds = @{
        tx : [[MPSGraphTensorData alloc] initWithMTLBuffer:xb
                                                     shape:tx.shape
                                                  dataType:mdt],
        tw : [[MPSGraphTensorData alloc] initWithMTLBuffer:wb_hwio
                                                     shape:tw.shape
                                                  dataType:mdt],
        tbi : [[MPSGraphTensorData alloc] initWithMTLBuffer:bib
                                                      shape:tbi.shape
                                                   dataType:mdt],
    };
    NSDictionary *results = @{
        yout : [[MPSGraphTensorData alloc] initWithMTLBuffer:yb
                                                       shape:yout.shape
                                                    dataType:mdt],
        sout : [[MPSGraphTensorData alloc] initWithMTLBuffer:sob
                                                       shape:sout.shape
                                                    dataType:mdt],
    };
    compile_bundle(b, g, feeds, results, @[ yout, sout ]);
}

static void build_mpsg_ssd(mpsg_bundle *b, const bm_ssm_ssd_desc *desc,
                           uint32_t Q, const void *x_src, const float *dt_src,
                           id<MTLBuffer> ab, const void *b_src,
                           const void *c_src, id<MTLBuffer> db,
                           const void *z_src, id<MTLBuffer> xb_unpad,
                           id<MTLBuffer> dtb_unpad, id<MTLBuffer> bb_unpad,
                           id<MTLBuffer> cb_unpad, id<MTLBuffer> zb_unpad,
                           id<MTLBuffer> yb, id<MTLBuffer> sob)
{
    const uint32_t B = desc->batch, L = desc->seq_len, H = desc->nheads;
    const uint32_t P = desc->headdim, N = desc->dstate, G = desc->ngroups;
    const uint32_t Hg = H / G;
    const uint32_t NC = (L + Q - 1u) / Q;
    const uint32_t Lp = NC * Q;
    const size_t eb = desc->dtype == BM_SSM_F16 ? 2u : 4u;
    const MPSDataType mdt =
        desc->dtype == BM_SSM_F16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;

    NSMutableArray<id<MTLBuffer>> *aux = [NSMutableArray array];
    id<MTLBuffer> xb = xb_unpad;
    id<MTLBuffer> dtb = dtb_unpad;
    id<MTLBuffer> bb = bb_unpad;
    id<MTLBuffer> cb = cb_unpad;
    id<MTLBuffer> zb = zb_unpad;

    if (Lp != L) {
        xb = [g_ssm_dev newBufferWithLength:(size_t)B * Lp * H * P * eb
                                    options:MTLResourceStorageModeShared];
        dtb = [g_ssm_dev newBufferWithLength:(size_t)B * Lp * H * 4u
                                     options:MTLResourceStorageModeShared];
        bb = [g_ssm_dev newBufferWithLength:(size_t)B * Lp * G * N * eb
                                    options:MTLResourceStorageModeShared];
        cb = [g_ssm_dev newBufferWithLength:(size_t)B * Lp * G * N * eb
                                    options:MTLResourceStorageModeShared];
        zb = [g_ssm_dev newBufferWithLength:(size_t)B * Lp * H * P * eb
                                    options:MTLResourceStorageModeShared];
        memset(xb.contents, 0, xb.length);
        memset(dtb.contents, 0, dtb.length);
        memset(bb.contents, 0, bb.length);
        memset(cb.contents, 0, cb.length);
        memset(zb.contents, 0, zb.length);
        for (uint32_t bi = 0u; bi < B; bi++) {
            memcpy((uint8_t *)xb.contents + (size_t)bi * Lp * H * P * eb,
                   (const uint8_t *)x_src + (size_t)bi * L * H * P * eb,
                   (size_t)L * H * P * eb);
            memcpy((uint8_t *)zb.contents + (size_t)bi * Lp * H * P * eb,
                   (const uint8_t *)z_src + (size_t)bi * L * H * P * eb,
                   (size_t)L * H * P * eb);
            memcpy((float *)dtb.contents + (size_t)bi * Lp * H,
                   dt_src + (size_t)bi * L * H, (size_t)L * H * 4u);
            memcpy((uint8_t *)bb.contents + (size_t)bi * Lp * G * N * eb,
                   (const uint8_t *)b_src + (size_t)bi * L * G * N * eb,
                   (size_t)L * G * N * eb);
            memcpy((uint8_t *)cb.contents + (size_t)bi * Lp * G * N * eb,
                   (const uint8_t *)c_src + (size_t)bi * L * G * N * eb,
                   (size_t)L * G * N * eb);
        }
        [aux addObjectsFromArray:@[ xb, dtb, bb, cb, zb ]];
    }

    float *tril_q = (float *)calloc((size_t)Q * Q, sizeof(float));
    for (uint32_t i = 0u; i < Q; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            tril_q[(size_t)i * Q + j] = 1.0f;
        }
    }
    id<MTLBuffer> b_tril =
        [g_ssm_dev newBufferWithBytes:tril_q
                               length:(size_t)Q * Q * 4u
                              options:MTLResourceStorageModeShared];
    free(tril_q);
    [aux addObject:b_tril];

    id<MTLBuffer> b_ctril = nil;
    if (NC > 1u) {
        float *tril_c = (float *)calloc((size_t)NC * NC, sizeof(float));
        for (uint32_t i = 0u; i < NC; i++) {
            for (uint32_t j = 0u; j <= i; j++) {
                tril_c[(size_t)i * NC + j] = 1.0f;
            }
        }
        b_ctril = [g_ssm_dev newBufferWithBytes:tril_c
                                         length:(size_t)NC * NC * 4u
                                        options:MTLResourceStorageModeShared];
        free(tril_c);
        [aux addObject:b_ctril];
    }
    b->aux_bufs = aux;

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *tx = [g placeholderWithShape:@[ @(B), @(Lp), @(H), @(P) ]
                                        dataType:mdt
                                            name:@"x"];
    MPSGraphTensor *tdt = [g placeholderWithShape:@[ @(B), @(Lp), @(H) ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"dt"];
    MPSGraphTensor *ta = [g placeholderWithShape:@[ @(H) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"a"];
    MPSGraphTensor *tb = [g placeholderWithShape:@[ @(B), @(Lp), @(G), @(N) ]
                                        dataType:mdt
                                            name:@"b"];
    MPSGraphTensor *tc = [g placeholderWithShape:@[ @(B), @(Lp), @(G), @(N) ]
                                        dataType:mdt
                                            name:@"c"];
    MPSGraphTensor *td = [g placeholderWithShape:@[ @(H) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"d"];
    MPSGraphTensor *tz = [g placeholderWithShape:@[ @(B), @(Lp), @(H), @(P) ]
                                        dataType:mdt
                                            name:@"z"];
    MPSGraphTensor *tmask =
        [g placeholderWithShape:@[ @1, @1, @1, @1, @(Q), @(Q) ]
                       dataType:MPSDataTypeFloat32
                           name:@"mq"];
    MPSGraphTensor *tcmask = nil;
    if (NC > 1u) {
        tcmask = [g placeholderWithShape:@[ @1, @1, @(NC), @(NC) ]
                                dataType:MPSDataTypeFloat32
                                    name:@"mc"];
    }

    MPSGraphTensor *xf = (mdt == MPSDataTypeFloat16)
                             ? [g castTensor:tx
                                      toType:MPSDataTypeFloat32
                                        name:@"xf"]
                             : tx;
    MPSGraphTensor *bf = (mdt == MPSDataTypeFloat16)
                             ? [g castTensor:tb
                                      toType:MPSDataTypeFloat32
                                        name:@"bf"]
                             : tb;
    MPSGraphTensor *cf = (mdt == MPSDataTypeFloat16)
                             ? [g castTensor:tc
                                      toType:MPSDataTypeFloat32
                                        name:@"cf"]
                             : tc;
    MPSGraphTensor *zf = (mdt == MPSDataTypeFloat16)
                             ? [g castTensor:tz
                                      toType:MPSDataTypeFloat32
                                        name:@"zf"]
                             : tz;

    // Stage 0: da & chunk cumsum [B, H, NC, Q]
    MPSGraphTensor *da0 = [g
        multiplicationWithPrimaryTensor:tdt
                        secondaryTensor:[g reshapeTensor:ta
                                               withShape:@[ @1, @1, @(H) ]
                                                    name:@"a3"]
                                   name:@"da0"];
    MPSGraphTensor *da =
        [g transposeTensor:[g reshapeTensor:da0
                                  withShape:@[ @(B), @(NC), @(Q), @(H) ]
                                       name:@"da4"]
               permutation:@[ @0, @3, @1, @2 ]
                      name:@"da"];
    MPSGraphTensor *cs = [g cumulativeSumWithTensor:da
                                               axis:3
                                          exclusive:NO
                                            reverse:NO
                                               name:@"cs"];

    // X_s: [B, H, NC, Q, P]
    MPSGraphTensor *xs0 =
        [g multiplicationWithPrimaryTensor:[g reshapeTensor:tdt
                                                  withShape:@[ @(B), @(Lp), @(H), @1 ]
                                                       name:@"dt4"]
                           secondaryTensor:xf
                                      name:@"xs0"];
    MPSGraphTensor *xs =
        [g transposeTensor:[g reshapeTensor:xs0
                                  withShape:@[ @(B), @(NC), @(Q), @(H), @(P) ]
                                       name:@"xs5"]
               permutation:@[ @0, @3, @1, @2, @4 ]
                      name:@"xs"];

    // B_c, C_c: [B, G, NC, Q, N] (zero tileTensor! native 6D broadcast!)
    MPSGraphTensor *bc5 =
        [g transposeTensor:[g reshapeTensor:bf
                                  withShape:@[ @(B), @(NC), @(Q), @(G), @(N) ]
                                       name:@"b5"]
               permutation:@[ @0, @3, @1, @2, @4 ]
                      name:@"bc5"];
    MPSGraphTensor *cc5 =
        [g transposeTensor:[g reshapeTensor:cf
                                  withShape:@[ @(B), @(NC), @(Q), @(G), @(N) ]
                                       name:@"c5"]
               permutation:@[ @0, @3, @1, @2, @4 ]
                      name:@"cc5"];
    MPSGraphTensor *bc6 =
        [g reshapeTensor:bc5
               withShape:@[ @(B), @(G), @1, @(NC), @(Q), @(N) ]
                    name:@"bc6"];
    MPSGraphTensor *cc6 =
        [g reshapeTensor:cc5
               withShape:@[ @(B), @(G), @1, @(NC), @(Q), @(N) ]
                    name:@"cc6"];

    // Stage 1: dH = (X_s * exp(cs_last - cs))^T @ B -> [B, H, NC, P, N]
    MPSGraphTensor *cs_last = [g sliceTensor:cs
                                   dimension:3
                                       start:(NSInteger)(Q - 1u)
                                      length:1
                                        name:@"csl"];
    MPSGraphTensor *dec_s =
        [g exponentWithTensor:[g subtractionWithPrimaryTensor:cs_last
                                              secondaryTensor:cs
                                                         name:@"ds0"]
                         name:@"decs"];
    MPSGraphTensor *xs_dec = [g
        multiplicationWithPrimaryTensor:xs
                        secondaryTensor:
                            [g reshapeTensor:dec_s
                                   withShape:@[ @(B), @(H), @(NC), @(Q), @1 ]
                                        name:@"ds5"]
                                   name:@"xsd"];
    MPSGraphTensor *xs_dec6 =
        [g transposeTensor:[g reshapeTensor:xs_dec
                                  withShape:@[ @(B), @(G), @(Hg), @(NC), @(Q), @(P) ]
                                       name:@"xsd6"]
                 dimension:4
             withDimension:5
                      name:@"xsd6t"];
    MPSGraphTensor *dH6 = [g matrixMultiplicationWithPrimaryTensor:xs_dec6
                                                   secondaryTensor:bc6
                                                              name:@"dH6"];
    MPSGraphTensor *dH =
        [g reshapeTensor:dH6
               withShape:@[ @(B), @(H), @(NC), @(P), @(N) ]
                    name:@"dH"];

    // Stage 2: inter-chunk state passing
    MPSGraphTensor *sout = nil;
    MPSGraphTensor *Hprev = nil;
    if (NC == 1u) {
        sout = [g reshapeTensor:dH
                      withShape:@[ @(B), @(H), @(P), @(N) ]
                           name:@"sout"];
    } else {
        MPSGraphTensor *csl_v =
            [g reshapeTensor:cs_last
                   withShape:@[ @(B), @(H), @(NC) ]
                        name:@"cslv"];
        MPSGraphTensor *csc = [g cumulativeSumWithTensor:csl_v
                                                    axis:2
                                               exclusive:NO
                                                 reverse:NO
                                                    name:@"csc"];
        MPSGraphTensor *cdiff = [g
            subtractionWithPrimaryTensor:[g reshapeTensor:csc
                                                withShape:@[ @(B), @(H), @(NC), @1 ]
                                                     name:@"csci"]
                         secondaryTensor:[g reshapeTensor:csc
                                                withShape:@[ @(B), @(H), @1, @(NC) ]
                                                     name:@"cscj"]
                                    name:@"cdiff"];
        MPSGraphTensor *cL = [g
            multiplicationWithPrimaryTensor:
                [g exponentWithTensor:[g multiplicationWithPrimaryTensor:cdiff
                                                         secondaryTensor:tcmask
                                                                    name:@"cdm"]
                                 name:@"cex"]
                            secondaryTensor:tcmask
                                       name:@"cL"];
        MPSGraphTensor *dH_f =
            [g reshapeTensor:dH
                   withShape:@[ @(B), @(H), @(NC), @(P * N) ]
                        name:@"dHf"];
        MPSGraphTensor *Hend = [g
            reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:cL
                                                   secondaryTensor:dH_f
                                                              name:@"Hendf"]
                withShape:@[ @(B), @(H), @(NC), @(P), @(N) ]
                     name:@"Hend"];
        sout = [g reshapeTensor:[g sliceTensor:Hend
                                     dimension:2
                                         start:(NSInteger)(NC - 1u)
                                        length:1
                                          name:@"so0"]
                      withShape:@[ @(B), @(H), @(P), @(N) ]
                           name:@"sout"];
        MPSGraphTensor *zprev =
            [g constantWithScalar:0.0
                            shape:@[ @(B), @(H), @1, @(P), @(N) ]
                         dataType:MPSDataTypeFloat32];
        Hprev = [g concatTensors:@[
            zprev,
            [g sliceTensor:Hend
                 dimension:2
                     start:0
                    length:(NSInteger)(NC - 1u)
                      name:@"hp0"]
        ]
                       dimension:2
                            name:@"Hprev"];
    }

    // Stage 3a: G-shared CB = C @ B^T -> [B, G, 1, NC, Q, Q]
    MPSGraphTensor *cb_g = [g
        matrixMultiplicationWithPrimaryTensor:cc5
                              secondaryTensor:[g transposeTensor:bc5
                                                       dimension:3
                                                   withDimension:4
                                                            name:@"bt5"]
                                         name:@"cbg"];
    MPSGraphTensor *cb6 =
        [g reshapeTensor:cb_g
               withShape:@[ @(B), @(G), @1, @(NC), @(Q), @(Q) ]
                    name:@"cb6"];
    MPSGraphTensor *cs6i =
        [g reshapeTensor:cs
               withShape:@[ @(B), @(G), @(Hg), @(NC), @(Q), @1 ]
                    name:@"cs6i"];
    MPSGraphTensor *cs6j =
        [g reshapeTensor:cs
               withShape:@[ @(B), @(G), @(Hg), @(NC), @1, @(Q) ]
                    name:@"cs6j"];
    MPSGraphTensor *qdiff = [g subtractionWithPrimaryTensor:cs6i
                                            secondaryTensor:cs6j
                                                       name:@"qdiff"];
    MPSGraphTensor *qL = [g
        multiplicationWithPrimaryTensor:
            [g exponentWithTensor:[g multiplicationWithPrimaryTensor:qdiff
                                                     secondaryTensor:tmask
                                                                name:@"qm"]
                             name:@"qe"]
                        secondaryTensor:tmask
                                   name:@"qL"];
    MPSGraphTensor *M5 =
        [g reshapeTensor:[g multiplicationWithPrimaryTensor:cb6
                                            secondaryTensor:qL
                                                       name:@"M6"]
               withShape:@[ @(B), @(H), @(NC), @(Q), @(Q) ]
                    name:@"M5"];
    MPSGraphTensor *ydiag = [g matrixMultiplicationWithPrimaryTensor:M5
                                                     secondaryTensor:xs
                                                                name:@"ydiag"];

    MPSGraphTensor *y5 = ydiag;
    if (NC > 1u) {
        MPSGraphTensor *Hprev6t = [g
            transposeTensor:[g reshapeTensor:Hprev
                                   withShape:@[ @(B), @(G), @(Hg), @(NC), @(P), @(N) ]
                                        name:@"hp6"]
                  dimension:4
              withDimension:5
                       name:@"hp6t"];
        MPSGraphTensor *yo6 = [g
            multiplicationWithPrimaryTensor:
                [g matrixMultiplicationWithPrimaryTensor:cc6
                                         secondaryTensor:Hprev6t
                                                    name:@"chp6"]
                            secondaryTensor:[g exponentWithTensor:cs6i
                                                             name:@"ecs6"]
                                       name:@"yo6"];
        MPSGraphTensor *yoff =
            [g reshapeTensor:yo6
                   withShape:@[ @(B), @(H), @(NC), @(Q), @(P) ]
                        name:@"yoff"];
        y5 = [g additionWithPrimaryTensor:ydiag secondaryTensor:yoff name:@"y5"];
    }

    MPSGraphTensor *y4 = [g
        reshapeTensor:[g transposeTensor:y5
                             permutation:@[ @0, @2, @3, @1, @4 ]
                                    name:@"yt"]
            withShape:@[ @(B), @(Lp), @(H), @(P) ]
                 name:@"y4"];
    MPSGraphTensor *yskip = [g
        additionWithPrimaryTensor:y4
                  secondaryTensor:
                      [g multiplicationWithPrimaryTensor:
                             [g reshapeTensor:td
                                    withShape:@[ @1, @1, @(H), @1 ]
                                         name:@"d4"]
                                         secondaryTensor:xf
                                                    name:@"dx4"]
                             name:@"ysk"];
    MPSGraphTensor *silu =
        [g multiplicationWithPrimaryTensor:zf
                           secondaryTensor:[g sigmoidWithTensor:zf name:@"sigz"]
                                      name:@"siluz"];
    MPSGraphTensor *yg4 = [g multiplicationWithPrimaryTensor:yskip
                                             secondaryTensor:silu
                                                        name:@"yg4"];
    if (Lp != L) {
        yg4 = [g sliceTensor:yg4
                   dimension:1
                       start:0
                      length:(NSInteger)L
                        name:@"yslice"];
    }
    MPSGraphTensor *yout = (mdt == MPSDataTypeFloat16)
                               ? [g castTensor:yg4 toType:mdt name:@"yout"]
                               : yg4;

    NSMutableDictionary *feeds = [NSMutableDictionary dictionaryWithDictionary:@{
        tx : [[MPSGraphTensorData alloc] initWithMTLBuffer:xb
                                                     shape:tx.shape
                                                  dataType:mdt],
        tdt : [[MPSGraphTensorData alloc] initWithMTLBuffer:dtb
                                                      shape:tdt.shape
                                                   dataType:MPSDataTypeFloat32],
        ta : [[MPSGraphTensorData alloc] initWithMTLBuffer:ab
                                                     shape:ta.shape
                                                  dataType:MPSDataTypeFloat32],
        tb : [[MPSGraphTensorData alloc] initWithMTLBuffer:bb
                                                     shape:tb.shape
                                                  dataType:mdt],
        tc : [[MPSGraphTensorData alloc] initWithMTLBuffer:cb
                                                     shape:tc.shape
                                                  dataType:mdt],
        td : [[MPSGraphTensorData alloc] initWithMTLBuffer:db
                                                     shape:td.shape
                                                  dataType:MPSDataTypeFloat32],
        tz : [[MPSGraphTensorData alloc] initWithMTLBuffer:zb
                                                     shape:tz.shape
                                                  dataType:mdt],
        tmask : [[MPSGraphTensorData alloc] initWithMTLBuffer:b_tril
                                                        shape:tmask.shape
                                                     dataType:MPSDataTypeFloat32],
    }];
    if (tcmask != nil) {
        feeds[tcmask] =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:b_ctril
                                                    shape:tcmask.shape
                                                 dataType:MPSDataTypeFloat32];
    }
    NSDictionary *results = @{
        yout : [[MPSGraphTensorData alloc] initWithMTLBuffer:yb
                                                       shape:yout.shape
                                                    dataType:mdt],
        sout : [[MPSGraphTensorData alloc] initWithMTLBuffer:sob
                                                       shape:sout.shape
                                                    dataType:MPSDataTypeFloat32],
    };
    compile_bundle(b, g, feeds, results, @[ yout, sout ]);
}

// ============================================================================
// Benchmark State, Candidate Execution, Trials, Sample, & Prepare
// ============================================================================

typedef struct ssm_vs_state {
    ssm_vs_case kind;
    bm_ssm_ssd_desc ssd_desc;
    bm_ssm_conv1d_desc conv_desc;
    int is_gpu_case;
    int is_hetero;
    uint32_t calls;

    int cand_count;
    ssm_cand_kind cands[SSM_VS_MAX_CANDS];
    const char *cand_names[SSM_VS_MAX_CANDS];
    int base_idx;
    int base_use_event;
    int ours_use_event;

    // CPU SSD buffers (ours & base separate!)
    float *cpu_x_o, *cpu_dt_o, *cpu_a_o, *cpu_b_o, *cpu_c_o, *cpu_d_o;
    float *cpu_z_o, *cpu_y_o, *cpu_so_o;
    float *cpu_x_b, *cpu_dt_b, *cpu_a_b, *cpu_b_b, *cpu_c_b, *cpu_d_b;
    float *cpu_z_b, *cpu_y_b, *cpu_so_b;
    float *cblas_cb64, *cblas_bp64, *cblas_cp64;
    float *cblas_cb128, *cblas_bp128, *cblas_cp128;
    float *cblas_h_cur, *cblas_x_hat, *cblas_y_buf;
    size_t cblas_qp_stride;
    uint32_t cblas_q0;

    // GPU handle & buffers (ours & base separate!)
    bm_gpu_ssm *gpu_eng;
    id<MTLBuffer> o_x, o_dt, o_a, o_b, o_c, o_d, o_z, o_st, o_y, o_so;
    id<MTLBuffer> o_w, o_bi;
    id<MTLBuffer> b_x, b_dt, b_a, b_b, b_c, b_d, b_z, b_si, b_y, b_so;
    id<MTLBuffer> b_w_hwio, b_bi;

    mpsg_bundle mpsg_a;
    mpsg_bundle mpsg_b;
} ssm_vs_state;

static void ssm_vs_release(void *state)
{
    ssm_vs_state *st = (ssm_vs_state *)state;
    if (st == NULL) {
        return;
    }
    @autoreleasepool {
        if (st->gpu_eng != NULL) {
            bm_gpu_ssm_free(st->gpu_eng);
            st->gpu_eng = NULL;
        }
        release_bundle(&st->mpsg_a);
        release_bundle(&st->mpsg_b);
        st->o_x = nil; st->o_dt = nil; st->o_a = nil; st->o_b = nil;
        st->o_c = nil; st->o_d = nil; st->o_z = nil; st->o_st = nil;
        st->o_y = nil; st->o_so = nil; st->o_w = nil; st->o_bi = nil;
        st->b_x = nil; st->b_dt = nil; st->b_a = nil; st->b_b = nil;
        st->b_c = nil; st->b_d = nil; st->b_z = nil; st->b_si = nil;
        st->b_y = nil; st->b_so = nil; st->b_w_hwio = nil; st->b_bi = nil;
    }
    free(st->cpu_x_o); free(st->cpu_dt_o); free(st->cpu_a_o);
    free(st->cpu_b_o); free(st->cpu_c_o); free(st->cpu_d_o);
    free(st->cpu_z_o); free(st->cpu_y_o); free(st->cpu_so_o);
    free(st->cpu_x_b); free(st->cpu_dt_b); free(st->cpu_a_b);
    free(st->cpu_b_b); free(st->cpu_c_b); free(st->cpu_d_b);
    free(st->cpu_z_b); free(st->cpu_y_b); free(st->cpu_so_b);
    free(st->cblas_cb64); free(st->cblas_bp64); free(st->cblas_cp64);
    free(st->cblas_cb128); free(st->cblas_bp128); free(st->cblas_cp128);
    free(st->cblas_h_cur); free(st->cblas_x_hat); free(st->cblas_y_buf);
    free(st);
}

static bm_status run_base_once(ssm_vs_state *st, int ci, int use_event)
{
    ssm_cand_kind k = st->cands[ci];
    if (k == SSM_CAND_CBLAS_Q64) {
        run_cblas_ssd_f32(&st->ssd_desc, st->cblas_q0, st->cpu_x_b,
                          st->cpu_dt_b, st->cpu_a_b, st->cpu_b_b, st->cpu_c_b,
                          st->cpu_d_b, st->cpu_z_b, st->cpu_y_b, st->cpu_so_b,
                          st->cblas_cb64, st->cblas_bp64, st->cblas_cp64,
                          st->cblas_h_cur, st->cblas_x_hat, st->cblas_y_buf,
                          st->cblas_qp_stride);
        return BM_OK;
    }
    if (k == SSM_CAND_CBLAS_Q128) {
        run_cblas_ssd_f32(&st->ssd_desc, 128u, st->cpu_x_b, st->cpu_dt_b,
                          st->cpu_a_b, st->cpu_b_b, st->cpu_c_b, st->cpu_d_b,
                          st->cpu_z_b, st->cpu_y_b, st->cpu_so_b,
                          st->cblas_cb128, st->cblas_bp128, st->cblas_cp128,
                          st->cblas_h_cur, st->cblas_x_hat, st->cblas_y_buf,
                          st->cblas_qp_stride);
        return BM_OK;
    }
    if (k >= SSM_CAND_MPSG_A_L1 && k <= SSM_CAND_MPSG_A_EX_L0) {
        return run_bundle_once(&st->mpsg_a, (int)(k - SSM_CAND_MPSG_A_L1),
                               use_event);
    }
    return run_bundle_once(&st->mpsg_b, (int)(k - SSM_CAND_MPSG_B_L1),
                           use_event);
}

static bm_status run_ours_once(ssm_vs_state *st, int use_event)
{
    if (st->kind == SSM_VS_CPU_SSD_F32) {
        return bm_cpu_ssm_ssd(&st->ssd_desc, st->cpu_x_o, st->cpu_dt_o,
                              st->cpu_a_o, st->cpu_b_o, st->cpu_c_o,
                              st->cpu_d_o, NULL, st->cpu_z_o, NULL,
                              st->cpu_y_o, st->cpu_so_o, 0u);
    }
    if (st->is_hetero) {
        return bm_gpu_ssm_ssd(
            st->gpu_eng, &st->ssd_desc, (__bridge void *)st->o_x,
            (__bridge void *)st->o_dt, (__bridge void *)st->o_a,
            (__bridge void *)st->o_b, (__bridge void *)st->o_c,
            (__bridge void *)st->o_d, NULL, (__bridge void *)st->o_z, NULL,
            (__bridge void *)st->o_y, (__bridge void *)st->o_so, NULL);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_ssm_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status s = BM_OK;
        if (st->kind == SSM_VS_GPU_STEP_F16) {
            s = bm_gpu_ssm_step_encode(
                st->gpu_eng, (__bridge void *)cb, &st->ssd_desc,
                (__bridge void *)st->o_x, 0u, (__bridge void *)st->o_dt, 0u,
                (__bridge void *)st->o_a, 0u, (__bridge void *)st->o_b, 0u,
                (__bridge void *)st->o_c, 0u, (__bridge void *)st->o_d, 0u,
                NULL, 0u, (__bridge void *)st->o_z, 0u,
                (__bridge void *)st->o_st, 0u, (__bridge void *)st->o_y, 0u,
                (__bridge void *)st->o_st, 0u);
        } else if (st->kind == SSM_VS_GPU_CONV1D_F16) {
            s = bm_gpu_ssm_conv1d_encode(
                st->gpu_eng, (__bridge void *)cb, &st->conv_desc,
                (__bridge void *)st->o_x, 0u, (__bridge void *)st->o_w, 0u,
                (__bridge void *)st->o_bi, 0u, NULL, 0u,
                (__bridge void *)st->o_y, 0u, (__bridge void *)st->o_so, 0u);
        } else {
            s = bm_gpu_ssm_ssd_encode(
                st->gpu_eng, (__bridge void *)cb, &st->ssd_desc,
                (__bridge void *)st->o_x, 0u, (__bridge void *)st->o_dt, 0u,
                (__bridge void *)st->o_a, 0u, (__bridge void *)st->o_b, 0u,
                (__bridge void *)st->o_c, 0u, (__bridge void *)st->o_d, 0u,
                NULL, 0u, (__bridge void *)st->o_z, 0u, NULL, 0u,
                (__bridge void *)st->o_y, 0u, (__bridge void *)st->o_so, 0u);
        }
        if (s != BM_OK) {
            return s;
        }
        return wait_mtl_cb(cb, use_event);
    }
}

static bm_status trial_base_cand(ssm_vs_state *st, int ci, int use_event,
                                 double first_ns, double *median_out)
{
    const int n_timed = (first_ns >= 8e6) ? 3 : 5;
    if (first_ns < 8e6) {
        uint64_t w0 = bm_cpu_now_ns();
        for (int w = 0; w < 3; w++) {
            bm_status s = run_base_once(st, ci, use_event);
            if (s != BM_OK) {
                return s;
            }
            if (bm_cpu_now_ns() - w0 >= 8000000ull) {
                break;
            }
        }
    } else {
        bm_status s = run_base_once(st, ci, use_event);
        if (s != BM_OK) {
            return s;
        }
    }
    double samples[5];
    for (int i = 0; i < n_timed; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_base_once(st, ci, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (s != BM_OK) {
            return s;
        }
        samples[i] = (double)(t1 - t0);
    }
    *median_out = median_double(samples, n_timed);
    return BM_OK;
}

static bm_status trial_ours_gpu(ssm_vs_state *st, int use_event,
                                double *median_out)
{
    uint64_t w0 = bm_cpu_now_ns();
    for (int w = 0; w < 3; w++) {
        bm_status s = run_ours_once(st, use_event);
        if (s != BM_OK) {
            return s;
        }
        if (bm_cpu_now_ns() - w0 >= 8000000ull) {
            break;
        }
    }
    double samples[5];
    for (int i = 0; i < 5; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_ours_once(st, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (s != BM_OK) {
            return s;
        }
        samples[i] = (double)(t1 - t0);
    }
    *median_out = median_double(samples, 5);
    return BM_OK;
}

static bm_status ssm_vs_sample(void *state, int side, uint32_t calls,
                               uint64_t *ns)
{
    ssm_vs_state *st = (ssm_vs_state *)state;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS)
                          ? run_ours_once(st, st->ours_use_event)
                          : run_base_once(st, st->base_idx, st->base_use_event);
        if (s != BM_OK) {
            return s;
        }
    }
    uint64_t t1 = bm_cpu_now_ns();
    *ns = t1 - t0;
    return BM_OK;
}

static void add_mpsg_bundle_cands(ssm_vs_state *st, const mpsg_bundle *b,
                                  ssm_cand_kind base_k, const char *n_l1,
                                  const char *n_l0, const char *n_e1,
                                  const char *n_e0)
{
    st->cands[st->cand_count] = base_k;
    st->cand_names[st->cand_count++] = n_l1;
    st->cands[st->cand_count] = (ssm_cand_kind)(base_k + 1);
    st->cand_names[st->cand_count++] = n_l0;
    if (b->ex_l1 != nil) {
        st->cands[st->cand_count] = (ssm_cand_kind)(base_k + 2);
        st->cand_names[st->cand_count++] = n_e1;
    }
    if (b->ex_l0 != nil) {
        st->cands[st->cand_count] = (ssm_cand_kind)(base_k + 3);
        st->cand_names[st->cand_count++] = n_e0;
    }
}

bm_status vs_ssm_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    if (request->dim_count != 4) {
        snprintf(message, message_size,
                 "%s requires a 4D size (BxHxPxN, BxLxHxP, or BxLxCxW)",
                 request->name);
        return BM_ERR_ARG;
    }

    ssm_vs_case kind;
    if (strcmp(request->name, "gpu.ssm.step.f16") == 0) {
        kind = SSM_VS_GPU_STEP_F16;
    } else if (strcmp(request->name, "gpu.ssm.ssd.f16") == 0) {
        kind = SSM_VS_GPU_SSD_F16;
    } else if (strcmp(request->name, "gpu.ssm.ssd.f32") == 0) {
        kind = SSM_VS_GPU_SSD_F32;
    } else if (strcmp(request->name, "cpu.ssm.ssd.f32") == 0) {
        kind = SSM_VS_CPU_SSD_F32;
    } else if (strcmp(request->name, "gpu.ssm.conv1d.f16") == 0) {
        kind = SSM_VS_GPU_CONV1D_F16;
    } else if (strcmp(request->name, "ssm.hetero.ssd.f16") == 0) {
        kind = SSM_VS_HETERO_SSD_F16;
    } else {
        snprintf(message, message_size, "unknown SSM case: %s", request->name);
        return BM_ERR_ARG;
    }

    ssm_vs_state *st = (ssm_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->is_gpu_case = (kind != SSM_VS_CPU_SSD_F32);
    st->is_hetero = (kind == SSM_VS_HETERO_SSD_F16);
    st->calls = 1u;
    pair->calls = 1u;

    if (st->is_gpu_case) {
        bm_status ms = open_metal(message, message_size);
        if (ms != BM_OK) {
            ssm_vs_release(st);
            return ms;
        }
    }

    ssm_ref_data ref = {0};
    bm_ssm_dtype y_dt = BM_SSM_F32;
    bm_ssm_dtype s_dt = BM_SSM_F32;
    void *step_state_init = NULL;
    size_t step_state_bytes = 0u;

    @autoreleasepool {
        if (kind == SSM_VS_GPU_CONV1D_F16) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t L = (uint32_t)request->dims[1];
            uint32_t C = (uint32_t)request->dims[2];
            uint32_t W = (uint32_t)request->dims[3];
            st->conv_desc = (bm_ssm_conv1d_desc){
                .dtype = BM_SSM_F16,
                .batch = B,
                .seq_len = L,
                .channels = C,
                .d_conv = W,
                .flags = BM_SSM_CONV_SILU,
            };
            bm_status cs = bm_ssm_conv1d_desc_check(&st->conv_desc);
            if (cs != BM_OK) {
                snprintf(message, message_size, "invalid conv1d dims");
                ssm_vs_release(st);
                return cs;
            }
            y_dt = BM_SSM_F16;
            s_dt = BM_SSM_F16;
            size_t x_n = (size_t)B * L * C;
            size_t w_n = (size_t)C * W;
            size_t s_n = (size_t)B * C * (W - 1u);

            uint16_t *x_g = (uint16_t *)malloc(x_n * 2u);
            uint16_t *w_g = (uint16_t *)malloc(w_n * 2u);
            uint16_t *bi_g = (uint16_t *)malloc((size_t)C * 2u);
            if (!x_g || !w_g || !bi_g) {
                free(x_g); free(w_g); free(bi_g);
                ssm_vs_release(st);
                return BM_ERR_MEMORY;
            }
            fill_rand_dt(x_g, x_n, BM_SSM_F16, 0x9501ull, 0.8f);
            fill_rand_dt(w_g, w_n, BM_SSM_F16, 0x9502ull, 0.4f);
            fill_rand_dt(bi_g, C, BM_SSM_F16, 0x9503ull, 0.2f);

            bm_status rs = compute_conv1d_ref(&st->conv_desc, x_g, w_g, bi_g,
                                              &ref);
            if (rs != BM_OK) {
                free(x_g); free(w_g); free(bi_g);
                ssm_vs_release(st);
                return rs;
            }

            st->o_x = [g_ssm_dev newBufferWithBytes:x_g
                                             length:x_n * 2u
                                            options:MTLResourceStorageModeShared];
            st->o_w = [g_ssm_dev newBufferWithBytes:w_g
                                             length:w_n * 2u
                                            options:MTLResourceStorageModeShared];
            st->o_bi = [g_ssm_dev newBufferWithBytes:bi_g
                                              length:(size_t)C * 2u
                                             options:MTLResourceStorageModeShared];
            st->o_y = [g_ssm_dev newBufferWithLength:x_n * 2u
                                             options:MTLResourceStorageModeShared];
            st->o_so = [g_ssm_dev newBufferWithLength:s_n * 2u
                                              options:MTLResourceStorageModeShared];

            st->b_x = [g_ssm_dev newBufferWithBytes:x_g
                                             length:x_n * 2u
                                            options:MTLResourceStorageModeShared];
            st->b_w_hwio =
                [g_ssm_dev newBufferWithLength:w_n * 2u
                                       options:MTLResourceStorageModeShared];
            uint16_t *wh = (uint16_t *)st->b_w_hwio.contents;
            for (uint32_t ch = 0u; ch < C; ch++) {
                for (uint32_t k = 0u; k < W; k++) {
                    wh[(size_t)k * C + ch] = w_g[(size_t)ch * W + k];
                }
            }
            st->b_bi = [g_ssm_dev newBufferWithBytes:bi_g
                                              length:(size_t)C * 2u
                                             options:MTLResourceStorageModeShared];
            st->b_y = [g_ssm_dev newBufferWithLength:x_n * 2u
                                             options:MTLResourceStorageModeShared];
            st->b_so = [g_ssm_dev newBufferWithLength:s_n * 2u
                                              options:MTLResourceStorageModeShared];
            free(x_g); free(w_g); free(bi_g);

            bm_status es = bm_gpu_ssm_create(
                (__bridge void *)g_ssm_dev, (__bridge void *)g_ssm_queue,
                BM_SSM_GPU, &st->gpu_eng, message, message_size);
            if (es != BM_OK) {
                free_ref_data(&ref);
                ssm_vs_release(st);
                return es;
            }

            build_mpsg_conv1d(&st->mpsg_a, &st->conv_desc, st->b_x,
                              st->b_w_hwio, st->b_bi, st->b_y, st->b_so);
            add_mpsg_bundle_cands(st, &st->mpsg_a, SSM_CAND_MPSG_A_L1,
                                  "mpsg.L1", "mpsg.L0", "mpsg.exL1",
                                  "mpsg.exL0");

            pair->bytes = (double)(x_n * 4u + w_n * 2u + (size_t)C * 2u +
                                   s_n * 2u);
            pair->flops = (double)x_n * (double)(2u * W + 4u);
        } else {
            // SSD or Step case
            uint32_t B, L, H, P, N, G;
            bm_ssm_dtype dt =
                (kind == SSM_VS_GPU_SSD_F32 || kind == SSM_VS_CPU_SSD_F32)
                    ? BM_SSM_F32
                    : BM_SSM_F16;
            if (kind == SSM_VS_GPU_STEP_F16) {
                B = (uint32_t)request->dims[0];
                L = 1u;
                H = (uint32_t)request->dims[1];
                P = (uint32_t)request->dims[2];
                N = (uint32_t)request->dims[3];
            } else {
                B = (uint32_t)request->dims[0];
                L = (uint32_t)request->dims[1];
                H = (uint32_t)request->dims[2];
                P = (uint32_t)request->dims[3];
                N = 128u;
            }
            G = (H % 8u == 0u) ? 8u : 1u;
            st->ssd_desc = (bm_ssm_ssd_desc){
                .dtype = dt,
                .batch = B,
                .seq_len = L,
                .nheads = H,
                .headdim = P,
                .dstate = N,
                .ngroups = G,
                .chunk_size = 0u,
                .flags = 0u,
                .dt_min = 0.0f,
                .dt_max = 0.0f,
            };
            bm_status ds = bm_ssm_ssd_desc_check(&st->ssd_desc);
            if (ds != BM_OK) {
                snprintf(message, message_size, "invalid SSM dims");
                ssm_vs_release(st);
                return ds;
            }

            y_dt = dt;
            s_dt = BM_SSM_F32;
            const size_t eb = (dt == BM_SSM_F16) ? 2u : 4u;
            const size_t xy_n = (size_t)B * L * H * P;
            const size_t dt_n = (size_t)B * L * H;
            const size_t bc_n = (size_t)B * L * G * N;
            const size_t st_n = (size_t)B * H * P * N;

            void *x_g = malloc(xy_n * eb);
            void *z_g = malloc(xy_n * eb);
            void *b_g = malloc(bc_n * eb);
            void *c_g = malloc(bc_n * eb);
            float *dt_g = (float *)malloc(dt_n * 4u);
            float *a_g = (float *)malloc((size_t)H * 4u);
            float *d_g = (float *)malloc((size_t)H * 4u);
            float *si_g = (kind == SSM_VS_GPU_STEP_F16)
                              ? (float *)malloc(st_n * 4u)
                              : NULL;
            if (!x_g || !z_g || !b_g || !c_g || !dt_g || !a_g || !d_g ||
                (kind == SSM_VS_GPU_STEP_F16 && !si_g)) {
                free(x_g); free(z_g); free(b_g); free(c_g);
                free(dt_g); free(a_g); free(d_g); free(si_g);
                ssm_vs_release(st);
                return BM_ERR_MEMORY;
            }
            fill_rand_dt(x_g, xy_n, dt, 0x9511ull, 0.7f);
            fill_rand_dt(z_g, xy_n, dt, 0x9512ull, 1.2f);
            fill_rand_dt(b_g, bc_n, dt, 0x9513ull, 0.4f);
            fill_rand_dt(c_g, bc_n, dt, 0x9514ull, 0.4f);
            fill_rand_f32(dt_g, dt_n, 0x9515ull, 0.01f, 0.08f);
            fill_rand_f32(a_g, H, 0x9516ull, -1.8f, -0.3f);
            fill_rand_f32(d_g, H, 0x9517ull, -0.8f, 0.8f);
            if (si_g != NULL) {
                fill_rand_f32(si_g, st_n, 0x9518ull, -0.5f, 0.5f);
                step_state_bytes = st_n * 4u;
                step_state_init = malloc(step_state_bytes);
                if (step_state_init == NULL) {
                    free(x_g); free(z_g); free(b_g); free(c_g);
                    free(dt_g); free(a_g); free(d_g); free(si_g);
                    ssm_vs_release(st);
                    return BM_ERR_MEMORY;
                }
                memcpy(step_state_init, si_g, step_state_bytes);
            }

            bm_status rs = compute_ssd_ref(&st->ssd_desc, x_g, dt_g, a_g, b_g,
                                           c_g, d_g, z_g, si_g, &ref);
            if (rs != BM_OK) {
                free(x_g); free(z_g); free(b_g); free(c_g);
                free(dt_g); free(a_g); free(d_g); free(si_g);
                free(step_state_init);
                ssm_vs_release(st);
                return rs;
            }

            if (kind == SSM_VS_CPU_SSD_F32) {
                st->cpu_x_o = (float *)malloc(xy_n * 4u);
                st->cpu_dt_o = (float *)malloc(dt_n * 4u);
                st->cpu_a_o = (float *)malloc((size_t)H * 4u);
                st->cpu_b_o = (float *)malloc(bc_n * 4u);
                st->cpu_c_o = (float *)malloc(bc_n * 4u);
                st->cpu_d_o = (float *)malloc((size_t)H * 4u);
                st->cpu_z_o = (float *)malloc(xy_n * 4u);
                st->cpu_y_o = (float *)calloc(xy_n, 4u);
                st->cpu_so_o = (float *)calloc(st_n, 4u);

                st->cpu_x_b = (float *)malloc(xy_n * 4u);
                st->cpu_dt_b = (float *)malloc(dt_n * 4u);
                st->cpu_a_b = (float *)malloc((size_t)H * 4u);
                st->cpu_b_b = (float *)malloc(bc_n * 4u);
                st->cpu_c_b = (float *)malloc(bc_n * 4u);
                st->cpu_d_b = (float *)malloc((size_t)H * 4u);
                st->cpu_z_b = (float *)malloc(xy_n * 4u);
                st->cpu_y_b = (float *)calloc(xy_n, 4u);
                st->cpu_so_b = (float *)calloc(st_n, 4u);

                if (!st->cpu_x_o || !st->cpu_dt_o || !st->cpu_a_o ||
                    !st->cpu_b_o || !st->cpu_c_o || !st->cpu_d_o ||
                    !st->cpu_z_o || !st->cpu_y_o || !st->cpu_so_o ||
                    !st->cpu_x_b || !st->cpu_dt_b || !st->cpu_a_b ||
                    !st->cpu_b_b || !st->cpu_c_b || !st->cpu_d_b ||
                    !st->cpu_z_b || !st->cpu_y_b || !st->cpu_so_b) {
                    free(x_g); free(z_g); free(b_g); free(c_g);
                    free(dt_g); free(a_g); free(d_g);
                    free_ref_data(&ref);
                    ssm_vs_release(st);
                    return BM_ERR_MEMORY;
                }
                memcpy(st->cpu_x_o, x_g, xy_n * 4u);
                memcpy(st->cpu_dt_o, dt_g, dt_n * 4u);
                memcpy(st->cpu_a_o, a_g, (size_t)H * 4u);
                memcpy(st->cpu_b_o, b_g, bc_n * 4u);
                memcpy(st->cpu_c_o, c_g, bc_n * 4u);
                memcpy(st->cpu_d_o, d_g, (size_t)H * 4u);
                memcpy(st->cpu_z_o, z_g, xy_n * 4u);

                memcpy(st->cpu_x_b, x_g, xy_n * 4u);
                memcpy(st->cpu_dt_b, dt_g, dt_n * 4u);
                memcpy(st->cpu_a_b, a_g, (size_t)H * 4u);
                memcpy(st->cpu_b_b, b_g, bc_n * 4u);
                memcpy(st->cpu_c_b, c_g, bc_n * 4u);
                memcpy(st->cpu_d_b, d_g, (size_t)H * 4u);
                memcpy(st->cpu_z_b, z_g, xy_n * 4u);

                uint32_t q0 = (L >= 64u) ? 64u : L;
                uint32_t max_q = (L >= 128u) ? 128u : q0;
                st->cblas_q0 = q0;
                st->cblas_qp_stride = (size_t)max_q * P;
                uint32_t nc0 = (L + q0 - 1u) / q0;
                st->cblas_cb64 =
                    (float *)malloc((size_t)B * G * nc0 * q0 * q0 * 4u);
                st->cblas_bp64 =
                    (float *)malloc((size_t)B * G * nc0 * q0 * N * 4u);
                st->cblas_cp64 =
                    (float *)malloc((size_t)B * G * nc0 * q0 * N * 4u);
                st->cblas_h_cur = (float *)calloc(st_n, 4u);
                st->cblas_x_hat =
                    (float *)malloc((size_t)B * H * st->cblas_qp_stride * 4u);
                st->cblas_y_buf =
                    (float *)malloc((size_t)B * H * st->cblas_qp_stride * 4u);
                if (!st->cblas_cb64 || !st->cblas_bp64 || !st->cblas_cp64 ||
                    !st->cblas_h_cur || !st->cblas_x_hat || !st->cblas_y_buf) {
                    free(x_g); free(z_g); free(b_g); free(c_g);
                    free(dt_g); free(a_g); free(d_g);
                    free_ref_data(&ref);
                    ssm_vs_release(st);
                    return BM_ERR_MEMORY;
                }
                st->cands[st->cand_count] = SSM_CAND_CBLAS_Q64;
                st->cand_names[st->cand_count++] =
                    (q0 == 64u) ? "cblas.q64" : "cblas";

                if (L >= 128u) {
                    uint32_t nc1 = (L + 127u) / 128u;
                    st->cblas_cb128 =
                        (float *)malloc((size_t)B * G * nc1 * 128u * 128u * 4u);
                    st->cblas_bp128 =
                        (float *)malloc((size_t)B * G * nc1 * 128u * N * 4u);
                    st->cblas_cp128 =
                        (float *)malloc((size_t)B * G * nc1 * 128u * N * 4u);
                    if (!st->cblas_cb128 || !st->cblas_bp128 ||
                        !st->cblas_cp128) {
                        free(x_g); free(z_g); free(b_g); free(c_g);
                        free(dt_g); free(a_g); free(d_g);
                        free_ref_data(&ref);
                        ssm_vs_release(st);
                        return BM_ERR_MEMORY;
                    }
                    st->cands[st->cand_count] = SSM_CAND_CBLAS_Q128;
                    st->cand_names[st->cand_count++] = "cblas.q128";
                }
            } else {
                // GPU Step, GPU SSD, or Whole-Machine Hetero SSD
                bm_ssm_mode mode = st->is_hetero ? BM_SSM_HETERO : BM_SSM_GPU;
                bm_status es = bm_gpu_ssm_create(
                    (__bridge void *)g_ssm_dev, (__bridge void *)g_ssm_queue,
                    mode, &st->gpu_eng, message, message_size);
                if (es != BM_OK) {
                    free(x_g); free(z_g); free(b_g); free(c_g);
                    free(dt_g); free(a_g); free(d_g); free(si_g);
                    free(step_state_init);
                    free_ref_data(&ref);
                    ssm_vs_release(st);
                    return es;
                }

                st->o_x = [g_ssm_dev newBufferWithBytes:x_g
                                                 length:xy_n * eb
                                                options:MTLResourceStorageModeShared];
                st->o_dt = [g_ssm_dev newBufferWithBytes:dt_g
                                                  length:dt_n * 4u
                                                 options:MTLResourceStorageModeShared];
                st->o_a = [g_ssm_dev newBufferWithBytes:a_g
                                                 length:(size_t)H * 4u
                                                options:MTLResourceStorageModeShared];
                st->o_b = [g_ssm_dev newBufferWithBytes:b_g
                                                 length:bc_n * eb
                                                options:MTLResourceStorageModeShared];
                st->o_c = [g_ssm_dev newBufferWithBytes:c_g
                                                 length:bc_n * eb
                                                options:MTLResourceStorageModeShared];
                st->o_d = [g_ssm_dev newBufferWithBytes:d_g
                                                 length:(size_t)H * 4u
                                                options:MTLResourceStorageModeShared];
                st->o_z = [g_ssm_dev newBufferWithBytes:z_g
                                                 length:xy_n * eb
                                                options:MTLResourceStorageModeShared];
                st->o_y = [g_ssm_dev newBufferWithLength:xy_n * eb
                                                 options:MTLResourceStorageModeShared];
                if (kind == SSM_VS_GPU_STEP_F16) {
                    st->o_st =
                        [g_ssm_dev newBufferWithBytes:si_g
                                               length:st_n * 4u
                                              options:MTLResourceStorageModeShared];
                    st->o_so = st->o_st;
                } else {
                    st->o_so =
                        [g_ssm_dev newBufferWithLength:st_n * 4u
                                               options:MTLResourceStorageModeShared];
                }

                st->b_x = [g_ssm_dev newBufferWithBytes:x_g
                                                 length:xy_n * eb
                                                options:MTLResourceStorageModeShared];
                st->b_dt = [g_ssm_dev newBufferWithBytes:dt_g
                                                  length:dt_n * 4u
                                                 options:MTLResourceStorageModeShared];
                st->b_a = [g_ssm_dev newBufferWithBytes:a_g
                                                 length:(size_t)H * 4u
                                                options:MTLResourceStorageModeShared];
                st->b_b = [g_ssm_dev newBufferWithBytes:b_g
                                                 length:bc_n * eb
                                                options:MTLResourceStorageModeShared];
                st->b_c = [g_ssm_dev newBufferWithBytes:c_g
                                                 length:bc_n * eb
                                                options:MTLResourceStorageModeShared];
                st->b_d = [g_ssm_dev newBufferWithBytes:d_g
                                                 length:(size_t)H * 4u
                                                options:MTLResourceStorageModeShared];
                st->b_z = [g_ssm_dev newBufferWithBytes:z_g
                                                 length:xy_n * eb
                                                options:MTLResourceStorageModeShared];
                st->b_y = [g_ssm_dev newBufferWithLength:xy_n * eb
                                                 options:MTLResourceStorageModeShared];
                st->b_so = [g_ssm_dev newBufferWithLength:st_n * 4u
                                                  options:MTLResourceStorageModeShared];

                if (kind == SSM_VS_GPU_STEP_F16) {
                    st->b_si =
                        [g_ssm_dev newBufferWithBytes:si_g
                                               length:st_n * 4u
                                              options:MTLResourceStorageModeShared];
                    build_mpsg_step(&st->mpsg_a, &st->ssd_desc, st->b_x,
                                    st->b_dt, st->b_a, st->b_b, st->b_c,
                                    st->b_d, st->b_z, st->b_si, st->b_y,
                                    st->b_so);
                    add_mpsg_bundle_cands(st, &st->mpsg_a, SSM_CAND_MPSG_A_L1,
                                          "mpsg.L1", "mpsg.L0", "mpsg.exL1",
                                          "mpsg.exL0");
                } else {
                    uint32_t q0 = (L >= 64u) ? 64u : L;
                    build_mpsg_ssd(&st->mpsg_a, &st->ssd_desc, q0, x_g, dt_g,
                                   st->b_a, b_g, c_g, st->b_d, z_g, st->b_x,
                                   st->b_dt, st->b_b, st->b_c, st->b_z, st->b_y,
                                   st->b_so);
                    add_mpsg_bundle_cands(st, &st->mpsg_a, SSM_CAND_MPSG_A_L1,
                                          "g64.L1", "g64.L0", "g64.e1",
                                          "g64.e0");
                    if (L >= 128u) {
                        build_mpsg_ssd(&st->mpsg_b, &st->ssd_desc, 128u, x_g,
                                       dt_g, st->b_a, b_g, c_g, st->b_d, z_g,
                                       st->b_x, st->b_dt, st->b_b, st->b_c,
                                       st->b_z, st->b_y, st->b_so);
                        add_mpsg_bundle_cands(st, &st->mpsg_b,
                                              SSM_CAND_MPSG_B_L1, "g128.L1",
                                              "g128.L0", "g128.e1", "g128.e0");
                    }
                }
            }

            free(x_g); free(z_g); free(b_g); free(c_g);
            free(dt_g); free(a_g); free(d_g); free(si_g);

            if (kind == SSM_VS_GPU_STEP_F16) {
                pair->bytes = (double)(st_n * 8u + xy_n * eb * 3u +
                                       bc_n * eb * 2u + dt_n * 4u +
                                       (size_t)H * 8u);
                pair->flops =
                    (double)st_n * 5.0 + (double)xy_n * 6.0;
            } else {
                uint32_t qref = (L >= 128u) ? 128u : ((L >= 64u) ? 64u : L);
                pair->bytes = (double)(xy_n * eb * 3u + bc_n * eb * 2u +
                                       dt_n * 4u + st_n * 4u + (size_t)H * 8u);
                pair->flops =
                    4.0 * (double)B * L * H * P * N +
                    2.0 * (double)B * L * H * qref * P +
                    2.0 * (double)B * L * G * qref * N;
            }
        }

        // Verify & trial EVERY Apple candidate (disqualify any failing -> inf)
        int best_ci = 0;
        int best_gpu_ci = -1;
        double best_shown = INFINITY;
        double best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';

        void *base_y_ptr = st->is_gpu_case ? st->b_y.contents : st->cpu_y_b;
        void *base_s_ptr = st->is_gpu_case ? st->b_so.contents : st->cpu_so_b;
        const size_t y_bytes = ref.y_n * (y_dt == BM_SSM_F16 ? 2u : 4u);
        const size_t s_bytes = ref.s_n * (s_dt == BM_SSM_F16 ? 2u : 4u);

        for (int ci = 0; ci < st->cand_count; ci++) {
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            memset(base_y_ptr, 0, y_bytes);
            memset(base_s_ptr, 0, s_bytes);
            if (step_state_init != NULL) {
                memcpy(st->b_si.contents, step_state_init, step_state_bytes);
            }
            uint64_t vt0 = bm_cpu_now_ns();
            bm_status rs = run_base_once(st, ci, 0);
            double first_ns = (double)(bm_cpu_now_ns() - vt0);
            if (rs == BM_OK) {
                verify_outputs(&ref, base_y_ptr, y_dt, base_s_ptr, s_dt, &cpass,
                               ctxt, sizeof ctxt);
            }
            double ns = INFINITY;
            if (rs == BM_OK && cpass) {
                rs = trial_base_cand(st, ci, 0, first_ns, &ns);
                if (rs != BM_OK) {
                    free(step_state_init);
                    free_ref_data(&ref);
                    ssm_vs_release(st);
                    snprintf(message, message_size, "%s: %s trial failed",
                             request->name, st->cand_names[ci]);
                    return rs;
                }
            }
            double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            char entry[48];
            int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                ci == 0 ? "" : " ", st->cand_names[ci], ns);
            if (elen > 0 && used + (size_t)elen < sizeof pair->trials) {
                memcpy(pair->trials + used, entry, (size_t)elen + 1u);
                used += (size_t)elen;
                if (sh < best_shown) {
                    best_shown = sh;
                    best_ci = ci;
                }
                if (is_gpu_cand(st->cands[ci]) && sh < best_gpu_shown) {
                    best_gpu_shown = sh;
                    best_gpu_ci = ci;
                }
            }
        }

        // Symmetric MTLSharedEvent .ev trial on the winning Apple GPU candidate
        st->base_idx = best_ci;
        st->base_use_event = 0;
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            double ev_ns = INFINITY;
            bm_status es = trial_base_cand(st, best_gpu_ci, 1, best_gpu_shown,
                                           &ev_ns);
            if (es != BM_OK) {
                free(step_state_init);
                free_ref_data(&ref);
                ssm_vs_release(st);
                snprintf(message, message_size, "%s: %s.ev trial failed",
                         request->name, st->cand_names[best_gpu_ci]);
                return es;
            }
            char entry[48];
            int elen = snprintf(entry, sizeof entry, " %s.ev=%.4g",
                                st->cand_names[best_gpu_ci], ev_ns);
            if (elen > 0 && used + (size_t)elen < sizeof pair->trials) {
                memcpy(pair->trials + used, entry, (size_t)elen + 1u);
                used += (size_t)elen;
                double ev_sh = shown_4g(ev_ns);
                if (ev_sh < best_shown) {
                    best_shown = ev_sh;
                    st->base_idx = best_gpu_ci;
                    st->base_use_event = 1;
                }
            }
        }

        // Final verified run of winning Apple base candidate
        memset(base_y_ptr, 0, y_bytes);
        memset(base_s_ptr, 0, s_bytes);
        if (step_state_init != NULL) {
            memcpy(st->b_si.contents, step_state_init, step_state_bytes);
        }
        bm_status bs = run_base_once(st, st->base_idx, st->base_use_event);
        if (bs != BM_OK) {
            free(step_state_init);
            free_ref_data(&ref);
            ssm_vs_release(st);
            return bs;
        }
        verify_outputs(&ref, base_y_ptr, y_dt, base_s_ptr, s_dt,
                       &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                       sizeof pair->check[VS_BASE]);

        // Calibrate / trial ours, then run final verified check on fresh state
        void *ours_y_ptr = st->is_gpu_case ? st->o_y.contents : st->cpu_y_o;
        void *ours_s_ptr = st->is_gpu_case ? st->o_so.contents : st->cpu_so_o;

        if (!st->is_gpu_case) {
            st->ours_use_event = 0;
        } else if (st->is_hetero) {
            st->ours_use_event = 0;
            for (int w = 0; w < 3; w++) {
                bm_status ws = run_ours_once(st, 0);
                if (ws != BM_OK) {
                    free(step_state_init);
                    free_ref_data(&ref);
                    ssm_vs_release(st);
                    return ws;
                }
            }
        } else {
            double w_wait = INFINITY, w_ev = INFINITY;
            bm_status ts0 = trial_ours_gpu(st, 0, &w_wait);
            if (ts0 == BM_OK) {
                ts0 = trial_ours_gpu(st, 1, &w_ev);
            }
            if (ts0 != BM_OK) {
                free(step_state_init);
                free_ref_data(&ref);
                ssm_vs_release(st);
                return ts0;
            }
            st->ours_use_event = (w_ev <= w_wait) ? 1 : 0;
        }

        memset(ours_y_ptr, 0, y_bytes);
        if (step_state_init != NULL) {
            memcpy(st->o_st.contents, step_state_init, step_state_bytes);
        } else {
            memset(ours_s_ptr, 0, s_bytes);
        }
        bm_status os = run_ours_once(st, st->ours_use_event);
        if (os != BM_OK) {
            free(step_state_init);
            free_ref_data(&ref);
            ssm_vs_release(st);
            return os;
        }
        verify_outputs(&ref, ours_y_ptr, y_dt, ours_s_ptr, s_dt,
                       &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                       sizeof pair->check[VS_OURS]);

        // --corrupt ours / --corrupt base fault-injection gate
        if (request->corrupt == VS_OURS) {
            if (y_dt == BM_SSM_F16) {
                ((uint16_t *)ours_y_ptr)[0] = 0x7E00u; // FP16 NaN
            } else {
                ((float *)ours_y_ptr)[0] = NAN;
            }
            verify_outputs(&ref, ours_y_ptr, y_dt, ours_s_ptr, s_dt,
                           &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                           sizeof pair->check[VS_OURS]);
        } else if (request->corrupt == VS_BASE) {
            if (y_dt == BM_SSM_F16) {
                ((uint16_t *)base_y_ptr)[0] = 0x7E00u; // FP16 NaN
            } else {
                ((float *)base_y_ptr)[0] = NAN;
            }
            verify_outputs(&ref, base_y_ptr, y_dt, base_s_ptr, s_dt,
                           &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                           sizeof pair->check[VS_BASE]);
        }

        // Release unused Apple candidate graph/scratch to keep memory lean
        ssm_cand_kind bk = st->cands[st->base_idx];
        if (bk < SSM_CAND_MPSG_A_L1 || bk > SSM_CAND_MPSG_A_EX_L0) {
            release_bundle(&st->mpsg_a);
        }
        if (bk < SSM_CAND_MPSG_B_L1 || bk > SSM_CAND_MPSG_B_EX_L0) {
            release_bundle(&st->mpsg_b);
        }
        if (bk != SSM_CAND_CBLAS_Q64) {
            free(st->cblas_cb64); st->cblas_cb64 = NULL;
            free(st->cblas_bp64); st->cblas_bp64 = NULL;
            free(st->cblas_cp64); st->cblas_cp64 = NULL;
        }
        if (bk != SSM_CAND_CBLAS_Q128) {
            free(st->cblas_cb128); st->cblas_cb128 = NULL;
            free(st->cblas_bp128); st->cblas_bp128 = NULL;
            free(st->cblas_cp128); st->cblas_cp128 = NULL;
        }
    }

    free(step_state_init);
    free_ref_data(&ref);

    pair->state = st;
    pair->sample = ssm_vs_sample;
    pair->release = ssm_vs_release;
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             st->cand_names[st->base_idx], st->base_use_event ? ".ev" : "");
    return BM_OK;
}
