// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/eda.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define EVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define EVS_PARTS 10u
#define EVS_TRIAL_SAMPLES 3
#define EVS_TRIAL_WARM_NS 8000000ull
#define EVS_SPIN_TIMEOUT_NS 60000000000ull
#define EVS_SETTLE_CALLS 10
#define EVS_PI 3.14159265358979323846264338327950288
#define EVS_TWO_PI 6.28318530717958647692528676655900577
#define EVS_ROUTE_BASE_COST 16u
#define EVS_ROUTE_MAX_COST 1000000u
#define EVS_ROUTE_PHASES 8u
#define EVS_HPWL_KMAX 8u
#define EVS_STA_LEVELS 16u

typedef enum evs_case {
    EVS_HPWL = 0,
    EVS_DENSITY = 1,
    EVS_PLACE = 2,
    EVS_LEGALIZE = 3,
    EVS_STA = 4,
    EVS_ROUTE = 5,
} evs_case;

typedef enum evs_cand {
    EC_GCD10 = 0,
    EC_VFORCE_GCD10 = 1,
    EC_VDSP_GCD10 = 2,
    EC_VDSP_VFORCE_GCD10 = 3,
    EC_MPSG_EX_L1 = 4,
    EC_MPSG_EX_L1_EV = 5,
    EC_MPSG_EX_L0 = 6,
    EC_MPSG_EX_L0_EV = 7,
    EC_MPSG_L1 = 8,
    EC_MPSG_L1_EV = 9,
    EC_MPSG_L0 = 10,
    EC_MPSG_L0_EV = 11,
} evs_cand;

static const char *evs_cand_name(evs_cand c)
{
    switch (c) {
    case EC_GCD10: return "gcd10";
    case EC_VFORCE_GCD10: return "vf+gcd10";
    case EC_VDSP_GCD10: return "vdsp+gcd10";
    case EC_VDSP_VFORCE_GCD10: return "vd+vf+gcd10";
    case EC_MPSG_EX_L1: return "mg.ex1";
    case EC_MPSG_EX_L1_EV: return "mg.ex1.ev";
    case EC_MPSG_EX_L0: return "mg.ex0";
    case EC_MPSG_EX_L0_EV: return "mg.ex0.ev";
    case EC_MPSG_L1: return "mg.l1";
    case EC_MPSG_L1_EV: return "mg.l1.ev";
    case EC_MPSG_L0: return "mg.l0";
    case EC_MPSG_L0_EV: return "mg.l0.ev";
    }
    return "unknown";
}

static id<MTLDevice> g_evs_dev;
static id<MTLCommandQueue> g_evs_queue;
static id<MTLSharedEvent> g_evs_ev;
static uint64_t g_evs_sig;

static bm_status open_evs_metal(char *message, size_t message_size)
{
    if (g_evs_dev != nil) return BM_OK;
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
    g_evs_dev = dev;
    g_evs_queue = q;
    g_evs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_evs_sh(uint64_t bytes)
{
    return [g_evs_dev newBufferWithLength:(NSUInteger)(bytes > 0u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_evs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_evs_sig;
        [cb encodeSignalEvent:g_evs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_evs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > EVS_SPIN_TIMEOUT_NS) {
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

static int evs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double evs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), evs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double evs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void add_trial_str(char *dst, size_t sz, const char *name, double ns,
                          int ok)
{
    const size_t cur = strlen(dst);
    if (cur + 1u >= sz) return;
    snprintf(dst + cur, sz - cur, "%s%s=%.4g", cur > 0u ? " " : "", name,
             (ok && isfinite(ns)) ? ns : INFINITY);
}

static uint64_t evs_rng(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ull;
}

static double evs_u01(uint64_t *s)
{
    return (double)(evs_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

static uint32_t evs_rrng(uint64_t *s, uint32_t hi)
{
    return (uint32_t)(evs_rng(s) % (uint64_t)hi);
}

static inline uint32_t evs_log2_u32(uint32_t n)
{
    uint32_t l = 0u;
    while (n > 1u) {
        n >>= 1u;
        l++;
    }
    return l;
}

static inline int evs_is_pow2(uint32_t n) { return n > 0u && (n & (n - 1u)) == 0u; }

// ---------------------------------------------------------------------------
// Baseline 1D FFT/DCT/IDCT/DST-I (Accelerate vDSP_fft_zip + Fallback)
// ---------------------------------------------------------------------------

typedef struct evs_fft_tbl {
    uint32_t n;
    uint32_t log2n;
    FFTSetup vdsp_setup;
    float *dct_c;
    float *dct_s;
    float *h_c;
    float *h_s;
} evs_fft_tbl;

static int evs_fft_tbl_init(evs_fft_tbl *t, uint32_t n)
{
    memset(t, 0, sizeof *t);
    t->n = n;
    t->log2n = evs_log2_u32(n);
    t->vdsp_setup = vDSP_create_fftsetup(t->log2n, kFFTRadix2);
    t->dct_c = (float *)malloc(n * sizeof(float));
    t->dct_s = (float *)malloc(n * sizeof(float));
    t->h_c = (float *)malloc(n * sizeof(float));
    t->h_s = (float *)malloc(n * sizeof(float));
    if (!t->vdsp_setup || !t->dct_c || !t->dct_s || !t->h_c || !t->h_s) {
        if (t->vdsp_setup) vDSP_destroy_fftsetup(t->vdsp_setup);
        free(t->dct_c); free(t->dct_s); free(t->h_c); free(t->h_s);
        memset(t, 0, sizeof *t);
        return 0;
    }
    for (uint32_t k = 0u; k < n; k++) {
        const double a = EVS_PI * (double)k / (2.0 * (double)n);
        t->dct_c[k] = (float)cos(a);
        t->dct_s[k] = (float)sin(a);
        t->h_c[k] = t->dct_c[k];
        t->h_s[k] = t->dct_s[k];
    }
    return 1;
}

static void evs_fft_tbl_free(evs_fft_tbl *t)
{
    if (t->vdsp_setup) vDSP_destroy_fftsetup(t->vdsp_setup);
    free(t->dct_c); free(t->dct_s); free(t->h_c); free(t->h_s);
    memset(t, 0, sizeof *t);
}

static void base_vdsp_dct2(const evs_fft_tbl *t, const float *in, float *out,
                           float *re, float *im)
{
    const uint32_t n = t->n, h = n >> 1u;
    for (uint32_t i = 0u; i < h; i++) {
        re[i] = in[2u * i];
        re[n - 1u - i] = in[2u * i + 1u];
        im[i] = 0.0f;
        im[n - 1u - i] = 0.0f;
    }
    DSPSplitComplex sc = {re, im};
    vDSP_fft_zip(t->vdsp_setup, &sc, 1, t->log2n, kFFTDirection_Forward);
    for (uint32_t k = 0u; k < n; k++) {
        out[k] = fmaf(re[k], t->dct_c[k], im[k] * t->dct_s[k]);
    }
}

static void base_vdsp_idct2(const evs_fft_tbl *t, const float *in, float *out,
                            float *re, float *im)
{
    const uint32_t n = t->n, h = n >> 1u;
    re[0] = in[0];
    im[0] = 0.0f;
    for (uint32_t k = 1u; k < n; k++) {
        const float a = in[k], b = -in[n - k];
        const float c = t->dct_c[k], s = t->dct_s[k];
        re[k] = fmaf(a, c, -(b * s));
        im[k] = fmaf(a, s, b * c);
    }
    DSPSplitComplex sc = {re, im};
    vDSP_fft_zip(t->vdsp_setup, &sc, 1, t->log2n, kFFTDirection_Inverse);
    const float inv_n = 1.0f / (float)n;
    for (uint32_t i = 0u; i < h; i++) {
        out[2u * i] = re[i] * inv_n;
        out[2u * i + 1u] = re[n - 1u - i] * inv_n;
    }
}

static void base_vdsp_dst1(const evs_fft_tbl *t, const float *g, float *out,
                           float *re, float *im)
{
    const uint32_t n = t->n, h = n >> 1u;
    re[0] = 0.0f;
    im[0] = 0.0f;
    for (uint32_t k = 1u; k < n; k++) {
        const uint32_t nk = n - k;
        const float ck = t->h_c[k], sk = t->h_s[k];
        const float cnk = t->h_c[nk], snk = t->h_s[nk];
        const float ak = g[k] * ck, bk = g[k] * sk;
        const float ank = g[nk] * cnk, bnk = g[nk] * snk;
        const float zr = bk + ak, zi = ank - bnk;
        re[k] = fmaf(zr, ck, -(zi * sk));
        im[k] = fmaf(zr, sk, zi * ck);
    }
    DSPSplitComplex sc = {re, im};
    vDSP_fft_zip(t->vdsp_setup, &sc, 1, t->log2n, kFFTDirection_Inverse);
    const float inv_n = 1.0f / (float)n;
    for (uint32_t i = 0u; i < h; i++) {
        out[2u * i] = (re[i] + im[i]) * inv_n;
        out[2u * i + 1u] = (re[n - 1u - i] - im[n - 1u - i]) * inv_n;
    }
    out[n - 1u] = 0.0f;
}

static inline uint32_t base_hat_1d(float x_lo, float x_hi, float b, uint32_t m,
                                   uint32_t *u0_out, float *wx, float *qx)
{
    float tL = x_lo / b, tR = x_hi / b;
    if (tL < 0.0f) tL = 0.0f;
    if (tR > (float)m) tR = (float)m;
    if (tR <= tL) {
        *u0_out = 0u;
        return 0u;
    }
    int j0 = (int)floorf(tL - 0.5f);
    int j1 = (int)floorf(tR - 0.5f);
    if (j0 < 0) j0 = 0;
    if (j1 > (int)m - 2) j1 = (int)m - 2;
    const uint32_t u_min = (tL < 0.5f) ? 0u : (uint32_t)j0;
    uint32_t u_max = (tR > (float)m - 0.5f) ? (m - 1u) : (uint32_t)(j1 + 1);
    if (u_max >= m) u_max = m - 1u;
    const uint32_t cnt = u_max - u_min + 1u;
    *u0_out = u_min;
    for (uint32_t k = 0u; k < cnt; k++) {
        wx[k] = 0.0f;
        if (qx) qx[k] = 0.0f;
    }
    if (tL < 0.5f) {
        const float hi = tR < 0.5f ? tR : 0.5f;
        if (hi > tL) wx[0] += (hi - tL) * b;
    }
    for (int j = j0; j <= j1; j++) {
        const float f0 = (float)j + 0.5f, f1 = f0 + 1.0f;
        const float a = (tL > f0 ? tL : f0) - f0;
        const float bb = (tR < f1 ? tR : f1) - f0;
        if (bb > a) {
            const float d = bb - a, mid = 0.5f * (a + bb);
            const uint32_t idx = (uint32_t)j - u_min;
            wx[idx] += d * (1.0f - mid) * b;
            if (qx) qx[idx] += d * b;
            if (idx + 1u < cnt) wx[idx + 1u] += d * mid * b;
        }
    }
    const float rw = (float)m - 0.5f;
    if (tR > rw) {
        const float lo = tL > rw ? tL : rw;
        if (tR > lo) wx[m - 1u - u_min] += (tR - lo) * b;
    }
    return cnt;
}

// ---------------------------------------------------------------------------
// Benchmark State
// ---------------------------------------------------------------------------

typedef struct eda_vs_state {
    evs_case kind;
    evs_cand base_cand;
    bm_gpu_eda *ours_ctx;
    dispatch_queue_t q_gcd;

    // Descriptors
    bm_eda_hpwl_desc d_hpwl;
    bm_eda_density_desc d_dens;
    bm_eda_place_desc d_place;
    bm_eda_legalize_desc d_leg;
    bm_eda_sta_desc d_sta;
    bm_eda_route_desc d_route;

    // Ours Metal buffers
    id<MTLBuffer> m_np, m_pc, m_ox, m_oy, m_nw, m_cx, m_cy, m_cw, m_ch;
    id<MTLBuffer> m_gx, m_gy, m_tot;
    id<MTLBuffer> m_rho, m_phi, m_ex, m_ey, m_fx, m_fy;
    id<MTLBuffer> m_xo, m_yo, m_met;
    id<MTLBuffer> m_rp, m_rb, m_xi, m_cwt;
    id<MTLBuffer> m_lp, m_lpin, m_ip, m_is, m_op, m_od, m_oe, m_arcs, m_crns, m_slew;
    id<MTLBuffer> m_al, m_ae, m_rl, m_re, m_ss, m_sh, m_cm;
    id<MTLBuffer> m_rnets, m_hc, m_vc, m_hu, m_vu, m_rpaths;

    // Base independent CPU arrays & zero-malloc workspaces
    uint32_t *b_np, *b_pc;
    float *b_ox, *b_oy, *b_nw, *b_cx, *b_cy, *b_cw, *b_ch;
    float *b_gx, *b_gy, *b_tot;
    float *b_grad_slab; // EVS_PARTS * 2 * n_cells
    float *b_vf_arg, *b_vf_out; // EVS_PARTS * 4 * 256 for vForce chunks
    float *b_rho, *b_phi, *b_ex, *b_ey, *b_fx, *b_fy;
    float *b_rho_slab, *b_ta, *b_tb;
    float *b_ux, *b_uy, *b_pux, *b_puy, *b_pgx, *b_pgy;
    float *b_xo, *b_yo, *b_met;
    evs_fft_tbl fft_x, fft_y;

    uint32_t *b_rp;
    float *b_rb, *b_xi, *b_cwt;
    void *b_leg_cl; // preallocated Abacus cluster stack [n_cells]

    uint32_t *b_lp, *b_lpin, *b_ip, *b_is, *b_op, *b_od, *b_oe;
    bm_eda_sta_arc *b_arcs;
    bm_eda_sta_corner *b_crns;
    float *b_slew;
    float *b_al, *b_ae, *b_rl, *b_re, *b_ss, *b_sh, *b_cm;

    bm_eda_route_net *b_rnets;
    uint32_t *b_hc, *b_vc, *b_hu, *b_vu, *b_hh, *b_vh, *b_hp, *b_vp, *b_rtot;
    uint8_t *b_rmark;
    bm_eda_route_path *b_rpaths;

    // MPSGraph state (for HPWL, Density 2D spectral solve, STA)
    MPSGraphDevice *mg_dev;
    MPSGraph *mg_l1, *mg_l0;
    MPSGraphExecutable *mg_ex_l1, *mg_ex_l0;
    NSArray<MPSGraphTensor *> *mg_ins_l1, *mg_ins_l0, *mg_outs_l1, *mg_outs_l0;
    NSArray<MPSGraphTensorData *> *mg_td_ins, *mg_td_outs;
    NSArray<MPSGraphTensorData *> *mg_ex_ins_l1, *mg_ex_outs_l1;
    NSArray<MPSGraphTensorData *> *mg_ex_ins_l0, *mg_ex_outs_l0;
    // Shared buffers for MPSGraph zero-copy I/O
    id<MTLBuffer> mg_b0, mg_b1, mg_b2, mg_b3, mg_b4, mg_b5, mg_b6, mg_b7;
    id<MTLBuffer> mg_o0, mg_o1, mg_o2, mg_o3;
    id<MTLBuffer> mg_sta_fwd_src, mg_sta_bwd_dst, mg_sta_dmax, mg_sta_dmin;
} eda_vs_state;

static void eda_vs_release(void *ptr)
{
    eda_vs_state *st = (eda_vs_state *)ptr;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->ours_ctx) bm_gpu_eda_free(st->ours_ctx);
        evs_fft_tbl_free(&st->fft_x);
        evs_fft_tbl_free(&st->fft_y);
        free(st->b_np); free(st->b_pc); free(st->b_ox); free(st->b_oy);
        free(st->b_nw); free(st->b_cx); free(st->b_cy); free(st->b_cw);
        free(st->b_ch); free(st->b_gx); free(st->b_gy); free(st->b_tot);
        free(st->b_grad_slab); free(st->b_vf_arg); free(st->b_vf_out);
        free(st->b_rho); free(st->b_phi); free(st->b_ex); free(st->b_ey);
        free(st->b_fx); free(st->b_fy); free(st->b_rho_slab);
        free(st->b_ta); free(st->b_tb);
        free(st->b_ux); free(st->b_uy); free(st->b_pux); free(st->b_puy);
        free(st->b_pgx); free(st->b_pgy); free(st->b_xo); free(st->b_yo);
        free(st->b_met);
        free(st->b_rp); free(st->b_rb); free(st->b_xi); free(st->b_cwt);
        free(st->b_leg_cl);
        free(st->b_lp); free(st->b_lpin); free(st->b_ip); free(st->b_is);
        free(st->b_op); free(st->b_od); free(st->b_oe); free(st->b_arcs);
        free(st->b_crns); free(st->b_slew);
        free(st->b_al); free(st->b_ae); free(st->b_rl); free(st->b_re);
        free(st->b_ss); free(st->b_sh); free(st->b_cm);
        free(st->b_rnets); free(st->b_hc); free(st->b_vc); free(st->b_hu);
        free(st->b_vu); free(st->b_hh); free(st->b_vh); free(st->b_hp);
        free(st->b_vp); free(st->b_rtot); free(st->b_rmark); free(st->b_rpaths);

        // Release ARC objects before free(st)
        st->q_gcd = nil;
        st->m_np = nil; st->m_pc = nil; st->m_ox = nil; st->m_oy = nil;
        st->m_nw = nil; st->m_cx = nil; st->m_cy = nil; st->m_cw = nil;
        st->m_ch = nil; st->m_gx = nil; st->m_gy = nil; st->m_tot = nil;
        st->m_rho = nil; st->m_phi = nil; st->m_ex = nil; st->m_ey = nil;
        st->m_fx = nil; st->m_fy = nil; st->m_xo = nil; st->m_yo = nil;
        st->m_met = nil; st->m_rp = nil; st->m_rb = nil; st->m_xi = nil;
        st->m_cwt = nil; st->m_lp = nil; st->m_lpin = nil; st->m_ip = nil;
        st->m_is = nil; st->m_op = nil; st->m_od = nil; st->m_oe = nil;
        st->m_arcs = nil; st->m_crns = nil; st->m_slew = nil;
        st->m_al = nil; st->m_ae = nil; st->m_rl = nil; st->m_re = nil;
        st->m_ss = nil; st->m_sh = nil; st->m_cm = nil;
        st->m_rnets = nil; st->m_hc = nil; st->m_vc = nil; st->m_hu = nil;
        st->m_vu = nil; st->m_rpaths = nil;
        st->mg_dev = nil; st->mg_l1 = nil; st->mg_l0 = nil;
        st->mg_ex_l1 = nil; st->mg_ex_l0 = nil;
        st->mg_ins_l1 = nil; st->mg_ins_l0 = nil;
        st->mg_outs_l1 = nil; st->mg_outs_l0 = nil;
        st->mg_td_ins = nil; st->mg_td_outs = nil;
        st->mg_ex_ins_l1 = nil; st->mg_ex_outs_l1 = nil;
        st->mg_ex_ins_l0 = nil; st->mg_ex_outs_l0 = nil;
        st->mg_b0 = nil; st->mg_b1 = nil; st->mg_b2 = nil; st->mg_b3 = nil;
        st->mg_b4 = nil; st->mg_b5 = nil; st->mg_b6 = nil; st->mg_b7 = nil;
        st->mg_o0 = nil; st->mg_o1 = nil; st->mg_o2 = nil; st->mg_o3 = nil;
        st->mg_sta_fwd_src = nil; st->mg_sta_bwd_dst = nil;
        st->mg_sta_dmax = nil; st->mg_sta_dmin = nil;
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Zero-Malloc GCD / Accelerate Baselines (Cases 1..6)
// ---------------------------------------------------------------------------

static void base_hpwl_run_gcd(eda_vs_state *st, const float *cx, const float *cy,
                              float *gx_out, float *gy_out, float *tot_out,
                              int use_vforce)
{
    const uint32_t nc = st->d_hpwl.n_cells, nn = st->d_hpwl.n_nets;
    const float gam = st->d_hpwl.gamma;
    const uint32_t *np = st->b_np, *pc = st->b_pc;
    const float *ox = st->b_ox, *oy = st->b_oy, *nw = st->b_nw;
    float *slab = st->b_grad_slab;
    memset(gx_out, 0, (size_t)nc * sizeof(float));
    memset(gy_out, 0, (size_t)nc * sizeof(float));
    memset(slab, 0, (size_t)(EVS_PARTS - 1u) * 2u * nc * sizeof(float));
    double part_h[EVS_PARTS], part_s[EVS_PARTS];
    memset(part_h, 0, sizeof part_h);
    memset(part_s, 0, sizeof part_s);
    double *ph_p = part_h, *ps_p = part_s;

    dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
        const uint32_t lo = (uint32_t)(((uint64_t)nn * t) / EVS_PARTS);
        const uint32_t hi = (uint32_t)(((uint64_t)nn * (t + 1u)) / EVS_PARTS);
        float *gx = (t == 0u) ? gx_out : (slab + (t - 1u) * 2u * nc);
        float *gy = (t == 0u) ? gy_out : (gx + nc);
        float *varg = st->b_vf_arg + t * 1024u;
        float *vout = st->b_vf_out + t * 1024u;
        double lh = 0.0, ls = 0.0;
        for (uint32_t e = lo; e < hi; e++) {
            const uint32_t p0 = np[e], p1 = np[e + 1u];
            const uint32_t deg = p1 - p0;
            const float we = nw[e];
            if (deg <= 1u || we == 0.0f) continue;
            float xmn = FLT_MAX, xmx = -FLT_MAX, ymn = FLT_MAX, ymx = -FLT_MAX;
            float px[EVS_HPWL_KMAX], py[EVS_HPWL_KMAX];
            for (uint32_t k = 0u; k < deg; k++) {
                const uint32_t p = p0 + k, c = pc[p];
                px[k] = cx[c] + ox[p];
                py[k] = cy[c] + oy[p];
                if (px[k] < xmn) xmn = px[k];
                if (px[k] > xmx) xmx = px[k];
                if (py[k] < ymn) ymn = py[k];
                if (py[k] > ymx) ymx = py[k];
            }
            const float hx = xmx - xmn, hy = ymx - ymn;
            float epx[EVS_HPWL_KMAX], emx[EVS_HPWL_KMAX];
            float epy[EVS_HPWL_KMAX], emy[EVS_HPWL_KMAX];
            if (use_vforce) {
                int cnt = (int)(deg * 4u);
                for (uint32_t k = 0u; k < deg; k++) {
                    varg[k] = (px[k] - xmx) / gam;
                    varg[deg + k] = (xmn - px[k]) / gam;
                    varg[2u * deg + k] = (py[k] - ymx) / gam;
                    varg[3u * deg + k] = (ymn - py[k]) / gam;
                }
                vvexpf(vout, varg, &cnt);
                for (uint32_t k = 0u; k < deg; k++) {
                    epx[k] = vout[k];
                    emx[k] = vout[deg + k];
                    epy[k] = vout[2u * deg + k];
                    emy[k] = vout[3u * deg + k];
                }
            } else {
                for (uint32_t k = 0u; k < deg; k++) {
                    const float axp = (px[k] - xmx) / gam;
                    const float axm = (xmn - px[k]) / gam;
                    const float ayp = (py[k] - ymx) / gam;
                    const float aym = (ymn - py[k]) / gam;
                    epx[k] = axp > -88.0f ? expf(axp) : 0.0f;
                    emx[k] = axm > -88.0f ? expf(axm) : 0.0f;
                    epy[k] = ayp > -88.0f ? expf(ayp) : 0.0f;
                    emy[k] = aym > -88.0f ? expf(aym) : 0.0f;
                }
            }
            double sxp = 0.0, sxm = 0.0, nxp = 0.0, nxm = 0.0;
            double syp = 0.0, sym = 0.0, nyp = 0.0, nym = 0.0;
            for (uint32_t k = 0u; k < deg; k++) {
                sxp += epx[k]; sxm += emx[k]; syp += epy[k]; sym += emy[k];
                nxp += (double)(px[k] - xmx) * epx[k];
                nxm += (double)(px[k] - xmn) * emx[k];
                nyp += (double)(py[k] - ymx) * epy[k];
                nym += (double)(py[k] - ymn) * emy[k];
            }
            const double muxp = nxp / sxp, muxm = nxm / sxm;
            const double muyp = nyp / syp, muym = nym / sym;
            lh += (double)we * ((double)hx + (double)hy);
            ls += (double)we * (((double)hx + muxp - muxm) +
                                ((double)hy + muyp - muym));
            for (uint32_t k = 0u; k < deg; k++) {
                const uint32_t c = pc[p0 + k];
                const double dgx =
                    (epx[k] / sxp) * (1.0 + ((px[k] - xmx) - muxp) / gam) -
                    (emx[k] / sxm) * (1.0 - ((px[k] - xmn) - muxm) / gam);
                const double dgy =
                    (epy[k] / syp) * (1.0 + ((py[k] - ymx) - muyp) / gam) -
                    (emy[k] / sym) * (1.0 - ((py[k] - ymn) - muym) / gam);
                gx[c] += (float)(we * dgx);
                gy[c] += (float)(we * dgy);
            }
        }
        ph_p[t] = lh;
        ps_p[t] = ls;
    });
    dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
        const uint32_t lo = (uint32_t)(((uint64_t)nc * t) / EVS_PARTS);
        const uint32_t hi = (uint32_t)(((uint64_t)nc * (t + 1u)) / EVS_PARTS);
        for (uint32_t s = 1u; s < EVS_PARTS; s++) {
            const float *sx = slab + (size_t)(s - 1u) * 2u * nc;
            const float *sy = sx + nc;
            for (uint32_t i = lo; i < hi; i++) {
                gx_out[i] += sx[i];
                gy_out[i] += sy[i];
            }
        }
    });
    double th = 0.0, ts = 0.0;
    for (uint32_t t = 0u; t < EVS_PARTS; t++) {
        th += part_h[t];
        ts += part_s[t];
    }
    tot_out[0] = (float)th;
    tot_out[1] = (float)ts;
}

static void base_density_deposit_gcd(eda_vs_state *st, const float *cx,
                                     const float *cy, const float *cw,
                                     const float *ch, float *rho)
{
    const uint32_t nc = st->d_dens.n_cells;
    const uint32_t mx = st->d_dens.mx, my = st->d_dens.my, nb = mx * my;
    const float bx = st->d_dens.die_w / (float)mx;
    const float by = st->d_dens.die_h / (float)my;
    const float inv_ba = 1.0f / (bx * by);
    float *slab = st->b_rho_slab;
    memset(rho, 0, (size_t)nb * sizeof(float));
    memset(slab, 0, (size_t)(EVS_PARTS - 1u) * nb * sizeof(float));

    dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
        const uint32_t lo = (uint32_t)(((uint64_t)nc * t) / EVS_PARTS);
        const uint32_t hi = (uint32_t)(((uint64_t)nc * (t + 1u)) / EVS_PARTS);
        float *dst = (t == 0u) ? rho : (slab + (t - 1u) * nb);
        float wx[64], wy[64];
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t u0 = 0u, v0 = 0u;
            const uint32_t nx = base_hat_1d(cx[i], cx[i] + cw[i], bx, mx, &u0, wx, NULL);
            const uint32_t ny = base_hat_1d(cy[i], cy[i] + ch[i], by, my, &v0, wy, NULL);
            for (uint32_t kv = 0u; kv < ny; kv++) {
                const float wys = wy[kv] * inv_ba;
                if (wys == 0.0f) continue;
                float *row = dst + (size_t)(v0 + kv) * mx + u0;
                for (uint32_t ku = 0u; ku < nx; ku++) row[ku] += wys * wx[ku];
            }
        }
    });
    dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
        const uint32_t lo = (uint32_t)(((uint64_t)nb * t) / EVS_PARTS);
        const uint32_t hi = (uint32_t)(((uint64_t)nb * (t + 1u)) / EVS_PARTS);
        for (uint32_t s = 1u; s < EVS_PARTS; s++) {
            const float *src = slab + (size_t)(s - 1u) * nb;
            for (uint32_t k = lo; k < hi; k++) rho[k] += src[k];
        }
    });
}

static void base_density_gather_gcd(eda_vs_state *st, const float *cx,
                                    const float *cy, const float *cw,
                                    const float *ch, const float *ex,
                                    const float *ey, float *fx, float *fy)
{
    const uint32_t nc = st->d_dens.n_cells;
    const uint32_t mx = st->d_dens.mx, my = st->d_dens.my;
    const float bx = st->d_dens.die_w / (float)mx;
    const float by = st->d_dens.die_h / (float)my;
    dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
        const uint32_t lo = (uint32_t)(((uint64_t)nc * t) / EVS_PARTS);
        const uint32_t hi = (uint32_t)(((uint64_t)nc * (t + 1u)) / EVS_PARTS);
        float wx[64], qx[64], wy[64], qy[64];
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t u0 = 0u, v0 = 0u;
            const uint32_t nx = base_hat_1d(cx[i], cx[i] + cw[i], bx, mx, &u0, wx, qx);
            const uint32_t ny = base_hat_1d(cy[i], cy[i] + ch[i], by, my, &v0, wy, qy);
            double fxi = 0.0, fyi = 0.0;
            for (uint32_t kv = 0u; kv < ny; kv++) {
                const uint32_t v = v0 + kv;
                const float *exr = ex + (size_t)v * mx + u0;
                const float *eyr = ey + (size_t)v * mx + u0;
                if (wy[kv] != 0.0f) {
                    double rx = 0.0;
                    for (uint32_t ku = 0u; ku < nx; ku++) rx += (double)qx[ku] * exr[ku];
                    fxi += (double)wy[kv] * rx;
                }
                if (qy[kv] != 0.0f && v + 1u < my) {
                    double ry = 0.0;
                    for (uint32_t ku = 0u; ku < nx; ku++) ry += (double)wx[ku] * eyr[ku];
                    fyi += (double)qy[kv] * ry;
                }
            }
            fx[i] = (float)fxi;
            fy[i] = (float)fyi;
        }
    });
}

static void base_density_run_vdsp(eda_vs_state *st, const float *cx,
                                  const float *cy, const float *cw,
                                  const float *ch, float *rho, float *phi,
                                  float *ex, float *ey, float *fx, float *fy,
                                  float *tot_out)
{
    const uint32_t mx = st->d_dens.mx, my = st->d_dens.my, nb = mx * my;
    const float bx = st->d_dens.die_w / (float)mx;
    const float by = st->d_dens.die_h / (float)my;
    base_density_deposit_gcd(st, cx, cy, cw, ch, rho);

    float *ta = st->b_ta, *tb = st->b_tb;
    const evs_fft_tbl *px = &st->fft_x, *py = &st->fft_y;

    dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
        const uint32_t lo = (uint32_t)(((uint64_t)my * t) / EVS_PARTS);
        const uint32_t hi = (uint32_t)(((uint64_t)my * (t + 1u)) / EVS_PARTS);
        float re[2048], im[2048];
        for (uint32_t v = lo; v < hi; v++) {
            base_vdsp_dct2(px, rho + (size_t)v * mx, ta + (size_t)v * mx, re, im);
        }
    });
    dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
        const uint32_t lo = (uint32_t)(((uint64_t)mx * t) / EVS_PARTS);
        const uint32_t hi = (uint32_t)(((uint64_t)mx * (t + 1u)) / EVS_PARTS);
        float re[2048], im[2048], col[2048], sp[2048], g[2048], out[2048];
        const double ibx2 = 4.0 / ((double)bx * bx), iby2 = 4.0 / ((double)by * by);
        const double tby = 2.0 / (double)by;
        for (uint32_t kx = lo; kx < hi; kx++) {
            for (uint32_t v = 0u; v < my; v++) col[v] = ta[(size_t)v * mx + kx];
            base_vdsp_dct2(py, col, sp, re, im);
            const double lx = ibx2 * px->h_s[kx] * px->h_s[kx];
            for (uint32_t ky = 0u; ky < my; ky++) {
                if (kx == 0u && ky == 0u) { sp[0] = 0.0f; g[0] = 0.0f; }
                else {
                    const double sy = py->h_s[ky];
                    const double ph = (double)sp[ky] / (lx + iby2 * sy * sy);
                    sp[ky] = (float)ph;
                    g[ky] = (float)(tby * sy * ph);
                }
            }
            base_vdsp_idct2(py, sp, out, re, im);
            for (uint32_t v = 0u; v < my; v++) ta[(size_t)v * mx + kx] = out[v];
            base_vdsp_dst1(py, g, out, re, im);
            for (uint32_t v = 0u; v < my; v++) tb[(size_t)v * mx + kx] = out[v];
        }
    });
    dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
        const uint32_t lo = (uint32_t)(((uint64_t)my * t) / EVS_PARTS);
        const uint32_t hi = (uint32_t)(((uint64_t)my * (t + 1u)) / EVS_PARTS);
        float re[2048], im[2048], g[2048];
        const double tbx = 2.0 / (double)bx;
        for (uint32_t v = lo; v < hi; v++) {
            const float *pr = ta + (size_t)v * mx;
            const float *er = tb + (size_t)v * mx;
            base_vdsp_idct2(px, pr, phi + (size_t)v * mx, re, im);
            g[0] = 0.0f;
            for (uint32_t kx = 1u; kx < mx; kx++) {
                g[kx] = (float)(tbx * px->h_s[kx] * pr[kx]);
            }
            base_vdsp_dst1(px, g, ex + (size_t)v * mx, re, im);
            base_vdsp_idct2(px, er, ey + (size_t)v * mx, re, im);
        }
    });

    if (fx && fy) base_density_gather_gcd(st, cx, cy, cw, ch, ex, ey, fx, fy);

    const double ba = (double)bx * by, td = (double)st->d_dens.target_density;
    double es = 0.0, oa = 0.0, mr = 0.0, ca = 0.0;
    for (uint32_t k = 0u; k < nb; k++) {
        const double r = rho[k];
        es += r * phi[k];
        if (r > td) oa += (r - td) * ba;
        if (r > mr) mr = r;
    }
    for (uint32_t i = 0u; i < st->d_dens.n_cells; i++) {
        ca += (double)cw[i] * ch[i];
    }
    tot_out[0] = (float)(0.5 * ba * es);
    tot_out[1] = (float)oa;
    tot_out[2] = ca > 0.0 ? (float)(oa / ca) : 0.0f;
    tot_out[3] = (float)mr;
}

static void base_place_run_gcd(eda_vs_state *st, int use_vforce)
{
    const uint32_t nc = st->d_place.n_cells;
    const float dw = st->d_place.die_w, dh = st->d_place.die_h;
    float *vx = st->b_xo, *vy = st->b_yo;
    float *ux = st->b_ux, *uy = st->b_uy;
    float *pux = st->b_pux, *puy = st->b_puy;
    float *gx = st->b_gx, *gy = st->b_gy;
    float *pgx = st->b_pgx, *pgy = st->b_pgy;
    float *fx = st->b_fx, *fy = st->b_fy;
    const float *cw = st->b_cw, *ch = st->b_ch;
    for (uint32_t i = 0u; i < nc; i++) {
        float x = st->b_cx[i], y = st->b_cy[i];
        if (x < 0.0f) x = 0.0f;
        if (x > dw - cw[i]) x = dw - cw[i];
        if (y < 0.0f) y = 0.0f;
        if (y > dh - ch[i]) y = dh - ch[i];
        vx[i] = x; vy[i] = y; ux[i] = x; uy[i] = y;
    }
    double ak = 1.0, lam = st->d_place.init_lambda;
    double alpha = st->d_place.init_step;
    if (alpha < st->d_place.min_step) alpha = st->d_place.min_step;
    if (alpha > st->d_place.max_step) alpha = st->d_place.max_step;
    double prev_h = 0.0;
    float wtot[2], dtot[4];
    for (uint32_t it = 0u; it < st->d_place.n_iters; it++) {
        base_hpwl_run_gcd(st, ux, uy, gx, gy, wtot, use_vforce);
        base_density_run_vdsp(st, ux, uy, cw, ch, st->b_rho, st->b_phi,
                              st->b_ex, st->b_ey, fx, fy, dtot);
        const float fl = (float)lam;
        double ps2[EVS_PARTS], py2[EVS_PARTS];
        memset(ps2, 0, sizeof ps2); memset(py2, 0, sizeof py2);
        double *ps2_p = ps2, *py2_p = py2;
        dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
            const uint32_t lo = (uint32_t)(((uint64_t)nc * t) / EVS_PARTS);
            const uint32_t hi = (uint32_t)(((uint64_t)nc * (t + 1u)) / EVS_PARTS);
            double s2 = 0.0, y2 = 0.0;
            for (uint32_t i = lo; i < hi; i++) {
                gx[i] -= fl * fx[i];
                gy[i] -= fl * fy[i];
                if (it > 0u) {
                    const double sx = ux[i] - pux[i], sy = uy[i] - puy[i];
                    const double dx = gx[i] - pgx[i], dy = gy[i] - pgy[i];
                    s2 += sx * sx + sy * sy;
                    y2 += dx * dx + dy * dy;
                }
            }
            ps2_p[t] = s2; py2_p[t] = y2;
        });
        if (it > 0u) {
            double ts2 = 0.0, ty2 = 0.0;
            for (uint32_t t = 0u; t < EVS_PARTS; t++) { ts2 += ps2[t]; ty2 += py2[t]; }
            const double sn = sqrt(ts2), yn = sqrt(ty2);
            if (sn > 0.0 && yn > 1e-12 * sn) {
                double ar = sn / yn;
                if (ar > 2.0 * alpha) ar = 2.0 * alpha;
                if (ar < st->d_place.min_step) ar = st->d_place.min_step;
                if (ar > st->d_place.max_step) ar = st->d_place.max_step;
                alpha = ar;
            }
        }
        const double ak_n = 0.5 * (1.0 + sqrt(1.0 + 4.0 * ak * ak));
        const float fa = (float)alpha, fb = (float)((ak - 1.0) / ak_n);
        dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
            const uint32_t lo = (uint32_t)(((uint64_t)nc * t) / EVS_PARTS);
            const uint32_t hi = (uint32_t)(((uint64_t)nc * (t + 1u)) / EVS_PARTS);
            for (uint32_t i = lo; i < hi; i++) {
                pux[i] = ux[i]; puy[i] = uy[i]; pgx[i] = gx[i]; pgy[i] = gy[i];
                const float xl = dw - cw[i], yl = dh - ch[i];
                const float vxo = vx[i], vyo = vy[i];
                float vxn = ux[i] - fa * gx[i], vyn = uy[i] - fa * gy[i];
                vxn = vxn < 0.0f ? 0.0f : (vxn > xl ? xl : vxn);
                vyn = vyn < 0.0f ? 0.0f : (vyn > yl ? yl : vyn);
                vx[i] = vxn; vy[i] = vyn;
                float unx = vxn + fb * (vxn - vxo), uny = vyn + fb * (vyn - vyo);
                ux[i] = unx < 0.0f ? 0.0f : (unx > xl ? xl : unx);
                uy[i] = uny < 0.0f ? 0.0f : (uny > yl ? yl : uny);
            }
        });
        ak = ak_n;
        double mu = st->d_place.lambda_mult;
        if (it > 0u && mu > 1.0 && wtot[0] > prev_h) {
            double fr = (wtot[0] - prev_h) / (prev_h + 1e-6);
            if (fr > 0.95) fr = 0.95;
            mu = pow(mu, 1.0 - fr);
        }
        lam *= mu;
        prev_h = wtot[0];
    }
    base_hpwl_run_gcd(st, vx, vy, gx, gy, wtot, use_vforce);
    base_density_run_vdsp(st, vx, vy, cw, ch, st->b_rho, st->b_phi, st->b_ex,
                          st->b_ey, NULL, NULL, dtot);
    st->b_met[0] = wtot[0];
    st->b_met[1] = wtot[1];
    st->b_met[2] = dtot[2];
    st->b_met[3] = (float)lam;
}

typedef struct evs_abacus_cl {
    uint32_t first, last;
    double e, q, x;
} evs_abacus_cl;

static void base_legalize_run_gcd(eda_vs_state *st)
{
    const uint32_t nr = st->d_leg.n_rows;
    const uint32_t *rp = st->b_rp;
    const float *rb = st->b_rb, *xi = st->b_xi, *cw = st->b_cw, *cwt = st->b_cwt;
    float *xo = st->b_xo;
    evs_abacus_cl *cl_all = (evs_abacus_cl *)st->b_leg_cl;
    double pl1[EVS_PARTS], pqd[EVS_PARTS], pmd[EVS_PARTS];
    memset(pl1, 0, sizeof pl1); memset(pqd, 0, sizeof pqd); memset(pmd, 0, sizeof pmd);
    double *pl1_p = pl1, *pqd_p = pqd, *pmd_p = pmd;

    dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
        const uint32_t lo = (uint32_t)(((uint64_t)nr * t) / EVS_PARTS);
        const uint32_t hi = (uint32_t)(((uint64_t)nr * (t + 1u)) / EVS_PARTS);
        double l1 = 0.0, qd = 0.0, md = 0.0;
        for (uint32_t r = lo; r < hi; r++) {
            const uint32_t c0 = rp[r], c1 = rp[r + 1u], m = c1 - c0;
            if (m == 0u) continue;
            const double xmin = rb[2u * r], xmax = rb[2u * r + 1u];
            evs_abacus_cl *cl = cl_all + c0;
            uint32_t sp = 0u;
            double pf = 0.0;
            for (uint32_t k = 0u; k < m; k++) {
                const uint32_t i = c0 + k;
                const double wt = cwt[i], zi = (double)xi[i] - pf;
                cl[sp] = (evs_abacus_cl){k, k, wt, wt * zi, zi};
                sp++;
                while (sp >= 2u && cl[sp - 2u].x > cl[sp - 1u].x) {
                    cl[sp - 2u].last = cl[sp - 1u].last;
                    cl[sp - 2u].e += cl[sp - 1u].e;
                    cl[sp - 2u].q += cl[sp - 1u].q;
                    cl[sp - 2u].x = cl[sp - 2u].q / cl[sp - 2u].e;
                    sp--;
                }
                pf += (double)cw[i];
            }
            const double yhi = xmax - pf;
            double pf2 = 0.0;
            for (uint32_t c = 0u; c < sp; c++) {
                double yc = cl[c].x;
                if (yc < xmin) yc = xmin;
                if (yc > yhi) yc = yhi;
                for (uint32_t k = cl[c].first; k <= cl[c].last; k++) {
                    const uint32_t i = c0 + k;
                    float xf = (float)(yc + pf2);
                    if (xf < (float)xmin) xf = (float)xmin;
                    if (xf > (float)(xmax - cw[i])) xf = (float)(xmax - cw[i]);
                    xo[i] = xf;
                    pf2 += (double)cw[i];
                }
            }
            for (uint32_t k = 1u; k < m; k++) {
                const float pe = xo[c0 + k - 1u] + cw[c0 + k - 1u];
                if (xo[c0 + k] < pe) xo[c0 + k] = pe;
            }
            const float xmf = (float)xmin, xxf = (float)xmax;
            if (xo[c0 + m - 1u] + cw[c0 + m - 1u] > xxf) {
                float lim = xxf - cw[c0 + m - 1u];
                while (lim + cw[c0 + m - 1u] > xxf && lim > xmf) lim = nextafterf(lim, -FLT_MAX);
                xo[c0 + m - 1u] = lim;
                for (uint32_t k = m - 1u; k > 0u; k--) {
                    const uint32_t idx = c0 + k - 1u;
                    if (xo[idx] + cw[idx] > xo[idx + 1u]) {
                        float p = xo[idx + 1u] - cw[idx];
                        while (p + cw[idx] > xo[idx + 1u] && p > xmf) p = nextafterf(p, -FLT_MAX);
                        xo[idx] = p < xmf ? xmf : p;
                    }
                }
            }
            for (uint32_t k = 0u; k < m; k++) {
                const uint32_t i = c0 + k;
                const double dd = fabs((double)xo[i] - (double)xi[i]);
                l1 += dd; qd += (double)cwt[i] * dd * dd;
                if (dd > md) md = dd;
            }
        }
        pl1_p[t] = l1; pqd_p[t] = qd; pmd_p[t] = md;
    });
    double tl1 = 0.0, tqd = 0.0, tmd = 0.0;
    for (uint32_t t = 0u; t < EVS_PARTS; t++) {
        tl1 += pl1[t]; tqd += pqd[t]; if (pmd[t] > tmd) tmd = pmd[t];
    }
    st->b_tot[0] = (float)tl1;
    st->b_tot[1] = (float)tqd;
    st->b_tot[2] = (float)tmd;
}

static void base_sta_run_gcd(eda_vs_state *st)
{
    const uint32_t np = st->d_sta.n_pins, nl = st->d_sta.n_levels;
    const uint32_t nc = st->d_sta.n_corners;
    const uint32_t *lp = st->b_lp, *lpin = st->b_lpin;
    const uint32_t *ip = st->b_ip, *is = st->b_is;
    const uint32_t *op = st->b_op, *od = st->b_od, *oe = st->b_oe;
    const bm_eda_sta_arc *arcs = st->b_arcs;
    const bm_eda_sta_corner *crns = st->b_crns;
    const float *slew = st->b_slew;
    dispatch_apply(nc, st->q_gcd, ^(size_t s) {
        const bm_eda_sta_corner *c = &crns[s];
        const size_t off = s * (size_t)np;
        float *al = st->b_al + off, *ae = st->b_ae + off;
        float *rl = st->b_rl + off, *re = st->b_re + off;
        float *ss = st->b_ss + off, *sh = st->b_sh + off;
        const float rbase = c->clock_period - c->setup_margin;
        const float hbase = c->hold_margin;
        for (uint32_t l = 0u; l < nl; l++) {
            for (uint32_t k = lp[l]; k < lp[l + 1u]; k++) {
                const uint32_t v = lpin[k];
                const uint32_t e0 = ip[v], e1 = ip[v + 1u];
                if (e0 == e1) { al[v] = 0.0f; ae[v] = 0.0f; }
                else {
                    float amx = -FLT_MAX, amn = FLT_MAX;
                    for (uint32_t e = e0; e < e1; e++) {
                        const uint32_t u = is[e];
                        const bm_eda_sta_arc *a = &arcs[e];
                        const float dw = fmaf(a->r_drv, a->c_wire, a->rc_pi);
                        const float dg = fmaf(a->k_slew * slew[u], c->slew_scale,
                                              fmaf(a->k_cap, a->c_load, a->d0));
                        const float dmax = fmaf(c->rc_scale_late, dw, c->delay_scale_late * dg);
                        const float dmin = a->early_ratio * fmaf(c->rc_scale_early, dw, c->delay_scale_early * dg);
                        if (al[u] + dmax > amx) amx = al[u] + dmax;
                        if (ae[u] + dmin < amn) amn = ae[u] + dmin;
                    }
                    al[v] = amx; ae[v] = amn;
                }
            }
        }
        double ws = DBL_MAX, ts = 0.0, wh = DBL_MAX, th = 0.0;
        for (uint32_t l = nl; l > 0u; l--) {
            for (uint32_t k = lp[l - 1u]; k < lp[l]; k++) {
                const uint32_t u = lpin[k];
                const uint32_t o0 = op[u], o1 = op[u + 1u];
                if (o0 == o1) { rl[u] = rbase; re[u] = hbase; }
                else {
                    const float su = slew[u];
                    float rmn = FLT_MAX, rmx = -FLT_MAX;
                    for (uint32_t j = o0; j < o1; j++) {
                        const uint32_t v = od[j];
                        const bm_eda_sta_arc *a = &arcs[oe[j]];
                        const float dw = fmaf(a->r_drv, a->c_wire, a->rc_pi);
                        const float dg = fmaf(a->k_slew * su, c->slew_scale,
                                              fmaf(a->k_cap, a->c_load, a->d0));
                        const float dmax = fmaf(c->rc_scale_late, dw, c->delay_scale_late * dg);
                        const float dmin = a->early_ratio * fmaf(c->rc_scale_early, dw, c->delay_scale_early * dg);
                        if (rl[v] - dmax < rmn) rmn = rl[v] - dmax;
                        if (re[v] - dmin > rmx) rmx = re[v] - dmin;
                    }
                    rl[u] = rmn; re[u] = rmx;
                }
                const float s_s = rl[u] - al[u], s_h = ae[u] - re[u];
                ss[u] = s_s; sh[u] = s_h;
                if (s_s < ws) ws = s_s;
                if (s_s < 0.0f) ts += s_s;
                if (s_h < wh) wh = s_h;
                if (s_h < 0.0f) th += s_h;
            }
        }
        float *cm = st->b_cm + s * 4u;
        cm[0] = (float)ws; cm[1] = (float)ts; cm[2] = (float)wh; cm[3] = (float)th;
    });
}

// Baseline Case 6: zero-malloc 10-core GCD exact deterministic 8-phase router
static inline uint32_t brt_cost(uint32_t u, uint32_t cap, uint32_t hist,
                                uint32_t pen, int soft)
{
    uint64_t c = (uint64_t)EVS_ROUTE_BASE_COST + (uint64_t)hist;
    const uint32_t den = cap > 0u ? cap : 1u;
    if (u + 1u > cap) {
        const uint64_t ov = (uint64_t)(u + 1u - cap);
        c += ((uint64_t)pen * ov * 16ull) / den + (uint64_t)pen;
    } else if (soft && u > 0u && (uint64_t)(u + 1u) * 8ull >= (uint64_t)cap * 7ull) {
        c += (uint64_t)(pen >> 3);
    }
    return (uint32_t)(c > EVS_ROUTE_MAX_COST ? EVS_ROUTE_MAX_COST : c);
}

static inline uint64_t brt_sh(const uint32_t *hp, uint32_t gx, uint32_t y,
                              uint32_t xa, uint32_t xb)
{
    const uint32_t lo = xa < xb ? xa : xb, hi = xa < xb ? xb : xa;
    const size_t b = (size_t)y * gx;
    return (uint64_t)(hp[b + hi] - hp[b + lo]);
}

static inline uint64_t brt_sv(const uint32_t *vp, uint32_t gy, uint32_t x,
                              uint32_t ya, uint32_t yb)
{
    const uint32_t lo = ya < yb ? ya : yb, hi = ya < yb ? yb : ya;
    const size_t b = (size_t)x * gy;
    return (uint64_t)(vp[b + hi] - vp[b + lo]);
}

static bm_eda_route_path brt_best(bm_eda_route_net net, const bm_eda_route_desc *d,
                                  const uint32_t *hp, const uint32_t *vp)
{
    const uint32_t x0 = net.x0, y0 = net.y0, x1 = net.x1, y1 = net.y1;
    const uint32_t gx = d->gx, gy = d->gy, vc = d->via_cost;
    const uint32_t dr = d->detour_radius, mz = d->max_z_samples;
    const uint32_t nh_l = (d->n_layers + 1u) >> 1u;
    const uint32_t nv_l = d->n_layers > 1u ? (d->n_layers >> 1u) : 1u;
    bm_eda_route_path b;
    memset(&b, 0, sizeof b);
    b.layer_h = (y0 % nh_l) * 2u;
    b.layer_v = d->n_layers > 1u ? (1u + (x0 % nv_l) * 2u) : 0u;
    if (x0 == x1 && y0 == y1) { b.bend_x = x0; b.bend_y = y0; return b; }
    const uint32_t xmin = x0 < x1 ? x0 : x1, xmax = x0 < x1 ? x1 : x0;
    const uint32_t ymin = y0 < y1 ? y0 : y1, ymax = y0 < y1 ? y1 : y0;
    const uint32_t dx = xmax - xmin, dy = ymax - ymin;
    uint64_t bc = UINT64_MAX;
    if (dx == 0u) {
        b.kind = 2u; b.bend_x = x0; b.bend_y = y1; b.length = dy;
        bc = brt_sv(vp, gy, x0, y0, y1);
        for (uint32_t dt = 1u; dt <= dr; dt++) {
            if (x0 >= dt) {
                const uint32_t bx = x0 - dt;
                const uint64_t c = brt_sh(hp, gx, y0, x0, bx) + brt_sv(vp, gy, bx, y0, y1) +
                                   brt_sh(hp, gx, y1, bx, x1) + 2ull * vc;
                if (c < bc) { bc = c; b.kind = 5u; b.bend_x = bx; b.bend_y = y0; b.length = dy + 2u * dt; b.via_count = 2u; }
            }
            if (x0 + dt < gx) {
                const uint32_t bx = x0 + dt;
                const uint64_t c = brt_sh(hp, gx, y0, x0, bx) + brt_sv(vp, gy, bx, y0, y1) +
                                   brt_sh(hp, gx, y1, bx, x1) + 2ull * vc;
                if (c < bc) { bc = c; b.kind = 5u; b.bend_x = bx; b.bend_y = y0; b.length = dy + 2u * dt; b.via_count = 2u; }
            }
        }
        b.cost_lo = bc > UINT32_MAX ? UINT32_MAX : (uint32_t)bc;
        return b;
    }
    if (dy == 0u) {
        b.kind = 1u; b.bend_x = x1; b.bend_y = y0; b.length = dx;
        bc = brt_sh(hp, gx, y0, x0, x1);
        for (uint32_t dt = 1u; dt <= dr; dt++) {
            if (y0 >= dt) {
                const uint32_t by = y0 - dt;
                const uint64_t c = brt_sv(vp, gy, x0, y0, by) + brt_sh(hp, gx, by, x0, x1) +
                                   brt_sv(vp, gy, x1, by, y1) + 2ull * vc;
                if (c < bc) { bc = c; b.kind = 6u; b.bend_x = x0; b.bend_y = by; b.length = dx + 2u * dt; b.via_count = 2u; }
            }
            if (y0 + dt < gy) {
                const uint32_t by = y0 + dt;
                const uint64_t c = brt_sv(vp, gy, x0, y0, by) + brt_sh(hp, gx, by, x0, x1) +
                                   brt_sv(vp, gy, x1, by, y1) + 2ull * vc;
                if (c < bc) { bc = c; b.kind = 6u; b.bend_x = x0; b.bend_y = by; b.length = dx + 2u * dt; b.via_count = 2u; }
            }
        }
        b.cost_lo = bc > UINT32_MAX ? UINT32_MAX : (uint32_t)bc;
        return b;
    }
    bc = brt_sh(hp, gx, y0, x0, x1) + brt_sv(vp, gy, x1, y0, y1) + vc;
    b.kind = 1u; b.bend_x = x1; b.bend_y = y0; b.length = dx + dy; b.via_count = 1u;
    {
        const uint64_t c = brt_sv(vp, gy, x0, y0, y1) + brt_sh(hp, gx, y1, x0, x1) + vc;
        if (c < bc) { bc = c; b.kind = 2u; b.bend_x = x0; b.bend_y = y1; }
    }
    if (dx >= 2u && mz > 0u) {
        const uint32_t ni = dx - 1u, ns = ni < mz ? ni : mz;
        for (uint32_t s = 0u; s < ns; s++) {
            const uint32_t bx = xmin + 1u + (uint32_t)(((uint64_t)s * ni) / ns);
            const uint64_t c = brt_sh(hp, gx, y0, x0, bx) + brt_sv(vp, gy, bx, y0, y1) +
                               brt_sh(hp, gx, y1, bx, x1) + 2ull * vc;
            if (c < bc) { bc = c; b.kind = 3u; b.bend_x = bx; b.bend_y = y0; b.length = dx + dy; b.via_count = 2u; }
        }
    }
    if (dy >= 2u && mz > 0u) {
        const uint32_t ni = dy - 1u, ns = ni < mz ? ni : mz;
        for (uint32_t s = 0u; s < ns; s++) {
            const uint32_t by = ymin + 1u + (uint32_t)(((uint64_t)s * ni) / ns);
            const uint64_t c = brt_sv(vp, gy, x0, y0, by) + brt_sh(hp, gx, by, x0, x1) +
                               brt_sv(vp, gy, x1, by, y1) + 2ull * vc;
            if (c < bc) { bc = c; b.kind = 4u; b.bend_x = x0; b.bend_y = by; b.length = dx + dy; b.via_count = 2u; }
        }
    }
    for (uint32_t dt = 1u; dt <= dr; dt++) {
        if (xmin >= dt) {
            const uint32_t bx = xmin - dt;
            const uint64_t c = brt_sh(hp, gx, y0, x0, bx) + brt_sv(vp, gy, bx, y0, y1) +
                               brt_sh(hp, gx, y1, bx, x1) + 2ull * vc;
            if (c < bc) { bc = c; b.kind = 5u; b.bend_x = bx; b.bend_y = y0; b.length = dx + dy + 2u * dt; b.via_count = 2u; }
        }
        if (xmax + dt < gx) {
            const uint32_t bx = xmax + dt;
            const uint64_t c = brt_sh(hp, gx, y0, x0, bx) + brt_sv(vp, gy, bx, y0, y1) +
                               brt_sh(hp, gx, y1, bx, x1) + 2ull * vc;
            if (c < bc) { bc = c; b.kind = 5u; b.bend_x = bx; b.bend_y = y0; b.length = dx + dy + 2u * dt; b.via_count = 2u; }
        }
    }
    for (uint32_t dt = 1u; dt <= dr; dt++) {
        if (ymin >= dt) {
            const uint32_t by = ymin - dt;
            const uint64_t c = brt_sv(vp, gy, x0, y0, by) + brt_sh(hp, gx, by, x0, x1) +
                               brt_sv(vp, gy, x1, by, y1) + 2ull * vc;
            if (c < bc) { bc = c; b.kind = 6u; b.bend_x = x0; b.bend_y = by; b.length = dx + dy + 2u * dt; b.via_count = 2u; }
        }
        if (ymax + dt < gy) {
            const uint32_t by = ymax + dt;
            const uint64_t c = brt_sv(vp, gy, x0, y0, by) + brt_sh(hp, gx, by, x0, x1) +
                               brt_sv(vp, gy, x1, by, y1) + 2ull * vc;
            if (c < bc) { bc = c; b.kind = 6u; b.bend_x = x0; b.bend_y = by; b.length = dx + dy + 2u * dt; b.via_count = 2u; }
        }
    }
    b.cost_lo = bc > UINT32_MAX ? UINT32_MAX : (uint32_t)bc;
    return b;
}

static inline void brt_apply(bm_eda_route_net net, bm_eda_route_path p,
                             uint32_t gx, uint32_t delta, uint32_t *hu,
                             uint32_t *vu)
{
    if (p.kind == 0u) return;
    const uint32_t x0 = net.x0, y0 = net.y0, x1 = net.x1, y1 = net.y1, hs = gx - 1u;
    uint32_t hx[2][3], vx[2][3];
    int nh = 0, nv = 0;
    if (p.kind == 1u) {
        if (x0 != x1) { hx[nh][0] = y0; hx[nh][1] = x0 < x1 ? x0 : x1; hx[nh][2] = x0 < x1 ? x1 : x0; nh++; }
        if (y0 != y1) { vx[nv][0] = x1; vx[nv][1] = y0 < y1 ? y0 : y1; vx[nv][2] = y0 < y1 ? y1 : y0; nv++; }
    } else if (p.kind == 2u) {
        if (y0 != y1) { vx[nv][0] = x0; vx[nv][1] = y0 < y1 ? y0 : y1; vx[nv][2] = y0 < y1 ? y1 : y0; nv++; }
        if (x0 != x1) { hx[nh][0] = y1; hx[nh][1] = x0 < x1 ? x0 : x1; hx[nh][2] = x0 < x1 ? x1 : x0; nh++; }
    } else if (p.kind == 3u || p.kind == 5u) {
        const uint32_t bx = p.bend_x;
        if (x0 != bx) { hx[nh][0] = y0; hx[nh][1] = x0 < bx ? x0 : bx; hx[nh][2] = x0 < bx ? bx : x0; nh++; }
        if (y0 != y1) { vx[nv][0] = bx; vx[nv][1] = y0 < y1 ? y0 : y1; vx[nv][2] = y0 < y1 ? y1 : y0; nv++; }
        if (bx != x1) { hx[nh][0] = y1; hx[nh][1] = bx < x1 ? bx : x1; hx[nh][2] = bx < x1 ? x1 : bx; nh++; }
    } else {
        const uint32_t by = p.bend_y;
        if (y0 != by) { vx[nv][0] = x0; vx[nv][1] = y0 < by ? y0 : by; vx[nv][2] = y0 < by ? by : y0; nv++; }
        if (x0 != x1) { hx[nh][0] = by; hx[nh][1] = x0 < x1 ? x0 : x1; hx[nh][2] = x0 < x1 ? x1 : x0; nh++; }
        if (by != y1) { vx[nv][0] = x1; vx[nv][1] = by < y1 ? by : y1; vx[nv][2] = by < y1 ? y1 : by; nv++; }
    }
    for (int s = 0; s < nh; s++) {
        _Atomic uint32_t *row = (_Atomic uint32_t *)(hu + (size_t)hx[s][0] * hs);
        for (uint32_t x = hx[s][1]; x < hx[s][2]; x++) {
            atomic_fetch_add_explicit(&row[x], delta, memory_order_relaxed);
        }
    }
    for (int s = 0; s < nv; s++) {
        const uint32_t x = vx[s][0];
        for (uint32_t y = vx[s][1]; y < vx[s][2]; y++) {
            atomic_fetch_add_explicit((_Atomic uint32_t *)&vu[(size_t)y * gx + x],
                                      delta, memory_order_relaxed);
        }
    }
}

static inline int brt_has_ovf(bm_eda_route_net net, bm_eda_route_path p,
                              uint32_t gx, const uint32_t *hu,
                              const uint32_t *hc, const uint32_t *vu,
                              const uint32_t *vc)
{
    if (p.kind == 0u) return 0;
    const uint32_t x0 = net.x0, y0 = net.y0, x1 = net.x1, y1 = net.y1, hs = gx - 1u;
    uint32_t hx[2][3], vx[2][3];
    int nh = 0, nv = 0;
    if (p.kind == 1u) {
        if (x0 != x1) { hx[nh][0] = y0; hx[nh][1] = x0 < x1 ? x0 : x1; hx[nh][2] = x0 < x1 ? x1 : x0; nh++; }
        if (y0 != y1) { vx[nv][0] = x1; vx[nv][1] = y0 < y1 ? y0 : y1; vx[nv][2] = y0 < y1 ? y1 : y0; nv++; }
    } else if (p.kind == 2u) {
        if (y0 != y1) { vx[nv][0] = x0; vx[nv][1] = y0 < y1 ? y0 : y1; vx[nv][2] = y0 < y1 ? y1 : y0; nv++; }
        if (x0 != x1) { hx[nh][0] = y1; hx[nh][1] = x0 < x1 ? x0 : x1; hx[nh][2] = x0 < x1 ? x1 : x0; nh++; }
    } else if (p.kind == 3u || p.kind == 5u) {
        const uint32_t bx = p.bend_x;
        if (x0 != bx) { hx[nh][0] = y0; hx[nh][1] = x0 < bx ? x0 : bx; hx[nh][2] = x0 < bx ? bx : x0; nh++; }
        if (y0 != y1) { vx[nv][0] = bx; vx[nv][1] = y0 < y1 ? y0 : y1; vx[nv][2] = y0 < y1 ? y1 : y0; nv++; }
        if (bx != x1) { hx[nh][0] = y1; hx[nh][1] = bx < x1 ? bx : x1; hx[nh][2] = bx < x1 ? x1 : bx; nh++; }
    } else {
        const uint32_t by = p.bend_y;
        if (y0 != by) { vx[nv][0] = x0; vx[nv][1] = y0 < by ? y0 : by; vx[nv][2] = y0 < by ? by : y0; nv++; }
        if (x0 != x1) { hx[nh][0] = by; hx[nh][1] = x0 < x1 ? x0 : x1; hx[nh][2] = x0 < x1 ? x1 : x0; nh++; }
        if (by != y1) { vx[nv][0] = x1; vx[nv][1] = by < y1 ? by : y1; vx[nv][2] = by < y1 ? y1 : by; nv++; }
    }
    for (int s = 0; s < nh; s++) {
        const size_t base = (size_t)hx[s][0] * hs;
        for (uint32_t x = hx[s][1]; x < hx[s][2]; x++) if (hu[base + x] > hc[base + x]) return 1;
    }
    for (int s = 0; s < nv; s++) {
        const uint32_t x = vx[s][0];
        for (uint32_t y = vx[s][1]; y < vx[s][2]; y++) {
            const size_t idx = (size_t)y * gx + x;
            if (vu[idx] > vc[idx]) return 1;
        }
    }
    return 0;
}

static void base_route_prefix(eda_vs_state *st, int soft)
{
    const uint32_t gx = st->d_route.gx, gy = st->d_route.gy;
    const uint32_t pen = st->d_route.penalty;
    dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
        const uint32_t y0 = (uint32_t)(((uint64_t)gy * t) / EVS_PARTS);
        const uint32_t y1 = (uint32_t)(((uint64_t)gy * (t + 1u)) / EVS_PARTS);
        for (uint32_t y = y0; y < y1; y++) {
            uint32_t *pr = st->b_hp + (size_t)y * gx;
            const size_t eb = (size_t)y * (gx - 1u);
            uint32_t a = 0u;
            pr[0] = 0u;
            for (uint32_t x = 0u; x < gx - 1u; x++) {
                a += brt_cost(st->b_hu[eb + x], st->b_hc[eb + x], st->b_hh[eb + x], pen, soft);
                pr[x + 1u] = a;
            }
        }
        const uint32_t x0 = (uint32_t)(((uint64_t)gx * t) / EVS_PARTS);
        const uint32_t x1 = (uint32_t)(((uint64_t)gx * (t + 1u)) / EVS_PARTS);
        for (uint32_t x = x0; x < x1; x++) {
            uint32_t *pr = st->b_vp + (size_t)x * gy;
            uint32_t a = 0u;
            pr[0] = 0u;
            for (uint32_t y = 0u; y < gy - 1u; y++) {
                const size_t e = (size_t)y * gx + x;
                a += brt_cost(st->b_vu[e], st->b_vc[e], st->b_vh[e], pen, soft);
                pr[y + 1u] = a;
            }
        }
    });
}

static void base_route_run_gcd(eda_vs_state *st)
{
    const bm_eda_route_desc *d = &st->d_route;
    const uint32_t nh = d->gy * (d->gx - 1u), nv = (d->gy - 1u) * d->gx;
    const uint32_t nn = d->n_nets;
    memset(st->b_hu, 0, (size_t)nh * 4u);
    memset(st->b_vu, 0, (size_t)nv * 4u);
    memset(st->b_hh, 0, (size_t)nh * 4u);
    memset(st->b_vh, 0, (size_t)nv * 4u);

    base_route_prefix(st, 0);
    dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
        const uint32_t lo = (uint32_t)(((uint64_t)nn * t) / EVS_PARTS);
        const uint32_t hi = (uint32_t)(((uint64_t)nn * (t + 1u)) / EVS_PARTS);
        for (uint32_t i = lo; i < hi; i++) {
            const bm_eda_route_path p = brt_best(st->b_rnets[i], d, st->b_hp, st->b_vp);
            st->b_rpaths[i] = p;
            brt_apply(st->b_rnets[i], p, d->gx, 1u, st->b_hu, st->b_vu);
        }
    });

    for (uint32_t it = 1u; it < d->n_iters; it++) {
        int any_ovf = 0;
        for (uint32_t e = 0u; e < nh; e++) {
            if (st->b_hu[e] > st->b_hc[e]) {
                uint64_t nv_h = (uint64_t)st->b_hh[e] + (uint64_t)d->hist_step * (st->b_hu[e] - st->b_hc[e]);
                st->b_hh[e] = nv_h > EVS_ROUTE_MAX_COST ? EVS_ROUTE_MAX_COST : (uint32_t)nv_h;
                any_ovf = 1;
            }
        }
        for (uint32_t e = 0u; e < nv; e++) {
            if (st->b_vu[e] > st->b_vc[e]) {
                uint64_t nv_v = (uint64_t)st->b_vh[e] + (uint64_t)d->hist_step * (st->b_vu[e] - st->b_vc[e]);
                st->b_vh[e] = nv_v > EVS_ROUTE_MAX_COST ? EVS_ROUTE_MAX_COST : (uint32_t)nv_v;
                any_ovf = 1;
            }
        }
        if (!any_ovf) break;
        for (uint32_t ph = 0u; ph < EVS_ROUTE_PHASES; ph++) {
            __block _Atomic int any_m = 0;
            dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
                const uint32_t lo = (uint32_t)(((uint64_t)nn * t) / EVS_PARTS);
                const uint32_t hi = (uint32_t)(((uint64_t)nn * (t + 1u)) / EVS_PARTS);
                int lm = 0;
                for (uint32_t i = lo; i < hi; i++) {
                    if ((i & (EVS_ROUTE_PHASES - 1u)) != ph) { st->b_rmark[i] = 0u; continue; }
                    const int ov = brt_has_ovf(st->b_rnets[i], st->b_rpaths[i], d->gx,
                                               st->b_hu, st->b_hc, st->b_vu, st->b_vc);
                    st->b_rmark[i] = (uint8_t)ov;
                    if (ov) lm = 1;
                }
                if (lm) atomic_store_explicit(&any_m, 1, memory_order_relaxed);
            });
            if (!atomic_load_explicit(&any_m, memory_order_relaxed)) continue;
            dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
                const uint32_t lo = (uint32_t)(((uint64_t)nn * t) / EVS_PARTS);
                const uint32_t hi = (uint32_t)(((uint64_t)nn * (t + 1u)) / EVS_PARTS);
                for (uint32_t i = lo; i < hi; i++) {
                    if (st->b_rmark[i]) brt_apply(st->b_rnets[i], st->b_rpaths[i], d->gx, 0xFFFFFFFFu, st->b_hu, st->b_vu);
                }
            });
            base_route_prefix(st, 1);
            dispatch_apply(EVS_PARTS, st->q_gcd, ^(size_t t) {
                const uint32_t lo = (uint32_t)(((uint64_t)nn * t) / EVS_PARTS);
                const uint32_t hi = (uint32_t)(((uint64_t)nn * (t + 1u)) / EVS_PARTS);
                for (uint32_t i = lo; i < hi; i++) {
                    if (st->b_rmark[i]) {
                        const bm_eda_route_path p = brt_best(st->b_rnets[i], d, st->b_hp, st->b_vp);
                        st->b_rpaths[i] = p;
                        brt_apply(st->b_rnets[i], p, d->gx, 1u, st->b_hu, st->b_vu);
                    }
                }
            });
        }
    }
    uint64_t wl = 0ull, ov = 0ull;
    for (uint32_t e = 0u; e < nh; e++) {
        wl += st->b_hu[e];
        if (st->b_hu[e] > st->b_hc[e]) ov += (st->b_hu[e] - st->b_hc[e]);
    }
    for (uint32_t e = 0u; e < nv; e++) {
        wl += st->b_vu[e];
        if (st->b_vu[e] > st->b_vc[e]) ov += (st->b_vu[e] - st->b_vc[e]);
    }
    st->b_rtot[0] = (uint32_t)(wl & 0xFFFFFFFFull);
    st->b_rtot[1] = (uint32_t)(wl >> 32);
    st->b_rtot[2] = (uint32_t)(ov & 0xFFFFFFFFull);
    st->b_rtot[3] = (uint32_t)(ov >> 32);
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Baselines (Case 1 HPWL, Case 2 2D Spectral Poisson, Case 5 STA)
// ---------------------------------------------------------------------------

static void build_hpwl_mpsgraph(eda_vs_state *st, MPSGraph *g,
                                NSArray<MPSGraphTensor *> * __strong *ins_out,
                                NSArray<MPSGraphTensor *> * __strong *outs_out)
{
    const NSInteger nc = (NSInteger)st->d_hpwl.n_cells;
    const NSInteger nn = (NSInteger)st->d_hpwl.n_nets;
    const NSInteger k = (NSInteger)EVS_HPWL_KMAX;
    const float gam = st->d_hpwl.gamma;

    MPSGraphTensor *t_cx = [g placeholderWithShape:@[@(nc)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_cy = [g placeholderWithShape:@[@(nc)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_idx = [g placeholderWithShape:@[@(nn * k)] dataType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *t_ox = [g placeholderWithShape:@[@(nn), @(k)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_oy = [g placeholderWithShape:@[@(nn), @(k)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_msk = [g placeholderWithShape:@[@(nn), @(k)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_nw = [g placeholderWithShape:@[@(nn), @1] dataType:MPSDataTypeFloat32 name:nil];

    MPSGraphTensor *c_gam = [g constantWithScalar:(double)gam dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_big = [g constantWithScalar:1.0e20 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_eps = [g constantWithScalar:1.0e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_inv_m = [g subtractionWithPrimaryTensor:c_one secondaryTensor:t_msk name:nil];

    MPSGraphTensor *gx_p = [g reshapeTensor:[g gatherWithUpdatesTensor:t_cx indicesTensor:t_idx axis:0 batchDimensions:0 name:nil]
                                  withShape:@[@(nn), @(k)] name:nil];
    MPSGraphTensor *gy_p = [g reshapeTensor:[g gatherWithUpdatesTensor:t_cy indicesTensor:t_idx axis:0 batchDimensions:0 name:nil]
                                  withShape:@[@(nn), @(k)] name:nil];
    MPSGraphTensor *px = [g additionWithPrimaryTensor:gx_p secondaryTensor:t_ox name:nil];
    MPSGraphTensor *py = [g additionWithPrimaryTensor:gy_p secondaryTensor:t_oy name:nil];

    // Masked max / min per net
    MPSGraphTensor *px_hi = [g subtractionWithPrimaryTensor:px secondaryTensor:[g multiplicationWithPrimaryTensor:c_inv_m secondaryTensor:c_big name:nil] name:nil];
    MPSGraphTensor *px_lo = [g additionWithPrimaryTensor:px secondaryTensor:[g multiplicationWithPrimaryTensor:c_inv_m secondaryTensor:c_big name:nil] name:nil];
    MPSGraphTensor *py_hi = [g subtractionWithPrimaryTensor:py secondaryTensor:[g multiplicationWithPrimaryTensor:c_inv_m secondaryTensor:c_big name:nil] name:nil];
    MPSGraphTensor *py_lo = [g additionWithPrimaryTensor:py secondaryTensor:[g multiplicationWithPrimaryTensor:c_inv_m secondaryTensor:c_big name:nil] name:nil];

    MPSGraphTensor *xmx = [g reductionMaximumWithTensor:px_hi axis:1 name:nil];
    MPSGraphTensor *xmn = [g reductionMinimumWithTensor:px_lo axis:1 name:nil];
    MPSGraphTensor *ymx = [g reductionMaximumWithTensor:py_hi axis:1 name:nil];
    MPSGraphTensor *ymn = [g reductionMinimumWithTensor:py_lo axis:1 name:nil];

    MPSGraphTensor *dxp = [g subtractionWithPrimaryTensor:px secondaryTensor:xmx name:nil];
    MPSGraphTensor *dxm = [g subtractionWithPrimaryTensor:px secondaryTensor:xmn name:nil];
    MPSGraphTensor *dyp = [g subtractionWithPrimaryTensor:py secondaryTensor:ymx name:nil];
    MPSGraphTensor *dym = [g subtractionWithPrimaryTensor:py secondaryTensor:ymn name:nil];

    MPSGraphTensor *epx = [g multiplicationWithPrimaryTensor:[g exponentWithTensor:[g divisionWithPrimaryTensor:dxp secondaryTensor:c_gam name:nil] name:nil] secondaryTensor:t_msk name:nil];
    MPSGraphTensor *emx = [g multiplicationWithPrimaryTensor:[g exponentWithTensor:[g divisionWithPrimaryTensor:[g negativeWithTensor:dxm name:nil] secondaryTensor:c_gam name:nil] name:nil] secondaryTensor:t_msk name:nil];
    MPSGraphTensor *epy = [g multiplicationWithPrimaryTensor:[g exponentWithTensor:[g divisionWithPrimaryTensor:dyp secondaryTensor:c_gam name:nil] name:nil] secondaryTensor:t_msk name:nil];
    MPSGraphTensor *emy = [g multiplicationWithPrimaryTensor:[g exponentWithTensor:[g divisionWithPrimaryTensor:[g negativeWithTensor:dym name:nil] secondaryTensor:c_gam name:nil] name:nil] secondaryTensor:t_msk name:nil];

    MPSGraphTensor *sxp = [g additionWithPrimaryTensor:[g reductionSumWithTensor:epx axis:1 name:nil] secondaryTensor:c_eps name:nil];
    MPSGraphTensor *sxm = [g additionWithPrimaryTensor:[g reductionSumWithTensor:emx axis:1 name:nil] secondaryTensor:c_eps name:nil];
    MPSGraphTensor *syp = [g additionWithPrimaryTensor:[g reductionSumWithTensor:epy axis:1 name:nil] secondaryTensor:c_eps name:nil];
    MPSGraphTensor *sym = [g additionWithPrimaryTensor:[g reductionSumWithTensor:emy axis:1 name:nil] secondaryTensor:c_eps name:nil];

    MPSGraphTensor *muxp = [g divisionWithPrimaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dxp secondaryTensor:epx name:nil] axis:1 name:nil] secondaryTensor:sxp name:nil];
    MPSGraphTensor *muxm = [g divisionWithPrimaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dxm secondaryTensor:emx name:nil] axis:1 name:nil] secondaryTensor:sxm name:nil];
    MPSGraphTensor *muyp = [g divisionWithPrimaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dyp secondaryTensor:epy name:nil] axis:1 name:nil] secondaryTensor:syp name:nil];
    MPSGraphTensor *muym = [g divisionWithPrimaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dym secondaryTensor:emy name:nil] axis:1 name:nil] secondaryTensor:sym name:nil];

    MPSGraphTensor *hx = [g subtractionWithPrimaryTensor:xmx secondaryTensor:xmn name:nil];
    MPSGraphTensor *hy = [g subtractionWithPrimaryTensor:ymx secondaryTensor:ymn name:nil];
    MPSGraphTensor *nh = [g multiplicationWithPrimaryTensor:t_nw secondaryTensor:[g additionWithPrimaryTensor:hx secondaryTensor:hy name:nil] name:nil];
    MPSGraphTensor *ns = [g multiplicationWithPrimaryTensor:t_nw
                                            secondaryTensor:[g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:hx secondaryTensor:muxp name:nil] secondaryTensor:muxm name:nil]
                                                                         secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:hy secondaryTensor:muyp name:nil] secondaryTensor:muym name:nil] name:nil]
                                                       name:nil];
    MPSGraphTensor *tot_h = [g reductionSumWithTensor:nh axes:@[@0, @1] name:nil];
    MPSGraphTensor *tot_s = [g reductionSumWithTensor:ns axes:@[@0, @1] name:nil];
    MPSGraphTensor *tots = [g concatTensors:@[[g reshapeTensor:tot_h withShape:@[@1] name:nil],
                                              [g reshapeTensor:tot_s withShape:@[@1] name:nil]]
                                  dimension:0 name:nil];

    MPSGraphTensor *gxp = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:epx secondaryTensor:sxp name:nil]
                                             secondaryTensor:[g additionWithPrimaryTensor:c_one secondaryTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:dxp secondaryTensor:muxp name:nil] secondaryTensor:c_gam name:nil] name:nil] name:nil];
    MPSGraphTensor *gxm = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:emx secondaryTensor:sxm name:nil]
                                             secondaryTensor:[g subtractionWithPrimaryTensor:c_one secondaryTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:dxm secondaryTensor:muxm name:nil] secondaryTensor:c_gam name:nil] name:nil] name:nil];
    MPSGraphTensor *gyp = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:epy secondaryTensor:syp name:nil]
                                             secondaryTensor:[g additionWithPrimaryTensor:c_one secondaryTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:dyp secondaryTensor:muyp name:nil] secondaryTensor:c_gam name:nil] name:nil] name:nil];
    MPSGraphTensor *gym = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:emy secondaryTensor:sym name:nil]
                                             secondaryTensor:[g subtractionWithPrimaryTensor:c_one secondaryTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:dym secondaryTensor:muym name:nil] secondaryTensor:c_gam name:nil] name:nil] name:nil];

    MPSGraphTensor *ux = [g reshapeTensor:[g multiplicationWithPrimaryTensor:t_nw secondaryTensor:[g subtractionWithPrimaryTensor:gxp secondaryTensor:gxm name:nil] name:nil]
                                withShape:@[@(nn * k)] name:nil];
    MPSGraphTensor *uy = [g reshapeTensor:[g multiplicationWithPrimaryTensor:t_nw secondaryTensor:[g subtractionWithPrimaryTensor:gyp secondaryTensor:gym name:nil] name:nil]
                                withShape:@[@(nn * k)] name:nil];
    MPSGraphTensor *z_nc = [g broadcastTensor:c_zero toShape:@[@(nc)] name:nil];
    MPSGraphTensor *out_gx = [g scatterWithDataTensor:z_nc updatesTensor:ux indicesTensor:t_idx axis:0 mode:MPSGraphScatterModeAdd name:nil];
    MPSGraphTensor *out_gy = [g scatterWithDataTensor:z_nc updatesTensor:uy indicesTensor:t_idx axis:0 mode:MPSGraphScatterModeAdd name:nil];

    *ins_out = @[t_cx, t_cy, t_idx, t_ox, t_oy, t_msk, t_nw];
    *outs_out = @[out_gx, out_gy, tots];
}

// MPSGraph 2D DCT-II -> Neumann Poisson -> 2D IDCT-II + Spectral DST-I (Case 2)
static void build_density_mpsgraph(eda_vs_state *st, MPSGraph *g,
                                   NSArray<MPSGraphTensor *> * __strong *ins_out,
                                   NSArray<MPSGraphTensor *> * __strong *outs_out)
{
    const NSInteger mx = (NSInteger)st->d_dens.mx;
    const NSInteger my = (NSInteger)st->d_dens.my;
    MPSGraphTensor *t_rho = [g placeholderWithShape:@[@(my), @(mx)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_idx_x = [g placeholderWithShape:@[@(mx)] dataType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *t_idx_y = [g placeholderWithShape:@[@(my)] dataType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *t_un_x = [g placeholderWithShape:@[@(mx)] dataType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *t_un_y = [g placeholderWithShape:@[@(my)] dataType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *t_dcx = [g placeholderWithShape:@[@1, @(mx)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_dsx = [g placeholderWithShape:@[@1, @(mx)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_dcy = [g placeholderWithShape:@[@(my), @1] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_dsy = [g placeholderWithShape:@[@(my), @1] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_invlam = [g placeholderWithShape:@[@(my), @(mx)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_revx = [g placeholderWithShape:@[@(mx)] dataType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *t_revy = [g placeholderWithShape:@[@(my)] dataType:MPSDataTypeInt32 name:nil];

    MPSGraphFFTDescriptor *fwd = [MPSGraphFFTDescriptor descriptor];
    fwd.inverse = NO;
    fwd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *inv = [MPSGraphFFTDescriptor descriptor];
    inv.inverse = YES;
    inv.scalingMode = MPSGraphFFTScalingModeSize;
    MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];

    // 1. Row DCT-II via Makhoul length-Mx FFT
    MPSGraphTensor *rx = [g gatherWithUpdatesTensor:t_rho indicesTensor:t_idx_x axis:1 batchDimensions:0 name:nil];
    MPSGraphTensor *fx = [g fastFourierTransformWithTensor:[g complexTensorWithRealTensor:rx imaginaryTensor:[g broadcastTensor:c0 toShape:@[@(my), @(mx)] name:nil] name:nil]
                                                      axes:@[@1] descriptor:fwd name:nil];
    MPSGraphTensor *dx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g realPartOfTensor:fx name:nil] secondaryTensor:t_dcx name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:fx name:nil] secondaryTensor:t_dsx name:nil] name:nil];

    // 2. Col DCT-II via Makhoul length-My FFT
    MPSGraphTensor *ry = [g gatherWithUpdatesTensor:dx indicesTensor:t_idx_y axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *fy = [g fastFourierTransformWithTensor:[g complexTensorWithRealTensor:ry imaginaryTensor:[g broadcastTensor:c0 toShape:@[@(my), @(mx)] name:nil] name:nil]
                                                      axes:@[@0] descriptor:fwd name:nil];
    MPSGraphTensor *dxy = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g realPartOfTensor:fy name:nil] secondaryTensor:t_dcy name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:fy name:nil] secondaryTensor:t_dsy name:nil] name:nil];

    // 3. Poisson solve in spectral domain
    MPSGraphTensor *ph = [g multiplicationWithPrimaryTensor:dxy secondaryTensor:t_invlam name:nil];

    // 4. Col IDCT-II -> ph_xhat
    MPSGraphTensor *ph_ry = [g gatherWithUpdatesTensor:ph indicesTensor:t_revy axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *my_mask = [g castTensor:[g greaterThanWithPrimaryTensor:[g coordinateAlongAxis:0 withShape:@[@(my), @1] name:nil] secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeInt32] name:nil] toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *b_y = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:ph_ry secondaryTensor:my_mask name:nil] name:nil];
    MPSGraphTensor *iy_re = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ph secondaryTensor:t_dcy name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:b_y secondaryTensor:t_dsy name:nil] name:nil];
    MPSGraphTensor *iy_im = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ph secondaryTensor:t_dsy name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:b_y secondaryTensor:t_dcy name:nil] name:nil];
    MPSGraphTensor *iy_f = [g fastFourierTransformWithTensor:[g complexTensorWithRealTensor:iy_re imaginaryTensor:iy_im name:nil]
                                                        axes:@[@0] descriptor:inv name:nil];
    MPSGraphTensor *ph_x = [g gatherWithUpdatesTensor:[g realPartOfTensor:iy_f name:nil] indicesTensor:t_un_y axis:0 batchDimensions:0 name:nil];

    // 5. Row IDCT-II -> phi
    MPSGraphTensor *ph_rx = [g gatherWithUpdatesTensor:ph_x indicesTensor:t_revx axis:1 batchDimensions:0 name:nil];
    MPSGraphTensor *mx_mask = [g castTensor:[g greaterThanWithPrimaryTensor:[g coordinateAlongAxis:1 withShape:@[@1, @(mx)] name:nil] secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeInt32] name:nil] toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *b_x = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:ph_rx secondaryTensor:mx_mask name:nil] name:nil];
    MPSGraphTensor *ix_re = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ph_x secondaryTensor:t_dcx name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:b_x secondaryTensor:t_dsx name:nil] name:nil];
    MPSGraphTensor *ix_im = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ph_x secondaryTensor:t_dsx name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:b_x secondaryTensor:t_dcx name:nil] name:nil];
    MPSGraphTensor *ix_f = [g fastFourierTransformWithTensor:[g complexTensorWithRealTensor:ix_re imaginaryTensor:ix_im name:nil]
                                                        axes:@[@1] descriptor:inv name:nil];
    MPSGraphTensor *phi = [g gatherWithUpdatesTensor:[g realPartOfTensor:ix_f name:nil] indicesTensor:t_un_x axis:1 batchDimensions:0 name:nil];

    // 6. Exact staggered Ex = -(phi[:, 1:] - phi[:, :-1]) / bx and Ey = -(phi[1:, :] - phi[:-1, :]) / by
    MPSGraphTensor *inv_bx = [g constantWithScalar:-(double)mx / (double)st->d_dens.die_w dataType:MPSDataTypeFloat32];
    MPSGraphTensor *inv_by = [g constantWithScalar:-(double)my / (double)st->d_dens.die_h dataType:MPSDataTypeFloat32];
    MPSGraphTensor *p_x0 = [g sliceTensor:phi dimension:1 start:0 length:mx - 1 name:nil];
    MPSGraphTensor *p_x1 = [g sliceTensor:phi dimension:1 start:1 length:mx - 1 name:nil];
    MPSGraphTensor *ex_in = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:p_x1 secondaryTensor:p_x0 name:nil] secondaryTensor:inv_bx name:nil];
    MPSGraphTensor *ex = [g concatTensors:@[ex_in, [g broadcastTensor:c0 toShape:@[@(my), @1] name:nil]] dimension:1 name:nil];

    MPSGraphTensor *p_y0 = [g sliceTensor:phi dimension:0 start:0 length:my - 1 name:nil];
    MPSGraphTensor *p_y1 = [g sliceTensor:phi dimension:0 start:1 length:my - 1 name:nil];
    MPSGraphTensor *ey_in = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:p_y1 secondaryTensor:p_y0 name:nil] secondaryTensor:inv_by name:nil];
    MPSGraphTensor *ey = [g concatTensors:@[ey_in, [g broadcastTensor:c0 toShape:@[@1, @(mx)] name:nil]] dimension:0 name:nil];

    *ins_out = @[t_rho, t_idx_x, t_idx_y, t_un_x, t_un_y, t_dcx, t_dsx, t_dcy,
                 t_dsy, t_invlam, t_revx, t_revy];
    *outs_out = @[phi, ex, ey];
}

// MPSGraph 16-level 2-fanin / 2-fanout Multi-Corner STA (Case 5)
static void build_sta_mpsgraph(eda_vs_state *st, MPSGraph *g,
                               NSArray<MPSGraphTensor *> * __strong *ins_out,
                               NSArray<MPSGraphTensor *> * __strong *outs_out)
{
    const NSInteger nc = (NSInteger)st->d_sta.n_corners;
    const NSInteger nl = (NSInteger)st->d_sta.n_levels;
    const NSInteger per_l = (NSInteger)(st->d_sta.n_pins / st->d_sta.n_levels);

    // Precomputed per-level arc source/dest indices & corner-scaled delays:
    // fwd_src: [nl - 1, per_l, 2] int32 (within previous level 0..per_l-1)
    // bwd_dst: [nl - 1, per_l, 2] int32 (within next level 0..per_l-1)
    // dmax_f, dmin_f: [nl - 1, nc, per_l, 2] float32
    // dmax_b, dmin_b: [nl - 1, nc, per_l, 2] float32
    // rbase, hbase: [nc, 1] float32
    MPSGraphTensor *t_fsrc = [g placeholderWithShape:@[@(nl - 1), @(per_l * 2)] dataType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *t_bdst = [g placeholderWithShape:@[@(nl - 1), @(per_l * 2)] dataType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *t_dfmax = [g placeholderWithShape:@[@(nl - 1), @(nc), @(per_l), @2] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_dfmin = [g placeholderWithShape:@[@(nl - 1), @(nc), @(per_l), @2] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_dbmax = [g placeholderWithShape:@[@(nl - 1), @(nc), @(per_l), @2] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_dbmin = [g placeholderWithShape:@[@(nl - 1), @(nc), @(per_l), @2] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_rbase = [g placeholderWithShape:@[@(nc), @1] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *t_hbase = [g placeholderWithShape:@[@(nc), @1] dataType:MPSDataTypeFloat32 name:nil];

    MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    NSMutableArray<MPSGraphTensor *> *al_lv = [NSMutableArray arrayWithCapacity:(NSUInteger)nl];
    NSMutableArray<MPSGraphTensor *> *ae_lv = [NSMutableArray arrayWithCapacity:(NSUInteger)nl];
    [al_lv addObject:[g broadcastTensor:c0 toShape:@[@(nc), @(per_l)] name:nil]];
    [ae_lv addObject:[g broadcastTensor:c0 toShape:@[@(nc), @(per_l)] name:nil]];

    for (NSInteger l = 0; l < nl - 1; l++) {
        MPSGraphTensor *idx = [g squeezeTensor:[g sliceTensor:t_fsrc dimension:0 start:l length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *dm = [g squeezeTensor:[g sliceTensor:t_dfmax dimension:0 start:l length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *dn = [g squeezeTensor:[g sliceTensor:t_dfmin dimension:0 start:l length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *gl = [g reshapeTensor:[g gatherWithUpdatesTensor:al_lv[(NSUInteger)l] indicesTensor:idx axis:1 batchDimensions:0 name:nil]
                                    withShape:@[@(nc), @(per_l), @2] name:nil];
        MPSGraphTensor *ge = [g reshapeTensor:[g gatherWithUpdatesTensor:ae_lv[(NSUInteger)l] indicesTensor:idx axis:1 batchDimensions:0 name:nil]
                                    withShape:@[@(nc), @(per_l), @2] name:nil];
        [al_lv addObject:[g squeezeTensor:[g reductionMaximumWithTensor:[g additionWithPrimaryTensor:gl secondaryTensor:dm name:nil] axis:2 name:nil] axis:2 name:nil]];
        [ae_lv addObject:[g squeezeTensor:[g reductionMinimumWithTensor:[g additionWithPrimaryTensor:ge secondaryTensor:dn name:nil] axis:2 name:nil] axis:2 name:nil]];
    }

    NSMutableArray<MPSGraphTensor *> *rl_lv = [NSMutableArray arrayWithCapacity:(NSUInteger)nl];
    NSMutableArray<MPSGraphTensor *> *re_lv = [NSMutableArray arrayWithCapacity:(NSUInteger)nl];
    for (NSInteger l = 0; l < nl; l++) { [rl_lv addObject:c0]; [re_lv addObject:c0]; }
    rl_lv[(NSUInteger)(nl - 1)] = [g broadcastTensor:t_rbase toShape:@[@(nc), @(per_l)] name:nil];
    re_lv[(NSUInteger)(nl - 1)] = [g broadcastTensor:t_hbase toShape:@[@(nc), @(per_l)] name:nil];

    for (NSInteger l = nl - 2; l >= 0; l--) {
        MPSGraphTensor *idx = [g squeezeTensor:[g sliceTensor:t_bdst dimension:0 start:l length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *dm = [g squeezeTensor:[g sliceTensor:t_dbmax dimension:0 start:l length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *dn = [g squeezeTensor:[g sliceTensor:t_dbmin dimension:0 start:l length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *gl = [g reshapeTensor:[g gatherWithUpdatesTensor:rl_lv[(NSUInteger)(l + 1)] indicesTensor:idx axis:1 batchDimensions:0 name:nil]
                                    withShape:@[@(nc), @(per_l), @2] name:nil];
        MPSGraphTensor *ge = [g reshapeTensor:[g gatherWithUpdatesTensor:re_lv[(NSUInteger)(l + 1)] indicesTensor:idx axis:1 batchDimensions:0 name:nil]
                                    withShape:@[@(nc), @(per_l), @2] name:nil];
        rl_lv[(NSUInteger)l] = [g squeezeTensor:[g reductionMinimumWithTensor:[g subtractionWithPrimaryTensor:gl secondaryTensor:dm name:nil] axis:2 name:nil] axis:2 name:nil];
        re_lv[(NSUInteger)l] = [g squeezeTensor:[g reductionMaximumWithTensor:[g subtractionWithPrimaryTensor:ge secondaryTensor:dn name:nil] axis:2 name:nil] axis:2 name:nil];
    }

    MPSGraphTensor *al_all = [g concatTensors:al_lv dimension:1 name:nil];
    MPSGraphTensor *ae_all = [g concatTensors:ae_lv dimension:1 name:nil];
    MPSGraphTensor *rl_all = [g concatTensors:rl_lv dimension:1 name:nil];
    MPSGraphTensor *re_all = [g concatTensors:re_lv dimension:1 name:nil];
    MPSGraphTensor *ss = [g subtractionWithPrimaryTensor:rl_all secondaryTensor:al_all name:nil];
    MPSGraphTensor *sh = [g subtractionWithPrimaryTensor:ae_all secondaryTensor:re_all name:nil];

    MPSGraphTensor *ws = [g reductionMinimumWithTensor:ss axis:1 name:nil];
    MPSGraphTensor *ts = [g reductionSumWithTensor:[g minimumWithPrimaryTensor:ss secondaryTensor:c0 name:nil] axis:1 name:nil];
    MPSGraphTensor *wh = [g reductionMinimumWithTensor:sh axis:1 name:nil];
    MPSGraphTensor *th = [g reductionSumWithTensor:[g minimumWithPrimaryTensor:sh secondaryTensor:c0 name:nil] axis:1 name:nil];
    MPSGraphTensor *cm = [g concatTensors:@[ws, ts, wh, th] dimension:1 name:nil];

    *ins_out = @[t_fsrc, t_bdst, t_dfmax, t_dfmin, t_dbmax, t_dbmin, t_rbase, t_hbase];
    *outs_out = @[ss, sh, cm];
}

static void evs_compile_mpsg_execs(eda_vs_state *st)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *f1 = [NSMutableDictionary dictionary];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *f0 = [NSMutableDictionary dictionary];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *m_in1 = [NSMutableDictionary dictionary];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *m_in0 = [NSMutableDictionary dictionary];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *m_out1 = [NSMutableDictionary dictionary];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *m_out0 = [NSMutableDictionary dictionary];
    for (NSUInteger i = 0u; i < st->mg_ins_l1.count; i++) {
        MPSGraphShapedType *st_t = [[MPSGraphShapedType alloc] initWithShape:st->mg_td_ins[i].shape dataType:st->mg_td_ins[i].dataType];
        f1[st->mg_ins_l1[i]] = st_t;
        f0[st->mg_ins_l0[i]] = st_t;
        m_in1[st->mg_ins_l1[i]] = st->mg_td_ins[i];
        m_in0[st->mg_ins_l0[i]] = st->mg_td_ins[i];
    }
    for (NSUInteger i = 0u; i < st->mg_outs_l1.count; i++) {
        m_out1[st->mg_outs_l1[i]] = st->mg_td_outs[i];
        m_out0[st->mg_outs_l0[i]] = st->mg_td_outs[i];
    }
    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    st->mg_ex_l1 = [st->mg_l1 compileWithDevice:st->mg_dev feeds:f1 targetTensors:st->mg_outs_l1 targetOperations:nil compilationDescriptor:cd1];
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->mg_ex_l0 = [st->mg_l0 compileWithDevice:st->mg_dev feeds:f0 targetTensors:st->mg_outs_l0 targetOperations:nil compilationDescriptor:cd0];

    if (st->mg_ex_l1 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ia = [NSMutableArray array];
        NSMutableArray<MPSGraphTensorData *> *oa = [NSMutableArray array];
        for (MPSGraphTensor *t in st->mg_ex_l1.feedTensors) {
            if (m_in1[t]) [ia addObject:m_in1[t]];
        }
        for (MPSGraphTensor *t in st->mg_ex_l1.targetTensors) {
            if (m_out1[t]) [oa addObject:m_out1[t]];
        }
        if (ia.count == st->mg_ex_l1.feedTensors.count && oa.count == st->mg_ex_l1.targetTensors.count) {
            st->mg_ex_ins_l1 = ia;
            st->mg_ex_outs_l1 = oa;
        } else {
            st->mg_ex_l1 = nil;
        }
    }
    if (st->mg_ex_l0 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ia = [NSMutableArray array];
        NSMutableArray<MPSGraphTensorData *> *oa = [NSMutableArray array];
        for (MPSGraphTensor *t in st->mg_ex_l0.feedTensors) {
            if (m_in0[t]) [ia addObject:m_in0[t]];
        }
        for (MPSGraphTensor *t in st->mg_ex_l0.targetTensors) {
            if (m_out0[t]) [oa addObject:m_out0[t]];
        }
        if (ia.count == st->mg_ex_l0.feedTensors.count && oa.count == st->mg_ex_l0.targetTensors.count) {
            st->mg_ex_ins_l0 = ia;
            st->mg_ex_outs_l0 = oa;
        } else {
            st->mg_ex_l0 = nil;
        }
    }
}

static bm_status run_mpsgraph_cand(eda_vs_state *st, evs_cand c)
{
    const int use_ev = (c == EC_MPSG_EX_L1_EV || c == EC_MPSG_EX_L0_EV ||
                        c == EC_MPSG_L1_EV || c == EC_MPSG_L0_EV);
    const int is_ex = (c == EC_MPSG_EX_L1 || c == EC_MPSG_EX_L1_EV ||
                       c == EC_MPSG_EX_L0 || c == EC_MPSG_EX_L0_EV);
    const int is_l1 = (c == EC_MPSG_EX_L1 || c == EC_MPSG_EX_L1_EV ||
                       c == EC_MPSG_L1 || c == EC_MPSG_L1_EV);
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_evs_queue];
        if (mcb == nil) return BM_ERR_METAL;
        if (is_ex) {
            MPSGraphExecutable *ex = is_l1 ? st->mg_ex_l1 : st->mg_ex_l0;
            NSArray<MPSGraphTensorData *> *ex_in = is_l1 ? st->mg_ex_ins_l1 : st->mg_ex_ins_l0;
            NSArray<MPSGraphTensorData *> *ex_out = is_l1 ? st->mg_ex_outs_l1 : st->mg_ex_outs_l0;
            if (ex == nil || ex_in == nil || ex_out == nil) return BM_ERR_METAL;
            [ex encodeToCommandBuffer:mcb
                          inputsArray:ex_in
                         resultsArray:ex_out
                  executionDescriptor:nil];
        } else {
            MPSGraph *g = is_l1 ? st->mg_l1 : st->mg_l0;
            NSArray<MPSGraphTensor *> *ins = is_l1 ? st->mg_ins_l1 : st->mg_ins_l0;
            NSArray<MPSGraphTensor *> *outs = is_l1 ? st->mg_outs_l1 : st->mg_outs_l0;
            if (g == nil) return BM_ERR_METAL;
            NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds =
                [NSMutableDictionary dictionaryWithCapacity:ins.count];
            for (NSUInteger i = 0u; i < ins.count; i++) feeds[ins[i]] = st->mg_td_ins[i];
            NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res =
                [NSMutableDictionary dictionaryWithCapacity:outs.count];
            for (NSUInteger i = 0u; i < outs.count; i++) res[outs[i]] = st->mg_td_outs[i];
            MPSGraphExecutionDescriptor *ed = [[MPSGraphExecutionDescriptor alloc] init];
            MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
            cd.optimizationLevel = is_l1 ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
            ed.compilationDescriptor = cd;
            [g encodeToCommandBuffer:mcb
                               feeds:feeds
                    targetOperations:nil
                   resultsDictionary:res
                 executionDescriptor:ed];
        }
        return wait_cb_evs(mcb.commandBuffer, use_ev);
    }
}

// ---------------------------------------------------------------------------
// Dispatch, Timing Sample, Corruption & Full-Output Verification
// ---------------------------------------------------------------------------

static bm_status run_ours_once(eda_vs_state *st)
{
    switch (st->kind) {
    case EVS_HPWL:
        return bm_gpu_eda_hpwl_grad_f32(
            st->ours_ctx, &st->d_hpwl, (__bridge void *)st->m_np,
            (__bridge void *)st->m_pc, (__bridge void *)st->m_ox,
            (__bridge void *)st->m_oy, (__bridge void *)st->m_nw,
            (__bridge void *)st->m_cx, (__bridge void *)st->m_cy,
            (__bridge void *)st->m_gx, (__bridge void *)st->m_gy, NULL, NULL,
            (__bridge void *)st->m_tot, NULL, NULL);
    case EVS_DENSITY:
        return bm_gpu_eda_density_efield_f32(
            st->ours_ctx, &st->d_dens, (__bridge void *)st->m_cx,
            (__bridge void *)st->m_cy, (__bridge void *)st->m_cw,
            (__bridge void *)st->m_ch, NULL, (__bridge void *)st->m_rho,
            (__bridge void *)st->m_phi, (__bridge void *)st->m_ex,
            (__bridge void *)st->m_ey, (__bridge void *)st->m_fx,
            (__bridge void *)st->m_fy, (__bridge void *)st->m_tot, NULL, NULL);
    case EVS_PLACE:
        return bm_gpu_eda_place_step_f32(
            st->ours_ctx, &st->d_place, (__bridge void *)st->m_np,
            (__bridge void *)st->m_pc, (__bridge void *)st->m_ox,
            (__bridge void *)st->m_oy, (__bridge void *)st->m_nw,
            (__bridge void *)st->m_cx, (__bridge void *)st->m_cy,
            (__bridge void *)st->m_cw, (__bridge void *)st->m_ch, NULL,
            (__bridge void *)st->m_xo, (__bridge void *)st->m_yo,
            (__bridge void *)st->m_met, NULL, NULL);
    case EVS_LEGALIZE:
        return bm_gpu_eda_legalize_rows_f32(
            st->ours_ctx, &st->d_leg, (__bridge void *)st->m_rp,
            (__bridge void *)st->m_rb, (__bridge void *)st->m_xi,
            (__bridge void *)st->m_cw, (__bridge void *)st->m_cwt,
            (__bridge void *)st->m_xo, (__bridge void *)st->m_tot, NULL, NULL);
    case EVS_STA:
        return bm_gpu_eda_sta_propagate_f32(
            st->ours_ctx, &st->d_sta, (__bridge void *)st->m_lp,
            (__bridge void *)st->m_lpin, (__bridge void *)st->m_ip,
            (__bridge void *)st->m_is, (__bridge void *)st->m_op,
            (__bridge void *)st->m_od, (__bridge void *)st->m_oe,
            (__bridge void *)st->m_arcs, (__bridge void *)st->m_crns,
            (__bridge void *)st->m_slew, NULL, NULL, NULL, NULL, NULL, NULL,
            NULL, NULL, (__bridge void *)st->m_ss, (__bridge void *)st->m_sh,
            (__bridge void *)st->m_cm, NULL, NULL);
    case EVS_ROUTE:
        return bm_gpu_eda_global_route_u32(
            st->ours_ctx, &st->d_route, (__bridge void *)st->m_rnets,
            (__bridge void *)st->m_hc, (__bridge void *)st->m_vc,
            (__bridge void *)st->m_hu, (__bridge void *)st->m_vu,
            (__bridge void *)st->m_rpaths, (__bridge void *)st->m_tot, NULL,
            NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(eda_vs_state *st, evs_cand c)
{
    switch (st->kind) {
    case EVS_HPWL:
        if (c == EC_GCD10) {
            base_hpwl_run_gcd(st, st->b_cx, st->b_cy, st->b_gx, st->b_gy, st->b_tot, 0);
            return BM_OK;
        }
        if (c == EC_VFORCE_GCD10) {
            base_hpwl_run_gcd(st, st->b_cx, st->b_cy, st->b_gx, st->b_gy, st->b_tot, 1);
            return BM_OK;
        }
        return run_mpsgraph_cand(st, c);
    case EVS_DENSITY:
        if (c == EC_VDSP_GCD10) {
            base_density_run_vdsp(st, st->b_cx, st->b_cy, st->b_cw, st->b_ch,
                                  st->b_rho, st->b_phi, st->b_ex, st->b_ey,
                                  st->b_fx, st->b_fy, st->b_tot);
            return BM_OK;
        }
        // MPSGraph 2D spectral solve on shared rho -> phi, ex, ey + 10-core GCD deposit & gather
        base_density_deposit_gcd(st, st->b_cx, st->b_cy, st->b_cw, st->b_ch,
                                 (float *)st->mg_b0.contents);
        {
            bm_status ms = run_mpsgraph_cand(st, c);
            if (ms != BM_OK) return ms;
        }
        base_density_gather_gcd(st, st->b_cx, st->b_cy, st->b_cw, st->b_ch,
                                (const float *)st->mg_o1.contents,
                                (const float *)st->mg_o2.contents, st->b_fx,
                                st->b_fy);
        {
            const float *rh = (const float *)st->mg_b0.contents;
            const float *ph = (const float *)st->mg_o0.contents;
            const uint32_t nb = st->d_dens.mx * st->d_dens.my;
            const double bx = (double)st->d_dens.die_w / st->d_dens.mx;
            const double by = (double)st->d_dens.die_h / st->d_dens.my;
            const double ba = bx * by, td = st->d_dens.target_density;
            double es = 0.0, oa = 0.0, mr = 0.0, ca = 0.0;
            for (uint32_t k = 0u; k < nb; k++) {
                es += (double)rh[k] * ph[k];
                if (rh[k] > td) oa += ((double)rh[k] - td) * ba;
                if (rh[k] > mr) mr = rh[k];
            }
            for (uint32_t i = 0u; i < st->d_dens.n_cells; i++) ca += (double)st->b_cw[i] * st->b_ch[i];
            st->b_tot[0] = (float)(0.5 * ba * es);
            st->b_tot[1] = (float)oa;
            st->b_tot[2] = ca > 0.0 ? (float)(oa / ca) : 0.0f;
            st->b_tot[3] = (float)mr;
        }
        return BM_OK;
    case EVS_PLACE:
        base_place_run_gcd(st, c == EC_VDSP_VFORCE_GCD10 ? 1 : 0);
        return BM_OK;
    case EVS_LEGALIZE:
        base_legalize_run_gcd(st);
        return BM_OK;
    case EVS_STA:
        if (c == EC_GCD10) {
            base_sta_run_gcd(st);
            return BM_OK;
        }
        return run_mpsgraph_cand(st, c);
    case EVS_ROUTE:
        base_route_run_gcd(st);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status eda_vs_sample(void *state, int side, uint32_t calls,
                               uint64_t *ns)
{
    eda_vs_state *st = (eda_vs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status ms = (side == VS_OURS) ? run_ours_once(st)
                                         : run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static int is_mpsg_cand(evs_cand c) { return c >= EC_MPSG_EX_L1; }

static void corrupt_side(eda_vs_state *st, int side, evs_cand c)
{
    if (side == VS_OURS) {
        switch (st->kind) {
        case EVS_HPWL: ((float *)st->m_gx.contents)[0] = NAN; break;
        case EVS_DENSITY: ((float *)st->m_fx.contents)[0] = NAN; break;
        case EVS_PLACE: ((float *)st->m_xo.contents)[0] = NAN; break;
        case EVS_LEGALIZE: ((float *)st->m_xo.contents)[0] = NAN; break;
        case EVS_STA: ((float *)st->m_ss.contents)[0] = NAN; break;
        case EVS_ROUTE: ((uint32_t *)st->m_hu.contents)[0] ^= 0x7FFFFFFFu; break;
        }
    } else {
        switch (st->kind) {
        case EVS_HPWL:
            if (is_mpsg_cand(c)) ((float *)st->mg_o0.contents)[0] = NAN;
            else st->b_gx[0] = NAN;
            break;
        case EVS_DENSITY: st->b_fx[0] = NAN; break;
        case EVS_PLACE: st->b_xo[0] = NAN; break;
        case EVS_LEGALIZE: st->b_xo[0] = NAN; break;
        case EVS_STA:
            if (is_mpsg_cand(c)) ((float *)st->mg_o0.contents)[0] = NAN;
            else st->b_ss[0] = NAN;
            break;
        case EVS_ROUTE: st->b_hu[0] ^= 0x7FFFFFFFu; break;
        }
    }
}

static double evs_rel_l2(const float *a, const float *b, size_t n, int *nonfin)
{
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            *nonfin = 1;
            return 1.0;
        }
        const double d = (double)a[i] - (double)b[i];
        e2 += d * d;
        r2 += (double)b[i] * (double)b[i];
    }
    return sqrt(e2) / (sqrt(r2) + 1.0e-30);
}

// Verifies 100% of every output buffer against our independent reference arrays
// (which are populated via base_hpwl_run_gcd / base_density_run_vdsp / etc.
// BEFORE any corruption or candidate overwriting, OR verified directly via
// analytical/exact invariants + full cross-check).
static int verify_side(eda_vs_state *st, int side, evs_cand c,
                       const float *ref0, const float *ref1, const float *ref2,
                       const uint32_t *uref0, const uint32_t *uref1,
                       char *msg, size_t msz)
{
    int nf = 0;
    switch (st->kind) {
    case EVS_HPWL: {
        const float *gx = (side == VS_OURS)
                              ? (const float *)st->m_gx.contents
                              : (is_mpsg_cand(c) ? (const float *)st->mg_o0.contents : st->b_gx);
        const float *gy = (side == VS_OURS)
                              ? (const float *)st->m_gy.contents
                              : (is_mpsg_cand(c) ? (const float *)st->mg_o1.contents : st->b_gy);
        const float *tot = (side == VS_OURS)
                               ? (const float *)st->m_tot.contents
                               : (is_mpsg_cand(c) ? (const float *)st->mg_o2.contents : st->b_tot);
        const double rx = evs_rel_l2(gx, ref0, st->d_hpwl.n_cells, &nf);
        const double ry = evs_rel_l2(gy, ref1, st->d_hpwl.n_cells, &nf);
        const double rt = evs_rel_l2(tot, ref2, 2u, &nf);
        const int ok = !nf && rx < 5e-4 && ry < 5e-4 && rt < 5e-4;
        snprintf(msg, msz, "rel_l2=(%.2e,%.2e) tot=%.2e%s", rx, ry, rt,
                 nf ? " NONFIN" : "");
        return ok;
    }
    case EVS_DENSITY: {
        const float *fx = (side == VS_OURS) ? (const float *)st->m_fx.contents : st->b_fx;
        const float *fy = (side == VS_OURS) ? (const float *)st->m_fy.contents : st->b_fy;
        const float *tot = (side == VS_OURS) ? (const float *)st->m_tot.contents : st->b_tot;
        const double rx = evs_rel_l2(fx, ref0, st->d_dens.n_cells, &nf);
        const double ry = evs_rel_l2(fy, ref1, st->d_dens.n_cells, &nf);
        const double rt = evs_rel_l2(tot, ref2, 4u, &nf);
        const int ok = !nf && rx < 5e-4 && ry < 5e-4 && rt < 5e-4;
        snprintf(msg, msz, "force_l2=(%.2e,%.2e) tot=%.2e%s", rx, ry, rt,
                 nf ? " NONFIN" : "");
        return ok;
    }
    case EVS_PLACE: {
        const float *xo = (side == VS_OURS) ? (const float *)st->m_xo.contents : st->b_xo;
        const float *yo = (side == VS_OURS) ? (const float *)st->m_yo.contents : st->b_yo;
        const float *met = (side == VS_OURS) ? (const float *)st->m_met.contents : st->b_met;
        const double rx = evs_rel_l2(xo, ref0, st->d_place.n_cells, &nf);
        const double ry = evs_rel_l2(yo, ref1, st->d_place.n_cells, &nf);
        const double rm = evs_rel_l2(met, ref2, 4u, &nf);
        int oob = 0;
        for (uint32_t i = 0u; i < st->d_place.n_cells; i++) {
            if (!isfinite(xo[i]) || !isfinite(yo[i]) || xo[i] < 0.0f ||
                yo[i] < 0.0f || xo[i] > st->d_place.die_w - st->b_cw[i] + 1e-3f ||
                yo[i] > st->d_place.die_h - st->b_ch[i] + 1e-3f) {
                oob++;
            }
        }
        const int ok = !nf && oob == 0 && rx < 5e-3 && ry < 5e-3 && rm < 5e-3;
        snprintf(msg, msz, "pos_l2=(%.2e,%.2e) met=%.2e oob=%d%s", rx, ry, rm,
                 oob, nf ? " NONFIN" : "");
        return ok;
    }
    case EVS_LEGALIZE: {
        const float *xo = (side == VS_OURS) ? (const float *)st->m_xo.contents : st->b_xo;
        const float *tot = (side == VS_OURS) ? (const float *)st->m_tot.contents : st->b_tot;
        const double rx = evs_rel_l2(xo, ref0, st->d_leg.n_cells, &nf);
        const double rt = evs_rel_l2(tot, ref2, 3u, &nf);
        int bad = 0;
        for (uint32_t r = 0u; r < st->d_leg.n_rows; r++) {
            const float x0 = st->b_rb[2u * r], x1 = st->b_rb[2u * r + 1u];
            for (uint32_t k = st->b_rp[r]; k < st->b_rp[r + 1u]; k++) {
                if (!isfinite(xo[k]) || xo[k] < x0 || xo[k] + st->b_cw[k] > x1) bad++;
                if (k + 1u < st->b_rp[r + 1u] && xo[k] + st->b_cw[k] > xo[k + 1u]) bad++;
            }
        }
        const int ok = !nf && bad == 0 && rx < 5e-4 && rt < 5e-4;
        snprintf(msg, msz, "x_l2=%.2e tot=%.2e viol=%d%s", rx, rt, bad,
                 nf ? " NONFIN" : "");
        return ok;
    }
    case EVS_STA: {
        const size_t ncp = (size_t)st->d_sta.n_corners * st->d_sta.n_pins;
        const float *ss = (side == VS_OURS)
                              ? (const float *)st->m_ss.contents
                              : (is_mpsg_cand(c) ? (const float *)st->mg_o0.contents : st->b_ss);
        const float *sh = (side == VS_OURS)
                              ? (const float *)st->m_sh.contents
                              : (is_mpsg_cand(c) ? (const float *)st->mg_o1.contents : st->b_sh);
        const float *cm = (side == VS_OURS)
                              ? (const float *)st->m_cm.contents
                              : (is_mpsg_cand(c) ? (const float *)st->mg_o2.contents : st->b_cm);
        const double rs = evs_rel_l2(ss, ref0, ncp, &nf);
        const double rh = evs_rel_l2(sh, ref1, ncp, &nf);
        const double rc = evs_rel_l2(cm, ref2, (size_t)st->d_sta.n_corners * 4u, &nf);
        const int ok = !nf && rs < 5e-4 && rh < 5e-4 && rc < 5e-4;
        snprintf(msg, msz, "slk_l2=(%.2e,%.2e) cm=%.2e%s", rs, rh, rc,
                 nf ? " NONFIN" : "");
        return ok;
    }
    case EVS_ROUTE: {
        const uint32_t nh = st->d_route.gy * (st->d_route.gx - 1u);
        const uint32_t nv = (st->d_route.gy - 1u) * st->d_route.gx;
        const uint32_t *hu = (side == VS_OURS) ? (const uint32_t *)st->m_hu.contents : st->b_hu;
        const uint32_t *vu = (side == VS_OURS) ? (const uint32_t *)st->m_vu.contents : st->b_vu;
        const bm_eda_route_path *ps =
            (side == VS_OURS) ? (const bm_eda_route_path *)st->m_rpaths.contents
                              : st->b_rpaths;
        const uint32_t *tot = (side == VS_OURS) ? (const uint32_t *)st->m_tot.contents : st->b_rtot;
        uint64_t mis_h = 0ull, mis_v = 0ull, sum_len = 0ull, sum_u = 0ull;
        for (uint32_t e = 0u; e < nh; e++) {
            if (hu[e] != uref0[e]) mis_h++;
            sum_u += hu[e];
        }
        for (uint32_t e = 0u; e < nv; e++) {
            if (vu[e] != uref1[e]) mis_v++;
            sum_u += vu[e];
        }
        for (uint32_t i = 0u; i < st->d_route.n_nets; i++) sum_len += ps[i].length;
        const uint64_t twl = ((uint64_t)tot[1] << 32) | tot[0];
        const int ok = (mis_h == 0ull && mis_v == 0ull && sum_u == sum_len && twl == sum_len);
        snprintf(msg, msz, "mis=(%llu,%llu) wl=%llu",
                 (unsigned long long)mis_h, (unsigned long long)mis_v,
                 (unsigned long long)twl);
        return ok;
    }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Public Entry: vs_eda_prepare
// ---------------------------------------------------------------------------

bm_status vs_eda_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (!request || !pair || !request->name) {
        snprintf(message, message_size, "invalid vs_eda request");
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);
    for (int i = 0; i < request->dim_count; i++) {
        if (request->dims[i] == 0ull ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
            snprintf(message, message_size, "dimension out of range");
            return BM_ERR_RANGE;
        }
    }

    evs_case kind;
    bm_eda_mode ours_mode = BM_EDA_GPU;
    if (strcmp(request->name, "eda.hetero.hpwl_grad.f32") == 0) {
        kind = EVS_HPWL; ours_mode = BM_EDA_HETERO;
        if (request->dim_count != 2) return BM_ERR_ARG;
    } else if (strcmp(request->name, "gpu.eda.density_efield.f32") == 0) {
        kind = EVS_DENSITY; ours_mode = BM_EDA_GPU;
        if (request->dim_count != 2) return BM_ERR_ARG;
    } else if (strcmp(request->name, "gpu.eda.place_step.f32") == 0) {
        kind = EVS_PLACE; ours_mode = BM_EDA_GPU;
        if (request->dim_count != 3) return BM_ERR_ARG;
    } else if (strcmp(request->name, "eda.hetero.legalize.f32") == 0) {
        kind = EVS_LEGALIZE; ours_mode = BM_EDA_HETERO;
        if (request->dim_count != 2) return BM_ERR_ARG;
    } else if (strcmp(request->name, "eda.hetero.sta_propagate.f32") == 0) {
        kind = EVS_STA; ours_mode = BM_EDA_HETERO;
        if (request->dim_count != 2) return BM_ERR_ARG;
    } else if (strcmp(request->name, "gpu.eda.global_route.u32") == 0) {
        kind = EVS_ROUTE; ours_mode = BM_EDA_GPU;
        if (request->dim_count != 2) return BM_ERR_ARG;
    } else {
        snprintf(message, message_size, "unknown eda vs case %s", request->name);
        return BM_ERR_ARG;
    }

    bm_status ms = open_evs_metal(message, message_size);
    if (ms != BM_OK) return ms;

    eda_vs_state *st = (eda_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "out of memory");
        return BM_ERR_MEMORY;
    }
    st->kind = kind;
    st->q_gcd = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    ms = bm_gpu_eda_create((__bridge void *)g_evs_dev,
                           (__bridge void *)g_evs_queue, ours_mode,
                           &st->ours_ctx, message, message_size);
    if (ms != BM_OK) {
        eda_vs_release(st);
        return ms;
    }

    uint64_t seed = 0xeda164001ull + (uint64_t)kind * 9973ull;
    double bytes = 0.0, flops = 0.0;
    evs_cand cands[12];
    int ncands = 0;

    float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL;
    uint32_t *uref0 = NULL, *uref1 = NULL;

    @autoreleasepool {
        if (kind == EVS_HPWL) {
            const uint32_t nc = (uint32_t)request->dims[0];
            const uint32_t nn = (uint32_t)request->dims[1];
            if (nc > BM_EDA_MAX_CELLS || nn > BM_EDA_MAX_NETS) {
                snprintf(message, message_size, "HPWL dims exceed limit");
                eda_vs_release(st); return BM_ERR_RANGE;
            }
            const uint64_t max_pins = (uint64_t)nn * EVS_HPWL_KMAX;
            const uint64_t est =
                (uint64_t)nc * 4ull * (26ull + 2ull * EVS_PARTS) +
                max_pins * 28ull + (uint64_t)nn * 24ull;
            if (est > EVS_MAX_MEM_BYTES || max_pins > BM_EDA_MAX_PINS) {
                snprintf(message, message_size, "HPWL memory exceeds 6 GiB");
                eda_vs_release(st); return BM_ERR_RANGE;
            }

            st->b_np = (uint32_t *)malloc(((size_t)nn + 1u) * 4u);
            st->b_nw = (float *)malloc((size_t)nn * 4u);
            st->b_cx = (float *)malloc((size_t)nc * 4u);
            st->b_cy = (float *)malloc((size_t)nc * 4u);
            st->b_gx = (float *)malloc((size_t)nc * 4u);
            st->b_gy = (float *)malloc((size_t)nc * 4u);
            st->b_tot = (float *)malloc(16u);
            st->b_grad_slab = (float *)malloc((size_t)(EVS_PARTS - 1u) * 2u * nc * 4u);
            st->b_vf_arg = (float *)malloc((size_t)EVS_PARTS * 1024u * 4u);
            st->b_vf_out = (float *)malloc((size_t)EVS_PARTS * 1024u * 4u);
            if (!st->b_np || !st->b_nw || !st->b_cx || !st->b_cy || !st->b_gx ||
                !st->b_gy || !st->b_tot || !st->b_grad_slab || !st->b_vf_arg ||
                !st->b_vf_out) {
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            const float die = 1024.0f;
            for (uint32_t i = 0u; i < nc; i++) {
                st->b_cx[i] = (float)(evs_u01(&seed) * die);
                st->b_cy[i] = (float)(evs_u01(&seed) * die);
            }
            st->b_np[0] = 0u;
            for (uint32_t e = 0u; e < nn; e++) {
                const uint32_t deg = 2u + evs_rrng(&seed, EVS_HPWL_KMAX - 1u);
                st->b_np[e + 1u] = st->b_np[e] + deg;
                st->b_nw[e] = (float)(0.5 + 1.5 * evs_u01(&seed));
            }
            const uint32_t n_pins = st->b_np[nn];
            st->b_pc = (uint32_t *)malloc((size_t)n_pins * 4u);
            st->b_ox = (float *)malloc((size_t)n_pins * 4u);
            st->b_oy = (float *)malloc((size_t)n_pins * 4u);
            if (!st->b_pc || !st->b_ox || !st->b_oy) {
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t e = 0u; e < nn; e++) {
                const uint32_t anchor = evs_rrng(&seed, nc);
                for (uint32_t p = st->b_np[e]; p < st->b_np[e + 1u]; p++) {
                    const uint32_t span = (e & 7u) == 0u ? nc : 256u;
                    st->b_pc[p] = (anchor + evs_rrng(&seed, span)) % nc;
                    st->b_ox[p] = (float)((evs_u01(&seed) - 0.5) * 0.5);
                    st->b_oy[p] = (float)((evs_u01(&seed) - 0.5) * 0.5);
                }
            }
            st->d_hpwl = (bm_eda_hpwl_desc){nc, nn, n_pins, BM_EDA_WL_WA, 4.0f, 0u};

            st->m_np = new_evs_sh(((uint64_t)nn + 1ull) * 4ull);
            st->m_pc = new_evs_sh((uint64_t)n_pins * 4ull);
            st->m_ox = new_evs_sh((uint64_t)n_pins * 4ull);
            st->m_oy = new_evs_sh((uint64_t)n_pins * 4ull);
            st->m_nw = new_evs_sh((uint64_t)nn * 4ull);
            st->m_cx = new_evs_sh((uint64_t)nc * 4ull);
            st->m_cy = new_evs_sh((uint64_t)nc * 4ull);
            st->m_gx = new_evs_sh((uint64_t)nc * 4ull);
            st->m_gy = new_evs_sh((uint64_t)nc * 4ull);
            st->m_tot = new_evs_sh(16ull);
            // MPSGraph padded [nn, KMAX] shared inputs & outputs
            st->mg_b0 = new_evs_sh((uint64_t)nc * 4ull);
            st->mg_b1 = new_evs_sh((uint64_t)nc * 4ull);
            st->mg_b2 = new_evs_sh(max_pins * 4ull);
            st->mg_b3 = new_evs_sh(max_pins * 4ull);
            st->mg_b4 = new_evs_sh(max_pins * 4ull);
            st->mg_b5 = new_evs_sh(max_pins * 4ull);
            st->mg_b6 = new_evs_sh((uint64_t)nn * 4ull);
            st->mg_o0 = new_evs_sh((uint64_t)nc * 4ull);
            st->mg_o1 = new_evs_sh((uint64_t)nc * 4ull);
            st->mg_o2 = new_evs_sh(16ull);
            if (!st->m_np || !st->m_pc || !st->m_ox || !st->m_oy || !st->m_nw ||
                !st->m_cx || !st->m_cy || !st->m_gx || !st->m_gy || !st->m_tot ||
                !st->mg_b0 || !st->mg_b1 || !st->mg_b2 || !st->mg_b3 ||
                !st->mg_b4 || !st->mg_b5 || !st->mg_b6 || !st->mg_o0 ||
                !st->mg_o1 || !st->mg_o2) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                eda_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->m_np.contents, st->b_np, ((size_t)nn + 1u) * 4u);
            memcpy(st->m_pc.contents, st->b_pc, (size_t)n_pins * 4u);
            memcpy(st->m_ox.contents, st->b_ox, (size_t)n_pins * 4u);
            memcpy(st->m_oy.contents, st->b_oy, (size_t)n_pins * 4u);
            memcpy(st->m_nw.contents, st->b_nw, (size_t)nn * 4u);
            memcpy(st->m_cx.contents, st->b_cx, (size_t)nc * 4u);
            memcpy(st->m_cy.contents, st->b_cy, (size_t)nc * 4u);
            memcpy(st->mg_b0.contents, st->b_cx, (size_t)nc * 4u);
            memcpy(st->mg_b1.contents, st->b_cy, (size_t)nc * 4u);
            memcpy(st->mg_b6.contents, st->b_nw, (size_t)nn * 4u);
            int32_t *mi = (int32_t *)st->mg_b2.contents;
            float *mox = (float *)st->mg_b3.contents;
            float *moy = (float *)st->mg_b4.contents;
            float *mmk = (float *)st->mg_b5.contents;
            for (uint32_t e = 0u; e < nn; e++) {
                const uint32_t p0 = st->b_np[e], deg = st->b_np[e + 1u] - p0;
                for (uint32_t k = 0u; k < EVS_HPWL_KMAX; k++) {
                    const size_t dst = (size_t)e * EVS_HPWL_KMAX + k;
                    if (k < deg) {
                        mi[dst] = (int32_t)st->b_pc[p0 + k];
                        mox[dst] = st->b_ox[p0 + k];
                        moy[dst] = st->b_oy[p0 + k];
                        mmk[dst] = 1.0f;
                    } else {
                        mi[dst] = (int32_t)st->b_pc[p0];
                        mox[dst] = st->b_ox[p0];
                        moy[dst] = st->b_oy[p0];
                        mmk[dst] = 0.0f;
                    }
                }
            }

            st->mg_dev = [MPSGraphDevice deviceWithMTLDevice:g_evs_dev];
            st->mg_l1 = [[MPSGraph alloc] init];
            st->mg_l0 = [[MPSGraph alloc] init];
            build_hpwl_mpsgraph(st, st->mg_l1, &st->mg_ins_l1, &st->mg_outs_l1);
            build_hpwl_mpsgraph(st, st->mg_l0, &st->mg_ins_l0, &st->mg_outs_l0);
            st->mg_td_ins = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:@[@(nc)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:@[@(nc)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:@[@(max_pins)] dataType:MPSDataTypeInt32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b3 shape:@[@(nn), @(EVS_HPWL_KMAX)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b4 shape:@[@(nn), @(EVS_HPWL_KMAX)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b5 shape:@[@(nn), @(EVS_HPWL_KMAX)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b6 shape:@[@(nn), @1] dataType:MPSDataTypeFloat32],
            ];
            st->mg_td_outs = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o0 shape:@[@(nc)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o1 shape:@[@(nc)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o2 shape:@[@2] dataType:MPSDataTypeFloat32],
            ];
            evs_compile_mpsg_execs(st);

            // Reference computed once via exact GCD10 double-accumulated WA
            ref0 = (float *)malloc((size_t)nc * 4u);
            ref1 = (float *)malloc((size_t)nc * 4u);
            ref2 = (float *)malloc(8u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            base_hpwl_run_gcd(st, st->b_cx, st->b_cy, ref0, ref1, ref2, 0);

            bytes = (double)n_pins * 12.0 + (double)nc * 16.0 + (double)nn * 8.0;
            flops = (double)n_pins * 52.0;
            cands[ncands++] = EC_GCD10;
            cands[ncands++] = EC_VFORCE_GCD10;
            cands[ncands++] = EC_MPSG_EX_L1;
            cands[ncands++] = EC_MPSG_EX_L1_EV;
            cands[ncands++] = EC_MPSG_EX_L0;
            cands[ncands++] = EC_MPSG_EX_L0_EV;
            cands[ncands++] = EC_MPSG_L1;
            cands[ncands++] = EC_MPSG_L1_EV;
            cands[ncands++] = EC_MPSG_L0;
            cands[ncands++] = EC_MPSG_L0_EV;

        } else if (kind == EVS_DENSITY) {
            const uint32_t nc = (uint32_t)request->dims[0];
            const uint32_t mg = (uint32_t)request->dims[1];
            if (nc > BM_EDA_MAX_CELLS || mg < BM_EDA_MIN_GRID ||
                mg > BM_EDA_MAX_GRID || !evs_is_pow2(mg)) {
                snprintf(message, message_size, "density dims out of range");
                eda_vs_release(st); return BM_ERR_RANGE;
            }
            const uint64_t nb = (uint64_t)mg * mg;
            const uint64_t est = (uint64_t)nc * 48ull + nb * (40ull + 4ull * EVS_PARTS);
            if (est > EVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "density memory exceeds 6 GiB");
                eda_vs_release(st); return BM_ERR_RANGE;
            }
            const float die = (float)mg * 2.0f;
            st->d_dens = (bm_eda_density_desc){nc, mg, mg, die, die, 0.8f, 0u};
            if (!evs_fft_tbl_init(&st->fft_x, mg) || !evs_fft_tbl_init(&st->fft_y, mg)) {
                snprintf(message, message_size, "vDSP FFT setup failed");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            st->b_cx = (float *)malloc((size_t)nc * 4u);
            st->b_cy = (float *)malloc((size_t)nc * 4u);
            st->b_cw = (float *)malloc((size_t)nc * 4u);
            st->b_ch = (float *)malloc((size_t)nc * 4u);
            st->b_fx = (float *)malloc((size_t)nc * 4u);
            st->b_fy = (float *)malloc((size_t)nc * 4u);
            st->b_rho = (float *)malloc((size_t)nb * 4u);
            st->b_phi = (float *)malloc((size_t)nb * 4u);
            st->b_ex = (float *)malloc((size_t)nb * 4u);
            st->b_ey = (float *)malloc((size_t)nb * 4u);
            st->b_ta = (float *)malloc((size_t)nb * 4u);
            st->b_tb = (float *)malloc((size_t)nb * 4u);
            st->b_rho_slab = (float *)malloc((size_t)(EVS_PARTS - 1u) * nb * 4u);
            st->b_tot = (float *)malloc(16u);
            if (!st->b_cx || !st->b_cy || !st->b_cw || !st->b_ch || !st->b_fx ||
                !st->b_fy || !st->b_rho || !st->b_phi || !st->b_ex || !st->b_ey ||
                !st->b_ta || !st->b_tb || !st->b_rho_slab || !st->b_tot) {
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < nc; i++) {
                st->b_cw[i] = (float)(0.8 + 1.6 * evs_u01(&seed));
                st->b_ch[i] = (float)(0.8 + 1.6 * evs_u01(&seed));
                st->b_cx[i] = (float)((double)(die - st->b_cw[i]) * evs_u01(&seed));
                st->b_cy[i] = (float)((double)(die - st->b_ch[i]) * evs_u01(&seed));
            }
            st->m_cx = new_evs_sh((uint64_t)nc * 4ull);
            st->m_cy = new_evs_sh((uint64_t)nc * 4ull);
            st->m_cw = new_evs_sh((uint64_t)nc * 4ull);
            st->m_ch = new_evs_sh((uint64_t)nc * 4ull);
            st->m_rho = new_evs_sh(nb * 4ull);
            st->m_phi = new_evs_sh(nb * 4ull);
            st->m_ex = new_evs_sh(nb * 4ull);
            st->m_ey = new_evs_sh(nb * 4ull);
            st->m_fx = new_evs_sh((uint64_t)nc * 4ull);
            st->m_fy = new_evs_sh((uint64_t)nc * 4ull);
            st->m_tot = new_evs_sh(16ull);
            // MPSGraph buffers
            st->mg_b0 = new_evs_sh(nb * 4ull); // rho
            st->mg_b1 = new_evs_sh((uint64_t)mg * 4ull); // idx_x/y
            st->mg_b2 = new_evs_sh((uint64_t)mg * 4ull); // un_x/y
            st->mg_b3 = new_evs_sh((uint64_t)mg * 4ull); // dcx
            st->mg_b4 = new_evs_sh((uint64_t)mg * 4ull); // dsx
            st->mg_b5 = new_evs_sh(nb * 4ull);           // invlam
            st->mg_b6 = new_evs_sh((uint64_t)mg * 4ull); // rev
            st->mg_o0 = new_evs_sh(nb * 4ull);           // phi
            st->mg_o1 = new_evs_sh(nb * 4ull);           // ex
            st->mg_o2 = new_evs_sh(nb * 4ull);           // ey
            if (!st->m_cx || !st->m_cy || !st->m_cw || !st->m_ch || !st->m_rho ||
                !st->m_phi || !st->m_ex || !st->m_ey || !st->m_fx || !st->m_fy ||
                !st->m_tot || !st->mg_b0 || !st->mg_b1 || !st->mg_b2 ||
                !st->mg_b3 || !st->mg_b4 || !st->mg_b5 || !st->mg_b6 ||
                !st->mg_o0 || !st->mg_o1 || !st->mg_o2) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                eda_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->m_cx.contents, st->b_cx, (size_t)nc * 4u);
            memcpy(st->m_cy.contents, st->b_cy, (size_t)nc * 4u);
            memcpy(st->m_cw.contents, st->b_cw, (size_t)nc * 4u);
            memcpy(st->m_ch.contents, st->b_ch, (size_t)nc * 4u);

            int32_t *ix = (int32_t *)st->mg_b1.contents;
            int32_t *ux = (int32_t *)st->mg_b2.contents;
            int32_t *rv = (int32_t *)st->mg_b6.contents;
            const uint32_t h = mg >> 1u;
            for (uint32_t i = 0u; i < mg; i++) {
                ix[i] = (i < h) ? (int32_t)(2u * i) : (int32_t)(2u * (mg - 1u - i) + 1u);
                ux[i] = ((i & 1u) == 0u) ? (int32_t)(i >> 1u) : (int32_t)(mg - 1u - (i >> 1u));
                rv[i] = (i == 0u) ? 0 : (int32_t)(mg - i);
            }
            memcpy(st->mg_b3.contents, st->fft_x.dct_c, (size_t)mg * 4u);
            memcpy(st->mg_b4.contents, st->fft_x.dct_s, (size_t)mg * 4u);
            float *il = (float *)st->mg_b5.contents;
            const double bx = (double)die / mg;
            const double ib2 = 4.0 / (bx * bx);
            for (uint32_t ky = 0u; ky < mg; ky++) {
                const double ly = ib2 * st->fft_y.h_s[ky] * st->fft_y.h_s[ky];
                for (uint32_t kx = 0u; kx < mg; kx++) {
                    if (kx == 0u && ky == 0u) il[0] = 0.0f;
                    else il[ky * mg + kx] = (float)(1.0 / (ly + ib2 * st->fft_x.h_s[kx] * st->fft_x.h_s[kx]));
                }
            }

            st->mg_dev = [MPSGraphDevice deviceWithMTLDevice:g_evs_dev];
            st->mg_l1 = [[MPSGraph alloc] init];
            st->mg_l0 = [[MPSGraph alloc] init];
            build_density_mpsgraph(st, st->mg_l1, &st->mg_ins_l1, &st->mg_outs_l1);
            build_density_mpsgraph(st, st->mg_l0, &st->mg_ins_l0, &st->mg_outs_l0);
            MPSGraphTensorData *td_idx = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:@[@(mg)] dataType:MPSDataTypeInt32];
            MPSGraphTensorData *td_un = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:@[@(mg)] dataType:MPSDataTypeInt32];
            MPSGraphTensorData *td_rev = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b6 shape:@[@(mg)] dataType:MPSDataTypeInt32];
            st->mg_td_ins = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:@[@(mg), @(mg)] dataType:MPSDataTypeFloat32],
                td_idx, td_idx, td_un, td_un,
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b3 shape:@[@1, @(mg)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b4 shape:@[@1, @(mg)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b3 shape:@[@(mg), @1] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b4 shape:@[@(mg), @1] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b5 shape:@[@(mg), @(mg)] dataType:MPSDataTypeFloat32],
                td_rev, td_rev,
            ];
            st->mg_td_outs = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o0 shape:@[@(mg), @(mg)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o1 shape:@[@(mg), @(mg)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o2 shape:@[@(mg), @(mg)] dataType:MPSDataTypeFloat32],
            ];
            evs_compile_mpsg_execs(st);

            ref0 = (float *)malloc((size_t)nc * 4u);
            ref1 = (float *)malloc((size_t)nc * 4u);
            ref2 = (float *)malloc(16u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            base_density_run_vdsp(st, st->b_cx, st->b_cy, st->b_cw, st->b_ch,
                                  st->b_rho, st->b_phi, st->b_ex, st->b_ey,
                                  ref0, ref1, ref2);

            bytes = (double)nc * 24.0 + (double)nb * 20.0;
            flops = (double)nc * 160.0 + (double)nb * 30.0 * (double)evs_log2_u32(mg);
            cands[ncands++] = EC_VDSP_GCD10;
            cands[ncands++] = EC_MPSG_EX_L1;
            cands[ncands++] = EC_MPSG_EX_L1_EV;
            cands[ncands++] = EC_MPSG_EX_L0;
            cands[ncands++] = EC_MPSG_EX_L0_EV;
            cands[ncands++] = EC_MPSG_L1;
            cands[ncands++] = EC_MPSG_L1_EV;
            cands[ncands++] = EC_MPSG_L0;
            cands[ncands++] = EC_MPSG_L0_EV;

        } else if (kind == EVS_PLACE) {
            const uint32_t nc = (uint32_t)request->dims[0];
            const uint32_t mg = (uint32_t)request->dims[1];
            const uint32_t ki = (uint32_t)request->dims[2];
            if (nc > BM_EDA_MAX_CELLS || mg < BM_EDA_MIN_GRID ||
                mg > BM_EDA_MAX_GRID || !evs_is_pow2(mg) || ki == 0u ||
                ki > BM_EDA_MAX_PLACE_ITERS) {
                snprintf(message, message_size, "place dims out of range");
                eda_vs_release(st); return BM_ERR_RANGE;
            }
            const uint32_t nn = nc;
            const uint64_t nb = (uint64_t)mg * mg;
            const uint64_t est = (uint64_t)nc * (140ull + 8ull * EVS_PARTS) +
                                 nb * (40ull + 4ull * EVS_PARTS);
            if (est > EVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "place memory exceeds 6 GiB");
                eda_vs_release(st); return BM_ERR_RANGE;
            }
            const float die = (float)mg * 2.0f;
            if (!evs_fft_tbl_init(&st->fft_x, mg) || !evs_fft_tbl_init(&st->fft_y, mg)) {
                snprintf(message, message_size, "vDSP FFT setup failed");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            st->b_np = (uint32_t *)malloc(((size_t)nn + 1u) * 4u);
            st->b_nw = (float *)malloc((size_t)nn * 4u);
            st->b_cx = (float *)malloc((size_t)nc * 4u);
            st->b_cy = (float *)malloc((size_t)nc * 4u);
            st->b_cw = (float *)malloc((size_t)nc * 4u);
            st->b_ch = (float *)malloc((size_t)nc * 4u);
            st->b_gx = (float *)malloc((size_t)nc * 4u);
            st->b_gy = (float *)malloc((size_t)nc * 4u);
            st->b_fx = (float *)malloc((size_t)nc * 4u);
            st->b_fy = (float *)malloc((size_t)nc * 4u);
            st->b_ux = (float *)malloc((size_t)nc * 4u);
            st->b_uy = (float *)malloc((size_t)nc * 4u);
            st->b_pux = (float *)malloc((size_t)nc * 4u);
            st->b_puy = (float *)malloc((size_t)nc * 4u);
            st->b_pgx = (float *)malloc((size_t)nc * 4u);
            st->b_pgy = (float *)malloc((size_t)nc * 4u);
            st->b_xo = (float *)malloc((size_t)nc * 4u);
            st->b_yo = (float *)malloc((size_t)nc * 4u);
            st->b_met = (float *)malloc(16u);
            st->b_rho = (float *)malloc((size_t)nb * 4u);
            st->b_phi = (float *)malloc((size_t)nb * 4u);
            st->b_ex = (float *)malloc((size_t)nb * 4u);
            st->b_ey = (float *)malloc((size_t)nb * 4u);
            st->b_ta = (float *)malloc((size_t)nb * 4u);
            st->b_tb = (float *)malloc((size_t)nb * 4u);
            st->b_rho_slab = (float *)malloc((size_t)(EVS_PARTS - 1u) * nb * 4u);
            st->b_grad_slab = (float *)malloc((size_t)(EVS_PARTS - 1u) * 2u * nc * 4u);
            st->b_vf_arg = (float *)malloc((size_t)EVS_PARTS * 1024u * 4u);
            st->b_vf_out = (float *)malloc((size_t)EVS_PARTS * 1024u * 4u);
            if (!st->b_np || !st->b_nw || !st->b_cx || !st->b_cy || !st->b_cw ||
                !st->b_ch || !st->b_gx || !st->b_gy || !st->b_fx || !st->b_fy ||
                !st->b_ux || !st->b_uy || !st->b_pux || !st->b_puy || !st->b_pgx ||
                !st->b_pgy || !st->b_xo || !st->b_yo || !st->b_met || !st->b_rho ||
                !st->b_phi || !st->b_ex || !st->b_ey || !st->b_ta || !st->b_tb ||
                !st->b_rho_slab || !st->b_grad_slab || !st->b_vf_arg || !st->b_vf_out) {
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < nc; i++) {
                st->b_cw[i] = 1.2f; st->b_ch[i] = 1.2f;
                st->b_cx[i] = die * 0.25f + (float)(die * 0.5 * evs_u01(&seed));
                st->b_cy[i] = die * 0.25f + (float)(die * 0.5 * evs_u01(&seed));
            }
            st->b_np[0] = 0u;
            for (uint32_t e = 0u; e < nn; e++) {
                st->b_np[e + 1u] = st->b_np[e] + 2u + evs_rrng(&seed, 4u);
                st->b_nw[e] = (float)(0.5 + evs_u01(&seed));
            }
            const uint32_t n_pins = st->b_np[nn];
            st->b_pc = (uint32_t *)malloc((size_t)n_pins * 4u);
            st->b_ox = (float *)malloc((size_t)n_pins * 4u);
            st->b_oy = (float *)malloc((size_t)n_pins * 4u);
            if (!st->b_pc || !st->b_ox || !st->b_oy) {
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t e = 0u; e < nn; e++) {
                const uint32_t base = e % nc;
                for (uint32_t p = st->b_np[e]; p < st->b_np[e + 1u]; p++) {
                    st->b_pc[p] = (base + evs_rrng(&seed, 128u)) % nc;
                    st->b_ox[p] = 0.0f; st->b_oy[p] = 0.0f;
                }
            }
            st->d_place = (bm_eda_place_desc){nc, nn, n_pins, mg, mg, ki,
                                              BM_EDA_WL_WA, die, die, 4.0f, 0.75f,
                                              0.02f, 1.04f, 0.2f, 0.02f, 0.5f, 0u};
            st->d_hpwl = (bm_eda_hpwl_desc){nc, nn, n_pins, BM_EDA_WL_WA, 4.0f, 0u};
            st->d_dens = (bm_eda_density_desc){nc, mg, mg, die, die, 0.75f, 0u};

            st->m_np = new_evs_sh(((uint64_t)nn + 1ull) * 4ull);
            st->m_pc = new_evs_sh((uint64_t)n_pins * 4ull);
            st->m_ox = new_evs_sh((uint64_t)n_pins * 4ull);
            st->m_oy = new_evs_sh((uint64_t)n_pins * 4ull);
            st->m_nw = new_evs_sh((uint64_t)nn * 4ull);
            st->m_cx = new_evs_sh((uint64_t)nc * 4ull);
            st->m_cy = new_evs_sh((uint64_t)nc * 4ull);
            st->m_cw = new_evs_sh((uint64_t)nc * 4ull);
            st->m_ch = new_evs_sh((uint64_t)nc * 4ull);
            st->m_xo = new_evs_sh((uint64_t)nc * 4ull);
            st->m_yo = new_evs_sh((uint64_t)nc * 4ull);
            st->m_met = new_evs_sh(16ull);
            if (!st->m_np || !st->m_pc || !st->m_ox || !st->m_oy || !st->m_nw ||
                !st->m_cx || !st->m_cy || !st->m_cw || !st->m_ch || !st->m_xo ||
                !st->m_yo || !st->m_met) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                eda_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->m_np.contents, st->b_np, ((size_t)nn + 1u) * 4u);
            memcpy(st->m_pc.contents, st->b_pc, (size_t)n_pins * 4u);
            memcpy(st->m_ox.contents, st->b_ox, (size_t)n_pins * 4u);
            memcpy(st->m_oy.contents, st->b_oy, (size_t)n_pins * 4u);
            memcpy(st->m_nw.contents, st->b_nw, (size_t)nn * 4u);
            memcpy(st->m_cx.contents, st->b_cx, (size_t)nc * 4u);
            memcpy(st->m_cy.contents, st->b_cy, (size_t)nc * 4u);
            memcpy(st->m_cw.contents, st->b_cw, (size_t)nc * 4u);
            memcpy(st->m_ch.contents, st->b_ch, (size_t)nc * 4u);

            ref0 = (float *)malloc((size_t)nc * 4u);
            ref1 = (float *)malloc((size_t)nc * 4u);
            ref2 = (float *)malloc(16u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            base_place_run_gcd(st, 0);
            memcpy(ref0, st->b_xo, (size_t)nc * 4u);
            memcpy(ref1, st->b_yo, (size_t)nc * 4u);
            memcpy(ref2, st->b_met, 16u);

            bytes = (double)(ki + 1u) * ((double)n_pins * 12.0 + (double)nc * 40.0 + (double)nb * 20.0);
            flops = (double)(ki + 1u) * ((double)n_pins * 52.0 + (double)nc * 170.0 +
                                         (double)nb * 30.0 * (double)evs_log2_u32(mg));
            cands[ncands++] = EC_VDSP_GCD10;
            cands[ncands++] = EC_VDSP_VFORCE_GCD10;

        } else if (kind == EVS_LEGALIZE) {
            const uint32_t nr = (uint32_t)request->dims[0];
            const uint32_t pr = (uint32_t)request->dims[1];
            const uint64_t nc64 = (uint64_t)nr * pr;
            if (nr > BM_EDA_MAX_ROWS || nc64 > BM_EDA_MAX_LEGALIZE_CELLS) {
                snprintf(message, message_size, "legalize dims out of range");
                eda_vs_release(st); return BM_ERR_RANGE;
            }
            const uint32_t nc = (uint32_t)nc64;
            if ((uint64_t)nc * 96ull > EVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "legalize memory exceeds 6 GiB");
                eda_vs_release(st); return BM_ERR_RANGE;
            }
            st->d_leg = (bm_eda_legalize_desc){nr, nc, 0.0f, 100000.0f, 0.0f, 0u};
            st->b_rp = (uint32_t *)malloc(((size_t)nr + 1u) * 4u);
            st->b_rb = (float *)malloc((size_t)nr * 8u);
            st->b_xi = (float *)malloc((size_t)nc * 4u);
            st->b_cw = (float *)malloc((size_t)nc * 4u);
            st->b_cwt = (float *)malloc((size_t)nc * 4u);
            st->b_xo = (float *)malloc((size_t)nc * 4u);
            st->b_tot = (float *)malloc(16u);
            st->b_leg_cl = malloc((size_t)nc * sizeof(evs_abacus_cl));
            if (!st->b_rp || !st->b_rb || !st->b_xi || !st->b_cw || !st->b_cwt ||
                !st->b_xo || !st->b_tot || !st->b_leg_cl) {
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t r = 0u; r <= nr; r++) st->b_rp[r] = r * pr;
            for (uint32_t r = 0u; r < nr; r++) {
                double ws = 0.0;
                for (uint32_t k = 0u; k < pr; k++) {
                    const uint32_t i = r * pr + k;
                    st->b_cw[i] = (float)(1.0 + 3.0 * evs_u01(&seed));
                    st->b_cwt[i] = (float)(0.5 + 2.0 * evs_u01(&seed));
                    ws += st->b_cw[i];
                }
                const float x1 = (float)(ws * 1.15);
                st->b_rb[2u * r] = 0.0f;
                st->b_rb[2u * r + 1u] = x1;
                for (uint32_t k = 0u; k < pr; k++) {
                    const uint32_t i = r * pr + k;
                    st->b_xi[i] = (float)(x1 * ((double)k / pr) + 30.0 * (evs_u01(&seed) - 0.5));
                }
            }
            st->m_rp = new_evs_sh(((uint64_t)nr + 1ull) * 4ull);
            st->m_rb = new_evs_sh((uint64_t)nr * 8ull);
            st->m_xi = new_evs_sh((uint64_t)nc * 4ull);
            st->m_cw = new_evs_sh((uint64_t)nc * 4ull);
            st->m_cwt = new_evs_sh((uint64_t)nc * 4ull);
            st->m_xo = new_evs_sh((uint64_t)nc * 4ull);
            st->m_tot = new_evs_sh(16ull);
            if (!st->m_rp || !st->m_rb || !st->m_xi || !st->m_cw || !st->m_cwt ||
                !st->m_xo || !st->m_tot) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                eda_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->m_rp.contents, st->b_rp, ((size_t)nr + 1u) * 4u);
            memcpy(st->m_rb.contents, st->b_rb, (size_t)nr * 8u);
            memcpy(st->m_xi.contents, st->b_xi, (size_t)nc * 4u);
            memcpy(st->m_cw.contents, st->b_cw, (size_t)nc * 4u);
            memcpy(st->m_cwt.contents, st->b_cwt, (size_t)nc * 4u);

            ref0 = (float *)malloc((size_t)nc * 4u);
            ref2 = (float *)malloc(16u);
            if (!ref0 || !ref2) {
                free(ref0); free(ref2);
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            base_legalize_run_gcd(st);
            memcpy(ref0, st->b_xo, (size_t)nc * 4u);
            memcpy(ref2, st->b_tot, 12u);

            bytes = (double)nc * 16.0;
            flops = (double)nc * 28.0;
            cands[ncands++] = EC_GCD10;

        } else if (kind == EVS_STA) {
            const uint32_t np = (uint32_t)request->dims[0];
            const uint32_t nc = (uint32_t)request->dims[1];
            const uint32_t nl = EVS_STA_LEVELS;
            if (np > BM_EDA_MAX_STA_PINS || nc > BM_EDA_MAX_STA_CORNERS ||
                (np % nl) != 0u) {
                snprintf(message, message_size, "STA dims out of range");
                eda_vs_release(st); return BM_ERR_RANGE;
            }
            const uint32_t per_l = np / nl;
            const uint32_t ne = (nl - 1u) * per_l * 2u;
            const uint64_t ncp = (uint64_t)nc * np;
            const uint64_t est = ncp * 72ull + (uint64_t)ne * 64ull;
            if (ne > BM_EDA_MAX_STA_EDGES || est > EVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "STA memory exceeds 6 GiB");
                eda_vs_release(st); return BM_ERR_RANGE;
            }
            st->d_sta = (bm_eda_sta_desc){np, ne, nl, nc, 0u};

            st->b_lp = (uint32_t *)malloc(((size_t)nl + 1u) * 4u);
            st->b_lpin = (uint32_t *)malloc((size_t)np * 4u);
            st->b_ip = (uint32_t *)malloc(((size_t)np + 1u) * 4u);
            st->b_is = (uint32_t *)malloc((size_t)ne * 4u);
            st->b_op = (uint32_t *)malloc(((size_t)np + 1u) * 4u);
            st->b_od = (uint32_t *)malloc((size_t)ne * 4u);
            st->b_oe = (uint32_t *)malloc((size_t)ne * 4u);
            st->b_arcs = (bm_eda_sta_arc *)malloc((size_t)ne * sizeof(bm_eda_sta_arc));
            st->b_crns = (bm_eda_sta_corner *)malloc((size_t)nc * sizeof(bm_eda_sta_corner));
            st->b_slew = (float *)malloc((size_t)np * 4u);
            st->b_al = (float *)malloc((size_t)ncp * 4u);
            st->b_ae = (float *)malloc((size_t)ncp * 4u);
            st->b_rl = (float *)malloc((size_t)ncp * 4u);
            st->b_re = (float *)malloc((size_t)ncp * 4u);
            st->b_ss = (float *)malloc((size_t)ncp * 4u);
            st->b_sh = (float *)malloc((size_t)ncp * 4u);
            st->b_cm = (float *)malloc((size_t)nc * 16u);
            if (!st->b_lp || !st->b_lpin || !st->b_ip || !st->b_is || !st->b_op ||
                !st->b_od || !st->b_oe || !st->b_arcs || !st->b_crns || !st->b_slew ||
                !st->b_al || !st->b_ae || !st->b_rl || !st->b_re || !st->b_ss ||
                !st->b_sh || !st->b_cm) {
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            // Build exact 2-fanin / 2-fanout random-permutation standard-cell DAG across 16 levels
            for (uint32_t l = 0u; l <= nl; l++) st->b_lp[l] = l * per_l;
            for (uint32_t v = 0u; v < np; v++) {
                st->b_lpin[v] = v;
                st->b_slew[v] = (float)(3.0 + 8.0 * evs_u01(&seed));
            }
            uint32_t *perm0 = (uint32_t *)malloc((size_t)per_l * 4u);
            uint32_t *perm1 = (uint32_t *)malloc((size_t)per_l * 4u);
            if (!perm0 || !perm1) {
                free(perm0); free(perm1);
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            st->b_ip[0] = 0u;
            for (uint32_t v = 0u; v < per_l; v++) st->b_ip[v + 1u] = 0u;
            for (uint32_t l = 1u; l < nl; l++) {
                for (uint32_t i = 0u; i < per_l; i++) { perm0[i] = i; perm1[i] = i; }
                for (uint32_t i = per_l - 1u; i > 0u; i--) {
                    const uint32_t j0 = evs_rrng(&seed, i + 1u);
                    const uint32_t t0 = perm0[i]; perm0[i] = perm0[j0]; perm0[j0] = t0;
                    const uint32_t j1 = evs_rrng(&seed, i + 1u);
                    const uint32_t t1 = perm1[i]; perm1[i] = perm1[j1]; perm1[j1] = t1;
                }
                const uint32_t prev_base = (l - 1u) * per_l;
                for (uint32_t i = 0u; i < per_l; i++) {
                    const uint32_t v = l * per_l + i;
                    const uint32_t e0 = st->b_ip[v];
                    st->b_ip[v + 1u] = e0 + 2u;
                    st->b_is[e0] = prev_base + perm0[i];
                    st->b_is[e0 + 1u] = prev_base + perm1[i];
                }
            }
            free(perm0); free(perm1);
            for (uint32_t e = 0u; e < ne; e++) {
                st->b_arcs[e] = (bm_eda_sta_arc){
                    (float)(12.0 + 20.0 * evs_u01(&seed)),
                    (float)(0.05 + 0.15 * evs_u01(&seed)),
                    (float)(0.5 + 1.0 * evs_u01(&seed)),
                    (float)(1.0 + 5.0 * evs_u01(&seed)),
                    (float)(0.5 + 1.5 * evs_u01(&seed)),
                    (float)(0.5 + 3.0 * evs_u01(&seed)),
                    (float)(0.2 + 1.0 * evs_u01(&seed)),
                    (float)(0.75 + 0.20 * evs_u01(&seed))};
            }
            (void)bm_eda_sta_build_rev_csr(np, ne, st->b_ip, st->b_is, st->b_op,
                                           st->b_od, st->b_oe);
            for (uint32_t s = 0u; s < nc; s++) {
                const float sc = 0.85f + 0.03f * (float)s;
                st->b_crns[s] = (bm_eda_sta_corner){
                    sc, 0.80f * sc, 0.90f + 0.02f * (float)s,
                    0.75f * (0.90f + 0.02f * (float)s), 0.95f + 0.01f * (float)s,
                    480.0f + 10.0f * (float)s, 15.0f, 5.0f};
            }

            st->m_lp = new_evs_sh(((uint64_t)nl + 1ull) * 4ull);
            st->m_lpin = new_evs_sh((uint64_t)np * 4ull);
            st->m_ip = new_evs_sh(((uint64_t)np + 1ull) * 4ull);
            st->m_is = new_evs_sh((uint64_t)ne * 4ull);
            st->m_op = new_evs_sh(((uint64_t)np + 1ull) * 4ull);
            st->m_od = new_evs_sh((uint64_t)ne * 4ull);
            st->m_oe = new_evs_sh((uint64_t)ne * 4ull);
            st->m_arcs = new_evs_sh((uint64_t)ne * sizeof(bm_eda_sta_arc));
            st->m_crns = new_evs_sh((uint64_t)nc * sizeof(bm_eda_sta_corner));
            st->m_slew = new_evs_sh((uint64_t)np * 4ull);
            st->m_ss = new_evs_sh(ncp * 4ull);
            st->m_sh = new_evs_sh(ncp * 4ull);
            st->m_cm = new_evs_sh((uint64_t)nc * 16ull);

            // MPSGraph STA tensors
            const uint64_t lv_e = (uint64_t)(nl - 1u) * per_l * 2ull;
            st->mg_b0 = new_evs_sh(lv_e * 4ull); // fsrc
            st->mg_b1 = new_evs_sh(lv_e * 4ull); // bdst
            st->mg_b2 = new_evs_sh(lv_e * nc * 4ull); // dfmax
            st->mg_b3 = new_evs_sh(lv_e * nc * 4ull); // dfmin
            st->mg_b4 = new_evs_sh(lv_e * nc * 4ull); // dbmax
            st->mg_b5 = new_evs_sh(lv_e * nc * 4ull); // dbmin
            st->mg_b6 = new_evs_sh((uint64_t)nc * 4ull); // rbase
            st->mg_b7 = new_evs_sh((uint64_t)nc * 4ull); // hbase
            st->mg_o0 = new_evs_sh(ncp * 4ull);
            st->mg_o1 = new_evs_sh(ncp * 4ull);
            st->mg_o2 = new_evs_sh((uint64_t)nc * 16ull);
            if (!st->m_lp || !st->m_lpin || !st->m_ip || !st->m_is || !st->m_op ||
                !st->m_od || !st->m_oe || !st->m_arcs || !st->m_crns || !st->m_slew ||
                !st->m_ss || !st->m_sh || !st->m_cm || !st->mg_b0 || !st->mg_b1 ||
                !st->mg_b2 || !st->mg_b3 || !st->mg_b4 || !st->mg_b5 ||
                !st->mg_b6 || !st->mg_b7 || !st->mg_o0 || !st->mg_o1 || !st->mg_o2) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                eda_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->m_lp.contents, st->b_lp, ((size_t)nl + 1u) * 4u);
            memcpy(st->m_lpin.contents, st->b_lpin, (size_t)np * 4u);
            memcpy(st->m_ip.contents, st->b_ip, ((size_t)np + 1u) * 4u);
            memcpy(st->m_is.contents, st->b_is, (size_t)ne * 4u);
            memcpy(st->m_op.contents, st->b_op, ((size_t)np + 1u) * 4u);
            memcpy(st->m_od.contents, st->b_od, (size_t)ne * 4u);
            memcpy(st->m_oe.contents, st->b_oe, (size_t)ne * 4u);
            memcpy(st->m_arcs.contents, st->b_arcs, (size_t)ne * sizeof(bm_eda_sta_arc));
            memcpy(st->m_crns.contents, st->b_crns, (size_t)nc * sizeof(bm_eda_sta_corner));
            memcpy(st->m_slew.contents, st->b_slew, (size_t)np * 4u);

            int32_t *fsrc = (int32_t *)st->mg_b0.contents;
            int32_t *bdst = (int32_t *)st->mg_b1.contents;
            float *dfmx = (float *)st->mg_b2.contents;
            float *dfmn = (float *)st->mg_b3.contents;
            float *dbmx = (float *)st->mg_b4.contents;
            float *dbmn = (float *)st->mg_b5.contents;
            float *rbs = (float *)st->mg_b6.contents;
            float *hbs = (float *)st->mg_b7.contents;
            for (uint32_t s = 0u; s < nc; s++) {
                rbs[s] = st->b_crns[s].clock_period - st->b_crns[s].setup_margin;
                hbs[s] = st->b_crns[s].hold_margin;
            }
            for (uint32_t l = 0u; l < nl - 1u; l++) {
                for (uint32_t i = 0u; i < per_l; i++) {
                    const uint32_t v = (l + 1u) * per_l + i;
                    const uint32_t u = l * per_l + i;
                    for (uint32_t k = 0u; k < 2u; k++) {
                        const uint32_t ef = st->b_ip[v] + k;
                        const uint32_t us = st->b_is[ef];
                        fsrc[((size_t)l * per_l + i) * 2u + k] = (int32_t)(us - l * per_l);
                        const uint32_t j = st->b_op[u] + k;
                        const uint32_t vd = st->b_od[j];
                        const uint32_t eb = st->b_oe[j];
                        bdst[((size_t)l * per_l + i) * 2u + k] = (int32_t)(vd - (l + 1u) * per_l);
                        const bm_eda_sta_arc *af = &st->b_arcs[ef], *ab = &st->b_arcs[eb];
                        const float dwf = fmaf(af->r_drv, af->c_wire, af->rc_pi);
                        const float dg0f = fmaf(af->k_cap, af->c_load, af->d0);
                        const float dwb = fmaf(ab->r_drv, ab->c_wire, ab->rc_pi);
                        const float dg0b = fmaf(ab->k_cap, ab->c_load, ab->d0);
                        for (uint32_t s = 0u; s < nc; s++) {
                            const bm_eda_sta_corner *c = &st->b_crns[s];
                            const size_t off = (((size_t)l * nc + s) * per_l + i) * 2u + k;
                            const float dgf = fmaf(af->k_slew * st->b_slew[us], c->slew_scale, dg0f);
                            dfmx[off] = fmaf(c->rc_scale_late, dwf, c->delay_scale_late * dgf);
                            dfmn[off] = af->early_ratio * fmaf(c->rc_scale_early, dwf, c->delay_scale_early * dgf);
                            const float dgb = fmaf(ab->k_slew * st->b_slew[u], c->slew_scale, dg0b);
                            dbmx[off] = fmaf(c->rc_scale_late, dwb, c->delay_scale_late * dgb);
                            dbmn[off] = ab->early_ratio * fmaf(c->rc_scale_early, dwb, c->delay_scale_early * dgb);
                        }
                    }
                }
            }
            st->mg_dev = [MPSGraphDevice deviceWithMTLDevice:g_evs_dev];
            st->mg_l1 = [[MPSGraph alloc] init];
            st->mg_l0 = [[MPSGraph alloc] init];
            build_sta_mpsgraph(st, st->mg_l1, &st->mg_ins_l1, &st->mg_outs_l1);
            build_sta_mpsgraph(st, st->mg_l0, &st->mg_ins_l0, &st->mg_outs_l0);
            st->mg_td_ins = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:@[@(nl - 1), @(per_l * 2)] dataType:MPSDataTypeInt32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:@[@(nl - 1), @(per_l * 2)] dataType:MPSDataTypeInt32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:@[@(nl - 1), @(nc), @(per_l), @2] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b3 shape:@[@(nl - 1), @(nc), @(per_l), @2] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b4 shape:@[@(nl - 1), @(nc), @(per_l), @2] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b5 shape:@[@(nl - 1), @(nc), @(per_l), @2] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b6 shape:@[@(nc), @1] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b7 shape:@[@(nc), @1] dataType:MPSDataTypeFloat32],
            ];
            st->mg_td_outs = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o0 shape:@[@(nc), @(np)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o1 shape:@[@(nc), @(np)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o2 shape:@[@(nc), @4] dataType:MPSDataTypeFloat32],
            ];
            evs_compile_mpsg_execs(st);

            ref0 = (float *)malloc((size_t)ncp * 4u);
            ref1 = (float *)malloc((size_t)ncp * 4u);
            ref2 = (float *)malloc((size_t)nc * 16u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            base_sta_run_gcd(st);
            memcpy(ref0, st->b_ss, (size_t)ncp * 4u);
            memcpy(ref1, st->b_sh, (size_t)ncp * 4u);
            memcpy(ref2, st->b_cm, (size_t)nc * 16u);

            bytes = (double)ncp * 24.0 + (double)ne * 44.0;
            flops = (double)nc * (double)ne * 28.0 + (double)ncp * 6.0;
            cands[ncands++] = EC_GCD10;
            cands[ncands++] = EC_MPSG_EX_L1;
            cands[ncands++] = EC_MPSG_EX_L1_EV;
            cands[ncands++] = EC_MPSG_EX_L0;
            cands[ncands++] = EC_MPSG_EX_L0_EV;
            cands[ncands++] = EC_MPSG_L1;
            cands[ncands++] = EC_MPSG_L1_EV;
            cands[ncands++] = EC_MPSG_L0;
            cands[ncands++] = EC_MPSG_L0_EV;

        } else { // EVS_ROUTE
            const uint32_t nn = (uint32_t)request->dims[0];
            const uint32_t g = (uint32_t)request->dims[1];
            if (nn > BM_EDA_MAX_ROUTE_NETS || g < 2u || g > BM_EDA_MAX_ROUTE_GRID) {
                snprintf(message, message_size, "route dims out of range");
                eda_vs_release(st); return BM_ERR_RANGE;
            }
            const uint32_t nh = g * (g - 1u), nv = (g - 1u) * g;
            const uint64_t est = (uint64_t)nn * 112ull + (uint64_t)g * g * 48ull;
            if (est > EVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "route memory exceeds 6 GiB");
                eda_vs_release(st); return BM_ERR_RANGE;
            }
            st->d_route = (bm_eda_route_desc){g, g, 4u, nn, 4u, 4u, 8u, 4u, 96u, 48u, 0u};
            st->b_rnets = (bm_eda_route_net *)malloc((size_t)nn * sizeof(bm_eda_route_net));
            st->b_hc = (uint32_t *)malloc((size_t)nh * 4u);
            st->b_vc = (uint32_t *)malloc((size_t)nv * 4u);
            st->b_hu = (uint32_t *)malloc((size_t)nh * 4u);
            st->b_vu = (uint32_t *)malloc((size_t)nv * 4u);
            st->b_hh = (uint32_t *)malloc((size_t)nh * 4u);
            st->b_vh = (uint32_t *)malloc((size_t)nv * 4u);
            st->b_hp = (uint32_t *)malloc((size_t)g * g * 4u);
            st->b_vp = (uint32_t *)malloc((size_t)g * g * 4u);
            st->b_rmark = (uint8_t *)malloc((size_t)nn);
            st->b_rpaths = (bm_eda_route_path *)malloc((size_t)nn * sizeof(bm_eda_route_path));
            st->b_rtot = (uint32_t *)malloc(16u);
            if (!st->b_rnets || !st->b_hc || !st->b_vc || !st->b_hu || !st->b_vu ||
                !st->b_hh || !st->b_vh || !st->b_hp || !st->b_vp || !st->b_rmark ||
                !st->b_rpaths || !st->b_rtot) {
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            // Realistic Rent's-rule local + global nets with congested core
            for (uint32_t i = 0u; i < nn; i++) {
                const uint32_t x0 = evs_rrng(&seed, g);
                const uint32_t y0 = evs_rrng(&seed, g);
                const uint32_t span = (i & 3u) == 0u ? (g / 3u + 1u) : 12u;
                int32_t dx = (int32_t)evs_rrng(&seed, 2u * span + 1u) - (int32_t)span;
                int32_t dy = (int32_t)evs_rrng(&seed, 2u * span + 1u) - (int32_t)span;
                int32_t x1 = (int32_t)x0 + dx, y1 = (int32_t)y0 + dy;
                if (x1 < 0) x1 = 0; if (x1 >= (int32_t)g) x1 = (int32_t)g - 1;
                if (y1 < 0) y1 = 0; if (y1 >= (int32_t)g) y1 = (int32_t)g - 1;
                st->b_rnets[i] = (bm_eda_route_net){x0, y0, (uint32_t)x1, (uint32_t)y1};
            }
            const uint32_t cap = (uint32_t)((double)nn * 8.0 / ((double)g * g) + 4.0);
            for (uint32_t e = 0u; e < nh; e++) st->b_hc[e] = cap;
            for (uint32_t e = 0u; e < nv; e++) st->b_vc[e] = cap;

            st->m_rnets = new_evs_sh((uint64_t)nn * sizeof(bm_eda_route_net));
            st->m_hc = new_evs_sh((uint64_t)nh * 4ull);
            st->m_vc = new_evs_sh((uint64_t)nv * 4ull);
            st->m_hu = new_evs_sh((uint64_t)nh * 4ull);
            st->m_vu = new_evs_sh((uint64_t)nv * 4ull);
            st->m_rpaths = new_evs_sh((uint64_t)nn * sizeof(bm_eda_route_path));
            st->m_tot = new_evs_sh(16ull);
            if (!st->m_rnets || !st->m_hc || !st->m_vc || !st->m_hu || !st->m_vu ||
                !st->m_rpaths || !st->m_tot) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                eda_vs_release(st); return BM_ERR_METAL;
            }
            memcpy(st->m_rnets.contents, st->b_rnets, (size_t)nn * sizeof(bm_eda_route_net));
            memcpy(st->m_hc.contents, st->b_hc, (size_t)nh * 4u);
            memcpy(st->m_vc.contents, st->b_vc, (size_t)nv * 4u);

            uref0 = (uint32_t *)malloc((size_t)nh * 4u);
            uref1 = (uint32_t *)malloc((size_t)nv * 4u);
            if (!uref0 || !uref1) {
                free(uref0); free(uref1);
                snprintf(message, message_size, "out of memory");
                eda_vs_release(st); return BM_ERR_MEMORY;
            }
            base_route_run_gcd(st);
            memcpy(uref0, st->b_hu, (size_t)nh * 4u);
            memcpy(uref1, st->b_vu, (size_t)nv * 4u);

            bytes = (double)nn * 48.0 + (double)(nh + nv) * 16.0;
            flops = (double)nn * 180.0 * (double)st->d_route.n_iters;
            cands[ncands++] = EC_GCD10;
        }
    }

    // Settle adaptive HETERO / GPU path & verify ours
    for (int i = 0; i < EVS_SETTLE_CALLS; i++) {
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            snprintf(message, message_size, "ours failed with status %d", (int)ms);
            free(ref0); free(ref1); free(ref2); free(uref0); free(uref1);
            eda_vs_release(st); return ms;
        }
    }
    if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, EC_GCD10);
    pair->check_pass[VS_OURS] =
        verify_side(st, VS_OURS, EC_GCD10, ref0, ref1, ref2, uref0, uref1,
                    pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

    // Trial every baseline candidate, check 100% outputs, keep fastest passing!
    evs_cand best_cand = cands[0];
    double best_ns = DBL_MAX;
    int any_ok = 0;
    pair->trials[0] = '\0';
    for (int ci = 0; ci < ncands; ci++) {
        const evs_cand c = cands[ci];
        bm_status cs = run_base_cand(st, c);
        char cmsg[160] = {0};
        int ok = (cs == BM_OK) &&
                 verify_side(st, VS_BASE, c, ref0, ref1, ref2, uref0, uref1,
                             cmsg, sizeof cmsg);
        if (!ok) {
            add_trial_str(pair->trials, sizeof pair->trials, evs_cand_name(c), 0.0, 0);
            continue;
        }
        const uint64_t tw = bm_cpu_now_ns();
        while (bm_cpu_now_ns() - tw < EVS_TRIAL_WARM_NS) {
            if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
        }
        double ts[EVS_TRIAL_SAMPLES];
        for (int s = 0; s < EVS_TRIAL_SAMPLES && ok; s++) {
            const uint64_t t0 = bm_cpu_now_ns();
            if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
            ts[s] = (double)(bm_cpu_now_ns() - t0);
        }
        if (!ok) {
            add_trial_str(pair->trials, sizeof pair->trials, evs_cand_name(c), 0.0, 0);
            continue;
        }
        const double med = evs_median_d(ts, EVS_TRIAL_SAMPLES);
        add_trial_str(pair->trials, sizeof pair->trials, evs_cand_name(c), med, 1);
        const double shown = evs_shown_4g(med);
        if (shown < best_ns) {
            best_ns = shown;
            best_cand = c;
            any_ok = 1;
        }
    }

    st->base_cand = best_cand;
    snprintf(pair->base_call, sizeof pair->base_call, "%s", evs_cand_name(best_cand));
    if (any_ok) {
        (void)run_base_cand(st, best_cand);
        if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE, best_cand);
        pair->check_pass[VS_BASE] =
            verify_side(st, VS_BASE, best_cand, ref0, ref1, ref2, uref0, uref1,
                        pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
    } else {
        pair->check_pass[VS_BASE] = 0;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE],
                 "no passing base candidate");
    }

    free(ref0); free(ref1); free(ref2); free(uref0); free(uref1);

    pair->state = st;
    pair->sample = eda_vs_sample;
    pair->release = eda_vs_release;
    pair->bytes = bytes;
    pair->flops = flops;
    pair->calls = 1u;
    return BM_OK;
}
