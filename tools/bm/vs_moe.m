// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#undef I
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

#include <baremetal/moe.h>
#include <baremetal/qgemm.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define MOE_TRIAL_SAMPLES 5
#define MOE_TRIAL_WARM_NS 15000000ull
#define MOE_SPIN_NS 2000000ull
#define MOE_TIMEOUT_MS 60000
#define MOE_SAMPLE_TOKENS 8u
#define MOE_OUT_ATOL 5e-3
#define MOE_OUT_RTOL 5e-3
#define MOE_MAG_EPS 2e-3

typedef enum moe_base_id {
    MOE_BASE_ACT_L1 = 0,
    MOE_BASE_ACT_L0 = 1,
    MOE_BASE_ACT_EX = 2,
    MOE_BASE_FULL_EX = 3,
    MOE_BASE_COUNT = 4,
} moe_base_id;

static const char *const moe_base_names[MOE_BASE_COUNT] = {
    "mps.act.l1", "mps.act.l0", "mps.act.ex", "mps.full.ex",
};

static id<MTLDevice> moe_vs_device;
static id<MTLCommandQueue> moe_vs_queue;
static id<MTLSharedEvent> moe_vs_event;
static uint64_t moe_vs_signals;

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline uint16_t f32_to_f16(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static bm_status open_metal(char *message, size_t message_size)
{
    if (moe_vs_device != nil) {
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
    moe_vs_device = dev;
    moe_vs_queue = q;
    moe_vs_event = ev;
    return BM_OK;
}

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [moe_vs_device newBufferWithLength:bytes > 0u ? bytes : 16u
                                      options:MTLResourceStorageModeShared];
}

static void fill_f16_fast(uint16_t *p, size_t n, uint64_t seed, float lo,
                          float hi)
{
    uint64_t s = seed | 1ull;
    const float span = (hi - lo) / 65535.0f;
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        uint64_t r = splitmix64(&s);
        p[i + 0u] = f32_to_f16(lo + (float)(r & 0xFFFFu) * span);
        p[i + 1u] = f32_to_f16(lo + (float)((r >> 16) & 0xFFFFu) * span);
        p[i + 2u] = f32_to_f16(lo + (float)((r >> 32) & 0xFFFFu) * span);
        p[i + 3u] = f32_to_f16(lo + (float)((r >> 48) & 0xFFFFu) * span);
    }
    for (; i < n; i++) {
        uint64_t r = splitmix64(&s);
        p[i] = f32_to_f16(lo + (float)(r & 0xFFFFu) * span);
    }
}

static void fill_w4_experts(uint8_t *w, uint16_t *sc, uint8_t *z, uint32_t E,
                            uint32_t n, uint32_t k, uint32_t gs,
                            float max_scale, uint64_t seed)
{
    uint64_t s = seed | 1ull;
    const size_t wb = (size_t)E * bm_qgemm_w_bytes(n, k);
    uint64_t *w64 = (uint64_t *)w;
    const size_t n64 = wb >> 3;
    for (size_t i = 0u; i < n64; i++) {
        w64[i] = splitmix64(&s);
    }
    for (size_t i = n64 << 3; i < wb; i++) {
        w[i] = (uint8_t)(splitmix64(&s) & 0xFFu);
    }

    uint16_t scale_lut[8];
    for (int v = 0; v < 8; v++) {
        scale_lut[v] = f32_to_f16(((float)(v + 1) / 8.0f) * max_scale);
    }
    const size_t sc_cnt = (size_t)E * bm_qgemm_scales_count(n, k, gs);
    size_t i = 0u;
    for (; i + 8u <= sc_cnt; i += 8u) {
        uint64_t r = splitmix64(&s);
        for (size_t j = 0u; j < 8u; j++) {
            sc[i + j] = scale_lut[(r >> (j * 3u)) & 7u];
        }
    }
    for (; i < sc_cnt; i++) {
        sc[i] = scale_lut[splitmix64(&s) & 7u];
    }

    const size_t zb = (size_t)E * bm_qgemm_zeros_bytes(n, k, gs);
    for (size_t b = 0u; b < zb; b++) {
        uint64_t r = splitmix64(&s);
        uint8_t z0 = (uint8_t)(6u + (r & 3u));
        uint8_t z1 = (uint8_t)(6u + ((r >> 2) & 3u));
        z[b] = (uint8_t)(z0 | (z1 << 4));
    }
}

typedef struct moe_vs_state {
    bm_moe_w4a16_desc desc;
    uint32_t M;
    int corrupt;
    int race_full;

    moe_base_id base_id;
    int base_use_event;

    // Separate inputs/outputs per side (VS_BASE = 0, VS_OURS = 1)
    id<MTLBuffer> x[2];
    id<MTLBuffer> out[2];
    id<MTLBuffer> w_router[2];

    // Monolithic weight buffers owned by VS_OURS
    id<MTLBuffer> ow_gate;
    id<MTLBuffer> os_gate;
    id<MTLBuffer> oz_gate;
    id<MTLBuffer> ow_up;
    id<MTLBuffer> os_up;
    id<MTLBuffer> oz_up;
    id<MTLBuffer> ow_down;
    id<MTLBuffer> os_down;
    id<MTLBuffer> oz_down;

    // Per-expert weight buffers owned by VS_BASE (separate copy, zero-slice)
    NSMutableArray<id<MTLBuffer>> *bw_gate;
    NSMutableArray<id<MTLBuffer>> *bs_gate;
    NSMutableArray<id<MTLBuffer>> *bz_gate;
    NSMutableArray<id<MTLBuffer>> *bw_up;
    NSMutableArray<id<MTLBuffer>> *bs_up;
    NSMutableArray<id<MTLBuffer>> *bz_up;
    NSMutableArray<id<MTLBuffer>> *bw_down;
    NSMutableArray<id<MTLBuffer>> *bs_down;
    NSMutableArray<id<MTLBuffer>> *bz_down;

    // Pre-built per-expert MPSGraphTensorData for weights (constant across calls)
    NSMutableArray<MPSGraphTensorData *> *td_wg;
    NSMutableArray<MPSGraphTensorData *> *td_sg;
    NSMutableArray<MPSGraphTensorData *> *td_zg;
    NSMutableArray<MPSGraphTensorData *> *td_wu;
    NSMutableArray<MPSGraphTensorData *> *td_su;
    NSMutableArray<MPSGraphTensorData *> *td_zu;
    NSMutableArray<MPSGraphTensorData *> *td_wd;
    NSMutableArray<MPSGraphTensorData *> *td_sd;
    NSMutableArray<MPSGraphTensorData *> *td_zd;

    // Apple active-expert scratch buffers (per-expert gathered x and outputs)
    id<MTLBuffer> base_x_gather;
    id<MTLBuffer> base_dn_gather;
    NSMutableArray<id<MTLBuffer>> *base_ex_in;
    NSMutableArray<id<MTLBuffer>> *base_ex_out;
    uint32_t base_ex_cap[256];
    float *base_x_f32;
    float *base_wr_f32;
    float *base_logits_f32;
    uint32_t *base_ids;
    float *base_ws;
    uint32_t *base_stok;
    uint32_t *base_inv;

    // Single-expert Apple MPSGraph & compiled executable (dynamic or M=1)
    MPSGraph *act_graph;
    MPSGraphTensor *act_t_x;
    MPSGraphTensor *act_t_wg;
    MPSGraphTensor *act_t_sg;
    MPSGraphTensor *act_t_zg;
    MPSGraphTensor *act_t_wu;
    MPSGraphTensor *act_t_su;
    MPSGraphTensor *act_t_zu;
    MPSGraphTensor *act_t_wd;
    MPSGraphTensor *act_t_sd;
    MPSGraphTensor *act_t_zd;
    MPSGraphTensor *act_t_out;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *act_exec;
    int act_feed_map[10]; // maps exec.feedTensors[k] -> slot 0..9

    // Full-E single-graph compiled MPSGraphExecutable (raced on Mixtral E=8)
    MPSGraph *full_graph;
    MPSGraphExecutable *full_exec;
    NSArray<MPSGraphTensorData *> *full_exec_in;
    NSArray<MPSGraphTensorData *> *full_exec_out;

    // Ours engine
    bm_moe_w4a16 *moe;
} moe_vs_state;

static void moe_release(void *ctx)
{
    @autoreleasepool {
        moe_vs_state *st = ctx;
        if (st == NULL) {
            return;
        }
        bm_moe_w4a16_free(st->moe);
        for (int s = 0; s < 2; s++) {
            st->x[s] = nil;
            st->out[s] = nil;
            st->w_router[s] = nil;
        }
        st->ow_gate = nil;
        st->os_gate = nil;
        st->oz_gate = nil;
        st->ow_up = nil;
        st->os_up = nil;
        st->oz_up = nil;
        st->ow_down = nil;
        st->os_down = nil;
        st->oz_down = nil;
        st->bw_gate = nil;
        st->bs_gate = nil;
        st->bz_gate = nil;
        st->bw_up = nil;
        st->bs_up = nil;
        st->bz_up = nil;
        st->bw_down = nil;
        st->bs_down = nil;
        st->bz_down = nil;
        st->td_wg = nil;
        st->td_sg = nil;
        st->td_zg = nil;
        st->td_wu = nil;
        st->td_su = nil;
        st->td_zu = nil;
        st->td_wd = nil;
        st->td_sd = nil;
        st->td_zd = nil;
        st->base_x_gather = nil;
        st->base_dn_gather = nil;
        st->base_ex_in = nil;
        st->base_ex_out = nil;
        free(st->base_x_f32);
        free(st->base_wr_f32);
        free(st->base_logits_f32);
        free(st->base_ids);
        free(st->base_ws);
        free(st->base_stok);
        free(st->base_inv);
        st->act_graph = nil;
        st->act_t_x = nil;
        st->act_t_wg = nil;
        st->act_t_sg = nil;
        st->act_t_zg = nil;
        st->act_t_wu = nil;
        st->act_t_su = nil;
        st->act_t_zu = nil;
        st->act_t_wd = nil;
        st->act_t_sd = nil;
        st->act_t_zd = nil;
        st->act_t_out = nil;
        st->ed_l0 = nil;
        st->act_exec = nil;
        st->full_graph = nil;
        st->full_exec = nil;
        st->full_exec_in = nil;
        st->full_exec_out = nil;
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Exact pure-double CPU reference (computed ONCE over shared inputs)
// ---------------------------------------------------------------------------

typedef struct moe_ref_data {
    uint32_t sample_count;
    uint32_t sample_tok[MOE_SAMPLE_TOKENS];
    uint32_t active_experts;
    double *out_ref; // [sample_count, H]
    double *out_mag; // [sample_count, H]
} moe_ref_data;

static inline double dequant_w4_f16_exact(const uint8_t *w, const uint16_t *sc,
                                          const uint8_t *z, uint32_t row,
                                          uint32_t col, uint32_t K, uint32_t gs)
{
    uint32_t ng = K / gs;
    uint32_t g = col / gs;
    size_t wi = (size_t)row * (K >> 1) + (col >> 1);
    uint8_t wb = w[wi];
    int q = (col & 1u) ? ((wb >> 4) & 0xFu) : (wb & 0xFu);
    size_t zi = (size_t)row * ng + g;
    uint8_t zb = z[zi >> 1];
    int zp = (zi & 1u) ? ((zb >> 4) & 0xFu) : (zb & 0xFu);
    float s = f16_to_f32(sc[zi]);
    _Float16 dq = (_Float16)(s * (float)(_Float16)(q - zp));
    return (double)dq;
}

static bm_status compute_ref_f64(const moe_vs_state *st, moe_ref_data *ref)
{
    memset(ref, 0, sizeof *ref);
    const bm_moe_w4a16_desc *d = &st->desc;
    const uint32_t M = st->M;
    const uint32_t E = d->num_experts;
    const uint32_t K = d->top_k;
    const uint32_t H = d->hidden;
    const uint32_t I = d->inter;
    const uint32_t gs = d->group_size;

    const uint16_t *xp = (const uint16_t *)st->x[VS_OURS].contents;
    const uint16_t *wrp = (const uint16_t *)st->w_router[VS_OURS].contents;

    // Determine exact count of distinct active experts across ALL M tokens for
    // ideal byte accounting, using double-precision router logits.
    uint8_t active_mask[256] = {0};
    double *wr_f64 = malloc((size_t)E * H * sizeof(double));
    double *x_f64 = malloc((size_t)M * H * sizeof(double));
    double *lg_f64 = malloc((size_t)M * E * sizeof(double));
    if (!wr_f64 || !x_f64 || !lg_f64) {
        free(wr_f64);
        free(x_f64);
        free(lg_f64);
        return BM_ERR_MEMORY;
    }
    for (size_t i = 0u; i < (size_t)E * H; i++) {
        wr_f64[i] = (double)f16_to_f32(wrp[i]);
    }
    for (size_t i = 0u; i < (size_t)M * H; i++) {
        x_f64[i] = (double)f16_to_f32(xp[i]);
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)E, (int)H,
                1.0, x_f64, (int)H, wr_f64, (int)H, 0.0, lg_f64, (int)E);
    free(wr_f64);
    free(x_f64);

    // Deterministic sampled token list (always includes token 0).
    uint32_t scnt = M < MOE_SAMPLE_TOKENS ? M : MOE_SAMPLE_TOKENS;
    ref->sample_count = scnt;
    for (uint32_t si = 0u; si < scnt; si++) {
        ref->sample_tok[si] =
            (scnt == M) ? si : (uint32_t)(((uint64_t)si * (M - 1u)) / (scnt - 1u));
    }

    uint32_t sample_ids[MOE_SAMPLE_TOKENS][16];
    double sample_ws[MOE_SAMPLE_TOKENS][16];
    for (uint32_t m = 0u; m < M; m++) {
        const double *row = lg_f64 + (size_t)m * E;
        double vals[256];
        if (d->router_mode == BM_MOE_ROUTER_SOFTMAX_TOPK) {
            double mx = row[0];
            for (uint32_t e = 1u; e < E; e++) {
                if (row[e] > mx) mx = row[e];
            }
            double sm = 0.0;
            for (uint32_t e = 0u; e < E; e++) {
                vals[e] = exp(row[e] - mx);
                sm += vals[e];
            }
            for (uint32_t e = 0u; e < E; e++) {
                vals[e] /= sm;
            }
        } else {
            memcpy(vals, row, E * sizeof(double));
        }
        uint8_t used[256] = {0};
        uint32_t ids[16];
        double ws[16];
        for (uint32_t s = 0u; s < K; s++) {
            uint32_t bi = 0u;
            double bv = -INFINITY;
            int have = 0;
            for (uint32_t e = 0u; e < E; e++) {
                if (used[e]) continue;
                if (!have || vals[e] > bv) {
                    have = 1;
                    bv = vals[e];
                    bi = e;
                }
            }
            used[bi] = 1u;
            ids[s] = bi;
            ws[s] = bv;
            active_mask[bi] = 1u;
        }
        if (d->router_mode == BM_MOE_ROUTER_TOPK_SOFTMAX) {
            double mx = ws[0];
            for (uint32_t s = 1u; s < K; s++) {
                if (ws[s] > mx) mx = ws[s];
            }
            double sm = 0.0;
            for (uint32_t s = 0u; s < K; s++) {
                ws[s] = exp(ws[s] - mx);
                sm += ws[s];
            }
            for (uint32_t s = 0u; s < K; s++) {
                ws[s] /= sm;
            }
        } else if (d->renorm != 0) {
            double sm = 0.0;
            for (uint32_t s = 0u; s < K; s++) sm += ws[s];
            for (uint32_t s = 0u; s < K; s++) {
                ws[s] = sm > 0.0 ? (ws[s] / sm) : (1.0 / (double)K);
            }
        }
        for (uint32_t si = 0u; si < scnt; si++) {
            if (ref->sample_tok[si] == m) {
                for (uint32_t s = 0u; s < K; s++) {
                    sample_ids[si][s] = ids[s];
                    sample_ws[si][s] = ws[s];
                }
            }
        }
    }
    free(lg_f64);

    uint32_t act_cnt = 0u;
    for (uint32_t e = 0u; e < E; e++) {
        act_cnt += active_mask[e];
    }
    ref->active_experts = act_cnt;

    ref->out_ref = calloc((size_t)scnt * H, sizeof(double));
    ref->out_mag = calloc((size_t)scnt * H, sizeof(double));
    if (!ref->out_ref || !ref->out_mag) {
        free(ref->out_ref);
        free(ref->out_mag);
        ref->out_ref = NULL;
        ref->out_mag = NULL;
        return BM_ERR_MEMORY;
    }

    const uint8_t *wg_all = (const uint8_t *)st->ow_gate.contents;
    const uint16_t *sg_all = (const uint16_t *)st->os_gate.contents;
    const uint8_t *zg_all = (const uint8_t *)st->oz_gate.contents;
    const uint8_t *wu_all = (const uint8_t *)st->ow_up.contents;
    const uint16_t *su_all = (const uint16_t *)st->os_up.contents;
    const uint8_t *zu_all = (const uint8_t *)st->oz_up.contents;
    const uint8_t *wd_all = (const uint8_t *)st->ow_down.contents;
    const uint16_t *sd_all = (const uint16_t *)st->os_down.contents;
    const uint8_t *zd_all = (const uint8_t *)st->oz_down.contents;

    const size_t wgu_e = bm_qgemm_w_bytes(I, H);
    const size_t sgu_e = bm_qgemm_scales_count(I, H, gs);
    const size_t zgu_e = bm_qgemm_zeros_bytes(I, H, gs);
    const size_t wdn_e = bm_qgemm_w_bytes(H, I);
    const size_t sdn_e = bm_qgemm_scales_count(H, I, gs);
    const size_t zdn_e = bm_qgemm_zeros_bytes(H, I, gs);

    const uint32_t (*sids_p)[16] = sample_ids;
    const double (*sws_p)[16] = sample_ws;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply((size_t)scnt, dq, ^(size_t si) {
        uint32_t m = ref->sample_tok[si];
        double *xm = malloc((size_t)H * sizeof(double));
        double *mid = malloc((size_t)I * sizeof(double));
        double *oreg = ref->out_ref + si * H;
        double *omag = ref->out_mag + si * H;
        for (uint32_t j = 0u; j < H; j++) {
            xm[j] = (double)f16_to_f32(xp[(size_t)m * H + j]);
        }
        for (uint32_t s = 0u; s < K; s++) {
            uint32_t eid = sids_p[si][s];
            double ws = sws_p[si][s];
            const uint8_t *wge = wg_all + (size_t)eid * wgu_e;
            const uint16_t *sge = sg_all + (size_t)eid * sgu_e;
            const uint8_t *zge = zg_all + (size_t)eid * zgu_e;
            const uint8_t *wue = wu_all + (size_t)eid * wgu_e;
            const uint16_t *sue = su_all + (size_t)eid * sgu_e;
            const uint8_t *zue = zu_all + (size_t)eid * zgu_e;
            const uint8_t *wde = wd_all + (size_t)eid * wdn_e;
            const uint16_t *sde = sd_all + (size_t)eid * sdn_e;
            const uint8_t *zde = zd_all + (size_t)eid * zdn_e;

            for (uint32_t r = 0u; r < I; r++) {
                double ga = 0.0, ua = 0.0;
                for (uint32_t j = 0u; j < H; j++) {
                    ga += xm[j] *
                          dequant_w4_f16_exact(wge, sge, zge, r, j, H, gs);
                    ua += xm[j] *
                          dequant_w4_f16_exact(wue, sue, zue, r, j, H, gs);
                }
                mid[r] = (ga / (1.0 + exp(-ga))) * ua;
            }
            for (uint32_t h = 0u; h < H; h++) {
                double da = 0.0, dm = 0.0;
                for (uint32_t j = 0u; j < I; j++) {
                    double wv =
                        dequant_w4_f16_exact(wde, sde, zde, h, j, I, gs);
                    double prod = mid[j] * wv;
                    da += prod;
                    dm += fabs(prod);
                }
                oreg[h] += ws * da;
                omag[h] += ws * dm;
            }
        }
        free(xm);
        free(mid);
    });
    return BM_OK;
}

static void check_side(const moe_vs_state *st, const moe_ref_data *ref,
                       int side, int *pass_out, char *txt, size_t txt_size)
{
    const uint16_t *got = (const uint16_t *)st->out[side].contents;
    const uint32_t H = st->desc.hidden;
    int ok = 1;
    double max_err = 0.0;
    double max_tol = 0.0;
    int non_finite = 0;
    for (uint32_t si = 0u; si < ref->sample_count; si++) {
        uint32_t m = ref->sample_tok[si];
        const uint16_t *row = got + (size_t)m * H;
        const double *rrow = ref->out_ref + (size_t)si * H;
        const double *mrow = ref->out_mag + (size_t)si * H;
        for (uint32_t h = 0u; h < H; h++) {
            float gv = f16_to_f32(row[h]);
            if (!isfinite(gv)) {
                non_finite++;
                ok = 0;
                continue;
            }
            double err = fabs((double)gv - rrow[h]);
            double tol = fmax(MOE_OUT_ATOL,
                              MOE_OUT_RTOL * fabs(rrow[h]) +
                                  MOE_MAG_EPS * mrow[h]);
            if (err > max_err) {
                max_err = err;
                max_tol = tol;
            }
            if (err > tol) {
                ok = 0;
            }
        }
    }
    *pass_out = ok;
    if (non_finite > 0) {
        snprintf(txt, txt_size, "bound=acc_f32 non_finite=%d tok=%u/%u",
                 non_finite, ref->sample_count, st->M);
    } else {
        snprintf(txt, txt_size, "bound=acc_f32 max=%.2e tol=%.2e tok=%u/%u",
                 max_err, max_tol, ref->sample_count, st->M);
    }
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Builders (Active-Expert Single-CB + Full-E Single-Graph)
// ---------------------------------------------------------------------------

static MPSGraphTensor *mps_dequant_u4(MPSGraph *g, MPSGraphTensor *w,
                                      MPSGraphTensor *s, MPSGraphTensor *z)
{
    return [g dequantizeTensor:w
                   scaleTensor:s
               zeroPointTensor:z
                      dataType:MPSDataTypeFloat16
                          name:nil];
}

static bm_status build_apple_active_graph(moe_vs_state *st)
{
    const uint32_t H = st->desc.hidden;
    const uint32_t I = st->desc.inter;
    const uint32_t gs = st->desc.group_size;
    const uint32_t ng_h = H / gs;
    const uint32_t ng_i = I / gs;

    MPSGraph *g = [MPSGraph new];
    NSArray<NSNumber *> *x_shape =
        (st->M == 1u) ? @[ @1, @(H) ] : @[ @(-1), @(H) ];
    MPSGraphTensor *tx = [g placeholderWithShape:x_shape
                                        dataType:MPSDataTypeFloat16
                                            name:@"x"];
    MPSGraphTensor *twg = [g placeholderWithShape:@[ @(I), @(H) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"wg"];
    MPSGraphTensor *tsg = [g placeholderWithShape:@[ @(I), @(ng_h) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"sg"];
    MPSGraphTensor *tzg = [g placeholderWithShape:@[ @(I), @(ng_h) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"zg"];
    MPSGraphTensor *twu = [g placeholderWithShape:@[ @(I), @(H) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"wu"];
    MPSGraphTensor *tsu = [g placeholderWithShape:@[ @(I), @(ng_h) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"su"];
    MPSGraphTensor *tzu = [g placeholderWithShape:@[ @(I), @(ng_h) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"zu"];
    MPSGraphTensor *twd = [g placeholderWithShape:@[ @(H), @(I) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"wd"];
    MPSGraphTensor *tsd = [g placeholderWithShape:@[ @(H), @(ng_i) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"sd"];
    MPSGraphTensor *tzd = [g placeholderWithShape:@[ @(H), @(ng_i) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"zd"];

    MPSGraphTensor *dqg = mps_dequant_u4(g, twg, tsg, tzg);
    MPSGraphTensor *dqu = mps_dequant_u4(g, twu, tsu, tzu);
    MPSGraphTensor *dqd = mps_dequant_u4(g, twd, tsd, tzd);

    MPSGraphTensor *dqg_t =
        [g transposeTensor:dqg dimension:-1 withDimension:-2 name:nil];
    MPSGraphTensor *dqu_t =
        [g transposeTensor:dqu dimension:-1 withDimension:-2 name:nil];
    MPSGraphTensor *dqd_t =
        [g transposeTensor:dqd dimension:-1 withDimension:-2 name:nil];

    MPSGraphTensor *gate = [g matrixMultiplicationWithPrimaryTensor:tx
                                                    secondaryTensor:dqg_t
                                                               name:nil];
    MPSGraphTensor *up = [g matrixMultiplicationWithPrimaryTensor:tx
                                                  secondaryTensor:dqu_t
                                                             name:nil];
    MPSGraphTensor *gate_f = [g castTensor:gate
                                    toType:MPSDataTypeFloat32
                                      name:nil];
    MPSGraphTensor *up_f = [g castTensor:up
                                  toType:MPSDataTypeFloat32
                                    name:nil];
    MPSGraphTensor *sig = [g sigmoidWithTensor:gate_f name:nil];
    MPSGraphTensor *silu = [g multiplicationWithPrimaryTensor:gate_f
                                              secondaryTensor:sig
                                                         name:nil];
    MPSGraphTensor *mid_f = [g multiplicationWithPrimaryTensor:silu
                                               secondaryTensor:up_f
                                                          name:nil];
    MPSGraphTensor *mid = [g castTensor:mid_f
                                 toType:MPSDataTypeFloat16
                                   name:nil];
    MPSGraphTensor *out = [g matrixMultiplicationWithPrimaryTensor:mid
                                                   secondaryTensor:dqd_t
                                                              name:nil];

    st->act_graph = g;
    st->act_t_x = tx;
    st->act_t_wg = twg;
    st->act_t_sg = tsg;
    st->act_t_zg = tzg;
    st->act_t_wu = twu;
    st->act_t_su = tsu;
    st->act_t_zu = tzu;
    st->act_t_wd = twd;
    st->act_t_sd = tsd;
    st->act_t_zd = tzd;
    st->act_t_out = out;

    MPSGraphCompilationDescriptor *cd_l0 = [MPSGraphCompilationDescriptor new];
    cd_l0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->ed_l0 = [MPSGraphExecutionDescriptor new];
    st->ed_l0.compilationDescriptor = cd_l0;

    // Compile dynamic/static single-expert MPSGraphExecutable at Level1 and
    // map exec.feedTensors explicitly!
    MPSGraphCompilationDescriptor *cd_l1 = [MPSGraphCompilationDescriptor new];
    cd_l1.optimizationLevel = MPSGraphOptimizationLevel1;
    NSDictionary *ftypes = @{
        tx : [[MPSGraphShapedType alloc] initWithShape:x_shape
                                              dataType:MPSDataTypeFloat16],
        twg : [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(H) ]
                                               dataType:MPSDataTypeUInt4],
        tsg : [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(ng_h) ]
                                               dataType:MPSDataTypeFloat16],
        tzg : [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(ng_h) ]
                                               dataType:MPSDataTypeUInt4],
        twu : [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(H) ]
                                               dataType:MPSDataTypeUInt4],
        tsu : [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(ng_h) ]
                                               dataType:MPSDataTypeFloat16],
        tzu : [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(ng_h) ]
                                               dataType:MPSDataTypeUInt4],
        twd : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(I) ]
                                               dataType:MPSDataTypeUInt4],
        tsd : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(ng_i) ]
                                               dataType:MPSDataTypeFloat16],
        tzd : [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(ng_i) ]
                                               dataType:MPSDataTypeUInt4],
    };
    MPSGraphDevice *gdev =
        [MPSGraphDevice deviceWithMTLDevice:moe_vs_device];
    st->act_exec = [g compileWithDevice:gdev
                                  feeds:ftypes
                          targetTensors:@[ out ]
                       targetOperations:nil
                  compilationDescriptor:cd_l1];
    if (st->act_exec != nil) {
        MPSGraphTensor *slots[10] = {tx,  twg, tsg, tzg, twu,
                                     tsu, tzu, twd, tsd, tzd};
        int ok_map = (st->act_exec.feedTensors.count == 10u &&
                      st->act_exec.targetTensors.count == 1u);
        if (ok_map) {
            for (NSUInteger k = 0; k < 10u; k++) {
                MPSGraphTensor *ft = st->act_exec.feedTensors[k];
                int found = -1;
                for (int j = 0; j < 10; j++) {
                    if (ft == slots[j]) {
                        found = j;
                        break;
                    }
                }
                if (found < 0) {
                    ok_map = 0;
                    break;
                }
                st->act_feed_map[k] = found;
            }
        }
        if (!ok_map) {
            st->act_exec = nil;
        }
    }
    return BM_OK;
}

static bm_status build_apple_full_graph(moe_vs_state *st)
{
    const uint32_t M = st->M;
    const uint32_t E = st->desc.num_experts;
    const uint32_t K = st->desc.top_k;
    const uint32_t H = st->desc.hidden;
    const uint32_t I = st->desc.inter;
    const uint32_t gs = st->desc.group_size;
    const uint32_t ng_h = H / gs;
    const uint32_t ng_i = I / gs;

    MPSGraph *g = [MPSGraph new];
    NSMutableDictionary *ftypes = [NSMutableDictionary new];
    NSMutableDictionary *feeds = [NSMutableDictionary new];

    MPSGraphTensor *tx = [g placeholderWithShape:@[ @(M), @(H) ]
                                        dataType:MPSDataTypeFloat16
                                            name:@"x"];
    MPSGraphTensor *twr = [g placeholderWithShape:@[ @(E), @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"wr"];
    ftypes[tx] = [[MPSGraphShapedType alloc] initWithShape:@[ @(M), @(H) ]
                                                  dataType:MPSDataTypeFloat16];
    ftypes[twr] = [[MPSGraphShapedType alloc] initWithShape:@[ @(E), @(H) ]
                                                   dataType:MPSDataTypeFloat16];
    feeds[tx] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->x[VS_BASE]
                                                        shape:@[ @(M), @(H) ]
                                                     dataType:MPSDataTypeFloat16];
    feeds[twr] =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->w_router[VS_BASE]
                                                shape:@[ @(E), @(H) ]
                                             dataType:MPSDataTypeFloat16];

    // Router in strict float32
    MPSGraphTensor *tx_f = [g castTensor:tx toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *twr_f =
        [g castTensor:twr toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *twr_t =
        [g transposeTensor:twr_f dimension:-1 withDimension:-2 name:nil];
    MPSGraphTensor *logits =
        [g matrixMultiplicationWithPrimaryTensor:tx_f
                                 secondaryTensor:twr_t
                                            name:nil];
    MPSGraphTensor *vals_src = logits;
    if (st->desc.router_mode == BM_MOE_ROUTER_SOFTMAX_TOPK) {
        vals_src = [g softMaxWithTensor:logits axis:-1 name:nil];
    }
    NSArray<MPSGraphTensor *> *tk = [g topKWithSourceTensor:vals_src
                                                       axis:-1
                                                          k:(NSUInteger)K
                                                       name:nil];
    MPSGraphTensor *tk_vals = tk[0];
    MPSGraphTensor *tk_ids = tk[1]; // [M, K] int32
    MPSGraphTensor *tk_w = tk_vals;
    if (st->desc.router_mode == BM_MOE_ROUTER_TOPK_SOFTMAX) {
        tk_w = [g softMaxWithTensor:tk_vals axis:-1 name:nil];
    } else if (st->desc.renorm != 0) {
        MPSGraphTensor *sm = [g reductionSumWithTensor:tk_vals axis:-1 name:nil];
        tk_w = [g divisionWithPrimaryTensor:tk_vals secondaryTensor:sm name:nil];
    }

    MPSGraphTensor *acc = nil;
    for (uint32_t e = 0u; e < E; e++) {
        MPSGraphTensor *twg = [g placeholderWithShape:@[ @(I), @(H) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:nil];
        MPSGraphTensor *tsg = [g placeholderWithShape:@[ @(I), @(ng_h) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tzg = [g placeholderWithShape:@[ @(I), @(ng_h) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:nil];
        MPSGraphTensor *twu = [g placeholderWithShape:@[ @(I), @(H) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:nil];
        MPSGraphTensor *tsu = [g placeholderWithShape:@[ @(I), @(ng_h) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tzu = [g placeholderWithShape:@[ @(I), @(ng_h) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:nil];
        MPSGraphTensor *twd = [g placeholderWithShape:@[ @(H), @(I) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:nil];
        MPSGraphTensor *tsd = [g placeholderWithShape:@[ @(H), @(ng_i) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tzd = [g placeholderWithShape:@[ @(H), @(ng_i) ]
                                             dataType:MPSDataTypeUInt4
                                                 name:nil];
        ftypes[twg] = [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(H) ]
                                                       dataType:MPSDataTypeUInt4];
        ftypes[tsg] =
            [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(ng_h) ]
                                             dataType:MPSDataTypeFloat16];
        ftypes[tzg] =
            [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(ng_h) ]
                                             dataType:MPSDataTypeUInt4];
        ftypes[twu] = [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(H) ]
                                                       dataType:MPSDataTypeUInt4];
        ftypes[tsu] =
            [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(ng_h) ]
                                             dataType:MPSDataTypeFloat16];
        ftypes[tzu] =
            [[MPSGraphShapedType alloc] initWithShape:@[ @(I), @(ng_h) ]
                                             dataType:MPSDataTypeUInt4];
        ftypes[twd] = [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(I) ]
                                                       dataType:MPSDataTypeUInt4];
        ftypes[tsd] =
            [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(ng_i) ]
                                             dataType:MPSDataTypeFloat16];
        ftypes[tzd] =
            [[MPSGraphShapedType alloc] initWithShape:@[ @(H), @(ng_i) ]
                                             dataType:MPSDataTypeUInt4];

        feeds[twg] = st->td_wg[e];
        feeds[tsg] = st->td_sg[e];
        feeds[tzg] = st->td_zg[e];
        feeds[twu] = st->td_wu[e];
        feeds[tsu] = st->td_su[e];
        feeds[tzu] = st->td_zu[e];
        feeds[twd] = st->td_wd[e];
        feeds[tsd] = st->td_sd[e];
        feeds[tzd] = st->td_zd[e];

        MPSGraphTensor *dqg = mps_dequant_u4(g, twg, tsg, tzg);
        MPSGraphTensor *dqu = mps_dequant_u4(g, twu, tsu, tzu);
        MPSGraphTensor *dqd = mps_dequant_u4(g, twd, tsd, tzd);
        MPSGraphTensor *dqg_t =
            [g transposeTensor:dqg dimension:-1 withDimension:-2 name:nil];
        MPSGraphTensor *dqu_t =
            [g transposeTensor:dqu dimension:-1 withDimension:-2 name:nil];
        MPSGraphTensor *dqd_t =
            [g transposeTensor:dqd dimension:-1 withDimension:-2 name:nil];
        MPSGraphTensor *gate = [g matrixMultiplicationWithPrimaryTensor:tx
                                                        secondaryTensor:dqg_t
                                                                   name:nil];
        MPSGraphTensor *up = [g matrixMultiplicationWithPrimaryTensor:tx
                                                      secondaryTensor:dqu_t
                                                                 name:nil];
        MPSGraphTensor *gate_f =
            [g castTensor:gate toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *up_f =
            [g castTensor:up toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *mid_f = [g
            multiplicationWithPrimaryTensor:
                [g multiplicationWithPrimaryTensor:gate_f
                                   secondaryTensor:[g sigmoidWithTensor:gate_f
                                                                   name:nil]
                                              name:nil]
                            secondaryTensor:up_f
                                       name:nil];
        MPSGraphTensor *mid =
            [g castTensor:mid_f toType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensor *dn = [g matrixMultiplicationWithPrimaryTensor:mid
                                                      secondaryTensor:dqd_t
                                                                 name:nil];
        MPSGraphTensor *dn_f =
            [g castTensor:dn toType:MPSDataTypeFloat32 name:nil];

        MPSGraphTensor *ce = [g constantWithScalar:(double)e
                                          dataType:MPSDataTypeInt32];
        MPSGraphTensor *eq = [g equalWithPrimaryTensor:tk_ids
                                       secondaryTensor:ce
                                                  name:nil];
        MPSGraphTensor *eq_f =
            [g castTensor:eq toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *we = [g
            reductionSumWithTensor:[g multiplicationWithPrimaryTensor:eq_f
                                                      secondaryTensor:tk_w
                                                                 name:nil]
                              axis:-1
                              name:nil]; // [M, 1]
        MPSGraphTensor *term = [g multiplicationWithPrimaryTensor:dn_f
                                                  secondaryTensor:we
                                                             name:nil];
        acc = (acc == nil)
                  ? term
                  : [g additionWithPrimaryTensor:acc
                                 secondaryTensor:term
                                            name:nil];
    }
    MPSGraphTensor *out = [g castTensor:acc toType:MPSDataTypeFloat16 name:nil];

    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:moe_vs_device];
    MPSGraphExecutable *exec = [g compileWithDevice:gdev
                                              feeds:ftypes
                                      targetTensors:@[ out ]
                                   targetOperations:nil
                              compilationDescriptor:cd];
    if (exec == nil) {
        return BM_OK;
    }
    NSMutableArray<MPSGraphTensorData *> *ord_in = [NSMutableArray new];
    for (MPSGraphTensor *ft in exec.feedTensors) {
        MPSGraphTensorData *td = feeds[ft];
        if (td == nil) {
            return BM_OK;
        }
        [ord_in addObject:td];
    }
    MPSGraphTensorData *td_out =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out[VS_BASE]
                                                shape:@[ @(M), @(H) ]
                                             dataType:MPSDataTypeFloat16];
    if (exec.targetTensors.count != 1u || exec.targetTensors[0] != out) {
        return BM_OK;
    }
    st->full_graph = g;
    st->full_exec = exec;
    st->full_exec_in = ord_in;
    st->full_exec_out = @[ td_out ];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Apple Execution & Symmetric Event Wait
// ---------------------------------------------------------------------------

static bm_status commit_and_wait_apple(MPSCommandBuffer *mcb, int use_event)
{
    id<MTLCommandBuffer> cb = mcb.commandBuffer;
    if (use_event) {
        uint64_t sig = ++moe_vs_signals;
        [cb encodeSignalEvent:moe_vs_event value:sig];
        [mcb commit];
        uint64_t spin_until = bm_cpu_now_ns() + MOE_SPIN_NS;
        while (moe_vs_event.signaledValue < sig) {
            if (bm_cpu_now_ns() >= spin_until) {
                if (![moe_vs_event waitUntilSignaledValue:sig
                                                timeoutMS:MOE_TIMEOUT_MS]) {
                    return BM_ERR_GPU;
                }
                break;
            }
            __asm__ volatile("yield");
        }
        return BM_OK;
    }
    [mcb commit];
    [mcb waitUntilCompleted];
    return (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK : BM_ERR_GPU;
}

static bm_status run_base_active(moe_vs_state *st, moe_base_id bid,
                                 int use_event)
{
    const bm_moe_w4a16_desc *d = &st->desc;
    const uint32_t M = st->M;
    const uint32_t E = d->num_experts;
    const uint32_t K = d->top_k;
    const uint32_t H = d->hidden;
    const uint32_t n_tot = M * K;

    // 1. Accelerate router (f16 -> f32 + cblas_sgemm) + exact f32 top-k softmax
    const __fp16 *xp = (const __fp16 *)st->x[VS_BASE].contents;
    size_t mh = (size_t)M * H;
    size_t i = 0u;
    for (; i + 8u <= mh; i += 8u) {
        float16x8_t v = vld1q_f16(xp + i);
        vst1q_f32(st->base_x_f32 + i, vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(st->base_x_f32 + i + 4u, vcvt_f32_f16(vget_high_f16(v)));
    }
    for (; i < mh; i++) {
        st->base_x_f32[i] = (float)xp[i];
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)E, (int)H,
                1.0f, st->base_x_f32, (int)H, st->base_wr_f32, (int)H, 0.0f,
                st->base_logits_f32, (int)E);

    uint32_t ecnt[256] = {0};
    for (uint32_t m = 0u; m < M; m++) {
        const float *row = st->base_logits_f32 + (size_t)m * E;
        float vals[256];
        if (d->router_mode == BM_MOE_ROUTER_SOFTMAX_TOPK) {
            float mx = row[0];
            for (uint32_t e = 1u; e < E; e++) {
                if (row[e] > mx) mx = row[e];
            }
            float sm = 0.0f;
            for (uint32_t e = 0u; e < E; e++) {
                vals[e] = expf(row[e] - mx);
                sm += vals[e];
            }
            float inv = 1.0f / sm;
            for (uint32_t e = 0u; e < E; e++) vals[e] *= inv;
        } else {
            memcpy(vals, row, E * sizeof(float));
        }
        uint8_t used[256] = {0};
        uint32_t ids[16];
        float ws[16];
        for (uint32_t s = 0u; s < K; s++) {
            uint32_t bi = 0u;
            float bv = -INFINITY;
            int have = 0;
            for (uint32_t e = 0u; e < E; e++) {
                if (used[e]) continue;
                if (!have || vals[e] > bv) {
                    have = 1;
                    bv = vals[e];
                    bi = e;
                }
            }
            used[bi] = 1u;
            ids[s] = bi;
            ws[s] = bv;
        }
        if (d->router_mode == BM_MOE_ROUTER_TOPK_SOFTMAX) {
            float mx = ws[0];
            for (uint32_t s = 1u; s < K; s++) {
                if (ws[s] > mx) mx = ws[s];
            }
            float sm = 0.0f;
            for (uint32_t s = 0u; s < K; s++) {
                ws[s] = expf(ws[s] - mx);
                sm += ws[s];
            }
            float inv = 1.0f / sm;
            for (uint32_t s = 0u; s < K; s++) ws[s] *= inv;
        } else if (d->renorm != 0) {
            float sm = 0.0f;
            for (uint32_t s = 0u; s < K; s++) sm += ws[s];
            float inv = sm > 0.0f ? (1.0f / sm) : (1.0f / (float)K);
            for (uint32_t s = 0u; s < K; s++) {
                ws[s] = sm > 0.0f ? (ws[s] * inv) : inv;
            }
        }
        for (uint32_t s = 0u; s < K; s++) {
            st->base_ids[(size_t)m * K + s] = ids[s];
            st->base_ws[(size_t)m * K + s] = ws[s];
            ecnt[ids[s]]++;
        }
    }

    uint32_t eoff[256], ecur[256];
    uint32_t acc = 0u;
    for (uint32_t e = 0u; e < E; e++) {
        eoff[e] = acc;
        ecur[e] = acc;
        acc += ecnt[e];
    }
    for (uint32_t idx = 0u; idx < n_tot; idx++) {
        uint32_t e = st->base_ids[idx];
        uint32_t pos = ecur[e]++;
        st->base_stok[pos] = idx / K;
        st->base_inv[idx] = pos;
    }

    // Ensure per-expert MTLBuffers have capacity for ecnt[e], and gather x
    const uint16_t *x16 = (const uint16_t *)st->x[VS_BASE].contents;
    if (M > 1u) {
        for (uint32_t e = 0u; e < E; e++) {
            uint32_t c = ecnt[e];
            if (c == 0u) continue;
            if (c > st->base_ex_cap[e]) {
                st->base_ex_in[e] = new_shared((size_t)c * H * 2u);
                st->base_ex_out[e] = new_shared((size_t)c * H * 2u);
                st->base_ex_cap[e] = c;
            }
            uint16_t *dst = (uint16_t *)st->base_ex_in[e].contents;
            for (uint32_t r = 0u; r < c; r++) {
                memcpy(dst + (size_t)r * H,
                       x16 + (size_t)st->base_stok[eoff[e] + r] * H,
                       (size_t)H * 2u);
            }
        }
    } else {
        for (uint32_t e = 0u; e < E; e++) {
            if (ecnt[e] == 0u) continue;
            if (st->base_ex_cap[e] < 1u) {
                st->base_ex_in[e] = st->x[VS_BASE];
                st->base_ex_out[e] = new_shared((size_t)H * 2u);
                st->base_ex_cap[e] = 1u;
            }
        }
    }

    // 2. Single-CB MPSGraph dispatch over ONLY active experts
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:moe_vs_queue];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }
        MPSGraphTensorData *td_x_m1 =
            (M == 1u)
                ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->x[VS_BASE]
                                                          shape:@[ @1, @(H) ]
                                                       dataType:MPSDataTypeFloat16]
                : nil;
        for (uint32_t e = 0u; e < E; e++) {
            uint32_t c = ecnt[e];
            if (c == 0u) continue;
            NSArray<NSNumber *> *sh = @[ @(c), @(H) ];
            MPSGraphTensorData *td_x =
                (M == 1u) ? td_x_m1
                          : [[MPSGraphTensorData alloc]
                                initWithMTLBuffer:st->base_ex_in[e]
                                            shape:sh
                                         dataType:MPSDataTypeFloat16];
            MPSGraphTensorData *td_o =
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->base_ex_out[e]
                                                        shape:sh
                                                     dataType:MPSDataTypeFloat16];
            if (bid == MOE_BASE_ACT_EX && st->act_exec != nil) {
                MPSGraphTensorData *slots[10] = {
                    td_x,         st->td_wg[e], st->td_sg[e], st->td_zg[e],
                    st->td_wu[e], st->td_su[e], st->td_zu[e], st->td_wd[e],
                    st->td_sd[e], st->td_zd[e]};
                MPSGraphTensorData *ord[10];
                for (int k = 0; k < 10; k++) {
                    ord[k] = slots[st->act_feed_map[k]];
                }
                NSArray<MPSGraphTensorData *> *in_arr =
                    [NSArray arrayWithObjects:ord count:10];
                [st->act_exec encodeToCommandBuffer:mcb
                                        inputsArray:in_arr
                                       resultsArray:@[ td_o ]
                                executionDescriptor:nil];
            } else {
                NSDictionary *fd = @{
                    st->act_t_x : td_x,
                    st->act_t_wg : st->td_wg[e],
                    st->act_t_sg : st->td_sg[e],
                    st->act_t_zg : st->td_zg[e],
                    st->act_t_wu : st->td_wu[e],
                    st->act_t_su : st->td_su[e],
                    st->act_t_zu : st->td_zu[e],
                    st->act_t_wd : st->td_wd[e],
                    st->act_t_sd : st->td_sd[e],
                    st->act_t_zd : st->td_zd[e],
                };
                NSDictionary *rd = @{st->act_t_out : td_o};
                [st->act_graph encodeToCommandBuffer:mcb
                                               feeds:fd
                                    targetOperations:nil
                                   resultsDictionary:rd
                                 executionDescriptor:(bid == MOE_BASE_ACT_L0
                                                          ? st->ed_l0
                                                          : nil)];
            }
        }
        bm_status wst = commit_and_wait_apple(mcb, use_event);
        if (wst != BM_OK) {
            return wst;
        }
    }

    // 3. Weighted float32 combine into out[VS_BASE] (NEON vectorized)
    const __fp16 *ex_ptrs[256];
    for (uint32_t e = 0u; e < E; e++) {
        ex_ptrs[e] = (ecnt[e] > 0u) ? (const __fp16 *)st->base_ex_out[e].contents
                                    : NULL;
    }
    __fp16 *outp = (__fp16 *)st->out[VS_BASE].contents;
    if (M >= 32u) {
        const __fp16 *const *ptrs = ex_ptrs;
        const uint32_t *eoff_p = eoff;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply((size_t)M, dq, ^(size_t m) {
            __fp16 *op = outp + m * H;
            const uint32_t *ip = st->base_inv + m * K;
            const uint32_t *idp = st->base_ids + m * K;
            const float *wp = st->base_ws + m * K;
            const __fp16 *src[16];
            for (uint32_t s = 0u; s < K; s++) {
                uint32_t e = idp[s];
                uint32_t loc = ip[s] - eoff_p[e];
                src[s] = ptrs[e] + (size_t)loc * H;
            }
            for (uint32_t h = 0u; h < H; h += 8u) {
                float32x4_t s0 = vdupq_n_f32(0.0f);
                float32x4_t s1 = vdupq_n_f32(0.0f);
                for (uint32_t s = 0u; s < K; s++) {
                    float16x8_t v = vld1q_f16(src[s] + h);
                    float32x4_t wv = vdupq_n_f32(wp[s]);
                    s0 = vfmaq_f32(s0, wv, vcvt_f32_f16(vget_low_f16(v)));
                    s1 = vfmaq_f32(s1, wv, vcvt_f32_f16(vget_high_f16(v)));
                }
                vst1q_f16(op + h,
                          vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
            }
        });
    } else {
        for (uint32_t m = 0u; m < M; m++) {
            __fp16 *op = outp + (size_t)m * H;
            const uint32_t *ip = st->base_inv + (size_t)m * K;
            const uint32_t *idp = st->base_ids + (size_t)m * K;
            const float *wp = st->base_ws + (size_t)m * K;
            const __fp16 *src[16];
            for (uint32_t s = 0u; s < K; s++) {
                uint32_t e = idp[s];
                uint32_t loc = ip[s] - eoff[e];
                src[s] = ex_ptrs[e] + (size_t)loc * H;
            }
            for (uint32_t h = 0u; h < H; h += 8u) {
                float32x4_t s0 = vdupq_n_f32(0.0f);
                float32x4_t s1 = vdupq_n_f32(0.0f);
                for (uint32_t s = 0u; s < K; s++) {
                    float16x8_t v = vld1q_f16(src[s] + h);
                    float32x4_t wv = vdupq_n_f32(wp[s]);
                    s0 = vfmaq_f32(s0, wv, vcvt_f32_f16(vget_low_f16(v)));
                    s1 = vfmaq_f32(s1, wv, vcvt_f32_f16(vget_high_f16(v)));
                }
                vst1q_f16(op + h,
                          vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
            }
        }
    }
    return BM_OK;
}

static bm_status run_base_full(moe_vs_state *st, int use_event)
{
    if (st->full_exec == nil) {
        return BM_ERR_METAL;
    }
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:moe_vs_queue];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }
        [st->full_exec encodeToCommandBuffer:mcb
                                 inputsArray:st->full_exec_in
                                resultsArray:st->full_exec_out
                         executionDescriptor:nil];
        return commit_and_wait_apple(mcb, use_event);
    }
}

static bm_status run_base_once(moe_vs_state *st, moe_base_id bid, int use_event)
{
    if (bid == MOE_BASE_FULL_EX) {
        return run_base_full(st, use_event);
    }
    return run_base_active(st, bid, use_event);
}

static bm_status trial_base(moe_vs_state *st, moe_base_id bid, int use_event,
                            double *median_ns_out)
{
    uint64_t w0 = bm_cpu_now_ns();
    do {
        bm_status s = run_base_once(st, bid, use_event);
        if (s != BM_OK) {
            return s;
        }
    } while (bm_cpu_now_ns() - w0 < MOE_TRIAL_WARM_NS);

    double samples[MOE_TRIAL_SAMPLES];
    for (int i = 0; i < MOE_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_base_once(st, bid, use_event);
        if (s != BM_OK) {
            return s;
        }
        samples[i] = (double)(bm_cpu_now_ns() - t0);
    }
    qsort(samples, MOE_TRIAL_SAMPLES, sizeof(double), cmp_double);
    *median_ns_out = samples[MOE_TRIAL_SAMPLES / 2];
    return BM_OK;
}

static bm_status moe_sample(void *ctx, int side, uint32_t calls, uint64_t *ns)
{
    @autoreleasepool {
        moe_vs_state *st = ctx;
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status s;
            if (side == VS_OURS) {
                s = bm_moe_w4a16_run(st->moe, st->M,
                                     (__bridge void *)st->x[VS_OURS],
                                     (__bridge void *)st->out[VS_OURS],
                                     BM_MOE_AUTO, NULL);
            } else {
                s = run_base_once(st, st->base_id, st->base_use_event);
            }
            if (s != BM_OK) {
                return s;
            }
        }
        *ns = bm_cpu_now_ns() - t0;
        return BM_OK;
    }
}

static bm_status vs_moe_prepare_inner(const vs_request *request, vs_pair *pair,
                                      char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->dim_count != 1 ||
        request->dims[0] == 0u || request->dims[0] > 65536u) {
        snprintf(message, message_size,
                 "%s: size must be a single token count M (1..65536)",
                 request ? request->name : "moe");
        return BM_ERR_ARG;
    }

    bm_moe_w4a16_desc d = {0};
    int race_full = 0;
    if (strcmp(request->name, "moe.w4a16.qwen3.decode") == 0 ||
        strcmp(request->name, "moe.w4a16.qwen3.prefill") == 0) {
        d = (bm_moe_w4a16_desc){
            .num_experts = 128u,
            .top_k = 8u,
            .hidden = 2048u,
            .inter = 768u,
            .group_size = 64u,
            .has_zeros = 1,
            .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
            .renorm = 1,
        };
        race_full = 0;
    } else if (strcmp(request->name, "moe.w4a16.mixtral.decode") == 0 ||
               strcmp(request->name, "moe.w4a16.mixtral.prefill") == 0) {
        d = (bm_moe_w4a16_desc){
            .num_experts = 8u,
            .top_k = 2u,
            .hidden = 4096u,
            .inter = 14336u,
            .group_size = 64u,
            .has_zeros = 1,
            .router_mode = BM_MOE_ROUTER_TOPK_SOFTMAX,
            .renorm = 0,
        };
        race_full = 1;
    } else {
        snprintf(message, message_size, "unknown moe case '%s'", request->name);
        return BM_ERR_ARG;
    }

    bm_status status = open_metal(message, message_size);
    if (status != BM_OK) {
        return status;
    }

    const uint32_t M = (uint32_t)request->dims[0];
    const uint32_t E = d.num_experts;
    const uint32_t K = d.top_k;
    const uint32_t H = d.hidden;
    const uint32_t I = d.inter;
    const uint32_t gs = d.group_size;
    const uint32_t ng_h = H / gs;
    const uint32_t ng_i = I / gs;

    bm_moe_w4a16_plan plan = {0};
    status = bm_moe_w4a16_plan_make(&d, M, &plan);
    if (status != BM_OK) {
        snprintf(message, message_size, "%s: plan failed: %s", request->name,
                 bm_status_str(status));
        return status;
    }

    moe_vs_state *st = calloc(1, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "%s: out of memory", request->name);
        return BM_ERR_MEMORY;
    }
    st->desc = d;
    st->M = M;
    st->corrupt = request->corrupt;
    st->race_full = race_full;

    // Allocate separate x, out, w_router per side, monolithic weights for
    // VS_OURS, and per-expert weight buffers for VS_BASE.
    for (int s = 0; s < 2; s++) {
        st->x[s] = new_shared(plan.x_bytes);
        st->out[s] = new_shared(plan.out_bytes);
        st->w_router[s] = new_shared(plan.router_bytes);
        if (!st->x[s] || !st->out[s] || !st->w_router[s]) {
            moe_release(st);
            snprintf(message, message_size, "%s: cannot allocate I/O buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }
    }
    st->ow_gate = new_shared(plan.gate_w_bytes);
    st->os_gate = new_shared(plan.gate_s_bytes);
    st->oz_gate = new_shared(plan.gate_z_bytes);
    st->ow_up = new_shared(plan.gate_w_bytes);
    st->os_up = new_shared(plan.gate_s_bytes);
    st->oz_up = new_shared(plan.gate_z_bytes);
    st->ow_down = new_shared(plan.down_w_bytes);
    st->os_down = new_shared(plan.down_s_bytes);
    st->oz_down = new_shared(plan.down_z_bytes);
    if (!st->ow_gate || !st->os_gate || !st->oz_gate || !st->ow_up ||
        !st->os_up || !st->oz_up || !st->ow_down || !st->os_down ||
        !st->oz_down) {
        moe_release(st);
        snprintf(message, message_size, "%s: cannot allocate weight buffers",
                 request->name);
        return BM_ERR_MEMORY;
    }

    const uint64_t seed =
        0x510E0000ull ^ ((uint64_t)E << 24) ^ ((uint64_t)M << 4);
    fill_f16_fast(st->x[VS_OURS].contents, (size_t)M * H, seed + 1u, -1.0f,
                  1.0f);
    fill_f16_fast(st->w_router[VS_OURS].contents, (size_t)E * H, seed + 2u,
                  -0.06f, 0.06f);
    fill_w4_experts(st->ow_gate.contents, st->os_gate.contents,
                    st->oz_gate.contents, E, I, H, gs, 0.004f, seed + 3u);
    fill_w4_experts(st->ow_up.contents, st->os_up.contents, st->oz_up.contents,
                    E, I, H, gs, 0.004f, seed + 4u);
    fill_w4_experts(st->ow_down.contents, st->os_down.contents,
                    st->oz_down.contents, E, H, I, gs, 0.002f, seed + 5u);

    memcpy(st->x[VS_BASE].contents, st->x[VS_OURS].contents, plan.x_bytes);
    memcpy(st->w_router[VS_BASE].contents, st->w_router[VS_OURS].contents,
           plan.router_bytes);

    // Populate VS_BASE's separate per-expert weight buffers and TensorData
    const size_t wgu_e = bm_qgemm_w_bytes(I, H);
    const size_t sgu_e = bm_qgemm_scales_count(I, H, gs) * 2u;
    const size_t zgu_e = bm_qgemm_zeros_bytes(I, H, gs);
    const size_t wdn_e = bm_qgemm_w_bytes(H, I);
    const size_t sdn_e = bm_qgemm_scales_count(H, I, gs) * 2u;
    const size_t zdn_e = bm_qgemm_zeros_bytes(H, I, gs);

    st->bw_gate = [NSMutableArray arrayWithCapacity:E];
    st->bs_gate = [NSMutableArray arrayWithCapacity:E];
    st->bz_gate = [NSMutableArray arrayWithCapacity:E];
    st->bw_up = [NSMutableArray arrayWithCapacity:E];
    st->bs_up = [NSMutableArray arrayWithCapacity:E];
    st->bz_up = [NSMutableArray arrayWithCapacity:E];
    st->bw_down = [NSMutableArray arrayWithCapacity:E];
    st->bs_down = [NSMutableArray arrayWithCapacity:E];
    st->bz_down = [NSMutableArray arrayWithCapacity:E];
    st->td_wg = [NSMutableArray arrayWithCapacity:E];
    st->td_sg = [NSMutableArray arrayWithCapacity:E];
    st->td_zg = [NSMutableArray arrayWithCapacity:E];
    st->td_wu = [NSMutableArray arrayWithCapacity:E];
    st->td_su = [NSMutableArray arrayWithCapacity:E];
    st->td_zu = [NSMutableArray arrayWithCapacity:E];
    st->td_wd = [NSMutableArray arrayWithCapacity:E];
    st->td_sd = [NSMutableArray arrayWithCapacity:E];
    st->td_zd = [NSMutableArray arrayWithCapacity:E];
    st->base_ex_in = [NSMutableArray arrayWithCapacity:E];
    st->base_ex_out = [NSMutableArray arrayWithCapacity:E];

    for (uint32_t e = 0u; e < E; e++) {
        id<MTLBuffer> bg = new_shared(wgu_e);
        id<MTLBuffer> sg = new_shared(sgu_e);
        id<MTLBuffer> zg = new_shared(zgu_e);
        id<MTLBuffer> bu = new_shared(wgu_e);
        id<MTLBuffer> su = new_shared(sgu_e);
        id<MTLBuffer> zu = new_shared(zgu_e);
        id<MTLBuffer> bd = new_shared(wdn_e);
        id<MTLBuffer> sd = new_shared(sdn_e);
        id<MTLBuffer> zd = new_shared(zdn_e);
        if (!bg || !sg || !zg || !bu || !su || !zu || !bd || !sd || !zd) {
            moe_release(st);
            snprintf(message, message_size,
                     "%s: cannot allocate baseline expert buffers",
                     request->name);
            return BM_ERR_MEMORY;
        }
        memcpy(bg.contents, (const uint8_t *)st->ow_gate.contents + e * wgu_e,
               wgu_e);
        memcpy(sg.contents, (const uint8_t *)st->os_gate.contents + e * sgu_e,
               sgu_e);
        memcpy(zg.contents, (const uint8_t *)st->oz_gate.contents + e * zgu_e,
               zgu_e);
        memcpy(bu.contents, (const uint8_t *)st->ow_up.contents + e * wgu_e,
               wgu_e);
        memcpy(su.contents, (const uint8_t *)st->os_up.contents + e * sgu_e,
               sgu_e);
        memcpy(zu.contents, (const uint8_t *)st->oz_up.contents + e * zgu_e,
               zgu_e);
        memcpy(bd.contents, (const uint8_t *)st->ow_down.contents + e * wdn_e,
               wdn_e);
        memcpy(sd.contents, (const uint8_t *)st->os_down.contents + e * sdn_e,
               sdn_e);
        memcpy(zd.contents, (const uint8_t *)st->oz_down.contents + e * zdn_e,
               zdn_e);
        [st->bw_gate addObject:bg];
        [st->bs_gate addObject:sg];
        [st->bz_gate addObject:zg];
        [st->bw_up addObject:bu];
        [st->bs_up addObject:su];
        [st->bz_up addObject:zu];
        [st->bw_down addObject:bd];
        [st->bs_down addObject:sd];
        [st->bz_down addObject:zd];

        [st->td_wg addObject:[[MPSGraphTensorData alloc]
                                 initWithMTLBuffer:bg
                                             shape:@[ @(I), @(H) ]
                                          dataType:MPSDataTypeUInt4]];
        [st->td_sg addObject:[[MPSGraphTensorData alloc]
                                 initWithMTLBuffer:sg
                                             shape:@[ @(I), @(ng_h) ]
                                          dataType:MPSDataTypeFloat16]];
        [st->td_zg addObject:[[MPSGraphTensorData alloc]
                                 initWithMTLBuffer:zg
                                             shape:@[ @(I), @(ng_h) ]
                                          dataType:MPSDataTypeUInt4]];
        [st->td_wu addObject:[[MPSGraphTensorData alloc]
                                 initWithMTLBuffer:bu
                                             shape:@[ @(I), @(H) ]
                                          dataType:MPSDataTypeUInt4]];
        [st->td_su addObject:[[MPSGraphTensorData alloc]
                                 initWithMTLBuffer:su
                                             shape:@[ @(I), @(ng_h) ]
                                          dataType:MPSDataTypeFloat16]];
        [st->td_zu addObject:[[MPSGraphTensorData alloc]
                                 initWithMTLBuffer:zu
                                             shape:@[ @(I), @(ng_h) ]
                                          dataType:MPSDataTypeUInt4]];
        [st->td_wd addObject:[[MPSGraphTensorData alloc]
                                 initWithMTLBuffer:bd
                                             shape:@[ @(H), @(I) ]
                                          dataType:MPSDataTypeUInt4]];
        [st->td_sd addObject:[[MPSGraphTensorData alloc]
                                 initWithMTLBuffer:sd
                                             shape:@[ @(H), @(ng_i) ]
                                          dataType:MPSDataTypeFloat16]];
        [st->td_zd addObject:[[MPSGraphTensorData alloc]
                                 initWithMTLBuffer:zd
                                             shape:@[ @(H), @(ng_i) ]
                                          dataType:MPSDataTypeUInt4]];

        [st->base_ex_in addObject:(id)[NSNull null]];
        [st->base_ex_out addObject:(id)[NSNull null]];
        st->base_ex_cap[e] = 0u;
    }

    st->base_x_f32 = malloc((size_t)M * H * sizeof(float));
    st->base_wr_f32 = malloc((size_t)E * H * sizeof(float));
    st->base_logits_f32 = malloc((size_t)M * E * sizeof(float));
    st->base_ids = malloc((size_t)M * K * sizeof(uint32_t));
    st->base_ws = malloc((size_t)M * K * sizeof(float));
    st->base_stok = malloc((size_t)M * K * sizeof(uint32_t));
    st->base_inv = malloc((size_t)M * K * sizeof(uint32_t));
    if (!st->base_x_f32 || !st->base_wr_f32 || !st->base_logits_f32 ||
        !st->base_ids || !st->base_ws || !st->base_stok || !st->base_inv) {
        moe_release(st);
        snprintf(message, message_size, "%s: out of host scratch memory",
                 request->name);
        return BM_ERR_MEMORY;
    }
    const uint16_t *wr_base_16 = (const uint16_t *)st->w_router[VS_BASE].contents;
    for (size_t i = 0u; i < (size_t)E * H; i++) {
        st->base_wr_f32[i] = f16_to_f32(wr_base_16[i]);
    }

    // Compute ONE exact pure-double reference on the shared inputs.
    moe_ref_data ref;
    status = compute_ref_f64(st, &ref);
    if (status != BM_OK) {
        moe_release(st);
        snprintf(message, message_size, "%s: reference failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    // Create and prepare ours engine
    bm_moe_w4a16_weights ours_w = {
        .w_router = (__bridge void *)st->w_router[VS_OURS],
        .w_gate = (__bridge void *)st->ow_gate,
        .s_gate = (__bridge void *)st->os_gate,
        .z_gate = (__bridge void *)st->oz_gate,
        .w_up = (__bridge void *)st->ow_up,
        .s_up = (__bridge void *)st->os_up,
        .z_up = (__bridge void *)st->oz_up,
        .w_down = (__bridge void *)st->ow_down,
        .s_down = (__bridge void *)st->os_down,
        .z_down = (__bridge void *)st->oz_down,
    };
    status = bm_moe_w4a16_create((__bridge void *)moe_vs_device,
                                 (__bridge void *)moe_vs_queue, &d, &ours_w,
                                 &st->moe);
    if (status == BM_OK) {
        status = bm_moe_w4a16_prepare(st->moe, M);
    }
    if (status != BM_OK) {
        free(ref.out_ref);
        free(ref.out_mag);
        moe_release(st);
        snprintf(message, message_size, "%s: bm_moe_w4a16 init failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    // Build Apple MPSGraph candidates
    build_apple_active_graph(st);
    if (race_full) {
        build_apple_full_graph(st);
    }

    // Race every applicable exact Apple MPSGraph candidate
    double cand_ns[MOE_BASE_COUNT];
    int cand_valid[MOE_BASE_COUNT] = {0};
    for (int ci = 0; ci < MOE_BASE_COUNT; ci++) {
        cand_ns[ci] = INFINITY;
    }
    int n_cands = race_full ? MOE_BASE_COUNT : 3;
    for (int ci = 0; ci < n_cands; ci++) {
        if (ci == MOE_BASE_ACT_EX && st->act_exec == nil) continue;
        if (ci == MOE_BASE_FULL_EX && st->full_exec == nil) continue;
        memset(st->out[VS_BASE].contents, 0, plan.out_bytes);
        bm_status rs = run_base_once(st, (moe_base_id)ci, 0);
        if (rs != BM_OK) continue;
        int cpass = 0;
        char ctxt[sizeof pair->check[0]];
        check_side(st, &ref, VS_BASE, &cpass, ctxt, sizeof ctxt);
        if (cpass) {
            double med_ns = INFINITY;
            if (trial_base(st, (moe_base_id)ci, 0, &med_ns) == BM_OK) {
                cand_ns[ci] = med_ns;
                cand_valid[ci] = 1;
            }
        }
    }

    int best = -1;
    double best_ns = INFINITY;
    for (int ci = 0; ci < n_cands; ci++) {
        if (cand_valid[ci] && cand_ns[ci] < best_ns) {
            best_ns = cand_ns[ci];
            best = ci;
        }
    }
    if (best < 0) {
        free(ref.out_ref);
        free(ref.out_mag);
        moe_release(st);
        snprintf(message, message_size,
                 "%s: no Apple MPSGraph candidate passed accuracy check",
                 request->name);
        return BM_ERR_GPU;
    }
    st->base_id = (moe_base_id)best;
    if (st->base_id != MOE_BASE_FULL_EX) {
        st->full_exec = nil;
        st->full_graph = nil;
        st->full_exec_in = nil;
        st->full_exec_out = nil;
    }
    if (st->base_id != MOE_BASE_ACT_EX) {
        st->act_exec = nil;
    }

    // Symmetric MTLSharedEvent spin-wait trial on the winning Apple candidate
    double base_ev_ns = INFINITY;
    status = trial_base(st, st->base_id, 1, &base_ev_ns);
    if (status != BM_OK) {
        free(ref.out_ref);
        free(ref.out_mag);
        moe_release(st);
        snprintf(message, message_size, "%s: %s event trial failed: %s",
                 request->name, moe_base_names[best], bm_status_str(status));
        return status;
    }
    // Compare at 0.1 ns display precision so chosen always matches trials.
    long long best_r = llround(best_ns * 10.0);
    long long ev_r = llround(base_ev_ns * 10.0);
    st->base_use_event = (ev_r < best_r) ? 1 : 0;

    // Clean verification runs on both sides
    memset(st->out[VS_OURS].contents, 0, plan.out_bytes);
    memset(st->out[VS_BASE].contents, 0, plan.out_bytes);
    status = bm_moe_w4a16_run(st->moe, M, (__bridge void *)st->x[VS_OURS],
                              (__bridge void *)st->out[VS_OURS], BM_MOE_AUTO,
                              NULL);
    if (status == BM_OK) {
        status = run_base_once(st, st->base_id, st->base_use_event);
    }
    if (status != BM_OK) {
        free(ref.out_ref);
        free(ref.out_mag);
        moe_release(st);
        snprintf(message, message_size, "%s: verification run failed: %s",
                 request->name, bm_status_str(status));
        return status;
    }

    if (st->corrupt == VS_OURS) {
        ((uint16_t *)st->out[VS_OURS].contents)[0] = 0x7e00u;
    } else if (st->corrupt == VS_BASE) {
        ((uint16_t *)st->out[VS_BASE].contents)[0] = 0x7e00u;
    }

    check_side(st, &ref, VS_OURS, &pair->check_pass[VS_OURS],
               pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
    check_side(st, &ref, VS_BASE, &pair->check_pass[VS_BASE],
               pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

    const uint32_t act_e = ref.active_experts;
    free(ref.out_ref);
    free(ref.out_mag);

    // Format trials and base_call identically to vs_transformer.m
    pair->trials[0] = '\0';
    size_t pos_str = 0u;
    int first = 1;
    for (int ci = 0; ci < n_cands; ci++) {
        if (!cand_valid[ci]) continue;
        int n_wr = snprintf(pair->trials + pos_str,
                            sizeof pair->trials - pos_str, "%s%s=%.1f",
                            first ? "" : " ", moe_base_names[ci], cand_ns[ci]);
        first = 0;
        if (n_wr < 0 || (size_t)n_wr >= sizeof pair->trials - pos_str) {
            break;
        }
        pos_str += (size_t)n_wr;
    }
    if (pos_str < sizeof pair->trials) {
        snprintf(pair->trials + pos_str, sizeof pair->trials - pos_str,
                 " %s.ev=%.1f", moe_base_names[best], base_ev_ns);
    }
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             moe_base_names[best], st->base_use_event ? ".ev" : "");

    // Ideal active DRAM bytes (router + distinct active experts + x + out)
    const double per_e_bytes =
        (double)(2u * (wgu_e + sgu_e + zgu_e) + (wdn_e + sdn_e + zdn_e));
    pair->bytes = (double)plan.router_bytes + (double)act_e * per_e_bytes +
                  (double)plan.x_bytes + (double)plan.out_bytes;
    pair->flops = plan.active_flops;
    pair->calls = 1u;
    pair->state = st;
    pair->sample = moe_sample;
    pair->release = moe_release;
    return BM_OK;
}

bm_status vs_moe_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    @autoreleasepool {
        return vs_moe_prepare_inner(request, pair, message, message_size);
    }
}
