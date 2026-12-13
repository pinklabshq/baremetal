// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#undef I

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/baremetal.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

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

static void fill_f16(uint16_t *p, size_t n, uint64_t seed, float lo, float hi)
{
    uint64_t s = seed | 1ull;
    float span = (hi - lo) / 65535.0f;
    for (size_t i = 0; i < n; i++) {
        p[i] = f32_to_f16(lo + (float)(splitmix64(&s) & 0xFFFFu) * span);
    }
}

static void fill_w4(uint8_t *w, uint16_t *sc, uint8_t *z, size_t n_rows,
                    uint32_t k, uint32_t gs, int has_zeros, float max_scale,
                    uint64_t seed)
{
    uint64_t s = seed | 1ull;
    size_t wb = bm_qgemm_w_bytes(n_rows, k);
    for (size_t i = 0; i < wb; i++) {
        w[i] = (uint8_t)(splitmix64(&s) & 0xFFu);
    }
    size_t sc_cnt = bm_qgemm_scales_count(n_rows, k, gs);
    for (size_t i = 0; i < sc_cnt; i++) {
        int v = (int)(splitmix64(&s) & 7u) + 1;
        float sign = (!has_zeros && (splitmix64(&s) & 1u)) ? -1.0f : 1.0f;
        sc[i] = f32_to_f16(sign * ((float)v / 8.0f) * max_scale);
    }
    if (has_zeros && z != NULL) {
        size_t zb = bm_qgemm_zeros_bytes(n_rows, k, gs);
        for (size_t i = 0; i < zb; i++) {
            uint64_t r = splitmix64(&s);
            uint8_t z0 = (uint8_t)(6u + (r & 3u));
            uint8_t z1 = (uint8_t)(6u + ((r >> 2) & 3u));
            z[i] = (uint8_t)(z0 | (z1 << 4));
        }
    }
}

typedef struct moe_test_bufs {
    bm_moe_w4a16_desc desc;
    id<MTLBuffer> w_router;
    id<MTLBuffer> w_gate;
    id<MTLBuffer> s_gate;
    id<MTLBuffer> z_gate;
    id<MTLBuffer> w_up;
    id<MTLBuffer> s_up;
    id<MTLBuffer> z_up;
    id<MTLBuffer> w_down;
    id<MTLBuffer> s_down;
    id<MTLBuffer> z_down;
    bm_moe_w4a16_weights w;
} moe_test_bufs;

static int alloc_moe_bufs(id<MTLDevice> dev, const bm_moe_w4a16_desc *d,
                          uint64_t seed, moe_test_bufs *out)
{
    *out = (moe_test_bufs){0};
    out->desc = *d;
    bm_moe_w4a16_plan plan;
    if (bm_moe_w4a16_plan_make(d, 1u, &plan) != BM_OK) {
        return 0;
    }
    MTLResourceOptions opt = MTLResourceStorageModeShared;
    out->w_router = [dev newBufferWithLength:plan.router_bytes options:opt];
    out->w_gate = [dev newBufferWithLength:plan.gate_w_bytes options:opt];
    out->s_gate = [dev newBufferWithLength:plan.gate_s_bytes options:opt];
    out->w_up = [dev newBufferWithLength:plan.gate_w_bytes options:opt];
    out->s_up = [dev newBufferWithLength:plan.gate_s_bytes options:opt];
    out->w_down = [dev newBufferWithLength:plan.down_w_bytes options:opt];
    out->s_down = [dev newBufferWithLength:plan.down_s_bytes options:opt];
    if (d->has_zeros) {
        out->z_gate = [dev newBufferWithLength:plan.gate_z_bytes options:opt];
        out->z_up = [dev newBufferWithLength:plan.gate_z_bytes options:opt];
        out->z_down = [dev newBufferWithLength:plan.down_z_bytes options:opt];
    }
    if (!out->w_router || !out->w_gate || !out->s_gate || !out->w_up ||
        !out->s_up || !out->w_down || !out->s_down ||
        (d->has_zeros && (!out->z_gate || !out->z_up || !out->z_down))) {
        return 0;
    }
    fill_f16(out->w_router.contents, (size_t)d->num_experts * d->hidden,
             seed + 1u, -0.35f, 0.35f);
    fill_w4(out->w_gate.contents, out->s_gate.contents,
            d->has_zeros ? out->z_gate.contents : NULL,
            (size_t)d->num_experts * d->inter, d->hidden, d->group_size,
            d->has_zeros, 0.06f, seed + 2u);
    fill_w4(out->w_up.contents, out->s_up.contents,
            d->has_zeros ? out->z_up.contents : NULL,
            (size_t)d->num_experts * d->inter, d->hidden, d->group_size,
            d->has_zeros, 0.06f, seed + 3u);
    fill_w4(out->w_down.contents, out->s_down.contents,
            d->has_zeros ? out->z_down.contents : NULL,
            (size_t)d->num_experts * d->hidden, d->inter, d->group_size,
            d->has_zeros, 0.06f, seed + 4u);
    out->w = (bm_moe_w4a16_weights){
        .w_router = (__bridge void *)out->w_router,
        .w_gate = (__bridge void *)out->w_gate,
        .s_gate = (__bridge void *)out->s_gate,
        .z_gate = (__bridge void *)out->z_gate,
        .w_up = (__bridge void *)out->w_up,
        .s_up = (__bridge void *)out->s_up,
        .z_up = (__bridge void *)out->z_up,
        .w_down = (__bridge void *)out->w_down,
        .s_down = (__bridge void *)out->s_down,
        .z_down = (__bridge void *)out->z_down,
    };
    return 1;
}

static void free_moe_bufs(moe_test_bufs *b)
{
    b->w_router = nil;
    b->w_gate = nil;
    b->s_gate = nil;
    b->z_gate = nil;
    b->w_up = nil;
    b->s_up = nil;
    b->z_up = nil;
    b->w_down = nil;
    b->s_down = nil;
    b->z_down = nil;
}

// Pure-double CPU reference for exact verification, also computing elementwise
// forward-error magnitude bound mag_f64[m, h] = sum_s w_s * sum_r |mid[r] * Wd|.
static void moe_ref_f64_ex(const bm_moe_w4a16_desc *d, const moe_test_bufs *b,
                           uint32_t M, const uint16_t *x_f16, double *out_f64,
                           double *mag_f64)
{
    const uint32_t E = d->num_experts;
    const uint32_t K = d->top_k;
    const uint32_t H = d->hidden;
    const uint32_t I = d->inter;
    const uint32_t gs = d->group_size;
    const uint32_t ng_h = H / gs;
    const uint32_t ng_i = I / gs;

    const uint16_t *wr = (const uint16_t *)b->w_router.contents;
    const uint8_t *wg = (const uint8_t *)b->w_gate.contents;
    const uint16_t *sg = (const uint16_t *)b->s_gate.contents;
    const uint8_t *zg =
        d->has_zeros ? (const uint8_t *)b->z_gate.contents : NULL;
    const uint8_t *wu = (const uint8_t *)b->w_up.contents;
    const uint16_t *su = (const uint16_t *)b->s_up.contents;
    const uint8_t *zu = d->has_zeros ? (const uint8_t *)b->z_up.contents : NULL;
    const uint8_t *wd = (const uint8_t *)b->w_down.contents;
    const uint16_t *sd = (const uint16_t *)b->s_down.contents;
    const uint8_t *zd =
        d->has_zeros ? (const uint8_t *)b->z_down.contents : NULL;

    const size_t w_gu_e = bm_qgemm_w_bytes(I, H);
    const size_t s_gu_e = bm_qgemm_scales_count(I, H, gs);
    const size_t z_gu_e = bm_qgemm_zeros_bytes(I, H, gs);
    const size_t w_dn_e = bm_qgemm_w_bytes(H, I);
    const size_t s_dn_e = bm_qgemm_scales_count(H, I, gs);
    const size_t z_dn_e = bm_qgemm_zeros_bytes(H, I, gs);

    double *mid = malloc((size_t)I * sizeof(double));
    for (uint32_t m = 0u; m < M; m++) {
        const uint16_t *xm = x_f16 + (size_t)m * H;
        double logits[256];
        for (uint32_t e = 0u; e < E; e++) {
            const uint16_t *wre = wr + (size_t)e * H;
            double acc = 0.0;
            for (uint32_t h = 0u; h < H; h++) {
                acc += (double)f16_to_f32(xm[h]) * (double)f16_to_f32(wre[h]);
            }
            logits[e] = acc;
        }
        double vals[256];
        if (d->router_mode == BM_MOE_ROUTER_SOFTMAX_TOPK) {
            double mx = logits[0];
            for (uint32_t e = 1u; e < E; e++) {
                if (logits[e] > mx) mx = logits[e];
            }
            double sm = 0.0;
            for (uint32_t e = 0u; e < E; e++) {
                vals[e] = exp(logits[e] - mx);
                sm += vals[e];
            }
            for (uint32_t e = 0u; e < E; e++) vals[e] /= sm;
        } else {
            memcpy(vals, logits, E * sizeof(double));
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
            for (uint32_t s = 0u; s < K; s++) ws[s] /= sm;
        } else if (d->renorm != 0) {
            double sm = 0.0;
            for (uint32_t s = 0u; s < K; s++) sm += ws[s];
            for (uint32_t s = 0u; s < K; s++) {
                ws[s] = sm > 0.0 ? (ws[s] / sm) : (1.0 / (double)K);
            }
        }

        double *om = out_f64 + (size_t)m * H;
        double *mm = mag_f64 != NULL ? (mag_f64 + (size_t)m * H) : NULL;
        for (uint32_t h = 0u; h < H; h++) {
            om[h] = 0.0;
            if (mm != NULL) mm[h] = 0.0;
        }

        for (uint32_t s = 0u; s < K; s++) {
            uint32_t e = ids[s];
            const uint8_t *wge = wg + (size_t)e * w_gu_e;
            const uint16_t *sge = sg + (size_t)e * s_gu_e;
            const uint8_t *zge = zg ? (zg + (size_t)e * z_gu_e) : NULL;
            const uint8_t *wue = wu + (size_t)e * w_gu_e;
            const uint16_t *sue = su + (size_t)e * s_gu_e;
            const uint8_t *zue = zu ? (zu + (size_t)e * z_gu_e) : NULL;
            const uint8_t *wde = wd + (size_t)e * w_dn_e;
            const uint16_t *sde = sd + (size_t)e * s_dn_e;
            const uint8_t *zde = zd ? (zd + (size_t)e * z_dn_e) : NULL;

            for (uint32_t r = 0u; r < I; r++) {
                double ga = 0.0, ua = 0.0;
                const uint8_t *wgr = wge + (size_t)r * (H / 2u);
                const uint8_t *wur = wue + (size_t)r * (H / 2u);
                for (uint32_t j = 0u; j < H; j++) {
                    double xv = (double)f16_to_f32(xm[j]);
                    uint32_t g = j / gs;
                    size_t zi = (size_t)r * ng_h + g;
                    int qg = (j & 1u) ? ((wgr[j >> 1] >> 4) & 0xF)
                                      : (wgr[j >> 1] & 0xF);
                    int qu = (j & 1u) ? ((wur[j >> 1] >> 4) & 0xF)
                                      : (wur[j >> 1] & 0xF);
                    int zvg = zge ? ((zi & 1u) ? ((zge[zi >> 1] >> 4) & 0xF)
                                               : (zge[zi >> 1] & 0xF))
                                  : 0;
                    int zvu = zue ? ((zi & 1u) ? ((zue[zi >> 1] >> 4) & 0xF)
                                               : (zue[zi >> 1] & 0xF))
                                  : 0;
                    _Float16 svg, svu;
                    memcpy(&svg, &sge[zi], 2);
                    memcpy(&svu, &sue[zi], 2);
                    ga += xv * (double)(svg * (_Float16)(qg - zvg));
                    ua += xv * (double)(svu * (_Float16)(qu - zvu));
                }
                double mv = (ga / (1.0 + exp(-ga))) * ua;
                mid[r] = (double)(_Float16)mv;
            }
            for (uint32_t h = 0u; h < H; h++) {
                double da = 0.0, dm = 0.0;
                const uint8_t *wdr = wde + (size_t)h * (I / 2u);
                for (uint32_t r = 0u; r < I; r++) {
                    uint32_t g = r / gs;
                    size_t zi = (size_t)h * ng_i + g;
                    int qd = (r & 1u) ? ((wdr[r >> 1] >> 4) & 0xF)
                                      : (wdr[r >> 1] & 0xF);
                    int zvd = zde ? ((zi & 1u) ? ((zde[zi >> 1] >> 4) & 0xF)
                                               : (zde[zi >> 1] & 0xF))
                                  : 0;
                    _Float16 svd;
                    memcpy(&svd, &sde[zi], 2);
                    double term = mid[r] * (double)(svd * (_Float16)(qd - zvd));
                    da += term;
                    dm += fabs(term);
                }
                om[h] += ws[s] * da;
                if (mm != NULL) mm[h] += fabs(ws[s]) * dm;
            }
        }
    }
    free(mid);
}

static void moe_ref_f64(const bm_moe_w4a16_desc *d, const moe_test_bufs *b,
                        uint32_t M, const uint16_t *x_f16, double *out_f64)
{
    moe_ref_f64_ex(d, b, M, x_f16, out_f64, NULL);
}

static int compare_f16_bound(const uint16_t *got, const double *ref,
                             const double *mag, size_t n, uint32_t inter,
                             const char *label)
{
    // Exact float32 accumulation + FP16 intermediate (gate/up/mid) + FP16 store bound
    const double u_f32 = 5.960464477539063e-8;
    const double u_f16 = 4.8828125e-4;
    size_t bad = 0;
    double worst = 0.0, worst_tol = 0.0, worst_ratio = 0.0;
    for (size_t i = 0; i < n; i++) {
        float gv = f16_to_f32(got[i]);
        double rv = ref[i];
        double mv = mag != NULL ? mag[i] : fabs(rv);
        double err = fabs((double)gv - rv);
        double tol = ((double)inter * u_f32 + 6.0 * u_f16) * mv +
                     2.0 * u_f16 * fabs(rv) + 5e-4;
        if (!isfinite(gv) || err > tol) {
            bad++;
        }
        if (err / tol >= worst_ratio) {
            worst_ratio = err / tol;
            worst = err;
            worst_tol = tol;
        }
    }
    if (bad > 0) {
        fprintf(stderr, "FAIL %s: bad=%zu/%zu worst_err=%.4g tol=%.4g\n", label,
                bad, n, worst, worst_tol);
        return 0;
    }
    return 1;
}

static int compare_f16_vs_f64(const uint16_t *got, const double *ref, size_t n,
                              double atol, double rtol, const char *label)
{
    size_t bad = 0;
    double worst = 0.0, worst_tol = 0.0;
    for (size_t i = 0; i < n; i++) {
        float gv = f16_to_f32(got[i]);
        double rv = ref[i];
        double err = fabs((double)gv - rv);
        double tol = atol + rtol * fabs(rv);
        if (!isfinite(gv) || err > tol) {
            bad++;
        }
        if (err >= worst) {
            worst = err;
            worst_tol = tol;
        }
    }
    if (bad > 0) {
        fprintf(stderr, "FAIL %s: bad=%zu/%zu worst_err=%.4g tol=%.4g\n", label,
                bad, n, worst, worst_tol);
        return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Non-HW validation tests
// ---------------------------------------------------------------------------

static void test_non_hw_validation(void)
{
    bm_moe_w4a16_desc qwen3 = {
        .num_experts = 128u,
        .top_k = 8u,
        .hidden = 2048u,
        .inter = 768u,
        .group_size = 64u,
        .has_zeros = 1,
        .router_mode = BM_MOE_ROUTER_SOFTMAX_TOPK,
        .renorm = 1,
    };
    bm_moe_w4a16_desc mixtral = {
        .num_experts = 8u,
        .top_k = 2u,
        .hidden = 4096u,
        .inter = 14336u,
        .group_size = 64u,
        .has_zeros = 1,
        .router_mode = BM_MOE_ROUTER_TOPK_SOFTMAX,
        .renorm = 0,
    };

    CHECK(bm_moe_w4a16_desc_check(&qwen3) == BM_OK);
    CHECK(bm_moe_w4a16_desc_check(&mixtral) == BM_OK);
    CHECK(bm_moe_w4a16_desc_check(NULL) == BM_ERR_ARG);

    bm_moe_w4a16_plan plan;
    CHECK(bm_moe_w4a16_plan_make(&qwen3, 1u, &plan) == BM_OK);
    CHECK(plan.seq_len == 1u);
    CHECK(plan.use_decode_path == 1u);
    CHECK(plan.router_bytes == 128u * 2048u * 2u);
    CHECK(plan.gate_w_bytes == 128u * bm_qgemm_w_bytes(768u, 2048u));
    CHECK(plan.gate_s_bytes ==
          128u * bm_qgemm_scales_count(768u, 2048u, 64u) * 2u);
    CHECK(plan.gate_z_bytes == 128u * bm_qgemm_zeros_bytes(768u, 2048u, 64u));
    CHECK(plan.down_w_bytes == 128u * bm_qgemm_w_bytes(2048u, 768u));
    CHECK(plan.down_s_bytes ==
          128u * bm_qgemm_scales_count(2048u, 768u, 64u) * 2u);
    CHECK(plan.down_z_bytes == 128u * bm_qgemm_zeros_bytes(2048u, 768u, 64u));
    CHECK(plan.x_bytes == 2048u * 2u);
    CHECK(plan.out_bytes == 2048u * 2u);
    CHECK(plan.total_weight_bytes ==
          plan.router_bytes +
              2u * (plan.gate_w_bytes + plan.gate_s_bytes + plan.gate_z_bytes) +
              (plan.down_w_bytes + plan.down_s_bytes + plan.down_z_bytes));

    // Symmetric plan has zero z_bytes
    bm_moe_w4a16_desc sym = qwen3;
    sym.has_zeros = 0;
    CHECK(bm_moe_w4a16_plan_make(&sym, 16u, &plan) == BM_OK);
    CHECK(plan.use_decode_path == 0u);
    CHECK(plan.gate_z_bytes == 0u && plan.down_z_bytes == 0u);

    // Boundary valid descriptors: E=1/K=1, E=256/K=16, gs=32/64/128
    bm_moe_w4a16_desc edge = {1u, 1u, 64u, 64u, 32u, 0,
                              BM_MOE_ROUTER_SOFTMAX_TOPK, 0};
    CHECK(bm_moe_w4a16_desc_check(&edge) == BM_OK);
    edge.num_experts = 256u;
    edge.top_k = 16u;
    edge.hidden = 128u;
    edge.inter = 128u;
    edge.group_size = 128u;
    CHECK(bm_moe_w4a16_desc_check(&edge) == BM_OK);

    // Invalid descriptor fields
    bm_moe_w4a16_desc bad;
    bad = qwen3; bad.num_experts = 0u; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.num_experts = 257u; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.top_k = 0u; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.top_k = 17u; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = mixtral; bad.top_k = 9u; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.group_size = 16u; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.group_size = 48u; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.hidden = 32u; bad.group_size = 32u; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.inter = 32u; bad.group_size = 32u; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.hidden = 96u; bad.group_size = 64u; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.inter = 160u; bad.group_size = 128u; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.has_zeros = 2; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.renorm = -1; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);
    bad = qwen3; bad.router_mode = (bm_moe_router_mode)5; CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_ARG);

    // 64-bit byte-size overflow check
    bad = qwen3;
    bad.num_experts = 256u;
    bad.hidden = UINT32_MAX - 63u;
    bad.inter = UINT32_MAX - 63u;
    CHECK(bm_moe_w4a16_desc_check(&bad) == BM_ERR_RANGE);

    // Plan validation
    CHECK(bm_moe_w4a16_plan_make(&qwen3, 1u, NULL) == BM_ERR_ARG);
    CHECK(bm_moe_w4a16_plan_make(&qwen3, 0u, &plan) == BM_ERR_ARG);
    CHECK(bm_moe_w4a16_plan_make(&qwen3, (1u << 21), &plan) == BM_ERR_RANGE);

    // NULL API guards
    bm_moe_w4a16_free(NULL);
    bm_moe_w4a16 *out = NULL;
    CHECK(bm_moe_w4a16_create(NULL, NULL, NULL, NULL, &out) == BM_ERR_ARG);
    CHECK(bm_moe_w4a16_create(NULL, NULL, &qwen3, NULL, &out) == BM_ERR_ARG);
    CHECK(bm_moe_w4a16_create(NULL, NULL, &qwen3, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_moe_w4a16_prepare(NULL, 1u) == BM_ERR_ARG);
    CHECK(bm_moe_w4a16_encode(NULL, NULL, 1u, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_moe_w4a16_run(NULL, 1u, NULL, NULL, BM_MOE_GPU, NULL) == BM_ERR_ARG);
}

// ---------------------------------------------------------------------------
// HW tests
// ---------------------------------------------------------------------------

static void verify_config_modes(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                const bm_moe_w4a16_desc *d,
                                const uint32_t *ms, size_t nm, uint64_t seed,
                                const char *tag)
{
    moe_test_bufs b;
    CHECK(alloc_moe_bufs(dev, d, seed, &b));
    bm_moe_w4a16 *moe = NULL;
    CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, d,
                              &b.w, &moe) == BM_OK);
    if (moe == NULL) {
        free_moe_bufs(&b);
        return;
    }
    uint32_t max_m = 0u;
    for (size_t i = 0; i < nm; i++) {
        if (ms[i] > max_m) max_m = ms[i];
    }
    CHECK(bm_moe_w4a16_prepare(moe, max_m) == BM_OK);

    id<MTLBuffer> xb =
        [dev newBufferWithLength:(size_t)max_m * d->hidden * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob_gpu =
        [dev newBufferWithLength:(size_t)max_m * d->hidden * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob_het =
        [dev newBufferWithLength:(size_t)max_m * d->hidden * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob_auto =
        [dev newBufferWithLength:(size_t)max_m * d->hidden * 2u
                         options:MTLResourceStorageModeShared];
    fill_f16(xb.contents, (size_t)max_m * d->hidden, seed + 99u, -1.0f, 1.0f);
    double *ref = malloc((size_t)max_m * d->hidden * sizeof(double));
    double *mag = malloc((size_t)max_m * d->hidden * sizeof(double));

    for (size_t i = 0; i < nm; i++) {
        uint32_t M = ms[i];
        size_t elems = (size_t)M * d->hidden;
        moe_ref_f64_ex(d, &b, M, xb.contents, ref, mag);
        memset(ob_gpu.contents, 0, elems * 2u);
        memset(ob_het.contents, 0, elems * 2u);
        memset(ob_auto.contents, 0, elems * 2u);
        double gns = 0.0;
        CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb,
                               (__bridge void *)ob_gpu, BM_MOE_GPU,
                               &gns) == BM_OK);
        CHECK(gns > 0.0);
        CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb,
                               (__bridge void *)ob_het, BM_MOE_HETERO,
                               NULL) == BM_OK);
        CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb,
                               (__bridge void *)ob_auto, BM_MOE_AUTO,
                               NULL) == BM_OK);
        char lbl[128];
        snprintf(lbl, sizeof lbl, "%s M=%u GPU", tag, M);
        CHECK(compare_f16_bound(ob_gpu.contents, ref, mag, elems, d->inter, lbl));
        snprintf(lbl, sizeof lbl, "%s M=%u HETERO", tag, M);
        CHECK(compare_f16_bound(ob_het.contents, ref, mag, elems, d->inter, lbl));
        snprintf(lbl, sizeof lbl, "%s M=%u AUTO", tag, M);
        CHECK(compare_f16_bound(ob_auto.contents, ref, mag, elems, d->inter, lbl));
    }

    free(ref);
    free(mag);
    bm_moe_w4a16_free(moe);
    free_moe_bufs(&b);
}

static void test_router_modes_and_ties(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t ms[3] = {1u, 5u, 17u};
    bm_moe_w4a16_desc d = {16u, 4u, 128u, 128u, 64u, 1,
                           BM_MOE_ROUTER_SOFTMAX_TOPK, 0};
    verify_config_modes(dev, q, &d, ms, 3, 1001, "softmax_topk_noren");
    d.renorm = 1;
    verify_config_modes(dev, q, &d, ms, 3, 1002, "softmax_topk_ren");
    d.router_mode = BM_MOE_ROUTER_TOPK_SOFTMAX;
    d.renorm = 0;
    verify_config_modes(dev, q, &d, ms, 3, 1003, "topk_softmax");

    // Adversarial equal-logit tie-breaking test (both E=8 single-TG and E=24
    // multi-TG M=1 router paths, both SOFTMAX_TOPK and TOPK_SOFTMAX, GPU & HET).
    const uint32_t es[2] = {8u, 24u};
    for (int ei = 0; ei < 2; ei++) {
        for (int rmode = 0; rmode < 2; rmode++) {
            bm_moe_w4a16_desc td = {es[ei], 3u, 64u, 64u, 64u, 0,
                                    (bm_moe_router_mode)rmode, 1};
            moe_test_bufs tb;
            CHECK(alloc_moe_bufs(dev, &td, 2000u + (uint64_t)ei * 10u + (uint64_t)rmode, &tb));
            // Partial tie: expert 5 strictly highest (+2.0), experts {2, 4, 6, 7}
            // tied at +1.0, all others 0.0 -> must select {5, 2, 4}!
            uint16_t *wr = tb.w_router.contents;
            memset(wr, 0, (size_t)td.num_experts * td.hidden * 2u);
            wr[5u * td.hidden] = f32_to_f16(2.0f);
            wr[2u * td.hidden] = f32_to_f16(1.0f);
            wr[4u * td.hidden] = f32_to_f16(1.0f);
            wr[6u * td.hidden] = f32_to_f16(1.0f);
            wr[7u * td.hidden] = f32_to_f16(1.0f);

            // Give every expert a distinct constant scale so any wrong tie pick
            // changes the output massively!
            uint8_t *wg = tb.w_gate.contents;
            uint16_t *sg = tb.s_gate.contents;
            uint8_t *wu = tb.w_up.contents;
            uint16_t *su = tb.s_up.contents;
            uint8_t *wd = tb.w_down.contents;
            uint16_t *sd = tb.s_down.contents;
            memset(wg, 0x11, tb.w_gate.length);
            memset(wu, 0x11, tb.w_up.length);
            memset(wd, 0x11, tb.w_down.length);
            size_t s_e = bm_qgemm_scales_count(64u, 64u, 64u);
            for (uint32_t e = 0u; e < td.num_experts; e++) {
                uint16_t sv = f32_to_f16(0.05f * (float)(e + 1u));
                for (size_t i = 0; i < s_e; i++) {
                    sg[e * s_e + i] = f32_to_f16(0.05f);
                    su[e * s_e + i] = sv;
                    sd[e * s_e + i] = f32_to_f16(0.05f);
                }
            }

            bm_moe_w4a16 *moe = NULL;
            CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                      &td, &tb.w, &moe) == BM_OK);
            id<MTLBuffer> xb = [dev newBufferWithLength:8u * 64u * 2u
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> og = [dev newBufferWithLength:8u * 64u * 2u
                                                options:MTLResourceStorageModeShared];
            id<MTLBuffer> oh = [dev newBufferWithLength:8u * 64u * 2u
                                                options:MTLResourceStorageModeShared];
            uint16_t *xp = xb.contents;
            memset(xp, 0, 8u * 64u * 2u);
            for (uint32_t m = 0u; m < 8u; m++) {
                xp[m * 64u] = f32_to_f16(1.0f);
            }
            double ref[8u * 64u];
            const uint32_t tms[2] = {1u, 8u};
            for (int ti = 0; ti < 2; ti++) {
                uint32_t M = tms[ti];
                moe_ref_f64(&td, &tb, M, xp, ref);
                CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb,
                                       (__bridge void *)og, BM_MOE_GPU,
                                       NULL) == BM_OK);
                CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb,
                                       (__bridge void *)oh, BM_MOE_HETERO,
                                       NULL) == BM_OK);
                CHECK(compare_f16_vs_f64(og.contents, ref, M * 64u, 2e-2, 1e-2,
                                         "tie_gpu"));
                CHECK(compare_f16_vs_f64(oh.contents, ref, M * 64u, 2e-2, 1e-2,
                                         "tie_het"));
            }
            bm_moe_w4a16_free(moe);
            free_moe_bufs(&tb);
        }
    }
}

static void test_group_sizes_and_modes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const uint32_t gss[3] = {32u, 64u, 128u};
    const uint32_t ms[4] = {1u, 7u, 25u, 65u};
    for (int gi = 0; gi < 3; gi++) {
        uint32_t gs = gss[gi];
        // Include non-64-multiple 96 when gs == 32!
        uint32_t H = (gs == 32u) ? 96u : (gs == 64u ? 128u : 256u);
        uint32_t I = (gs == 32u) ? 96u : (gs == 64u ? 192u : 256u);
        for (int hz = 0; hz < 2; hz++) {
            bm_moe_w4a16_desc d = {6u, 2u, H, I, gs, hz,
                                   BM_MOE_ROUTER_SOFTMAX_TOPK, 1};
            char tag[64];
            snprintf(tag, sizeof tag, "gs%u_z%d", gs, hz);
            verify_config_modes(dev, q, &d, ms, 4,
                                3000u + (uint64_t)gi * 10u + (uint64_t)hz, tag);
        }
    }
}

static void test_token_regimes_and_skew(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q)
{
    const uint32_t all_ms[15] = {1u,  2u,  3u,  4u,  5u,  8u,  9u,  16u,
                                 17u, 32u, 33u, 64u, 65u, 128u, 257u};
    // Small (E=4, K=2) across ALL 15 token regimes!
    bm_moe_w4a16_desc small = {4u, 2u, 128u, 128u, 64u, 1,
                               BM_MOE_ROUTER_TOPK_SOFTMAX, 0};
    verify_config_modes(dev, q, &small, all_ms, 15, 4001, "small_all_M");

    // Mixtral-like (E=8, K=2, H=256, I=512 -> exercises 64x64 bucket + tails!)
    const uint32_t mix_ms[8] = {1u, 4u, 8u, 17u, 33u, 65u, 128u, 257u};
    bm_moe_w4a16_desc mix = {8u, 2u, 256u, 512u, 64u, 1,
                             BM_MOE_ROUTER_TOPK_SOFTMAX, 0};
    verify_config_modes(dev, q, &mix, mix_ms, 8, 4002, "mixtral_like");

    // Qwen3-like (E=64/128, K=6/8)
    const uint32_t q_ms[6] = {1u, 5u, 17u, 65u, 128u, 257u};
    bm_moe_w4a16_desc q64 = {64u, 6u, 128u, 128u, 64u, 1,
                             BM_MOE_ROUTER_SOFTMAX_TOPK, 1};
    verify_config_modes(dev, q, &q64, q_ms, 6, 4003, "qwen_e64");

    const uint32_t q128_ms[5] = {1u, 8u, 33u, 65u, 128u};
    bm_moe_w4a16_desc q128 = {128u, 8u, 128u, 128u, 64u, 1,
                              BM_MOE_ROUTER_SOFTMAX_TOPK, 1};
    verify_config_modes(dev, q, &q128, q128_ms, 5, 4004, "qwen_e128");

    // Skewed routing: 63 experts get 0 tokens, expert 3 gets 100% of tokens!
    bm_moe_w4a16_desc skew1 = {64u, 1u, 256u, 256u, 64u, 1,
                               BM_MOE_ROUTER_SOFTMAX_TOPK, 1};
    moe_test_bufs sb;
    CHECK(alloc_moe_bufs(dev, &skew1, 4005, &sb));
    uint16_t *wr = sb.w_router.contents;
    memset(wr, 0, (size_t)skew1.num_experts * skew1.hidden * 2u);
    for (uint32_t h = 0u; h < skew1.hidden; h++) {
        wr[3u * skew1.hidden + h] = f32_to_f16(1.0f);
    }
    bm_moe_w4a16 *smoe = NULL;
    CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &skew1,
                              &sb.w, &smoe) == BM_OK);
    id<MTLBuffer> xb = [dev newBufferWithLength:257u * 256u * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> og = [dev newBufferWithLength:257u * 256u * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> oh = [dev newBufferWithLength:257u * 256u * 2u
                                        options:MTLResourceStorageModeShared];
    fill_f16(xb.contents, 257u * 256u, 4006, 0.25f, 1.0f);
    double *ref = malloc(257u * 256u * sizeof(double));
    double *mag = malloc(257u * 256u * sizeof(double));
    const uint32_t sms[5] = {1u, 8u, 65u, 128u, 257u};
    for (int i = 0; i < 5; i++) {
        uint32_t M = sms[i];
        moe_ref_f64_ex(&skew1, &sb, M, xb.contents, ref, mag);
        CHECK(bm_moe_w4a16_run(smoe, M, (__bridge void *)xb,
                               (__bridge void *)og, BM_MOE_GPU, NULL) == BM_OK);
        CHECK(bm_moe_w4a16_run(smoe, M, (__bridge void *)xb,
                               (__bridge void *)oh, BM_MOE_HETERO,
                               NULL) == BM_OK);
        CHECK(compare_f16_bound(og.contents, ref, mag, (size_t)M * 256u, 256u,
                                "skew100_gpu"));
        CHECK(compare_f16_bound(oh.contents, ref, mag, (size_t)M * 256u, 256u,
                                "skew100_het"));
    }

    // In-place aliasing (out_f16 == x_f16) on GPU (M=1, M=33) and HETERO (M=33)
    id<MTLBuffer> alias_b =
        [dev newBufferWithLength:33u * 256u * 2u
                         options:MTLResourceStorageModeShared];
    memcpy(alias_b.contents, xb.contents, 33u * 256u * 2u);
    moe_ref_f64_ex(&skew1, &sb, 1u, xb.contents, ref, mag);
    CHECK(bm_moe_w4a16_run(smoe, 1u, (__bridge void *)alias_b,
                           (__bridge void *)alias_b, BM_MOE_GPU, NULL) == BM_OK);
    CHECK(compare_f16_bound(alias_b.contents, ref, mag, 256u, 256u,
                            "alias_m1_gpu"));
    memcpy(alias_b.contents, xb.contents, 33u * 256u * 2u);
    moe_ref_f64_ex(&skew1, &sb, 33u, xb.contents, ref, mag);
    CHECK(bm_moe_w4a16_run(smoe, 33u, (__bridge void *)alias_b,
                           (__bridge void *)alias_b, BM_MOE_GPU, NULL) == BM_OK);
    CHECK(compare_f16_bound(alias_b.contents, ref, mag, 33u * 256u, 256u,
                            "alias_m33_gpu"));
    memcpy(alias_b.contents, xb.contents, 33u * 256u * 2u);
    CHECK(bm_moe_w4a16_run(smoe, 33u, (__bridge void *)alias_b,
                           (__bridge void *)alias_b, BM_MOE_HETERO,
                           NULL) == BM_OK);
    CHECK(compare_f16_bound(alias_b.contents, ref, mag, 33u * 256u, 256u,
                            "alias_m33_het"));

    free(ref);
    free(mag);
    bm_moe_w4a16_free(smoe);
    free_moe_bufs(&sb);
}

static void test_strict_f32_accumulation(id<MTLDevice> dev,
                                         id<MTLCommandQueue> q)
{
    // Long H=2048, I=2048 canceling sum: first 1024 terms contribute +8.0 each
    // (running sum +8192, where FP16 ULP is 8.0!), next 1024 terms contribute
    // -8.0 each, plus one small +0.5 term -> exact residual = +0.5!
    // FP16 accumulation would obliterate +0.5 (error >= 0.5); strict float32
    // accumulation preserves it exactly!
    bm_moe_w4a16_desc d = {2u, 1u, 2048u, 2048u, 64u, 1,
                           BM_MOE_ROUTER_TOPK_SOFTMAX, 0};
    moe_test_bufs b;
    CHECK(alloc_moe_bufs(dev, &d, 5001, &b));
    // Force expert 0 for every token
    memset(b.w_router.contents, 0, b.w_router.length);
    ((uint16_t *)b.w_router.contents)[0] = f32_to_f16(1.0f);

    // Gate: row 0..2047 all weight +1 on col 0 (so gate = +1.0 -> silu(1) = 0.73106)
    // Up:   weight +1 on col 0 -> up = +1.0 -> mid = 0.73106
    // Down: row 0..2047: groups 0..15 (1024 cols) weight +8, groups 16..31 (1024
    //       cols) weight -8, and for col 0 of row h add +1 extra so residual is
    //       exactly +0.73106 (not zero)!
    // Build via zero-points: q=8, z=0 => +8 (scale=1); q=0, z=8 => -8 (scale=1);
    // at r=0: q=9, z=0 => +9 => (+1024*8 + 1 - 1024*8) * mid = +1 * mid!
    memset(b.w_gate.contents, 0, b.w_gate.length);
    memset(b.s_gate.contents, 0, b.s_gate.length);
    memset(b.z_gate.contents, 0, b.z_gate.length);
    memset(b.w_up.contents, 0, b.w_up.length);
    memset(b.s_up.contents, 0, b.s_up.length);
    memset(b.z_up.contents, 0, b.z_up.length);
    uint8_t *wg = b.w_gate.contents, *wu = b.w_up.contents;
    uint16_t *sg = b.s_gate.contents, *su = b.s_up.contents;
    uint32_t ng = 2048u / 64u;
    for (uint32_t r = 0u; r < 2048u; r++) {
        wg[r * 1024u] = 0x01u; // q=1 at j=0, 0 elsewhere
        wu[r * 1024u] = 0x01u;
        sg[r * ng] = f32_to_f16(1.0f);
        su[r * ng] = f32_to_f16(1.0f);
    }

    uint8_t *wd = b.w_down.contents;
    uint16_t *sd = b.s_down.contents;
    uint8_t *zd = b.z_down.contents;
    memset(wd, 0, b.w_down.length);
    memset(sd, 0, b.s_down.length);
    memset(zd, 0, b.z_down.length);
    for (uint32_t h = 0u; h < 2048u; h++) {
        for (uint32_t g = 0u; g < ng; g++) {
            sd[h * ng + g] = f32_to_f16(1.0f);
            size_t zi = (size_t)h * ng + g;
            uint8_t zv = (g < 16u) ? 0u : 8u;
            if (zi & 1u) {
                zd[zi >> 1] |= (uint8_t)(zv << 4);
            } else {
                zd[zi >> 1] |= zv;
            }
        }
        uint8_t *wdr = wd + (size_t)h * 1024u;
        memset(wdr, 0x88u, 512u); // cols 0..1023: q=8, z=0 => +8
        memset(wdr + 512u, 0x00u, 512u); // cols 1024..2047: q=0, z=8 => -8
        wdr[0] = 0x89u; // col 0: q=9, z=0 => +9 (net +1 residual!)
    }

    bm_moe_w4a16 *moe = NULL;
    CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &b.w, &moe) == BM_OK);
    id<MTLBuffer> xb = [dev newBufferWithLength:64u * 2048u * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> og = [dev newBufferWithLength:64u * 2048u * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> oh = [dev newBufferWithLength:64u * 2048u * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> oa = [dev newBufferWithLength:64u * 2048u * 2u
                                        options:MTLResourceStorageModeShared];
    memset(xb.contents, 0, 64u * 2048u * 2u);
    uint16_t *xp = xb.contents;
    for (uint32_t m = 0u; m < 64u; m++) {
        xp[m * 2048u] = f32_to_f16(1.0f);
    }

    const double want = (double)(_Float16)(1.0 / (1.0 + exp(-1.0)));
    const uint32_t cms[2] = {1u, 64u};
    for (int ci = 0; ci < 2; ci++) {
        uint32_t M = cms[ci];
        CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb, (__bridge void *)og,
                               BM_MOE_GPU, NULL) == BM_OK);
        CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb, (__bridge void *)oh,
                               BM_MOE_HETERO, NULL) == BM_OK);
        CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb, (__bridge void *)oa,
                               BM_MOE_AUTO, NULL) == BM_OK);
        const uint16_t *pg = og.contents, *ph = oh.contents, *pa = oa.contents;
        for (size_t i = 0; i < (size_t)M * 2048u; i++) {
            CHECK(fabs((double)f16_to_f32(pg[i]) - want) < 1e-2);
            CHECK(fabs((double)f16_to_f32(ph[i]) - want) < 1e-2);
            CHECK(fabs((double)f16_to_f32(pa[i]) - want) < 1e-2);
        }
    }
    bm_moe_w4a16_free(moe);
    free_moe_bufs(&b);
}

static void test_composable_two_block_single_cb(id<MTLDevice> dev,
                                                id<MTLCommandQueue> q)
{
    bm_moe_w4a16_desc d = {8u, 2u, 128u, 192u, 64u, 1,
                           BM_MOE_ROUTER_SOFTMAX_TOPK, 1};
    moe_test_bufs b1, b2;
    CHECK(alloc_moe_bufs(dev, &d, 6001, &b1));
    CHECK(alloc_moe_bufs(dev, &d, 6002, &b2));
    bm_moe_w4a16 *m1 = NULL, *m2 = NULL;
    CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &b1.w, &m1) == BM_OK);
    CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &b2.w, &m2) == BM_OK);
    CHECK(bm_moe_w4a16_prepare(m1, 33u) == BM_OK);
    CHECK(bm_moe_w4a16_prepare(m2, 33u) == BM_OK);

    const uint32_t ms[2] = {1u, 33u};
    for (int i = 0; i < 2; i++) {
        uint32_t M = ms[i];
        size_t nb = (size_t)M * d.hidden * 2u;
        id<MTLBuffer> xb = [dev newBufferWithLength:nb options:MTLResourceStorageModeShared];
        id<MTLBuffer> mid = [dev newBufferWithLength:nb options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_1cb = [dev newBufferWithLength:nb options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_2cb = [dev newBufferWithLength:nb options:MTLResourceStorageModeShared];
        fill_f16(xb.contents, (size_t)M * d.hidden, 6100u + M, -1.0f, 1.0f);

        // Two blocks encoded into ONE MTLCommandBuffer!
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_moe_w4a16_encode(m1, (__bridge void *)cb, M,
                                      (__bridge void *)xb,
                                      (__bridge void *)mid) == BM_OK);
            CHECK(bm_moe_w4a16_encode(m2, (__bridge void *)cb, M,
                                      (__bridge void *)mid,
                                      (__bridge void *)out_1cb) == BM_OK);
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);
        }

        // Compare bit-for-bit against sequential 2-CB run!
        CHECK(bm_moe_w4a16_run(m1, M, (__bridge void *)xb, (__bridge void *)mid,
                               BM_MOE_GPU, NULL) == BM_OK);
        CHECK(bm_moe_w4a16_run(m2, M, (__bridge void *)mid,
                               (__bridge void *)out_2cb, BM_MOE_GPU,
                               NULL) == BM_OK);
        CHECK(memcmp(out_1cb.contents, out_2cb.contents, nb) == 0);
    }

    bm_moe_w4a16_free(m1);
    bm_moe_w4a16_free(m2);
    free_moe_bufs(&b1);
    free_moe_bufs(&b2);
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       id<MTLBuffer> src)
{
    id<MTLBuffer> dst = [dev newBufferWithLength:src.length
                                         options:MTLResourceStorageModePrivate];
    if (!dst) return nil;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:src.length];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return dst;
}

static void test_buffer_validation_and_private_mode(id<MTLDevice> dev,
                                                    id<MTLCommandQueue> q)
{
    bm_moe_w4a16_desc d = {4u, 2u, 64u, 64u, 64u, 1,
                           BM_MOE_ROUTER_SOFTMAX_TOPK, 1};
    moe_test_bufs b;
    CHECK(alloc_moe_bufs(dev, &d, 7001, &b));

    // 1. Undersized buffer rejection on EVERY ONE of the 10 weight slots!
    id<MTLBuffer> orig[10] = {b.w_router, b.w_gate, b.s_gate, b.z_gate, b.w_up,
                              b.s_up,     b.z_up,   b.w_down, b.s_down, b.z_down};
    for (int slot = 0; slot < 10; slot++) {
        id<MTLBuffer> tiny =
            [dev newBufferWithLength:orig[slot].length - 1u
                             options:MTLResourceStorageModeShared];
        bm_moe_w4a16_weights bad_w = b.w;
        void **ptrs[10] = {&bad_w.w_router, &bad_w.w_gate, &bad_w.s_gate,
                           &bad_w.z_gate,   &bad_w.w_up,   &bad_w.s_up,
                           &bad_w.z_up,     &bad_w.w_down, &bad_w.s_down,
                           &bad_w.z_down};
        *ptrs[slot] = (__bridge void *)tiny;
        bm_moe_w4a16 *tmp = NULL;
        CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                                  &bad_w, &tmp) == BM_ERR_ARG);
        CHECK(tmp == NULL);

        // Also test NULL in every slot!
        *ptrs[slot] = NULL;
        CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                                  &bad_w, &tmp) == BM_ERR_ARG);
    }

    // Reject non-NULL z_* when has_zeros == 0
    bm_moe_w4a16_desc dsym = d;
    dsym.has_zeros = 0;
    bm_moe_w4a16 *tmp = NULL;
    CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &dsym,
                              &b.w, &tmp) == BM_ERR_ARG);

    // Undersized x_f16 and out_f16 rejection
    bm_moe_w4a16 *moe = NULL;
    CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &b.w, &moe) == BM_OK);
    id<MTLBuffer> x_ok = [dev newBufferWithLength:4u * 64u * 2u
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> x_small = [dev newBufferWithLength:4u * 64u * 2u - 1u
                                             options:MTLResourceStorageModeShared];
    CHECK(bm_moe_w4a16_run(moe, 4u, (__bridge void *)x_small,
                           (__bridge void *)x_ok, BM_MOE_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_moe_w4a16_run(moe, 4u, (__bridge void *)x_ok,
                           (__bridge void *)x_small, BM_MOE_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_moe_w4a16_run(moe, 4u, (__bridge void *)x_ok,
                           (__bridge void *)x_ok, (bm_moe_exec_mode)9,
                           NULL) == BM_ERR_ARG);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_moe_w4a16_encode(moe, (__bridge void *)cb, 4u,
                                  (__bridge void *)x_small,
                                  (__bridge void *)x_ok) == BM_ERR_ARG);
        CHECK(bm_moe_w4a16_encode(moe, (__bridge void *)cb, 4u,
                                  (__bridge void *)x_ok,
                                  (__bridge void *)x_small) == BM_ERR_ARG);
    }
    bm_moe_w4a16_free(moe);

    // 2. MTLStorageModePrivate: ACCEPTED in BM_MOE_GPU/AUTO/encode, REJECTED on
    // EVERY SINGLE ONE of the 12 slots in BM_MOE_HETERO!
    id<MTLBuffer> x_sh = [dev newBufferWithLength:8u * 64u * 2u
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> o_sh = [dev newBufferWithLength:8u * 64u * 2u
                                          options:MTLResourceStorageModeShared];
    fill_f16(x_sh.contents, 8u * 64u, 7002, -1.0f, 1.0f);
    double ref[8u * 64u];
    moe_ref_f64(&d, &b, 8u, x_sh.contents, ref);

    id<MTLBuffer> x_priv = make_private_copy(dev, q, x_sh);
    id<MTLBuffer> o_priv = [dev newBufferWithLength:o_sh.length
                                            options:MTLResourceStorageModePrivate];
    // Test private x and private out with shared weights
    CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &b.w, &moe) == BM_OK);
    CHECK(bm_moe_w4a16_run(moe, 8u, (__bridge void *)x_priv,
                           (__bridge void *)o_sh, BM_MOE_HETERO,
                           NULL) == BM_ERR_ARG);
    CHECK(bm_moe_w4a16_run(moe, 8u, (__bridge void *)x_sh,
                           (__bridge void *)o_priv, BM_MOE_HETERO,
                           NULL) == BM_ERR_ARG);
    // GPU & AUTO succeed with private x and private out!
    CHECK(bm_moe_w4a16_run(moe, 8u, (__bridge void *)x_priv,
                           (__bridge void *)o_priv, BM_MOE_GPU, NULL) == BM_OK);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:o_priv sourceOffset:0 toBuffer:o_sh destinationOffset:0 size:o_sh.length];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    CHECK(compare_f16_vs_f64(o_sh.contents, ref, 8u * 64u, 5e-3, 5e-3,
                             "private_io_gpu"));
    bm_moe_w4a16_free(moe);

    // Test EACH of the 10 weight slots being private -> HETERO rejects, GPU accepts!
    for (int slot = 0; slot < 10; slot++) {
        id<MTLBuffer> pbuf = make_private_copy(dev, q, orig[slot]);
        bm_moe_w4a16_weights pw = b.w;
        void **ptrs[10] = {&pw.w_router, &pw.w_gate, &pw.s_gate, &pw.z_gate,
                           &pw.w_up,     &pw.s_up,   &pw.z_up,   &pw.w_down,
                           &pw.s_down,   &pw.z_down};
        *ptrs[slot] = (__bridge void *)pbuf;
        bm_moe_w4a16 *pm = NULL;
        CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                                  &pw, &pm) == BM_OK);
        CHECK(bm_moe_w4a16_run(pm, 8u, (__bridge void *)x_sh,
                               (__bridge void *)o_sh, BM_MOE_HETERO,
                               NULL) == BM_ERR_ARG);
        memset(o_sh.contents, 0, o_sh.length);
        CHECK(bm_moe_w4a16_run(pm, 8u, (__bridge void *)x_sh,
                               (__bridge void *)o_sh, BM_MOE_GPU, NULL) == BM_OK);
        CHECK(compare_f16_vs_f64(o_sh.contents, ref, 8u * 64u, 5e-3, 5e-3,
                                 "private_w_gpu"));
        bm_moe_w4a16_free(pm);
    }
    free_moe_bufs(&b);
}

static void run_mpsgraph_moe_ref(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 const bm_moe_w4a16_desc *d,
                                 const moe_test_bufs *b, uint32_t M,
                                 id<MTLBuffer> x_buf, id<MTLBuffer> out_buf)
{
    const uint32_t E = d->num_experts;
    const uint32_t K = d->top_k;
    const uint32_t H = d->hidden;
    const uint32_t I = d->inter;
    const uint32_t gs = d->group_size;
    const uint32_t ng_h = H / gs, ng_i = I / gs;
    const size_t w_gu_e = bm_qgemm_w_bytes(I, H);
    const size_t s_gu_e = bm_qgemm_scales_count(I, H, gs) * 2u;
    const size_t z_gu_e = bm_qgemm_zeros_bytes(I, H, gs);
    const size_t w_dn_e = bm_qgemm_w_bytes(H, I);
    const size_t s_dn_e = bm_qgemm_scales_count(H, I, gs) * 2u;
    const size_t z_dn_e = bm_qgemm_zeros_bytes(H, I, gs);

    @autoreleasepool {
        MPSGraph *g = [MPSGraph new];
        NSMutableDictionary *feeds = [NSMutableDictionary new];
        MPSGraphTensor *tx = [g placeholderWithShape:@[ @(M), @(H) ]
                                            dataType:MPSDataTypeFloat16
                                                name:@"x"];
        MPSGraphTensor *twr = [g placeholderWithShape:@[ @(E), @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:@"wr"];
        feeds[tx] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:x_buf
                        shape:@[ @(M), @(H) ]
                     dataType:MPSDataTypeFloat16];
        feeds[twr] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:b->w_router
                        shape:@[ @(E), @(H) ]
                     dataType:MPSDataTypeFloat16];

        MPSGraphTensor *xf = [g castTensor:tx toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *wrf = [g castTensor:twr toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *lg = [g
            matrixMultiplicationWithPrimaryTensor:xf
                                  secondaryTensor:[g transposeTensor:wrf
                                                           dimension:0
                                                       withDimension:1
                                                                name:nil]
                                             name:nil];
        MPSGraphTensor *tkw = nil;
        MPSGraphTensor *tki = nil;
        if (d->router_mode == BM_MOE_ROUTER_SOFTMAX_TOPK) {
            MPSGraphTensor *pr = [g softMaxWithTensor:lg axis:-1 name:nil];
            NSArray<MPSGraphTensor *> *tk =
                [g topKWithSourceTensor:pr axis:-1 k:K name:nil];
            tkw = tk[0];
            tki = tk[1];
            if (d->renorm) {
                MPSGraphTensor *sm =
                    [g reductionSumWithTensor:tkw axis:-1 name:nil];
                tkw = [g divisionWithPrimaryTensor:tkw
                                   secondaryTensor:sm
                                              name:nil];
            }
        } else {
            NSArray<MPSGraphTensor *> *tk =
                [g topKWithSourceTensor:lg axis:-1 k:K name:nil];
            tkw = [g softMaxWithTensor:tk[0] axis:-1 name:nil];
            tki = tk[1];
        }
        MPSGraphTensor *zmask = [g constantWithScalar:0.0
                                                shape:@[ @(M), @(E) ]
                                             dataType:MPSDataTypeFloat32];
        MPSGraphTensor *mask = [g scatterAlongAxis:1
                                    withDataTensor:zmask
                                     updatesTensor:tkw
                                     indicesTensor:tki
                                              mode:MPSGraphScatterModeSet
                                              name:nil];

        MPSGraphTensor *acc = nil;
        for (uint32_t e = 0u; e < E; e++) {
            id<MTLBuffer> ewg = [dev newBufferWithBytes:(uint8_t *)b->w_gate.contents + e * w_gu_e
                                                 length:w_gu_e options:MTLResourceStorageModeShared];
            id<MTLBuffer> esg = [dev newBufferWithBytes:(uint8_t *)b->s_gate.contents + e * s_gu_e
                                                 length:s_gu_e options:MTLResourceStorageModeShared];
            id<MTLBuffer> ezg = [dev newBufferWithBytes:(uint8_t *)b->z_gate.contents + e * z_gu_e
                                                 length:z_gu_e options:MTLResourceStorageModeShared];
            id<MTLBuffer> ewu = [dev newBufferWithBytes:(uint8_t *)b->w_up.contents + e * w_gu_e
                                                 length:w_gu_e options:MTLResourceStorageModeShared];
            id<MTLBuffer> esu = [dev newBufferWithBytes:(uint8_t *)b->s_up.contents + e * s_gu_e
                                                 length:s_gu_e options:MTLResourceStorageModeShared];
            id<MTLBuffer> ezu = [dev newBufferWithBytes:(uint8_t *)b->z_up.contents + e * z_gu_e
                                                 length:z_gu_e options:MTLResourceStorageModeShared];
            id<MTLBuffer> ewd = [dev newBufferWithBytes:(uint8_t *)b->w_down.contents + e * w_dn_e
                                                 length:w_dn_e options:MTLResourceStorageModeShared];
            id<MTLBuffer> esd = [dev newBufferWithBytes:(uint8_t *)b->s_down.contents + e * s_dn_e
                                                 length:s_dn_e options:MTLResourceStorageModeShared];
            id<MTLBuffer> ezd = [dev newBufferWithBytes:(uint8_t *)b->z_down.contents + e * z_dn_e
                                                 length:z_dn_e options:MTLResourceStorageModeShared];

            MPSGraphTensor *twg = [g placeholderWithShape:@[ @(I), @(H) ] dataType:MPSDataTypeUInt4 name:nil];
            MPSGraphTensor *tsg = [g placeholderWithShape:@[ @(I), @(ng_h) ] dataType:MPSDataTypeFloat16 name:nil];
            MPSGraphTensor *tzg = [g placeholderWithShape:@[ @(I), @(ng_h) ] dataType:MPSDataTypeUInt4 name:nil];
            MPSGraphTensor *twu = [g placeholderWithShape:@[ @(I), @(H) ] dataType:MPSDataTypeUInt4 name:nil];
            MPSGraphTensor *tsu = [g placeholderWithShape:@[ @(I), @(ng_h) ] dataType:MPSDataTypeFloat16 name:nil];
            MPSGraphTensor *tzu = [g placeholderWithShape:@[ @(I), @(ng_h) ] dataType:MPSDataTypeUInt4 name:nil];
            MPSGraphTensor *twd = [g placeholderWithShape:@[ @(H), @(I) ] dataType:MPSDataTypeUInt4 name:nil];
            MPSGraphTensor *tsd = [g placeholderWithShape:@[ @(H), @(ng_i) ] dataType:MPSDataTypeFloat16 name:nil];
            MPSGraphTensor *tzd = [g placeholderWithShape:@[ @(H), @(ng_i) ] dataType:MPSDataTypeUInt4 name:nil];
            feeds[twg] = [[MPSGraphTensorData alloc] initWithMTLBuffer:ewg shape:@[ @(I), @(H) ] dataType:MPSDataTypeUInt4];
            feeds[tsg] = [[MPSGraphTensorData alloc] initWithMTLBuffer:esg shape:@[ @(I), @(ng_h) ] dataType:MPSDataTypeFloat16];
            feeds[tzg] = [[MPSGraphTensorData alloc] initWithMTLBuffer:ezg shape:@[ @(I), @(ng_h) ] dataType:MPSDataTypeUInt4];
            feeds[twu] = [[MPSGraphTensorData alloc] initWithMTLBuffer:ewu shape:@[ @(I), @(H) ] dataType:MPSDataTypeUInt4];
            feeds[tsu] = [[MPSGraphTensorData alloc] initWithMTLBuffer:esu shape:@[ @(I), @(ng_h) ] dataType:MPSDataTypeFloat16];
            feeds[tzu] = [[MPSGraphTensorData alloc] initWithMTLBuffer:ezu shape:@[ @(I), @(ng_h) ] dataType:MPSDataTypeUInt4];
            feeds[twd] = [[MPSGraphTensorData alloc] initWithMTLBuffer:ewd shape:@[ @(H), @(I) ] dataType:MPSDataTypeUInt4];
            feeds[tsd] = [[MPSGraphTensorData alloc] initWithMTLBuffer:esd shape:@[ @(H), @(ng_i) ] dataType:MPSDataTypeFloat16];
            feeds[tzd] = [[MPSGraphTensorData alloc] initWithMTLBuffer:ezd shape:@[ @(H), @(ng_i) ] dataType:MPSDataTypeUInt4];

            MPSGraphTensor *dwg = [g dequantizeTensor:twg scaleTensor:tsg zeroPointTensor:tzg dataType:MPSDataTypeFloat16 name:nil];
            MPSGraphTensor *dwu = [g dequantizeTensor:twu scaleTensor:tsu zeroPointTensor:tzu dataType:MPSDataTypeFloat16 name:nil];
            MPSGraphTensor *dwd = [g dequantizeTensor:twd scaleTensor:tsd zeroPointTensor:tzd dataType:MPSDataTypeFloat16 name:nil];
            MPSGraphTensor *gt = [g castTensor:[g matrixMultiplicationWithPrimaryTensor:tx secondaryTensor:[g transposeTensor:dwg dimension:0 withDimension:1 name:nil] name:nil] toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *ut = [g castTensor:[g matrixMultiplicationWithPrimaryTensor:tx secondaryTensor:[g transposeTensor:dwu dimension:0 withDimension:1 name:nil] name:nil] toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *silu = [g multiplicationWithPrimaryTensor:gt secondaryTensor:[g sigmoidWithTensor:gt name:nil] name:nil];
            MPSGraphTensor *mt = [g castTensor:[g multiplicationWithPrimaryTensor:silu secondaryTensor:ut name:nil] toType:MPSDataTypeFloat16 name:nil];
            MPSGraphTensor *ye = [g castTensor:[g matrixMultiplicationWithPrimaryTensor:mt secondaryTensor:[g transposeTensor:dwd dimension:0 withDimension:1 name:nil] name:nil] toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *we = [g sliceTensor:mask dimension:1 start:(NSInteger)e length:1 name:nil];
            MPSGraphTensor *wy = [g multiplicationWithPrimaryTensor:ye secondaryTensor:we name:nil];
            acc = (acc == nil) ? wy : [g additionWithPrimaryTensor:acc secondaryTensor:wy name:nil];
        }
        MPSGraphTensor *tout = [g castTensor:acc toType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensorData *tdout = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:out_buf
                        shape:@[ @(M), @(H) ]
                     dataType:MPSDataTypeFloat16];
        id<MTLCommandBuffer> raw = [q commandBuffer];
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        [g encodeToCommandBuffer:mcb
                           feeds:feeds
                targetOperations:nil
               resultsDictionary:@{tout : tdout}
             executionDescriptor:nil];
        [mcb commit];
        [mcb waitUntilCompleted];
        CHECK(mcb.status == MTLCommandBufferStatusCompleted);
    }
}

static void test_mpsgraph_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_moe_w4a16_desc cfgs[2] = {
        {8u, 2u, 256u, 512u, 64u, 1, BM_MOE_ROUTER_TOPK_SOFTMAX, 0},
        {16u, 4u, 256u, 256u, 64u, 1, BM_MOE_ROUTER_SOFTMAX_TOPK, 1},
    };
    const uint32_t ms[2] = {1u, 17u};
    for (int ci = 0; ci < 2; ci++) {
        moe_test_bufs b;
        CHECK(alloc_moe_bufs(dev, &cfgs[ci], 8000u + (uint64_t)ci, &b));
        bm_moe_w4a16 *moe = NULL;
        CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q,
                                  &cfgs[ci], &b.w, &moe) == BM_OK);
        for (int mi = 0; mi < 2; mi++) {
            uint32_t M = ms[mi];
            size_t elems = (size_t)M * cfgs[ci].hidden;
            id<MTLBuffer> xb = [dev newBufferWithLength:elems * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> og = [dev newBufferWithLength:elems * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> oh = [dev newBufferWithLength:elems * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> om = [dev newBufferWithLength:elems * 2u options:MTLResourceStorageModeShared];
            fill_f16(xb.contents, elems, 8100u + (uint64_t)ci * 10u + M, -1.0f, 1.0f);

            CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb, (__bridge void *)og, BM_MOE_GPU, NULL) == BM_OK);
            CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb, (__bridge void *)oh, BM_MOE_HETERO, NULL) == BM_OK);
            run_mpsgraph_moe_ref(dev, q, &cfgs[ci], &b, M, xb, om);

            double *ref_f64 = malloc(elems * sizeof(double));
            double *mag_f64 = malloc(elems * sizeof(double));
            moe_ref_f64_ex(&cfgs[ci], &b, M, xb.contents, ref_f64, mag_f64);
            CHECK(compare_f16_bound(om.contents, ref_f64, mag_f64, elems,
                                    cfgs[ci].inter, "mps_vs_ref"));
            CHECK(compare_f16_bound(og.contents, ref_f64, mag_f64, elems,
                                    cfgs[ci].inter, "ours_gpu_vs_ref"));
            CHECK(compare_f16_bound(oh.contents, ref_f64, mag_f64, elems,
                                    cfgs[ci].inter, "ours_het_vs_ref"));

            double *m_f64 = malloc(elems * sizeof(double));
            const uint16_t *mp = om.contents;
            for (size_t i = 0; i < elems; i++) m_f64[i] = (double)f16_to_f32(mp[i]);
            CHECK(compare_f16_bound(og.contents, m_f64, mag_f64, elems,
                                    cfgs[ci].inter, "mps_parity_gpu"));
            CHECK(compare_f16_bound(oh.contents, m_f64, mag_f64, elems,
                                    cfgs[ci].inter, "mps_parity_het"));
            free(ref_f64);
            free(mag_f64);
            free(m_f64);
        }
        bm_moe_w4a16_free(moe);
        free_moe_bufs(&b);
    }
}

typedef struct conc_worker_arg {
    bm_moe_w4a16 *moe;
    id<MTLBuffer> x;
    id<MTLBuffer> out;
    const double *ref;
    uint32_t M;
    uint32_t H;
    bm_moe_exec_mode mode;
    int iters;
    int ok;
} conc_worker_arg;

static void *conc_worker(void *varg)
{
    conc_worker_arg *a = varg;
    a->ok = 1;
    for (int i = 0; i < a->iters; i++) {
        bm_status st = bm_moe_w4a16_run(a->moe, a->M, (__bridge void *)a->x,
                                        (__bridge void *)a->out, a->mode, NULL);
        if (st != BM_OK ||
            !compare_f16_vs_f64(a->out.contents, a->ref, (size_t)a->M * a->H,
                                5e-3, 5e-3, "concurrent")) {
            a->ok = 0;
            break;
        }
    }
    return NULL;
}

static void test_concurrent_4_callers(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_moe_w4a16_desc d = {8u, 2u, 128u, 128u, 64u, 1,
                           BM_MOE_ROUTER_SOFTMAX_TOPK, 1};
    moe_test_bufs b;
    CHECK(alloc_moe_bufs(dev, &d, 9001, &b));
    bm_moe_w4a16 *moe = NULL;
    CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &b.w, &moe) == BM_OK);
    CHECK(bm_moe_w4a16_prepare(moe, 33u) == BM_OK);

    const uint32_t ms[4] = {1u, 5u, 17u, 33u};
    const bm_moe_exec_mode modes[4] = {BM_MOE_GPU, BM_MOE_HETERO, BM_MOE_GPU,
                                       BM_MOE_AUTO};
    conc_worker_arg args[4];
    double *refs[4];
    pthread_t th[4];
    for (int t = 0; t < 4; t++) {
        size_t elems = (size_t)ms[t] * d.hidden;
        args[t].moe = moe;
        args[t].x = [dev newBufferWithLength:elems * 2u
                                     options:MTLResourceStorageModeShared];
        args[t].out = [dev newBufferWithLength:elems * 2u
                                       options:MTLResourceStorageModeShared];
        fill_f16(args[t].x.contents, elems, 9100u + (uint64_t)t, -1.0f, 1.0f);
        refs[t] = malloc(elems * sizeof(double));
        moe_ref_f64(&d, &b, ms[t], args[t].x.contents, refs[t]);
        args[t].ref = refs[t];
        args[t].M = ms[t];
        args[t].H = d.hidden;
        args[t].mode = modes[t];
        args[t].iters = 6;
        args[t].ok = 0;
    }
    for (int t = 0; t < 4; t++) {
        CHECK(pthread_create(&th[t], NULL, conc_worker, &args[t]) == 0);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].ok == 1);
        args[t].x = nil;
        args[t].out = nil;
        free(refs[t]);
    }
    bm_moe_w4a16_free(moe);
    free_moe_bufs(&b);
}

static void test_large_e_router_determinism(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    // Regression guard for multi-simdgroup (E=128, H=2048, M=256) SOFTMAX_TOPK
    // router broadcast barrier across repeated GPU dispatches.
    bm_moe_w4a16_desc d = {128u, 8u, 2048u, 64u, 64u, 1,
                           BM_MOE_ROUTER_SOFTMAX_TOPK, 1};
    moe_test_bufs b;
    CHECK(alloc_moe_bufs(dev, &d, 9501, &b));
    bm_moe_w4a16 *moe = NULL;
    CHECK(bm_moe_w4a16_create((__bridge void *)dev, (__bridge void *)q, &d,
                              &b.w, &moe) == BM_OK);
    const uint32_t M = 256u;
    CHECK(bm_moe_w4a16_prepare(moe, M) == BM_OK);
    size_t elems = (size_t)M * d.hidden;
    id<MTLBuffer> xb = [dev newBufferWithLength:elems * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> oh = [dev newBufferWithLength:elems * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> og = [dev newBufferWithLength:elems * 2u
                                        options:MTLResourceStorageModeShared];
    fill_f16(xb.contents, elems, 9502, -0.125f, 0.125f);
    CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb, (__bridge void *)oh,
                           BM_MOE_HETERO, NULL) == BM_OK);
    const uint16_t *ref = oh.contents;
    for (int it = 0; it < 5; it++) {
        memset(og.contents, 0, elems * 2u);
        CHECK(bm_moe_w4a16_run(moe, M, (__bridge void *)xb, (__bridge void *)og,
                               BM_MOE_GPU, NULL) == BM_OK);
        const uint16_t *got = og.contents;
        int ok = 1;
        for (size_t i = 0; i < elems; i++) {
            double rv = (double)f16_to_f32(ref[i]);
            double gv = (double)f16_to_f32(got[i]);
            double tol = fmax(5e-3, 5e-3 * fabs(rv));
            if (!isfinite(gv) || fabs(gv - rv) > tol) {
                ok = 0;
                break;
            }
        }
        CHECK(ok);
    }
    bm_moe_w4a16_free(moe);
    free_moe_bufs(&b);
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "skipping moe_hw: no Metal device\n");
            return;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);
        test_router_modes_and_ties(dev, q);
        test_group_sizes_and_modes(dev, q);
        test_token_regimes_and_skew(dev, q);
        test_strict_f32_accumulation(dev, q);
        test_composable_two_block_single_cb(dev, q);
        test_buffer_validation_and_private_mode(dev, q);
        test_mpsgraph_parity(dev, q);
        test_concurrent_4_callers(dev, q);
        test_large_e_router_determinism(dev, q);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_non_hw_validation();
    }
    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
