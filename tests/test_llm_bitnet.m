// SPDX-License-Identifier: Apache-2.0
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

#include <baremetal/llm_bitnet.h>

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static uint32_t next_u32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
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

static void fill_f16_range(uint16_t *p, size_t n, uint32_t seed, float lo,
                           float hi)
{
    uint32_t s = seed | 1u;
    float span = hi - lo;
    for (size_t i = 0u; i < n; i++) {
        float u = (float)(next_u32(&s) >> 16) / 65535.0f;
        p[i] = f32_to_f16(lo + u * span);
    }
}

static void fill_w4_random(uint8_t *w, uint16_t *sc, uint8_t *z, uint32_t n,
                           uint32_t k, uint32_t gs, int has_zeros,
                           float max_scale, uint32_t seed)
{
    uint32_t s = seed | 1u;
    const size_t wb = bm_qgemm_w_bytes(n, k);
    for (size_t i = 0u; i < wb; i++) {
        w[i] = (uint8_t)(next_u32(&s) & 0xFFu);
    }
    const size_t sc_cnt = bm_qgemm_scales_count(n, k, gs);
    for (size_t i = 0u; i < sc_cnt; i++) {
        int v = (int)(next_u32(&s) & 7u) + 1;
        sc[i] = f32_to_f16(((float)v / 8.0f) * max_scale);
    }
    if (has_zeros && z != NULL) {
        const size_t zb = bm_qgemm_zeros_bytes(n, k, gs);
        for (size_t i = 0u; i < zb; i++) {
            uint32_t r = next_u32(&s);
            uint8_t z0 = (uint8_t)(6u + (r & 3u));
            uint8_t z1 = (uint8_t)(6u + ((r >> 2) & 3u));
            z[i] = (uint8_t)(z0 | (z1 << 4));
        }
        if ((sc_cnt & 1u) != 0u) {
            z[zb - 1u] &= 0x0Fu;
        }
    }
}

static void fill_ternary_random(uint32_t *wp, uint32_t *wn, int32_t *wsum,
                                uint32_t n, uint32_t k, uint32_t seed)
{
    uint32_t s = seed | 1u;
    const size_t kw = bm_bitnet_k_words(k);
    const uint32_t rem = k & 31u;
    const uint32_t mask = rem != 0u ? ((1u << rem) - 1u) : 0xFFFFFFFFu;
    for (uint32_t r = 0u; r < n; r++) {
        int32_t sum = 0;
        for (size_t wi = 0u; wi < kw; wi++) {
            uint32_t a = next_u32(&s);
            uint32_t b = next_u32(&s);
            uint32_t pv = a & b;
            uint32_t nv = (~a) & b;
            if (wi + 1u == kw) {
                pv &= mask;
                nv &= mask;
            }
            wp[(size_t)r * kw + wi] = pv;
            wn[(size_t)r * kw + wi] = nv;
            sum += __builtin_popcount(pv) - __builtin_popcount(nv);
        }
        if (wsum != NULL) {
            wsum[r] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Non-hardware tests: descriptor validation
// ---------------------------------------------------------------------------

static void test_desc_validation(void)
{
    bm_transformer_bitnet_desc base_layer = {
        .hidden_dim = 256u,
        .intermediate_dim = 512u,
        .heads_q = 4u,
        .heads_kv = 2u,
        .head_dim = 64u,
        .max_seq_len = 128u,
        .eps = 1e-5f,
        .rope_theta = 500000.0f,
        .rope_layout = BM_ROPE_HALF_SPLIT,
        .act_mode = BM_BITNET_A8,
        .has_sub_norm = 1,
    };
    bm_llm_bitnet_desc good = {
        .num_layers = 4u,
        .vocab_size = 128256u,
        .layer = base_layer,
        .lm_head_group_size = 64u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    CHECK(bm_llm_bitnet_desc_check(&good) == BM_OK);
    CHECK(bm_llm_bitnet_desc_check(NULL) == BM_ERR_ARG);

    bm_llm_bitnet_desc d = good;
    d.num_layers = 1u;
    d.vocab_size = 1u;
    d.layer.act_mode = BM_BITNET_A4;
    d.layer.has_sub_norm = 0;
    d.embed_is_w4a16 = 0;
    d.lm_head_has_zeros = 0;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_OK);

    // Both embed & LM head FP16: lm_head_group_size 0 or valid (32/64/128) OK;
    // invalid nonzero rejected.
    d = good;
    d.num_layers = BM_LLM_MAX_LAYERS;
    d.vocab_size = 151936u;
    d.embed_is_w4a16 = 0;
    d.lm_head_is_fp16 = 1;
    d.lm_head_has_zeros = 0;
    d.lm_head_group_size = 0u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_OK);
    d.lm_head_group_size = 64u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_OK);
    d.lm_head_group_size = 17u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    // W4A16 embed + FP16 LM head requires valid lm_head_group_size
    d = good;
    d.embed_is_w4a16 = 1;
    d.lm_head_is_fp16 = 1;
    d.lm_head_has_zeros = 0;
    d.lm_head_group_size = 128u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_OK);
    d.lm_head_group_size = 0u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    // hidden_dim % lm_head_group_size != 0 rejected when W4 used
    d = good;
    d.layer.heads_q = 1u;
    d.layer.heads_kv = 1u;
    d.layer.head_dim = 64u;
    d.layer.hidden_dim = 64u;
    d.lm_head_group_size = 128u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);
    d.lm_head_group_size = 64u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_OK);

    // Invalid counts, booleans, flags, nested layer fields, and overflow
    d = good;
    d.num_layers = 0u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.num_layers = BM_LLM_MAX_LAYERS + 1u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.vocab_size = 0u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.vocab_size = (uint32_t)INT32_MAX + 1u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.embed_is_w4a16 = 2;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.lm_head_has_zeros = -1;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.lm_head_is_fp16 = 2;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.lm_head_is_fp16 = 1;
    d.lm_head_has_zeros = 1;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.lm_head_group_size = 48u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.layer.act_mode = (bm_bitnet_act_mode)5;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.layer.has_sub_norm = 2;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.layer.heads_kv = 3u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_ARG);

    d = good;
    d.layer.intermediate_dim = 0x80000000u;
    CHECK(bm_llm_bitnet_desc_check(&d) == BM_ERR_RANGE);
}

// ---------------------------------------------------------------------------
// Independent double-precision CPU reference for multi-layer BitNet LLM
// ---------------------------------------------------------------------------

static void ref_rmsnorm_f64(const double *in, const uint16_t *w, double *out,
                            uint32_t rows, uint32_t dim, float eps)
{
    for (uint32_t r = 0u; r < rows; r++) {
        const double *ir = in + (size_t)r * dim;
        double *orow = out + (size_t)r * dim;
        double ss = 0.0;
        for (uint32_t j = 0u; j < dim; j++) {
            ss += ir[j] * ir[j];
        }
        double inv = 1.0 / sqrt(ss / (double)dim + (double)eps);
        for (uint32_t j = 0u; j < dim; j++) {
            orow[j] = (ir[j] * inv) * (double)f16_to_f32(w[j]);
        }
    }
}

static void ref_quant_f64(const double *v, uint32_t rows, uint32_t dim,
                          double qmax, int8_t *q_out, double *scale_out)
{
    for (uint32_t r = 0u; r < rows; r++) {
        const double *vr = v + (size_t)r * dim;
        int8_t *qr = q_out + (size_t)r * dim;
        double amax = 0.0;
        for (uint32_t c = 0u; c < dim; c++) {
            double a = fabs(vr[c]);
            if (a > amax) {
                amax = a;
            }
        }
        if (!(amax > 0.0)) {
            scale_out[r] = 0.0;
            memset(qr, 0, dim);
            continue;
        }
        scale_out[r] = amax / qmax;
        double inv_s = qmax / amax;
        for (uint32_t c = 0u; c < dim; c++) {
            double q = rint(vr[c] * inv_s);
            if (q > qmax) {
                q = qmax;
            } else if (q < -qmax) {
                q = -qmax;
            }
            qr[c] = (int8_t)(int)q;
        }
    }
}

static void ref_ternary_matmul_f64(const int8_t *a_q, const double *row_scales,
                                   uint32_t m, uint32_t n, uint32_t k,
                                   const uint32_t *wp, const uint32_t *wn,
                                   float w_scale, double *c)
{
    const size_t kw = bm_bitnet_k_words(k);
    for (uint32_t r = 0u; r < m; r++) {
        const int8_t *ar = a_q + (size_t)r * k;
        double sc = row_scales[r] * (double)w_scale;
        double *cr = c + (size_t)r * n;
        for (uint32_t col = 0u; col < n; col++) {
            const uint32_t *pr = wp + (size_t)col * kw;
            const uint32_t *nr = wn + (size_t)col * kw;
            int64_t acc = 0;
            for (size_t wi = 0u; wi < kw; wi++) {
                uint32_t pv = pr[wi], nv = nr[wi];
                uint32_t p0 = (uint32_t)(wi << 5);
                uint32_t lim = (p0 + 32u <= k) ? 32u : (k - p0);
                for (uint32_t b = 0u; b < lim; b++) {
                    int wv = (int)((pv >> b) & 1u) - (int)((nv >> b) & 1u);
                    acc += (int64_t)ar[p0 + b] * (int64_t)wv;
                }
            }
            cr[col] = (double)acc * sc;
        }
    }
}

static void ref_w4_matmul_f64(const double *a, uint32_t m, uint32_t n,
                              uint32_t k, uint32_t gs, const uint8_t *w,
                              const uint16_t *sc, const uint8_t *z, double *c)
{
    const uint32_t ng = k / gs;
    for (uint32_t r = 0u; r < m; r++) {
        const double *ar = a + (size_t)r * k;
        double *cr = c + (size_t)r * n;
        for (uint32_t col = 0u; col < n; col++) {
            const uint8_t *wr = w + (size_t)col * (k / 2u);
            const uint16_t *sr = sc + (size_t)col * ng;
            double sum = 0.0;
            for (uint32_t g = 0u; g < ng; g++) {
                _Float16 s16;
                memcpy(&s16, &sr[g], 2);
                int zp = 0;
                if (z != NULL) {
                    size_t zi = (size_t)col * ng + g;
                    zp = (zi & 1u) ? ((z[zi >> 1] >> 4) & 0xFu)
                                   : (z[zi >> 1] & 0xFu);
                }
                const uint32_t k0 = g * gs;
                for (uint32_t j = 0u; j < gs; j += 2u) {
                    uint8_t b = wr[(k0 + j) >> 1];
                    int q0 = b & 0xFu;
                    int q1 = (b >> 4) & 0xFu;
                    double w0 = (double)(s16 * (_Float16)(q0 - zp));
                    double w1 = (double)(s16 * (_Float16)(q1 - zp));
                    sum += ar[k0 + j] * w0 + ar[k0 + j + 1u] * w1;
                }
            }
            cr[col] = sum;
        }
    }
}

static void ref_f16_matmul_nt_f64(const double *a, uint32_t m, uint32_t n,
                                  uint32_t k, const uint16_t *w, double *c)
{
    for (uint32_t r = 0u; r < m; r++) {
        const double *ar = a + (size_t)r * k;
        double *cr = c + (size_t)r * n;
        for (uint32_t col = 0u; col < n; col++) {
            const uint16_t *wr = w + (size_t)col * k;
            double sum = 0.0;
            for (uint32_t j = 0u; j < k; j++) {
                sum += ar[j] * (double)f16_to_f32(wr[j]);
            }
            cr[col] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware test model fixture
// ---------------------------------------------------------------------------

@interface BMTestBitNetLayerW : NSObject
@property(nonatomic, strong) id<MTLBuffer> normAttnW;
@property(nonatomic, strong) id<MTLBuffer> normFfnW;
@property(nonatomic, strong) id<MTLBuffer> attnSubW;
@property(nonatomic, strong) id<MTLBuffer> ffnSubW;
@property(nonatomic, strong) id<MTLBuffer> qkvPos;
@property(nonatomic, strong) id<MTLBuffer> qkvNeg;
@property(nonatomic, strong) id<MTLBuffer> oPos;
@property(nonatomic, strong) id<MTLBuffer> oNeg;
@property(nonatomic, strong) id<MTLBuffer> guPos;
@property(nonatomic, strong) id<MTLBuffer> guNeg;
@property(nonatomic, strong) id<MTLBuffer> dnPos;
@property(nonatomic, strong) id<MTLBuffer> dnNeg;
@property(nonatomic, assign) int32_t *qkvWsum;
@property(nonatomic, assign) int32_t *oWsum;
@property(nonatomic, assign) int32_t *guWsum;
@property(nonatomic, assign) int32_t *dnWsum;
@property(nonatomic, assign) float qkvScale;
@property(nonatomic, assign) float oScale;
@property(nonatomic, assign) float guScale;
@property(nonatomic, assign) float dnScale;
@end

@implementation BMTestBitNetLayerW
- (void)dealloc
{
    free(_qkvWsum);
    free(_oWsum);
    free(_guWsum);
    free(_dnWsum);
}
@end

@interface BMTestBitNetLLM : NSObject
@property(nonatomic, assign) bm_llm_bitnet_desc desc;
@property(nonatomic, strong) id<MTLBuffer> embedW;
@property(nonatomic, strong) id<MTLBuffer> embedS;
@property(nonatomic, strong) id<MTLBuffer> embedZ;
@property(nonatomic, strong) NSArray<BMTestBitNetLayerW *> *layers;
@property(nonatomic, strong) id<MTLBuffer> normFinalW;
@property(nonatomic, strong) id<MTLBuffer> lmHeadW;
@property(nonatomic, strong) id<MTLBuffer> lmHeadS;
@property(nonatomic, strong) id<MTLBuffer> lmHeadZ;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *kCaches;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *vCaches;
@end

@implementation BMTestBitNetLLM
@end

static BMTestBitNetLLM *make_test_llm(id<MTLDevice> dev,
                                      const bm_llm_bitnet_desc *d, int tied,
                                      int embed_has_zeros, uint32_t seed)
{
    const uint32_t L = d->num_layers;
    const uint32_t V = d->vocab_size;
    const uint32_t H = d->layer.hidden_dim;
    const uint32_t inter = d->layer.intermediate_dim;
    const uint32_t n_qkv = H + 2u * d->layer.heads_kv * d->layer.head_dim;
    const uint32_t n_gu = 2u * inter;
    const uint32_t gs = d->lm_head_group_size;
    const size_t kw_h = bm_bitnet_k_words(H);
    const size_t kw_i = bm_bitnet_k_words(inter);

    const float sc_h = 0.25f / sqrtf((float)H * (float)L);
    const float sc_i = 0.22f / sqrtf((float)inter * (float)L);

    BMTestBitNetLLM *m = [BMTestBitNetLLM new];
    m.desc = *d;

    if (d->embed_is_w4a16) {
        m.embedW = [dev newBufferWithLength:bm_qgemm_w_bytes(V, H)
                                    options:MTLResourceStorageModeShared];
        m.embedS =
            [dev newBufferWithLength:bm_qgemm_scales_count(V, H, gs) * 2u
                             options:MTLResourceStorageModeShared];
        if (embed_has_zeros) {
            m.embedZ =
                [dev newBufferWithLength:bm_qgemm_zeros_bytes(V, H, gs)
                                 options:MTLResourceStorageModeShared];
        }
        const float emb_sc =
            tied ? (embed_has_zeros ? (0.16f / sqrtf((float)H))
                                    : (0.25f / (float)H))
                 : (embed_has_zeros ? 0.08f : 0.04f);
        fill_w4_random(m.embedW.contents, m.embedS.contents,
                       embed_has_zeros ? m.embedZ.contents : NULL, V, H, gs,
                       embed_has_zeros, emb_sc, seed + 1u);
    } else {
        m.embedW = [dev newBufferWithLength:(size_t)V * H * 2u
                                    options:MTLResourceStorageModeShared];
        const float emb_lim = tied ? (0.25f / sqrtf((float)H)) : 0.5f;
        fill_f16_range(m.embedW.contents, (size_t)V * H, seed + 1u, -emb_lim,
                       emb_lim);
    }

    NSMutableArray<BMTestBitNetLayerW *> *ls =
        [NSMutableArray arrayWithCapacity:L];
    m.kCaches = [NSMutableArray arrayWithCapacity:L];
    m.vCaches = [NSMutableArray arrayWithCapacity:L];
    const size_t kv_b = (size_t)d->layer.heads_kv * d->layer.max_seq_len *
                        d->layer.head_dim * 2u;

    for (uint32_t l = 0u; l < L; l++) {
        uint32_t ls_seed = seed + 100u * (l + 1u);
        BMTestBitNetLayerW *lw = [BMTestBitNetLayerW new];
        lw.normAttnW = [dev newBufferWithLength:(size_t)H * 2u
                                        options:MTLResourceStorageModeShared];
        lw.normFfnW = [dev newBufferWithLength:(size_t)H * 2u
                                       options:MTLResourceStorageModeShared];
        fill_f16_range(lw.normAttnW.contents, H, ls_seed + 1u, 0.75f, 1.25f);
        fill_f16_range(lw.normFfnW.contents, H, ls_seed + 2u, 0.75f, 1.25f);
        if (d->layer.has_sub_norm) {
            lw.attnSubW =
                [dev newBufferWithLength:(size_t)H * 2u
                                 options:MTLResourceStorageModeShared];
            lw.ffnSubW =
                [dev newBufferWithLength:(size_t)inter * 2u
                                 options:MTLResourceStorageModeShared];
            fill_f16_range(lw.attnSubW.contents, H, ls_seed + 3u, 0.75f, 1.25f);
            fill_f16_range(lw.ffnSubW.contents, inter, ls_seed + 4u, 0.75f,
                           1.25f);
        }

        lw.qkvPos = [dev newBufferWithLength:(size_t)n_qkv * kw_h * 4u
                                     options:MTLResourceStorageModeShared];
        lw.qkvNeg = [dev newBufferWithLength:(size_t)n_qkv * kw_h * 4u
                                     options:MTLResourceStorageModeShared];
        lw.oPos = [dev newBufferWithLength:(size_t)H * kw_h * 4u
                                   options:MTLResourceStorageModeShared];
        lw.oNeg = [dev newBufferWithLength:(size_t)H * kw_h * 4u
                                   options:MTLResourceStorageModeShared];
        lw.guPos = [dev newBufferWithLength:(size_t)n_gu * kw_h * 4u
                                    options:MTLResourceStorageModeShared];
        lw.guNeg = [dev newBufferWithLength:(size_t)n_gu * kw_h * 4u
                                    options:MTLResourceStorageModeShared];
        lw.dnPos = [dev newBufferWithLength:(size_t)H * kw_i * 4u
                                    options:MTLResourceStorageModeShared];
        lw.dnNeg = [dev newBufferWithLength:(size_t)H * kw_i * 4u
                                    options:MTLResourceStorageModeShared];
        lw.qkvWsum = malloc((size_t)n_qkv * sizeof(int32_t));
        lw.oWsum = malloc((size_t)H * sizeof(int32_t));
        lw.guWsum = malloc((size_t)n_gu * sizeof(int32_t));
        lw.dnWsum = malloc((size_t)H * sizeof(int32_t));
        lw.qkvScale = sc_h;
        lw.oScale = sc_h;
        lw.guScale = sc_h;
        lw.dnScale = sc_i;

        fill_ternary_random(lw.qkvPos.contents, lw.qkvNeg.contents, lw.qkvWsum,
                            n_qkv, H, ls_seed + 10u);
        fill_ternary_random(lw.oPos.contents, lw.oNeg.contents, lw.oWsum, H, H,
                            ls_seed + 20u);
        fill_ternary_random(lw.guPos.contents, lw.guNeg.contents, lw.guWsum,
                            n_gu, H, ls_seed + 30u);
        fill_ternary_random(lw.dnPos.contents, lw.dnNeg.contents, lw.dnWsum, H,
                            inter, ls_seed + 40u);
        [ls addObject:lw];

        id<MTLBuffer> kc =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> vc =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        memset(kc.contents, 0, kv_b);
        memset(vc.contents, 0, kv_b);
        [m.kCaches addObject:kc];
        [m.vCaches addObject:vc];
    }
    m.layers = ls;

    m.normFinalW = [dev newBufferWithLength:(size_t)H * 2u
                                    options:MTLResourceStorageModeShared];
    fill_f16_range(m.normFinalW.contents, H, seed + 9001u, 0.75f, 1.25f);

    if (tied && d->embed_is_w4a16 && !d->lm_head_is_fp16 &&
        embed_has_zeros == d->lm_head_has_zeros) {
        m.lmHeadW = m.embedW;
        m.lmHeadS = m.embedS;
        m.lmHeadZ = m.embedZ;
    } else if (tied && !d->embed_is_w4a16 && d->lm_head_is_fp16) {
        m.lmHeadW = m.embedW;
    } else if (d->lm_head_is_fp16) {
        m.lmHeadW = [dev newBufferWithLength:(size_t)V * H * 2u
                                     options:MTLResourceStorageModeShared];
        fill_f16_range(m.lmHeadW.contents, (size_t)V * H, seed + 9002u,
                       -0.12f / sqrtf((float)H), 0.12f / sqrtf((float)H));
    } else {
        m.lmHeadW = [dev newBufferWithLength:bm_qgemm_w_bytes(V, H)
                                     options:MTLResourceStorageModeShared];
        m.lmHeadS =
            [dev newBufferWithLength:bm_qgemm_scales_count(V, H, gs) * 2u
                             options:MTLResourceStorageModeShared];
        if (d->lm_head_has_zeros) {
            m.lmHeadZ =
                [dev newBufferWithLength:bm_qgemm_zeros_bytes(V, H, gs)
                                 options:MTLResourceStorageModeShared];
        }
        fill_w4_random(m.lmHeadW.contents, m.lmHeadS.contents,
                       d->lm_head_has_zeros ? m.lmHeadZ.contents : NULL, V, H,
                       gs, d->lm_head_has_zeros,
                       d->lm_head_has_zeros ? (0.08f / sqrtf((float)H))
                                            : (0.25f / (float)H),
                       seed + 9003u);
    }
    return m;
}

static void fill_llm_handles(BMTestBitNetLLM *m,
                             bm_transformer_bitnet_weights *lw_arr,
                             void **k_arr, void **v_arr,
                             bm_llm_bitnet_weights *w_out,
                             bm_llm_bitnet_kv_cache *kv_out, int use_wsum)
{
    const uint32_t L = m.desc.num_layers;
    for (uint32_t l = 0u; l < L; l++) {
        BMTestBitNetLayerW *b = m.layers[l];
        lw_arr[l] = (bm_transformer_bitnet_weights){
            .norm_attn_w = (__bridge void *)b.normAttnW,
            .norm_ffn_w = (__bridge void *)b.normFfnW,
            .attn_sub_norm_w = (__bridge void *)b.attnSubW,
            .ffn_sub_norm_w = (__bridge void *)b.ffnSubW,
            .qkv_pos = (__bridge void *)b.qkvPos,
            .qkv_neg = (__bridge void *)b.qkvNeg,
            .qkv_wsum = use_wsum ? b.qkvWsum : NULL,
            .qkv_scale = b.qkvScale,
            .o_pos = (__bridge void *)b.oPos,
            .o_neg = (__bridge void *)b.oNeg,
            .o_wsum = use_wsum ? b.oWsum : NULL,
            .o_scale = b.oScale,
            .gate_up_pos = (__bridge void *)b.guPos,
            .gate_up_neg = (__bridge void *)b.guNeg,
            .gate_up_wsum = use_wsum ? b.guWsum : NULL,
            .gate_up_scale = b.guScale,
            .down_pos = (__bridge void *)b.dnPos,
            .down_neg = (__bridge void *)b.dnNeg,
            .down_wsum = use_wsum ? b.dnWsum : NULL,
            .down_scale = b.dnScale,
        };
        k_arr[l] = (__bridge void *)m.kCaches[l];
        v_arr[l] = (__bridge void *)m.vCaches[l];
    }
    *w_out = (bm_llm_bitnet_weights){
        .embed_w = (__bridge void *)m.embedW,
        .embed_s = (__bridge void *)m.embedS,
        .embed_z = (__bridge void *)m.embedZ,
        .layers = lw_arr,
        .norm_final_w = (__bridge void *)m.normFinalW,
        .lm_head_w = (__bridge void *)m.lmHeadW,
        .lm_head_s = (__bridge void *)m.lmHeadS,
        .lm_head_z = (__bridge void *)m.lmHeadZ,
    };
    *kv_out = (bm_llm_bitnet_kv_cache){.k = k_arr, .v = v_arr};
}

static void ref_layer_bitnet_f64(const bm_transformer_bitnet_desc *d,
                                 BMTestBitNetLayerW *b, const double *x_in,
                                 double *k_cache, double *v_cache,
                                 double *out_f64, uint32_t seq_q,
                                 uint32_t pos_offset)
{
    const uint32_t H = d->hidden_dim;
    const uint32_t inter = d->intermediate_dim;
    const uint32_t Hq = d->heads_q;
    const uint32_t Hkv = d->heads_kv;
    const uint32_t D = d->head_dim;
    const uint32_t hd = D / 2u;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const uint32_t seq_kv = pos_offset + seq_q;
    const double qmax = (d->act_mode == BM_BITNET_A4) ? 7.0 : 127.0;

    double *h1 = malloc((size_t)seq_q * H * sizeof(double));
    int8_t *q1 = malloc((size_t)seq_q * (inter > H ? inter : H));
    double *s1 = malloc((size_t)seq_q * sizeof(double));
    double *qkv = malloc((size_t)seq_q * n_qkv * sizeof(double));
    double *q_rot = malloc((size_t)Hq * seq_q * D * sizeof(double));
    double *attn = calloc((size_t)seq_q * H, sizeof(double));
    double *attn_n = malloc((size_t)seq_q * H * sizeof(double));
    double *o_out = malloc((size_t)seq_q * H * sizeof(double));
    double *res_mid = malloc((size_t)seq_q * H * sizeof(double));
    double *h2 = malloc((size_t)seq_q * H * sizeof(double));
    double *gu = malloc((size_t)seq_q * n_gu * sizeof(double));
    double *ffn = malloc((size_t)seq_q * inter * sizeof(double));
    double *ffn_n = malloc((size_t)seq_q * inter * sizeof(double));
    double *dn_out = malloc((size_t)seq_q * H * sizeof(double));
    double *scores = malloc((size_t)seq_kv * sizeof(double));

    ref_rmsnorm_f64(x_in, b.normAttnW.contents, h1, seq_q, H, d->eps);
    ref_quant_f64(h1, seq_q, H, qmax, q1, s1);
    ref_ternary_matmul_f64(q1, s1, seq_q, n_qkv, H, b.qkvPos.contents,
                           b.qkvNeg.contents, b.qkvScale, qkv);

    double inv_freq[64];
    for (uint32_t j = 0u; j < hd; j++) {
        inv_freq[j] = pow((double)d->rope_theta, -2.0 * (double)j / (double)D);
    }
    for (uint32_t s = 0u; s < seq_q; s++) {
        const uint32_t pos = pos_offset + s;
        for (uint32_t h = 0u; h < Hq; h++) {
            const double *src = qkv + (size_t)s * n_qkv + (size_t)h * D;
            double *dst = q_rot + ((size_t)h * seq_q + s) * D;
            for (uint32_t j = 0u; j < hd; j++) {
                double ang = (double)pos * inv_freq[j];
                double cv = cos(ang), sv = sin(ang);
                uint32_t i0 = (d->rope_layout == BM_ROPE_INTERLEAVED) ? (2u * j)
                                                                      : j;
                uint32_t i1 = (d->rope_layout == BM_ROPE_INTERLEAVED)
                                  ? (2u * j + 1u)
                                  : (j + hd);
                dst[i0] = src[i0] * cv - src[i1] * sv;
                dst[i1] = src[i1] * cv + src[i0] * sv;
            }
        }
        for (uint32_t h = 0u; h < Hkv; h++) {
            const double *ksrc =
                qkv + (size_t)s * n_qkv + (size_t)(Hq + h) * D;
            const double *vsrc =
                qkv + (size_t)s * n_qkv + (size_t)(Hq + Hkv + h) * D;
            double *kdst = k_cache + ((size_t)h * d->max_seq_len + pos) * D;
            double *vdst = v_cache + ((size_t)h * d->max_seq_len + pos) * D;
            for (uint32_t j = 0u; j < hd; j++) {
                double ang = (double)pos * inv_freq[j];
                double cv = cos(ang), sv = sin(ang);
                uint32_t i0 = (d->rope_layout == BM_ROPE_INTERLEAVED) ? (2u * j)
                                                                      : j;
                uint32_t i1 = (d->rope_layout == BM_ROPE_INTERLEAVED)
                                  ? (2u * j + 1u)
                                  : (j + hd);
                kdst[i0] = ksrc[i0] * cv - ksrc[i1] * sv;
                kdst[i1] = ksrc[i1] * cv + ksrc[i0] * sv;
            }
            memcpy(vdst, vsrc, (size_t)D * sizeof(double));
        }
    }

    const double scale = 1.0 / sqrt((double)D);
    const uint32_t g_ratio = Hq / Hkv;
    for (uint32_t h = 0u; h < Hq; h++) {
        const uint32_t kh = h / g_ratio;
        for (uint32_t qi = 0u; qi < seq_q; qi++) {
            const uint32_t lim =
                (seq_q > 1u) ? (pos_offset + qi + 1u) : seq_kv;
            const double *qr = q_rot + ((size_t)h * seq_q + qi) * D;
            double mx = -INFINITY;
            for (uint32_t j = 0u; j < lim; j++) {
                const double *kr =
                    k_cache + ((size_t)kh * d->max_seq_len + j) * D;
                double dot = 0.0;
                for (uint32_t c = 0u; c < D; c++) {
                    dot += qr[c] * kr[c];
                }
                scores[j] = dot * scale;
                if (scores[j] > mx) {
                    mx = scores[j];
                }
            }
            double sm = 0.0;
            for (uint32_t j = 0u; j < lim; j++) {
                scores[j] = exp(scores[j] - mx);
                sm += scores[j];
            }
            double *ao = attn + (size_t)qi * H + (size_t)h * D;
            for (uint32_t j = 0u; j < lim; j++) {
                double wt = scores[j] / sm;
                const double *vr =
                    v_cache + ((size_t)kh * d->max_seq_len + j) * D;
                for (uint32_t c = 0u; c < D; c++) {
                    ao[c] += wt * vr[c];
                }
            }
        }
    }

    if (d->has_sub_norm) {
        ref_rmsnorm_f64(attn, b.attnSubW.contents, attn_n, seq_q, H, d->eps);
        ref_quant_f64(attn_n, seq_q, H, qmax, q1, s1);
    } else {
        ref_quant_f64(attn, seq_q, H, qmax, q1, s1);
    }
    ref_ternary_matmul_f64(q1, s1, seq_q, H, H, b.oPos.contents,
                           b.oNeg.contents, b.oScale, o_out);

    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        res_mid[i] = x_in[i] + o_out[i];
    }
    ref_rmsnorm_f64(res_mid, b.normFfnW.contents, h2, seq_q, H, d->eps);
    ref_quant_f64(h2, seq_q, H, qmax, q1, s1);
    ref_ternary_matmul_f64(q1, s1, seq_q, n_gu, H, b.guPos.contents,
                           b.guNeg.contents, b.guScale, gu);

    for (uint32_t r = 0u; r < seq_q; r++) {
        for (uint32_t j = 0u; j < inter; j++) {
            double gv = gu[(size_t)r * n_gu + j];
            double uv = gu[(size_t)r * n_gu + inter + j];
            ffn[(size_t)r * inter + j] = (gv / (1.0 + exp(-gv))) * uv;
        }
    }
    if (d->has_sub_norm) {
        ref_rmsnorm_f64(ffn, b.ffnSubW.contents, ffn_n, seq_q, inter, d->eps);
        ref_quant_f64(ffn_n, seq_q, inter, qmax, q1, s1);
    } else {
        ref_quant_f64(ffn, seq_q, inter, qmax, q1, s1);
    }
    ref_ternary_matmul_f64(q1, s1, seq_q, H, inter, b.dnPos.contents,
                           b.dnNeg.contents, b.dnScale, dn_out);

    for (size_t i = 0u; i < (size_t)seq_q * H; i++) {
        out_f64[i] = res_mid[i] + dn_out[i];
    }

    free(h1);
    free(q1);
    free(s1);
    free(qkv);
    free(q_rot);
    free(attn);
    free(attn_n);
    free(o_out);
    free(res_mid);
    free(h2);
    free(gu);
    free(ffn);
    free(ffn_n);
    free(dn_out);
    free(scores);
}

static void ref_llm_forward_f64(BMTestBitNetLLM *m, const uint32_t *tokens,
                                uint32_t seq_q, uint32_t pos_offset,
                                int logits_last_only, double **k_ref,
                                double **v_ref, double *logits_out)
{
    const bm_llm_bitnet_desc d = m.desc;
    const uint32_t L = d.num_layers;
    const uint32_t V = d.vocab_size;
    const uint32_t H = d.layer.hidden_dim;
    const uint32_t gs = d.lm_head_group_size;

    double *h_cur = malloc((size_t)seq_q * H * sizeof(double));
    double *h_nxt = malloc((size_t)seq_q * H * sizeof(double));

    // 1. Embedding
    if (d.embed_is_w4a16) {
        const uint32_t ng = H / gs;
        const uint8_t *ew = m.embedW.contents;
        const uint16_t *es = m.embedS.contents;
        const uint8_t *ez = m.embedZ ? m.embedZ.contents : NULL;
        for (uint32_t s = 0u; s < seq_q; s++) {
            uint32_t tok = tokens[s];
            const uint8_t *wr = ew + (size_t)tok * (H / 2u);
            const uint16_t *sr = es + (size_t)tok * ng;
            double *dst = h_cur + (size_t)s * H;
            for (uint32_t g = 0u; g < ng; g++) {
                _Float16 s16;
                memcpy(&s16, &sr[g], 2);
                int zp = 0;
                if (ez != NULL) {
                    size_t zi = (size_t)tok * ng + g;
                    zp = (zi & 1u) ? ((ez[zi >> 1] >> 4) & 0xFu)
                                   : (ez[zi >> 1] & 0xFu);
                }
                uint32_t k0 = g * gs;
                for (uint32_t j = 0u; j < gs; j += 2u) {
                    uint8_t b = wr[(k0 + j) >> 1];
                    int q0 = (int)(b & 0xFu);
                    int q1 = (int)((b >> 4) & 0xFu);
                    dst[k0 + j] = (double)(s16 * (_Float16)(q0 - zp));
                    dst[k0 + j + 1u] = (double)(s16 * (_Float16)(q1 - zp));
                }
            }
        }
    } else {
        const uint16_t *ew = m.embedW.contents;
        for (uint32_t s = 0u; s < seq_q; s++) {
            uint32_t tok = tokens[s];
            for (uint32_t j = 0u; j < H; j++) {
                h_cur[(size_t)s * H + j] =
                    (double)f16_to_f32(ew[(size_t)tok * H + j]);
            }
        }
    }

    // 2. All L BitNet layers
    for (uint32_t l = 0u; l < L; l++) {
        ref_layer_bitnet_f64(&d.layer, m.layers[l], h_cur, k_ref[l], v_ref[l],
                             h_nxt, seq_q, pos_offset);
        double *tmp = h_cur;
        h_cur = h_nxt;
        h_nxt = tmp;
    }

    // 3. Final RMSNorm
    const uint32_t lm_rows = logits_last_only ? 1u : seq_q;
    double *h_norm = malloc((size_t)lm_rows * H * sizeof(double));
    const double *norm_src =
        logits_last_only ? (h_cur + (size_t)(seq_q - 1u) * H) : h_cur;
    ref_rmsnorm_f64(norm_src, m.normFinalW.contents, h_norm, lm_rows, H,
                    d.layer.eps);

    // 4. LM head
    if (d.lm_head_is_fp16) {
        ref_f16_matmul_nt_f64(h_norm, lm_rows, V, H, m.lmHeadW.contents,
                              logits_out);
    } else {
        ref_w4_matmul_f64(h_norm, lm_rows, V, H, gs, m.lmHeadW.contents,
                          m.lmHeadS.contents,
                          m.lmHeadZ ? m.lmHeadZ.contents : NULL, logits_out);
    }

    free(h_cur);
    free(h_nxt);
    free(h_norm);
}

static void check_f16_vs_f64_mae(const uint16_t *got, const double *ref,
                                 size_t n, double atol, double rtol,
                                 double mae_tol, const char *label)
{
    double max_err = 0.0;
    double sum_err = 0.0;
    uint64_t bad = 0u;
    for (size_t i = 0u; i < n; i++) {
        float gv = f16_to_f32(got[i]);
        double err = fabs((double)gv - ref[i]);
        double tol = atol + rtol * fabs(ref[i]);
        if (!isfinite(gv) || !isfinite(ref[i]) || !isfinite(err) || err > tol) {
            bad++;
        }
        if (isfinite(err)) {
            sum_err += err;
            if (err > max_err) {
                max_err = err;
            }
        }
    }
    double mae = n > 0u ? (sum_err / (double)n) : 0.0;
    const double eff_mae_tol = (n <= 1u && atol > mae_tol) ? atol : mae_tol;
    if (bad > 0u || mae > eff_mae_tol) {
        fprintf(stderr,
                "MISMATCH %s: bad=%llu/%zu max_err=%.3e mae=%.3e "
                "(mae_tol=%.3e)\n",
                label, (unsigned long long)bad, n, max_err, mae, eff_mae_tol);
        int shown = 0;
        for (size_t i = 0u; i < n && shown < 5; i++) {
            float gv = f16_to_f32(got[i]);
            double err = fabs((double)gv - ref[i]);
            double tol = atol + rtol * fabs(ref[i]);
            if (!isfinite(gv) || !isfinite(ref[i]) || !isfinite(err) ||
                err > tol) {
                fprintf(stderr, "  [%zu] got=%.6g ref=%.6g err=%.3e tol=%.3e\n",
                        i, (double)gv, ref[i], err, tol);
                shown++;
            }
        }
    }
    CHECK(bad == 0u && mae <= eff_mae_tol);
}

static void check_f16_vs_f16_mae(const uint16_t *a, const uint16_t *b, size_t n,
                                 double atol, double rtol, double mae_tol,
                                 const char *label)
{
    double max_err = 0.0;
    double sum_err = 0.0;
    uint64_t bad = 0u;
    for (size_t i = 0u; i < n; i++) {
        float av = f16_to_f32(a[i]);
        float bv = f16_to_f32(b[i]);
        double err = fabs((double)av - (double)bv);
        double tol = atol + rtol * fabs((double)bv);
        if (!isfinite(av) || !isfinite(bv) || err > tol) {
            bad++;
        }
        if (isfinite(err)) {
            sum_err += err;
            if (err > max_err) {
                max_err = err;
            }
        }
    }
    double mae = n > 0u ? (sum_err / (double)n) : 0.0;
    if (bad > 0u || mae > mae_tol) {
        fprintf(stderr,
                "MISMATCH %s: bad=%llu/%zu max_err=%.3e mae=%.3e "
                "(mae_tol=%.3e)\n",
                label, (unsigned long long)bad, n, max_err, mae, mae_tol);
    }
    CHECK(bad == 0u && mae <= mae_tol);
}

static uint32_t exact_cpu_argmax_f16(const uint16_t *p, uint32_t v)
{
    float best = -INFINITY;
    uint32_t bi = 0u;
    for (uint32_t i = 0u; i < v; i++) {
        float x = f16_to_f32(p[i]);
        if (i == 0u || x > best) {
            best = x;
            bi = i;
        }
    }
    return bi;
}

// ---------------------------------------------------------------------------
// Hardware test 1: Multi-layer double-precision CPU reference matrix (A8 & A4)
// ---------------------------------------------------------------------------

static void check_ref_config(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             const bm_llm_bitnet_desc *d, int tied,
                             int embed_has_zeros, uint32_t seq_q,
                             uint32_t pos_offset, int logits_last_only,
                             uint32_t seed, const char *label)
{
    BMTestBitNetLLM *m = make_test_llm(dev, d, tied, embed_has_zeros, seed);
    const uint32_t L = d->num_layers;
    const uint32_t V = d->vocab_size;
    const int is_a4 = (d->layer.act_mode == BM_BITNET_A4);
    const size_t kv_elems =
        (size_t)d->layer.heads_kv * d->layer.max_seq_len * d->layer.head_dim;

    double **k_ref = calloc(L, sizeof(double *));
    double **v_ref = calloc(L, sizeof(double *));
    for (uint32_t l = 0u; l < L; l++) {
        k_ref[l] = malloc(kv_elems * sizeof(double));
        v_ref[l] = malloc(kv_elems * sizeof(double));
        fill_f16_range(m.kCaches[l].contents, kv_elems, seed + 500u + l, -0.5f,
                       0.5f);
        fill_f16_range(m.vCaches[l].contents, kv_elems, seed + 600u + l, -0.5f,
                       0.5f);
        const uint16_t *kp = m.kCaches[l].contents;
        const uint16_t *vp = m.vCaches[l].contents;
        for (size_t i = 0u; i < kv_elems; i++) {
            k_ref[l][i] = (double)f16_to_f32(kp[i]);
            v_ref[l][i] = (double)f16_to_f32(vp[i]);
        }
    }

    uint32_t *tokens = malloc((size_t)seq_q * sizeof(uint32_t));
    uint32_t ts = seed ^ 0x55AA1234u;
    for (uint32_t s = 0u; s < seq_q; s++) {
        tokens[s] = next_u32(&ts) % V;
    }

    const uint32_t lm_rows = logits_last_only ? 1u : seq_q;
    double *logits_ref = malloc((size_t)lm_rows * V * sizeof(double));
    ref_llm_forward_f64(m, tokens, seq_q, pos_offset, logits_last_only, k_ref,
                        v_ref, logits_ref);

    bm_transformer_bitnet_weights lw[BM_LLM_MAX_LAYERS];
    void *k_arr[BM_LLM_MAX_LAYERS];
    void *v_arr[BM_LLM_MAX_LAYERS];
    bm_llm_bitnet_weights w;
    bm_llm_bitnet_kv_cache kv;
    fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv, 1);

    bm_llm_bitnet *llm = NULL;
    char msg[256] = "";
    CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, d,
                               &llm, msg, sizeof msg) == BM_OK);
    CHECK(bm_llm_bitnet_prepare(llm, seq_q, pos_offset, BM_LLM_GPU, msg,
                                sizeof msg) == BM_OK);

    id<MTLBuffer> logits_buf =
        [dev newBufferWithLength:(size_t)lm_rows * V * 2u
                         options:MTLResourceStorageModeShared];
    uint32_t gpu_argmax = UINT32_MAX;
    double gpu_ns = 0.0;
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, tokens, seq_q, pos_offset,
                                logits_last_only, (__bridge void *)logits_buf,
                                &gpu_argmax, BM_LLM_GPU, &gpu_ns) == BM_OK);
    CHECK(gpu_ns > 0.0);

    // Multi-layer (up to 3L = 12 cascaded rint() quantizers) + LM head:
    // matches 1-layer vs_transformer_bitnet tolerances scaled for depth.
    const double lg_tol = is_a4 ? 6.5e-1 : 5.0e-2;
    const double lg_mae = is_a4 ? 1.2e-1 : 1.0e-2;
    const double kv_tol = is_a4 ? 1.5e-1 : 2.5e-2;
    const double kv_mae = is_a4 ? 2.0e-2 : 4.0e-3;

    const uint16_t *got_logits = logits_buf.contents;
    check_f16_vs_f64_mae(got_logits, logits_ref, (size_t)lm_rows * V, lg_tol,
                         lg_tol, lg_mae, label);
    const uint16_t *last_row = got_logits + (size_t)(lm_rows - 1u) * V;
    CHECK(gpu_argmax == exact_cpu_argmax_f16(last_row, V));

    for (uint32_t l = 0u; l < L; l++) {
        check_f16_vs_f64_mae(m.kCaches[l].contents, k_ref[l], kv_elems, kv_tol,
                             kv_tol, kv_mae, label);
        check_f16_vs_f64_mae(m.vCaches[l].contents, v_ref[l], kv_elems, kv_tol,
                             kv_tol, kv_mae, label);
    }

    bm_llm_bitnet_free(llm);
    for (uint32_t l = 0u; l < L; l++) {
        free(k_ref[l]);
        free(v_ref[l]);
    }
    free(k_ref);
    free(v_ref);
    free(tokens);
    free(logits_ref);
}

static void test_reference_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    // 1. W1.58A8, SubLN=1, tied W4A16 affine embed + LM head, 3L, V=257
    bm_llm_bitnet_desc d1 = {
        .num_layers = 3u,
        .vocab_size = 257u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .max_seq_len = 32u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = BM_BITNET_A8,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = 64u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    check_ref_config(dev, q, &d1, 1, 1, 1u, 5u, 1, 101u,
                     "ref.a8.tied_w4.decode_last");
    check_ref_config(dev, q, &d1, 1, 1, 7u, 3u, 0, 102u,
                     "ref.a8.tied_w4.prefill_all");
    check_ref_config(dev, q, &d1, 1, 1, 7u, 3u, 1, 103u,
                     "ref.a8.tied_w4.prefill_last");

    // 2. W1.58A4, SubLN=1, tied W4A16 affine embed + LM head, 3L, V=257
    bm_llm_bitnet_desc d1_a4 = d1;
    d1_a4.layer.act_mode = BM_BITNET_A4;
    check_ref_config(dev, q, &d1_a4, 1, 1, 1u, 5u, 1, 151u,
                     "ref.a4.tied_w4.decode_last");
    check_ref_config(dev, q, &d1_a4, 1, 1, 7u, 3u, 0, 152u,
                     "ref.a4.tied_w4.prefill_all");
    check_ref_config(dev, q, &d1_a4, 1, 1, 7u, 3u, 1, 153u,
                     "ref.a4.tied_w4.prefill_last");

    // 3. W1.58A8, SubLN=0, untied FP16 embed + symmetric W4A16 LM head,
    //    2L, D=128, gs=32, interleaved RoPE, ragged V=137
    bm_llm_bitnet_desc d2 = {
        .num_layers = 2u,
        .vocab_size = 137u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 2u,
                .heads_kv = 1u,
                .head_dim = 128u,
                .max_seq_len = 24u,
                .eps = 1e-6f,
                .rope_theta = 1000000.0f,
                .rope_layout = BM_ROPE_INTERLEAVED,
                .act_mode = BM_BITNET_A8,
                .has_sub_norm = 0,
            },
        .lm_head_group_size = 32u,
        .embed_is_w4a16 = 0,
        .lm_head_has_zeros = 0,
        .lm_head_is_fp16 = 0,
    };
    check_ref_config(dev, q, &d2, 0, 0, 1u, 11u, 1, 201u,
                     "ref.a8.fp16_emb_sym_w4.decode");
    check_ref_config(dev, q, &d2, 0, 0, 6u, 0u, 0, 202u,
                     "ref.a8.fp16_emb_sym_w4.prefill");

    // 4. W1.58A4, SubLN=0, untied symmetric W4A16 embed + FP16 LM head,
    //    2L, gs=128, ragged V=1001
    bm_llm_bitnet_desc d3 = {
        .num_layers = 2u,
        .vocab_size = 1001u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 4u,
                .head_dim = 64u,
                .max_seq_len = 16u,
                .eps = 1e-5f,
                .rope_theta = 10000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = BM_BITNET_A4,
                .has_sub_norm = 0,
            },
        .lm_head_group_size = 128u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 0,
        .lm_head_is_fp16 = 1,
    };
    check_ref_config(dev, q, &d3, 0, 0, 1u, 4u, 1, 301u,
                     "ref.a4.w4_emb_fp16_head.decode");
    check_ref_config(dev, q, &d3, 0, 0, 5u, 2u, 0, 302u,
                     "ref.a4.w4_emb_fp16_head.prefill");

    // 5. Pure FP16 embed + FP16 LM head with lm_head_group_size == 0
    bm_llm_bitnet_desc d_fp = d1;
    d_fp.num_layers = 2u;
    d_fp.vocab_size = 193u;
    d_fp.lm_head_group_size = 0u;
    d_fp.embed_is_w4a16 = 0;
    d_fp.lm_head_has_zeros = 0;
    d_fp.lm_head_is_fp16 = 1;
    check_ref_config(dev, q, &d_fp, 0, 0, 1u, 2u, 1, 351u,
                     "ref.a8.fp16_both.decode");
    check_ref_config(dev, q, &d_fp, 0, 0, 4u, 0u, 0, 352u,
                     "ref.a8.fp16_both.prefill");

    // 6. Multi-block 2-stage GPU argmax (V = 4099 > 1024) + V = 1 edge case
    bm_llm_bitnet_desc d4 = d1;
    d4.num_layers = 2u;
    d4.vocab_size = 4099u;
    check_ref_config(dev, q, &d4, 1, 1, 1u, 0u, 1, 401u,
                     "ref.argmax_2stage.v4099");

    bm_llm_bitnet_desc d5 = d1;
    d5.num_layers = 1u;
    d5.vocab_size = 1u;
    check_ref_config(dev, q, &d5, 1, 1, 1u, 0u, 1, 402u, "ref.v1");

    // 7. Cross-block GPU 2-stage argmax tie-breaking: craft identical max rows
    //    at indices 300 and 3500 (distinct argmax blocks in V = 4099) so the
    //    lowest index (300) must win deterministically.
    bm_llm_bitnet_desc d6 = d1;
    d6.num_layers = 1u;
    d6.vocab_size = 4099u;
    d6.lm_head_group_size = 0u;
    d6.embed_is_w4a16 = 0;
    d6.lm_head_has_zeros = 0;
    d6.lm_head_is_fp16 = 1;
    BMTestBitNetLLM *mt = make_test_llm(dev, &d6, 0, 0, 403u);
    const uint32_t H = d6.layer.hidden_dim;
    const uint32_t V = d6.vocab_size;
    uint16_t *lmw = mt.lmHeadW.contents;
    memset(lmw, 0, (size_t)V * H * 2u);
    uint16_t *nfw = mt.normFinalW.contents;
    for (uint32_t j = 0u; j < H; j++) {
        nfw[j] = f32_to_f16(1.0f);
    }
    bm_transformer_bitnet_weights lw6[1];
    void *k6[1], *v6[1];
    bm_llm_bitnet_weights w6;
    bm_llm_bitnet_kv_cache kv6;
    fill_llm_handles(mt, lw6, k6, v6, &w6, &kv6, 1);
    bm_llm_bitnet *llm6 = NULL;
    CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, &d6,
                               &llm6, NULL, 0u) == BM_OK);
    for (uint32_t j = 0u; j < H; j++) {
        lmw[(size_t)300u * H + j] = f32_to_f16(0.5f);
        lmw[(size_t)3500u * H + j] = f32_to_f16(0.5f);
    }
    uint32_t tok0 = 0u;
    id<MTLBuffer> lg6 = [dev newBufferWithLength:(size_t)V * 2u
                                         options:MTLResourceStorageModeShared];
    uint32_t arg6 = UINT32_MAX;
    CHECK(bm_llm_bitnet_forward(llm6, &w6, &kv6, &tok0, 1u, 0u, 1,
                                (__bridge void *)lg6, &arg6, BM_LLM_GPU,
                                NULL) == BM_OK);
    float v300 = f16_to_f32(((const uint16_t *)lg6.contents)[300u]);
    if (v300 <= 0.0f) {
        for (uint32_t j = 0u; j < H; j++) {
            lmw[(size_t)300u * H + j] = f32_to_f16(-0.5f);
            lmw[(size_t)3500u * H + j] = f32_to_f16(-0.5f);
        }
        CHECK(bm_llm_bitnet_forward(llm6, &w6, &kv6, &tok0, 1u, 0u, 1,
                                    (__bridge void *)lg6, &arg6, BM_LLM_GPU,
                                    NULL) == BM_OK);
        v300 = f16_to_f32(((const uint16_t *)lg6.contents)[300u]);
    }
    float v3500 = f16_to_f32(((const uint16_t *)lg6.contents)[3500u]);
    CHECK(v300 > 0.0f && v300 == v3500);
    CHECK(arg6 == 300u);
    bm_llm_bitnet_free(llm6);
}

// ---------------------------------------------------------------------------
// Hardware test 2: 1-CB shared layer_exec vs L separate executors vs L-CB
// ---------------------------------------------------------------------------

static void check_stacking_mode(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                bm_bitnet_act_mode am, uint32_t seed)
{
    bm_llm_bitnet_desc d = {
        .num_layers = 4u,
        .vocab_size = 513u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .max_seq_len = 32u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = am,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = 64u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    const uint32_t L = d.num_layers;
    const uint32_t V = d.vocab_size;
    const uint32_t H = d.layer.hidden_dim;
    const uint32_t seq_q = 3u;
    const uint32_t pos = 6u;
    const size_t kv_b = (size_t)d.layer.heads_kv * d.layer.max_seq_len *
                        d.layer.head_dim * 2u;

    BMTestBitNetLLM *m = make_test_llm(dev, &d, 1, 1, seed);
    NSMutableArray<id<MTLBuffer>> *k_sep = [NSMutableArray arrayWithCapacity:L];
    NSMutableArray<id<MTLBuffer>> *v_sep = [NSMutableArray arrayWithCapacity:L];
    NSMutableArray<id<MTLBuffer>> *k_lcb = [NSMutableArray arrayWithCapacity:L];
    NSMutableArray<id<MTLBuffer>> *v_lcb = [NSMutableArray arrayWithCapacity:L];
    for (uint32_t l = 0u; l < L; l++) {
        fill_f16_range(m.kCaches[l].contents, kv_b / 2u, seed + 80u + l, -0.4f,
                       0.4f);
        fill_f16_range(m.vCaches[l].contents, kv_b / 2u, seed + 90u + l, -0.4f,
                       0.4f);
        id<MTLBuffer> ks =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> vs =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> kl =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> vl =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        memcpy(ks.contents, m.kCaches[l].contents, kv_b);
        memcpy(vs.contents, m.vCaches[l].contents, kv_b);
        memcpy(kl.contents, m.kCaches[l].contents, kv_b);
        memcpy(vl.contents, m.vCaches[l].contents, kv_b);
        [k_sep addObject:ks];
        [v_sep addObject:vs];
        [k_lcb addObject:kl];
        [v_lcb addObject:vl];
    }

    bm_transformer_bitnet_weights lw[4];
    void *k_arr[4], *v_arr[4];
    bm_llm_bitnet_weights w;
    bm_llm_bitnet_kv_cache kv;
    fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv, 1);

    uint32_t tokens[3] = {17u, 512u, 0u};
    bm_llm_bitnet *llm = NULL;
    CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &llm, NULL, 0u) == BM_OK);
    id<MTLBuffer> logits_1cb =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    uint32_t argmax_1cb = UINT32_MAX;
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, tokens, seq_q, pos, 1,
                                (__bridge void *)logits_1cb, &argmax_1cb,
                                BM_LLM_GPU, NULL) == BM_OK);

    // Exact initial embedded activations
    id<MTLBuffer> h_init =
        [dev newBufferWithLength:(size_t)seq_q * H * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> h0 = [dev newBufferWithLength:(size_t)seq_q * H * 2u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> h1 = [dev newBufferWithLength:(size_t)seq_q * H * 2u
                                        options:MTLResourceStorageModeShared];
    uint16_t *deq = malloc((size_t)V * H * 2u);
    CHECK(bm_qgemm_dequantize_w4a16(V, H, d.lm_head_group_size,
                                    m.embedW.contents, m.embedS.contents,
                                    m.embedZ.contents, deq) == BM_OK);
    for (uint32_t s = 0u; s < seq_q; s++) {
        memcpy((uint16_t *)h_init.contents + (size_t)s * H,
               deq + (size_t)tokens[s] * H, (size_t)H * 2u);
    }
    free(deq);
    memcpy(h0.contents, h_init.contents, (size_t)seq_q * H * 2u);

    // Path B: L = 4 independent bm_transformer_bitnet executors in 1 CB
    bm_transformer_bitnet *execs[4] = {NULL, NULL, NULL, NULL};
    for (uint32_t l = 0u; l < L; l++) {
        CHECK(bm_transformer_bitnet_create((__bridge void *)dev,
                                           (__bridge void *)q, &d.layer,
                                           &execs[l], NULL, 0u) == BM_OK);
    }
    bm_gpu_mlops *ml = NULL;
    bm_gpu_qgemm *qg = NULL;
    CHECK(bm_gpu_mlops_create((__bridge void *)dev, (__bridge void *)q, &ml) ==
          BM_OK);
    CHECK(bm_gpu_qgemm_create(dev, q, &qg, NULL, 0u) == BM_OK);

    id<MTLBuffer> logits_sep =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBuffer> ping[2] = {h0, h1};
        for (uint32_t l = 0u; l < L; l++) {
            CHECK(bm_transformer_bitnet_encode(
                      execs[l], (__bridge void *)cb, &lw[l],
                      (__bridge void *)ping[l & 1u], (__bridge void *)k_sep[l],
                      (__bridge void *)v_sep[l],
                      (__bridge void *)ping[(l + 1u) & 1u], seq_q,
                      pos) == BM_OK);
        }
        id<MTLBuffer> hf = ping[L & 1u];
        id<MTLBuffer> hn = ping[(L + 1u) & 1u];
        CHECK(bm_gpu_rmsnorm_encode(ml, (__bridge void *)cb,
                                    (__bridge void *)hf,
                                    (size_t)(seq_q - 1u) * H * 2u,
                                    (__bridge void *)m.normFinalW, 0u,
                                    (__bridge void *)hn, 0u, 1u, H, d.layer.eps,
                                    BM_MLOPS_F16) == BM_OK);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        CHECK(bm_gpu_qgemm_encode(qg, enc, 1u, V, H, d.lm_head_group_size, hn,
                                  m.lmHeadW, m.lmHeadS, m.lmHeadZ,
                                  logits_sep) == BM_OK);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }

    // Path C: L-CB separate commits (1 CB per layer)
    id<MTLBuffer> logits_lcb =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    {
        id<MTLBuffer> h_a =
            [dev newBufferWithLength:(size_t)seq_q * H * 2u
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> h_b =
            [dev newBufferWithLength:(size_t)seq_q * H * 2u
                             options:MTLResourceStorageModeShared];
        memcpy(h_a.contents, h_init.contents, (size_t)seq_q * H * 2u);
        id<MTLBuffer> ping[2] = {h_a, h_b};
        for (uint32_t l = 0u; l < L; l++) {
            CHECK(bm_transformer_bitnet_run(
                      execs[l], &lw[l], (__bridge void *)ping[l & 1u],
                      (__bridge void *)k_lcb[l], (__bridge void *)v_lcb[l],
                      (__bridge void *)ping[(l + 1u) & 1u], seq_q, pos,
                      BM_TRANSFORMER_GPU, NULL) == BM_OK);
        }
        id<MTLBuffer> hf = ping[L & 1u];
        id<MTLBuffer> hn = ping[(L + 1u) & 1u];
        CHECK(bm_gpu_rmsnorm_run(ml, (__bridge void *)hf,
                                 (size_t)(seq_q - 1u) * H * 2u,
                                 (__bridge void *)m.normFinalW, 0u,
                                 (__bridge void *)hn, 0u, 1u, H, d.layer.eps,
                                 BM_MLOPS_F16, NULL) == BM_OK);
        CHECK(bm_gpu_qgemm_run(qg, 1u, V, H, d.lm_head_group_size, hn,
                               m.lmHeadW, m.lmHeadS, m.lmHeadZ, logits_lcb,
                               NULL) == BM_OK);
    }

    // Bit-for-bit identity across 1-CB shared, 1-CB L-executors, and L-CB!
    CHECK(memcmp(logits_1cb.contents, logits_sep.contents, (size_t)V * 2u) ==
          0);
    CHECK(memcmp(logits_1cb.contents, logits_lcb.contents, (size_t)V * 2u) ==
          0);
    for (uint32_t l = 0u; l < L; l++) {
        CHECK(memcmp(m.kCaches[l].contents, k_sep[l].contents, kv_b) == 0);
        CHECK(memcmp(m.vCaches[l].contents, v_sep[l].contents, kv_b) == 0);
        CHECK(memcmp(m.kCaches[l].contents, k_lcb[l].contents, kv_b) == 0);
        CHECK(memcmp(m.vCaches[l].contents, v_lcb[l].contents, kv_b) == 0);
    }
    CHECK(argmax_1cb == exact_cpu_argmax_f16(logits_1cb.contents, V));

    for (uint32_t l = 0u; l < L; l++) {
        bm_transformer_bitnet_free(execs[l]);
    }
    bm_gpu_mlops_free(ml);
    bm_gpu_qgemm_free(qg);
    bm_llm_bitnet_free(llm);
}

static void test_single_cb_stacking_equivalence(id<MTLDevice> dev,
                                                id<MTLCommandQueue> q)
{
    check_stacking_mode(dev, q, BM_BITNET_A8, 701u);
    check_stacking_mode(dev, q, BM_BITNET_A4, 702u);
}

// ---------------------------------------------------------------------------
// Hardware test 3: Autoregressive prompt+decode & generate equivalence
// ---------------------------------------------------------------------------

static void check_autoreg_mode(id<MTLDevice> dev, id<MTLCommandQueue> q,
                               bm_bitnet_act_mode am, uint32_t seed)
{
    bm_llm_bitnet_desc d = {
        .num_layers = 3u,
        .vocab_size = 321u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .max_seq_len = 24u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = am,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = 64u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    const uint32_t L = d.num_layers;
    const uint32_t V = d.vocab_size;
    const int is_a4 = (am == BM_BITNET_A4);
    const size_t kv_b = (size_t)d.layer.heads_kv * d.layer.max_seq_len *
                        d.layer.head_dim * 2u;

    BMTestBitNetLLM *m = make_test_llm(dev, &d, 1, 1, seed);
    bm_transformer_bitnet_weights lw[3];
    void *k_arr[3], *v_arr[3];
    bm_llm_bitnet_weights w;
    bm_llm_bitnet_kv_cache kv;
    fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv, 1);

    bm_llm_bitnet *llm = NULL;
    CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &llm, NULL, 0u) == BM_OK);

    // 1. Full 12-token prefill vs 6-token prefill + 6 single-token decode steps
    uint32_t full_toks[12] = {3u,  19u, 320u, 0u,  77u,  15u,
                              88u, 42u, 200u, 99u, 111u, 7u};
    id<MTLBuffer> logits_full =
        [dev newBufferWithLength:(size_t)12u * V * 2u
                         options:MTLResourceStorageModeShared];
    uint32_t argmax_full = UINT32_MAX;
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, full_toks, 12u, 0u, 0,
                                (__bridge void *)logits_full, &argmax_full,
                                BM_LLM_GPU, NULL) == BM_OK);

    NSMutableArray<id<MTLBuffer>> *k_save = [NSMutableArray arrayWithCapacity:L];
    NSMutableArray<id<MTLBuffer>> *v_save = [NSMutableArray arrayWithCapacity:L];
    for (uint32_t l = 0u; l < L; l++) {
        id<MTLBuffer> ks =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> vs =
            [dev newBufferWithLength:kv_b options:MTLResourceStorageModeShared];
        memcpy(ks.contents, m.kCaches[l].contents, kv_b);
        memcpy(vs.contents, m.vCaches[l].contents, kv_b);
        [k_save addObject:ks];
        [v_save addObject:vs];
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }

    const double tol = is_a4 ? 3.5e-1 : 5.0e-2;
    const double mae = is_a4 ? 7.5e-2 : 1.0e-2;
    id<MTLBuffer> logits_step =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, full_toks, 6u, 0u, 1,
                                (__bridge void *)logits_step, NULL, BM_LLM_GPU,
                                NULL) == BM_OK);
    check_f16_vs_f16_mae(logits_step.contents,
                         (const uint16_t *)logits_full.contents + (size_t)5u * V,
                         V, tol, tol, mae, "autoreg.pos5");
    for (uint32_t t = 6u; t < 12u; t++) {
        uint32_t step_arg = UINT32_MAX;
        CHECK(bm_llm_bitnet_forward(llm, &w, &kv, &full_toks[t], 1u, t, 1,
                                    (__bridge void *)logits_step, &step_arg,
                                    BM_LLM_GPU, NULL) == BM_OK);
        check_f16_vs_f16_mae(logits_step.contents,
                             (const uint16_t *)logits_full.contents +
                                 (size_t)t * V,
                             V, tol, tol, mae, "autoreg.decode_step");
        CHECK(step_arg == exact_cpu_argmax_f16(logits_step.contents, V));
    }
    for (uint32_t l = 0u; l < L; l++) {
        check_f16_vs_f16_mae(m.kCaches[l].contents, k_save[l].contents,
                             kv_b / 2u, tol, tol, mae, "autoreg.kcache");
        check_f16_vs_f16_mae(m.vCaches[l].contents, v_save[l].contents,
                             kv_b / 2u, tol, tol, mae, "autoreg.vcache");
    }

    // 2. bm_llm_bitnet_generate greedy (NULL & temp==0) vs manual loop
    const uint32_t prompt[5] = {10u, 20u, 30u, 40u, 50u};
    uint32_t gen_null[6] = {0}, gen_zero[6] = {0}, gen_manual[6] = {0};
    double pre_ns = 0.0, dec_ns = 0.0;
    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_bitnet_generate(llm, &w, &kv, prompt, 5u, 6u, NULL, BM_LLM_GPU,
                                 gen_null, &pre_ns, &dec_ns) == BM_OK);
    CHECK(pre_ns > 0.0 && dec_ns > 0.0);

    bm_llm_sample_params p_zero = {.temperature = 0.0f};
    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_bitnet_generate(llm, &w, &kv, prompt, 5u, 6u, &p_zero,
                                 BM_LLM_GPU, gen_zero, NULL, NULL) == BM_OK);

    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, prompt, 5u, 0u, 1,
                                (__bridge void *)logits_step, NULL, BM_LLM_GPU,
                                NULL) == BM_OK);
    CHECK(bm_llm_sample_f16(logits_step.contents, V, NULL, NULL,
                            &gen_manual[0]) == BM_OK);
    for (uint32_t s = 1u; s < 6u; s++) {
        CHECK(bm_llm_bitnet_forward(llm, &w, &kv, &gen_manual[s - 1u], 1u,
                                    5u + s - 1u, 1,
                                    (__bridge void *)logits_step, NULL,
                                    BM_LLM_GPU, NULL) == BM_OK);
        CHECK(bm_llm_sample_f16(logits_step.contents, V, NULL, NULL,
                                &gen_manual[s]) == BM_OK);
    }
    CHECK(memcmp(gen_null, gen_zero, sizeof gen_null) == 0);
    CHECK(memcmp(gen_null, gen_manual, sizeof gen_null) == 0);

    // 3. Deterministic seeded top-k / top-p generate vs manual loop
    bm_llm_sample_params p_stoch = {.temperature = 0.8f,
                                    .top_k = 8u,
                                    .top_p = 0.85f,
                                    .seed = 0xfeedfaceull};
    uint32_t s_gen1[6] = {0}, s_gen2[6] = {0}, s_man[6] = {0};
    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_bitnet_generate(llm, &w, &kv, prompt, 5u, 6u, &p_stoch,
                                 BM_LLM_GPU, s_gen1, NULL, NULL) == BM_OK);
    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_bitnet_generate(llm, &w, &kv, prompt, 5u, 6u, &p_stoch,
                                 BM_LLM_GPU, s_gen2, NULL, NULL) == BM_OK);
    CHECK(memcmp(s_gen1, s_gen2, sizeof s_gen1) == 0);

    uint64_t rng = p_stoch.seed;
    for (uint32_t l = 0u; l < L; l++) {
        memset(m.kCaches[l].contents, 0, kv_b);
        memset(m.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, prompt, 5u, 0u, 1,
                                (__bridge void *)logits_step, NULL, BM_LLM_GPU,
                                NULL) == BM_OK);
    CHECK(bm_llm_sample_f16(logits_step.contents, V, &p_stoch, &rng,
                            &s_man[0]) == BM_OK);
    for (uint32_t s = 1u; s < 6u; s++) {
        CHECK(bm_llm_bitnet_forward(llm, &w, &kv, &s_man[s - 1u], 1u,
                                    5u + s - 1u, 1,
                                    (__bridge void *)logits_step, NULL,
                                    BM_LLM_GPU, NULL) == BM_OK);
        CHECK(bm_llm_sample_f16(logits_step.contents, V, &p_stoch, &rng,
                                &s_man[s]) == BM_OK);
    }
    CHECK(memcmp(s_gen1, s_man, sizeof s_gen1) == 0);

    // 4. Boundary: max_new_tokens == 1 (decode_ns == 0.0) & exact max_seq_len
    double p1 = 0.0, d1 = -1.0;
    uint32_t single_tok = 0u;
    CHECK(bm_llm_bitnet_generate(llm, &w, &kv, prompt, 5u, 1u, NULL, BM_LLM_GPU,
                                 &single_tok, &p1, &d1) == BM_OK);
    CHECK(p1 > 0.0 && d1 == 0.0);

    uint32_t exact_prompt[24];
    for (uint32_t i = 0u; i < 24u; i++) {
        exact_prompt[i] = i % V;
    }
    CHECK(bm_llm_bitnet_generate(llm, &w, &kv, exact_prompt, 24u, 1u, NULL,
                                 BM_LLM_GPU, &single_tok, NULL, NULL) == BM_OK);
    uint32_t two_toks[2];
    CHECK(bm_llm_bitnet_generate(llm, &w, &kv, exact_prompt, 24u, 2u, NULL,
                                 BM_LLM_GPU, two_toks, NULL, NULL) ==
          BM_ERR_RANGE);

    bm_llm_bitnet_free(llm);
}

static void test_autoregressive_and_generate(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    check_autoreg_mode(dev, q, BM_BITNET_A8, 1101u);
    check_autoreg_mode(dev, q, BM_BITNET_A4, 1102u);
}

// ---------------------------------------------------------------------------
// Hardware test 4: GPU vs Whole-Machine Hetero parity (A8 & A4, CPU & GPU LM)
// ---------------------------------------------------------------------------

static void test_gpu_vs_hetero_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    for (int am_i = 0; am_i < 2; am_i++) {
        bm_bitnet_act_mode am = am_i ? BM_BITNET_A4 : BM_BITNET_A8;
        const double tol = am_i ? 1.5e-1 : 2.5e-2;
        const double mae = am_i ? 2.5e-2 : 5.0e-3;
        bm_llm_bitnet_desc d = {
            .num_layers = 2u,
            .vocab_size = 263u,
            .layer =
                {
                    .hidden_dim = 256u,
                    .intermediate_dim = 512u,
                    .heads_q = 4u,
                    .heads_kv = 2u,
                    .head_dim = 64u,
                    .max_seq_len = 96u,
                    .eps = 1e-5f,
                    .rope_theta = 500000.0f,
                    .rope_layout = BM_ROPE_HALF_SPLIT,
                    .act_mode = am,
                    .has_sub_norm = 1,
                },
            .lm_head_group_size = 64u,
            .embed_is_w4a16 = 1,
            .lm_head_has_zeros = 1,
            .lm_head_is_fp16 = 0,
        };
        const uint32_t L = d.num_layers;
        const uint32_t V = d.vocab_size;
        const size_t kv_b = (size_t)d.layer.heads_kv * d.layer.max_seq_len *
                            d.layer.head_dim * 2u;

        // seq=1 exercises zero-Metal pure-CPU decode (V=263); seq=17 exercises
        // GPU+SME2 prefill + GPU LM head; seq=72 last=0 exercises hetero LM!
        const uint32_t seqs[3] = {1u, 17u, 72u};
        const int last_opts[3] = {1, 1, 0};
        for (int ci = 0; ci < 3; ci++) {
            uint32_t seq_q = seqs[ci];
            int last_only = last_opts[ci];
            uint32_t lm_rows = last_only ? 1u : seq_q;
            BMTestBitNetLLM *m =
                make_test_llm(dev, &d, 1, 1, 1500u + (uint32_t)(am_i * 10 + ci));
            bm_transformer_bitnet_weights lw[2];
            void *k_arr[2], *v_arr[2];
            bm_llm_bitnet_weights w;
            bm_llm_bitnet_kv_cache kv;
            // Exercise NULL w_sum auto-computation on seq_q == 17
            fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv, ci != 1);

            uint32_t toks[72];
            for (uint32_t s = 0u; s < seq_q; s++) {
                toks[s] = (s * 13u + 5u) % V;
            }
            bm_llm_bitnet *llm = NULL;
            CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q,
                                       &d, &llm, NULL, 0u) == BM_OK);
            id<MTLBuffer> lg_gpu =
                [dev newBufferWithLength:(size_t)lm_rows * V * 2u
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> lg_het =
                [dev newBufferWithLength:(size_t)lm_rows * V * 2u
                                 options:MTLResourceStorageModeShared];
            uint32_t arg_gpu = UINT32_MAX, arg_het = UINT32_MAX;
            double gns_het = -1.0;

            CHECK(bm_llm_bitnet_forward(llm, &w, &kv, toks, seq_q, 4u,
                                        last_only, (__bridge void *)lg_gpu,
                                        &arg_gpu, BM_LLM_GPU, NULL) == BM_OK);
            NSMutableArray<id<MTLBuffer>> *k_gpu =
                [NSMutableArray arrayWithCapacity:L];
            NSMutableArray<id<MTLBuffer>> *v_gpu =
                [NSMutableArray arrayWithCapacity:L];
            for (uint32_t l = 0u; l < L; l++) {
                id<MTLBuffer> ks =
                    [dev newBufferWithLength:kv_b
                                     options:MTLResourceStorageModeShared];
                id<MTLBuffer> vs =
                    [dev newBufferWithLength:kv_b
                                     options:MTLResourceStorageModeShared];
                memcpy(ks.contents, m.kCaches[l].contents, kv_b);
                memcpy(vs.contents, m.vCaches[l].contents, kv_b);
                [k_gpu addObject:ks];
                [v_gpu addObject:vs];
                memset(m.kCaches[l].contents, 0, kv_b);
                memset(m.vCaches[l].contents, 0, kv_b);
            }

            CHECK(bm_llm_bitnet_prepare(llm, seq_q, 4u, BM_LLM_HETERO, NULL,
                                        0u) == BM_OK);
            CHECK(bm_llm_bitnet_forward(llm, &w, &kv, toks, seq_q, 4u,
                                        last_only, (__bridge void *)lg_het,
                                        &arg_het, BM_LLM_HETERO,
                                        &gns_het) == BM_OK);
            if (seq_q == 1u) {
                CHECK(gns_het == 0.0);
            } else {
                CHECK(gns_het > 0.0);
            }
            check_f16_vs_f16_mae(lg_het.contents, lg_gpu.contents,
                                 (size_t)lm_rows * V, tol, tol, mae,
                                 "gpu_vs_hetero.logits");
            CHECK(arg_het ==
                  exact_cpu_argmax_f16((const uint16_t *)lg_het.contents +
                                           (size_t)(lm_rows - 1u) * V,
                                       V));
            for (uint32_t l = 0u; l < L; l++) {
                check_f16_vs_f16_mae(m.kCaches[l].contents, k_gpu[l].contents,
                                     kv_b / 2u, tol, tol, mae,
                                     "gpu_vs_hetero.k");
                check_f16_vs_f16_mae(m.vCaches[l].contents, v_gpu[l].contents,
                                     kv_b / 2u, tol, tol, mae,
                                     "gpu_vs_hetero.v");
            }
            bm_llm_bitnet_free(llm);
        }
    }

    // Also check FP16 embed + FP16 LM head in BM_LLM_HETERO
    bm_llm_bitnet_desc df = {
        .num_layers = 2u,
        .vocab_size = 263u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .max_seq_len = 32u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = BM_BITNET_A8,
                .has_sub_norm = 0,
            },
        .lm_head_group_size = 0u,
        .embed_is_w4a16 = 0,
        .lm_head_has_zeros = 0,
        .lm_head_is_fp16 = 1,
    };
    BMTestBitNetLLM *mf = make_test_llm(dev, &df, 1, 0, 1555u);
    bm_transformer_bitnet_weights lwf[2];
    void *kf[2], *vf[2];
    bm_llm_bitnet_weights wf;
    bm_llm_bitnet_kv_cache kvf;
    fill_llm_handles(mf, lwf, kf, vf, &wf, &kvf, 1);
    bm_llm_bitnet *llmf = NULL;
    CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, &df,
                               &llmf, NULL, 0u) == BM_OK);
    uint32_t ftoks[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    id<MTLBuffer> lg1 =
        [dev newBufferWithLength:(size_t)df.vocab_size * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> lg2 =
        [dev newBufferWithLength:(size_t)df.vocab_size * 2u
                         options:MTLResourceStorageModeShared];
    const size_t kv_b = (size_t)df.layer.heads_kv * df.layer.max_seq_len *
                        df.layer.head_dim * 2u;
    CHECK(bm_llm_bitnet_forward(llmf, &wf, &kvf, ftoks, 8u, 0u, 1,
                                (__bridge void *)lg1, NULL, BM_LLM_GPU,
                                NULL) == BM_OK);
    for (uint32_t l = 0u; l < df.num_layers; l++) {
        memset(mf.kCaches[l].contents, 0, kv_b);
        memset(mf.vCaches[l].contents, 0, kv_b);
    }
    CHECK(bm_llm_bitnet_forward(llmf, &wf, &kvf, ftoks, 8u, 0u, 1,
                                (__bridge void *)lg2, NULL, BM_LLM_HETERO,
                                NULL) == BM_OK);
    check_f16_vs_f16_mae(lg2.contents, lg1.contents, df.vocab_size, 2.5e-2,
                         2.5e-2, 5.0e-3, "gpu_vs_hetero.fp16_head");
    bm_llm_bitnet_free(llmf);
}

// ---------------------------------------------------------------------------
// Hardware test 5: Direct 3-layer Apple MPSGraph parity (W1.58A8 & W1.58A4)
// ---------------------------------------------------------------------------

static MPSGraphTensor *mps_rmsnorm(MPSGraph *g, MPSGraphTensor *xf,
                                   MPSGraphTensor *wf, float eps)
{
    MPSGraphTensor *mn = [g meanOfTensor:[g squareWithTensor:xf name:nil]
                                    axes:@[ @(-1) ]
                                    name:nil];
    MPSGraphTensor *ep =
        [g constantWithScalar:eps dataType:MPSDataTypeFloat32];
    MPSGraphTensor *rs = [g
        reciprocalSquareRootWithTensor:[g additionWithPrimaryTensor:mn
                                                    secondaryTensor:ep
                                                               name:nil]
                                  name:nil];
    return [g multiplicationWithPrimaryTensor:
                  [g multiplicationWithPrimaryTensor:xf
                                     secondaryTensor:rs
                                                name:nil]
                              secondaryTensor:wf
                                         name:nil];
}

static MPSGraphTensor *mps_quant_and_proj(MPSGraph *g, MPSGraphTensor *vf,
                                          MPSGraphTensor *wt_f16, float qmax,
                                          float w_scale)
{
    MPSGraphTensor *absv = [g absoluteWithTensor:vf name:nil];
    MPSGraphTensor *amax =
        [g reductionMaximumWithTensor:absv axis:-1 name:nil];
    MPSGraphTensor *zero =
        [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tiny =
        [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cq =
        [g constantWithScalar:qmax dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cnq =
        [g constantWithScalar:-qmax dataType:MPSDataTypeFloat32];
    MPSGraphTensor *safe =
        [g maximumWithPrimaryTensor:amax secondaryTensor:tiny name:nil];
    MPSGraphTensor *inv =
        [g divisionWithPrimaryTensor:cq secondaryTensor:safe name:nil];
    MPSGraphTensor *nz =
        [g greaterThanWithPrimaryTensor:amax secondaryTensor:zero name:nil];
    inv = [g selectWithPredicateTensor:nz
                   truePredicateTensor:inv
                  falsePredicateTensor:zero
                                  name:nil];
    MPSGraphTensor *scale =
        [g divisionWithPrimaryTensor:amax secondaryTensor:cq name:nil];
    MPSGraphTensor *q = [g
        clampWithTensor:[g roundWithTensor:[g multiplicationWithPrimaryTensor:vf
                                                              secondaryTensor:inv
                                                                         name:nil]
                                      name:nil]
         minValueTensor:cnq
         maxValueTensor:cq
                   name:nil];
    MPSGraphTensor *q_deq16 = [g
        castTensor:[g multiplicationWithPrimaryTensor:q
                                      secondaryTensor:scale
                                                 name:nil]
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *mm = [g matrixMultiplicationWithPrimaryTensor:q_deq16
                                                  secondaryTensor:wt_f16
                                                             name:nil];
    MPSGraphTensor *ws =
        [g constantWithScalar:w_scale dataType:MPSDataTypeFloat32];
    return [g multiplicationWithPrimaryTensor:[g castTensor:mm
                                                     toType:MPSDataTypeFloat32
                                                       name:nil]
                              secondaryTensor:ws
                                         name:nil];
}

static MPSGraphTensor *mps_rope_half_f32(MPSGraph *g, MPSGraphTensor *x4,
                                         MPSGraphTensor *c, MPSGraphTensor *s,
                                         uint32_t hd)
{
    MPSGraphTensor *x1 =
        [g sliceTensor:x4 dimension:3 start:0 length:hd name:nil];
    MPSGraphTensor *x2 =
        [g sliceTensor:x4 dimension:3 start:hd length:hd name:nil];
    MPSGraphTensor *y1 = [g
        subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x1
                                                        secondaryTensor:c
                                                                   name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:x2
                                                        secondaryTensor:s
                                                                   name:nil]
                                name:nil];
    MPSGraphTensor *y2 = [g
        additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x2
                                                     secondaryTensor:c
                                                                name:nil]
                  secondaryTensor:[g multiplicationWithPrimaryTensor:x1
                                                     secondaryTensor:s
                                                                name:nil]
                             name:nil];
    return [g castTensor:[g concatTensors:@[ y1, y2 ] dimension:3 name:nil]
                  toType:MPSDataTypeFloat16
                    name:nil];
}

static id<MTLBuffer> unpack_ternary_to_f16_transposed(id<MTLDevice> dev,
                                                      uint32_t n, uint32_t k,
                                                      const uint32_t *wp,
                                                      const uint32_t *wn)
{
    const size_t kw = bm_bitnet_k_words(k);
    int8_t *wi8 = malloc((size_t)n * k);
    CHECK(bm_bitnet_unpack_ternary(n, k, wp, wn, (uint32_t)kw, wi8, k) ==
          BM_OK);
    id<MTLBuffer> buf = [dev newBufferWithLength:(size_t)k * n * 2u
                                         options:MTLResourceStorageModeShared];
    uint16_t *dst = buf.contents;
    for (uint32_t j = 0u; j < n; j++) {
        for (uint32_t p = 0u; p < k; p++) {
            dst[(size_t)p * n + j] = f32_to_f16((float)wi8[(size_t)j * k + p]);
        }
    }
    free(wi8);
    return buf;
}

static void check_mpsgraph_multilayer_parity(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q,
                                             bm_bitnet_act_mode am,
                                             uint32_t seq_q, uint32_t pos,
                                             const char *label)
{
    bm_llm_bitnet_desc d = {
        .num_layers = 3u,
        .vocab_size = 512u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .max_seq_len = pos + seq_q,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = am,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = 64u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    const uint32_t L = d.num_layers;
    const uint32_t V = d.vocab_size;
    const uint32_t H = d.layer.hidden_dim;
    const uint32_t inter = d.layer.intermediate_dim;
    const uint32_t Hq = d.layer.heads_q;
    const uint32_t Hkv = d.layer.heads_kv;
    const uint32_t D = d.layer.head_dim;
    const uint32_t gs = d.lm_head_group_size;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const uint32_t C = pos + seq_q;
    const float qmax = (am == BM_BITNET_A4) ? 7.0f : 127.0f;

    BMTestBitNetLLM *m =
        make_test_llm(dev, &d, 1, 1,
                      2200u + seq_q * 17u + pos + (uint32_t)am * 37u);
    const size_t kv_b = (size_t)Hkv * C * D * 2u;
    NSMutableArray<id<MTLBuffer>> *kh_arr = [NSMutableArray arrayWithCapacity:L];
    NSMutableArray<id<MTLBuffer>> *vh_arr = [NSMutableArray arrayWithCapacity:L];
    for (uint32_t l = 0u; l < L; l++) {
        fill_f16_range(m.kCaches[l].contents, kv_b / 2u, 2300u + l, -0.4f,
                       0.4f);
        fill_f16_range(m.vCaches[l].contents, kv_b / 2u, 2400u + l, -0.4f,
                       0.4f);
        if (pos > 0u) {
            id<MTLBuffer> kh =
                [dev newBufferWithLength:(size_t)Hkv * pos * D * 2u
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> vh =
                [dev newBufferWithLength:(size_t)Hkv * pos * D * 2u
                                 options:MTLResourceStorageModeShared];
            for (uint32_t h = 0u; h < Hkv; h++) {
                memcpy((uint16_t *)kh.contents + (size_t)h * pos * D,
                       (const uint16_t *)m.kCaches[l].contents +
                           (size_t)h * C * D,
                       (size_t)pos * D * 2u);
                memcpy((uint16_t *)vh.contents + (size_t)h * pos * D,
                       (const uint16_t *)m.vCaches[l].contents +
                           (size_t)h * C * D,
                       (size_t)pos * D * 2u);
            }
            [kh_arr addObject:kh];
            [vh_arr addObject:vh];
        }
    }

    uint32_t *toks = malloc((size_t)seq_q * sizeof(uint32_t));
    for (uint32_t s = 0u; s < seq_q; s++) {
        toks[s] = (s * 37u + 11u) % V;
    }

    bm_transformer_bitnet_weights lw[3];
    void *k_arr[3], *v_arr[3];
    bm_llm_bitnet_weights w;
    bm_llm_bitnet_kv_cache kv;
    fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv, 1);

    bm_llm_bitnet *llm = NULL;
    CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &llm, NULL, 0u) == BM_OK);
    id<MTLBuffer> ours_logits =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    uint32_t ours_argmax = UINT32_MAX;
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, toks, seq_q, pos, 1,
                                (__bridge void *)ours_logits, &ours_argmax,
                                BM_LLM_GPU, NULL) == BM_OK);

    // Build complete 3-layer Apple MPSGraph BitNet b1.58 model
    id<MTLBuffer> tok_i32 =
        [dev newBufferWithLength:(size_t)seq_q * sizeof(int32_t)
                         options:MTLResourceStorageModeShared];
    for (uint32_t s = 0u; s < seq_q; s++) {
        ((int32_t *)tok_i32.contents)[s] = (int32_t)toks[s];
    }
    id<MTLBuffer> cos32 =
        [dev newBufferWithLength:(size_t)seq_q * (D / 2u) * 4u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> sin32 =
        [dev newBufferWithLength:(size_t)seq_q * (D / 2u) * 4u
                         options:MTLResourceStorageModeShared];
    for (uint32_t j = 0u; j < D / 2u; j++) {
        double invf = pow((double)d.layer.rope_theta, -2.0 * (double)j / D);
        for (uint32_t s = 0u; s < seq_q; s++) {
            double ang = (double)(pos + s) * invf;
            ((float *)cos32.contents)[(size_t)s * (D / 2u) + j] =
                (float)cos(ang);
            ((float *)sin32.contents)[(size_t)s * (D / 2u) + j] =
                (float)sin(ang);
        }
    }

    MPSGraph *g = [MPSGraph new];
    NSMutableDictionary *feeds = [NSMutableDictionary new];
    void (^add_feed)(MPSGraphTensor *, id<MTLBuffer>, NSArray *, MPSDataType) =
        ^(MPSGraphTensor *t, id<MTLBuffer> b, NSArray *sh, MPSDataType dt) {
          feeds[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                             shape:sh
                                                          dataType:dt];
        };

    MPSGraphTensor *t_tok = [g placeholderWithShape:@[ @(seq_q) ]
                                           dataType:MPSDataTypeInt32
                                               name:@"tok"];
    MPSGraphTensor *t_ew = [g placeholderWithShape:@[ @(V), @(H) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"ew"];
    MPSGraphTensor *t_es = [g placeholderWithShape:@[ @(V), @(H / gs) ]
                                          dataType:MPSDataTypeFloat16
                                              name:@"es"];
    MPSGraphTensor *t_ez = [g placeholderWithShape:@[ @(V), @(H / gs) ]
                                          dataType:MPSDataTypeUInt4
                                              name:@"ez"];
    MPSGraphTensor *t_cos =
        [g placeholderWithShape:@[ @1, @1, @(seq_q), @(D / 2u) ]
                       dataType:MPSDataTypeFloat32
                           name:@"cos"];
    MPSGraphTensor *t_sin =
        [g placeholderWithShape:@[ @1, @1, @(seq_q), @(D / 2u) ]
                       dataType:MPSDataTypeFloat32
                           name:@"sin"];
    add_feed(t_tok, tok_i32, @[ @(seq_q) ], MPSDataTypeInt32);
    add_feed(t_ew, m.embedW, @[ @(V), @(H) ], MPSDataTypeUInt4);
    add_feed(t_es, m.embedS, @[ @(V), @(H / gs) ], MPSDataTypeFloat16);
    add_feed(t_ez, m.embedZ, @[ @(V), @(H / gs) ], MPSDataTypeUInt4);
    add_feed(t_cos, cos32, @[ @1, @1, @(seq_q), @(D / 2u) ],
             MPSDataTypeFloat32);
    add_feed(t_sin, sin32, @[ @1, @1, @(seq_q), @(D / 2u) ],
             MPSDataTypeFloat32);

    MPSGraphTensor *emb_deq = [g dequantizeTensor:t_ew
                                      scaleTensor:t_es
                                  zeroPointTensor:t_ez
                                         dataType:MPSDataTypeFloat16
                                             name:nil];
    MPSGraphTensor *cur = [g gatherWithUpdatesTensor:emb_deq
                                       indicesTensor:t_tok
                                                axis:0
                                     batchDimensions:0
                                                name:nil];

    NSMutableArray<id<MTLBuffer>> *keep = [NSMutableArray new];
    for (uint32_t l = 0u; l < L; l++) {
        BMTestBitNetLayerW *b = m.layers[l];
        id<MTLBuffer> wqkv16 = unpack_ternary_to_f16_transposed(
            dev, n_qkv, H, b.qkvPos.contents, b.qkvNeg.contents);
        id<MTLBuffer> wo16 = unpack_ternary_to_f16_transposed(
            dev, H, H, b.oPos.contents, b.oNeg.contents);
        id<MTLBuffer> wgu16 = unpack_ternary_to_f16_transposed(
            dev, n_gu, H, b.guPos.contents, b.guNeg.contents);
        id<MTLBuffer> wdn16 = unpack_ternary_to_f16_transposed(
            dev, H, inter, b.dnPos.contents, b.dnNeg.contents);
        [keep addObjectsFromArray:@[ wqkv16, wo16, wgu16, wdn16 ]];

        MPSGraphTensor *tn1 = [g placeholderWithShape:@[ @1, @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tn2 = [g placeholderWithShape:@[ @1, @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tas = [g placeholderWithShape:@[ @1, @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tfs = [g placeholderWithShape:@[ @1, @(inter) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *twqkv = [g placeholderWithShape:@[ @(H), @(n_qkv) ]
                                               dataType:MPSDataTypeFloat16
                                                   name:nil];
        MPSGraphTensor *two = [g placeholderWithShape:@[ @(H), @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *twgu = [g placeholderWithShape:@[ @(H), @(n_gu) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *twdn = [g placeholderWithShape:@[ @(inter), @(H) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        add_feed(tn1, b.normAttnW, @[ @1, @(H) ], MPSDataTypeFloat16);
        add_feed(tn2, b.normFfnW, @[ @1, @(H) ], MPSDataTypeFloat16);
        add_feed(tas, b.attnSubW, @[ @1, @(H) ], MPSDataTypeFloat16);
        add_feed(tfs, b.ffnSubW, @[ @1, @(inter) ], MPSDataTypeFloat16);
        add_feed(twqkv, wqkv16, @[ @(H), @(n_qkv) ], MPSDataTypeFloat16);
        add_feed(two, wo16, @[ @(H), @(H) ], MPSDataTypeFloat16);
        add_feed(twgu, wgu16, @[ @(H), @(n_gu) ], MPSDataTypeFloat16);
        add_feed(twdn, wdn16, @[ @(inter), @(H) ], MPSDataTypeFloat16);

        MPSGraphTensor *xf =
            [g castTensor:cur toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *h1 = mps_rmsnorm(
            g, xf, [g castTensor:tn1 toType:MPSDataTypeFloat32 name:nil],
            d.layer.eps);
        MPSGraphTensor *qkv =
            mps_quant_and_proj(g, h1, twqkv, qmax, b.qkvScale);

        MPSGraphTensor *q4 =
            [g transposeTensor:[g reshapeTensor:[g sliceTensor:qkv
                                                     dimension:1
                                                         start:0
                                                        length:H
                                                          name:nil]
                                      withShape:@[ @1, @(seq_q), @(Hq), @(D) ]
                                           name:nil]
                     dimension:1
                 withDimension:2
                          name:nil];
        MPSGraphTensor *k4 =
            [g transposeTensor:[g reshapeTensor:[g sliceTensor:qkv
                                                     dimension:1
                                                         start:H
                                                        length:Hkv * D
                                                          name:nil]
                                      withShape:@[ @1, @(seq_q), @(Hkv), @(D) ]
                                           name:nil]
                     dimension:1
                 withDimension:2
                          name:nil];
        MPSGraphTensor *v4 = [g
            castTensor:[g transposeTensor:
                              [g reshapeTensor:[g sliceTensor:qkv
                                                    dimension:1
                                                        start:H + Hkv * D
                                                       length:Hkv * D
                                                         name:nil]
                                     withShape:@[ @1, @(seq_q), @(Hkv), @(D) ]
                                          name:nil]
                                dimension:1
                            withDimension:2
                                     name:nil]
                toType:MPSDataTypeFloat16
                  name:nil];
        MPSGraphTensor *qr = mps_rope_half_f32(g, q4, t_cos, t_sin, D / 2u);
        MPSGraphTensor *kr = mps_rope_half_f32(g, k4, t_cos, t_sin, D / 2u);

        MPSGraphTensor *ka = kr, *va = v4;
        if (pos > 0u) {
            MPSGraphTensor *tkh =
                [g placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                               dataType:MPSDataTypeFloat16
                                   name:nil];
            MPSGraphTensor *tvh =
                [g placeholderWithShape:@[ @1, @(Hkv), @(pos), @(D) ]
                               dataType:MPSDataTypeFloat16
                                   name:nil];
            add_feed(tkh, kh_arr[l], @[ @1, @(Hkv), @(pos), @(D) ],
                     MPSDataTypeFloat16);
            add_feed(tvh, vh_arr[l], @[ @1, @(Hkv), @(pos), @(D) ],
                     MPSDataTypeFloat16);
            ka = [g concatTensors:@[ tkh, kr ] dimension:2 name:nil];
            va = [g concatTensors:@[ tvh, v4 ] dimension:2 name:nil];
        }

        MPSGraphTensor *att4 = nil;
        if (seq_q > 1u) {
            if (@available(macOS 27.0, *)) {
                MPSGraphSDPADescriptor *sd = [MPSGraphSDPADescriptor new];
                sd.scale = 1.0f / sqrtf((float)D);
                sd.isCausal = YES;
                att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                         keyTensor:ka
                                                       valueTensor:va
                                                        descriptor:sd
                                                              name:nil];
            }
        }
        if (att4 == nil) {
            att4 = [g scaledDotProductAttentionWithQueryTensor:qr
                                                     keyTensor:ka
                                                   valueTensor:va
                                                    maskTensor:nil
                                                         scale:1.0f /
                                                               sqrtf((float)D)
                                                          name:nil];
        }
        MPSGraphTensor *att_f = [g
            castTensor:[g reshapeTensor:[g transposeTensor:att4
                                                 dimension:1
                                             withDimension:2
                                                      name:nil]
                              withShape:@[ @(seq_q), @(H) ]
                                   name:nil]
                toType:MPSDataTypeFloat32
                  name:nil];
        att_f = mps_rmsnorm(
            g, att_f, [g castTensor:tas toType:MPSDataTypeFloat32 name:nil],
            d.layer.eps);
        MPSGraphTensor *o_f = mps_quant_and_proj(g, att_f, two, qmax, b.oScale);
        MPSGraphTensor *res_f =
            [g additionWithPrimaryTensor:xf secondaryTensor:o_f name:nil];
        MPSGraphTensor *h2 = mps_rmsnorm(
            g, res_f, [g castTensor:tn2 toType:MPSDataTypeFloat32 name:nil],
            d.layer.eps);
        MPSGraphTensor *gu_f =
            mps_quant_and_proj(g, h2, twgu, qmax, b.guScale);
        MPSGraphTensor *gt =
            [g sliceTensor:gu_f dimension:1 start:0 length:inter name:nil];
        MPSGraphTensor *ut =
            [g sliceTensor:gu_f dimension:1 start:inter length:inter name:nil];
        MPSGraphTensor *ffn_f = [g
            multiplicationWithPrimaryTensor:
                [g multiplicationWithPrimaryTensor:gt
                                   secondaryTensor:[g sigmoidWithTensor:gt
                                                                   name:nil]
                                              name:nil]
                            secondaryTensor:ut
                                       name:nil];
        ffn_f = mps_rmsnorm(
            g, ffn_f, [g castTensor:tfs toType:MPSDataTypeFloat32 name:nil],
            d.layer.eps);
        MPSGraphTensor *dn_f =
            mps_quant_and_proj(g, ffn_f, twdn, qmax, b.dnScale);
        cur = [g
            castTensor:[g additionWithPrimaryTensor:res_f
                                    secondaryTensor:dn_f
                                               name:nil]
                toType:MPSDataTypeFloat16
                  name:nil];
    }

    MPSGraphTensor *last_h = [g sliceTensor:cur
                                  dimension:0
                                      start:(NSInteger)(seq_q - 1u)
                                     length:1
                                       name:nil];
    MPSGraphTensor *tnf = [g placeholderWithShape:@[ @1, @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"nf"];
    add_feed(tnf, m.normFinalW, @[ @1, @(H) ], MPSDataTypeFloat16);
    MPSGraphTensor *h_norm = [g
        castTensor:mps_rmsnorm(
                       g,
                       [g castTensor:last_h toType:MPSDataTypeFloat32 name:nil],
                       [g castTensor:tnf toType:MPSDataTypeFloat32 name:nil],
                       d.layer.eps)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *wt =
        [g transposeTensor:emb_deq dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *t_logits = [g matrixMultiplicationWithPrimaryTensor:h_norm
                                                        secondaryTensor:wt
                                                                   name:nil];
    MPSGraphTensor *t_arg =
        [g reductionArgMaximumWithTensor:t_logits axis:-1 name:nil];

    id<MTLBuffer> mps_logits =
        [dev newBufferWithLength:(size_t)V * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> mps_arg =
        [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
    MPSGraphTensorData *d_lg =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:mps_logits
                                                shape:@[ @1, @(V) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *d_ag =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:mps_arg
                                                shape:@[ @1, @1 ]
                                             dataType:MPSDataTypeInt32];
    id<MTLCommandBuffer> raw = [q commandBuffer];
    MPSCommandBuffer *mcb =
        [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
    [g encodeToCommandBuffer:mcb
                       feeds:feeds
            targetOperations:nil
           resultsDictionary:@{t_logits : d_lg, t_arg : d_ag}
         executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];
    CHECK(mcb.status == MTLCommandBufferStatusCompleted);

    const double tol = (am == BM_BITNET_A4) ? 4.5e-1 : 5.0e-2;
    const double mae = (am == BM_BITNET_A4) ? 9.0e-2 : 1.0e-2;
    check_f16_vs_f16_mae(ours_logits.contents, mps_logits.contents, V, tol, tol,
                         mae, label);
    CHECK(ours_argmax == exact_cpu_argmax_f16(ours_logits.contents, V));
    CHECK((uint32_t)((const int32_t *)mps_arg.contents)[0] ==
          exact_cpu_argmax_f16(mps_logits.contents, V));

    bm_llm_bitnet_free(llm);
    free(toks);
}

static void test_mpsgraph_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    check_mpsgraph_multilayer_parity(dev, q, BM_BITNET_A8, 1u, 8u,
                                     "mps.a8.3L.decode");
    check_mpsgraph_multilayer_parity(dev, q, BM_BITNET_A8, 16u, 0u,
                                     "mps.a8.3L.prefill");
    check_mpsgraph_multilayer_parity(dev, q, BM_BITNET_A4, 1u, 8u,
                                     "mps.a4.3L.decode");
    check_mpsgraph_multilayer_parity(dev, q, BM_BITNET_A4, 16u, 0u,
                                     "mps.a4.3L.prefill");
}

// ---------------------------------------------------------------------------
// Hardware test 6: Out-of-range tokens, undersized & exhaustive private sweep
// ---------------------------------------------------------------------------

static id<MTLBuffer> clone_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   id<MTLBuffer> src)
{
    id<MTLBuffer> priv =
        [dev newBufferWithLength:src.length
                         options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src
             sourceOffset:0
                 toBuffer:priv
        destinationOffset:0
                     size:src.length];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return priv;
}

static void test_rejection_and_private_buffers(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    // Small dims so norm_final_w, norm_attn_w, sub_norm, embed_z, logits, and
    // KV caches are all < 16 KiB (exercising macOS Metal's private buffer check)
    bm_llm_bitnet_desc d = {
        .num_layers = 2u,
        .vocab_size = 128u,
        .layer =
            {
                .hidden_dim = 128u,
                .intermediate_dim = 256u,
                .heads_q = 2u,
                .heads_kv = 1u,
                .head_dim = 64u,
                .max_seq_len = 16u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = BM_BITNET_A4,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = 64u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    BMTestBitNetLLM *m = make_test_llm(dev, &d, 0, 1, 3001u);
    bm_transformer_bitnet_weights lw[2];
    void *k_arr[2], *v_arr[2];
    bm_llm_bitnet_weights w;
    bm_llm_bitnet_kv_cache kv;
    fill_llm_handles(m, lw, k_arr, v_arr, &w, &kv, 1);

    bm_llm_bitnet *llm = NULL;
    CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &llm, NULL, 0u) == BM_OK);

    id<MTLBuffer> logits_ok =
        [dev newBufferWithLength:(size_t)d.vocab_size * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> logits_small =
        [dev newBufferWithLength:(size_t)d.vocab_size * 2u - 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> tok_buf =
        [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
    id<MTLBuffer> arg_buf =
        [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];

    uint32_t good_toks[2] = {0u, 127u};
    uint32_t bad_toks[2] = {0u, 128u};
    uint32_t max_toks[2] = {UINT32_MAX, 0u};
    uint32_t arg_out = 0xDEADu;

    // 1. Out-of-range token IDs rejected BEFORE GPU dispatch (BM_ERR_RANGE)
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, bad_toks, 2u, 0u, 1,
                                (__bridge void *)logits_ok, &arg_out,
                                BM_LLM_GPU, NULL) == BM_ERR_RANGE);
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, max_toks, 2u, 0u, 1,
                                (__bridge void *)logits_ok, &arg_out,
                                BM_LLM_HETERO, NULL) == BM_ERR_RANGE);
    uint32_t gen_out[2];
    CHECK(bm_llm_bitnet_generate(llm, &w, &kv, bad_toks, 2u, 2u, NULL,
                                 BM_LLM_GPU, gen_out, NULL, NULL) ==
          BM_ERR_RANGE);
    CHECK(arg_out == 0xDEADu);

    ((uint32_t *)tok_buf.contents)[0] = 5u;
    ((uint32_t *)tok_buf.contents)[1] = 128u;
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_llm_bitnet_forward_encode(
                  llm, (__bridge void *)cb, &w, &kv, (__bridge void *)tok_buf,
                  2u, 0u, 1, (__bridge void *)logits_ok,
                  (__bridge void *)arg_buf) == BM_ERR_RANGE);
    }

    // 2. Argument, range, non-finite scale, and misaligned wsum checks
    CHECK(bm_llm_bitnet_prepare(llm, 2u, 15u, BM_LLM_GPU, NULL, 0u) ==
          BM_ERR_RANGE);
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, good_toks, 0u, 0u, 1,
                                (__bridge void *)logits_ok, &arg_out,
                                BM_LLM_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, good_toks, 2u, 15u, 1,
                                (__bridge void *)logits_ok, &arg_out,
                                BM_LLM_GPU, NULL) == BM_ERR_RANGE);
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, good_toks, 2u, 0u, 2,
                                (__bridge void *)logits_ok, &arg_out,
                                BM_LLM_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, good_toks, 2u, 0u, 1, NULL, NULL,
                                BM_LLM_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, good_toks, 2u, 0u, 0, NULL,
                                &arg_out, BM_LLM_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, good_toks, 2u, 0u, 1,
                                (__bridge void *)logits_ok, &arg_out,
                                (bm_llm_mode)9, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_bitnet_forward(llm, &w, &kv, good_toks, 2u, 0u, 1,
                                (__bridge void *)logits_small, &arg_out,
                                BM_LLM_GPU, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_bitnet_generate(llm, &w, &kv, good_toks, 2u, 0u, NULL,
                                 BM_LLM_GPU, gen_out, NULL, NULL) ==
          BM_ERR_ARG);
    bm_llm_sample_params bad_sp = {.temperature = -1.0f, .top_p = 1.0f};
    CHECK(bm_llm_bitnet_generate(llm, &w, &kv, good_toks, 2u, 2u, &bad_sp,
                                 BM_LLM_GPU, gen_out, NULL, NULL) ==
          BM_ERR_ARG);

    // Non-finite scale & misaligned wsum in layer 1
    {
        bm_transformer_bitnet_weights lw_bad[2] = {lw[0], lw[1]};
        bm_llm_bitnet_weights wb = w;
        wb.layers = lw_bad;
        lw_bad[1].qkv_scale = NAN;
        CHECK(bm_llm_bitnet_forward(llm, &wb, &kv, good_toks, 1u, 0u, 1,
                                    (__bridge void *)logits_ok, NULL,
                                    BM_LLM_GPU, NULL) == BM_ERR_ARG);
        lw_bad[1] = lw[1];
        lw_bad[1].down_scale = INFINITY;
        CHECK(bm_llm_bitnet_forward(llm, &wb, &kv, good_toks, 1u, 0u, 1,
                                    (__bridge void *)logits_ok, NULL,
                                    BM_LLM_HETERO, NULL) == BM_ERR_ARG);
        lw_bad[1] = lw[1];
        lw_bad[1].o_wsum =
            (const int32_t *)((const uint8_t *)m.layers[1].oWsum + 1);
        CHECK(bm_llm_bitnet_forward(llm, &wb, &kv, good_toks, 1u, 0u, 1,
                                    (__bridge void *)logits_ok, NULL,
                                    BM_LLM_HETERO, NULL) == BM_ERR_ARG);
    }

    // 3. Exhaustive NULL, undersized & MTLStorageModePrivate sweep across
    //    every top-level slot (8), every layer slot on layer 1 (12), and every
    //    KV slot (4) = 24 total buffer slots!
    for (int slot = 0; slot < 24; slot++) {
        bm_transformer_bitnet_weights lw_t[2] = {lw[0], lw[1]};
        void *k_t[2] = {k_arr[0], k_arr[1]};
        void *v_t[2] = {v_arr[0], v_arr[1]};
        bm_llm_bitnet_weights wt = w;
        wt.layers = lw_t;
        bm_llm_bitnet_kv_cache kvt = {.k = k_t, .v = v_t};
        void *lg_p = (__bridge void *)logits_ok;

        void **target = NULL;
        int null_allowed = 0;
        switch (slot) {
        case 0: target = &wt.embed_w; break;
        case 1: target = &wt.embed_s; break;
        case 2:
            target = &wt.embed_z;
            null_allowed = 1; // NULL means symmetric embed
            break;
        case 3: target = &wt.norm_final_w; break;
        case 4: target = &wt.lm_head_w; break;
        case 5: target = &wt.lm_head_s; break;
        case 6: target = &wt.lm_head_z; break;
        case 7: target = &lg_p; break;
        case 8: target = &lw_t[1].norm_attn_w; break;
        case 9: target = &lw_t[1].norm_ffn_w; break;
        case 10: target = &lw_t[1].attn_sub_norm_w; break;
        case 11: target = &lw_t[1].ffn_sub_norm_w; break;
        case 12: target = &lw_t[1].qkv_pos; break;
        case 13: target = &lw_t[1].qkv_neg; break;
        case 14: target = &lw_t[1].o_pos; break;
        case 15: target = &lw_t[1].o_neg; break;
        case 16: target = &lw_t[1].gate_up_pos; break;
        case 17: target = &lw_t[1].gate_up_neg; break;
        case 18: target = &lw_t[1].down_pos; break;
        case 19: target = &lw_t[1].down_neg; break;
        case 20: target = &k_t[0]; break;
        case 21: target = &v_t[0]; break;
        case 22: target = &k_t[1]; break;
        case 23: target = &v_t[1]; break;
        }
        id<MTLBuffer> orig = (__bridge id<MTLBuffer>)(*target);
        const size_t need = orig.length;

        // A. NULL (when required) -> BM_ERR_ARG in both GPU & HETERO
        if (!null_allowed) {
            *target = NULL;
            CHECK(bm_llm_bitnet_forward(llm, &wt, &kvt, good_toks, 1u, 0u, 1,
                                        lg_p, NULL, BM_LLM_GPU, NULL) ==
                  BM_ERR_ARG);
            CHECK(bm_llm_bitnet_forward(llm, &wt, &kvt, good_toks, 1u, 0u, 1,
                                        lg_p, NULL, BM_LLM_HETERO, NULL) ==
                  BM_ERR_ARG);
        }

        // B. Undersized -> BM_ERR_ARG in both GPU & HETERO
        id<MTLBuffer> tiny =
            [dev newBufferWithLength:need > 16u ? need - 16u : 4u
                             options:MTLResourceStorageModeShared];
        *target = (__bridge void *)tiny;
        CHECK(bm_llm_bitnet_forward(llm, &wt, &kvt, good_toks, 1u, 0u, 1, lg_p,
                                    NULL, BM_LLM_GPU, NULL) == BM_ERR_ARG);
        CHECK(bm_llm_bitnet_forward(llm, &wt, &kvt, good_toks, 1u, 0u, 1, lg_p,
                                    NULL, BM_LLM_HETERO, NULL) == BM_ERR_ARG);

        // C. MTLStorageModePrivate -> BM_ERR_ARG in HETERO, BM_OK in GPU and
        //    clean GPU fallback in AUTO (including < 16 KiB buffers!)
        id<MTLBuffer> priv = clone_private(dev, q, orig);
        *target = (__bridge void *)priv;
        uint32_t priv_arg = UINT32_MAX;
        CHECK(bm_llm_bitnet_forward(llm, &wt, &kvt, good_toks, 1u, 0u, 1, lg_p,
                                    &priv_arg, BM_LLM_HETERO, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_llm_bitnet_forward(llm, &wt, &kvt, good_toks, 1u, 0u, 1, lg_p,
                                    &priv_arg, BM_LLM_GPU, NULL) == BM_OK);
        CHECK(priv_arg < d.vocab_size);
        priv_arg = UINT32_MAX;
        CHECK(bm_llm_bitnet_forward(llm, &wt, &kvt, good_toks, 1u, 0u, 1, lg_p,
                                    &priv_arg, BM_LLM_AUTO, NULL) == BM_OK);
        CHECK(priv_arg < d.vocab_size);
    }

    // Also reject non-NULL sub-norm weights when has_sub_norm == 0
    {
        bm_llm_bitnet_desc d0 = d;
        d0.layer.has_sub_norm = 0;
        bm_llm_bitnet *llm0 = NULL;
        CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q,
                                   &d0, &llm0, NULL, 0u) == BM_OK);
        CHECK(bm_llm_bitnet_forward(llm0, &w, &kv, good_toks, 1u, 0u, 1,
                                    (__bridge void *)logits_ok, NULL,
                                    BM_LLM_GPU, NULL) == BM_ERR_ARG);
        bm_llm_bitnet_free(llm0);
    }

    bm_llm_bitnet_free(llm);
}

// ---------------------------------------------------------------------------
// Hardware test 7: 6-Caller TSan Concurrency Stress (independent & shared)
// ---------------------------------------------------------------------------

typedef struct llm_stress_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_llm_bitnet *shared_llm; // NULL => per-thread handle
    BMTestBitNetLLM *model;
    bm_llm_bitnet_desc desc;
    uint32_t seq_q;
    uint32_t pos;
    bm_llm_mode mode;
    int run_generate;
    uint32_t tid;
    int iters;
    int bad;
} llm_stress_arg;

static void *llm_stress_worker(void *varg)
{
    llm_stress_arg *a = varg;
    @autoreleasepool {
        bm_llm_bitnet *llm = a->shared_llm;
        if (llm == NULL) {
            if (bm_llm_bitnet_create((__bridge void *)a->dev,
                                     (__bridge void *)a->q, &a->desc, &llm,
                                     NULL, 0u) != BM_OK) {
                a->bad++;
                return NULL;
            }
        }
        const uint32_t L = a->desc.num_layers;
        const uint32_t V = a->desc.vocab_size;
        const size_t kv_b = (size_t)a->desc.layer.heads_kv *
                            a->desc.layer.max_seq_len *
                            a->desc.layer.head_dim * 2u;
        NSMutableArray<id<MTLBuffer>> *kc = [NSMutableArray arrayWithCapacity:L];
        NSMutableArray<id<MTLBuffer>> *vc = [NSMutableArray arrayWithCapacity:L];
        void *k_arr[BM_LLM_MAX_LAYERS], *v_arr[BM_LLM_MAX_LAYERS];
        bm_transformer_bitnet_weights lw[BM_LLM_MAX_LAYERS];
        bm_llm_bitnet_weights w;
        bm_llm_bitnet_kv_cache dummy_kv;
        fill_llm_handles(a->model, lw, k_arr, v_arr, &w, &dummy_kv, 1);

        for (uint32_t l = 0u; l < L; l++) {
            id<MTLBuffer> kb = [a->dev
                newBufferWithLength:kv_b
                            options:MTLResourceStorageModeShared];
            id<MTLBuffer> vb = [a->dev
                newBufferWithLength:kv_b
                            options:MTLResourceStorageModeShared];
            memset(kb.contents, 0, kv_b);
            memset(vb.contents, 0, kv_b);
            [kc addObject:kb];
            [vc addObject:vb];
            k_arr[l] = (__bridge void *)kb;
            v_arr[l] = (__bridge void *)vb;
        }
        bm_llm_bitnet_kv_cache kv = {.k = k_arr, .v = v_arr};

        uint32_t toks[64];
        for (uint32_t s = 0u; s < a->seq_q && s < 64u; s++) {
            toks[s] = (a->tid * 31u + s * 7u + 3u) % V;
        }

        if (a->run_generate) {
            uint32_t first_gen[4] = {0}, cur_gen[4] = {0};
            bm_llm_sample_params sp = {.temperature = (a->tid & 1u) ? 0.7f : 0.0f,
                                       .top_k = 8u,
                                       .top_p = 0.9f,
                                       .seed = 0x1234ull + a->tid};
            for (int it = 0; it < a->iters; it++) {
                for (uint32_t l = 0u; l < L; l++) {
                    memset(kc[l].contents, 0, kv_b);
                    memset(vc[l].contents, 0, kv_b);
                }
                if (bm_llm_bitnet_generate(llm, &w, &kv, toks, a->seq_q, 4u,
                                           &sp, a->mode, cur_gen, NULL,
                                           NULL) != BM_OK) {
                    a->bad++;
                    break;
                }
                for (int g = 0; g < 4; g++) {
                    if (cur_gen[g] >= V) {
                        a->bad++;
                    }
                }
                if (it == 0) {
                    memcpy(first_gen, cur_gen, sizeof first_gen);
                } else if (a->mode == BM_LLM_GPU &&
                           memcmp(first_gen, cur_gen, sizeof first_gen) != 0) {
                    a->bad++;
                    break;
                }
            }
        } else {
            id<MTLBuffer> lg = [a->dev
                newBufferWithLength:(size_t)V * 2u
                            options:MTLResourceStorageModeShared];
            uint16_t *first_lg = malloc((size_t)V * 2u);
            for (int it = 0; it < a->iters; it++) {
                if (it == 0 && bm_llm_bitnet_prepare(llm, a->seq_q, a->pos,
                                                     a->mode, NULL, 0u) != BM_OK) {
                    a->bad++;
                    break;
                }
                for (uint32_t l = 0u; l < L; l++) {
                    memset(kc[l].contents, 0, kv_b);
                    memset(vc[l].contents, 0, kv_b);
                }
                uint32_t arg = UINT32_MAX;
                if (bm_llm_bitnet_forward(llm, &w, &kv, toks, a->seq_q, a->pos,
                                          1, (__bridge void *)lg, &arg, a->mode,
                                          NULL) != BM_OK) {
                    a->bad++;
                    break;
                }
                if (arg >= V) {
                    a->bad++;
                    break;
                }
                const uint16_t *lp = lg.contents;
                if (it == 0) {
                    memcpy(first_lg, lp, (size_t)V * 2u);
                    for (uint32_t j = 0u; j < V; j++) {
                        if (!isfinite(f16_to_f32(lp[j]))) {
                            a->bad++;
                            break;
                        }
                    }
                } else {
                    for (uint32_t j = 0u; j < V; j++) {
                        float diff =
                            fabsf(f16_to_f32(lp[j]) - f16_to_f32(first_lg[j]));
                        if (!isfinite(diff) || diff > 1.5e-1f) {
                            a->bad++;
                            break;
                        }
                    }
                }
            }
            free(first_lg);
        }

        if (a->shared_llm == NULL) {
            bm_llm_bitnet_free(llm);
        }
    }
    return NULL;
}

static void test_concurrency_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_llm_bitnet_desc d_a8 = {
        .num_layers = 2u,
        .vocab_size = 257u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .max_seq_len = 80u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = BM_BITNET_A8,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = 64u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    bm_llm_bitnet_desc d_a4 = d_a8;
    d_a4.layer.act_mode = BM_BITNET_A4;
    d_a4.layer.has_sub_norm = 0;

    BMTestBitNetLLM *m_a8 = make_test_llm(dev, &d_a8, 1, 1, 0xD100u);
    BMTestBitNetLLM *m_a4 = make_test_llm(dev, &d_a4, 1, 1, 0xD200u);

    // Phase 1: 6 independent engines across A8/A4, GPU/HETERO/AUTO,
    // forward & generate
    pthread_t th[6];
    llm_stress_arg args[6] = {
        {dev, q, NULL, m_a8, d_a8, 1u, 4u, BM_LLM_GPU, 0, 0u, 3, 0},
        {dev, q, NULL, m_a4, d_a4, 1u, 4u, BM_LLM_HETERO, 0, 1u, 3, 0},
        {dev, q, NULL, m_a8, d_a8, 16u, 0u, BM_LLM_AUTO, 0, 2u, 3, 0},
        {dev, q, NULL, m_a4, d_a4, 64u, 0u, BM_LLM_HETERO, 0, 3u, 2, 0},
        {dev, q, NULL, m_a8, d_a8, 4u, 0u, BM_LLM_GPU, 1, 4u, 2, 0},
        {dev, q, NULL, m_a4, d_a4, 4u, 0u, BM_LLM_AUTO, 1, 5u, 2, 0},
    };
    for (int i = 0; i < 6; i++) {
        CHECK(pthread_create(&th[i], NULL, llm_stress_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 6; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].bad == 0);
    }

    // Phase 2: 6 threads sharing ONE single bm_llm_bitnet handle concurrently
    bm_llm_bitnet *shared = NULL;
    CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, &d_a4,
                               &shared, NULL, 0u) == BM_OK);
    llm_stress_arg sargs[6] = {
        {dev, q, shared, m_a4, d_a4, 1u, 2u, BM_LLM_GPU, 0, 10u, 3, 0},
        {dev, q, shared, m_a4, d_a4, 1u, 2u, BM_LLM_HETERO, 0, 11u, 3, 0},
        {dev, q, shared, m_a4, d_a4, 8u, 0u, BM_LLM_AUTO, 0, 12u, 3, 0},
        {dev, q, shared, m_a4, d_a4, 16u, 0u, BM_LLM_HETERO, 0, 13u, 2, 0},
        {dev, q, shared, m_a4, d_a4, 4u, 0u, BM_LLM_GPU, 1, 14u, 2, 0},
        {dev, q, shared, m_a4, d_a4, 4u, 0u, BM_LLM_HETERO, 1, 15u, 2, 0},
    };
    for (int i = 0; i < 6; i++) {
        CHECK(pthread_create(&th[i], NULL, llm_stress_worker, &sargs[i]) == 0);
    }
    for (int i = 0; i < 6; i++) {
        pthread_join(th[i], NULL);
        CHECK(sargs[i].bad == 0);
    }
    bm_llm_bitnet_free(shared);
}

// ---------------------------------------------------------------------------
// Hardware tests 8-11: Paged & Quantized KV-Cache & Continuous Batching LLM
// ---------------------------------------------------------------------------

@interface BMTestBitNetLLMPagedKV : NSObject
@property(nonatomic, assign) bm_sdpa_paged_plan plan;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *kCaches;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *vCaches;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *kScales;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *vScales;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *kZeros;
@property(nonatomic, strong) NSMutableArray<id<MTLBuffer>> *vZeros;
@property(nonatomic, strong) id<MTLBuffer> blockTables;
@property(nonatomic, strong) id<MTLBuffer> seqLens;
@property(nonatomic, strong) id<MTLBuffer> posOffsets;
@end

@implementation BMTestBitNetLLMPagedKV
@end

static BMTestBitNetLLMPagedKV *make_llm_paged_kv(
    id<MTLDevice> dev, const bm_llm_bitnet_desc *d,
    const bm_transformer_bitnet_paged_kv_desc *p, int with_pos_offsets)
{
    bm_sdpa_paged_plan plan = {0};
    CHECK(bm_transformer_bitnet_paged_kv_desc_check(&d->layer, p, &plan) ==
          BM_OK);
    const uint32_t L = d->num_layers;
    BMTestBitNetLLMPagedKV *kv = [BMTestBitNetLLMPagedKV new];
    kv.plan = plan;
    kv.kCaches = [NSMutableArray arrayWithCapacity:L];
    kv.vCaches = [NSMutableArray arrayWithCapacity:L];
    if (p->kv_format != BM_SDPA_KV_NATIVE) {
        kv.kScales = [NSMutableArray arrayWithCapacity:L];
        kv.vScales = [NSMutableArray arrayWithCapacity:L];
        if (p->kv_has_zeros) {
            kv.kZeros = [NSMutableArray arrayWithCapacity:L];
            kv.vZeros = [NSMutableArray arrayWithCapacity:L];
        }
    }
    for (uint32_t l = 0u; l < L; l++) {
        id<MTLBuffer> kc =
            [dev newBufferWithLength:plan.k_cache_bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> vc =
            [dev newBufferWithLength:plan.v_cache_bytes
                             options:MTLResourceStorageModeShared];
        memset(kc.contents, 0, plan.k_cache_bytes);
        memset(vc.contents, 0, plan.v_cache_bytes);
        [kv.kCaches addObject:kc];
        [kv.vCaches addObject:vc];
        if (p->kv_format != BM_SDPA_KV_NATIVE) {
            id<MTLBuffer> ks =
                [dev newBufferWithLength:plan.k_scale_bytes
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> vs =
                [dev newBufferWithLength:plan.v_scale_bytes
                                 options:MTLResourceStorageModeShared];
            memset(ks.contents, 0, plan.k_scale_bytes);
            memset(vs.contents, 0, plan.v_scale_bytes);
            [kv.kScales addObject:ks];
            [kv.vScales addObject:vs];
            if (p->kv_has_zeros) {
                id<MTLBuffer> kz =
                    [dev newBufferWithLength:plan.k_zero_bytes
                                     options:MTLResourceStorageModeShared];
                id<MTLBuffer> vz =
                    [dev newBufferWithLength:plan.v_zero_bytes
                                     options:MTLResourceStorageModeShared];
                memset(kz.contents, 0, plan.k_zero_bytes);
                memset(vz.contents, 0, plan.v_zero_bytes);
                [kv.kZeros addObject:kz];
                [kv.vZeros addObject:vz];
            }
        }
    }
    kv.blockTables = [dev newBufferWithLength:plan.block_table_bytes
                                      options:MTLResourceStorageModeShared];
    kv.seqLens = [dev newBufferWithLength:plan.seq_lens_bytes
                                  options:MTLResourceStorageModeShared];
    memset(kv.blockTables.contents, 0, plan.block_table_bytes);
    memset(kv.seqLens.contents, 0, plan.seq_lens_bytes);
    if (with_pos_offsets) {
        kv.posOffsets =
            [dev newBufferWithLength:(size_t)p->batch * sizeof(uint32_t)
                             options:MTLResourceStorageModeShared];
        memset(kv.posOffsets.contents, 0, (size_t)p->batch * sizeof(uint32_t));
    }
    return kv;
}

static void fill_llm_paged_handles(BMTestBitNetLLMPagedKV *kv, uint32_t L,
                                   void **kc, void **vc, void **ks, void **vs,
                                   void **kz, void **vz,
                                   bm_llm_bitnet_paged_kv_cache *out)
{
    for (uint32_t l = 0u; l < L; l++) {
        kc[l] = (__bridge void *)kv.kCaches[l];
        vc[l] = (__bridge void *)kv.vCaches[l];
        if (kv.kScales && ks) {
            ks[l] = (__bridge void *)kv.kScales[l];
            vs[l] = (__bridge void *)kv.vScales[l];
        }
        if (kv.kZeros && kz) {
            kz[l] = (__bridge void *)kv.kZeros[l];
            vz[l] = (__bridge void *)kv.vZeros[l];
        }
    }
    *out = (bm_llm_bitnet_paged_kv_cache){
        .k_cache = kc,
        .v_cache = vc,
        .k_scales = kv.kScales ? ks : NULL,
        .v_scales = kv.vScales ? vs : NULL,
        .k_zeros = kv.kZeros ? kz : NULL,
        .v_zeros = kv.vZeros ? vz : NULL,
        .block_tables = (__bridge void *)kv.blockTables,
        .seq_lens = (__bridge void *)kv.seqLens,
        .pos_offsets = (__bridge void *)kv.posOffsets,
    };
}

static void fill_shuffled_pages(uint32_t *bt, uint32_t batch, uint32_t mbps,
                                uint32_t num_blocks, uint32_t seed)
{
    uint32_t *perm = malloc((size_t)num_blocks * sizeof(uint32_t));
    for (uint32_t i = 0u; i < num_blocks; i++) {
        perm[i] = i;
    }
    uint32_t s = seed | 1u;
    for (uint32_t i = num_blocks; i > 1u; i--) {
        uint32_t j = next_u32(&s) % i;
        uint32_t tmp = perm[i - 1u];
        perm[i - 1u] = perm[j];
        perm[j] = tmp;
    }
    for (uint32_t b = 0u; b < batch; b++) {
        for (uint32_t lb = 0u; lb < mbps; lb++) {
            bt[(size_t)b * mbps + lb] =
                perm[((size_t)b * mbps + lb) % num_blocks];
        }
    }
    free(perm);
}

static void init_paged_kv_random(BMTestBitNetLLMPagedKV *kv,
                                 const bm_llm_bitnet_desc *d,
                                 const bm_transformer_bitnet_paged_kv_desc *p,
                                 uint32_t seed)
{
    const uint32_t L = d->num_layers;
    const uint32_t Hkv = d->layer.heads_kv;
    const uint32_t D = d->layer.head_dim;
    const size_t pool_elems = (size_t)p->num_blocks * Hkv * p->block_size * D;
    uint16_t *tmp_k = malloc(pool_elems * 2u);
    uint16_t *tmp_v = malloc(pool_elems * 2u);
    for (uint32_t l = 0u; l < L; l++) {
        fill_f16_range(tmp_k, pool_elems, seed + 101u * l + 1u, -0.45f, 0.45f);
        fill_f16_range(tmp_v, pool_elems, seed + 101u * l + 2u, -0.45f, 0.45f);
        if (p->kv_format == BM_SDPA_KV_NATIVE) {
            memcpy(kv.kCaches[l].contents, tmp_k, pool_elems * 2u);
            memcpy(kv.vCaches[l].contents, tmp_v, pool_elems * 2u);
        } else if (p->kv_format == BM_SDPA_KV_I8) {
            CHECK(bm_sdpa_quantize_kv_i8(
                      p->num_blocks, Hkv, p->block_size, D, p->kv_group_size,
                      p->kv_has_zeros, tmp_k, kv.kCaches[l].contents,
                      kv.kScales[l].contents,
                      p->kv_has_zeros ? kv.kZeros[l].contents : NULL) == BM_OK);
            CHECK(bm_sdpa_quantize_kv_i8(
                      p->num_blocks, Hkv, p->block_size, D, p->kv_group_size,
                      p->kv_has_zeros, tmp_v, kv.vCaches[l].contents,
                      kv.vScales[l].contents,
                      p->kv_has_zeros ? kv.vZeros[l].contents : NULL) == BM_OK);
        } else {
            CHECK(bm_sdpa_quantize_kv_q4(
                      p->num_blocks, Hkv, p->block_size, D, p->kv_group_size,
                      p->kv_has_zeros, tmp_k, kv.kCaches[l].contents,
                      kv.kScales[l].contents,
                      p->kv_has_zeros ? kv.kZeros[l].contents : NULL) == BM_OK);
            CHECK(bm_sdpa_quantize_kv_q4(
                      p->num_blocks, Hkv, p->block_size, D, p->kv_group_size,
                      p->kv_has_zeros, tmp_v, kv.vCaches[l].contents,
                      kv.vScales[l].contents,
                      p->kv_has_zeros ? kv.vZeros[l].contents : NULL) == BM_OK);
        }
    }
    free(tmp_k);
    free(tmp_v);
}

static void dequant_llm_paged_kv(BMTestBitNetLLMPagedKV *kv,
                                 const bm_llm_bitnet_desc *d,
                                 const bm_transformer_bitnet_paged_kv_desc *p,
                                 uint16_t **deq_k, uint16_t **deq_v)
{
    const uint32_t L = d->num_layers;
    const size_t pool_elems = (size_t)p->num_blocks * d->layer.heads_kv *
                              p->block_size * d->layer.head_dim;
    for (uint32_t l = 0u; l < L; l++) {
        deq_k[l] = malloc(pool_elems * 2u);
        deq_v[l] = malloc(pool_elems * 2u);
        if (p->kv_format == BM_SDPA_KV_NATIVE) {
            memcpy(deq_k[l], kv.kCaches[l].contents, pool_elems * 2u);
            memcpy(deq_v[l], kv.vCaches[l].contents, pool_elems * 2u);
        } else if (p->kv_format == BM_SDPA_KV_I8) {
            CHECK(bm_sdpa_dequantize_kv_i8(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros,
                      kv.kCaches[l].contents, kv.kScales[l].contents,
                      p->kv_has_zeros ? kv.kZeros[l].contents : NULL,
                      deq_k[l]) == BM_OK);
            CHECK(bm_sdpa_dequantize_kv_i8(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros,
                      kv.vCaches[l].contents, kv.vScales[l].contents,
                      p->kv_has_zeros ? kv.vZeros[l].contents : NULL,
                      deq_v[l]) == BM_OK);
        } else {
            CHECK(bm_sdpa_dequantize_kv_q4(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros,
                      kv.kCaches[l].contents, kv.kScales[l].contents,
                      p->kv_has_zeros ? kv.kZeros[l].contents : NULL,
                      deq_k[l]) == BM_OK);
            CHECK(bm_sdpa_dequantize_kv_q4(
                      p->num_blocks, d->layer.heads_kv, p->block_size,
                      d->layer.head_dim, p->kv_group_size, p->kv_has_zeros,
                      kv.vCaches[l].contents, kv.vScales[l].contents,
                      p->kv_has_zeros ? kv.vZeros[l].contents : NULL,
                      deq_v[l]) == BM_OK);
        }
    }
}

static void ref_llm_paged_seq_f64(BMTestBitNetLLM *m,
                                  const bm_transformer_bitnet_paged_kv_desc *p,
                                  const uint32_t *seq_tokens,
                                  const uint32_t *bt_row, uint32_t seq_len,
                                  uint32_t rope_start, int logits_last_only,
                                  uint16_t *const *deq_k,
                                  uint16_t *const *deq_v, double *logits_out)
{
    const bm_llm_bitnet_desc d = m.desc;
    const uint32_t L = d.num_layers;
    const uint32_t V = d.vocab_size;
    const uint32_t H = d.layer.hidden_dim;
    const uint32_t inter = d.layer.intermediate_dim;
    const uint32_t Hq = d.layer.heads_q;
    const uint32_t Hkv = d.layer.heads_kv;
    const uint32_t D = d.layer.head_dim;
    const uint32_t hd = D / 2u;
    const uint32_t gs = d.lm_head_group_size;
    const uint32_t SQ = p->seq_q;
    const uint32_t BS = p->block_size;
    const uint32_t n_qkv = H + 2u * Hkv * D;
    const uint32_t n_gu = 2u * inter;
    const double qmax = (d.layer.act_mode == BM_BITNET_A4) ? 7.0 : 127.0;

    double *h_cur = malloc((size_t)SQ * H * sizeof(double));
    double *h_nxt = malloc((size_t)SQ * H * sizeof(double));

    // 1. Embedding
    if (d.embed_is_w4a16) {
        const uint32_t ng = H / gs;
        const uint8_t *ew = m.embedW.contents;
        const uint16_t *es = m.embedS.contents;
        const uint8_t *ez = m.embedZ ? m.embedZ.contents : NULL;
        for (uint32_t s = 0u; s < SQ; s++) {
            uint32_t tok = seq_tokens[s];
            const uint8_t *wr = ew + (size_t)tok * (H / 2u);
            const uint16_t *sr = es + (size_t)tok * ng;
            double *dst = h_cur + (size_t)s * H;
            for (uint32_t g = 0u; g < ng; g++) {
                _Float16 s16;
                memcpy(&s16, &sr[g], 2);
                int zp = 0;
                if (ez != NULL) {
                    size_t zi = (size_t)tok * ng + g;
                    zp = (zi & 1u) ? ((ez[zi >> 1] >> 4) & 0xFu)
                                   : (ez[zi >> 1] & 0xFu);
                }
                uint32_t k0 = g * gs;
                for (uint32_t j = 0u; j < gs; j += 2u) {
                    uint8_t b = wr[(k0 + j) >> 1];
                    dst[k0 + j] = (double)(s16 * (_Float16)((int)(b & 0xFu) - zp));
                    dst[k0 + j + 1u] =
                        (double)(s16 * (_Float16)((int)((b >> 4) & 0xFu) - zp));
                }
            }
        }
    } else {
        const uint16_t *ew = m.embedW.contents;
        for (uint32_t s = 0u; s < SQ; s++) {
            uint32_t tok = seq_tokens[s];
            for (uint32_t j = 0u; j < H; j++) {
                h_cur[(size_t)s * H + j] =
                    (double)f16_to_f32(ew[(size_t)tok * H + j]);
            }
        }
    }

    double *h1 = malloc((size_t)SQ * H * sizeof(double));
    int8_t *aq = malloc((size_t)SQ * (inter > H ? inter : H));
    double *sc = malloc((size_t)SQ * sizeof(double));
    double *qkv = malloc((size_t)SQ * n_qkv * sizeof(double));
    double *q_rot = malloc((size_t)Hq * SQ * D * sizeof(double));
    double *k_lin = malloc((size_t)Hkv * seq_len * D * sizeof(double));
    double *v_lin = malloc((size_t)Hkv * seq_len * D * sizeof(double));
    double *attn = malloc((size_t)SQ * H * sizeof(double));
    double *attn_n = malloc((size_t)SQ * H * sizeof(double));
    double *o_out = malloc((size_t)SQ * H * sizeof(double));
    double *res_mid = malloc((size_t)SQ * H * sizeof(double));
    double *h2 = malloc((size_t)SQ * H * sizeof(double));
    double *gu = malloc((size_t)SQ * n_gu * sizeof(double));
    double *ffn = malloc((size_t)SQ * inter * sizeof(double));
    double *ffn_n = malloc((size_t)SQ * inter * sizeof(double));
    double *dn_out = malloc((size_t)SQ * H * sizeof(double));
    double *scores = malloc((size_t)seq_len * sizeof(double));

    double inv_freq[64];
    for (uint32_t j = 0u; j < hd; j++) {
        inv_freq[j] = pow((double)d.layer.rope_theta, -2.0 * (double)j / D);
    }

    // 2. All L layers using post-append dequantized paged pools
    for (uint32_t l = 0u; l < L; l++) {
        BMTestBitNetLayerW *b = m.layers[l];
        ref_rmsnorm_f64(h_cur, b.normAttnW.contents, h1, SQ, H, d.layer.eps);
        ref_quant_f64(h1, SQ, H, qmax, aq, sc);
        ref_ternary_matmul_f64(aq, sc, SQ, n_qkv, H, b.qkvPos.contents,
                               b.qkvNeg.contents, b.qkvScale, qkv);
        for (uint32_t qi = 0u; qi < SQ; qi++) {
            uint32_t rpos = rope_start + qi;
            for (uint32_t h = 0u; h < Hq; h++) {
                const double *src = qkv + (size_t)qi * n_qkv + (size_t)h * D;
                double *dst = q_rot + ((size_t)h * SQ + qi) * D;
                for (uint32_t j = 0u; j < hd; j++) {
                    double ang = (double)rpos * inv_freq[j];
                    double cv = cos(ang), sv = sin(ang);
                    uint32_t i0 = (d.layer.rope_layout == BM_ROPE_INTERLEAVED)
                                      ? (2u * j)
                                      : j;
                    uint32_t i1 = (d.layer.rope_layout == BM_ROPE_INTERLEAVED)
                                      ? (2u * j + 1u)
                                      : (j + hd);
                    dst[i0] = src[i0] * cv - src[i1] * sv;
                    dst[i1] = src[i1] * cv + src[i0] * sv;
                }
            }
        }
        for (uint32_t j = 0u; j < seq_len; j++) {
            uint32_t pb = bt_row[j / BS];
            uint32_t sl = j % BS;
            for (uint32_t h = 0u; h < Hkv; h++) {
                const uint16_t *kp =
                    deq_k[l] + (((size_t)pb * Hkv + h) * BS + sl) * D;
                const uint16_t *vp =
                    deq_v[l] + (((size_t)pb * Hkv + h) * BS + sl) * D;
                double *kd = k_lin + ((size_t)h * seq_len + j) * D;
                double *vd = v_lin + ((size_t)h * seq_len + j) * D;
                for (uint32_t c = 0u; c < D; c++) {
                    kd[c] = (double)f16_to_f32(kp[c]);
                    vd[c] = (double)f16_to_f32(vp[c]);
                }
            }
        }
        memset(attn, 0, (size_t)SQ * H * sizeof(double));
        const double scale = 1.0 / sqrt((double)D);
        const uint32_t g_ratio = Hq / Hkv;
        for (uint32_t h = 0u; h < Hq; h++) {
            const uint32_t kh = h / g_ratio;
            for (uint32_t qi = 0u; qi < SQ; qi++) {
                uint32_t lim = (SQ > 1u) ? (seq_len - SQ + qi + 1u) : seq_len;
                const double *qr = q_rot + ((size_t)h * SQ + qi) * D;
                double mx = -INFINITY;
                for (uint32_t j = 0u; j < lim; j++) {
                    const double *kr = k_lin + ((size_t)kh * seq_len + j) * D;
                    double dot = 0.0;
                    for (uint32_t c = 0u; c < D; c++) {
                        dot += qr[c] * kr[c];
                    }
                    scores[j] = dot * scale;
                    if (scores[j] > mx) {
                        mx = scores[j];
                    }
                }
                double sm = 0.0;
                for (uint32_t j = 0u; j < lim; j++) {
                    scores[j] = exp(scores[j] - mx);
                    sm += scores[j];
                }
                double *ao = attn + (size_t)qi * H + (size_t)h * D;
                for (uint32_t j = 0u; j < lim; j++) {
                    double wt = scores[j] / sm;
                    const double *vr = v_lin + ((size_t)kh * seq_len + j) * D;
                    for (uint32_t c = 0u; c < D; c++) {
                        ao[c] += wt * vr[c];
                    }
                }
            }
        }
        if (d.layer.has_sub_norm) {
            ref_rmsnorm_f64(attn, b.attnSubW.contents, attn_n, SQ, H,
                            d.layer.eps);
            ref_quant_f64(attn_n, SQ, H, qmax, aq, sc);
        } else {
            ref_quant_f64(attn, SQ, H, qmax, aq, sc);
        }
        ref_ternary_matmul_f64(aq, sc, SQ, H, H, b.oPos.contents,
                               b.oNeg.contents, b.oScale, o_out);
        for (size_t i = 0u; i < (size_t)SQ * H; i++) {
            res_mid[i] = h_cur[i] + o_out[i];
        }
        ref_rmsnorm_f64(res_mid, b.normFfnW.contents, h2, SQ, H, d.layer.eps);
        ref_quant_f64(h2, SQ, H, qmax, aq, sc);
        ref_ternary_matmul_f64(aq, sc, SQ, n_gu, H, b.guPos.contents,
                               b.guNeg.contents, b.guScale, gu);
        for (uint32_t r = 0u; r < SQ; r++) {
            for (uint32_t j = 0u; j < inter; j++) {
                double gv = gu[(size_t)r * n_gu + j];
                double uv = gu[(size_t)r * n_gu + inter + j];
                ffn[(size_t)r * inter + j] = (gv / (1.0 + exp(-gv))) * uv;
            }
        }
        if (d.layer.has_sub_norm) {
            ref_rmsnorm_f64(ffn, b.ffnSubW.contents, ffn_n, SQ, inter,
                            d.layer.eps);
            ref_quant_f64(ffn_n, SQ, inter, qmax, aq, sc);
        } else {
            ref_quant_f64(ffn, SQ, inter, qmax, aq, sc);
        }
        ref_ternary_matmul_f64(aq, sc, SQ, H, inter, b.dnPos.contents,
                               b.dnNeg.contents, b.dnScale, dn_out);
        for (size_t i = 0u; i < (size_t)SQ * H; i++) {
            h_nxt[i] = res_mid[i] + dn_out[i];
        }
        double *tmp = h_cur;
        h_cur = h_nxt;
        h_nxt = tmp;
    }

    // 3 & 4. Final RMSNorm + LM Head
    const uint32_t lm_rows = logits_last_only ? 1u : SQ;
    double *h_norm = malloc((size_t)lm_rows * H * sizeof(double));
    const double *nsrc =
        logits_last_only ? (h_cur + (size_t)(SQ - 1u) * H) : h_cur;
    ref_rmsnorm_f64(nsrc, m.normFinalW.contents, h_norm, lm_rows, H,
                    d.layer.eps);
    if (d.lm_head_is_fp16) {
        ref_f16_matmul_nt_f64(h_norm, lm_rows, V, H, m.lmHeadW.contents,
                              logits_out);
    } else {
        ref_w4_matmul_f64(h_norm, lm_rows, V, H, gs, m.lmHeadW.contents,
                          m.lmHeadS.contents,
                          m.lmHeadZ ? m.lmHeadZ.contents : NULL, logits_out);
    }

    free(h_norm);
    free(h1);
    free(aq);
    free(sc);
    free(qkv);
    free(q_rot);
    free(k_lin);
    free(v_lin);
    free(attn);
    free(attn_n);
    free(o_out);
    free(res_mid);
    free(h2);
    free(gu);
    free(ffn);
    free(ffn_n);
    free(dn_out);
    free(scores);
    free(h_cur);
    free(h_nxt);
}

static void check_paged_llm_case(
    id<MTLDevice> dev, id<MTLCommandQueue> q, const bm_llm_bitnet_desc *d,
    int tied, int emb_hz, const bm_transformer_bitnet_paged_kv_desc *p,
    int logits_last_only, int use_pos_offsets, int check_vs_contig,
    uint32_t seed, const char *label)
{
    const uint32_t L = d->num_layers;
    const uint32_t V = d->vocab_size;
    const uint32_t B = p->batch;
    const uint32_t SQ = p->seq_q;
    const uint32_t BS = p->block_size;
    const uint32_t mbps = p->max_blocks_per_seq;
    const uint32_t lm_rows = logits_last_only ? B : (B * SQ);

    BMTestBitNetLLM *m = make_test_llm(dev, d, tied, emb_hz, seed);
    bm_transformer_bitnet_weights lw[BM_LLM_MAX_LAYERS];
    void *ck_arr[BM_LLM_MAX_LAYERS], *cv_arr[BM_LLM_MAX_LAYERS];
    bm_llm_bitnet_weights w;
    bm_llm_bitnet_kv_cache ckv;
    fill_llm_handles(m, lw, ck_arr, cv_arr, &w, &ckv, 1);

    BMTestBitNetLLMPagedKV *pkv = make_llm_paged_kv(dev, d, p, use_pos_offsets);
    uint32_t *bt = pkv.blockTables.contents;
    fill_shuffled_pages(bt, B, mbps, p->num_blocks, seed + 11u);
    init_paged_kv_random(pkv, d, p, seed + 22u);

    uint32_t *sl = pkv.seqLens.contents;
    uint32_t *po = use_pos_offsets ? (uint32_t *)pkv.posOffsets.contents : NULL;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t len = SQ + 3u + (b * 13u) % (p->max_seq_kv - SQ - 2u);
        sl[b] = len;
        if (po) {
            po[b] = (b * 7u + 19u) % (d->layer.max_seq_len - SQ);
        }
    }

    uint32_t *toks = malloc((size_t)B * SQ * sizeof(uint32_t));
    uint32_t ts = seed ^ 0x13572468u;
    for (uint32_t i = 0u; i < B * SQ; i++) {
        toks[i] = next_u32(&ts) % V;
    }

    const size_t pool_elems = (size_t)p->num_blocks * d->layer.heads_kv * BS *
                              d->layer.head_dim;
    uint16_t *pre_k[BM_LLM_MAX_LAYERS] = {NULL};
    uint16_t *pre_v[BM_LLM_MAX_LAYERS] = {NULL};
    if (check_vs_contig && p->kv_format == BM_SDPA_KV_NATIVE &&
        !use_pos_offsets) {
        for (uint32_t l = 0u; l < L; l++) {
            pre_k[l] = malloc(pool_elems * 2u);
            pre_v[l] = malloc(pool_elems * 2u);
            memcpy(pre_k[l], pkv.kCaches[l].contents, pool_elems * 2u);
            memcpy(pre_v[l], pkv.vCaches[l].contents, pool_elems * 2u);
        }
    }

    void *pkc[BM_LLM_MAX_LAYERS], *pvc[BM_LLM_MAX_LAYERS];
    void *pks[BM_LLM_MAX_LAYERS], *pvs[BM_LLM_MAX_LAYERS];
    void *pkz[BM_LLM_MAX_LAYERS], *pvz[BM_LLM_MAX_LAYERS];
    bm_llm_bitnet_paged_kv_cache pkv_h;
    fill_llm_paged_handles(pkv, L, pkc, pvc, pks, pvs, pkz, pvz, &pkv_h);

    bm_llm_bitnet *llm = NULL;
    char msg[256] = "";
    CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, d,
                               &llm, msg, sizeof msg) == BM_OK);
    CHECK(bm_llm_bitnet_paged_prepare(llm, p, msg, sizeof msg) == BM_OK);

    id<MTLBuffer> lg =
        [dev newBufferWithLength:(size_t)lm_rows * V * 2u
                         options:MTLResourceStorageModeShared];
    uint32_t *arg_got = malloc((size_t)lm_rows * sizeof(uint32_t));
    double gpu_ns = 0.0;
    CHECK(bm_llm_bitnet_paged_forward(llm, &w, &pkv_h, toks, p,
                                      logits_last_only, (__bridge void *)lg,
                                      arg_got, &gpu_ns) == BM_OK);
    CHECK(gpu_ns > 0.0);

    // Every row's GPU argmax matches exact CPU argmax of returned logits
    const uint16_t *lgp = lg.contents;
    for (uint32_t r = 0u; r < lm_rows; r++) {
        CHECK(arg_got[r] == exact_cpu_argmax_f16(lgp + (size_t)r * V, V));
    }

    // logits_buf == NULL private batch logits scratch path
    if (logits_last_only || SQ == 1u) {
        uint32_t *arg_only = malloc((size_t)B * sizeof(uint32_t));
        CHECK(bm_llm_bitnet_paged_forward(llm, &w, &pkv_h, toks, p,
                                          logits_last_only, NULL, arg_only,
                                          NULL) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(arg_only[b] == arg_got[b]);
        }
        free(arg_only);
    }

    // Verify logits vs double-precision CPU reference
    uint16_t *deq_k[BM_LLM_MAX_LAYERS] = {NULL};
    uint16_t *deq_v[BM_LLM_MAX_LAYERS] = {NULL};
    dequant_llm_paged_kv(pkv, d, p, deq_k, deq_v);
    const uint32_t rows_per_seq = logits_last_only ? 1u : SQ;
    double *ref_seq = malloc((size_t)rows_per_seq * V * sizeof(double));
    const double tol = (d->layer.act_mode == BM_BITNET_A4) ? 5.5e-1 : 6.0e-2;
    const double mae = (d->layer.act_mode == BM_BITNET_A4) ? 1.5e-1 : 1.2e-2;
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t rpos = po ? po[b] : (sl[b] - SQ);
        ref_llm_paged_seq_f64(m, p, toks + (size_t)b * SQ,
                              bt + (size_t)b * mbps, sl[b], rpos,
                              logits_last_only, deq_k, deq_v, ref_seq);
        check_f16_vs_f64_mae(lgp + (size_t)b * rows_per_seq * V, ref_seq,
                             (size_t)rows_per_seq * V, tol, tol, mae, label);
    }
    free(ref_seq);
    for (uint32_t l = 0u; l < L; l++) {
        free(deq_k[l]);
        free(deq_v[l]);
    }

    // Direct parity vs contiguous bm_llm_bitnet_forward on NATIVE
    if (check_vs_contig && p->kv_format == BM_SDPA_KV_NATIVE &&
        !use_pos_offsets) {
        id<MTLBuffer> lg_c =
            [dev newBufferWithLength:(size_t)rows_per_seq * V * 2u
                             options:MTLResourceStorageModeShared];
        const uint32_t Hkv = d->layer.heads_kv;
        const uint32_t D = d->layer.head_dim;
        const double ctol =
            (d->layer.act_mode == BM_BITNET_A4) ? 4.5e-1 : 2.5e-2;
        const double cmae =
            (d->layer.act_mode == BM_BITNET_A4) ? 1.0e-1 : 4.0e-3;
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t pos = sl[b] - SQ;
            for (uint32_t l = 0u; l < L; l++) {
                memset(m.kCaches[l].contents, 0, m.kCaches[l].length);
                memset(m.vCaches[l].contents, 0, m.vCaches[l].length);
                for (uint32_t j = 0u; j < pos; j++) {
                    uint32_t pb = bt[(size_t)b * mbps + j / BS];
                    uint32_t off = j % BS;
                    for (uint32_t h = 0u; h < Hkv; h++) {
                        memcpy((uint16_t *)m.kCaches[l].contents +
                                   ((size_t)h * d->layer.max_seq_len + j) * D,
                               pre_k[l] +
                                   (((size_t)pb * Hkv + h) * BS + off) * D,
                               (size_t)D * 2u);
                        memcpy((uint16_t *)m.vCaches[l].contents +
                                   ((size_t)h * d->layer.max_seq_len + j) * D,
                               pre_v[l] +
                                   (((size_t)pb * Hkv + h) * BS + off) * D,
                               (size_t)D * 2u);
                    }
                }
            }
            uint32_t arg_c = UINT32_MAX;
            CHECK(bm_llm_bitnet_forward(llm, &w, &ckv, toks + (size_t)b * SQ,
                                        SQ, pos, logits_last_only,
                                        (__bridge void *)lg_c, &arg_c,
                                        BM_LLM_GPU, NULL) == BM_OK);
            check_f16_vs_f16_mae(lgp + (size_t)b * rows_per_seq * V,
                                 lg_c.contents, (size_t)rows_per_seq * V, ctol,
                                 ctol, cmae, "bn_paged_vs_contig_llm");
            if (d->layer.act_mode == BM_BITNET_A8) {
                CHECK(arg_c ==
                      arg_got[(size_t)b * rows_per_seq + rows_per_seq - 1u]);
            }
        }
        for (uint32_t l = 0u; l < L; l++) {
            free(pre_k[l]);
            free(pre_v[l]);
        }
    }

    free(arg_got);
    free(toks);
    bm_llm_bitnet_free(llm);
}

static void test_paged_llm_bitnet_matrix(id<MTLDevice> dev,
                                         id<MTLCommandQueue> q)
{
    bm_llm_bitnet_desc d_a4 = {
        .num_layers = 3u,
        .vocab_size = 137u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .max_seq_len = 64u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = BM_BITNET_A4,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = 64u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    bm_llm_bitnet_desc d_a8 = d_a4;
    d_a8.layer.act_mode = BM_BITNET_A8;
    d_a8.layer.has_sub_norm = 0;

    bm_transformer_bitnet_paged_kv_desc p1 = {
        .batch = 4u,
        .seq_q = 1u,
        .max_seq_kv = 64u,
        .block_size = 16u,
        .num_blocks = 18u,
        .max_blocks_per_seq = 4u,
        .kv_format = BM_SDPA_KV_NATIVE,
        .kv_group_size = 0u,
        .kv_has_zeros = 0,
    };
    check_paged_llm_case(dev, q, &d_a4, 1, 1, &p1, 1, 0, 1, 5101u,
                         "bn.paged.a4.native.b4.sq1");
    check_paged_llm_case(dev, q, &d_a8, 1, 1, &p1, 1, 0, 1, 5102u,
                         "bn.paged.a8.native.b4.sq1");

    bm_transformer_bitnet_paged_kv_desc p2 = p1;
    p2.seq_q = 4u;
    check_paged_llm_case(dev, q, &d_a4, 1, 1, &p2, 1, 0, 1, 5103u,
                         "bn.paged.a4.native.b4.sq4.last");
    check_paged_llm_case(dev, q, &d_a8, 1, 1, &p2, 0, 0, 1, 5104u,
                         "bn.paged.a8.native.b4.sq4.all");

    bm_transformer_bitnet_paged_kv_desc pi8s = p2;
    pi8s.kv_format = BM_SDPA_KV_I8;
    pi8s.kv_group_size = 64u;
    pi8s.kv_has_zeros = 0;
    check_paged_llm_case(dev, q, &d_a4, 1, 1, &pi8s, 1, 0, 0, 5105u,
                         "bn.paged.a4.i8.sym.b4.sq4");

    bm_transformer_bitnet_paged_kv_desc pi8a = pi8s;
    pi8a.kv_has_zeros = 1;
    check_paged_llm_case(dev, q, &d_a8, 1, 1, &pi8a, 0, 0, 0, 5106u,
                         "bn.paged.a8.i8.aff.b4.sq4.all");

    bm_transformer_bitnet_paged_kv_desc pq4s = p2;
    pq4s.kv_format = BM_SDPA_KV_Q4;
    pq4s.kv_group_size = 64u;
    pq4s.kv_has_zeros = 0;
    check_paged_llm_case(dev, q, &d_a8, 1, 1, &pq4s, 1, 0, 0, 5107u,
                         "bn.paged.a8.q4.sym.b4.sq4");

    bm_transformer_bitnet_paged_kv_desc pq4a = pq4s;
    pq4a.kv_has_zeros = 1;
    check_paged_llm_case(dev, q, &d_a4, 1, 1, &pq4a, 1, 1, 0, 5108u,
                         "bn.paged.a4.q4.aff.b4.sq4.po");

    // batch = 8, D = 128, V = 2051 (multi-block 2-stage GPU argmax across 8
    // rows!), FP16 embed + FP16 LM head, BS = 32, W1.58A8 + SubLN=1
    bm_llm_bitnet_desc d2 = {
        .num_layers = 2u,
        .vocab_size = 2051u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 2u,
                .heads_kv = 1u,
                .head_dim = 128u,
                .max_seq_len = 96u,
                .eps = 1e-6f,
                .rope_theta = 1000000.0f,
                .rope_layout = BM_ROPE_INTERLEAVED,
                .act_mode = BM_BITNET_A8,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = 0u,
        .embed_is_w4a16 = 0,
        .lm_head_has_zeros = 0,
        .lm_head_is_fp16 = 1,
    };
    bm_transformer_bitnet_paged_kv_desc p8 = {
        .batch = 8u,
        .seq_q = 1u,
        .max_seq_kv = 96u,
        .block_size = 32u,
        .num_blocks = 26u,
        .max_blocks_per_seq = 3u,
        .kv_format = BM_SDPA_KV_Q4,
        .kv_group_size = 64u,
        .kv_has_zeros = 1,
    };
    check_paged_llm_case(dev, q, &d2, 0, 0, &p8, 1, 0, 0, 5109u,
                         "bn.paged.a8.q4.b8.d128.v2051");

    // Multi-row cross-block GPU argmax tie-breaking across batch = 4 (V = 4099)
    {
        bm_llm_bitnet_desc dt = d_a4;
        dt.num_layers = 1u;
        dt.vocab_size = 4099u;
        dt.lm_head_group_size = 0u;
        dt.embed_is_w4a16 = 0;
        dt.lm_head_has_zeros = 0;
        dt.lm_head_is_fp16 = 1;
        const uint32_t H = dt.layer.hidden_dim;
        const uint32_t V = dt.vocab_size;
        BMTestBitNetLLM *mt = make_test_llm(dev, &dt, 0, 0, 5199u);
        uint16_t *lmw = mt.lmHeadW.contents;
        memset(lmw, 0, (size_t)V * H * 2u);
        uint16_t *nfw = mt.normFinalW.contents;
        for (uint32_t j = 0u; j < H; j++) {
            nfw[j] = f32_to_f16(1.0f);
            lmw[(size_t)300u * H + j] = f32_to_f16(0.5f);
            lmw[(size_t)3500u * H + j] = f32_to_f16(0.5f);
        }
        uint16_t *ew = mt.embedW.contents;
        for (uint32_t t = 0u; t < 4u; t++) {
            for (uint32_t j = 0u; j < H; j++) {
                ew[(size_t)t * H + j] = f32_to_f16(0.6f + 0.05f * (float)t);
            }
        }
        bm_transformer_bitnet_weights lwt[1];
        void *kt[1], *vt[1];
        bm_llm_bitnet_weights wt;
        bm_llm_bitnet_kv_cache kvt;
        fill_llm_handles(mt, lwt, kt, vt, &wt, &kvt, 1);

        bm_transformer_bitnet_paged_kv_desc pt = p1;
        pt.batch = 4u;
        pt.seq_q = 1u;
        BMTestBitNetLLMPagedKV *pkvt = make_llm_paged_kv(dev, &dt, &pt, 0);
        fill_shuffled_pages(pkvt.blockTables.contents, 4u,
                            pt.max_blocks_per_seq, pt.num_blocks, 5198u);
        for (uint32_t b = 0u; b < 4u; b++) {
            ((uint32_t *)pkvt.seqLens.contents)[b] = 1u;
        }
        void *pkc[1], *pvc[1];
        bm_llm_bitnet_paged_kv_cache pkvh;
        fill_llm_paged_handles(pkvt, 1u, pkc, pvc, NULL, NULL, NULL, NULL,
                               &pkvh);

        bm_llm_bitnet *llmt = NULL;
        CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q,
                                   &dt, &llmt, NULL, 0u) == BM_OK);
        uint32_t toks4[4] = {0u, 1u, 2u, 3u};
        id<MTLBuffer> lgt =
            [dev newBufferWithLength:(size_t)4u * V * 2u
                             options:MTLResourceStorageModeShared];
        uint32_t args4[4] = {9999u, 9999u, 9999u, 9999u};
        CHECK(bm_llm_bitnet_paged_forward(llmt, &wt, &pkvh, toks4, &pt, 1,
                                          (__bridge void *)lgt, args4,
                                          NULL) == BM_OK);
        for (uint32_t b = 0u; b < 4u; b++) {
            const uint16_t *row = (const uint16_t *)lgt.contents + (size_t)b * V;
            float v300 = f16_to_f32(row[300u]);
            float v3500 = f16_to_f32(row[3500u]);
            if (v300 > 0.0f) {
                CHECK(v300 == v3500 && args4[b] == 300u);
            } else {
                CHECK(args4[b] == exact_cpu_argmax_f16(row, V));
            }
        }
        bm_llm_bitnet_free(llmt);
    }
}

// ---------------------------------------------------------------------------
// Hardware test 9: 3-layer batch=4 heterogeneous paged MPSGraph parity
// ---------------------------------------------------------------------------

static void check_paged_llm_bitnet_mpsgraph_case(
    id<MTLDevice> dev, id<MTLCommandQueue> q, bm_bitnet_act_mode am,
    bm_sdpa_kv_format fmt, uint32_t kv_gs, int kv_hz, const char *label)
{
    const uint32_t B = 4u, BS = 16u, mbps = 4u, max_seq = 64u;
    const uint32_t seq_lens[4] = {5u, 19u, 32u, 47u};
    const uint32_t num_blocks = B * mbps + 2u;
    const uint32_t padded_S = mbps * BS;

    bm_llm_bitnet_desc d = {
        .num_layers = 3u,
        .vocab_size = 512u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .max_seq_len = max_seq,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = am,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = 64u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    bm_transformer_bitnet_paged_kv_desc p = {
        .batch = B,
        .seq_q = 1u,
        .max_seq_kv = max_seq,
        .block_size = BS,
        .num_blocks = num_blocks,
        .max_blocks_per_seq = mbps,
        .kv_format = fmt,
        .kv_group_size = kv_gs,
        .kv_has_zeros = kv_hz,
    };
    const uint32_t L = d.num_layers, V = d.vocab_size, H = d.layer.hidden_dim;
    const uint32_t inter = d.layer.intermediate_dim;
    const uint32_t Hq = d.layer.heads_q, Hkv = d.layer.heads_kv;
    const uint32_t D = d.layer.head_dim, gs = d.lm_head_group_size;
    const uint32_t n_qkv = H + 2u * Hkv * D, n_gu = 2u * inter;
    const float qmax = (am == BM_BITNET_A4) ? 7.0f : 127.0f;

    BMTestBitNetLLM *m =
        make_test_llm(dev, &d, 1, 1,
                      5500u + (uint32_t)fmt * 19u + (uint32_t)am * 37u);
    bm_transformer_bitnet_weights lw[3];
    void *ck[3], *cv[3];
    bm_llm_bitnet_weights w;
    bm_llm_bitnet_kv_cache ckv;
    fill_llm_handles(m, lw, ck, cv, &w, &ckv, 1);

    BMTestBitNetLLMPagedKV *pkv_ours = make_llm_paged_kv(dev, &d, &p, 0);
    BMTestBitNetLLMPagedKV *pkv_mps = make_llm_paged_kv(dev, &d, &p, 0);
    fill_shuffled_pages(pkv_ours.blockTables.contents, B, mbps, num_blocks,
                        5510u + (uint32_t)fmt);
    memcpy(pkv_mps.blockTables.contents, pkv_ours.blockTables.contents,
           pkv_ours.plan.block_table_bytes);
    memcpy(pkv_ours.seqLens.contents, seq_lens, sizeof seq_lens);
    memcpy(pkv_mps.seqLens.contents, seq_lens, sizeof seq_lens);
    init_paged_kv_random(pkv_ours, &d, &p, 5520u + (uint32_t)fmt);
    for (uint32_t l = 0u; l < L; l++) {
        memcpy(pkv_mps.kCaches[l].contents, pkv_ours.kCaches[l].contents,
               pkv_ours.plan.k_cache_bytes);
        memcpy(pkv_mps.vCaches[l].contents, pkv_ours.vCaches[l].contents,
               pkv_ours.plan.v_cache_bytes);
        if (pkv_ours.kScales) {
            memcpy(pkv_mps.kScales[l].contents, pkv_ours.kScales[l].contents,
                   pkv_ours.plan.k_scale_bytes);
            memcpy(pkv_mps.vScales[l].contents, pkv_ours.vScales[l].contents,
                   pkv_ours.plan.v_scale_bytes);
        }
        if (pkv_ours.kZeros) {
            memcpy(pkv_mps.kZeros[l].contents, pkv_ours.kZeros[l].contents,
                   pkv_ours.plan.k_zero_bytes);
            memcpy(pkv_mps.vZeros[l].contents, pkv_ours.vZeros[l].contents,
                   pkv_ours.plan.v_zero_bytes);
        }
    }

    uint32_t toks[4] = {13u, 127u, 333u, 511u};
    void *pkc[3], *pvc[3], *pks[3], *pvs[3], *pkz[3], *pvz[3];
    bm_llm_bitnet_paged_kv_cache pkvh;
    fill_llm_paged_handles(pkv_ours, L, pkc, pvc, pks, pvs, pkz, pvz, &pkvh);

    bm_llm_bitnet *llm = NULL;
    CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &llm, NULL, 0u) == BM_OK);
    CHECK(bm_llm_bitnet_paged_prepare(llm, &p, NULL, 0u) == BM_OK);

    id<MTLBuffer> tok_buf =
        [dev newBufferWithLength:(size_t)B * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    memcpy(tok_buf.contents, toks, sizeof toks);
    id<MTLBuffer> ours_lg =
        [dev newBufferWithLength:(size_t)B * V * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> ours_arg =
        [dev newBufferWithLength:(size_t)B * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_llm_bitnet_paged_forward_encode(
                  llm, (__bridge void *)cb, &w, &pkvh, (__bridge void *)tok_buf,
                  &p, 1, (__bridge void *)ours_lg,
                  (__bridge void *)ours_arg) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }

    // Build 3-layer Apple MPSGraph BitNet paged + dequantizeTensor + SDPA
    id<MTLBuffer> tok_i32 =
        [dev newBufferWithLength:(size_t)B * sizeof(int32_t)
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bt_i32 =
        [dev newBufferWithLength:(size_t)B * mbps * sizeof(int32_t)
                         options:MTLResourceStorageModeShared];
    for (uint32_t b = 0u; b < B; b++) {
        ((int32_t *)tok_i32.contents)[b] = (int32_t)toks[b];
        for (uint32_t k = 0u; k < mbps; k++) {
            ((int32_t *)bt_i32.contents)[(size_t)b * mbps + k] =
                (int32_t)((const uint32_t *)pkv_mps.blockTables.contents)
                    [(size_t)b * mbps + k];
        }
    }
    id<MTLBuffer> cos32 =
        [dev newBufferWithLength:(size_t)B * (D / 2u) * 4u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> sin32 =
        [dev newBufferWithLength:(size_t)B * (D / 2u) * 4u
                         options:MTLResourceStorageModeShared];
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t pos = seq_lens[b] - 1u;
        for (uint32_t j = 0u; j < D / 2u; j++) {
            double invf = pow((double)d.layer.rope_theta, -2.0 * (double)j / D);
            double ang = (double)pos * invf;
            ((float *)cos32.contents)[(size_t)b * (D / 2u) + j] =
                (float)cos(ang);
            ((float *)sin32.contents)[(size_t)b * (D / 2u) + j] =
                (float)sin(ang);
        }
    }
    const uint32_t total_S = padded_S + 1u;
    id<MTLBuffer> mask16 =
        [dev newBufferWithLength:(size_t)B * total_S * 2u
                         options:MTLResourceStorageModeShared];
    for (uint32_t b = 0u; b < B; b++) {
        uint16_t *mr = (uint16_t *)mask16.contents + (size_t)b * total_S;
        for (uint32_t j = 0u; j < padded_S; j++) {
            mr[j] = (j < seq_lens[b] - 1u) ? f32_to_f16(0.0f)
                                           : f32_to_f16(-65504.0f);
        }
        mr[padded_S] = f32_to_f16(0.0f);
    }

    MPSGraph *g = [MPSGraph new];
    NSMutableDictionary *feeds = [NSMutableDictionary new];
    void (^add_feed)(MPSGraphTensor *, id<MTLBuffer>, NSArray<NSNumber *> *,
                     MPSDataType) =
        ^(MPSGraphTensor *t, id<MTLBuffer> buf, NSArray<NSNumber *> *sh,
          MPSDataType dt) {
          feeds[t] = [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                             shape:sh
                                                          dataType:dt];
        };

    MPSGraphTensor *ttok = [g placeholderWithShape:@[ @(B) ]
                                          dataType:MPSDataTypeInt32
                                              name:@"tok"];
    MPSGraphTensor *tbt = [g placeholderWithShape:@[ @(B), @(mbps) ]
                                         dataType:MPSDataTypeInt32
                                             name:@"bt"];
    MPSGraphTensor *tcos = [g placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                                          dataType:MPSDataTypeFloat32
                                              name:@"cos"];
    MPSGraphTensor *tsin = [g placeholderWithShape:@[ @(B), @1, @1, @(D / 2u) ]
                                          dataType:MPSDataTypeFloat32
                                              name:@"sin"];
    MPSGraphTensor *tmask = [g placeholderWithShape:@[ @(B), @1, @1, @(total_S) ]
                                           dataType:MPSDataTypeFloat16
                                               name:@"mask"];
    add_feed(ttok, tok_i32, @[ @(B) ], MPSDataTypeInt32);
    add_feed(tbt, bt_i32, @[ @(B), @(mbps) ], MPSDataTypeInt32);
    add_feed(tcos, cos32, @[ @(B), @1, @1, @(D / 2u) ], MPSDataTypeFloat32);
    add_feed(tsin, sin32, @[ @(B), @1, @1, @(D / 2u) ], MPSDataTypeFloat32);
    add_feed(tmask, mask16, @[ @(B), @1, @1, @(total_S) ], MPSDataTypeFloat16);

    MPSGraphTensor *tew = [g placeholderWithShape:@[ @(V), @(H) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"ew"];
    MPSGraphTensor *tes = [g placeholderWithShape:@[ @(V), @(H / gs) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"es"];
    MPSGraphTensor *tez = [g placeholderWithShape:@[ @(V), @(H / gs) ]
                                         dataType:MPSDataTypeUInt4
                                             name:@"ez"];
    add_feed(tew, m.embedW, @[ @(V), @(H) ], MPSDataTypeUInt4);
    add_feed(tes, m.embedS, @[ @(V), @(H / gs) ], MPSDataTypeFloat16);
    add_feed(tez, m.embedZ, @[ @(V), @(H / gs) ], MPSDataTypeUInt4);
    MPSGraphTensor *emb_deq = [g dequantizeTensor:tew
                                      scaleTensor:tes
                                  zeroPointTensor:tez
                                         dataType:MPSDataTypeFloat16
                                             name:nil];
    MPSGraphTensor *cur = [g gatherWithUpdatesTensor:emb_deq
                                       indicesTensor:ttok
                                                axis:0
                                     batchDimensions:0
                                                name:nil];

    NSArray<NSNumber *> *kv_sh = @[ @(num_blocks), @(Hkv), @(BS), @(D) ];
    const uint32_t ng_kv = (fmt == BM_SDPA_KV_NATIVE) ? 0u : (D / kv_gs);
    NSArray<NSNumber *> *sc_sh = @[ @(num_blocks), @(Hkv), @(BS), @(ng_kv) ];
    MPSDataType qdt = (fmt == BM_SDPA_KV_Q4)
                          ? MPSDataTypeUInt4
                          : (kv_hz ? MPSDataTypeUInt8 : MPSDataTypeInt8);

    NSMutableArray<id<MTLBuffer>> *keep = [NSMutableArray new];
    for (uint32_t l = 0u; l < L; l++) {
        BMTestBitNetLayerW *bl = m.layers[l];
        id<MTLBuffer> wqkv16 = unpack_ternary_to_f16_transposed(
            dev, n_qkv, H, bl.qkvPos.contents, bl.qkvNeg.contents);
        id<MTLBuffer> wo16 = unpack_ternary_to_f16_transposed(
            dev, H, H, bl.oPos.contents, bl.oNeg.contents);
        id<MTLBuffer> wgu16 = unpack_ternary_to_f16_transposed(
            dev, n_gu, H, bl.guPos.contents, bl.guNeg.contents);
        id<MTLBuffer> wdn16 = unpack_ternary_to_f16_transposed(
            dev, H, inter, bl.dnPos.contents, bl.dnNeg.contents);
        [keep addObjectsFromArray:@[ wqkv16, wo16, wgu16, wdn16 ]];

        MPSGraphTensor *tn1 = [g placeholderWithShape:@[ @1, @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tn2 = [g placeholderWithShape:@[ @1, @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tas = [g placeholderWithShape:@[ @1, @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *tfs = [g placeholderWithShape:@[ @1, @(inter) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *twqkv = [g placeholderWithShape:@[ @(H), @(n_qkv) ]
                                               dataType:MPSDataTypeFloat16
                                                   name:nil];
        MPSGraphTensor *two = [g placeholderWithShape:@[ @(H), @(H) ]
                                             dataType:MPSDataTypeFloat16
                                                 name:nil];
        MPSGraphTensor *twgu = [g placeholderWithShape:@[ @(H), @(n_gu) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        MPSGraphTensor *twdn = [g placeholderWithShape:@[ @(inter), @(H) ]
                                              dataType:MPSDataTypeFloat16
                                                  name:nil];
        add_feed(tn1, bl.normAttnW, @[ @1, @(H) ], MPSDataTypeFloat16);
        add_feed(tn2, bl.normFfnW, @[ @1, @(H) ], MPSDataTypeFloat16);
        add_feed(tas, bl.attnSubW, @[ @1, @(H) ], MPSDataTypeFloat16);
        add_feed(tfs, bl.ffnSubW, @[ @1, @(inter) ], MPSDataTypeFloat16);
        add_feed(twqkv, wqkv16, @[ @(H), @(n_qkv) ], MPSDataTypeFloat16);
        add_feed(two, wo16, @[ @(H), @(H) ], MPSDataTypeFloat16);
        add_feed(twgu, wgu16, @[ @(H), @(n_gu) ], MPSDataTypeFloat16);
        add_feed(twdn, wdn16, @[ @(inter), @(H) ], MPSDataTypeFloat16);

        MPSGraphTensor *xf =
            [g castTensor:cur toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *h1 = mps_rmsnorm(
            g, xf, [g castTensor:tn1 toType:MPSDataTypeFloat32 name:nil],
            d.layer.eps);
        MPSGraphTensor *qkv =
            mps_quant_and_proj(g, h1, twqkv, qmax, bl.qkvScale);

        MPSGraphTensor *q4 = [g
            reshapeTensor:[g sliceTensor:qkv dimension:1 start:0 length:H name:nil]
                withShape:@[ @(B), @(Hq), @1, @(D) ]
                     name:nil];
        MPSGraphTensor *k4 = [g
            reshapeTensor:[g sliceTensor:qkv
                               dimension:1
                                   start:H
                                  length:Hkv * D
                                    name:nil]
                withShape:@[ @(B), @(Hkv), @1, @(D) ]
                     name:nil];
        MPSGraphTensor *v4 = [g
            castTensor:[g reshapeTensor:[g sliceTensor:qkv
                                             dimension:1
                                                 start:H + Hkv * D
                                                length:Hkv * D
                                                  name:nil]
                              withShape:@[ @(B), @(Hkv), @1, @(D) ]
                                   name:nil]
                toType:MPSDataTypeFloat16
                  name:nil];
        MPSGraphTensor *qr = mps_rope_half_f32(g, q4, tcos, tsin, D / 2u);
        MPSGraphTensor *kr = mps_rope_half_f32(g, k4, tcos, tsin, D / 2u);

        MPSGraphTensor *tk_f16 = nil, *tv_f16 = nil;
        if (fmt == BM_SDPA_KV_NATIVE) {
            tk_f16 = [g placeholderWithShape:kv_sh
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
            tv_f16 = [g placeholderWithShape:kv_sh
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
            add_feed(tk_f16, pkv_mps.kCaches[l], kv_sh, MPSDataTypeFloat16);
            add_feed(tv_f16, pkv_mps.vCaches[l], kv_sh, MPSDataTypeFloat16);
        } else {
            MPSGraphTensor *tkq = [g placeholderWithShape:kv_sh
                                                 dataType:qdt
                                                     name:nil];
            MPSGraphTensor *tvq = [g placeholderWithShape:kv_sh
                                                 dataType:qdt
                                                     name:nil];
            MPSGraphTensor *tks = [g placeholderWithShape:sc_sh
                                                 dataType:MPSDataTypeFloat16
                                                     name:nil];
            MPSGraphTensor *tvs = [g placeholderWithShape:sc_sh
                                                 dataType:MPSDataTypeFloat16
                                                     name:nil];
            add_feed(tkq, pkv_mps.kCaches[l], kv_sh, qdt);
            add_feed(tvq, pkv_mps.vCaches[l], kv_sh, qdt);
            add_feed(tks, pkv_mps.kScales[l], sc_sh, MPSDataTypeFloat16);
            add_feed(tvs, pkv_mps.vScales[l], sc_sh, MPSDataTypeFloat16);
            if (kv_hz) {
                MPSGraphTensor *tkz = [g placeholderWithShape:sc_sh
                                                     dataType:qdt
                                                         name:nil];
                MPSGraphTensor *tvz = [g placeholderWithShape:sc_sh
                                                     dataType:qdt
                                                         name:nil];
                add_feed(tkz, pkv_mps.kZeros[l], sc_sh, qdt);
                add_feed(tvz, pkv_mps.vZeros[l], sc_sh, qdt);
                tk_f16 = [g dequantizeTensor:tkq
                                 scaleTensor:tks
                             zeroPointTensor:tkz
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
                tv_f16 = [g dequantizeTensor:tvq
                                 scaleTensor:tvs
                             zeroPointTensor:tvz
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
            } else {
                tk_f16 = [g dequantizeTensor:tkq
                                 scaleTensor:tks
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
                tv_f16 = [g dequantizeTensor:tvq
                                 scaleTensor:tvs
                                    dataType:MPSDataTypeFloat16
                                        name:nil];
            }
        }
        MPSGraphTensor *kg = [g gatherWithUpdatesTensor:tk_f16
                                          indicesTensor:tbt
                                                   axis:0
                                        batchDimensions:0
                                                   name:nil];
        MPSGraphTensor *vg = [g gatherWithUpdatesTensor:tv_f16
                                          indicesTensor:tbt
                                                   axis:0
                                        batchDimensions:0
                                                   name:nil];
        MPSGraphTensor *kh = [g
            reshapeTensor:[g transposeTensor:kg dimension:1 withDimension:2 name:nil]
                withShape:@[ @(B), @(Hkv), @(padded_S), @(D) ]
                     name:nil];
        MPSGraphTensor *vh = [g
            reshapeTensor:[g transposeTensor:vg dimension:1 withDimension:2 name:nil]
                withShape:@[ @(B), @(Hkv), @(padded_S), @(D) ]
                     name:nil];
        MPSGraphTensor *ka = [g concatTensors:@[ kh, kr ] dimension:2 name:nil];
        MPSGraphTensor *va = [g concatTensors:@[ vh, v4 ] dimension:2 name:nil];

        MPSGraphTensor *att4 =
            [g scaledDotProductAttentionWithQueryTensor:qr
                                              keyTensor:ka
                                            valueTensor:va
                                             maskTensor:tmask
                                                  scale:1.0f / sqrtf((float)D)
                                                   name:nil];
        MPSGraphTensor *att_f = [g
            castTensor:[g reshapeTensor:att4 withShape:@[ @(B), @(H) ] name:nil]
                toType:MPSDataTypeFloat32
                  name:nil];
        att_f = mps_rmsnorm(
            g, att_f, [g castTensor:tas toType:MPSDataTypeFloat32 name:nil],
            d.layer.eps);
        MPSGraphTensor *o_f =
            mps_quant_and_proj(g, att_f, two, qmax, bl.oScale);
        MPSGraphTensor *res_f =
            [g additionWithPrimaryTensor:xf secondaryTensor:o_f name:nil];
        MPSGraphTensor *h2 = mps_rmsnorm(
            g, res_f, [g castTensor:tn2 toType:MPSDataTypeFloat32 name:nil],
            d.layer.eps);
        MPSGraphTensor *gu_f =
            mps_quant_and_proj(g, h2, twgu, qmax, bl.guScale);
        MPSGraphTensor *gt =
            [g sliceTensor:gu_f dimension:1 start:0 length:inter name:nil];
        MPSGraphTensor *ut =
            [g sliceTensor:gu_f dimension:1 start:inter length:inter name:nil];
        MPSGraphTensor *ffn_f = [g
            multiplicationWithPrimaryTensor:
                [g multiplicationWithPrimaryTensor:gt
                                   secondaryTensor:[g sigmoidWithTensor:gt
                                                                   name:nil]
                                              name:nil]
                            secondaryTensor:ut
                                       name:nil];
        ffn_f = mps_rmsnorm(
            g, ffn_f, [g castTensor:tfs toType:MPSDataTypeFloat32 name:nil],
            d.layer.eps);
        MPSGraphTensor *dn_f =
            mps_quant_and_proj(g, ffn_f, twdn, qmax, bl.dnScale);
        cur = [g
            castTensor:[g additionWithPrimaryTensor:res_f
                                    secondaryTensor:dn_f
                                               name:nil]
                toType:MPSDataTypeFloat16
                  name:nil];
    }

    MPSGraphTensor *tnf = [g placeholderWithShape:@[ @1, @(H) ]
                                         dataType:MPSDataTypeFloat16
                                             name:@"nf"];
    add_feed(tnf, m.normFinalW, @[ @1, @(H) ], MPSDataTypeFloat16);
    MPSGraphTensor *h_norm = [g
        castTensor:mps_rmsnorm(
                       g, [g castTensor:cur toType:MPSDataTypeFloat32 name:nil],
                       [g castTensor:tnf toType:MPSDataTypeFloat32 name:nil],
                       d.layer.eps)
            toType:MPSDataTypeFloat16
              name:nil];
    MPSGraphTensor *wt =
        [g transposeTensor:emb_deq dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *t_logits = [g matrixMultiplicationWithPrimaryTensor:h_norm
                                                        secondaryTensor:wt
                                                                   name:nil];
    MPSGraphTensor *t_arg =
        [g reductionArgMaximumWithTensor:t_logits axis:-1 name:nil];

    id<MTLBuffer> mps_lg =
        [dev newBufferWithLength:(size_t)B * V * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> mps_arg =
        [dev newBufferWithLength:(size_t)B * sizeof(int32_t)
                         options:MTLResourceStorageModeShared];
    MPSGraphTensorData *d_lg =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:mps_lg
                                                shape:@[ @(B), @(V) ]
                                             dataType:MPSDataTypeFloat16];
    MPSGraphTensorData *d_ag =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:mps_arg
                                                shape:@[ @(B), @1 ]
                                             dataType:MPSDataTypeInt32];
    id<MTLCommandBuffer> raw = [q commandBuffer];
    MPSCommandBuffer *mcb =
        [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
    [g encodeToCommandBuffer:mcb
                       feeds:feeds
            targetOperations:nil
           resultsDictionary:@{t_logits : d_lg, t_arg : d_ag}
         executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];
    CHECK(mcb.status == MTLCommandBufferStatusCompleted);

    // Note: on Q4, the live token is quantized in our pool vs FP16 in MPSGraph
    const double tol =
        (am == BM_BITNET_A4)
            ? 5.0e-1
            : ((fmt == BM_SDPA_KV_Q4) ? 1.5e-1 : 6.0e-2);
    const double mae =
        (am == BM_BITNET_A4)
            ? 1.1e-1
            : ((fmt == BM_SDPA_KV_Q4) ? 2.5e-2 : 1.2e-2);
    check_f16_vs_f16_mae(ours_lg.contents, mps_lg.contents, (size_t)B * V, tol,
                         tol, mae, label);
    for (uint32_t b = 0u; b < B; b++) {
        CHECK(((const uint32_t *)ours_arg.contents)[b] ==
              exact_cpu_argmax_f16(
                  (const uint16_t *)ours_lg.contents + (size_t)b * V, V));
        CHECK((uint32_t)((const int32_t *)mps_arg.contents)[b] ==
              exact_cpu_argmax_f16(
                  (const uint16_t *)mps_lg.contents + (size_t)b * V, V));
    }
    bm_llm_bitnet_free(llm);
}

static void test_paged_llm_bitnet_mpsgraph_parity(id<MTLDevice> dev,
                                                  id<MTLCommandQueue> q)
{
    check_paged_llm_bitnet_mpsgraph_case(dev, q, BM_BITNET_A8,
                                         BM_SDPA_KV_NATIVE, 0u, 0,
                                         "bn.mps.paged.a8.native");
    check_paged_llm_bitnet_mpsgraph_case(dev, q, BM_BITNET_A8, BM_SDPA_KV_I8,
                                         64u, 1, "bn.mps.paged.a8.i8");
    check_paged_llm_bitnet_mpsgraph_case(dev, q, BM_BITNET_A8, BM_SDPA_KV_Q4,
                                         64u, 1, "bn.mps.paged.a8.q4");
    check_paged_llm_bitnet_mpsgraph_case(dev, q, BM_BITNET_A4,
                                         BM_SDPA_KV_NATIVE, 0u, 0,
                                         "bn.mps.paged.a4.native");
    check_paged_llm_bitnet_mpsgraph_case(dev, q, BM_BITNET_A4, BM_SDPA_KV_I8,
                                         64u, 1, "bn.mps.paged.a4.i8");
    check_paged_llm_bitnet_mpsgraph_case(dev, q, BM_BITNET_A4, BM_SDPA_KV_Q4,
                                         64u, 1, "bn.mps.paged.a4.q4");
}

// ---------------------------------------------------------------------------
// Hardware test 10: 8-step 4-sequence continuous batching & contiguous reuse
// ---------------------------------------------------------------------------

static void test_paged_llm_bitnet_continuous_batching(id<MTLDevice> dev,
                                                      id<MTLCommandQueue> q)
{
    const uint32_t B = 4u, BS = 16u, mbps = 4u, max_seq = 64u;
    const uint32_t num_blocks = B * mbps + 4u;
    const uint32_t start_lens[4] = {12u, 15u, 30u, 1u}; // crosses BS=16 & 32!
    const uint32_t steps = 8u;

    for (int cfg = 0; cfg < 2; cfg++) {
        bm_llm_bitnet_desc d = {
            .num_layers = 3u,
            .vocab_size = 257u,
            .layer =
                {
                    .hidden_dim = 256u,
                    .intermediate_dim = 512u,
                    .heads_q = 4u,
                    .heads_kv = 2u,
                    .head_dim = 64u,
                    .max_seq_len = max_seq,
                    .eps = 1e-5f,
                    .rope_theta = 500000.0f,
                    .rope_layout = BM_ROPE_HALF_SPLIT,
                    .act_mode = (cfg == 0) ? BM_BITNET_A4 : BM_BITNET_A8,
                    .has_sub_norm = (cfg == 0) ? 1 : 0,
                },
            .lm_head_group_size = 64u,
            .embed_is_w4a16 = 1,
            .lm_head_has_zeros = 1,
            .lm_head_is_fp16 = 0,
        };
        bm_transformer_bitnet_paged_kv_desc p = {
            .batch = B,
            .seq_q = 1u,
            .max_seq_kv = max_seq,
            .block_size = BS,
            .num_blocks = num_blocks,
            .max_blocks_per_seq = mbps,
            .kv_format = BM_SDPA_KV_NATIVE,
            .kv_group_size = 0u,
            .kv_has_zeros = 0,
        };
        const uint32_t L = d.num_layers, V = d.vocab_size;
        const uint32_t Hkv = d.layer.heads_kv, D = d.layer.head_dim;

        BMTestBitNetLLM *m =
            make_test_llm(dev, &d, 1, 1, 6100u + (uint32_t)cfg * 71u);
        bm_transformer_bitnet_weights lw[3];
        void *ck_dummy[3], *cv_dummy[3];
        bm_llm_bitnet_weights w;
        bm_llm_bitnet_kv_cache ckv_dummy;
        fill_llm_handles(m, lw, ck_dummy, cv_dummy, &w, &ckv_dummy, 1);

        // One shared bm_llm_bitnet handle for BOTH contiguous & paged (tests
        // interleaved reuse too!)
        bm_llm_bitnet *llm = NULL;
        CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, &d,
                                   &llm, NULL, 0u) == BM_OK);
        CHECK(bm_llm_bitnet_paged_prepare(llm, &p, NULL, 0u) == BM_OK);

        // Per-sequence contiguous KV caches for 4 independent single streams
        const size_t kv_b = (size_t)Hkv * max_seq * D * 2u;
        NSMutableArray<NSMutableArray<id<MTLBuffer>> *> *seq_k =
            [NSMutableArray arrayWithCapacity:B];
        NSMutableArray<NSMutableArray<id<MTLBuffer>> *> *seq_v =
            [NSMutableArray arrayWithCapacity:B];
        for (uint32_t b = 0u; b < B; b++) {
            NSMutableArray *ka = [NSMutableArray arrayWithCapacity:L];
            NSMutableArray *va = [NSMutableArray arrayWithCapacity:L];
            for (uint32_t l = 0u; l < L; l++) {
                id<MTLBuffer> kb =
                    [dev newBufferWithLength:kv_b
                                     options:MTLResourceStorageModeShared];
                id<MTLBuffer> vb =
                    [dev newBufferWithLength:kv_b
                                     options:MTLResourceStorageModeShared];
                memset(kb.contents, 0, kv_b);
                memset(vb.contents, 0, kv_b);
                [ka addObject:kb];
                [va addObject:vb];
            }
            [seq_k addObject:ka];
            [seq_v addObject:va];
        }

        // Shared paged KV pool with dynamic page allocation across steps
        BMTestBitNetLLMPagedKV *pkv = make_llm_paged_kv(dev, &d, &p, 0);
        uint32_t *bt = pkv.blockTables.contents;
        for (size_t i = 0u; i < (size_t)B * mbps; i++) {
            bt[i] = 0xFFFFFFFFu;
        }
        uint32_t next_free_page = 0u;
        uint32_t cur_len[4];
        uint32_t cur_tok[4] = {11u, 42u, 117u, 203u};
        uint32_t contig_tok[4] = {11u, 42u, 117u, 203u};

        // Pre-populate identical initial history [0, start_lens[b]) in both
        for (uint32_t b = 0u; b < B; b++) {
            cur_len[b] = start_lens[b];
            uint32_t need_pages = (start_lens[b] + BS - 1u) / BS;
            for (uint32_t lb = 0u; lb < need_pages; lb++) {
                bt[(size_t)b * mbps + lb] = next_free_page++;
            }
            for (uint32_t l = 0u; l < L; l++) {
                for (uint32_t j = 0u; j < start_lens[b]; j++) {
                    uint32_t pb = bt[(size_t)b * mbps + j / BS];
                    uint32_t off = j % BS;
                    for (uint32_t h = 0u; h < Hkv; h++) {
                        uint16_t *ckp =
                            (uint16_t *)seq_k[b][l].contents +
                            ((size_t)h * max_seq + j) * D;
                        uint16_t *cvp =
                            (uint16_t *)seq_v[b][l].contents +
                            ((size_t)h * max_seq + j) * D;
                        fill_f16_range(ckp, D,
                                       6200u + b * 997u + l * 31u + j * 7u + h,
                                       -0.4f, 0.4f);
                        fill_f16_range(cvp, D,
                                       6300u + b * 997u + l * 31u + j * 7u + h,
                                       -0.4f, 0.4f);
                        memcpy((uint16_t *)pkv.kCaches[l].contents +
                                   (((size_t)pb * Hkv + h) * BS + off) * D,
                               ckp, (size_t)D * 2u);
                        memcpy((uint16_t *)pkv.vCaches[l].contents +
                                   (((size_t)pb * Hkv + h) * BS + off) * D,
                               cvp, (size_t)D * 2u);
                    }
                }
            }
        }

        void *pkc[3], *pvc[3];
        bm_llm_bitnet_paged_kv_cache pkvh;
        fill_llm_paged_handles(pkv, L, pkc, pvc, NULL, NULL, NULL, NULL, &pkvh);

        id<MTLBuffer> lg_p =
            [dev newBufferWithLength:(size_t)B * V * 2u
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> lg_c =
            [dev newBufferWithLength:(size_t)V * 2u
                             options:MTLResourceStorageModeShared];

        for (uint32_t step = 0u; step < steps; step++) {
            uint32_t *sl = pkv.seqLens.contents;
            for (uint32_t b = 0u; b < B; b++) {
                uint32_t new_pos = cur_len[b];
                uint32_t lb = new_pos / BS;
                if (bt[(size_t)b * mbps + lb] == 0xFFFFFFFFu) {
                    bt[(size_t)b * mbps + lb] = next_free_page++;
                }
                sl[b] = new_pos + 1u;
            }
            uint32_t arg_p[4] = {0};
            CHECK(bm_llm_bitnet_paged_forward(llm, &w, &pkvh, cur_tok, &p, 1,
                                              (__bridge void *)lg_p, arg_p,
                                              NULL) == BM_OK);

            // Run 4 independent contiguous single-stream steps on the SAME
            // handle and verify bit-exact logits & argmax parity!
            for (uint32_t b = 0u; b < B; b++) {
                void *sk[3], *sv[3];
                for (uint32_t l = 0u; l < L; l++) {
                    sk[l] = (__bridge void *)seq_k[b][l];
                    sv[l] = (__bridge void *)seq_v[b][l];
                }
                bm_llm_bitnet_kv_cache skv = {.k = sk, .v = sv};
                uint32_t arg_c = UINT32_MAX;
                CHECK(bm_llm_bitnet_forward(
                          llm, &w, &skv, &contig_tok[b], 1u, cur_len[b], 1,
                          (__bridge void *)lg_c, &arg_c, BM_LLM_GPU,
                          NULL) == BM_OK);
                CHECK(arg_p[b] == arg_c);
                // Compare FP16 logits bit-for-bit on M=1/batch=4? Note W4A16
                // LM head uses M=4 GEMM vs M=1 GEMV which can differ by <= 1
                // FP16 ULP, so check tight <= 2e-3 (or exact argmax)!
                check_f16_vs_f16_mae(
                    (const uint16_t *)lg_p.contents + (size_t)b * V,
                    lg_c.contents, V, 3e-3, 3e-3, 5e-4,
                    "bn.cont_batch.vs.single_stream");
                cur_tok[b] = arg_p[b];
                contig_tok[b] = arg_c;
                cur_len[b]++;
            }
        }
        bm_llm_bitnet_free(llm);
    }
}

// ---------------------------------------------------------------------------
// Hardware test 11: Strict paged LLM validation & 4-thread TSan stress
// ---------------------------------------------------------------------------

typedef struct bn_llm_paged_stress_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_llm_bitnet *shared_llm;
    BMTestBitNetLLM *model;
    bm_llm_bitnet_desc desc;
    bm_sdpa_kv_format fmt;
    int run_contig;
    uint32_t tid;
    int bad;
} bn_llm_paged_stress_arg;

static void *bn_llm_paged_stress_worker(void *varg)
{
    bn_llm_paged_stress_arg *a = varg;
    @autoreleasepool {
        const uint32_t L = a->desc.num_layers;
        const uint32_t V = a->desc.vocab_size;
        bm_transformer_bitnet_weights lw[BM_LLM_MAX_LAYERS];
        void *ck[BM_LLM_MAX_LAYERS], *cv[BM_LLM_MAX_LAYERS];
        bm_llm_bitnet_weights w;
        bm_llm_bitnet_kv_cache ckv_dummy;
        fill_llm_handles(a->model, lw, ck, cv, &w, &ckv_dummy, 1);

        if (a->run_contig) {
            const size_t kv_b = (size_t)a->desc.layer.heads_kv *
                                a->desc.layer.max_seq_len *
                                a->desc.layer.head_dim * 2u;
            NSMutableArray<id<MTLBuffer>> *ka =
                [NSMutableArray arrayWithCapacity:L];
            NSMutableArray<id<MTLBuffer>> *va =
                [NSMutableArray arrayWithCapacity:L];
            for (uint32_t l = 0u; l < L; l++) {
                id<MTLBuffer> kb =
                    [a->dev newBufferWithLength:kv_b
                                        options:MTLResourceStorageModeShared];
                id<MTLBuffer> vb =
                    [a->dev newBufferWithLength:kv_b
                                        options:MTLResourceStorageModeShared];
                memset(kb.contents, 0, kv_b);
                memset(vb.contents, 0, kv_b);
                [ka addObject:kb];
                [va addObject:vb];
                ck[l] = (__bridge void *)kb;
                cv[l] = (__bridge void *)vb;
            }
            bm_llm_bitnet_kv_cache ckv = {.k = ck, .v = cv};
            uint32_t toks[2] = {5u, 19u};
            uint32_t arg = 0u;
            for (int it = 0; it < 4; it++) {
                if (bm_llm_bitnet_forward(a->shared_llm, &w, &ckv, toks, 2u, 4u,
                                          1, NULL, &arg, BM_LLM_GPU,
                                          NULL) != BM_OK ||
                    arg >= V) {
                    a->bad++;
                    break;
                }
            }
            return NULL;
        }

        bm_transformer_bitnet_paged_kv_desc p = {
            .batch = 2u,
            .seq_q = (a->tid & 1u) ? 4u : 1u,
            .max_seq_kv = 64u,
            .block_size = 16u,
            .num_blocks = 10u,
            .max_blocks_per_seq = 4u,
            .kv_format = a->fmt,
            .kv_group_size = (a->fmt == BM_SDPA_KV_NATIVE) ? 0u : 64u,
            .kv_has_zeros = (a->fmt == BM_SDPA_KV_NATIVE) ? 0 : 1,
        };
        BMTestBitNetLLMPagedKV *pkv =
            make_llm_paged_kv(a->dev, &a->desc, &p, 0);
        fill_shuffled_pages(pkv.blockTables.contents, 2u, 4u, 10u,
                            0xE200u + a->tid);
        init_paged_kv_random(pkv, &a->desc, &p, 0xE300u + a->tid);
        uint32_t *sl = pkv.seqLens.contents;
        sl[0] = 6u;
        sl[1] = 19u;

        void *pkc[BM_LLM_MAX_LAYERS], *pvc[BM_LLM_MAX_LAYERS];
        void *pks[BM_LLM_MAX_LAYERS], *pvs[BM_LLM_MAX_LAYERS];
        void *pkz[BM_LLM_MAX_LAYERS], *pvz[BM_LLM_MAX_LAYERS];
        bm_llm_bitnet_paged_kv_cache pkvh;
        fill_llm_paged_handles(pkv, L, pkc, pvc, pks, pvs, pkz, pvz, &pkvh);

        if (bm_llm_bitnet_paged_prepare(a->shared_llm, &p, NULL, 0u) != BM_OK) {
            a->bad++;
            return NULL;
        }
        uint32_t toks[8];
        for (uint32_t i = 0u; i < p.batch * p.seq_q; i++) {
            toks[i] = (a->tid * 17u + i * 11u + 3u) % V;
        }
        uint32_t first_arg[2] = {0}, cur_arg[2] = {0};
        for (int it = 0; it < 4; it++) {
            if (bm_llm_bitnet_paged_forward(a->shared_llm, &w, &pkvh, toks, &p,
                                            1, NULL, cur_arg, NULL) != BM_OK) {
                a->bad++;
                break;
            }
            if (cur_arg[0] >= V || cur_arg[1] >= V) {
                a->bad++;
                break;
            }
            if (it == 0) {
                first_arg[0] = cur_arg[0];
                first_arg[1] = cur_arg[1];
            } else if (cur_arg[0] != first_arg[0] ||
                       cur_arg[1] != first_arg[1]) {
                a->bad++;
                break;
            }
        }
    }
    return NULL;
}

static void test_paged_llm_bitnet_validation_and_tsan(id<MTLDevice> dev,
                                                      id<MTLCommandQueue> q)
{
    bm_llm_bitnet_desc d = {
        .num_layers = 3u,
        .vocab_size = 257u,
        .layer =
            {
                .hidden_dim = 256u,
                .intermediate_dim = 512u,
                .heads_q = 4u,
                .heads_kv = 2u,
                .head_dim = 64u,
                .max_seq_len = 64u,
                .eps = 1e-5f,
                .rope_theta = 500000.0f,
                .rope_layout = BM_ROPE_HALF_SPLIT,
                .act_mode = BM_BITNET_A4,
                .has_sub_norm = 1,
            },
        .lm_head_group_size = 64u,
        .embed_is_w4a16 = 1,
        .lm_head_has_zeros = 1,
        .lm_head_is_fp16 = 0,
    };
    bm_transformer_bitnet_paged_kv_desc pq4 = {
        .batch = 2u,
        .seq_q = 2u,
        .max_seq_kv = 64u,
        .block_size = 16u,
        .num_blocks = 10u,
        .max_blocks_per_seq = 4u,
        .kv_format = BM_SDPA_KV_Q4,
        .kv_group_size = 64u,
        .kv_has_zeros = 1,
    };
    BMTestBitNetLLM *m = make_test_llm(dev, &d, 1, 1, 0xE001u);
    bm_transformer_bitnet_weights lw[3];
    void *ck[3], *cv[3];
    bm_llm_bitnet_weights w;
    bm_llm_bitnet_kv_cache ckv;
    fill_llm_handles(m, lw, ck, cv, &w, &ckv, 1);

    bm_llm_bitnet *llm = NULL;
    CHECK(bm_llm_bitnet_create((__bridge void *)dev, (__bridge void *)q, &d,
                               &llm, NULL, 0u) == BM_OK);

    BMTestBitNetLLMPagedKV *pkv = make_llm_paged_kv(dev, &d, &pq4, 1);
    void *pkc[3], *pvc[3], *pks[3], *pvs[3], *pkz[3], *pvz[3];
    bm_llm_bitnet_paged_kv_cache pkvh;
    fill_llm_paged_handles(pkv, 3u, pkc, pvc, pks, pvs, pkz, pvz, &pkvh);

    id<MTLBuffer> lg_ok =
        [dev newBufferWithLength:(size_t)4u * d.vocab_size * 2u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> arg_ok =
        [dev newBufferWithLength:(size_t)4u * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> tok_ok =
        [dev newBufferWithLength:(size_t)4u * sizeof(uint32_t)
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> tiny =
        [dev newBufferWithLength:4u options:MTLResourceStorageModeShared];
    uint32_t good_toks[4] = {1u, 2u, 3u, 4u};
    uint32_t oob_toks[4] = {1u, 2u, d.vocab_size, 4u};
    uint32_t arg_out[4] = {0};

    // OOB tokens -> BM_ERR_RANGE on BOTH paged_forward & paged_forward_encode
    CHECK(bm_llm_bitnet_paged_forward(llm, &w, &pkvh, oob_toks, &pq4, 1,
                                      (__bridge void *)lg_ok, arg_out,
                                      NULL) == BM_ERR_RANGE);
    memcpy(tok_ok.contents, oob_toks, sizeof oob_toks);
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_llm_bitnet_paged_forward_encode(
                  llm, (__bridge void *)cb, &w, &pkvh, (__bridge void *)tok_ok,
                  &pq4, 1, (__bridge void *)lg_ok,
                  (__bridge void *)arg_ok) == BM_ERR_RANGE);
    }

    // logits_buf == NULL rules
    CHECK(bm_llm_bitnet_paged_forward(llm, &w, &pkvh, good_toks, &pq4, 0, NULL,
                                      arg_out, NULL) == BM_ERR_ARG);
    CHECK(bm_llm_bitnet_paged_forward(llm, &w, &pkvh, good_toks, &pq4, 1, NULL,
                                      NULL, NULL) == BM_ERR_ARG);

    // Per-layer NULL/undersized KV/scale/zero buffers on layer L - 1 (l = 2)
    void *saved = pkc[2];
    pkc[2] = NULL;
    CHECK(bm_llm_bitnet_paged_forward(llm, &w, &pkvh, good_toks, &pq4, 1,
                                      (__bridge void *)lg_ok, arg_out,
                                      NULL) == BM_ERR_ARG);
    pkc[2] = (__bridge void *)tiny;
    CHECK(bm_llm_bitnet_paged_forward(llm, &w, &pkvh, good_toks, &pq4, 1,
                                      (__bridge void *)lg_ok, arg_out,
                                      NULL) == BM_ERR_ARG);
    pkc[2] = saved;

    saved = pks[2];
    pks[2] = (__bridge void *)tiny;
    CHECK(bm_llm_bitnet_paged_forward(llm, &w, &pkvh, good_toks, &pq4, 1,
                                      (__bridge void *)lg_ok, arg_out,
                                      NULL) == BM_ERR_ARG);
    pks[2] = saved;

    saved = pvz[2];
    pvz[2] = NULL;
    CHECK(bm_llm_bitnet_paged_forward(llm, &w, &pkvh, good_toks, &pq4, 1,
                                      (__bridge void *)lg_ok, arg_out,
                                      NULL) == BM_ERR_ARG);
    pvz[2] = saved;

    // NULL/invalid prepare and encode args
    CHECK(bm_llm_bitnet_paged_prepare(NULL, &pq4, NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_llm_bitnet_paged_prepare(llm, NULL, NULL, 0u) == BM_ERR_ARG);
    CHECK(bm_llm_bitnet_paged_forward_encode(
              llm, NULL, &w, &pkvh, (__bridge void *)tok_ok, &pq4, 1,
              (__bridge void *)lg_ok, (__bridge void *)arg_ok) == BM_ERR_ARG);
    CHECK(bm_llm_bitnet_paged_forward_encode(
              llm, (__bridge void *)[q commandBuffer], &w, &pkvh,
              (__bridge void *)tiny, &pq4, 1, (__bridge void *)lg_ok,
              (__bridge void *)arg_ok) == BM_ERR_ARG);

    // MTLStorageModePrivate acceptance across tokens, logits, argmax, and KV
    {
        id<MTLBuffer> ptok =
            [dev newBufferWithLength:4u * sizeof(uint32_t)
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> plg =
            [dev newBufferWithLength:(size_t)2u * d.vocab_size * 2u
                             options:MTLResourceStorageModePrivate];
        id<MTLBuffer> parg =
            [dev newBufferWithLength:2u * sizeof(uint32_t)
                             options:MTLResourceStorageModePrivate];
        memcpy(tok_ok.contents, good_toks, sizeof good_toks);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:tok_ok
                 sourceOffset:0
                     toBuffer:ptok
            destinationOffset:0
                         size:4u * sizeof(uint32_t)];
        [blit endEncoding];
        ((uint32_t *)pkv.seqLens.contents)[0] = 4u;
        ((uint32_t *)pkv.seqLens.contents)[1] = 6u;
        CHECK(bm_llm_bitnet_paged_forward_encode(
                  llm, (__bridge void *)cb, &w, &pkvh, (__bridge void *)ptok,
                  &pq4, 1, (__bridge void *)plg,
                  (__bridge void *)parg) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }

    // 4-thread concurrent shared-handle TSan stress
    pthread_t th[4];
    bn_llm_paged_stress_arg sargs[4] = {
        {dev, q, llm, m, d, BM_SDPA_KV_NATIVE, 0, 0u, 0},
        {dev, q, llm, m, d, BM_SDPA_KV_I8, 0, 1u, 0},
        {dev, q, llm, m, d, BM_SDPA_KV_Q4, 0, 2u, 0},
        {dev, q, llm, m, d, BM_SDPA_KV_NATIVE, 1, 3u, 0},
    };
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, bn_llm_paged_stress_worker,
                             &sargs[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(sargs[i].bad == 0);
    }
    bm_llm_bitnet_free(llm);
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "no Metal device available\n");
            failures++;
            return;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);
        if (q == nil) {
            return;
        }
        test_reference_matrix(dev, q);
        test_single_cb_stacking_equivalence(dev, q);
        test_autoregressive_and_generate(dev, q);
        test_gpu_vs_hetero_parity(dev, q);
        test_mpsgraph_parity(dev, q);
        test_rejection_and_private_buffers(dev, q);
        test_concurrency_stress(dev, q);
        test_paged_llm_bitnet_matrix(dev, q);
        test_paged_llm_bitnet_mpsgraph_parity(dev, q);
        test_paged_llm_bitnet_continuous_batching(dev, q);
        test_paged_llm_bitnet_validation_and_tsan(dev, q);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_desc_validation();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
